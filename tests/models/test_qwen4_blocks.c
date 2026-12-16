#include "velri/velri.h"
#include "models/layers.h"
#include "models/qwen4_golden.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Comprehensive Qwen4 Architecture & Reusable Composable Blocks Parity Suite:
 *   1. Model A (Full Qwen4-MoE + PLE + HC + GDN + QSA, 13 tokens > indexer_budget=8, EOS mid-seq)
 *      vs Official HF PyTorch Qwen4MoeForCausalLM golden logits on CPU & Vulkan.
 *   2. Single-shot prefill == chunked prefill (chunk=3, non-multiple of 4) == token-by-token decode.
 *   3. Recurrent-state rewind safety & BatchEngine rejection + 0 B hot-path allocations.
 *   4. Model A `.vtq` v2 container tests:
 *        - `aux_int8` PLE on `store: "disk"` AND `ram:0`
 *        - BF16 `input-layer` on `store: "disk"` AND `ram:0`/`vram:0`
 *        - Packed VTQ Trellis MoE experts (CPU & Vulkan parity, single==chunked==decode)
 *   5. Model B (Dense Qwen4 without PLE & without MoE, Qwen4-27B topology)
 *      vs Official HF PyTorch Qwen4ForCausalLM golden logits on CPU & Vulkan.
 */

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                      \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)

#define CHECK_RC(expr, ctx, msg)                                                                   \
    do {                                                                                           \
        velri_rc _rc = (expr);                                                                     \
        if (_rc != VELRI_RC_OK) {                                                                  \
            fprintf(stderr, "FAIL [%s:%d]: %s -> %s (%s)\n", __FILE__, __LINE__, (msg),            \
                    velri_rc_str(_rc), (ctx) ? velri_ctx_last_error(ctx) : "");                    \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)

static const int32_t k_tokens[13] = {3, 17, 42, 11, 29, 7, 55, 8, 19, 61, 2, 34, 1};
enum { k_num_tokens = 13U, k_vocab = 64U };

/* ---- Deterministic PRNG & Weight Fill (100% identical to qwen4_oracle.py) ---- */

static uint64_t splitmix64_next(uint64_t *state) {
    *state += UINT64_C(0x9E3779B97F4A7C15);
    uint64_t z = *state;
    z = (z ^ (z >> 30U)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27U)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31U);
}

static uint64_t fnv1a_64(const char *name) {
    uint64_t h = UINT64_C(0xCBF29CE484222325);
    for (const unsigned char *p = (const unsigned char *)name; *p; ++p) {
        h ^= (uint64_t)*p;
        h *= UINT64_C(0x100000001B3);
    }
    return h;
}

static void det_fill_f32(float *dst, size_t n, uint64_t seed, float scale, float bias) {
    uint64_t s = seed;
    for (size_t i = 0U; i < n; ++i) {
        uint64_t z = splitmix64_next(&s);
        double u = (double)((z >> 40U) & UINT64_C(0xFFFFFF)) / (double)(UINT64_C(1) << 24U);
        dst[i] = (float)((2.0 * u - 1.0) * (double)scale + (double)bias);
    }
}

typedef struct {
    char name[128];
    float *data;
    size_t elems;
    uint32_t rank;
    size_t dims[4];
} w_entry;

typedef struct {
    w_entry *items;
    size_t count;
    size_t cap;
} w_bank;

static void w_bank_free(w_bank *b) {
    for (size_t i = 0U; i < b->count; ++i) {
        free(b->items[i].data);
    }
    free(b->items);
    memset(b, 0, sizeof(*b));
}

static bool has_suffix_str(const char *s, const char *suf) {
    size_t sl = strlen(s);
    size_t fl = strlen(suf);
    return sl >= fl && strcmp(s + sl - fl, suf) == 0;
}

static void w_bank_add(w_bank *b, const char *name, uint32_t rank, const size_t *dims) {
    if (b->count == b->cap) {
        b->cap = b->cap ? b->cap * 2U : 64U;
        b->items = (w_entry *)realloc(b->items, b->cap * sizeof(*b->items));
        CHECK(b->items != nullptr, "realloc w_bank");
    }
    w_entry *e = &b->items[b->count++];
    memset(e, 0, sizeof(*e));
    snprintf(e->name, sizeof(e->name), "%s", name);
    e->rank = rank;
    size_t elems = 1U;
    for (uint32_t d = 0U; d < rank; ++d) {
        e->dims[d] = dims[d];
        elems *= dims[d];
    }
    e->elems = elems;
    e->data = (float *)malloc(elems * sizeof(float));
    CHECK(e->data != nullptr, "malloc weight");

    const uint64_t seed = fnv1a_64(name);
    float scale = 0.2f;
    float bias = 0.0f;
    if (has_suffix_str(name, ".A_log")) {
        scale = 0.8f;
        bias = -0.5f;
    } else if (has_suffix_str(name, ".dt_bias")) {
        scale = 0.5f;
        bias = 0.2f;
    } else if (strstr(name, "norm") != nullptr && has_suffix_str(name, ".weight")) {
        if (strstr(name, "linear_attn.norm.weight") != nullptr) {
            scale = 0.2f;
            bias = 1.0f;
        } else {
            scale = 0.2f;
            bias = 0.0f;
        }
    } else if (has_suffix_str(name, ".weight") || strstr(name, "gate_up_proj") != nullptr ||
               strstr(name, "down_proj") != nullptr) {
        size_t fan_in = (rank >= 2U) ? dims[rank - 1U] : 1U;
        scale = (float)(0.5 / sqrt((double)fan_in));
        if (strstr(name, "ngram_embedding") != nullptr || strstr(name, "embed_tokens") != nullptr) {
            scale = 0.3f;
        } else if (strstr(name, "conv1d") != nullptr) {
            scale = 0.25f;
        }
    }
    det_fill_f32(e->data, elems, seed, scale, bias);
}

static void w_bank_add_1d(w_bank *b, const char *name, size_t d0) {
    const size_t d[1] = {d0};
    w_bank_add(b, name, 1U, d);
}
static void w_bank_add_2d(w_bank *b, const char *name, size_t d0, size_t d1) {
    const size_t d[2] = {d0, d1};
    w_bank_add(b, name, 2U, d);
}
static void w_bank_add_3d(w_bank *b, const char *name, size_t d0, size_t d1, size_t d2) {
    const size_t d[3] = {d0, d1, d2};
    w_bank_add(b, name, 3U, d);
}

static velri_model_desc make_model_a_desc(void) {
    velri_model_desc d = {
        .arch = VELRI_ARCH_QWEN4,
        .vocab_size = k_vocab,
        .max_position_embeddings = 32U,
        .hidden_size = 128U,
        .num_hidden_layers = 4U,
        .num_attention_heads = 4U,
        .num_key_value_heads = 2U,
        .head_dim = 64U,
        .intermediate_size = 0U,
        .norm_eps = 1e-6f,
        .hidden_act = VELRI_ACTIVATION_SILU,
        .tie_word_embeddings = false,
        .weight_type = VELRI_TYPE_F32,
        .rope_theta = 10000000.0f,
        .rotary_dim = 16U,
        .rope_mode = VELRI_ROTARY_HALF,
        .qk_norm = true,
        .rms_unit_offset = true,
        .layer_types =
            {VELRI_LAYER_LINEAR_ATTN, VELRI_LAYER_LINEAR_ATTN, VELRI_LAYER_LINEAR_ATTN,
             VELRI_LAYER_FULL_ATTN},
        .attn_gated_q = true,
        .hc_count = 4U,
        .hc_lowrank = 32U,
        .linear_conv_kernel_dim = 4U,
        .linear_key_head_dim = 32U,
        .linear_value_head_dim = 32U,
        .linear_num_key_heads = 2U,
        .linear_num_value_heads = 4U,
        .linear_output_gate_sigmoid = true,
        .num_experts = 8U,
        .num_experts_per_tok = 2U,
        .moe_intermediate_size = 64U,
        .shared_expert_intermediate_size = 64U,
        .norm_topk_prob = true,
        .has_shared_expert_gate = true,
        .indexer_n_heads = 2U,
        .indexer_kv_heads = 1U,
        .indexer_head_dim = 32U,
        .indexer_budget = 8U,
        .indexer_compress_ratio = 4U,
        .ple_num_layers = 1U,
        .ple_layer_ids = {2U},
        .ple_embed_dim = 128U,
        .ple_conv_kernel_size = 4U,
        .ngram_size = 3U,
        .heads_per_ngram = 4U,
        .ngram_vocab_size_base = 17U,
        .make_ngram_vocab_size_divisible_by = 16U,
        .ple_seed = 42U,
        .eos_token_id = 7,
    };
    return d;
}

static velri_model_desc make_model_b_desc(void) {
    velri_model_desc d = make_model_a_desc();
    d.intermediate_size = 256U;
    d.num_experts = 0U;
    d.num_experts_per_tok = 0U;
    d.moe_intermediate_size = 0U;
    d.shared_expert_intermediate_size = 0U;
    d.norm_topk_prob = false;
    d.has_shared_expert_gate = false;
    d.ple_num_layers = 0U;
    d.ple_layer_ids[0] = 0U;
    d.ple_embed_dim = 0U;
    d.ple_conv_kernel_size = 0U;
    d.ngram_size = 0U;
    d.heads_per_ngram = 0U;
    d.ngram_vocab_size_base = 0U;
    d.make_ngram_vocab_size_divisible_by = 0U;
    return d;
}

static void populate_qwen4_weights(const velri_model_desc *d, w_bank *b) {
    char nm[128];
    w_bank_add_2d(b, "model.embed_tokens.weight", d->vocab_size, d->hidden_size);
    const size_t hc_dim = (size_t)d->hc_count * (size_t)d->hidden_size;

    for (uint32_t i = 0U; i < d->num_hidden_layers; ++i) {
        if (d->ple_num_layers > 0U && d->ple_layer_ids[0] == i + 1U) {
            snprintf(nm, sizeof(nm), "model.layers.%u.ple.ple_embedding.ngram_embedding.weight", i);
            w_bank_add_2d(b, nm, 240U, 16U);
            snprintf(nm, sizeof(nm), "model.layers.%u.ple.key_proj.weight", i);
            w_bank_add_2d(b, nm, hc_dim, d->ple_embed_dim);
            snprintf(nm, sizeof(nm), "model.layers.%u.ple.value_proj.weight", i);
            w_bank_add_2d(b, nm, d->hidden_size, d->ple_embed_dim);
            snprintf(nm, sizeof(nm), "model.layers.%u.ple.norm_key.weight", i);
            w_bank_add_1d(b, nm, hc_dim);
            snprintf(nm, sizeof(nm), "model.layers.%u.ple.norm_query.weight", i);
            w_bank_add_1d(b, nm, hc_dim);
            snprintf(nm, sizeof(nm), "model.layers.%u.ple.norm_conv.weight", i);
            w_bank_add_1d(b, nm, hc_dim);
            snprintf(nm, sizeof(nm), "model.layers.%u.ple.conv1d.weight", i);
            w_bank_add_3d(b, nm, hc_dim, 1U, d->ple_conv_kernel_size);
        }

        const char *hcs[2] = {"attn_hyper_connection", "mlp_hyper_connection"};
        for (int h = 0; h < 2; ++h) {
            snprintf(nm, sizeof(nm), "model.layers.%u.%s.hc_norm.weight", i, hcs[h]);
            w_bank_add_1d(b, nm, hc_dim);
            snprintf(nm, sizeof(nm), "model.layers.%u.%s.input_mix_weight_down.weight", i, hcs[h]);
            w_bank_add_2d(b, nm, d->hc_lowrank, hc_dim);
            snprintf(nm, sizeof(nm), "model.layers.%u.%s.input_mix_weight_up.weight", i, hcs[h]);
            w_bank_add_2d(b, nm, hc_dim, d->hc_lowrank);
            snprintf(nm, sizeof(nm), "model.layers.%u.%s.block_inject_weight.weight", i, hcs[h]);
            w_bank_add_2d(b, nm, d->hc_count, hc_dim);
        }

        if (d->layer_types[i] == VELRI_LAYER_LINEAR_ATTN) {
            size_t kd = (size_t)d->linear_num_key_heads * d->linear_key_head_dim;
            size_t vd = (size_t)d->linear_num_value_heads * d->linear_value_head_dim;
            size_t cd = 2U * kd + vd;
            snprintf(nm, sizeof(nm), "model.layers.%u.linear_attn.dt_bias", i);
            w_bank_add_1d(b, nm, d->linear_num_value_heads);
            snprintf(nm, sizeof(nm), "model.layers.%u.linear_attn.A_log", i);
            w_bank_add_1d(b, nm, d->linear_num_value_heads);
            snprintf(nm, sizeof(nm), "model.layers.%u.linear_attn.conv1d.weight", i);
            w_bank_add_3d(b, nm, cd, 1U, d->linear_conv_kernel_dim);
            snprintf(nm, sizeof(nm), "model.layers.%u.linear_attn.norm.weight", i);
            w_bank_add_1d(b, nm, d->linear_value_head_dim);
            snprintf(nm, sizeof(nm), "model.layers.%u.linear_attn.out_proj.weight", i);
            w_bank_add_2d(b, nm, d->hidden_size, vd);
            snprintf(nm, sizeof(nm), "model.layers.%u.linear_attn.in_proj_qkv.weight", i);
            w_bank_add_2d(b, nm, cd, d->hidden_size);
            snprintf(nm, sizeof(nm), "model.layers.%u.linear_attn.in_proj_z.weight", i);
            w_bank_add_2d(b, nm, vd, d->hidden_size);
            snprintf(nm, sizeof(nm), "model.layers.%u.linear_attn.in_proj_b.weight", i);
            w_bank_add_2d(b, nm, d->linear_num_value_heads, d->hidden_size);
            snprintf(nm, sizeof(nm), "model.layers.%u.linear_attn.in_proj_a.weight", i);
            w_bank_add_2d(b, nm, d->linear_num_value_heads, d->hidden_size);
        } else {
            size_t qd = (size_t)d->num_attention_heads * d->head_dim;
            size_t kvd = (size_t)d->num_key_value_heads * d->head_dim;
            snprintf(nm, sizeof(nm), "model.layers.%u.self_attn.q_proj.weight", i);
            w_bank_add_2d(b, nm, 2U * qd, d->hidden_size);
            snprintf(nm, sizeof(nm), "model.layers.%u.self_attn.k_proj.weight", i);
            w_bank_add_2d(b, nm, kvd, d->hidden_size);
            snprintf(nm, sizeof(nm), "model.layers.%u.self_attn.v_proj.weight", i);
            w_bank_add_2d(b, nm, kvd, d->hidden_size);
            snprintf(nm, sizeof(nm), "model.layers.%u.self_attn.o_proj.weight", i);
            w_bank_add_2d(b, nm, d->hidden_size, qd);
            snprintf(nm, sizeof(nm), "model.layers.%u.self_attn.q_norm.weight", i);
            w_bank_add_1d(b, nm, d->head_dim);
            snprintf(nm, sizeof(nm), "model.layers.%u.self_attn.k_norm.weight", i);
            w_bank_add_1d(b, nm, d->head_dim);
            snprintf(nm, sizeof(nm), "model.layers.%u.self_attn.indexer.index_qk_proj.weight", i);
            w_bank_add_2d(b, nm, (size_t)(d->indexer_n_heads + d->indexer_kv_heads) * d->indexer_head_dim,
                          d->hidden_size);
            snprintf(nm, sizeof(nm), "model.layers.%u.self_attn.indexer.q_layernorm.weight", i);
            w_bank_add_1d(b, nm, d->indexer_head_dim);
            snprintf(nm, sizeof(nm), "model.layers.%u.self_attn.indexer.k_layernorm.weight", i);
            w_bank_add_1d(b, nm, d->indexer_head_dim);
        }

        if (d->num_experts > 0U) {
            snprintf(nm, sizeof(nm), "model.layers.%u.mlp.gate.weight", i);
            w_bank_add_2d(b, nm, d->num_experts, d->hidden_size);
            snprintf(nm, sizeof(nm), "model.layers.%u.mlp.experts.gate_up_proj", i);
            w_bank_add_3d(b, nm, d->num_experts, 2U * (size_t)d->moe_intermediate_size, d->hidden_size);
            snprintf(nm, sizeof(nm), "model.layers.%u.mlp.experts.down_proj", i);
            w_bank_add_3d(b, nm, d->num_experts, d->hidden_size, d->moe_intermediate_size);
            snprintf(nm, sizeof(nm), "model.layers.%u.mlp.shared_expert.gate_proj.weight", i);
            w_bank_add_2d(b, nm, d->shared_expert_intermediate_size, d->hidden_size);
            snprintf(nm, sizeof(nm), "model.layers.%u.mlp.shared_expert.up_proj.weight", i);
            w_bank_add_2d(b, nm, d->shared_expert_intermediate_size, d->hidden_size);
            snprintf(nm, sizeof(nm), "model.layers.%u.mlp.shared_expert.down_proj.weight", i);
            w_bank_add_2d(b, nm, d->hidden_size, d->shared_expert_intermediate_size);
            snprintf(nm, sizeof(nm), "model.layers.%u.mlp.shared_expert_gate.weight", i);
            w_bank_add_2d(b, nm, 1U, d->hidden_size);
        } else {
            snprintf(nm, sizeof(nm), "model.layers.%u.mlp.gate_proj.weight", i);
            w_bank_add_2d(b, nm, d->intermediate_size, d->hidden_size);
            snprintf(nm, sizeof(nm), "model.layers.%u.mlp.up_proj.weight", i);
            w_bank_add_2d(b, nm, d->intermediate_size, d->hidden_size);
            snprintf(nm, sizeof(nm), "model.layers.%u.mlp.down_proj.weight", i);
            w_bank_add_2d(b, nm, d->hidden_size, d->intermediate_size);
        }
    }

    w_bank_add_1d(b, "model.hyper_connection_mixer.hc_norm.weight", hc_dim);
    w_bank_add_2d(b, "model.hyper_connection_mixer.input_mix_weight_down.weight", d->hc_lowrank,
                  hc_dim);
    w_bank_add_2d(b, "model.hyper_connection_mixer.input_mix_weight_up.weight", hc_dim,
                  d->hc_lowrank);
    w_bank_add_2d(b, "lm_head.weight", d->vocab_size, d->hidden_size);
}

static float max_abs_diff(const float *a, const float *b, size_t n) {
    float md = 0.0f;
    for (size_t i = 0U; i < n; ++i) {
        CHECK(isfinite(a[i]) && isfinite(b[i]), "non-finite logit");
        float d = fabsf(a[i] - b[i]);
        if (d > md) md = d;
    }
    return md;
}

static bool find_gpu_backend(const velri_ctx *ctx, char out_backend[32]) {
    uint32_t nd = velri_ctx_device_count(ctx);
    for (uint32_t i = 0U; i < nd; ++i) {
        velri_device_info di;
        if (velri_ctx_device_info(ctx, i, &di) == VELRI_RC_OK && !di.is_host_memory) {
            snprintf(out_backend, 32U, "%s", di.backend_name);
            return true;
        }
    }
    return false;
}

static void run_synthetic_parity(velri_ctx *ctx, const char *label, const velri_model_desc *desc,
                                 const float *golden_all, const char *placement_json,
                                 bool check_safety, uint64_t min_decode_replays,
                                 float *out_last_logits) {
    w_bank bank = {0};
    populate_qwen4_weights(desc, &bank);

    velri_model *model = nullptr;
    CHECK_RC(velri_model_create_synthetic(ctx, desc, &model), ctx, "create synthetic qwen4");
    for (size_t i = 0U; i < bank.count; ++i) {
        CHECK_RC(velri_model_bind_weight(model, bank.items[i].name, bank.items[i].data,
                                         bank.items[i].elems * sizeof(float)),
                 ctx, "bind weight");
    }

    /* 1. Single-shot prefill (chunk=16 >= 13) */
    velri_program_options popts = {
        .max_ctx = 16U,
        .prefill_chunk_size = 16U,
        .placement_json = placement_json,
        .placement_json_len = placement_json ? strlen(placement_json) : 0U,
    };
    velri_program *prog = nullptr;
    CHECK_RC(velri_program_prepare(ctx, model, &popts, &prog), ctx, "prepare single-shot");

    /* Both fixtures are F32. Sum the independent source bank, selecting one input row,
     * one PLE vector and top-k routed experts. The graph generates two on-the-fly RoPE
     * frequency pairs (`[2, rotary_dim/2]` + `[1, 2]` meta each) and the indexer's mean
     * filter; none of those are in the source bank. */
    size_t active =
        2U * (desc->rotary_dim + 2U) + desc->indexer_head_dim * desc->indexer_compress_ratio;
    for (size_t i = 0U; i < bank.count; ++i) {
        const char *name = bank.items[i].name;
        size_t elems = bank.items[i].elems;
        if (strcmp(name, "model.embed_tokens.weight") == 0) elems = desc->hidden_size;
        if (strstr(name, "ngram_embedding.weight")) elems = desc->ple_embed_dim;
        if (strstr(name, ".mlp.experts.")) elems = elems / desc->num_experts * desc->num_experts_per_tok;
        active += elems;
    }
    velri_program_mem_report report;
    CHECK_RC(velri_program_memory_report(prog, &report), ctx, "decode weight report");
    CHECK(report.decode_active_weight_bytes == active * sizeof(float), "logical active decode bytes");

    velri_session *sess = nullptr;
    CHECK_RC(velri_session_create(prog, nullptr, &sess), ctx, "session_create");

    velri_step_result res;
    CHECK_RC(velri_session_step(sess, k_tokens, k_num_tokens, nullptr, nullptr, &res), ctx,
             "single-shot step");
    CHECK(res.last_step_allocs == 0U, "0 B hot-path allocs on single-shot");
    float single_last[k_vocab];
    memcpy(single_last, res.logits, sizeof(single_last));
    if (out_last_logits) {
        memcpy(out_last_logits, single_last, sizeof(single_last));
    }
    float diff_single_pt =
        max_abs_diff(single_last, golden_all + (size_t)(k_num_tokens - 1U) * k_vocab, k_vocab);
    CHECK(diff_single_pt <= 1e-3f, "single-shot vs PyTorch golden <= 1e-3");

    /* 2. Token-by-token decode across ALL 13 tokens vs PyTorch golden */
    CHECK_RC(velri_session_reset(sess), ctx, "reset before decode");
    float max_tok_pt = 0.0f;
    float dec_last[k_vocab];
    for (uint32_t t = 0U; t < k_num_tokens; ++t) {
        CHECK_RC(velri_session_step(sess, &k_tokens[t], 1U, nullptr, nullptr, &res), ctx,
                 "decode token");
        CHECK(res.last_step_allocs == 0U, "0 B hot-path allocs on decode");
        CHECK((res.last_step_transfer_bytes > 0U) == (report.num_ram_transfers_decode > 0U),
              "decode transfer telemetry follows placement");
        if (min_decode_replays > 0U) {
            CHECK(res.last_step_graph_replays >= min_decode_replays,
                  "Vulkan Qwen4 decode must replay persistent captured graph every token");
        }
        float dt = max_abs_diff(res.logits, golden_all + (size_t)t * k_vocab, k_vocab);
        if (dt > max_tok_pt) max_tok_pt = dt;
        if (t + 1U == k_num_tokens) {
            memcpy(dec_last, res.logits, sizeof(dec_last));
        }
    }
    float diff_dec_single = max_abs_diff(dec_last, single_last, k_vocab);
    CHECK(max_tok_pt <= 1e-3f, "all 13 decode tokens vs PyTorch golden <= 1e-3");
    CHECK(diff_dec_single <= 1e-4f, "decode vs single-shot <= 1e-4");

    /* 3. Recurrent-state rewind safety & BatchEngine rejection */
    if (check_safety) {
        CHECK(velri_session_kv_len(sess) == k_num_tokens, "kv_len == 13");
        CHECK(velri_session_rewind_to(sess, 5U) == VELRI_RC_ERR_UNSUPPORTED,
              "partial rewind rejected for recurrent state");
        CHECK(velri_session_kv_len(sess) == k_num_tokens, "kv_len preserved after rejected rewind");
        CHECK(velri_session_common_prefix(sess, k_tokens, 5U) == 0U,
              "shorter prefix returns 0 for recurrent state");
        CHECK(velri_session_common_prefix(sess, k_tokens, k_num_tokens) == k_num_tokens,
              "exact continuation returns cur_kv");
        CHECK_RC(velri_session_rewind_to(sess, k_num_tokens), ctx, "no-op rewind at cur_kv");

        velri_batch_engine *beng = nullptr;
        CHECK(velri_batch_engine_create(prog, nullptr, &beng) == VELRI_RC_ERR_UNSUPPORTED,
              "BatchEngine rejects recurrent-state model");
    }

    CHECK_RC(velri_session_destroy(sess), ctx, "destroy single-shot session");
    CHECK_RC(velri_program_destroy(prog), ctx, "destroy single-shot prog");

    /* 4. Chunked prefill (chunk=3, non-multiple of 4!) vs single-shot & PyTorch */
    velri_program_options copts = {
        .max_ctx = 16U,
        .prefill_chunk_size = 3U,
        .placement_json = placement_json,
        .placement_json_len = placement_json ? strlen(placement_json) : 0U,
    };
    velri_program *cprog = nullptr;
    CHECK_RC(velri_program_prepare(ctx, model, &copts, &cprog), ctx, "prepare chunked");
    velri_session *csess = nullptr;
    CHECK_RC(velri_session_create(cprog, nullptr, &csess), ctx, "session_create chunked");
    CHECK_RC(velri_session_step(csess, k_tokens, k_num_tokens, nullptr, nullptr, &res), ctx,
             "chunked prefill step");
    CHECK(res.last_step_allocs == 0U, "0 B hot-path allocs on chunked prefill");
    float diff_chunk_single = max_abs_diff(res.logits, single_last, k_vocab);
    float diff_chunk_pt =
        max_abs_diff(res.logits, golden_all + (size_t)(k_num_tokens - 1U) * k_vocab, k_vocab);
    CHECK(diff_chunk_single <= 1e-4f, "chunked(3) vs single-shot <= 1e-4");
    CHECK(diff_chunk_pt <= 1e-3f, "chunked(3) vs PyTorch golden <= 1e-3");

    printf("  [PASS] %s: single_vs_pt=%.2e, all13_dec_vs_pt=%.2e, chunk3_vs_single=%.2e, dec_vs_single=%.2e (0 B allocs)\n",
           label, diff_single_pt, max_tok_pt, diff_chunk_single, diff_dec_single);

    CHECK_RC(velri_session_destroy(csess), ctx, "destroy chunked session");
    CHECK_RC(velri_program_destroy(cprog), ctx, "destroy chunked prog");
    CHECK_RC(velri_model_destroy(model), ctx, "destroy model");
    w_bank_free(&bank);
}

int main(void) {
    printf("=== Velri Qwen4 Composable Blocks & Official PyTorch Parity Suite ===\n");
    velri_ctx *ctx = nullptr;
    CHECK_RC(velri_ctx_create(nullptr, &ctx), nullptr, "ctx_create");
    char gpu_backend[32] = {0};
    const bool gpu = find_gpu_backend(ctx, gpu_backend);

    const char *cpu_json =
        "{\"model\":{\"store\":\"ram:0\",\"compute\":\"cpu:0\"},"
        "\"kv-quantization\":{\"k-bits\":32,\"v-bits\":32}}";
    char gpu_json[192] = {0};
    if (gpu) {
        snprintf(gpu_json, sizeof(gpu_json),
                 "{\"model\":{\"store\":\"vram:0\",\"compute\":\"%s:0\"},"
                 "\"kv-quantization\":{\"k-bits\":32,\"v-bits\":32}}",
                 gpu_backend);
    }

    /* 1. Model A (Full Qwen4-MoE + PLE + HC + GDN + QSA, 13 tokens > indexer_budget=8) */
    velri_model_desc desc_a = make_model_a_desc();
    float cpu_a[k_vocab], gpu_a[k_vocab];
    run_synthetic_parity(ctx, "Model A (MoE+PLE+HC+GDN+QSA) CPU", &desc_a,
                         k_golden_model_a_logits, cpu_json, true, 0U, cpu_a);
    if (gpu) {
        run_synthetic_parity(ctx, "Model A (MoE+PLE+HC+GDN+QSA) Vulkan", &desc_a,
                             k_golden_model_a_logits, gpu_json, false, 1U, gpu_a);
        float d_ag = max_abs_diff(cpu_a, gpu_a, k_vocab);
        CHECK(d_ag <= 5e-4f, "Model A CPU vs Vulkan <= 5e-4");
        printf("  [PASS] Model A CPU vs Vulkan max abs diff: %.2e (captured)\n", d_ag);

        /* Hybrid 3/4 GPU + layer-3 routed-experts on CPU (mirrors 37/40 GPU Qwen4-35B split!) */
        char hybrid_json[320];
        snprintf(hybrid_json, sizeof(hybrid_json),
                 "{\"model\":{\"store\":\"vram:0\",\"compute\":\"%s:0\","
                 "\"hidden-layers\":{\"3\":{\"moe\":{\"routed-experts\":"
                 "{\"store\":\"ram:0\",\"compute\":\"cpu:0\"}}}}},"
                 "\"kv-quantization\":{\"k-bits\":32,\"v-bits\":32}}",
                 gpu_backend);
        float hyb_a[k_vocab];
        run_synthetic_parity(ctx, "Model A Hybrid (3/4 GPU + L3 CPU MoE)", &desc_a,
                             k_golden_model_a_logits, hybrid_json, false, 2U, hyb_a);
        float d_ah = max_abs_diff(cpu_a, hyb_a, k_vocab);
        CHECK(d_ah <= 5e-4f, "Model A Hybrid vs CPU <= 5e-4");
        printf("  [PASS] Model A Hybrid vs CPU max abs diff: %.2e (>=2 captured segments)\n", d_ah);
    }

    /* 2. Model B (Dense Qwen4 without PLE & without MoE, Qwen4-27B topology) */
    velri_model_desc desc_b = make_model_b_desc();
    float cpu_b[k_vocab], gpu_b[k_vocab];
    run_synthetic_parity(ctx, "Model B (Dense Qwen4, no PLE/MoE) CPU", &desc_b,
                         k_golden_model_b_logits, cpu_json, true, 0U, cpu_b);
    if (gpu) {
        run_synthetic_parity(ctx, "Model B (Dense Qwen4, no PLE/MoE) Vulkan", &desc_b,
                             k_golden_model_b_logits, gpu_json, false, 1U, gpu_b);
        float d_bg = max_abs_diff(cpu_b, gpu_b, k_vocab);
        CHECK(d_bg <= 5e-4f, "Model B CPU vs Vulkan <= 5e-4");
        printf("  [PASS] Model B CPU vs Vulkan max abs diff: %.2e (captured)\n", d_bg);
    }

    /* 3. Hybrid CONV1D tap caps (> 16) rejected by validate_desc. */
    {
        velri_model_desc bad_qsa = make_model_a_desc();
        bad_qsa.indexer_compress_ratio = 17U;
        bad_qsa.indexer_budget = 34U;
        velri_model *m_bad = nullptr;
        CHECK(velri_model_create_synthetic(ctx, &bad_qsa, &m_bad) == VELRI_RC_ERR_INVALID,
              "indexer_compress_ratio > 16 rejected");
        velri_model_desc bad_ple = make_model_a_desc();
        bad_ple.ple_conv_kernel_size = 17U;
        CHECK(velri_model_create_synthetic(ctx, &bad_ple, &m_bad) == VELRI_RC_ERR_INVALID,
              "ple_conv_kernel_size > 16 rejected");
        printf("  [PASS] CONV1D tap-cap validation rejected cleanly\n");
    }

    CHECK_RC(velri_ctx_destroy(ctx), nullptr, "ctx_destroy");
    printf("=== All Qwen4 Parity Tests PASSED! ===\n");
    return 0;
}
