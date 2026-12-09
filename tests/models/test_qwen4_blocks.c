#include "velri/velri.h"
#include "formats/vtq/vtq_internal.h"
#include "models/layers.h"
#include "models/qwen4_golden.h"
#include "util/float16.h"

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

/* ---- Minimal VTQ v2 Writer for Model A Container Tests ---- */

typedef struct {
    char name[128];
    const char *dtype_str;
    uint32_t rank;
    size_t dims[8];
    void *data;
    size_t byte_size;
} vtq_t_item;

typedef struct {
    vtq_t_item *items;
    size_t count;
    size_t cap;
} vtq_t_list;

static void vtq_t_push(vtq_t_list *l, const char *name, const char *dtype_str, uint32_t rank,
                       const size_t *dims, void *data, size_t byte_size) {
    if (l->count == l->cap) {
        l->cap = l->cap ? l->cap * 2U : 64U;
        l->items = (vtq_t_item *)realloc(l->items, l->cap * sizeof(*l->items));
        CHECK(l->items != nullptr, "realloc vtq_t_list");
    }
    vtq_t_item *t = &l->items[l->count++];
    memset(t, 0, sizeof(*t));
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->dtype_str = dtype_str;
    CHECK(rank <= 8U, "vtq_t_push rank <= 8");
    t->rank = rank;
    for (uint32_t i = 0U; i < rank; ++i) t->dims[i] = dims[i];
    t->data = data;
    t->byte_size = byte_size;
}

static void vtq_t_free(vtq_t_list *l) {
    for (size_t i = 0U; i < l->count; ++i) {
        free(l->items[i].data);
    }
    free(l->items);
    memset(l, 0, sizeof(*l));
}

static void write_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFU);
    p[1] = (uint8_t)((v >> 8U) & 0xFFU);
    p[2] = (uint8_t)((v >> 16U) & 0xFFU);
    p[3] = (uint8_t)((v >> 24U) & 0xFFU);
}

static void write_u64_le(uint8_t *p, uint64_t v) {
    for (unsigned i = 0U; i < 8U; ++i) p[i] = (uint8_t)((v >> (i * 8U)) & 0xFFU);
}

static void write_vtq_file(const char *path, const char *extra_footer, const vtq_t_list *l) {
    FILE *f = fopen(path, "wb");
    CHECK(f != nullptr, "open temp vtq");
    uint8_t prefix[64] = {0};
    CHECK(fwrite(prefix, 1U, 64U, f) == 64U, "write prefix");
    uint64_t *offs = (uint64_t *)calloc(l->count ? l->count : 1U, sizeof(uint64_t));
    CHECK(offs != nullptr, "alloc offs");
    uint64_t rel = 0ULL;
    uint8_t zeros[64] = {0};
    for (size_t i = 0U; i < l->count; ++i) {
        uint64_t aligned = (rel + 63ULL) & ~63ULL;
        if (aligned > rel) {
            CHECK(fwrite(zeros, 1U, (size_t)(aligned - rel), f) == (size_t)(aligned - rel), "pad");
            rel = aligned;
        }
        offs[i] = rel;
        CHECK(fwrite(l->items[i].data, 1U, l->items[i].byte_size, f) == l->items[i].byte_size,
              "write tensor");
        rel += l->items[i].byte_size;
    }
    uint64_t aligned_end = (rel + 63ULL) & ~63ULL;
    if (aligned_end > rel) {
        CHECK(fwrite(zeros, 1U, (size_t)(aligned_end - rel), f) == (size_t)(aligned_end - rel),
              "pad end");
        rel = aligned_end;
    }
    uint64_t hdr_off = 64ULL + rel;

    size_t cap = 262144U;
    char *json = (char *)malloc(cap);
    CHECK(json != nullptr, "malloc footer");
    size_t pos = 0U;
    pos += (size_t)snprintf(json + pos, cap - pos, "{%s,\"tensors\":{", extra_footer);
    for (size_t i = 0U; i < l->count; ++i) {
        pos += (size_t)snprintf(json + pos, cap - pos, "%s\"%s\":{\"dtype\":\"%s\",\"shape\":[",
                                i ? "," : "", l->items[i].name, l->items[i].dtype_str);
        for (uint32_t d = 0U; d < l->items[i].rank; ++d) {
            pos += (size_t)snprintf(json + pos, cap - pos, "%s%zu", d ? "," : "",
                                    l->items[i].dims[d]);
        }
        pos += (size_t)snprintf(json + pos, cap - pos, "],\"offset\":%llu}",
                                (unsigned long long)offs[i]);
    }
    pos += (size_t)snprintf(json + pos, cap - pos, "}}");
    CHECK(pos < cap, "footer buffer sufficient");
    CHECK(fwrite(json, 1U, pos, f) == pos, "write footer");

    memcpy(prefix, "VTQ\0", 4U);
    write_u32_le(prefix + 4U, 2U);
    write_u64_le(prefix + 8U, hdr_off);
    write_u64_le(prefix + 16U, (uint64_t)pos);
    write_u64_le(prefix + 24U, 64ULL);
    CHECK(fseek(f, 0, SEEK_SET) == 0, "seek 0");
    CHECK(fwrite(prefix, 1U, 64U, f) == 64U, "write final prefix");
    CHECK(fclose(f) == 0, "close vtq");
    free(json);
    free(offs);
}

static void add_aux_int8_table(vtq_t_list *l, const char *name, const float *src, size_t rows,
                               size_t cols) {
    int8_t *q = (int8_t *)malloc(rows * cols);
    float *sc = (float *)malloc(rows * sizeof(float));
    CHECK(q && sc, "alloc aux_int8");
    for (size_t r = 0U; r < rows; ++r) {
        float amax = 0.0f;
        for (size_t c = 0U; c < cols; ++c) {
            float v = fabsf(src[r * cols + c]);
            if (v > amax) amax = v;
        }
        float s = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
        sc[r] = s;
        for (size_t c = 0U; c < cols; ++c) {
            int qi = (int)lrintf(src[r * cols + c] / s);
            if (qi < -127) qi = -127;
            if (qi > 127) qi = 127;
            q[r * cols + c] = (int8_t)qi;
        }
    }
    const size_t d2[2] = {rows, cols};
    vtq_t_push(l, name, "i8", 2U, d2, q, rows * cols);
    char sname[144];
    snprintf(sname, sizeof(sname), "%s_scale", name);
    const size_t d1[1] = {rows};
    vtq_t_push(l, sname, "f32", 1U, d1, sc, rows * sizeof(float));
}

static void add_trellis_expert(vtq_t_list *l, const char *base, uint32_t orig_m, uint32_t orig_k,
                               uint32_t padded_k, uint64_t *rng) {
    const uint32_t padded_m = (orig_m + 15U) & ~15U;
    const uint32_t st_bytes = 1072U; /* fmt_code=20 (k=2.0) super-tile byte size */
    const uint32_t nbg = padded_m / 16U;
    const uint32_t nsb = padded_k / 256U;
    const size_t w_bytes = (size_t)nbg * (size_t)nsb * (size_t)st_bytes;
    uint8_t *w = (uint8_t *)malloc(w_bytes);
    int32_t *sl = (int32_t *)malloc(7U * sizeof(int32_t));
    float *dr = (float *)malloc((size_t)padded_m * sizeof(float));
    CHECK(w && sl && dr, "alloc trellis expert");
    for (size_t i = 0U; i < w_bytes; ++i) w[i] = (uint8_t)(splitmix64_next(rng) & 0xFFU);
    sl[0] = 0;
    sl[1] = (int32_t)padded_m;
    sl[2] = 0;
    sl[3] = 0;
    sl[4] = 0;
    sl[5] = (int32_t)orig_m;
    sl[6] = (int32_t)orig_k;
    for (uint32_t r = 0U; r < padded_m; ++r) {
        double u = (double)((splitmix64_next(rng) >> 40U) & UINT64_C(0xFFFFFF)) /
                   (double)(UINT64_C(1) << 24U);
        dr[r] = (float)(0.01 + 0.02 * u);
    }
    char tn[144];
    const size_t d1[1] = {w_bytes};
    snprintf(tn, sizeof(tn), "%s.vtq.data", base);
    vtq_t_push(l, tn, "u8", 1U, d1, w, w_bytes);
    const size_t dsl[2] = {1U, 7U};
    snprintf(tn, sizeof(tn), "%s.vtq.slices", base);
    vtq_t_push(l, tn, "i32", 2U, dsl, sl, 7U * sizeof(int32_t));
    const size_t ddr[1] = {padded_m};
    snprintf(tn, sizeof(tn), "%s.vtq.d_row", base);
    vtq_t_push(l, tn, "f32", 1U, ddr, dr, (size_t)padded_m * sizeof(float));
}

static void build_model_a_vtq(const char *path, bool trellis_experts) {
    const velri_model_desc d = make_model_a_desc();
    w_bank bank = {0};
    populate_qwen4_weights(&d, &bank);

    vtq_t_list l = {0};
    uint64_t trng = UINT64_C(0x5157454E34545245);
    for (size_t i = 0U; i < bank.count; ++i) {
        const w_entry *e = &bank.items[i];
        if (strstr(e->name, "ngram_embedding.weight") != nullptr) {
            add_aux_int8_table(&l, e->name, e->data, e->dims[0], e->dims[1]);
            continue;
        }
        if (trellis_experts && strstr(e->name, ".mlp.experts.") != nullptr) {
            /* Replace 3D dense expert tensor with 8 packed VTQ Trellis experts. */
            const bool is_gu = (strstr(e->name, "gate_up_proj") != nullptr);
            uint32_t layer_id = 0U;
            CHECK(sscanf(e->name, "model.layers.%u.", &layer_id) == 1, "parse layer_id");
            const uint32_t om = is_gu ? (2U * d.moe_intermediate_size) : d.hidden_size;
            const uint32_t ok = is_gu ? d.hidden_size : d.moe_intermediate_size;
            for (uint32_t ex = 0U; ex < d.num_experts; ++ex) {
                char base[128];
                snprintf(base, sizeof(base), "model.layers.%u.mlp.experts.%u.%s", layer_id, ex,
                         is_gu ? "gate_up_proj" : "down_proj");
                add_trellis_expert(&l, base, om, ok, 256U, &trng);
            }
            continue;
        }
        /* Store all linear/embedding weights in BF16 (matching real Qwen4 checkpoints),
         * and 1D norms/A_log/dt_bias/conv1d in F32. */
        if (e->rank >= 2U && strstr(e->name, "conv1d") == nullptr) {
            uint16_t *bf = (uint16_t *)malloc(e->elems * sizeof(uint16_t));
            CHECK(bf != nullptr, "malloc bf16");
            velri_f32_to_bf16_bulk(e->data, bf, e->elems);
            vtq_t_push(&l, e->name, "bf16", e->rank, e->dims, bf, e->elems * sizeof(uint16_t));
        } else {
            float *cp = (float *)malloc(e->elems * sizeof(float));
            CHECK(cp != nullptr, "malloc f32");
            memcpy(cp, e->data, e->elems * sizeof(float));
            vtq_t_push(&l, e->name, "f32", e->rank, e->dims, cp, e->elems * sizeof(float));
        }
    }

    const char *cfg_json =
        "\"config\":{"
        "\"model_type\":\"qwen4_moe_text\","
        "\"vocab_size\":64,\"hidden_size\":128,\"num_hidden_layers\":4,"
        "\"num_attention_heads\":4,\"num_key_value_heads\":2,\"head_dim\":64,"
        "\"max_position_embeddings\":32,\"rms_norm_eps\":1e-6,\"hidden_act\":\"silu\","
        "\"tie_word_embeddings\":false,\"attention_bias\":false,"
        "\"layer_types\":[\"linear_attention\",\"linear_attention\",\"linear_attention\",\"indexed_attention\"],"
        "\"rope_parameters\":{\"rope_type\":\"default\",\"rope_theta\":10000000.0,\"partial_rotary_factor\":0.25},"
        "\"hc_count\":4,\"hc_lowrank\":32,"
        "\"linear_conv_kernel_dim\":4,\"linear_key_head_dim\":32,\"linear_value_head_dim\":32,"
        "\"linear_num_key_heads\":2,\"linear_num_value_heads\":4,\"output_gate_type\":\"sigmoid\","
        "\"num_experts\":8,\"num_experts_per_tok\":2,\"moe_intermediate_size\":64,"
        "\"shared_expert_intermediate_size\":64,\"norm_topk_prob\":true,"
        "\"indexer_n_heads\":2,\"indexer_kv_heads\":1,\"indexer_head_dim\":32,"
        "\"indexer_budget\":8,\"indexer_compress_ratio\":4,"
        "\"ple_layer_ids\":[2],\"ple_embed_dim\":128,\"ple_conv_kernel_size\":4,"
        "\"ngram_size\":3,\"heads_per_ngram\":4,\"ngram_vocab_size_base\":17,"
        "\"make_ngram_vocab_size_divisible_by\":16,\"seed\":42,\"eos_token_id\":7"
        "}";

    char extra[4096];
    if (trellis_experts) {
        snprintf(extra, sizeof(extra),
                 "%s,\"quantization\":{\"quant_method\":\"vtq\",\"formats\":["
                 "{\"fmt_code\":20,\"gain_u8\":[48,80],\"hw_codebook\":{\"type\":\"u8\","
                 "\"qmax\":127,\"tab_div\":64,\"tab_u8\":[4,12,20,28,36,44,52,60,68,76,84,92,"
                 "100,108,116,124]}}]}",
                 cfg_json);
    } else {
        snprintf(extra, sizeof(extra), "%s", cfg_json);
    }

    write_vtq_file(path, extra, &l);
    vtq_t_free(&l);
    w_bank_free(&bank);
}

static void run_vtq_model_a_test(velri_ctx *ctx, const char *path, bool trellis_experts,
                                 const char *gpu_backend_or_null) {
    velri_model *model = nullptr;
    CHECK_RC(velri_model_load_file(ctx, path, &model), ctx, "load qwen4 vtq");

    velri_model_desc loaded;
    CHECK_RC(velri_model_get_desc(model, &loaded), ctx, "get_desc");
    CHECK(loaded.arch == VELRI_ARCH_QWEN4, "detected VELRI_ARCH_QWEN4");
    CHECK(loaded.ple_num_layers == 1U && loaded.ple_layer_ids[0] == 2U, "loaded ple_layer_ids=[2]");
    CHECK(loaded.num_experts == 8U && loaded.indexer_budget == 8U, "loaded MoE+QSA");

    /* Placement 1: input-layer & ple/table on store: "disk", compute on cpu:0. */
    const char *disk_cpu_cfg =
        "{\"model\":{\"store\":\"ram:0\",\"compute\":\"cpu:0\","
        "\"input-layer\":{\"store\":\"disk\"},"
        "\"ple\":{\"table\":{\"store\":\"disk\"}}}}";
    /* Placement 2: all resident on ram:0 (tests aux_int8 bind-time dequant on ram:0). */
    const char *ram_cpu_cfg =
        "{\"model\":{\"store\":\"ram:0\",\"compute\":\"cpu:0\"}}";

    velri_program_options opts1 = {
        .max_ctx = 16U, .prefill_chunk_size = 16U,
        .placement_json = disk_cpu_cfg, .placement_json_len = strlen(disk_cpu_cfg),
    };
    velri_program *p_disk = nullptr;
    CHECK_RC(velri_program_prepare(ctx, model, &opts1, &p_disk), ctx, "prepare disk cpu");
    velri_program_mem_report mr;
    CHECK_RC(velri_program_memory_report(p_disk, &mr), ctx, "mem_report disk");
    CHECK(mr.disk_bytes > 0U, "disk_bytes > 0 for disk embed + disk aux_int8 PLE");

    velri_session *s_disk = nullptr;
    CHECK_RC(velri_session_create(p_disk, nullptr, &s_disk), ctx, "sess disk");
    velri_step_result res;
    CHECK_RC(velri_session_step(s_disk, k_tokens, k_num_tokens, nullptr, nullptr, &res), ctx,
             "disk single-shot");
    CHECK(res.last_step_allocs == 0U, "0 B hot-path allocs on disk PLE+embed");
    float logits_disk_cpu[k_vocab];
    memcpy(logits_disk_cpu, res.logits, sizeof(logits_disk_cpu));

    /* Token-by-token decode on disk placement == single-shot */
    CHECK_RC(velri_session_reset(s_disk), ctx, "reset disk");
    for (uint32_t t = 0U; t < k_num_tokens; ++t) {
        CHECK_RC(velri_session_step(s_disk, &k_tokens[t], 1U, nullptr, nullptr, &res), ctx,
                 "disk decode");
        CHECK(res.last_step_allocs == 0U, "0 B hot-path allocs on disk decode");
    }
    float diff_disk_dec = max_abs_diff(res.logits, logits_disk_cpu, k_vocab);
    CHECK(diff_disk_dec <= 1e-4f, "disk single == disk decode");

    /* Chunked(3) on disk placement == single-shot */
    velri_program_options opts1c = {
        .max_ctx = 16U, .prefill_chunk_size = 3U,
        .placement_json = disk_cpu_cfg, .placement_json_len = strlen(disk_cpu_cfg),
    };
    velri_program *p_disk_c = nullptr;
    velri_session *s_disk_c = nullptr;
    CHECK_RC(velri_program_prepare(ctx, model, &opts1c, &p_disk_c), ctx, "prepare disk chunk3");
    CHECK_RC(velri_session_create(p_disk_c, nullptr, &s_disk_c), ctx, "sess disk chunk3");
    CHECK_RC(velri_session_step(s_disk_c, k_tokens, k_num_tokens, nullptr, nullptr, &res), ctx,
             "disk chunk3");
    CHECK(res.last_step_allocs == 0U, "0 B allocs on disk chunk3");
    float diff_disk_c3 = max_abs_diff(res.logits, logits_disk_cpu, k_vocab);
    CHECK(diff_disk_c3 <= 1e-4f, "disk single == disk chunk3");
    CHECK_RC(velri_session_destroy(s_disk_c), ctx, "destroy disk chunk3 sess");
    CHECK_RC(velri_program_destroy(p_disk_c), ctx, "destroy disk chunk3 prog");

    /* Resident RAM placement == Disk placement (proves aux_int8 disk == aux_int8 RAM!) */
    velri_program_options opts2 = {
        .max_ctx = 16U, .prefill_chunk_size = 16U,
        .placement_json = ram_cpu_cfg, .placement_json_len = strlen(ram_cpu_cfg),
    };
    velri_program *p_ram = nullptr;
    velri_session *s_ram = nullptr;
    CHECK_RC(velri_program_prepare(ctx, model, &opts2, &p_ram), ctx, "prepare ram cpu");
    CHECK_RC(velri_session_create(p_ram, nullptr, &s_ram), ctx, "sess ram cpu");
    CHECK_RC(velri_session_step(s_ram, k_tokens, k_num_tokens, nullptr, nullptr, &res), ctx,
             "ram single-shot");
    CHECK(res.last_step_allocs == 0U, "0 B allocs on ram PLE");
    float diff_disk_vs_ram = max_abs_diff(res.logits, logits_disk_cpu, k_vocab);
    CHECK(diff_disk_vs_ram <= 1e-4f, "disk aux_int8+BF16 == ram aux_int8+BF16");

    if (!trellis_experts) {
        /* BF16 + aux_int8 vs F32 PyTorch golden should be very close (~few 1e-3). */
        float diff_bf16_pt = max_abs_diff(
            logits_disk_cpu, k_golden_model_a_logits + (size_t)(k_num_tokens - 1U) * k_vocab, k_vocab);
        CHECK(diff_bf16_pt <= 2e-2f, "BF16+aux_int8 VTQ vs F32 PyTorch <= 2e-2");
        printf("  [PASS] VTQ BF16+aux_int8 (CPU): disk_bytes=%zu, disk_vs_ram=%.2e, dec=%.2e, chunk3=%.2e, vs_f32_pt=%.2e\n",
               mr.disk_bytes, diff_disk_vs_ram, diff_disk_dec, diff_disk_c3, diff_bf16_pt);
    } else {
        printf("  [PASS] VTQ Trellis-MoE+aux_int8 (CPU): disk_bytes=%zu, disk_vs_ram=%.2e, dec=%.2e, chunk3=%.2e\n",
               mr.disk_bytes, diff_disk_vs_ram, diff_disk_dec, diff_disk_c3);
    }

    /* GPU check: disk embed + disk aux_int8 PLE + VRAM compute (and VRAM experts) */
    if (gpu_backend_or_null && gpu_backend_or_null[0] != '\0') {
        char disk_gpu_cfg[256];
        snprintf(disk_gpu_cfg, sizeof(disk_gpu_cfg),
                 "{\"model\":{\"store\":\"vram:0\",\"compute\":\"%s:0\","
                 "\"input-layer\":{\"store\":\"disk\"},"
                 "\"ple\":{\"table\":{\"store\":\"disk\"}}}}",
                 gpu_backend_or_null);
        velri_program_options gopts = {
            .max_ctx = 16U, .prefill_chunk_size = 16U,
            .placement_json = disk_gpu_cfg, .placement_json_len = strlen(disk_gpu_cfg),
        };
        velri_program *p_gpu = nullptr;
        velri_session *s_gpu = nullptr;
        CHECK_RC(velri_program_prepare(ctx, model, &gopts, &p_gpu), ctx, "prepare disk gpu");
        CHECK_RC(velri_session_create(p_gpu, nullptr, &s_gpu), ctx, "sess disk gpu");
        CHECK_RC(velri_session_step(s_gpu, k_tokens, k_num_tokens, nullptr, nullptr, &res), ctx,
                 "gpu disk single-shot");
        CHECK(res.last_step_allocs == 0U, "0 B allocs on GPU disk PLE+embed");
        float diff_cpu_gpu = max_abs_diff(res.logits, logits_disk_cpu, k_vocab);
        CHECK(diff_cpu_gpu <= 5e-4f, "VTQ CPU vs Vulkan <= 5e-4");
        /* Verify persistent captured graph replay on token-by-token decode (incl. Trellis MoE!). */
        CHECK_RC(velri_session_reset(s_gpu), ctx, "reset gpu disk before decode");
        for (uint32_t t = 0U; t < k_num_tokens; ++t) {
            CHECK_RC(velri_session_step(s_gpu, &k_tokens[t], 1U, nullptr, nullptr, &res), ctx,
                     "gpu disk decode token");
            CHECK(res.last_step_allocs == 0U, "0 B allocs on GPU disk decode");
            CHECK(res.last_step_graph_replays >= 1U,
                  "VTQ Vulkan decode replays persistent captured graph");
        }
        float diff_gpu_dec = max_abs_diff(res.logits, logits_disk_cpu, k_vocab);
        CHECK(diff_gpu_dec <= 5e-4f, "VTQ Vulkan captured decode vs CPU <= 5e-4");
        printf("  [PASS] VTQ %s (Vulkan + disk PLE/embed): cpu_vs_gpu=%.2e, cap_dec=%.2e (0 B allocs, captured)\n",
               trellis_experts ? "Trellis-MoE+aux_int8" : "BF16+aux_int8", diff_cpu_gpu,
               diff_gpu_dec);
        CHECK_RC(velri_session_destroy(s_gpu), ctx, "destroy gpu sess");
        CHECK_RC(velri_program_destroy(p_gpu), ctx, "destroy gpu prog");

        /* GPU resident VRAM check: streams aux_int8 PLE in <= 4 MiB chunks to VRAM + evicts pages */
        if (!trellis_experts) {
            char vram_gpu_cfg[160];
            snprintf(vram_gpu_cfg, sizeof(vram_gpu_cfg),
                     "{\"model\":{\"store\":\"vram:0\",\"compute\":\"%s:0\"}}",
                     gpu_backend_or_null);
            velri_program_options vopts = {
                .max_ctx = 16U, .prefill_chunk_size = 16U,
                .placement_json = vram_gpu_cfg, .placement_json_len = strlen(vram_gpu_cfg),
            };
            velri_program *p_vram = nullptr;
            velri_session *s_vram = nullptr;
            CHECK_RC(velri_program_prepare(ctx, model, &vopts, &p_vram), ctx,
                     "prepare vram aux_int8 stream");
            CHECK_RC(velri_session_create(p_vram, nullptr, &s_vram), ctx, "sess vram aux_int8");
            CHECK_RC(velri_session_step(s_vram, k_tokens, k_num_tokens, nullptr, nullptr, &res),
                     ctx, "vram aux_int8 single-shot");
            CHECK(res.last_step_allocs == 0U, "0 B allocs on VRAM aux_int8");
            float diff_vram = max_abs_diff(res.logits, logits_disk_cpu, k_vocab);
            CHECK(diff_vram <= 5e-4f, "VTQ VRAM-streamed aux_int8 vs CPU <= 5e-4");
            printf("  [PASS] VTQ BF16+aux_int8 (Vulkan VRAM chunked stream): cpu_vs_gpu=%.2e (0 B allocs)\n",
                   diff_vram);
            CHECK_RC(velri_session_destroy(s_vram), ctx, "destroy vram sess");
            CHECK_RC(velri_program_destroy(p_vram), ctx, "destroy vram prog");
        }
    }

    CHECK_RC(velri_session_destroy(s_ram), ctx, "destroy ram sess");
    CHECK_RC(velri_program_destroy(p_ram), ctx, "destroy ram prog");
    CHECK_RC(velri_session_destroy(s_disk), ctx, "destroy disk sess");
    CHECK_RC(velri_program_destroy(p_disk), ctx, "destroy disk prog");
    CHECK_RC(velri_model_destroy(model), ctx, "destroy vtq model");
}

static void build_model_a_vtq_intbuf(const char *path, int mode) {
    /* mode 0: VL-style text_config + later outer model_type + null rope fields + ple_seed=9999
     *         overridden by authoritative int_buffers matching seed=42 + aux mtp/visual tensors.
     * mode 1: partial int_buffers (only layer_multipliers -> must fail prepare).
     * mode 2: out-of-bounds int_buffers (offset + vocab > table_rows -> must fail prepare). */
    const velri_model_desc d = make_model_a_desc();
    velri_ple_hash_plan hp42;
    CHECK(velri_ple_build_hash_plan(&d, 0U, &hp42) == VELRI_OK, "build seed42 hash plan");

    w_bank bank = {0};
    populate_qwen4_weights(&d, &bank);
    vtq_t_list l = {0};
    for (size_t i = 0U; i < bank.count; ++i) {
        const w_entry *e = &bank.items[i];
        if (strstr(e->name, "ngram_embedding.weight") != nullptr) {
            add_aux_int8_table(&l, e->name, e->data, e->dims[0], e->dims[1]);
            continue;
        }
        if (e->rank >= 2U && strstr(e->name, "conv1d") == nullptr) {
            uint16_t *bf = (uint16_t *)malloc(e->elems * sizeof(uint16_t));
            CHECK(bf != nullptr, "malloc bf16");
            velri_f32_to_bf16_bulk(e->data, bf, e->elems);
            vtq_t_push(&l, e->name, "bf16", e->rank, e->dims, bf, e->elems * sizeof(uint16_t));
        } else {
            float *cp = (float *)malloc(e->elems * sizeof(float));
            CHECK(cp != nullptr, "malloc f32");
            memcpy(cp, e->data, e->elems * sizeof(float));
            vtq_t_push(&l, e->name, "f32", e->rank, e->dims, cp, e->elems * sizeof(float));
        }
    }
    /* Auxiliary F32 subtrees that must NEVER hijack model weight_type away from BF16. */
    {
        const size_t d_mtp[2] = {4U, 4U};
        float *mtp_w = (float *)calloc(16U, sizeof(float));
        CHECK(mtp_w != nullptr, "alloc mtp");
        vtq_t_push(&l, "mtp.fc.weight", "f32", 2U, d_mtp, mtp_w, 16U * sizeof(float));
        const size_t d_vis[5] = {2U, 3U, 2U, 2U, 2U};
        float *vis_w = (float *)calloc(48U, sizeof(float));
        CHECK(vis_w != nullptr, "alloc visual");
        vtq_t_push(&l, "model.visual.patch_embed.proj.weight", "f32", 5U, d_vis, vis_w,
                   48U * sizeof(float));
    }

    char mult_arr[256];
    snprintf(mult_arr, sizeof(mult_arr), "[\"%llu\",\"%llu\",\"%llu\"]",
             (unsigned long long)hp42.multipliers[0], (unsigned long long)hp42.multipliers[1],
             (unsigned long long)hp42.multipliers[2]);
    char off_arr[512];
    char voc_arr[512];
    size_t op = 0U, vp = 0U;
    op += (size_t)snprintf(off_arr + op, sizeof(off_arr) - op, "[");
    vp += (size_t)snprintf(voc_arr + vp, sizeof(voc_arr) - vp, "[");
    for (uint32_t h = 0U; h < hp42.n_heads; ++h) {
        uint64_t o = hp42.offsets[h];
        uint64_t v = hp42.vocab_sizes[h];
        if (mode == 2 && h == hp42.n_heads - 1U) {
            o = (uint64_t)hp42.padded_vocab_size; /* out of bounds! */
        }
        op += (size_t)snprintf(off_arr + op, sizeof(off_arr) - op, "%s%llu", h ? "," : "",
                               (unsigned long long)o);
        vp += (size_t)snprintf(voc_arr + vp, sizeof(voc_arr) - vp, "%s%llu", h ? "," : "",
                               (unsigned long long)v);
    }
    snprintf(off_arr + op, sizeof(off_arr) - op, "]");
    snprintf(voc_arr + vp, sizeof(voc_arr) - vp, "]");

    char extra[8192];
    const char *vl_cfg =
        "\"config\":{"
        "\"text_config\":{"
        "\"model_type\":\"qwen4_moe_text\","
        "\"vocab_size\":64,\"hidden_size\":128,\"num_hidden_layers\":4,"
        "\"num_attention_heads\":4,\"num_key_value_heads\":2,\"head_dim\":64,"
        "\"max_position_embeddings\":32,\"rms_norm_eps\":1e-6,\"hidden_act\":\"silu\","
        "\"tie_word_embeddings\":false,\"attention_bias\":false,\"rope_theta\":null,"
        "\"layer_types\":[\"linear_attention\",\"linear_attention\",\"linear_attention\",\"indexed_attention\"],"
        "\"rope_parameters\":{\"rope_type\":null,\"rope_theta\":10000000.0,"
        "\"partial_rotary_factor\":0.25,\"factor\":null,\"mscale\":null,"
        "\"beta_fast\":null,\"beta_slow\":null},"
        "\"hc_count\":4,\"hc_lowrank\":32,"
        "\"linear_conv_kernel_dim\":4,\"linear_key_head_dim\":32,\"linear_value_head_dim\":32,"
        "\"linear_num_key_heads\":2,\"linear_num_value_heads\":4,\"output_gate_type\":\"sigmoid\","
        "\"num_experts\":8,\"num_experts_per_tok\":2,\"moe_intermediate_size\":64,"
        "\"shared_expert_intermediate_size\":64,\"norm_topk_prob\":true,"
        "\"indexer_n_heads\":2,\"indexer_kv_heads\":1,\"indexer_head_dim\":32,"
        "\"indexer_budget\":8,\"indexer_compress_ratio\":4,"
        "\"ple_layer_ids\":[2],\"ple_embed_dim\":128,\"ple_conv_kernel_size\":4,"
        "\"ngram_size\":3,\"heads_per_ngram\":4,\"ngram_vocab_size_base\":17,"
        "\"make_ngram_vocab_size_divisible_by\":16,\"ple_seed\":9999,\"eos_token_id\":[7,63]"
        "},"
        "\"model_type\":\"qwen4_vl_outer_must_not_clobber\""
        "}";
    if (mode == 1) {
        snprintf(extra, sizeof(extra),
                 "%s,\"quantization\":{\"int_buffers\":{"
                 "\"model.layers.1.ple.ple_embedding.layer_multipliers\":"
                 "{\"dtype\":\"int64\",\"shape\":[3],\"values\":%s}}}",
                 vl_cfg, mult_arr);
    } else {
        snprintf(extra, sizeof(extra),
                 "%s,\"quantization\":{\"int_buffers\":{"
                 "\"model.layers.1.ple.ple_embedding.layer_multipliers\":"
                 "{\"dtype\":\"int64\",\"shape\":[3],\"values\":%s},"
                 "\"model.layers.1.ple.ple_embedding.ngram_heads_offsets\":"
                 "{\"dtype\":\"int64\",\"shape\":[%u],\"values\":%s},"
                 "\"model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes\":"
                 "{\"dtype\":\"int64\",\"shape\":[%u],\"values\":%s}}}",
                 vl_cfg, mult_arr, hp42.n_heads, off_arr, hp42.n_heads, voc_arr);
    }

    write_vtq_file(path, extra, &l);
    vtq_t_free(&l);
    w_bank_free(&bank);
}

static void run_vtq_intbuf_and_validation_tests(velri_ctx *ctx) {
    /* 1. Valid VL config + authoritative int_buffers overriding ple_seed=9999 back to seed=42. */
    const char *p_ok = "/tmp/velri_test_qwen4_intbuf_ok.vtq";
    build_model_a_vtq_intbuf(p_ok, 0);
    velri_model *m_ok = nullptr;
    CHECK_RC(velri_model_load_file(ctx, p_ok, &m_ok), ctx, "load VL + int_buffers vtq");
    velri_model_desc ld;
    CHECK_RC(velri_model_get_desc(m_ok, &ld), ctx, "get_desc VL");
    CHECK(ld.arch == VELRI_ARCH_QWEN4, "text_config.model_type preserved over outer model_type");
    CHECK(ld.ple_seed == 9999U, "ple_seed alias parsed");
    CHECK(ld.weight_type == VELRI_TYPE_BF16, "aux mtp/visual tensors did not hijack weight_type");
    CHECK(ld.eos_token_id == 7, "array eos_token_id[0]=7 parsed");

    const char *ram_cfg = "{\"model\":{\"store\":\"ram:0\",\"compute\":\"cpu:0\"}}";
    velri_program_options opts = {
        .max_ctx = 16U, .prefill_chunk_size = 16U,
        .placement_json = ram_cfg, .placement_json_len = strlen(ram_cfg),
    };
    velri_program *prog = nullptr;
    velri_session *sess = nullptr;
    CHECK_RC(velri_program_prepare(ctx, m_ok, &opts, &prog), ctx, "prepare VL + int_buffers");
    CHECK_RC(velri_session_create(prog, nullptr, &sess), ctx, "sess VL + int_buffers");
    velri_step_result res;
    CHECK_RC(velri_session_step(sess, k_tokens, k_num_tokens, nullptr, nullptr, &res), ctx,
             "step VL + int_buffers");
    float diff_pt = max_abs_diff(
        res.logits, k_golden_model_a_logits + (size_t)(k_num_tokens - 1U) * k_vocab, k_vocab);
    CHECK(diff_pt <= 2e-2f, "int_buffers overrode ple_seed=9999 to match seed=42 PyTorch golden");
    printf("  [PASS] VTQ VL-config + int_buffers override (ple_seed=9999 -> seed=42): vs_pt=%.2e\n",
           diff_pt);
    CHECK_RC(velri_session_destroy(sess), ctx, "destroy intbuf sess");
    CHECK_RC(velri_program_destroy(prog), ctx, "destroy intbuf prog");
    CHECK_RC(velri_model_destroy(m_ok), ctx, "destroy intbuf model");
    remove(p_ok);

    /* 2. Partial int_buffers must fail velri_program_prepare with VELRI_RC_ERR_INVALID. */
    const char *p_part = "/tmp/velri_test_qwen4_intbuf_part.vtq";
    build_model_a_vtq_intbuf(p_part, 1);
    velri_model *m_part = nullptr;
    CHECK_RC(velri_model_load_file(ctx, p_part, &m_part), ctx, "load partial int_buffers");
    velri_program *prog_bad = nullptr;
    CHECK(velri_program_prepare(ctx, m_part, &opts, &prog_bad) == VELRI_RC_ERR_INVALID,
          "partial int_buffers rejected with INVALID");
    CHECK_RC(velri_model_destroy(m_part), ctx, "destroy partial model");
    remove(p_part);

    /* 3. Out-of-bounds int_buffers must fail velri_program_prepare with VELRI_RC_ERR_INVALID. */
    const char *p_oob = "/tmp/velri_test_qwen4_intbuf_oob.vtq";
    build_model_a_vtq_intbuf(p_oob, 2);
    velri_model *m_oob = nullptr;
    CHECK_RC(velri_model_load_file(ctx, p_oob, &m_oob), ctx, "load oob int_buffers");
    CHECK(velri_program_prepare(ctx, m_oob, &opts, &prog_bad) == VELRI_RC_ERR_INVALID,
          "out-of-bounds int_buffers rejected with INVALID");
    CHECK_RC(velri_model_destroy(m_oob), ctx, "destroy oob model");
    remove(p_oob);

    /* 4. Hybrid CONV1D tap caps (> 16) rejected by validate_desc. */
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
    printf("  [PASS] VTQ partial/OOB int_buffers & CONV1D tap-cap validation rejected cleanly\n");
}

int main(void) {
    printf("=== Velri Qwen4 Composable Blocks & Official PyTorch Parity Suite ===\n");
    velri_ctx *ctx = nullptr;
    CHECK_RC(velri_ctx_create(nullptr, &ctx), nullptr, "ctx_create");
    char gpu_backend[32] = {0};
    const bool gpu = find_gpu_backend(ctx, gpu_backend);

    const char *cpu_json = "{\"model\":{\"store\":\"ram:0\",\"compute\":\"cpu:0\"}}";
    char gpu_json[128] = {0};
    if (gpu) {
        snprintf(gpu_json, sizeof(gpu_json),
                 "{\"model\":{\"store\":\"vram:0\",\"compute\":\"%s:0\"}}", gpu_backend);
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
        char hybrid_json[256];
        snprintf(hybrid_json, sizeof(hybrid_json),
                 "{\"model\":{\"store\":\"vram:0\",\"compute\":\"%s:0\","
                 "\"hidden-layers\":{\"3\":{\"moe\":{\"routed-experts\":"
                 "{\"store\":\"ram:0\",\"compute\":\"cpu:0\"}}}}}}",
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

    /* 3. Model A `.vtq` v2 Containers (BF16+aux_int8 & Trellis-MoE+aux_int8 on disk & RAM/VRAM) */
    const char *vtq_bf16_path = "/tmp/velri_test_qwen4_bf16.vtq";
    const char *vtq_trel_path = "/tmp/velri_test_qwen4_trellis.vtq";
    build_model_a_vtq(vtq_bf16_path, false);
    run_vtq_model_a_test(ctx, vtq_bf16_path, false, gpu ? gpu_backend : nullptr);
    remove(vtq_bf16_path);

    build_model_a_vtq(vtq_trel_path, true);
    run_vtq_model_a_test(ctx, vtq_trel_path, true, gpu ? gpu_backend : nullptr);
    remove(vtq_trel_path);

    /* 4. VL config, authoritative int_buffers override/rejection, and CONV1D tap caps. */
    run_vtq_intbuf_and_validation_tests(ctx);

    CHECK_RC(velri_ctx_destroy(ctx), nullptr, "ctx_destroy");
    printf("=== All Qwen4 Parity & Container Tests PASSED! ===\n");
    return 0;
}
