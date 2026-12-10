#include "formats/exl3/exl3_internal.h"
#include "platform/os.h"
#include "velri/velri.h"

#include <velri_lib/velri_lib.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t g_rng = UINT64_C(0x9E3779B97F4A7C15);

static uint32_t rng_u32(void) {
    uint64_t x = g_rng;
    x ^= x >> 12U;
    x ^= x << 25U;
    x ^= x >> 27U;
    g_rng = x;
    return (uint32_t)((x * UINT64_C(2685821657736338717)) >> 32U);
}

static float rng_f32(float scale) {
    return (((float)(rng_u32() & 0xFFFFU) / 32767.5f) - 1.0f) * scale;
}

static void fill_random_exl3_matrix(uint16_t *trellis, size_t trellis_u16, uint16_t *suh,
                                    uint32_t in_dim, uint16_t *svh, uint32_t out_dim) {
    for (size_t i = 0U; i < trellis_u16; ++i) {
        trellis[i] = (uint16_t)(rng_u32() & 0xFFFFU);
    }
    for (uint32_t i = 0U; i < in_dim; ++i) {
        float s = ((rng_u32() & 1U) ? 1.0f : -1.0f) * (0.5f + 0.5f * ((float)(rng_u32() & 255U) / 255.0f));
        suh[i] = velri_f32_to_f16(s);
    }
    for (uint32_t i = 0U; i < out_dim; ++i) {
        float s = ((rng_u32() & 1U) ? 1.0f : -1.0f) * (0.5f + 0.5f * ((float)(rng_u32() & 255U) / 255.0f));
        svh[i] = velri_f32_to_f16(s);
    }
}

static void ref_dense_matmul(const float *x, size_t rows, const float *w_nk, const float *bias,
                             float *y, uint32_t in_dim, uint32_t out_dim) {
    for (size_t r = 0U; r < rows; ++r) {
        const float *xr = x + r * in_dim;
        float *yr = y + r * out_dim;
        for (uint32_t n = 0U; n < out_dim; ++n) {
            const float *wn = w_nk + (size_t)n * in_dim;
            double acc = bias ? (double)bias[n] : 0.0;
            for (uint32_t k = 0U; k < in_dim; ++k) {
                acc += (double)xr[k] * (double)wn[k];
            }
            yr[n] = (float)acc;
        }
    }
}

static float max_abs_diff(const float *a, const float *b, size_t n) {
    float md = 0.0f;
    for (size_t i = 0U; i < n; ++i) {
        float d = fabsf(a[i] - b[i]);
        if (d > md) md = d;
    }
    return md;
}

static float rel_l2_err(const float *a, const float *b, size_t n) {
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0U; i < n; ++i) {
        double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    return (den > 1e-12) ? (float)sqrt(num / den) : (float)sqrt(num);
}

#define CHECK(cond, ...)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);                                 \
            fprintf(stderr, __VA_ARGS__);                                                          \
            fprintf(stderr, "\n");                                                                 \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)

static velri_status test_query_single_dev(velri_model_builder *mb, bool is_gather, bool is_tied,
                                          void *user, velri_format_weight_consumers *out) {
    (void)mb;
    (void)is_tied;
    uint32_t dev = *(const uint32_t *)user;
    memset(out, 0, sizeof(*out));
    if (dev >= 64U) {
        out->force_fallback = true;
    } else if (is_gather) {
        out->gather_consumers = UINT64_C(1) << dev;
    } else {
        out->linear_consumers = UINT64_C(1) << dev;
    }
    return VELRI_OK;
}

/* Helper: register EXL3 ext ops on a standalone `velri_context` via the format vtable. */
static void register_exl3_on_context(velri_context *vl_ctx) {
    velri_ext_op_id tmp = VELRI_EXT_OP_INVALID_ID;
    if (velri_context_find_ext_op(vl_ctx, VELRI_EXL3_LINEAR_EXT_OP_NAME, &tmp) == VELRI_OK) {
        return;
    }
    uint32_t dev = 0U;
    velri_format_reader dummy;
    memset(&dummy, 0, sizeof(dummy));
    dummy.num_linears = 1U;
    velri_graph *g = nullptr;
    velri_manifest man;
    velri_manifest_init(&man);
    velri_model_builder *mb = nullptr;
    CHECK(velri_graph_create(&g) == VELRI_OK, "g create");
    CHECK(velri_mb_create(g, &man, dev, dev, nullptr, nullptr, &mb) == VELRI_OK, "mb create");
    velri_format_attach_opts aopts = {
        .disabled_provider_mask = 0U,
        .query_consumers = test_query_single_dev,
        .query_consumers_user = &dev,
    };
    velri_format_builder_ctx bctx;
    memset(&bctx, 0, sizeof(bctx));
    CHECK(velri_exl3_attach_builder(&dummy, vl_ctx, mb, &aopts, &bctx) == VELRI_RC_OK,
          "attach_builder");
    velri_mb_destroy(mb);
    velri_manifest_destroy(&man);
    velri_graph_destroy(g);
}

/* ---- Test 1: All 11 bitrates x 3 codebooks across ALL devices (CPU + GPU, T=1 split-K & T=20 CoopMat) ---- */
static void test_all_bitrates_cpu_and_devices(velri_context *vl_ctx) {
    static const uint32_t k_k2_list[] = {2U, 3U, 4U, 5U, 6U, 7U, 8U, 10U, 12U, 14U, 16U};
    const uint32_t in_dim = 512U;
    const uint32_t out_dim = 384U; /* Non-multiple of 256 -> exercises k4_wide tail WG too! */
    const uint32_t max_t = 20U;

    float *x = (float *)malloc((size_t)max_t * in_dim * sizeof(float));
    float *bias = (float *)malloc((size_t)out_dim * sizeof(float));
    float *w_ref = (float *)malloc((size_t)out_dim * in_dim * sizeof(float));
    float *y_ref = (float *)malloc((size_t)max_t * out_dim * sizeof(float));
    float *y_got = (float *)malloc((size_t)max_t * out_dim * sizeof(float));
    uint16_t *suh = (uint16_t *)malloc((size_t)in_dim * sizeof(uint16_t));
    uint16_t *svh = (uint16_t *)malloc((size_t)out_dim * sizeof(uint16_t));
    CHECK(x && bias && w_ref && y_ref && y_got && suh && svh, "oom");

    for (size_t i = 0U; i < (size_t)max_t * in_dim; ++i) x[i] = rng_f32(1.0f);
    for (uint32_t i = 0U; i < out_dim; ++i) bias[i] = rng_f32(0.5f);

    register_exl3_on_context(vl_ctx);
    velri_ext_op_id lin_id = VELRI_EXT_OP_INVALID_ID;
    CHECK(velri_context_find_ext_op(vl_ctx, VELRI_EXL3_LINEAR_EXT_OP_NAME, &lin_id) == VELRI_OK,
          "find exl3.linear");

    uint32_t ndev = velri_context_device_count(vl_ctx);
    float worst_rel_base = 0.0f;
    float worst_rel_dev[8] = {0};

    for (uint32_t cb = 0U; cb <= EXL3_CB_MUL1; ++cb) {
        for (size_t ki = 0U; ki < sizeof(k_k2_list) / sizeof(k_k2_list[0]); ++ki) {
            uint32_t k2 = k_k2_list[ki];
            if (!exl3_k2_is_valid(k2, cb)) {
                continue;
            }
            size_t tr_bytes = (size_t)(in_dim / 16U) * (size_t)(out_dim / 16U) * exl3_tile_bytes(k2);
            uint16_t *tr = (uint16_t *)malloc(tr_bytes);
            CHECK(tr != nullptr, "oom");
            fill_random_exl3_matrix(tr, tr_bytes / 2U, suh, in_dim, svh, out_dim);

            exl3_reconstruct_dense_f32(tr, suh, svh, in_dim, out_dim, k2, cb, w_ref);
            ref_dense_matmul(x, max_t, w_ref, bias, y_ref, in_dim, out_dim);

            /* Direct base ISA check (5 rows, 2 workers). */
            memset(y_got, 0, (size_t)5U * out_dim * sizeof(float));
            velri_exl3_cpu_linear_dispatch(0U, x, 5U, in_dim, tr, suh, svh, bias, y_got, out_dim,
                                           in_dim, out_dim, k2, cb, 0U, 2U);
            velri_exl3_cpu_linear_dispatch(0U, x, 5U, in_dim, tr, suh, svh, bias, y_got, out_dim,
                                           in_dim, out_dim, k2, cb, 1U, 2U);
            float rel = rel_l2_err(y_got, y_ref, (size_t)5U * out_dim);
            if (rel > worst_rel_base) worst_rel_base = rel;
            CHECK(rel < 1e-3f, "CPU base mismatch cb=%u k2=%u rel=%.6g", cb, k2, rel);

            /* Graph execution on EVERY non-llvmpipe device: T=1 decode (split-K!) & T=20 prefill (CoopMat!). */
            for (uint32_t d = 0U; d < ndev && d < 8U; ++d) {
                velri_device_caps caps;
                if (velri_context_device_caps(vl_ctx, d, &caps) != VELRI_OK) continue;
                if (strstr(caps.device_name, "llvmpipe") != nullptr) continue;

                velri_graph *g = nullptr;
                velri_builder *b = nullptr;
                CHECK(velri_graph_create(&g) == VELRI_OK, "g");
                CHECK(velri_b_create(g, d, d, &b) == VELRI_OK, "b");
                const size_t x_dims[2] = {max_t, in_dim};
                const size_t tr_dims[1] = {tr_bytes};
                const size_t su_dims[1] = {in_dim};
                const size_t sv_dims[1] = {out_dim};
                const size_t y_dims[2] = {max_t, out_dim};
                velri_tensor tx = velri_b_input(b, VELRI_DTYPE_F32, 2U, x_dims);
                velri_tensor ttr = velri_b_weight(b, 1U, VELRI_DTYPE_U8, 1U, tr_dims);
                velri_tensor tsu = velri_b_weight(b, 2U, VELRI_DTYPE_F16, 1U, su_dims);
                velri_tensor tsv = velri_b_weight(b, 3U, VELRI_DTYPE_F16, 1U, sv_dims);
                velri_tensor tb = velri_b_weight(b, 4U, VELRI_DTYPE_F32, 1U, sv_dims);
                velri_tensor ty = velri_b_output(b, VELRI_DTYPE_F32, 2U, y_dims);
                exl3_linear_op_params p = {
                    .in_dim = in_dim,
                    .out_dim = out_dim,
                    .k2 = k2,
                    .cb = cb,
                    .flags = EXL3_FLAG_HAS_BIAS,
                    .pad = 0U,
                };
                velri_tensor ins[5] = {tx, ttr, tsu, tsv, tb};
                (void)velri_b_custom_op(b, lin_id, ins, 5U, ty, &p, (uint32_t)sizeof(p), true);
                CHECK(velri_b_status(b) == VELRI_OK, "custom_op");
                velri_b_destroy(b);

                velri_plan *plan = nullptr;
                velri_plan_options popts = {.allow_host_fallback = false};
                CHECK(velri_plan_prepare(vl_ctx, g, &popts, &plan) == VELRI_OK,
                      "plan_prepare dev=%u cb=%u k2=%u", d, cb, k2);
                CHECK(velri_plan_bind_weight_host(plan, ttr.storage_id, tr, tr_bytes) == VELRI_OK,
                      "bind tr");
                CHECK(velri_plan_bind_weight_host(plan, tsu.storage_id, suh,
                                                  (size_t)in_dim * sizeof(uint16_t)) == VELRI_OK,
                      "bind suh");
                CHECK(velri_plan_bind_weight_host(plan, tsv.storage_id, svh,
                                                  (size_t)out_dim * sizeof(uint16_t)) == VELRI_OK,
                      "bind svh");
                CHECK(velri_plan_bind_weight_host(plan, tb.storage_id, bias,
                                                  (size_t)out_dim * sizeof(float)) == VELRI_OK,
                      "bind bias");

                velri_slot *slot = nullptr;
                CHECK(velri_slot_create(plan, &slot) == VELRI_OK, "slot");
                CHECK(velri_slot_bind_host(slot, tx.storage_id, x,
                                           (size_t)max_t * in_dim * sizeof(float)) == VELRI_OK,
                      "bind x");
                CHECK(velri_slot_bind_host(slot, ty.storage_id, y_got,
                                           (size_t)max_t * out_dim * sizeof(float)) == VELRI_OK,
                      "bind y");

                /* 1) T=1 decode (split-K + wide/narrow mul1 or fp). */
                memset(y_got, 0, (size_t)max_t * out_dim * sizeof(float));
                velri_step_params sp1 = {.seq_len_override = 1U, .has_seq_len = true};
                CHECK(velri_slot_run(slot, &sp1, nullptr) == VELRI_OK,
                      "run T=1 dev=%u cb=%u k2=%u", d, cb, k2);
                float rel1 = rel_l2_err(y_got, y_ref, out_dim);
                if (rel1 > worst_rel_dev[d]) worst_rel_dev[d] = rel1;
                CHECK(rel1 < 2e-3f, "dev=%u T=1 mismatch cb=%u k2=%u rel=%.6g", d, cb, k2, rel1);

                /* 2) T=20 prefill (CoopMat F16 on GPU, 4-row tiled SIMD on CPU). */
                memset(y_got, 0, (size_t)max_t * out_dim * sizeof(float));
                velri_step_params sp20 = {.seq_len_override = max_t, .has_seq_len = true};
                CHECK(velri_slot_run(slot, &sp20, nullptr) == VELRI_OK,
                      "run T=20 dev=%u cb=%u k2=%u", d, cb, k2);
                float rel20 = rel_l2_err(y_got, y_ref, (size_t)max_t * out_dim);
                if (rel20 > worst_rel_dev[d]) worst_rel_dev[d] = rel20;
                CHECK(rel20 < 3e-3f, "dev=%u T=20 mismatch cb=%u k2=%u rel=%.6g", d, cb, k2, rel20);

                velri_slot_destroy(slot);
                velri_plan_destroy(plan);
                velri_graph_destroy(g);
            }
            free(tr);
        }
    }
    printf("  [PASS] All 11 bitrates x 3 codebooks (27 combos) base CPU vs exact ref: worst_rel=%.3e\n",
           worst_rel_base);
    for (uint32_t d = 0U; d < ndev && d < 8U; ++d) {
        velri_device_caps caps;
        if (velri_context_device_caps(vl_ctx, d, &caps) != VELRI_OK) continue;
        if (strstr(caps.device_name, "llvmpipe") != nullptr) continue;
        printf("  [PASS] All 27 bitrate/codebook combos (T=1 split-K + T=20 CoopMat, N=384) on dev=%u (%s): worst_rel=%.3e\n",
               d, caps.device_name, worst_rel_dev[d]);
    }

    free(x);
    free(bias);
    free(w_ref);
    free(y_ref);
    free(y_got);
    free(suh);
    free(svh);
}

/* ---- Minimal Safetensors Writer for Synthetic EXL3 HF Directories ---- */

typedef struct {
    char name[128];
    const char *dtype_str;
    uint32_t rank;
    size_t dims[4];
    const void *data;
    size_t bytes;
} st_write_item;

static void write_safetensors_file_ex(const char *path, const char *meta_json_or_null,
                                      const st_write_item *items, size_t count) {
    /* Build JSON header in memory. */
    size_t jcap = 65536U;
    char *json = (char *)malloc(jcap);
    CHECK(json != nullptr, "oom");
    size_t jpos = 0U;
    json[jpos++] = '{';
    bool need_comma = false;
    if (meta_json_or_null && meta_json_or_null[0] != '\0') {
        jpos += (size_t)snprintf(json + jpos, jcap - jpos, "\"__metadata__\":%s",
                                 meta_json_or_null);
        need_comma = true;
    }

    size_t data_off = 0U;
    for (size_t i = 0U; i < count; ++i) {
        /* 16-byte align each tensor start inside safetensors payload. */
        data_off = (data_off + 15U) & ~(size_t)15U;
        size_t end_off = data_off + items[i].bytes;
        if (jpos + 512U > jcap) {
            jcap *= 2U;
            json = (char *)realloc(json, jcap);
            CHECK(json != nullptr, "oom");
        }
        jpos += (size_t)snprintf(json + jpos, jcap - jpos, "%s\"%s\":{\"dtype\":\"%s\",\"shape\":[",
                                 (need_comma ? "," : ""), items[i].name, items[i].dtype_str);
        need_comma = true;
        for (uint32_t d = 0U; d < items[i].rank; ++d) {
            jpos += (size_t)snprintf(json + jpos, jcap - jpos, "%s%zu", (d > 0U ? "," : ""),
                                     items[i].dims[d]);
        }
        jpos += (size_t)snprintf(json + jpos, jcap - jpos, "],\"data_offsets\":[%zu,%zu]}",
                                 data_off, end_off);
        data_off = end_off;
    }
    json[jpos++] = '}';
    /* Pad JSON header with spaces so `8 + header_len` is 16-byte aligned. */
    while (((8U + jpos) & 15U) != 0U) {
        if (jpos + 2U > jcap) {
            jcap *= 2U;
            json = (char *)realloc(json, jcap);
            CHECK(json != nullptr, "oom");
        }
        json[jpos++] = ' ';
    }

    FILE *f = fopen(path, "wb");
    CHECK(f != nullptr, "failed creating %s", path);
    uint8_t hlen_le[8];
    uint64_t hv = (uint64_t)jpos;
    for (uint32_t b = 0U; b < 8U; ++b) hlen_le[b] = (uint8_t)((hv >> (b * 8U)) & 0xFFU);
    CHECK(fwrite(hlen_le, 1U, 8U, f) == 8U, "write hlen");
    CHECK(fwrite(json, 1U, jpos, f) == jpos, "write json");

    size_t cur = 0U;
    uint8_t zeros[16] = {0};
    for (size_t i = 0U; i < count; ++i) {
        size_t aligned = (cur + 15U) & ~(size_t)15U;
        if (aligned > cur) {
            CHECK(fwrite(zeros, 1U, aligned - cur, f) == aligned - cur, "write pad");
            cur = aligned;
        }
        if (items[i].bytes > 0U) {
            CHECK(fwrite(items[i].data, 1U, items[i].bytes, f) == items[i].bytes, "write data");
            cur += items[i].bytes;
        }
    }
    fclose(f);
    free(json);
}

static void write_safetensors_file(const char *path, const st_write_item *items, size_t count) {
    write_safetensors_file_ex(path, nullptr, items, count);
}

static void write_text_file(const char *path, const char *text) {
    FILE *f = fopen(path, "wb");
    CHECK(f != nullptr, "failed creating %s", path);
    size_t n = strlen(text);
    CHECK(fwrite(text, 1U, n, f) == n, "write text");
    fclose(f);
}

/* ---- Test 2: Full E2E HuggingFace EXL3 Llama directory (CPU vs Vulkan vs Pure-MatOp Fallback) ---- */
static void test_e2e_hf_exl3_llama(void) {
    const char *dir = "/tmp/velri_test_exl3_llama";
    CHECK(velri_sys_mkdir(dir), "mkdir llama");

    const uint32_t vocab = 128U;
    const uint32_t hidden = 128U;
    const uint32_t inter = 256U;
    const uint32_t n_heads = 2U;
    const uint32_t head_dim = 64U;

    const char *cfg_json =
        "{\n"
        "  \"model_type\": \"llama\",\n"
        "  \"vocab_size\": 128,\n"
        "  \"hidden_size\": 128,\n"
        "  \"intermediate_size\": 256,\n"
        "  \"num_hidden_layers\": 1,\n"
        "  \"num_attention_heads\": 2,\n"
        "  \"num_key_value_heads\": 2,\n"
        "  \"head_dim\": 64,\n"
        "  \"max_position_embeddings\": 64,\n"
        "  \"rms_norm_eps\": 1e-5,\n"
        "  \"rope_theta\": 10000.0,\n"
        "  \"hidden_act\": \"silu\",\n"
        "  \"tie_word_embeddings\": false,\n"
        "  \"quantization_config\": {\"quant_method\": \"exl3\", \"bits\": 3.5}\n"
        "}\n";
    char cfg_path[256];
    char st_path[256];
    snprintf(cfg_path, sizeof(cfg_path), "%s/config.json", dir);
    snprintf(st_path, sizeof(st_path), "%s/model.safetensors", dir);
    write_text_file(cfg_path, cfg_json);

    /* Allocate dense + EXL3 weights (mix mul1 3.5bpw, mul1 4bpw, mcg 3bpw, 3inst 4bpw, and legacy su/sv!). */
    float *embed = (float *)malloc((size_t)vocab * hidden * sizeof(float));
    float *n_in = (float *)malloc((size_t)hidden * sizeof(float));
    float *n_post = (float *)malloc((size_t)hidden * sizeof(float));
    float *n_final = (float *)malloc((size_t)hidden * sizeof(float));
    CHECK(embed && n_in && n_post && n_final, "oom");
    for (size_t i = 0U; i < (size_t)vocab * hidden; ++i) embed[i] = rng_f32(0.3f);
    for (uint32_t i = 0U; i < hidden; ++i) {
        n_in[i] = 1.0f;
        n_post[i] = 1.0f;
        n_final[i] = 1.0f;
    }

    typedef struct {
        const char *base;
        uint32_t in_d;
        uint32_t out_d;
        uint32_t k2;
        uint32_t cb;
        bool use_legacy_bf;
    } proj_spec;
    static const proj_spec k_projs[] = {
        {"model.layers.0.self_attn.q_proj", hidden, hidden, 7U, EXL3_CB_MUL1, false},  /* 3.5 bpw mul1 */
        {"model.layers.0.self_attn.k_proj", hidden, hidden, 8U, EXL3_CB_MUL1, false},  /* 4.0 bpw mul1 */
        {"model.layers.0.self_attn.v_proj", hidden, hidden, 6U, EXL3_CB_MCG, false},   /* 3.0 bpw mcg */
        {"model.layers.0.self_attn.o_proj", hidden, hidden, 8U, EXL3_CB_3INST, true},  /* 4.0 bpw 3inst + legacy su/sv */
        {"model.layers.0.mlp.gate_proj", hidden, inter, 7U, EXL3_CB_MUL1, false},      /* 3.5 bpw mul1 */
        {"model.layers.0.mlp.up_proj", hidden, inter, 6U, EXL3_CB_MUL1, false},        /* 3.0 bpw mul1 */
        {"model.layers.0.mlp.down_proj", inter, hidden, 8U, EXL3_CB_MUL1, false},      /* 4.0 bpw mul1 */
        {"lm_head", hidden, vocab, 8U, EXL3_CB_MUL1, false},                           /* 4.0 bpw mul1 */
    };
    (void)n_heads;
    (void)head_dim;

    const size_t n_projs = sizeof(k_projs) / sizeof(k_projs[0]);
    uint16_t *tr_bufs[8] = {0};
    uint16_t *su_bufs[8] = {0};
    uint16_t *sv_bufs[8] = {0};
    uint32_t marker_mul1 = EXL3_MUL1_MULT;
    uint32_t marker_mcg = EXL3_MCG_MULT;

    st_write_item items[64];
    size_t ni = 0U;

    items[ni++] = (st_write_item){
        .name = "model.embed_tokens.weight",
        .dtype_str = "F32",
        .rank = 2U,
        .dims = {vocab, hidden},
        .data = embed,
        .bytes = (size_t)vocab * hidden * sizeof(float),
    };
    items[ni++] = (st_write_item){
        .name = "model.layers.0.input_layernorm.weight",
        .dtype_str = "F32",
        .rank = 1U,
        .dims = {hidden},
        .data = n_in,
        .bytes = (size_t)hidden * sizeof(float),
    };
    items[ni++] = (st_write_item){
        .name = "model.layers.0.post_attention_layernorm.weight",
        .dtype_str = "F32",
        .rank = 1U,
        .dims = {hidden},
        .data = n_post,
        .bytes = (size_t)hidden * sizeof(float),
    };
    items[ni++] = (st_write_item){
        .name = "model.norm.weight",
        .dtype_str = "F32",
        .rank = 1U,
        .dims = {hidden},
        .data = n_final,
        .bytes = (size_t)hidden * sizeof(float),
    };

    for (size_t i = 0U; i < n_projs; ++i) {
        const proj_spec *ps = &k_projs[i];
        size_t tr_bytes =
            (size_t)(ps->in_d / 16U) * (size_t)(ps->out_d / 16U) * exl3_tile_bytes(ps->k2);
        tr_bufs[i] = (uint16_t *)malloc(tr_bytes);
        su_bufs[i] = (uint16_t *)malloc((size_t)ps->in_d * sizeof(uint16_t));
        sv_bufs[i] = (uint16_t *)malloc((size_t)ps->out_d * sizeof(uint16_t));
        CHECK(tr_bufs[i] && su_bufs[i] && sv_bufs[i], "oom");
        fill_random_exl3_matrix(tr_bufs[i], tr_bytes / 2U, su_bufs[i], ps->in_d, sv_bufs[i],
                                ps->out_d);

        st_write_item *t = &items[ni++];
        memset(t, 0, sizeof(*t));
        snprintf(t->name, sizeof(t->name), "%s.trellis", ps->base);
        t->dtype_str = "I16";
        t->rank = 3U;
        t->dims[0] = ps->in_d / 16U;
        t->dims[1] = ps->out_d / 16U;
        t->dims[2] = exl3_tile_u16_count(ps->k2);
        t->data = tr_bufs[i];
        t->bytes = tr_bytes;

        if (ps->use_legacy_bf) {
            /* Write packed I16 bitfields `.su` / `.sv` to test legacy unpacking! */
            for (uint32_t j = 0U; j < ps->in_d / 16U; ++j) su_bufs[i][j] = (uint16_t)rng_u32();
            for (uint32_t j = 0U; j < ps->out_d / 16U; ++j) sv_bufs[i][j] = (uint16_t)rng_u32();
            st_write_item *su = &items[ni++];
            memset(su, 0, sizeof(*su));
            snprintf(su->name, sizeof(su->name), "%s.su", ps->base);
            su->dtype_str = "I16";
            su->rank = 1U;
            su->dims[0] = ps->in_d / 16U;
            su->data = su_bufs[i];
            su->bytes = (size_t)(ps->in_d / 16U) * sizeof(uint16_t);

            st_write_item *sv = &items[ni++];
            memset(sv, 0, sizeof(*sv));
            snprintf(sv->name, sizeof(sv->name), "%s.sv", ps->base);
            sv->dtype_str = "I16";
            sv->rank = 1U;
            sv->dims[0] = ps->out_d / 16U;
            sv->data = sv_bufs[i];
            sv->bytes = (size_t)(ps->out_d / 16U) * sizeof(uint16_t);
        } else {
            st_write_item *su = &items[ni++];
            memset(su, 0, sizeof(*su));
            snprintf(su->name, sizeof(su->name), "%s.suh", ps->base);
            su->dtype_str = "F16";
            su->rank = 1U;
            su->dims[0] = ps->in_d;
            su->data = su_bufs[i];
            su->bytes = (size_t)ps->in_d * sizeof(uint16_t);

            st_write_item *sv = &items[ni++];
            memset(sv, 0, sizeof(*sv));
            snprintf(sv->name, sizeof(sv->name), "%s.svh", ps->base);
            sv->dtype_str = "F16";
            sv->rank = 1U;
            sv->dims[0] = ps->out_d;
            sv->data = sv_bufs[i];
            sv->bytes = (size_t)ps->out_d * sizeof(uint16_t);
        }

        if (ps->cb == EXL3_CB_MUL1) {
            st_write_item *m = &items[ni++];
            memset(m, 0, sizeof(*m));
            snprintf(m->name, sizeof(m->name), "%s.mul1", ps->base);
            m->dtype_str = "U32";
            m->rank = 1U;
            m->dims[0] = 1U;
            m->data = &marker_mul1;
            m->bytes = sizeof(marker_mul1);
        } else if (ps->cb == EXL3_CB_MCG) {
            st_write_item *m = &items[ni++];
            memset(m, 0, sizeof(*m));
            snprintf(m->name, sizeof(m->name), "%s.mcg", ps->base);
            m->dtype_str = "U32";
            m->rank = 1U;
            m->dims[0] = 1U;
            m->data = &marker_mcg;
            m->bytes = sizeof(marker_mcg);
        }
    }

    write_safetensors_file(st_path, items, ni);

    /* Load through public `velri_model_load_file(ctx, dir, &model)`! */
    velri_ctx *ctx = nullptr;
    CHECK(velri_ctx_create(nullptr, &ctx) == VELRI_RC_OK, "ctx create");

    velri_model *model = nullptr;
    velri_rc rc = velri_model_load_file(ctx, dir, &model);
    CHECK(rc == VELRI_RC_OK, "velri_model_load_file(exl3_dir) failed: %s",
          velri_ctx_last_error(ctx));

    /* Run 20-token prefill (exercises CoopMat F16 path!) + 3 decode steps on EVERY device! */
    const int32_t prompt[20] = {1, 5, 9, 12, 3, 7, 15, 22, 4, 8, 2, 11, 19, 6, 14, 25, 30, 17, 10, 13};
    const int32_t dec_toks[3] = {21, 33, 44};

    uint32_t ndev = velri_ctx_device_count(ctx);
    if (ndev == 0U) {
        printf("  [SKIP] E2E HF EXL3 Llama (0 compute backends compiled)\n");
    }

    float ref_prefill[128] = {0};
    float ref_decode[128] = {0};
    bool have_ref = false;

    for (uint32_t d = 0U; d < ndev; ++d) {
        velri_device_info di;
        CHECK(velri_ctx_device_info(ctx, d, &di) == VELRI_RC_OK, "dev info");
        if (strstr(di.device_name, "llvmpipe") != nullptr) {
            continue;
        }
        char pjson[256];
        int plen = snprintf(
            pjson, sizeof(pjson),
            "{\"model\":{\"store\":\"%s:%u\",\"compute\":\"%s:%u\"}}",
            di.is_host_memory ? "ram" : "vram", di.local_index, di.backend_name, di.local_index);
        CHECK(plen > 0 && (size_t)plen < sizeof(pjson), "pjson format");

        velri_program_options popts = {
            .max_ctx = 64U,
            .prefill_chunk_size = 32U,
            .placement_json = pjson,
            .placement_json_len = (size_t)plen,
        };

        velri_program *prog = nullptr;
        rc = velri_program_prepare(ctx, model, &popts, &prog);
        CHECK(rc == VELRI_RC_OK, "program_prepare dev=%u (%s) failed: %s", d, di.device_name,
              velri_ctx_last_error(ctx));

        velri_session *sess = nullptr;
        CHECK(velri_session_create(prog, nullptr, &sess) == VELRI_RC_OK, "session_create");

        velri_step_result res_pre;
        velri_step_result res_dec;
        memset(&res_pre, 0, sizeof(res_pre));
        memset(&res_dec, 0, sizeof(res_dec));
        CHECK(velri_session_step(sess, prompt, 20U, nullptr, nullptr, &res_pre) == VELRI_RC_OK,
              "prefill dev=%u failed: %s", d, velri_ctx_last_error(ctx));
        CHECK(res_pre.logits != nullptr && res_pre.vocab_size == vocab, "prefill logits");
        float logits_pre[128] = {0};
        memcpy(logits_pre, res_pre.logits, vocab * sizeof(float));

        for (size_t s = 0U; s < 3U; ++s) {
            CHECK(velri_session_step(sess, &dec_toks[s], 1U, nullptr, nullptr, &res_dec) ==
                      VELRI_RC_OK,
                  "decode dev=%u failed: %s", d, velri_ctx_last_error(ctx));
        }
        CHECK(res_dec.logits != nullptr && res_dec.vocab_size == vocab, "decode logits");
        CHECK(res_dec.last_step_allocs == 0ULL, "expected 0 hot-path allocs on dev=%u", d);
        float logits_dec[128] = {0};
        memcpy(logits_dec, res_dec.logits, vocab * sizeof(float));

        if (!have_ref) {
            memcpy(ref_prefill, logits_pre, sizeof(ref_prefill));
            memcpy(ref_decode, logits_dec, sizeof(ref_decode));
            have_ref = true;
            printf("  [PASS] E2E HF EXL3 Llama on dev=%u (%s) [ref baseline, 0 allocs]\n", d,
                   di.device_name);
        } else {
            float pre_rel = rel_l2_err(logits_pre, ref_prefill, vocab);
            float dec_rel = rel_l2_err(logits_dec, ref_decode, vocab);
            float dec_max = max_abs_diff(logits_dec, ref_decode, vocab);
            printf("  [PASS] E2E HF EXL3 Llama on dev=%u (%s): prefill_rel=%.3e decode_rel=%.3e max=%.3e\n",
                   d, di.device_name, pre_rel, dec_rel, dec_max);
            CHECK(pre_rel < 5e-3f, "prefill parity fail dev=%u pre_rel=%g", d, pre_rel);
            CHECK(dec_rel < 5e-3f, "decode parity fail dev=%u dec_rel=%g", d, dec_rel);
        }

        velri_session_destroy(sess);
        velri_program_destroy(prog);
    }

    velri_model_destroy(model);
    velri_ctx_destroy(ctx);

    for (size_t i = 0U; i < n_projs; ++i) {
        free(tr_bufs[i]);
        free(su_bufs[i]);
        free(sv_bufs[i]);
    }
    free(embed);
    free(n_in);
    free(n_post);
    free(n_final);
}

/* ---- Test 3: MoE EXL3 parity (CPU vs Vulkan GPU, reduce_sum=0/1, mixed bitrates & codebooks) ---- */
static void test_moe_exl3_parity(velri_context *vl_ctx) {
    const uint32_t num_experts = 4U;
    const uint32_t in_dim = 256U;
    const uint32_t out_dim = 128U;
    const uint32_t active_t = 2U;
    const uint32_t r_count = 2U;

    const uint32_t k2_e[4] = {7U, 8U, 6U, 8U};
    const uint32_t cb_e[4] = {EXL3_CB_MUL1, EXL3_CB_MUL1, EXL3_CB_MCG, EXL3_CB_3INST};

    exl3_moe_expert_meta meta[4];
    size_t total_tr = 0U;
    for (uint32_t e = 0U; e < num_experts; ++e) {
        meta[e].trellis_byte_off = (uint64_t)total_tr;
        meta[e].k2 = k2_e[e];
        meta[e].cb = cb_e[e];
        size_t eb = (size_t)(in_dim / 16U) * (size_t)(out_dim / 16U) * exl3_tile_bytes(k2_e[e]);
        total_tr += (eb + 15U) & ~(size_t)15U;
    }

    uint8_t *tr_stack = (uint8_t *)calloc(1U, total_tr);
    uint16_t *suh_stack = (uint16_t *)malloc((size_t)num_experts * in_dim * sizeof(uint16_t));
    uint16_t *svh_stack = (uint16_t *)malloc((size_t)num_experts * out_dim * sizeof(uint16_t));
    float *w_ref = (float *)malloc((size_t)num_experts * out_dim * in_dim * sizeof(float));
    CHECK(tr_stack && suh_stack && svh_stack && w_ref, "oom");

    for (uint32_t e = 0U; e < num_experts; ++e) {
        size_t eb = (size_t)(in_dim / 16U) * (size_t)(out_dim / 16U) * exl3_tile_bytes(k2_e[e]);
        uint16_t *tr_e = (uint16_t *)(tr_stack + meta[e].trellis_byte_off);
        uint16_t *su_e = suh_stack + (size_t)e * in_dim;
        uint16_t *sv_e = svh_stack + (size_t)e * out_dim;
        fill_random_exl3_matrix(tr_e, eb / 2U, su_e, in_dim, sv_e, out_dim);
        exl3_reconstruct_dense_f32(tr_e, su_e, sv_e, in_dim, out_dim, k2_e[e], cb_e[e],
                                   w_ref + (size_t)e * out_dim * in_dim);
    }

    float x[2 * 256];
    for (size_t i = 0U; i < sizeof(x) / sizeof(x[0]); ++i) x[i] = rng_f32(1.0f);
    int32_t ids[4] = {0, 2, 1, 3};
    float wts[4] = {0.65f, 0.35f, 0.25f, 0.75f};

    float y_ref_red[2 * 128] = {0};
    float y_cpu_red[2 * 128] = {0};
    for (uint32_t t = 0U; t < active_t; ++t) {
        for (uint32_t r = 0U; r < r_count; ++r) {
            uint32_t e = (uint32_t)ids[t * r_count + r];
            float w = wts[t * r_count + r];
            float tmp[128] = {0};
            ref_dense_matmul(x + (size_t)t * in_dim, 1U, w_ref + (size_t)e * out_dim * in_dim,
                             nullptr, tmp, in_dim, out_dim);
            for (uint32_t c = 0U; c < out_dim; ++c) {
                y_ref_red[t * out_dim + c] += tmp[c] * w;
            }
        }
    }

    velri_exl3_cpu_moe_dispatch(0U, x, ids, wts, tr_stack, suh_stack, svh_stack, meta, y_cpu_red,
                                active_t, r_count, num_experts, in_dim, out_dim, in_dim, 0U,
                                r_count, r_count, out_dim, 0U,
                                EXL3_FLAG_REDUCE_SUM | EXL3_FLAG_HAS_WEIGHTS, 0U, 2U);
    velri_exl3_cpu_moe_dispatch(0U, x, ids, wts, tr_stack, suh_stack, svh_stack, meta, y_cpu_red,
                                active_t, r_count, num_experts, in_dim, out_dim, in_dim, 0U,
                                r_count, r_count, out_dim, 0U,
                                EXL3_FLAG_REDUCE_SUM | EXL3_FLAG_HAS_WEIGHTS, 1U, 2U);

    float rel = rel_l2_err(y_cpu_red, y_ref_red, active_t * out_dim);
    printf("  [PASS] EXL3 MoE mixed-bitrate/mixed-codebook CPU reduce_sum parity: rel_l2=%.3e\n",
           rel);
    CHECK(rel < 1e-3f, "MoE CPU mismatch rel=%g", rel);

    /* Now run MoE graph on EVERY device (CPU + GPU) for both reduce_sum=1 (with OOB id!) & reduce_sum=0,
     * plus negative validate_bind check with corrupt offset! */
    velri_ext_op_id moe_id = VELRI_EXT_OP_INVALID_ID;
    CHECK(velri_context_find_ext_op(vl_ctx, VELRI_EXL3_MOE_EXT_OP_NAME, &moe_id) == VELRI_OK,
          "find exl3.moe_linear");

    const size_t scales_elems = (size_t)num_experts * ((size_t)in_dim + (size_t)out_dim);
    uint16_t *scales_stack = (uint16_t *)malloc(scales_elems * sizeof(uint16_t));
    CHECK(scales_stack != nullptr, "oom");
    memcpy(scales_stack, suh_stack, (size_t)num_experts * in_dim * sizeof(uint16_t));
    memcpy(scales_stack + (size_t)num_experts * in_dim, svh_stack,
           (size_t)num_experts * out_dim * sizeof(uint16_t));

    /* OOB expert id test: row 0 = {0, -1}, row 1 = {1, 99} */
    int32_t ids_oob[4] = {0, -1, 1, 99};
    float y_ref_oob[2 * 128] = {0};
    for (uint32_t t = 0U; t < active_t; ++t) {
        uint32_t e = (uint32_t)ids_oob[t * r_count + 0U];
        float w = wts[t * r_count + 0U];
        float tmp[128] = {0};
        ref_dense_matmul(x + (size_t)t * in_dim, 1U, w_ref + (size_t)e * out_dim * in_dim, nullptr,
                         tmp, in_dim, out_dim);
        for (uint32_t c = 0U; c < out_dim; ++c) y_ref_oob[t * out_dim + c] = tmp[c] * w;
    }

    uint32_t ndev = velri_context_device_count(vl_ctx);
    for (uint32_t d = 0U; d < ndev; ++d) {
        velri_device_caps caps;
        if (velri_context_device_caps(vl_ctx, d, &caps) != VELRI_OK) continue;
        if (strstr(caps.device_name, "llvmpipe") != nullptr) continue;

        /* Case A: reduce_sum = 1, mixed bitrates + codebooks + OOB expert ids */
        velri_graph *g = nullptr;
        velri_builder *b = nullptr;
        CHECK(velri_graph_create(&g) == VELRI_OK, "g");
        CHECK(velri_b_create(g, d, d, &b) == VELRI_OK, "b");
        const size_t x_dims[2] = {active_t, in_dim};
        const size_t id_dims[2] = {active_t, r_count};
        const size_t tr_dims[1] = {total_tr};
        const size_t sc_dims[1] = {scales_elems};
        const size_t mt_dims[1] = {sizeof(meta)};
        const size_t y_dims[2] = {active_t, out_dim};
        velri_tensor tx = velri_b_input(b, VELRI_DTYPE_F32, 2U, x_dims);
        velri_tensor tids = velri_b_input(b, VELRI_DTYPE_I32, 2U, id_dims);
        velri_tensor twts = velri_b_input(b, VELRI_DTYPE_F32, 2U, id_dims);
        velri_tensor ttr = velri_b_weight(b, 10U, VELRI_DTYPE_U8, 1U, tr_dims);
        velri_tensor tsc = velri_b_weight(b, 11U, VELRI_DTYPE_F16, 1U, sc_dims);
        velri_tensor tmt = velri_b_weight(b, 12U, VELRI_DTYPE_U8, 1U, mt_dims);
        velri_tensor ty = velri_b_output(b, VELRI_DTYPE_F32, 2U, y_dims);
        exl3_moe_op_params mp = {
            .num_experts = num_experts,
            .in_dim = in_dim,
            .out_dim = out_dim,
            .flags = EXL3_FLAG_REDUCE_SUM,
        };
        velri_tensor ins[6] = {tx, tids, twts, ttr, tsc, tmt};
        (void)velri_b_custom_op(b, moe_id, ins, 6U, ty, &mp, (uint32_t)sizeof(mp), true);
        CHECK(velri_b_status(b) == VELRI_OK, "moe custom_op");
        velri_b_destroy(b);

        velri_plan *plan = nullptr;
        velri_plan_options popts = {.allow_host_fallback = false};
        CHECK(velri_plan_prepare(vl_ctx, g, &popts, &plan) == VELRI_OK, "moe prepare dev=%u", d);
        CHECK(velri_plan_bind_weight_host(plan, ttr.storage_id, tr_stack, total_tr) == VELRI_OK,
              "bind tr");
        CHECK(velri_plan_bind_weight_host(plan, tsc.storage_id, scales_stack,
                                          scales_elems * sizeof(uint16_t)) == VELRI_OK,
              "bind sc");

        /* Negative validate_bind check: corrupt trellis_byte_off must be rejected! */
        exl3_moe_expert_meta bad_meta[4];
        memcpy(bad_meta, meta, sizeof(meta));
        bad_meta[3].trellis_byte_off = total_tr + 64U;
        CHECK(velri_plan_bind_weight_host(plan, tmt.storage_id, bad_meta, sizeof(bad_meta)) ==
                  VELRI_ERR_INVALID,
              "expected validate_bind rejection for corrupt meta on dev=%u", d);

        CHECK(velri_plan_bind_weight_host(plan, tmt.storage_id, meta, sizeof(meta)) == VELRI_OK,
              "bind meta");

        velri_slot *slot = nullptr;
        CHECK(velri_slot_create(plan, &slot) == VELRI_OK, "moe slot");
        float y_dev[2 * 128] = {0};
        CHECK(velri_slot_bind_host(slot, tx.storage_id, x, sizeof(x)) == VELRI_OK, "bind x");
        CHECK(velri_slot_bind_host(slot, tids.storage_id, ids, sizeof(ids)) == VELRI_OK, "bind ids");
        CHECK(velri_slot_bind_host(slot, twts.storage_id, wts, sizeof(wts)) == VELRI_OK, "bind wts");
        CHECK(velri_slot_bind_host(slot, ty.storage_id, y_dev, sizeof(y_dev)) == VELRI_OK, "bind y");

        CHECK(velri_slot_run(slot, nullptr, nullptr) == VELRI_OK, "moe run dev=%u", d);
        float rel_d = rel_l2_err(y_dev, y_ref_red, active_t * out_dim);
        CHECK(rel_d < 2e-3f, "MoE dev=%u mismatch rel=%g", d, rel_d);

        /* Re-run with OOB expert IDs (-1 and 99): must produce zero contributions cleanly! */
        CHECK(velri_slot_bind_host(slot, tids.storage_id, ids_oob, sizeof(ids_oob)) == VELRI_OK,
              "bind oob ids");
        memset(y_dev, 0, sizeof(y_dev));
        CHECK(velri_slot_run(slot, nullptr, nullptr) == VELRI_OK, "moe oob run dev=%u", d);
        float rel_oob = rel_l2_err(y_dev, y_ref_oob, active_t * out_dim);
        CHECK(rel_oob < 2e-3f, "MoE OOB dev=%u mismatch rel=%g", d, rel_oob);

        /* Case B: reduce_sum = 0 (unreduced [T, R, out_dim], exercises GPU split-K unreduced path) */
        {
            velri_graph *gu = nullptr;
            velri_builder *bu = nullptr;
            CHECK(velri_graph_create(&gu) == VELRI_OK, "gu");
            CHECK(velri_b_create(gu, d, d, &bu) == VELRI_OK, "bu");
            const size_t yu_dims[3] = {active_t, r_count, out_dim};
            velri_tensor ux = velri_b_input(bu, VELRI_DTYPE_F32, 2U, x_dims);
            velri_tensor uids = velri_b_input(bu, VELRI_DTYPE_I32, 2U, id_dims);
            velri_tensor utr = velri_b_weight(bu, 20U, VELRI_DTYPE_U8, 1U, tr_dims);
            velri_tensor usc = velri_b_weight(bu, 21U, VELRI_DTYPE_F16, 1U, sc_dims);
            velri_tensor umt = velri_b_weight(bu, 22U, VELRI_DTYPE_U8, 1U, mt_dims);
            velri_tensor uy = velri_b_output(bu, VELRI_DTYPE_F32, 3U, yu_dims);
            exl3_moe_op_params mpu = {
                .num_experts = num_experts,
                .in_dim = in_dim,
                .out_dim = out_dim,
                .flags = 0U,
            };
            velri_tensor uins[6] = {ux, uids, VELRI_TENSOR_NONE, utr, usc, umt};
            (void)velri_b_custom_op(bu, moe_id, uins, 6U, uy, &mpu, (uint32_t)sizeof(mpu), true);
            CHECK(velri_b_status(bu) == VELRI_OK, "moe unreduced custom_op");
            velri_b_destroy(bu);

            velri_plan *pu = nullptr;
            CHECK(velri_plan_prepare(vl_ctx, gu, &popts, &pu) == VELRI_OK, "moe unred prepare");
            CHECK(velri_plan_bind_weight_host(pu, utr.storage_id, tr_stack, total_tr) == VELRI_OK,
                  "bind utr");
            CHECK(velri_plan_bind_weight_host(pu, usc.storage_id, scales_stack,
                                              scales_elems * sizeof(uint16_t)) == VELRI_OK,
                  "bind usc");
            CHECK(velri_plan_bind_weight_host(pu, umt.storage_id, meta, sizeof(meta)) == VELRI_OK,
                  "bind umt");

            velri_slot *su = nullptr;
            CHECK(velri_slot_create(pu, &su) == VELRI_OK, "moe unred slot");
            float yu_dev[2 * 2 * 128] = {0};
            CHECK(velri_slot_bind_host(su, ux.storage_id, x, sizeof(x)) == VELRI_OK, "bind ux");
            CHECK(velri_slot_bind_host(su, uids.storage_id, ids, sizeof(ids)) == VELRI_OK,
                  "bind uids");
            CHECK(velri_slot_bind_host(su, uy.storage_id, yu_dev, sizeof(yu_dev)) == VELRI_OK,
                  "bind uy");
            CHECK(velri_slot_run(su, nullptr, nullptr) == VELRI_OK, "moe unred run dev=%u", d);

            float yu_ref[2 * 2 * 128] = {0};
            for (uint32_t t = 0U; t < active_t; ++t) {
                for (uint32_t r = 0U; r < r_count; ++r) {
                    uint32_t e = (uint32_t)ids[t * r_count + r];
                    ref_dense_matmul(x + (size_t)t * in_dim, 1U,
                                     w_ref + (size_t)e * out_dim * in_dim, nullptr,
                                     yu_ref + (size_t)(t * r_count + r) * out_dim, in_dim, out_dim);
                }
            }
            float rel_u = rel_l2_err(yu_dev, yu_ref, active_t * r_count * out_dim);
            CHECK(rel_u < 2e-3f, "MoE unreduced dev=%u mismatch rel=%g", d, rel_u);
            velri_slot_destroy(su);
            velri_plan_destroy(pu);
            velri_graph_destroy(gu);
        }

        printf("  [PASS] EXL3 MoE on dev=%u (%s): mixed_rel=%.3e oob_rel=%.3e unred+splitK=OK\n",
               d, caps.device_name, rel_d, rel_oob);

        velri_slot_destroy(slot);
        velri_plan_destroy(plan);
        velri_graph_destroy(g);
    }

    free(scales_stack);
    free(tr_stack);
    free(suh_stack);
    free(svh_stack);
    free(w_ref);
}

/* ---- Test 3b: MoE Prefill CoopMat (T=20 >= 8, multi-batch >16, k2=6/7/8/16, mcg/3inst, OOB),
 *               MoE atomic split_k==1 red_sum==1, and 3-way Wave-Disjoint Parallel EXL3 Linear ---- */
static void test_moe_prefill_and_wave_disjoint(velri_context *vl_ctx) {
    velri_ext_op_id moe_id = VELRI_EXT_OP_INVALID_ID;
    velri_ext_op_id lin_id = VELRI_EXT_OP_INVALID_ID;
    CHECK(velri_context_find_ext_op(vl_ctx, VELRI_EXL3_MOE_EXT_OP_NAME, &moe_id) == VELRI_OK,
          "find exl3.moe_linear");
    CHECK(velri_context_find_ext_op(vl_ctx, VELRI_EXL3_LINEAR_EXT_OP_NAME, &lin_id) == VELRI_OK,
          "find exl3.linear");

    const uint32_t num_experts = 6U;
    const uint32_t in_dim = 256U;
    const uint32_t out_dim = 128U;
    const uint32_t active_t = 20U;
    const uint32_t r_count = 3U;

    const uint32_t k2_e[6] = {6U, 7U, 8U, 16U, 6U, 8U};
    const uint32_t cb_e[6] = {EXL3_CB_MUL1, EXL3_CB_MUL1, EXL3_CB_MUL1,
                              EXL3_CB_MUL1, EXL3_CB_MCG,  EXL3_CB_3INST};

    exl3_moe_expert_meta meta[6];
    size_t total_tr = 0U;
    for (uint32_t e = 0U; e < num_experts; ++e) {
        meta[e].trellis_byte_off = (uint64_t)total_tr;
        meta[e].k2 = k2_e[e];
        meta[e].cb = cb_e[e];
        total_tr += (size_t)(in_dim / 16U) * (size_t)(out_dim / 16U) * exl3_tile_bytes(k2_e[e]);
    }
    uint8_t *tr_stack = (uint8_t *)malloc(total_tr);
    uint16_t *suh_stack = (uint16_t *)malloc((size_t)num_experts * in_dim * sizeof(uint16_t));
    uint16_t *svh_stack = (uint16_t *)malloc((size_t)num_experts * out_dim * sizeof(uint16_t));
    float *w_ref = (float *)malloc((size_t)num_experts * out_dim * in_dim * sizeof(float));
    CHECK(tr_stack && suh_stack && svh_stack && w_ref, "oom");

    for (uint32_t e = 0U; e < num_experts; ++e) {
        size_t eb = (size_t)(in_dim / 16U) * (size_t)(out_dim / 16U) * exl3_tile_bytes(k2_e[e]);
        uint16_t *tr_e = (uint16_t *)(tr_stack + meta[e].trellis_byte_off);
        uint16_t *su_e = suh_stack + (size_t)e * in_dim;
        uint16_t *sv_e = svh_stack + (size_t)e * out_dim;
        fill_random_exl3_matrix(tr_e, eb / 2U, su_e, in_dim, sv_e, out_dim);
        exl3_reconstruct_dense_f32(tr_e, su_e, sv_e, in_dim, out_dim, k2_e[e], cb_e[e],
                                   w_ref + (size_t)e * out_dim * in_dim);
    }

    const size_t scales_elems = (size_t)num_experts * ((size_t)in_dim + (size_t)out_dim);
    uint16_t *scales_stack = (uint16_t *)malloc(scales_elems * sizeof(uint16_t));
    CHECK(scales_stack != nullptr, "oom");
    memcpy(scales_stack, suh_stack, (size_t)num_experts * in_dim * sizeof(uint16_t));
    memcpy(scales_stack + (size_t)num_experts * in_dim, svh_stack,
           (size_t)num_experts * out_dim * sizeof(uint16_t));

    float *x2d = (float *)malloc((size_t)active_t * in_dim * sizeof(float));
    float *x3d = (float *)malloc((size_t)active_t * r_count * in_dim * sizeof(float));
    int32_t *ids = (int32_t *)malloc((size_t)active_t * r_count * sizeof(int32_t));
    float *wts = (float *)malloc((size_t)active_t * r_count * sizeof(float));
    float *y_unred_ref = (float *)calloc((size_t)active_t * r_count * out_dim, sizeof(float));
    float *y_red_ref = (float *)calloc((size_t)active_t * out_dim, sizeof(float));
    CHECK(x2d && x3d && ids && wts && y_unred_ref && y_red_ref, "oom");

    for (size_t i = 0U; i < (size_t)active_t * in_dim; ++i) x2d[i] = rng_f32(0.8f);
    for (size_t i = 0U; i < (size_t)active_t * r_count * in_dim; ++i) x3d[i] = rng_f32(0.8f);
    for (uint32_t t = 0U; t < active_t; ++t) {
        /* Slot 0: always expert 0 (20 tokens -> triggers >16 multi-batch in prefill CoopMat!). */
        ids[t * r_count + 0U] = (t == 19U) ? -1 : 0;
        /* Slot 1: cycle through all 6 experts (k2=6,7,8,16,mcg,3inst) + OOB 99. */
        ids[t * r_count + 1U] = (t == 11U) ? 99 : (int32_t)(t % num_experts);
        /* Slot 2: exercises k2=16, mcg, 3inst heavily. */
        ids[t * r_count + 2U] = (int32_t)((t + 3U) % num_experts);
        wts[t * r_count + 0U] = 0.5f;
        wts[t * r_count + 1U] = 0.3f;
        wts[t * r_count + 2U] = 0.2f;
    }

    for (uint32_t t = 0U; t < active_t; ++t) {
        for (uint32_t r = 0U; r < r_count; ++r) {
            int32_t ei = ids[t * r_count + r];
            if (ei < 0 || (uint32_t)ei >= num_experts) continue;
            uint32_t e = (uint32_t)ei;
            ref_dense_matmul(x2d + (size_t)t * in_dim, 1U,
                             w_ref + (size_t)e * out_dim * in_dim, nullptr,
                             y_unred_ref + (size_t)(t * r_count + r) * out_dim, in_dim, out_dim);
            float tmp[128] = {0};
            ref_dense_matmul(x3d + (size_t)(t * r_count + r) * in_dim, 1U,
                             w_ref + (size_t)e * out_dim * in_dim, nullptr, tmp, in_dim, out_dim);
            for (uint32_t c = 0U; c < out_dim; ++c) {
                y_red_ref[t * out_dim + c] += tmp[c] * wts[t * r_count + r];
            }
        }
    }

    uint32_t ndev = velri_context_device_count(vl_ctx);
    for (uint32_t d = 0U; d < ndev; ++d) {
        velri_device_caps caps;
        if (velri_context_device_caps(vl_ctx, d, &caps) != VELRI_OK) continue;
        if (strstr(caps.device_name, "llvmpipe") != nullptr) continue;

        const size_t id_dims[2] = {active_t, r_count};
        const size_t tr_dims[1] = {total_tr};
        const size_t sc_dims[1] = {scales_elems};
        const size_t mt_dims[1] = {sizeof(meta)};
        velri_plan_options popts = {.allow_host_fallback = false};

        /* A1: MoE Prefill T=20 unreduced (x_is_3d=0, reduce_sum=0, multi-batch >16 + OOB) */
        float *yu_dev = (float *)calloc((size_t)active_t * r_count * out_dim, sizeof(float));
        CHECK(yu_dev != nullptr, "oom");
        {
            velri_graph *g = nullptr;
            velri_builder *b = nullptr;
            CHECK(velri_graph_create(&g) == VELRI_OK, "g");
            CHECK(velri_b_create(g, d, d, &b) == VELRI_OK, "b");
            const size_t x_dims[2] = {active_t, in_dim};
            const size_t y_dims[3] = {active_t, r_count, out_dim};
            velri_tensor tx = velri_b_input(b, VELRI_DTYPE_F32, 2U, x_dims);
            velri_tensor tids = velri_b_input(b, VELRI_DTYPE_I32, 2U, id_dims);
            velri_tensor ttr = velri_b_weight(b, 30U, VELRI_DTYPE_U8, 1U, tr_dims);
            velri_tensor tsc = velri_b_weight(b, 31U, VELRI_DTYPE_F16, 1U, sc_dims);
            velri_tensor tmt = velri_b_weight(b, 32U, VELRI_DTYPE_U8, 1U, mt_dims);
            velri_tensor ty = velri_b_output(b, VELRI_DTYPE_F32, 3U, y_dims);
            exl3_moe_op_params mp = {.num_experts = num_experts,
                                     .in_dim = in_dim,
                                     .out_dim = out_dim,
                                     .flags = 0U};
            velri_tensor ins[6] = {tx, tids, VELRI_TENSOR_NONE, ttr, tsc, tmt};
            (void)velri_b_custom_op(b, moe_id, ins, 6U, ty, &mp, (uint32_t)sizeof(mp), true);
            CHECK(velri_b_status(b) == VELRI_OK, "moe prefill unred");
            velri_b_destroy(b);

            velri_plan *plan = nullptr;
            CHECK(velri_plan_prepare(vl_ctx, g, &popts, &plan) == VELRI_OK, "prep");
            CHECK(velri_plan_bind_weight_host(plan, ttr.storage_id, tr_stack, total_tr) == VELRI_OK,
                  "tr");
            CHECK(velri_plan_bind_weight_host(plan, tsc.storage_id, scales_stack,
                                              scales_elems * sizeof(uint16_t)) == VELRI_OK,
                  "sc");
            CHECK(velri_plan_bind_weight_host(plan, tmt.storage_id, meta, sizeof(meta)) == VELRI_OK,
                  "mt");
            velri_slot *slot = nullptr;
            CHECK(velri_slot_create(plan, &slot) == VELRI_OK, "slot");
            CHECK(velri_slot_bind_host(slot, tx.storage_id, x2d,
                                       (size_t)active_t * in_dim * sizeof(float)) == VELRI_OK,
                  "x");
            CHECK(velri_slot_bind_host(slot, tids.storage_id, ids,
                                       (size_t)active_t * r_count * sizeof(int32_t)) == VELRI_OK,
                  "ids");
            CHECK(velri_slot_bind_host(slot, ty.storage_id, yu_dev,
                                       (size_t)active_t * r_count * out_dim * sizeof(float)) ==
                      VELRI_OK,
                  "y");
            CHECK(velri_slot_run(slot, nullptr, nullptr) == VELRI_OK, "run");
            velri_slot_destroy(slot);
            velri_plan_destroy(plan);
            velri_graph_destroy(g);
        }
        float rel_pu = rel_l2_err(yu_dev, y_unred_ref, (size_t)active_t * r_count * out_dim);
        CHECK(rel_pu < 2e-3f, "MoE prefill unred dev=%u rel=%g", d, rel_pu);
        free(yu_dev);

        /* A2: MoE Prefill T=20 reduced (x_is_3d=1, reduce_sum=1, topk_w + OOB) */
        float *yr_dev = (float *)calloc((size_t)active_t * out_dim, sizeof(float));
        CHECK(yr_dev != nullptr, "oom");
        {
            velri_graph *g = nullptr;
            velri_builder *b = nullptr;
            CHECK(velri_graph_create(&g) == VELRI_OK, "g");
            CHECK(velri_b_create(g, d, d, &b) == VELRI_OK, "b");
            const size_t x_dims[3] = {active_t, r_count, in_dim};
            const size_t y_dims[2] = {active_t, out_dim};
            velri_tensor tx = velri_b_input(b, VELRI_DTYPE_F32, 3U, x_dims);
            velri_tensor tids = velri_b_input(b, VELRI_DTYPE_I32, 2U, id_dims);
            velri_tensor twts = velri_b_input(b, VELRI_DTYPE_F32, 2U, id_dims);
            velri_tensor ttr = velri_b_weight(b, 33U, VELRI_DTYPE_U8, 1U, tr_dims);
            velri_tensor tsc = velri_b_weight(b, 34U, VELRI_DTYPE_F16, 1U, sc_dims);
            velri_tensor tmt = velri_b_weight(b, 35U, VELRI_DTYPE_U8, 1U, mt_dims);
            velri_tensor ty = velri_b_output(b, VELRI_DTYPE_F32, 2U, y_dims);
            exl3_moe_op_params mp = {.num_experts = num_experts,
                                     .in_dim = in_dim,
                                     .out_dim = out_dim,
                                     .flags = EXL3_FLAG_X_IS_3D | EXL3_FLAG_REDUCE_SUM};
            velri_tensor ins[6] = {tx, tids, twts, ttr, tsc, tmt};
            (void)velri_b_custom_op(b, moe_id, ins, 6U, ty, &mp, (uint32_t)sizeof(mp), true);
            CHECK(velri_b_status(b) == VELRI_OK, "moe prefill red");
            velri_b_destroy(b);

            velri_plan *plan = nullptr;
            CHECK(velri_plan_prepare(vl_ctx, g, &popts, &plan) == VELRI_OK, "prep");
            CHECK(velri_plan_bind_weight_host(plan, ttr.storage_id, tr_stack, total_tr) == VELRI_OK,
                  "tr");
            CHECK(velri_plan_bind_weight_host(plan, tsc.storage_id, scales_stack,
                                              scales_elems * sizeof(uint16_t)) == VELRI_OK,
                  "sc");
            CHECK(velri_plan_bind_weight_host(plan, tmt.storage_id, meta, sizeof(meta)) == VELRI_OK,
                  "mt");
            velri_slot *slot = nullptr;
            CHECK(velri_slot_create(plan, &slot) == VELRI_OK, "slot");
            CHECK(velri_slot_bind_host(slot, tx.storage_id, x3d,
                                       (size_t)active_t * r_count * in_dim * sizeof(float)) ==
                      VELRI_OK,
                  "x3d");
            CHECK(velri_slot_bind_host(slot, tids.storage_id, ids,
                                       (size_t)active_t * r_count * sizeof(int32_t)) == VELRI_OK,
                  "ids");
            CHECK(velri_slot_bind_host(slot, twts.storage_id, wts,
                                       (size_t)active_t * r_count * sizeof(float)) == VELRI_OK,
                  "wts");
            CHECK(velri_slot_bind_host(slot, ty.storage_id, yr_dev,
                                       (size_t)active_t * out_dim * sizeof(float)) == VELRI_OK,
                  "y");
            CHECK(velri_slot_run(slot, nullptr, nullptr) == VELRI_OK, "run");
            velri_slot_destroy(slot);
            velri_plan_destroy(plan);
            velri_graph_destroy(g);
        }
        float rel_pr = rel_l2_err(yr_dev, y_red_ref, (size_t)active_t * out_dim);
        CHECK(rel_pr < 2e-3f, "MoE prefill red dev=%u rel=%g", d, rel_pr);
        free(yr_dev);

        /* B: MoE Decode T=2 with k2=6 (wide K=3.0), k2=16 (>8 fallback), & split_k==1 atomic red */
        {
            const uint32_t dt = 2U;
            const uint32_t din = 128U; /* k_blocks = 1 -> forces split_k == 1 with reduce_sum == 1! */
            exl3_moe_expert_meta dmeta[2];
            const uint32_t dk2[2] = {6U, 16U};
            size_t dtr_tot = 0U;
            for (uint32_t e = 0U; e < 2U; ++e) {
                dmeta[e].trellis_byte_off = (uint64_t)dtr_tot;
                dmeta[e].k2 = dk2[e];
                dmeta[e].cb = EXL3_CB_MUL1;
                dtr_tot += (size_t)(din / 16U) * (size_t)(out_dim / 16U) * exl3_tile_bytes(dk2[e]);
            }
            uint8_t *dtr = (uint8_t *)malloc(dtr_tot);
            uint16_t *dsc = (uint16_t *)malloc(2U * (din + out_dim) * sizeof(uint16_t));
            float *dwref = (float *)malloc(2U * out_dim * din * sizeof(float));
            CHECK(dtr && dsc && dwref, "oom");
            for (uint32_t e = 0U; e < 2U; ++e) {
                size_t eb = (size_t)(din / 16U) * (size_t)(out_dim / 16U) * exl3_tile_bytes(dk2[e]);
                uint16_t *tr_e = (uint16_t *)(dtr + dmeta[e].trellis_byte_off);
                uint16_t *su_e = dsc + (size_t)e * din;
                uint16_t *sv_e = dsc + 2U * din + (size_t)e * out_dim;
                fill_random_exl3_matrix(tr_e, eb / 2U, su_e, din, sv_e, out_dim);
                exl3_reconstruct_dense_f32(tr_e, su_e, sv_e, din, out_dim, dk2[e], EXL3_CB_MUL1,
                                           dwref + (size_t)e * out_dim * din);
            }
            float dx[2 * 128];
            for (size_t i = 0U; i < 2U * 128U; ++i) dx[i] = rng_f32(1.0f);
            int32_t dids[4] = {0, 1, 1, -1};
            float dwts[4] = {0.6f, 0.4f, 0.7f, 0.3f};
            float dy_ref[2 * 128] = {0}, dy_dev[2 * 128] = {0};
            for (uint32_t t = 0U; t < dt; ++t) {
                for (uint32_t r = 0U; r < 2U; ++r) {
                    if (dids[t * 2U + r] < 0) continue;
                    uint32_t e = (uint32_t)dids[t * 2U + r];
                    float tmp[128] = {0};
                    ref_dense_matmul(dx + t * din, 1U, dwref + e * out_dim * din, nullptr, tmp, din,
                                     out_dim);
                    for (uint32_t c = 0U; c < out_dim; ++c) {
                        dy_ref[t * out_dim + c] += tmp[c] * dwts[t * 2U + r];
                    }
                }
            }
            velri_graph *g = nullptr;
            velri_builder *b = nullptr;
            CHECK(velri_graph_create(&g) == VELRI_OK, "g");
            CHECK(velri_b_create(g, d, d, &b) == VELRI_OK, "b");
            const size_t xd[2] = {dt, din}, idd[2] = {dt, 2U}, yd[2] = {dt, out_dim};
            const size_t trd[1] = {dtr_tot}, scd[1] = {2U * (din + out_dim)}, mtd[1] = {sizeof(dmeta)};
            velri_tensor tx = velri_b_input(b, VELRI_DTYPE_F32, 2U, xd);
            velri_tensor tids = velri_b_input(b, VELRI_DTYPE_I32, 2U, idd);
            velri_tensor twts = velri_b_input(b, VELRI_DTYPE_F32, 2U, idd);
            velri_tensor ttr = velri_b_weight(b, 40U, VELRI_DTYPE_U8, 1U, trd);
            velri_tensor tsc = velri_b_weight(b, 41U, VELRI_DTYPE_F16, 1U, scd);
            velri_tensor tmt = velri_b_weight(b, 42U, VELRI_DTYPE_U8, 1U, mtd);
            velri_tensor ty = velri_b_output(b, VELRI_DTYPE_F32, 2U, yd);
            exl3_moe_op_params mp = {
                .num_experts = 2U, .in_dim = din, .out_dim = out_dim, .flags = EXL3_FLAG_REDUCE_SUM};
            velri_tensor ins[6] = {tx, tids, twts, ttr, tsc, tmt};
            (void)velri_b_custom_op(b, moe_id, ins, 6U, ty, &mp, (uint32_t)sizeof(mp), true);
            CHECK(velri_b_status(b) == VELRI_OK, "moe sk1");
            velri_b_destroy(b);
            velri_plan *plan = nullptr;
            CHECK(velri_plan_prepare(vl_ctx, g, &popts, &plan) == VELRI_OK, "prep");
            CHECK(velri_plan_bind_weight_host(plan, ttr.storage_id, dtr, dtr_tot) == VELRI_OK, "tr");
            CHECK(velri_plan_bind_weight_host(plan, tsc.storage_id, dsc,
                                              2U * (din + out_dim) * sizeof(uint16_t)) == VELRI_OK,
                  "sc");
            CHECK(velri_plan_bind_weight_host(plan, tmt.storage_id, dmeta, sizeof(dmeta)) ==
                      VELRI_OK,
                  "mt");
            velri_slot *slot = nullptr;
            CHECK(velri_slot_create(plan, &slot) == VELRI_OK, "slot");
            CHECK(velri_slot_bind_host(slot, tx.storage_id, dx, sizeof(dx)) == VELRI_OK, "dx");
            CHECK(velri_slot_bind_host(slot, tids.storage_id, dids, sizeof(dids)) == VELRI_OK, "id");
            CHECK(velri_slot_bind_host(slot, twts.storage_id, dwts, sizeof(dwts)) == VELRI_OK, "wt");
            CHECK(velri_slot_bind_host(slot, ty.storage_id, dy_dev, sizeof(dy_dev)) == VELRI_OK, "y");
            CHECK(velri_slot_run(slot, nullptr, nullptr) == VELRI_OK, "run");
            float rel_sk1 = rel_l2_err(dy_dev, dy_ref, dt * out_dim);
            CHECK(rel_sk1 < 2e-3f, "MoE sk=1 red_sum dev=%u rel=%g", d, rel_sk1);
            velri_slot_destroy(slot);
            velri_plan_destroy(plan);
            velri_graph_destroy(g);
            free(dtr);
            free(dsc);
            free(dwref);
        }

        /* C: 3-way Wave-Disjoint Parallel EXL3 Linear (Q/K/V style: k2=8, 7, 6 in one graph) */
        {
            const uint32_t win = 512U, wout = 256U;
            const uint32_t wk2[3] = {8U, 7U, 6U};
            float wx[512];
            for (uint32_t i = 0U; i < win; ++i) wx[i] = rng_f32(1.0f);
            uint16_t *wtr[3], *wsu[3], *wsv[3];
            size_t wtr_b[3];
            float *wy_ref[3], *wy_dev[3];
            for (uint32_t q = 0U; q < 3U; ++q) {
                wtr_b[q] = (size_t)(win / 16U) * (size_t)(wout / 16U) * exl3_tile_bytes(wk2[q]);
                wtr[q] = (uint16_t *)malloc(wtr_b[q]);
                wsu[q] = (uint16_t *)malloc(win * sizeof(uint16_t));
                wsv[q] = (uint16_t *)malloc(wout * sizeof(uint16_t));
                float *wd = (float *)malloc((size_t)wout * win * sizeof(float));
                wy_ref[q] = (float *)calloc(wout, sizeof(float));
                wy_dev[q] = (float *)calloc(wout, sizeof(float));
                CHECK(wtr[q] && wsu[q] && wsv[q] && wd && wy_ref[q] && wy_dev[q], "oom");
                fill_random_exl3_matrix(wtr[q], wtr_b[q] / 2U, wsu[q], win, wsv[q], wout);
                exl3_reconstruct_dense_f32(wtr[q], wsu[q], wsv[q], win, wout, wk2[q], EXL3_CB_MUL1,
                                           wd);
                ref_dense_matmul(wx, 1U, wd, nullptr, wy_ref[q], win, wout);
                free(wd);
            }
            velri_graph *g = nullptr;
            velri_builder *b = nullptr;
            CHECK(velri_graph_create(&g) == VELRI_OK, "g");
            CHECK(velri_b_create(g, d, d, &b) == VELRI_OK, "b");
            const size_t xd[2] = {1U, win}, yd[2] = {1U, wout}, sud[1] = {win}, svd[1] = {wout};
            velri_tensor tx = velri_b_input(b, VELRI_DTYPE_F32, 2U, xd);
            velri_tensor ttr[3], tsu[3], tsv[3], ty[3];
            for (uint32_t q = 0U; q < 3U; ++q) {
                const size_t trd[1] = {wtr_b[q]};
                ttr[q] = velri_b_weight(b, 50U + q * 3U, VELRI_DTYPE_U8, 1U, trd);
                tsu[q] = velri_b_weight(b, 51U + q * 3U, VELRI_DTYPE_F16, 1U, sud);
                tsv[q] = velri_b_weight(b, 52U + q * 3U, VELRI_DTYPE_F16, 1U, svd);
                ty[q] = velri_b_output(b, VELRI_DTYPE_F32, 2U, yd);
                exl3_linear_op_params lp = {.in_dim = win,
                                            .out_dim = wout,
                                            .k2 = wk2[q],
                                            .cb = EXL3_CB_MUL1,
                                            .flags = 0U};
                velri_tensor ins[5] = {tx, ttr[q], tsu[q], tsv[q], VELRI_TENSOR_NONE};
                (void)velri_b_custom_op(b, lin_id, ins, 5U, ty[q], &lp, (uint32_t)sizeof(lp), true);
            }
            CHECK(velri_b_status(b) == VELRI_OK, "wave lin");
            velri_b_destroy(b);
            velri_plan *plan = nullptr;
            CHECK(velri_plan_prepare(vl_ctx, g, &popts, &plan) == VELRI_OK, "prep");
            for (uint32_t q = 0U; q < 3U; ++q) {
                CHECK(velri_plan_bind_weight_host(plan, ttr[q].storage_id, wtr[q], wtr_b[q]) ==
                          VELRI_OK,
                      "tr");
                CHECK(velri_plan_bind_weight_host(plan, tsu[q].storage_id, wsu[q],
                                                  win * sizeof(uint16_t)) == VELRI_OK,
                      "su");
                CHECK(velri_plan_bind_weight_host(plan, tsv[q].storage_id, wsv[q],
                                                  wout * sizeof(uint16_t)) == VELRI_OK,
                      "sv");
            }
            velri_slot *slot = nullptr;
            CHECK(velri_slot_create(plan, &slot) == VELRI_OK, "slot");
            CHECK(velri_slot_bind_host(slot, tx.storage_id, wx, sizeof(wx)) == VELRI_OK, "wx");
            for (uint32_t q = 0U; q < 3U; ++q) {
                CHECK(velri_slot_bind_host(slot, ty[q].storage_id, wy_dev[q],
                                           wout * sizeof(float)) == VELRI_OK,
                      "wy");
            }
            /* Run twice to also verify self-resetting atomic counters return cleanly to 0! */
            for (uint32_t rep = 0U; rep < 2U; ++rep) {
                CHECK(velri_slot_run(slot, nullptr, nullptr) == VELRI_OK, "wave run");
                for (uint32_t q = 0U; q < 3U; ++q) {
                    float rel = rel_l2_err(wy_dev[q], wy_ref[q], wout);
                    CHECK(rel < 2e-3f, "wave q=%u rep=%u dev=%u rel=%g", q, rep, d, rel);
                }
            }
            velri_slot_destroy(slot);
            velri_plan_destroy(plan);
            velri_graph_destroy(g);
            for (uint32_t q = 0U; q < 3U; ++q) {
                free(wtr[q]);
                free(wsu[q]);
                free(wsv[q]);
                free(wy_ref[q]);
                free(wy_dev[q]);
            }
        }

        printf("  [PASS] EXL3 MoE Prefill CoopMat (T=20, 6-exp mixed+OOB) + sk=1 atomic + 3-way wave on dev=%u (%s): unred=%.3e red=%.3e\n",
               d, caps.device_name, rel_pu, rel_pr);
    }

    free(y_red_ref);
    free(y_unred_ref);
    free(wts);
    free(ids);
    free(x3d);
    free(x2d);
    free(scales_stack);
    free(tr_stack);
    free(suh_stack);
    free(svh_stack);
    free(w_ref);
}

/* ---- Test 4: Multi-shard index.json, model.language_model.* canonicalization & materialize_weight fallback ---- */
static void test_multishard_and_materialize_fallback(void) {
    const char *dir = "/tmp/velri_test_exl3_multishard";
    CHECK(velri_sys_mkdir(dir), "mkdir multishard");

    const uint32_t in_dim = 128U;
    const uint32_t out_dim = 128U;
    const uint32_t k2 = 7U; /* 3.5 bpw mul1 */
    const size_t tr_bytes = (size_t)(in_dim / 16U) * (size_t)(out_dim / 16U) * exl3_tile_bytes(k2);
    uint16_t *tr = (uint16_t *)malloc(tr_bytes);
    uint16_t *suh = (uint16_t *)malloc((size_t)in_dim * sizeof(uint16_t));
    uint16_t *svh = (uint16_t *)malloc((size_t)out_dim * sizeof(uint16_t));
    float *w_ref = (float *)malloc((size_t)out_dim * in_dim * sizeof(float));
    float *w_mat = (float *)malloc((size_t)out_dim * in_dim * sizeof(float));
    CHECK(tr && suh && svh && w_ref && w_mat, "oom");

    fill_random_exl3_matrix(tr, tr_bytes / 2U, suh, in_dim, svh, out_dim);
    exl3_reconstruct_dense_f32(tr, suh, svh, in_dim, out_dim, k2, EXL3_CB_MUL1, w_ref);
    uint32_t marker_mul1 = EXL3_MUL1_MULT;

    /* Split across 2 shards using `model.language_model.*` prefix (like Qwen3.5/Qwen3.8 VL checkpoints!). */
    st_write_item shard1[2] = {
        {
            .name = "model.language_model.layers.0.self_attn.q_proj.trellis",
            .dtype_str = "I16",
            .rank = 3U,
            .dims = {in_dim / 16U, out_dim / 16U, exl3_tile_u16_count(k2)},
            .data = tr,
            .bytes = tr_bytes,
        },
        {
            .name = "model.language_model.layers.0.self_attn.q_proj.mul1",
            .dtype_str = "U32",
            .rank = 1U,
            .dims = {1U},
            .data = &marker_mul1,
            .bytes = sizeof(marker_mul1),
        },
    };
    st_write_item shard2[2] = {
        {
            .name = "model.language_model.layers.0.self_attn.q_proj.suh",
            .dtype_str = "F16",
            .rank = 1U,
            .dims = {in_dim},
            .data = suh,
            .bytes = (size_t)in_dim * sizeof(uint16_t),
        },
        {
            .name = "model.language_model.layers.0.self_attn.q_proj.svh",
            .dtype_str = "F16",
            .rank = 1U,
            .dims = {out_dim},
            .data = svh,
            .bytes = (size_t)out_dim * sizeof(uint16_t),
        },
    };

    char p1[256], p2[256], pidx[256], pcfg[256];
    snprintf(p1, sizeof(p1), "%s/model-00001-of-00002.safetensors", dir);
    snprintf(p2, sizeof(p2), "%s/model-00002-of-00002.safetensors", dir);
    snprintf(pidx, sizeof(pidx), "%s/model.safetensors.index.json", dir);
    snprintf(pcfg, sizeof(pcfg), "%s/config.json", dir);
    write_safetensors_file(p1, shard1, 2U);
    write_safetensors_file(p2, shard2, 2U);
    write_text_file(
        pidx,
        "{\"weight_map\":{"
        "\"model.language_model.layers.0.self_attn.q_proj.trellis\":\"model-00001-of-00002.safetensors\","
        "\"model.language_model.layers.0.self_attn.q_proj.mul1\":\"model-00001-of-00002.safetensors\","
        "\"model.language_model.layers.0.self_attn.q_proj.suh\":\"model-00002-of-00002.safetensors\","
        "\"model.language_model.layers.0.self_attn.q_proj.svh\":\"model-00002-of-00002.safetensors\""
        "}}\n");
    write_text_file(pcfg, "{\"quantization_config\":{\"quant_method\":\"exl3\"}}\n");

    const velri_format_vtable *vt = velri_format_exl3_vtable();
    CHECK(vt && vt->probe_dir && vt->probe_dir(dir), "probe_dir failed");

    velri_format_reader *reader = nullptr;
    char err_msg[256] = {0};
    CHECK(vt->open(dir, &reader, err_msg, sizeof(err_msg)) == VELRI_RC_OK && reader != nullptr,
          "open multishard: %s", err_msg);

    /* Look up canonical HuggingFace weight name (prefix stripped, virtual dense fallback exposed). */
    velri_format_tensor_desc ti;
    CHECK(vt->find_tensor(reader, "model.layers.0.self_attn.q_proj.weight", &ti, nullptr) ==
              VELRI_RC_OK,
          "canonical find_tensor failed");
    CHECK(ti.rank == 2U && ti.dims[0] == out_dim && ti.dims[1] == in_dim &&
              ti.raw_dtype == VELRI_FMT_DTYPE_F32,
          "unexpected fallback tensor info");

    /* Materialize dense F32 weight and verify bit-exact parity with `exl3_reconstruct_dense_f32`. */
    const size_t mat_dims[2] = {out_dim, in_dim};
    CHECK(vt->materialize_weight(reader, "model.layers.0.self_attn.q_proj.weight", VELRI_DTYPE_F32,
                                 2U, mat_dims, w_mat,
                                 (size_t)out_dim * in_dim * sizeof(float)) == VELRI_RC_OK,
          "materialize_weight failed");
    float max_diff = max_abs_diff(w_mat, w_ref, (size_t)out_dim * in_dim);
    CHECK(max_diff == 0.0f, "materialize_weight mismatch max_diff=%g", max_diff);

    printf("  [PASS] Multi-shard index.json + model.language_model.* strip + materialize_weight fallback: max_diff=%.3e\n",
           max_diff);

    vt->close(reader);
    free(tr);
    free(suh);
    free(svh);
    free(w_ref);
    free(w_mat);
}

/* ---- Test 5: Zero-RAM `exl3_ngram_trellis` (K=8 sharded & K=4 unsharded) + dense 2D disk streaming ---- */
static void ref_decode_ngram_row(const uint16_t *raw_u16, uint32_t k_bits, uint32_t row_dim,
                                 const uint16_t *bias_f16, float *out_f32) {
    const float scale = velri_f16_to_f32(raw_u16[0]);
    const uint16_t *stream = raw_u16 + 1;
    const uint32_t words = (row_dim * k_bits) / 16U;
    const uint32_t kmask = (1U << k_bits) - 1U;
    uint32_t sym[256] = {0};
    for (uint32_t i = 0U; i < row_dim; ++i) {
        const uint32_t bit = i * k_bits;
        const uint32_t w0 = bit >> 4U;
        const uint32_t w1 = (w0 + 1U < words) ? (w0 + 1U) : 0U;
        const uint32_t win = (uint32_t)stream[w0] | ((uint32_t)stream[w1] << 16U);
        sym[i] = (win >> (bit & 15U)) & kmask;
    }
    const uint32_t steps = (15U + k_bits) / k_bits;
    for (uint32_t i = 0U; i < row_dim; ++i) {
        uint32_t st = 0U;
        for (uint32_t j = 0U; j < steps; ++j) {
            uint32_t idx = (i + row_dim - (j % row_dim)) % row_dim;
            st |= sym[idx] << (j * k_bits);
        }
        uint32_t p = (st & 0xFFFFU) * EXL3_MUL1_MULT;
        uint32_t bsum = (p & 0xFFU) + ((p >> 8U) & 0xFFU) + ((p >> 16U) & 0xFFU) + (p >> 24U);
        float cb = (float)bsum * EXL3_MUL1_K_INV_F32 + EXL3_MUL1_UBIAS_F32;
        out_f32[i] = cb * scale + velri_f16_to_f32(bias_f16[i]);
    }
}

static void test_disk_streaming_and_ngram_trellis(void) {
    const velri_format_vtable *vt = velri_format_exl3_vtable();
    CHECK(vt && vt->read_u64_buffer && vt->disk_open && vt->disk_query_table &&
              vt->disk_prepare_table && vt->disk_read_rows && vt->disk_close,
          "exl3 disk vtable hooks missing");

    /* Case 1: Sharded K=8 `exl3_ngram_trellis` + BF16 `embed_tokens` on `store: "disk"`. */
    {
        const char *dir = "/tmp/velri_test_exl3_disk_k8";
        CHECK(velri_sys_mkdir(dir), "mkdir disk_k8");

        const uint32_t row_dim = 160U;
        const uint32_t k_bits = 8U;
        const uint32_t words = 1U + (row_dim * k_bits) / 16U; /* 81 */
        const uint32_t shard_rows = 4U;
        const uint32_t total_rows = 7U; /* shard_0: 4 rows, shard_1: 3 rows */
        const uint32_t num_heads = 2U;

        uint16_t shard0[4 * 81];
        uint16_t shard1[3 * 81];
        for (uint32_t r = 0U; r < 4U; ++r) {
            shard0[r * words + 0U] = velri_f32_to_f16(0.25f + 0.1f * (float)r);
            for (uint32_t w = 1U; w < words; ++w) shard0[r * words + w] = (uint16_t)rng_u32();
        }
        for (uint32_t r = 0U; r < 3U; ++r) {
            shard1[r * words + 0U] = velri_f32_to_f16(0.15f + 0.05f * (float)r);
            for (uint32_t w = 1U; w < words; ++w) shard1[r * words + w] = (uint16_t)rng_u32();
        }
        uint16_t head_bias[2 * 160];
        for (uint32_t i = 0U; i < num_heads * row_dim; ++i) {
            head_bias[i] = velri_f32_to_f16(rng_f32(0.2f));
        }
        uint64_t head_offsets[2] = {0ULL, 3ULL};
        uint64_t head_vocab_sizes[2] = {3ULL, 4ULL};
        uint64_t layer_multipliers[3] = {1000003ULL, 2000003ULL, 3000017ULL};

        /* Minimal main safetensors with BF16 embed_tokens (8 x 32). */
        uint16_t emb_bf16[8 * 32];
        for (uint32_t i = 0U; i < 8U * 32U; ++i) {
            emb_bf16[i] = velri_f32_to_bf16(rng_f32(1.0f));
        }
        st_write_item main_items[1] = {{
            .name = "model.language_model.embed_tokens.weight",
            .dtype_str = "BF16",
            .rank = 2U,
            .dims = {8U, 32U},
            .data = emb_bf16,
            .bytes = sizeof(emb_bf16),
        }};
        char pmain[256], png[256], pcfg[256];
        snprintf(pmain, sizeof(pmain), "%s/model.safetensors", dir);
        snprintf(png, sizeof(png), "%s/ngram_embedding.safetensors", dir);
        snprintf(pcfg, sizeof(pcfg), "%s/config.json", dir);
        write_safetensors_file(pmain, main_items, 1U);
        write_text_file(pcfg, "{\"quantization_config\":{\"quant_method\":\"exl3\"}}\n");

        st_write_item ng_items[6] = {
            {.name = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.head_bias",
             .dtype_str = "F16",
             .rank = 2U,
             .dims = {2U, 160U},
             .data = head_bias,
             .bytes = sizeof(head_bias)},
            {.name = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.head_offsets",
             .dtype_str = "I64",
             .rank = 1U,
             .dims = {2U},
             .data = head_offsets,
             .bytes = sizeof(head_offsets)},
            {.name =
                 "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.head_vocab_sizes",
             .dtype_str = "I64",
             .rank = 1U,
             .dims = {2U},
             .data = head_vocab_sizes,
             .bytes = sizeof(head_vocab_sizes)},
            {.name = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding."
                     "layer_multipliers",
             .dtype_str = "I64",
             .rank = 1U,
             .dims = {3U},
             .data = layer_multipliers,
             .bytes = sizeof(layer_multipliers)},
            {.name =
                 "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.trellis",
             .dtype_str = "I16",
             .rank = 2U,
             .dims = {4U, 81U},
             .data = shard0,
             .bytes = sizeof(shard0)},
            {.name =
                 "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.trellis",
             .dtype_str = "I16",
             .rank = 2U,
             .dims = {3U, 81U},
             .data = shard1,
             .bytes = sizeof(shard1)},
        };
        write_safetensors_file_ex(
            png,
            "{\"format\":\"exl3_ngram_trellis\",\"K\":\"8\",\"codebook\":\"mul1\","
            "\"row_dim\":\"160\",\"rows\":\"7\",\"shard_rows\":\"4\"}",
            ng_items, 6U);

        velri_format_reader *rd = nullptr;
        char err[256] = {0};
        CHECK(vt->open(dir, &rd, err, sizeof(err)) == VELRI_RC_OK && rd != nullptr,
              "open disk_k8: %s", err);

        /* Verify PLE u64 buffers. */
        const uint64_t *buf = nullptr;
        size_t blen = 0U;
        CHECK(vt->read_u64_buffer(rd, "model.layers.1.ple.ple_embedding.layer_multipliers", &buf,
                                  &blen) == VELRI_RC_OK &&
                  blen == 3U && buf[0] == 1000003ULL && buf[2] == 3000017ULL,
              "layer_multipliers");
        CHECK(vt->read_u64_buffer(rd, "model.layers.1.ple.ple_embedding.ngram_heads_offsets", &buf,
                                  &blen) == VELRI_RC_OK &&
                  blen == 2U && buf[0] == 0ULL && buf[1] == 3ULL,
              "head_offsets");
        CHECK(vt->read_u64_buffer(rd, "model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes",
                                  &buf, &blen) == VELRI_RC_OK &&
                  blen == 2U && buf[0] == 3ULL && buf[1] == 4ULL,
              "head_vocab_sizes");

        /* Query & stream n-gram trellis rows across both shards + OOB. */
        const char *ng_name = "model.layers.1.ple.ple_embedding.ngram_embedding.weight";
        velri_format_disk_table_info info;
        CHECK(vt->disk_query_table(rd, ng_name, &info) == VELRI_RC_OK &&
                  info.num_rows == total_rows && info.cols == row_dim && info.disk_bytes > 0ULL,
              "disk_query_table ngram");

        void *dctx = vt->disk_open(rd, 1U, err, sizeof(err));
        CHECK(dctx != nullptr, "disk_open: %s", err);
        void *h_ng = nullptr;
        CHECK(vt->disk_prepare_table(dctx, ng_name, &h_ng, &info) == VELRI_RC_OK && h_ng != nullptr,
              "disk_prepare_table ngram");

        const int32_t rids[5] = {0, 2, 3, 6, -1};
        float got[5 * 160];
        CHECK(vt->disk_read_rows(dctx, h_ng, rids, 5U, got, row_dim) == VELRI_RC_OK,
              "disk_read_rows ngram");

        float ref[160];
        for (uint32_t k = 0U; k < 5U; ++k) {
            if (rids[k] < 0) {
                for (uint32_t c = 0U; c < row_dim; ++c) CHECK(got[k * row_dim + c] == 0.0f, "oob 0");
                continue;
            }
            const uint32_t rid = (uint32_t)rids[k];
            const uint32_t head = (rid < 3U) ? 0U : 1U;
            const uint16_t *raw = (rid < shard_rows) ? (shard0 + rid * words)
                                                     : (shard1 + (rid - shard_rows) * words);
            ref_decode_ngram_row(raw, k_bits, row_dim, head_bias + head * row_dim, ref);
            CHECK(max_abs_diff(got + k * row_dim, ref, row_dim) == 0.0f, "k8 row %u mismatch", rid);
        }

        /* Also test dense BF16 `model.embed_tokens.weight` disk streaming. */
        void *h_emb = nullptr;
        CHECK(vt->disk_prepare_table(dctx, "model.embed_tokens.weight", &h_emb, &info) ==
                      VELRI_RC_OK &&
                  info.num_rows == 8U && info.cols == 32U,
              "disk_prepare_table embed_tokens");
        const int32_t eids[3] = {1, 7, 99};
        float egot[3 * 32];
        CHECK(vt->disk_read_rows(dctx, h_emb, eids, 3U, egot, 32U) == VELRI_RC_OK,
              "disk_read_rows embed");
        for (uint32_t c = 0U; c < 32U; ++c) {
            CHECK(egot[0 * 32U + c] == velri_bf16_to_f32(emb_bf16[1 * 32U + c]), "emb r1");
            CHECK(egot[1 * 32U + c] == velri_bf16_to_f32(emb_bf16[7 * 32U + c]), "emb r7");
            CHECK(egot[2 * 32U + c] == 0.0f, "emb oob");
        }

        vt->disk_close(dctx);
        vt->close(rd);
    }

    /* Case 2: Unsharded K=4 `exl3_ngram_trellis` (general K bitstream path). */
    {
        const char *dir = "/tmp/velri_test_exl3_disk_k4";
        CHECK(velri_sys_mkdir(dir), "mkdir disk_k4");

        const uint32_t row_dim = 64U;
        const uint32_t k_bits = 4U;
        const uint32_t words = 1U + (row_dim * k_bits) / 16U; /* 17 */
        uint16_t rows[3 * 17];
        for (uint32_t r = 0U; r < 3U; ++r) {
            rows[r * words + 0U] = velri_f32_to_f16(0.4f);
            for (uint32_t w = 1U; w < words; ++w) rows[r * words + w] = (uint16_t)rng_u32();
        }
        uint16_t head_bias[64];
        for (uint32_t i = 0U; i < 64U; ++i) head_bias[i] = velri_f32_to_f16(rng_f32(0.1f));
        uint64_t head_offsets[1] = {0ULL};
        uint64_t head_vocab_sizes[1] = {3ULL};
        uint64_t layer_multipliers[2] = {11ULL, 29ULL};

        uint16_t dummy[4] = {0};
        st_write_item main_items[1] = {{.name = "model.norm.weight",
                                        .dtype_str = "F16",
                                        .rank = 1U,
                                        .dims = {4U},
                                        .data = dummy,
                                        .bytes = sizeof(dummy)}};
        char pmain[256], png[256], pcfg[256];
        snprintf(pmain, sizeof(pmain), "%s/model.safetensors", dir);
        snprintf(png, sizeof(png), "%s/ngram_embedding.safetensors", dir);
        snprintf(pcfg, sizeof(pcfg), "%s/config.json", dir);
        write_safetensors_file(pmain, main_items, 1U);
        write_text_file(pcfg, "{\"quantization_config\":{\"quant_method\":\"exl3\"}}\n");

        st_write_item ng_items[5] = {
            {.name = "model.layers.0.ple.ple_embedding.ngram_embedding.head_bias",
             .dtype_str = "F16",
             .rank = 2U,
             .dims = {1U, 64U},
             .data = head_bias,
             .bytes = sizeof(head_bias)},
            {.name = "model.layers.0.ple.ple_embedding.ngram_embedding.head_offsets",
             .dtype_str = "I64",
             .rank = 1U,
             .dims = {1U},
             .data = head_offsets,
             .bytes = sizeof(head_offsets)},
            {.name = "model.layers.0.ple.ple_embedding.ngram_embedding.head_vocab_sizes",
             .dtype_str = "I64",
             .rank = 1U,
             .dims = {1U},
             .data = head_vocab_sizes,
             .bytes = sizeof(head_vocab_sizes)},
            {.name = "model.layers.0.ple.ple_embedding.ngram_embedding.layer_multipliers",
             .dtype_str = "I64",
             .rank = 1U,
             .dims = {2U},
             .data = layer_multipliers,
             .bytes = sizeof(layer_multipliers)},
            {.name = "model.layers.0.ple.ple_embedding.ngram_embedding.trellis",
             .dtype_str = "I16",
             .rank = 2U,
             .dims = {3U, 17U},
             .data = rows,
             .bytes = sizeof(rows)},
        };
        write_safetensors_file_ex(
            png,
            "{\"format\":\"exl3_ngram_trellis\",\"K\":\"4\",\"codebook\":\"mul1\","
            "\"row_dim\":\"64\",\"rows\":\"3\"}",
            ng_items, 5U);

        velri_format_reader *rd = nullptr;
        char err[256] = {0};
        CHECK(vt->open(dir, &rd, err, sizeof(err)) == VELRI_RC_OK && rd != nullptr,
              "open disk_k4: %s", err);
        void *dctx = vt->disk_open(rd, 1U, err, sizeof(err));
        CHECK(dctx != nullptr, "disk_open k4");
        void *h_ng = nullptr;
        velri_format_disk_table_info info;
        CHECK(vt->disk_prepare_table(dctx, "model.layers.0.ple.ple_embedding.ngram_embedding.weight",
                                     &h_ng, &info) == VELRI_RC_OK,
              "disk_prepare_table k4");
        const int32_t rids[2] = {0, 2};
        float got[2 * 64], ref[64];
        CHECK(vt->disk_read_rows(dctx, h_ng, rids, 2U, got, 64U) == VELRI_RC_OK, "read k4");
        for (uint32_t k = 0U; k < 2U; ++k) {
            ref_decode_ngram_row(rows + (uint32_t)rids[k] * words, k_bits, row_dim, head_bias, ref);
            CHECK(max_abs_diff(got + k * row_dim, ref, row_dim) == 0.0f, "k4 row %u mismatch", k);
        }
        vt->disk_close(dctx);
        vt->close(rd);
    }

    printf("  [PASS] EXL3 disk streaming (`exl3_ngram_trellis` K=8 sharded, K=4 unsharded, BF16 embed_tokens): bit-exact\n");
}

int main(void) {
    printf("=== EXL3 Format Plugin Unit, Multi-ISA & E2E Tests ===\n");
    velri_context *vl_ctx = nullptr;
    CHECK(velri_context_create(nullptr, &vl_ctx) == VELRI_OK, "vl_ctx create");

    test_all_bitrates_cpu_and_devices(vl_ctx);
    test_moe_exl3_parity(vl_ctx);
    test_moe_prefill_and_wave_disjoint(vl_ctx);
    velri_context_destroy(vl_ctx);

    test_multishard_and_materialize_fallback();
    test_disk_streaming_and_ngram_trellis();
    test_e2e_hf_exl3_llama();

    printf("=== ALL EXL3 Tests PASSED ===\n");
    return 0;
}
