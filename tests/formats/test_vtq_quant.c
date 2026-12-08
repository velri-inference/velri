#if !defined(_WIN32)
#define _POSIX_C_SOURCE 200809L
#endif

#include "formats/vtq/vtq_internal.h"
#include "runtime/runtime_internal.h"
#include "velri/velri.h"
#include <velri_lib/velri_lib.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !defined(_WIN32)
#include <unistd.h>
#endif

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                      \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)

#define CHECK_OK(st, msg)                                                                          \
    do {                                                                                           \
        velri_status _s = (st);                                                                    \
        if (_s != VELRI_OK) {                                                                      \
            fprintf(stderr, "FAIL [%s:%d]: %s (status=%d)\n", __FILE__, __LINE__, (msg), (int)_s); \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)

#define CHECK_RC(rc, msg)                                                                          \
    do {                                                                                           \
        velri_rc _r = (rc);                                                                        \
        if (_r != VELRI_RC_OK) {                                                                   \
            fprintf(stderr, "FAIL [%s:%d]: %s (rc=%d: %s)\n", __FILE__, __LINE__, (msg), (int)_r,  \
                    velri_rc_str(_r));                                                             \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)

/* ---- Deterministic PRNG & Half Conversion ---- */

static uint32_t rng_u32(uint64_t *st) {
    *st = *st * 6364136223846793005ULL + 1442695040888963407ULL;
    return (uint32_t)(*st >> 32U);
}

static float rng_f32(uint64_t *st, float lo, float hi) {
    float u = (float)(rng_u32(st) & 0xFFFFFFU) / (float)0x1000000U;
    return lo + u * (hi - lo);
}

static uint16_t f32_to_f16(float v) {
    uint32_t u = 0U;
    memcpy(&u, &v, sizeof(u));
    uint32_t sign = (u >> 16U) & 0x8000U;
    int32_t exp = (int32_t)((u >> 23U) & 0xFFU) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFU;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00U);
    return (uint16_t)(sign | ((uint32_t)exp << 10U) | (mant >> 13U));
}

static float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15U) << 31U;
    uint32_t exp = (uint32_t)((h >> 10U) & 0x1FU);
    uint32_t mant = (uint32_t)(h & 0x3FFU);
    uint32_t bits = 0U;
    if (exp == 0U) {
        if (mant == 0U) bits = sign;
        else {
            exp = 1U;
            while ((mant & 0x400U) == 0U) { mant <<= 1U; exp--; }
            mant &= 0x3FFU;
            bits = sign | ((exp + 112U) << 23U) | (mant << 13U);
        }
    } else if (exp == 0x1FU) {
        bits = sign | 0x7F800000U | (mant << 13U);
    } else {
        bits = sign | ((exp + 112U) << 23U) | (mant << 13U);
    }
    float out = 0.0f;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

/* ---- Independent Reference Inner-DCT FWHT ---- */

static void ref_ortho_fwht(const float *x, size_t x_cols, const float *suh, float *y, size_t y_cols,
                           size_t block_size, bool inverse) {
    for (size_t c = 0U; c < x_cols; ++c) {
        y[c] = (!inverse && suh) ? (x[c] * suh[c]) : x[c];
    }
    for (size_t c = x_cols; c < y_cols; ++c) {
        y[c] = 0.0f;
    }
    if (block_size == 0U) {
        size_t p2 = y_cols & (~y_cols + 1U);
        size_t q = y_cols / p2;
        if (q > 1U) {
            double c0 = sqrt(1.0 / (double)q);
            double c1 = sqrt(2.0 / (double)q);
            double pi2q = 3.14159265358979323846 / (2.0 * (double)q);
            float *tmp = (float *)malloc(q * sizeof(float));
            CHECK(tmp != nullptr, "malloc");
            for (size_t p = 0U; p < p2; ++p) {
                for (size_t m = 0U; m < q; ++m) {
                    double acc = 0.0;
                    for (size_t n = 0U; n < q; ++n) {
                        double w = !inverse
                                       ? ((m == 0U ? c0 : c1) *
                                          cos(pi2q * (double)m * (double)(2U * n + 1U)))
                                       : ((n == 0U ? c0 : c1) *
                                          cos(pi2q * (double)n * (double)(2U * m + 1U)));
                        acc += w * (double)y[p * q + n];
                    }
                    tmp[m] = (float)acc;
                }
                memcpy(y + p * q, tmp, q * sizeof(float));
            }
            free(tmp);
        }
        for (size_t h = 1U; h < p2; h <<= 1U) {
            for (size_t p = 0U; p < p2; p += 2U * h) {
                for (size_t i = 0U; i < h; ++i) {
                    for (size_t m = 0U; m < q; ++m) {
                        float a = y[(p + i) * q + m];
                        float b = y[(p + i + h) * q + m];
                        y[(p + i) * q + m] = a + b;
                        y[(p + i + h) * q + m] = a - b;
                    }
                }
            }
        }
        float inv_sq = 1.0f / sqrtf((float)p2);
        for (size_t c = 0U; c < y_cols; ++c) y[c] *= inv_sq;
    } else if (block_size > 1U) {
        float inv_sq = 1.0f / sqrtf((float)block_size);
        for (size_t off = 0U; off < y_cols; off += block_size) {
            for (size_t h = 1U; h < block_size; h <<= 1U) {
                for (size_t p = 0U; p < block_size; p += 2U * h) {
                    for (size_t i = 0U; i < h; ++i) {
                        float a = y[off + p + i];
                        float b = y[off + p + i + h];
                        y[off + p + i] = a + b;
                        y[off + p + i + h] = a - b;
                    }
                }
            }
            for (size_t i = 0U; i < block_size; ++i) y[off + i] *= inv_sq;
        }
    }
    if (inverse && suh) {
        for (size_t c = 0U; c < y_cols; ++c) y[c] *= suh[c];
    }
}

static void add_store_view_1d(velri_graph *g, velri_device_id dev, velri_storage_kind kind,
                              velri_dtype dt, size_t n, velri_storage_id *sid,
                              velri_view_id *vid) {
    velri_storage_desc sd = {
        .kind = kind,
        .dtype = dt,
        .byte_size = n * velri_dtype_bytes(dt),
        .align = 64U,
        .device_id = dev,
    };
    CHECK_OK(velri_graph_add_storage(g, &sd, sid), "add_storage 1d");
    velri_tensor_view tv;
    size_t d[1] = {n};
    CHECK_OK(velri_tensor_view_contiguous(*sid, dt, 1U, d, 0U, &tv), "view 1d");
    CHECK_OK(velri_graph_add_view(g, &tv, vid), "add_view 1d");
}

static void add_store_view_2d(velri_graph *g, velri_device_id dev, velri_storage_kind kind,
                              velri_dtype dt, size_t r, size_t c, velri_storage_id *sid,
                              velri_view_id *vid) {
    velri_storage_desc sd = {
        .kind = kind,
        .dtype = dt,
        .byte_size = r * c * velri_dtype_bytes(dt),
        .align = 64U,
        .device_id = dev,
    };
    CHECK_OK(velri_graph_add_storage(g, &sd, sid), "add_storage 2d");
    velri_tensor_view tv;
    size_t d[2] = {r, c};
    CHECK_OK(velri_tensor_view_contiguous(*sid, dt, 2U, d, 0U, &tv), "view 2d");
    CHECK_OK(velri_graph_add_view(g, &tv, vid), "add_view 2d");
}

/* ---- Test 1: Generalized FWHT / Inner-DCT across CPU + Vulkan ---- */

static void run_fwht_case(velri_context *ctx, velri_device_id dev, size_t rows, size_t x_cols,
                          size_t y_cols, size_t bs, bool inverse, bool use_suh, bool suh_f16) {
    velri_graph *g = nullptr;
    CHECK_OK(velri_graph_create(&g), "graph_create");

    velri_storage_id s_x, s_suh = VELRI_INVALID_ID, s_y;
    velri_view_id v_x, v_suh = VELRI_INVALID_ID, v_y;
    add_store_view_2d(g, dev, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, rows, x_cols, &s_x, &v_x);
    if (use_suh) {
        add_store_view_1d(g, dev, VELRI_STORAGE_INPUT, suh_f16 ? VELRI_DTYPE_F16 : VELRI_DTYPE_F32,
                          y_cols, &s_suh, &v_suh);
    }
    add_store_view_2d(g, dev, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, rows, y_cols, &s_y, &v_y);

    velri_op_desc op;
    memset(&op, 0, sizeof(op));
    op.kind = VELRI_OP_FWHT;
    op.num_inputs = use_suh ? 2U : 1U;
    op.num_outputs = 1U;
    for (uint32_t i = 0U; i < VELRI_OP_MAX_INPUTS; ++i) op.inputs[i] = VELRI_INVALID_ID;
    op.inputs[0] = v_x;
    if (use_suh) {
        op.inputs[1] = v_suh;
        op.attr.fwht.suh_dtype = suh_f16 ? VELRI_DTYPE_F16 : VELRI_DTYPE_F32;
    }
    op.outputs[0] = v_y;
    op.attr.fwht.block_size = bs;
    op.attr.fwht.inverse = inverse;
    CHECK_OK(velri_graph_add_op(g, &op, dev, nullptr), "add fwht op");

    velri_plan *plan = nullptr;
    CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "fwht plan");
    velri_slot *slot = nullptr;
    CHECK_OK(velri_slot_create(plan, &slot), "fwht slot");

    uint64_t seed = 0x12345678ULL ^ (uint64_t)y_cols ^ ((uint64_t)bs << 16U) ^ (inverse ? 1ULL : 0ULL);
    float *hx = (float *)malloc(rows * x_cols * sizeof(float));
    float *hy = (float *)calloc(rows * y_cols, sizeof(float));
    float *ref = (float *)malloc(rows * y_cols * sizeof(float));
    float *suh_f32 = use_suh ? (float *)malloc(y_cols * sizeof(float)) : nullptr;
    uint16_t *suh_h = (use_suh && suh_f16) ? (uint16_t *)malloc(y_cols * sizeof(uint16_t)) : nullptr;

    for (size_t i = 0U; i < rows * x_cols; ++i) hx[i] = rng_f32(&seed, -1.5f, 1.5f);
    if (use_suh) {
        for (size_t i = 0U; i < y_cols; ++i) {
            float v = (rng_u32(&seed) & 1U) ? 0.75f : -1.25f;
            if (suh_f16) {
                suh_h[i] = f32_to_f16(v);
                suh_f32[i] = f16_to_f32(suh_h[i]);
            } else {
                suh_f32[i] = v;
            }
        }
    }

    CHECK_OK(velri_slot_bind_host(slot, s_x, hx, rows * x_cols * sizeof(float)), "bind x");
    if (use_suh) {
        if (suh_f16) {
            CHECK_OK(velri_slot_bind_host(slot, s_suh, suh_h, y_cols * sizeof(uint16_t)), "bind suh f16");
        } else {
            CHECK_OK(velri_slot_bind_host(slot, s_suh, suh_f32, y_cols * sizeof(float)), "bind suh f32");
        }
    }
    CHECK_OK(velri_slot_bind_host(slot, s_y, hy, rows * y_cols * sizeof(float)), "bind y");
    CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "run fwht");

    float max_err = 0.0f;
    for (size_t r = 0U; r < rows; ++r) {
        ref_ortho_fwht(hx + r * x_cols, x_cols, suh_f32, ref + r * y_cols, y_cols, bs, inverse);
        for (size_t c = 0U; c < y_cols; ++c) {
            float e = fabsf(hy[r * y_cols + c] - ref[r * y_cols + c]);
            if (e > max_err) max_err = e;
        }
    }
    if (max_err > 1e-4f) {
        fprintf(stderr, "FWHT mismatch dev=%u rows=%zu x=%zu y=%zu bs=%zu inv=%d err=%g\n",
                dev, rows, x_cols, y_cols, bs, (int)inverse, max_err);
        exit(1);
    }

    free(hx);
    free(hy);
    free(ref);
    free(suh_f32);
    free(suh_h);
    velri_slot_destroy(slot);
    velri_plan_destroy(plan);
    velri_graph_destroy(g);
}

static void test_inner_dct_canonical_vector(velri_context *ctx, velri_device_id dev) {
    velri_graph *g = nullptr;
    CHECK_OK(velri_graph_create(&g), "graph");

    velri_storage_id s_x, s_y;
    velri_view_id v_x, v_y;
    add_store_view_2d(g, dev, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, 1U, 768U, &s_x, &v_x);
    add_store_view_2d(g, dev, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, 1U, 768U, &s_y, &v_y);

    velri_op_desc op;
    memset(&op, 0, sizeof(op));
    op.kind = VELRI_OP_FWHT;
    op.num_inputs = 1U;
    op.num_outputs = 1U;
    for (uint32_t i = 0U; i < VELRI_OP_MAX_INPUTS; ++i) op.inputs[i] = VELRI_INVALID_ID;
    op.inputs[0] = v_x;
    op.outputs[0] = v_y;
    op.attr.fwht.block_size = 0U;
    op.attr.fwht.inverse = true;
    CHECK_OK(velri_graph_add_op(g, &op, dev, nullptr), "add canonical 768");

    velri_plan *plan = nullptr;
    CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "plan 768");
    velri_slot *slot = nullptr;
    CHECK_OK(velri_slot_create(plan, &slot), "slot 768");

    float e1[768] = {0};
    e1[1] = 1.0f;
    float out[768] = {0};
    CHECK_OK(velri_slot_bind_host(slot, s_x, e1, sizeof(e1)), "bind e1");
    CHECK_OK(velri_slot_bind_host(slot, s_y, out, sizeof(out)), "bind out");
    CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "run 768");

    float ref0 = sqrtf(2.0f) / 32.0f;
    CHECK(fabsf(out[0] - ref0) < 1e-6f, "K=768 e1[0] == sqrt(2)/32");
    CHECK(fabsf(out[1] - 0.0f) < 1e-6f, "K=768 e1[1] == 0");
    CHECK(fabsf(out[2] + ref0) < 1e-6f, "K=768 e1[2] == -sqrt(2)/32");

    velri_slot_destroy(slot);
    velri_plan_destroy(plan);
    velri_graph_destroy(g);
}

/* ---- Test 2: VTQ Trellis 16x256 Plugin Parity (Portable, AVX2, Vulkan Decode & Prefill CoopMat) ---- */

static vtq_trellis_codec_entry make_synth_codec(uint8_t k_bits, uint8_t frac, uint8_t nl,
                                                uint8_t h_bits, uint8_t u_layout,
                                                uint16_t st_bytes, uint64_t *seed) {
    vtq_trellis_codec_entry c;
    memset(&c, 0, sizeof(c));
    c.k_bits = k_bits;
    c.frac_kind = frac;
    c.nl = nl;
    c.h_bits = h_bits;
    c.cb_kind = VTQ_TRELLIS_CB_U8;
    c.u_layout = u_layout;
    c.st_bytes = st_bytes;
    c.hdr_offset = (uint16_t)(st_bytes - 16U - (uint32_t)h_bits * 32U);
    c.tab_unit = 1.0f / 64.0f;
    c.gain_unit = 1.0f / 64.0f;
    c.usb_unit = 1.0f / 128.0f;
    uint32_t ng = 1U << h_bits;
    for (uint32_t g = 0U; g < ng; ++g) {
        c.gain_u8[g] = (uint8_t)(24U + g * 19U);
        c.gain_f32[g] = (float)c.gain_u8[g] * c.gain_unit;
    }
    uint32_t u_cnt = 1U << (k_bits - 1U);
    for (uint32_t i = 0U; i < (uint32_t)nl * u_cnt; ++i) {
        c.signed_lut[i] = (int8_t)((int32_t)(rng_u32(seed) % 255U) - 127);
    }
    CHECK(vtq_trellis_codec_valid(&c), "synth codec valid");
    return c;
}

static void run_trellis_linear_on_dev(velri_context *ctx, velri_ext_op_id trellis_id,
                                      velri_device_id dev, uint32_t rows, uint32_t orig_m,
                                      uint32_t padded_m, uint32_t x_cols, uint32_t padded_k,
                                      float *hx, const uint8_t *hw, size_t w_bytes,
                                      const float *hbias, const void *hdrow, bool drow_f16,
                                      const int32_t *hslices, uint32_t num_slices,
                                      uint32_t slice_cols, const vtq_trellis_codec_entry *hcodecs,
                                      uint32_t num_codecs, float *out_y) {
    velri_graph *g = nullptr;
    CHECK_OK(velri_graph_create(&g), "trellis graph");

    velri_storage_id s_x, s_w, s_b = VELRI_INVALID_ID, s_dr, s_sl, s_cb, s_y;
    velri_view_id v_x, v_w, v_b = VELRI_INVALID_ID, v_dr, v_sl, v_cb, v_y;
    add_store_view_2d(g, dev, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, rows, x_cols, &s_x, &v_x);
    add_store_view_1d(g, dev, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_U8, w_bytes, &s_w, &v_w);
    if (hbias) {
        add_store_view_1d(g, dev, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, orig_m, &s_b, &v_b);
    }
    add_store_view_1d(g, dev, VELRI_STORAGE_WEIGHT, drow_f16 ? VELRI_DTYPE_F16 : VELRI_DTYPE_F32,
                      padded_m, &s_dr, &v_dr);
    add_store_view_2d(g, dev, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_I32, num_slices, slice_cols, &s_sl,
                      &v_sl);
    add_store_view_1d(g, dev, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_U8,
                      (size_t)num_codecs * sizeof(vtq_trellis_codec_entry), &s_cb, &v_cb);
    add_store_view_2d(g, dev, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, rows, orig_m, &s_y, &v_y);

    velri_op_desc op;
    memset(&op, 0, sizeof(op));
    op.kind = VELRI_OP_CUSTOM;
    op.num_inputs = 6U;
    op.num_outputs = 1U;
    for (uint32_t i = 0U; i < VELRI_OP_MAX_INPUTS; ++i) op.inputs[i] = VELRI_INVALID_ID;
    op.inputs[0] = v_x;
    op.inputs[1] = v_w;
    op.inputs[2] = hbias ? v_b : VELRI_INVALID_ID;
    op.inputs[3] = v_dr;
    op.inputs[4] = v_sl;
    op.inputs[5] = v_cb;
    op.outputs[0] = v_y;
    vtq_trellis_op_params tp = {.padded_m = padded_m, .padded_k = padded_k};
    op.attr.custom.ext_op_id = trellis_id;
    op.attr.custom.params_size = (uint32_t)sizeof(tp);
    memcpy(op.attr.custom.params, &tp, sizeof(tp));
    CHECK_OK(velri_graph_add_op(g, &op, dev, nullptr), "add trellis custom op");

    velri_plan *plan = nullptr;
    CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "prepare trellis plan");
    velri_memory_report rep;
    memset(&rep, 0, sizeof(rep));
    CHECK_OK(velri_plan_memory_report(plan, &rep), "trellis plan memory report");
    for (uint32_t i = 0U; i < rep.num_devices; ++i) {
        CHECK(rep.devices[i].scratch_unpacked_bytes == 0U &&
                  rep.devices[i].scratch_packed_bytes == 0U,
              "VTQ Trellis linear must allocate 0 B scratch");
    }
    CHECK_OK(velri_plan_bind_weight_host(plan, s_w, hw, w_bytes), "bind w");
    if (hbias) {
        CHECK_OK(velri_plan_bind_weight_host(plan, s_b, hbias, (size_t)orig_m * sizeof(float)), "bind b");
    }
    CHECK_OK(velri_plan_bind_weight_host(plan, s_dr, hdrow,
                                         (size_t)padded_m * (drow_f16 ? 2U : 4U)), "bind d_row");
    CHECK_OK(velri_plan_bind_weight_host(plan, s_sl, hslices,
                                         (size_t)num_slices * slice_cols * sizeof(int32_t)), "bind sl");
    CHECK_OK(velri_plan_bind_weight_host(plan, s_cb, hcodecs,
                                         (size_t)num_codecs * sizeof(vtq_trellis_codec_entry)), "bind cb");

    velri_slot *slot = nullptr;
    CHECK_OK(velri_slot_create(plan, &slot), "create slot");
    CHECK_OK(velri_slot_bind_host(slot, s_x, hx, (size_t)rows * x_cols * sizeof(float)), "bind x");
    CHECK_OK(velri_slot_bind_host(slot, s_y, out_y, (size_t)rows * orig_m * sizeof(float)), "bind y");
    CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "run trellis");
    CHECK(velri_slot_last_run_allocs(slot) == 0U, "VTQ Trellis linear 0 hot-path allocs");

    velri_slot_destroy(slot);
    velri_plan_destroy(plan);
    velri_graph_destroy(g);
}

static void test_trellis_cpu_vs_gpu_all_layouts(velri_context *ctx, velri_ext_op_id trellis_id) {
    uint32_t ndev = velri_context_device_count(ctx);
    CHECK(ndev >= 1U, "at least one device");

    /* Create per-ISA host contexts (`base`, and `avx2` / `avx512` when supported by host CPU)
     * to verify exact multi-ISA parity across every compiled variant. */
    const char *isa_names[3] = {"base", "avx2", "avx512"};
    velri_context *isa_ctx[3] = {nullptr, nullptr, nullptr};
    velri_ext_op_id isa_tid[3] = {VELRI_EXT_OP_INVALID_ID, VELRI_EXT_OP_INVALID_ID,
                                  VELRI_EXT_OP_INVALID_ID};
    const char *only_cpu[1] = {"cpu"};
    for (int vi = 0; vi < 3; ++vi) {
        velri_backend_option vopt = {.backend_name = "cpu", .key = "variant", .value = isa_names[vi]};
        velri_context_config vcfg = {
            .options = &vopt,
            .num_options = 1U,
            .enabled_backends = only_cpu,
            .num_enabled_backends = 1U,
        };
        velri_status vst = velri_context_create(&vcfg, &isa_ctx[vi]);
        if (vi == 0) {
            CHECK_OK(vst, "base host ctx");
        } else if (vst == VELRI_ERR_UNSUPPORTED) {
            continue;
        } else {
            CHECK_OK(vst, "optional host ISA ctx");
        }
        CHECK_OK(velri_vtq_register_ext_ops(isa_ctx[vi], &isa_tid[vi]), "register ext op on isa ctx");
    }

    /* Build 10 codecs covering all 6 u_layout, all 4 frac_kind, nl in {4, 8, 16}, h in {1, 2, 3}. */
    uint64_t seed = 0xCAFEBABE12345678ULL;
    vtq_trellis_codec_entry codecs[10];
    codecs[0] = make_synth_codec(2, VTQ_TRELLIS_FRAC_GOSSET84, 16, 1, VTQ_TRELLIS_U_LSB_ONLY, 816, &seed);
    codecs[1] = make_synth_codec(2, VTQ_TRELLIS_FRAC_D4,       16, 1, VTQ_TRELLIS_U_LSB_ONLY, 944, &seed);
    codecs[2] = make_synth_codec(2, VTQ_TRELLIS_FRAC_PLAIN,    16, 1, VTQ_TRELLIS_U_EO1, 1072, &seed);
    codecs[3] = make_synth_codec(3, VTQ_TRELLIS_FRAC_D4_EQ,    16, 1, VTQ_TRELLIS_U_GENERAL_EO_LSB, 1200, &seed);
    codecs[4] = make_synth_codec(3, VTQ_TRELLIS_FRAC_GOSSET84, 16, 2, VTQ_TRELLIS_U_GENERAL_EO_LSB, 1360, &seed);
    codecs[5] = make_synth_codec(3, VTQ_TRELLIS_FRAC_PLAIN,     8, 2, VTQ_TRELLIS_U_GENERAL_EO_LSB, 1616, &seed);
    codecs[6] = make_synth_codec(4, VTQ_TRELLIS_FRAC_PLAIN,    16, 3, VTQ_TRELLIS_U_EO_U2, 2160, &seed);
    codecs[7] = make_synth_codec(5, VTQ_TRELLIS_FRAC_PLAIN,     4, 3, VTQ_TRELLIS_U_EO_U2_EO, 2672, &seed);
    codecs[8] = make_synth_codec(5, VTQ_TRELLIS_FRAC_D4,       16, 2, VTQ_TRELLIS_U_GENERAL_EO_LSB, 2512, &seed);
    codecs[9] = make_synth_codec(6, VTQ_TRELLIS_FRAC_PLAIN,    16, 3, VTQ_TRELLIS_U_EO_U4, 3184, &seed);

    /* 10 slices of 16 rows each = 160 padded_m, test orig_m = 155, padded_k = 512, x_cols = 500. */
    const uint32_t padded_m = 160U;
    const uint32_t orig_m = 155U;
    const uint32_t padded_k = 512U;
    const uint32_t x_cols = 500U;
    const uint32_t nsb = padded_k / 256U;

    int32_t slices[10 * 7];
    size_t total_bytes = 0U;
    for (uint32_t s = 0U; s < 10U; ++s) {
        size_t sl_bytes = (size_t)nsb * codecs[s].st_bytes;
        size_t padded_sl = (sl_bytes + 63U) & ~63U;
        slices[s * 7U + 0U] = (int32_t)(s * 16U);
        slices[s * 7U + 1U] = (int32_t)((s + 1U) * 16U);
        slices[s * 7U + 2U] = (int32_t)s;
        slices[s * 7U + 3U] = (int32_t)total_bytes;
        slices[s * 7U + 4U] = -1;
        slices[s * 7U + 5U] = (int32_t)orig_m;
        slices[s * 7U + 6U] = (int32_t)x_cols;
        total_bytes += padded_sl;
    }

    uint8_t *w_data = (uint8_t *)malloc(total_bytes);
    CHECK(w_data != nullptr, "malloc w_data");
    for (size_t i = 0U; i < total_bytes; ++i) w_data[i] = (uint8_t)(rng_u32(&seed) & 0xFFU);

    uint16_t drow_f16[160];
    float drow_f32[160];
    float bias[155];
    for (uint32_t r = 0U; r < padded_m; ++r) {
        float v = rng_f32(&seed, 0.01f, 0.05f);
        drow_f16[r] = f32_to_f16(v);
        drow_f32[r] = f16_to_f32(drow_f16[r]);
    }
    for (uint32_t r = 0U; r < orig_m; ++r) bias[r] = rng_f32(&seed, -0.5f, 0.5f);

    /* Cover T=1 (fused GEMV), T=4,15 (combined AVX-512 8+4+1 tail), T=16,17,64,73,128,145,512
     * (0-scratch CoopMat F16 prefill, including partial m1 T=73 and partial sub_chunk 1 T=145). */
    const uint32_t test_rows[10] = {1U, 4U, 15U, 16U, 17U, 64U, 73U, 128U, 145U, 512U};
    for (int ri = 0; ri < 10; ++ri) {
        uint32_t rows = test_rows[ri];
        float *hx = (float *)malloc((size_t)rows * x_cols * sizeof(float));
        float *y_base = (float *)malloc((size_t)rows * orig_m * sizeof(float));
        float *y_ref = (float *)malloc((size_t)rows * orig_m * sizeof(float));
        float *y_cur = (float *)malloc((size_t)rows * orig_m * sizeof(float));
        for (size_t i = 0U; i < (size_t)rows * x_cols; ++i) hx[i] = rng_f32(&seed, -1.0f, 1.0f);

        for (int f16_mode = 0; f16_mode < 2; ++f16_mode) {
            const void *dr = f16_mode ? (const void *)drow_f16 : (const void *)drow_f32;
            const float *bi = f16_mode ? bias : nullptr;
            run_trellis_linear_on_dev(isa_ctx[0], isa_tid[0], 0U, rows, orig_m, padded_m, x_cols,
                                      padded_k, hx, w_data, total_bytes, bi, dr, f16_mode != 0,
                                      slices, 10U, 7U, codecs, 10U, y_base);
            run_trellis_linear_on_dev(ctx, trellis_id, 0U, rows, orig_m, padded_m, x_cols, padded_k,
                                      hx, w_data, total_bytes, bi, dr, f16_mode != 0, slices, 10U,
                                      7U, codecs, 10U, y_ref);
            float sum_abs = 0.0f;
            float base_vs_ref_err = 0.0f;
            for (size_t i = 0U; i < (size_t)rows * orig_m; ++i) {
                CHECK(isfinite(y_ref[i]), "trellis output finite");
                sum_abs += fabsf(y_ref[i]);
                float eb = fabsf(y_base[i] - y_ref[i]);
                if (eb > base_vs_ref_err) base_vs_ref_err = eb;
            }
            CHECK(sum_abs > 1.0f, "trellis output non-zero");
            if (base_vs_ref_err > 1e-4f) {
                fprintf(stderr, "Trellis base vs auto mismatch (rows=%u f16=%d): err=%g\n",
                        rows, f16_mode, base_vs_ref_err);
                exit(1);
            }
            for (int vi = 1; vi < 3; ++vi) {
                if (!isa_ctx[vi]) continue;
                run_trellis_linear_on_dev(isa_ctx[vi], isa_tid[vi], 0U, rows, orig_m, padded_m,
                                          x_cols, padded_k, hx, w_data, total_bytes, bi, dr,
                                          f16_mode != 0, slices, 10U, 7U, codecs, 10U, y_cur);
                float isa_err = 0.0f;
                for (size_t i = 0U; i < (size_t)rows * orig_m; ++i) {
                    CHECK(isfinite(y_cur[i]), "trellis ISA output finite");
                    float e = fabsf(y_base[i] - y_cur[i]);
                    if (e > isa_err) isa_err = e;
                }
                if (isa_err > 1e-4f) {
                    fprintf(stderr, "Trellis base vs %s mismatch (rows=%u f16=%d): err=%g\n",
                            isa_names[vi], rows, f16_mode, isa_err);
                    exit(1);
                }
            }

            float tol = (rows >= 16U) ? 2e-2f : 1e-4f;
            for (uint32_t d = 1U; d < ndev; ++d) {
                run_trellis_linear_on_dev(ctx, trellis_id, d, rows, orig_m, padded_m, x_cols,
                                          padded_k, hx, w_data, total_bytes, bi, dr, f16_mode != 0,
                                          slices, 10U, 7U, codecs, 10U, y_cur);
                float max_err = 0.0f;
                for (size_t i = 0U; i < (size_t)rows * orig_m; ++i) {
                    float e = fabsf(y_ref[i] - y_cur[i]);
                    if (e > max_err) max_err = e;
                }
                if (max_err > tol) {
                    fprintf(stderr, "Trellis dev0 vs dev%u mismatch (rows=%u f16=%d): max_err=%g (tol=%g)\n",
                            d, rows, f16_mode, max_err, tol);
                    exit(1);
                }
            }
        }
        free(hx);
        free(y_base);
        free(y_ref);
        free(y_cur);
    }
    free(w_data);

    /* Uniform-slice parity: single slice >= 128 rows covering all fast u_layout decode paths
     * (EO1, EO_U2, EO_U2_EO, EO_U4, LSB_ONLY Gosset84, GENERAL_EO_LSB D4) across T=16,64,128,512
     * with non-multiple orig_m=138 (< padded_m=144) and x_cols=500 (< padded_k=512), 0 B scratch. */
    {
        const uint32_t u_padded_m = 144U;
        const uint32_t u_orig_m = 138U;
        const uint32_t u_padded_k = 512U;
        const uint32_t u_x_cols = 500U;
        const uint32_t u_nbg = u_padded_m / 16U;
        const uint32_t u_nsb = u_padded_k / 256U;
        const uint32_t u_codecs_idx[6] = {0U, 2U, 6U, 7U, 8U, 9U};
        const uint32_t u_rows[6] = {16U, 64U, 73U, 128U, 145U, 512U};
        uint16_t u_dr_f16[144];
        float u_dr_f32[144];
        float u_bias[138];
        for (uint32_t r = 0U; r < u_padded_m; ++r) {
            float v = rng_f32(&seed, 0.01f, 0.05f);
            u_dr_f16[r] = f32_to_f16(v);
            u_dr_f32[r] = f16_to_f32(u_dr_f16[r]);
        }
        for (uint32_t r = 0U; r < u_orig_m; ++r) u_bias[r] = rng_f32(&seed, -0.5f, 0.5f);

        for (int ci = 0; ci < 6; ++ci) {
            const vtq_trellis_codec_entry *c = &codecs[u_codecs_idx[ci]];
            size_t u_wbytes = (size_t)u_nbg * u_nsb * c->st_bytes;
            uint8_t *uw = (uint8_t *)malloc(u_wbytes);
            CHECK(uw != nullptr, "malloc uniform w");
            for (size_t i = 0U; i < u_wbytes; ++i) uw[i] = (uint8_t)(rng_u32(&seed) & 0xFFU);
            int32_t u_sl[7] = {0, (int32_t)u_padded_m, 0, 0, -1, (int32_t)u_orig_m, (int32_t)u_x_cols};

            for (int ri = 0; ri < 6; ++ri) {
                uint32_t rows = u_rows[ri];
                /* Test all 6 T values (incl. non-multiple-of-16 T=73,145) on first 2 codecs,
                 * and T=16, 73, 512 across the remaining 4 codecs. */
                if (ci >= 2 && ri != 0 && ri != 2 && ri != 5) continue;
                float *hx = (float *)malloc((size_t)rows * u_x_cols * sizeof(float));
                float *y_base = (float *)malloc((size_t)rows * u_orig_m * sizeof(float));
                float *y_ref = (float *)malloc((size_t)rows * u_orig_m * sizeof(float));
                float *y_cur = (float *)malloc((size_t)rows * u_orig_m * sizeof(float));
                CHECK(hx && y_base && y_ref && y_cur, "malloc uniform test");
                for (size_t i = 0U; i < (size_t)rows * u_x_cols; ++i) {
                    hx[i] = rng_f32(&seed, -1.0f, 1.0f);
                }
                bool f16_mode = ((ci + ri) & 1) != 0;
                const void *dr = f16_mode ? (const void *)u_dr_f16 : (const void *)u_dr_f32;
                const float *bi = f16_mode ? u_bias : nullptr;

                run_trellis_linear_on_dev(isa_ctx[0], isa_tid[0], 0U, rows, u_orig_m, u_padded_m,
                                          u_x_cols, u_padded_k, hx, uw, u_wbytes, bi, dr, f16_mode,
                                          u_sl, 1U, 7U, c, 1U, y_base);
                run_trellis_linear_on_dev(ctx, trellis_id, 0U, rows, u_orig_m, u_padded_m, u_x_cols,
                                          u_padded_k, hx, uw, u_wbytes, bi, dr, f16_mode, u_sl, 1U,
                                          7U, c, 1U, y_ref);
                float base_err = 0.0f;
                for (size_t i = 0U; i < (size_t)rows * u_orig_m; ++i) {
                    float e = fabsf(y_base[i] - y_ref[i]);
                    if (e > base_err) base_err = e;
                }
                CHECK(base_err <= 1e-4f, "uniform Trellis base vs auto parity");
                for (int vi = 1; vi < 3; ++vi) {
                    if (!isa_ctx[vi]) continue;
                    run_trellis_linear_on_dev(isa_ctx[vi], isa_tid[vi], 0U, rows, u_orig_m,
                                              u_padded_m, u_x_cols, u_padded_k, hx, uw, u_wbytes,
                                              bi, dr, f16_mode, u_sl, 1U, 7U, c, 1U, y_cur);
                    float isa_err = 0.0f;
                    for (size_t i = 0U; i < (size_t)rows * u_orig_m; ++i) {
                        float e = fabsf(y_base[i] - y_cur[i]);
                        if (e > isa_err) isa_err = e;
                    }
                    if (isa_err > 1e-4f) {
                        fprintf(stderr, "Uniform Trellis base vs %s mismatch (codec=%d rows=%u): err=%g\n",
                                isa_names[vi], ci, rows, isa_err);
                        exit(1);
                    }
                }

                for (uint32_t d = 1U; d < ndev; ++d) {
                    run_trellis_linear_on_dev(ctx, trellis_id, d, rows, u_orig_m, u_padded_m,
                                              u_x_cols, u_padded_k, hx, uw, u_wbytes, bi, dr,
                                              f16_mode, u_sl, 1U, 7U, c, 1U, y_cur);
                    float max_err = 0.0f;
                    for (size_t i = 0U; i < (size_t)rows * u_orig_m; ++i) {
                        CHECK(isfinite(y_cur[i]), "uniform CoopMat output finite");
                        float e = fabsf(y_ref[i] - y_cur[i]);
                        if (e > max_err) max_err = e;
                    }
                    if (max_err > 2e-2f) {
                        fprintf(stderr,
                                "Uniform Trellis dev0 vs dev%u mismatch (codec=%d rows=%u f16=%d): "
                                "max_err=%g\n",
                                d, ci, rows, (int)f16_mode, max_err);
                        exit(1);
                    }
                }
                free(hx);
                free(y_base);
                free(y_ref);
                free(y_cur);
            }
            free(uw);
        }
    }

    char isa_summary[64] = "base";
    for (int vi = 1; vi < 3; ++vi) {
        if (isa_ctx[vi]) {
            strncat(isa_summary, "+", sizeof(isa_summary) - strlen(isa_summary) - 1U);
            strncat(isa_summary, isa_names[vi], sizeof(isa_summary) - strlen(isa_summary) - 1U);
            velri_context_destroy(isa_ctx[vi]);
        }
    }
    velri_context_destroy(isa_ctx[0]);
    printf("  [OK] VTQ Trellis plugin parity across %u device(s) (host ISAs [%s] vs 0-scratch SPIR-V decode & CoopMat prefill T=1,4,16,17,64,73,128,145,512; uniform & mixed slices; 0 B scratch)\n",
           ndev, isa_summary);
}

#if __has_include(<velri_lib/backend_vulkan_ext.h>)
static void test_vtq_spirv_provider_zero_scratch(void) {
    const velri_ext_spirv_provider_v1 *prov = velri_vtq_trellis_spirv_provider();
    if (!prov) {
        return;
    }
    CHECK(prov->num_shaders == 2U && prov->query != nullptr && prov->encode != nullptr,
          "VTQ SPIR-V provider exports 2 shaders + query/encode");

    velri_resolved_op op;
    memset(&op, 0, sizeof(op));
    op.raw.kind = VELRI_OP_CUSTOM;
    op.num_inputs = 6U;
    op.num_outputs = 1U;
    op.input_present[0] = true;
    op.input_present[1] = true;
    op.input_present[2] = false;
    op.input_present[3] = true;
    op.input_present[4] = true;
    op.input_present[5] = true;
    op.inputs[0].dims[0] = 145U;
    op.inputs[0].dims[1] = 512U;
    op.inputs[0].strides[0] = 512U;
    op.inputs[3].dtype = VELRI_DTYPE_F16;
    op.inputs[4].dims[0] = 1U;
    op.inputs[4].dims[1] = 7U;
    op.outputs[0].dims[0] = 145U;
    op.outputs[0].dims[1] = 256U;
    op.outputs[0].strides[0] = 256U;
    vtq_trellis_op_params tp = {.padded_m = 256U, .padded_k = 512U};
    op.raw.attr.custom.params_size = (uint32_t)sizeof(tp);
    memcpy(op.raw.attr.custom.params, &tp, sizeof(tp));

    velri_ext_spirv_caps caps = {
        .caps_mask = VELRI_EXT_SPIRV_CAP_FP16_INT8 | VELRI_EXT_SPIRV_CAP_COOPMAT_F16,
        .max_wg_count = {65535U, 65535U, 65535U},
        .max_push_const_bytes = 128U,
        .max_scratch_bytes = 0U,
    };
    size_t scratch_bytes = 12345U;
    uint32_t builtin_mask = 0xDEADBEEFU;
    CHECK_OK(prov->query(&op, &caps, &scratch_bytes, &builtin_mask, nullptr),
             "VTQ SPIR-V query succeeds with 0 scratch budget");
    CHECK(scratch_bytes == 0U, "VTQ SPIR-V query reports 0 B scratch");
    CHECK(builtin_mask == 0U, "VTQ SPIR-V query reports 0 builtin mask");

    velri_ext_spirv_encode_ctx ectx;
    memset(&ectx, 0, sizeof(ectx));
    ectx.op = &op;
    for (uint32_t i = 0U; i < 6U; ++i) ectx.input_bda[i] = 0x10000ULL + (uint64_t)i * 0x1000ULL;
    ectx.output_bda[0] = 0x20000ULL;
    ectx.active_rows = 145U;
    ectx.scratch_bda = 0ULL;
    ectx.scratch_bytes = 0U;
    ectx.allow_scratch = false;
    ectx.caps = caps;

    velri_ext_spirv_stage stages[VELRI_EXT_SPIRV_MAX_STAGES];
    memset(stages, 0, sizeof(stages));
    uint32_t num_stages = 99U;
    size_t scratch_used = 9999U;
    CHECK_OK(prov->encode(&ectx, stages, &num_stages, &scratch_used),
             "VTQ SPIR-V encode succeeds with allow_scratch=false, scratch_bytes=0");
    CHECK(num_stages == 1U, "VTQ SPIR-V encode emits single fused stage");
    CHECK(scratch_used == 0U, "VTQ SPIR-V encode uses 0 B scratch");
    CHECK(stages[0].shader_index == 1U,
          "VTQ SPIR-V encode selects zero-scratch CoopMat prefill shader (index 1) for rows >= 16");

    /* Also verify rows < 16 selects fused decode shader (index 0) with 0 B scratch. */
    ectx.active_rows = 1U;
    CHECK_OK(prov->encode(&ectx, stages, &num_stages, &scratch_used),
             "VTQ SPIR-V decode encode succeeds");
    CHECK(num_stages == 1U && scratch_used == 0U && stages[0].shader_index == 0U,
          "VTQ SPIR-V decode selects shader index 0 with 0 B scratch");

    printf("  [OK] VTQ SPIR-V provider direct query/encode verified (0 B scratch, 1 stage, CoopMat shader index 1)\n");
}
#endif

/* ---- Optional CLI Mode: Verify Real Python-Generated `.vtq` Model Against Reference Logits ---- */

static void verify_vtq_file_against_ref(const char *vtq_path, const char *ref_path) {
    velri_ctx *ctx = nullptr;
    CHECK_RC(velri_ctx_create(nullptr, &ctx), "velri_ctx_create");

    velri_model *model = nullptr;
    velri_rc rc = velri_model_load_file(ctx, vtq_path, &model);
    if (rc != VELRI_RC_OK) {
        fprintf(stderr, "velri_model_load_file failed: %s\n", velri_ctx_last_error(ctx));
        exit(1);
    }

    velri_model_desc desc;
    CHECK_RC(velri_model_get_desc(model, &desc), "get_desc");
    FILE *rf = fopen(ref_path, "rb");
    CHECK(rf != nullptr, "open ref logits");
    float *ref_logits = (float *)malloc((size_t)desc.vocab_size * sizeof(float));
    CHECK(fread(ref_logits, sizeof(float), desc.vocab_size, rf) == desc.vocab_size, "read ref logits");
    fclose(rf);

    const char *placements[3] = {
        "{\"model\":{\"store\":\"ram:0\",\"compute\":\"cpu:0\"}}",
        "{\"model\":{\"store\":\"vram:0\",\"compute\":\"vulkan:0\"}}",
        ("{\"model\":{\"store\":\"ram:0\",\"compute\":\"cpu:0\","
         "\"hidden-layers\":{\"0\":{\"store\":\"vram:0\",\"compute\":\"vulkan:0\"}}}}"),
    };
    const char *names[3] = {"CPU-only", "GPU-only", "Hybrid(CPU+GPU)"};

    uint32_t dev_count = velri_ctx_device_count(ctx);
    int max_p = (dev_count >= 2U) ? 3 : 1;

    const int32_t tokens[4] = {3, 17, 5, 29};
    for (int p = 0; p < max_p; ++p) {
        velri_program_options popts = {
            .placement_json = placements[p],
            .placement_json_len = strlen(placements[p]),
            .max_ctx = 16U,
            .prefill_chunk_size = 8U,
        };
        velri_program *prog = nullptr;
        rc = velri_program_prepare(ctx, model, &popts, &prog);
        if (rc != VELRI_RC_OK) {
            fprintf(stderr, "program_prepare (%s) failed: %s\n", names[p], velri_ctx_last_error(ctx));
            exit(1);
        }
        velri_session *sess = nullptr;
        CHECK_RC(velri_session_create(prog, nullptr, &sess), "session_create");

        /* Test 1: Prefill all 4 tokens at once */
        velri_step_result res;
        memset(&res, 0, sizeof(res));
        CHECK_RC(velri_session_step(sess, tokens, 4U, nullptr, nullptr, &res), "prefill step");
        CHECK(res.logits != nullptr && res.vocab_size == desc.vocab_size, "prefill logits view");
        CHECK(res.last_step_allocs == 0U, "zero hot-path allocs prefill");

        float max_err = 0.0f;
        for (uint32_t v = 0U; v < desc.vocab_size; ++v) {
            float e = fabsf(res.logits[v] - ref_logits[v]);
            if (e > max_err) max_err = e;
        }
        printf("  [%s prefill T=4] max_abs_err = %.3e (allocs=%llu)\n", names[p], max_err,
               (unsigned long long)res.last_step_allocs);
        CHECK(max_err < 1e-4f, "prefill logits match VtqFile.decode_matrix");

        /* Test 2: Token-by-token decode (T=1 x 4) */
        CHECK_RC(velri_session_reset(sess), "session_reset");
        for (int t = 0; t < 4; ++t) {
            memset(&res, 0, sizeof(res));
            CHECK_RC(velri_session_step(sess, &tokens[t], 1U, nullptr, nullptr, &res), "decode step");
            CHECK(res.last_step_allocs == 0U, "zero hot-path allocs decode");
        }
        CHECK(res.logits != nullptr && res.vocab_size == desc.vocab_size, "decode logits view");
        float dec_err = 0.0f;
        for (uint32_t v = 0U; v < desc.vocab_size; ++v) {
            float e = fabsf(res.logits[v] - ref_logits[v]);
            if (e > dec_err) dec_err = e;
        }
        printf("  [%s decode  T=1] max_abs_err = %.3e (replays=%llu)\n", names[p], dec_err,
               (unsigned long long)res.last_step_graph_replays);
        CHECK(dec_err < 1e-4f, "decode logits match VtqFile.decode_matrix");

        CHECK_RC(velri_session_destroy(sess), "session_destroy");
        CHECK_RC(velri_program_destroy(prog), "program_destroy");
    }

    free(ref_logits);
    CHECK_RC(velri_model_destroy(model), "model_destroy");
    CHECK_RC(velri_ctx_destroy(ctx), "ctx_destroy");
}

static void test_trellis_gather_cpu_vs_gpu(velri_context *ctx, velri_ext_op_id gather_id) {
    uint32_t ndev = velri_context_device_count(ctx);
    uint64_t seed = 0x9A73E115ULL;

    const uint32_t orig_m = 45U;   /* Non-multiple of 16 across 2 slices */
    const uint32_t padded_m = 48U;
    const uint32_t padded_k = 512U;
    const uint32_t nsb = padded_k / VTQ_TRELLIS_TILE_COLS;
    const uint32_t max_t = 6U;

    vtq_trellis_codec_entry cbs[2];
    cbs[0] = make_synth_codec(3, VTQ_TRELLIS_FRAC_GOSSET84, 16, 2,
                              VTQ_TRELLIS_U_GENERAL_EO_LSB, 1360, &seed);
    cbs[1] = make_synth_codec(5, VTQ_TRELLIS_FRAC_D4, 16, 2,
                              VTQ_TRELLIS_U_GENERAL_EO_LSB, 2512, &seed);

    /* Slice 0: rows [0, 32) -> 2 bands; Slice 1: rows [32, 48) -> 1 band */
    size_t s0_bytes = (size_t)2U * nsb * cbs[0].st_bytes;
    size_t s0_aligned = (s0_bytes + 63U) & ~(size_t)63U;
    size_t s1_bytes = (size_t)1U * nsb * cbs[1].st_bytes;
    size_t total_bytes = s0_aligned + s1_bytes;

    uint8_t *w_data = (uint8_t *)calloc(1U, total_bytes);
    uint16_t *dr_f16 = (uint16_t *)calloc(padded_m, sizeof(uint16_t));
    float *dr_f32 = (float *)calloc(padded_m, sizeof(float));
    CHECK(w_data && dr_f16 && dr_f32, "alloc gather buffers");

    for (size_t i = 0U; i < s0_bytes; ++i) w_data[i] = (uint8_t)(rng_u32(&seed) & 0xFFU);
    for (size_t i = 0U; i < s1_bytes; ++i) w_data[s0_aligned + i] = (uint8_t)(rng_u32(&seed) & 0xFFU);
    for (uint32_t m = 0U; m < padded_m; ++m) {
        float v = rng_f32(&seed, 0.01f, 0.25f);
        dr_f16[m] = f32_to_f16(v);
        dr_f32[m] = f16_to_f32(dr_f16[m]);
    }

    int32_t slices[10] = {
        0, 32, 0, 0, -1,
        32, 48, 1, (int32_t)s0_aligned, -1,
    };

    /* Include valid rows from both slices, last valid row, and OOB rows (-1, orig_m, 999) */
    int32_t ids[6] = {0, 17, 44, -1, (int32_t)orig_m, 33};
    float *ref_y = (float *)calloc((size_t)max_t * padded_k, sizeof(float));
    CHECK(ref_y != nullptr, "alloc gather ref");

    /* Compute reference by decoding directly via portable host gather */
    vtq_trellis_gather_host_f32(ids, w_data, dr_f16, true, slices, 2U, 5U, cbs, ref_y, padded_k,
                                orig_m, padded_k, 0U, max_t);
    /* Verify OOB rows are exact 0.0f and valid rows are non-zero */
    for (uint32_t c = 0U; c < padded_k; ++c) {
        CHECK(ref_y[3U * padded_k + c] == 0.0f, "negative id zeros row");
        CHECK(ref_y[4U * padded_k + c] == 0.0f, "orig_m id zeros row");
    }
    float row2_norm = 0.0f;
    for (uint32_t c = 0U; c < padded_k; ++c) row2_norm += fabsf(ref_y[2U * padded_k + c]);
    CHECK(row2_norm > 1e-3f, "valid gathered row non-zero");

    for (uint32_t d = 0U; d < ndev; ++d) {
        for (int dr_mode = 0; dr_mode < 2; ++dr_mode) {
            bool is_f16 = (dr_mode == 0);
            velri_graph *g = nullptr;
            CHECK_OK(velri_graph_create(&g), "gather graph");
            velri_storage_id s_ids, s_w, s_dr, s_sl, s_cb, s_y;
            velri_view_id v_ids, v_w, v_dr, v_sl, v_cb, v_y;
            add_store_view_1d(g, d, VELRI_STORAGE_INPUT, VELRI_DTYPE_I32, max_t, &s_ids, &v_ids);
            add_store_view_1d(g, d, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_U8, total_bytes, &s_w, &v_w);
            add_store_view_1d(g, d, VELRI_STORAGE_WEIGHT,
                              is_f16 ? VELRI_DTYPE_F16 : VELRI_DTYPE_F32, padded_m, &s_dr, &v_dr);
            add_store_view_2d(g, d, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_I32, 2U, 5U, &s_sl, &v_sl);
            add_store_view_1d(g, d, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_U8, sizeof(cbs), &s_cb, &v_cb);
            add_store_view_2d(g, d, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, max_t, padded_k, &s_y, &v_y);

            velri_op_desc op;
            memset(&op, 0, sizeof(op));
            op.kind = VELRI_OP_CUSTOM;
            op.dynamic_seq = true;
            op.num_inputs = 5U;
            op.num_outputs = 1U;
            for (uint32_t i = 0U; i < VELRI_OP_MAX_INPUTS; ++i) op.inputs[i] = VELRI_INVALID_ID;
            op.inputs[0] = v_ids;
            op.inputs[1] = v_w;
            op.inputs[2] = v_dr;
            op.inputs[3] = v_sl;
            op.inputs[4] = v_cb;
            op.outputs[0] = v_y;
            vtq_trellis_gather_params gp = {
                .orig_m = orig_m,
                .padded_m = padded_m,
                .padded_k = padded_k,
            };
            op.attr.custom.ext_op_id = gather_id;
            op.attr.custom.params_size = (uint32_t)sizeof(gp);
            memcpy(op.attr.custom.params, &gp, sizeof(gp));
            CHECK_OK(velri_graph_add_op(g, &op, d, nullptr), "add gather op");

            velri_plan *plan = nullptr;
            CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "prepare gather plan");
            CHECK_OK(velri_plan_bind_weight_host(plan, s_w, w_data, total_bytes), "bind w");
            if (is_f16) {
                CHECK_OK(velri_plan_bind_weight_host(plan, s_dr, dr_f16,
                                                     padded_m * sizeof(uint16_t)),
                         "bind dr f16");
            } else {
                CHECK_OK(velri_plan_bind_weight_host(plan, s_dr, dr_f32,
                                                     padded_m * sizeof(float)),
                         "bind dr f32");
            }
            CHECK_OK(velri_plan_bind_weight_host(plan, s_cb, cbs, sizeof(cbs)), "bind cb");
            CHECK_OK(velri_plan_bind_weight_host(plan, s_sl, slices, sizeof(slices)), "bind sl");

            velri_slot *slot = nullptr;
            CHECK_OK(velri_slot_create(plan, &slot), "slot create");
            CHECK_OK(velri_slot_bind_host(slot, s_ids, ids, sizeof(ids)), "bind ids");
            float *out_y = (float *)calloc((size_t)max_t * padded_k, sizeof(float));
            CHECK(out_y != nullptr, "alloc out_y");
            CHECK_OK(velri_slot_bind_host(slot, s_y, out_y,
                                          (size_t)max_t * padded_k * sizeof(float)),
                     "bind out_y");

            /* Test both dynamic seq_len_override = 2 and full max_t = 6 */
            velri_step_params sp = {.has_seq_len = true, .seq_len_override = 2U};
            CHECK_OK(velri_slot_run(slot, &sp, nullptr), "run gather T=2");
            float max_err_2 = 0.0f;
            for (size_t i = 0U; i < 2U * padded_k; ++i) {
                float e = fabsf(out_y[i] - ref_y[i]);
                if (e > max_err_2) max_err_2 = e;
            }
            CHECK(max_err_2 < 1e-6f, "gather T=2 matches ref");

            CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "run gather T=6");
            float max_err_6 = 0.0f;
            for (size_t i = 0U; i < (size_t)max_t * padded_k; ++i) {
                float e = fabsf(out_y[i] - ref_y[i]);
                if (e > max_err_6) max_err_6 = e;
            }
            CHECK(max_err_6 < 1e-6f, "gather T=6 (incl. OOB zeros) matches ref");

            free(out_y);
            velri_slot_destroy(slot);
            velri_plan_destroy(plan);
            velri_graph_destroy(g);
        }
    }
    printf("  [OK] vtq.trellis_gather_16x256 (CPU + Vulkan, F16/F32 d_row, OOB, dynamic seq) on %u device(s)\n",
           ndev);

    free(ref_y);
    free(dr_f32);
    free(dr_f16);
    free(w_data);
}

static void test_trellis_negative_validation(velri_context *ctx, velri_ext_op_id trellis_id,
                                             velri_ext_op_id gather_id) {
    uint32_t ndev = velri_context_device_count(ctx);
    uint64_t seed = 0xBAD0C0DEULL;
    vtq_trellis_codec_entry good_cb =
        make_synth_codec(6, VTQ_TRELLIS_FRAC_PLAIN, 16, 3, VTQ_TRELLIS_U_EO_U4, 3184, &seed);

    vtq_trellis_codec_entry bad_cb = good_cb;
    bad_cb.st_bytes = 560U;
    bad_cb.hdr_offset = 512U;
    CHECK(!vtq_trellis_codec_valid(&bad_cb), "reject truncated st_bytes");

    vtq_trellis_codec_entry bad_ul = good_cb;
    bad_ul.k_bits = 2U;
    CHECK(!vtq_trellis_codec_valid(&bad_ul), "reject mismatched u_layout/k_bits");

    for (uint32_t d = 0U; d < ndev; ++d) {
        velri_graph *g = nullptr;
        CHECK_OK(velri_graph_create(&g), "neg graph");
        velri_storage_id s_x, s_w, s_dr, s_sl, s_cb, s_y;
        velri_view_id v_x, v_w, v_dr, v_sl, v_cb, v_y;
        add_store_view_2d(g, d, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, 1U, 256U, &s_x, &v_x);
        add_store_view_1d(g, d, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_U8, 3184U * 2U, &s_w, &v_w);
        add_store_view_1d(g, d, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, 32U, &s_dr, &v_dr);
        add_store_view_2d(g, d, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_I32, 2U, 5U, &s_sl, &v_sl);
        add_store_view_1d(g, d, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_U8,
                          sizeof(vtq_trellis_codec_entry), &s_cb, &v_cb);
        add_store_view_2d(g, d, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, 1U, 32U, &s_y, &v_y);

        velri_op_desc op;
        memset(&op, 0, sizeof(op));
        op.kind = VELRI_OP_CUSTOM;
        op.num_inputs = 6U;
        op.num_outputs = 1U;
        for (uint32_t i = 0U; i < VELRI_OP_MAX_INPUTS; ++i) op.inputs[i] = VELRI_INVALID_ID;
        op.inputs[0] = v_x;
        op.inputs[1] = v_w;
        op.inputs[3] = v_dr;
        op.inputs[4] = v_sl;
        op.inputs[5] = v_cb;
        op.outputs[0] = v_y;
        vtq_trellis_op_params tp = {.padded_m = 32U, .padded_k = 256U};
        op.attr.custom.ext_op_id = trellis_id;
        op.attr.custom.params_size = (uint32_t)sizeof(tp);
        memcpy(op.attr.custom.params, &tp, sizeof(tp));
        CHECK_OK(velri_graph_add_op(g, &op, d, nullptr), "add neg op");

        velri_plan *plan = nullptr;
        CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "prepare neg plan");
        CHECK(velri_plan_bind_weight_host(plan, s_cb, &bad_cb, sizeof(bad_cb)) == VELRI_ERR_INVALID,
              "bind rejects bad codec");
        CHECK_OK(velri_plan_bind_weight_host(plan, s_cb, &good_cb, sizeof(good_cb)),
                 "bind good codec");
        int32_t overlap_sl[10] = {0, 16, 0, 0, 0, 0, 16, 0, 3184, 0};
        CHECK(velri_plan_bind_weight_host(plan, s_sl, overlap_sl, sizeof(overlap_sl)) ==
                  VELRI_ERR_INVALID,
              "bind rejects overlapping slices");
        int32_t oob_sl[10] = {0, 16, 0, 0, 0, 16, 32, 0, 4096, 0};
        CHECK(velri_plan_bind_weight_host(plan, s_sl, oob_sl, sizeof(oob_sl)) == VELRI_ERR_INVALID,
              "bind rejects OOB slice");
        int32_t ok_sl[10] = {0, 16, 0, 0, 0, 16, 32, 0, 3184, 0};
        CHECK_OK(velri_plan_bind_weight_host(plan, s_sl, ok_sl, sizeof(ok_sl)),
                 "bind accepts valid slices");

        velri_plan_destroy(plan);
        velri_graph_destroy(g);

        /* Also test gather bind-time rejection + non-host UAF safety (free staging immediately after bind) */
        velri_graph *gg = nullptr;
        CHECK_OK(velri_graph_create(&gg), "neg gather graph");
        velri_storage_id gs_ids, gs_w, gs_dr, gs_sl, gs_cb, gs_y;
        velri_view_id gv_ids, gv_w, gv_dr, gv_sl, gv_cb, gv_y;
        add_store_view_1d(gg, d, VELRI_STORAGE_INPUT, VELRI_DTYPE_I32, 2U, &gs_ids, &gv_ids);
        add_store_view_1d(gg, d, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_U8, 3184U * 2U, &gs_w, &gv_w);
        add_store_view_1d(gg, d, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, 32U, &gs_dr, &gv_dr);
        add_store_view_2d(gg, d, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_I32, 2U, 5U, &gs_sl, &gv_sl);
        add_store_view_1d(gg, d, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_U8,
                          sizeof(vtq_trellis_codec_entry), &gs_cb, &gv_cb);
        add_store_view_2d(gg, d, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, 2U, 256U, &gs_y, &gv_y);

        velri_op_desc gop;
        memset(&gop, 0, sizeof(gop));
        gop.kind = VELRI_OP_CUSTOM;
        gop.dynamic_seq = true;
        gop.num_inputs = 5U;
        gop.num_outputs = 1U;
        for (uint32_t i = 0U; i < VELRI_OP_MAX_INPUTS; ++i) gop.inputs[i] = VELRI_INVALID_ID;
        gop.inputs[0] = gv_ids;
        gop.inputs[1] = gv_w;
        gop.inputs[2] = gv_dr;
        gop.inputs[3] = gv_sl;
        gop.inputs[4] = gv_cb;
        gop.outputs[0] = gv_y;
        vtq_trellis_gather_params gp = {.orig_m = 30U, .padded_m = 32U, .padded_k = 256U};
        gop.attr.custom.ext_op_id = gather_id;
        gop.attr.custom.params_size = (uint32_t)sizeof(gp);
        memcpy(gop.attr.custom.params, &gp, sizeof(gp));
        CHECK_OK(velri_graph_add_op(gg, &gop, d, nullptr), "add neg gather op");

        velri_plan *gplan = nullptr;
        CHECK_OK(velri_plan_prepare(ctx, gg, nullptr, &gplan), "prepare neg gather plan");
        velri_device_caps dcaps;
        CHECK_OK(velri_context_device_caps(ctx, d, &dcaps), "device caps");
        if (!dcaps.is_host_memory) {
            /* Bind codecs from a heap buffer and immediately free it to verify zero UAF on subsequent slice bind! */
            vtq_trellis_codec_entry *tmp_cb = (vtq_trellis_codec_entry *)malloc(sizeof(good_cb));
            CHECK(tmp_cb != nullptr, "malloc tmp_cb");
            *tmp_cb = good_cb;
            CHECK_OK(velri_plan_bind_weight_host(gplan, gs_cb, tmp_cb, sizeof(good_cb)),
                     "bind temp heap codec on GPU");
            memset(tmp_cb, 0xA5, sizeof(good_cb));
            free(tmp_cb);
        } else {
            CHECK_OK(velri_plan_bind_weight_host(gplan, gs_cb, &good_cb, sizeof(good_cb)),
                     "bind codec on CPU");
        }
        CHECK(velri_plan_bind_weight_host(gplan, gs_sl, oob_sl, sizeof(oob_sl)) == VELRI_ERR_INVALID,
              "gather bind rejects OOB slice");
        CHECK_OK(velri_plan_bind_weight_host(gplan, gs_sl, ok_sl, sizeof(ok_sl)),
                 "gather bind accepts valid slices");
        velri_plan_destroy(gplan);
        velri_graph_destroy(gg);
    }
    printf("  [OK] Bind-time negative & GPU snapshot-lifetime validation on %u device(s)\n", ndev);
}

/* ---- Test 4: End-to-End VTQ Trellis CUSTOM-op Pure-MatOp Fallback Parity ---- */

typedef struct {
    char name[128];
    const char *dtype_str;
    uint32_t rank;
    size_t dims[4];
    void *data;
    size_t byte_size;
} qtest_tensor;

typedef struct {
    qtest_tensor *items;
    size_t count;
    size_t cap;
} qtest_tensor_list;

static void qtest_push_tensor(qtest_tensor_list *l, const char *name, const char *dtype_str,
                              uint32_t rank, const size_t *dims, void *data, size_t byte_size) {
    if (l->count == l->cap) {
        l->cap = l->cap ? l->cap * 2U : 32U;
        l->items = (qtest_tensor *)realloc(l->items, l->cap * sizeof(*l->items));
        CHECK(l->items != nullptr, "realloc qtest_tensor_list");
    }
    qtest_tensor *t = &l->items[l->count++];
    memset(t, 0, sizeof(*t));
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->dtype_str = dtype_str;
    t->rank = rank;
    for (uint32_t i = 0U; i < rank; ++i) t->dims[i] = dims[i];
    t->data = data;
    t->byte_size = byte_size;
}

static void qtest_add_trellis_weight(qtest_tensor_list *l, const char *base, uint32_t orig_m,
                                     uint32_t orig_k, uint32_t padded_k, int32_t rot_block,
                                     bool add_suh, bool drow_f16, uint32_t codec_idx,
                                     uint32_t st_bytes, uint64_t *seed) {
    uint32_t padded_m = (orig_m + 15U) & ~15U;
    uint32_t nbg = padded_m / 16U;
    uint32_t nsb = padded_k / 256U;
    size_t w_bytes = (size_t)nbg * (size_t)nsb * (size_t)st_bytes;
    uint8_t *w = (uint8_t *)malloc(w_bytes);
    CHECK(w != nullptr, "malloc trellis w");
    for (size_t i = 0U; i < w_bytes; ++i) w[i] = (uint8_t)(rng_u32(seed) & 0xFFU);

    int32_t *sl = (int32_t *)malloc(7U * sizeof(int32_t));
    CHECK(sl != nullptr, "malloc trellis sl");
    sl[0] = 0;
    sl[1] = (int32_t)padded_m;
    sl[2] = (int32_t)codec_idx;
    sl[3] = 0;
    sl[4] = rot_block;
    sl[5] = (int32_t)orig_m;
    sl[6] = (int32_t)orig_k;

    void *dr = nullptr;
    size_t dr_bytes = 0U;
    if (drow_f16) {
        uint16_t *dr16 = (uint16_t *)malloc((size_t)padded_m * sizeof(uint16_t));
        CHECK(dr16 != nullptr, "malloc d_row f16");
        for (uint32_t r = 0U; r < padded_m; ++r) dr16[r] = f32_to_f16(rng_f32(seed, 0.005f, 0.02f));
        dr = dr16;
        dr_bytes = (size_t)padded_m * sizeof(uint16_t);
    } else {
        float *dr32 = (float *)malloc((size_t)padded_m * sizeof(float));
        CHECK(dr32 != nullptr, "malloc d_row f32");
        for (uint32_t r = 0U; r < padded_m; ++r) dr32[r] = rng_f32(seed, 0.005f, 0.02f);
        dr = dr32;
        dr_bytes = (size_t)padded_m * sizeof(float);
    }

    char tname[128];
    size_t d1[1] = {w_bytes};
    snprintf(tname, sizeof(tname), "%s.vtq.data", base);
    qtest_push_tensor(l, tname, "u8", 1U, d1, w, w_bytes);

    size_t dsl[2] = {1U, 7U};
    snprintf(tname, sizeof(tname), "%s.vtq.slices", base);
    qtest_push_tensor(l, tname, "i32", 2U, dsl, sl, 7U * sizeof(int32_t));

    size_t ddr[1] = {padded_m};
    snprintf(tname, sizeof(tname), "%s.vtq.d_row", base);
    qtest_push_tensor(l, tname, drow_f16 ? "f16" : "f32", 1U, ddr, dr, dr_bytes);

    if (add_suh) {
        uint16_t *suh = (uint16_t *)malloc((size_t)padded_k * sizeof(uint16_t));
        CHECK(suh != nullptr, "malloc suh");
        for (uint32_t c = 0U; c < padded_k; ++c) {
            suh[c] = f32_to_f16((rng_u32(seed) & 1U) ? 1.0f : -1.0f);
        }
        size_t dsuh[1] = {padded_k};
        snprintf(tname, sizeof(tname), "%s.vtq.suh", base);
        qtest_push_tensor(l, tname, "f16", 1U, dsuh, suh, (size_t)padded_k * sizeof(uint16_t));
    }
}

static void qtest_write_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFU);
    p[1] = (uint8_t)((v >> 8U) & 0xFFU);
    p[2] = (uint8_t)((v >> 16U) & 0xFFU);
    p[3] = (uint8_t)((v >> 24U) & 0xFFU);
}

static void qtest_write_u64_le(uint8_t *p, uint64_t v) {
    for (unsigned i = 0U; i < 8U; ++i) p[i] = (uint8_t)((v >> (i * 8U)) & 0xFFU);
}

static void qtest_write_vtq(const char *path, const char *extra_footer, const qtest_tensor_list *l) {
    FILE *f = fopen(path, "wb");
    CHECK(f != nullptr, "open synth trellis vtq");
    uint8_t prefix[64] = {0};
    CHECK(fwrite(prefix, 1U, 64U, f) == 64U, "write prefix");
    uint64_t *offs = (uint64_t *)calloc(l->count ? l->count : 1U, sizeof(uint64_t));
    CHECK(offs != nullptr, "alloc offs");
    uint64_t rel = 0U;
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

    size_t cap = 65536U;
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
    qtest_write_u32_le(prefix + 4U, 2U);
    qtest_write_u64_le(prefix + 8U, hdr_off);
    qtest_write_u64_le(prefix + 16U, (uint64_t)pos);
    qtest_write_u64_le(prefix + 24U, 64ULL);
    CHECK(fseek(f, 0, SEEK_SET) == 0, "seek 0");
    CHECK(fwrite(prefix, 1U, 64U, f) == 64U, "write final prefix");
    CHECK(fclose(f) == 0, "close synth trellis vtq");
    free(json);
    free(offs);
}

static velri_status qtest_validate_ok(const velri_resolved_op *op, void *ud) {
    (void)op;
    (void)ud;
    return VELRI_OK;
}

static velri_status qtest_validate_invalid(const velri_resolved_op *op, void *ud) {
    (void)op;
    (void)ud;
    return VELRI_ERR_INVALID;
}

#ifdef VELRI_TEST_WRAP_PROBE
typedef struct {
    bool active;
    uint32_t calls;
    uint32_t fail_on_call;
    velri_status fail_status;
    bool force_unsupported;
} qtest_probe_inject_ctx;

static qtest_probe_inject_ctx g_probe_inject = {0};

extern velri_status __real_velri_format_device_supports_graph(velri_context *vl_ctx,
                                                              const velri_graph *probe_graph);
velri_status __wrap_velri_format_device_supports_graph(velri_context *vl_ctx,
                                                       const velri_graph *probe_graph);
velri_status __wrap_velri_format_device_supports_graph(velri_context *vl_ctx,
                                                       const velri_graph *probe_graph) {
    if (!g_probe_inject.active) {
        return __real_velri_format_device_supports_graph(vl_ctx, probe_graph);
    }
    g_probe_inject.calls++;
    if (g_probe_inject.fail_on_call != 0U &&
        g_probe_inject.calls == g_probe_inject.fail_on_call) {
        return g_probe_inject.fail_status;
    }
    if (g_probe_inject.force_unsupported) {
        return VELRI_ERR_UNSUPPORTED;
    }
    return __real_velri_format_device_supports_graph(vl_ctx, probe_graph);
}
#endif

static velri_graph *qtest_make_custom_probe_graph(velri_ext_op_id op_id, velri_device_id dev) {
    velri_graph *g = nullptr;
    CHECK_OK(velri_graph_create(&g), "create probe graph");
    const size_t d1[1] = {4U};
    velri_storage_desc sd_in = {
        .kind = VELRI_STORAGE_INPUT, .dtype = VELRI_DTYPE_F32, .byte_size = 16U, .align = 64U,
        .device_id = dev,
    };
    velri_storage_desc sd_out = {
        .kind = VELRI_STORAGE_OUTPUT, .dtype = VELRI_DTYPE_F32, .byte_size = 16U, .align = 64U,
        .device_id = dev,
    };
    velri_storage_id sid_in = VELRI_INVALID_ID, sid_out = VELRI_INVALID_ID;
    CHECK_OK(velri_graph_add_storage(g, &sd_in, &sid_in), "add probe input storage");
    CHECK_OK(velri_graph_add_storage(g, &sd_out, &sid_out), "add probe output storage");
    velri_tensor_view tv_in, tv_out;
    CHECK_OK(velri_tensor_view_contiguous(sid_in, VELRI_DTYPE_F32, 1U, d1, 0U, &tv_in), "view in");
    CHECK_OK(velri_tensor_view_contiguous(sid_out, VELRI_DTYPE_F32, 1U, d1, 0U, &tv_out), "view out");
    velri_view_id vid_in = VELRI_INVALID_ID, vid_out = VELRI_INVALID_ID;
    CHECK_OK(velri_graph_add_view(g, &tv_in, &vid_in), "add view in");
    CHECK_OK(velri_graph_add_view(g, &tv_out, &vid_out), "add view out");
    velri_op_desc op;
    memset(&op, 0, sizeof(op));
    op.kind = VELRI_OP_CUSTOM;
    op.num_inputs = 1U;
    op.num_outputs = 1U;
    for (uint32_t i = 0U; i < VELRI_OP_MAX_INPUTS; ++i) op.inputs[i] = VELRI_INVALID_ID;
    op.inputs[0] = vid_in;
    op.outputs[0] = vid_out;
    op.attr.custom.ext_op_id = op_id;
    CHECK_OK(velri_graph_add_op(g, &op, dev, nullptr), "add probe custom op");
    return g;
}

static void qtest_build_synth_llama_vtq(const char *vpath, bool add_i8_tables) {
    enum {
        VOCAB = 30, MAX_POS = 32, HIDDEN = 256, LAYERS = 2, HEADS = 4, KV_HEADS = 2, HD = 64,
        FF = 240
    };
    uint64_t seed = 0x51A7F411BACE1234ULL;
    qtest_tensor_list list = {0};

    /* Tied Trellis embed_tokens + lm_head (Inner-DCT, orig_m=30 < padded_m=32). */
    qtest_add_trellis_weight(&list, "model.embed_tokens", VOCAB, HIDDEN, 256U, -1, true, true, 0U,
                             1072U, &seed);

    for (uint32_t l = 0U; l < LAYERS; ++l) {
        char nm[128];
        size_t dnorm[1] = {HIDDEN};
        float *n1 = (float *)malloc(HIDDEN * sizeof(float));
        float *n2 = (float *)malloc(HIDDEN * sizeof(float));
        CHECK(n1 && n2, "malloc norms");
        for (int i = 0; i < HIDDEN; ++i) {
            n1[i] = 1.0f + rng_f32(&seed, -0.05f, 0.05f);
            n2[i] = 1.0f + rng_f32(&seed, -0.05f, 0.05f);
        }
        snprintf(nm, sizeof(nm), "model.layers.%u.input_layernorm.weight", l);
        qtest_push_tensor(&list, nm, "f32", 1U, dnorm, n1, HIDDEN * sizeof(float));
        snprintf(nm, sizeof(nm), "model.layers.%u.post_attention_layernorm.weight", l);
        qtest_push_tensor(&list, nm, "f32", 1U, dnorm, n2, HIDDEN * sizeof(float));

        /* Layer 0: Block-FWHT (rot_block=256, codec 1, F32 d_row);
         * Layer 1: unrotated (rot_block=0, no suh, codec 0, F16 d_row -> tests K-pad fallback!). */
        int32_t rot = (l == 0U) ? 256 : 0;
        bool suh = (l == 0U);
        bool dr16 = (l == 1U);
        uint32_t ci = (l == 0U) ? 1U : 0U;
        uint32_t stb = (l == 0U) ? 1328U : 1072U;

        snprintf(nm, sizeof(nm), "model.layers.%u.self_attn.q_proj", l);
        qtest_add_trellis_weight(&list, nm, HEADS * HD, HIDDEN, 256U, rot, suh, dr16, ci, stb, &seed);
        snprintf(nm, sizeof(nm), "model.layers.%u.self_attn.k_proj", l);
        qtest_add_trellis_weight(&list, nm, KV_HEADS * HD, HIDDEN, 256U, rot, suh, dr16, ci, stb, &seed);
        snprintf(nm, sizeof(nm), "model.layers.%u.self_attn.v_proj", l);
        qtest_add_trellis_weight(&list, nm, KV_HEADS * HD, HIDDEN, 256U, rot, suh, dr16, ci, stb, &seed);

        float *qb = (float *)malloc((size_t)(HEADS * HD) * sizeof(float));
        float *kb = (float *)malloc((size_t)(KV_HEADS * HD) * sizeof(float));
        float *vb = (float *)malloc((size_t)(KV_HEADS * HD) * sizeof(float));
        CHECK(qb && kb && vb, "malloc qkv bias");
        for (int i = 0; i < HEADS * HD; ++i) qb[i] = rng_f32(&seed, -0.05f, 0.05f);
        for (int i = 0; i < KV_HEADS * HD; ++i) {
            kb[i] = rng_f32(&seed, -0.05f, 0.05f);
            vb[i] = rng_f32(&seed, -0.05f, 0.05f);
        }
        size_t dqb[1] = {HEADS * HD};
        size_t dkvb[1] = {KV_HEADS * HD};
        snprintf(nm, sizeof(nm), "model.layers.%u.self_attn.q_proj.bias", l);
        qtest_push_tensor(&list, nm, "f32", 1U, dqb, qb, (size_t)(HEADS * HD) * sizeof(float));
        snprintf(nm, sizeof(nm), "model.layers.%u.self_attn.k_proj.bias", l);
        qtest_push_tensor(&list, nm, "f32", 1U, dkvb, kb, (size_t)(KV_HEADS * HD) * sizeof(float));
        snprintf(nm, sizeof(nm), "model.layers.%u.self_attn.v_proj.bias", l);
        qtest_push_tensor(&list, nm, "f32", 1U, dkvb, vb, (size_t)(KV_HEADS * HD) * sizeof(float));
        snprintf(nm, sizeof(nm), "model.layers.%u.self_attn.o_proj", l);
        qtest_add_trellis_weight(&list, nm, HIDDEN, HEADS * HD, 256U, rot, suh, dr16, ci, stb, &seed);
        snprintf(nm, sizeof(nm), "model.layers.%u.mlp.gate_proj", l);
        qtest_add_trellis_weight(&list, nm, FF, HIDDEN, 256U, rot, suh, dr16, ci, stb, &seed);
        snprintf(nm, sizeof(nm), "model.layers.%u.mlp.up_proj", l);
        qtest_add_trellis_weight(&list, nm, FF, HIDDEN, 256U, rot, suh, dr16, ci, stb, &seed);
        snprintf(nm, sizeof(nm), "model.layers.%u.mlp.down_proj", l);
        qtest_add_trellis_weight(&list, nm, HIDDEN, FF, 256U, rot, suh, dr16, ci, stb, &seed);
    }

    size_t dnorm[1] = {HIDDEN};
    float *fn = (float *)malloc(HIDDEN * sizeof(float));
    CHECK(fn != nullptr, "malloc final norm");
    for (int i = 0; i < HIDDEN; ++i) fn[i] = 1.0f;
    qtest_push_tensor(&list, "model.norm.weight", "f32", 1U, dnorm, fn, HIDDEN * sizeof(float));

    char footer[4096];
    snprintf(footer, sizeof(footer),
             "\"config\":{\"model_type\":\"llama\",\"vocab_size\":%d,"
             "\"max_position_embeddings\":%d,\"hidden_size\":%d,\"num_hidden_layers\":%d,"
             "\"num_attention_heads\":%d,\"num_key_value_heads\":%d,\"head_dim\":%d,"
             "\"intermediate_size\":%d,\"rms_norm_eps\":1e-5,\"hidden_act\":\"silu\","
             "\"rope_theta\":10000.0,\"tie_word_embeddings\":true,\"attention_bias\":true},"
             "\"quantization\":{\"quant_method\":\"vtq\",\"formats\":["
             "{\"fmt_code\":20,\"gain_u8\":[48,80],\"hw_codebook\":{\"type\":\"u8\",\"qmax\":127,"
             "\"tab_div\":64,\"tab_u8\":[4,12,20,28,36,44,52,60,68,76,84,92,100,108,116,124]}},"
             "{\"fmt_code\":25,\"gain_u8\":[40,76],\"hw_codebook\":{\"type\":\"u8\",\"qmax\":127,"
             "\"tab_div\":64,\"tab_u8\":[3,7,11,15,19,23,27,31,35,39,43,47,51,55,59,63,"
             "67,71,75,79,83,87,91,95,99,103,107,111,115,119,123,127]}}]}",
             VOCAB, MAX_POS, HIDDEN, LAYERS, HEADS, KV_HEADS, HD, FF);

    if (add_i8_tables) {
        /* Qwen4-style I8 n-gram/PLE table and I8 MTP projection next to Trellis projections. */
        size_t dtab[2] = {4U * VOCAB, 128U};
        size_t dmtp[2] = {HIDDEN, HIDDEN};
        int8_t *tab = (int8_t *)malloc(dtab[0] * dtab[1]);
        int8_t *mtp = (int8_t *)malloc(dmtp[0] * dmtp[1]);
        CHECK(tab && mtp, "malloc i8 tables");
        memset(tab, 5, dtab[0] * dtab[1]);
        memset(mtp, 7, dmtp[0] * dmtp[1]);
        qtest_push_tensor(&list,
                          "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight",
                          "i8", 2U, dtab, tab, dtab[0] * dtab[1]);
        qtest_push_tensor(&list, "mtp.layers.0.self_attn.q_proj.weight", "i8", 2U, dmtp, mtp,
                          dmtp[0] * dmtp[1]);
    }

    qtest_write_vtq(vpath, footer, &list);
    for (size_t i = 0U; i < list.count; ++i) free(list.items[i].data);
    free(list.items);
}

static bool qtest_run_probe_error_propagation(const char *vpath) {
#ifdef VELRI_TEST_WRAP_PROBE
    /* 3d. attach_builder probe-loop error propagation via velri_program_prepare (W2/F2):
     * Drives the per-device `pst != VELRI_ERR_UNSUPPORTED` branches inside
     * `velri_vtq_attach_builder` for BOTH linear and gather probes using test-local
     * `-Wl,--wrap=velri_format_device_supports_graph` (zero hooks in production structs).
     * If either branch is reverted, program_prepare silently falls back to F32 and returns OK. */
    velri_ctx *probe_ctx = nullptr;
    CHECK_RC(velri_ctx_create(nullptr, &probe_ctx), "create probe_ctx");
    velri_model *probe_model = nullptr;
    CHECK_RC(velri_model_load_file(probe_ctx, vpath, &probe_model), "load model on probe_ctx");

    /* 3d-1. Linear probe returns non-UNSUPPORTED error (EXEC) -> propagates out of prepare */
    g_probe_inject = (qtest_probe_inject_ctx){
        .active = true,
        .calls = 0U,
        .fail_on_call = 1U,
        .fail_status = VELRI_ERR_EXEC,
        .force_unsupported = false,
    };
    velri_program *probe_prog = nullptr;
    velri_rc prc = velri_program_prepare(probe_ctx, probe_model, nullptr, &probe_prog);
    g_probe_inject.active = false;
    CHECK(prc == VELRI_RC_ERR_EXEC && probe_prog == nullptr && g_probe_inject.calls == 1U,
          "attach_builder propagates non-UNSUPPORTED linear probe error out of program_prepare");

    /* 3d-2. Gather probe returns non-UNSUPPORTED error (NOT_FOUND) -> propagates out of prepare */
    g_probe_inject = (qtest_probe_inject_ctx){
        .active = true,
        .calls = 0U,
        .fail_on_call = 2U,
        .fail_status = VELRI_ERR_NOT_FOUND,
        .force_unsupported = false,
    };
    prc = velri_program_prepare(probe_ctx, probe_model, nullptr, &probe_prog);
    g_probe_inject.active = false;
    CHECK(prc == VELRI_RC_ERR_NOT_FOUND && probe_prog == nullptr && g_probe_inject.calls == 2U,
          "attach_builder propagates non-UNSUPPORTED gather probe error out of program_prepare");

    /* 3d-3. Control: UNSUPPORTED from both probes succeeds via pure-MatOp .vtq.deq fallback */
    g_probe_inject = (qtest_probe_inject_ctx){
        .active = true,
        .calls = 0U,
        .fail_on_call = 0U,
        .fail_status = VELRI_OK,
        .force_unsupported = true,
    };
    prc = velri_program_prepare(probe_ctx, probe_model, nullptr, &probe_prog);
    g_probe_inject.active = false;
    CHECK(prc == VELRI_RC_OK && probe_prog != nullptr && g_probe_inject.calls >= 2U,
          "UNSUPPORTED from probes selects pure-MatOp fallback cleanly");
    CHECK(velri_manifest_find_weight(&probe_prog->decode_manifest,
                                     "model.layers.0.self_attn.q_proj.vtq.deq") != nullptr,
          "probe-UNSUPPORTED control binds .vtq.deq fallback weights");
    CHECK_RC(velri_program_destroy(probe_prog), "destroy probe_prog");
    CHECK_RC(velri_model_destroy(probe_model), "destroy probe_model");
    CHECK_RC(velri_ctx_destroy(probe_ctx), "destroy probe_ctx");
    return true;
#else
    (void)vpath;
    return false;
#endif
}

static int run_vtq_probe_error_only(void) {
#ifdef VELRI_TEST_WRAP_PROBE
    char vpath[256];
    snprintf(vpath, sizeof(vpath), "/tmp/velri_vtq_probe_err_%ld.vtq", (long)getpid());
    qtest_build_synth_llama_vtq(vpath, false);
    CHECK(qtest_run_probe_error_propagation(vpath), "probe error propagation ran");
    remove(vpath);
    printf("  [PASS] vtq_probe_error: attach_builder propagates non-UNSUPPORTED linear/gather "
           "probe errors via -Wl,--wrap=velri_format_device_supports_graph\n");
    return 0;
#else
    printf("  [SKIP] vtq_probe_error: requires -Wl,--wrap=velri_format_device_supports_graph "
           "(Linux GCC/Clang).\n");
    return 77;
#endif
}

static void test_vtq_trellis_custom_op_fallback_parity(void) {
    /* Full synthetic 2-layer GQA Llama model in `.vtq` v2 with Trellis-quantized tied embeddings,
     * Inner-DCT / Block-FWHT / unrotated projections, non-multiple orig_m (VOCAB=30 < padded_m=32)
     * and non-multiple orig_k (FF=240 < padded_k=256). Verifies provider-disabled pure-MatOp
     * fallback matches native provider logits within VTQ tolerance (< 1e-4f) on every device. */
    enum { VOCAB = 30 };

    char vpath[256];
    snprintf(vpath, sizeof(vpath), "/tmp/velri_vtq_fallback_%ld.vtq",
#if !defined(_WIN32)
             (long)getpid()
#else
             1L
#endif
    );
    qtest_build_synth_llama_vtq(vpath, false);

    velri_ctx *ectx = nullptr;
    velri_ctx *fb_ctx = nullptr;
    CHECK_RC(velri_ctx_create(nullptr, &ectx), "create engine ctx for provider path");
    CHECK_RC(velri_ctx_create(nullptr, &fb_ctx), "create isolated engine ctx for fallback path");
    /* Disable custom providers on `fb_ctx` ONLY before preparing `ectx` programs, proving
     * per-context isolation (no process-global state leak between contexts). */
    fb_ctx->custom_provider_disable_mask = ~UINT64_C(0);
    velri_model *model = nullptr;
    velri_model *fb_model = nullptr;
    CHECK_RC(velri_model_load_file(ectx, vpath, &model), "load synth trellis vtq (provider ctx)");
    CHECK_RC(velri_model_load_file(fb_ctx, vpath, &fb_model),
             "load synth trellis vtq (fallback ctx)");

    const char *placements[3] = {
        "{\"model\":{\"store\":\"ram:0\",\"compute\":\"cpu:0\"}}",
        "{\"model\":{\"store\":\"vram:0\",\"compute\":\"vulkan:0\"}}",
        ("{\"model\":{\"store\":\"ram:0\",\"compute\":\"cpu:0\","
         "\"hidden-layers\":{\"0\":{\"store\":\"vram:0\",\"compute\":\"vulkan:0\"}}}}"),
    };
    const char *pnames[3] = {"CPU", "Vulkan", "Hybrid(CPU+Vulkan)"};
    uint32_t dev_cnt = velri_ctx_device_count(ectx);
    int num_p = (dev_cnt >= 2U) ? 3 : 1;
    const int32_t toks[4] = {2, 13, 7, 29};
    const velri_sampling_params greedy = {.temperature = 0.0f};

    for (int p = 0; p < num_p; ++p) {
        velri_program_options popts = {
            .placement_json = placements[p],
            .placement_json_len = strlen(placements[p]),
            .max_ctx = 16U,
            .prefill_chunk_size = 8U,
        };

        /* 1. Native provider path on `ectx` (unaffected by `fb_ctx->custom_provider_disable_mask`) */
        velri_program *prov_prog = nullptr;
        CHECK_RC(velri_program_prepare(ectx, model, &popts, &prov_prog), "prepare provider");
        CHECK(velri_manifest_find_weight(&prov_prog->decode_manifest,
                                         "model.layers.0.self_attn.q_proj.vtq.data") != nullptr,
              "provider ctx keeps native quantized weights despite fb_ctx disable mask");
        velri_session *prov_sess = nullptr;
        CHECK_RC(velri_session_create(prov_prog, nullptr, &prov_sess), "session provider");
        velri_step_result prov_pre = {0}, prov_dec = {0};
        CHECK_RC(velri_session_step(prov_sess, toks, 4U, &greedy, nullptr, &prov_pre),
                 "provider prefill");
        float prov_pre_logits[VOCAB];
        memcpy(prov_pre_logits, prov_pre.logits, sizeof(prov_pre_logits));
        int32_t prov_pre_tok = prov_pre.sampled_token;

        CHECK_RC(velri_session_reset(prov_sess), "provider reset");
        for (int t = 0; t < 4; ++t) {
            CHECK_RC(velri_session_step(prov_sess, &toks[t], 1U, &greedy, nullptr, &prov_dec),
                     "provider decode");
        }
        float prov_dec_logits[VOCAB];
        memcpy(prov_dec_logits, prov_dec.logits, sizeof(prov_dec_logits));
        int32_t prov_dec_tok = prov_dec.sampled_token;
        CHECK_RC(velri_session_destroy(prov_sess), "destroy prov_sess");
        CHECK_RC(velri_program_destroy(prov_prog), "destroy prov_prog");

        /* 2. Provider lookup disabled on `fb_ctx` -> pure-MatOp fallback path (dry-run + live) */
        velri_program_options dry_opts = popts;
        dry_opts.dry_run = true;
        velri_program *dry_prog = nullptr;
        CHECK_RC(velri_program_prepare(fb_ctx, fb_model, &dry_opts, &dry_prog),
                 "dry-run fallback");
        CHECK_RC(velri_program_destroy(dry_prog), "destroy dry_prog");

        velri_program *fb_prog = nullptr;
        CHECK_RC(velri_program_prepare(fb_ctx, fb_model, &popts, &fb_prog), "prepare fallback");
        CHECK(velri_manifest_find_weight(&fb_prog->decode_manifest,
                                         "model.layers.0.self_attn.q_proj.vtq.deq") != nullptr,
              "fallback ctx selects pure-MatOp .vtq.deq weights");
        velri_session *fb_sess = nullptr;
        CHECK_RC(velri_session_create(fb_prog, nullptr, &fb_sess), "session fallback");
        velri_step_result fb_pre = {0}, fb_dec = {0};
        CHECK_RC(velri_session_step(fb_sess, toks, 4U, &greedy, nullptr, &fb_pre),
                 "fallback prefill");
        CHECK(fb_pre.last_step_allocs == 0U, "zero hot-path allocs on fallback prefill");
        CHECK(fb_pre.sampled_token == prov_pre_tok, "fallback prefill greedy token matches provider");
        float max_pre_err = 0.0f;
        for (int v = 0; v < VOCAB; ++v) {
            CHECK(isfinite(fb_pre.logits[v]), "fallback prefill logits finite");
            float e = fabsf(fb_pre.logits[v] - prov_pre_logits[v]);
            if (e > max_pre_err) max_pre_err = e;
        }
        CHECK(max_pre_err < 1e-4f, "fallback prefill logits match provider within VTQ tolerance");

        CHECK_RC(velri_session_reset(fb_sess), "fallback reset");
        for (int t = 0; t < 4; ++t) {
            CHECK_RC(velri_session_step(fb_sess, &toks[t], 1U, &greedy, nullptr, &fb_dec),
                     "fallback decode");
            CHECK(fb_dec.last_step_allocs == 0U, "zero hot-path allocs on fallback decode");
        }
        CHECK(fb_dec.sampled_token == prov_dec_tok, "fallback decode greedy token matches provider");
        float max_dec_err = 0.0f;
        for (int v = 0; v < VOCAB; ++v) {
            float e = fabsf(fb_dec.logits[v] - prov_dec_logits[v]);
            if (e > max_dec_err) max_dec_err = e;
        }
        CHECK(max_dec_err < 1e-4f, "fallback decode logits match provider within VTQ tolerance");

        printf("  [OK] VTQ CUSTOM-op pure-MatOp fallback parity [%s]: prefill_err=%.3e decode_err=%.3e\n",
               pnames[p], max_pre_err, max_dec_err);

        CHECK_RC(velri_session_destroy(fb_sess), "destroy fb_sess");
        CHECK_RC(velri_program_destroy(fb_prog), "destroy fb_prog");
    }

    /* 2b. Dual-plan & tied-weight provider-asymmetry parity (Y1):
     * Before Y1, prefill (provider disabled) + decode (provider enabled) declared mismatched
     * WEIGHT sets on the shared store device and failed velri_program_prepare with INVALID. */
    {
        uint32_t cpu_dev = UINT32_MAX, vk_dev = UINT32_MAX;
        for (uint32_t d = 0U; d < dev_cnt; ++d) {
            velri_device_info di;
            CHECK_RC(velri_ctx_device_info(ectx, d, &di), "query device info");
            if (cpu_dev == UINT32_MAX && di.is_host_memory) cpu_dev = d;
            if (vk_dev == UINT32_MAX && !di.is_host_memory) vk_dev = d;
        }
        if (cpu_dev != UINT32_MAX && vk_dev != UINT32_MAX) {
            /* Capture CPU provider baseline logits for comparison. */
            const char *base_pl = "{\"model\":{\"store\":\"ram:0\",\"compute\":\"cpu:0\"}}";
            velri_program_options base_opts = {
                .placement_json = base_pl,
                .placement_json_len = strlen(base_pl),
                .max_ctx = 16U,
                .prefill_chunk_size = 8U,
            };
            velri_program *base_prog = nullptr;
            CHECK_RC(velri_program_prepare(ectx, model, &base_opts, &base_prog), "base prog");
            velri_session *base_sess = nullptr;
            CHECK_RC(velri_session_create(base_prog, nullptr, &base_sess), "base sess");
            velri_step_result base_pre = {0}, base_dec = {0};
            CHECK_RC(velri_session_step(base_sess, toks, 4U, &greedy, nullptr, &base_pre),
                     "base prefill");
            float base_pre_logits[VOCAB];
            memcpy(base_pre_logits, base_pre.logits, sizeof(base_pre_logits));
            int32_t base_pre_tok = base_pre.sampled_token;
            CHECK_RC(velri_session_reset(base_sess), "base reset");
            for (int t = 0; t < 4; ++t) {
                CHECK_RC(velri_session_step(base_sess, &toks[t], 1U, &greedy, nullptr, &base_dec),
                         "base decode");
            }
            float base_dec_logits[VOCAB];
            memcpy(base_dec_logits, base_dec.logits, sizeof(base_dec_logits));
            int32_t base_dec_tok = base_dec.sampled_token;
            CHECK_RC(velri_session_destroy(base_sess), "destroy base sess");
            CHECK_RC(velri_program_destroy(base_prog), "destroy base prog");

            /* Asymmetric context: Vulkan lacks VTQ providers while CPU has native providers. */
            velri_ctx *asym_ctx = nullptr;
            CHECK_RC(velri_ctx_create(nullptr, &asym_ctx), "create asym_ctx");
            asym_ctx->custom_provider_disable_mask = (UINT64_C(1) << vk_dev);
            velri_model *asym_model = nullptr;
            CHECK_RC(velri_model_load_file(asym_ctx, vpath, &asym_model), "load asym_model");

            /* Case A: Dual-plan whole model (prefill=vulkan:0 [no provider], decode=cpu:0 [provider]),
             * tested on both `store: ram:0` (Finding 1 scenario) and `store: vram:0`. */
            const char *dual_pls[2] = {
                "{\"model\":{\"store\":\"vram:0\",\"compute\":\"cpu:0\","
                "\"prefill-compute\":\"vulkan:0\"}}",
                "{\"model\":{\"store\":\"ram:0\",\"compute\":\"cpu:0\","
                "\"prefill-compute\":\"vulkan:0\"}}",
            };
            const char *dual_labels[2] = {"vram:0", "ram:0"};
            for (int di_idx = 0; di_idx < 2; ++di_idx) {
                velri_program_options dual_opts = {
                    .placement_json = dual_pls[di_idx],
                    .placement_json_len = strlen(dual_pls[di_idx]),
                    .max_ctx = 16U,
                    .prefill_chunk_size = 8U,
                };
                velri_program *dp = nullptr;
                CHECK_RC(velri_program_prepare(asym_ctx, asym_model, &dual_opts, &dp),
                         "dual-plan asymmetric prefill(no-prov)/decode(prov) prepare");
                CHECK(dp->has_distinct_prefill, "dual-plan has distinct prefill plan");
                CHECK(velri_manifest_find_weight(&dp->decode_manifest,
                                                 "model.layers.0.self_attn.q_proj.vtq.deq") !=
                              nullptr &&
                          velri_manifest_find_weight(&dp->prefill_manifest,
                                                     "model.layers.0.self_attn.q_proj.vtq.deq") !=
                              nullptr,
                      "both decode and prefill plans choose .vtq.deq uniformly");
                velri_batch_engine *beng = nullptr;
                CHECK_RC(velri_batch_engine_create(dp, nullptr, &beng),
                         "batch engine shares weights with asymmetric dual-plan");
                CHECK_RC(velri_batch_engine_destroy(beng), "destroy batch engine");

                velri_session *ds = nullptr;
                CHECK_RC(velri_session_create(dp, nullptr, &ds), "create dual-plan session");
                velri_step_result dpre = {0}, ddec = {0};
                CHECK_RC(velri_session_step(ds, toks, 4U, &greedy, nullptr, &dpre),
                         "dual-plan prefill");
                CHECK(dpre.last_step_allocs == 0U, "dual-plan prefill 0 allocs");
                CHECK(dpre.sampled_token == base_pre_tok, "dual-plan prefill greedy token matches");
                float max_pre_e = 0.0f;
                for (int v = 0; v < VOCAB; ++v) {
                    CHECK(isfinite(dpre.logits[v]), "dual-plan prefill logits finite");
                    float e = fabsf(dpre.logits[v] - base_pre_logits[v]);
                    if (e > max_pre_e) max_pre_e = e;
                }
                CHECK(max_pre_e < 1e-4f, "dual-plan prefill logits match baseline");

                CHECK_RC(velri_session_reset(ds), "dual-plan reset");
                for (int t = 0; t < 4; ++t) {
                    CHECK_RC(velri_session_step(ds, &toks[t], 1U, &greedy, nullptr, &ddec),
                             "dual-plan decode");
                    CHECK(ddec.last_step_allocs == 0U, "dual-plan decode 0 allocs");
                }
                CHECK(ddec.sampled_token == base_dec_tok, "dual-plan decode greedy token matches");
                float max_dec_e = 0.0f;
                for (int v = 0; v < VOCAB; ++v) {
                    float e = fabsf(ddec.logits[v] - base_dec_logits[v]);
                    if (e > max_dec_e) max_dec_e = e;
                }
                CHECK(max_dec_e < 1e-4f, "dual-plan decode logits match baseline");
                printf("  [OK] VTQ dual-plan asymmetric parity [store=%s prefill=vulkan(no-prov)/decode=cpu(prov)]: prefill_err=%.3e decode_err=%.3e\n",
                       dual_labels[di_idx], max_pre_e, max_dec_e);
                CHECK_RC(velri_session_destroy(ds), "destroy dual-plan session");
                CHECK_RC(velri_program_destroy(dp), "destroy dual-plan program");
            }

            /* Case B: Partial dual-plan (layer 0 prefill=vulkan [no prov], layer 1 all cpu [prov])
             * Layer 0 falls back uniformly across both plans; layer 1 stays quantized on both! */
            const char *hybrid_dual_pl =
                "{\"model\":{\"store\":\"ram:0\",\"compute\":\"cpu:0\","
                "\"hidden-layers\":{\"0\":{\"prefill-compute\":\"vulkan:0\"}}}}";
            velri_program_options hdual_opts = {
                .placement_json = hybrid_dual_pl,
                .placement_json_len = strlen(hybrid_dual_pl),
                .max_ctx = 16U,
                .prefill_chunk_size = 8U,
            };
            velri_program *hdp = nullptr;
            CHECK_RC(velri_program_prepare(asym_ctx, asym_model, &hdual_opts, &hdp),
                     "hybrid dual-plan asymmetric prepare");
            CHECK(velri_manifest_find_weight(&hdp->decode_manifest,
                                             "model.layers.0.self_attn.q_proj.vtq.deq") != nullptr &&
                      velri_manifest_find_weight(&hdp->decode_manifest,
                                                 "model.layers.1.self_attn.q_proj.vtq.data") != nullptr,
                  "hybrid dual-plan: layer 0 uses fallback while CPU-only layer 1 stays quantized");
            CHECK_RC(velri_program_destroy(hdp), "destroy hybrid dual-plan program");

            /* Case C: Tied embed_tokens (cpu:0, prov) + lm_head (vulkan:0, no prov):
             * strictly ONE representation (.vtq.deq) shared across both scopes. */
            const char *tied_asym_pl =
                "{\"model\":{\"store\":\"ram:0\",\"compute\":\"cpu:0\","
                "\"lm-head\":{\"store\":\"ram:0\",\"compute\":\"vulkan:0\"}}}";
            velri_program_options tied_opts = {
                .placement_json = tied_asym_pl,
                .placement_json_len = strlen(tied_asym_pl),
                .max_ctx = 16U,
                .prefill_chunk_size = 8U,
            };
            velri_program *tp = nullptr;
            CHECK_RC(velri_program_prepare(asym_ctx, asym_model, &tied_opts, &tp),
                     "tied embed/lm_head asymmetric prepare");
            CHECK(velri_manifest_find_weight(&tp->decode_manifest,
                                             "model.embed_tokens.vtq.deq") != nullptr &&
                      velri_manifest_find_weight(&tp->decode_manifest,
                                                 "model.embed_tokens.vtq.data") == nullptr,
                  "tied weight uses single .vtq.deq representation when lm_head lacks provider");
            CHECK_RC(velri_program_destroy(tp), "destroy tied asymmetric program");

            CHECK_RC(velri_model_destroy(asym_model), "destroy asym_model");
            CHECK_RC(velri_ctx_destroy(asym_ctx), "destroy asym_ctx");
        } else {
            printf("  [SKIP] VTQ dual-plan & tied-weight asymmetric parity (needs host + non-host device; found %u device(s))\n",
                   dev_cnt);
        }
    }

    /* 2c. Mandatory consumer query contract (W1):
     * attach_builder MUST reject nullptr opts or nullptr opts->query_consumers with INVALID. */
    {
        velri_graph *cg = nullptr;
        velri_model_builder *cb = nullptr;
        CHECK_OK(velri_graph_create(&cg), "create graph for W1 attach_builder check");
        CHECK_OK(velri_mb_create(cg, nullptr, 0U, 0U, nullptr, nullptr, &cb),
                 "create builder for W1 attach_builder check");
        velri_format_builder_ctx bctx;
        memset(&bctx, 0, sizeof(bctx));
        CHECK(velri_vtq_attach_builder(model->format_reader, ectx->vl_ctx, cb, nullptr, &bctx) ==
                  VELRI_RC_ERR_INVALID,
              "attach_builder rejects nullptr opts with INVALID");
        const velri_format_attach_opts null_q_opts = {0};
        CHECK(velri_vtq_attach_builder(model->format_reader, ectx->vl_ctx, cb, &null_q_opts,
                                       &bctx) == VELRI_RC_ERR_INVALID,
              "attach_builder rejects nullptr opts->query_consumers with INVALID");
        velri_mb_destroy(cb);
        velri_graph_destroy(cg);
    }

    CHECK_RC(velri_model_destroy(fb_model), "destroy synth trellis fb_model");
    CHECK_RC(velri_model_destroy(model), "destroy synth trellis model");
    CHECK_RC(velri_ctx_destroy(fb_ctx), "destroy fallback ctx");
    CHECK_RC(velri_ctx_destroy(ectx), "destroy engine ctx");

    /* 3. Device probe status & attach_builder error propagation (Y5):
     * Only VELRI_ERR_UNSUPPORTED means "no provider" (-> fallback). Real errors (INVALID,
     * NOT_FOUND, BUSY, NOMEM) MUST propagate out of velri_format_device_supports_graph() and
     * attach_builder rather than silently triggering F32 fallback. */
    {
        /* 3a. Direct velri_format_device_supports_graph status checks */
        velri_context *vl_ctx = nullptr;
        CHECK_OK(velri_context_create(nullptr, &vl_ctx), "create vl_ctx for probe status checks");
        CHECK(velri_format_device_supports_graph(nullptr, nullptr) == VELRI_ERR_INVALID,
              "probe null args -> VELRI_ERR_INVALID");

        /* Graph targeting an out-of-range device returns VELRI_ERR_NOT_FOUND, not UNSUPPORTED. */
        velri_graph *oob_g = nullptr;
        CHECK_OK(velri_graph_create(&oob_g), "create oob probe graph");
        velri_storage_desc oob_sd = {
            .kind = VELRI_STORAGE_INPUT,
            .dtype = VELRI_DTYPE_F32,
            .byte_size = 16U,
            .align = 64U,
            .device_id = 9999U,
        };
        velri_storage_id oob_sid = VELRI_INVALID_ID;
        CHECK_OK(velri_graph_add_storage(oob_g, &oob_sd, &oob_sid), "add oob storage");
        CHECK(velri_format_device_supports_graph(vl_ctx, oob_g) == VELRI_ERR_NOT_FOUND,
              "probe OOB device -> VELRI_ERR_NOT_FOUND (not UNSUPPORTED)");
        velri_graph_destroy(oob_g);

        /* Valid custom op with 0 providers -> VELRI_ERR_UNSUPPORTED. */
        velri_ext_op_id noprov_id = VELRI_EXT_OP_INVALID_ID;
        velri_ext_op_desc noprov_desc = {
            .name = "test.probe_noprov",
            .validate_op = qtest_validate_ok,
        };
        CHECK_OK(velri_context_register_ext_op(vl_ctx, &noprov_desc, &noprov_id),
                 "register probe_noprov ext op");
        velri_graph *noprov_g = qtest_make_custom_probe_graph(noprov_id, 0U);
        CHECK(velri_format_device_supports_graph(vl_ctx, noprov_g) == VELRI_ERR_UNSUPPORTED,
              "probe providerless custom op -> VELRI_ERR_UNSUPPORTED");
        velri_graph_destroy(noprov_g);

        /* Custom op whose validator fails -> VELRI_ERR_INVALID (not UNSUPPORTED). */
        velri_ext_op_id badop_id = VELRI_EXT_OP_INVALID_ID;
        velri_ext_op_desc badop_desc = {
            .name = "test.probe_badop",
            .validate_op = qtest_validate_invalid,
        };
        CHECK_OK(velri_context_register_ext_op(vl_ctx, &badop_desc, &badop_id),
                 "register probe_badop ext op");
        velri_graph *badop_g = qtest_make_custom_probe_graph(badop_id, 0U);
        CHECK(velri_format_device_supports_graph(vl_ctx, badop_g) == VELRI_ERR_INVALID,
              "probe invalid custom op -> VELRI_ERR_INVALID (not UNSUPPORTED)");
        velri_graph_destroy(badop_g);
        velri_context_destroy(vl_ctx);

        /* 3b. attach_builder propagates BUSY (conflicting ext-op descriptor) via program_prepare */
        velri_ctx *busy_ctx = nullptr;
        CHECK_RC(velri_ctx_create(nullptr, &busy_ctx), "create busy_ctx");
        velri_ext_op_desc conflict_desc = {
            .name = VELRI_VTQ_TRELLIS_EXT_OP_NAME,
            .validate_op = qtest_validate_invalid,
        };
        velri_ext_op_id cid = VELRI_EXT_OP_INVALID_ID;
        CHECK_OK(velri_context_register_ext_op(busy_ctx->vl_ctx, &conflict_desc, &cid),
                 "pre-register conflicting vtq ext op");
        velri_model *busy_model = nullptr;
        CHECK_RC(velri_model_load_file(busy_ctx, vpath, &busy_model), "load model on busy_ctx");
        velri_program *busy_prog = nullptr;
        velri_rc busy_rc = velri_program_prepare(busy_ctx, busy_model, nullptr, &busy_prog);
        CHECK(busy_rc == VELRI_RC_ERR_BUSY && busy_prog == nullptr,
              "attach_builder propagates BUSY instead of silently falling back or returning UNSUPPORTED");
        CHECK_RC(velri_model_destroy(busy_model), "destroy busy_model");
        CHECK_RC(velri_ctx_destroy(busy_ctx), "destroy busy_ctx");

        /* 3c. attach_builder propagates NOMEM (ext-op registry exhausted) via program_prepare */
        velri_ctx *full_ctx = nullptr;
        CHECK_RC(velri_ctx_create(nullptr, &full_ctx), "create full_ctx");
        for (uint32_t i = 0U; i < VELRI_EXT_OP_MAX_REGISTERED; ++i) {
            char dname[32];
            snprintf(dname, sizeof(dname), "test.filler_%u", i);
            velri_ext_op_desc fd = {.name = dname, .validate_op = qtest_validate_ok};
            velri_ext_op_id fid = VELRI_EXT_OP_INVALID_ID;
            CHECK_OK(velri_context_register_ext_op(full_ctx->vl_ctx, &fd, &fid), "fill ext_ops");
        }
        velri_model *full_model = nullptr;
        CHECK_RC(velri_model_load_file(full_ctx, vpath, &full_model), "load model on full_ctx");
        velri_program *full_prog = nullptr;
        velri_rc full_rc = velri_program_prepare(full_ctx, full_model, nullptr, &full_prog);
        CHECK(full_rc == VELRI_RC_ERR_NOMEM && full_prog == nullptr,
              "attach_builder propagates NOMEM instead of silently falling back or returning UNSUPPORTED");
        CHECK_RC(velri_model_destroy(full_model), "destroy full_model");
        CHECK_RC(velri_ctx_destroy(full_ctx), "destroy full_ctx");

        if (qtest_run_probe_error_propagation(vpath)) {
            printf("  [OK] Device probe status & attach_builder error propagation (INVALID / NOT_FOUND / UNSUPPORTED / BUSY / NOMEM / EXEC)\n");
        } else {
            printf("  [SKIP] 3d probe-loop error injection requires -Wl,--wrap (see vtq_probe_error)\n");
        }
    }

    remove(vpath);
}

/* I8 non-projection tables (n-gram/PLE) and I8 MTP weights next to Trellis projections must
 * leave weight_type / is_quantized exactly as detected without them (never flip to W8A8). */
static void test_vtq_weight_type_ignores_i8_tables(void) {
    velri_model_desc descs[2];
    for (int with_tables = 0; with_tables < 2; ++with_tables) {
        char vpath[256];
        snprintf(vpath, sizeof(vpath), "/tmp/velri_vtq_wtype_%d_%ld.vtq", with_tables,
#if !defined(_WIN32)
                 (long)getpid()
#else
                 1L
#endif
        );
        qtest_build_synth_llama_vtq(vpath, with_tables != 0);
        velri_ctx *ectx = nullptr;
        CHECK_RC(velri_ctx_create(nullptr, &ectx), "create ctx for weight_type");
        velri_model *model = nullptr;
        CHECK_RC(velri_model_load_file(ectx, vpath, &model), "load trellis vtq for weight_type");
        CHECK_RC(velri_model_get_desc(model, &descs[with_tables]), "trellis weight_type desc");
        CHECK_RC(velri_model_destroy(model), "destroy weight_type model");
        CHECK_RC(velri_ctx_destroy(ectx), "destroy weight_type ctx");
        remove(vpath);
    }
    CHECK(descs[1].weight_type == descs[0].weight_type && descs[1].weight_type != VELRI_TYPE_W8A8,
          "I8 tables keep Trellis model weight_type unchanged");
    CHECK(descs[1].is_quantized && descs[0].is_quantized, "Trellis model stays is_quantized");
    printf("  [PASS] Trellis .vtq weight_type unchanged by I8 n-gram/MTP tables\n");
}

int main(int argc, char **argv) {
    if (argc == 4 && strcmp(argv[1], "--verify-vtq") == 0) {
        verify_vtq_file_against_ref(argv[2], argv[3]);
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--probe-error") == 0) {
        return run_vtq_probe_error_only();
    }

    velri_context *ctx = nullptr;
    CHECK_OK(velri_context_create(nullptr, &ctx), "context_create");
    velri_ext_op_id trellis_id = VELRI_EXT_OP_INVALID_ID;
    velri_ext_op_id gather_id = VELRI_EXT_OP_INVALID_ID;
    CHECK_OK(velri_vtq_register_ext_ops(ctx, &trellis_id), "register vtq ext ops");
    CHECK_OK(velri_vtq_register_gather_ext_op(ctx, &gather_id), "register vtq gather ext op");
    uint32_t ndev = velri_context_device_count(ctx);
    printf("Testing VTQ plugin + pure FWHT quantization kernels on %u device(s)...\n", ndev);

    for (uint32_t d = 0U; d < ndev; ++d) {
        test_inner_dct_canonical_vector(ctx, d);
        run_fwht_case(ctx, d, 3U, 256U, 256U, 0U, false, true, true);
        run_fwht_case(ctx, d, 3U, 256U, 256U, 0U, true, true, false);
        run_fwht_case(ctx, d, 2U, 768U, 768U, 0U, false, true, true);
        run_fwht_case(ctx, d, 2U, 768U, 768U, 0U, true, true, true);
        run_fwht_case(ctx, d, 2U, 2560U, 2560U, 0U, false, true, true);
        run_fwht_case(ctx, d, 2U, 300U, 512U, 0U, false, true, true);
        run_fwht_case(ctx, d, 1U, 8192U, 8192U, 0U, false, true, true);
        run_fwht_case(ctx, d, 1U, 8192U, 8192U, 0U, true, true, false);
        run_fwht_case(ctx, d, 2U, 300U, 512U, 256U, false, true, true);
        run_fwht_case(ctx, d, 2U, 300U, 512U, 1U, false, true, true);
        printf("  [OK] Generalized FWHT / Inner-DCT on device %u\n", d);
    }

    test_trellis_cpu_vs_gpu_all_layouts(ctx, trellis_id);
#if __has_include(<velri_lib/backend_vulkan_ext.h>)
    test_vtq_spirv_provider_zero_scratch();
#endif
    test_trellis_gather_cpu_vs_gpu(ctx, gather_id);
    test_trellis_negative_validation(ctx, trellis_id, gather_id);
    velri_context_destroy(ctx);
    test_vtq_trellis_custom_op_fallback_parity();
    test_vtq_weight_type_ignores_i8_tables();
    printf("ALL Stage 1+2+3+F4 VTQ plugin, quantization & fallback tests PASSED!\n");
    return 0;
}
