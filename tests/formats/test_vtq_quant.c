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
    c.u_layout = u_layout;
    c.st_bytes = st_bytes;
    c.hdr_offset = (uint16_t)(st_bytes - 16U - (uint32_t)h_bits * 32U);
    c.qmax = 127U;
    c.tab_unit = 1.0f / 64.0f;
    c.gain_unit = 1.0f / 64.0f;
    c.usb_unit = 1.0f / 128.0f;
    uint32_t ng = 1U << h_bits;
    for (uint32_t g = 0U; g < ng; ++g) {
        c.gain_u8[g] = (uint8_t)(24U + g * 19U);
        c.gain_f32[g] = (float)c.gain_u8[g] * c.gain_unit;
    }
    const uint32_t u_cnt = 1U << (k_bits - 1U);
    const uint32_t m_mag = (uint32_t)nl * (u_cnt / 2U);
    if (k_bits == 2U && frac != VTQ_TRELLIS_FRAC_PLAIN && nl == 16U) {
        c.cb_kind = VTQ_TRELLIS_CB_S8_32;
        for (uint32_t i = 0U; i < 32U; ++i) {
            c.hw_ta[i] = (uint8_t)(int8_t)((int32_t)(rng_u32(seed) % 255U) - 127);
        }
        for (uint32_t lb = 0U; lb < 16U; ++lb) {
            for (uint32_t u = 0U; u < 2U; ++u) {
                c.signed_lut[lb * 2U + u] = (int8_t)c.hw_ta[(u << 4U) | lb];
            }
        }
    } else {
        uint8_t canon[256];
        memset(canon, 0, sizeof(canon));
        if (m_mag <= 32U) {
            c.cb_kind = VTQ_TRELLIS_CB_U8;
            for (uint32_t i = 0U; i < m_mag; ++i) {
                uint8_t v = (uint8_t)(rng_u32(seed) % 128U);
                c.hw_ta[i] = v;
                canon[i] = v;
            }
        } else if (k_bits == 4U && nl == 16U) {
            c.cb_kind = VTQ_TRELLIS_CB_AT2_16_16;
            for (uint32_t i = 0U; i < 16U; ++i) {
                c.hw_ta[i] = (uint8_t)(rng_u32(seed) % 80U);
                c.hw_tb[i] = (uint8_t)(rng_u32(seed) % 80U);
            }
            for (uint32_t um = 0U; um < 4U; ++um) {
                for (uint32_t lb = 0U; lb < 16U; ++lb) {
                    uint32_t ia = um | ((lb & 3U) << 2U);
                    uint32_t ib = um | ((lb >> 2U) << 2U);
                    uint32_t sum = (uint32_t)c.hw_ta[ia] + (uint32_t)c.hw_tb[ib];
                    if (sum > c.qmax) sum = c.qmax;
                    canon[(um * 16U) | lb] = (uint8_t)sum;
                }
            }
        } else {
            c.cb_kind = VTQ_TRELLIS_CB_AT2Z_32_32;
            for (uint32_t i = 0U; i < 32U; ++i) {
                c.hw_ta[i] = (uint8_t)(rng_u32(seed) % 80U);
                c.hw_tb[i] = (uint8_t)(rng_u32(seed) % 80U);
            }
            uint32_t u_mag_cnt = 1U << (k_bits - 2U);
            for (uint32_t um = 0U; um < u_mag_cnt; ++um) {
                for (uint32_t lb = 0U; lb < 16U; ++lb) {
                    uint32_t ia = (k_bits == 5U) ? (um | ((lb & 3U) << 3U))
                                                 : (um | ((lb & 1U) << 4U));
                    uint32_t ib = (k_bits == 5U) ? (um | ((lb >> 2U) << 3U))
                                                 : ((um >> 2U) | ((lb >> 1U) << 2U));
                    uint32_t sum = (uint32_t)c.hw_ta[ia] + (uint32_t)c.hw_tb[ib];
                    if (sum > c.qmax) sum = c.qmax;
                    canon[(um * 16U) | lb] = (uint8_t)sum;
                }
            }
        }
        const uint32_t u_mag_mask = (1U << (k_bits - 2U)) - 1U;
        for (uint32_t lb = 0U; lb < (uint32_t)nl; ++lb) {
            for (uint32_t u = 0U; u < u_cnt; ++u) {
                uint32_t neg = (u >> (k_bits - 2U)) & 1U;
                uint32_t u_mag = u & u_mag_mask;
                uint32_t idx = ((u_mag * (uint32_t)nl) | lb) ^ (neg ? (m_mag - 1U) : 0U);
                int32_t mag = (int32_t)canon[idx];
                c.signed_lut[lb * u_cnt + u] = (int8_t)(neg ? -mag : mag);
            }
        }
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

    /* T=1, padded_k=1024, x_cols=1024 Split-K + fast_mode 1/2/3 + qmax<127 (ta+tb>255) parity. */
    {
        const uint32_t sk_orig_m = 64U;
        const uint32_t sk_padded_m = 64U;
        const uint32_t sk_padded_k = 1024U;
        const uint32_t sk_x_cols = 1024U;
        const uint32_t sk_nbg = sk_padded_m / VTQ_TRELLIS_SUPER_ROWS;
        const uint32_t sk_nsb = sk_padded_k / VTQ_TRELLIS_TILE_COLS;

        vtq_trellis_codec_entry sk_codecs[3];
        /* fast_mode 1: k=4, GOSSET84, nl=16, h=2, AT2_16_16, qmax=90, ta+tb > 255. */
        sk_codecs[0] = make_synth_codec(4U, VTQ_TRELLIS_FRAC_GOSSET84, 16U, 2U,
                                        VTQ_TRELLIS_U_GENERAL_EO_LSB, 1872U, &seed);
        sk_codecs[0].qmax = 90U;
        for (uint32_t i = 0U; i < 16U; ++i) {
            sk_codecs[0].hw_ta[i] = (uint8_t)(130U + (rng_u32(&seed) % 120U));
            sk_codecs[0].hw_tb[i] = (uint8_t)(130U + (rng_u32(&seed) % 120U));
        }
        {
            uint8_t canon[64];
            for (uint32_t um = 0U; um < 4U; ++um) {
                for (uint32_t lb = 0U; lb < 16U; ++lb) {
                    uint32_t ia = um | ((lb & 3U) << 2U);
                    uint32_t ib = um | ((lb >> 2U) << 2U);
                    uint32_t sum = (uint32_t)sk_codecs[0].hw_ta[ia] + (uint32_t)sk_codecs[0].hw_tb[ib];
                    if (sum > sk_codecs[0].qmax) sum = sk_codecs[0].qmax;
                    canon[(um * 16U) | lb] = (uint8_t)sum;
                }
            }
            for (uint32_t lb = 0U; lb < 16U; ++lb) {
                for (uint32_t u = 0U; u < 8U; ++u) {
                    uint32_t neg = (u >> 2U) & 1U;
                    uint32_t idx = (((u & 3U) * 16U) | lb) ^ (neg ? 63U : 0U);
                    int32_t mag = (int32_t)canon[idx];
                    sk_codecs[0].signed_lut[lb * 8U + u] = (int8_t)(neg ? -mag : mag);
                }
            }
            CHECK(vtq_trellis_codec_valid(&sk_codecs[0]), "sk codec 0 (qmax=90, ta+tb>255) valid");
        }

        /* fast_mode 2: k=5, GOSSET84, nl=16, h=2, AT2Z_32_32, qmax=90, ta+tb > 255. */
        sk_codecs[1] = make_synth_codec(5U, VTQ_TRELLIS_FRAC_GOSSET84, 16U, 2U,
                                        VTQ_TRELLIS_U_GENERAL_EO_LSB, 2384U, &seed);
        sk_codecs[1].qmax = 90U;
        for (uint32_t i = 0U; i < 32U; ++i) {
            sk_codecs[1].hw_ta[i] = (uint8_t)(135U + (rng_u32(&seed) % 115U));
            sk_codecs[1].hw_tb[i] = (uint8_t)(135U + (rng_u32(&seed) % 115U));
        }
        {
            uint8_t canon[128];
            for (uint32_t um = 0U; um < 8U; ++um) {
                for (uint32_t lb = 0U; lb < 16U; ++lb) {
                    uint32_t ia = um | ((lb & 3U) << 3U);
                    uint32_t ib = um | ((lb >> 2U) << 3U);
                    uint32_t sum = (uint32_t)sk_codecs[1].hw_ta[ia] + (uint32_t)sk_codecs[1].hw_tb[ib];
                    if (sum > sk_codecs[1].qmax) sum = sk_codecs[1].qmax;
                    canon[(um * 16U) | lb] = (uint8_t)sum;
                }
            }
            for (uint32_t lb = 0U; lb < 16U; ++lb) {
                for (uint32_t u = 0U; u < 16U; ++u) {
                    uint32_t neg = (u >> 3U) & 1U;
                    uint32_t idx = (((u & 7U) * 16U) | lb) ^ (neg ? 127U : 0U);
                    int32_t mag = (int32_t)canon[idx];
                    sk_codecs[1].signed_lut[lb * 16U + u] = (int8_t)(neg ? -mag : mag);
                }
            }
            CHECK(vtq_trellis_codec_valid(&sk_codecs[1]), "sk codec 1 (qmax=90, ta+tb>255) valid");
        }

        /* fast_mode 3: k=2, GOSSET84, nl=16, h=1, S8_32. */
        sk_codecs[2] = make_synth_codec(2U, VTQ_TRELLIS_FRAC_GOSSET84, 16U, 1U,
                                        VTQ_TRELLIS_U_LSB_ONLY, 816U, &seed);

        /* Verify stricter vtq_trellis_codec_valid() rejects mismatched cb_kind invariants. */
        {
            vtq_trellis_codec_entry bad = sk_codecs[0];
            bad.cb_kind = VTQ_TRELLIS_CB_S8_32; /* k_bits=4 != 2 */
            CHECK(!vtq_trellis_codec_valid(&bad), "reject CB_S8_32 with k_bits=4");
            bad = sk_codecs[0];
            bad.cb_kind = VTQ_TRELLIS_CB_U8; /* m_mag = 16 * 4 = 64 > 32 */
            CHECK(!vtq_trellis_codec_valid(&bad), "reject CB_U8 with m_mag > 32");
            bad = make_synth_codec(3U, VTQ_TRELLIS_FRAC_PLAIN, 8U, 1U,
                                   VTQ_TRELLIS_U_GENERAL_EO_LSB, 1584U, &seed);
            bad.hw_ta[3] = 128U; /* > 127 for CB_U8 */
            CHECK(!vtq_trellis_codec_valid(&bad), "reject CB_U8 with hw_ta > 127");
            bad = sk_codecs[0];
            bad.nl = 8U; /* AT2_16_16 requires nl=16 */
            CHECK(!vtq_trellis_codec_valid(&bad), "reject AT2_16_16 with nl != 16");
            bad = sk_codecs[1];
            bad.nl = 8U; /* AT2Z_32_32 requires nl=16 */
            CHECK(!vtq_trellis_codec_valid(&bad), "reject AT2Z_32_32 with nl != 16");
        }

        float sk_dr_f32[64];
        uint16_t sk_dr_f16[64];
        float sk_bias[64];
        for (uint32_t r = 0U; r < sk_orig_m; ++r) {
            sk_dr_f32[r] = rng_f32(&seed, 0.25f, 1.75f);
            sk_dr_f16[r] = f32_to_f16(sk_dr_f32[r]);
            sk_bias[r] = rng_f32(&seed, -0.5f, 0.5f);
        }
        float sk_hx[1024];
        for (uint32_t k = 0U; k < sk_x_cols; ++k) sk_hx[k] = rng_f32(&seed, -1.0f, 1.0f);

        for (int ci = 0; ci < 3; ++ci) {
            const vtq_trellis_codec_entry *c = &sk_codecs[ci];
            size_t sk_wbytes = (size_t)sk_nbg * sk_nsb * c->st_bytes;
            uint8_t *sk_w = (uint8_t *)malloc(sk_wbytes);
            CHECK(sk_w != nullptr, "malloc sk w");
            for (size_t i = 0U; i < sk_wbytes; ++i) sk_w[i] = (uint8_t)(rng_u32(&seed) & 0xFFU);
            int32_t sk_sl[7] = {0, (int32_t)sk_padded_m, 0, 0, -1, (int32_t)sk_orig_m, (int32_t)sk_x_cols};

            for (int f16_i = 0; f16_i < 2; ++f16_i) {
                bool f16_mode = (f16_i != 0);
                const void *dr = f16_mode ? (const void *)sk_dr_f16 : (const void *)sk_dr_f32;
                float y_base[64], y_ref[64], y_cur[64];

                run_trellis_linear_on_dev(isa_ctx[0], isa_tid[0], 0U, 1U, sk_orig_m, sk_padded_m,
                                          sk_x_cols, sk_padded_k, sk_hx, sk_w, sk_wbytes, sk_bias,
                                          dr, f16_mode, sk_sl, 1U, 7U, c, 1U, y_base);
                run_trellis_linear_on_dev(ctx, trellis_id, 0U, 1U, sk_orig_m, sk_padded_m,
                                          sk_x_cols, sk_padded_k, sk_hx, sk_w, sk_wbytes, sk_bias,
                                          dr, f16_mode, sk_sl, 1U, 7U, c, 1U, y_ref);
                float max_auto_err = 0.0f;
                for (uint32_t r = 0U; r < sk_orig_m; ++r) {
                    float e = fabsf(y_base[r] - y_ref[r]);
                    if (e > max_auto_err) max_auto_err = e;
                }
                if (max_auto_err > 1e-4f) {
                    fprintf(stderr, "Split-K T=1 base vs auto mismatch (ci=%d f16=%d): err=%g\n",
                            ci, f16_i, max_auto_err);
                    exit(1);
                }
                for (int vi = 1; vi < 3; ++vi) {
                    if (!isa_ctx[vi]) continue;
                    run_trellis_linear_on_dev(isa_ctx[vi], isa_tid[vi], 0U, 1U, sk_orig_m,
                                              sk_padded_m, sk_x_cols, sk_padded_k, sk_hx, sk_w,
                                              sk_wbytes, sk_bias, dr, f16_mode, sk_sl, 1U, 7U, c,
                                              1U, y_cur);
                    float max_simd_err = 0.0f;
                    for (uint32_t r = 0U; r < sk_orig_m; ++r) {
                        float e = fabsf(y_base[r] - y_cur[r]);
                        if (e > max_simd_err) max_simd_err = e;
                    }
                    if (max_simd_err > 1e-4f) {
                        fprintf(stderr, "Split-K T=1 base vs %s mismatch (ci=%d f16=%d): err=%g\n",
                                isa_names[vi], ci, f16_i, max_simd_err);
                        exit(1);
                    }
                }
                for (uint32_t d = 1U; d < ndev; ++d) {
                    run_trellis_linear_on_dev(ctx, trellis_id, d, 1U, sk_orig_m, sk_padded_m,
                                              sk_x_cols, sk_padded_k, sk_hx, sk_w, sk_wbytes,
                                              sk_bias, dr, f16_mode, sk_sl, 1U, 7U, c, 1U, y_cur);
                    float max_gpu_err = 0.0f;
                    for (uint32_t r = 0U; r < sk_orig_m; ++r) {
                        CHECK(isfinite(y_cur[r]), "Split-K T=1 GPU output finite");
                        float e = fabsf(y_ref[r] - y_cur[r]);
                        if (e > max_gpu_err) max_gpu_err = e;
                    }
                    if (max_gpu_err > 1e-4f) {
                        fprintf(stderr,
                                "Split-K T=1 fast_mode CPU vs dev%u mismatch (ci=%d f16=%d): err=%g\n",
                                d, ci, f16_i, max_gpu_err);
                        exit(1);
                    }
                }
            }
            free(sk_w);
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
    CHECK(prov->num_shaders == 4U && prov->query != nullptr && prov->encode != nullptr,
          "VTQ SPIR-V provider exports 4 shaders + query/encode");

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

static void qtest_add_trellis_weight_ex(qtest_tensor_list *l, const char *base, uint32_t orig_m,
                                        uint32_t orig_k, uint32_t padded_k, int32_t rot_block,
                                        int suh_mode, bool drow_f16, uint32_t codec_idx,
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

    if (suh_mode == 1) {
        uint16_t *suh = (uint16_t *)malloc((size_t)padded_k * sizeof(uint16_t));
        CHECK(suh != nullptr, "malloc suh f16");
        for (uint32_t c = 0U; c < padded_k; ++c) {
            suh[c] = f32_to_f16((rng_u32(seed) & 1U) ? 1.0f : -1.0f);
        }
        size_t dsuh[1] = {padded_k};
        snprintf(tname, sizeof(tname), "%s.vtq.suh", base);
        qtest_push_tensor(l, tname, "f16", 1U, dsuh, suh, (size_t)padded_k * sizeof(uint16_t));
    } else if (suh_mode == 2) {
        float *suh = (float *)malloc((size_t)padded_k * sizeof(float));
        CHECK(suh != nullptr, "malloc suh f32");
        for (uint32_t c = 0U; c < padded_k; ++c) {
            suh[c] = (rng_u32(seed) & 1U) ? 1.0f : -1.0f;
        }
        size_t dsuh[1] = {padded_k};
        snprintf(tname, sizeof(tname), "%s.vtq.suh", base);
        qtest_push_tensor(l, tname, "f32", 1U, dsuh, suh, (size_t)padded_k * sizeof(float));
    }
}

static void qtest_add_trellis_weight(qtest_tensor_list *l, const char *base, uint32_t orig_m,
                                     uint32_t orig_k, uint32_t padded_k, int32_t rot_block,
                                     bool add_suh, bool drow_f16, uint32_t codec_idx,
                                     uint32_t st_bytes, uint64_t *seed) {
    qtest_add_trellis_weight_ex(l, base, orig_m, orig_k, padded_k, rot_block, add_suh ? 1 : 0,
                                drow_f16, codec_idx, st_bytes, seed);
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

static size_t qtest_push_dense_mat(qtest_tensor_list *list, const char *name,
                                   const char *dtype_str, size_t r, size_t c, bool is_norm,
                                   uint64_t *seed) {
    const bool is_f16 = (strcmp(dtype_str, "f16") == 0);
    const bool is_bf16 = (strcmp(dtype_str, "bf16") == 0);
    const size_t eb = (is_f16 || is_bf16) ? 2U : 4U;
    size_t elems = r * c;
    size_t bytes = elems * eb;
    void *buf = malloc(bytes);
    CHECK(buf != nullptr, "malloc dense mat");
    for (size_t i = 0U; i < elems; ++i) {
        float v = is_norm ? (1.0f + rng_f32(seed, -0.05f, 0.05f)) : rng_f32(seed, -0.15f, 0.15f);
        if (is_f16) {
            ((uint16_t *)buf)[i] = velri_f32_to_f16(v);
        } else if (is_bf16) {
            ((uint16_t *)buf)[i] = velri_f32_to_bf16(v);
        } else {
            ((float *)buf)[i] = v;
        }
    }
    size_t dims[2] = {r, c};
    qtest_push_tensor(list, name, dtype_str, (c == 1U && is_norm) ? 1U : 2U, dims, buf, bytes);
    return bytes;
}

static void qtest_build_dense_llama_vtq(const char *vpath, const char *dtype_str, bool tied,
                                        size_t *out_embed_bytes) {
    enum {
        VOCAB = 32, MAX_POS = 32, HIDDEN = 64, LAYERS = 1, HEADS = 4, KV_HEADS = 2, HD = 16, FF = 128
    };
    uint64_t seed = 0xD15C0001CAFE0001ULL ^ (uint64_t)(dtype_str[0] * 131) ^ (tied ? 7ULL : 0ULL);
    qtest_tensor_list list = {0};

    size_t emb_b =
        qtest_push_dense_mat(&list, "model.embed_tokens.weight", dtype_str, VOCAB, HIDDEN, false, &seed);
    if (out_embed_bytes) {
        *out_embed_bytes = emb_b;
    }
    qtest_push_dense_mat(&list, "model.layers.0.input_layernorm.weight", dtype_str, HIDDEN, 1U,
                         true, &seed);
    qtest_push_dense_mat(&list, "model.layers.0.post_attention_layernorm.weight", dtype_str, HIDDEN,
                         1U, true, &seed);
    qtest_push_dense_mat(&list, "model.layers.0.self_attn.q_proj.weight", dtype_str, HEADS * HD,
                         HIDDEN, false, &seed);
    qtest_push_dense_mat(&list, "model.layers.0.self_attn.k_proj.weight", dtype_str, KV_HEADS * HD,
                         HIDDEN, false, &seed);
    qtest_push_dense_mat(&list, "model.layers.0.self_attn.v_proj.weight", dtype_str, KV_HEADS * HD,
                         HIDDEN, false, &seed);
    qtest_push_dense_mat(&list, "model.layers.0.self_attn.o_proj.weight", dtype_str, HIDDEN,
                         HEADS * HD, false, &seed);
    qtest_push_dense_mat(&list, "model.layers.0.mlp.gate_proj.weight", dtype_str, FF, HIDDEN, false,
                         &seed);
    qtest_push_dense_mat(&list, "model.layers.0.mlp.up_proj.weight", dtype_str, FF, HIDDEN, false,
                         &seed);
    qtest_push_dense_mat(&list, "model.layers.0.mlp.down_proj.weight", dtype_str, HIDDEN, FF, false,
                         &seed);
    qtest_push_dense_mat(&list, "model.norm.weight", dtype_str, HIDDEN, 1U, true, &seed);
    if (!tied) {
        qtest_push_dense_mat(&list, "lm_head.weight", dtype_str, VOCAB, HIDDEN, false, &seed);
    }

    char footer[1024];
    snprintf(footer, sizeof(footer),
             "\"config\":{\"model_type\":\"llama\",\"vocab_size\":%d,"
             "\"max_position_embeddings\":%d,\"hidden_size\":%d,\"num_hidden_layers\":%d,"
             "\"num_attention_heads\":%d,\"num_key_value_heads\":%d,\"head_dim\":%d,"
             "\"intermediate_size\":%d,\"rms_norm_eps\":1e-5,\"hidden_act\":\"silu\","
             "\"rope_theta\":10000.0,\"tie_word_embeddings\":%s,\"attention_bias\":false}",
             VOCAB, MAX_POS, HIDDEN, LAYERS, HEADS, KV_HEADS, HD, FF, tied ? "true" : "false");
    qtest_write_vtq(vpath, footer, &list);
    for (size_t i = 0U; i < list.count; ++i) free(list.items[i].data);
    free(list.items);
}

static void qtest_build_trellis_llama_vtq_ex(const char *vpath, uint32_t hidden, int32_t embed_rot,
                                             bool tied, size_t *out_embed_disk_bytes) {
    const uint32_t vocab = 30U, max_pos = 32U, layers = 1U, heads = 4U, kv_heads = 2U;
    const uint32_t hd = hidden / heads;
    const uint32_t ff = 240U;
    uint64_t seed = 0x51A7D15C00001234ULL ^ (uint64_t)(embed_rot * 17) ^ (uint64_t)hidden ^
                    (tied ? 3ULL : 0ULL);
    qtest_tensor_list list = {0};

    size_t before = list.count;
    qtest_add_trellis_weight(&list, "model.embed_tokens", vocab, hidden, hidden, embed_rot, true,
                             true, 0U, 1072U, &seed);
    size_t emb_disk = 0U;
    for (size_t i = before; i < list.count; ++i) {
        emb_disk += list.items[i].byte_size;
    }
    if (out_embed_disk_bytes) {
        *out_embed_disk_bytes = emb_disk;
    }

    size_t dnorm[1] = {hidden};
    float *n1 = (float *)malloc((size_t)hidden * sizeof(float));
    float *n2 = (float *)malloc((size_t)hidden * sizeof(float));
    float *fn = (float *)malloc((size_t)hidden * sizeof(float));
    CHECK(n1 && n2 && fn, "malloc trellis norms");
    for (uint32_t i = 0U; i < hidden; ++i) {
        n1[i] = 1.0f + rng_f32(&seed, -0.05f, 0.05f);
        n2[i] = 1.0f + rng_f32(&seed, -0.05f, 0.05f);
        fn[i] = 1.0f;
    }
    qtest_push_tensor(&list, "model.layers.0.input_layernorm.weight", "f32", 1U, dnorm, n1,
                      (size_t)hidden * sizeof(float));
    qtest_push_tensor(&list, "model.layers.0.post_attention_layernorm.weight", "f32", 1U, dnorm, n2,
                      (size_t)hidden * sizeof(float));
    qtest_add_trellis_weight(&list, "model.layers.0.self_attn.q_proj", heads * hd, hidden, hidden,
                             64, true, true, 0U, 1072U, &seed);
    qtest_add_trellis_weight(&list, "model.layers.0.self_attn.k_proj", kv_heads * hd, hidden,
                             hidden, 64, true, true, 0U, 1072U, &seed);
    qtest_add_trellis_weight(&list, "model.layers.0.self_attn.v_proj", kv_heads * hd, hidden,
                             hidden, 64, true, true, 0U, 1072U, &seed);
    qtest_add_trellis_weight(&list, "model.layers.0.self_attn.o_proj", hidden, heads * hd, hidden,
                             64, true, true, 0U, 1072U, &seed);
    qtest_add_trellis_weight(&list, "model.layers.0.mlp.gate_proj", ff, hidden, hidden, 64, true,
                             true, 0U, 1072U, &seed);
    qtest_add_trellis_weight(&list, "model.layers.0.mlp.up_proj", ff, hidden, hidden, 64, true, true,
                             0U, 1072U, &seed);
    qtest_add_trellis_weight(&list, "model.layers.0.mlp.down_proj", hidden, ff, 256U, 64, true, true,
                             0U, 1072U, &seed);
    qtest_push_tensor(&list, "model.norm.weight", "f32", 1U, dnorm, fn,
                      (size_t)hidden * sizeof(float));
    if (!tied) {
        qtest_add_trellis_weight(&list, "lm_head", vocab, hidden, hidden, -1, true, true, 0U, 1072U,
                                 &seed);
    }

    char footer[2048];
    snprintf(footer, sizeof(footer),
             "\"config\":{\"model_type\":\"llama\",\"vocab_size\":%u,"
             "\"max_position_embeddings\":%u,\"hidden_size\":%u,\"num_hidden_layers\":%u,"
             "\"num_attention_heads\":%u,\"num_key_value_heads\":%u,\"head_dim\":%u,"
             "\"intermediate_size\":%u,\"rms_norm_eps\":1e-5,\"hidden_act\":\"silu\","
             "\"rope_theta\":10000.0,\"tie_word_embeddings\":%s,\"attention_bias\":false},"
             "\"quantization\":{\"quant_method\":\"vtq\",\"formats\":["
             "{\"fmt_code\":20,\"gain_u8\":[48,80],\"hw_codebook\":{\"type\":\"u8\",\"qmax\":127,"
             "\"tab_div\":64,\"tab_u8\":[4,12,20,28,36,44,52,60,68,76,84,92,100,108,116,124]}}]}",
             vocab, max_pos, hidden, layers, heads, kv_heads, hd, ff, tied ? "true" : "false");
    qtest_write_vtq(vpath, footer, &list);
    for (size_t i = 0U; i < list.count; ++i) free(list.items[i].data);
    free(list.items);
}

static void verify_disk_vs_mem_model(velri_ctx *ectx, const char *vpath, const char *store_loc,
                                     const char *comp_dev, size_t expected_disk_bytes,
                                     bool expect_weight_reduction, bool test_batch) {
    velri_model *model = nullptr;
    CHECK_RC(velri_model_load_file(ectx, vpath, &model), "load vtq for disk test");
    velri_model_desc md;
    CHECK_RC(velri_model_get_desc(model, &md), "get desc");

    char mem_json[512];
    char disk_json[512];
    snprintf(mem_json, sizeof(mem_json),
             "{\"model\":{\"store\":\"%s\",\"compute\":\"%s\"}}", store_loc, comp_dev);
    snprintf(disk_json, sizeof(disk_json),
             "{\"model\":{\"store\":\"%s\",\"compute\":\"%s\","
             "\"input-layer\":{\"store\":\"disk\"}},\"disk\":{\"io-threads\":4}}",
             store_loc, comp_dev);

    /* Dry-run check first. */
    velri_program_options dry_opts = {
        .max_ctx = 24U,
        .prefill_chunk_size = 4U,
        .dry_run = true,
        .placement_json = disk_json,
        .placement_json_len = strlen(disk_json),
    };
    velri_program *dry_prog = nullptr;
    CHECK_RC(velri_program_prepare(ectx, model, &dry_opts, &dry_prog), "dry-run disk prepare");
    velri_program_mem_report dry_rep;
    CHECK_RC(velri_program_memory_report(dry_prog, &dry_rep), "dry-run disk mem report");
    CHECK(dry_rep.disk_bytes == expected_disk_bytes, "dry-run disk_bytes matches expected");
    char inspect_buf[4096] = {0};
    CHECK(velri_program_inspect(dry_prog, inspect_buf, sizeof(inspect_buf)) > 0U &&
              strstr(inspect_buf, "store=disk") != nullptr &&
              strstr(inspect_buf, "disk=") != nullptr,
          "dry-run inspect displays store=disk and disk= bytes");
    CHECK_RC(velri_program_destroy(dry_prog), "destroy dry-run disk prog");

    /* Live in-memory baseline vs disk-backed program. */
    velri_program_options mem_opts = {
        .max_ctx = 24U,
        .prefill_chunk_size = 4U,
        .placement_json = mem_json,
        .placement_json_len = strlen(mem_json),
    };
    velri_program_options disk_opts = {
        .max_ctx = 24U,
        .prefill_chunk_size = 4U,
        .placement_json = disk_json,
        .placement_json_len = strlen(disk_json),
    };
    velri_program *mem_prog = nullptr, *disk_prog = nullptr;
    CHECK_RC(velri_program_prepare(ectx, model, &mem_opts, &mem_prog), "prepare mem baseline");
    CHECK_RC(velri_program_prepare(ectx, model, &disk_opts, &disk_prog), "prepare disk program");

    velri_program_mem_report mem_rep, disk_rep;
    CHECK_RC(velri_program_memory_report(mem_prog, &mem_rep), "mem report");
    CHECK_RC(velri_program_memory_report(disk_prog, &disk_rep), "disk report");
    CHECK(mem_rep.disk_bytes == 0U && disk_rep.disk_bytes == expected_disk_bytes,
          "live disk_bytes matches expected");
    if (expect_weight_reduction) {
        size_t mem_w = 0U, disk_w = 0U;
        for (uint32_t d = 0U; d < mem_rep.num_devices; ++d) mem_w += mem_rep.devices[d].weight_bytes;
        for (uint32_t d = 0U; d < disk_rep.num_devices; ++d) disk_w += disk_rep.devices[d].weight_bytes;
        CHECK(mem_w >= disk_w && (mem_w - disk_w) == expected_disk_bytes,
              "weight_bytes reduced by exact disk table bytes");
    }

    velri_session *mem_sess = nullptr, *disk_sess = nullptr;
    CHECK_RC(velri_session_create(mem_prog, nullptr, &mem_sess), "create mem sess");
    CHECK_RC(velri_session_create(disk_prog, nullptr, &disk_sess), "create disk sess");

    /* 1. Chunked prefill (10 tokens across 4+4+2 chunks). */
    const int32_t prompt[10] = {1, 5, 12, 3, 27, 8, 19, 0, 14, 6};
    velri_step_result mr = {0}, dr = {0};
    CHECK_RC(velri_session_step(mem_sess, prompt, 10U, nullptr, nullptr, &mr), "mem chunked prefill");
    CHECK_RC(velri_session_step(disk_sess, prompt, 10U, nullptr, nullptr, &dr), "disk chunked prefill");
    CHECK(dr.last_step_allocs == 0ULL, "disk chunked prefill has 0 B hot-path allocs");
    float max_diff = 0.0f;
    for (uint32_t v = 0U; v < md.vocab_size; ++v) {
        float d = fabsf(mr.logits[v] - dr.logits[v]);
        if (d > max_diff) max_diff = d;
    }
    CHECK(max_diff <= 1e-5f, "disk vs mem chunked prefill logits match <= 1e-5");

    /* 2. Single-token decode steps. */
    const int32_t dec_toks[3] = {2, 11, 23};
    for (uint32_t s = 0U; s < 3U; ++s) {
        CHECK_RC(velri_session_step(mem_sess, &dec_toks[s], 1U, nullptr, nullptr, &mr), "mem decode");
        CHECK_RC(velri_session_step(disk_sess, &dec_toks[s], 1U, nullptr, nullptr, &dr), "disk decode");
        CHECK(dr.last_step_allocs == 0ULL, "disk single-token decode has 0 B hot-path allocs");
        max_diff = 0.0f;
        for (uint32_t v = 0U; v < md.vocab_size; ++v) {
            float d = fabsf(mr.logits[v] - dr.logits[v]);
            if (d > max_diff) max_diff = d;
        }
        CHECK(max_diff <= 1e-5f, "disk vs mem single-token decode logits match <= 1e-5");
    }

    /* 3. Multi-token single-chunk prefill after reset. */
    CHECK_RC(velri_session_reset(mem_sess), "reset mem sess");
    CHECK_RC(velri_session_reset(disk_sess), "reset disk sess");
    CHECK_RC(velri_session_step(mem_sess, prompt, 4U, nullptr, nullptr, &mr), "mem 4-tok prefill");
    CHECK_RC(velri_session_step(disk_sess, prompt, 4U, nullptr, nullptr, &dr), "disk 4-tok prefill");
    CHECK(dr.last_step_allocs == 0ULL, "disk 4-tok prefill has 0 B hot-path allocs");
    max_diff = 0.0f;
    for (uint32_t v = 0U; v < md.vocab_size; ++v) {
        float d = fabsf(mr.logits[v] - dr.logits[v]);
        if (d > max_diff) max_diff = d;
    }
    CHECK(max_diff <= 1e-5f, "disk vs mem 4-tok prefill logits match <= 1e-5");

    /* 4. Optional continuous batching (`velri_batch_step`) with disk input-layer. */
    if (test_batch) {
        velri_batch_options bopts = {
            .max_batch_seqs = 2U,
            .max_batch_tokens = 12U,
            .kv_block_size = 4U,
            .num_kv_blocks = 12U,
        };
        velri_batch_engine *beng = nullptr;
        CHECK_RC(velri_batch_engine_create(disk_prog, &bopts, &beng), "create disk batch engine");
        velri_program_mem_report brep;
        CHECK_RC(velri_batch_engine_memory_report(beng, &brep), "disk batch mem report");
        CHECK(brep.disk_bytes == expected_disk_bytes, "batch report preserves disk_bytes");
        uint32_t s0 = 0U, s1 = 0U, c0 = 0U, c1 = 0U;
        CHECK_RC(velri_batch_seq_alloc(beng, prompt, 4U, false, 0ULL, &s0, &c0), "alloc s0");
        CHECK_RC(velri_batch_seq_alloc(beng, prompt, 4U, false, 0ULL, &s1, &c1), "alloc s1");
        const velri_batch_seq_step_in bins[2] = {
            {.seq_id = s0, .token_ids = prompt, .num_tokens = 4U, .want_logits = true},
            {.seq_id = s1, .token_ids = prompt, .num_tokens = 4U, .want_logits = true},
        };
        velri_batch_seq_step_out bouts[2] = {0};
        uint64_t ballocs = 0ULL;
        CHECK_RC(velri_batch_step(beng, bins, 2U, nullptr, bouts, &ballocs), "disk batch step");
        CHECK(ballocs == 0ULL, "disk batch step has 0 B hot-path allocs");
        max_diff = 0.0f;
        for (uint32_t v = 0U; v < md.vocab_size; ++v) {
            float d0 = fabsf(mr.logits[v] - bouts[0].logits[v]);
            float d1 = fabsf(mr.logits[v] - bouts[1].logits[v]);
            if (d0 > max_diff) max_diff = d0;
            if (d1 > max_diff) max_diff = d1;
        }
        CHECK(max_diff <= 1e-5f, "disk batch step logits match mem baseline <= 1e-5");
        CHECK_RC(velri_batch_seq_free(beng, s0), "free s0");
        CHECK_RC(velri_batch_seq_free(beng, s1), "free s1");
        CHECK_RC(velri_batch_engine_destroy(beng), "destroy disk batch engine");
    }

    CHECK_RC(velri_session_destroy(disk_sess), "destroy disk sess");
    CHECK_RC(velri_session_destroy(mem_sess), "destroy mem sess");
    CHECK_RC(velri_program_destroy(disk_prog), "destroy disk prog");
    CHECK_RC(velri_program_destroy(mem_prog), "destroy mem prog");
    CHECK_RC(velri_model_destroy(model), "destroy model");
}

static void test_vtq_disk_aux_int8_direct(void) {
    enum { ROWS = 128U, DIM = 96U };
    char vpath[256];
    snprintf(vpath, sizeof(vpath), "/tmp/velri_vtq_disk_i8_%ld.vtq",
#if !defined(_WIN32)
             (long)getpid()
#else
             1L
#endif
    );

    uint64_t seed = 0xAA11BB22CC33DD44ULL;
    int8_t *qdata = (int8_t *)malloc((size_t)ROWS * (size_t)DIM);
    float *sdata = (float *)malloc((size_t)ROWS * sizeof(float));
    CHECK(qdata && sdata, "malloc aux_int8 table");
    for (uint32_t r = 0U; r < ROWS; ++r) {
        sdata[r] = rng_f32(&seed, 0.001f, 0.05f);
        for (uint32_t c = 0U; c < DIM; ++c) {
            qdata[(size_t)r * DIM + c] = (int8_t)((int32_t)(rng_u32(&seed) % 255U) - 127);
        }
    }

    qtest_tensor_list list = {0};
    size_t d_q[2] = {ROWS, DIM};
    size_t d_s[1] = {ROWS};
    qtest_push_tensor(&list, "model.ple.ngram_embedding.weight", "i8", 2U, d_q, qdata,
                      (size_t)ROWS * (size_t)DIM);
    qtest_push_tensor(&list, "model.ple.ngram_embedding.weight_scale", "f32", 1U, d_s, sdata,
                      (size_t)ROWS * sizeof(float));
    qtest_write_vtq(vpath, "\"config\":{\"model_type\":\"llama\"}", &list);

    const velri_format_vtable *vt = velri_format_find("vtq");
    CHECK(vt && vt->disk_open && vt->disk_query_table && vt->disk_prepare_table &&
              vt->disk_read_rows && vt->disk_close,
          "vtq disk vtable populated");

    char err[256] = {0};
    velri_format_reader *rd = nullptr;
    CHECK_RC(vt->open(vpath, &rd, err, sizeof(err)), "open aux_int8 vtq");

    velri_format_disk_table_info qinfo;
    CHECK_RC(vt->disk_query_table(rd, "model.ple.ngram_embedding.weight", &qinfo),
             "query aux_int8 disk bytes");
    CHECK(qinfo.disk_bytes == (uint64_t)ROWS * (uint64_t)DIM + (uint64_t)ROWS * sizeof(float) &&
              qinfo.num_rows == ROWS && qinfo.cols == DIM && !qinfo.cols_padded,
          "aux_int8 disk_query_table returns exact bytes & shape");

    void *dctx = vt->disk_open(rd, 4U, err, sizeof(err));
    CHECK(dctx != nullptr, "disk_open io_threads=4");
    void *handle = nullptr;
    velri_format_disk_table_info pinfo;
    CHECK_RC(vt->disk_prepare_table(dctx, "model.ple.ngram_embedding.weight", &handle, &pinfo),
             "disk_prepare_table aux_int8");
    CHECK(handle != nullptr && pinfo.disk_bytes == qinfo.disk_bytes && pinfo.num_rows == ROWS &&
              pinfo.cols == DIM,
          "prepare returns matching handle, bytes & shape");

    /* Test both inline fast path (3 rows) and parallel worker-pool path (64 rows, io_threads=4). */
    const size_t test_counts[2] = {3U, 64U};
    for (size_t tc = 0U; tc < 2U; ++tc) {
        size_t n = test_counts[tc];
        int32_t ids[64];
        float out[64 * DIM];
        for (size_t i = 0U; i < n; ++i) {
            ids[i] = (int32_t)((i * 19U + 7U) % ROWS);
        }
        CHECK_RC(vt->disk_read_rows(dctx, handle, ids, n, out, DIM), "disk_read_rows aux_int8");
        float max_diff = 0.0f;
        for (size_t i = 0U; i < n; ++i) {
            uint32_t r = (uint32_t)ids[i];
            for (uint32_t c = 0U; c < DIM; ++c) {
                float ref = (float)qdata[(size_t)r * DIM + c] * sdata[r];
                float diff = fabsf(out[i * DIM + c] - ref);
                if (diff > max_diff) max_diff = diff;
            }
        }
        CHECK(max_diff == 0.0f, "aux_int8 disk_read_rows exact 0.0f max diff");
    }

    /* Out-of-range row ID must fail cleanly. */
    int32_t bad_id = (int32_t)ROWS;
    float bad_out[DIM];
    CHECK(vt->disk_read_rows(dctx, handle, &bad_id, 1U, bad_out, DIM) == VELRI_RC_ERR_INVALID,
          "aux_int8 rejects out-of-range row_id");

    vt->disk_close(dctx);
    vt->close(rd);
    for (size_t i = 0U; i < list.count; ++i) free(list.items[i].data);
    free(list.items);
    remove(vpath);
    printf("  [PASS] VTQ disk_read_rows aux_int8 (i8 + f32 _scale, inline & 4-thread parallel)\n");
}

static void test_vtq_disk_shape_mismatch_prepare_rejection(velri_ctx *ectx) {
    /* Verify mismatched disk-table dimensions (truncated vocab rows OR wrong hidden cols) fail
     * eagerly at `velri_program_prepare` in BOTH dry_run and live modes. */
    const struct {
        size_t emb_rows;
        size_t emb_cols;
        const char *label;
    } bad_cases[2] = {
        {28U, 64U, "truncated rows"},
        {32U, 48U, "wrong cols"},
    };
    const char *disk_json = "{\"model\":{\"input-layer\":{\"store\":\"disk\"}}}";

    for (size_t i = 0U; i < 2U; ++i) {
        char vpath[256];
        snprintf(vpath, sizeof(vpath), "/tmp/velri_vtq_disk_badshape_%zu_%ld.vtq", i,
#if !defined(_WIN32)
                 (long)getpid()
#else
                 1L
#endif
        );
        uint64_t seed = 0xBAD54A9E00000001ULL + i;
        qtest_tensor_list list = {0};
        qtest_push_dense_mat(&list, "model.embed_tokens.weight", "f32", bad_cases[i].emb_rows,
                             bad_cases[i].emb_cols, false, &seed);
        qtest_push_dense_mat(&list, "model.layers.0.input_layernorm.weight", "f32", 64U, 1U, true,
                             &seed);
        qtest_push_dense_mat(&list, "model.layers.0.post_attention_layernorm.weight", "f32", 64U,
                             1U, true, &seed);
        qtest_push_dense_mat(&list, "model.layers.0.self_attn.q_proj.weight", "f32", 64U, 64U,
                             false, &seed);
        qtest_push_dense_mat(&list, "model.layers.0.self_attn.k_proj.weight", "f32", 32U, 64U,
                             false, &seed);
        qtest_push_dense_mat(&list, "model.layers.0.self_attn.v_proj.weight", "f32", 32U, 64U,
                             false, &seed);
        qtest_push_dense_mat(&list, "model.layers.0.self_attn.o_proj.weight", "f32", 64U, 64U,
                             false, &seed);
        qtest_push_dense_mat(&list, "model.layers.0.mlp.gate_proj.weight", "f32", 128U, 64U, false,
                             &seed);
        qtest_push_dense_mat(&list, "model.layers.0.mlp.up_proj.weight", "f32", 128U, 64U, false,
                             &seed);
        qtest_push_dense_mat(&list, "model.layers.0.mlp.down_proj.weight", "f32", 64U, 128U, false,
                             &seed);
        qtest_push_dense_mat(&list, "model.norm.weight", "f32", 64U, 1U, true, &seed);
        qtest_push_dense_mat(&list, "lm_head.weight", "f32", 32U, 64U, false, &seed);

        const char *footer =
            "\"config\":{\"model_type\":\"llama\",\"vocab_size\":32,"
            "\"max_position_embeddings\":32,\"hidden_size\":64,\"num_hidden_layers\":1,"
            "\"num_attention_heads\":4,\"num_key_value_heads\":2,\"head_dim\":16,"
            "\"intermediate_size\":128,\"rms_norm_eps\":1e-5,\"hidden_act\":\"silu\","
            "\"rope_theta\":10000.0,\"tie_word_embeddings\":false,\"attention_bias\":false}";
        qtest_write_vtq(vpath, footer, &list);
        for (size_t t = 0U; t < list.count; ++t) free(list.items[t].data);
        free(list.items);

        velri_model *m = nullptr;
        CHECK_RC(velri_model_load_file(ectx, vpath, &m), "load mismatched-shape vtq");
        for (int dry = 0; dry < 2; ++dry) {
            velri_program_options opts = {
                .max_ctx = 16U,
                .prefill_chunk_size = 4U,
                .dry_run = (dry != 0),
                .placement_json = disk_json,
                .placement_json_len = strlen(disk_json),
            };
            velri_program *p = nullptr;
            velri_rc rc = velri_program_prepare(ectx, m, &opts, &p);
            CHECK(rc == VELRI_RC_ERR_INVALID && p == nullptr,
                  "prepare eagerly rejects mismatched disk table dimensions");
            CHECK(strstr(velri_ctx_last_error(ectx), "incompatible") != nullptr,
                  "prepare mismatch diagnostic reports incompatible shape");
        }
        CHECK_RC(velri_model_destroy(m), "destroy mismatched-shape model");
        remove(vpath);
    }
    printf("  [PASS] VTQ disk table prepare-time shape mismatch rejection (dry-run & live)\n");
}

static void test_vtq_disk_streaming_e2e(void) {
    test_vtq_disk_aux_int8_direct();

    velri_ctx *ectx = nullptr;
    CHECK_RC(velri_ctx_create(nullptr, &ectx), "create ctx for disk e2e");
    test_vtq_disk_shape_mismatch_prepare_rejection(ectx);
    uint32_t ndev = velri_ctx_device_count(ectx);
    bool has_cpu = false, has_vk = false;
    for (uint32_t d = 0U; d < ndev; ++d) {
        velri_device_info di;
        CHECK_RC(velri_ctx_device_info(ectx, d, &di), "device info");
        if (di.is_host_memory) has_cpu = true;
        else has_vk = true;
    }

    char vpath[256];
    const char *dense_dtypes[3] = {"f32", "f16", "bf16"};
    for (size_t di = 0U; di < 3U; ++di) {
        for (int tied = 0; tied < 2; ++tied) {
            snprintf(vpath, sizeof(vpath), "/tmp/velri_vtq_disk_%s_%d_%ld.vtq", dense_dtypes[di],
                     tied,
#if !defined(_WIN32)
                     (long)getpid()
#else
                     1L
#endif
            );
            size_t emb_bytes = 0U;
            qtest_build_dense_llama_vtq(vpath, dense_dtypes[di], tied != 0, &emb_bytes);
            if (has_cpu) {
                verify_disk_vs_mem_model(ectx, vpath, "ram:0", "cpu:0", emb_bytes, tied == 0,
                                         di == 0U && tied == 0);
            }
            if (has_vk) {
                verify_disk_vs_mem_model(ectx, vpath, "vram:0", "vulkan:0", emb_bytes, tied == 0,
                                         di == 0U && tied == 0);
            }
            remove(vpath);
        }
    }
    printf("  [PASS] Dense .vtq (F32/F16/BF16, untied & tied, batch) store='disk' E2E parity\n");

    /* Quantized Trellis .vtq (Inner-DCT rot_block=-1 with q=1 & q=3, Block-FWHT rot_block=64,
     * untied & tied). */
    const struct {
        uint32_t hidden;
        int32_t rot;
        bool tied;
    } trellis_cases[] = {
        {256U, -1, false},
        {256U, -1, true},
        {768U, -1, false}, /* Exercises odd-q=3 Inner-DCT (768 = 256 * 3)! */
        {256U, 64, false},
        {256U, 64, true},
    };
    for (size_t ci = 0U; ci < sizeof(trellis_cases) / sizeof(trellis_cases[0]); ++ci) {
        snprintf(vpath, sizeof(vpath), "/tmp/velri_vtq_disk_trellis_%zu_%ld.vtq", ci,
#if !defined(_WIN32)
                 (long)getpid()
#else
                 1L
#endif
        );
        size_t emb_disk_bytes = 0U;
        qtest_build_trellis_llama_vtq_ex(vpath, trellis_cases[ci].hidden, trellis_cases[ci].rot,
                                         trellis_cases[ci].tied, &emb_disk_bytes);
        if (has_cpu) {
            verify_disk_vs_mem_model(ectx, vpath, "ram:0", "cpu:0", emb_disk_bytes, false, false);
        }
        if (has_vk) {
            verify_disk_vs_mem_model(ectx, vpath, "vram:0", "vulkan:0", emb_disk_bytes, false,
                                     false);
        }
        remove(vpath);
    }
    printf("  [PASS] Quantized Trellis .vtq (Inner-DCT q=1/q=3 & Block-FWHT, untied & tied) store='disk' E2E parity\n");

    CHECK_RC(velri_ctx_destroy(ectx), "destroy disk e2e ctx");
}

static void test_vtq_v2_canonical_int_buffers_and_rope_params(void) {
    char vpath[256];
    snprintf(vpath, sizeof(vpath), "/tmp/velri_vtq_v2_meta_%ld.vtq",
#if !defined(_WIN32)
             (long)getpid()
#else
             1L
#endif
    );

    qtest_tensor_list list = {0};
    enum { V = 16, H = 64, HD = 16 };
    float *emb = (float *)calloc((size_t)V * H, sizeof(float));
    float *qproj = (float *)calloc((size_t)H * H, sizeof(float));
    float *hc = (float *)calloc((size_t)H, sizeof(float));
    int8_t *vis = (int8_t *)calloc((size_t)H * H, sizeof(int8_t));
    int8_t *mtp = (int8_t *)calloc((size_t)H * H, sizeof(int8_t));
    CHECK(emb && qproj && hc && vis && mtp, "alloc v2 meta test tensors");
    size_t d_emb[2] = {V, H};
    size_t d_sq[2] = {H, H};
    size_t d_1d[1] = {H};
    qtest_push_tensor(&list, "model.language_model.embed_tokens.weight", "f32", 2U, d_emb, emb,
                      (size_t)V * H * sizeof(float));
    qtest_push_tensor(&list, "model.language_model.layers.0.self_attn.q_proj.weight", "f32", 2U,
                      d_sq, qproj, (size_t)H * H * sizeof(float));
    qtest_push_tensor(&list, "model.language_model.hyper_connection_mixer.hc_norm.weight", "f32",
                      1U, d_1d, hc, (size_t)H * sizeof(float));
    qtest_push_tensor(&list, "model.visual.blocks.0.attn.q_proj.weight", "i8", 2U, d_sq, vis,
                      (size_t)H * H);
    qtest_push_tensor(&list, "mtp.layers.0.self_attn.q_proj.weight", "i8", 2U, d_sq, mtp,
                      (size_t)H * H);

    const char *extra =
        "\"config\":{\"model_type\":\"qwen2\",\"text_config\":{"
        "\"vocab_size\":16,\"max_position_embeddings\":64,\"hidden_size\":64,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":4,\"num_key_value_heads\":2,"
        "\"head_dim\":16,\"intermediate_size\":128,\"rms_norm_eps\":1e-6,"
        "\"hidden_act\":\"silu\",\"tie_word_embeddings\":true,"
        "\"rope_parameters\":{\"mrope_interleaved\":true,\"mrope_section\":[11,11,10],"
        "\"partial_rotary_factor\":0.25,\"rope_theta\":10000000,\"rope_type\":\"default\"}}},"
        "\"quantization\":{\"quant_method\":\"vtq\",\"formats\":[],"
        "\"int_buffers\":{"
        "\"model.language_model.layers.1.ple.ple_embedding.layer_multipliers\":{"
        "\"shape\":[3],\"values\":[\"23703573157769\",\"9007199254740993\",\"18446744073709551615\"]},"
        "\"model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets\":{"
        "\"shape\":[4],\"values\":[0,\"10000000000000000\",42,\"1234567890123456789\"]}},"
        "\"int8_rows\":{\"scheme\":\"symmetric per-row\",\"qmax\":127,\"scale_suffix\":\"_scale\","
        "\"scale_dtype\":\"f32\",\"tensors\":[\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight\"]}}";

    qtest_write_vtq(vpath, extra, &list);

    const velri_format_vtable *vt = velri_format_find("vtq");
    CHECK(vt != nullptr && vt->open && vt->read_u64_buffer && vt->canonical_name,
          "vtq vtable has canonical_name and read_u64_buffer");
    velri_format_reader *rd = nullptr;
    char err[256] = {0};
    CHECK_RC(vt->open(vpath, &rd, err, sizeof(err)), "open v2 meta vtq");

    /* 1. tensor_at() exposes canonical model.* names; find_tensor accepts BOTH forms. */
    CHECK(vt->tensor_count(rd) == 5U, "tensor count == 5");
    velri_format_tensor_desc td;
    CHECK_RC(vt->tensor_at(rd, 0U, &td, nullptr), "tensor_at 0");
    CHECK(strcmp(td.name, "model.embed_tokens.weight") == 0, "canonical embed_tokens name");
    CHECK_RC(vt->tensor_at(rd, 2U, &td, nullptr), "tensor_at 2");
    CHECK(strcmp(td.name, "model.hyper_connection_mixer.hc_norm.weight") == 0,
          "canonical hyper_connection_mixer name");
    CHECK_RC(vt->find_tensor(rd, "model.layers.0.self_attn.q_proj.weight", &td, nullptr),
             "find canonical q_proj");
    CHECK_RC(vt->find_tensor(rd, "model.language_model.layers.0.self_attn.q_proj.weight", &td,
                             nullptr),
             "find raw model.language_model.* q_proj");
    CHECK(strcmp(td.name, "model.layers.0.self_attn.q_proj.weight") == 0,
          "returned desc.name is canonical");

    /* 2. quantization.int_buffers preserves exact >2^53 uint64_t precision & canonicalizes key. */
    const uint64_t *mult = nullptr;
    size_t mult_len = 0U;
    CHECK_RC(vt->read_u64_buffer(rd, "model.layers.1.ple.ple_embedding.layer_multipliers", &mult,
                                 &mult_len),
             "read_u64_buffer canonical name");
    CHECK(mult != nullptr && mult_len == 3U && mult[0] == 23703573157769ULL &&
              mult[1] == 9007199254740993ULL && mult[2] == 18446744073709551615ULL,
          "exact 64-bit int_buffers values preserved");
    const uint64_t *mult_raw = nullptr;
    size_t mult_raw_len = 0U;
    CHECK_RC(vt->read_u64_buffer(
                 rd, "model.language_model.layers.1.ple.ple_embedding.layer_multipliers", &mult_raw,
                 &mult_raw_len),
             "read_u64_buffer raw model.language_model.* name");
    CHECK(mult_raw == mult && mult_raw_len == 3U, "raw lookup matches canonical buffer");

    const uint64_t *offs = nullptr;
    size_t offs_len = 0U;
    CHECK_RC(vt->read_u64_buffer(rd, "model.layers.1.ple.ple_embedding.ngram_heads_offsets", &offs,
                                 &offs_len),
             "read_u64_buffer mixed int/string array");
    CHECK(offs != nullptr && offs_len == 4U && offs[0] == 0ULL &&
              offs[1] == 10000000000000000ULL && offs[2] == 42ULL &&
              offs[3] == 1234567890123456789ULL,
          "mixed JSON int & decimal string uint64 values preserved");
    CHECK(vt->read_u64_buffer(rd, "model.nonexistent", &offs, &offs_len) == VELRI_RC_ERR_NOT_FOUND,
          "missing int_buffer returns NOT_FOUND");

    /* 3. rope_parameters inside text_config + visual/mtp subtree hygiene on weight_type. */
    velri_model_desc desc;
    memset(&desc, 0, sizeof(desc));
    CHECK_RC(vt->read_desc(rd, &desc, err, sizeof(err)), "read_desc with rope_parameters");
    CHECK(fabsf(desc.rope_theta - 10000000.0f) < 1.0f, "rope_parameters.rope_theta parsed");
    CHECK(desc.rotary_dim == (uint32_t)(HD / 4), "rope_parameters.partial_rotary_factor=0.25");
    CHECK(desc.weight_type == VELRI_TYPE_F32,
          "model.visual.* and mtp.* I8 weights ignored in weight_type");

    /* 4. container_path populated in read_metadata. */
    velri_format_metadata meta;
    memset(&meta, 0, sizeof(meta));
    CHECK_RC(vt->read_metadata(rd, &meta), "read_metadata");
    CHECK(meta.container_path != nullptr && strcmp(meta.container_path, vpath) == 0,
          "read_metadata populates container_path");

    vt->close(rd);
    for (uint32_t i = 0U; i < list.count; ++i) free(list.items[i].data);
    free(list.items);
    remove(vpath);
    printf("  [PASS] .vtq v2 canonical names, int_buffers (u64 >2^53), int8_rows & rope_parameters\n");
}

/* ---- Batch 11.3: Packed Routed MoE VTQ (`vtq.moe_trellis_16x256`) Parity & Fallback ---- */

typedef struct {
    velri_device_id dev;
} qtest_single_dev_consumer;

static velri_status qtest_single_dev_query_consumers(velri_model_builder *mb, bool is_gather,
                                                     bool is_tied, void *user,
                                                     velri_format_weight_consumers *out_consumers) {
    (void)mb;
    (void)is_tied;
    const qtest_single_dev_consumer *c = (const qtest_single_dev_consumer *)user;
    memset(out_consumers, 0, sizeof(*out_consumers));
    if (c->dev >= 64U) {
        out_consumers->force_fallback = true;
    } else if (is_gather) {
        out_consumers->gather_consumers = UINT64_C(1) << c->dev;
    } else {
        out_consumers->linear_consumers = UINT64_C(1) << c->dev;
    }
    return VELRI_OK;
}

static void qtest_run_moe_case(const velri_format_vtable *vt, const velri_format_reader *rd,
                               velri_context *vl_ctx, velri_device_id dev,
                               uint64_t disabled_provider_mask, const char *expert_prefix,
                               const char *proj_name, uint32_t num_experts, uint32_t max_t,
                               uint32_t active_t, uint32_t r_count, uint32_t out_m, uint32_t k_dim,
                               bool x_is_3d, bool reduce_sum, bool has_weights,
                               const float *x_host, const int32_t *ids_host,
                               const float *wt_host, float *y_out,
                               bool expect_native_moe_weight) {
    velri_graph *g = nullptr;
    velri_manifest man;
    velri_manifest_init(&man);
    CHECK_OK(velri_graph_create(&g), "moe graph create");
    velri_model_builder *mb = nullptr;
    CHECK_OK(velri_mb_create(g, &man, dev, dev, nullptr, nullptr, &mb), "moe mb create");

    qtest_single_dev_consumer cinfo = {.dev = dev};
    velri_format_attach_opts aopts = {
        .disabled_provider_mask = disabled_provider_mask,
        .query_consumers = qtest_single_dev_query_consumers,
        .query_consumers_user = &cinfo,
    };
    velri_format_builder_ctx bctx;
    memset(&bctx, 0, sizeof(bctx));
    CHECK_RC(vt->attach_builder(rd, vl_ctx, mb, &aopts, &bctx), "moe attach_builder");

    velri_builder *gb = velri_mb_compute(mb);
    velri_tensor x_t = VELRI_TENSOR_NONE;
    if (x_is_3d) {
        const size_t xd[3] = {max_t, r_count, k_dim};
        x_t = velri_b_input(gb, VELRI_DTYPE_F32, 3U, xd);
    } else {
        const size_t xd[2] = {max_t, k_dim};
        x_t = velri_b_input(gb, VELRI_DTYPE_F32, 2U, xd);
    }
    x_t.is_seq_dynamic = true;
    const size_t idd[2] = {max_t, r_count};
    velri_tensor ids_t = velri_b_input(gb, VELRI_DTYPE_I32, 2U, idd);
    ids_t.is_seq_dynamic = true;
    velri_tensor wt_t = VELRI_TENSOR_NONE;
    if (has_weights) {
        wt_t = velri_b_input(gb, VELRI_DTYPE_F32, 2U, idd);
        wt_t.is_seq_dynamic = true;
    }

    velri_tensor y_scratch = VELRI_TENSOR_NONE;
    bool handled = velri_mb_try_custom_moe_linear(mb, expert_prefix, proj_name, num_experts, x_t,
                                                  ids_t, wt_t, out_m, reduce_sum, &y_scratch);
    CHECK(handled && velri_mb_status(mb) == VELRI_OK && y_scratch.valid,
          "velri_mb_try_custom_moe_linear succeeded");

    /* Copy scratch into graph OUTPUT via VEC_AXPBY (alpha=1, beta=0). */
    velri_tensor y_out_t = velri_b_output(gb, VELRI_DTYPE_F32, y_scratch.rank, y_scratch.dims);
    velri_op_desc copy_op;
    memset(&copy_op, 0, sizeof(copy_op));
    copy_op.kind = VELRI_OP_VEC_AXPBY;
    copy_op.dynamic_seq = true;
    copy_op.num_inputs = 1U;
    copy_op.num_outputs = 1U;
    for (uint32_t i = 0U; i < VELRI_OP_MAX_INPUTS; ++i) copy_op.inputs[i] = VELRI_INVALID_ID;
    copy_op.inputs[0] = y_scratch.view_id;
    copy_op.outputs[0] = y_out_t.view_id;
    copy_op.attr.axpby.alpha = 1.0f;
    copy_op.attr.axpby.beta = 0.0f;
    CHECK_OK(velri_graph_add_op(g, &copy_op, dev, nullptr), "add moe copy-out op");
    velri_mb_destroy(mb);

    char w_chk[VELRI_MANIFEST_NAME_MAX];
    snprintf(w_chk, sizeof(w_chk), "%s.%s.%s", expert_prefix, proj_name,
             expect_native_moe_weight ? "vtq_moe.data" : "vtq_moe.deq");
    CHECK(velri_manifest_find_weight(&man, w_chk) != nullptr,
          "manifest bound expected packed MoE weight representation");

    velri_plan *plan = nullptr;
    CHECK_OK(velri_plan_prepare(vl_ctx, g, nullptr, &plan), "prepare moe plan");

    /* Bind every manifest weight via container codecs or materialize_weight. */
    const char *codecs_name = nullptr;
    const void *codecs_data = nullptr;
    size_t codecs_bytes = 0U;
    CHECK_RC(vt->read_quant_codecs(rd, &codecs_name, &codecs_data, &codecs_bytes), "read codecs");
    void **owned_host = (void **)calloc(man.num_weights ? man.num_weights : 1U, sizeof(void *));
    CHECK(owned_host != nullptr, "alloc owned_host array");
    for (uint32_t wi = 0U; wi < man.num_weights; ++wi) {
        const velri_manifest_entry *e = &man.weights[wi];
        const char *src_name = velri_manifest_weight_source(e);
        if (strcmp(src_name, codecs_name) == 0) {
            CHECK_OK(velri_plan_bind_weight_host(plan, e->storage_id, codecs_data, codecs_bytes),
                     "bind codecs");
            continue;
        }
        size_t bytes = velri_dtype_bytes(e->dtype);
        for (uint32_t d = 0U; d < e->rank; ++d) bytes *= e->dims[d];
        void *buf = velri_os_aligned_alloc(64U, bytes);
        CHECK(buf != nullptr, "alloc materialized weight");
        CHECK_RC(vt->materialize_weight(rd, src_name, e->dtype, e->rank, e->dims, buf, bytes),
                 "materialize packed MoE weight");
        CHECK_OK(velri_plan_bind_weight_host(plan, e->storage_id, buf, bytes),
                 "bind materialized weight");
        owned_host[wi] = buf;
    }

    velri_slot *slot = nullptr;
    CHECK_OK(velri_slot_create(plan, &slot), "create moe slot");

    const size_t x_bytes =
        (size_t)max_t * (x_is_3d ? (size_t)r_count : 1U) * (size_t)k_dim * sizeof(float);
    const size_t ids_bytes = (size_t)max_t * (size_t)r_count * sizeof(int32_t);
    const size_t wt_bytes = (size_t)max_t * (size_t)r_count * sizeof(float);
    const size_t y_max_bytes =
        (size_t)max_t * (reduce_sum ? 1U : (size_t)r_count) * (size_t)out_m * sizeof(float);
    const size_t y_act_bytes =
        (size_t)active_t * (reduce_sum ? 1U : (size_t)r_count) * (size_t)out_m * sizeof(float);
    float *y_full = (float *)calloc(y_max_bytes / sizeof(float), sizeof(float));
    CHECK(y_full != nullptr, "alloc y_full");

    CHECK_OK(velri_slot_bind_host(slot, x_t.storage_id, (void *)(uintptr_t)x_host, x_bytes),
             "bind moe x");
    CHECK_OK(velri_slot_bind_host(slot, ids_t.storage_id, (void *)(uintptr_t)ids_host, ids_bytes),
             "bind moe ids");
    if (has_weights) {
        CHECK_OK(velri_slot_bind_host(slot, wt_t.storage_id, (void *)(uintptr_t)wt_host, wt_bytes),
                 "bind moe weights");
    }
    CHECK_OK(velri_slot_bind_host(slot, y_out_t.storage_id, y_full, y_max_bytes), "bind moe y");

    velri_step_params sp = {.has_seq_len = true, .seq_len_override = active_t};
    CHECK_OK(velri_slot_run(slot, &sp, nullptr), "run moe slot");
    CHECK(velri_slot_last_run_allocs(slot) == 0ULL, "0 B hot-path allocs in moe slot run");
    memcpy(y_out, y_full, y_act_bytes);
    free(y_full);

    velri_slot_destroy(slot);
    velri_plan_destroy(plan);
    for (uint32_t wi = 0U; wi < man.num_weights; ++wi) velri_os_aligned_free(owned_host[wi]);
    free(owned_host);
    velri_manifest_destroy(&man);
    velri_graph_destroy(g);
}

static void test_vtq_packed_moe_parity(void) {
    char vpath[256];
    snprintf(vpath, sizeof(vpath), "/tmp/velri_vtq_moe_%ld.vtq",
#if !defined(_WIN32)
             (long)getpid()
#else
             1L
#endif
    );

    enum { E = 8, R = 2, MAX_T = 8 };
    uint64_t seed = 0x90E11337C0FFEE42ULL;
    qtest_tensor_list list = {0};

    /* 6 MoE projections stored under model.language_model.* to test canonicalization + packing:
     *   1) gate_up_proj:       Inner-DCT (rot=-1), M=48, K=300 <= padded_k=768 (q=3!), F16 d_row, F16 suh
     *   2) down_proj:          Inner-DCT (rot=-1), M=64, K=512 == padded_k=512 (q=1),  F32 d_row, F16 suh
     *   3) gate_up_proj_fwht:  Block-FWHT (rot=64), M=36, K=256 == padded_k=256,       F16 d_row, F16 suh
     *   4) down_proj_fwht:     Block-FWHT (rot=64), M=40, K=256 == padded_k=256,       F16 d_row, F16 suh
     *   5) gate_up_proj_nosuh: No-rot (rot=0), has_suh=false, M=32, K=256,             F16 d_row
     *   6) down_proj_f32suh:   Block-FWHT (rot=64), F32 suh, M=48, K=512,              F32 d_row */
    for (uint32_t e = 0U; e < E; ++e) {
        char base[128];
        snprintf(base, sizeof(base), "model.language_model.layers.0.mlp.experts.%u.gate_up_proj",
                 e);
        qtest_add_trellis_weight(&list, base, 48U, 300U, 768U, -1, true, true, 0U, 1072U, &seed);

        snprintf(base, sizeof(base), "model.language_model.layers.0.mlp.experts.%u.down_proj", e);
        qtest_add_trellis_weight(&list, base, 64U, 512U, 512U, -1, true, false, 1U, 1328U, &seed);

        snprintf(base, sizeof(base),
                 "model.language_model.layers.0.mlp.experts.%u.gate_up_proj_fwht", e);
        qtest_add_trellis_weight(&list, base, 36U, 256U, 256U, 64, true, true, 0U, 1072U, &seed);

        snprintf(base, sizeof(base), "model.language_model.layers.0.mlp.experts.%u.down_proj_fwht",
                 e);
        qtest_add_trellis_weight(&list, base, 40U, 256U, 256U, 64, true, true, 1U, 1328U, &seed);

        snprintf(base, sizeof(base),
                 "model.language_model.layers.0.mlp.experts.%u.gate_up_proj_nosuh", e);
        qtest_add_trellis_weight_ex(&list, base, 32U, 256U, 256U, 0, 0, true, 0U, 1072U, &seed);

        snprintf(base, sizeof(base),
                 "model.language_model.layers.0.mlp.experts.%u.down_proj_f32suh", e);
        qtest_add_trellis_weight_ex(&list, base, 48U, 512U, 512U, 64, 2, false, 1U, 1328U, &seed);
    }

    const char *extra =
        "\"quantization\":{\"quant_method\":\"vtq\",\"formats\":["
        "{\"fmt_code\":20,\"gain_u8\":[40,88],"
        "\"hw_codebook\":{\"type\":\"u8\",\"qmax\":127,\"tab_div\":64,"
        "\"tab_u8\":[8,14,20,26,32,38,44,50,56,62,68,74,80,86,92,98]}},"
        "{\"fmt_code\":25,\"gain_u8\":[36,92],"
        "\"hw_codebook\":{\"type\":\"u8\",\"qmax\":127,\"tab_div\":64,"
        "\"tab_u8\":[4,8,12,16,20,24,28,32,36,40,44,48,52,56,60,64,"
        "68,72,76,80,84,88,92,96,100,104,108,112,116,120,124,126]}}]}";
    qtest_write_vtq(vpath, extra, &list);

    const velri_format_vtable *vt = velri_format_find("vtq");
    velri_format_reader *rd = nullptr;
    char err[256] = {0};
    CHECK_RC(vt->open(vpath, &rd, err, sizeof(err)), "open moe vtq");

    velri_context *vl_ctx = nullptr;
    CHECK_OK(velri_context_create(nullptr, &vl_ctx), "create vl_ctx for moe parity");
    const uint32_t ndev = velri_context_device_count(vl_ctx);

    const struct {
        const char *proj_name;
        uint32_t out_m;
        uint32_t k_dim;
        bool x_is_3d;
        bool reduce_sum;
        bool has_weights;
    } cases[6] = {
        {"gate_up_proj", 48U, 300U, false, false, false},
        {"down_proj", 64U, 512U, true, true, true},
        {"gate_up_proj_fwht", 36U, 256U, false, false, true},
        {"down_proj_fwht", 40U, 256U, true, true, true},
        {"gate_up_proj_nosuh", 32U, 256U, false, false, false},
        {"down_proj_f32suh", 48U, 512U, true, true, true},
    };
    const uint32_t active_ts[2] = {1U, 5U};

    float max_all_diff = 0.0f;
    for (size_t ci = 0U; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const size_t x_elems =
            (size_t)MAX_T * (cases[ci].x_is_3d ? (size_t)R : 1U) * (size_t)cases[ci].k_dim;
        float *x_host = (float *)malloc(x_elems * sizeof(float));
        int32_t ids_host[MAX_T * R];
        float wt_host[MAX_T * R];
        CHECK(x_host != nullptr, "alloc moe x_host");
        for (size_t i = 0U; i < x_elems; ++i) x_host[i] = rng_f32(&seed, -1.0f, 1.0f);
        for (uint32_t t = 0U; t < MAX_T; ++t) {
            ids_host[t * R + 0U] = (int32_t)((t * 3U + (uint32_t)ci) % E);
            ids_host[t * R + 1U] =
                (t == 3U) ? -1 : (int32_t)((t * 5U + 1U + (uint32_t)ci) % E);
            wt_host[t * R + 0U] = 0.65f;
            wt_host[t * R + 1U] = 0.35f;
        }

        for (size_t ti = 0U; ti < 2U; ++ti) {
            const uint32_t act_t = active_ts[ti];
            const size_t y_elems = (size_t)act_t *
                                   (cases[ci].reduce_sum ? 1U : (size_t)R) *
                                   (size_t)cases[ci].out_m;
            float *y_ref = (float *)calloc(y_elems, sizeof(float));
            float *y_got = (float *)calloc(y_elems, sizeof(float));
            CHECK(y_ref && y_got, "alloc moe outputs");

            /* Reference: CPU pure-MatOp VELRI_OP_INDEXED_LINEAR fallback (disabled_provider_mask=~0). */
            qtest_run_moe_case(vt, rd, vl_ctx, 0U, ~UINT64_C(0), "model.layers.0.mlp.experts",
                               cases[ci].proj_name, E, MAX_T, act_t, R, cases[ci].out_m,
                               cases[ci].k_dim, cases[ci].x_is_3d, cases[ci].reduce_sum,
                               cases[ci].has_weights, x_host, ids_host, wt_host, y_ref, false);

            /* Verify native provider AND fallback on EVERY available device (CPU + Vulkan). */
            for (uint32_t d = 0U; d < ndev; ++d) {
                for (int mode = 0; mode < 2; ++mode) {
                    const uint64_t dmask = (mode == 0) ? 0ULL : ~UINT64_C(0);
                    qtest_run_moe_case(vt, rd, vl_ctx, d, dmask, "model.layers.0.mlp.experts",
                                       cases[ci].proj_name, E, MAX_T, act_t, R, cases[ci].out_m,
                                       cases[ci].k_dim, cases[ci].x_is_3d, cases[ci].reduce_sum,
                                       cases[ci].has_weights, x_host, ids_host, wt_host, y_got,
                                       mode == 0);
                    float max_diff = 0.0f;
                    for (size_t i = 0U; i < y_elems; ++i) {
                        float diff = fabsf(y_got[i] - y_ref[i]);
                        if (diff > max_diff) max_diff = diff;
                    }
                    if (max_diff > max_all_diff) max_all_diff = max_diff;
                    if (max_diff > 1e-4f) {
                        fprintf(stderr,
                                "MOE MISMATCH proj=%s T=%u dev=%u mode=%s max_diff=%.6e\n",
                                cases[ci].proj_name, act_t, d, mode == 0 ? "native" : "fallback",
                                max_diff);
                    }
                    CHECK(max_diff <= 1e-4f, "packed MoE native/fallback matches reference <= 1e-4");
                }
            }
            free(y_ref);
            free(y_got);
        }
        free(x_host);
    }

    velri_context_destroy(vl_ctx);
    vt->close(rd);
    for (uint32_t i = 0U; i < list.count; ++i) free(list.items[i].data);
    free(list.items);
    remove(vpath);
    printf("  [PASS] Packed MoE vtq.moe_trellis_16x256 parity across %u device(s) "
           "(Inner-DCT q=1/3, Block-FWHT, no-suh rot=0, F32 suh, T=1/5, reduce_sum=0/1, "
           "max_diff=%.2e, 0 B hot-path allocs)\n",
           ndev, max_all_diff);
}

static void qtest_build_moe_neg_plan(velri_context *ctx, velri_ext_op_id moe_id, velri_device_id d,
                                     size_t data_bytes, size_t meta_bytes, size_t cb_bytes,
                                     velri_graph **out_g, velri_plan **out_plan,
                                     velri_storage_id *out_s_data, velri_storage_id *out_s_meta,
                                     velri_storage_id *out_s_cb) {
    velri_graph *g = nullptr;
    CHECK_OK(velri_graph_create(&g), "moe neg graph");
    velri_storage_id s_x, s_ids, s_wt, s_data, s_meta, s_cb, s_y;
    velri_view_id v_x, v_ids, v_wt, v_data, v_meta, v_cb, v_y;
    add_store_view_2d(g, d, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, 1U, 256U, &s_x, &v_x);
    add_store_view_2d(g, d, VELRI_STORAGE_INPUT, VELRI_DTYPE_I32, 1U, 2U, &s_ids, &v_ids);
    add_store_view_2d(g, d, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, 1U, 2U, &s_wt, &v_wt);
    add_store_view_1d(g, d, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_U8, data_bytes, &s_data, &v_data);
    add_store_view_1d(g, d, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_U8, meta_bytes, &s_meta, &v_meta);
    add_store_view_1d(g, d, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_U8, cb_bytes, &s_cb, &v_cb);
    add_store_view_2d(g, d, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, 1U, 32U, &s_y, &v_y);

    velri_op_desc op;
    memset(&op, 0, sizeof(op));
    op.kind = VELRI_OP_CUSTOM;
    op.dynamic_seq = true;
    op.num_inputs = 6U;
    op.num_outputs = 1U;
    for (uint32_t i = 0U; i < VELRI_OP_MAX_INPUTS; ++i) op.inputs[i] = VELRI_INVALID_ID;
    op.inputs[0] = v_x;
    op.inputs[1] = v_ids;
    op.inputs[2] = v_wt;
    op.inputs[3] = v_data;
    op.inputs[4] = v_meta;
    op.inputs[5] = v_cb;
    op.outputs[0] = v_y;

    vtq_trellis_moe_params mp = {
        .num_experts = 2U,
        .orig_m = 32U,
        .padded_m = 32U,
        .padded_k = 256U,
        .rot_kind = VTQ_ROT_NONE,
        .rot_block_size = 0U,
        .flags = VTQ_MOE_FLAG_HAS_SUH | VTQ_MOE_FLAG_SUH_F16 | VTQ_MOE_FLAG_REDUCE_SUM,
        .pad = 0U,
    };
    op.attr.custom.ext_op_id = moe_id;
    op.attr.custom.params_size = (uint32_t)sizeof(mp);
    memcpy(op.attr.custom.params, &mp, sizeof(mp));
    CHECK_OK(velri_graph_add_op(g, &op, d, nullptr), "add moe neg op");

    velri_plan *plan = nullptr;
    CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "prepare moe neg plan");
    *out_g = g;
    *out_plan = plan;
    *out_s_data = s_data;
    *out_s_meta = s_meta;
    *out_s_cb = s_cb;
}

static void test_vtq_packed_moe_edge_and_negative(void) {
    velri_context *vl_ctx = nullptr;
    CHECK_OK(velri_context_create(nullptr, &vl_ctx), "create vl_ctx for moe neg/edge");
    velri_ext_op_id moe_id = VELRI_EXT_OP_INVALID_ID;
    CHECK_OK(velri_vtq_register_moe_ext_op(vl_ctx, &moe_id), "register moe ext op");
    const uint32_t ndev = velri_context_device_count(vl_ctx);

    /* ---- Part A: Negative validate_bind cases across CPU + Vulkan in BOTH bind orders ---- */
    uint64_t seed = 0xBAD511CE12345678ULL;
    vtq_trellis_codec_entry good_cb =
        make_synth_codec(6, VTQ_TRELLIS_FRAC_PLAIN, 16, 3, VTQ_TRELLIS_U_EO_U4, 3184, &seed);
    const size_t exp_data_bytes = 3184U * 2U; /* 2 super-rows (padded_m=32), 1 super-col (256) */
    const size_t total_data_bytes = exp_data_bytes * 2U;

    /* Valid packed meta layout: header (64) | descs (2*32=64) | slices (2*5*4=40 -> 48) |
     * d_row (2*32*4=256) | suh (2*256*2=1024). Total = 1456 bytes. */
    const uint32_t descs_off = 64U;
    const uint32_t slices_off = 128U;
    const uint32_t d_row_off = 176U;
    const uint32_t suh_off = 432U;
    const uint32_t meta_bytes = 1456U;

    uint8_t *good_meta = (uint8_t *)velri_os_aligned_alloc(64U, meta_bytes + 16U);
    uint8_t *bad_meta = (uint8_t *)velri_os_aligned_alloc(64U, meta_bytes + 16U);
    CHECK(good_meta != nullptr && bad_meta != nullptr, "alloc moe neg meta");
    memset(good_meta, 0, meta_bytes + 16U);

    vtq_moe_meta_header hdr = {
        .magic = VTQ_MOE_META_MAGIC_VAL,
        .num_experts = 2U,
        .padded_m = 32U,
        .padded_k = 256U,
        .total_slices = 2U,
        .slice_cols = 5U,
        .rot_kind = VTQ_ROT_NONE,
        .rot_block_size = 0U,
        .flags = VTQ_MOE_FLAG_HAS_SUH | VTQ_MOE_FLAG_SUH_F16,
        .descs_byte_off = descs_off,
        .slices_byte_off = slices_off,
        .d_row_byte_off = d_row_off,
        .suh_byte_off = suh_off,
        .total_meta_bytes = meta_bytes,
        .total_data_bytes = total_data_bytes,
    };
    memcpy(good_meta, &hdr, sizeof(hdr));
    for (uint32_t e = 0U; e < 2U; ++e) {
        vtq_moe_expert_desc ed = {
            .data_byte_off = (uint64_t)e * (uint64_t)exp_data_bytes,
            .data_bytes = (uint32_t)exp_data_bytes,
            .slice_off = e,
            .num_slices = 1U,
            .d_row_off = e * 32U,
            .suh_off = e * 256U,
            .pad = 0U,
        };
        memcpy(good_meta + descs_off + (size_t)e * sizeof(ed), &ed, sizeof(ed));
        int32_t sl[5] = {0, 32, 0, 0, 0};
        memcpy(good_meta + slices_off + (size_t)e * sizeof(sl), sl, sizeof(sl));
    }

    for (uint32_t d = 0U; d < ndev; ++d) {
        velri_device_caps dcaps;
        CHECK_OK(velri_context_device_caps(vl_ctx, d, &dcaps), "moe neg caps");

        /* 1. codecs -> meta order: test all malformed meta cases */
        {
            velri_graph *g = nullptr;
            velri_plan *plan = nullptr;
            velri_storage_id s_data, s_meta, s_cb;
            qtest_build_moe_neg_plan(vl_ctx, moe_id, d, total_data_bytes, meta_bytes,
                                     sizeof(good_cb), &g, &plan, &s_data, &s_meta, &s_cb);
            CHECK_OK(velri_plan_bind_weight_host(plan, s_cb, &good_cb, sizeof(good_cb)),
                     "moe neg bind good cb first");

            /* Bad magic */
            memcpy(bad_meta, good_meta, meta_bytes);
            vtq_moe_meta_header bh = hdr;
            bh.magic = 0xDEADBEEFU;
            memcpy(bad_meta, &bh, sizeof(bh));
            CHECK(velri_plan_bind_weight_host(plan, s_meta, bad_meta, meta_bytes) ==
                      VELRI_ERR_INVALID,
                  "moe rejects bad magic");

            /* Overflowed total_slices */
            memcpy(bad_meta, good_meta, meta_bytes);
            bh = hdr;
            bh.total_slices = UINT32_MAX;
            memcpy(bad_meta, &bh, sizeof(bh));
            CHECK(velri_plan_bind_weight_host(plan, s_meta, bad_meta, meta_bytes) ==
                      VELRI_ERR_INVALID,
                  "moe rejects overflowed total_slices");

            /* Out-of-bounds descs_byte_off */
            memcpy(bad_meta, good_meta, meta_bytes);
            bh = hdr;
            bh.descs_byte_off = meta_bytes + 16U;
            memcpy(bad_meta, &bh, sizeof(bh));
            CHECK(velri_plan_bind_weight_host(plan, s_meta, bad_meta, meta_bytes) ==
                      VELRI_ERR_INVALID,
                  "moe rejects OOB descs_byte_off");

            /* Unaligned descs_byte_off */
            memcpy(bad_meta, good_meta, meta_bytes);
            bh = hdr;
            bh.descs_byte_off = 68U;
            memcpy(bad_meta, &bh, sizeof(bh));
            CHECK(velri_plan_bind_weight_host(plan, s_meta, bad_meta, meta_bytes) ==
                      VELRI_ERR_INVALID,
                  "moe rejects unaligned descs_byte_off");

            /* Overflowed / truncated d_row_byte_off & suh_byte_off */
            memcpy(bad_meta, good_meta, meta_bytes);
            bh = hdr;
            bh.d_row_byte_off = meta_bytes - 16U;
            memcpy(bad_meta, &bh, sizeof(bh));
            CHECK(velri_plan_bind_weight_host(plan, s_meta, bad_meta, meta_bytes) ==
                      VELRI_ERR_INVALID,
                  "moe rejects truncated d_row_byte_off");

            memcpy(bad_meta, good_meta, meta_bytes);
            bh = hdr;
            bh.suh_byte_off = meta_bytes - 16U;
            memcpy(bad_meta, &bh, sizeof(bh));
            CHECK(velri_plan_bind_weight_host(plan, s_meta, bad_meta, meta_bytes) ==
                      VELRI_ERR_INVALID,
                  "moe rejects truncated suh_byte_off");

            /* Unaligned w_meta host pointer */
            memcpy(bad_meta + 1U, good_meta, meta_bytes);
            CHECK(velri_plan_bind_weight_host(plan, s_meta, bad_meta + 1U, meta_bytes) ==
                      VELRI_ERR_INVALID,
                  "moe rejects unaligned w_meta pointer");

            /* OOB slice data offset (off >= ed.data_bytes) */
            memcpy(bad_meta, good_meta, meta_bytes);
            int32_t oob_off_sl[5] = {0, 32, 0, (int32_t)exp_data_bytes, 0};
            memcpy(bad_meta + slices_off, oob_off_sl, sizeof(oob_off_sl));
            CHECK(velri_plan_bind_weight_host(plan, s_meta, bad_meta, meta_bytes) ==
                      VELRI_ERR_INVALID,
                  "moe codecs->meta rejects OOB slice offset");

            /* OOB slice fmt_idx (fi >= num_codecs) */
            memcpy(bad_meta, good_meta, meta_bytes);
            int32_t oob_fi_sl[5] = {0, 32, 1, 0, 0};
            memcpy(bad_meta + slices_off, oob_fi_sl, sizeof(oob_fi_sl));
            CHECK(velri_plan_bind_weight_host(plan, s_meta, bad_meta, meta_bytes) ==
                      VELRI_ERR_INVALID,
                  "moe codecs->meta rejects OOB fmt_idx");

            /* Codec-dependent slice overrun (off < ed.data_bytes, off + 2*st_bytes > ed.data_bytes) */
            memcpy(bad_meta, good_meta, meta_bytes);
            int32_t overrun_sl[5] = {0, 32, 0, (int32_t)(exp_data_bytes - 16U), 0};
            memcpy(bad_meta + slices_off, overrun_sl, sizeof(overrun_sl));
            CHECK(velri_plan_bind_weight_host(plan, s_meta, bad_meta, meta_bytes) ==
                      VELRI_ERR_INVALID,
                  "moe codecs->meta rejects codec-dependent slice overrun");

            /* Valid meta succeeds */
            CHECK_OK(velri_plan_bind_weight_host(plan, s_meta, good_meta, meta_bytes),
                     "moe codecs->meta accepts valid meta");

            velri_plan_destroy(plan);
            velri_graph_destroy(g);
        }

        /* 2. Reverse bind order: meta -> codecs (must still reject OOB offset/fmt_idx on CPU + GPU,
         * and on CPU also catch codec-dependent slice overrun when codecs binds second!) */
        {
            velri_graph *g = nullptr;
            velri_plan *plan = nullptr;
            velri_storage_id s_data, s_meta, s_cb;
            qtest_build_moe_neg_plan(vl_ctx, moe_id, d, total_data_bytes, meta_bytes,
                                     sizeof(good_cb), &g, &plan, &s_data, &s_meta, &s_cb);

            /* OOB slice offset rejected at meta bind even before codecs binds */
            memcpy(bad_meta, good_meta, meta_bytes);
            int32_t oob_off_sl[5] = {0, 32, 0, (int32_t)exp_data_bytes, 0};
            memcpy(bad_meta + slices_off, oob_off_sl, sizeof(oob_off_sl));
            CHECK(velri_plan_bind_weight_host(plan, s_meta, bad_meta, meta_bytes) ==
                      VELRI_ERR_INVALID,
                  "moe meta->codecs rejects OOB slice offset");

            /* OOB fmt_idx rejected at meta bind even before codecs binds */
            memcpy(bad_meta, good_meta, meta_bytes);
            int32_t oob_fi_sl[5] = {0, 32, 1, 0, 0};
            memcpy(bad_meta + slices_off, oob_fi_sl, sizeof(oob_fi_sl));
            CHECK(velri_plan_bind_weight_host(plan, s_meta, bad_meta, meta_bytes) ==
                      VELRI_ERR_INVALID,
                  "moe meta->codecs rejects OOB fmt_idx");

            /* Unaligned w_meta rejected at meta bind */
            memcpy(bad_meta + 1U, good_meta, meta_bytes);
            CHECK(velri_plan_bind_weight_host(plan, s_meta, bad_meta + 1U, meta_bytes) ==
                      VELRI_ERR_INVALID,
                  "moe meta->codecs rejects unaligned w_meta");

            if (dcaps.is_host_memory) {
                /* On host-memory device, meta with codec-dependent overrun passes basic check
                 * and MUST be caught when codecs binds second! */
                memcpy(bad_meta, good_meta, meta_bytes);
                int32_t overrun_sl[5] = {0, 32, 0, (int32_t)(exp_data_bytes - 16U), 0};
                memcpy(bad_meta + slices_off, overrun_sl, sizeof(overrun_sl));
                CHECK_OK(velri_plan_bind_weight_host(plan, s_meta, bad_meta, meta_bytes),
                         "moe meta->codecs basic meta bind");
                CHECK(velri_plan_bind_weight_host(plan, s_cb, &good_cb, sizeof(good_cb)) ==
                          VELRI_ERR_INVALID,
                      "moe meta->codecs cross-validates overrun on codec bind");
            }

            /* Valid meta -> valid codecs succeeds */
            CHECK_OK(velri_plan_bind_weight_host(plan, s_meta, good_meta, meta_bytes),
                     "moe meta->codecs accepts valid meta");
            CHECK_OK(velri_plan_bind_weight_host(plan, s_cb, &good_cb, sizeof(good_cb)),
                     "moe meta->codecs accepts valid codecs");

            velri_plan_destroy(plan);
            velri_graph_destroy(g);
        }
    }
    velri_os_aligned_free(good_meta);
    velri_os_aligned_free(bad_meta);

    /* ---- Part B: padded_k > 4096 automatic fallback to `.vtq_moe.deq` ---- */
    char vpath_bigk[256];
    snprintf(vpath_bigk, sizeof(vpath_bigk), "/tmp/velri_vtq_moe_bigk_%ld.vtq",
#if !defined(_WIN32)
             (long)getpid()
#else
             1L
#endif
    );
    {
        enum { E_BK = 2, R_BK = 2, T_BK = 2, M_BK = 16, K_BK = 4352 };
        qtest_tensor_list list = {0};
        for (uint32_t e = 0U; e < E_BK; ++e) {
            char base[128];
            snprintf(base, sizeof(base), "model.layers.0.mlp.experts.%u.bigk_proj", e);
            qtest_add_trellis_weight_ex(&list, base, M_BK, K_BK, K_BK, 0, 0, false, 0U, 1072U,
                                        &seed);
        }
        const char *extra =
            "\"quantization\":{\"quant_method\":\"vtq\",\"formats\":["
            "{\"fmt_code\":20,\"gain_u8\":[40,88],"
            "\"hw_codebook\":{\"type\":\"u8\",\"qmax\":127,\"tab_div\":64,"
            "\"tab_u8\":[8,14,20,26,32,38,44,50,56,62,68,74,80,86,92,98]}}]}";
        qtest_write_vtq(vpath_bigk, extra, &list);

        const velri_format_vtable *vt = velri_format_find("vtq");
        velri_format_reader *rd = nullptr;
        char err[256] = {0};
        CHECK_RC(vt->open(vpath_bigk, &rd, err, sizeof(err)), "open bigk moe vtq");

        float *x_host = (float *)malloc((size_t)T_BK * K_BK * sizeof(float));
        CHECK(x_host != nullptr, "alloc bigk x_host");
        for (size_t i = 0U; i < (size_t)T_BK * K_BK; ++i) x_host[i] = rng_f32(&seed, -0.5f, 0.5f);
        int32_t ids_host[T_BK * R_BK] = {0, 1, 1, -1};
        float wt_host[T_BK * R_BK] = {0.7f, 0.3f, 0.5f, 0.5f};
        float y_ref[T_BK * M_BK] = {0};
        float y_got[T_BK * M_BK] = {0};

        qtest_run_moe_case(vt, rd, vl_ctx, 0U, ~UINT64_C(0), "model.layers.0.mlp.experts",
                           "bigk_proj", E_BK, T_BK, T_BK, R_BK, M_BK, K_BK, false, true, true,
                           x_host, ids_host, wt_host, y_ref, false);
        for (uint32_t d = 0U; d < ndev; ++d) {
            /* With disabled_provider_mask=0, padded_k=4352 > 4096 MUST auto-fallback to .vtq_moe.deq! */
            qtest_run_moe_case(vt, rd, vl_ctx, d, 0ULL, "model.layers.0.mlp.experts", "bigk_proj",
                               E_BK, T_BK, T_BK, R_BK, M_BK, K_BK, false, true, true, x_host,
                               ids_host, wt_host, y_got, false);
            for (size_t i = 0U; i < (size_t)T_BK * M_BK; ++i) {
                CHECK(fabsf(y_got[i] - y_ref[i]) <= 1e-4f, "bigk >4096 fallback matches ref");
            }
        }
        free(x_host);
        vt->close(rd);
        for (uint32_t i = 0U; i < list.count; ++i) free(list.items[i].data);
        free(list.items);
        remove(vpath_bigk);
    }

    /* ---- Part C: reduce_sum == true with ALL ids == -1 and ALL wt == 0.0f writes exact 0.0f ---- */
    char vpath_zero[256];
    snprintf(vpath_zero, sizeof(vpath_zero), "/tmp/velri_vtq_moe_zero_%ld.vtq",
#if !defined(_WIN32)
             (long)getpid()
#else
             1L
#endif
    );
    {
        enum { E_Z = 4, R_Z = 2, T_Z = 4, M_Z = 32, K_Z = 256 };
        qtest_tensor_list list = {0};
        for (uint32_t e = 0U; e < E_Z; ++e) {
            char base[128];
            snprintf(base, sizeof(base), "model.layers.0.mlp.experts.%u.down_proj", e);
            qtest_add_trellis_weight(&list, base, M_Z, K_Z, K_Z, -1, true, false, 0U, 1072U, &seed);
        }
        const char *extra =
            "\"quantization\":{\"quant_method\":\"vtq\",\"formats\":["
            "{\"fmt_code\":20,\"gain_u8\":[40,88],"
            "\"hw_codebook\":{\"type\":\"u8\",\"qmax\":127,\"tab_div\":64,"
            "\"tab_u8\":[8,14,20,26,32,38,44,50,56,62,68,74,80,86,92,98]}}]}";
        qtest_write_vtq(vpath_zero, extra, &list);

        const velri_format_vtable *vt = velri_format_find("vtq");
        velri_format_reader *rd = nullptr;
        char err[256] = {0};
        CHECK_RC(vt->open(vpath_zero, &rd, err, sizeof(err)), "open zero moe vtq");

        float x_host[T_Z * R_Z * K_Z];
        for (size_t i = 0U; i < sizeof(x_host) / sizeof(x_host[0]); ++i) {
            x_host[i] = rng_f32(&seed, 0.25f, 1.0f);
        }
        int32_t ids_valid[T_Z * R_Z] = {0, 1, 2, 3, 1, 0, 3, 2};
        int32_t ids_all_neg[T_Z * R_Z] = {-1, -1, -1, -1, -1, -1, -1, -1};
        float wt_valid[T_Z * R_Z] = {0.6f, 0.4f, 0.5f, 0.5f, 0.3f, 0.7f, 0.8f, 0.2f};
        float wt_all_zero[T_Z * R_Z] = {0};

        for (uint32_t d = 0U; d < ndev; ++d) {
            velri_graph *g = nullptr;
            velri_manifest man;
            velri_manifest_init(&man);
            CHECK_OK(velri_graph_create(&g), "moe zero graph");
            velri_model_builder *mb = nullptr;
            CHECK_OK(velri_mb_create(g, &man, d, d, nullptr, nullptr, &mb), "moe zero mb");

            qtest_single_dev_consumer cinfo = {.dev = d};
            velri_format_attach_opts aopts = {
                .disabled_provider_mask = 0ULL,
                .query_consumers = qtest_single_dev_query_consumers,
                .query_consumers_user = &cinfo,
            };
            velri_format_builder_ctx bctx;
            memset(&bctx, 0, sizeof(bctx));
            CHECK_RC(vt->attach_builder(rd, vl_ctx, mb, &aopts, &bctx), "moe zero attach");

            velri_builder *gb = velri_mb_compute(mb);
            const size_t xd[3] = {T_Z, R_Z, K_Z};
            const size_t idd[2] = {T_Z, R_Z};
            velri_tensor x_t = velri_b_input(gb, VELRI_DTYPE_F32, 3U, xd);
            velri_tensor ids_t = velri_b_input(gb, VELRI_DTYPE_I32, 2U, idd);
            velri_tensor wt_t = velri_b_input(gb, VELRI_DTYPE_F32, 2U, idd);
            x_t.is_seq_dynamic = true;
            ids_t.is_seq_dynamic = true;
            wt_t.is_seq_dynamic = true;

            velri_tensor y_scratch = VELRI_TENSOR_NONE;
            CHECK(velri_mb_try_custom_moe_linear(mb, "model.layers.0.mlp.experts", "down_proj", E_Z,
                                                 x_t, ids_t, wt_t, M_Z, true, &y_scratch) &&
                      y_scratch.valid,
                  "moe zero custom op");
            velri_tensor y_out_t =
                velri_b_output(gb, VELRI_DTYPE_F32, y_scratch.rank, y_scratch.dims);
            velri_op_desc copy_op;
            memset(&copy_op, 0, sizeof(copy_op));
            copy_op.kind = VELRI_OP_VEC_AXPBY;
            copy_op.dynamic_seq = true;
            copy_op.num_inputs = 1U;
            copy_op.num_outputs = 1U;
            for (uint32_t i = 0U; i < VELRI_OP_MAX_INPUTS; ++i) copy_op.inputs[i] = VELRI_INVALID_ID;
            copy_op.inputs[0] = y_scratch.view_id;
            copy_op.outputs[0] = y_out_t.view_id;
            copy_op.attr.axpby.alpha = 1.0f;
            copy_op.attr.axpby.beta = 0.0f;
            CHECK_OK(velri_graph_add_op(g, &copy_op, d, nullptr), "moe zero copy op");
            velri_mb_destroy(mb);

            velri_plan *plan = nullptr;
            CHECK_OK(velri_plan_prepare(vl_ctx, g, nullptr, &plan), "moe zero plan");
            const char *codecs_name = nullptr;
            const void *codecs_data = nullptr;
            size_t codecs_bytes = 0U;
            CHECK_RC(vt->read_quant_codecs(rd, &codecs_name, &codecs_data, &codecs_bytes),
                     "moe zero codecs");
            void **owned = (void **)calloc(man.num_weights ? man.num_weights : 1U, sizeof(void *));
            CHECK(owned != nullptr, "moe zero owned");
            for (uint32_t wi = 0U; wi < man.num_weights; ++wi) {
                const velri_manifest_entry *e = &man.weights[wi];
                const char *src_name = velri_manifest_weight_source(e);
                if (strcmp(src_name, codecs_name) == 0) {
                    CHECK_OK(velri_plan_bind_weight_host(plan, e->storage_id, codecs_data,
                                                         codecs_bytes),
                             "moe zero bind codecs");
                    continue;
                }
                size_t bytes = velri_dtype_bytes(e->dtype);
                for (uint32_t k = 0U; k < e->rank; ++k) bytes *= e->dims[k];
                void *buf = velri_os_aligned_alloc(64U, bytes);
                CHECK(buf != nullptr, "moe zero alloc w");
                CHECK_RC(vt->materialize_weight(rd, src_name, e->dtype, e->rank, e->dims, buf,
                                                bytes),
                         "moe zero mat w");
                CHECK_OK(velri_plan_bind_weight_host(plan, e->storage_id, buf, bytes),
                         "moe zero bind w");
                owned[wi] = buf;
            }

            velri_slot *slot = nullptr;
            CHECK_OK(velri_slot_create(plan, &slot), "moe zero slot");
            float y_buf[T_Z * M_Z];
            velri_step_params sp = {.has_seq_len = true, .seq_len_override = T_Z};
            CHECK_OK(velri_slot_bind_host(slot, x_t.storage_id, x_host, sizeof(x_host)),
                     "moe zero bind x");
            CHECK_OK(velri_slot_bind_host(slot, y_out_t.storage_id, y_buf, sizeof(y_buf)),
                     "moe zero bind y");

            /* Step 1: valid ids & weights -> dirty scratch with non-zero values */
            CHECK_OK(velri_slot_bind_host(slot, ids_t.storage_id, ids_valid, sizeof(ids_valid)),
                     "moe zero bind ids_valid");
            CHECK_OK(velri_slot_bind_host(slot, wt_t.storage_id, wt_valid, sizeof(wt_valid)),
                     "moe zero bind wt_valid");
            CHECK_OK(velri_slot_run(slot, &sp, nullptr), "moe zero run 1");
            float max_abs = 0.0f;
            for (size_t i = 0U; i < T_Z * M_Z; ++i) {
                if (fabsf(y_buf[i]) > max_abs) max_abs = fabsf(y_buf[i]);
            }
            CHECK(max_abs > 1e-5f, "moe zero step 1 produced non-zero output");

            /* Step 2: ALL slots == -1 on SAME slot -> MUST overwrite output with exact 0.0f */
            for (size_t i = 0U; i < T_Z * M_Z; ++i) y_buf[i] = 777.0f;
            CHECK_OK(velri_slot_bind_host(slot, ids_t.storage_id, ids_all_neg, sizeof(ids_all_neg)),
                     "moe zero bind ids_all_neg");
            CHECK_OK(velri_slot_run(slot, &sp, nullptr), "moe zero run 2 (all -1)");
            for (size_t i = 0U; i < T_Z * M_Z; ++i) {
                CHECK(y_buf[i] == 0.0f, "reduce_sum all ids==-1 wrote exact 0.0f");
            }

            /* Step 3: re-dirty scratch with non-zero output */
            CHECK_OK(velri_slot_bind_host(slot, ids_t.storage_id, ids_valid, sizeof(ids_valid)),
                     "moe zero bind ids_valid 2");
            CHECK_OK(velri_slot_run(slot, &sp, nullptr), "moe zero run 3");
            max_abs = 0.0f;
            for (size_t i = 0U; i < T_Z * M_Z; ++i) {
                if (fabsf(y_buf[i]) > max_abs) max_abs = fabsf(y_buf[i]);
            }
            CHECK(max_abs > 1e-5f, "moe zero step 3 produced non-zero output");

            /* Step 4: ALL wt == 0.0f on SAME slot -> MUST overwrite output with exact 0.0f */
            for (size_t i = 0U; i < T_Z * M_Z; ++i) y_buf[i] = 888.0f;
            CHECK_OK(velri_slot_bind_host(slot, wt_t.storage_id, wt_all_zero, sizeof(wt_all_zero)),
                     "moe zero bind wt_all_zero");
            CHECK_OK(velri_slot_run(slot, &sp, nullptr), "moe zero run 4 (all wt==0)");
            for (size_t i = 0U; i < T_Z * M_Z; ++i) {
                CHECK(y_buf[i] == 0.0f, "reduce_sum all wt==0.0f wrote exact 0.0f");
            }

            velri_slot_destroy(slot);
            velri_plan_destroy(plan);
            for (uint32_t wi = 0U; wi < man.num_weights; ++wi) velri_os_aligned_free(owned[wi]);
            free(owned);
            velri_manifest_destroy(&man);
            velri_graph_destroy(g);
        }

        vt->close(rd);
        for (uint32_t i = 0U; i < list.count; ++i) free(list.items[i].data);
        free(list.items);
        remove(vpath_zero);
    }

    velri_context_destroy(vl_ctx);
    printf("  [PASS] Packed MoE negative validate_bind (both orders), padded_k>4096 fallback, "
           "and reduce_sum all-masked/zero-weight zeroing across %u device(s)\n",
           ndev);
}

static void test_vtq_packed_moe_prefill_coopmat(void) {
    char vpath[256];
    snprintf(vpath, sizeof(vpath), "/tmp/velri_vtq_moe_prefill_%ld.vtq",
#if !defined(_WIN32)
             (long)getpid()
#else
             1L
#endif
    );

    enum { E = 8, R = 4, MAX_T = 64 };
    uint64_t seed = 0x1230C00F99887766ULL;
    qtest_tensor_list list = {0};

    /* 3 projections covering:
     *  - fwht_proj:   rot=BLOCK_FWHT-256, suh=F16, orig_m=70 (non-64 tail!), K=512
     *  - idct_proj:   rot=INNER_DCT (q=3), suh=F32, orig_m=128, K=768
     *  - norot_proj:  rot=NONE, no suh (skips Stage 1!), orig_m=70, K=256 */
    for (uint32_t e = 0U; e < E; ++e) {
        char base[128];
        snprintf(base, sizeof(base), "model.layers.0.mlp.experts.%u.fwht_proj", e);
        qtest_add_trellis_weight(&list, base, 70U, 512U, 512U, 256, true, true, 0U, 1072U, &seed);
        snprintf(base, sizeof(base), "model.layers.0.mlp.experts.%u.idct_proj", e);
        qtest_add_trellis_weight_ex(&list, base, 128U, 768U, 768U, -1, 2, false, 0U, 1072U, &seed);
        snprintf(base, sizeof(base), "model.layers.0.mlp.experts.%u.norot_proj", e);
        qtest_add_trellis_weight_ex(&list, base, 70U, 256U, 256U, 0, 0, true, 0U, 1072U, &seed);
    }

    const char *extra =
        "\"quantization\":{\"quant_method\":\"vtq\",\"formats\":["
        "{\"fmt_code\":20,\"gain_u8\":[40,88],"
        "\"hw_codebook\":{\"type\":\"u8\",\"qmax\":127,\"tab_div\":64,"
        "\"tab_u8\":[8,14,20,26,32,38,44,50,56,62,68,74,80,86,92,98]}}]}";
    qtest_write_vtq(vpath, extra, &list);

    const velri_format_vtable *vt = velri_format_find("vtq");
    velri_format_reader *rd = nullptr;
    char err[256] = {0};
    CHECK_RC(vt->open(vpath, &rd, err, sizeof(err)), "open moe prefill vtq");

    velri_context *vl_ctx = nullptr;
    CHECK_OK(velri_context_create(nullptr, &vl_ctx), "create vl_ctx for moe prefill");
    const uint32_t ndev = velri_context_device_count(vl_ctx);

    typedef struct {
        const char *proj_name;
        uint32_t out_m;
        uint32_t k_dim;
        bool x_is_3d;
        bool reduce_sum;
        bool has_weights;
        bool skewed;
    } moe_pf_case;
    const moe_pf_case cases[] = {
        {"fwht_proj", 70U, 512U, false, false, true, false},
        {"fwht_proj", 70U, 512U, true, true, true, true},
        {"idct_proj", 128U, 768U, true, true, true, false},
        {"norot_proj", 70U, 256U, false, false, false, true},
        {"norot_proj", 70U, 256U, true, true, true, false},
    };
    const uint32_t active_ts[2] = {32U, 64U};

    float max_cpu_diff = 0.0f;
    float max_gpu_diff = 0.0f;
    for (size_t ci = 0U; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const size_t x_elems =
            (size_t)MAX_T * (cases[ci].x_is_3d ? (size_t)R : 1U) * (size_t)cases[ci].k_dim;
        float *x_host = (float *)malloc(x_elems * sizeof(float));
        int32_t ids_host[MAX_T * R];
        float wt_host[MAX_T * R];
        CHECK(x_host != nullptr, "alloc moe pf x");
        for (size_t i = 0U; i < x_elems; ++i) x_host[i] = rng_f32(&seed, -0.5f, 0.5f);

        for (uint32_t t = 0U; t < MAX_T; ++t) {
            for (uint32_t r = 0U; r < R; ++r) {
                if (t == 5U) {
                    /* All-masked token row: must output exact 0.0f! */
                    ids_host[t * R + r] = -1;
                    wt_host[t * R + r] = 0.25f;
                } else if (t == 17U && r == 2U) {
                    /* OOB expert ID (>= E): must be skipped / zeroed! */
                    ids_host[t * R + r] = (int32_t)E + 3;
                    wt_host[t * R + r] = 0.25f;
                } else if (t == 23U && r == 1U) {
                    /* Explicit zero weight: must be skipped / zeroed! */
                    ids_host[t * R + r] = (int32_t)(t % E);
                    wt_host[t * R + r] = 0.0f;
                } else if (cases[ci].skewed && r < 2U) {
                    /* Force > 64 tokens into expert 0 & 1 (multi-tile split!). */
                    ids_host[t * R + r] = (int32_t)r;
                    wt_host[t * R + r] = 0.35f;
                } else {
                    ids_host[t * R + r] = (int32_t)((t * 3U + r * 5U + (uint32_t)ci) % E);
                    wt_host[t * R + r] = 0.15f + 0.1f * (float)r;
                }
            }
        }

        for (size_t ti = 0U; ti < 2U; ++ti) {
            const uint32_t act_t = active_ts[ti];
            const size_t y_elems = (size_t)act_t *
                                   (cases[ci].reduce_sum ? 1U : (size_t)R) *
                                   (size_t)cases[ci].out_m;
            float *y_ref = (float *)calloc(y_elems, sizeof(float));
            float *y_got = (float *)calloc(y_elems, sizeof(float));
            CHECK(y_ref && y_got, "alloc moe pf y");

            qtest_run_moe_case(vt, rd, vl_ctx, 0U, ~UINT64_C(0), "model.layers.0.mlp.experts",
                               cases[ci].proj_name, E, MAX_T, act_t, R, cases[ci].out_m,
                               cases[ci].k_dim, cases[ci].x_is_3d, cases[ci].reduce_sum,
                               cases[ci].has_weights, x_host, ids_host, wt_host, y_ref, false);

            for (uint32_t d = 0U; d < ndev; ++d) {
                velri_device_caps dcaps;
                CHECK_OK(velri_context_device_caps(vl_ctx, d, &dcaps), "moe pf caps");
                const bool is_gpu = !dcaps.is_host_memory;
                const float tol = is_gpu ? 5e-2f : 1e-4f;

                qtest_run_moe_case(vt, rd, vl_ctx, d, 0ULL, "model.layers.0.mlp.experts",
                                   cases[ci].proj_name, E, MAX_T, act_t, R, cases[ci].out_m,
                                   cases[ci].k_dim, cases[ci].x_is_3d, cases[ci].reduce_sum,
                                   cases[ci].has_weights, x_host, ids_host, wt_host, y_got, true);

                float max_diff = 0.0f;
                for (size_t i = 0U; i < y_elems; ++i) {
                    float diff = fabsf(y_got[i] - y_ref[i]);
                    if (diff > max_diff) max_diff = diff;
                }
                if (is_gpu) {
                    if (max_diff > max_gpu_diff) max_gpu_diff = max_diff;
                } else {
                    if (max_diff > max_cpu_diff) max_cpu_diff = max_diff;
                }
                if (max_diff > tol) {
                    fprintf(stderr, "MOE PF MISMATCH proj=%s T=%u dev=%u max_diff=%.6e tol=%.2e\n",
                            cases[ci].proj_name, act_t, d, max_diff, tol);
                }
                CHECK(max_diff <= tol, "grouped MoE prefill matches CPU reference");

                /* Verify all-masked token row 5 produced exact 0.0f. */
                if (cases[ci].reduce_sum) {
                    for (uint32_t m = 0U; m < cases[ci].out_m; ++m) {
                        CHECK(y_got[5U * cases[ci].out_m + m] == 0.0f,
                              "moe pf reduce_sum all-masked row == 0.0f");
                    }
                } else {
                    for (uint32_t r = 0U; r < R; ++r) {
                        for (uint32_t m = 0U; m < cases[ci].out_m; ++m) {
                            CHECK(y_got[(5U * R + r) * cases[ci].out_m + m] == 0.0f,
                                  "moe pf non-reduce zero-bucket row == 0.0f");
                        }
                    }
                    if (cases[ci].has_weights) {
                        for (uint32_t m = 0U; m < cases[ci].out_m; ++m) {
                            CHECK(y_got[(23U * R + 1U) * cases[ci].out_m + m] == 0.0f,
                                  "moe pf non-reduce wt==0 zero-bucket == 0.0f");
                        }
                    }
                }
            }
            free(y_ref);
            free(y_got);
        }
        free(x_host);
    }

    velri_context_destroy(vl_ctx);
    vt->close(rd);
    for (uint32_t i = 0U; i < list.count; ++i) free(list.items[i].data);
    free(list.items);
    remove(vpath);

#if __has_include(<velri_lib/backend_vulkan_ext.h>)
    /* Direct SPIR-V provider encode check: verify F32 y_part vs F16 y_part & stage counts! */
    {
        const velri_ext_spirv_provider_v1 *sp = velri_vtq_moe_spirv_provider();
        if (sp) {
            CHECK(sp->num_shaders == 6U, "moe spv provider exposes 6 shaders");

            velri_resolved_op rop;
            memset(&rop, 0, sizeof(rop));
            rop.raw.kind = VELRI_OP_CUSTOM;
            rop.raw.num_inputs = 6U;
            rop.raw.num_outputs = 1U;
            for (uint32_t i = 0U; i < 6U; ++i) rop.input_present[i] = true;
            rop.inputs[0].rank = 3U;
            rop.inputs[0].dims[0] = 512U;
            rop.inputs[0].dims[1] = 8U;
            rop.inputs[0].dims[2] = 512U;
            rop.inputs[0].strides[0] = 8U * 512U;
            rop.inputs[0].strides[1] = 512U;
            rop.inputs[1].rank = 2U;
            rop.inputs[1].dims[0] = 512U;
            rop.inputs[1].dims[1] = 8U;
            rop.inputs[1].strides[0] = 8U;
            rop.inputs[2] = rop.inputs[1];
            rop.outputs[0].rank = 2U;
            rop.outputs[0].dims[0] = 512U;
            rop.outputs[0].dims[1] = 2048U;
            rop.outputs[0].strides[0] = 2048U;

            vtq_trellis_moe_params mp = {
                .num_experts = 256U,
                .orig_m = 2048U,
                .padded_m = 2048U,
                .padded_k = 512U,
                .rot_kind = VTQ_ROT_BLOCK_FWHT,
                .rot_block_size = 256U,
                .flags = VTQ_MOE_FLAG_D_ROW_F16 | VTQ_MOE_FLAG_HAS_SUH | VTQ_MOE_FLAG_SUH_F16 |
                         VTQ_MOE_FLAG_REDUCE_SUM,
                .pad = 0U,
            };
            rop.raw.attr.custom.params_size = (uint32_t)sizeof(mp);
            memcpy(rop.raw.attr.custom.params, &mp, sizeof(mp));

            velri_ext_spirv_caps caps = {
                .caps_mask = VELRI_EXT_SPIRV_CAP_FP16_INT8 | VELRI_EXT_SPIRV_CAP_SUBGROUP_32 |
                             VELRI_EXT_SPIRV_CAP_COOPMAT_F16,
                .max_push_const_bytes = 128U,
                .max_wg_count = {65535U, 65535U, 65535U},
                .max_scratch_bytes = 32U * 1024U * 1024U,
            };
            size_t req_scratch = 0U;
            uint32_t bmask = 0U;
            CHECK_OK(sp->query(&rop, &caps, &req_scratch, &bmask, nullptr), "moe pf spv query");
            CHECK(req_scratch > 0U && req_scratch <= caps.max_scratch_bytes,
                  "moe pf spv query fits within 32 MiB shared scratch");

            velri_ext_spirv_encode_ctx ectx;
            memset(&ectx, 0, sizeof(ectx));
            ectx.op = &rop;
            ectx.caps = caps;
            ectx.active_rows = 512U;
            ectx.allow_scratch = true;
            ectx.scratch_bda = 0x100000ULL;
            ectx.scratch_bytes = 32U * 1024U * 1024U; /* 20.03 MiB F16 y_part fits; 36 MiB F32 does not */
            velri_ext_spirv_stage stgs[VELRI_EXT_SPIRV_MAX_STAGES];
            uint32_t nstg = 0U;
            size_t sused = 0U;
            CHECK_OK(sp->encode(&ectx, stgs, &nstg, &sused), "moe pf spv encode F16 y_part");
            CHECK(nstg == 4U && stgs[0].shader_index == 3U && stgs[1].shader_index == 1U &&
                      stgs[2].shader_index == 4U && stgs[3].shader_index == 5U,
                  "moe pf 4-stage pipeline (bucket -> rot_f16 -> coopmat -> reduce)");
            CHECK(sused <= 32U * 1024U * 1024U, "moe pf F16 y_part fits in 32 MiB");

            /* With T=64 (much smaller): F32 y_part fits inside 32 MiB! */
            ectx.active_rows = 64U;
            CHECK_OK(sp->encode(&ectx, stgs, &nstg, &sused), "moe pf spv encode F32 y_part");
            CHECK(nstg == 4U && sused > 64U * 8U * 2048U * 4U, "moe pf T=64 selects F32 y_part");
        }
    }
#endif

    printf("  [PASS] Grouped-Expert CoopMat F16 MoE Prefill parity across %u device(s) "
           "(T=32/64, uniform+skewed, invalid/OOB/wt==0, reduce_sum=0/1, NONE/FWHT/DCT, "
           "F32/F16 y_part, cpu_diff=%.2e gpu_diff=%.2e)\n",
           ndev, max_cpu_diff, max_gpu_diff);
}

/* ---- Test 12.5: All 22 VTQ Format Codes Unified SWAR Parity (Linear + MoE, Decode + Prefill) ---- */

static void test_vtq_all_22_formats_swar_parity(velri_context *ctx, velri_ext_op_id trellis_id,
                                                velri_ext_op_id moe_id) {
    static const struct {
        uint16_t code;
        uint8_t k_bits, frac, nl, h_bits, u_layout;
        uint16_t st_bytes;
    } k_all22[22] = {
        {15U, 2U, VTQ_TRELLIS_FRAC_GOSSET84, 16U, 1U, VTQ_TRELLIS_U_LSB_ONLY,       816U},
        {17U, 2U, VTQ_TRELLIS_FRAC_D4,       16U, 1U, VTQ_TRELLIS_U_LSB_ONLY,       944U},
        {20U, 2U, VTQ_TRELLIS_FRAC_PLAIN,    16U, 1U, VTQ_TRELLIS_U_EO1,           1072U},
        {22U, 3U, VTQ_TRELLIS_FRAC_D4_EQ,    16U, 1U, VTQ_TRELLIS_U_GENERAL_EO_LSB, 1200U},
        {25U, 3U, VTQ_TRELLIS_FRAC_GOSSET84, 16U, 1U, VTQ_TRELLIS_U_GENERAL_EO_LSB, 1328U},
        {24U, 3U, VTQ_TRELLIS_FRAC_GOSSET84, 16U, 2U, VTQ_TRELLIS_U_GENERAL_EO_LSB, 1360U},
        {26U, 3U, VTQ_TRELLIS_FRAC_D4,       16U, 1U, VTQ_TRELLIS_U_GENERAL_EO_LSB, 1456U},
        {27U, 3U, VTQ_TRELLIS_FRAC_D4,       16U, 2U, VTQ_TRELLIS_U_GENERAL_EO_LSB, 1488U},
        {30U, 3U, VTQ_TRELLIS_FRAC_PLAIN,     8U, 2U, VTQ_TRELLIS_U_GENERAL_EO_LSB, 1616U},
        {31U, 3U, VTQ_TRELLIS_FRAC_PLAIN,    16U, 2U, VTQ_TRELLIS_U_GENERAL_EO_LSB, 1616U},
        {32U, 4U, VTQ_TRELLIS_FRAC_D4_EQ,    16U, 2U, VTQ_TRELLIS_U_GENERAL_EO_LSB, 1744U},
        {35U, 4U, VTQ_TRELLIS_FRAC_GOSSET84, 16U, 2U, VTQ_TRELLIS_U_GENERAL_EO_LSB, 1872U},
        {37U, 4U, VTQ_TRELLIS_FRAC_D4,       16U, 2U, VTQ_TRELLIS_U_GENERAL_EO_LSB, 2000U},
        {40U, 4U, VTQ_TRELLIS_FRAC_PLAIN,    16U, 3U, VTQ_TRELLIS_U_EO_U2,         2160U},
        {42U, 5U, VTQ_TRELLIS_FRAC_D4_EQ,    16U, 2U, VTQ_TRELLIS_U_GENERAL_EO_LSB, 2256U},
        {45U, 5U, VTQ_TRELLIS_FRAC_GOSSET84, 16U, 2U, VTQ_TRELLIS_U_GENERAL_EO_LSB, 2384U},
        {47U, 5U, VTQ_TRELLIS_FRAC_D4,       16U, 2U, VTQ_TRELLIS_U_GENERAL_EO_LSB, 2512U},
        {50U, 5U, VTQ_TRELLIS_FRAC_PLAIN,     4U, 3U, VTQ_TRELLIS_U_EO_U2_EO,      2672U},
        {51U, 5U, VTQ_TRELLIS_FRAC_PLAIN,    16U, 3U, VTQ_TRELLIS_U_EO_U2_EO,      2672U},
        {55U, 6U, VTQ_TRELLIS_FRAC_GOSSET84, 16U, 3U, VTQ_TRELLIS_U_GENERAL_EO_LSB, 2928U},
        {57U, 6U, VTQ_TRELLIS_FRAC_D4,       16U, 3U, VTQ_TRELLIS_U_GENERAL_EO_LSB, 3056U},
        {60U, 6U, VTQ_TRELLIS_FRAC_PLAIN,    16U, 3U, VTQ_TRELLIS_U_EO_U4,         3184U},
    };

    const uint32_t ndev = velri_context_device_count(ctx);
    uint64_t seed = 0x22F04A7512345678ULL;
    vtq_trellis_codec_entry codecs[22];
    for (uint32_t i = 0U; i < 22U; ++i) {
        codecs[i] = make_synth_codec(k_all22[i].k_bits, k_all22[i].frac, k_all22[i].nl,
                                     k_all22[i].h_bits, k_all22[i].u_layout, k_all22[i].st_bytes,
                                     &seed);
        CHECK(vtq_trellis_codec_valid(&codecs[i]), "all-22 codec valid");
    }

    /* 1. Dense linear (T=1 sg32 full-K + Split-K, T=32 CoopMat F16 full-K, orig_m=70 non-16 tail)
     *    across ALL 22 format codes (100% of unified SWAR fast_modes + nl=4/8 fallback) and
     *    CPU base vs avx512 vs GPU. */
    const uint32_t orig_m = 70U;
    const uint32_t padded_m = 80U;
    const uint32_t padded_k = 512U;
    const uint32_t nbg = padded_m / VTQ_TRELLIS_SUPER_ROWS;
    const uint32_t nsb = padded_k / VTQ_TRELLIS_TILE_COLS;

    float *hx32 = (float *)malloc(32U * padded_k * sizeof(float));
    uint16_t drow_f16[80];
    float bias[70];
    CHECK(hx32 != nullptr, "alloc all22 hx");
    for (uint32_t i = 0U; i < 32U * padded_k; ++i) hx32[i] = rng_f32(&seed, -0.5f, 0.5f);
    for (uint32_t r = 0U; r < padded_m; ++r) drow_f16[r] = f32_to_f16(rng_f32(&seed, 0.01f, 0.04f));
    for (uint32_t r = 0U; r < orig_m; ++r) bias[r] = rng_f32(&seed, -0.25f, 0.25f);

    /* Base CPU reference context so AVX-512 VTQ_300 fast_fmt31 is verified against base too. */
    const char *only_cpu[1] = {"cpu"};
    velri_backend_option bopt = {.backend_name = "cpu", .key = "variant", .value = "base"};
    velri_context_config bcfg = {
        .options = &bopt, .num_options = 1U, .enabled_backends = only_cpu, .num_enabled_backends = 1U,
    };
    velri_context *base_ctx = nullptr;
    velri_ext_op_id base_tid = VELRI_EXT_OP_INVALID_ID;
    CHECK_OK(velri_context_create(&bcfg, &base_ctx), "all22 base ctx");
    CHECK_OK(velri_vtq_register_ext_ops(base_ctx, &base_tid), "all22 base ext op");

    float max_lin_dec_diff = 0.0f;
    float max_lin_pf_diff = 0.0f;
    for (uint32_t fi = 0U; fi < 22U; ++fi) {
        size_t wbytes = (size_t)nbg * (size_t)nsb * (size_t)codecs[fi].st_bytes;
        uint8_t *wbuf = (uint8_t *)malloc(wbytes);
        CHECK(wbuf != nullptr, "alloc all22 w");
        for (size_t j = 0U; j < wbytes; ++j) wbuf[j] = (uint8_t)(rng_u32(&seed) & 0xFFU);
        int32_t sl[5] = {0, (int32_t)padded_m, (int32_t)fi, 0, -1};

        const uint32_t rows_list[2] = {1U, 32U};
        for (int ri = 0; ri < 2; ++ri) {
            uint32_t rows = rows_list[ri];
            float *y_base = (float *)calloc((size_t)rows * orig_m, sizeof(float));
            float *y_cur = (float *)calloc((size_t)rows * orig_m, sizeof(float));
            CHECK(y_base && y_cur, "alloc all22 y");

            run_trellis_linear_on_dev(base_ctx, base_tid, 0U, rows, orig_m, padded_m, padded_k,
                                      padded_k, hx32, wbuf, wbytes, bias, drow_f16, true, sl, 1U,
                                      5U, codecs, 22U, y_base);

            for (uint32_t d = 0U; d < ndev; ++d) {
                run_trellis_linear_on_dev(ctx, trellis_id, d, rows, orig_m, padded_m, padded_k,
                                          padded_k, hx32, wbuf, wbytes, bias, drow_f16, true, sl,
                                          1U, 5U, codecs, 22U, y_cur);
                velri_device_caps dcaps;
                CHECK_OK(velri_context_device_caps(ctx, d, &dcaps), "all22 dcaps");
                float tol = (!dcaps.is_host_memory && rows >= 16U) ? 3e-2f : 2e-4f;
                float md = 0.0f;
                for (size_t k = 0U; k < (size_t)rows * orig_m; ++k) {
                    CHECK(isfinite(y_cur[k]), "all22 linear finite");
                    float e = fabsf(y_cur[k] - y_base[k]);
                    if (e > md) md = e;
                }
                if (md > tol) {
                    fprintf(stderr, "ALL22 LINEAR MISMATCH fmt=%u rows=%u dev=%u diff=%.4e tol=%.2e\n",
                            (unsigned)k_all22[fi].code, rows, d, md, tol);
                    exit(1);
                }
                if (rows == 1U) {
                    if (md > max_lin_dec_diff) max_lin_dec_diff = md;
                } else {
                    if (md > max_lin_pf_diff) max_lin_pf_diff = md;
                }
            }
            free(y_base);
            free(y_cur);
        }
        free(wbuf);
    }
    velri_context_destroy(base_ctx);

    /* 2. Packed Routed MoE (`E = 22`, one expert per format code!) across T=1 (`moe_decode_sg32`)
     *    AND T=32 (`moe_prefill_coopmat_f16`), verifying every format on CPU & Vulkan GPU! */
    enum { E22 = 22, R22 = 4, M22 = 64, K22 = 512 };
    const uint32_t m_nbg = M22 / VTQ_TRELLIS_SUPER_ROWS;
    const uint32_t m_nsb = K22 / VTQ_TRELLIS_TILE_COLS;
    size_t exp_offs[E22];
    size_t exp_sizes[E22];
    size_t tot_data = 0U;
    for (uint32_t e = 0U; e < E22; ++e) {
        exp_offs[e] = tot_data;
        exp_sizes[e] = (size_t)m_nbg * (size_t)m_nsb * (size_t)codecs[e].st_bytes;
        tot_data += (exp_sizes[e] + 15U) & ~(size_t)15U;
    }
    const uint32_t descs_off = 64U;
    const uint32_t slices_off = (descs_off + E22 * 32U + 15U) & ~15U;
    const uint32_t drow_off = (slices_off + E22 * 5U * 4U + 15U) & ~15U;
    const uint32_t meta_bytes = (drow_off + E22 * M22 * 2U + 15U) & ~15U;
    uint8_t *m_data = (uint8_t *)calloc(1U, tot_data);
    uint8_t *m_meta = (uint8_t *)calloc(1U, meta_bytes);
    CHECK(m_data && m_meta, "alloc all22 moe");
    for (size_t j = 0U; j < tot_data; ++j) m_data[j] = (uint8_t)(rng_u32(&seed) & 0xFFU);

    vtq_moe_meta_header mhdr = {
        .magic = VTQ_MOE_META_MAGIC_VAL, .num_experts = E22, .padded_m = M22, .padded_k = K22,
        .total_slices = E22, .slice_cols = 5U, .rot_kind = (uint32_t)VTQ_ROT_NONE,
        .rot_block_size = 0U, .flags = VTQ_MOE_FLAG_D_ROW_F16, .descs_byte_off = descs_off,
        .slices_byte_off = slices_off, .d_row_byte_off = drow_off, .suh_byte_off = 0U,
        .total_meta_bytes = meta_bytes, .total_data_bytes = (uint64_t)tot_data,
    };
    memcpy(m_meta, &mhdr, sizeof(mhdr));
    uint16_t *dr_dst = (uint16_t *)(m_meta + drow_off);
    for (uint32_t e = 0U; e < E22; ++e) {
        vtq_moe_expert_desc ed = {
            .data_byte_off = (uint64_t)exp_offs[e], .data_bytes = (uint32_t)exp_sizes[e],
            .slice_off = e, .num_slices = 1U, .d_row_off = e * M22, .suh_off = 0U, .pad = 0U,
        };
        memcpy(m_meta + descs_off + (size_t)e * sizeof(ed), &ed, sizeof(ed));
        int32_t esl[5] = {0, M22, (int32_t)e, 0, 0};
        memcpy(m_meta + slices_off + (size_t)e * sizeof(esl), esl, sizeof(esl));
        for (uint32_t r = 0U; r < M22; ++r) {
            dr_dst[e * M22 + r] = f32_to_f16(rng_f32(&seed, 0.01f, 0.04f));
        }
    }

    float max_moe_dec_diff = 0.0f;
    float max_moe_pf_diff = 0.0f;
    /* Sweep all 22 experts via T=1 (6 rounds of 4 experts) and T=32 (all 22 experts in one batch). */
    for (uint32_t pass = 0U; pass < 7U; ++pass) {
        const uint32_t rows = (pass < 6U) ? 1U : 32U;
        int32_t ids[32 * R22];
        float wts[32 * R22];
        for (uint32_t t = 0U; t < rows; ++t) {
            for (uint32_t r = 0U; r < R22; ++r) {
                ids[t * R22 + r] = (pass < 6U) ? (int32_t)((pass * R22 + r) % E22)
                                               : (int32_t)((t * R22 + r) % E22);
                wts[t * R22 + r] = 0.25f;
            }
        }
        float *y_cpu = (float *)calloc((size_t)rows * M22, sizeof(float));
        float *y_dev = (float *)calloc((size_t)rows * M22, sizeof(float));
        CHECK(y_cpu && y_dev, "alloc all22 moe y");

        for (uint32_t d = 0U; d < ndev; ++d) {
            velri_graph *g = nullptr;
            CHECK_OK(velri_graph_create(&g), "all22 moe g");
            velri_storage_id sx, sids, swt, sdata, smeta, scb, sy;
            velri_view_id vx, vids, vwt, vdata, vmeta, vcb, vy;
            add_store_view_2d(g, d, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, rows, K22, &sx, &vx);
            add_store_view_2d(g, d, VELRI_STORAGE_INPUT, VELRI_DTYPE_I32, rows, R22, &sids, &vids);
            add_store_view_2d(g, d, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, rows, R22, &swt, &vwt);
            add_store_view_1d(g, d, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_U8, tot_data, &sdata, &vdata);
            add_store_view_1d(g, d, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_U8, meta_bytes, &smeta, &vmeta);
            add_store_view_1d(g, d, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_U8, sizeof(codecs), &scb, &vcb);
            add_store_view_2d(g, d, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, rows, M22, &sy, &vy);

            velri_op_desc op;
            memset(&op, 0, sizeof(op));
            op.kind = VELRI_OP_CUSTOM;
            op.dynamic_seq = true;
            op.num_inputs = 6U;
            op.num_outputs = 1U;
            op.inputs[0] = vx; op.inputs[1] = vids; op.inputs[2] = vwt;
            op.inputs[3] = vdata; op.inputs[4] = vmeta; op.inputs[5] = vcb;
            op.outputs[0] = vy;
            vtq_trellis_moe_params mp = {
                .num_experts = E22, .orig_m = M22, .padded_m = M22, .padded_k = K22,
                .rot_kind = (uint32_t)VTQ_ROT_NONE, .rot_block_size = 0U,
                .flags = VTQ_MOE_FLAG_D_ROW_F16 | VTQ_MOE_FLAG_REDUCE_SUM, .pad = 0U,
            };
            op.attr.custom.ext_op_id = moe_id;
            op.attr.custom.params_size = (uint32_t)sizeof(mp);
            memcpy(op.attr.custom.params, &mp, sizeof(mp));
            CHECK_OK(velri_graph_add_op(g, &op, d, nullptr), "all22 moe add op");

            velri_plan *plan = nullptr;
            CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "all22 moe plan");
            CHECK_OK(velri_plan_bind_weight_host(plan, scb, codecs, sizeof(codecs)), "all22 cb");
            CHECK_OK(velri_plan_bind_weight_host(plan, smeta, m_meta, meta_bytes), "all22 meta");
            CHECK_OK(velri_plan_bind_weight_host(plan, sdata, m_data, tot_data), "all22 data");

            velri_slot *slot = nullptr;
            CHECK_OK(velri_slot_create(plan, &slot), "all22 moe slot");
            float *ydst = (d == 0U) ? y_cpu : y_dev;
            CHECK_OK(velri_slot_bind_host(slot, sx, hx32, (size_t)rows * K22 * sizeof(float)), "x");
            CHECK_OK(velri_slot_bind_host(slot, sids, ids, (size_t)rows * R22 * sizeof(int32_t)), "i");
            CHECK_OK(velri_slot_bind_host(slot, swt, wts, (size_t)rows * R22 * sizeof(float)), "w");
            CHECK_OK(velri_slot_bind_host(slot, sy, ydst, (size_t)rows * M22 * sizeof(float)), "y");
            CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "all22 moe run");

            if (d > 0U) {
                float tol = (rows >= 16U) ? 3e-2f : 2e-4f;
                float md = 0.0f;
                for (size_t k = 0U; k < (size_t)rows * M22; ++k) {
                    CHECK(isfinite(y_dev[k]), "all22 moe finite");
                    float e = fabsf(y_dev[k] - y_cpu[k]);
                    if (e > md) md = e;
                }
                if (md > tol) {
                    fprintf(stderr, "ALL22 MOE MISMATCH pass=%u rows=%u dev=%u diff=%.4e tol=%.2e\n",
                            pass, rows, d, md, tol);
                    exit(1);
                }
                if (rows == 1U) {
                    if (md > max_moe_dec_diff) max_moe_dec_diff = md;
                } else {
                    if (md > max_moe_pf_diff) max_moe_pf_diff = md;
                }
            }
            velri_slot_destroy(slot);
            velri_plan_destroy(plan);
            velri_graph_destroy(g);
        }
        free(y_cpu);
        free(y_dev);
    }

    free(m_data);
    free(m_meta);
    free(hx32);
    printf("  [PASS] All 22 VTQ formats unified SWAR parity (Linear T=1 diff=%.2e, T=32 diff=%.2e; "
           "MoE T=1 diff=%.2e, T=32 diff=%.2e)\n",
           max_lin_dec_diff, max_lin_pf_diff, max_moe_dec_diff, max_moe_pf_diff);
}

typedef struct {
    uint8_t *dst;
    size_t cap;
    size_t written;
} moe_stream_test_ctx;

static velri_rc moe_stream_test_cb(void *raw, size_t off, const void *data, size_t bytes) {
    moe_stream_test_ctx *c = (moe_stream_test_ctx *)raw;
    CHECK(off <= c->cap && bytes <= c->cap - off, "moe stream chunk bounds");
    if (bytes > 0U) {
        memcpy(c->dst + off, data, bytes);
        c->written += bytes;
    }
    return VELRI_RC_OK;
}

static void test_vtq_moe_stream_parity(void) {
    char vpath[256];
    snprintf(vpath, sizeof(vpath), "/tmp/velri_vtq_moe_stream_%ld.vtq",
#if !defined(_WIN32)
             (long)getpid()
#else
             1L
#endif
    );

    /* Write 6 experts with out-of-order disk offsets and >= 5 MiB total payload to exercise
     * O_DIRECT sequential streaming + stream_order_key + non-16B-aligned expert zero padding. */
    uint64_t seed = 0x57EA110012345678ULL;
    qtest_tensor_list list = {0};
    const uint32_t perm[6] = {3U, 0U, 5U, 2U, 4U, 1U};
    const size_t raw_sizes[6] = {900001U, 900003U, 900007U, 900015U, 900016U, 900005U};
    size_t expected_total = 0U;
    for (uint32_t i = 0U; i < 6U; ++i) {
        expected_total += (raw_sizes[i] + 15U) & ~(size_t)15U;
    }
    for (uint32_t pi = 0U; pi < 6U; ++pi) {
        uint32_t e = perm[pi];
        char name[128];
        snprintf(name, sizeof(name), "model.layers.0.mlp.experts.%u.down_proj.vtq.data", e);
        size_t nb = raw_sizes[e];
        uint8_t *buf = (uint8_t *)malloc(nb);
        CHECK(buf != nullptr, "alloc stream expert");
        for (size_t j = 0U; j < nb; ++j) buf[j] = (uint8_t)(rng_u32(&seed) & 0xFFU);
        size_t shape[1] = {nb};
        qtest_push_tensor(&list, name, "u8", 1U, shape, buf, nb);
    }
    const char *extra =
        "\"quantization\":{\"quant_method\":\"vtq\",\"formats\":["
        "{\"fmt_code\":31,\"gain_u8\":[24,48,72,96],"
        "\"hw_codebook\":{\"type\":\"u8\",\"qmax\":127,\"tab_div\":64,"
        "\"tab_u8\":[4,8,12,16,20,24,28,32,36,40,44,48,52,56,60,64,"
        "68,72,76,80,84,88,92,96,100,104,108,112,116,120,124,127]}}]}";
    qtest_write_vtq(vpath, extra, &list);

    const velri_format_vtable *vt = velri_format_find("vtq");
    velri_format_reader *rd = nullptr;
    char err[256] = {0};
    CHECK_RC(vt->open(vpath, &rd, err, sizeof(err)), "open moe stream vtq");

    /* Verify stream_order_key returns minimum disk offset (expert 3, written first!). */
    const char *moe_name = "model.layers.0.mlp.experts.down_proj.vtq_moe.data";
    uint32_t sk_shard = 99U;
    uint64_t sk_off = 999999ULL;
    CHECK(vt->stream_order_key != nullptr, "vtq exposes stream_order_key");
    CHECK_RC(vt->stream_order_key(rd, moe_name, &sk_shard, &sk_off), "stream_order_key moe");
    velri_format_tensor_desc e3_td;
    CHECK_RC(vt->find_tensor(rd, "model.layers.0.mlp.experts.3.down_proj.vtq.data", &e3_td, nullptr),
             "find e3");
    CHECK(sk_shard == e3_td.shard_index && sk_off == e3_td.byte_offset,
          "stream_order_key returns earliest expert offset");

    /* Build exact expected buffer manually (matching vtq_materialize_moe_data). */
    uint8_t *ref_buf = (uint8_t *)calloc(1U, expected_total);
    CHECK(ref_buf != nullptr, "alloc ref_buf");
    size_t cur = 0U;
    for (uint32_t e = 0U; e < 6U; ++e) {
        char dname[128];
        snprintf(dname, sizeof(dname), "model.layers.0.mlp.experts.%u.down_proj.vtq.data", e);
        velri_format_tensor_desc td;
        const void *p = nullptr;
        CHECK_RC(vt->find_tensor(rd, dname, &td, &p), "find expert for ref");
        memcpy(ref_buf + cur, p, td.byte_size);
        cur += (td.byte_size + 15U) & ~(size_t)15U;
    }
    CHECK(cur == expected_total, "ref total matches");

    /* Stream via O_DIRECT when supported by /tmp filesystem (graceful skip on tmpfs). */
    void *stream = vt->stream_begin(rd, 2U);
    if (stream) {
        uint8_t *got_buf = (uint8_t *)malloc(expected_total);
        CHECK(got_buf != nullptr, "alloc got_buf");
        memset(got_buf, 0xA5, expected_total); /* sentinel to verify 16B zero-padding! */
        moe_stream_test_ctx sctx = {.dst = got_buf, .cap = expected_total, .written = 0U};
        CHECK_RC(vt->stream_tensor(stream, moe_name, moe_stream_test_cb, &sctx),
                 "stream .vtq_moe.data");
        CHECK(sctx.written == expected_total, "stream wrote exact byte count");
        CHECK(memcmp(got_buf, ref_buf, expected_total) == 0,
              "streamed .vtq_moe.data byte-for-byte identical to materialize_moe_data");
        free(got_buf);
        vt->stream_end(stream);
        printf("  [PASS] O_DIRECT .vtq_moe.data sequential streaming + stream_order_key "
               "(6 out-of-order experts, non-16B pad, %zu B byte-exact)\n",
               expected_total);
    } else {
        printf("  [PASS] .vtq_moe.data stream_order_key verified (O_DIRECT unavailable on /tmp)\n");
    }

    free(ref_buf);
    vt->close(rd);
    for (uint32_t i = 0U; i < list.count; ++i) free(list.items[i].data);
    free(list.items);
    remove(vpath);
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
    velri_ext_op_id moe_id = VELRI_EXT_OP_INVALID_ID;
    CHECK_OK(velri_vtq_register_ext_ops(ctx, &trellis_id), "register vtq ext ops");
    CHECK_OK(velri_vtq_register_gather_ext_op(ctx, &gather_id), "register vtq gather ext op");
    CHECK_OK(velri_vtq_register_moe_ext_op(ctx, &moe_id), "register vtq moe ext op");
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
    test_vtq_all_22_formats_swar_parity(ctx, trellis_id, moe_id);
#if __has_include(<velri_lib/backend_vulkan_ext.h>)
    test_vtq_spirv_provider_zero_scratch();
#endif
    test_trellis_gather_cpu_vs_gpu(ctx, gather_id);
    test_trellis_negative_validation(ctx, trellis_id, gather_id);
    velri_context_destroy(ctx);
    test_vtq_trellis_custom_op_fallback_parity();
    test_vtq_weight_type_ignores_i8_tables();
    test_vtq_disk_streaming_e2e();
    test_vtq_v2_canonical_int_buffers_and_rope_params();
    test_vtq_packed_moe_parity();
    test_vtq_packed_moe_edge_and_negative();
    test_vtq_packed_moe_prefill_coopmat();
    test_vtq_moe_stream_parity();
    printf("ALL Stage 1+2+3+F4+11.2+11.3+12.5 VTQ plugin, quantization, MoE & streaming tests PASSED!\n");
    return 0;
}
