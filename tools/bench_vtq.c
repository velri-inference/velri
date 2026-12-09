#include "formats/vtq/vtq_internal.h"
#include <velri_lib/platform.h>
#include <velri_lib/velri_lib.h>

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            fprintf(stderr, "bench_vtq FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));            \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)

#define CHECK_OK(st, msg)                                                                          \
    do {                                                                                           \
        velri_status _s = (st);                                                                    \
        if (_s != VELRI_OK) {                                                                      \
            fprintf(stderr, "bench_vtq FAIL [%s:%d]: %s (status=%d)\n", __FILE__, __LINE__, (msg), \
                    (int)_s);                                                                      \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)

/* ---- Deterministic PRNG & Helpers ---- */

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

static void fill_random_bytes(uint8_t *dst, size_t n, uint64_t *seed) {
    size_t i = 0U;
    while (i + 4U <= n) {
        uint32_t w = rng_u32(seed);
        memcpy(dst + i, &w, 4U);
        i += 4U;
    }
    while (i < n) {
        dst[i++] = (uint8_t)(rng_u32(seed) & 0xFFU);
    }
}

static void fill_f32(float *dst, size_t n, float lo, float hi, uint64_t *seed) {
    for (size_t i = 0U; i < n; ++i) {
        dst[i] = rng_f32(seed, lo, hi);
    }
}

static void fill_f16(uint16_t *dst, size_t n, float lo, float hi, uint64_t *seed) {
    for (size_t i = 0U; i < n; ++i) {
        dst[i] = f32_to_f16(rng_f32(seed, lo, hi));
    }
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

static double median_of(double *vals, uint32_t n) {
    qsort(vals, n, sizeof(double), cmp_double);
    if ((n & 1U) != 0U) return vals[n / 2U];
    return 0.5 * (vals[n / 2U - 1U] + vals[n / 2U]);
}

static size_t align16(size_t v) {
    return (v + 15U) & ~((size_t)15U);
}

static void add_sv_1d(velri_graph *g, velri_device_id dev, velri_storage_kind kind,
                      velri_dtype dt, size_t n, size_t align,
                      velri_storage_id *sid, velri_view_id *vid) {
    velri_storage_desc sd = {
        .kind = kind,
        .dtype = dt,
        .byte_size = n * velri_dtype_bytes(dt),
        .align = align,
        .device_id = dev,
    };
    CHECK_OK(velri_graph_add_storage(g, &sd, sid), "add_storage 1d");
    velri_tensor_view tv;
    size_t d[1] = {n};
    CHECK_OK(velri_tensor_view_contiguous(*sid, dt, 1U, d, 0U, &tv), "view 1d");
    CHECK_OK(velri_graph_add_view(g, &tv, vid), "add_view 1d");
}

static void add_sv_2d(velri_graph *g, velri_device_id dev, velri_storage_kind kind,
                      velri_dtype dt, size_t r, size_t c, size_t align,
                      velri_storage_id *sid, velri_view_id *vid) {
    velri_storage_desc sd = {
        .kind = kind,
        .dtype = dt,
        .byte_size = r * c * velri_dtype_bytes(dt),
        .align = align,
        .device_id = dev,
    };
    CHECK_OK(velri_graph_add_storage(g, &sd, sid), "add_storage 2d");
    velri_tensor_view tv;
    size_t d[2] = {r, c};
    CHECK_OK(velri_tensor_view_contiguous(*sid, dt, 2U, d, 0U, &tv), "view 2d");
    CHECK_OK(velri_graph_add_view(g, &tv, vid), "add_view 2d");
}

static void add_sv_3d(velri_graph *g, velri_device_id dev, velri_storage_kind kind,
                      velri_dtype dt, size_t d0, size_t d1, size_t d2, size_t align,
                      velri_storage_id *sid, velri_view_id *vid) {
    velri_storage_desc sd = {
        .kind = kind,
        .dtype = dt,
        .byte_size = d0 * d1 * d2 * velri_dtype_bytes(dt),
        .align = align,
        .device_id = dev,
    };
    CHECK_OK(velri_graph_add_storage(g, &sd, sid), "add_storage 3d");
    velri_tensor_view tv;
    size_t d[3] = {d0, d1, d2};
    CHECK_OK(velri_tensor_view_contiguous(*sid, dt, 3U, d, 0U, &tv), "view 3d");
    CHECK_OK(velri_graph_add_view(g, &tv, vid), "add_view 3d");
}

/* ---- Timing Helper ---- */

static double time_slot_sec(velri_slot *slot, uint32_t ops_per_run, uint32_t iters) {
    uint64_t warm_t0 = velri_os_monotonic_ns();
    do {
        CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "warmup run");
    } while (velri_os_monotonic_ns() - warm_t0 < 60000000ULL);

    double *samples = (double *)malloc((size_t)iters * sizeof(double));
    CHECK(samples != nullptr, "alloc samples");
    for (uint32_t s = 0U; s < iters; ++s) {
        uint64_t t0 = velri_os_monotonic_ns();
        uint64_t dt = 0ULL;
        uint32_t calls = 0U;
        do {
            CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "timed run");
            ++calls;
            dt = velri_os_monotonic_ns() - t0;
        } while (dt < 50000000ULL);
        samples[s] = ((double)dt * 1e-9) / ((double)calls * (double)ops_per_run);
    }
    double med = median_of(samples, iters);
    free(samples);
    return med;
}

/* ---- Section 1: Hardware Ceilings (STREAM, F32 GEMM, F16 CoopMat GEMM) ---- */

static double bench_linear_ceiling_sec(velri_context *vl_ctx, velri_device_id dev,
                                       velri_linear_desc d, size_t rows, size_t m, size_t k,
                                       size_t ring_len, uint32_t batch_reps, bool gpu,
                                       uint32_t iters) {
    size_t xb = velri_dtype_bytes(d.x_dtype);
    size_t wb = velri_dtype_bytes(d.w_dtype);
    size_t yb = velri_dtype_bytes(d.y_dtype);
    size_t align = gpu ? 256U : 64U;

    velri_graph *g = nullptr;
    if (velri_graph_create(&g) != VELRI_OK) return -1.0;

    velri_storage_id sx = 0U, sy = 0U;
    velri_view_id vx = 0U, vy = 0U;
    add_sv_2d(g, dev, gpu ? VELRI_STORAGE_WEIGHT : VELRI_STORAGE_INPUT, d.x_dtype, rows, k, align,
              &sx, &vx);
    add_sv_2d(g, dev, gpu ? VELRI_STORAGE_STATE : VELRI_STORAGE_OUTPUT, d.y_dtype, rows, m, align,
              &sy, &vy);

    velri_storage_id sw[16];
    velri_view_id vw[16];
    CHECK(ring_len > 0U && ring_len <= 16U, "ring_len");
    for (size_t r = 0U; r < ring_len; ++r) {
        add_sv_2d(g, dev, VELRI_STORAGE_WEIGHT, d.w_dtype, m, k, align, &sw[r], &vw[r]);
    }

    velri_op_desc op = {
        .kind = VELRI_OP_LINEAR,
        .num_inputs = 5U,
        .num_outputs = 1U,
        .inputs = {vx, VELRI_INVALID_ID, VELRI_INVALID_ID, VELRI_INVALID_ID, VELRI_INVALID_ID},
        .outputs = {vy},
        .attr.linear.desc = d,
    };
    for (uint32_t rep = 0U; rep < batch_reps; ++rep) {
        op.inputs[1] = vw[rep % ring_len];
        CHECK_OK(velri_graph_add_op(g, &op, dev, nullptr), "ceiling linear op");
    }

    velri_plan *plan = nullptr;
    if (velri_plan_prepare(vl_ctx, g, nullptr, &plan) != VELRI_OK) {
        velri_graph_destroy(g);
        return -1.0;
    }

    uint64_t seed = 0xCE111A6012345678ULL ^ (uint64_t)m ^ ((uint64_t)rows << 16U);
    void *hx = malloc(rows * k * xb);
    void *hy = gpu ? nullptr : calloc(rows * m, yb);
    CHECK(hx != nullptr && (gpu || hy != nullptr), "ceiling alloc");
    if (d.x_dtype == VELRI_DTYPE_F32) fill_f32((float *)hx, rows * k, -0.25f, 0.25f, &seed);
    else fill_f16((uint16_t *)hx, rows * k, -0.25f, 0.25f, &seed);
    if (gpu) {
        CHECK_OK(velri_plan_bind_weight_host(plan, sx, hx, rows * k * xb), "bind x gpu");
    }

    void *hw[16] = {nullptr};
    for (size_t r = 0U; r < ring_len; ++r) {
        hw[r] = malloc(m * k * wb);
        CHECK(hw[r] != nullptr, "ceiling w alloc");
        if (d.w_dtype == VELRI_DTYPE_F32) fill_f32((float *)hw[r], m * k, -0.25f, 0.25f, &seed);
        else fill_f16((uint16_t *)hw[r], m * k, -0.25f, 0.25f, &seed);
        CHECK_OK(velri_plan_bind_weight_host(plan, sw[r], hw[r], m * k * wb), "bind w");
        if (gpu) {
            free(hw[r]);
            hw[r] = nullptr;
        }
    }

    velri_slot *slot = nullptr;
    CHECK_OK(velri_slot_create(plan, &slot), "ceiling slot");
    if (!gpu) {
        CHECK_OK(velri_slot_bind_host(slot, sx, hx, rows * k * xb), "bind x cpu");
        CHECK_OK(velri_slot_bind_host(slot, sy, hy, rows * m * yb), "bind y cpu");
    }

    double sec = time_slot_sec(slot, batch_reps, iters);

    velri_slot_destroy(slot);
    velri_plan_destroy(plan);
    velri_graph_destroy(g);
    for (size_t r = 0U; r < ring_len; ++r) free(hw[r]);
    free(hy);
    free(hx);
    return sec;
}

typedef struct {
    double stream_gbps;
    double f32_gemm_tflops;
    double f16_gemm_tflops;
} hw_ceilings;

static hw_ceilings measure_ceilings(velri_context *vl_ctx, velri_device_id dev, bool gpu,
                                    uint32_t iters) {
    hw_ceilings c = {0.0, 0.0, 0.0};

    /* 1. STREAM: F32 LINEAR T=1, M=14336, K=4096 ring buffer (defeats L2/L3 cache). */
    const size_t sm = gpu ? 14336U : 4096U;
    const size_t sk = 4096U;
    const size_t sring = gpu ? 2U : 8U;
    const uint32_t sreps = gpu ? 4U : 8U;
    double s_sec = bench_linear_ceiling_sec(vl_ctx, dev, velri_desc_f32(), 1U, sm, sk, sring, sreps,
                                            gpu, iters);
    if (s_sec > 0.0) {
        double bytes = (double)((sm * sk + sk + sm) * sizeof(float));
        c.stream_gbps = bytes / s_sec / 1e9;
    }

    /* 2. F32 GEMM: 2048x2048x2048. */
    const size_t gm = 2048U, gn = 2048U, gk = 2048U;
    const uint32_t greps = gpu ? 4U : 1U;
    double f32_sec = bench_linear_ceiling_sec(vl_ctx, dev, velri_desc_f32(), gm, gn, gk, 1U, greps,
                                              gpu, iters);
    if (f32_sec > 0.0) {
        c.f32_gemm_tflops = (2.0 * (double)gm * (double)gn * (double)gk) / f32_sec / 1e12;
    }

    /* 3. F16 CoopMat GEMM: 2048x2048x2048 (with prefill-matmul-bits=16 enabled on context). */
    double f16_sec = bench_linear_ceiling_sec(vl_ctx, dev, velri_desc_f16(VELRI_DTYPE_F32), gm, gn,
                                              gk, 1U, gpu ? 8U : 1U, gpu, iters);
    if (f16_sec > 0.0) {
        c.f16_gemm_tflops = (2.0 * (double)gm * (double)gn * (double)gk) / f16_sec / 1e12;
    }
    return c;
}

/* ---- Realistic Valid VTQ Trellis Codebook Table (s8_32 + at2_16_16 + at2z_32_32 + VTQ_300 u8) ---- */

enum { BENCH_NUM_CODECS = 4U };

static void build_synth_codecs(vtq_trellis_codec_entry out[BENCH_NUM_CODECS]) {
    uint64_t seed = 0x51A7B00C12345678ULL;
    memset(out, 0, BENCH_NUM_CODECS * sizeof(*out));

    /* Codec 0: fmt=15 (s8_32, k_bits=2, GOSSET84, nl=16, h_bits=1, st_bytes=816 -> 1.59 bpw). */
    {
        vtq_trellis_codec_entry *c = &out[0];
        c->k_bits = 2U;
        c->frac_kind = VTQ_TRELLIS_FRAC_GOSSET84;
        c->nl = 16U;
        c->h_bits = 1U;
        c->cb_kind = VTQ_TRELLIS_CB_S8_32;
        c->u_layout = VTQ_TRELLIS_U_LSB_ONLY;
        c->st_bytes = 816U;
        c->hdr_offset = 768U;
        c->qmax = 127U;
        c->tab_unit = 1.0f / 64.0f;
        c->gain_unit = 1.0f / 64.0f;
        c->usb_unit = 1.0f / 128.0f;
        c->gain_u8[0] = 32U;
        c->gain_u8[1] = 64U;
        c->gain_f32[0] = 32.0f * c->gain_unit;
        c->gain_f32[1] = 64.0f * c->gain_unit;
        for (uint32_t i = 0U; i < 32U; ++i) {
            int8_t v = (int8_t)((int32_t)(rng_u32(&seed) % 199U) - 99);
            c->hw_ta[i] = (uint8_t)v;
        }
        for (uint32_t lb = 0U; lb < 16U; ++lb) {
            for (uint32_t u = 0U; u < 2U; ++u) {
                c->signed_lut[lb * 2U + u] = (int8_t)c->hw_ta[(u << 4U) | lb];
            }
        }
        CHECK(vtq_trellis_codec_valid(c), "codec 0 (s8_32) valid");
    }

    /* Codec 1: fmt=35 (at2_16_16, k_bits=4, GOSSET84, nl=16, h_bits=2, st_bytes=1872 -> 3.66 bpw). */
    {
        vtq_trellis_codec_entry *c = &out[1];
        c->k_bits = 4U;
        c->frac_kind = VTQ_TRELLIS_FRAC_GOSSET84;
        c->nl = 16U;
        c->h_bits = 2U;
        c->cb_kind = VTQ_TRELLIS_CB_AT2_16_16;
        c->u_layout = VTQ_TRELLIS_U_GENERAL_EO_LSB;
        c->st_bytes = 1872U;
        c->hdr_offset = 1792U;
        c->qmax = 127U;
        c->tab_unit = 1.0f / 64.0f;
        c->gain_unit = 1.0f / 64.0f;
        c->usb_unit = 1.0f / 128.0f;
        for (uint32_t g = 0U; g < 4U; ++g) {
            c->gain_u8[g] = (uint8_t)(24U + g * 20U);
            c->gain_f32[g] = (float)c->gain_u8[g] * c->gain_unit;
        }
        for (uint32_t i = 0U; i < 16U; ++i) {
            c->hw_ta[i] = (uint8_t)(4U + (rng_u32(&seed) % 56U));
            c->hw_tb[i] = (uint8_t)(4U + (rng_u32(&seed) % 56U));
        }
        uint8_t canon[64];
        for (uint32_t um = 0U; um < 4U; ++um) {
            for (uint32_t lb = 0U; lb < 16U; ++lb) {
                uint32_t ia = um | ((lb & 3U) << 2U);
                uint32_t ib = um | ((lb >> 2U) << 2U);
                uint32_t sum = (uint32_t)c->hw_ta[ia] + (uint32_t)c->hw_tb[ib];
                canon[(um * 16U) | lb] = (uint8_t)(sum > 127U ? 127U : sum);
            }
        }
        const uint32_t m_mag = 64U;
        for (uint32_t lb = 0U; lb < 16U; ++lb) {
            for (uint32_t u = 0U; u < 8U; ++u) {
                uint32_t neg = (u >> 2U) & 1U;
                uint32_t u_mag = u & 3U;
                uint32_t idx = ((u_mag * 16U) | lb) ^ (neg ? (m_mag - 1U) : 0U);
                int32_t mag = (int32_t)canon[idx];
                c->signed_lut[lb * 8U + u] = (int8_t)(neg ? -mag : mag);
            }
        }
        CHECK(vtq_trellis_codec_valid(c), "codec 1 (at2_16_16, 3.66 bpw) valid");
    }

    /* Codec 2: fmt=45 (at2z_32_32, k_bits=5, GOSSET84, nl=16, h_bits=2, st_bytes=2384 -> 4.66 bpw). */
    {
        vtq_trellis_codec_entry *c = &out[2];
        c->k_bits = 5U;
        c->frac_kind = VTQ_TRELLIS_FRAC_GOSSET84;
        c->nl = 16U;
        c->h_bits = 2U;
        c->cb_kind = VTQ_TRELLIS_CB_AT2Z_32_32;
        c->u_layout = VTQ_TRELLIS_U_GENERAL_EO_LSB;
        c->st_bytes = 2384U;
        c->hdr_offset = 2304U;
        c->qmax = 127U;
        c->tab_unit = 1.0f / 64.0f;
        c->gain_unit = 1.0f / 64.0f;
        c->usb_unit = 1.0f / 128.0f;
        for (uint32_t g = 0U; g < 4U; ++g) {
            c->gain_u8[g] = (uint8_t)(20U + g * 22U);
            c->gain_f32[g] = (float)c->gain_u8[g] * c->gain_unit;
        }
        for (uint32_t i = 0U; i < 32U; ++i) {
            c->hw_ta[i] = (uint8_t)(2U + (rng_u32(&seed) % 60U));
            c->hw_tb[i] = (uint8_t)(2U + (rng_u32(&seed) % 60U));
        }
        uint8_t canon[128];
        for (uint32_t um = 0U; um < 8U; ++um) {
            for (uint32_t lb = 0U; lb < 16U; ++lb) {
                uint32_t ia = um | ((lb & 3U) << 3U);
                uint32_t ib = um | ((lb >> 2U) << 3U);
                uint32_t sum = (uint32_t)c->hw_ta[ia] + (uint32_t)c->hw_tb[ib];
                canon[(um * 16U) | lb] = (uint8_t)(sum > 127U ? 127U : sum);
            }
        }
        const uint32_t m_mag = 128U;
        for (uint32_t lb = 0U; lb < 16U; ++lb) {
            for (uint32_t u = 0U; u < 16U; ++u) {
                uint32_t neg = (u >> 3U) & 1U;
                uint32_t u_mag = u & 7U;
                uint32_t idx = ((u_mag * 16U) | lb) ^ (neg ? (m_mag - 1U) : 0U);
                int32_t mag = (int32_t)canon[idx];
                c->signed_lut[lb * 16U + u] = (int8_t)(neg ? -mag : mag);
            }
        }
        CHECK(vtq_trellis_codec_valid(c), "codec 2 (at2z_32_32, 4.66 bpw) valid");
    }

    /* Codec 3: fmt=31 (VTQ_300: u8, k_bits=3, PLAIN, nl=16, h_bits=2, st_bytes=1616 -> 3.16 bpw;
     *          88.5% of live Qwen4-35B-A3B-VTQ MoE experts!). */
    {
        vtq_trellis_codec_entry *c = &out[3];
        c->k_bits = 3U;
        c->frac_kind = VTQ_TRELLIS_FRAC_PLAIN;
        c->nl = 16U;
        c->h_bits = 2U;
        c->cb_kind = VTQ_TRELLIS_CB_U8;
        c->u_layout = VTQ_TRELLIS_U_GENERAL_EO_LSB;
        c->st_bytes = 1616U;
        c->hdr_offset = 1536U;
        c->qmax = 127U;
        c->tab_unit = 1.0f / 64.0f;
        c->gain_unit = 1.0f / 64.0f;
        c->usb_unit = 1.0f / 128.0f;
        for (uint32_t g = 0U; g < 4U; ++g) {
            c->gain_u8[g] = (uint8_t)(24U + g * 20U);
            c->gain_f32[g] = (float)c->gain_u8[g] * c->gain_unit;
        }
        for (uint32_t i = 0U; i < 32U; ++i) {
            c->hw_ta[i] = (uint8_t)(4U + (rng_u32(&seed) % 116U));
        }
        for (uint32_t lb = 0U; lb < 16U; ++lb) {
            for (uint32_t u = 0U; u < 4U; ++u) {
                uint32_t neg = (u >> 1U) & 1U;
                uint32_t u_mag = u & 1U;
                uint32_t idx = ((u_mag * 16U) | lb) ^ (neg ? 31U : 0U);
                int32_t mag = (int32_t)c->hw_ta[idx];
                c->signed_lut[lb * 4U + u] = (int8_t)(neg ? -mag : mag);
            }
        }
        CHECK(vtq_trellis_codec_valid(c), "codec 3 (VTQ_300 u8, 3.16 bpw) valid");
    }
}

static float check_parity_f32(const float *got, const float *ref, size_t n, float tol,
                              const char *label) {
    float max_diff = 0.0f;
    for (size_t i = 0U; i < n; ++i) {
        if (!isfinite(got[i])) {
            fprintf(stderr, "bench_vtq FAIL: non-finite output in %s at index %zu\n", label, i);
            exit(1);
        }
        if (ref) {
            if (!isfinite(ref[i])) {
                fprintf(stderr, "bench_vtq FAIL: non-finite CPU reference in %s at index %zu\n",
                        label, i);
                exit(1);
            }
            float d = fabsf(got[i] - ref[i]);
            if (d > max_diff) max_diff = d;
        }
    }
    if (ref && max_diff > tol) {
        fprintf(stderr, "bench_vtq FAIL: parity mismatch in %s: max_diff=%.4e > tol=%.4e\n",
                label, (double)max_diff, (double)tol);
        exit(1);
    }
    return max_diff;
}

/* Build 3 mixed slices (3/16 s8_32 + 8/16 fmt=35 + 5/16 at2z_32_32 => 3.58 bpw) for any M >= 48. */
static size_t build_3slice_layout(uint32_t m, uint32_t k,
                                  const vtq_trellis_codec_entry codecs[BENCH_NUM_CODECS],
                                  int32_t out_slices[3][5]) {
    CHECK((m % 16U) == 0U && (k % VTQ_TRELLIS_TILE_COLS) == 0U, "tile-aligned M,K");
    const uint32_t nbg_tot = m / VTQ_TRELLIS_SUPER_ROWS;
    CHECK(nbg_tot >= 3U, "M must be >= 48 for 3-slice layout");
    const uint32_t nsb = k / VTQ_TRELLIS_TILE_COLS;
    uint32_t nbg0 = (nbg_tot * 3U) / 16U;
    uint32_t nbg1 = (nbg_tot * 8U) / 16U;
    if (nbg0 == 0U) nbg0 = 1U;
    if (nbg1 == 0U) nbg1 = 1U;
    uint32_t nbg2 = nbg_tot - nbg0 - nbg1;

    uint32_t r0 = 0U;
    uint32_t r1 = nbg0 * VTQ_TRELLIS_SUPER_ROWS;
    uint32_t r2 = (nbg0 + nbg1) * VTQ_TRELLIS_SUPER_ROWS;
    uint32_t r3 = m;

    size_t b0 = (size_t)nbg0 * (size_t)nsb * (size_t)codecs[0].st_bytes;
    size_t b1 = (size_t)nbg1 * (size_t)nsb * (size_t)codecs[1].st_bytes;
    size_t b2 = (size_t)nbg2 * (size_t)nsb * (size_t)codecs[2].st_bytes;

    int32_t s0[5] = {(int32_t)r0, (int32_t)r1, 0, 0, 0};
    int32_t s1[5] = {(int32_t)r1, (int32_t)r2, 1, (int32_t)b0, 0};
    int32_t s2[5] = {(int32_t)r2, (int32_t)r3, 2, (int32_t)(b0 + b1), 0};
    memcpy(out_slices[0], s0, sizeof(s0));
    memcpy(out_slices[1], s1, sizeof(s1));
    memcpy(out_slices[2], s2, sizeof(s2));
    size_t total = b0 + b1 + b2;
    CHECK(vtq_trellis_slices_valid(&out_slices[0][0], 3U, 5U, m, m, k, total, codecs,
                                   BENCH_NUM_CODECS, nullptr),
          "3-slice layout valid");
    return total;
}

/* ---- Section 2: Standalone Dense `vtq.trellis_16x256` ---- */

static void run_dense_vtq_single_eval(velri_context *vl_ctx, velri_device_id dev,
                                      velri_ext_op_id trellis_id,
                                      const vtq_trellis_codec_entry codecs[BENCH_NUM_CODECS],
                                      const int32_t slices[3][5], const uint16_t *hdr,
                                      const uint8_t *hw, size_t w_bytes, uint32_t rows,
                                      uint32_t m, uint32_t k, const float *hx, float *out_y) {
    const size_t align = 64U;
    velri_graph *g = nullptr;
    CHECK_OK(velri_graph_create(&g), "dense verify graph");

    velri_storage_id sx, sw, sdr, ssl, scb, sy;
    velri_view_id vx, vw, vdr, vsl, vcb, vy;
    add_sv_2d(g, dev, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, rows, k, align, &sx, &vx);
    add_sv_1d(g, dev, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_U8, w_bytes, align, &sw, &vw);
    add_sv_1d(g, dev, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F16, m, align, &sdr, &vdr);
    add_sv_2d(g, dev, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_I32, 3U, 5U, align, &ssl, &vsl);
    add_sv_1d(g, dev, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_U8,
              (size_t)BENCH_NUM_CODECS * sizeof(vtq_trellis_codec_entry), align, &scb, &vcb);
    add_sv_2d(g, dev, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, rows, m, align, &sy, &vy);

    velri_op_desc op;
    memset(&op, 0, sizeof(op));
    op.kind = VELRI_OP_CUSTOM;
    op.dynamic_seq = true;
    op.num_inputs = 6U;
    op.num_outputs = 1U;
    for (uint32_t j = 0U; j < VELRI_OP_MAX_INPUTS; ++j) op.inputs[j] = VELRI_INVALID_ID;
    op.inputs[0] = vx;
    op.inputs[1] = vw;
    op.inputs[2] = VELRI_INVALID_ID;
    op.inputs[3] = vdr;
    op.inputs[4] = vsl;
    op.inputs[5] = vcb;
    op.outputs[0] = vy;
    vtq_trellis_op_params tp = {.padded_m = m, .padded_k = k};
    op.attr.custom.ext_op_id = trellis_id;
    op.attr.custom.params_size = (uint32_t)sizeof(tp);
    memcpy(op.attr.custom.params, &tp, sizeof(tp));
    CHECK_OK(velri_graph_add_op(g, &op, dev, nullptr), "add dense verify op");

    velri_plan *plan = nullptr;
    CHECK_OK(velri_plan_prepare(vl_ctx, g, nullptr, &plan), "prepare dense verify plan");
    CHECK_OK(velri_plan_bind_weight_host(plan, scb, codecs,
                                         (size_t)BENCH_NUM_CODECS * sizeof(vtq_trellis_codec_entry)),
             "bind dense verify codecs");
    CHECK_OK(velri_plan_bind_weight_host(plan, ssl, &slices[0][0], 3U * 5U * sizeof(int32_t)),
             "bind dense verify slices");
    CHECK_OK(velri_plan_bind_weight_host(plan, sdr, hdr, (size_t)m * sizeof(uint16_t)),
             "bind dense verify d_row");
    CHECK_OK(velri_plan_bind_weight_host(plan, sw, hw, w_bytes), "bind dense verify w");

    velri_slot *slot = nullptr;
    CHECK_OK(velri_slot_create(plan, &slot), "dense verify slot");
    CHECK_OK(velri_slot_bind_host(slot, sx, (void *)hx, (size_t)rows * (size_t)k * sizeof(float)),
             "bind dense verify x");
    CHECK_OK(velri_slot_bind_host(slot, sy, out_y, (size_t)rows * (size_t)m * sizeof(float)),
             "bind dense verify y");
    CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "run dense verify");

    velri_slot_destroy(slot);
    velri_plan_destroy(plan);
    velri_graph_destroy(g);
}

static void bench_dense_vtq_case(velri_context *vl_ctx, velri_device_id dev,
                                 velri_ext_op_id trellis_id, velri_context *cpu_ctx,
                                 velri_device_id cpu_dev, velri_ext_op_id cpu_trellis_id,
                                 const vtq_trellis_codec_entry codecs[BENCH_NUM_CODECS],
                                 const char *label, uint32_t rows, uint32_t m, uint32_t k,
                                 bool gpu, uint32_t iters, const hw_ceilings *ceil) {
    int32_t slices[3][5];
    const size_t w_bytes = build_3slice_layout(m, k, codecs, slices);
    const size_t align = gpu ? 256U : 64U;

    /* For T=1 decode, allocate a multi-weight ring >= 128 MiB to defeat GPU L2 / CPU L3 cache. */
    size_t ring_len = 1U;
    uint32_t batch_reps = 1U;
    if (rows == 1U) {
        const size_t target_bytes = gpu ? (128U * 1024U * 1024U) : (96U * 1024U * 1024U);
        ring_len = (w_bytes >= target_bytes) ? 1U : ((target_bytes + w_bytes - 1U) / w_bytes);
        if (ring_len > 64U) ring_len = 64U;
        batch_reps = (uint32_t)ring_len;
        if (batch_reps < 4U) batch_reps = 4U;
    } else {
        batch_reps = gpu ? 4U : 1U;
    }

    velri_graph *g = nullptr;
    CHECK_OK(velri_graph_create(&g), "dense vtq graph");

    velri_storage_id sx, sy, sdr, ssl, scb;
    velri_view_id vx, vy, vdr, vsl, vcb;
    add_sv_2d(g, dev, gpu ? VELRI_STORAGE_WEIGHT : VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, rows, k,
              align, &sx, &vx);
    add_sv_2d(g, dev, gpu ? VELRI_STORAGE_STATE : VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, rows, m,
              align, &sy, &vy);
    add_sv_1d(g, dev, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F16, m, align, &sdr, &vdr);
    add_sv_2d(g, dev, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_I32, 3U, 5U, align, &ssl, &vsl);
    add_sv_1d(g, dev, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_U8,
              (size_t)BENCH_NUM_CODECS * sizeof(vtq_trellis_codec_entry), align, &scb, &vcb);

    velri_storage_id sw[64];
    velri_view_id vw[64];
    for (size_t r = 0U; r < ring_len; ++r) {
        add_sv_1d(g, dev, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_U8, w_bytes, align, &sw[r], &vw[r]);
    }

    velri_op_desc op;
    memset(&op, 0, sizeof(op));
    op.kind = VELRI_OP_CUSTOM;
    op.dynamic_seq = true;
    op.num_inputs = 6U;
    op.num_outputs = 1U;
    for (uint32_t j = 0U; j < VELRI_OP_MAX_INPUTS; ++j) op.inputs[j] = VELRI_INVALID_ID;
    op.inputs[0] = vx;
    op.inputs[2] = VELRI_INVALID_ID;
    op.inputs[3] = vdr;
    op.inputs[4] = vsl;
    op.inputs[5] = vcb;
    op.outputs[0] = vy;
    vtq_trellis_op_params tp = {.padded_m = m, .padded_k = k};
    op.attr.custom.ext_op_id = trellis_id;
    op.attr.custom.params_size = (uint32_t)sizeof(tp);
    memcpy(op.attr.custom.params, &tp, sizeof(tp));

    for (uint32_t rep = 0U; rep < batch_reps; ++rep) {
        op.inputs[1] = vw[rep % ring_len];
        CHECK_OK(velri_graph_add_op(g, &op, dev, nullptr), "add dense vtq op");
    }

    velri_plan *plan = nullptr;
    CHECK_OK(velri_plan_prepare(vl_ctx, g, nullptr, &plan), "prepare dense vtq plan");

    uint64_t seed = 0xDE45E001ULL ^ ((uint64_t)m << 12U) ^ (uint64_t)k ^ (uint64_t)rows;
    float *hx = (float *)malloc((size_t)rows * (size_t)k * sizeof(float));
    float *hy = gpu ? nullptr : (float *)calloc((size_t)rows * (size_t)m, sizeof(float));
    uint16_t *hdr = (uint16_t *)malloc((size_t)m * sizeof(uint16_t));
    CHECK(hx && (gpu || hy) && hdr, "dense host alloc");
    fill_f32(hx, (size_t)rows * (size_t)k, -0.25f, 0.25f, &seed);
    fill_f16(hdr, (size_t)m, 0.01f, 0.05f, &seed);

    CHECK_OK(velri_plan_bind_weight_host(plan, scb, codecs,
                                         (size_t)BENCH_NUM_CODECS * sizeof(vtq_trellis_codec_entry)),
             "bind codecs");
    CHECK_OK(velri_plan_bind_weight_host(plan, ssl, &slices[0][0], sizeof(slices)), "bind slices");
    CHECK_OK(velri_plan_bind_weight_host(plan, sdr, hdr, (size_t)m * sizeof(uint16_t)), "bind d_row");
    if (gpu) {
        CHECK_OK(velri_plan_bind_weight_host(plan, sx, hx, (size_t)rows * (size_t)k * sizeof(float)),
                 "bind x gpu");
    }

    float max_diff = 0.0f;
    bool has_diff = false;
    uint8_t *hw[64] = {nullptr};
    for (size_t r = 0U; r < ring_len; ++r) {
        hw[r] = (uint8_t *)malloc(w_bytes);
        CHECK(hw[r] != nullptr, "dense weight alloc");
        fill_random_bytes(hw[r], w_bytes, &seed);
        if (r == 0U && gpu) {
            const size_t y_elems = (size_t)rows * (size_t)m;
            float *y_gpu = (float *)calloc(y_elems, sizeof(float));
            float *y_cpu = cpu_ctx ? (float *)calloc(y_elems, sizeof(float)) : nullptr;
            CHECK(y_gpu && (!cpu_ctx || y_cpu), "dense verify y alloc");
            run_dense_vtq_single_eval(vl_ctx, dev, trellis_id, codecs, slices, hdr, hw[0], w_bytes,
                                      rows, m, k, hx, y_gpu);
            if (cpu_ctx) {
                run_dense_vtq_single_eval(cpu_ctx, cpu_dev, cpu_trellis_id, codecs, slices, hdr,
                                          hw[0], w_bytes, rows, m, k, hx, y_cpu);
                has_diff = true;
            }
            const float tol = (rows >= 16U) ? 5e-2f : 1e-3f;
            max_diff = check_parity_f32(y_gpu, y_cpu, y_elems, tol, label);
            free(y_cpu);
            free(y_gpu);
        }
        CHECK_OK(velri_plan_bind_weight_host(plan, sw[r], hw[r], w_bytes), "bind w");
        if (gpu) {
            free(hw[r]);
            hw[r] = nullptr;
        }
    }

    velri_slot *slot = nullptr;
    CHECK_OK(velri_slot_create(plan, &slot), "dense slot");
    if (!gpu) {
        CHECK_OK(velri_slot_bind_host(slot, sx, hx, (size_t)rows * (size_t)k * sizeof(float)),
                 "bind x cpu");
        CHECK_OK(velri_slot_bind_host(slot, sy, hy, (size_t)rows * (size_t)m * sizeof(float)),
                 "bind y cpu");
    }

    double sec = time_slot_sec(slot, batch_reps, iters);
    if (!gpu) {
        (void)check_parity_f32(hy, nullptr, (size_t)rows * (size_t)m, 0.0f, label);
    }
    double ms = sec * 1e3;
    double bpw = (double)w_bytes * 8.0 / ((double)m * (double)k);
    char diff_str[32];
    if (has_diff) snprintf(diff_str, sizeof(diff_str), "%.2e", (double)max_diff);
    else snprintf(diff_str, sizeof(diff_str), "%s", gpu ? "N/A" : "0.00e+00");

    if (rows == 1U) {
        double active_bytes =
            (double)w_bytes + (double)m * 2.0 + (double)sizeof(slices) +
            (double)(k + m) * sizeof(float);
        double gbps = active_bytes / sec / 1e9;
        double pct = (ceil->stream_gbps > 0.0) ? (100.0 * gbps / ceil->stream_gbps) : 0.0;
        printf("  %-26s T=%-3u %6ux%-5u ring=%2zu (%5.1f MiB) bpw=%.2f | %8.4f ms | %7.2f GB/s | %5.1f%% STREAM | diff=%s\n",
               label, rows, m, k, ring_len, (double)(ring_len * w_bytes) / (1024.0 * 1024.0),
               bpw, ms, gbps, pct, diff_str);
    } else {
        double flops = 2.0 * (double)rows * (double)m * (double)k;
        double tflops = flops / sec / 1e12;
        double pct_f32 = (ceil->f32_gemm_tflops > 0.0) ? (100.0 * tflops / ceil->f32_gemm_tflops) : 0.0;
        double pct_f16 = (ceil->f16_gemm_tflops > 0.0) ? (100.0 * tflops / ceil->f16_gemm_tflops) : 0.0;
        printf("  %-26s T=%-3u %6ux%-5u bpw=%.2f                    | %8.4f ms | %7.2f TFLOPS | %5.1f%% F32 | %5.1f%% F16 | diff=%s\n",
               label, rows, m, k, bpw, ms, tflops, pct_f32, pct_f16, diff_str);
    }

    velri_slot_destroy(slot);
    velri_plan_destroy(plan);
    velri_graph_destroy(g);
    for (size_t r = 0U; r < ring_len; ++r) free(hw[r]);
    free(hdr);
    free(hy);
    free(hx);
}

/* ---- Section 3: Standalone Routed MoE `vtq.moe_trellis_16x256` ---- */

typedef struct {
    uint32_t num_experts;
    uint32_t m;
    uint32_t k;
    size_t exp_data_bytes;
    size_t total_data_bytes;
    size_t total_meta_bytes;
    uint8_t *packed_data;
    uint8_t *packed_meta;
} synth_moe_weights;

static void build_synth_moe_weights(uint32_t num_experts, uint32_t m, uint32_t k,
                                    const vtq_trellis_codec_entry codecs[BENCH_NUM_CODECS],
                                    bool single_vtq300, uint64_t *seed, synth_moe_weights *out) {
    memset(out, 0, sizeof(*out));
    out->num_experts = num_experts;
    out->m = m;
    out->k = k;

    int32_t base_slices[3][5];
    uint32_t n_exp_slices = 3U;
    size_t raw_exp_bytes = 0U;
    if (single_vtq300) {
        n_exp_slices = 1U;
        const uint32_t nbg = m / VTQ_TRELLIS_SUPER_ROWS;
        const uint32_t nsb = k / VTQ_TRELLIS_TILE_COLS;
        raw_exp_bytes = (size_t)nbg * (size_t)nsb * (size_t)codecs[3].st_bytes;
        int32_t s0[5] = {0, (int32_t)m, 3, 0, 256};
        memcpy(base_slices[0], s0, sizeof(s0));
        CHECK(vtq_trellis_slices_valid(&base_slices[0][0], 1U, 5U, m, m, k, raw_exp_bytes, codecs,
                                       BENCH_NUM_CODECS, nullptr),
              "vtq300 slice valid");
    } else {
        raw_exp_bytes = build_3slice_layout(m, k, codecs, base_slices);
    }
    size_t exp_stride = align16(raw_exp_bytes);
    size_t total_data = (size_t)num_experts * exp_stride;

    const uint32_t total_slices = num_experts * n_exp_slices;
    const uint32_t descs_off = (uint32_t)align16(sizeof(vtq_moe_meta_header));
    const uint32_t slices_off =
        (uint32_t)align16((size_t)descs_off + (size_t)num_experts * sizeof(vtq_moe_expert_desc));
    const uint32_t d_row_off =
        (uint32_t)align16((size_t)slices_off + (size_t)total_slices * 5U * sizeof(int32_t));
    const uint32_t suh_off =
        (uint32_t)align16((size_t)d_row_off + (size_t)num_experts * (size_t)m * sizeof(uint16_t));
    const uint32_t meta_bytes =
        (uint32_t)align16((size_t)suh_off + (size_t)num_experts * (size_t)k * sizeof(uint16_t));

    uint8_t *data = (uint8_t *)velri_os_aligned_alloc(64U, total_data);
    uint8_t *meta = (uint8_t *)velri_os_aligned_alloc(64U, meta_bytes);
    CHECK(data != nullptr && meta != nullptr, "alloc synth moe weights");
    memset(meta, 0, meta_bytes);

    fill_random_bytes(data, total_data, seed);

    vtq_moe_meta_header hdr = {
        .magic = VTQ_MOE_META_MAGIC_VAL,
        .num_experts = num_experts,
        .padded_m = m,
        .padded_k = k,
        .total_slices = total_slices,
        .slice_cols = 5U,
        .rot_kind = (uint32_t)VTQ_ROT_BLOCK_FWHT,
        .rot_block_size = 256U,
        .flags = VTQ_MOE_FLAG_D_ROW_F16 | VTQ_MOE_FLAG_HAS_SUH | VTQ_MOE_FLAG_SUH_F16,
        .descs_byte_off = descs_off,
        .slices_byte_off = slices_off,
        .d_row_byte_off = d_row_off,
        .suh_byte_off = suh_off,
        .total_meta_bytes = meta_bytes,
        .total_data_bytes = (uint64_t)total_data,
    };
    memcpy(meta, &hdr, sizeof(hdr));

    uint16_t *d_row_ptr = (uint16_t *)(meta + d_row_off);
    uint16_t *suh_ptr = (uint16_t *)(meta + suh_off);
    const uint16_t f16_pos1 = f32_to_f16(1.0f);
    const uint16_t f16_neg1 = f32_to_f16(-1.0f);

    for (uint32_t e = 0U; e < num_experts; ++e) {
        vtq_moe_expert_desc ed = {
            .data_byte_off = (uint64_t)e * (uint64_t)exp_stride,
            .data_bytes = (uint32_t)raw_exp_bytes,
            .slice_off = e * n_exp_slices,
            .num_slices = n_exp_slices,
            .d_row_off = e * m,
            .suh_off = e * k,
            .pad = 0U,
        };
        memcpy(meta + descs_off + (size_t)e * sizeof(ed), &ed, sizeof(ed));
        memcpy(meta + slices_off + (size_t)e * (size_t)n_exp_slices * 5U * sizeof(int32_t),
               base_slices, (size_t)n_exp_slices * 5U * sizeof(int32_t));
        fill_f16(d_row_ptr + (size_t)e * (size_t)m, m, 0.01f, 0.05f, seed);
        for (uint32_t j = 0U; j < k; ++j) {
            suh_ptr[(size_t)e * (size_t)k + j] = (rng_u32(seed) & 1U) ? f16_pos1 : f16_neg1;
        }
    }

    out->exp_data_bytes = raw_exp_bytes;
    out->total_data_bytes = total_data;
    out->total_meta_bytes = meta_bytes;
    out->packed_data = data;
    out->packed_meta = meta;
}

static void free_synth_moe_weights(synth_moe_weights *w) {
    velri_os_aligned_free(w->packed_data);
    velri_os_aligned_free(w->packed_meta);
    memset(w, 0, sizeof(*w));
}

static void fill_moe_routing(int32_t *ids, float *wt, uint32_t rows, uint32_t r_count,
                             uint32_t num_experts, bool zipf_skew, uint64_t *seed) {
    double cdf[256];
    CHECK(num_experts <= 256U && r_count <= num_experts, "routing bounds");
    if (zipf_skew) {
        double sum = 0.0;
        for (uint32_t e = 0U; e < num_experts; ++e) {
            sum += 1.0 / pow((double)(e + 1U), 1.15);
            cdf[e] = sum;
        }
        for (uint32_t e = 0U; e < num_experts; ++e) cdf[e] /= sum;
    }
    for (uint32_t t = 0U; t < rows; ++t) {
        int32_t *row_ids = ids + (size_t)t * (size_t)r_count;
        float wsum = 0.0f;
        for (uint32_t r = 0U; r < r_count; ++r) {
            int32_t chosen = 0;
            for (;;) {
                if (zipf_skew) {
                    double u = (double)(rng_u32(seed) & 0xFFFFFFU) / (double)0x1000000U;
                    uint32_t lo = 0U, hi = num_experts - 1U;
                    while (lo < hi) {
                        uint32_t mid = lo + (hi - lo) / 2U;
                        if (cdf[mid] < u) lo = mid + 1U;
                        else hi = mid;
                    }
                    chosen = (int32_t)lo;
                } else {
                    chosen = (int32_t)(rng_u32(seed) % num_experts);
                }
                bool dup = false;
                for (uint32_t p = 0U; p < r; ++p) {
                    if (row_ids[p] == chosen) { dup = true; break; }
                }
                if (!dup) break;
            }
            row_ids[r] = chosen;
            if (wt) {
                float w = rng_f32(seed, 0.05f, 0.35f);
                wt[(size_t)t * (size_t)r_count + r] = w;
                wsum += w;
            }
        }
        if (wt && wsum > 0.0f) {
            for (uint32_t r = 0U; r < r_count; ++r) {
                wt[(size_t)t * (size_t)r_count + r] /= wsum;
            }
        }
    }
}

static void run_moe_single_eval(velri_context *vl_ctx, velri_device_id dev,
                                velri_ext_op_id moe_id,
                                const vtq_trellis_codec_entry codecs[BENCH_NUM_CODECS],
                                const synth_moe_weights *w, uint32_t rows, uint32_t r_count,
                                bool reduce_sum, const float *hx, const int32_t *hids,
                                const float *hwt, float *out_y) {
    const size_t align = 64U;
    velri_graph *g = nullptr;
    CHECK_OK(velri_graph_create(&g), "moe verify graph");

    velri_storage_id sx, sids, swt = VELRI_INVALID_ID, sdata, smeta, scb, sy;
    velri_view_id vx, vids, vwt = VELRI_INVALID_ID, vdata, vmeta, vcb, vy;
    if (reduce_sum) {
        add_sv_3d(g, dev, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, rows, r_count, w->k, align,
                  &sx, &vx);
        add_sv_2d(g, dev, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, rows, r_count, align, &swt, &vwt);
        add_sv_2d(g, dev, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, rows, w->m, align, &sy, &vy);
    } else {
        add_sv_2d(g, dev, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, rows, w->k, align, &sx, &vx);
        add_sv_3d(g, dev, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, rows, r_count, w->m, align,
                  &sy, &vy);
    }
    add_sv_2d(g, dev, VELRI_STORAGE_INPUT, VELRI_DTYPE_I32, rows, r_count, align, &sids, &vids);
    add_sv_1d(g, dev, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_U8, w->total_data_bytes, align, &sdata,
              &vdata);
    add_sv_1d(g, dev, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_U8, w->total_meta_bytes, align, &smeta,
              &vmeta);
    add_sv_1d(g, dev, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_U8,
              (size_t)BENCH_NUM_CODECS * sizeof(vtq_trellis_codec_entry), align, &scb, &vcb);

    velri_op_desc op;
    memset(&op, 0, sizeof(op));
    op.kind = VELRI_OP_CUSTOM;
    op.dynamic_seq = true;
    op.num_inputs = 6U;
    op.num_outputs = 1U;
    for (uint32_t j = 0U; j < VELRI_OP_MAX_INPUTS; ++j) op.inputs[j] = VELRI_INVALID_ID;
    op.inputs[0] = vx;
    op.inputs[1] = vids;
    op.inputs[2] = reduce_sum ? vwt : VELRI_INVALID_ID;
    op.inputs[3] = vdata;
    op.inputs[4] = vmeta;
    op.inputs[5] = vcb;
    op.outputs[0] = vy;
    vtq_trellis_moe_params mp = {
        .num_experts = w->num_experts,
        .orig_m = w->m,
        .padded_m = w->m,
        .padded_k = w->k,
        .rot_kind = (uint32_t)VTQ_ROT_BLOCK_FWHT,
        .rot_block_size = 256U,
        .flags = VTQ_MOE_FLAG_D_ROW_F16 | VTQ_MOE_FLAG_HAS_SUH | VTQ_MOE_FLAG_SUH_F16 |
                 (reduce_sum ? VTQ_MOE_FLAG_REDUCE_SUM : 0U),
        .pad = 0U,
    };
    op.attr.custom.ext_op_id = moe_id;
    op.attr.custom.params_size = (uint32_t)sizeof(mp);
    memcpy(op.attr.custom.params, &mp, sizeof(mp));
    CHECK_OK(velri_graph_add_op(g, &op, dev, nullptr), "add moe verify op");

    velri_plan *plan = nullptr;
    CHECK_OK(velri_plan_prepare(vl_ctx, g, nullptr, &plan), "prepare moe verify plan");
    CHECK_OK(velri_plan_bind_weight_host(plan, scb, codecs,
                                         (size_t)BENCH_NUM_CODECS * sizeof(vtq_trellis_codec_entry)),
             "bind moe verify codecs");
    CHECK_OK(velri_plan_bind_weight_host(plan, smeta, w->packed_meta, w->total_meta_bytes),
             "bind moe verify meta");
    CHECK_OK(velri_plan_bind_weight_host(plan, sdata, w->packed_data, w->total_data_bytes),
             "bind moe verify data");

    velri_slot *slot = nullptr;
    CHECK_OK(velri_slot_create(plan, &slot), "moe verify slot");
    const size_t x_elems = (size_t)rows * (reduce_sum ? (size_t)r_count : 1U) * (size_t)w->k;
    const size_t y_elems = (size_t)rows * (reduce_sum ? 1U : (size_t)r_count) * (size_t)w->m;
    CHECK_OK(velri_slot_bind_host(slot, sx, (void *)hx, x_elems * sizeof(float)), "bind x");
    CHECK_OK(velri_slot_bind_host(slot, sids, (void *)hids,
                                  (size_t)rows * (size_t)r_count * sizeof(int32_t)),
             "bind ids");
    if (reduce_sum) {
        CHECK_OK(velri_slot_bind_host(slot, swt, (void *)hwt,
                                      (size_t)rows * (size_t)r_count * sizeof(float)),
                 "bind wt");
    }
    CHECK_OK(velri_slot_bind_host(slot, sy, out_y, y_elems * sizeof(float)), "bind y");
    CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "run moe verify");

    velri_slot_destroy(slot);
    velri_plan_destroy(plan);
    velri_graph_destroy(g);
}

static void bench_moe_vtq_case(velri_context *vl_ctx, velri_device_id dev, velri_ext_op_id moe_id,
                               velri_context *cpu_ctx, velri_device_id cpu_dev,
                               velri_ext_op_id cpu_moe_id,
                               const vtq_trellis_codec_entry codecs[BENCH_NUM_CODECS],
                               const synth_moe_weights *w, const char *label, uint32_t rows,
                               uint32_t r_count, bool reduce_sum, bool zipf_skew, bool gpu,
                               uint32_t iters, const hw_ceilings *ceil) {
    const size_t align = gpu ? 256U : 64U;
    uint64_t seed = 0xA0E50001ULL ^ ((uint64_t)rows << 16U) ^ (reduce_sum ? 1ULL : 0ULL) ^
                    (zipf_skew ? 2ULL : 0ULL);

    const size_t x_elems = (size_t)rows * (reduce_sum ? (size_t)r_count : 1U) * (size_t)w->k;
    const size_t y_elems = (size_t)rows * (reduce_sum ? 1U : (size_t)r_count) * (size_t)w->m;
    float *hx = (float *)malloc(x_elems * sizeof(float));
    int32_t *hids_ref = (int32_t *)malloc((size_t)rows * (size_t)r_count * sizeof(int32_t));
    float *hwt = reduce_sum ? (float *)malloc((size_t)rows * (size_t)r_count * sizeof(float)) : nullptr;
    CHECK(hx && hids_ref && (!reduce_sum || hwt), "moe host alloc");
    fill_f32(hx, x_elems, -0.25f, 0.25f, &seed);
    fill_moe_routing(hids_ref, hwt, rows, r_count, w->num_experts, zipf_skew, &seed);

    /* Accuracy check vs CPU reference on the exact same synthetic MoE weights & inputs. */
    float max_diff = 0.0f;
    bool has_diff = false;
    if (gpu) {
        float *y_gpu = (float *)calloc(y_elems, sizeof(float));
        float *y_cpu = cpu_ctx ? (float *)calloc(y_elems, sizeof(float)) : nullptr;
        CHECK(y_gpu && (!cpu_ctx || y_cpu), "moe verify y alloc");
        run_moe_single_eval(vl_ctx, dev, moe_id, codecs, w, rows, r_count, reduce_sum, hx, hids_ref,
                            hwt, y_gpu);
        if (cpu_ctx) {
            run_moe_single_eval(cpu_ctx, cpu_dev, cpu_moe_id, codecs, w, rows, r_count, reduce_sum,
                                hx, hids_ref, hwt, y_cpu);
            has_diff = true;
        }
        const float tol = (rows >= 16U) ? 5e-2f : 1e-3f;
        max_diff = check_parity_f32(y_gpu, y_cpu, y_elems, tol, label);
        free(y_cpu);
        free(y_gpu);
    }

    /* Timed benchmark:
     * For T=1 decode, sweep across all 32 disjoint sets of 8 experts (256 distinct experts =
     * 229 MiB gate_up / 115 MiB down) so active expert weights miss L2 cache completely! */
    const uint32_t num_sets = (rows == 1U) ? (w->num_experts / r_count) : 1U;
    const uint32_t batch_reps = (rows == 1U) ? num_sets : 1U;

    velri_graph *g = nullptr;
    CHECK_OK(velri_graph_create(&g), "moe bench graph");

    velri_storage_id sx, swt = VELRI_INVALID_ID, sdata, smeta, scb, sy;
    velri_view_id vx, vwt = VELRI_INVALID_ID, vdata, vmeta, vcb, vy;
    if (reduce_sum) {
        add_sv_3d(g, dev, gpu ? VELRI_STORAGE_WEIGHT : VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, rows,
                  r_count, w->k, align, &sx, &vx);
        add_sv_2d(g, dev, gpu ? VELRI_STORAGE_WEIGHT : VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, rows,
                  r_count, align, &swt, &vwt);
        add_sv_2d(g, dev, gpu ? VELRI_STORAGE_STATE : VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, rows,
                  w->m, align, &sy, &vy);
    } else {
        add_sv_2d(g, dev, gpu ? VELRI_STORAGE_WEIGHT : VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, rows,
                  w->k, align, &sx, &vx);
        add_sv_3d(g, dev, gpu ? VELRI_STORAGE_STATE : VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, rows,
                  r_count, w->m, align, &sy, &vy);
    }
    add_sv_1d(g, dev, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_U8, w->total_data_bytes, align, &sdata,
              &vdata);
    add_sv_1d(g, dev, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_U8, w->total_meta_bytes, align, &smeta,
              &vmeta);
    add_sv_1d(g, dev, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_U8,
              (size_t)BENCH_NUM_CODECS * sizeof(vtq_trellis_codec_entry), align, &scb, &vcb);

    velri_storage_id sids[64];
    velri_view_id vids[64];
    CHECK(num_sets <= 64U, "num_sets");
    for (uint32_t s = 0U; s < num_sets; ++s) {
        add_sv_2d(g, dev, gpu ? VELRI_STORAGE_WEIGHT : VELRI_STORAGE_INPUT, VELRI_DTYPE_I32, rows,
                  r_count, align, &sids[s], &vids[s]);
    }

    velri_op_desc op;
    memset(&op, 0, sizeof(op));
    op.kind = VELRI_OP_CUSTOM;
    op.dynamic_seq = true;
    op.num_inputs = 6U;
    op.num_outputs = 1U;
    for (uint32_t j = 0U; j < VELRI_OP_MAX_INPUTS; ++j) op.inputs[j] = VELRI_INVALID_ID;
    op.inputs[0] = vx;
    op.inputs[2] = reduce_sum ? vwt : VELRI_INVALID_ID;
    op.inputs[3] = vdata;
    op.inputs[4] = vmeta;
    op.inputs[5] = vcb;
    op.outputs[0] = vy;
    vtq_trellis_moe_params mp = {
        .num_experts = w->num_experts,
        .orig_m = w->m,
        .padded_m = w->m,
        .padded_k = w->k,
        .rot_kind = (uint32_t)VTQ_ROT_BLOCK_FWHT,
        .rot_block_size = 256U,
        .flags = VTQ_MOE_FLAG_D_ROW_F16 | VTQ_MOE_FLAG_HAS_SUH | VTQ_MOE_FLAG_SUH_F16 |
                 (reduce_sum ? VTQ_MOE_FLAG_REDUCE_SUM : 0U),
        .pad = 0U,
    };
    op.attr.custom.ext_op_id = moe_id;
    op.attr.custom.params_size = (uint32_t)sizeof(mp);
    memcpy(op.attr.custom.params, &mp, sizeof(mp));
    for (uint32_t rep = 0U; rep < batch_reps; ++rep) {
        op.inputs[1] = vids[rep % num_sets];
        CHECK_OK(velri_graph_add_op(g, &op, dev, nullptr), "add moe bench op");
    }

    velri_plan *plan = nullptr;
    CHECK_OK(velri_plan_prepare(vl_ctx, g, nullptr, &plan), "prepare moe bench plan");
    CHECK_OK(velri_plan_bind_weight_host(plan, scb, codecs,
                                         (size_t)BENCH_NUM_CODECS * sizeof(vtq_trellis_codec_entry)),
             "bind moe codecs");
    CHECK_OK(velri_plan_bind_weight_host(plan, smeta, w->packed_meta, w->total_meta_bytes),
             "bind moe meta");
    CHECK_OK(velri_plan_bind_weight_host(plan, sdata, w->packed_data, w->total_data_bytes),
             "bind moe data");

    int32_t *set_ids[64] = {nullptr};
    for (uint32_t s = 0U; s < num_sets; ++s) {
        if (num_sets == 1U) {
            set_ids[s] = hids_ref;
        } else {
            set_ids[s] = (int32_t *)malloc((size_t)r_count * sizeof(int32_t));
            CHECK(set_ids[s] != nullptr, "alloc set_ids");
            for (uint32_t r = 0U; r < r_count; ++r) {
                set_ids[s][r] = (int32_t)((s * r_count + r) % w->num_experts);
            }
        }
        if (gpu) {
            CHECK_OK(velri_plan_bind_weight_host(plan, sids[s], set_ids[s],
                                                 (size_t)rows * (size_t)r_count * sizeof(int32_t)),
                     "bind ids gpu");
        }
    }
    if (gpu) {
        CHECK_OK(velri_plan_bind_weight_host(plan, sx, hx, x_elems * sizeof(float)), "bind x gpu");
        if (reduce_sum) {
            CHECK_OK(velri_plan_bind_weight_host(plan, swt, hwt,
                                                 (size_t)rows * (size_t)r_count * sizeof(float)),
                     "bind wt gpu");
        }
    }

    float *hy = gpu ? nullptr : (float *)calloc(y_elems, sizeof(float));
    CHECK(gpu || hy != nullptr, "moe cpu y alloc");

    velri_slot *slot = nullptr;
    CHECK_OK(velri_slot_create(plan, &slot), "moe bench slot");
    if (!gpu) {
        CHECK_OK(velri_slot_bind_host(slot, sx, hx, x_elems * sizeof(float)), "bind x cpu");
        if (reduce_sum) {
            CHECK_OK(velri_slot_bind_host(slot, swt, hwt,
                                          (size_t)rows * (size_t)r_count * sizeof(float)),
                     "bind wt cpu");
        }
        for (uint32_t s = 0U; s < num_sets; ++s) {
            CHECK_OK(velri_slot_bind_host(slot, sids[s], set_ids[s],
                                          (size_t)rows * (size_t)r_count * sizeof(int32_t)),
                     "bind ids cpu");
        }
        CHECK_OK(velri_slot_bind_host(slot, sy, hy, y_elems * sizeof(float)), "bind y cpu");
    }

    double sec = time_slot_sec(slot, batch_reps, iters);
    if (!gpu) {
        (void)check_parity_f32(hy, nullptr, y_elems, 0.0f, label);
    }
    double ms = sec * 1e3;
    char diff_str[32];
    if (has_diff) snprintf(diff_str, sizeof(diff_str), "%.2e", (double)max_diff);
    else snprintf(diff_str, sizeof(diff_str), "%s", gpu ? "N/A" : "0.00e+00");

    if (rows == 1U) {
        double active_bytes =
            (double)r_count * ((double)w->exp_data_bytes + (double)(w->m + w->k) * 2.0 + 92.0) +
            (double)(x_elems + y_elems) * sizeof(float);
        double gbps = active_bytes / sec / 1e9;
        double pct = (ceil->stream_gbps > 0.0) ? (100.0 * gbps / ceil->stream_gbps) : 0.0;
        printf("  %-26s T=%-3u E=%u R=%u %4ux%-4u (%u sets=%.0f MiB) | %8.4f ms | %7.2f GB/s | %5.1f%% STREAM | diff=%s\n",
               label, rows, w->num_experts, r_count, w->m, w->k, num_sets,
               (double)w->total_data_bytes / (1024.0 * 1024.0), ms, gbps, pct, diff_str);
    } else {
        double flops = 2.0 * (double)rows * (double)r_count * (double)w->m * (double)w->k;
        double tflops = flops / sec / 1e12;
        double pct_f32 = (ceil->f32_gemm_tflops > 0.0) ? (100.0 * tflops / ceil->f32_gemm_tflops) : 0.0;
        double pct_f16 = (ceil->f16_gemm_tflops > 0.0) ? (100.0 * tflops / ceil->f16_gemm_tflops) : 0.0;
        printf("  %-26s T=%-3u E=%u R=%u %4ux%-4u                | %8.4f ms | %7.2f TFLOPS | %5.1f%% F32 | %5.1f%% F16 | diff=%s\n",
               label, rows, w->num_experts, r_count, w->m, w->k, ms, tflops, pct_f32, pct_f16,
               diff_str);
    }

    velri_slot_destroy(slot);
    velri_plan_destroy(plan);
    velri_graph_destroy(g);
    if (num_sets > 1U) {
        for (uint32_t s = 0U; s < num_sets; ++s) free(set_ids[s]);
    }
    free(hy);
    free(hwt);
    free(hids_ref);
    free(hx);
}

/* ---- Section 4: Standalone `VELRI_OP_DELTA_RULE` (GDN Recurrence) ---- */

static void run_gdn_single_eval(velri_context *vl_ctx, velri_device_id dev, uint32_t rows,
                                uint32_t hk, uint32_t hv, uint32_t dk, uint32_t dv,
                                const float *hq, const float *hk_buf, const float *hv_buf,
                                const float *hg, const float *hbeta, const float *hs_in,
                                float *out_y, float *out_s) {
    const uint32_t k_dim = hk * dk;
    const uint32_t v_dim = hv * dv;
    const size_t align = 64U;
    velri_graph *g = nullptr;
    CHECK_OK(velri_graph_create(&g), "gdn verify graph");

    velri_storage_id sq, sk, sv, sg, sbeta, ssi, sy, sso;
    velri_view_id vq, vk, vv, vg, vbeta, vsi, vy, vso;
    add_sv_2d(g, dev, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, rows, k_dim, align, &sq, &vq);
    add_sv_2d(g, dev, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, rows, k_dim, align, &sk, &vk);
    add_sv_2d(g, dev, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, rows, v_dim, align, &sv, &vv);
    add_sv_2d(g, dev, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, rows, hv, align, &sg, &vg);
    add_sv_2d(g, dev, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, rows, hv, align, &sbeta, &vbeta);
    add_sv_3d(g, dev, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, hv, dk, dv, align, &ssi, &vsi);
    add_sv_2d(g, dev, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, rows, v_dim, align, &sy, &vy);
    add_sv_3d(g, dev, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, hv, dk, dv, align, &sso, &vso);

    velri_op_desc op;
    memset(&op, 0, sizeof(op));
    op.kind = VELRI_OP_DELTA_RULE;
    op.dynamic_seq = true;
    op.num_inputs = 6U;
    op.num_outputs = 2U;
    for (uint32_t j = 0U; j < VELRI_OP_MAX_INPUTS; ++j) op.inputs[j] = VELRI_INVALID_ID;
    op.inputs[0] = vq;
    op.inputs[1] = vk;
    op.inputs[2] = vv;
    op.inputs[3] = vg;
    op.inputs[4] = vbeta;
    op.inputs[5] = vsi;
    op.outputs[0] = vy;
    op.outputs[1] = vso;
    op.attr.delta_rule.n_k_heads = hk;
    op.attr.delta_rule.n_v_heads = hv;
    op.attr.delta_rule.head_dim_k = dk;
    op.attr.delta_rule.head_dim_v = dv;
    op.attr.delta_rule.eps = 1e-6f;
    op.attr.delta_rule.q_scale = 0.0f;
    op.attr.delta_rule.l2_norm_qk = true;
    CHECK_OK(velri_graph_add_op(g, &op, dev, nullptr), "add gdn verify op");

    velri_plan *plan = nullptr;
    CHECK_OK(velri_plan_prepare(vl_ctx, g, nullptr, &plan), "prepare gdn verify plan");
    velri_slot *slot = nullptr;
    CHECK_OK(velri_slot_create(plan, &slot), "gdn verify slot");
    const size_t s_elems = (size_t)hv * (size_t)dk * (size_t)dv;
    CHECK_OK(velri_slot_bind_host(slot, sq, (void *)hq, (size_t)rows * k_dim * sizeof(float)), "vq");
    CHECK_OK(velri_slot_bind_host(slot, sk, (void *)hk_buf, (size_t)rows * k_dim * sizeof(float)), "vk");
    CHECK_OK(velri_slot_bind_host(slot, sv, (void *)hv_buf, (size_t)rows * v_dim * sizeof(float)), "vv");
    CHECK_OK(velri_slot_bind_host(slot, sg, (void *)hg, (size_t)rows * hv * sizeof(float)), "vg");
    CHECK_OK(velri_slot_bind_host(slot, sbeta, (void *)hbeta, (size_t)rows * hv * sizeof(float)), "vb");
    CHECK_OK(velri_slot_bind_host(slot, ssi, (void *)hs_in, s_elems * sizeof(float)), "vsi");
    CHECK_OK(velri_slot_bind_host(slot, sy, out_y, (size_t)rows * v_dim * sizeof(float)), "vy");
    CHECK_OK(velri_slot_bind_host(slot, sso, out_s, s_elems * sizeof(float)), "vso");
    CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "run gdn verify");

    velri_slot_destroy(slot);
    velri_plan_destroy(plan);
    velri_graph_destroy(g);
}

static void bench_gdn_delta_rule(velri_context *vl_ctx, velri_device_id dev,
                                 velri_context *cpu_ctx, velri_device_id cpu_dev, uint32_t rows,
                                 bool gpu, uint32_t iters, const hw_ceilings *ceil) {
    const uint32_t hk = 16U, hv = 32U, dk = 128U, dv = 128U;
    const uint32_t k_dim = hk * dk;
    const uint32_t v_dim = hv * dv;
    /* 64 layers * 2 MiB state = 128 MiB resident (256 MiB R+W) to defeat GPU L2 cache on T=1. */
    const uint32_t ring_len = (rows == 1U) ? 64U : 1U;
    const uint32_t batch_reps = (rows == 1U) ? 64U : (gpu ? 4U : 1U);
    const size_t align = gpu ? 256U : 64U;
    const char *label = (rows == 1U) ? "delta_rule (decode)" : "delta_rule (prefill)";

    velri_graph *g = nullptr;
    CHECK_OK(velri_graph_create(&g), "gdn graph");

    velri_storage_id sq, sk, sv, sg, sbeta, sy;
    velri_view_id vq, vk, vv, vg, vbeta, vy;
    const velri_storage_kind in_kind = gpu ? VELRI_STORAGE_WEIGHT : VELRI_STORAGE_INPUT;
    const velri_storage_kind out_kind = gpu ? VELRI_STORAGE_STATE : VELRI_STORAGE_OUTPUT;
    add_sv_2d(g, dev, in_kind, VELRI_DTYPE_F32, rows, k_dim, align, &sq, &vq);
    add_sv_2d(g, dev, in_kind, VELRI_DTYPE_F32, rows, k_dim, align, &sk, &vk);
    add_sv_2d(g, dev, in_kind, VELRI_DTYPE_F32, rows, v_dim, align, &sv, &vv);
    add_sv_2d(g, dev, in_kind, VELRI_DTYPE_F32, rows, hv, align, &sg, &vg);
    add_sv_2d(g, dev, in_kind, VELRI_DTYPE_F32, rows, hv, align, &sbeta, &vbeta);
    add_sv_2d(g, dev, out_kind, VELRI_DTYPE_F32, rows, v_dim, align, &sy, &vy);

    velri_storage_id ss[64];
    velri_view_id vs[64];
    for (uint32_t r = 0U; r < ring_len; ++r) {
        add_sv_3d(g, dev, VELRI_STORAGE_STATE, VELRI_DTYPE_F32, hv, dk, dv, align, &ss[r], &vs[r]);
    }

    velri_op_desc op;
    memset(&op, 0, sizeof(op));
    op.kind = VELRI_OP_DELTA_RULE;
    op.dynamic_seq = true;
    op.num_inputs = 6U;
    op.num_outputs = 2U;
    for (uint32_t j = 0U; j < VELRI_OP_MAX_INPUTS; ++j) op.inputs[j] = VELRI_INVALID_ID;
    op.inputs[0] = vq;
    op.inputs[1] = vk;
    op.inputs[2] = vv;
    op.inputs[3] = vg;
    op.inputs[4] = vbeta;
    op.outputs[0] = vy;
    op.attr.delta_rule.n_k_heads = hk;
    op.attr.delta_rule.n_v_heads = hv;
    op.attr.delta_rule.head_dim_k = dk;
    op.attr.delta_rule.head_dim_v = dv;
    op.attr.delta_rule.eps = 1e-6f;
    op.attr.delta_rule.q_scale = 0.0f;
    op.attr.delta_rule.l2_norm_qk = true;

    for (uint32_t rep = 0U; rep < batch_reps; ++rep) {
        op.inputs[5] = vs[rep % ring_len];
        op.outputs[1] = vs[rep % ring_len];
        CHECK_OK(velri_graph_add_op(g, &op, dev, nullptr), "add delta_rule op");
    }

    velri_plan *plan = nullptr;
    CHECK_OK(velri_plan_prepare(vl_ctx, g, nullptr, &plan), "prepare gdn plan");

    uint64_t seed = 0x6D400001ULL ^ (uint64_t)rows;
    float *hq = (float *)malloc((size_t)rows * (size_t)k_dim * sizeof(float));
    float *hk_buf = (float *)malloc((size_t)rows * (size_t)k_dim * sizeof(float));
    float *hv_buf = (float *)malloc((size_t)rows * (size_t)v_dim * sizeof(float));
    float *hg = (float *)malloc((size_t)rows * (size_t)hv * sizeof(float));
    float *hbeta = (float *)malloc((size_t)rows * (size_t)hv * sizeof(float));
    float *hy = gpu ? nullptr : (float *)calloc((size_t)rows * (size_t)v_dim, sizeof(float));
    CHECK(hq && hk_buf && hv_buf && hg && hbeta && (gpu || hy), "gdn host alloc");
    fill_f32(hq, (size_t)rows * (size_t)k_dim, -0.5f, 0.5f, &seed);
    fill_f32(hk_buf, (size_t)rows * (size_t)k_dim, -0.5f, 0.5f, &seed);
    fill_f32(hv_buf, (size_t)rows * (size_t)v_dim, -0.5f, 0.5f, &seed);
    fill_f32(hg, (size_t)rows * (size_t)hv, -1.5f, -0.05f, &seed);
    fill_f32(hbeta, (size_t)rows * (size_t)hv, 0.05f, 0.5f, &seed);

    /* Accuracy check vs CPU reference on both output y and updated recurrent state S. */
    float max_diff = 0.0f;
    bool has_diff = false;
    if (gpu) {
        const size_t y_elems = (size_t)rows * (size_t)v_dim;
        const size_t s_elems = (size_t)hv * (size_t)dk * (size_t)dv;
        float *hs_in = (float *)malloc(s_elems * sizeof(float));
        float *yg = (float *)calloc(y_elems, sizeof(float));
        float *sg_out = (float *)calloc(s_elems, sizeof(float));
        float *yc = cpu_ctx ? (float *)calloc(y_elems, sizeof(float)) : nullptr;
        float *sc_out = cpu_ctx ? (float *)calloc(s_elems, sizeof(float)) : nullptr;
        CHECK(hs_in && yg && sg_out && (!cpu_ctx || (yc && sc_out)), "gdn verify alloc");
        fill_f32(hs_in, s_elems, -0.25f, 0.25f, &seed);
        run_gdn_single_eval(vl_ctx, dev, rows, hk, hv, dk, dv, hq, hk_buf, hv_buf, hg, hbeta,
                            hs_in, yg, sg_out);
        if (cpu_ctx) {
            run_gdn_single_eval(cpu_ctx, cpu_dev, rows, hk, hv, dk, dv, hq, hk_buf, hv_buf, hg,
                                hbeta, hs_in, yc, sc_out);
            has_diff = true;
        }
        float dy = check_parity_f32(yg, yc, y_elems, 1e-3f, label);
        float ds = check_parity_f32(sg_out, sc_out, s_elems, 1e-3f, label);
        max_diff = (dy > ds) ? dy : ds;
        free(sc_out);
        free(yc);
        free(sg_out);
        free(yg);
        free(hs_in);
    }

    if (gpu) {
        CHECK_OK(velri_plan_bind_weight_host(plan, sq, hq, (size_t)rows * k_dim * sizeof(float)), "bq");
        CHECK_OK(velri_plan_bind_weight_host(plan, sk, hk_buf, (size_t)rows * k_dim * sizeof(float)), "bk");
        CHECK_OK(velri_plan_bind_weight_host(plan, sv, hv_buf, (size_t)rows * v_dim * sizeof(float)), "bv");
        CHECK_OK(velri_plan_bind_weight_host(plan, sg, hg, (size_t)rows * hv * sizeof(float)), "bg");
        CHECK_OK(velri_plan_bind_weight_host(plan, sbeta, hbeta, (size_t)rows * hv * sizeof(float)), "bb");
    }

    velri_slot *slot = nullptr;
    CHECK_OK(velri_slot_create(plan, &slot), "gdn slot");
    if (!gpu) {
        CHECK_OK(velri_slot_bind_host(slot, sq, hq, (size_t)rows * k_dim * sizeof(float)), "bq cpu");
        CHECK_OK(velri_slot_bind_host(slot, sk, hk_buf, (size_t)rows * k_dim * sizeof(float)), "bk cpu");
        CHECK_OK(velri_slot_bind_host(slot, sv, hv_buf, (size_t)rows * v_dim * sizeof(float)), "bv cpu");
        CHECK_OK(velri_slot_bind_host(slot, sg, hg, (size_t)rows * hv * sizeof(float)), "bg cpu");
        CHECK_OK(velri_slot_bind_host(slot, sbeta, hbeta, (size_t)rows * hv * sizeof(float)), "bb cpu");
        CHECK_OK(velri_slot_bind_host(slot, sy, hy, (size_t)rows * v_dim * sizeof(float)), "by cpu");
    }

    double sec = time_slot_sec(slot, batch_reps, iters);
    if (!gpu) {
        (void)check_parity_f32(hy, nullptr, (size_t)rows * (size_t)v_dim, 0.0f, label);
    }
    double ms = sec * 1e3;
    const double state_bytes = (double)hv * (double)dk * (double)dv * (double)sizeof(float);
    char diff_str[32];
    if (has_diff) snprintf(diff_str, sizeof(diff_str), "%.2e", (double)max_diff);
    else snprintf(diff_str, sizeof(diff_str), "%s", gpu ? "N/A" : "0.00e+00");

    if (rows == 1U) {
        double rw_bytes = 2.0 * state_bytes + (double)(2U * k_dim + 2U * v_dim + 2U * hv) * sizeof(float);
        double gbps = rw_bytes / sec / 1e9;
        double pct = (ceil->stream_gbps > 0.0) ? (100.0 * gbps / ceil->stream_gbps) : 0.0;
        printf("  %-26s T=%-3u H=%u K=%u V=%u ring=%2u (%4.0f MiB R+W) | %8.4f ms | %7.2f GB/s | %5.1f%% STREAM | diff=%s\n",
               label, rows, hv, dk, dv, ring_len,
               (double)ring_len * 2.0 * state_bytes / (1024.0 * 1024.0), ms, gbps, pct, diff_str);
    } else {
        double tok_s = (double)rows / sec;
        double flops = 6.0 * (double)rows * (double)hv * (double)dk * (double)dv;
        double tflops = flops / sec / 1e12;
        printf("  %-26s T=%-3u H=%u K=%u V=%u                      | %8.4f ms | %9.1f tok/s | %6.3f TFLOPS | diff=%s\n",
               label, rows, hv, dk, dv, ms, tok_s, tflops, diff_str);
    }

    velri_slot_destroy(slot);
    velri_plan_destroy(plan);
    velri_graph_destroy(g);
    free(hy);
    free(hbeta);
    free(hg);
    free(hv_buf);
    free(hk_buf);
    free(hq);
}

/* ---- Main ---- */

static unsigned parse_u32(const char *s, unsigned lo, unsigned hi) {
    char *end = nullptr;
    errno = 0;
    unsigned long v = strtoul(s, &end, 10);
    CHECK(!errno && *s && end && *end == '\0' && v >= lo && v <= hi, "invalid numeric option");
    return (unsigned)v;
}

int main(int argc, char **argv) {
    if (argc < 2 || (strcmp(argv[1], "vulkan") && strcmp(argv[1], "cpu"))) {
        fprintf(stderr,
                "usage: %s vulkan|cpu [cpu-workers] [--filter dense|moe|gdn|all] [--iters N]\n",
                argv[0]);
        return 2;
    }
    const bool gpu = (strcmp(argv[1], "vulkan") == 0);
    unsigned workers = 0U;
    unsigned iters = 5U;
    const char *filter = "all";

    int i = 2;
    if (!gpu && i < argc && argv[i][0] != '-') {
        workers = parse_u32(argv[i++], 1U, 256U);
    }
    while (i < argc) {
        const char *k = argv[i++];
        CHECK(i < argc, "missing option value");
        const char *v = argv[i++];
        if (!strcmp(k, "--filter")) {
            CHECK(!strcmp(v, "dense") || !strcmp(v, "moe") || !strcmp(v, "gdn") || !strcmp(v, "all"),
                  "invalid --filter (expected dense|moe|gdn|all)");
            filter = v;
        } else if (!strcmp(k, "--iters")) {
            iters = parse_u32(v, 1U, 100U);
        } else {
            CHECK(false, "unknown option");
        }
    }

    const char *be_name = gpu ? "vulkan" : "cpu";
    const char *enabled[1] = {be_name};
    velri_backend_option bopts[2];
    uint32_t nbopts = 0U;
    char wbuf[32];
    if (gpu) {
        bopts[nbopts++] = (velri_backend_option){
            .backend_name = "vulkan", .key = "prefill-matmul-bits", .value = "16",
        };
    } else if (workers > 0U) {
        snprintf(wbuf, sizeof(wbuf), "%u", workers);
        bopts[nbopts++] = (velri_backend_option){
            .backend_name = "cpu", .key = "threads", .value = wbuf,
        };
    }
    velri_context_config ctx_cfg = {
        .enabled_backends = enabled,
        .num_enabled_backends = 1U,
        .options = nbopts ? bopts : nullptr,
        .num_options = nbopts,
    };
    velri_context *vl_ctx = nullptr;
    CHECK_OK(velri_context_create(&ctx_cfg, &vl_ctx), "velri_context_create");
    velri_device_id dev = 0U;
    CHECK_OK(velri_context_find_device(vl_ctx, be_name, 0U, &dev), "find target device");
    velri_device_caps caps;
    CHECK_OK(velri_context_device_caps(vl_ctx, dev, &caps), "device caps");

    CHECK_OK(velri_vtq_register_ext_ops(vl_ctx, nullptr), "register vtq trellis ext op");
    CHECK_OK(velri_vtq_register_moe_ext_op(vl_ctx, nullptr), "register vtq moe ext op");
    velri_ext_op_id trellis_id = VELRI_EXT_OP_INVALID_ID, moe_id = VELRI_EXT_OP_INVALID_ID;
    CHECK_OK(velri_context_find_ext_op(vl_ctx, "vtq.trellis_16x256", &trellis_id),
             "find vtq.trellis_16x256");
    CHECK_OK(velri_context_find_ext_op(vl_ctx, "vtq.moe_trellis_16x256", &moe_id),
             "find vtq.moe_trellis_16x256");

    /* Optional CPU reference context for GPU numerical parity checks (graceful if cpu absent). */
    velri_context *cpu_ctx = nullptr;
    velri_device_id cpu_dev = 0U;
    velri_ext_op_id cpu_trellis_id = VELRI_EXT_OP_INVALID_ID;
    velri_ext_op_id cpu_moe_id = VELRI_EXT_OP_INVALID_ID;
    if (gpu) {
        const char *cpu_only[1] = {"cpu"};
        velri_context_config ccfg = {.enabled_backends = cpu_only, .num_enabled_backends = 1U};
        if (velri_context_create(&ccfg, &cpu_ctx) == VELRI_OK &&
            velri_context_find_device(cpu_ctx, "cpu", 0U, &cpu_dev) == VELRI_OK &&
            velri_vtq_register_ext_ops(cpu_ctx, &cpu_trellis_id) == VELRI_OK &&
            velri_vtq_register_moe_ext_op(cpu_ctx, &cpu_moe_id) == VELRI_OK) {
            /* CPU reference ready. */
        } else {
            if (cpu_ctx) {
                velri_context_destroy(cpu_ctx);
                cpu_ctx = nullptr;
            }
        }
    }

    printf("=== Velri VTQ + Qwen4 Roofline Calibration ===\n");
    printf("device=%s (%s) variant=%s filter=%s iters=%u cpu_ref=%s\n\n",
           caps.backend_name, caps.device_name, caps.variant_info, filter, iters,
           gpu ? (cpu_ctx ? "enabled" : "unavailable") : "self");

    /* 1. Hardware Ceilings */
    hw_ceilings ceil = measure_ceilings(vl_ctx, dev, gpu, iters);
    printf("[1] Hardware Ceilings\n");
    printf("  STREAM (F32 LINEAR T=1 ring)           : %8.2f GB/s\n", ceil.stream_gbps);
    printf("  F32 GEMM (2048x2048x2048)              : %8.3f TFLOPS\n", ceil.f32_gemm_tflops);
    if (ceil.f16_gemm_tflops > 0.0) {
        printf("  F16 CoopMat GEMM (2048x2048x2048)      : %8.3f TFLOPS\n", ceil.f16_gemm_tflops);
    } else {
        printf("  F16 CoopMat GEMM (2048x2048x2048)      :      N/A\n");
    }
    printf("\n");

    vtq_trellis_codec_entry codecs[BENCH_NUM_CODECS];
    build_synth_codecs(codecs);

    /* 2. Standalone Dense vtq.trellis_16x256 */
    if (!strcmp(filter, "all") || !strcmp(filter, "dense")) {
        printf("[2] Standalone vtq.trellis_16x256 (Dense VTQ, ~3.58 bpw: s8_32 + at2_16_16 + at2z_32_32)\n");
        bench_dense_vtq_case(vl_ctx, dev, trellis_id, cpu_ctx, cpu_dev, cpu_trellis_id, codecs,
                             "dense_512x2048", 1U, 512U, 2048U, gpu, iters, &ceil);
        bench_dense_vtq_case(vl_ctx, dev, trellis_id, cpu_ctx, cpu_dev, cpu_trellis_id, codecs,
                             "dense_2048x2048", 1U, 2048U, 2048U, gpu, iters, &ceil);
        bench_dense_vtq_case(vl_ctx, dev, trellis_id, cpu_ctx, cpu_dev, cpu_trellis_id, codecs,
                             "dense_qkv_8192x2048", 1U, 8192U, 2048U, gpu, iters, &ceil);
        bench_dense_vtq_case(vl_ctx, dev, trellis_id, cpu_ctx, cpu_dev, cpu_trellis_id, codecs,
                             "dense_out_2048x4096", 1U, 2048U, 4096U, gpu, iters, &ceil);
        bench_dense_vtq_case(vl_ctx, dev, trellis_id, cpu_ctx, cpu_dev, cpu_trellis_id, codecs,
                             "dense_lm_head", 1U, 248320U, 2048U, gpu, iters, &ceil);
        bench_dense_vtq_case(vl_ctx, dev, trellis_id, cpu_ctx, cpu_dev, cpu_trellis_id, codecs,
                             "prefill_qkv_8192x2048", 512U, 8192U, 2048U, gpu, iters, &ceil);
        bench_dense_vtq_case(vl_ctx, dev, trellis_id, cpu_ctx, cpu_dev, cpu_trellis_id, codecs,
                             "prefill_out_2048x4096", 512U, 2048U, 4096U, gpu, iters, &ceil);
        printf("\n");
    }

    /* 3. Standalone Routed MoE vtq.moe_trellis_16x256 */
    if (!strcmp(filter, "all") || !strcmp(filter, "moe")) {
        printf("[3] Standalone vtq.moe_trellis_16x256 (Routed MoE VTQ, E=256, R=8, ~3.58 bpw, Block-FWHT-256)\n");
        uint64_t mseed = 0x90E12345ULL;
        synth_moe_weights w_gu, w_dn;
        build_synth_moe_weights(256U, 1024U, 2048U, codecs, false, &mseed, &w_gu);
        bench_moe_vtq_case(vl_ctx, dev, moe_id, cpu_ctx, cpu_dev, cpu_moe_id, codecs, &w_gu,
                           "moe_gate_up (decode)", 1U, 8U, false, false, gpu, iters, &ceil);
        bench_moe_vtq_case(vl_ctx, dev, moe_id, cpu_ctx, cpu_dev, cpu_moe_id, codecs, &w_gu,
                           "moe_gate_up (pf-uniform)", 512U, 8U, false, false, gpu, iters, &ceil);
        bench_moe_vtq_case(vl_ctx, dev, moe_id, cpu_ctx, cpu_dev, cpu_moe_id, codecs, &w_gu,
                           "moe_gate_up (pf-zipf)", 512U, 8U, false, true, gpu, iters, &ceil);
        free_synth_moe_weights(&w_gu);

        build_synth_moe_weights(256U, 2048U, 512U, codecs, false, &mseed, &w_dn);
        bench_moe_vtq_case(vl_ctx, dev, moe_id, cpu_ctx, cpu_dev, cpu_moe_id, codecs, &w_dn,
                           "moe_down (decode)", 1U, 8U, true, false, gpu, iters, &ceil);
        bench_moe_vtq_case(vl_ctx, dev, moe_id, cpu_ctx, cpu_dev, cpu_moe_id, codecs, &w_dn,
                           "moe_down (pf-uniform)", 512U, 8U, true, false, gpu, iters, &ceil);
        bench_moe_vtq_case(vl_ctx, dev, moe_id, cpu_ctx, cpu_dev, cpu_moe_id, codecs, &w_dn,
                           "moe_down (pf-zipf)", 512U, 8U, true, true, gpu, iters, &ceil);
        free_synth_moe_weights(&w_dn);

        /* VTQ_300 (code=31, k=3 PLAIN, u8, 3.16 bpw — 88.5% of live Qwen4-35B-A3B-VTQ MoE!). */
        build_synth_moe_weights(256U, 1024U, 2048U, codecs, true, &mseed, &w_gu);
        bench_moe_vtq_case(vl_ctx, dev, moe_id, cpu_ctx, cpu_dev, cpu_moe_id, codecs, &w_gu,
                           "moe_gu_vtq300 (decode)", 1U, 8U, false, false, gpu, iters, &ceil);
        bench_moe_vtq_case(vl_ctx, dev, moe_id, cpu_ctx, cpu_dev, cpu_moe_id, codecs, &w_gu,
                           "moe_gu_vtq300 (pf-unif)", 512U, 8U, false, false, gpu, iters, &ceil);
        free_synth_moe_weights(&w_gu);

        build_synth_moe_weights(256U, 2048U, 512U, codecs, true, &mseed, &w_dn);
        bench_moe_vtq_case(vl_ctx, dev, moe_id, cpu_ctx, cpu_dev, cpu_moe_id, codecs, &w_dn,
                           "moe_dn_vtq300 (decode)", 1U, 8U, true, false, gpu, iters, &ceil);
        bench_moe_vtq_case(vl_ctx, dev, moe_id, cpu_ctx, cpu_dev, cpu_moe_id, codecs, &w_dn,
                           "moe_dn_vtq300 (pf-unif)", 512U, 8U, true, false, gpu, iters, &ceil);
        free_synth_moe_weights(&w_dn);
        printf("\n");
    }

    /* 4. Standalone VELRI_OP_DELTA_RULE (GDN Recurrence) */
    if (!strcmp(filter, "all") || !strcmp(filter, "gdn")) {
        printf("[4] Standalone VELRI_OP_DELTA_RULE (GDN Recurrence, H=32, K=128, V=128)\n");
        bench_gdn_delta_rule(vl_ctx, dev, cpu_ctx, cpu_dev, 1U, gpu, iters, &ceil);
        bench_gdn_delta_rule(vl_ctx, dev, cpu_ctx, cpu_dev, 512U, gpu, iters, &ceil);
        printf("\n");
    }

    if (cpu_ctx) velri_context_destroy(cpu_ctx);
    velri_context_destroy(vl_ctx);
    return 0;
}
