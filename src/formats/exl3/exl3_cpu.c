#include "formats/exl3/exl3_internal.h"

#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>

#if defined(__x86_64__) || defined(_M_X64)
#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif
#endif

/*
 * Single-Source Multi-ISA C23 EXL3 CPU Kernels (`base`, `avx2`, `avx512`, `avx512vnni`).
 *
 * Compiled once per ISA variant via `src/formats/exl3/format.cmake`:
 *   - `VELRI_EXL3_ISA`     : `base` | `avx2` | `avx512` | `avx512vnni`
 *   - `VELRI_EXL3_IS_BASE` : `1` for `base` (exports runtime dispatcher), `0` for SIMD variants.
 *
 * Hot-path design:
 *   - Zero heap allocations (`0 B`) during execution; small L1-resident stack buffers (`< 12 KiB`).
 *   - Per-128-element K-block inline `H_128(suh * x)` + residual 2-pass INT8 activation
 *     quantization (`q1`, `q2 = q1 / 254.0f`, ~15-16 bits effective precision).
 *   - `mul1`:
 *       * AVX-512 VNNI: `_mm512_mullo_epi32` + `_mm512_dpbusd_epi32` (16 weights/step).
 *       * AVX-512BW (no VNNI): `_mm512_mullo_epi32` + `_mm512_maddubs_epi16(p, 1)` +
 *         `_mm512_madd_epi16(pairs, x_i16)` (zero i16 saturation, full +-127 range).
 *       * AVX2 (Haswell / Coffee Lake / Comet Lake e.g. i5-10400F, i7-8700F):
 *         `_mm256_mullo_epi32` + `_mm256_maddubs_epi16(p, 1)` + `_mm256_madd_epi16(pairs, x_i16)`
 *         (zero i16 saturation, full +-127 range, saturates 100% DDR4 STREAM).
 *       * Base/ARM: clean scalar byte-sum fallback.
 *   - `mcg` & `3inst`: compact FP32 decoder sharing the same tile unpacker and `H_128` pipeline.
 */

#ifndef VELRI_EXL3_ISA
#define VELRI_EXL3_ISA base
#endif
#ifndef VELRI_EXL3_IS_BASE
#define VELRI_EXL3_IS_BASE 1
#endif
#ifndef VELRI_EXL3_X86_VARIANTS
#define VELRI_EXL3_X86_VARIANTS 0
#endif

#define EXL3_CAT2(a, b) a##b
#define EXL3_CAT(a, b)  EXL3_CAT2(a, b)
#define EXL3_FN(name)   EXL3_CAT(EXL3_CAT(velri_exl3_, VELRI_EXL3_ISA), EXL3_CAT(_, name))

/* Forward declarations of SIMD variant entrypoints linked into the same target. */
#if VELRI_EXL3_IS_BASE && VELRI_EXL3_X86_VARIANTS
void velri_exl3_avx2_linear(const float *x, size_t rows, uint32_t x_stride,
                            const uint16_t *trellis, const uint16_t *suh_f16,
                            const uint16_t *svh_f16, const float *bias_or_null, float *y,
                            uint32_t y_stride, uint32_t in_dim, uint32_t out_dim, uint32_t k2,
                            uint32_t cb, size_t worker_id, size_t num_workers);
void velri_exl3_avx512_linear(const float *x, size_t rows, uint32_t x_stride,
                              const uint16_t *trellis, const uint16_t *suh_f16,
                              const uint16_t *svh_f16, const float *bias_or_null, float *y,
                              uint32_t y_stride, uint32_t in_dim, uint32_t out_dim, uint32_t k2,
                              uint32_t cb, size_t worker_id, size_t num_workers);
void velri_exl3_avx512vnni_linear(const float *x, size_t rows, uint32_t x_stride,
                                  const uint16_t *trellis, const uint16_t *suh_f16,
                                  const uint16_t *svh_f16, const float *bias_or_null, float *y,
                                  uint32_t y_stride, uint32_t in_dim, uint32_t out_dim, uint32_t k2,
                                  uint32_t cb, size_t worker_id, size_t num_workers);

void velri_exl3_avx2_moe(const float *x, const int32_t *topk_ids,
                         const float *topk_weights_or_null, const uint8_t *trellis_stack,
                         const uint16_t *suh_stack, const uint16_t *svh_stack,
                         const exl3_moe_expert_meta *meta, float *y, uint32_t active_t,
                         uint32_t r_count, uint32_t num_experts, uint32_t in_dim, uint32_t out_dim,
                         uint32_t x_t_stride, uint32_t x_r_stride, uint32_t idx_stride,
                         uint32_t wt_stride, uint32_t y_t_stride, uint32_t y_r_stride,
                         uint32_t flags, size_t worker_id, size_t num_workers);
void velri_exl3_avx512_moe(const float *x, const int32_t *topk_ids,
                           const float *topk_weights_or_null, const uint8_t *trellis_stack,
                           const uint16_t *suh_stack, const uint16_t *svh_stack,
                           const exl3_moe_expert_meta *meta, float *y, uint32_t active_t,
                           uint32_t r_count, uint32_t num_experts, uint32_t in_dim,
                           uint32_t out_dim, uint32_t x_t_stride, uint32_t x_r_stride,
                           uint32_t idx_stride, uint32_t wt_stride, uint32_t y_t_stride,
                           uint32_t y_r_stride, uint32_t flags, size_t worker_id,
                           size_t num_workers);
void velri_exl3_avx512vnni_moe(const float *x, const int32_t *topk_ids,
                               const float *topk_weights_or_null, const uint8_t *trellis_stack,
                               const uint16_t *suh_stack, const uint16_t *svh_stack,
                               const exl3_moe_expert_meta *meta, float *y, uint32_t active_t,
                               uint32_t r_count, uint32_t num_experts, uint32_t in_dim,
                               uint32_t out_dim, uint32_t x_t_stride, uint32_t x_r_stride,
                               uint32_t idx_stride, uint32_t wt_stride, uint32_t y_t_stride,
                               uint32_t y_r_stride, uint32_t flags, size_t worker_id,
                               size_t num_workers);

void velri_exl3_avx2_gated_linear(const float *x, size_t rows, uint32_t x_stride,
                                  const uint16_t *tr_gate, const uint16_t *tr_up,
                                  const uint16_t *scales_gu, const float *bias_gate_or_null,
                                  const float *bias_up_or_null, float *y, uint32_t y_stride,
                                  uint32_t in_dim, uint32_t out_dim, uint32_t k2_gate,
                                  uint32_t cb_gate, uint32_t k2_up, uint32_t cb_up, uint32_t flags,
                                  size_t worker_id, size_t num_workers);
void velri_exl3_avx512_gated_linear(const float *x, size_t rows, uint32_t x_stride,
                                    const uint16_t *tr_gate, const uint16_t *tr_up,
                                    const uint16_t *scales_gu, const float *bias_gate_or_null,
                                    const float *bias_up_or_null, float *y, uint32_t y_stride,
                                    uint32_t in_dim, uint32_t out_dim, uint32_t k2_gate,
                                    uint32_t cb_gate, uint32_t k2_up, uint32_t cb_up,
                                    uint32_t flags, size_t worker_id, size_t num_workers);
void velri_exl3_avx512vnni_gated_linear(const float *x, size_t rows, uint32_t x_stride,
                                        const uint16_t *tr_gate, const uint16_t *tr_up,
                                        const uint16_t *scales_gu, const float *bias_gate_or_null,
                                        const float *bias_up_or_null, float *y, uint32_t y_stride,
                                        uint32_t in_dim, uint32_t out_dim, uint32_t k2_gate,
                                        uint32_t cb_gate, uint32_t k2_up, uint32_t cb_up,
                                        uint32_t flags, size_t worker_id, size_t num_workers);
#endif

static inline uint32_t fshift_r(uint32_t b, uint32_t a, uint32_t shift) {
    uint64_t merged = ((uint64_t)a << 32U) | (uint64_t)b;
    return (uint32_t)(merged >> shift);
}

static inline uint32_t wrap_word(uint32_t idx, uint32_t words) {
    return (idx >= words) ? (idx - words) : idx;
}

/* Extract all 256 16-bit trellis states of a 16x16 tile into row-major `st[16][16]`
 * (`r in 0..15` along K, `c in 0..15` along N). */
static inline void unpack_tile_states_16x16(const uint16_t *tile_u16, uint32_t k2,
                                            uint32_t st[16][16]) {
    uint32_t wbuf[64];
    const uint32_t words = 4U * k2;
    memcpy(wbuf, tile_u16, (size_t)words * sizeof(uint32_t));

    if (k2 == 8U) {
        /* Fast path K = 4 bpw (32 uint32 words). */
        for (uint32_t lane = 0U; lane < 32U; ++lane) {
            const uint32_t i1 = lane;
            const uint32_t i0 = (lane + 31U) & 31U;
            const uint32_t a = wbuf[i0];
            const uint32_t b = wbuf[i1];
            const uint32_t s = fshift_r(b, a, 20U);
            const uint32_t r0 = (lane & 3U) * 2U;
            const uint32_t c0 = lane >> 2U;
            const uint32_t c1 = c0 + 8U;
            st[r0 + 0U][c0] = (s >> 8U) & 0xFFFFU;
            st[r0 + 1U][c0] = (s >> 4U) & 0xFFFFU;
            st[r0 + 8U][c0] = s & 0xFFFFU;
            st[r0 + 9U][c0] = (b >> 16U) & 0xFFFFU;
            st[r0 + 0U][c1] = (b >> 12U) & 0xFFFFU;
            st[r0 + 1U][c1] = (b >> 8U) & 0xFFFFU;
            st[r0 + 8U][c1] = (b >> 4U) & 0xFFFFU;
            st[r0 + 9U][c1] = b & 0xFFFFU;
        }
        return;
    }

    if (k2 == 6U) {
        /* Fast path K = 3 bpw (24 uint32 words, zero division!). */
        for (uint32_t lane = 0U; lane < 32U; ++lane) {
            const uint32_t b1 = (lane * 8U + 257U) * 3U;
            const uint32_t b0 = b1 - 16U;
            const uint32_t b2 = b1 + 21U;
            const uint32_t i0 = wrap_word(b0 >> 5U, 24U);
            const uint32_t i2_raw = (b2 - 1U) >> 5U;
            const uint32_t s2 = ((i2_raw + 1U) << 5U) - b2;
            const uint32_t a = wbuf[i0];
            const uint32_t b = wbuf[wrap_word(i2_raw, 24U)];
            const uint32_t hi = fshift_r(b, a, s2);
            const uint32_t lo = fshift_r(b, a, s2 + 12U);
            const uint32_t r0 = (lane & 3U) * 2U;
            const uint32_t c0 = lane >> 2U;
            const uint32_t c1 = c0 + 8U;
            st[r0 + 0U][c0] = (lo >> 9U) & 0xFFFFU;
            st[r0 + 1U][c0] = (lo >> 6U) & 0xFFFFU;
            st[r0 + 8U][c0] = (lo >> 3U) & 0xFFFFU;
            st[r0 + 9U][c0] = lo & 0xFFFFU;
            st[r0 + 0U][c1] = (hi >> 9U) & 0xFFFFU;
            st[r0 + 1U][c1] = (hi >> 6U) & 0xFFFFU;
            st[r0 + 8U][c1] = (hi >> 3U) & 0xFFFFU;
            st[r0 + 9U][c1] = hi & 0xFFFFU;
        }
        return;
    }

    if ((k2 & 1U) != 0U) {
        /* Half-integer K = KA + 0.5 (`k2` in {3, 5, 7}, zero division!). */
        const uint32_t ka = k2 >> 1U;
        const uint32_t gspan = 18U + 3U * ka;
        for (uint32_t lane = 0U; lane < 32U; ++lane) {
            const uint32_t e7 = (lane * 4U + 132U) * k2;
            const uint32_t e3 = e7 - 2U * k2;
            const uint32_t hi7 = (e7 - 1U) >> 5U;
            const uint32_t lo7 = (e7 - gspan) >> 5U;
            const uint32_t s7 = ((hi7 + 1U) << 5U) - e7;
            const uint32_t v7 = fshift_r(wbuf[wrap_word(hi7, words)],
                                         wbuf[wrap_word(lo7, words)], s7);

            const uint32_t hi3 = (e3 - 1U) >> 5U;
            const uint32_t lo3 = (e3 - gspan) >> 5U;
            const uint32_t s3 = ((hi3 + 1U) << 5U) - e3;
            const uint32_t v3 = fshift_r(wbuf[wrap_word(hi3, words)],
                                         wbuf[wrap_word(lo3, words)], s3);

            const uint32_t r0 = (lane & 3U) * 2U;
            const uint32_t c0 = lane >> 2U;
            const uint32_t c1 = c0 + 8U;
            st[r0 + 9U][c1] = v7 & 0xFFFFU;
            st[r0 + 8U][c1] = (v7 >> (ka + 1U)) & 0xFFFFU;
            st[r0 + 1U][c1] = (v7 >> (2U * ka + 1U)) & 0xFFFFU;
            st[r0 + 0U][c1] = (v7 >> (3U * ka + 2U)) & 0xFFFFU;

            st[r0 + 9U][c0] = v3 & 0xFFFFU;
            st[r0 + 8U][c0] = (v3 >> (ka + 1U)) & 0xFFFFU;
            st[r0 + 1U][c0] = (v3 >> (2U * ka + 1U)) & 0xFFFFU;
            st[r0 + 0U][c0] = (v3 >> (3U * ka + 2U)) & 0xFFFFU;
        }
        return;
    }

    /* Integer K in {1, 2, 5, 6, 7, 8}. The extra 256 states below add exactly
     * one tile: i1 is always in [words, 2*words), i0 can also be words-1. */
    const uint32_t bits = k2 >> 1U;
    for (uint32_t lane = 0U; lane < 32U; ++lane) {
        const uint32_t r0 = (lane & 3U) * 2U;
        const uint32_t c0 = lane >> 2U;
        const uint32_t c1 = c0 + 8U;
        uint32_t w[8];
        for (uint32_t j = 0U; j < 8U; ++j) {
            const uint32_t b1 = (lane * 8U + j + 257U) * bits;
            const uint32_t b0 = b1 - 16U;
            const uint32_t i0 = b0 >> 5U;
            const uint32_t i1 = (b1 - 1U) >> 5U;
            const uint32_t s0 = ((i1 + 1U) << 5U) - b1;
            w[j] = fshift_r(wbuf[i1 - words], wbuf[wrap_word(i0, words)], s0) & 0xFFFFU;
        }
        st[r0 + 0U][c0] = w[0];
        st[r0 + 1U][c0] = w[1];
        st[r0 + 8U][c0] = w[2];
        st[r0 + 9U][c0] = w[3];
        st[r0 + 0U][c1] = w[4];
        st[r0 + 1U][c1] = w[5];
        st[r0 + 8U][c1] = w[6];
        st[r0 + 9U][c1] = w[7];
    }
}

/* Prepare one 128-element K-block: `xh = H_128(suh * x)` + residual 2-pass INT8 quantization. */
typedef struct {
    float xh[128];
    int8_t x1[128];
    int8_t x2[128];
    float q1;
    float q2;
    int32_t sum1;
    int32_t sum2;
} exl3_kblock_act;

/* Keep the reference butterfly order: first shuffle inside each vector,
 * then combine pairs of vectors at distances 16, 32 and 64. */
static inline void exl3_cpu_had128(float *v, size_t n) {
#if defined(__AVX512F__)
    const __m512i idx = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    for (size_t base = 0U; base < n; base += 128U) {
        __m512 a[8];
        for (size_t i = 0U; i < 8U; ++i) {
            __m512 x = _mm512_loadu_ps(v + base + 16U * i);
            for (uint32_t bit = 1U; bit <= 8U; bit *= 2U) {
                const __m512i step = _mm512_set1_epi32((int)bit);
                const __m512 other = _mm512_permutexvar_ps(_mm512_xor_si512(idx, step), x);
                const __mmask16 odd = _mm512_test_epi32_mask(idx, step);
                x = _mm512_mask_sub_ps(_mm512_add_ps(x, other), odd, other, x);
            }
            a[i] = x;
        }
        for (uint32_t step = 1U; step < 8U; step *= 2U) {
            for (uint32_t i = 0U; i < 8U; ++i) {
                if (i & step) continue;
                const __m512 x = a[i], y = a[i + step];
                a[i] = _mm512_add_ps(x, y);
                a[i + step] = _mm512_sub_ps(x, y);
            }
        }
        for (size_t i = 0U; i < 8U; ++i) {
            _mm512_storeu_ps(v + base + 16U * i, _mm512_mul_ps(a[i], _mm512_set1_ps(EXL3_HAD128_SCALE_F32)));
        }
    }
#else
    exl3_had128_inplace_f32(v, n);
#endif
}

static inline void prepare_kblock_act(const float *x_blk, const uint16_t *suh_blk, bool quant_i8,
                                      exl3_kblock_act *out) {
#if defined(__AVX512F__) && defined(__F16C__)
    for (uint32_t i = 0U; i < 128U; i += 16U) {
        __m512 vx = _mm512_loadu_ps(x_blk + i);
        __m512 vs = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(const void *)(suh_blk + i)));
        _mm512_storeu_ps(out->xh + i, _mm512_mul_ps(vx, vs));
    }
#else
    for (uint32_t i = 0U; i < 128U; ++i) {
        out->xh[i] = x_blk[i] * velri_f16_to_f32(suh_blk[i]);
    }
#endif
    exl3_cpu_had128(out->xh, 128U);
    if (!quant_i8) {
        out->q1 = 0.0f;
        out->q2 = 0.0f;
        out->sum1 = 0;
        out->sum2 = 0;
        return;
    }
#if defined(__AVX512F__)
    __m512 vmax = _mm512_setzero_ps();
    const __m512i vabs_mask = _mm512_set1_epi32(0x7FFFFFFF);
    for (uint32_t i = 0U; i < 128U; i += 16U) {
        __m512 v = _mm512_loadu_ps(out->xh + i);
        __m512 va = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), vabs_mask));
        vmax = _mm512_max_ps(vmax, va);
    }
    float amax = _mm512_reduce_max_ps(vmax);
#else
    float amax = 0.0f;
    for (uint32_t i = 0U; i < 128U; ++i) {
        float a = fabsf(out->xh[i]);
        if (a > amax) {
            amax = a;
        }
    }
#endif
    if (!(amax > 0.0f)) {
        memset(out->x1, 0, sizeof(out->x1));
        memset(out->x2, 0, sizeof(out->x2));
        out->q1 = 0.0f;
        out->q2 = 0.0f;
        out->sum1 = 0;
        out->sum2 = 0;
        return;
    }
    const float q1 = amax * (1.0f / 127.0f);
    const float inv_q1 = 127.0f / amax;
    const float q2 = q1 * (1.0f / 254.0f);
    const float inv_q2 = 254.0f / q1;
#if defined(__AVX512F__)
    const __m512 vq1 = _mm512_set1_ps(q1);
    const __m512 vinv1 = _mm512_set1_ps(inv_q1);
    const __m512 vinv2 = _mm512_set1_ps(inv_q2);
    const __m512i vmin = _mm512_set1_epi32(-127);
    const __m512i vmax_i = _mm512_set1_epi32(127);
    __m512i vs1 = _mm512_setzero_si512();
    __m512i vs2 = _mm512_setzero_si512();
    for (uint32_t i = 0U; i < 128U; i += 16U) {
        __m512 v = _mm512_loadu_ps(out->xh + i);
        __m512i vi1 = _mm512_cvtps_epi32(_mm512_mul_ps(v, vinv1));
        vi1 = _mm512_max_epi32(vmin, _mm512_min_epi32(vmax_i, vi1));
        __m512 rem = _mm512_fnmadd_ps(vq1, _mm512_cvtepi32_ps(vi1), v);
        __m512i vi2 = _mm512_cvtps_epi32(_mm512_mul_ps(rem, vinv2));
        vi2 = _mm512_max_epi32(vmin, _mm512_min_epi32(vmax_i, vi2));
        vs1 = _mm512_add_epi32(vs1, vi1);
        vs2 = _mm512_add_epi32(vs2, vi2);
        _mm_storeu_si128((__m128i *)(void *)(out->x1 + i), _mm512_cvtepi32_epi8(vi1));
        _mm_storeu_si128((__m128i *)(void *)(out->x2 + i), _mm512_cvtepi32_epi8(vi2));
    }
    int32_t s1 = _mm512_reduce_add_epi32(vs1);
    int32_t s2 = _mm512_reduce_add_epi32(vs2);
#else
    int32_t s1 = 0;
    int32_t s2 = 0;
    for (uint32_t i = 0U; i < 128U; ++i) {
        float v = out->xh[i];
        int32_t i1 = (int32_t)lrintf(v * inv_q1);
        if (i1 > 127) i1 = 127;
        if (i1 < -127) i1 = -127;
        float rem = v - q1 * (float)i1;
        int32_t i2 = (int32_t)lrintf(rem * inv_q2);
        if (i2 > 127) i2 = 127;
        if (i2 < -127) i2 = -127;
        out->x1[i] = (int8_t)i1;
        out->x2[i] = (int8_t)i2;
        s1 += i1;
        s2 += i2;
    }
#endif
    out->q1 = q1;
    out->q2 = q2;
    out->sum1 = s1;
    out->sum2 = s2;
}

/* Accumulate one 16x16 `mul1` tile into `acc1[16]` and `acc2[16]` (exact u8*s8 byte dot). */
static inline void accum_tile_mul1_i8(const uint32_t st[16][16], const int8_t *x1, const int8_t *x2,
                                      int32_t acc1[16], int32_t acc2[16]) {
#if defined(__AVX512VNNI__) && defined(__AVX512F__)
    const __m512i vmult = _mm512_set1_epi32((int32_t)EXL3_MUL1_MULT);
    __m512i a1 = _mm512_loadu_si512((const void *)acc1);
    __m512i a2 = _mm512_loadu_si512((const void *)acc2);
    for (uint32_t r = 0U; r < 16U; ++r) {
        const __m512i s = _mm512_loadu_si512((const void *)st[r]);
        const __m512i p = _mm512_mullo_epi32(s, vmult);
        a1 = _mm512_dpbusd_epi32(a1, p, _mm512_set1_epi8(x1[r]));
        a2 = _mm512_dpbusd_epi32(a2, p, _mm512_set1_epi8(x2[r]));
    }
    _mm512_storeu_si512((void *)acc1, a1);
    _mm512_storeu_si512((void *)acc2, a2);
#elif defined(__AVX512BW__) && defined(__AVX512F__)
    const __m512i vmult = _mm512_set1_epi32((int32_t)EXL3_MUL1_MULT);
    const __m512i vones = _mm512_set1_epi8(1);
    __m512i a1 = _mm512_loadu_si512((const void *)acc1);
    __m512i a2 = _mm512_loadu_si512((const void *)acc2);
    for (uint32_t r = 0U; r < 16U; ++r) {
        const __m512i s = _mm512_loadu_si512((const void *)st[r]);
        const __m512i p = _mm512_mullo_epi32(s, vmult);
        /* X-free pairwise u8 sums (each i16 in [0..510], zero saturation!), then i16 * x_i8 -> i32. */
        const __m512i pairs = _mm512_maddubs_epi16(p, vones);
        a1 = _mm512_add_epi32(a1, _mm512_madd_epi16(pairs, _mm512_set1_epi16((int16_t)x1[r])));
        a2 = _mm512_add_epi32(a2, _mm512_madd_epi16(pairs, _mm512_set1_epi16((int16_t)x2[r])));
    }
    _mm512_storeu_si512((void *)acc1, a1);
    _mm512_storeu_si512((void *)acc2, a2);
#elif defined(__AVX2__)
    const __m256i vmult = _mm256_set1_epi32((int32_t)EXL3_MUL1_MULT);
    const __m256i vones = _mm256_set1_epi8(1);
    __m256i a1_lo = _mm256_loadu_si256((const __m256i *)(const void *)(acc1 + 0));
    __m256i a1_hi = _mm256_loadu_si256((const __m256i *)(const void *)(acc1 + 8));
    __m256i a2_lo = _mm256_loadu_si256((const __m256i *)(const void *)(acc2 + 0));
    __m256i a2_hi = _mm256_loadu_si256((const __m256i *)(const void *)(acc2 + 8));
    for (uint32_t r = 0U; r < 16U; ++r) {
        const __m256i vx1 = _mm256_set1_epi16((int16_t)x1[r]);
        const __m256i vx2 = _mm256_set1_epi16((int16_t)x2[r]);

        const __m256i s_lo = _mm256_loadu_si256((const __m256i *)(const void *)(st[r] + 0));
        const __m256i p_lo = _mm256_mullo_epi32(s_lo, vmult);
        const __m256i pairs_lo = _mm256_maddubs_epi16(p_lo, vones);
        a1_lo = _mm256_add_epi32(a1_lo, _mm256_madd_epi16(pairs_lo, vx1));
        a2_lo = _mm256_add_epi32(a2_lo, _mm256_madd_epi16(pairs_lo, vx2));

        const __m256i s_hi = _mm256_loadu_si256((const __m256i *)(const void *)(st[r] + 8));
        const __m256i p_hi = _mm256_mullo_epi32(s_hi, vmult);
        const __m256i pairs_hi = _mm256_maddubs_epi16(p_hi, vones);
        a1_hi = _mm256_add_epi32(a1_hi, _mm256_madd_epi16(pairs_hi, vx1));
        a2_hi = _mm256_add_epi32(a2_hi, _mm256_madd_epi16(pairs_hi, vx2));
    }
    _mm256_storeu_si256((__m256i *)(void *)(acc1 + 0), a1_lo);
    _mm256_storeu_si256((__m256i *)(void *)(acc1 + 8), a1_hi);
    _mm256_storeu_si256((__m256i *)(void *)(acc2 + 0), a2_lo);
    _mm256_storeu_si256((__m256i *)(void *)(acc2 + 8), a2_hi);
#else
    for (uint32_t r = 0U; r < 16U; ++r) {
        const int32_t ix1 = (int32_t)x1[r];
        const int32_t ix2 = (int32_t)x2[r];
        for (uint32_t c = 0U; c < 16U; ++c) {
            uint32_t p = st[r][c] * EXL3_MUL1_MULT;
            int32_t bs = (int32_t)((p & 0xFFU) + ((p >> 8U) & 0xFFU) + ((p >> 16U) & 0xFFU) +
                                   (p >> 24U));
            acc1[c] += bs * ix1;
            acc2[c] += bs * ix2;
        }
    }
#endif
}

/* Compact FP32 fallback accumulator for `mcg` (1) and `3inst` (0) codebooks. */
static inline void accum_tile_fp_f32(const uint32_t st[16][16], const float *xh, uint32_t cb,
                                     float acc[16]) {
    for (uint32_t r = 0U; r < 16U; ++r) {
        const float xr = xh[r];
        for (uint32_t c = 0U; c < 16U; ++c) {
            uint32_t p = (cb == EXL3_CB_MCG) ? (st[r][c] * EXL3_MCG_MULT)
                                             : (st[r][c] * EXL3_3INST_A + EXL3_3INST_B);
            p = (p & EXL3_LOP3_MASK) ^ EXL3_LOP3_XOR;
            float w = velri_f16_to_f32((uint16_t)(p & 0xFFFFU)) +
                      velri_f16_to_f32((uint16_t)(p >> 16U));
            acc[c] += w * xr;
        }
    }
}

/* Precomputed per-(k2, row) SIMD extraction tables for all supported MUL1 rates.
 * Every 16-bit trellis state in a tile of `<= 64` uint32 words is extracted as:
 *   `((w[idx_b] >> sh_r) | (w[idx_a] << sh_l)) & 0xFFFFu`
 * where on x86 AVX2/AVX-512 `sh_l = 32 - sh_r` shifts out to 0 when `sh_r == 0`. */
#if defined(__AVX512F__) || defined(__AVX2__)
typedef struct {
    alignas(64) uint32_t idx_a[16][16];
    alignas(64) uint32_t idx_b[16][16];
    alignas(64) uint32_t sh_r[16][16];
    alignas(64) uint32_t sh_l[16][16];
} exl3_simd_k2_lut;

alignas(64) static exl3_simd_k2_lut g_exl3_lut[17];
static atomic_int g_exl3_lut_state = 0; /* 0 = uninit, 1 = initing, 2 = ready */

static void exl3_ensure_simd_lut(void) {
    if (atomic_load_explicit(&g_exl3_lut_state, memory_order_acquire) == 2) {
        return;
    }
    int expected = 0;
    if (atomic_compare_exchange_strong_explicit(&g_exl3_lut_state, &expected, 1,
                                                memory_order_acq_rel, memory_order_acquire)) {
        for (uint32_t k2 = 2U; k2 <= 16U; ++k2) {
            const uint32_t words = 4U * k2;
            const bool is_half = (k2 & 1U) != 0U;
            const uint32_t ka = k2 >> 1U;
            const uint32_t half_off[4] = {3U * ka + 2U, 2U * ka + 1U, ka + 1U, 0U};
            for (uint32_t r = 0U; r < 16U; ++r) {
                for (uint32_t c = 0U; c < 16U; ++c) {
                    const uint32_t lane = 4U * (c & 7U) + ((r & 7U) >> 1U);
                    const uint32_t sub_j = ((c >> 3U) << 2U) + ((r >> 3U) << 1U) + (r & 1U);
                    uint32_t b1 = 0U;
                    if (!is_half) {
                        const uint32_t t = lane * 8U + sub_j;
                        b1 = (t + 257U) * ka;
                    } else {
                        const uint32_t e7 = (lane * 4U + 132U) * k2;
                        const uint32_t e_grp = (sub_j >= 4U) ? e7 : (e7 - 2U * k2);
                        b1 = e_grp - half_off[sub_j & 3U];
                    }
                    const uint32_t b0 = b1 - 16U;
                    const uint32_t i1_raw = (b1 - 1U) >> 5U;
                    const uint32_t i0_raw = b0 >> 5U;
                    const uint32_t sr = ((i1_raw + 1U) << 5U) - b1;
                    g_exl3_lut[k2].idx_a[r][c] = i0_raw % words;
                    g_exl3_lut[k2].idx_b[r][c] = i1_raw % words;
                    g_exl3_lut[k2].sh_r[r][c] = sr;
                    g_exl3_lut[k2].sh_l[r][c] = 32U - sr;
                }
            }
        }
        atomic_store_explicit(&g_exl3_lut_state, 2, memory_order_release);
    } else {
        while (atomic_load_explicit(&g_exl3_lut_state, memory_order_acquire) != 2) {
        }
    }
}
#endif

/* Compile-time specialized N-row direct AVX-512 tile kernel (explicit scalar ZMM registers so
 * the compiler NEVER spills accumulators to the stack!). */
#if defined(__AVX512F__)
/* The low five index bits select one word within a pair of registers. For wider
 * tiles, bit 5 selects the second pair. Narrow tiles keep the single permute. */
static inline __m512i exl3_select_word(__m512i v0, __m512i v1, __m512i v2, __m512i v3,
                                        __m512i idx, bool wide) {
    const __m512i lo = _mm512_permutex2var_epi32(v0, idx, v1);
    if (!wide) return lo;
    const __mmask16 upper = _mm512_test_epi32_mask(idx, _mm512_set1_epi32(32));
    return _mm512_mask_blend_epi32(upper, lo, _mm512_permutex2var_epi32(v2, idx, v3));
}

#define EXL3_AVX512_UNPACK_P(r_idx)                                                                \
    const __m512i ib_ = _mm512_load_si512((const void *)lut->idx_b[(r_idx)]);                      \
    const __m512i ia_ = _mm512_load_si512((const void *)lut->idx_a[(r_idx)]);                      \
    const __m512i sr_ = _mm512_load_si512((const void *)lut->sh_r[(r_idx)]);                       \
    const __m512i sl_ = _mm512_load_si512((const void *)lut->sh_l[(r_idx)]);                       \
    const __m512i wb_ = exl3_select_word(v0, v1, v2, v3, ib_, wide);                               \
    const __m512i wa_ = exl3_select_word(v0, v1, v2, v3, ia_, wide);                               \
    const __m512i st_ = _mm512_and_si512(                                                          \
        _mm512_or_si512(_mm512_srlv_epi32(wb_, sr_), _mm512_sllv_epi32(wa_, sl_)), vmask16);       \
    const __m512i p_ = _mm512_mullo_epi32(st_, vmult)

#if defined(__AVX512VNNI__)
#define EXL3_AVX512_ACCUM_ROW(a1v, a2v, ri_idx, r_idx)                                             \
    do {                                                                                           \
        (a1v) = _mm512_dpbusd_epi32((a1v), p_, _mm512_set1_epi8(kb_act[(ri_idx)].x1[k_off + (r_idx)])); \
        (a2v) = _mm512_dpbusd_epi32((a2v), p_, _mm512_set1_epi8(kb_act[(ri_idx)].x2[k_off + (r_idx)])); \
    } while (0)
#elif defined(__AVX512BW__)
#define EXL3_AVX512_ACCUM_ROW(a1v, a2v, ri_idx, r_idx)                                             \
    do {                                                                                           \
        (a1v) = _mm512_add_epi32(                                                                  \
            (a1v),                                                                                 \
            _mm512_madd_epi16(pairs_, _mm512_set1_epi16((int16_t)kb_act[(ri_idx)].x1[k_off + (r_idx)]))); \
        (a2v) = _mm512_add_epi32(                                                                  \
            (a2v),                                                                                 \
            _mm512_madd_epi16(pairs_, _mm512_set1_epi16((int16_t)kb_act[(ri_idx)].x2[k_off + (r_idx)]))); \
    } while (0)
#endif

static inline void accum_tile_mul1_direct_avx512(const uint16_t *tile_u16, uint32_t k2,
                                                 bool safe_overread, size_t rcount,
                                                 const exl3_kblock_act *kb_act, uint32_t k_off,
                                                 int32_t *acc1_base, int32_t *acc2_base,
                                                 size_t acc_stride, uint32_t c_off) {
    const bool wide = k2 > 8U;
    __m512i v0, v1, v2 = _mm512_setzero_si512(), v3 = _mm512_setzero_si512();
    if (wide) {
        v0 = _mm512_loadu_si512((const void *)tile_u16);
        v1 = _mm512_loadu_si512((const void *)(tile_u16 + 32));
        const uint32_t extra = 4U * k2 - 32U;
        v2 = extra >= 16U ? _mm512_loadu_si512((const void *)(tile_u16 + 64))
                          : _mm512_maskz_loadu_epi32((__mmask16)((1U << extra) - 1U), tile_u16 + 64);
        if (extra > 16U) {
            v3 = _mm512_maskz_loadu_epi32((__mmask16)((1U << (extra - 16U)) - 1U), tile_u16 + 96);
        }
    } else if (k2 == 8U) {
        v0 = _mm512_loadu_si512((const void *)tile_u16);
        v1 = _mm512_loadu_si512((const void *)(tile_u16 + 32));
    } else if (safe_overread) {
        v0 = _mm512_loadu_si512((const void *)tile_u16);
        v1 = (k2 > 4U) ? _mm512_loadu_si512((const void *)(tile_u16 + 32)) : _mm512_setzero_si512();
    } else {
        alignas(64) uint32_t tmp[32];
        memset(tmp, 0, sizeof(tmp));
        memcpy(tmp, tile_u16, (size_t)(4U * k2) * sizeof(uint32_t));
        v0 = _mm512_load_si512((const void *)(tmp + 0));
        v1 = _mm512_load_si512((const void *)(tmp + 16));
    }

    const exl3_simd_k2_lut *lut = &g_exl3_lut[k2];
    const __m512i vmult = _mm512_set1_epi32((int32_t)EXL3_MUL1_MULT);
    const __m512i vmask16 = _mm512_set1_epi32(0xFFFF);
#if !defined(__AVX512VNNI__) && defined(__AVX512BW__)
    const __m512i vones = _mm512_set1_epi8(1);
#endif
    if (rcount == 8U) {
        __m512i a1_0 = _mm512_loadu_si512((const void *)(acc1_base + 0U * acc_stride + c_off));
        __m512i a2_0 = _mm512_loadu_si512((const void *)(acc2_base + 0U * acc_stride + c_off));
        __m512i a1_1 = _mm512_loadu_si512((const void *)(acc1_base + 1U * acc_stride + c_off));
        __m512i a2_1 = _mm512_loadu_si512((const void *)(acc2_base + 1U * acc_stride + c_off));
        __m512i a1_2 = _mm512_loadu_si512((const void *)(acc1_base + 2U * acc_stride + c_off));
        __m512i a2_2 = _mm512_loadu_si512((const void *)(acc2_base + 2U * acc_stride + c_off));
        __m512i a1_3 = _mm512_loadu_si512((const void *)(acc1_base + 3U * acc_stride + c_off));
        __m512i a2_3 = _mm512_loadu_si512((const void *)(acc2_base + 3U * acc_stride + c_off));
        __m512i a1_4 = _mm512_loadu_si512((const void *)(acc1_base + 4U * acc_stride + c_off));
        __m512i a2_4 = _mm512_loadu_si512((const void *)(acc2_base + 4U * acc_stride + c_off));
        __m512i a1_5 = _mm512_loadu_si512((const void *)(acc1_base + 5U * acc_stride + c_off));
        __m512i a2_5 = _mm512_loadu_si512((const void *)(acc2_base + 5U * acc_stride + c_off));
        __m512i a1_6 = _mm512_loadu_si512((const void *)(acc1_base + 6U * acc_stride + c_off));
        __m512i a2_6 = _mm512_loadu_si512((const void *)(acc2_base + 6U * acc_stride + c_off));
        __m512i a1_7 = _mm512_loadu_si512((const void *)(acc1_base + 7U * acc_stride + c_off));
        __m512i a2_7 = _mm512_loadu_si512((const void *)(acc2_base + 7U * acc_stride + c_off));
        for (uint32_t r = 0U; r < 16U; ++r) {
            EXL3_AVX512_UNPACK_P(r);
#if !defined(__AVX512VNNI__) && defined(__AVX512BW__)
            const __m512i pairs_ = _mm512_maddubs_epi16(p_, vones);
#endif
            EXL3_AVX512_ACCUM_ROW(a1_0, a2_0, 0U, r);
            EXL3_AVX512_ACCUM_ROW(a1_1, a2_1, 1U, r);
            EXL3_AVX512_ACCUM_ROW(a1_2, a2_2, 2U, r);
            EXL3_AVX512_ACCUM_ROW(a1_3, a2_3, 3U, r);
            EXL3_AVX512_ACCUM_ROW(a1_4, a2_4, 4U, r);
            EXL3_AVX512_ACCUM_ROW(a1_5, a2_5, 5U, r);
            EXL3_AVX512_ACCUM_ROW(a1_6, a2_6, 6U, r);
            EXL3_AVX512_ACCUM_ROW(a1_7, a2_7, 7U, r);
        }
        _mm512_storeu_si512((void *)(acc1_base + 0U * acc_stride + c_off), a1_0);
        _mm512_storeu_si512((void *)(acc2_base + 0U * acc_stride + c_off), a2_0);
        _mm512_storeu_si512((void *)(acc1_base + 1U * acc_stride + c_off), a1_1);
        _mm512_storeu_si512((void *)(acc2_base + 1U * acc_stride + c_off), a2_1);
        _mm512_storeu_si512((void *)(acc1_base + 2U * acc_stride + c_off), a1_2);
        _mm512_storeu_si512((void *)(acc2_base + 2U * acc_stride + c_off), a2_2);
        _mm512_storeu_si512((void *)(acc1_base + 3U * acc_stride + c_off), a1_3);
        _mm512_storeu_si512((void *)(acc2_base + 3U * acc_stride + c_off), a2_3);
        _mm512_storeu_si512((void *)(acc1_base + 4U * acc_stride + c_off), a1_4);
        _mm512_storeu_si512((void *)(acc2_base + 4U * acc_stride + c_off), a2_4);
        _mm512_storeu_si512((void *)(acc1_base + 5U * acc_stride + c_off), a1_5);
        _mm512_storeu_si512((void *)(acc2_base + 5U * acc_stride + c_off), a2_5);
        _mm512_storeu_si512((void *)(acc1_base + 6U * acc_stride + c_off), a1_6);
        _mm512_storeu_si512((void *)(acc2_base + 6U * acc_stride + c_off), a2_6);
        _mm512_storeu_si512((void *)(acc1_base + 7U * acc_stride + c_off), a1_7);
        _mm512_storeu_si512((void *)(acc2_base + 7U * acc_stride + c_off), a2_7);
        return;
    }
    if (rcount == 4U) {
        __m512i a1_0 = _mm512_loadu_si512((const void *)(acc1_base + 0U * acc_stride + c_off));
        __m512i a2_0 = _mm512_loadu_si512((const void *)(acc2_base + 0U * acc_stride + c_off));
        __m512i a1_1 = _mm512_loadu_si512((const void *)(acc1_base + 1U * acc_stride + c_off));
        __m512i a2_1 = _mm512_loadu_si512((const void *)(acc2_base + 1U * acc_stride + c_off));
        __m512i a1_2 = _mm512_loadu_si512((const void *)(acc1_base + 2U * acc_stride + c_off));
        __m512i a2_2 = _mm512_loadu_si512((const void *)(acc2_base + 2U * acc_stride + c_off));
        __m512i a1_3 = _mm512_loadu_si512((const void *)(acc1_base + 3U * acc_stride + c_off));
        __m512i a2_3 = _mm512_loadu_si512((const void *)(acc2_base + 3U * acc_stride + c_off));
        for (uint32_t r = 0U; r < 16U; ++r) {
            EXL3_AVX512_UNPACK_P(r);
#if !defined(__AVX512VNNI__) && defined(__AVX512BW__)
            const __m512i pairs_ = _mm512_maddubs_epi16(p_, vones);
#endif
            EXL3_AVX512_ACCUM_ROW(a1_0, a2_0, 0U, r);
            EXL3_AVX512_ACCUM_ROW(a1_1, a2_1, 1U, r);
            EXL3_AVX512_ACCUM_ROW(a1_2, a2_2, 2U, r);
            EXL3_AVX512_ACCUM_ROW(a1_3, a2_3, 3U, r);
        }
        _mm512_storeu_si512((void *)(acc1_base + 0U * acc_stride + c_off), a1_0);
        _mm512_storeu_si512((void *)(acc2_base + 0U * acc_stride + c_off), a2_0);
        _mm512_storeu_si512((void *)(acc1_base + 1U * acc_stride + c_off), a1_1);
        _mm512_storeu_si512((void *)(acc2_base + 1U * acc_stride + c_off), a2_1);
        _mm512_storeu_si512((void *)(acc1_base + 2U * acc_stride + c_off), a1_2);
        _mm512_storeu_si512((void *)(acc2_base + 2U * acc_stride + c_off), a2_2);
        _mm512_storeu_si512((void *)(acc1_base + 3U * acc_stride + c_off), a1_3);
        _mm512_storeu_si512((void *)(acc2_base + 3U * acc_stride + c_off), a2_3);
        return;
    }
    if (rcount == 1U) {
        __m512i a1_0 = _mm512_loadu_si512((const void *)(acc1_base + c_off));
        __m512i a2_0 = _mm512_loadu_si512((const void *)(acc2_base + c_off));
#if defined(__AVX512VNNI__)
        if (k2 == 6U) {
            /* At 3 bpw the four rows 2m, 2m+1, 2m+8, 2m+9 end three bits apart.
             * Their 25-bit window needs the preceding word even if the final
             * 16-bit state alone fits in the current word. */
            for (uint32_t m = 0U; m < 4U; ++m) {
                const uint32_t last = 2U * m + 9U;
                const __m512i ib = _mm512_load_si512(lut->idx_b[last]);
                /* Wrap the predecessor of word zero to the last of 24 words. */
                const __m512i ia = _mm512_mask_sub_epi32(
                    _mm512_set1_epi32(23), _mm512_test_epi32_mask(ib, ib), ib, _mm512_set1_epi32(1));
                const __m512i b = _mm512_permutex2var_epi32(v0, ib, v1);
                const __m512i a = _mm512_permutex2var_epi32(v0, ia, v1);
                const __m512i sr = _mm512_load_si512(lut->sh_r[last]);
                const __m512i sl = _mm512_load_si512(lut->sh_l[last]);
                const __m512i window =
                    _mm512_or_si512(_mm512_srlv_epi32(b, sr), _mm512_sllv_epi32(a, sl));
                for (uint32_t j = 0U; j < 4U; ++j) {
                    const uint32_t r = 2U * m + (j & 1U) + (j >> 1U) * 8U;
                    const __m512i st = _mm512_and_si512(_mm512_srli_epi32(window, 9U - j * 3U), vmask16);
                    const __m512i p_ = _mm512_mullo_epi32(st, vmult);
                    EXL3_AVX512_ACCUM_ROW(a1_0, a2_0, 0U, r);
                }
            }
            _mm512_storeu_si512((void *)(acc1_base + c_off), a1_0);
            _mm512_storeu_si512((void *)(acc2_base + c_off), a2_0);
            return;
        }
#endif
        for (uint32_t r = 0U; r < 16U; ++r) {
            EXL3_AVX512_UNPACK_P(r);
#if !defined(__AVX512VNNI__) && defined(__AVX512BW__)
            const __m512i pairs_ = _mm512_maddubs_epi16(p_, vones);
#endif
            EXL3_AVX512_ACCUM_ROW(a1_0, a2_0, 0U, r);
        }
        _mm512_storeu_si512((void *)(acc1_base + c_off), a1_0);
        _mm512_storeu_si512((void *)(acc2_base + c_off), a2_0);
        return;
    }

    /* Tail `rcount` in {2, 3, 5, 6, 7}: zero-spill scalar ZMMs up to 7. */
    __m512i a1_0 = _mm512_loadu_si512((const void *)(acc1_base + 0U * acc_stride + c_off));
    __m512i a2_0 = _mm512_loadu_si512((const void *)(acc2_base + 0U * acc_stride + c_off));
    __m512i a1_1 = _mm512_loadu_si512((const void *)(acc1_base + 1U * acc_stride + c_off));
    __m512i a2_1 = _mm512_loadu_si512((const void *)(acc2_base + 1U * acc_stride + c_off));
    __m512i a1_2 = (rcount > 2U) ? _mm512_loadu_si512((const void *)(acc1_base + 2U * acc_stride + c_off)) : _mm512_setzero_si512();
    __m512i a2_2 = (rcount > 2U) ? _mm512_loadu_si512((const void *)(acc2_base + 2U * acc_stride + c_off)) : _mm512_setzero_si512();
    __m512i a1_3 = (rcount > 3U) ? _mm512_loadu_si512((const void *)(acc1_base + 3U * acc_stride + c_off)) : _mm512_setzero_si512();
    __m512i a2_3 = (rcount > 3U) ? _mm512_loadu_si512((const void *)(acc2_base + 3U * acc_stride + c_off)) : _mm512_setzero_si512();
    __m512i a1_4 = (rcount > 4U) ? _mm512_loadu_si512((const void *)(acc1_base + 4U * acc_stride + c_off)) : _mm512_setzero_si512();
    __m512i a2_4 = (rcount > 4U) ? _mm512_loadu_si512((const void *)(acc2_base + 4U * acc_stride + c_off)) : _mm512_setzero_si512();
    __m512i a1_5 = (rcount > 5U) ? _mm512_loadu_si512((const void *)(acc1_base + 5U * acc_stride + c_off)) : _mm512_setzero_si512();
    __m512i a2_5 = (rcount > 5U) ? _mm512_loadu_si512((const void *)(acc2_base + 5U * acc_stride + c_off)) : _mm512_setzero_si512();
    __m512i a1_6 = (rcount > 6U) ? _mm512_loadu_si512((const void *)(acc1_base + 6U * acc_stride + c_off)) : _mm512_setzero_si512();
    __m512i a2_6 = (rcount > 6U) ? _mm512_loadu_si512((const void *)(acc2_base + 6U * acc_stride + c_off)) : _mm512_setzero_si512();
    for (uint32_t r = 0U; r < 16U; ++r) {
        EXL3_AVX512_UNPACK_P(r);
#if !defined(__AVX512VNNI__) && defined(__AVX512BW__)
        const __m512i pairs_ = _mm512_maddubs_epi16(p_, vones);
#endif
        EXL3_AVX512_ACCUM_ROW(a1_0, a2_0, 0U, r);
        EXL3_AVX512_ACCUM_ROW(a1_1, a2_1, 1U, r);
        if (rcount > 2U) { EXL3_AVX512_ACCUM_ROW(a1_2, a2_2, 2U, r); }
        if (rcount > 3U) { EXL3_AVX512_ACCUM_ROW(a1_3, a2_3, 3U, r); }
        if (rcount > 4U) { EXL3_AVX512_ACCUM_ROW(a1_4, a2_4, 4U, r); }
        if (rcount > 5U) { EXL3_AVX512_ACCUM_ROW(a1_5, a2_5, 5U, r); }
        if (rcount > 6U) { EXL3_AVX512_ACCUM_ROW(a1_6, a2_6, 6U, r); }
    }
    _mm512_storeu_si512((void *)(acc1_base + 0U * acc_stride + c_off), a1_0);
    _mm512_storeu_si512((void *)(acc2_base + 0U * acc_stride + c_off), a2_0);
    _mm512_storeu_si512((void *)(acc1_base + 1U * acc_stride + c_off), a1_1);
    _mm512_storeu_si512((void *)(acc2_base + 1U * acc_stride + c_off), a2_1);
    if (rcount > 2U) {
        _mm512_storeu_si512((void *)(acc1_base + 2U * acc_stride + c_off), a1_2);
        _mm512_storeu_si512((void *)(acc2_base + 2U * acc_stride + c_off), a2_2);
    }
    if (rcount > 3U) {
        _mm512_storeu_si512((void *)(acc1_base + 3U * acc_stride + c_off), a1_3);
        _mm512_storeu_si512((void *)(acc2_base + 3U * acc_stride + c_off), a2_3);
    }
    if (rcount > 4U) {
        _mm512_storeu_si512((void *)(acc1_base + 4U * acc_stride + c_off), a1_4);
        _mm512_storeu_si512((void *)(acc2_base + 4U * acc_stride + c_off), a2_4);
    }
    if (rcount > 5U) {
        _mm512_storeu_si512((void *)(acc1_base + 5U * acc_stride + c_off), a1_5);
        _mm512_storeu_si512((void *)(acc2_base + 5U * acc_stride + c_off), a2_5);
    }
    if (rcount > 6U) {
        _mm512_storeu_si512((void *)(acc1_base + 6U * acc_stride + c_off), a1_6);
        _mm512_storeu_si512((void *)(acc2_base + 6U * acc_stride + c_off), a2_6);
    }
}
#undef EXL3_AVX512_UNPACK_P
#undef EXL3_AVX512_ACCUM_ROW
#elif defined(__AVX2__)
static inline void avx2_mul1_step(__m256i st, __m256i vmult, __m256i vones, __m256i vx1,
                                  __m256i vx2, __m256i *a1, __m256i *a2) {
    const __m256i p = _mm256_mullo_epi32(st, vmult);
    const __m256i pairs = _mm256_maddubs_epi16(p, vones);
    *a1 = _mm256_add_epi32(*a1, _mm256_madd_epi16(pairs, vx1));
    *a2 = _mm256_add_epi32(*a2, _mm256_madd_epi16(pairs, vx2));
}

static inline void accum_tile_mul1_direct_avx2(const uint16_t *tile_u16, uint32_t k2,
                                               size_t rcount, const exl3_kblock_act *act, uint32_t k_off,
                                               int32_t *acc1, int32_t *acc2) {
    const __m256i vmult = _mm256_set1_epi32((int32_t)EXL3_MUL1_MULT);
    const __m256i vones = _mm256_set1_epi8(1);
    const __m256i vmask16 = _mm256_set1_epi32(0xFFFF);
    if (k2 > 8U) {
        /* The narrow four-state shift trick needs more than 32 bits for K >= 6.
         * Gather the two words of each state directly using the shared extraction LUT. */
        const exl3_simd_k2_lut *lut = &g_exl3_lut[k2];
        const int *base = (const int *)(const void *)tile_u16;
        for (uint32_t r = 0U; r < 16U; ++r) {
            for (uint32_t c = 0U; c < 16U; c += 8U) {
                const __m256i ia = _mm256_load_si256((const __m256i *)&lut->idx_a[r][c]);
                const __m256i ib = _mm256_load_si256((const __m256i *)&lut->idx_b[r][c]);
                const __m256i sl = _mm256_load_si256((const __m256i *)&lut->sh_l[r][c]);
                const __m256i sr = _mm256_load_si256((const __m256i *)&lut->sh_r[r][c]);
                const __m256i a = _mm256_sllv_epi32(_mm256_i32gather_epi32(base, ia, 4), sl);
                const __m256i b = _mm256_srlv_epi32(_mm256_i32gather_epi32(base, ib, 4), sr);
                const __m256i state = _mm256_and_si256(_mm256_or_si256(a, b), vmask16);
                const __m256i pairs = _mm256_maddubs_epi16(_mm256_mullo_epi32(state, vmult), vones);
                for (size_t t = 0U; t < rcount; ++t) {
                    const size_t off = t * 512U + c;
                    const __m256i x1 = _mm256_set1_epi16((int16_t)act[t].x1[k_off + r]);
                    const __m256i x2 = _mm256_set1_epi16((int16_t)act[t].x2[k_off + r]);
                    __m256i a1 = _mm256_loadu_si256((const __m256i *)(acc1 + off));
                    __m256i a2 = _mm256_loadu_si256((const __m256i *)(acc2 + off));
                    a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(pairs, x1));
                    a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(pairs, x2));
                    _mm256_storeu_si256((__m256i *)(acc1 + off), a1);
                    _mm256_storeu_si256((__m256i *)(acc2 + off), a2);
                }
            }
        }
        return;
    }

    const int8_t *x1 = act[0].x1 + k_off;
    const int8_t *x2 = act[0].x2 + k_off;
    __m256i a1_lo = _mm256_loadu_si256((const __m256i *)(const void *)(acc1 + 0));
    __m256i a1_hi = _mm256_loadu_si256((const __m256i *)(const void *)(acc1 + 8));
    __m256i a2_lo = _mm256_loadu_si256((const __m256i *)(const void *)(acc2 + 0));
    __m256i a2_hi = _mm256_loadu_si256((const __m256i *)(const void *)(acc2 + 8));

    if (k2 == 8U) {
        /* Zero-STLF, zero-gather 8x4 AVX2 register transpose for K=4.0 (32 u32 words exact). */
        const __m256i r0 = _mm256_loadu_si256((const __m256i *)(const void *)(tile_u16 + 0));
        const __m256i r1 = _mm256_loadu_si256((const __m256i *)(const void *)(tile_u16 + 16));
        const __m256i r2 = _mm256_loadu_si256((const __m256i *)(const void *)(tile_u16 + 32));
        const __m256i r3 = _mm256_loadu_si256((const __m256i *)(const void *)(tile_u16 + 48));

        const __m256i q0 = _mm256_permute2x128_si256(r0, r2, 0x20);
        const __m256i q1 = _mm256_permute2x128_si256(r0, r2, 0x31);
        const __m256i q2 = _mm256_permute2x128_si256(r1, r3, 0x20);
        const __m256i q3 = _mm256_permute2x128_si256(r1, r3, 0x31);

        const __m256i t0 = _mm256_unpacklo_epi32(q0, q1);
        const __m256i t1 = _mm256_unpackhi_epi32(q0, q1);
        const __m256i t2 = _mm256_unpacklo_epi32(q2, q3);
        const __m256i t3 = _mm256_unpackhi_epi32(q2, q3);

        const __m256i B[4] = {
            _mm256_unpacklo_epi64(t0, t2),
            _mm256_unpackhi_epi64(t0, t2),
            _mm256_unpacklo_epi64(t1, t3),
            _mm256_unpackhi_epi64(t1, t3),
        };
        const __m256i rot_idx = _mm256_setr_epi32(7, 0, 1, 2, 3, 4, 5, 6);
        const __m256i A[4] = {
            _mm256_permutevar8x32_epi32(B[3], rot_idx),
            B[0],
            B[1],
            B[2],
        };

        for (uint32_t m = 0U; m < 4U; ++m) {
            const uint32_t rr = m * 2U;
            const __m256i bm = B[m];
            const __m256i sm =
                _mm256_or_si256(_mm256_srli_epi32(bm, 20), _mm256_slli_epi32(A[m], 12));

            const __m256i vx1_0 = _mm256_set1_epi16((int16_t)x1[rr + 0U]);
            const __m256i vx2_0 = _mm256_set1_epi16((int16_t)x2[rr + 0U]);
            avx2_mul1_step(_mm256_and_si256(_mm256_srli_epi32(sm, 8), vmask16), vmult, vones, vx1_0,
                           vx2_0, &a1_lo, &a2_lo);
            avx2_mul1_step(_mm256_and_si256(_mm256_srli_epi32(bm, 12), vmask16), vmult, vones,
                           vx1_0, vx2_0, &a1_hi, &a2_hi);

            const __m256i vx1_1 = _mm256_set1_epi16((int16_t)x1[rr + 1U]);
            const __m256i vx2_1 = _mm256_set1_epi16((int16_t)x2[rr + 1U]);
            avx2_mul1_step(_mm256_and_si256(_mm256_srli_epi32(sm, 4), vmask16), vmult, vones, vx1_1,
                           vx2_1, &a1_lo, &a2_lo);
            avx2_mul1_step(_mm256_and_si256(_mm256_srli_epi32(bm, 8), vmask16), vmult, vones, vx1_1,
                           vx2_1, &a1_hi, &a2_hi);

            const __m256i vx1_8 = _mm256_set1_epi16((int16_t)x1[rr + 8U]);
            const __m256i vx2_8 = _mm256_set1_epi16((int16_t)x2[rr + 8U]);
            avx2_mul1_step(_mm256_and_si256(sm, vmask16), vmult, vones, vx1_8, vx2_8, &a1_lo,
                           &a2_lo);
            avx2_mul1_step(_mm256_and_si256(_mm256_srli_epi32(bm, 4), vmask16), vmult, vones, vx1_8,
                           vx2_8, &a1_hi, &a2_hi);

            const __m256i vx1_9 = _mm256_set1_epi16((int16_t)x1[rr + 9U]);
            const __m256i vx2_9 = _mm256_set1_epi16((int16_t)x2[rr + 9U]);
            avx2_mul1_step(_mm256_srli_epi32(bm, 16), vmult, vones, vx1_9, vx2_9, &a1_lo, &a2_lo);
            avx2_mul1_step(_mm256_and_si256(bm, vmask16), vmult, vones, vx1_9, vx2_9, &a1_hi,
                           &a2_hi);
        }
    } else if ((k2 & 1U) != 0U) {
        /* Zero-gather, zero-STLF group unpack for half-integer K in {1.5, 2.5, 3.5}:
         * 1 scalar 64-bit funnel shift per 4 rows -> pack 8 cols into __m256i -> 4 SIMD steps. */
        const uint32_t *wptr = (const uint32_t *)(const void *)tile_u16;
        const uint32_t words = 4U * k2;
        const uint32_t ka = k2 >> 1U;
        const uint32_t gspan = 18U + 3U * ka;
        const int s_a = (int)(ka + 1U);
        const int s_b = (int)(2U * ka + 1U);
        const int s_c = (int)(3U * ka + 2U);
        for (uint32_t m = 0U; m < 4U; ++m) {
            const uint32_t rr = m * 2U;
            uint32_t v3a[8], v7a[8];
            for (uint32_t c = 0U; c < 8U; ++c) {
                const uint32_t lane = c * 4U + m;
                const uint32_t e7 = (lane * 4U + 132U) * k2;
                const uint32_t e3 = e7 - 2U * k2;
                const uint32_t hi7 = (e7 - 1U) >> 5U;
                const uint32_t lo7 = (e7 - gspan) >> 5U;
                v7a[c] = fshift_r(wptr[wrap_word(hi7, words)], wptr[wrap_word(lo7, words)],
                                  ((hi7 + 1U) << 5U) - e7);
                const uint32_t hi3 = (e3 - 1U) >> 5U;
                const uint32_t lo3 = (e3 - gspan) >> 5U;
                v3a[c] = fshift_r(wptr[wrap_word(hi3, words)], wptr[wrap_word(lo3, words)],
                                  ((hi3 + 1U) << 5U) - e3);
            }
            const __m256i v3 = _mm256_setr_epi32((int)v3a[0], (int)v3a[1], (int)v3a[2], (int)v3a[3],
                                                 (int)v3a[4], (int)v3a[5], (int)v3a[6], (int)v3a[7]);
            const __m256i v7 = _mm256_setr_epi32((int)v7a[0], (int)v7a[1], (int)v7a[2], (int)v7a[3],
                                                 (int)v7a[4], (int)v7a[5], (int)v7a[6], (int)v7a[7]);

            const __m256i vx1_0 = _mm256_set1_epi16((int16_t)x1[rr + 0U]);
            const __m256i vx2_0 = _mm256_set1_epi16((int16_t)x2[rr + 0U]);
            avx2_mul1_step(_mm256_and_si256(_mm256_srli_epi32(v3, s_c), vmask16), vmult, vones,
                           vx1_0, vx2_0, &a1_lo, &a2_lo);
            avx2_mul1_step(_mm256_and_si256(_mm256_srli_epi32(v7, s_c), vmask16), vmult, vones,
                           vx1_0, vx2_0, &a1_hi, &a2_hi);

            const __m256i vx1_1 = _mm256_set1_epi16((int16_t)x1[rr + 1U]);
            const __m256i vx2_1 = _mm256_set1_epi16((int16_t)x2[rr + 1U]);
            avx2_mul1_step(_mm256_and_si256(_mm256_srli_epi32(v3, s_b), vmask16), vmult, vones,
                           vx1_1, vx2_1, &a1_lo, &a2_lo);
            avx2_mul1_step(_mm256_and_si256(_mm256_srli_epi32(v7, s_b), vmask16), vmult, vones,
                           vx1_1, vx2_1, &a1_hi, &a2_hi);

            const __m256i vx1_8 = _mm256_set1_epi16((int16_t)x1[rr + 8U]);
            const __m256i vx2_8 = _mm256_set1_epi16((int16_t)x2[rr + 8U]);
            avx2_mul1_step(_mm256_and_si256(_mm256_srli_epi32(v3, s_a), vmask16), vmult, vones,
                           vx1_8, vx2_8, &a1_lo, &a2_lo);
            avx2_mul1_step(_mm256_and_si256(_mm256_srli_epi32(v7, s_a), vmask16), vmult, vones,
                           vx1_8, vx2_8, &a1_hi, &a2_hi);

            const __m256i vx1_9 = _mm256_set1_epi16((int16_t)x1[rr + 9U]);
            const __m256i vx2_9 = _mm256_set1_epi16((int16_t)x2[rr + 9U]);
            avx2_mul1_step(_mm256_and_si256(v3, vmask16), vmult, vones, vx1_9, vx2_9, &a1_lo,
                           &a2_lo);
            avx2_mul1_step(_mm256_and_si256(v7, vmask16), vmult, vones, vx1_9, vx2_9, &a1_hi,
                           &a2_hi);
        }
    } else {
        /* Zero-gather, zero-STLF group unpack for integer K in {1.0, 2.0, 3.0}. */
        const uint32_t *wptr = (const uint32_t *)(const void *)tile_u16;
        const uint32_t words = 4U * k2;
        const uint32_t bits = k2 >> 1U;
        const int s1 = (int)bits;
        const int s2 = (int)(2U * bits);
        const int s3 = (int)(3U * bits);
        for (uint32_t m = 0U; m < 4U; ++m) {
            const uint32_t rr = m * 2U;
            uint32_t loa[8], hia[8];
            for (uint32_t c = 0U; c < 8U; ++c) {
                const uint32_t lane = c * 4U + m;
                const uint32_t b1 = (lane * 8U + 257U) * bits;
                const uint32_t b0 = b1 - 16U;
                const uint32_t b2 = b1 + 7U * bits;
                const uint32_t i0 = wrap_word(b0 >> 5U, words);
                const uint32_t i2_raw = (b2 - 1U) >> 5U;
                const uint32_t sh = ((i2_raw + 1U) << 5U) - b2;
                const uint32_t a = wptr[i0];
                const uint32_t b = wptr[wrap_word(i2_raw, words)];
                hia[c] = fshift_r(b, a, sh);
                loa[c] = (bits == 3U) ? fshift_r(b, a, sh + 12U) : (hia[c] >> (bits * 4U));
            }
            const __m256i vlo = _mm256_setr_epi32((int)loa[0], (int)loa[1], (int)loa[2], (int)loa[3],
                                                  (int)loa[4], (int)loa[5], (int)loa[6], (int)loa[7]);
            const __m256i vhi = _mm256_setr_epi32((int)hia[0], (int)hia[1], (int)hia[2], (int)hia[3],
                                                  (int)hia[4], (int)hia[5], (int)hia[6], (int)hia[7]);

            const __m256i vx1_0 = _mm256_set1_epi16((int16_t)x1[rr + 0U]);
            const __m256i vx2_0 = _mm256_set1_epi16((int16_t)x2[rr + 0U]);
            avx2_mul1_step(_mm256_and_si256(_mm256_srli_epi32(vlo, s3), vmask16), vmult, vones,
                           vx1_0, vx2_0, &a1_lo, &a2_lo);
            avx2_mul1_step(_mm256_and_si256(_mm256_srli_epi32(vhi, s3), vmask16), vmult, vones,
                           vx1_0, vx2_0, &a1_hi, &a2_hi);

            const __m256i vx1_1 = _mm256_set1_epi16((int16_t)x1[rr + 1U]);
            const __m256i vx2_1 = _mm256_set1_epi16((int16_t)x2[rr + 1U]);
            avx2_mul1_step(_mm256_and_si256(_mm256_srli_epi32(vlo, s2), vmask16), vmult, vones,
                           vx1_1, vx2_1, &a1_lo, &a2_lo);
            avx2_mul1_step(_mm256_and_si256(_mm256_srli_epi32(vhi, s2), vmask16), vmult, vones,
                           vx1_1, vx2_1, &a1_hi, &a2_hi);

            const __m256i vx1_8 = _mm256_set1_epi16((int16_t)x1[rr + 8U]);
            const __m256i vx2_8 = _mm256_set1_epi16((int16_t)x2[rr + 8U]);
            avx2_mul1_step(_mm256_and_si256(_mm256_srli_epi32(vlo, s1), vmask16), vmult, vones,
                           vx1_8, vx2_8, &a1_lo, &a2_lo);
            avx2_mul1_step(_mm256_and_si256(_mm256_srli_epi32(vhi, s1), vmask16), vmult, vones,
                           vx1_8, vx2_8, &a1_hi, &a2_hi);

            const __m256i vx1_9 = _mm256_set1_epi16((int16_t)x1[rr + 9U]);
            const __m256i vx2_9 = _mm256_set1_epi16((int16_t)x2[rr + 9U]);
            avx2_mul1_step(_mm256_and_si256(vlo, vmask16), vmult, vones, vx1_9, vx2_9, &a1_lo,
                           &a2_lo);
            avx2_mul1_step(_mm256_and_si256(vhi, vmask16), vmult, vones, vx1_9, vx2_9, &a1_hi,
                           &a2_hi);
        }
    }

    _mm256_storeu_si256((__m256i *)(void *)(acc1 + 0), a1_lo);
    _mm256_storeu_si256((__m256i *)(void *)(acc1 + 8), a1_hi);
    _mm256_storeu_si256((__m256i *)(void *)(acc2 + 0), a2_lo);
    _mm256_storeu_si256((__m256i *)(void *)(acc2 + 8), a2_hi);
}
#endif

/* Compute one contiguous range of 128-column output blocks `[nb_start .. nb_end)` for `rows`
 * input vectors (`rows <= 8` batch tile to reuse unpacked tile states on prefill!).
 * Streams in 512-column (4 x 128) N-chunks for decode (`rcount == 1`) and 256-column (2 x 128)
 * N-chunks for batched prefill (`rcount > 1`) so accumulators stay L1D-resident. */
static void exl3_linear_band_rows(const float *x, size_t r0, size_t rcount, uint32_t x_stride,
                                  const uint16_t *trellis, const uint16_t *suh_f16,
                                  const uint16_t *svh_f16, const float *bias_or_null, float *y,
                                  uint32_t y_stride, uint32_t in_dim, uint32_t out_dim, uint32_t k2,
                                  uint32_t cb, uint32_t nb_start, uint32_t nb_end) {
    const uint32_t tiles_n = out_dim / 16U;
    const uint32_t k_blocks = in_dim / 128U;
    const uint32_t total_tk = in_dim / 16U;
    const size_t tile_u16 = (size_t)exl3_tile_u16_count(k2);
    const bool use_mul1_i8 = (cb == EXL3_CB_MUL1);

#if defined(__AVX512F__)
    const bool use_direct_simd = use_mul1_i8;
    if (use_direct_simd) {
        exl3_ensure_simd_lut();
    }
#elif defined(__AVX2__)
    const bool use_direct_simd = use_mul1_i8 && (rcount == 1U || k2 > 8U);
    if (use_direct_simd && k2 > 8U) exl3_ensure_simd_lut();
#endif

    alignas(64) uint32_t st[16][16];
    alignas(64) float y_acc[8][512];
    alignas(64) int32_t acc1[8][512];
    alignas(64) int32_t acc2[8][512];
    exl3_kblock_act kb_act[8];
    const uint32_t nb_step = (rcount > 1U) ? 2U : 4U;

    for (uint32_t nb0 = nb_start; nb0 < nb_end; nb0 += nb_step) {
        const uint32_t nb_cnt = (nb_end - nb0 < nb_step) ? (nb_end - nb0) : nb_step;
        const uint32_t cols_chunk = nb_cnt * 128U;
        const uint32_t tiles_chunk = nb_cnt * 8U;
        const uint32_t n0 = nb0 * 128U;
        const uint32_t tn0 = nb0 * 8U;
        for (size_t ri = 0U; ri < rcount; ++ri) {
            memset(y_acc[ri], 0, (size_t)cols_chunk * sizeof(float));
        }

        for (uint32_t kb = 0U; kb < k_blocks; ++kb) {
            const uint32_t k0 = kb * 128U;
            const uint32_t tk0 = kb * 8U;
            for (size_t ri = 0U; ri < rcount; ++ri) {
                prepare_kblock_act(x + (r0 + ri) * (size_t)x_stride + (size_t)k0, suh_f16 + k0,
                                   use_mul1_i8, &kb_act[ri]);
                if (use_mul1_i8) {
                    memset(acc1[ri], 0, (size_t)cols_chunk * sizeof(int32_t));
                    memset(acc2[ri], 0, (size_t)cols_chunk * sizeof(int32_t));
                }
            }

            for (uint32_t sub_k = 0U; sub_k < 8U; ++sub_k) {
                const uint32_t tk = tk0 + sub_k;
                const uint32_t k_off = sub_k * 16U;
                const uint16_t *row_tiles =
                    trellis + ((size_t)tk * (size_t)tiles_n + (size_t)tn0) * tile_u16;
#if defined(__AVX512F__)
                if (use_direct_simd) {
                    if (rcount == 1U && kb_act[0].q1 == 0.0f) {
                        continue;
                    }
                    const bool not_last_row = (tk + 1U < total_tk);
                    for (uint32_t sub_n = 0U; sub_n < tiles_chunk; ++sub_n) {
                        const bool safe_over = not_last_row || (tn0 + sub_n + 1U < tiles_n);
                        accum_tile_mul1_direct_avx512(row_tiles + (size_t)sub_n * tile_u16, k2,
                                                      safe_over, rcount, kb_act, k_off, &acc1[0][0],
                                                      &acc2[0][0], 512U, sub_n * 16U);
                    }
                    continue;
                }
#elif defined(__AVX2__)
                if (use_direct_simd) {
                    if (rcount == 1U && kb_act[0].q1 == 0.0f) {
                        continue;
                    }
                    for (uint32_t sub_n = 0U; sub_n < tiles_chunk; ++sub_n) {
                        const uint32_t c_off = sub_n * 16U;
                        accum_tile_mul1_direct_avx2(row_tiles + (size_t)sub_n * tile_u16, k2,
                                                    rcount, kb_act, k_off,
                                                    acc1[0] + c_off, acc2[0] + c_off);
                    }
                    continue;
                }
#endif
                (void)total_tk;
                for (uint32_t sub_n = 0U; sub_n < tiles_chunk; ++sub_n) {
                    unpack_tile_states_16x16(row_tiles + (size_t)sub_n * tile_u16, k2, st);
                    const uint32_t c_off = sub_n * 16U;
                    if (use_mul1_i8) {
                        for (size_t ri = 0U; ri < rcount; ++ri) {
                            accum_tile_mul1_i8(st, kb_act[ri].x1 + k_off, kb_act[ri].x2 + k_off,
                                               acc1[ri] + c_off, acc2[ri] + c_off);
                        }
                    } else {
                        for (size_t ri = 0U; ri < rcount; ++ri) {
                            accum_tile_fp_f32(st, kb_act[ri].xh + k_off, cb, y_acc[ri] + c_off);
                        }
                    }
                }
            }

            if (use_mul1_i8) {
                for (size_t ri = 0U; ri < rcount; ++ri) {
                    const float q1 = kb_act[ri].q1;
                    const float q2 = kb_act[ri].q2;
                    if (q1 == 0.0f) {
                        continue;
                    }
                    const float suma = q1 * (float)kb_act[ri].sum1 + q2 * (float)kb_act[ri].sum2;
                    const float bias_k = EXL3_MUL1_UBIAS_F32 * suma;
                    const float s1 = EXL3_MUL1_K_INV_F32 * q1;
                    const float s2 = EXL3_MUL1_K_INV_F32 * q2;
                    for (uint32_t c = 0U; c < cols_chunk; ++c) {
                        y_acc[ri][c] +=
                            s1 * (float)acc1[ri][c] + s2 * (float)acc2[ri][c] + bias_k;
                    }
                }
            }
        }

        /* Epilogue: H_128 along each 128-col output block + svh + optional bias. */
        float sv_blk[512];
        for (uint32_t c = 0U; c < cols_chunk; ++c) {
            sv_blk[c] = velri_f16_to_f32(svh_f16[n0 + c]);
        }
        for (size_t ri = 0U; ri < rcount; ++ri) {
            exl3_cpu_had128(y_acc[ri], cols_chunk);
            float *dst = y + (r0 + ri) * (size_t)y_stride + (size_t)n0;
            if (bias_or_null) {
                const float *b = bias_or_null + n0;
                for (uint32_t c = 0U; c < cols_chunk; ++c) {
                    dst[c] = y_acc[ri][c] * sv_blk[c] + b[c];
                }
            } else {
                for (uint32_t c = 0U; c < cols_chunk; ++c) {
                    dst[c] = y_acc[ri][c] * sv_blk[c];
                }
            }
        }
    }
}

/* Split the grid of 8-row groups x 128-column blocks into contiguous runs.
 * A run never crosses a group, so gate/up own exactly the same output cells. */
typedef struct {
    size_t next, end;
    uint32_t blocks;
} exl3_cpu_bands;

static inline exl3_cpu_bands exl3_partition_bands(size_t rows, uint32_t out_dim,
                                                   size_t worker, size_t workers) {
    const uint32_t blocks = out_dim / 128U;
    const size_t total = ((rows - 1U) / 8U + 1U) * blocks;
    const size_t per = total / workers, extra = total % workers;
    const size_t start = worker * per + (worker < extra ? worker : extra);
    return (exl3_cpu_bands){start, start + per + (worker < extra), blocks};
}

static inline bool exl3_next_band(exl3_cpu_bands *bands, size_t *r0, uint32_t *nb_start,
                                   uint32_t *nb_end) {
    if (bands->next == bands->end) return false;
    *r0 = bands->next / bands->blocks * 8U;
    *nb_start = (uint32_t)(bands->next % bands->blocks);
    const size_t left = bands->end - bands->next;
    const uint32_t rest = bands->blocks - *nb_start;
    const uint32_t count = left < rest ? (uint32_t)left : rest;
    *nb_end = *nb_start + count;
    bands->next += count;
    return true;
}

void EXL3_FN(linear)(const float *x, size_t rows, uint32_t x_stride, const uint16_t *trellis,
                     const uint16_t *suh_f16, const uint16_t *svh_f16, const float *bias_or_null,
                     float *y, uint32_t y_stride, uint32_t in_dim, uint32_t out_dim, uint32_t k2,
                     uint32_t cb, size_t worker_id, size_t num_workers) {
    if (rows == 0U || in_dim == 0U || out_dim == 0U || num_workers == 0U) {
        return;
    }
    exl3_cpu_bands bands = exl3_partition_bands(rows, out_dim, worker_id, num_workers);
    size_t r0;
    uint32_t nb_start, nb_end;
    while (exl3_next_band(&bands, &r0, &nb_start, &nb_end)) {
        size_t rc = (rows - r0 < 8U) ? (rows - r0) : 8U;
        exl3_linear_band_rows(x, r0, rc, x_stride, trellis, suh_f16, svh_f16, bias_or_null, y,
                              y_stride, in_dim, out_dim, k2, cb, nb_start, nb_end);
    }
}

static inline float exl3_cpu_act_f32(float x, uint32_t flags) {
    if ((flags & EXL3_FLAG_ACT_SILU_GATED) != 0U) {
        return (x < -87.0f) ? 0.0f : (x / (1.0f + expf(-x)));
    }
    if (x <= -10.5f) return 0.0f;
    if (x >= 10.5f) return x;
    const float x3 = x * x * x;
    const float u = 0.7978845608f * (x + 0.044715f * x3);
    return 0.5f * x * (1.0f + tanhf(u));
}

static inline void prepare_kblock_act_maybe_gated(const float *x_blk, uint32_t in_dim,
                                                  const uint16_t *suh_blk, uint32_t act_flags,
                                                  bool quant_i8, exl3_kblock_act *out) {
    if (act_flags == 0U) {
        prepare_kblock_act(x_blk, suh_blk, quant_i8, out);
        return;
    }
    alignas(64) float tmp[128];
    const float *u_blk = x_blk + (size_t)in_dim;
    for (uint32_t i = 0U; i < 128U; ++i) {
        tmp[i] = exl3_cpu_act_f32(x_blk[i], act_flags) * u_blk[i];
    }
    prepare_kblock_act(tmp, suh_blk, quant_i8, out);
}

enum {
    EXL3_CPU_POST_STORE = 0U,
    EXL3_CPU_POST_ADD = 1U,
    EXL3_CPU_POST_ACT_SILU = 2U,
    EXL3_CPU_POST_ACT_GELU = 3U,
    EXL3_CPU_POST_MUL = 4U
};

/* Token-grouped batched expert GEMM for one `(expert, [nb_start..nb_end))` slab across up to
 * 8 routed `(t, r)` pairs at a time. Each expert's trellis is read ONCE per 8-token batch
 * (fitting in private L2 across subsequent 8-token batches of the same expert), slashing
 * prefill DDR5 traffic and tile-unpack cost by ~8-16x with 0 B heap allocations. */
static void exl3_moe_expert_batch_ex(const float *const x_ptrs[8], float *const y_ptrs[8],
                                     const float weights[8], size_t rcount, uint32_t post_mode,
                                     uint32_t in_act_flags, uint32_t y_col_bias,
                                     const float *bias_or_null, const uint16_t *trellis,
                                     const uint16_t *suh_f16, const uint16_t *svh_f16,
                                     uint32_t in_dim, uint32_t slab_dim, uint32_t k2, uint32_t cb,
                                     uint32_t nb_start, uint32_t nb_end) {
    const uint32_t tiles_n = slab_dim / 16U;
    const uint32_t k_blocks = in_dim / 128U;
    const uint32_t total_tk = in_dim / 16U;
    const size_t tile_u16 = (size_t)exl3_tile_u16_count(k2);
    const bool use_mul1_i8 = (cb == EXL3_CB_MUL1);

#if defined(__AVX512F__)
    const bool use_direct_simd = use_mul1_i8;
    if (use_direct_simd) {
        exl3_ensure_simd_lut();
    }
#elif defined(__AVX2__)
    const bool use_direct_simd = use_mul1_i8 && (rcount == 1U || k2 > 8U);
    if (use_direct_simd && k2 > 8U) exl3_ensure_simd_lut();
#endif

    alignas(64) uint32_t st[16][16];
    alignas(64) float y_acc[8][512];
    alignas(64) int32_t acc1[8][512];
    alignas(64) int32_t acc2[8][512];
    exl3_kblock_act kb_act[8];

    for (uint32_t nb0 = nb_start; nb0 < nb_end; nb0 += 4U) {
        const uint32_t nb_cnt = (nb_end - nb0 < 4U) ? (nb_end - nb0) : 4U;
        const uint32_t cols_chunk = nb_cnt * 128U;
        const uint32_t tiles_chunk = nb_cnt * 8U;
        const uint32_t n0 = nb0 * 128U;
        const uint32_t tn0 = nb0 * 8U;
        for (size_t ri = 0U; ri < rcount; ++ri) {
            memset(y_acc[ri], 0, (size_t)cols_chunk * sizeof(float));
        }

        for (uint32_t kb = 0U; kb < k_blocks; ++kb) {
            const uint32_t k0 = kb * 128U;
            const uint32_t tk0 = kb * 8U;
            for (size_t ri = 0U; ri < rcount; ++ri) {
                prepare_kblock_act_maybe_gated(x_ptrs[ri] + k0, in_dim, suh_f16 + k0, in_act_flags,
                                               use_mul1_i8, &kb_act[ri]);
                if (use_mul1_i8) {
                    memset(acc1[ri], 0, (size_t)cols_chunk * sizeof(int32_t));
                    memset(acc2[ri], 0, (size_t)cols_chunk * sizeof(int32_t));
                }
            }

            for (uint32_t sub_k = 0U; sub_k < 8U; ++sub_k) {
                const uint32_t tk = tk0 + sub_k;
                const uint32_t k_off = sub_k * 16U;
                const uint16_t *row_tiles =
                    trellis + ((size_t)tk * (size_t)tiles_n + (size_t)tn0) * tile_u16;
#if defined(__AVX512F__)
                if (use_direct_simd) {
                    if (rcount == 1U && kb_act[0].q1 == 0.0f) {
                        continue;
                    }
                    const bool not_last_row = (tk + 1U < total_tk);
                    for (uint32_t sub_n = 0U; sub_n < tiles_chunk; ++sub_n) {
                        const bool safe_over = not_last_row || (tn0 + sub_n + 1U < tiles_n);
                        accum_tile_mul1_direct_avx512(row_tiles + (size_t)sub_n * tile_u16, k2,
                                                      safe_over, rcount, kb_act, k_off, &acc1[0][0],
                                                      &acc2[0][0], 512U, sub_n * 16U);
                    }
                    continue;
                }
#elif defined(__AVX2__)
                if (use_direct_simd) {
                    if (rcount == 1U && kb_act[0].q1 == 0.0f) {
                        continue;
                    }
                    for (uint32_t sub_n = 0U; sub_n < tiles_chunk; ++sub_n) {
                        const uint32_t c_off = sub_n * 16U;
                        accum_tile_mul1_direct_avx2(row_tiles + (size_t)sub_n * tile_u16, k2,
                                                    rcount, kb_act, k_off,
                                                    acc1[0] + c_off, acc2[0] + c_off);
                    }
                    continue;
                }
#endif
                (void)total_tk;
                for (uint32_t sub_n = 0U; sub_n < tiles_chunk; ++sub_n) {
                    unpack_tile_states_16x16(row_tiles + (size_t)sub_n * tile_u16, k2, st);
                    const uint32_t c_off = sub_n * 16U;
                    if (use_mul1_i8) {
                        for (size_t ri = 0U; ri < rcount; ++ri) {
                            accum_tile_mul1_i8(st, kb_act[ri].x1 + k_off, kb_act[ri].x2 + k_off,
                                               acc1[ri] + c_off, acc2[ri] + c_off);
                        }
                    } else {
                        for (size_t ri = 0U; ri < rcount; ++ri) {
                            accum_tile_fp_f32(st, kb_act[ri].xh + k_off, cb, y_acc[ri] + c_off);
                        }
                    }
                }
            }

            if (use_mul1_i8) {
                for (size_t ri = 0U; ri < rcount; ++ri) {
                    const float q1 = kb_act[ri].q1;
                    const float q2 = kb_act[ri].q2;
                    if (q1 == 0.0f) {
                        continue;
                    }
                    const float suma = q1 * (float)kb_act[ri].sum1 + q2 * (float)kb_act[ri].sum2;
                    const float bias_k = EXL3_MUL1_UBIAS_F32 * suma;
                    const float s1 = EXL3_MUL1_K_INV_F32 * q1;
                    const float s2 = EXL3_MUL1_K_INV_F32 * q2;
                    for (uint32_t c = 0U; c < cols_chunk; ++c) {
                        y_acc[ri][c] +=
                            s1 * (float)acc1[ri][c] + s2 * (float)acc2[ri][c] + bias_k;
                    }
                }
            }
        }

        float sv_blk[512];
        for (uint32_t c = 0U; c < cols_chunk; ++c) {
            sv_blk[c] = velri_f16_to_f32(svh_f16[n0 + c]);
        }
        const uint32_t dst_col0 = n0 - y_col_bias;
        const float *b_blk = bias_or_null ? (bias_or_null + dst_col0) : nullptr;
        for (size_t ri = 0U; ri < rcount; ++ri) {
            exl3_cpu_had128(y_acc[ri], cols_chunk);
            float *dst = y_ptrs[ri] + dst_col0;
            const float w = weights[ri];
            if (post_mode == EXL3_CPU_POST_ADD) {
                if (w == 1.0f) {
                    for (uint32_t c = 0U; c < cols_chunk; ++c) {
                        dst[c] += y_acc[ri][c] * sv_blk[c];
                    }
                } else {
                    for (uint32_t c = 0U; c < cols_chunk; ++c) {
                        dst[c] += y_acc[ri][c] * sv_blk[c] * w;
                    }
                }
            } else if (post_mode == EXL3_CPU_POST_ACT_SILU || post_mode == EXL3_CPU_POST_ACT_GELU) {
                const uint32_t aflags = (post_mode == EXL3_CPU_POST_ACT_SILU)
                                            ? EXL3_FLAG_ACT_SILU_GATED
                                            : EXL3_FLAG_ACT_GELU_GATED;
                if (b_blk) {
                    for (uint32_t c = 0U; c < cols_chunk; ++c) {
                        dst[c] = exl3_cpu_act_f32(y_acc[ri][c] * sv_blk[c] + b_blk[c], aflags);
                    }
                } else {
                    for (uint32_t c = 0U; c < cols_chunk; ++c) {
                        dst[c] = exl3_cpu_act_f32(y_acc[ri][c] * sv_blk[c], aflags);
                    }
                }
            } else if (post_mode == EXL3_CPU_POST_MUL) {
                if (b_blk) {
                    for (uint32_t c = 0U; c < cols_chunk; ++c) {
                        dst[c] *= (y_acc[ri][c] * sv_blk[c] + b_blk[c]);
                    }
                } else {
                    for (uint32_t c = 0U; c < cols_chunk; ++c) {
                        dst[c] *= (y_acc[ri][c] * sv_blk[c]);
                    }
                }
            } else {
                if (w == 1.0f) {
                    for (uint32_t c = 0U; c < cols_chunk; ++c) {
                        dst[c] = y_acc[ri][c] * sv_blk[c];
                    }
                } else {
                    for (uint32_t c = 0U; c < cols_chunk; ++c) {
                        dst[c] = y_acc[ri][c] * sv_blk[c] * w;
                    }
                }
            }
        }
    }
}

static void exl3_moe_expert_batch(const float *const x_ptrs[8], float *const y_ptrs[8],
                                  const float weights[8], size_t rcount, bool accumulate_y,
                                  uint32_t in_act_flags, const uint16_t *trellis,
                                  const uint16_t *suh_f16, const uint16_t *svh_f16,
                                  uint32_t in_dim, uint32_t slab_dim, uint32_t k2, uint32_t cb,
                                  uint32_t nb_start, uint32_t nb_end) {
    exl3_moe_expert_batch_ex(x_ptrs, y_ptrs, weights, rcount,
                             accumulate_y ? EXL3_CPU_POST_ADD : EXL3_CPU_POST_STORE, in_act_flags,
                             0U, nullptr, trellis, suh_f16, svh_f16, in_dim, slab_dim, k2, cb,
                             nb_start, nb_end);
}

/* Token-grouped MoE prefill (`active_t >= 2`): groups `(t, r)` slots by expert ID in fixed-size
 * L1-resident stack CSR buffers (0 B heap allocs), reading each active expert ONCE per 8-token
 * batch across disjoint worker outputs (zero races, zero atomics). */
static void exl3_moe_prefill_grouped(const float *x, const int32_t *topk_ids,
                                     const float *topk_weights_or_null,
                                     const uint8_t *trellis_stack, const uint16_t *suh_stack,
                                     const uint16_t *svh_stack, const exl3_moe_expert_meta *meta,
                                     float *y, uint32_t active_t, uint32_t r_count,
                                     uint32_t num_experts, uint32_t in_dim, uint32_t out_dim,
                                     uint32_t x_t_stride, uint32_t x_r_stride, uint32_t idx_stride,
                                     uint32_t wt_stride, uint32_t y_t_stride, uint32_t y_r_stride,
                                     uint32_t flags, size_t worker_id, size_t num_workers) {
    const bool reduce_sum = (flags & EXL3_FLAG_REDUCE_SUM) != 0U;
    const bool x_is_3d = (flags & EXL3_FLAG_X_IS_3D) != 0U;
    const bool has_w = (flags & EXL3_FLAG_HAS_WEIGHTS) != 0U && topk_weights_or_null != nullptr;
    const bool fused_gu = (flags & EXL3_FLAG_FUSED_GU) != 0U;
    const uint32_t n_parts = fused_gu ? 2U : 1U;
    const uint32_t slab_dim = fused_gu ? (out_dim / 2U) : out_dim;
    const uint32_t slab_nb = slab_dim / 128U;
    const uint32_t n_blocks = out_dim / 128U;

    enum { kMaxPairs = 4096U, kExpBlk = 256U };
    uint32_t t_blk = kMaxPairs / r_count;
    if (t_blk == 0U) t_blk = 1U;
    if (t_blk > active_t) t_blk = active_t;

    uint16_t e_cnt[kExpBlk];
    uint16_t e_off[kExpBlk + 1U];
    uint16_t e_pairs[kMaxPairs];

    if (!reduce_sum) {
        /* 1. Zero-fill any invalid-expert outputs across workers. */
        const uint64_t total_tr = (uint64_t)active_t * (uint64_t)r_count;
        const uint64_t z0 = (total_tr * (uint64_t)worker_id) / num_workers;
        const uint64_t z1 = (total_tr * (uint64_t)(worker_id + 1U)) / num_workers;
        for (uint64_t tr = z0; tr < z1; ++tr) {
            const uint32_t t = (uint32_t)(tr / r_count);
            const uint32_t r = (uint32_t)(tr % r_count);
            const int32_t eid = topk_ids[(size_t)t * idx_stride + r];
            if (eid < 0 || (uint32_t)eid >= num_experts) {
                memset(y + (size_t)t * y_t_stride + (size_t)r * y_r_stride, 0,
                       (size_t)out_dim * sizeof(float));
            }
        }

        /* 2. Stream token chunks x expert blocks; weight-balance `(part, expert)` across workers. */
        for (uint32_t t0 = 0U; t0 < active_t; t0 += t_blk) {
            const uint32_t t_cnt = (active_t - t0 < t_blk) ? (active_t - t0) : t_blk;
            for (uint32_t e0 = 0U; e0 < num_experts; e0 += kExpBlk) {
                const uint32_t e_cnt_blk =
                    (num_experts - e0 < kExpBlk) ? (num_experts - e0) : kExpBlk;
                memset(e_cnt, 0, (size_t)e_cnt_blk * sizeof(uint16_t));
                for (uint32_t lt = 0U; lt < t_cnt; ++lt) {
                    const int32_t *id_row = topk_ids + (size_t)(t0 + lt) * idx_stride;
                    for (uint32_t r = 0U; r < r_count; ++r) {
                        const int32_t eid = id_row[r];
                        if (eid >= (int32_t)e0 && eid < (int32_t)(e0 + e_cnt_blk)) {
                            e_cnt[(uint32_t)eid - e0]++;
                        }
                    }
                }
                uint32_t sum = 0U;
                for (uint32_t le = 0U; le < e_cnt_blk; ++le) {
                    e_off[le] = (uint16_t)sum;
                    sum += e_cnt[le];
                }
                e_off[e_cnt_blk] = (uint16_t)sum;
                if (sum == 0U) {
                    continue;
                }
                /* Populate CSR pairs. */
                uint16_t cur[kExpBlk];
                memcpy(cur, e_off, (size_t)e_cnt_blk * sizeof(uint16_t));
                for (uint32_t lt = 0U; lt < t_cnt; ++lt) {
                    const int32_t *id_row = topk_ids + (size_t)(t0 + lt) * idx_stride;
                    for (uint32_t r = 0U; r < r_count; ++r) {
                        const int32_t eid = id_row[r];
                        if (eid >= (int32_t)e0 && eid < (int32_t)(e0 + e_cnt_blk)) {
                            e_pairs[cur[(uint32_t)eid - e0]++] = (uint16_t)(lt * r_count + r);
                        }
                    }
                }

                /* Partition total routed-pair work across workers at `(part, le)` boundaries
                 * (each `(part, le)` writes strictly disjoint `(t, r, part)` slices!). */
                const uint64_t total_w = (uint64_t)n_parts * (uint64_t)sum;
                const uint64_t w_lo = (total_w * (uint64_t)worker_id) / num_workers;
                const uint64_t w_hi = (total_w * (uint64_t)(worker_id + 1U)) / num_workers;
                uint64_t running = 0U;
                for (uint32_t part = 0U; part < n_parts; ++part) {
                    for (uint32_t le = 0U; le < e_cnt_blk; ++le) {
                        const uint32_t cnt = e_cnt[le];
                        if (cnt == 0U) {
                            continue;
                        }
                        const uint64_t mid = running + (uint64_t)cnt / 2U;
                        running += (uint64_t)cnt;
                        if (mid < w_lo || mid >= w_hi) {
                            continue;
                        }
                        const uint32_t eid = e0 + le;
                        const uint32_t p0 = e_off[le];
                        const size_t stack_idx = (size_t)part * (size_t)num_experts + (size_t)eid;
                        const exl3_moe_expert_meta *em = &meta[stack_idx];
                        const uint16_t *tr_ptr =
                            (const uint16_t *)(trellis_stack + em->trellis_byte_off);
                        const uint16_t *suh_ptr = suh_stack + stack_idx * (size_t)in_dim;
                        const uint16_t *svh_ptr = svh_stack + stack_idx * (size_t)slab_dim;
                        for (uint32_t b = 0U; b < cnt; b += 8U) {
                            const size_t rc = (cnt - b < 8U) ? (size_t)(cnt - b) : 8U;
                            const float *x_ptrs[8];
                            float *y_ptrs[8];
                            float w_arr[8];
                            for (size_t ri = 0U; ri < rc; ++ri) {
                                const uint32_t pair = e_pairs[p0 + b + ri];
                                const uint32_t lt = pair / r_count;
                                const uint32_t r = pair - lt * r_count;
                                const uint32_t t = t0 + lt;
                                x_ptrs[ri] = x_is_3d
                                                 ? (x + (size_t)t * x_t_stride + (size_t)r * x_r_stride)
                                                 : (x + (size_t)t * x_t_stride);
                                y_ptrs[ri] = y + (size_t)t * y_t_stride + (size_t)r * y_r_stride +
                                             (size_t)part * (size_t)slab_dim;
                                w_arr[ri] = has_w ? topk_weights_or_null[(size_t)t * wt_stride + r]
                                                  : 1.0f;
                            }
                            exl3_moe_expert_batch(x_ptrs, y_ptrs, w_arr, rc, false,
                                                  flags & EXL3_FLAG_ACT_GATED_MASK, tr_ptr, suh_ptr,
                                                  svh_ptr, in_dim, slab_dim, em->k2, em->cb, 0U,
                                                  slab_nb);
                        }
                    }
                }
            }
        }
        return;
    }

    /* Reduce-sum mode (`down_proj`): partition disjoint `(t_group, nb)` output slabs across
     * workers so EVERY active expert's trellis columns are read ONCE with zero races/atomics.
     * When `n_blocks >= num_workers` (e.g. 16 >= 15), `t_groups == 1` keeps all tokens grouped
     * together for maximum expert reuse; when `n_blocks < num_workers`, split tokens into
     * `ceil(num_workers / n_blocks)` groups so all workers stay saturated. */
    uint32_t t_groups = 1U;
    if ((size_t)n_blocks < num_workers) {
        t_groups = (uint32_t)((num_workers + (size_t)n_blocks - 1U) / (size_t)n_blocks);
        if (t_groups > active_t) t_groups = active_t;
    } else if (num_workers > 1U && ((size_t)n_blocks % num_workers) != 0U &&
               (size_t)n_blocks < 2U * num_workers && active_t >= 64U) {
        t_groups = 2U;
    }
    const uint64_t total_units = (uint64_t)t_groups * (uint64_t)n_blocks;
    const uint64_t u0 = (total_units * (uint64_t)worker_id) / num_workers;
    const uint64_t u1 = (total_units * (uint64_t)(worker_id + 1U)) / num_workers;

    for (uint64_t u = u0; u < u1;) {
        const uint32_t nb0 = (uint32_t)(u % n_blocks);
        const uint32_t tg = (uint32_t)(u / n_blocks);
        uint32_t nb1 = nb0 + 1U;
        while (u + (uint64_t)(nb1 - nb0) < u1 && nb1 < n_blocks) {
            nb1++;
        }
        const uint32_t gt0 = (uint32_t)(((uint64_t)active_t * (uint64_t)tg) / t_groups);
        const uint32_t gt1 = (uint32_t)(((uint64_t)active_t * (uint64_t)(tg + 1U)) / t_groups);
        const size_t col_bytes = (size_t)(nb1 - nb0) * 128U * sizeof(float);
        for (uint32_t t = gt0; t < gt1; ++t) {
            memset(y + (size_t)t * y_t_stride + (size_t)nb0 * 128U, 0, col_bytes);
        }

        for (uint32_t t0 = gt0; t0 < gt1; t0 += t_blk) {
            const uint32_t t_cnt = (gt1 - t0 < t_blk) ? (gt1 - t0) : t_blk;
            for (uint32_t e0 = 0U; e0 < num_experts; e0 += kExpBlk) {
                const uint32_t e_cnt_blk =
                    (num_experts - e0 < kExpBlk) ? (num_experts - e0) : kExpBlk;
                memset(e_cnt, 0, (size_t)e_cnt_blk * sizeof(uint16_t));
                for (uint32_t lt = 0U; lt < t_cnt; ++lt) {
                    const uint32_t t = t0 + lt;
                    const int32_t *id_row = topk_ids + (size_t)t * idx_stride;
                    for (uint32_t r = 0U; r < r_count; ++r) {
                        const int32_t eid = id_row[r];
                        if (eid >= (int32_t)e0 && eid < (int32_t)(e0 + e_cnt_blk)) {
                            if (has_w && topk_weights_or_null[(size_t)t * wt_stride + r] == 0.0f) {
                                continue;
                            }
                            e_cnt[(uint32_t)eid - e0]++;
                        }
                    }
                }
                uint32_t sum = 0U;
                for (uint32_t le = 0U; le < e_cnt_blk; ++le) {
                    e_off[le] = (uint16_t)sum;
                    sum += e_cnt[le];
                }
                e_off[e_cnt_blk] = (uint16_t)sum;
                if (sum == 0U) {
                    continue;
                }
                uint16_t cur[kExpBlk];
                memcpy(cur, e_off, (size_t)e_cnt_blk * sizeof(uint16_t));
                for (uint32_t lt = 0U; lt < t_cnt; ++lt) {
                    const uint32_t t = t0 + lt;
                    const int32_t *id_row = topk_ids + (size_t)t * idx_stride;
                    for (uint32_t r = 0U; r < r_count; ++r) {
                        const int32_t eid = id_row[r];
                        if (eid >= (int32_t)e0 && eid < (int32_t)(e0 + e_cnt_blk)) {
                            if (has_w && topk_weights_or_null[(size_t)t * wt_stride + r] == 0.0f) {
                                continue;
                            }
                            e_pairs[cur[(uint32_t)eid - e0]++] = (uint16_t)(lt * r_count + r);
                        }
                    }
                }

                for (uint32_t le = 0U; le < e_cnt_blk; ++le) {
                    const uint32_t cnt = e_cnt[le];
                    if (cnt == 0U) {
                        continue;
                    }
                    const uint32_t eid = e0 + le;
                    const exl3_moe_expert_meta *em = &meta[eid];
                    const uint16_t *tr_ptr =
                        (const uint16_t *)(trellis_stack + em->trellis_byte_off);
                    const uint16_t *suh_ptr = suh_stack + (size_t)eid * (size_t)in_dim;
                    const uint16_t *svh_ptr = svh_stack + (size_t)eid * (size_t)out_dim;
                    const uint32_t p0 = e_off[le];
                    for (uint32_t b = 0U; b < cnt; b += 8U) {
                        const size_t rc = (cnt - b < 8U) ? (size_t)(cnt - b) : 8U;
                        const float *x_ptrs[8];
                        float *y_ptrs[8];
                        float w_arr[8];
                        for (size_t ri = 0U; ri < rc; ++ri) {
                            const uint32_t pair = e_pairs[p0 + b + ri];
                            const uint32_t lt = pair / r_count;
                            const uint32_t r = pair - lt * r_count;
                            const uint32_t t = t0 + lt;
                            x_ptrs[ri] = x_is_3d
                                             ? (x + (size_t)t * x_t_stride + (size_t)r * x_r_stride)
                                             : (x + (size_t)t * x_t_stride);
                            y_ptrs[ri] = y + (size_t)t * y_t_stride;
                            w_arr[ri] =
                                has_w ? topk_weights_or_null[(size_t)t * wt_stride + r] : 1.0f;
                        }
                        exl3_moe_expert_batch(x_ptrs, y_ptrs, w_arr, rc, true,
                                              flags & EXL3_FLAG_ACT_GATED_MASK, tr_ptr, suh_ptr,
                                              svh_ptr, in_dim, out_dim, em->k2, em->cb, nb0, nb1);
                    }
                }
            }
        }
        u += (uint64_t)(nb1 - nb0);
    }
}

/* MoE routed linear kernel: projects `active_t * r_count` routed slots through `meta[expert]`. */
void EXL3_FN(moe)(const float *x, const int32_t *topk_ids, const float *topk_weights_or_null,
                  const uint8_t *trellis_stack, const uint16_t *suh_stack,
                  const uint16_t *svh_stack, const exl3_moe_expert_meta *meta, float *y,
                  uint32_t active_t, uint32_t r_count, uint32_t num_experts, uint32_t in_dim,
                  uint32_t out_dim, uint32_t x_t_stride, uint32_t x_r_stride, uint32_t idx_stride,
                  uint32_t wt_stride, uint32_t y_t_stride, uint32_t y_r_stride, uint32_t flags,
                  size_t worker_id, size_t num_workers) {
    if (active_t == 0U || r_count == 0U || num_workers == 0U) {
        return;
    }
    if (active_t >= 2U) {
        exl3_moe_prefill_grouped(x, topk_ids, topk_weights_or_null, trellis_stack, suh_stack,
                                 svh_stack, meta, y, active_t, r_count, num_experts, in_dim,
                                 out_dim, x_t_stride, x_r_stride, idx_stride, wt_stride, y_t_stride,
                                 y_r_stride, flags, worker_id, num_workers);
        return;
    }
    const bool reduce_sum = (flags & EXL3_FLAG_REDUCE_SUM) != 0U;
    const bool x_is_3d = (flags & EXL3_FLAG_X_IS_3D) != 0U;
    const bool has_w = (flags & EXL3_FLAG_HAS_WEIGHTS) != 0U && topk_weights_or_null != nullptr;
    const bool fused_gu = (flags & EXL3_FLAG_FUSED_GU) != 0U;
    const uint32_t n_parts = fused_gu ? 2U : 1U;
    const uint32_t slab_dim = fused_gu ? (out_dim / 2U) : out_dim;
    const uint32_t slab_nb = slab_dim / 128U;
    const uint32_t n_blocks = out_dim / 128U;

    if (!reduce_sum) {
        /* Single balanced partition across all `(t, r, part, nb)` units, coalescing consecutive
         * `nb` blocks of the same `(t, r, part)` into one `exl3_linear_band_rows` call so
         * `prepare_kblock_act` (H_128 + INT8 quant) is computed once per contiguous run. */
        const uint64_t total_units =
            (uint64_t)active_t * (uint64_t)r_count * (uint64_t)n_parts * (uint64_t)slab_nb;
        const uint64_t u0 = (total_units * (uint64_t)worker_id) / num_workers;
        const uint64_t u1 = (total_units * (uint64_t)(worker_id + 1U)) / num_workers;
        for (uint64_t u = u0; u < u1;) {
            const uint32_t nb0 = (uint32_t)(u % slab_nb);
            const uint64_t trp = u / slab_nb;
            const uint32_t part = (uint32_t)(trp % n_parts);
            const uint64_t tr = trp / n_parts;
            const uint32_t r = (uint32_t)(tr % r_count);
            const uint32_t t = (uint32_t)(tr / r_count);
            uint32_t nb1 = nb0 + 1U;
            while (u + (uint64_t)(nb1 - nb0) < u1 && nb1 < slab_nb) {
                nb1++;
            }
            const int32_t eid = topk_ids[(size_t)t * idx_stride + r];
            float *dst = y + (size_t)t * y_t_stride + (size_t)r * y_r_stride +
                         (size_t)part * (size_t)slab_dim;
            if (eid < 0 || (uint32_t)eid >= num_experts) {
                memset(dst + (size_t)nb0 * 128U, 0, (size_t)(nb1 - nb0) * 128U * sizeof(float));
                u += (uint64_t)(nb1 - nb0);
                continue;
            }
            const size_t stack_idx = (size_t)part * (size_t)num_experts + (size_t)(uint32_t)eid;
            const exl3_moe_expert_meta *em = &meta[stack_idx];
            const float *x_ptr = x_is_3d ? (x + (size_t)t * x_t_stride + (size_t)r * x_r_stride)
                                         : (x + (size_t)t * x_t_stride);
            const uint16_t *tr_ptr = (const uint16_t *)(trellis_stack + em->trellis_byte_off);
            const uint16_t *suh_ptr = suh_stack + stack_idx * (size_t)in_dim;
            const uint16_t *svh_ptr = svh_stack + stack_idx * (size_t)slab_dim;
            const uint32_t in_act_flags = flags & EXL3_FLAG_ACT_GATED_MASK;
            if (in_act_flags != 0U) {
                const float *x_arr[8] = {x_ptr};
                float *y_arr[8] = {dst};
                const float w_arr[8] = {
                    has_w ? topk_weights_or_null[(size_t)t * wt_stride + r] : 1.0f};
                exl3_moe_expert_batch(x_arr, y_arr, w_arr, 1U, false, in_act_flags, tr_ptr, suh_ptr,
                                      svh_ptr, in_dim, slab_dim, em->k2, em->cb, nb0, nb1);
            } else {
                exl3_linear_band_rows(x_ptr, 0U, 1U, in_dim, tr_ptr, suh_ptr, svh_ptr, nullptr, dst,
                                      slab_dim, in_dim, slab_dim, em->k2, em->cb, nb0, nb1);
                if (has_w) {
                    const float w = topk_weights_or_null[(size_t)t * wt_stride + r];
                    float *blk = dst + (size_t)nb0 * 128U;
                    const size_t cnt = (size_t)(nb1 - nb0) * 128U;
                    for (size_t c = 0U; c < cnt; ++c) {
                        blk[c] *= w;
                    }
                }
            }
            u += (uint64_t)(nb1 - nb0);
        }
        return;
    }

    /* Reduce-sum mode (T=1 decode): partition (t, nb) across workers, batching up to 4
     * consecutive `nb` blocks of the same `t`. */
    const uint64_t total_units = (uint64_t)active_t * (uint64_t)n_blocks;
    const uint64_t u0 = (total_units * (uint64_t)worker_id) / num_workers;
    const uint64_t u1 = (total_units * (uint64_t)(worker_id + 1U)) / num_workers;
    alignas(64) float acc_blk[512];
    alignas(64) float tmp_blk[512];

    for (uint64_t u = u0; u < u1;) {
        const uint32_t nb0 = (uint32_t)(u % n_blocks);
        const uint32_t t = (uint32_t)(u / n_blocks);
        uint32_t nb_cnt = 1U;
        while (nb_cnt < 4U && u + nb_cnt < u1 && nb0 + nb_cnt < n_blocks) {
            nb_cnt++;
        }
        const uint32_t cols_chunk = nb_cnt * 128U;
        const uint32_t tn0 = nb0 * 8U;
        const uint32_t tiles_chunk = nb_cnt * 8U;
        memset(acc_blk, 0, (size_t)cols_chunk * sizeof(float));
        for (uint32_t r = 0U; r < r_count; ++r) {
            const int32_t eid = topk_ids[(size_t)t * idx_stride + r];
            if (eid < 0 || (uint32_t)eid >= num_experts) {
                continue;
            }
            const float w = has_w ? topk_weights_or_null[(size_t)t * wt_stride + r] : 1.0f;
            if (w == 0.0f) {
                continue;
            }
            const exl3_moe_expert_meta *em = &meta[(uint32_t)eid];
            const float *x_ptr = x_is_3d ? (x + (size_t)t * x_t_stride + (size_t)r * x_r_stride)
                                         : (x + (size_t)t * x_t_stride);
            const uint16_t *tr_ptr = (const uint16_t *)(trellis_stack + em->trellis_byte_off);
            const uint16_t *suh_ptr = suh_stack + (size_t)(uint32_t)eid * in_dim;
            const uint16_t *svh_ptr = svh_stack + (size_t)(uint32_t)eid * out_dim;
            const uint32_t tiles_n = out_dim / 16U;
            const uint32_t k_blocks = in_dim / 128U;
            const uint32_t total_tk = in_dim / 16U;
            const size_t tile_u16 = (size_t)exl3_tile_u16_count(em->k2);
            const bool use_mul1_i8 = (em->cb == EXL3_CB_MUL1);
            alignas(64) uint32_t st[16][16];
            alignas(64) int32_t acc1[512];
            alignas(64) int32_t acc2[512];
            exl3_kblock_act kb_act;
#if defined(__AVX512F__)
            const bool use_direct_moe = use_mul1_i8;
            if (use_direct_moe) {
                exl3_ensure_simd_lut();
            }
#elif defined(__AVX2__)
            const bool use_direct_moe = use_mul1_i8;
            if (use_direct_moe && em->k2 > 8U) exl3_ensure_simd_lut();
#endif
            memset(tmp_blk, 0, (size_t)cols_chunk * sizeof(float));
            const uint32_t in_act_flags = flags & EXL3_FLAG_ACT_GATED_MASK;
            for (uint32_t kb = 0U; kb < k_blocks; ++kb) {
                const uint32_t k0 = kb * 128U;
                const uint32_t tk0 = kb * 8U;
                prepare_kblock_act_maybe_gated(x_ptr + k0, in_dim, suh_ptr + k0, in_act_flags,
                                               use_mul1_i8, &kb_act);
                if (use_mul1_i8) {
                    if (kb_act.q1 == 0.0f) {
                        continue;
                    }
                    memset(acc1, 0, (size_t)cols_chunk * sizeof(int32_t));
                    memset(acc2, 0, (size_t)cols_chunk * sizeof(int32_t));
                }
                for (uint32_t sub_k = 0U; sub_k < 8U; ++sub_k) {
                    const uint32_t tk = tk0 + sub_k;
                    const uint32_t k_off = sub_k * 16U;
                    const uint16_t *row_tiles =
                        tr_ptr + ((size_t)tk * (size_t)tiles_n + (size_t)tn0) * tile_u16;
#if defined(__AVX512F__)
                    if (use_direct_moe) {
                        const bool not_last_row = (tk + 1U < total_tk);
                        for (uint32_t sub_n = 0U; sub_n < tiles_chunk; ++sub_n) {
                            const bool safe_over =
                                not_last_row || (tn0 + sub_n + 1U < tiles_n);
                            accum_tile_mul1_direct_avx512(row_tiles + (size_t)sub_n * tile_u16,
                                                          em->k2, safe_over, 1U, &kb_act, k_off,
                                                          acc1, acc2, 512U, sub_n * 16U);
                        }
                        continue;
                    }
#elif defined(__AVX2__)
                    if (use_direct_moe) {
                        for (uint32_t sub_n = 0U; sub_n < tiles_chunk; ++sub_n) {
                            accum_tile_mul1_direct_avx2(row_tiles + (size_t)sub_n * tile_u16, em->k2,
                                                        1U, &kb_act, k_off,
                                                        acc1 + sub_n * 16U, acc2 + sub_n * 16U);
                        }
                        continue;
                    }
#endif
                    (void)total_tk;
                    for (uint32_t sub_n = 0U; sub_n < tiles_chunk; ++sub_n) {
                        unpack_tile_states_16x16(row_tiles + (size_t)sub_n * tile_u16, em->k2, st);
                        const uint32_t c_off = sub_n * 16U;
                        if (use_mul1_i8) {
                            accum_tile_mul1_i8(st, kb_act.x1 + k_off, kb_act.x2 + k_off,
                                               acc1 + c_off, acc2 + c_off);
                        } else {
                            accum_tile_fp_f32(st, kb_act.xh + k_off, em->cb, tmp_blk + c_off);
                        }
                    }
                }
                if (use_mul1_i8) {
                    const float suma =
                        kb_act.q1 * (float)kb_act.sum1 + kb_act.q2 * (float)kb_act.sum2;
                    const float bias_k = EXL3_MUL1_UBIAS_F32 * suma;
                    const float s1 = EXL3_MUL1_K_INV_F32 * kb_act.q1;
                    const float s2 = EXL3_MUL1_K_INV_F32 * kb_act.q2;
                    for (uint32_t c = 0U; c < cols_chunk; ++c) {
                        tmp_blk[c] += s1 * (float)acc1[c] + s2 * (float)acc2[c] + bias_k;
                    }
                }
            }
            exl3_cpu_had128(tmp_blk, cols_chunk);
            const uint16_t *sv_ptr = svh_ptr + (size_t)nb0 * 128U;
            for (uint32_t c = 0U; c < cols_chunk; ++c) {
                acc_blk[c] += tmp_blk[c] * velri_f16_to_f32(sv_ptr[c]) * w;
            }
        }
        memcpy(y + (size_t)t * y_t_stride + (size_t)nb0 * 128U, acc_blk,
               (size_t)cols_chunk * sizeof(float));
        u += nb_cnt;
    }
}

void EXL3_FN(gated_linear)(const float *x, size_t rows, uint32_t x_stride, const uint16_t *tr_gate,
                           const uint16_t *tr_up, const uint16_t *scales_gu,
                           const float *bias_gate_or_null, const float *bias_up_or_null, float *y,
                           uint32_t y_stride, uint32_t in_dim, uint32_t out_dim, uint32_t k2_gate,
                           uint32_t cb_gate, uint32_t k2_up, uint32_t cb_up, uint32_t flags,
                           size_t worker_id, size_t num_workers) {
    if (rows == 0U || in_dim == 0U || out_dim == 0U || num_workers == 0U) {
        return;
    }
    exl3_cpu_bands bands = exl3_partition_bands(rows, out_dim, worker_id, num_workers);
    size_t r0;
    uint32_t nb_start, nb_end;
    const uint16_t *suh_g = scales_gu;
    const uint16_t *suh_u = scales_gu + (size_t)in_dim;
    const uint16_t *svh_g = scales_gu + 2U * (size_t)in_dim;
    const uint16_t *svh_u = svh_g + (size_t)out_dim;
    const uint32_t act_mode = ((flags & EXL3_FLAG_ACT_SILU_GATED) != 0U) ? EXL3_CPU_POST_ACT_SILU
                                                                         : EXL3_CPU_POST_ACT_GELU;
    const float ones[8] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    while (exl3_next_band(&bands, &r0, &nb_start, &nb_end)) {
        const size_t rc = (rows - r0 < 8U) ? (rows - r0) : 8U;
        const float *x_ptrs[8];
        float *y_ptrs[8];
        for (size_t ri = 0U; ri < rc; ++ri) {
            x_ptrs[ri] = x + (r0 + ri) * (size_t)x_stride;
            y_ptrs[ri] = y + (r0 + ri) * (size_t)y_stride;
        }
        exl3_moe_expert_batch_ex(x_ptrs, y_ptrs, ones, rc, act_mode, 0U, 0U, bias_gate_or_null,
                                 tr_gate, suh_g, svh_g, in_dim, out_dim, k2_gate, cb_gate, nb_start,
                                 nb_end);
        exl3_moe_expert_batch_ex(x_ptrs, y_ptrs, ones, rc, EXL3_CPU_POST_MUL, 0U, 0U,
                                 bias_up_or_null, tr_up, suh_u, svh_u, in_dim, out_dim, k2_up,
                                 cb_up, nb_start, nb_end);
    }
}

#if VELRI_EXL3_IS_BASE

#if __has_include(<velri_lib/backend_cpu_ext.h>)
#include <velri_lib/backend_cpu_ext.h>
#endif

void velri_exl3_cpu_linear_dispatch(uint32_t host_isa_mask, const float *x, size_t rows,
                                    uint32_t x_stride, const uint16_t *trellis,
                                    const uint16_t *suh_f16, const uint16_t *svh_f16,
                                    const float *bias_or_null, float *y, uint32_t y_stride,
                                    uint32_t in_dim, uint32_t out_dim, uint32_t k2, uint32_t cb,
                                    size_t worker_id, size_t num_workers) {
#if VELRI_EXL3_X86_VARIANTS && defined(VELRI_EXT_ABI_HOST_V1)
    if ((host_isa_mask & VELRI_EXT_HOST_ISA_AVX512_VNNI) != 0U) {
        velri_exl3_avx512vnni_linear(x, rows, x_stride, trellis, suh_f16, svh_f16, bias_or_null, y,
                                     y_stride, in_dim, out_dim, k2, cb, worker_id, num_workers);
        return;
    }
    if ((host_isa_mask & VELRI_EXT_HOST_ISA_AVX512) != 0U) {
        velri_exl3_avx512_linear(x, rows, x_stride, trellis, suh_f16, svh_f16, bias_or_null, y,
                                 y_stride, in_dim, out_dim, k2, cb, worker_id, num_workers);
        return;
    }
    if ((host_isa_mask & VELRI_EXT_HOST_ISA_AVX2) != 0U) {
        velri_exl3_avx2_linear(x, rows, x_stride, trellis, suh_f16, svh_f16, bias_or_null, y,
                               y_stride, in_dim, out_dim, k2, cb, worker_id, num_workers);
        return;
    }
#else
    (void)host_isa_mask;
#endif
    velri_exl3_base_linear(x, rows, x_stride, trellis, suh_f16, svh_f16, bias_or_null, y, y_stride,
                           in_dim, out_dim, k2, cb, worker_id, num_workers);
}

void velri_exl3_cpu_moe_dispatch(uint32_t host_isa_mask, const float *x, const int32_t *topk_ids,
                                 const float *topk_weights_or_null, const uint8_t *trellis_stack,
                                 const uint16_t *suh_stack, const uint16_t *svh_stack,
                                 const exl3_moe_expert_meta *meta, float *y, uint32_t active_t,
                                 uint32_t r_count, uint32_t num_experts, uint32_t in_dim,
                                 uint32_t out_dim, uint32_t x_t_stride, uint32_t x_r_stride,
                                 uint32_t idx_stride, uint32_t wt_stride, uint32_t y_t_stride,
                                 uint32_t y_r_stride, uint32_t flags, size_t worker_id,
                                 size_t num_workers) {
#if VELRI_EXL3_X86_VARIANTS && defined(VELRI_EXT_ABI_HOST_V1)
    if ((host_isa_mask & VELRI_EXT_HOST_ISA_AVX512_VNNI) != 0U) {
        velri_exl3_avx512vnni_moe(x, topk_ids, topk_weights_or_null, trellis_stack, suh_stack,
                                  svh_stack, meta, y, active_t, r_count, num_experts, in_dim,
                                  out_dim, x_t_stride, x_r_stride, idx_stride, wt_stride,
                                  y_t_stride, y_r_stride, flags, worker_id, num_workers);
        return;
    }
    if ((host_isa_mask & VELRI_EXT_HOST_ISA_AVX512) != 0U) {
        velri_exl3_avx512_moe(x, topk_ids, topk_weights_or_null, trellis_stack, suh_stack,
                              svh_stack, meta, y, active_t, r_count, num_experts, in_dim, out_dim,
                              x_t_stride, x_r_stride, idx_stride, wt_stride, y_t_stride, y_r_stride,
                              flags, worker_id, num_workers);
        return;
    }
    if ((host_isa_mask & VELRI_EXT_HOST_ISA_AVX2) != 0U) {
        velri_exl3_avx2_moe(x, topk_ids, topk_weights_or_null, trellis_stack, suh_stack, svh_stack,
                            meta, y, active_t, r_count, num_experts, in_dim, out_dim, x_t_stride,
                            x_r_stride, idx_stride, wt_stride, y_t_stride, y_r_stride, flags,
                            worker_id, num_workers);
        return;
    }
#else
    (void)host_isa_mask;
#endif
    velri_exl3_base_moe(x, topk_ids, topk_weights_or_null, trellis_stack, suh_stack, svh_stack,
                        meta, y, active_t, r_count, num_experts, in_dim, out_dim, x_t_stride,
                        x_r_stride, idx_stride, wt_stride, y_t_stride, y_r_stride, flags, worker_id,
                        num_workers);
}

void velri_exl3_cpu_gated_linear_dispatch(uint32_t host_isa_mask, const float *x, size_t rows,
                                          uint32_t x_stride, const uint16_t *tr_gate,
                                          const uint16_t *tr_up, const uint16_t *scales_gu,
                                          const float *bias_gate_or_null,
                                          const float *bias_up_or_null, float *y, uint32_t y_stride,
                                          uint32_t in_dim, uint32_t out_dim, uint32_t k2_gate,
                                          uint32_t cb_gate, uint32_t k2_up, uint32_t cb_up,
                                          uint32_t flags, size_t worker_id, size_t num_workers) {
#if VELRI_EXL3_X86_VARIANTS && defined(VELRI_EXT_ABI_HOST_V1)
    if ((host_isa_mask & VELRI_EXT_HOST_ISA_AVX512_VNNI) != 0U) {
        velri_exl3_avx512vnni_gated_linear(x, rows, x_stride, tr_gate, tr_up, scales_gu,
                                           bias_gate_or_null, bias_up_or_null, y, y_stride, in_dim,
                                           out_dim, k2_gate, cb_gate, k2_up, cb_up, flags,
                                           worker_id, num_workers);
        return;
    }
    if ((host_isa_mask & VELRI_EXT_HOST_ISA_AVX512) != 0U) {
        velri_exl3_avx512_gated_linear(x, rows, x_stride, tr_gate, tr_up, scales_gu,
                                       bias_gate_or_null, bias_up_or_null, y, y_stride, in_dim,
                                       out_dim, k2_gate, cb_gate, k2_up, cb_up, flags, worker_id,
                                       num_workers);
        return;
    }
    if ((host_isa_mask & VELRI_EXT_HOST_ISA_AVX2) != 0U) {
        velri_exl3_avx2_gated_linear(x, rows, x_stride, tr_gate, tr_up, scales_gu,
                                     bias_gate_or_null, bias_up_or_null, y, y_stride, in_dim,
                                     out_dim, k2_gate, cb_gate, k2_up, cb_up, flags, worker_id,
                                     num_workers);
        return;
    }
#else
    (void)host_isa_mask;
#endif
    velri_exl3_base_gated_linear(x, rows, x_stride, tr_gate, tr_up, scales_gu, bias_gate_or_null,
                                 bias_up_or_null, y, y_stride, in_dim, out_dim, k2_gate, cb_gate,
                                 k2_up, cb_up, flags, worker_id, num_workers);
}

#endif /* VELRI_EXL3_IS_BASE */
