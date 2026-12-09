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

    /* General integer K in {1, 2, 5, 6, 7, 8}. */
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
            w[j] = fshift_r(wbuf[i1 % words], wbuf[i0 % words], s0) & 0xFFFFU;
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

static inline void prepare_kblock_act(const float *x_blk, const uint16_t *suh_blk, bool quant_i8,
                                      exl3_kblock_act *out) {
    for (uint32_t i = 0U; i < 128U; ++i) {
        out->xh[i] = x_blk[i] * velri_f16_to_f32(suh_blk[i]);
    }
    exl3_had128_inplace_f32(out->xh, 128U);
    if (!quant_i8) {
        out->q1 = 0.0f;
        out->q2 = 0.0f;
        out->sum1 = 0;
        out->sum2 = 0;
        return;
    }
    float amax = 0.0f;
    for (uint32_t i = 0U; i < 128U; ++i) {
        float a = fabsf(out->xh[i]);
        if (a > amax) {
            amax = a;
        }
    }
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

/* Precomputed per-(k2, row) SIMD extraction tables for all `k2 <= 8` (`K = 1.0..4.0`).
 * Every 16-bit trellis state in a tile of `<= 32` uint32 words is extracted as:
 *   `((w[idx_b] >> sh_r) | (w[idx_a] << sh_l)) & 0xFFFFu`
 * where on x86 AVX2/AVX-512 `sh_l = 32 - sh_r` shifts out to 0 when `sh_r == 0`. */
#if defined(__AVX512F__)
typedef struct {
    alignas(64) uint32_t idx_a[16][16];
    alignas(64) uint32_t idx_b[16][16];
    alignas(64) uint32_t sh_r[16][16];
    alignas(64) uint32_t sh_l[16][16];
} exl3_simd_k2_lut;

alignas(64) static exl3_simd_k2_lut g_exl3_lut[9];
static atomic_int g_exl3_lut_state = 0; /* 0 = uninit, 1 = initing, 2 = ready */

static void exl3_ensure_simd_lut(void) {
    if (atomic_load_explicit(&g_exl3_lut_state, memory_order_acquire) == 2) {
        return;
    }
    int expected = 0;
    if (atomic_compare_exchange_strong_explicit(&g_exl3_lut_state, &expected, 1,
                                                memory_order_acq_rel, memory_order_acquire)) {
        for (uint32_t k2 = 2U; k2 <= 8U; ++k2) {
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

/* Direct register-only `mul1` tile unpack + accumulate for `k2 <= 8` (`K = 1.0..4.0`).
 * Eliminates the `st[16][16]` scatter/gather STLF stall completely! */
#if defined(__AVX512F__)
static inline void accum_tile_mul1_direct_avx512(const uint16_t *tile_u16, uint32_t k2,
                                                 bool safe_overread, size_t rcount,
                                                 const exl3_kblock_act kb_act[4], uint32_t k_off,
                                                 int32_t acc1[4][512], int32_t acc2[4][512],
                                                 uint32_t c_off) {
    __m512i v0, v1;
    if (k2 == 8U) {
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
    if (rcount == 1U) {
        const int8_t *x1 = kb_act[0].x1 + k_off;
        const int8_t *x2 = kb_act[0].x2 + k_off;
        __m512i a1 = _mm512_loadu_si512((const void *)(acc1[0] + c_off));
        __m512i a2 = _mm512_loadu_si512((const void *)(acc2[0] + c_off));
        for (uint32_t r = 0U; r < 16U; ++r) {
            const __m512i ib = _mm512_load_si512((const void *)lut->idx_b[r]);
            const __m512i ia = _mm512_load_si512((const void *)lut->idx_a[r]);
            const __m512i sr = _mm512_load_si512((const void *)lut->sh_r[r]);
            const __m512i sl = _mm512_load_si512((const void *)lut->sh_l[r]);
            const __m512i wb = _mm512_permutex2var_epi32(v0, ib, v1);
            const __m512i wa = _mm512_permutex2var_epi32(v0, ia, v1);
            const __m512i st = _mm512_and_si512(
                _mm512_or_si512(_mm512_srlv_epi32(wb, sr), _mm512_sllv_epi32(wa, sl)), vmask16);
            const __m512i p = _mm512_mullo_epi32(st, vmult);
#if defined(__AVX512VNNI__)
            a1 = _mm512_dpbusd_epi32(a1, p, _mm512_set1_epi8(x1[r]));
            a2 = _mm512_dpbusd_epi32(a2, p, _mm512_set1_epi8(x2[r]));
#elif defined(__AVX512BW__)
            const __m512i pairs = _mm512_maddubs_epi16(p, vones);
            a1 = _mm512_add_epi32(a1, _mm512_madd_epi16(pairs, _mm512_set1_epi16((int16_t)x1[r])));
            a2 = _mm512_add_epi32(a2, _mm512_madd_epi16(pairs, _mm512_set1_epi16((int16_t)x2[r])));
#endif
        }
        _mm512_storeu_si512((void *)(acc1[0] + c_off), a1);
        _mm512_storeu_si512((void *)(acc2[0] + c_off), a2);
        return;
    }

    __m512i a1[4], a2[4];
    for (size_t ri = 0U; ri < rcount; ++ri) {
        a1[ri] = _mm512_loadu_si512((const void *)(acc1[ri] + c_off));
        a2[ri] = _mm512_loadu_si512((const void *)(acc2[ri] + c_off));
    }
    for (uint32_t r = 0U; r < 16U; ++r) {
        const __m512i ib = _mm512_load_si512((const void *)lut->idx_b[r]);
        const __m512i ia = _mm512_load_si512((const void *)lut->idx_a[r]);
        const __m512i sr = _mm512_load_si512((const void *)lut->sh_r[r]);
        const __m512i sl = _mm512_load_si512((const void *)lut->sh_l[r]);
        const __m512i wb = _mm512_permutex2var_epi32(v0, ib, v1);
        const __m512i wa = _mm512_permutex2var_epi32(v0, ia, v1);
        const __m512i st = _mm512_and_si512(
            _mm512_or_si512(_mm512_srlv_epi32(wb, sr), _mm512_sllv_epi32(wa, sl)), vmask16);
        const __m512i p = _mm512_mullo_epi32(st, vmult);
#if !defined(__AVX512VNNI__) && defined(__AVX512BW__)
        const __m512i pairs = _mm512_maddubs_epi16(p, vones);
#endif
        for (size_t ri = 0U; ri < rcount; ++ri) {
            const int8_t vx1 = kb_act[ri].x1[k_off + r];
            const int8_t vx2 = kb_act[ri].x2[k_off + r];
#if defined(__AVX512VNNI__)
            a1[ri] = _mm512_dpbusd_epi32(a1[ri], p, _mm512_set1_epi8(vx1));
            a2[ri] = _mm512_dpbusd_epi32(a2[ri], p, _mm512_set1_epi8(vx2));
#elif defined(__AVX512BW__)
            a1[ri] = _mm512_add_epi32(a1[ri], _mm512_madd_epi16(pairs, _mm512_set1_epi16((int16_t)vx1)));
            a2[ri] = _mm512_add_epi32(a2[ri], _mm512_madd_epi16(pairs, _mm512_set1_epi16((int16_t)vx2)));
#endif
        }
    }
    for (size_t ri = 0U; ri < rcount; ++ri) {
        _mm512_storeu_si512((void *)(acc1[ri] + c_off), a1[ri]);
        _mm512_storeu_si512((void *)(acc2[ri] + c_off), a2[ri]);
    }
}
#elif defined(__AVX2__)
static inline void avx2_mul1_step(__m256i st, __m256i vmult, __m256i vones, __m256i vx1,
                                  __m256i vx2, __m256i *a1, __m256i *a2) {
    const __m256i p = _mm256_mullo_epi32(st, vmult);
    const __m256i pairs = _mm256_maddubs_epi16(p, vones);
    *a1 = _mm256_add_epi32(*a1, _mm256_madd_epi16(pairs, vx1));
    *a2 = _mm256_add_epi32(*a2, _mm256_madd_epi16(pairs, vx2));
}

static inline void accum_tile_mul1_direct_avx2(const uint16_t *tile_u16, uint32_t k2,
                                               const int8_t *x1, const int8_t *x2, int32_t acc1[16],
                                               int32_t acc2[16]) {
    const __m256i vmult = _mm256_set1_epi32((int32_t)EXL3_MUL1_MULT);
    const __m256i vones = _mm256_set1_epi8(1);
    const __m256i vmask16 = _mm256_set1_epi32(0xFFFF);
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
 * input vectors (`rows <= 4` batch tile to reuse unpacked tile states on prefill!).
 * Streams in 512-column (4 x 128) N-chunks so hardware L2/DRAM prefetchers lock onto
 * contiguous 4 KiB bursts and `H_128(suh * x)` is amortized 4x. */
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
    const bool use_direct_simd = use_mul1_i8 && (k2 <= 8U);
    if (use_direct_simd) {
        exl3_ensure_simd_lut();
    }
#elif defined(__AVX2__)
    const bool use_direct_simd = use_mul1_i8 && (rcount == 1U) && (k2 <= 8U);
#endif

    alignas(64) uint32_t st[16][16];
    alignas(64) float y_acc[4][512];
    alignas(64) int32_t acc1[4][512];
    alignas(64) int32_t acc2[4][512];
    exl3_kblock_act kb_act[4];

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
                                                      safe_over, rcount, kb_act, k_off, acc1, acc2,
                                                      sub_n * 16U);
                    }
                    continue;
                }
#elif defined(__AVX2__)
                if (use_direct_simd) {
                    if (kb_act[0].q1 == 0.0f) {
                        continue;
                    }
                    for (uint32_t sub_n = 0U; sub_n < tiles_chunk; ++sub_n) {
                        const uint32_t c_off = sub_n * 16U;
                        accum_tile_mul1_direct_avx2(row_tiles + (size_t)sub_n * tile_u16, k2,
                                                    kb_act[0].x1 + k_off, kb_act[0].x2 + k_off,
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
            exl3_had128_inplace_f32(y_acc[ri], cols_chunk);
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

void EXL3_FN(linear)(const float *x, size_t rows, uint32_t x_stride, const uint16_t *trellis,
                     const uint16_t *suh_f16, const uint16_t *svh_f16, const float *bias_or_null,
                     float *y, uint32_t y_stride, uint32_t in_dim, uint32_t out_dim, uint32_t k2,
                     uint32_t cb, size_t worker_id, size_t num_workers) {
    if (rows == 0U || in_dim == 0U || out_dim == 0U || num_workers == 0U) {
        return;
    }
    const uint32_t n_blocks = out_dim / 128U;
    /* Partition 128-column blocks across workers cleanly (zero shared writes). */
    const uint32_t nb_start = (uint32_t)(((uint64_t)n_blocks * (uint64_t)worker_id) / num_workers);
    const uint32_t nb_end =
        (uint32_t)(((uint64_t)n_blocks * (uint64_t)(worker_id + 1U)) / num_workers);
    if (nb_start >= nb_end) {
        return;
    }
    for (size_t r0 = 0U; r0 < rows; r0 += 4U) {
        size_t rc = (rows - r0 < 4U) ? (rows - r0) : 4U;
        exl3_linear_band_rows(x, r0, rc, x_stride, trellis, suh_f16, svh_f16, bias_or_null, y,
                              y_stride, in_dim, out_dim, k2, cb, nb_start, nb_end);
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
    const bool reduce_sum = (flags & EXL3_FLAG_REDUCE_SUM) != 0U;
    const bool x_is_3d = (flags & EXL3_FLAG_X_IS_3D) != 0U;
    const bool has_w = (flags & EXL3_FLAG_HAS_WEIGHTS) != 0U && topk_weights_or_null != nullptr;
    const uint32_t n_blocks = out_dim / 128U;

    if (!reduce_sum) {
        /* Work units = (t, r, nb) partitioned evenly across workers with disjoint outputs. */
        const uint64_t total_units = (uint64_t)active_t * (uint64_t)r_count * (uint64_t)n_blocks;
        const uint64_t u0 = (total_units * (uint64_t)worker_id) / num_workers;
        const uint64_t u1 = (total_units * (uint64_t)(worker_id + 1U)) / num_workers;
        for (uint64_t u = u0; u < u1; ++u) {
            const uint32_t nb = (uint32_t)(u % n_blocks);
            const uint64_t tr = u / n_blocks;
            const uint32_t r = (uint32_t)(tr % r_count);
            const uint32_t t = (uint32_t)(tr / r_count);
            const int32_t eid = topk_ids[(size_t)t * idx_stride + r];
            float *dst = y + (size_t)t * y_t_stride + (size_t)r * y_r_stride;
            if (eid < 0 || (uint32_t)eid >= num_experts) {
                memset(dst + (size_t)nb * 128U, 0, 128U * sizeof(float));
                continue;
            }
            const exl3_moe_expert_meta *em = &meta[(uint32_t)eid];
            const float *x_ptr = x_is_3d ? (x + (size_t)t * x_t_stride + (size_t)r * x_r_stride)
                                         : (x + (size_t)t * x_t_stride);
            const uint16_t *tr_ptr = (const uint16_t *)(trellis_stack + em->trellis_byte_off);
            const uint16_t *suh_ptr = suh_stack + (size_t)(uint32_t)eid * in_dim;
            const uint16_t *svh_ptr = svh_stack + (size_t)(uint32_t)eid * out_dim;
            exl3_linear_band_rows(x_ptr, 0U, 1U, in_dim, tr_ptr, suh_ptr, svh_ptr, nullptr, dst,
                                  out_dim, in_dim, out_dim, em->k2, em->cb, nb, nb + 1U);
            if (has_w) {
                const float w = topk_weights_or_null[(size_t)t * wt_stride + r];
                float *blk = dst + (size_t)nb * 128U;
                for (uint32_t c = 0U; c < 128U; ++c) {
                    blk[c] *= w;
                }
            }
        }
        return;
    }

    /* Reduce-sum mode: partition (t, nb) across workers so each worker reduces all `r` locally. */
    const uint64_t total_units = (uint64_t)active_t * (uint64_t)n_blocks;
    const uint64_t u0 = (total_units * (uint64_t)worker_id) / num_workers;
    const uint64_t u1 = (total_units * (uint64_t)(worker_id + 1U)) / num_workers;
    alignas(64) float acc_blk[128];
    alignas(64) float tmp_blk[128];

    for (uint64_t u = u0; u < u1; ++u) {
        const uint32_t nb = (uint32_t)(u % n_blocks);
        const uint32_t t = (uint32_t)(u / n_blocks);
        memset(acc_blk, 0, sizeof(acc_blk));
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
            /* Write into `tmp_blk` at offset `nb * 128` by passing `tmp_blk - nb * 128`?
             * Never form an out-of-bounds pointer (UBSan!): run into a dedicated small helper
             * or pass `nb = 0` on a shifted `svh` and tile offset. */
            const uint32_t tiles_n = out_dim / 16U;
            const uint32_t k_blocks = in_dim / 128U;
            const uint32_t total_tk = in_dim / 16U;
            const size_t tile_u16 = (size_t)exl3_tile_u16_count(em->k2);
            const bool use_mul1_i8 = (em->cb == EXL3_CB_MUL1);
            alignas(64) uint32_t st[16][16];
            alignas(64) int32_t acc1[4][512];
            alignas(64) int32_t acc2[4][512];
            exl3_kblock_act kb_act[4];
#if defined(__AVX512F__)
            const bool use_direct_moe = use_mul1_i8 && (em->k2 <= 8U);
            if (use_direct_moe) {
                exl3_ensure_simd_lut();
            }
#elif defined(__AVX2__)
            const bool use_direct_moe = use_mul1_i8 && (em->k2 <= 8U);
#endif
            memset(tmp_blk, 0, sizeof(tmp_blk));
            for (uint32_t kb = 0U; kb < k_blocks; ++kb) {
                const uint32_t k0 = kb * 128U;
                const uint32_t tk0 = kb * 8U;
                prepare_kblock_act(x_ptr + k0, suh_ptr + k0, use_mul1_i8, &kb_act[0]);
                if (use_mul1_i8) {
                    if (kb_act[0].q1 == 0.0f) {
                        continue;
                    }
                    memset(acc1[0], 0, sizeof(acc1[0]));
                    memset(acc2[0], 0, sizeof(acc2[0]));
                }
                for (uint32_t sub_k = 0U; sub_k < 8U; ++sub_k) {
                    const uint32_t tk = tk0 + sub_k;
                    const uint32_t k_off = sub_k * 16U;
                    const uint16_t *row_tiles =
                        tr_ptr + ((size_t)tk * (size_t)tiles_n + (size_t)nb * 8U) * tile_u16;
#if defined(__AVX512F__)
                    if (use_direct_moe) {
                        const bool not_last_row = (tk + 1U < total_tk);
                        for (uint32_t sub_n = 0U; sub_n < 8U; ++sub_n) {
                            const bool safe_over =
                                not_last_row || (nb * 8U + sub_n + 1U < tiles_n);
                            accum_tile_mul1_direct_avx512(row_tiles + (size_t)sub_n * tile_u16,
                                                          em->k2, safe_over, 1U, kb_act, k_off,
                                                          acc1, acc2, sub_n * 16U);
                        }
                        continue;
                    }
#elif defined(__AVX2__)
                    if (use_direct_moe) {
                        for (uint32_t sub_n = 0U; sub_n < 8U; ++sub_n) {
                            accum_tile_mul1_direct_avx2(row_tiles + (size_t)sub_n * tile_u16, em->k2,
                                                        kb_act[0].x1 + k_off, kb_act[0].x2 + k_off,
                                                        acc1[0] + sub_n * 16U,
                                                        acc2[0] + sub_n * 16U);
                        }
                        continue;
                    }
#endif
                    (void)total_tk;
                    for (uint32_t sub_n = 0U; sub_n < 8U; ++sub_n) {
                        unpack_tile_states_16x16(row_tiles + (size_t)sub_n * tile_u16, em->k2, st);
                        const uint32_t c_off = sub_n * 16U;
                        if (use_mul1_i8) {
                            accum_tile_mul1_i8(st, kb_act[0].x1 + k_off, kb_act[0].x2 + k_off,
                                               acc1[0] + c_off, acc2[0] + c_off);
                        } else {
                            accum_tile_fp_f32(st, kb_act[0].xh + k_off, em->cb, tmp_blk + c_off);
                        }
                    }
                }
                if (use_mul1_i8) {
                    const float suma =
                        kb_act[0].q1 * (float)kb_act[0].sum1 + kb_act[0].q2 * (float)kb_act[0].sum2;
                    const float bias_k = EXL3_MUL1_UBIAS_F32 * suma;
                    const float s1 = EXL3_MUL1_K_INV_F32 * kb_act[0].q1;
                    const float s2 = EXL3_MUL1_K_INV_F32 * kb_act[0].q2;
                    for (uint32_t c = 0U; c < 128U; ++c) {
                        tmp_blk[c] += s1 * (float)acc1[0][c] + s2 * (float)acc2[0][c] + bias_k;
                    }
                }
            }
            exl3_had128_inplace_f32(tmp_blk, 128U);
            const uint16_t *sv_ptr = svh_ptr + (size_t)nb * 128U;
            for (uint32_t c = 0U; c < 128U; ++c) {
                acc_blk[c] += tmp_blk[c] * velri_f16_to_f32(sv_ptr[c]) * w;
            }
        }
        memcpy(y + (size_t)t * y_t_stride + (size_t)nb * 128U, acc_blk, 128U * sizeof(float));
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

#endif /* VELRI_EXL3_IS_BASE */
