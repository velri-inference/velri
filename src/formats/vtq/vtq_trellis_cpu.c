#include "formats/vtq/vtq_internal.h"

#include <string.h>

/*
 * Single-Source Multi-ISA Pure-C23 `.vtq` Trellis 16x256 Super-Tile Kernel
 * (`base` / `avx2` / `avx512` / AArch64).
 *
 * Strictly zero ISA intrinsic headers (<immintrin.h> / <arm_neon.h>).
 * Compiled identically per ISA variant via `VELRI_VTQ_ISA` and `VELRI_VTQ_VEC_F32`
 * (4 for `base`, 8 for `avx2`, 16 for `avx512`):
 *   - 128-bit `vu8_16` vectorized `u`-plane unpacking & GF(2)-linear Galois XOR (`lh9 ^ l0 ^ l1`)
 *   - Hardware-co-designed register-only `hw_codebook` decode (`s8_32`, `u8`, `at2_16_16`,
 *     `at2z_32_32`) via `vpshufb + vpminub + vpmovsxbd + vcvtdq2ps` (0 scalar LUT gathers!)
 *   - Fused `T=1` decode GEMV (zero `w_tile` traffic)
 *   - Outer-product tiled FMA GEMM over `w_tile_t[256][16]` (all 16 super-tile rows held in
 *     1 ZMM / 2 YMM / 4 XMM per token: 1x pass over X, 0 horizontal sums, 0 K-tail, 0 spills)
 */

#ifndef VELRI_VTQ_ISA
#define VELRI_VTQ_ISA base
#endif

#ifndef VELRI_VTQ_VEC_F32
#define VELRI_VTQ_VEC_F32 4
#endif

#ifndef VELRI_VTQ_IS_BASE
#define VELRI_VTQ_IS_BASE 0
#endif

#define VTQ_CAT2(a, b) a##b
#define VTQ_CAT(a, b) VTQ_CAT2(a, b)
#define VTQ_LINEAR_FN VTQ_CAT(vtq_trellis_linear_, VELRI_VTQ_ISA)
#define VTQ_MOE_FN VTQ_CAT(vtq_trellis_moe_, VELRI_VTQ_ISA)
#define VTQ_ROW16_VECS (16U / (uint32_t)VELRI_VTQ_VEC_F32)

/* ---- Portable C23 SIMD Vector Types & Helpers (0 UB) ---- */

typedef uint8_t vu8_16 __attribute__((vector_size(16)));
typedef int8_t vi8_16 __attribute__((vector_size(16)));
typedef uint16_t vu16_8 __attribute__((vector_size(16)));
typedef float vf32_t __attribute__((vector_size(VELRI_VTQ_VEC_F32 * sizeof(float))));
typedef float vf32_4 __attribute__((vector_size(16)));

typedef struct {
    vf32_t v[VTQ_ROW16_VECS];
} vtq_row16_t;

static_assert(sizeof(vu8_16) == 16U, "vu8_16 size");
static_assert(sizeof(vf32_t) == VELRI_VTQ_VEC_F32 * sizeof(float), "vf32_t size");
static_assert(sizeof(vtq_row16_t) == 16U * sizeof(float), "vtq_row16_t size");

static inline vu8_16 v_splat_u8_16(uint8_t s) {
    return (vu8_16){s, s, s, s, s, s, s, s, s, s, s, s, s, s, s, s};
}

static inline vu8_16 v_load_u8_16(const uint8_t *p) {
    vu8_16 v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline vu8_16 v_i8_to_u8_16(vi8_16 v) {
    vu8_16 u;
    memcpy(&u, &v, sizeof(u));
    return u;
}

static inline vu8_16 v_shl_u8_16_nocarry(vu8_16 v, uint32_t sh) {
    vu16_8 w;
    memcpy(&w, &v, sizeof(w));
    w = w << (uint16_t)sh;
    vu8_16 out;
    memcpy(&out, &w, sizeof(out));
    return out;
}

static inline vu8_16 v_shr_u8_16_mask(vu8_16 v, uint32_t sh, uint8_t mask) {
    vu16_8 w;
    memcpy(&w, &v, sizeof(w));
    w = w >> (uint16_t)sh;
    vu8_16 out;
    memcpy(&out, &w, sizeof(out));
    return out & v_splat_u8_16(mask);
}

static inline vi8_16 v_u8_to_i8_16(vu8_16 v) {
    vi8_16 s;
    memcpy(&s, &v, sizeof(s));
    return s;
}

static inline vu8_16 v_min_u8_16(vu8_16 a, vu8_16 b) {
    vu8_16 lt = v_i8_to_u8_16(a < b);
    return (a & lt) | (b & ~lt);
}

#if defined(__SSSE3__)
typedef char v16i8_c __attribute__((vector_size(16)));

static inline vu8_16 v_pshufb_16(vu8_16 tbl, vu8_16 idx) {
    v16i8_c t, i, r;
    memcpy(&t, &tbl, 16U);
    memcpy(&i, &idx, 16U);
    r = __builtin_ia32_pshufb128(t, i);
    vu8_16 out;
    memcpy(&out, &r, 16U);
    return out;
}
#else
static inline vu8_16 v_pshufb_16(vu8_16 tbl, vu8_16 idx) {
    uint8_t t[16], i[16], o[16];
    memcpy(t, &tbl, 16U);
    memcpy(i, &idx, 16U);
    for (uint32_t k = 0U; k < 16U; ++k) {
        o[k] = (i[k] & 0x80U) ? 0U : t[i[k] & 0x0FU];
    }
    vu8_16 out;
    memcpy(&out, o, 16U);
    return out;
}
#endif

#if defined(__AVX512BW__)
typedef uint8_t vu8_64 __attribute__((vector_size(64)));
typedef int8_t vi8_64 __attribute__((vector_size(64)));
typedef uint16_t vu16_32 __attribute__((vector_size(64)));
typedef char v64i8_c __attribute__((vector_size(64)));

static inline vu8_64 v_splat_u8_64(uint8_t s) {
    vu8_64 v;
    memset(&v, s, 64U);
    return v;
}

static inline vu8_64 v_broadcast16_to_64(vu8_16 x) {
    uint8_t buf[64];
    memcpy(buf + 0U, &x, 16U);
    memcpy(buf + 16U, &x, 16U);
    memcpy(buf + 32U, &x, 16U);
    memcpy(buf + 48U, &x, 16U);
    vu8_64 out;
    memcpy(&out, buf, 64U);
    return out;
}

static inline vu8_64 v_pack4_u8_16(vu8_16 a, vu8_16 b, vu8_16 c, vu8_16 d) {
    uint8_t buf[64];
    memcpy(buf + 0U, &a, 16U);
    memcpy(buf + 16U, &b, 16U);
    memcpy(buf + 32U, &c, 16U);
    memcpy(buf + 48U, &d, 16U);
    vu8_64 out;
    memcpy(&out, buf, 64U);
    return out;
}

static inline vu8_64 v_i8_to_u8_64(vi8_64 v) {
    vu8_64 u;
    memcpy(&u, &v, 64U);
    return u;
}

static inline vu8_64 v_shl_u8_64_nocarry(vu8_64 v, uint32_t sh) {
    vu16_32 w;
    memcpy(&w, &v, 64U);
    w = w << (uint16_t)sh;
    vu8_64 out;
    memcpy(&out, &w, 64U);
    return out;
}

static inline vu8_64 v_shr_u8_64_mask(vu8_64 v, uint32_t sh, uint8_t mask) {
    vu16_32 w;
    memcpy(&w, &v, 64U);
    w = w >> (uint16_t)sh;
    vu8_64 out;
    memcpy(&out, &w, 64U);
    return out & v_splat_u8_64(mask);
}

static inline vu8_64 v_min_u8_64(vu8_64 a, vu8_64 b) {
    vu8_64 lt = v_i8_to_u8_64(a < b);
    return (a & lt) | (b & ~lt);
}

static inline vu8_64 v_pshufb_64(vu8_64 tbl, vu8_64 idx) {
    v64i8_c t, i, r;
    memcpy(&t, &tbl, 64U);
    memcpy(&i, &idx, 64U);
#if defined(__clang__)
    r = __builtin_ia32_pshufb512(t, i);
#else
    v64i8_c z = {0};
    r = __builtin_ia32_pshufb512_mask(t, i, z, (unsigned long long)-1);
#endif
    vu8_64 out;
    memcpy(&out, &r, 64U);
    return out;
}

static inline vu8_64 v_pshufb_32x4(vu8_64 t_lo, vu8_64 t_hi, vu8_64 idx) {
    vu8_64 lo = v_pshufb_64(t_lo, idx + v_splat_u8_64(0x70U));
    vu8_64 hi = v_pshufb_64(t_hi, idx + v_splat_u8_64(0xF0U));
    return lo | hi;
}

static inline void v_unpack4_i8_16(vu8_64 v, vi8_16 out[4]) {
    memcpy(out, &v, 64U);
}
#endif

static inline vu8_16 v_pshufb_32(vu8_16 t_lo, vu8_16 t_hi, vu8_16 idx) {
    vu8_16 lo = v_pshufb_16(t_lo, idx + v_splat_u8_16(0x70U));
    vu8_16 hi = v_pshufb_16(t_hi, idx + v_splat_u8_16(0xF0U));
    return lo | hi;
}

#if VELRI_VTQ_VEC_F32 == 16
static inline vtq_row16_t v_i8_16_to_row16(vi8_16 w) {
    vtq_row16_t r;
    r.v[0] = __builtin_convertvector(w, vf32_t);
    return r;
}
#elif VELRI_VTQ_VEC_F32 == 8
typedef int8_t vi8_8 __attribute__((vector_size(8)));
static inline vtq_row16_t v_i8_16_to_row16(vi8_16 w) {
    int8_t tmp[16];
    memcpy(tmp, &w, 16U);
    vi8_8 lo, hi;
    memcpy(&lo, tmp, 8U);
    memcpy(&hi, tmp + 8U, 8U);
    vtq_row16_t r;
    r.v[0] = __builtin_convertvector(lo, vf32_t);
    r.v[1] = __builtin_convertvector(hi, vf32_t);
    return r;
}
#else
typedef int8_t vi8_4 __attribute__((vector_size(4)));
static inline vtq_row16_t v_i8_16_to_row16(vi8_16 w) {
    int8_t tmp[16];
    memcpy(tmp, &w, 16U);
    vtq_row16_t r;
    for (uint32_t i = 0U; i < 4U; ++i) {
        vi8_4 c;
        memcpy(&c, tmp + i * 4U, 4U);
        r.v[i] = __builtin_convertvector(c, vf32_t);
    }
    return r;
}
#endif

static inline vf32_t v_splat_f32(float s) {
#if VELRI_VTQ_VEC_F32 == 16
    return (vf32_t){s, s, s, s, s, s, s, s, s, s, s, s, s, s, s, s};
#elif VELRI_VTQ_VEC_F32 == 8
    return (vf32_t){s, s, s, s, s, s, s, s};
#else
    return (vf32_t){s, s, s, s};
#endif
}

static inline vf32_t v_load_f32(const float *p) {
    vf32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline void v_store_f32(float *p, vf32_t v) {
    memcpy(p, &v, sizeof(v));
}

static inline float hsum_f32(vf32_t v) {
    float a[VELRI_VTQ_VEC_F32];
    memcpy(a, &v, sizeof(a));
#if VELRI_VTQ_VEC_F32 == 16
    float s0 = (a[0] + a[8]) + (a[4] + a[12]);
    float s1 = (a[1] + a[9]) + (a[5] + a[13]);
    float s2 = (a[2] + a[10]) + (a[6] + a[14]);
    float s3 = (a[3] + a[11]) + (a[7] + a[15]);
    return (s0 + s2) + (s1 + s3);
#elif VELRI_VTQ_VEC_F32 == 8
    float s0 = a[0] + a[4];
    float s1 = a[1] + a[5];
    float s2 = a[2] + a[6];
    float s3 = a[3] + a[7];
    return (s0 + s2) + (s1 + s3);
#else
    return (a[0] + a[2]) + (a[1] + a[3]);
#endif
}

static inline vtq_row16_t row16_zero(void) {
    vtq_row16_t r;
    for (uint32_t i = 0U; i < VTQ_ROW16_VECS; ++i) r.v[i] = v_splat_f32(0.0f);
    return r;
}

static inline vtq_row16_t row16_load(const float *p) {
    vtq_row16_t r;
    for (uint32_t i = 0U; i < VTQ_ROW16_VECS; ++i) {
        r.v[i] = v_load_f32(p + i * (uint32_t)VELRI_VTQ_VEC_F32);
    }
    return r;
}

static inline vtq_row16_t row16_fmadd_s(vtq_row16_t acc, vtq_row16_t w, float x_val) {
    vf32_t xb = v_splat_f32(x_val);
    for (uint32_t i = 0U; i < VTQ_ROW16_VECS; ++i) {
        acc.v[i] = acc.v[i] + w.v[i] * xb;
    }
    return acc;
}

static inline void row16_store(float *dst, vtq_row16_t acc, uint32_t n_rows, bool first_sb) {
    if (n_rows == VTQ_TRELLIS_SUPER_ROWS) {
        for (uint32_t i = 0U; i < VTQ_ROW16_VECS; ++i) {
            float *p = dst + i * (uint32_t)VELRI_VTQ_VEC_F32;
            v_store_f32(p, first_sb ? acc.v[i] : (v_load_f32(p) + acc.v[i]));
        }
    } else {
        alignas(64) float tmp[16];
        for (uint32_t i = 0U; i < VTQ_ROW16_VECS; ++i) {
            v_store_f32(tmp + i * (uint32_t)VELRI_VTQ_VEC_F32, acc.v[i]);
        }
        if (first_sb) {
            for (uint32_t r = 0U; r < n_rows; ++r) dst[r] = tmp[r];
        } else {
            for (uint32_t r = 0U; r < n_rows; ++r) dst[r] += tmp[r];
        }
    }
}

/* ---- 128-bit Vectorized `u`-Plane Unpacking ---- */

static inline vu8_16 unpack_eo_bit_vec(const uint8_t *plane, uint32_t g, uint32_t r,
                                       uint8_t bit_val) {
    const uint32_t odd = r & 1U;
    const uint32_t p = r >> 1U;
    vu8_16 raw = v_load_u8_16(plane + (g << 5U) + (odd << 4U));
    vu8_16 mask = v_splat_u8_16((uint8_t)(1U << p));
    vu8_16 eq = v_i8_to_u8_16((raw & mask) == mask);
    return eq & v_splat_u8_16(bit_val);
}

static inline vu8_16 unpack_u2_vec(const uint8_t *plane, uint32_t g, uint32_t r) {
    const uint32_t hp = r >> 3U;
    const uint32_t odd = r & 1U;
    const uint32_t sh = ((r >> 1U) & 3U) << 1U;
    vu16_8 raw;
    memcpy(&raw, plane + (g << 6U) + (hp << 5U) + (odd << 4U), sizeof(raw));
    raw = raw >> (uint16_t)sh;
    vu8_16 out;
    memcpy(&out, &raw, sizeof(out));
    return out & v_splat_u8_16(3U);
}

static inline vu8_16 unpack_u4_vec(const uint8_t *plane, uint32_t g, uint32_t r) {
    const uint32_t qp = r >> 2U;
    const uint32_t odd = r & 1U;
    const uint32_t k4 = (r >> 1U) & 1U;
    vu16_8 raw;
    memcpy(&raw, plane + (g << 7U) + (qp << 5U) + (odd << 4U), sizeof(raw));
    if (k4) raw = raw >> 4U;
    vu8_16 out;
    memcpy(&out, &raw, sizeof(out));
    return out & v_splat_u8_16(15U);
}

static inline vu8_16 unpack_lsb_vec(const uint8_t *plane, uint8_t frac_kind,
                                    const vtq_trellis_luts *luts, uint32_t g, uint32_t r) {
    if (frac_kind == VTQ_TRELLIS_FRAC_PLAIN) return unpack_eo_bit_vec(plane, g, r, 1U);
    if (frac_kind == VTQ_TRELLIS_FRAC_GOSSET84) {
        return v_load_u8_16(luts->ham_lut[plane[(g << 4U) + r]]);
    }
    const uint32_t byte_idx = (g << 3U) + (r >> 1U);
    const uint32_t shift = (r & 1U) << 2U;
    const uint8_t b0 = (uint8_t)((plane[byte_idx] >> shift) & 0x0FU);
    if (frac_kind == VTQ_TRELLIS_FRAC_D4) {
        const uint8_t b1 = (uint8_t)((plane[128U + byte_idx] >> shift) & 0x0FU);
        const uint8_t b2 = (uint8_t)((plane[256U + byte_idx] >> shift) & 0x0FU);
        const uint8_t b3 = (uint8_t)((b0 ^ b1 ^ b2) & 0x0FU);
        return v_load_u8_16(luts->d4_pos_lut[0][b0]) | v_load_u8_16(luts->d4_pos_lut[1][b1]) |
               v_load_u8_16(luts->d4_pos_lut[2][b2]) | v_load_u8_16(luts->d4_pos_lut[3][b3]);
    }
    return v_load_u8_16(luts->d4_eq_lut[b0]);
}

static inline vu8_16 unpack_u_vec(const uint8_t *st, const vtq_trellis_codec_entry *codec,
                                  const vtq_trellis_luts *luts, uint32_t g, uint32_t r) {
    switch (codec->u_layout) {
    case VTQ_TRELLIS_U_LSB_ONLY:
        return unpack_lsb_vec(st + 512U, codec->frac_kind, luts, g, r);
    case VTQ_TRELLIS_U_EO1:
        return unpack_eo_bit_vec(st + 512U, g, r, 1U);
    case VTQ_TRELLIS_U_EO_U2:
        return unpack_eo_bit_vec(st + 512U, g, r, 4U) | unpack_u2_vec(st + 1024U, g, r);
    case VTQ_TRELLIS_U_EO_U2_EO:
        return unpack_eo_bit_vec(st + 512U, g, r, 8U) | unpack_eo_bit_vec(st + 2048U, g, r, 4U) |
               unpack_u2_vec(st + 1024U, g, r);
    case VTQ_TRELLIS_U_EO_U4:
        return unpack_eo_bit_vec(st + 512U, g, r, 16U) | unpack_u4_vec(st + 1024U, g, r);
    case VTQ_TRELLIS_U_GENERAL_EO_LSB: {
        const uint32_t k_bits = codec->k_bits;
        vu8_16 u = unpack_eo_bit_vec(st + 512U, g, r, (uint8_t)(1U << (k_bits - 2U)));
        uint32_t off = 1024U;
        for (int bit = (int)k_bits - 3; bit >= 1; --bit) {
            u = u | unpack_eo_bit_vec(st + off, g, r, (uint8_t)(1U << (uint32_t)bit));
            off += 512U;
        }
        return u | unpack_lsb_vec(st + off, codec->frac_kind, luts, g, r);
    }
    default:
        return v_splat_u8_16(0U);
    }
}

static inline vu8_16 unpack_eo_from_cached(vu8_16 raw_e, vu8_16 raw_o, uint32_t r,
                                           vu8_16 mask, vu8_16 bit_v) {
    vu8_16 raw = (r & 1U) ? raw_o : raw_e;
    return v_i8_to_u8_16((raw & mask) == mask) & bit_v;
}

/* Unpack `u` plane for all `n_rows` (<=16) of group `g`, hoisting `u_layout` & `frac_kind`
 * dispatch and loading each packed 16-byte plane line once instead of 2-8 times per group. */
__attribute__((always_inline)) static inline void unpack_u_group16(
    const uint8_t *st, const vtq_trellis_codec_entry *codec, const vtq_trellis_luts *luts,
    uint32_t g, uint32_t n_rows, vu8_16 u_rows[VTQ_TRELLIS_SUPER_ROWS]) {
    switch (codec->u_layout) {
    case VTQ_TRELLIS_U_LSB_ONLY: {
        const uint8_t *pl = st + 512U;
        if (codec->frac_kind == VTQ_TRELLIS_FRAC_GOSSET84) {
            const uint8_t *p = pl + (g << 4U);
            for (uint32_t r = 0U; r < n_rows; ++r) {
                u_rows[r] = v_load_u8_16(luts->ham_lut[p[r]]);
            }
        } else if (codec->frac_kind == VTQ_TRELLIS_FRAC_D4) {
            const uint8_t *p0 = pl + (g << 3U);
            const uint8_t *p1 = p0 + 128U;
            const uint8_t *p2 = p0 + 256U;
            for (uint32_t r = 0U; r < n_rows; ++r) {
                uint32_t bi = r >> 1U;
                uint32_t sh = (r & 1U) << 2U;
                uint8_t b0 = (uint8_t)((p0[bi] >> sh) & 0x0FU);
                uint8_t b1 = (uint8_t)((p1[bi] >> sh) & 0x0FU);
                uint8_t b2 = (uint8_t)((p2[bi] >> sh) & 0x0FU);
                uint8_t b3 = (uint8_t)((b0 ^ b1 ^ b2) & 0x0FU);
                u_rows[r] = v_load_u8_16(luts->d4_pos_lut[0][b0]) |
                            v_load_u8_16(luts->d4_pos_lut[1][b1]) |
                            v_load_u8_16(luts->d4_pos_lut[2][b2]) |
                            v_load_u8_16(luts->d4_pos_lut[3][b3]);
            }
        } else {
            const uint8_t *p0 = pl + (g << 3U);
            for (uint32_t r = 0U; r < n_rows; ++r) {
                uint8_t b0 = (uint8_t)((p0[r >> 1U] >> ((r & 1U) << 2U)) & 0x0FU);
                u_rows[r] = v_load_u8_16(luts->d4_eq_lut[b0]);
            }
        }
        break;
    }
    case VTQ_TRELLIS_U_EO1: {
        const uint8_t *p0 = st + 512U + (g << 5U);
        vu8_16 raw_e = v_load_u8_16(p0);
        vu8_16 raw_o = v_load_u8_16(p0 + 16U);
        vu8_16 one = v_splat_u8_16(1U);
        for (uint32_t r = 0U; r < n_rows; ++r) {
            vu8_16 mask = v_splat_u8_16((uint8_t)(1U << (r >> 1U)));
            u_rows[r] = unpack_eo_from_cached(raw_e, raw_o, r, mask, one);
        }
        break;
    }
    case VTQ_TRELLIS_U_EO_U2: {
        const uint8_t *pe = st + 512U + (g << 5U);
        const uint8_t *pu = st + 1024U + (g << 6U);
        vu8_16 raw_e = v_load_u8_16(pe);
        vu8_16 raw_o = v_load_u8_16(pe + 16U);
        vu8_16 u2_0e = v_load_u8_16(pu + 0U);
        vu8_16 u2_0o = v_load_u8_16(pu + 16U);
        vu8_16 u2_1e = v_load_u8_16(pu + 32U);
        vu8_16 u2_1o = v_load_u8_16(pu + 48U);
        vu8_16 bit4 = v_splat_u8_16(4U);
        for (uint32_t r = 0U; r < n_rows; ++r) {
            vu8_16 mask = v_splat_u8_16((uint8_t)(1U << (r >> 1U)));
            vu8_16 hi = unpack_eo_from_cached(raw_e, raw_o, r, mask, bit4);
            vu8_16 src = (r >= 8U) ? ((r & 1U) ? u2_1o : u2_1e) : ((r & 1U) ? u2_0o : u2_0e);
            uint32_t sh = ((r >> 1U) & 3U) << 1U;
            u_rows[r] = hi | v_shr_u8_16_mask(src, sh, 3U);
        }
        break;
    }
    case VTQ_TRELLIS_U_EO_U2_EO: {
        const uint8_t *pe0 = st + 512U + (g << 5U);
        const uint8_t *pu = st + 1024U + (g << 6U);
        const uint8_t *pe1 = st + 2048U + (g << 5U);
        vu8_16 e0_e = v_load_u8_16(pe0);
        vu8_16 e0_o = v_load_u8_16(pe0 + 16U);
        vu8_16 e1_e = v_load_u8_16(pe1);
        vu8_16 e1_o = v_load_u8_16(pe1 + 16U);
        vu8_16 u2_0e = v_load_u8_16(pu + 0U);
        vu8_16 u2_0o = v_load_u8_16(pu + 16U);
        vu8_16 u2_1e = v_load_u8_16(pu + 32U);
        vu8_16 u2_1o = v_load_u8_16(pu + 48U);
        vu8_16 bit8 = v_splat_u8_16(8U);
        vu8_16 bit4 = v_splat_u8_16(4U);
        for (uint32_t r = 0U; r < n_rows; ++r) {
            vu8_16 mask = v_splat_u8_16((uint8_t)(1U << (r >> 1U)));
            vu8_16 hi = unpack_eo_from_cached(e0_e, e0_o, r, mask, bit8) |
                        unpack_eo_from_cached(e1_e, e1_o, r, mask, bit4);
            vu8_16 src = (r >= 8U) ? ((r & 1U) ? u2_1o : u2_1e) : ((r & 1U) ? u2_0o : u2_0e);
            uint32_t sh = ((r >> 1U) & 3U) << 1U;
            u_rows[r] = hi | v_shr_u8_16_mask(src, sh, 3U);
        }
        break;
    }
    case VTQ_TRELLIS_U_EO_U4: {
        const uint8_t *pe = st + 512U + (g << 5U);
        const uint8_t *pu = st + 1024U + (g << 7U);
        vu8_16 raw_e = v_load_u8_16(pe);
        vu8_16 raw_o = v_load_u8_16(pe + 16U);
        vu8_16 bit16 = v_splat_u8_16(16U);
        vu8_16 m15 = v_splat_u8_16(15U);
        for (uint32_t r = 0U; r < n_rows; ++r) {
            vu8_16 mask = v_splat_u8_16((uint8_t)(1U << (r >> 1U)));
            vu8_16 hi = unpack_eo_from_cached(raw_e, raw_o, r, mask, bit16);
            uint32_t qp = r >> 2U;
            uint32_t odd = r & 1U;
            vu8_16 src = v_load_u8_16(pu + (qp << 5U) + (odd << 4U));
            vu8_16 lo = ((r >> 1U) & 1U) ? v_shr_u8_16_mask(src, 4U, 15U) : (src & m15);
            u_rows[r] = hi | lo;
        }
        break;
    }
    case VTQ_TRELLIS_U_GENERAL_EO_LSB: {
        const uint32_t k_bits = codec->k_bits;
        const uint32_t n_eo = k_bits - 2U; /* 1..4 */
        vu8_16 eo_e[4], eo_o[4];
        for (uint32_t p = 0U; p < n_eo; ++p) {
            const uint8_t *pp = st + 512U + (p << 9U) + (g << 5U);
            eo_e[p] = v_load_u8_16(pp);
            eo_o[p] = v_load_u8_16(pp + 16U);
        }
        const uint8_t *lsb_plane = st + 512U + (n_eo << 9U);
        const uint8_t fk = codec->frac_kind;
        if (fk == VTQ_TRELLIS_FRAC_GOSSET84 && n_eo == 2U) {
            /* Ultra-hot path: fmt 35 (at2_16_16, k=4, Gosset84). */
            const uint8_t *gp = lsb_plane + (g << 4U);
            const vu8_16 b4 = v_splat_u8_16(4U);
            const vu8_16 b2 = v_splat_u8_16(2U);
            for (uint32_t r = 0U; r < n_rows; ++r) {
                vu8_16 mask = v_splat_u8_16((uint8_t)(1U << (r >> 1U)));
                u_rows[r] = unpack_eo_from_cached(eo_e[0], eo_o[0], r, mask, b4) |
                            unpack_eo_from_cached(eo_e[1], eo_o[1], r, mask, b2) |
                            v_load_u8_16(luts->ham_lut[gp[r]]);
            }
        } else if (fk == VTQ_TRELLIS_FRAC_GOSSET84 && n_eo == 3U) {
            /* Ultra-hot path: fmt 45 (at2z_32_32, k=5, Gosset84). */
            const uint8_t *gp = lsb_plane + (g << 4U);
            const vu8_16 b8 = v_splat_u8_16(8U);
            const vu8_16 b4 = v_splat_u8_16(4U);
            const vu8_16 b2 = v_splat_u8_16(2U);
            for (uint32_t r = 0U; r < n_rows; ++r) {
                vu8_16 mask = v_splat_u8_16((uint8_t)(1U << (r >> 1U)));
                u_rows[r] = unpack_eo_from_cached(eo_e[0], eo_o[0], r, mask, b8) |
                            unpack_eo_from_cached(eo_e[1], eo_o[1], r, mask, b4) |
                            unpack_eo_from_cached(eo_e[2], eo_o[2], r, mask, b2) |
                            v_load_u8_16(luts->ham_lut[gp[r]]);
            }
        } else {
            vu8_16 lsb_e = v_splat_u8_16(0U), lsb_o = v_splat_u8_16(0U);
            if (fk == VTQ_TRELLIS_FRAC_PLAIN) {
                lsb_e = v_load_u8_16(lsb_plane + (g << 5U));
                lsb_o = v_load_u8_16(lsb_plane + (g << 5U) + 16U);
            }
            const vu8_16 one = v_splat_u8_16(1U);
            for (uint32_t r = 0U; r < n_rows; ++r) {
                vu8_16 mask = v_splat_u8_16((uint8_t)(1U << (r >> 1U)));
                vu8_16 u = unpack_eo_from_cached(eo_e[0], eo_o[0], r, mask,
                                                 v_splat_u8_16((uint8_t)(1U << n_eo)));
                for (uint32_t p = 1U; p < n_eo; ++p) {
                    u = u | unpack_eo_from_cached(eo_e[p], eo_o[p], r, mask,
                                                  v_splat_u8_16((uint8_t)(1U << (n_eo - p))));
                }
                if (fk == VTQ_TRELLIS_FRAC_GOSSET84) {
                    u = u | v_load_u8_16(luts->ham_lut[lsb_plane[(g << 4U) + r]]);
                } else if (fk == VTQ_TRELLIS_FRAC_PLAIN) {
                    u = u | unpack_eo_from_cached(lsb_e, lsb_o, r, mask, one);
                } else if (fk == VTQ_TRELLIS_FRAC_D4) {
                    uint32_t bi = (g << 3U) + (r >> 1U);
                    uint32_t sh = (r & 1U) << 2U;
                    uint8_t b0 = (uint8_t)((lsb_plane[bi] >> sh) & 0x0FU);
                    uint8_t b1 = (uint8_t)((lsb_plane[128U + bi] >> sh) & 0x0FU);
                    uint8_t b2 = (uint8_t)((lsb_plane[256U + bi] >> sh) & 0x0FU);
                    uint8_t b3 = (uint8_t)((b0 ^ b1 ^ b2) & 0x0FU);
                    u = u | v_load_u8_16(luts->d4_pos_lut[0][b0]) |
                        v_load_u8_16(luts->d4_pos_lut[1][b1]) |
                        v_load_u8_16(luts->d4_pos_lut[2][b2]) |
                        v_load_u8_16(luts->d4_pos_lut[3][b3]);
                } else {
                    uint32_t bi = (g << 3U) + (r >> 1U);
                    uint8_t b0 = (uint8_t)((lsb_plane[bi] >> ((r & 1U) << 2U)) & 0x0FU);
                    u = u | v_load_u8_16(luts->d4_eq_lut[b0]);
                }
                u_rows[r] = u;
            }
        }
        break;
    }
    default:
        for (uint32_t r = 0U; r < n_rows; ++r) {
            u_rows[r] = unpack_u_vec(st, codec, luts, g, r);
        }
        break;
    }
}

/* ---- Galois Label XOR + Register-Only Hardware Codebook Decode ---- */

typedef struct {
    vu8_16 ta_lo;
    vu8_16 ta_hi;
    vu8_16 tb_lo;
    vu8_16 tb_hi;
    vu8_16 qmax_v;
    uint8_t cb_kind;
    uint8_t k_bits;
    uint8_t nl;
    uint8_t nl_shift;
    uint8_t m_mag_m1;
    uint8_t sign_bit;
    uint8_t u_mag_mask;
} vtq_hw_cb_prep;

static inline void prep_hw_cb(const vtq_trellis_codec_entry *codec, vtq_hw_cb_prep *out) {
    const uint8_t qmax = (codec->qmax != 0U) ? codec->qmax : 127U;
    out->cb_kind = codec->cb_kind;
    out->k_bits = codec->k_bits;
    out->nl = codec->nl;
    out->nl_shift = (codec->nl == 16U) ? 4U : ((codec->nl == 8U) ? 3U : 2U);
    out->sign_bit = (uint8_t)(1U << (codec->k_bits - 2U));
    out->u_mag_mask = (uint8_t)(out->sign_bit - 1U);
    out->m_mag_m1 = (uint8_t)((codec->nl << (codec->k_bits - 2U)) - 1U);
    out->qmax_v = v_splat_u8_16(qmax);
    if (codec->cb_kind == VTQ_TRELLIS_CB_S8_32 || codec->cb_kind == VTQ_TRELLIS_CB_U8) {
        out->ta_lo = v_load_u8_16(codec->hw_ta);
        out->ta_hi = v_load_u8_16(codec->hw_ta + 16U);
        out->tb_lo = v_splat_u8_16(0U);
        out->tb_hi = v_splat_u8_16(0U);
    } else {
        /* Pre-clamp TA and TB to qmax (<= 127) so a + b <= 254 never wraps uint8_t. */
        uint8_t ta_c[32], tb_c[32];
        for (uint32_t i = 0U; i < 32U; ++i) {
            ta_c[i] = (codec->hw_ta[i] > qmax) ? qmax : codec->hw_ta[i];
            tb_c[i] = (codec->hw_tb[i] > qmax) ? qmax : codec->hw_tb[i];
        }
        out->ta_lo = v_load_u8_16(ta_c);
        out->ta_hi = v_load_u8_16(ta_c + 16U);
        out->tb_lo = v_load_u8_16(tb_c);
        out->tb_hi = v_load_u8_16(tb_c + 16U);
    }
}

static inline vi8_16 decode_hw_s8_32_16(vu8_16 v_lb, vu8_16 v_u, const vtq_hw_cb_prep *cb) {
    vu8_16 a = v_pshufb_16(cb->ta_lo, v_lb);
    vu8_16 b = v_pshufb_16(cb->ta_hi, v_lb);
    vu8_16 m = v_splat_u8_16(0U) - v_u;
    return v_u8_to_i8_16(a ^ ((a ^ b) & m));
}

static inline vi8_16 decode_hw_u8_16(vu8_16 v_lb, vu8_16 v_u, const vtq_hw_cb_prep *cb) {
    vu8_16 zero = v_splat_u8_16(0U);
    vu8_16 neg_mask = v_i8_to_u8_16((v_u & v_splat_u8_16(cb->sign_bit)) != zero);
    vu8_16 u_mag = v_u & v_splat_u8_16(cb->u_mag_mask);
    vu8_16 idx = (v_shl_u8_16_nocarry(u_mag, cb->nl_shift) | v_lb) ^
                 (neg_mask & v_splat_u8_16(cb->m_mag_m1));
    vu8_16 mag = (cb->m_mag_m1 < 16U) ? v_pshufb_16(cb->ta_lo, idx)
                                      : v_pshufb_32(cb->ta_lo, cb->ta_hi, idx);
    return v_u8_to_i8_16((mag ^ neg_mask) - neg_mask);
}

static inline vi8_16 decode_hw_at2_16_16(vu8_16 v_lb, vu8_16 v_u, const vtq_hw_cb_prep *cb) {
    vu8_16 zero = v_splat_u8_16(0U);
    vu8_16 neg_mask = v_i8_to_u8_16((v_u & v_splat_u8_16(4U)) != zero);
    vu8_16 um_eff = (v_u ^ neg_mask) & v_splat_u8_16(3U);
    vu8_16 lb_eff = (v_lb ^ neg_mask) & v_splat_u8_16(15U);
    vu8_16 ia = um_eff | v_shl_u8_16_nocarry(lb_eff & v_splat_u8_16(3U), 2U);
    vu8_16 ib = um_eff | (lb_eff & v_splat_u8_16(12U));
    vu8_16 a = v_pshufb_16(cb->ta_lo, ia);
    vu8_16 b = v_pshufb_16(cb->tb_lo, ib);
    vu8_16 mag = v_min_u8_16(a + b, cb->qmax_v);
    return v_u8_to_i8_16((mag ^ neg_mask) - neg_mask);
}

static inline vi8_16 decode_hw_at2z_32_32_k5(vu8_16 v_lb, vu8_16 v_u, const vtq_hw_cb_prep *cb) {
    vu8_16 zero = v_splat_u8_16(0U);
    vu8_16 neg_mask = v_i8_to_u8_16((v_u & v_splat_u8_16(8U)) != zero);
    vu8_16 um_eff = (v_u ^ neg_mask) & v_splat_u8_16(7U);
    vu8_16 lb_eff = (v_lb ^ neg_mask) & v_splat_u8_16(15U);
    vu8_16 ia = um_eff | v_shl_u8_16_nocarry(lb_eff & v_splat_u8_16(3U), 3U);
    vu8_16 lb_hi = lb_eff & v_splat_u8_16(12U);
    vu8_16 ib = um_eff | (lb_hi + lb_hi);
    vu8_16 a = v_pshufb_32(cb->ta_lo, cb->ta_hi, ia);
    vu8_16 b = v_pshufb_32(cb->tb_lo, cb->tb_hi, ib);
    vu8_16 mag = v_min_u8_16(a + b, cb->qmax_v);
    return v_u8_to_i8_16((mag ^ neg_mask) - neg_mask);
}

static inline vi8_16 decode_hw_at2z_32_32_k6(vu8_16 v_lb, vu8_16 v_u, const vtq_hw_cb_prep *cb) {
    vu8_16 zero = v_splat_u8_16(0U);
    vu8_16 neg_mask = v_i8_to_u8_16((v_u & v_splat_u8_16(16U)) != zero);
    vu8_16 um_eff = (v_u ^ neg_mask) & v_splat_u8_16(15U);
    vu8_16 lb_eff = (v_lb ^ neg_mask) & v_splat_u8_16(15U);
    vu8_16 ia = um_eff | v_shl_u8_16_nocarry(lb_eff & v_splat_u8_16(1U), 4U);
    vu8_16 lb_hi = lb_eff & v_splat_u8_16(14U);
    vu8_16 ib = v_shr_u8_16_mask(um_eff, 2U, 3U) | (lb_hi + lb_hi);
    vu8_16 a = v_pshufb_32(cb->ta_lo, cb->ta_hi, ia);
    vu8_16 b = v_pshufb_32(cb->tb_lo, cb->tb_hi, ib);
    vu8_16 mag = v_min_u8_16(a + b, cb->qmax_v);
    return v_u8_to_i8_16((mag ^ neg_mask) - neg_mask);
}

static inline vi8_16 decode_hw_codebook_16(vu8_16 v_lb, vu8_16 v_u, const vtq_hw_cb_prep *cb) {
    switch (cb->cb_kind) {
    case VTQ_TRELLIS_CB_S8_32:
        return decode_hw_s8_32_16(v_lb, v_u, cb);
    case VTQ_TRELLIS_CB_U8:
        return decode_hw_u8_16(v_lb, v_u, cb);
    case VTQ_TRELLIS_CB_AT2_16_16:
        return decode_hw_at2_16_16(v_lb, v_u, cb);
    case VTQ_TRELLIS_CB_AT2Z_32_32:
        return (cb->k_bits == 5U) ? decode_hw_at2z_32_32_k5(v_lb, v_u, cb)
                                  : decode_hw_at2z_32_32_k6(v_lb, v_u, cb);
    default:
        return v_u8_to_i8_16(v_splat_u8_16(0U));
    }
}

static inline vu8_16 compute_galois_lb(const vtq_trellis_luts *luts, uint32_t nl_idx,
                                       const uint8_t *cg, uint32_t r) {
    const uint32_t prev_r = (r + 15U) & 15U;
    const uint32_t w_prev = (uint32_t)cg[prev_r * 2U] | ((uint32_t)cg[prev_r * 2U + 1U] << 8U);
    return v_load_u8_16(luts->lh9[nl_idx][w_prev & 0x1FFU]) ^
           v_load_u8_16(luts->l0[nl_idx][cg[r * 2U + 1U]]) ^
           v_load_u8_16(luts->l1[nl_idx][cg[r * 2U + 0U]]);
}

#if defined(__AVX512BW__) && (VELRI_VTQ_VEC_F32 == 16)
static void decode_supertile_transposed_avx512_16(
    const uint8_t *st, const vtq_trellis_codec_entry *codec, const vtq_trellis_luts *luts,
    const vtq_hw_cb_prep *cb, uint32_t nl_idx, uint32_t active_k, const float *dr_band,
    float w_tile_t[VTQ_TRELLIS_TILE_COLS][VTQ_TRELLIS_SUPER_ROWS]);
#endif

/* Decode 16x256 super-tile into transposed layout `w_tile_t[col][row]` (16 KiB in L1d).
 * Optional `dr_band` pre-multiplies each output row's scale so epilogue scaling is free. */
static void decode_supertile_transposed(
    const uint8_t *st, const vtq_trellis_codec_entry *codec, const vtq_trellis_luts *luts,
    const vtq_hw_cb_prep *cb, uint32_t nl_idx, uint32_t n_rows, uint32_t active_k,
    const float *dr_band, float w_tile_t[VTQ_TRELLIS_TILE_COLS][VTQ_TRELLIS_SUPER_ROWS]) {
#if defined(__AVX512BW__) && (VELRI_VTQ_VEC_F32 == 16)
    if (n_rows == VTQ_TRELLIS_SUPER_ROWS) {
        decode_supertile_transposed_avx512_16(st, codec, luts, cb, nl_idx, active_k, dr_band,
                                              w_tile_t);
        return;
    }
#endif
    const uint32_t h_bits = codec->h_bits;
    const uint32_t hdr_off = codec->hdr_offset;
    const uint8_t *usb = st + (uint32_t)codec->st_bytes - 16U;
    const float unit_mul = codec->tab_unit * codec->usb_unit;
    float row_unit[VTQ_TRELLIS_SUPER_ROWS];
    for (uint32_t r = 0U; r < n_rows; ++r) {
        float ru = (float)usb[r] * unit_mul;
        row_unit[r] = dr_band ? (ru * dr_band[r]) : ru;
    }

    const uint32_t n_groups = (active_k + 15U) >> 4U;
    for (uint32_t g = 0U; g < n_groups; ++g) {
        const uint8_t *cg = st + (g << 5U);
        const uint32_t col_off = g << 4U;
        uint16_t hdr_g[3];
        vtq_trellis_read_hdr_g(st, hdr_off, h_bits, g, hdr_g);
        vu8_16 u_rows[VTQ_TRELLIS_SUPER_ROWS];
        unpack_u_group16(st, codec, luts, g, n_rows, u_rows);
        for (uint32_t r = 0U; r < n_rows; ++r) {
            uint32_t g_idx = vtq_trellis_gain_idx(hdr_g, h_bits, r);
            vf32_t vscale = v_splat_f32(codec->gain_f32[g_idx] * row_unit[r]);
            vu8_16 v_lb = compute_galois_lb(luts, nl_idx, cg, r);
            vtq_row16_t wf = v_i8_16_to_row16(decode_hw_codebook_16(v_lb, u_rows[r], cb));
            alignas(64) float tmp[16];
            for (uint32_t i = 0U; i < VTQ_ROW16_VECS; ++i) {
                v_store_f32(tmp + i * (uint32_t)VELRI_VTQ_VEC_F32, wf.v[i] * vscale);
            }
            for (uint32_t j = 0U; j < 16U; ++j) w_tile_t[col_off + j][r] = tmp[j];
        }
        if (n_rows < VTQ_TRELLIS_SUPER_ROWS) {
            for (uint32_t j = 0U; j < 16U; ++j) {
                for (uint32_t r = n_rows; r < VTQ_TRELLIS_SUPER_ROWS; ++r) {
                    w_tile_t[col_off + j][r] = 0.0f;
                }
            }
        }
    }
}

/* ---- Fused T=1 Decode GEMV (Zero `w_tile` Traffic, Register-Only SIMD Codebook) ---- */

static inline void gemv_acc_row16(vf32_t *acc, vi8_16 w_i8, vtq_row16_t xv, float scale) {
    vtq_row16_t wf = v_i8_16_to_row16(w_i8);
    vf32_t prod = wf.v[0] * xv.v[0];
    for (uint32_t i = 1U; i < VTQ_ROW16_VECS; ++i) {
        prod = prod + wf.v[i] * xv.v[i];
    }
    *acc = *acc + prod * v_splat_f32(scale);
}

#if defined(__AVX512BW__) && (VELRI_VTQ_VEC_F32 == 16)
alignas(64) static const uint8_t k_vtq_eo_mask_lo[64] = {
    0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
    0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02,
    0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04,
    0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08,
};
alignas(64) static const uint8_t k_vtq_eo_mask_hi[64] = {
    0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10,
    0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20,
    0x40, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40,
    0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
};

static inline vu8_64 v_load_u8_64(const uint8_t *p) {
    vu8_64 v;
    memcpy(&v, p, 64U);
    return v;
}

static inline vu8_64 v_eo4_extract(vu8_64 raw4, vu8_64 mask4, vu8_64 bit4) {
    return v_i8_to_u8_64((raw4 & mask4) == mask4) & bit4;
}

static inline vu8_64 v_galois_lb4(const vtq_trellis_luts *luts, uint32_t nl_idx,
                                  const uint8_t *cg, uint32_t r0, uint32_t r1, uint32_t r2,
                                  uint32_t r3) {
    return v_pack4_u8_16(compute_galois_lb(luts, nl_idx, cg, r0),
                         compute_galois_lb(luts, nl_idx, cg, r1),
                         compute_galois_lb(luts, nl_idx, cg, r2),
                         compute_galois_lb(luts, nl_idx, cg, r3));
}

static inline void v_acc4_avx512(vu8_64 w4, vf32_t xv, float s0, float s1, float s2, float s3,
                                 vf32_t *a0, vf32_t *a1, vf32_t *a2, vf32_t *a3) {
    vi8_16 w[4];
    v_unpack4_i8_16(w4, w);
    *a0 = *a0 + (__builtin_convertvector(w[0], vf32_t) * xv) * v_splat_f32(s0);
    *a1 = *a1 + (__builtin_convertvector(w[1], vf32_t) * xv) * v_splat_f32(s1);
    *a2 = *a2 + (__builtin_convertvector(w[2], vf32_t) * xv) * v_splat_f32(s2);
    *a3 = *a3 + (__builtin_convertvector(w[3], vf32_t) * xv) * v_splat_f32(s3);
}

static inline vu8_64 v_decode_hw4_at2_16_16(vu8_64 v_lb, vu8_64 v_u, vu8_64 ta_lo4, vu8_64 tb_lo4,
                                            vu8_64 qmax4) {
    const vu8_64 zero4 = v_splat_u8_64(0U);
    vu8_64 neg = v_i8_to_u8_64((v_u & v_splat_u8_64(4U)) != zero4);
    vu8_64 um = (v_u ^ neg) & v_splat_u8_64(3U);
    vu8_64 lb = (v_lb ^ neg) & v_splat_u8_64(15U);
    vu8_64 ia = um | v_shl_u8_64_nocarry(lb & v_splat_u8_64(3U), 2U);
    vu8_64 ib = um | (lb & v_splat_u8_64(12U));
    vu8_64 mag = v_min_u8_64(v_pshufb_64(ta_lo4, ia) + v_pshufb_64(tb_lo4, ib), qmax4);
    return (mag ^ neg) - neg;
}

static inline vu8_64 v_decode_hw4_at2z_k5(vu8_64 v_lb, vu8_64 v_u, vu8_64 ta_lo4, vu8_64 ta_hi4,
                                          vu8_64 tb_lo4, vu8_64 tb_hi4, vu8_64 qmax4) {
    const vu8_64 zero4 = v_splat_u8_64(0U);
    vu8_64 neg = v_i8_to_u8_64((v_u & v_splat_u8_64(8U)) != zero4);
    vu8_64 um = (v_u ^ neg) & v_splat_u8_64(7U);
    vu8_64 lb = (v_lb ^ neg) & v_splat_u8_64(15U);
    vu8_64 ia = um | v_shl_u8_64_nocarry(lb & v_splat_u8_64(3U), 3U);
    vu8_64 lb_hi = lb & v_splat_u8_64(12U);
    vu8_64 ib = um | (lb_hi + lb_hi);
    vu8_64 mag = v_min_u8_64(v_pshufb_32x4(ta_lo4, ta_hi4, ia) + v_pshufb_32x4(tb_lo4, tb_hi4, ib),
                             qmax4);
    return (mag ^ neg) - neg;
}

static inline vu8_64 v_decode_hw4_s8_32(vu8_64 v_lb, vu8_64 v_u, vu8_64 ta_lo4, vu8_64 ta_hi4) {
    vu8_64 va = v_pshufb_64(ta_lo4, v_lb);
    vu8_64 vb = v_pshufb_64(ta_hi4, v_lb);
    return va ^ ((va ^ vb) & (v_splat_u8_64(0U) - v_u));
}

static inline vu8_64 v_decode_hw4_u8_k3_plain(vu8_64 v_lb, vu8_64 e0, vu8_64 e1, vu8_64 eo_m,
                                              vu8_64 ta_lo4, vu8_64 ta_hi4) {
    vu8_64 neg = v_i8_to_u8_64((e0 & eo_m) == eo_m);
    vu8_64 u_mag16 = v_eo4_extract(e1, eo_m, v_splat_u8_64(16U));
    vu8_64 idx = (u_mag16 | v_lb) ^ (neg & v_splat_u8_64(31U));
    vu8_64 mag = v_pshufb_32x4(ta_lo4, ta_hi4, idx);
    return (mag ^ neg) - neg;
}

static inline void v_store4_transposed_avx512(
    vf32_t v0, vf32_t v1, vf32_t v2, vf32_t v3, uint32_t col_off, uint32_t rb,
    float w_tile_t[VTQ_TRELLIS_TILE_COLS][VTQ_TRELLIS_SUPER_ROWS]) {
    for (uint32_t c = 0U; c < 16U; ++c) {
        vf32_4 col4 = {v0[c], v1[c], v2[c], v3[c]};
        memcpy(&w_tile_t[col_off + c][rb], &col4, 16U);
    }
}

static inline void v_store8_eo_transposed_avx512(
    vu8_64 we, vu8_64 wo, const float *sc, uint32_t col_off, uint32_t rb0,
    float w_tile_t[VTQ_TRELLIS_TILE_COLS][VTQ_TRELLIS_SUPER_ROWS]) {
    vi8_16 e[4], o[4];
    v_unpack4_i8_16(we, e);
    v_unpack4_i8_16(wo, o);
    v_store4_transposed_avx512(__builtin_convertvector(e[0], vf32_t) * v_splat_f32(sc[rb0 + 0U]),
                               __builtin_convertvector(o[0], vf32_t) * v_splat_f32(sc[rb0 + 1U]),
                               __builtin_convertvector(e[1], vf32_t) * v_splat_f32(sc[rb0 + 2U]),
                               __builtin_convertvector(o[1], vf32_t) * v_splat_f32(sc[rb0 + 3U]),
                               col_off, rb0, w_tile_t);
    v_store4_transposed_avx512(__builtin_convertvector(e[2], vf32_t) * v_splat_f32(sc[rb0 + 4U]),
                               __builtin_convertvector(o[2], vf32_t) * v_splat_f32(sc[rb0 + 5U]),
                               __builtin_convertvector(e[3], vf32_t) * v_splat_f32(sc[rb0 + 6U]),
                               __builtin_convertvector(o[3], vf32_t) * v_splat_f32(sc[rb0 + 7U]),
                               col_off, rb0 + 4U, w_tile_t);
}

static void decode_supertile_transposed_avx512_16(
    const uint8_t *st, const vtq_trellis_codec_entry *codec, const vtq_trellis_luts *luts,
    const vtq_hw_cb_prep *cb, uint32_t nl_idx, uint32_t active_k, const float *dr_band,
    float w_tile_t[VTQ_TRELLIS_TILE_COLS][VTQ_TRELLIS_SUPER_ROWS]) {
    const uint32_t h_bits = codec->h_bits;
    const uint32_t hdr_off = codec->hdr_offset;
    const uint32_t cb_kind = cb->cb_kind;
    const uint32_t k_bits = cb->k_bits;
    const uint32_t u_layout = codec->u_layout;
    const uint32_t fk = codec->frac_kind;
    const uint8_t *usb = st + (uint32_t)codec->st_bytes - 16U;
    const float unit_mul = codec->tab_unit * codec->usb_unit;

    float row_unit[16];
    for (uint32_t r = 0U; r < 16U; ++r) {
        float ru = (float)usb[r] * unit_mul;
        row_unit[r] = dr_band ? (ru * dr_band[r]) : ru;
    }

    const vu8_64 ta_lo4 = v_broadcast16_to_64(cb->ta_lo);
    const vu8_64 ta_hi4 = v_broadcast16_to_64(cb->ta_hi);
    const vu8_64 tb_lo4 = v_broadcast16_to_64(cb->tb_lo);
    const vu8_64 tb_hi4 = v_broadcast16_to_64(cb->tb_hi);
    const vu8_64 qmax4 = v_broadcast16_to_64(cb->qmax_v);
    const vu8_64 eo_mlo = v_load_u8_64(k_vtq_eo_mask_lo);
    const vu8_64 eo_mhi = v_load_u8_64(k_vtq_eo_mask_hi);
    const vu8_64 zero4 = v_splat_u8_64(0U);

    const bool fast_fmt31 = (cb_kind == VTQ_TRELLIS_CB_U8 &&
                             u_layout == VTQ_TRELLIS_U_GENERAL_EO_LSB &&
                             fk == VTQ_TRELLIS_FRAC_PLAIN && k_bits == 3U && codec->nl == 16U);
    const bool fast_fmt35 = (cb_kind == VTQ_TRELLIS_CB_AT2_16_16 &&
                             u_layout == VTQ_TRELLIS_U_GENERAL_EO_LSB &&
                             fk == VTQ_TRELLIS_FRAC_GOSSET84 && k_bits == 4U && codec->nl == 16U);
    const bool fast_fmt45 = (cb_kind == VTQ_TRELLIS_CB_AT2Z_32_32 &&
                             u_layout == VTQ_TRELLIS_U_GENERAL_EO_LSB &&
                             fk == VTQ_TRELLIS_FRAC_GOSSET84 && k_bits == 5U && codec->nl == 16U);
    const bool fast_fmt15 = (cb_kind == VTQ_TRELLIS_CB_S8_32 &&
                             u_layout == VTQ_TRELLIS_U_LSB_ONLY &&
                             fk == VTQ_TRELLIS_FRAC_GOSSET84 && codec->nl == 16U);

    const uint32_t n_groups = (active_k + 15U) >> 4U;
    for (uint32_t g = 0U; g < n_groups; ++g) {
        const uint8_t *cg = st + (g << 5U);
        const uint32_t col_off = g << 4U;
        uint16_t hdr_g[3];
        vtq_trellis_read_hdr_g(st, hdr_off, h_bits, g, hdr_g);
        float sc[16];
        if (h_bits == 1U) {
            uint32_t h0 = hdr_g[0];
            for (uint32_t r = 0U; r < 16U; ++r) sc[r] = codec->gain_f32[(h0 >> r) & 1U] * row_unit[r];
        } else if (h_bits == 2U) {
            uint32_t h0 = hdr_g[0], h1 = hdr_g[1];
            for (uint32_t r = 0U; r < 16U; ++r) {
                sc[r] = codec->gain_f32[((h0 >> r) & 1U) | (((h1 >> r) & 1U) << 1U)] * row_unit[r];
            }
        } else {
            uint32_t h0 = hdr_g[0], h1 = hdr_g[1], h2 = hdr_g[2];
            for (uint32_t r = 0U; r < 16U; ++r) {
                sc[r] = codec->gain_f32[((h0 >> r) & 1U) | (((h1 >> r) & 1U) << 1U) |
                                        (((h2 >> r) & 1U) << 2U)] * row_unit[r];
            }
        }

        if (fast_fmt31) {
            /* Ultra-hot path: fmt 31 (VTQ_300: u8, k=3, PLAIN, 2 EO planes; 88.5% of Qwen4 MoE). */
            const uint8_t *p0 = st + 512U + (g << 5U);
            const uint8_t *p1 = st + 1024U + (g << 5U);
            vu8_64 e0e = v_broadcast16_to_64(v_load_u8_16(p0));
            vu8_64 e0o = v_broadcast16_to_64(v_load_u8_16(p0 + 16U));
            vu8_64 e1e = v_broadcast16_to_64(v_load_u8_16(p1));
            vu8_64 e1o = v_broadcast16_to_64(v_load_u8_16(p1 + 16U));
            v_store8_eo_transposed_avx512(
                v_decode_hw4_u8_k3_plain(v_galois_lb4(luts, nl_idx, cg, 0, 2, 4, 6), e0e, e1e, eo_mlo, ta_lo4, ta_hi4),
                v_decode_hw4_u8_k3_plain(v_galois_lb4(luts, nl_idx, cg, 1, 3, 5, 7), e0o, e1o, eo_mlo, ta_lo4, ta_hi4),
                sc, col_off, 0U, w_tile_t);
            v_store8_eo_transposed_avx512(
                v_decode_hw4_u8_k3_plain(v_galois_lb4(luts, nl_idx, cg, 8, 10, 12, 14), e0e, e1e, eo_mhi, ta_lo4, ta_hi4),
                v_decode_hw4_u8_k3_plain(v_galois_lb4(luts, nl_idx, cg, 9, 11, 13, 15), e0o, e1o, eo_mhi, ta_lo4, ta_hi4),
                sc, col_off, 8U, w_tile_t);
            continue;
        }
        if (fast_fmt35) {
            const uint8_t *p0 = st + 512U + (g << 5U);
            const uint8_t *p1 = st + 1024U + (g << 5U);
            const uint8_t *gp = st + 1536U + (g << 4U);
            vu8_64 e0e = v_broadcast16_to_64(v_load_u8_16(p0));
            vu8_64 e0o = v_broadcast16_to_64(v_load_u8_16(p0 + 16U));
            vu8_64 e1e = v_broadcast16_to_64(v_load_u8_16(p1));
            vu8_64 e1o = v_broadcast16_to_64(v_load_u8_16(p1 + 16U));
            const vu8_64 b4 = v_splat_u8_64(4U), b2 = v_splat_u8_64(2U);

            vu8_64 uel = v_eo4_extract(e0e, eo_mlo, b4) | v_eo4_extract(e1e, eo_mlo, b2) |
                         v_pack4_u8_16(v_load_u8_16(luts->ham_lut[gp[0]]),
                                       v_load_u8_16(luts->ham_lut[gp[2]]),
                                       v_load_u8_16(luts->ham_lut[gp[4]]),
                                       v_load_u8_16(luts->ham_lut[gp[6]]));
            vu8_64 uol = v_eo4_extract(e0o, eo_mlo, b4) | v_eo4_extract(e1o, eo_mlo, b2) |
                         v_pack4_u8_16(v_load_u8_16(luts->ham_lut[gp[1]]),
                                       v_load_u8_16(luts->ham_lut[gp[3]]),
                                       v_load_u8_16(luts->ham_lut[gp[5]]),
                                       v_load_u8_16(luts->ham_lut[gp[7]]));
            v_store8_eo_transposed_avx512(
                v_decode_hw4_at2_16_16(v_galois_lb4(luts, nl_idx, cg, 0, 2, 4, 6), uel, ta_lo4, tb_lo4, qmax4),
                v_decode_hw4_at2_16_16(v_galois_lb4(luts, nl_idx, cg, 1, 3, 5, 7), uol, ta_lo4, tb_lo4, qmax4),
                sc, col_off, 0U, w_tile_t);

            vu8_64 ueh = v_eo4_extract(e0e, eo_mhi, b4) | v_eo4_extract(e1e, eo_mhi, b2) |
                         v_pack4_u8_16(v_load_u8_16(luts->ham_lut[gp[8]]),
                                       v_load_u8_16(luts->ham_lut[gp[10]]),
                                       v_load_u8_16(luts->ham_lut[gp[12]]),
                                       v_load_u8_16(luts->ham_lut[gp[14]]));
            vu8_64 uoh = v_eo4_extract(e0o, eo_mhi, b4) | v_eo4_extract(e1o, eo_mhi, b2) |
                         v_pack4_u8_16(v_load_u8_16(luts->ham_lut[gp[9]]),
                                       v_load_u8_16(luts->ham_lut[gp[11]]),
                                       v_load_u8_16(luts->ham_lut[gp[13]]),
                                       v_load_u8_16(luts->ham_lut[gp[15]]));
            v_store8_eo_transposed_avx512(
                v_decode_hw4_at2_16_16(v_galois_lb4(luts, nl_idx, cg, 8, 10, 12, 14), ueh, ta_lo4, tb_lo4, qmax4),
                v_decode_hw4_at2_16_16(v_galois_lb4(luts, nl_idx, cg, 9, 11, 13, 15), uoh, ta_lo4, tb_lo4, qmax4),
                sc, col_off, 8U, w_tile_t);
            continue;
        }
        if (fast_fmt45) {
            const uint8_t *p0 = st + 512U + (g << 5U);
            const uint8_t *p1 = st + 1024U + (g << 5U);
            const uint8_t *p2 = st + 1536U + (g << 5U);
            const uint8_t *gp = st + 2048U + (g << 4U);
            vu8_64 e0e = v_broadcast16_to_64(v_load_u8_16(p0));
            vu8_64 e0o = v_broadcast16_to_64(v_load_u8_16(p0 + 16U));
            vu8_64 e1e = v_broadcast16_to_64(v_load_u8_16(p1));
            vu8_64 e1o = v_broadcast16_to_64(v_load_u8_16(p1 + 16U));
            vu8_64 e2e = v_broadcast16_to_64(v_load_u8_16(p2));
            vu8_64 e2o = v_broadcast16_to_64(v_load_u8_16(p2 + 16U));
            const vu8_64 b8 = v_splat_u8_64(8U), b4 = v_splat_u8_64(4U), b2 = v_splat_u8_64(2U);

            vu8_64 uel = v_eo4_extract(e0e, eo_mlo, b8) | v_eo4_extract(e1e, eo_mlo, b4) |
                         v_eo4_extract(e2e, eo_mlo, b2) |
                         v_pack4_u8_16(v_load_u8_16(luts->ham_lut[gp[0]]),
                                       v_load_u8_16(luts->ham_lut[gp[2]]),
                                       v_load_u8_16(luts->ham_lut[gp[4]]),
                                       v_load_u8_16(luts->ham_lut[gp[6]]));
            vu8_64 uol = v_eo4_extract(e0o, eo_mlo, b8) | v_eo4_extract(e1o, eo_mlo, b4) |
                         v_eo4_extract(e2o, eo_mlo, b2) |
                         v_pack4_u8_16(v_load_u8_16(luts->ham_lut[gp[1]]),
                                       v_load_u8_16(luts->ham_lut[gp[3]]),
                                       v_load_u8_16(luts->ham_lut[gp[5]]),
                                       v_load_u8_16(luts->ham_lut[gp[7]]));
            v_store8_eo_transposed_avx512(
                v_decode_hw4_at2z_k5(v_galois_lb4(luts, nl_idx, cg, 0, 2, 4, 6), uel, ta_lo4, ta_hi4, tb_lo4, tb_hi4, qmax4),
                v_decode_hw4_at2z_k5(v_galois_lb4(luts, nl_idx, cg, 1, 3, 5, 7), uol, ta_lo4, ta_hi4, tb_lo4, tb_hi4, qmax4),
                sc, col_off, 0U, w_tile_t);

            vu8_64 ueh = v_eo4_extract(e0e, eo_mhi, b8) | v_eo4_extract(e1e, eo_mhi, b4) |
                         v_eo4_extract(e2e, eo_mhi, b2) |
                         v_pack4_u8_16(v_load_u8_16(luts->ham_lut[gp[8]]),
                                       v_load_u8_16(luts->ham_lut[gp[10]]),
                                       v_load_u8_16(luts->ham_lut[gp[12]]),
                                       v_load_u8_16(luts->ham_lut[gp[14]]));
            vu8_64 uoh = v_eo4_extract(e0o, eo_mhi, b8) | v_eo4_extract(e1o, eo_mhi, b4) |
                         v_eo4_extract(e2o, eo_mhi, b2) |
                         v_pack4_u8_16(v_load_u8_16(luts->ham_lut[gp[9]]),
                                       v_load_u8_16(luts->ham_lut[gp[11]]),
                                       v_load_u8_16(luts->ham_lut[gp[13]]),
                                       v_load_u8_16(luts->ham_lut[gp[15]]));
            v_store8_eo_transposed_avx512(
                v_decode_hw4_at2z_k5(v_galois_lb4(luts, nl_idx, cg, 8, 10, 12, 14), ueh, ta_lo4, ta_hi4, tb_lo4, tb_hi4, qmax4),
                v_decode_hw4_at2z_k5(v_galois_lb4(luts, nl_idx, cg, 9, 11, 13, 15), uoh, ta_lo4, ta_hi4, tb_lo4, tb_hi4, qmax4),
                sc, col_off, 8U, w_tile_t);
            continue;
        }
        if (fast_fmt15) {
            const uint8_t *gp = st + 512U + (g << 4U);
            for (uint32_t rb = 0U; rb < 16U; rb += 4U) {
                vu8_64 u = v_pack4_u8_16(v_load_u8_16(luts->ham_lut[gp[rb + 0U]]),
                                         v_load_u8_16(luts->ham_lut[gp[rb + 1U]]),
                                         v_load_u8_16(luts->ham_lut[gp[rb + 2U]]),
                                         v_load_u8_16(luts->ham_lut[gp[rb + 3U]]));
                vu8_64 w4 = v_decode_hw4_s8_32(
                    v_galois_lb4(luts, nl_idx, cg, rb + 0U, rb + 1U, rb + 2U, rb + 3U), u, ta_lo4,
                    ta_hi4);
                vi8_16 wi[4];
                v_unpack4_i8_16(w4, wi);
                v_store4_transposed_avx512(
                    __builtin_convertvector(wi[0], vf32_t) * v_splat_f32(sc[rb + 0U]),
                    __builtin_convertvector(wi[1], vf32_t) * v_splat_f32(sc[rb + 1U]),
                    __builtin_convertvector(wi[2], vf32_t) * v_splat_f32(sc[rb + 2U]),
                    __builtin_convertvector(wi[3], vf32_t) * v_splat_f32(sc[rb + 3U]),
                    col_off, rb, w_tile_t);
            }
            continue;
        }

        vu8_16 u_rows[16];
        unpack_u_group16(st, codec, luts, g, 16U, u_rows);
        for (uint32_t rb = 0U; rb < 16U; rb += 4U) {
            vu8_64 v_lb = v_galois_lb4(luts, nl_idx, cg, rb + 0U, rb + 1U, rb + 2U, rb + 3U);
            vu8_64 v_u = v_pack4_u8_16(u_rows[rb + 0U], u_rows[rb + 1U],
                                       u_rows[rb + 2U], u_rows[rb + 3U]);
            vu8_64 w4;
            if (cb_kind == VTQ_TRELLIS_CB_AT2_16_16) {
                w4 = v_decode_hw4_at2_16_16(v_lb, v_u, ta_lo4, tb_lo4, qmax4);
            } else if (cb_kind == VTQ_TRELLIS_CB_AT2Z_32_32) {
                if (k_bits == 5U) {
                    w4 = v_decode_hw4_at2z_k5(v_lb, v_u, ta_lo4, ta_hi4, tb_lo4, tb_hi4, qmax4);
                } else {
                    vu8_64 neg = v_i8_to_u8_64((v_u & v_splat_u8_64(16U)) != zero4);
                    vu8_64 um = (v_u ^ neg) & v_splat_u8_64(15U);
                    vu8_64 lb = (v_lb ^ neg) & v_splat_u8_64(15U);
                    vu8_64 ia = um | v_shl_u8_64_nocarry(lb & v_splat_u8_64(1U), 4U);
                    vu8_64 lb_hi = lb & v_splat_u8_64(14U);
                    vu8_64 ib = v_shr_u8_64_mask(um, 2U, 3U) | (lb_hi + lb_hi);
                    vu8_64 mag = v_min_u8_64(
                        v_pshufb_32x4(ta_lo4, ta_hi4, ia) + v_pshufb_32x4(tb_lo4, tb_hi4, ib),
                        qmax4);
                    w4 = (mag ^ neg) - neg;
                }
            } else if (cb_kind == VTQ_TRELLIS_CB_S8_32) {
                w4 = v_decode_hw4_s8_32(v_lb, v_u, ta_lo4, ta_hi4);
            } else {
                vu8_64 neg = v_i8_to_u8_64((v_u & v_splat_u8_64(cb->sign_bit)) != zero4);
                vu8_64 u_mag = v_u & v_splat_u8_64(cb->u_mag_mask);
                vu8_64 idx = (v_shl_u8_64_nocarry(u_mag, cb->nl_shift) | v_lb) ^
                             (neg & v_splat_u8_64(cb->m_mag_m1));
                vu8_64 mag = (cb->m_mag_m1 < 16U) ? v_pshufb_64(ta_lo4, idx)
                                                  : v_pshufb_32x4(ta_lo4, ta_hi4, idx);
                w4 = (mag ^ neg) - neg;
            }
            vi8_16 wi[4];
            v_unpack4_i8_16(w4, wi);
            v_store4_transposed_avx512(
                __builtin_convertvector(wi[0], vf32_t) * v_splat_f32(sc[rb + 0U]),
                __builtin_convertvector(wi[1], vf32_t) * v_splat_f32(sc[rb + 1U]),
                __builtin_convertvector(wi[2], vf32_t) * v_splat_f32(sc[rb + 2U]),
                __builtin_convertvector(wi[3], vf32_t) * v_splat_f32(sc[rb + 3U]),
                col_off, rb, w_tile_t);
        }
    }
}

static inline void gemv_band_t1_avx512_16(const float *x, uint32_t x_cols, const uint8_t *bg_base,
                                          uint32_t nsb, const vtq_trellis_codec_entry *codec,
                                          const vtq_trellis_luts *luts, const vtq_hw_cb_prep *cb,
                                          uint32_t nl_idx, float *yt) {
    const uint32_t h_bits = codec->h_bits;
    const uint32_t hdr_off = codec->hdr_offset;
    const uint32_t st_bytes = codec->st_bytes;
    const float unit_mul = codec->tab_unit * codec->usb_unit;
    const uint8_t cb_kind = cb->cb_kind;
    const uint8_t k_bits = cb->k_bits;
    const uint8_t u_layout = codec->u_layout;
    const uint8_t fk = codec->frac_kind;
    const vu8_64 ta_lo4 = v_broadcast16_to_64(cb->ta_lo);
    const vu8_64 ta_hi4 = v_broadcast16_to_64(cb->ta_hi);
    const vu8_64 tb_lo4 = v_broadcast16_to_64(cb->tb_lo);
    const vu8_64 tb_hi4 = v_broadcast16_to_64(cb->tb_hi);
    const vu8_64 qmax4 = v_broadcast16_to_64(cb->qmax_v);
    const vu8_64 zero4 = v_splat_u8_64(0U);
    const vu8_64 eo_mlo = v_load_u8_64(k_vtq_eo_mask_lo);
    const vu8_64 eo_mhi = v_load_u8_64(k_vtq_eo_mask_hi);

    vf32_t a0 = v_splat_f32(0.0f), a1 = v_splat_f32(0.0f), a2 = v_splat_f32(0.0f), a3 = v_splat_f32(0.0f);
    vf32_t a4 = v_splat_f32(0.0f), a5 = v_splat_f32(0.0f), a6 = v_splat_f32(0.0f), a7 = v_splat_f32(0.0f);
    vf32_t a8 = v_splat_f32(0.0f), a9 = v_splat_f32(0.0f), a10 = v_splat_f32(0.0f), a11 = v_splat_f32(0.0f);
    vf32_t a12 = v_splat_f32(0.0f), a13 = v_splat_f32(0.0f), a14 = v_splat_f32(0.0f), a15 = v_splat_f32(0.0f);

    const bool fast_fmt31 = (cb_kind == VTQ_TRELLIS_CB_U8 &&
                             u_layout == VTQ_TRELLIS_U_GENERAL_EO_LSB &&
                             fk == VTQ_TRELLIS_FRAC_PLAIN && k_bits == 3U &&
                             codec->nl == 16U);
    const bool fast_fmt35 = (cb_kind == VTQ_TRELLIS_CB_AT2_16_16 &&
                             u_layout == VTQ_TRELLIS_U_GENERAL_EO_LSB &&
                             fk == VTQ_TRELLIS_FRAC_GOSSET84 && k_bits == 4U &&
                             codec->nl == 16U);
    const bool fast_fmt45 = (cb_kind == VTQ_TRELLIS_CB_AT2Z_32_32 &&
                             u_layout == VTQ_TRELLIS_U_GENERAL_EO_LSB &&
                             fk == VTQ_TRELLIS_FRAC_GOSSET84 && k_bits == 5U &&
                             codec->nl == 16U);
    const bool fast_fmt15 = (cb_kind == VTQ_TRELLIS_CB_S8_32 &&
                             u_layout == VTQ_TRELLIS_U_LSB_ONLY &&
                             fk == VTQ_TRELLIS_FRAC_GOSSET84 && codec->nl == 16U);

    for (uint32_t sb = 0U; sb < nsb; ++sb) {
        uint32_t sb_col = sb * VTQ_TRELLIS_TILE_COLS;
        if (sb_col >= x_cols) break;
        const uint8_t *st = bg_base + (size_t)sb * (size_t)st_bytes;
        if (sb + 1U < nsb) {
            const uint8_t *next_st = st + (size_t)st_bytes;
            for (uint32_t po = 0U; po < st_bytes; po += 256U) {
                __builtin_prefetch(next_st + po, 0, 0);
            }
        }
        const uint8_t *usb = st + st_bytes - 16U;
        float row_unit[16];
        for (uint32_t r = 0U; r < 16U; ++r) row_unit[r] = (float)usb[r] * unit_mul;

        for (uint32_t g = 0U; g < 16U; ++g) {
            uint32_t col_base = sb_col + (g << 4U);
            if (col_base >= x_cols) break;
            alignas(64) float x_tmp[16] = {0.0f};
            const float *xg = x + col_base;
            if (col_base + 16U > x_cols) {
                memcpy(x_tmp, x + col_base, (size_t)(x_cols - col_base) * sizeof(float));
                xg = x_tmp;
            }
            vf32_t xv = v_load_f32(xg);

            const uint8_t *cg = st + (g << 5U);
            uint16_t hdr_g[3];
            vtq_trellis_read_hdr_g(st, hdr_off, h_bits, g, hdr_g);
            float sc[16];
            if (h_bits == 1U) {
                uint32_t h0 = hdr_g[0];
                for (uint32_t r = 0U; r < 16U; ++r) sc[r] = codec->gain_f32[(h0 >> r) & 1U] * row_unit[r];
            } else if (h_bits == 2U) {
                uint32_t h0 = hdr_g[0], h1 = hdr_g[1];
                for (uint32_t r = 0U; r < 16U; ++r) {
                    sc[r] = codec->gain_f32[((h0 >> r) & 1U) | (((h1 >> r) & 1U) << 1U)] * row_unit[r];
                }
            } else {
                uint32_t h0 = hdr_g[0], h1 = hdr_g[1], h2 = hdr_g[2];
                for (uint32_t r = 0U; r < 16U; ++r) {
                    sc[r] = codec->gain_f32[((h0 >> r) & 1U) | (((h1 >> r) & 1U) << 1U) |
                                            (((h2 >> r) & 1U) << 2U)] * row_unit[r];
                }
            }

            if (fast_fmt31) {
                /* Zero-stack 4-row-wide ZMM fast path: fmt 31 (VTQ_300: EO1 + EO0 + U8). */
                const uint8_t *p0 = st + 512U + (g << 5U);
                const uint8_t *p1 = st + 1024U + (g << 5U);
                vu8_64 e0e = v_broadcast16_to_64(v_load_u8_16(p0));
                vu8_64 e0o = v_broadcast16_to_64(v_load_u8_16(p0 + 16U));
                vu8_64 e1e = v_broadcast16_to_64(v_load_u8_16(p1));
                vu8_64 e1o = v_broadcast16_to_64(v_load_u8_16(p1 + 16U));

                v_acc4_avx512(
                    v_decode_hw4_u8_k3_plain(v_galois_lb4(luts, nl_idx, cg, 0, 2, 4, 6), e0e, e1e,
                                             eo_mlo, ta_lo4, ta_hi4),
                    xv, sc[0], sc[2], sc[4], sc[6], &a0, &a2, &a4, &a6);
                v_acc4_avx512(
                    v_decode_hw4_u8_k3_plain(v_galois_lb4(luts, nl_idx, cg, 1, 3, 5, 7), e0o, e1o,
                                             eo_mlo, ta_lo4, ta_hi4),
                    xv, sc[1], sc[3], sc[5], sc[7], &a1, &a3, &a5, &a7);
                v_acc4_avx512(
                    v_decode_hw4_u8_k3_plain(v_galois_lb4(luts, nl_idx, cg, 8, 10, 12, 14), e0e, e1e,
                                             eo_mhi, ta_lo4, ta_hi4),
                    xv, sc[8], sc[10], sc[12], sc[14], &a8, &a10, &a12, &a14);
                v_acc4_avx512(
                    v_decode_hw4_u8_k3_plain(v_galois_lb4(luts, nl_idx, cg, 9, 11, 13, 15), e0o, e1o,
                                             eo_mhi, ta_lo4, ta_hi4),
                    xv, sc[9], sc[11], sc[13], sc[15], &a9, &a11, &a13, &a15);
                continue;
            }
            if (fast_fmt35) {
                /* Zero-stack 4-row-wide ZMM fast path: EO2 + EO1 + Gosset84 + AT2_16_16. */
                const uint8_t *p0 = st + 512U + (g << 5U);
                const uint8_t *p1 = st + 1024U + (g << 5U);
                const uint8_t *gp = st + 1536U + (g << 4U);
                vu8_64 e0e = v_broadcast16_to_64(v_load_u8_16(p0));
                vu8_64 e0o = v_broadcast16_to_64(v_load_u8_16(p0 + 16U));
                vu8_64 e1e = v_broadcast16_to_64(v_load_u8_16(p1));
                vu8_64 e1o = v_broadcast16_to_64(v_load_u8_16(p1 + 16U));
                const vu8_64 b4 = v_splat_u8_64(4U), b2 = v_splat_u8_64(2U);

                /* Even low rows: 0, 2, 4, 6 */
                {
                    vu8_64 u = v_eo4_extract(e0e, eo_mlo, b4) | v_eo4_extract(e1e, eo_mlo, b2) |
                               v_pack4_u8_16(v_load_u8_16(luts->ham_lut[gp[0]]),
                                             v_load_u8_16(luts->ham_lut[gp[2]]),
                                             v_load_u8_16(luts->ham_lut[gp[4]]),
                                             v_load_u8_16(luts->ham_lut[gp[6]]));
                    vu8_64 w = v_decode_hw4_at2_16_16(v_galois_lb4(luts, nl_idx, cg, 0, 2, 4, 6),
                                                      u, ta_lo4, tb_lo4, qmax4);
                    v_acc4_avx512(w, xv, sc[0], sc[2], sc[4], sc[6], &a0, &a2, &a4, &a6);
                }
                /* Odd low rows: 1, 3, 5, 7 */
                {
                    vu8_64 u = v_eo4_extract(e0o, eo_mlo, b4) | v_eo4_extract(e1o, eo_mlo, b2) |
                               v_pack4_u8_16(v_load_u8_16(luts->ham_lut[gp[1]]),
                                             v_load_u8_16(luts->ham_lut[gp[3]]),
                                             v_load_u8_16(luts->ham_lut[gp[5]]),
                                             v_load_u8_16(luts->ham_lut[gp[7]]));
                    vu8_64 w = v_decode_hw4_at2_16_16(v_galois_lb4(luts, nl_idx, cg, 1, 3, 5, 7),
                                                      u, ta_lo4, tb_lo4, qmax4);
                    v_acc4_avx512(w, xv, sc[1], sc[3], sc[5], sc[7], &a1, &a3, &a5, &a7);
                }
                /* Even high rows: 8, 10, 12, 14 */
                {
                    vu8_64 u = v_eo4_extract(e0e, eo_mhi, b4) | v_eo4_extract(e1e, eo_mhi, b2) |
                               v_pack4_u8_16(v_load_u8_16(luts->ham_lut[gp[8]]),
                                             v_load_u8_16(luts->ham_lut[gp[10]]),
                                             v_load_u8_16(luts->ham_lut[gp[12]]),
                                             v_load_u8_16(luts->ham_lut[gp[14]]));
                    vu8_64 w = v_decode_hw4_at2_16_16(v_galois_lb4(luts, nl_idx, cg, 8, 10, 12, 14),
                                                      u, ta_lo4, tb_lo4, qmax4);
                    v_acc4_avx512(w, xv, sc[8], sc[10], sc[12], sc[14], &a8, &a10, &a12, &a14);
                }
                /* Odd high rows: 9, 11, 13, 15 */
                {
                    vu8_64 u = v_eo4_extract(e0o, eo_mhi, b4) | v_eo4_extract(e1o, eo_mhi, b2) |
                               v_pack4_u8_16(v_load_u8_16(luts->ham_lut[gp[9]]),
                                             v_load_u8_16(luts->ham_lut[gp[11]]),
                                             v_load_u8_16(luts->ham_lut[gp[13]]),
                                             v_load_u8_16(luts->ham_lut[gp[15]]));
                    vu8_64 w = v_decode_hw4_at2_16_16(v_galois_lb4(luts, nl_idx, cg, 9, 11, 13, 15),
                                                      u, ta_lo4, tb_lo4, qmax4);
                    v_acc4_avx512(w, xv, sc[9], sc[11], sc[13], sc[15], &a9, &a11, &a13, &a15);
                }
                continue;
            }
            if (fast_fmt45) {
                /* Zero-stack 4-row-wide ZMM fast path: EO3 + EO2 + EO1 + Gosset84 + AT2Z_32_32(k5). */
                const uint8_t *p0 = st + 512U + (g << 5U);
                const uint8_t *p1 = st + 1024U + (g << 5U);
                const uint8_t *p2 = st + 1536U + (g << 5U);
                const uint8_t *gp = st + 2048U + (g << 4U);
                vu8_64 e0e = v_broadcast16_to_64(v_load_u8_16(p0));
                vu8_64 e0o = v_broadcast16_to_64(v_load_u8_16(p0 + 16U));
                vu8_64 e1e = v_broadcast16_to_64(v_load_u8_16(p1));
                vu8_64 e1o = v_broadcast16_to_64(v_load_u8_16(p1 + 16U));
                vu8_64 e2e = v_broadcast16_to_64(v_load_u8_16(p2));
                vu8_64 e2o = v_broadcast16_to_64(v_load_u8_16(p2 + 16U));
                const vu8_64 b8 = v_splat_u8_64(8U), b4 = v_splat_u8_64(4U), b2 = v_splat_u8_64(2U);

                {
                    vu8_64 u = v_eo4_extract(e0e, eo_mlo, b8) | v_eo4_extract(e1e, eo_mlo, b4) |
                               v_eo4_extract(e2e, eo_mlo, b2) |
                               v_pack4_u8_16(v_load_u8_16(luts->ham_lut[gp[0]]),
                                             v_load_u8_16(luts->ham_lut[gp[2]]),
                                             v_load_u8_16(luts->ham_lut[gp[4]]),
                                             v_load_u8_16(luts->ham_lut[gp[6]]));
                    vu8_64 w = v_decode_hw4_at2z_k5(v_galois_lb4(luts, nl_idx, cg, 0, 2, 4, 6), u,
                                                    ta_lo4, ta_hi4, tb_lo4, tb_hi4, qmax4);
                    v_acc4_avx512(w, xv, sc[0], sc[2], sc[4], sc[6], &a0, &a2, &a4, &a6);
                }
                {
                    vu8_64 u = v_eo4_extract(e0o, eo_mlo, b8) | v_eo4_extract(e1o, eo_mlo, b4) |
                               v_eo4_extract(e2o, eo_mlo, b2) |
                               v_pack4_u8_16(v_load_u8_16(luts->ham_lut[gp[1]]),
                                             v_load_u8_16(luts->ham_lut[gp[3]]),
                                             v_load_u8_16(luts->ham_lut[gp[5]]),
                                             v_load_u8_16(luts->ham_lut[gp[7]]));
                    vu8_64 w = v_decode_hw4_at2z_k5(v_galois_lb4(luts, nl_idx, cg, 1, 3, 5, 7), u,
                                                    ta_lo4, ta_hi4, tb_lo4, tb_hi4, qmax4);
                    v_acc4_avx512(w, xv, sc[1], sc[3], sc[5], sc[7], &a1, &a3, &a5, &a7);
                }
                {
                    vu8_64 u = v_eo4_extract(e0e, eo_mhi, b8) | v_eo4_extract(e1e, eo_mhi, b4) |
                               v_eo4_extract(e2e, eo_mhi, b2) |
                               v_pack4_u8_16(v_load_u8_16(luts->ham_lut[gp[8]]),
                                             v_load_u8_16(luts->ham_lut[gp[10]]),
                                             v_load_u8_16(luts->ham_lut[gp[12]]),
                                             v_load_u8_16(luts->ham_lut[gp[14]]));
                    vu8_64 w = v_decode_hw4_at2z_k5(v_galois_lb4(luts, nl_idx, cg, 8, 10, 12, 14), u,
                                                    ta_lo4, ta_hi4, tb_lo4, tb_hi4, qmax4);
                    v_acc4_avx512(w, xv, sc[8], sc[10], sc[12], sc[14], &a8, &a10, &a12, &a14);
                }
                {
                    vu8_64 u = v_eo4_extract(e0o, eo_mhi, b8) | v_eo4_extract(e1o, eo_mhi, b4) |
                               v_eo4_extract(e2o, eo_mhi, b2) |
                               v_pack4_u8_16(v_load_u8_16(luts->ham_lut[gp[9]]),
                                             v_load_u8_16(luts->ham_lut[gp[11]]),
                                             v_load_u8_16(luts->ham_lut[gp[13]]),
                                             v_load_u8_16(luts->ham_lut[gp[15]]));
                    vu8_64 w = v_decode_hw4_at2z_k5(v_galois_lb4(luts, nl_idx, cg, 9, 11, 13, 15), u,
                                                    ta_lo4, ta_hi4, tb_lo4, tb_hi4, qmax4);
                    v_acc4_avx512(w, xv, sc[9], sc[11], sc[13], sc[15], &a9, &a11, &a13, &a15);
                }
                continue;
            }
            if (fast_fmt15) {
                /* Zero-stack 4-row-wide ZMM fast path: Gosset84 + S8_32. */
                const uint8_t *gp = st + 512U + (g << 4U);
                {
                    vu8_64 u = v_pack4_u8_16(v_load_u8_16(luts->ham_lut[gp[0]]),
                                             v_load_u8_16(luts->ham_lut[gp[1]]),
                                             v_load_u8_16(luts->ham_lut[gp[2]]),
                                             v_load_u8_16(luts->ham_lut[gp[3]]));
                    vu8_64 w = v_decode_hw4_s8_32(v_galois_lb4(luts, nl_idx, cg, 0, 1, 2, 3), u,
                                                  ta_lo4, ta_hi4);
                    v_acc4_avx512(w, xv, sc[0], sc[1], sc[2], sc[3], &a0, &a1, &a2, &a3);
                }
                {
                    vu8_64 u = v_pack4_u8_16(v_load_u8_16(luts->ham_lut[gp[4]]),
                                             v_load_u8_16(luts->ham_lut[gp[5]]),
                                             v_load_u8_16(luts->ham_lut[gp[6]]),
                                             v_load_u8_16(luts->ham_lut[gp[7]]));
                    vu8_64 w = v_decode_hw4_s8_32(v_galois_lb4(luts, nl_idx, cg, 4, 5, 6, 7), u,
                                                  ta_lo4, ta_hi4);
                    v_acc4_avx512(w, xv, sc[4], sc[5], sc[6], sc[7], &a4, &a5, &a6, &a7);
                }
                {
                    vu8_64 u = v_pack4_u8_16(v_load_u8_16(luts->ham_lut[gp[8]]),
                                             v_load_u8_16(luts->ham_lut[gp[9]]),
                                             v_load_u8_16(luts->ham_lut[gp[10]]),
                                             v_load_u8_16(luts->ham_lut[gp[11]]));
                    vu8_64 w = v_decode_hw4_s8_32(v_galois_lb4(luts, nl_idx, cg, 8, 9, 10, 11), u,
                                                  ta_lo4, ta_hi4);
                    v_acc4_avx512(w, xv, sc[8], sc[9], sc[10], sc[11], &a8, &a9, &a10, &a11);
                }
                {
                    vu8_64 u = v_pack4_u8_16(v_load_u8_16(luts->ham_lut[gp[12]]),
                                             v_load_u8_16(luts->ham_lut[gp[13]]),
                                             v_load_u8_16(luts->ham_lut[gp[14]]),
                                             v_load_u8_16(luts->ham_lut[gp[15]]));
                    vu8_64 w = v_decode_hw4_s8_32(v_galois_lb4(luts, nl_idx, cg, 12, 13, 14, 15), u,
                                                  ta_lo4, ta_hi4);
                    v_acc4_avx512(w, xv, sc[12], sc[13], sc[14], sc[15], &a12, &a13, &a14, &a15);
                }
                continue;
            }

            vu8_16 u_rows[16];
            unpack_u_group16(st, codec, luts, g, 16U, u_rows);

            vi8_16 w16[16];
            for (uint32_t rb = 0U; rb < 16U; rb += 4U) {
                vu8_64 v_lb = v_galois_lb4(luts, nl_idx, cg, rb + 0U, rb + 1U, rb + 2U, rb + 3U);
                vu8_64 v_u = v_pack4_u8_16(u_rows[rb + 0U], u_rows[rb + 1U],
                                           u_rows[rb + 2U], u_rows[rb + 3U]);
                vu8_64 w4;
                if (cb_kind == VTQ_TRELLIS_CB_AT2_16_16) {
                    w4 = v_decode_hw4_at2_16_16(v_lb, v_u, ta_lo4, tb_lo4, qmax4);
                } else if (cb_kind == VTQ_TRELLIS_CB_AT2Z_32_32) {
                    if (k_bits == 5U) {
                        w4 = v_decode_hw4_at2z_k5(v_lb, v_u, ta_lo4, ta_hi4, tb_lo4, tb_hi4, qmax4);
                    } else {
                        vu8_64 neg = v_i8_to_u8_64((v_u & v_splat_u8_64(16U)) != zero4);
                        vu8_64 um = (v_u ^ neg) & v_splat_u8_64(15U);
                        vu8_64 lb = (v_lb ^ neg) & v_splat_u8_64(15U);
                        vu8_64 ia = um | v_shl_u8_64_nocarry(lb & v_splat_u8_64(1U), 4U);
                        vu8_64 lb_hi = lb & v_splat_u8_64(14U);
                        vu8_64 ib = v_shr_u8_64_mask(um, 2U, 3U) | (lb_hi + lb_hi);
                        vu8_64 mag = v_min_u8_64(
                            v_pshufb_32x4(ta_lo4, ta_hi4, ia) + v_pshufb_32x4(tb_lo4, tb_hi4, ib),
                            qmax4);
                        w4 = (mag ^ neg) - neg;
                    }
                } else if (cb_kind == VTQ_TRELLIS_CB_S8_32) {
                    w4 = v_decode_hw4_s8_32(v_lb, v_u, ta_lo4, ta_hi4);
                } else {
                    vu8_64 neg = v_i8_to_u8_64((v_u & v_splat_u8_64(cb->sign_bit)) != zero4);
                    vu8_64 u_mag = v_u & v_splat_u8_64(cb->u_mag_mask);
                    vu8_64 idx = (v_shl_u8_64_nocarry(u_mag, cb->nl_shift) | v_lb) ^
                                 (neg & v_splat_u8_64(cb->m_mag_m1));
                    vu8_64 mag = (cb->m_mag_m1 < 16U) ? v_pshufb_64(ta_lo4, idx)
                                                      : v_pshufb_32x4(ta_lo4, ta_hi4, idx);
                    w4 = (mag ^ neg) - neg;
                }
                v_unpack4_i8_16(w4, &w16[rb]);
            }

            a0  = a0  + (__builtin_convertvector(w16[0],  vf32_t) * xv) * v_splat_f32(sc[0]);
            a1  = a1  + (__builtin_convertvector(w16[1],  vf32_t) * xv) * v_splat_f32(sc[1]);
            a2  = a2  + (__builtin_convertvector(w16[2],  vf32_t) * xv) * v_splat_f32(sc[2]);
            a3  = a3  + (__builtin_convertvector(w16[3],  vf32_t) * xv) * v_splat_f32(sc[3]);
            a4  = a4  + (__builtin_convertvector(w16[4],  vf32_t) * xv) * v_splat_f32(sc[4]);
            a5  = a5  + (__builtin_convertvector(w16[5],  vf32_t) * xv) * v_splat_f32(sc[5]);
            a6  = a6  + (__builtin_convertvector(w16[6],  vf32_t) * xv) * v_splat_f32(sc[6]);
            a7  = a7  + (__builtin_convertvector(w16[7],  vf32_t) * xv) * v_splat_f32(sc[7]);
            a8  = a8  + (__builtin_convertvector(w16[8],  vf32_t) * xv) * v_splat_f32(sc[8]);
            a9  = a9  + (__builtin_convertvector(w16[9],  vf32_t) * xv) * v_splat_f32(sc[9]);
            a10 = a10 + (__builtin_convertvector(w16[10], vf32_t) * xv) * v_splat_f32(sc[10]);
            a11 = a11 + (__builtin_convertvector(w16[11], vf32_t) * xv) * v_splat_f32(sc[11]);
            a12 = a12 + (__builtin_convertvector(w16[12], vf32_t) * xv) * v_splat_f32(sc[12]);
            a13 = a13 + (__builtin_convertvector(w16[13], vf32_t) * xv) * v_splat_f32(sc[13]);
            a14 = a14 + (__builtin_convertvector(w16[14], vf32_t) * xv) * v_splat_f32(sc[14]);
            a15 = a15 + (__builtin_convertvector(w16[15], vf32_t) * xv) * v_splat_f32(sc[15]);
        }
    }
    yt[0] = hsum_f32(a0);   yt[1] = hsum_f32(a1);   yt[2] = hsum_f32(a2);   yt[3] = hsum_f32(a3);
    yt[4] = hsum_f32(a4);   yt[5] = hsum_f32(a5);   yt[6] = hsum_f32(a6);   yt[7] = hsum_f32(a7);
    yt[8] = hsum_f32(a8);   yt[9] = hsum_f32(a9);   yt[10] = hsum_f32(a10); yt[11] = hsum_f32(a11);
    yt[12] = hsum_f32(a12); yt[13] = hsum_f32(a13); yt[14] = hsum_f32(a14); yt[15] = hsum_f32(a15);
}
#endif

static void gemv_band_t1(const float *x, uint32_t x_cols, const uint8_t *bg_base, uint32_t nsb,
                         const vtq_trellis_codec_entry *codec, const vtq_trellis_luts *luts,
                         const vtq_hw_cb_prep *cb, uint32_t nl_idx, uint32_t n_rows, float *yt) {
#if defined(__AVX512BW__) && (VELRI_VTQ_VEC_F32 == 16)
    if (n_rows == VTQ_TRELLIS_SUPER_ROWS) {
        gemv_band_t1_avx512_16(x, x_cols, bg_base, nsb, codec, luts, cb, nl_idx, yt);
        return;
    }
#endif
    const uint32_t h_bits = codec->h_bits;
    const uint32_t hdr_off = codec->hdr_offset;
    const uint32_t st_bytes = codec->st_bytes;
    const float unit_mul = codec->tab_unit * codec->usb_unit;
    vf32_t acc_v[VTQ_TRELLIS_SUPER_ROWS];
    for (uint32_t r = 0U; r < n_rows; ++r) acc_v[r] = v_splat_f32(0.0f);

    for (uint32_t sb = 0U; sb < nsb; ++sb) {
        uint32_t sb_col = sb * VTQ_TRELLIS_TILE_COLS;
        if (sb_col >= x_cols) break;
        const uint8_t *st = bg_base + (size_t)sb * (size_t)st_bytes;
        if (sb + 1U < nsb) {
            const uint8_t *next_st = st + (size_t)st_bytes;
            __builtin_prefetch(next_st, 0, 0);
            __builtin_prefetch(next_st + 256U, 0, 0);
            __builtin_prefetch(next_st + 512U, 0, 0);
            if (st_bytes > 1024U) __builtin_prefetch(next_st + 1024U, 0, 0);
        }
        const uint8_t *usb = st + st_bytes - 16U;
        float row_unit[VTQ_TRELLIS_SUPER_ROWS];
        for (uint32_t r = 0U; r < n_rows; ++r) row_unit[r] = (float)usb[r] * unit_mul;

        for (uint32_t g = 0U; g < 16U; ++g) {
            uint32_t col_base = sb_col + (g << 4U);
            if (col_base >= x_cols) break;
            alignas(64) float x_tmp[16] = {0.0f};
            const float *xg = x + col_base;
            if (col_base + 16U > x_cols) {
                memcpy(x_tmp, x + col_base, (size_t)(x_cols - col_base) * sizeof(float));
                xg = x_tmp;
            }
            vtq_row16_t xv = row16_load(xg);

            const uint8_t *cg = st + (g << 5U);
            uint16_t hdr_g[3];
            vtq_trellis_read_hdr_g(st, hdr_off, h_bits, g, hdr_g);
            vu8_16 u_rows[VTQ_TRELLIS_SUPER_ROWS];
            unpack_u_group16(st, codec, luts, g, n_rows, u_rows);

            switch (cb->cb_kind) {
            case VTQ_TRELLIS_CB_AT2_16_16:
                for (uint32_t r = 0U; r < n_rows; ++r) {
                    float scale = codec->gain_f32[vtq_trellis_gain_idx(hdr_g, h_bits, r)] * row_unit[r];
                    vu8_16 v_lb = compute_galois_lb(luts, nl_idx, cg, r);
                    gemv_acc_row16(&acc_v[r], decode_hw_at2_16_16(v_lb, u_rows[r], cb), xv, scale);
                }
                break;
            case VTQ_TRELLIS_CB_AT2Z_32_32:
                if (cb->k_bits == 5U) {
                    for (uint32_t r = 0U; r < n_rows; ++r) {
                        float scale = codec->gain_f32[vtq_trellis_gain_idx(hdr_g, h_bits, r)] * row_unit[r];
                        vu8_16 v_lb = compute_galois_lb(luts, nl_idx, cg, r);
                        gemv_acc_row16(&acc_v[r], decode_hw_at2z_32_32_k5(v_lb, u_rows[r], cb), xv, scale);
                    }
                } else {
                    for (uint32_t r = 0U; r < n_rows; ++r) {
                        float scale = codec->gain_f32[vtq_trellis_gain_idx(hdr_g, h_bits, r)] * row_unit[r];
                        vu8_16 v_lb = compute_galois_lb(luts, nl_idx, cg, r);
                        gemv_acc_row16(&acc_v[r], decode_hw_at2z_32_32_k6(v_lb, u_rows[r], cb), xv, scale);
                    }
                }
                break;
            case VTQ_TRELLIS_CB_S8_32:
                for (uint32_t r = 0U; r < n_rows; ++r) {
                    float scale = codec->gain_f32[vtq_trellis_gain_idx(hdr_g, h_bits, r)] * row_unit[r];
                    vu8_16 v_lb = compute_galois_lb(luts, nl_idx, cg, r);
                    gemv_acc_row16(&acc_v[r], decode_hw_s8_32_16(v_lb, u_rows[r], cb), xv, scale);
                }
                break;
            default:
                for (uint32_t r = 0U; r < n_rows; ++r) {
                    float scale = codec->gain_f32[vtq_trellis_gain_idx(hdr_g, h_bits, r)] * row_unit[r];
                    vu8_16 v_lb = compute_galois_lb(luts, nl_idx, cg, r);
                    gemv_acc_row16(&acc_v[r], decode_hw_u8_16(v_lb, u_rows[r], cb), xv, scale);
                }
                break;
            }
        }
    }
    for (uint32_t r = 0U; r < n_rows; ++r) yt[r] = hsum_f32(acc_v[r]);
}

/* ---- Outer-Product Tiled Prefill FMA GEMM (All 16 Rows in Registers, 0 Spills) ---- */

#if VELRI_VTQ_VEC_F32 == 16
/* AVX-512 (32 ZMM): 8 tokens x 16 rows = 8 ZMM accs + 4 unrolled wv = 12 ZMM regs (0 spills). */
__attribute__((noinline)) static void gemm_outer8(
    const float w_tile_t[VTQ_TRELLIS_TILE_COLS][VTQ_TRELLIS_SUPER_ROWS], uint32_t n_rows,
    uint32_t active_k, bool first_sb, const float *x0, const float *x1, const float *x2,
    const float *x3, const float *x4, const float *x5, const float *x6, const float *x7,
    float *y_base, size_t y_stride) {
    vtq_row16_t a0 = row16_zero(), a1 = row16_zero(), a2 = row16_zero(), a3 = row16_zero();
    vtq_row16_t a4 = row16_zero(), a5 = row16_zero(), a6 = row16_zero(), a7 = row16_zero();
    uint32_t c = 0U;
    for (; c + 3U < active_k; c += 4U) {
        for (uint32_t u = 0U; u < 4U; ++u) {
            vtq_row16_t wv = row16_load(w_tile_t[c + u]);
            a0 = row16_fmadd_s(a0, wv, x0[c + u]); a1 = row16_fmadd_s(a1, wv, x1[c + u]);
            a2 = row16_fmadd_s(a2, wv, x2[c + u]); a3 = row16_fmadd_s(a3, wv, x3[c + u]);
            a4 = row16_fmadd_s(a4, wv, x4[c + u]); a5 = row16_fmadd_s(a5, wv, x5[c + u]);
            a6 = row16_fmadd_s(a6, wv, x6[c + u]); a7 = row16_fmadd_s(a7, wv, x7[c + u]);
        }
    }
    for (; c < active_k; ++c) {
        vtq_row16_t wv = row16_load(w_tile_t[c]);
        a0 = row16_fmadd_s(a0, wv, x0[c]); a1 = row16_fmadd_s(a1, wv, x1[c]);
        a2 = row16_fmadd_s(a2, wv, x2[c]); a3 = row16_fmadd_s(a3, wv, x3[c]);
        a4 = row16_fmadd_s(a4, wv, x4[c]); a5 = row16_fmadd_s(a5, wv, x5[c]);
        a6 = row16_fmadd_s(a6, wv, x6[c]); a7 = row16_fmadd_s(a7, wv, x7[c]);
    }
    row16_store(y_base + 0U * y_stride, a0, n_rows, first_sb);
    row16_store(y_base + 1U * y_stride, a1, n_rows, first_sb);
    row16_store(y_base + 2U * y_stride, a2, n_rows, first_sb);
    row16_store(y_base + 3U * y_stride, a3, n_rows, first_sb);
    row16_store(y_base + 4U * y_stride, a4, n_rows, first_sb);
    row16_store(y_base + 5U * y_stride, a5, n_rows, first_sb);
    row16_store(y_base + 6U * y_stride, a6, n_rows, first_sb);
    row16_store(y_base + 7U * y_stride, a7, n_rows, first_sb);
}
#elif VELRI_VTQ_VEC_F32 == 8
/* AVX2 (16 YMM): 6 tokens x 16 rows = 12 YMM accs + 2 wv + 1 xb = 15 YMM regs (0 spills). */
__attribute__((noinline)) static void gemm_outer6(
    const float w_tile_t[VTQ_TRELLIS_TILE_COLS][VTQ_TRELLIS_SUPER_ROWS], uint32_t n_rows,
    uint32_t active_k, bool first_sb, const float *x0, const float *x1, const float *x2,
    const float *x3, const float *x4, const float *x5, float *y_base, size_t y_stride) {
    vtq_row16_t a0 = row16_zero(), a1 = row16_zero(), a2 = row16_zero();
    vtq_row16_t a3 = row16_zero(), a4 = row16_zero(), a5 = row16_zero();
    for (uint32_t c = 0U; c < active_k; ++c) {
        vtq_row16_t wv = row16_load(w_tile_t[c]);
        a0 = row16_fmadd_s(a0, wv, x0[c]); a1 = row16_fmadd_s(a1, wv, x1[c]);
        a2 = row16_fmadd_s(a2, wv, x2[c]); a3 = row16_fmadd_s(a3, wv, x3[c]);
        a4 = row16_fmadd_s(a4, wv, x4[c]); a5 = row16_fmadd_s(a5, wv, x5[c]);
    }
    row16_store(y_base + 0U * y_stride, a0, n_rows, first_sb);
    row16_store(y_base + 1U * y_stride, a1, n_rows, first_sb);
    row16_store(y_base + 2U * y_stride, a2, n_rows, first_sb);
    row16_store(y_base + 3U * y_stride, a3, n_rows, first_sb);
    row16_store(y_base + 4U * y_stride, a4, n_rows, first_sb);
    row16_store(y_base + 5U * y_stride, a5, n_rows, first_sb);
}
#endif

#if VELRI_VTQ_VEC_F32 >= 8
static void gemm_outer4(const float w_tile_t[VTQ_TRELLIS_TILE_COLS][VTQ_TRELLIS_SUPER_ROWS],
                        uint32_t n_rows, uint32_t active_k, bool first_sb, const float *x0,
                        const float *x1, const float *x2, const float *x3, float *y_base,
                        size_t y_stride) {
    vtq_row16_t a0 = row16_zero(), a1 = row16_zero(), a2 = row16_zero(), a3 = row16_zero();
    for (uint32_t c = 0U; c < active_k; ++c) {
        vtq_row16_t wv = row16_load(w_tile_t[c]);
        a0 = row16_fmadd_s(a0, wv, x0[c]); a1 = row16_fmadd_s(a1, wv, x1[c]);
        a2 = row16_fmadd_s(a2, wv, x2[c]); a3 = row16_fmadd_s(a3, wv, x3[c]);
    }
    row16_store(y_base + 0U * y_stride, a0, n_rows, first_sb);
    row16_store(y_base + 1U * y_stride, a1, n_rows, first_sb);
    row16_store(y_base + 2U * y_stride, a2, n_rows, first_sb);
    row16_store(y_base + 3U * y_stride, a3, n_rows, first_sb);
}
#else
/* Base (SSE2 / NEON): 4 tokens x 8 rows (2 halves) = 8 XMM accs + 2 wv + 1 xb + 1 tmp = 12 regs. */
static inline void store_half8(float *dst, vf32_t v0, vf32_t v1, uint32_t rem_rows, bool first_sb) {
    if (rem_rows >= 8U) {
        v_store_f32(dst + 0U, first_sb ? v0 : (v_load_f32(dst + 0U) + v0));
        v_store_f32(dst + 4U, first_sb ? v1 : (v_load_f32(dst + 4U) + v1));
    } else if (rem_rows > 0U) {
        alignas(16) float tmp[8];
        v_store_f32(tmp + 0U, v0);
        v_store_f32(tmp + 4U, v1);
        if (first_sb) {
            for (uint32_t r = 0U; r < rem_rows; ++r) dst[r] = tmp[r];
        } else {
            for (uint32_t r = 0U; r < rem_rows; ++r) dst[r] += tmp[r];
        }
    }
}

__attribute__((noinline)) static void gemm_outer4(
    const float w_tile_t[VTQ_TRELLIS_TILE_COLS][VTQ_TRELLIS_SUPER_ROWS], uint32_t n_rows,
    uint32_t active_k, bool first_sb, const float *x0, const float *x1, const float *x2,
    const float *x3, float *y_base, size_t y_stride) {
    for (uint32_t ro = 0U; ro < n_rows; ro += 8U) {
        vf32_t a00 = v_splat_f32(0.0f), a01 = v_splat_f32(0.0f);
        vf32_t a10 = v_splat_f32(0.0f), a11 = v_splat_f32(0.0f);
        vf32_t a20 = v_splat_f32(0.0f), a21 = v_splat_f32(0.0f);
        vf32_t a30 = v_splat_f32(0.0f), a31 = v_splat_f32(0.0f);
        for (uint32_t c = 0U; c < active_k; ++c) {
            vf32_t w0 = v_load_f32(w_tile_t[c] + ro + 0U);
            vf32_t w1 = v_load_f32(w_tile_t[c] + ro + 4U);
            vf32_t xb = v_splat_f32(x0[c]); a00 = a00 + w0 * xb; a01 = a01 + w1 * xb;
            xb = v_splat_f32(x1[c]); a10 = a10 + w0 * xb; a11 = a11 + w1 * xb;
            xb = v_splat_f32(x2[c]); a20 = a20 + w0 * xb; a21 = a21 + w1 * xb;
            xb = v_splat_f32(x3[c]); a30 = a30 + w0 * xb; a31 = a31 + w1 * xb;
        }
        uint32_t rem = n_rows - ro;
        store_half8(y_base + 0U * y_stride + ro, a00, a01, rem, first_sb);
        store_half8(y_base + 1U * y_stride + ro, a10, a11, rem, first_sb);
        store_half8(y_base + 2U * y_stride + ro, a20, a21, rem, first_sb);
        store_half8(y_base + 3U * y_stride + ro, a30, a31, rem, first_sb);
    }
}
#endif

static void gemm_outer1(const float w_tile_t[VTQ_TRELLIS_TILE_COLS][VTQ_TRELLIS_SUPER_ROWS],
                        uint32_t n_rows, uint32_t active_k, bool first_sb, const float *x0,
                        float *y0) {
    vtq_row16_t a0 = row16_zero();
    for (uint32_t c = 0U; c < active_k; ++c) {
        a0 = row16_fmadd_s(a0, row16_load(w_tile_t[c]), x0[c]);
    }
    row16_store(y0, a0, n_rows, first_sb);
}

/* ---- Multi-ISA Trellis Linear Entrypoint (`vtq_trellis_linear_<isa>`) ---- */

void VTQ_LINEAR_FN(const float *x, uint32_t x_stride, uint32_t x_cols, const uint8_t *w_data,
                   const float *bias, const void *d_row, bool d_row_f16, const int32_t *slices,
                   uint32_t num_slices, uint32_t slice_cols, const vtq_trellis_codec_entry *codecs,
                   float *y, uint32_t y_stride, uint32_t rows, uint32_t orig_m, uint32_t padded_k,
                   uint32_t bg_start, uint32_t bg_end) {
    if (rows == 0U || orig_m == 0U || bg_start >= bg_end) return;
    const vtq_trellis_luts *luts = vtq_trellis_get_luts();
    const uint32_t nsb = padded_k / VTQ_TRELLIS_TILE_COLS;
    alignas(64) float w_tile_t[VTQ_TRELLIS_TILE_COLS][VTQ_TRELLIS_SUPER_ROWS];

    uint32_t global_bg = 0U;
    for (uint32_t s = 0U; s < num_slices && global_bg < bg_end; ++s) {
        const int32_t *srow = slices + (size_t)s * slice_cols;
        uint32_t r0 = (uint32_t)srow[0];
        uint32_t r1 = (uint32_t)srow[1];
        uint32_t fi = (uint32_t)srow[2];
        uint32_t slice_off = (uint32_t)srow[3];
        const vtq_trellis_codec_entry *codec = &codecs[fi];
        uint32_t nbg = (r1 - r0 + VTQ_TRELLIS_SUPER_ROWS - 1U) / VTQ_TRELLIS_SUPER_ROWS;

        if (global_bg + nbg <= bg_start) {
            global_bg += nbg;
            continue;
        }
        uint32_t lb0 = (bg_start > global_bg) ? (bg_start - global_bg) : 0U;
        uint32_t lb1 = (bg_end < global_bg + nbg) ? (bg_end - global_bg) : nbg;

        const uint32_t nl = codec->nl;
        const uint32_t nl_idx = (nl == 4U) ? 0U : ((nl == 8U) ? 1U : 2U);
        vtq_hw_cb_prep cb;
        prep_hw_cb(codec, &cb);

        for (uint32_t bg = lb0; bg < lb1; ++bg) {
            uint32_t row_base = r0 + bg * VTQ_TRELLIS_SUPER_ROWS;
            if (row_base >= orig_m) continue;
            uint32_t row_lim = (r1 < orig_m) ? r1 : orig_m;
            uint32_t n_rows = row_lim - row_base;
            if (n_rows > VTQ_TRELLIS_SUPER_ROWS) n_rows = VTQ_TRELLIS_SUPER_ROWS;

            float dr_band[VTQ_TRELLIS_SUPER_ROWS];
            vtq_trellis_load_drow_band(d_row, d_row_f16, row_base, n_rows, dr_band);

            const uint8_t *bg_base =
                w_data + (size_t)slice_off + (size_t)bg * (size_t)nsb * (size_t)codec->st_bytes;

            if (rows == 1U) {
                gemv_band_t1(x, x_cols, bg_base, nsb, codec, luts, &cb, nl_idx, n_rows,
                             y + row_base);
                vtq_trellis_apply_epilogue(y, y_stride, 1U, row_base, n_rows, dr_band, bias);
                continue;
            }

            for (uint32_t sb = 0U; sb < nsb; ++sb) {
                uint32_t col_base = sb * VTQ_TRELLIS_TILE_COLS;
                if (col_base >= x_cols) break;
                uint32_t active_k = x_cols - col_base;
                if (active_k > VTQ_TRELLIS_TILE_COLS) active_k = VTQ_TRELLIS_TILE_COLS;
                const bool first_sb = (sb == 0U);

                decode_supertile_transposed(bg_base + (size_t)sb * (size_t)codec->st_bytes, codec,
                                            luts, &cb, nl_idx, n_rows, active_k, nullptr, w_tile_t);

                uint32_t t = 0U;
#if VELRI_VTQ_VEC_F32 == 16
                for (; t + 7U < rows; t += 8U) {
                    gemm_outer8(w_tile_t, n_rows, active_k, first_sb,
                                x + (size_t)(t + 0U) * x_stride + col_base,
                                x + (size_t)(t + 1U) * x_stride + col_base,
                                x + (size_t)(t + 2U) * x_stride + col_base,
                                x + (size_t)(t + 3U) * x_stride + col_base,
                                x + (size_t)(t + 4U) * x_stride + col_base,
                                x + (size_t)(t + 5U) * x_stride + col_base,
                                x + (size_t)(t + 6U) * x_stride + col_base,
                                x + (size_t)(t + 7U) * x_stride + col_base,
                                y + (size_t)t * y_stride + row_base, y_stride);
                }
#elif VELRI_VTQ_VEC_F32 == 8
                for (; t + 5U < rows; t += 6U) {
                    gemm_outer6(w_tile_t, n_rows, active_k, first_sb,
                                x + (size_t)(t + 0U) * x_stride + col_base,
                                x + (size_t)(t + 1U) * x_stride + col_base,
                                x + (size_t)(t + 2U) * x_stride + col_base,
                                x + (size_t)(t + 3U) * x_stride + col_base,
                                x + (size_t)(t + 4U) * x_stride + col_base,
                                x + (size_t)(t + 5U) * x_stride + col_base,
                                y + (size_t)t * y_stride + row_base, y_stride);
                }
#endif
                for (; t + 3U < rows; t += 4U) {
                    gemm_outer4(w_tile_t, n_rows, active_k, first_sb,
                                x + (size_t)(t + 0U) * x_stride + col_base,
                                x + (size_t)(t + 1U) * x_stride + col_base,
                                x + (size_t)(t + 2U) * x_stride + col_base,
                                x + (size_t)(t + 3U) * x_stride + col_base,
                                y + (size_t)t * y_stride + row_base, y_stride);
                }
                for (; t < rows; ++t) {
                    gemm_outer1(w_tile_t, n_rows, active_k, first_sb,
                                x + (size_t)t * x_stride + col_base,
                                y + (size_t)t * y_stride + row_base);
                }
            }

            vtq_trellis_apply_epilogue(y, y_stride, rows, row_base, n_rows, dr_band, bias);
        }
        global_bg += nbg;
    }
}

/* ---- Multi-ISA Packed Routed MoE Entrypoint (`vtq_trellis_moe_<isa>`) ---- */

typedef struct {
    uint32_t last_fi;
    uint32_t nl_idx;
    vtq_hw_cb_prep cb;
} vtq_moe_cb_cache;

static void moe_eval_band(const float *x_in, uint32_t x_len, const uint8_t *w_data,
                          const void *d_row, bool d_row_f16, const int32_t *slices,
                          uint32_t num_slices, uint32_t slice_cols,
                          const vtq_trellis_codec_entry *codecs, const vtq_trellis_luts *luts,
                          vtq_moe_cb_cache *cb_cache, uint32_t padded_k, uint32_t band_r0,
                          uint32_t n_rows, float *out_band) {
    const uint32_t nsb = padded_k / VTQ_TRELLIS_TILE_COLS;
    float dr_band[VTQ_TRELLIS_SUPER_ROWS];
    vtq_trellis_load_drow_band(d_row, d_row_f16, band_r0, n_rows, dr_band);

    /* Fast path: entire band lies aligned inside a single slice. */
    for (uint32_t s = 0U; s < num_slices; ++s) {
        const int32_t *srow = slices + (size_t)s * (size_t)slice_cols;
        uint32_t r0 = (uint32_t)srow[0];
        uint32_t r1 = (uint32_t)srow[1];
        if (band_r0 >= r0 && band_r0 + n_rows <= r1 && ((band_r0 - r0) & 15U) == 0U) {
            const uint32_t fi = (uint32_t)srow[2];
            const vtq_trellis_codec_entry *codec = &codecs[fi];
            if (cb_cache->last_fi != fi) {
                const uint32_t nl = codec->nl;
                cb_cache->nl_idx = (nl == 4U) ? 0U : ((nl == 8U) ? 1U : 2U);
                prep_hw_cb(codec, &cb_cache->cb);
                cb_cache->last_fi = fi;
            }
            uint32_t local_bg = (band_r0 - r0) >> 4U;
            const uint8_t *bg_base = w_data + (size_t)(uint32_t)srow[3] +
                                     (size_t)local_bg * (size_t)nsb * (size_t)codec->st_bytes;
            gemv_band_t1(x_in, x_len, bg_base, nsb, codec, luts, &cb_cache->cb, cb_cache->nl_idx,
                         n_rows, out_band);
            for (uint32_t r = 0U; r < n_rows; ++r) {
                out_band[r] *= dr_band[r];
            }
            return;
        }
    }

    /* Mixed/unaligned slice boundary fallback: decode each row individually. */
    alignas(64) float row_buf[VTQ_MOE_MAX_CPU_K_VAL];
    for (uint32_t r = 0U; r < n_rows; ++r) {
        uint32_t row_idx = band_r0 + r;
        float acc = 0.0f;
        for (uint32_t s = 0U; s < num_slices; ++s) {
            const int32_t *srow = slices + (size_t)s * (size_t)slice_cols;
            uint32_t r0 = (uint32_t)srow[0];
            uint32_t r1 = (uint32_t)srow[1];
            if (row_idx < r0 || row_idx >= r1) continue;
            const vtq_trellis_codec_entry *codec = &codecs[(uint32_t)srow[2]];
            uint32_t local_r = row_idx - r0;
            uint32_t bg = local_r >> 4U;
            uint32_t lr = local_r & 15U;
            const uint8_t *bg_base = w_data + (size_t)(uint32_t)srow[3] +
                                     (size_t)bg * (size_t)nsb * (size_t)codec->st_bytes;
            vtq_trellis_decode_single_row_base(bg_base, dr_band[r], codec, lr, padded_k, row_buf);
            for (uint32_t k = 0U; k < x_len; ++k) {
                acc += row_buf[k] * x_in[k];
            }
            break;
        }
        out_band[r] = acc;
    }
}

/* Fast L1-local 256-column rotation for Block-FWHT (rot_block_size <= 256) or NONE. */
static inline void rot_sb256_f32(const float *x_src, uint32_t x_cols, uint32_t sb_col,
                                 const uint8_t *suh_e, bool suh_f16, vtq_rot_kind rot_kind,
                                 uint32_t rot_block_size, float *dst256) {
    uint32_t valid = (sb_col < x_cols) ? (x_cols - sb_col) : 0U;
    if (valid > VTQ_TRELLIS_TILE_COLS) valid = VTQ_TRELLIS_TILE_COLS;
    const float *xp = x_src + sb_col;
    if (suh_e) {
        if (suh_f16) {
            const uint16_t *sp = (const uint16_t *)suh_e + sb_col;
            for (uint32_t i = 0U; i < valid; ++i) dst256[i] = xp[i] * velri_f16_to_f32(sp[i]);
        } else {
            const float *sp = (const float *)suh_e + sb_col;
            for (uint32_t i = 0U; i < valid; ++i) dst256[i] = xp[i] * sp[i];
        }
    } else if (valid > 0U) {
        memcpy(dst256, xp, (size_t)valid * sizeof(float));
    }
    if (valid < VTQ_TRELLIS_TILE_COLS) {
        memset(dst256 + valid, 0, (size_t)(VTQ_TRELLIS_TILE_COLS - valid) * sizeof(float));
    }
    if (rot_kind == VTQ_ROT_BLOCK_FWHT && rot_block_size > 1U) {
        const float inv_sqrt = 1.0f / sqrtf((float)rot_block_size);
        for (uint32_t b = 0U; b < VTQ_TRELLIS_TILE_COLS; b += rot_block_size) {
            float *blk = dst256 + b;
            for (uint32_t h = 1U; h < rot_block_size; h <<= 1U) {
                for (uint32_t i = 0U; i < rot_block_size; i += (h << 1U)) {
                    for (uint32_t j = 0U; j < h; ++j) {
                        float a = blk[i + j];
                        float c = blk[i + j + h];
                        blk[i + j] = a + c;
                        blk[i + j + h] = a - c;
                    }
                }
            }
            for (uint32_t i = 0U; i < rot_block_size; ++i) blk[i] *= inv_sqrt;
        }
    }
}

/* Decode one super-block `sb` of band `band_r0` into `w_tile_t[256][16]` with `d_row` folded. */
static void moe_decode_band_sb_transposed(
    const uint8_t *w_data, const void *d_row, bool d_row_f16, const int32_t *slices,
    uint32_t num_slices, uint32_t slice_cols, const vtq_trellis_codec_entry *codecs,
    const vtq_trellis_luts *luts, vtq_moe_cb_cache *cb_cache, uint32_t nsb, uint32_t sb,
    uint32_t band_r0, uint32_t n_rows, uint32_t active_k,
    float w_tile_t[VTQ_TRELLIS_TILE_COLS][VTQ_TRELLIS_SUPER_ROWS]) {
    float dr_band[VTQ_TRELLIS_SUPER_ROWS];
    vtq_trellis_load_drow_band(d_row, d_row_f16, band_r0, n_rows, dr_band);

    for (uint32_t s = 0U; s < num_slices; ++s) {
        const int32_t *srow = slices + (size_t)s * (size_t)slice_cols;
        uint32_t r0 = (uint32_t)srow[0];
        uint32_t r1 = (uint32_t)srow[1];
        if (band_r0 >= r0 && band_r0 + n_rows <= r1 && ((band_r0 - r0) & 15U) == 0U) {
            const uint32_t fi = (uint32_t)srow[2];
            const vtq_trellis_codec_entry *codec = &codecs[fi];
            if (cb_cache->last_fi != fi) {
                const uint32_t nl = codec->nl;
                cb_cache->nl_idx = (nl == 4U) ? 0U : ((nl == 8U) ? 1U : 2U);
                prep_hw_cb(codec, &cb_cache->cb);
                cb_cache->last_fi = fi;
            }
            uint32_t local_bg = (band_r0 - r0) >> 4U;
            const uint8_t *st = w_data + (size_t)(uint32_t)srow[3] +
                                ((size_t)local_bg * (size_t)nsb + (size_t)sb) *
                                    (size_t)codec->st_bytes;
            decode_supertile_transposed(st, codec, luts, &cb_cache->cb, cb_cache->nl_idx, n_rows,
                                        active_k, dr_band, w_tile_t);
            return;
        }
    }

    /* Mixed/unaligned slice boundary fallback: decode each row's super-block into w_tile_t. */
    const uint32_t n_groups = (active_k + 15U) >> 4U;
    for (uint32_t c = 0U; c < active_k; ++c) {
        for (uint32_t r = 0U; r < VTQ_TRELLIS_SUPER_ROWS; ++r) w_tile_t[c][r] = 0.0f;
    }
    for (uint32_t r = 0U; r < n_rows; ++r) {
        uint32_t row_idx = band_r0 + r;
        for (uint32_t s = 0U; s < num_slices; ++s) {
            const int32_t *srow = slices + (size_t)s * (size_t)slice_cols;
            uint32_t r0 = (uint32_t)srow[0];
            uint32_t r1 = (uint32_t)srow[1];
            if (row_idx < r0 || row_idx >= r1) continue;
            const uint32_t fi = (uint32_t)srow[2];
            const vtq_trellis_codec_entry *codec = &codecs[fi];
            if (cb_cache->last_fi != fi) {
                const uint32_t nl = codec->nl;
                cb_cache->nl_idx = (nl == 4U) ? 0U : ((nl == 8U) ? 1U : 2U);
                prep_hw_cb(codec, &cb_cache->cb);
                cb_cache->last_fi = fi;
            }
            uint32_t local_r = row_idx - r0;
            uint32_t bg = local_r >> 4U;
            uint32_t lr = local_r & 15U;
            const uint8_t *st = w_data + (size_t)(uint32_t)srow[3] +
                                ((size_t)bg * (size_t)nsb + (size_t)sb) * (size_t)codec->st_bytes;
            const uint8_t *usb = st + (uint32_t)codec->st_bytes - 16U;
            float row_mul = ((float)usb[lr] * (codec->tab_unit * codec->usb_unit)) * dr_band[r];
            for (uint32_t g = 0U; g < n_groups; ++g) {
                uint16_t hdr_g[3];
                vtq_trellis_read_hdr_g(st, codec->hdr_offset, codec->h_bits, g, hdr_g);
                float sc = codec->gain_f32[vtq_trellis_gain_idx(hdr_g, codec->h_bits, lr)] * row_mul;
                vu8_16 v_lb = compute_galois_lb(luts, cb_cache->nl_idx, st + (g << 5U), lr);
                vu8_16 v_u = unpack_u_vec(st, codec, luts, g, lr);
                vtq_row16_t wf = v_i8_16_to_row16(decode_hw_codebook_16(v_lb, v_u, &cb_cache->cb));
                vf32_t vs = v_splat_f32(sc);
                alignas(64) float tmp[16];
                for (uint32_t i = 0U; i < VTQ_ROW16_VECS; ++i) {
                    v_store_f32(tmp + i * (uint32_t)VELRI_VTQ_VEC_F32, wf.v[i] * vs);
                }
                for (uint32_t j = 0U; j < 16U; ++j) w_tile_t[(g << 4U) + j][r] = tmp[j];
            }
            break;
        }
    }
}

/* Dispatch outer-product microkernels over `b_len` tokens into `y_batch[b_len][16]`. */
static inline void moe_gemm_batch_sb(
    const float w_tile_t[VTQ_TRELLIS_TILE_COLS][VTQ_TRELLIS_SUPER_ROWS], uint32_t n_rows,
    uint32_t active_k, const float *x_ptrs[], uint32_t b_len,
    float y_batch[64][VTQ_TRELLIS_SUPER_ROWS]) {
    uint32_t i = 0U;
#if VELRI_VTQ_VEC_F32 == 16
    for (; i + 7U < b_len; i += 8U) {
        gemm_outer8(w_tile_t, n_rows, active_k, true, x_ptrs[i + 0U], x_ptrs[i + 1U],
                    x_ptrs[i + 2U], x_ptrs[i + 3U], x_ptrs[i + 4U], x_ptrs[i + 5U], x_ptrs[i + 6U],
                    x_ptrs[i + 7U], y_batch[i], VTQ_TRELLIS_SUPER_ROWS);
    }
#elif VELRI_VTQ_VEC_F32 == 8
    for (; i + 5U < b_len; i += 6U) {
        gemm_outer6(w_tile_t, n_rows, active_k, true, x_ptrs[i + 0U], x_ptrs[i + 1U],
                    x_ptrs[i + 2U], x_ptrs[i + 3U], x_ptrs[i + 4U], x_ptrs[i + 5U], y_batch[i],
                    VTQ_TRELLIS_SUPER_ROWS);
    }
#endif
    for (; i + 3U < b_len; i += 4U) {
        gemm_outer4(w_tile_t, n_rows, active_k, true, x_ptrs[i + 0U], x_ptrs[i + 1U],
                    x_ptrs[i + 2U], x_ptrs[i + 3U], y_batch[i], VTQ_TRELLIS_SUPER_ROWS);
    }
    for (; i < b_len; ++i) {
        gemm_outer1(w_tile_t, n_rows, active_k, true, x_ptrs[i], y_batch[i]);
    }
}

/* Grouped-Expert CPU MoE Prefill (0 B heap allocs, 0 write races, 0 atomics, deterministic FP32). */
__attribute__((noinline)) static void moe_grouped_prefill_noinline(
    const float *x, uint32_t x_t_stride, uint32_t x_r_stride, bool x_is_3d, uint32_t x_cols,
    const int32_t *topk_ids, uint32_t idx_stride, const float *topk_weights, uint32_t wt_stride,
    const uint8_t *packed_data, const uint8_t *packed_meta, const vtq_moe_meta_header *hdr,
    const vtq_trellis_codec_entry *codecs, float *y, uint32_t y_t_stride, uint32_t y_r_stride,
    uint32_t active_t, uint32_t r_count, uint32_t orig_m, bool reduce_sum, size_t worker_id,
    size_t num_workers) {
    const uint32_t num_experts = hdr->num_experts;
    const uint32_t num_buckets = reduce_sum ? num_experts : (num_experts + 1U);
    const uint32_t n_bands = (orig_m + VTQ_TRELLIS_SUPER_ROWS - 1U) / VTQ_TRELLIS_SUPER_ROWS;
    const uint32_t nsb = hdr->padded_k / VTQ_TRELLIS_TILE_COLS;

    const vtq_trellis_luts *luts = vtq_trellis_get_luts();
    const vtq_moe_expert_desc *descs =
        (const vtq_moe_expert_desc *)(packed_meta + hdr->descs_byte_off);
    const int32_t *all_slices = (const int32_t *)(packed_meta + hdr->slices_byte_off);
    const uint8_t *all_d_row = packed_meta + hdr->d_row_byte_off;
    const bool d_row_f16 = (hdr->flags & VTQ_MOE_FLAG_D_ROW_F16) != 0U;
    const bool has_suh = (hdr->flags & VTQ_MOE_FLAG_HAS_SUH) != 0U;
    const bool suh_f16 = (hdr->flags & VTQ_MOE_FLAG_SUH_F16) != 0U;
    const uint8_t *all_suh = has_suh ? (packed_meta + hdr->suh_byte_off) : nullptr;
    const size_t dr_elem_bytes = d_row_f16 ? 2U : 4U;
    const size_t suh_elem_bytes = suh_f16 ? 2U : 4U;
    const vtq_rot_kind rot_kind = (vtq_rot_kind)hdr->rot_kind;
    const bool need_rot = (rot_kind != VTQ_ROT_NONE) || has_suh;
    const bool sb_local_rot =
        !need_rot || (rot_kind == VTQ_ROT_NONE) ||
        (rot_kind == VTQ_ROT_BLOCK_FWHT && hdr->rot_block_size <= VTQ_TRELLIS_TILE_COLS);
    const uint32_t eff_x_cols = need_rot ? hdr->padded_k : x_cols;

    /* 1. Stack-only deterministic expert bucketing (~37 KiB on stack, ~3 us/worker). */
    uint16_t cnt[513];
    uint32_t off[514];
    uint32_t cur[513];
    uint32_t sorted_tr[8192];
    memset(cnt, 0, (size_t)num_buckets * sizeof(cnt[0]));

    for (uint32_t t = 0U; t < active_t; ++t) {
        const int32_t *id_row = topk_ids + (size_t)t * (size_t)idx_stride;
        const float *wt_row = topk_weights ? (topk_weights + (size_t)t * (size_t)wt_stride) : nullptr;
        for (uint32_t r = 0U; r < r_count; ++r) {
            int32_t e = id_row[r];
            bool valid = (e >= 0 && (uint32_t)e < num_experts);
            if (valid && wt_row && wt_row[r] == 0.0f) valid = false;
            if (valid) {
                cnt[(uint32_t)e]++;
            } else if (!reduce_sum) {
                cnt[num_experts]++;
            }
        }
    }
    uint32_t sum_off = 0U;
    for (uint32_t b = 0U; b < num_buckets; ++b) {
        off[b] = sum_off;
        cur[b] = sum_off;
        sum_off += (uint32_t)cnt[b];
    }
    off[num_buckets] = sum_off;

    for (uint32_t t = 0U; t < active_t; ++t) {
        const int32_t *id_row = topk_ids + (size_t)t * (size_t)idx_stride;
        const float *wt_row = topk_weights ? (topk_weights + (size_t)t * (size_t)wt_stride) : nullptr;
        for (uint32_t r = 0U; r < r_count; ++r) {
            int32_t e = id_row[r];
            bool valid = (e >= 0 && (uint32_t)e < num_experts);
            if (valid && wt_row && wt_row[r] == 0.0f) valid = false;
            if (valid) {
                sorted_tr[cur[(uint32_t)e]++] = (t << 8U) | r;
            } else if (!reduce_sum) {
                sorted_tr[cur[num_experts]++] = (t << 8U) | r;
            }
        }
    }

    const uint32_t max_full_batch =
        sb_local_rot ? 64U
                     : ((hdr->padded_k <= 16384U)
                            ? ((16384U / hdr->padded_k < 64U) ? (16384U / hdr->padded_k) : 64U)
                            : 1U);

    /* 2. Partitioning setup. */
    uint32_t red_bg0 = 0U, red_bg1 = 0U;
    uint64_t w_lo = 0ULL, w_hi = 0ULL;
    if (reduce_sum) {
        /* Disjoint output bands across workers => 0 races, 0 atomics, deterministic FP32 sum! */
        red_bg0 = (uint32_t)(((uint64_t)n_bands * (uint64_t)worker_id) / (uint64_t)num_workers);
        red_bg1 =
            (uint32_t)(((uint64_t)n_bands * (uint64_t)(worker_id + 1U)) / (uint64_t)num_workers);
        if (red_bg0 >= red_bg1) return;
        uint32_t row_start = red_bg0 * VTQ_TRELLIS_SUPER_ROWS;
        uint32_t row_end = red_bg1 * VTQ_TRELLIS_SUPER_ROWS;
        if (row_end > orig_m) row_end = orig_m;
        size_t zbytes = (size_t)(row_end - row_start) * sizeof(float);
        for (uint32_t t = 0U; t < active_t; ++t) {
            memset(y + (size_t)t * (size_t)y_t_stride + row_start, 0, zbytes);
        }
    } else {
        /* Zero invalid / zero-weight slots disjointly across workers. */
        uint32_t z_cnt = (uint32_t)cnt[num_experts];
        if (z_cnt > 0U) {
            uint32_t z0 =
                (uint32_t)(((uint64_t)z_cnt * (uint64_t)worker_id) / (uint64_t)num_workers);
            uint32_t z1 =
                (uint32_t)(((uint64_t)z_cnt * (uint64_t)(worker_id + 1U)) / (uint64_t)num_workers);
            uint32_t z_base = off[num_experts];
            for (uint32_t zi = z0; zi < z1; ++zi) {
                uint32_t tr = sorted_tr[z_base + zi];
                uint32_t tok = tr >> 8U;
                uint32_t sr = tr & 255U;
                memset(y + (size_t)tok * (size_t)y_t_stride + (size_t)sr * (size_t)y_r_stride, 0,
                       (size_t)orig_m * sizeof(float));
            }
        }
        /* Weighted (e, bg) partitioning by (decode_cost * chunks + cnt[e]) => balanced uniform & Zipf! */
        uint64_t total_w = 0ULL;
        for (uint32_t e = 0U; e < num_experts; ++e) {
            uint32_t c_e = (uint32_t)cnt[e];
            if (c_e > 0U) {
                uint64_t n_chunks = ((uint64_t)c_e + (uint64_t)max_full_batch - 1ULL) /
                                    (uint64_t)max_full_batch;
                total_w += (64ULL * n_chunks + (uint64_t)c_e) * (uint64_t)n_bands;
            }
        }
        w_lo = (total_w * (uint64_t)worker_id) / (uint64_t)num_workers;
        w_hi = (total_w * (uint64_t)(worker_id + 1U)) / (uint64_t)num_workers;
        if (w_lo >= w_hi) return;
    }

    /* 3. L1/L2-hot scratch buffers on stack (84 KiB total, 0 B heap). */
    alignas(64) float w_tile_t[VTQ_TRELLIS_TILE_COLS][VTQ_TRELLIS_SUPER_ROWS];
    alignas(64) float x_chunk[16384]; /* 64 KiB: 64 x 256 (sb-local) or floor(16384/K) full rows */
    alignas(64) float y_batch[64][VTQ_TRELLIS_SUPER_ROWS];
    const float *x_ptrs[64];
    float wt_batch[64];
    vtq_moe_cb_cache cb_cache = {.last_fi = UINT32_MAX, .nl_idx = 0U};

    uint64_t acc_w = 0ULL;
    for (uint32_t e = 0U; e < num_experts; ++e) {
        const uint32_t c_e = (uint32_t)cnt[e];
        if (c_e == 0U) continue;

        uint32_t bg_a = red_bg0;
        uint32_t bg_b = red_bg1;
        if (!reduce_sum) {
            uint64_t n_chunks = ((uint64_t)c_e + (uint64_t)max_full_batch - 1ULL) /
                                (uint64_t)max_full_batch;
            uint64_t band_w = 64ULL * n_chunks + (uint64_t)c_e;
            uint64_t e_w = band_w * (uint64_t)n_bands;
            if (acc_w + e_w <= w_lo) {
                acc_w += e_w;
                continue;
            }
            if (acc_w >= w_hi) break;
            bg_a = (w_lo > acc_w) ? (uint32_t)((w_lo - acc_w + band_w - 1ULL) / band_w) : 0U;
            bg_b = (w_hi < acc_w + e_w) ? (uint32_t)((w_hi - acc_w + band_w - 1ULL) / band_w)
                                        : n_bands;
            acc_w += e_w;
            if (bg_a >= bg_b) continue;
        }

        const vtq_moe_expert_desc *ed = &descs[e];
        const uint8_t *w_e = packed_data + ed->data_byte_off;
        const void *dr_e = all_d_row + (size_t)ed->d_row_off * dr_elem_bytes;
        const int32_t *sl_e = all_slices + (size_t)ed->slice_off * (size_t)hdr->slice_cols;
        const uint8_t *suh_e = has_suh ? (all_suh + (size_t)ed->suh_off * suh_elem_bytes) : nullptr;
        const uint32_t e_off = off[e];

        for (uint32_t cs = 0U; cs < c_e; cs += max_full_batch) {
            uint32_t b_len = c_e - cs;
            if (b_len > max_full_batch) b_len = max_full_batch;

            for (uint32_t i = 0U; i < b_len; ++i) {
                uint32_t tr = sorted_tr[e_off + cs + i];
                uint32_t tok = tr >> 8U;
                uint32_t sr = tr & 255U;
                wt_batch[i] = topk_weights ? topk_weights[(size_t)tok * (size_t)wt_stride + sr]
                                           : 1.0f;
            }

            if (!sb_local_rot) {
                /* Full-K rotation (Inner-DCT or rot_block_size > 256): rotate chunk once. */
                for (uint32_t i = 0U; i < b_len; ++i) {
                    uint32_t tr = sorted_tr[e_off + cs + i];
                    uint32_t tok = tr >> 8U;
                    uint32_t sr = tr & 255U;
                    const float *x_src = x + (size_t)tok * (size_t)x_t_stride +
                                         (x_is_3d ? ((size_t)sr * (size_t)x_r_stride) : 0U);
                    vtq_trellis_apply_rot_f32(x_src, x_cols, suh_e, suh_f16, rot_kind,
                                              hdr->rot_block_size, hdr->padded_k, false,
                                              x_chunk + (size_t)i * (size_t)hdr->padded_k);
                }
            }

            for (uint32_t sb = 0U; sb < nsb; ++sb) {
                uint32_t sb_col = sb * VTQ_TRELLIS_TILE_COLS;
                if (sb_col >= eff_x_cols) break;
                uint32_t active_k = eff_x_cols - sb_col;
                if (active_k > VTQ_TRELLIS_TILE_COLS) active_k = VTQ_TRELLIS_TILE_COLS;

                if (sb_local_rot) {
                    for (uint32_t i = 0U; i < b_len; ++i) {
                        uint32_t tr = sorted_tr[e_off + cs + i];
                        uint32_t tok = tr >> 8U;
                        uint32_t sr = tr & 255U;
                        const float *x_src = x + (size_t)tok * (size_t)x_t_stride +
                                             (x_is_3d ? ((size_t)sr * (size_t)x_r_stride) : 0U);
                        if (!need_rot && sb_col + VTQ_TRELLIS_TILE_COLS <= x_cols) {
                            x_ptrs[i] = x_src + sb_col;
                        } else {
                            float *dst = x_chunk + (size_t)i * VTQ_TRELLIS_TILE_COLS;
                            rot_sb256_f32(x_src, x_cols, sb_col, suh_e, suh_f16, rot_kind,
                                          hdr->rot_block_size, dst);
                            x_ptrs[i] = dst;
                        }
                    }
                } else {
                    for (uint32_t i = 0U; i < b_len; ++i) {
                        x_ptrs[i] = x_chunk + (size_t)i * (size_t)hdr->padded_k + sb_col;
                    }
                }

                for (uint32_t bg = bg_a; bg < bg_b; ++bg) {
                    uint32_t band_r0 = bg * VTQ_TRELLIS_SUPER_ROWS;
                    uint32_t n_rows = orig_m - band_r0;
                    if (n_rows > VTQ_TRELLIS_SUPER_ROWS) n_rows = VTQ_TRELLIS_SUPER_ROWS;

                    moe_decode_band_sb_transposed(w_e, dr_e, d_row_f16, sl_e, ed->num_slices,
                                                  hdr->slice_cols, codecs, luts, &cb_cache, nsb, sb,
                                                  band_r0, n_rows, active_k, w_tile_t);
                    moe_gemm_batch_sb(w_tile_t, n_rows, active_k, x_ptrs, b_len, y_batch);

                    if (reduce_sum) {
                        for (uint32_t i = 0U; i < b_len; ++i) {
                            uint32_t tok = sorted_tr[e_off + cs + i] >> 8U;
                            float *yd = y + (size_t)tok * (size_t)y_t_stride + band_r0;
                            float wt = wt_batch[i];
                            for (uint32_t r = 0U; r < n_rows; ++r) {
                                yd[r] += wt * y_batch[i][r];
                            }
                        }
                    } else if (sb == 0U) {
                        for (uint32_t i = 0U; i < b_len; ++i) {
                            uint32_t tr = sorted_tr[e_off + cs + i];
                            uint32_t tok = tr >> 8U;
                            uint32_t sr = tr & 255U;
                            float *yd = y + (size_t)tok * (size_t)y_t_stride +
                                        (size_t)sr * (size_t)y_r_stride + band_r0;
                            float wt = wt_batch[i];
                            for (uint32_t r = 0U; r < n_rows; ++r) {
                                yd[r] = wt * y_batch[i][r];
                            }
                        }
                    } else {
                        for (uint32_t i = 0U; i < b_len; ++i) {
                            uint32_t tr = sorted_tr[e_off + cs + i];
                            uint32_t tok = tr >> 8U;
                            uint32_t sr = tr & 255U;
                            float *yd = y + (size_t)tok * (size_t)y_t_stride +
                                        (size_t)sr * (size_t)y_r_stride + band_r0;
                            float wt = wt_batch[i];
                            for (uint32_t r = 0U; r < n_rows; ++r) {
                                yd[r] += wt * y_batch[i][r];
                            }
                        }
                    }
                }
            }
        }
    }
}

void VTQ_MOE_FN(const float *x, uint32_t x_t_stride, uint32_t x_r_stride, bool x_is_3d,
                uint32_t x_cols, const int32_t *topk_ids, uint32_t idx_stride,
                const float *topk_weights, uint32_t wt_stride, const uint8_t *packed_data,
                const uint8_t *packed_meta, const vtq_trellis_codec_entry *codecs, float *y,
                uint32_t y_t_stride, uint32_t y_r_stride, uint32_t active_t, uint32_t r_count,
                uint32_t orig_m, bool reduce_sum, size_t worker_id, size_t num_workers) {
    if (active_t == 0U || r_count == 0U || orig_m == 0U || num_workers == 0U ||
        worker_id >= num_workers) {
        return;
    }
    vtq_moe_meta_header hdr;
    memcpy(&hdr, packed_meta, sizeof(hdr));
    if (hdr.magic != VTQ_MOE_META_MAGIC_VAL || hdr.num_experts == 0U ||
        hdr.padded_k > VTQ_MOE_MAX_CPU_K_VAL) {
        return;
    }

    if (active_t >= 4U && hdr.num_experts <= 512U && r_count <= 256U && active_t <= 65535U &&
        (uint64_t)active_t * (uint64_t)r_count <= 8192ULL) {
        moe_grouped_prefill_noinline(
            x, x_t_stride, x_r_stride, x_is_3d, x_cols, topk_ids, idx_stride, topk_weights,
            wt_stride, packed_data, packed_meta, &hdr, codecs, y, y_t_stride, y_r_stride, active_t,
            r_count, orig_m, reduce_sum, worker_id, num_workers);
        return;
    }

    const vtq_trellis_luts *luts = vtq_trellis_get_luts();
    const vtq_moe_expert_desc *descs =
        (const vtq_moe_expert_desc *)(packed_meta + hdr.descs_byte_off);
    const int32_t *all_slices = (const int32_t *)(packed_meta + hdr.slices_byte_off);
    const uint8_t *all_d_row = packed_meta + hdr.d_row_byte_off;
    const bool d_row_f16 = (hdr.flags & VTQ_MOE_FLAG_D_ROW_F16) != 0U;
    const bool has_suh = (hdr.flags & VTQ_MOE_FLAG_HAS_SUH) != 0U;
    const bool suh_f16 = (hdr.flags & VTQ_MOE_FLAG_SUH_F16) != 0U;
    const uint8_t *all_suh = has_suh ? (packed_meta + hdr.suh_byte_off) : nullptr;
    const size_t dr_elem_bytes = d_row_f16 ? 2U : 4U;
    const size_t suh_elem_bytes = suh_f16 ? 2U : 4U;
    const vtq_rot_kind rot_kind = (vtq_rot_kind)hdr.rot_kind;
    const bool need_rot = (rot_kind != VTQ_ROT_NONE) || has_suh;
    const uint32_t n_bands = (orig_m + VTQ_TRELLIS_SUPER_ROWS - 1U) / VTQ_TRELLIS_SUPER_ROWS;

    alignas(64) float x_rot_buf[VTQ_MOE_MAX_CPU_K_VAL];
    vtq_moe_cb_cache cb_cache = {.last_fi = UINT32_MAX, .nl_idx = 0U};

    if (!reduce_sum) {
        const uint64_t total_work = (uint64_t)active_t * (uint64_t)r_count * (uint64_t)n_bands;
        const uint64_t w0 = (total_work * (uint64_t)worker_id) / (uint64_t)num_workers;
        const uint64_t w1 = (total_work * (uint64_t)(worker_id + 1U)) / (uint64_t)num_workers;
        uint32_t last_t = UINT32_MAX;
        uint32_t last_r = UINT32_MAX;
        const float *cur_x = nullptr;
        uint32_t cur_x_len = 0U;

        for (uint64_t w = w0; w < w1; ++w) {
            uint64_t slot = w / (uint64_t)n_bands;
            uint32_t bg = (uint32_t)(w - slot * (uint64_t)n_bands);
            uint32_t t = (uint32_t)(slot / (uint64_t)r_count);
            uint32_t r = (uint32_t)(slot - (uint64_t)t * (uint64_t)r_count);
            uint32_t band_r0 = bg * VTQ_TRELLIS_SUPER_ROWS;
            uint32_t n_rows = orig_m - band_r0;
            if (n_rows > VTQ_TRELLIS_SUPER_ROWS) n_rows = VTQ_TRELLIS_SUPER_ROWS;

            float *y_dst = y + (size_t)t * (size_t)y_t_stride + (size_t)r * (size_t)y_r_stride +
                           band_r0;
            int32_t e = topk_ids[(size_t)t * (size_t)idx_stride + r];
            if (e < 0 || (uint32_t)e >= hdr.num_experts) {
                memset(y_dst, 0, (size_t)n_rows * sizeof(float));
                continue;
            }
            const vtq_moe_expert_desc *ed = &descs[(uint32_t)e];
            if (t != last_t || r != last_r) {
                const float *x_src = x + (size_t)t * (size_t)x_t_stride +
                                     (x_is_3d ? ((size_t)r * (size_t)x_r_stride) : 0U);
                if (need_rot) {
                    const void *suh_e =
                        has_suh ? (all_suh + (size_t)ed->suh_off * suh_elem_bytes) : nullptr;
                    vtq_trellis_apply_rot_f32(x_src, x_cols, suh_e, suh_f16, rot_kind,
                                              hdr.rot_block_size, hdr.padded_k, false, x_rot_buf);
                    cur_x = x_rot_buf;
                    cur_x_len = hdr.padded_k;
                } else {
                    cur_x = x_src;
                    cur_x_len = x_cols;
                }
                last_t = t;
                last_r = r;
            }

            float band_out[VTQ_TRELLIS_SUPER_ROWS];
            moe_eval_band(cur_x, cur_x_len, packed_data + ed->data_byte_off,
                          all_d_row + (size_t)ed->d_row_off * dr_elem_bytes, d_row_f16,
                          all_slices + (size_t)ed->slice_off * (size_t)hdr.slice_cols,
                          ed->num_slices, hdr.slice_cols, codecs, luts, &cb_cache, hdr.padded_k,
                          band_r0, n_rows, band_out);
            if (topk_weights) {
                float wt = topk_weights[(size_t)t * (size_t)wt_stride + r];
                for (uint32_t row = 0U; row < n_rows; ++row) {
                    y_dst[row] = band_out[row] * wt;
                }
            } else {
                memcpy(y_dst, band_out, (size_t)n_rows * sizeof(float));
            }
        }
        return;
    }

    /* reduce_sum == true: partition (t, bg) bands; per token sub-range, rotate each active r once. */
    const uint64_t total_work = (uint64_t)active_t * (uint64_t)n_bands;
    const uint64_t w0 = (total_work * (uint64_t)worker_id) / (uint64_t)num_workers;
    const uint64_t w1 = (total_work * (uint64_t)(worker_id + 1U)) / (uint64_t)num_workers;

    uint64_t cur = w0;
    while (cur < w1) {
        uint32_t t = (uint32_t)(cur / (uint64_t)n_bands);
        uint32_t bg_a = (uint32_t)(cur - (uint64_t)t * (uint64_t)n_bands);
        uint64_t tok_end = ((uint64_t)t + 1ULL) * (uint64_t)n_bands;
        if (tok_end > w1) tok_end = w1;
        uint32_t bg_b = (uint32_t)(tok_end - (uint64_t)t * (uint64_t)n_bands);

        uint32_t row_start = bg_a * VTQ_TRELLIS_SUPER_ROWS;
        uint32_t row_end = bg_b * VTQ_TRELLIS_SUPER_ROWS;
        if (row_end > orig_m) row_end = orig_m;
        float *yt = y + (size_t)t * (size_t)y_t_stride;
        memset(yt + row_start, 0, (size_t)(row_end - row_start) * sizeof(float));

        const int32_t *id_row = topk_ids + (size_t)t * (size_t)idx_stride;
        const float *wt_row = topk_weights + (size_t)t * (size_t)wt_stride;

        for (uint32_t r = 0U; r < r_count; ++r) {
            int32_t e = id_row[r];
            float wt = wt_row[r];
            if (e < 0 || (uint32_t)e >= hdr.num_experts || wt == 0.0f) {
                continue;
            }
            const vtq_moe_expert_desc *ed = &descs[(uint32_t)e];
            const float *x_src = x + (size_t)t * (size_t)x_t_stride +
                                 (x_is_3d ? ((size_t)r * (size_t)x_r_stride) : 0U);
            const float *x_in = x_src;
            uint32_t x_len = x_cols;
            if (need_rot) {
                const void *suh_e =
                    has_suh ? (all_suh + (size_t)ed->suh_off * suh_elem_bytes) : nullptr;
                vtq_trellis_apply_rot_f32(x_src, x_cols, suh_e, suh_f16, rot_kind,
                                          hdr.rot_block_size, hdr.padded_k, false, x_rot_buf);
                x_in = x_rot_buf;
                x_len = hdr.padded_k;
            }
            for (uint32_t bg = bg_a; bg < bg_b; ++bg) {
                uint32_t band_r0 = bg * VTQ_TRELLIS_SUPER_ROWS;
                uint32_t n_rows = orig_m - band_r0;
                if (n_rows > VTQ_TRELLIS_SUPER_ROWS) n_rows = VTQ_TRELLIS_SUPER_ROWS;
                float band_out[VTQ_TRELLIS_SUPER_ROWS];
                moe_eval_band(x_in, x_len, packed_data + ed->data_byte_off,
                              all_d_row + (size_t)ed->d_row_off * dr_elem_bytes, d_row_f16,
                              all_slices + (size_t)ed->slice_off * (size_t)hdr.slice_cols,
                              ed->num_slices, hdr.slice_cols, codecs, luts, &cb_cache, hdr.padded_k,
                              band_r0, n_rows, band_out);
                for (uint32_t row = 0U; row < n_rows; ++row) {
                    yt[band_r0 + row] += wt * band_out[row];
                }
            }
        }
        cur = tok_end;
    }
}

#if VELRI_VTQ_IS_BASE
/* ---- Gather & Full Dequantization (Compiled Once on `base` using 128-bit Vector Decode) ---- */

static inline void decode_group16_row_base(const uint8_t *st, const vtq_trellis_codec_entry *codec,
                                           const vtq_trellis_luts *luts, const vtq_hw_cb_prep *cb,
                                           uint32_t nl_idx, const uint8_t *cg, uint32_t g,
                                           uint32_t r, float scale, float *dst) {
    vu8_16 v_lb = compute_galois_lb(luts, nl_idx, cg, r);
    vu8_16 v_u = unpack_u_vec(st, codec, luts, g, r);
    vtq_row16_t wf = v_i8_16_to_row16(decode_hw_codebook_16(v_lb, v_u, cb));
    vf32_t vs = v_splat_f32(scale);
    for (uint32_t i = 0U; i < VTQ_ROW16_VECS; ++i) {
        v_store_f32(dst + i * (uint32_t)VELRI_VTQ_VEC_F32, wf.v[i] * vs);
    }
}

void vtq_trellis_decode_single_row_base(const uint8_t *bg_data, float dr,
                                        const vtq_trellis_codec_entry *codec, uint32_t local_row,
                                        uint32_t padded_k, float *out_row) {
    if (!bg_data || !codec || !out_row || padded_k == 0U || local_row >= VTQ_TRELLIS_SUPER_ROWS) {
        return;
    }
    const vtq_trellis_luts *luts = vtq_trellis_get_luts();
    const uint32_t nsb = padded_k / VTQ_TRELLIS_TILE_COLS;
    const uint32_t nl = codec->nl;
    const uint32_t nl_idx = (nl == 4U) ? 0U : ((nl == 8U) ? 1U : 2U);
    const uint32_t h_bits = codec->h_bits;
    const uint32_t hdr_off = codec->hdr_offset;
    const float unit_mul = codec->tab_unit * codec->usb_unit;
    vtq_hw_cb_prep cb;
    prep_hw_cb(codec, &cb);

    for (uint32_t sb = 0U; sb < nsb; ++sb) {
        const uint8_t *st = bg_data + (size_t)sb * (size_t)codec->st_bytes;
        const uint8_t *usb = st + (uint32_t)codec->st_bytes - 16U;
        float sb_mul = ((float)usb[local_row] * unit_mul) * dr;
        float *dst_sb = out_row + (size_t)sb * VTQ_TRELLIS_TILE_COLS;

        for (uint32_t g = 0U; g < 16U; ++g) {
            uint16_t hdr_g[3];
            vtq_trellis_read_hdr_g(st, hdr_off, h_bits, g, hdr_g);
            float scale = codec->gain_f32[vtq_trellis_gain_idx(hdr_g, h_bits, local_row)] * sb_mul;
            decode_group16_row_base(st, codec, luts, &cb, nl_idx, st + (g << 5U), g, local_row,
                                    scale, dst_sb + (g << 4U));
        }
    }
}

void vtq_trellis_gather_base(const int32_t *ids, const uint8_t *w_data, const void *d_row,
                             bool d_row_f16, const int32_t *slices, uint32_t num_slices,
                             uint32_t slice_cols, const vtq_trellis_codec_entry *codecs, float *y,
                             uint32_t y_stride, uint32_t orig_m, uint32_t padded_k,
                             uint32_t t_start, uint32_t t_end) {
    if (t_start >= t_end || padded_k == 0U) return;
    const uint32_t nsb = padded_k / VTQ_TRELLIS_TILE_COLS;

    for (uint32_t t = t_start; t < t_end; ++t) {
        float *yt = y + (size_t)t * (size_t)y_stride;
        int32_t tok = ids[t];
        if (tok < 0 || (uint32_t)tok >= orig_m) {
            memset(yt, 0, (size_t)padded_k * sizeof(float));
            continue;
        }
        uint32_t row_idx = (uint32_t)tok;
        bool found = false;
        for (uint32_t s = 0U; s < num_slices; ++s) {
            const int32_t *srow = slices + (size_t)s * (size_t)slice_cols;
            uint32_t r0 = (uint32_t)srow[0];
            uint32_t r1 = (uint32_t)srow[1];
            if (row_idx < r0 || row_idx >= r1) continue;
            found = true;
            const vtq_trellis_codec_entry *codec = &codecs[(uint32_t)srow[2]];
            float dr = 0.0f;
            vtq_trellis_load_drow_band(d_row, d_row_f16, row_idx, 1U, &dr);

            uint32_t local_r = row_idx - r0;
            uint32_t bg = local_r >> 4U;
            uint32_t r = local_r & 15U;
            const uint8_t *bg_base = w_data + (size_t)(uint32_t)srow[3] +
                                     (size_t)bg * (size_t)nsb * (size_t)codec->st_bytes;
            vtq_trellis_decode_single_row_base(bg_base, dr, codec, r, padded_k, yt);
            break;
        }
        if (!found) memset(yt, 0, (size_t)padded_k * sizeof(float));
    }
}

void vtq_trellis_dequant_base(const uint8_t *w_data, const void *d_row, bool d_row_f16,
                              const int32_t *slices, uint32_t num_slices, uint32_t slice_cols,
                              const vtq_trellis_codec_entry *codecs, float *out, uint32_t orig_m,
                              uint32_t padded_k) {
    if (!w_data || !d_row || !slices || !codecs || !out || orig_m == 0U || padded_k == 0U) return;
    const vtq_trellis_luts *luts = vtq_trellis_get_luts();
    const uint32_t nsb = padded_k / VTQ_TRELLIS_TILE_COLS;

    for (uint32_t s = 0U; s < num_slices; ++s) {
        const int32_t *srow = slices + (size_t)s * (size_t)slice_cols;
        uint32_t r0 = (uint32_t)srow[0];
        uint32_t r1 = (uint32_t)srow[1];
        if (r0 >= orig_m) break;
        uint32_t fi = (uint32_t)srow[2];
        uint32_t slice_off = (uint32_t)srow[3];
        const vtq_trellis_codec_entry *codec = &codecs[fi];
        const uint32_t nl = codec->nl;
        const uint32_t nl_idx = (nl == 4U) ? 0U : ((nl == 8U) ? 1U : 2U);
        const uint32_t h_bits = codec->h_bits;
        const uint32_t hdr_off = codec->hdr_offset;
        const float unit_mul = codec->tab_unit * codec->usb_unit;
        vtq_hw_cb_prep cb;
        prep_hw_cb(codec, &cb);
        uint32_t nbg = (r1 - r0 + VTQ_TRELLIS_SUPER_ROWS - 1U) / VTQ_TRELLIS_SUPER_ROWS;

        for (uint32_t bg = 0U; bg < nbg; ++bg) {
            uint32_t row_base = r0 + bg * VTQ_TRELLIS_SUPER_ROWS;
            if (row_base >= orig_m) break;
            uint32_t row_lim = (r1 < orig_m) ? r1 : orig_m;
            uint32_t n_rows = row_lim - row_base;
            if (n_rows > VTQ_TRELLIS_SUPER_ROWS) n_rows = VTQ_TRELLIS_SUPER_ROWS;

            float dr_band[VTQ_TRELLIS_SUPER_ROWS];
            vtq_trellis_load_drow_band(d_row, d_row_f16, row_base, n_rows, dr_band);

            const uint8_t *bg_base =
                w_data + (size_t)slice_off + (size_t)bg * (size_t)nsb * (size_t)codec->st_bytes;
            for (uint32_t sb = 0U; sb < nsb; ++sb) {
                const uint8_t *st = bg_base + (size_t)sb * (size_t)codec->st_bytes;
                const uint8_t *usb = st + (uint32_t)codec->st_bytes - 16U;
                uint32_t col_base = sb * VTQ_TRELLIS_TILE_COLS;
                float row_mul[VTQ_TRELLIS_SUPER_ROWS];
                for (uint32_t r = 0U; r < n_rows; ++r) {
                    row_mul[r] = ((float)usb[r] * unit_mul) * dr_band[r];
                }
                for (uint32_t g = 0U; g < 16U; ++g) {
                    const uint8_t *cg = st + (g << 5U);
                    uint16_t hdr_g[3];
                    vtq_trellis_read_hdr_g(st, hdr_off, h_bits, g, hdr_g);
                    for (uint32_t r = 0U; r < n_rows; ++r) {
                        uint32_t g_idx = vtq_trellis_gain_idx(hdr_g, h_bits, r);
                        float scale = codec->gain_f32[g_idx] * row_mul[r];
                        float *dst = out + (size_t)(row_base + r) * (size_t)padded_k + col_base +
                                     (g << 4U);
                        decode_group16_row_base(st, codec, luts, &cb, nl_idx, cg, g, r, scale, dst);
                    }
                }
            }
        }
    }
}
#endif /* VELRI_VTQ_IS_BASE */
