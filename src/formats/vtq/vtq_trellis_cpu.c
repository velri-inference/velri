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
 *   - Slice-hoisted L1d FP32 codebook table (`lut_f32[0..511]`) — zero gather stalls on any LUT size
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
typedef uint16_t vu16_16 __attribute__((vector_size(32)));
typedef float vf32_t __attribute__((vector_size(VELRI_VTQ_VEC_F32 * sizeof(float))));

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
    alignas(16) uint8_t tmp[16];
    const uint32_t byte_idx = (g << 3U) + (r >> 1U);
    const uint32_t shift = (r & 1U) << 2U;
    const uint8_t b0 = (uint8_t)(plane[byte_idx] >> shift);
    if (frac_kind == VTQ_TRELLIS_FRAC_D4) {
        const uint8_t b1 = (uint8_t)(plane[128U + byte_idx] >> shift);
        const uint8_t b2 = (uint8_t)(plane[256U + byte_idx] >> shift);
        const uint8_t b3 = (uint8_t)(b0 ^ b1 ^ b2);
        for (uint32_t q = 0U; q < 4U; ++q) {
            tmp[q * 4U + 0U] = (uint8_t)((b0 >> q) & 1U);
            tmp[q * 4U + 1U] = (uint8_t)((b1 >> q) & 1U);
            tmp[q * 4U + 2U] = (uint8_t)((b2 >> q) & 1U);
            tmp[q * 4U + 3U] = (uint8_t)((b3 >> q) & 1U);
        }
    } else {
        for (uint32_t q = 0U; q < 4U; ++q) {
            uint8_t v = (uint8_t)((b0 >> q) & 1U);
            tmp[q * 4U + 0U] = v; tmp[q * 4U + 1U] = v;
            tmp[q * 4U + 2U] = v; tmp[q * 4U + 3U] = v;
        }
    }
    return v_load_u8_16(tmp);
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

/* Unpack `u` plane for all `n_rows` (<=16) of group `g`, hoisting `u_layout` dispatch and
 * loading each packed 16-byte plane line once instead of 2-8 times per group. */
static inline void unpack_u_group16(const uint8_t *st, const vtq_trellis_codec_entry *codec,
                                    const vtq_trellis_luts *luts, uint32_t g, uint32_t n_rows,
                                    vu8_16 u_rows[VTQ_TRELLIS_SUPER_ROWS]) {
    switch (codec->u_layout) {
    case VTQ_TRELLIS_U_EO1: {
        const uint8_t *p0 = st + 512U + (g << 5U);
        vu8_16 raw_e = v_load_u8_16(p0);
        vu8_16 raw_o = v_load_u8_16(p0 + 16U);
        vu8_16 one = v_splat_u8_16(1U);
        for (uint32_t r = 0U; r < n_rows; ++r) {
            vu8_16 raw = (r & 1U) ? raw_o : raw_e;
            vu8_16 mask = v_splat_u8_16((uint8_t)(1U << (r >> 1U)));
            u_rows[r] = v_i8_to_u8_16((raw & mask) == mask) & one;
        }
        break;
    }
    case VTQ_TRELLIS_U_EO_U2: {
        const uint8_t *pe = st + 512U + (g << 5U);
        const uint8_t *pu = st + 1024U + (g << 6U);
        vu8_16 raw_e = v_load_u8_16(pe);
        vu8_16 raw_o = v_load_u8_16(pe + 16U);
        vu8_16 bit4 = v_splat_u8_16(4U);
        vu8_16 m3 = v_splat_u8_16(3U);
        for (uint32_t r = 0U; r < n_rows; ++r) {
            vu8_16 raw = (r & 1U) ? raw_o : raw_e;
            vu8_16 mask = v_splat_u8_16((uint8_t)(1U << (r >> 1U)));
            vu8_16 hi = v_i8_to_u8_16((raw & mask) == mask) & bit4;
            uint32_t hp = r >> 3U;
            uint32_t odd = r & 1U;
            uint32_t sh = ((r >> 1U) & 3U) << 1U;
            vu16_8 u2r;
            memcpy(&u2r, pu + (hp << 5U) + (odd << 4U), sizeof(u2r));
            u2r = u2r >> (uint16_t)sh;
            vu8_16 lo;
            memcpy(&lo, &u2r, sizeof(lo));
            u_rows[r] = hi | (lo & m3);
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

/* ---- Galois Label XOR + Codebook Lookup & Scaling ---- */

static inline void build_slice_lut_f32(const vtq_trellis_codec_entry *codec, uint32_t lut_len,
                                       float lut_f32[512]) {
    for (uint32_t i = 0U; i < lut_len; ++i) lut_f32[i] = (float)codec->signed_lut[i];
}

static inline vu8_16 compute_galois_lb(const vtq_trellis_luts *luts, uint32_t nl_idx,
                                       const uint8_t *cg, uint32_t r) {
    const uint32_t prev_r = (r + 15U) & 15U;
    const uint32_t w_prev = (uint32_t)cg[prev_r * 2U] | ((uint32_t)cg[prev_r * 2U + 1U] << 8U);
    return v_load_u8_16(luts->lh9[nl_idx][w_prev & 0x1FFU]) ^
           v_load_u8_16(luts->l0[nl_idx][cg[r * 2U + 1U]]) ^
           v_load_u8_16(luts->l1[nl_idx][cg[r * 2U + 0U]]);
}

static inline void compute_idx16_u16(vu8_16 v_lb, vu8_16 v_u, uint32_t u_shift, uint16_t out[16]) {
    vu16_16 lb16 = __builtin_convertvector(v_lb, vu16_16);
    vu16_16 u16 = __builtin_convertvector(v_u, vu16_16);
    vu16_16 idx = (lb16 << (uint16_t)u_shift) | u16;
    memcpy(out, &idx, sizeof(idx));
}

static inline vf32_t gather_lut_vec_u8(const float *lut, const uint8_t *idx) {
#if VELRI_VTQ_VEC_F32 == 16
    return (vf32_t){lut[idx[0]],  lut[idx[1]],  lut[idx[2]],  lut[idx[3]],
                    lut[idx[4]],  lut[idx[5]],  lut[idx[6]],  lut[idx[7]],
                    lut[idx[8]],  lut[idx[9]],  lut[idx[10]], lut[idx[11]],
                    lut[idx[12]], lut[idx[13]], lut[idx[14]], lut[idx[15]]};
#elif VELRI_VTQ_VEC_F32 == 8
    return (vf32_t){lut[idx[0]], lut[idx[1]], lut[idx[2]], lut[idx[3]],
                    lut[idx[4]], lut[idx[5]], lut[idx[6]], lut[idx[7]]};
#else
    return (vf32_t){lut[idx[0]], lut[idx[1]], lut[idx[2]], lut[idx[3]]};
#endif
}

static inline vf32_t gather_lut_vec_u16(const float *lut, const uint16_t *idx) {
#if VELRI_VTQ_VEC_F32 == 16
    return (vf32_t){lut[idx[0]],  lut[idx[1]],  lut[idx[2]],  lut[idx[3]],
                    lut[idx[4]],  lut[idx[5]],  lut[idx[6]],  lut[idx[7]],
                    lut[idx[8]],  lut[idx[9]],  lut[idx[10]], lut[idx[11]],
                    lut[idx[12]], lut[idx[13]], lut[idx[14]], lut[idx[15]]};
#elif VELRI_VTQ_VEC_F32 == 8
    return (vf32_t){lut[idx[0]], lut[idx[1]], lut[idx[2]], lut[idx[3]],
                    lut[idx[4]], lut[idx[5]], lut[idx[6]], lut[idx[7]]};
#else
    return (vf32_t){lut[idx[0]], lut[idx[1]], lut[idx[2]], lut[idx[3]]};
#endif
}

/* Decode 16x256 super-tile into transposed layout `w_tile_t[col][row]` (16 KiB in L1d). */
static void decode_supertile_transposed(
    const uint8_t *st, const vtq_trellis_codec_entry *codec, const vtq_trellis_luts *luts,
    const float *lut_f32, uint32_t nl_idx, uint32_t u_shift, uint32_t lut_len, uint32_t n_rows,
    uint32_t active_k, float w_tile_t[VTQ_TRELLIS_TILE_COLS][VTQ_TRELLIS_SUPER_ROWS]) {
    const uint32_t h_bits = codec->h_bits;
    const uint32_t hdr_off = codec->hdr_offset;
    const uint8_t *usb = st + (uint32_t)codec->st_bytes - 16U;
    const float unit_mul = codec->tab_unit * codec->usb_unit;
    float row_unit[VTQ_TRELLIS_SUPER_ROWS];
    for (uint32_t r = 0U; r < n_rows; ++r) row_unit[r] = (float)usb[r] * unit_mul;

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
            float scale = codec->gain_f32[g_idx] * row_unit[r];
            vu8_16 v_lb = compute_galois_lb(luts, nl_idx, cg, r);
            vu8_16 v_u = u_rows[r];
            if (lut_len <= 256U) {
                vu8_16 v_idx = v_shl_u8_16_nocarry(v_lb, u_shift) | v_u;
                alignas(16) uint8_t idx[16];
                memcpy(idx, &v_idx, sizeof(idx));
                for (uint32_t j = 0U; j < 16U; ++j) w_tile_t[col_off + j][r] = lut_f32[idx[j]] * scale;
            } else {
                alignas(32) uint16_t idx[16];
                compute_idx16_u16(v_lb, v_u, u_shift, idx);
                for (uint32_t j = 0U; j < 16U; ++j) w_tile_t[col_off + j][r] = lut_f32[idx[j]] * scale;
            }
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

/* ---- Fused T=1 Decode GEMV (Zero `w_tile` Traffic) ---- */

static void gemv_band_t1(const float *x, uint32_t x_cols, const uint8_t *bg_base, uint32_t nsb,
                         const vtq_trellis_codec_entry *codec, const vtq_trellis_luts *luts,
                         const float *lut_f32, uint32_t nl_idx, uint32_t u_shift, uint32_t lut_len,
                         uint32_t n_rows, float *yt) {
    const uint32_t h_bits = codec->h_bits;
    const uint32_t hdr_off = codec->hdr_offset;
    const float unit_mul = codec->tab_unit * codec->usb_unit;
    vf32_t acc_v[VTQ_TRELLIS_SUPER_ROWS];
    for (uint32_t r = 0U; r < n_rows; ++r) acc_v[r] = v_splat_f32(0.0f);

    for (uint32_t sb = 0U; sb < nsb; ++sb) {
        uint32_t sb_col = sb * VTQ_TRELLIS_TILE_COLS;
        if (sb_col >= x_cols) break;
        const uint8_t *st = bg_base + (size_t)sb * (size_t)codec->st_bytes;
        const uint8_t *usb = st + (uint32_t)codec->st_bytes - 16U;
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
            for (uint32_t r = 0U; r < n_rows; ++r) {
                uint32_t g_idx = vtq_trellis_gain_idx(hdr_g, h_bits, r);
                vf32_t vscale = v_splat_f32(codec->gain_f32[g_idx] * row_unit[r]);
                vu8_16 v_lb = compute_galois_lb(luts, nl_idx, cg, r);
                vu8_16 v_u = u_rows[r];
                vf32_t prod;
                if (lut_len <= 256U) {
                    vu8_16 v_idx = v_shl_u8_16_nocarry(v_lb, u_shift) | v_u;
                    alignas(16) uint8_t idx[16];
                    memcpy(idx, &v_idx, sizeof(idx));
                    prod = gather_lut_vec_u8(lut_f32, idx) * xv.v[0];
                    for (uint32_t i = 1U; i < VTQ_ROW16_VECS; ++i) {
                        prod = prod + gather_lut_vec_u8(lut_f32, idx + i * (uint32_t)VELRI_VTQ_VEC_F32) *
                                          xv.v[i];
                    }
                } else {
                    alignas(32) uint16_t idx[16];
                    compute_idx16_u16(v_lb, v_u, u_shift, idx);
                    prod = gather_lut_vec_u16(lut_f32, idx) * xv.v[0];
                    for (uint32_t i = 1U; i < VTQ_ROW16_VECS; ++i) {
                        prod = prod + gather_lut_vec_u16(lut_f32, idx + i * (uint32_t)VELRI_VTQ_VEC_F32) *
                                          xv.v[i];
                    }
                }
                acc_v[r] = acc_v[r] + prod * vscale;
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
    alignas(64) float lut_f32[512];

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
        const uint32_t u_shift = (uint32_t)(codec->k_bits - 1U);
        const uint32_t lut_len = nl << u_shift;
        build_slice_lut_f32(codec, lut_len, lut_f32);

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
                gemv_band_t1(x, x_cols, bg_base, nsb, codec, luts, lut_f32, nl_idx, u_shift,
                             lut_len, n_rows, y + row_base);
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
                                            luts, lut_f32, nl_idx, u_shift, lut_len, n_rows,
                                            active_k, w_tile_t);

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

static void moe_eval_band(const float *x_in, uint32_t x_len, const uint8_t *w_data,
                          const void *d_row, bool d_row_f16, const int32_t *slices,
                          uint32_t num_slices, uint32_t slice_cols,
                          const vtq_trellis_codec_entry *codecs, const vtq_trellis_luts *luts,
                          uint32_t padded_k, uint32_t band_r0, uint32_t n_rows, float *out_band) {
    const uint32_t nsb = padded_k / VTQ_TRELLIS_TILE_COLS;
    float dr_band[VTQ_TRELLIS_SUPER_ROWS];
    vtq_trellis_load_drow_band(d_row, d_row_f16, band_r0, n_rows, dr_band);

    /* Fast path: entire band lies aligned inside a single slice. */
    for (uint32_t s = 0U; s < num_slices; ++s) {
        const int32_t *srow = slices + (size_t)s * (size_t)slice_cols;
        uint32_t r0 = (uint32_t)srow[0];
        uint32_t r1 = (uint32_t)srow[1];
        if (band_r0 >= r0 && band_r0 + n_rows <= r1 && ((band_r0 - r0) & 15U) == 0U) {
            const vtq_trellis_codec_entry *codec = &codecs[(uint32_t)srow[2]];
            const uint32_t nl = codec->nl;
            const uint32_t nl_idx = (nl == 4U) ? 0U : ((nl == 8U) ? 1U : 2U);
            const uint32_t u_shift = (uint32_t)(codec->k_bits - 1U);
            const uint32_t lut_len = nl << u_shift;
            alignas(64) float lut_f32[512];
            build_slice_lut_f32(codec, lut_len, lut_f32);
            uint32_t local_bg = (band_r0 - r0) >> 4U;
            const uint8_t *bg_base = w_data + (size_t)(uint32_t)srow[3] +
                                     (size_t)local_bg * (size_t)nsb * (size_t)codec->st_bytes;
            gemv_band_t1(x_in, x_len, bg_base, nsb, codec, luts, lut_f32, nl_idx, u_shift, lut_len,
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
                          ed->num_slices, hdr.slice_cols, codecs, luts, hdr.padded_k, band_r0,
                          n_rows, band_out);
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
                              ed->num_slices, hdr.slice_cols, codecs, luts, hdr.padded_k, band_r0,
                              n_rows, band_out);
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
                                           const vtq_trellis_luts *luts, const float *lut_f32,
                                           uint32_t nl_idx, uint32_t u_shift, uint32_t lut_len,
                                           const uint8_t *cg, uint32_t g, uint32_t r, float scale,
                                           float *dst) {
    vu8_16 v_lb = compute_galois_lb(luts, nl_idx, cg, r);
    vu8_16 v_u = unpack_u_vec(st, codec, luts, g, r);
    vf32_t vs = v_splat_f32(scale);
    if (lut_len <= 256U) {
        vu8_16 v_idx = v_shl_u8_16_nocarry(v_lb, u_shift) | v_u;
        alignas(16) uint8_t idx[16];
        memcpy(idx, &v_idx, sizeof(idx));
        for (uint32_t k = 0U; k < 16U; k += 4U) {
            v_store_f32(dst + k, gather_lut_vec_u8(lut_f32, idx + k) * vs);
        }
    } else {
        alignas(32) uint16_t idx[16];
        compute_idx16_u16(v_lb, v_u, u_shift, idx);
        for (uint32_t k = 0U; k < 16U; k += 4U) {
            v_store_f32(dst + k, gather_lut_vec_u16(lut_f32, idx + k) * vs);
        }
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
    const uint32_t u_shift = (uint32_t)(codec->k_bits - 1U);
    const uint32_t lut_len = nl << u_shift;
    const uint32_t h_bits = codec->h_bits;
    const uint32_t hdr_off = codec->hdr_offset;
    const float unit_mul = codec->tab_unit * codec->usb_unit;
    alignas(64) float lut_f32[512];
    build_slice_lut_f32(codec, lut_len, lut_f32);

    for (uint32_t sb = 0U; sb < nsb; ++sb) {
        const uint8_t *st = bg_data + (size_t)sb * (size_t)codec->st_bytes;
        const uint8_t *usb = st + (uint32_t)codec->st_bytes - 16U;
        float sb_mul = ((float)usb[local_row] * unit_mul) * dr;
        float *dst_sb = out_row + (size_t)sb * VTQ_TRELLIS_TILE_COLS;

        for (uint32_t g = 0U; g < 16U; ++g) {
            uint16_t hdr_g[3];
            vtq_trellis_read_hdr_g(st, hdr_off, h_bits, g, hdr_g);
            float scale = codec->gain_f32[vtq_trellis_gain_idx(hdr_g, h_bits, local_row)] * sb_mul;
            decode_group16_row_base(st, codec, luts, lut_f32, nl_idx, u_shift, lut_len,
                                    st + (g << 5U), g, local_row, scale, dst_sb + (g << 4U));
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
    alignas(64) float lut_f32[512];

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
        const uint32_t u_shift = (uint32_t)(codec->k_bits - 1U);
        const uint32_t lut_len = nl << u_shift;
        const uint32_t h_bits = codec->h_bits;
        const uint32_t hdr_off = codec->hdr_offset;
        const float unit_mul = codec->tab_unit * codec->usb_unit;
        build_slice_lut_f32(codec, lut_len, lut_f32);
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
                        decode_group16_row_base(st, codec, luts, lut_f32, nl_idx, u_shift, lut_len,
                                                cg, g, r, scale, dst);
                    }
                }
            }
        }
    }
}
#endif /* VELRI_VTQ_IS_BASE */
