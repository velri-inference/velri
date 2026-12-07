#include "formats/vtq/vtq_internal.h"

#include <immintrin.h>
#include <string.h>

/*
 * x86_64 AVX2 + FMA High-Speed `.vtq` Trellis 16x256 Linear Kernel.
 *
 * Uses GF(2)-linear Galois-1024 LUTs (`lh9 ^ l0 ^ l1`), vectorized `u`-plane unpacking,
 * `vpshufb` codebook lookups, fused `T=1` decode GEMV (zero `w_tile` traffic), and
 * 8-token AVX2 FMA tiled GEMM (0 B scratch, stack/L1 tile reuse) for `T > 1`.
 */

static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

static inline __m128i unpack_eo_vec(const uint8_t *plane, uint32_t g, uint32_t r) {
    const uint32_t odd = r & 1U;
    const uint32_t p = r >> 1U;
    __m128i raw = _mm_loadu_si128((const __m128i *)(plane + (g << 5U) + (odd << 4U)));
    __m128i mask = _mm_set1_epi8((char)(1U << p));
    __m128i bit = _mm_cmpeq_epi8(_mm_and_si128(raw, mask), mask);
    return _mm_and_si128(bit, _mm_set1_epi8(1));
}

static inline __m128i unpack_u2_vec(const uint8_t *plane, uint32_t g, uint32_t r) {
    const uint32_t hp = r >> 3U;
    const uint32_t odd = r & 1U;
    const uint32_t k2 = (r >> 1U) & 3U;
    __m128i raw = _mm_loadu_si128((const __m128i *)(plane + (g << 6U) + (hp << 5U) + (odd << 4U)));
    __m128i sh = _mm_srli_epi16(raw, (int)(k2 << 1U));
    return _mm_and_si128(sh, _mm_set1_epi8(3));
}

static inline __m128i unpack_u4_vec(const uint8_t *plane, uint32_t g, uint32_t r) {
    const uint32_t qp = r >> 2U;
    const uint32_t odd = r & 1U;
    const uint32_t k4 = (r >> 1U) & 1U;
    __m128i raw = _mm_loadu_si128((const __m128i *)(plane + (g << 7U) + (qp << 5U) + (odd << 4U)));
    __m128i sh = k4 ? _mm_srli_epi16(raw, 4) : raw;
    return _mm_and_si128(sh, _mm_set1_epi8(15));
}

static inline __m128i unpack_lsb_vec(const uint8_t *plane, uint8_t frac_kind,
                                     const vtq_trellis_luts *luts, uint32_t g, uint32_t r) {
    if (frac_kind == VTQ_TRELLIS_FRAC_PLAIN) {
        return unpack_eo_vec(plane, g, r);
    }
    if (frac_kind == VTQ_TRELLIS_FRAC_GOSSET84) {
        return _mm_load_si128((const __m128i *)luts->ham_lut[plane[(g << 4U) + r]]);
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
            tmp[q * 4U + 0U] = v;
            tmp[q * 4U + 1U] = v;
            tmp[q * 4U + 2U] = v;
            tmp[q * 4U + 3U] = v;
        }
    }
    return _mm_load_si128((const __m128i *)tmp);
}

static inline __m128i unpack_u_vec(const uint8_t *st, const vtq_trellis_codec_entry *codec,
                                   const vtq_trellis_luts *luts, uint32_t g, uint32_t r) {
    switch (codec->u_layout) {
    case VTQ_TRELLIS_U_LSB_ONLY:
        return unpack_lsb_vec(st + 512U, codec->frac_kind, luts, g, r);
    case VTQ_TRELLIS_U_EO1:
        return unpack_eo_vec(st + 512U, g, r);
    case VTQ_TRELLIS_U_EO_U2: {
        __m128i hi = _mm_slli_epi16(unpack_eo_vec(st + 512U, g, r), 2);
        return _mm_or_si128(hi, unpack_u2_vec(st + 1024U, g, r));
    }
    case VTQ_TRELLIS_U_EO_U2_EO: {
        __m128i b3 = _mm_slli_epi16(unpack_eo_vec(st + 512U, g, r), 3);
        __m128i b2 = _mm_slli_epi16(unpack_eo_vec(st + 2048U, g, r), 2);
        return _mm_or_si128(_mm_or_si128(b3, b2), unpack_u2_vec(st + 1024U, g, r));
    }
    case VTQ_TRELLIS_U_EO_U4: {
        __m128i b4 = _mm_slli_epi16(unpack_eo_vec(st + 512U, g, r), 4);
        return _mm_or_si128(b4, unpack_u4_vec(st + 1024U, g, r));
    }
    case VTQ_TRELLIS_U_GENERAL_EO_LSB: {
        const uint32_t k_bits = codec->k_bits;
        __m128i u = _mm_slli_epi16(unpack_eo_vec(st + 512U, g, r), (int)(k_bits - 2U));
        uint32_t off = 1024U;
        for (int bit = (int)k_bits - 3; bit >= 1; --bit) {
            u = _mm_or_si128(u, _mm_slli_epi16(unpack_eo_vec(st + off, g, r), bit));
            off += 512U;
        }
        return _mm_or_si128(u, unpack_lsb_vec(st + off, codec->frac_kind, luts, g, r));
    }
    default:
        return _mm_setzero_si128();
    }
}

static inline __m256 gather_lut8_avx2(const int *lut_words, __m128i lb8, __m128i u8,
                                      uint32_t u_shift) {
    __m256i idx = _mm256_or_si256(_mm256_slli_epi32(_mm256_cvtepu8_epi32(lb8), (int)u_shift),
                                  _mm256_cvtepu8_epi32(u8));
    __m256i w = _mm256_i32gather_epi32(lut_words, _mm256_srli_epi32(idx, 2), 4);
    __m256i sh = _mm256_slli_epi32(_mm256_and_si256(idx, _mm256_set1_epi32(3)), 3);
    __m256i s = _mm256_srai_epi32(_mm256_slli_epi32(_mm256_srlv_epi32(w, sh), 24), 24);
    return _mm256_cvtepi32_ps(s);
}

static inline void decode_row16_avx2(const uint8_t *st, const vtq_trellis_codec_entry *codec,
                                     const vtq_trellis_luts *luts, uint32_t nl_idx,
                                     uint32_t u_shift, uint32_t lut_len, const uint8_t *cg,
                                     uint32_t g, uint32_t r, __m256 *out_lo, __m256 *out_hi) {
    const uint32_t prev_r = (r + 15U) & 15U;
    const uint32_t w_prev = (uint32_t)cg[prev_r * 2U] | ((uint32_t)cg[prev_r * 2U + 1U] << 8U);
    __m128i v_lb = _mm_xor_si128(
        _mm_load_si128((const __m128i *)luts->lh9[nl_idx][w_prev & 0x1FFU]),
        _mm_xor_si128(_mm_load_si128((const __m128i *)luts->l0[nl_idx][cg[r * 2U + 1U]]),
                      _mm_load_si128((const __m128i *)luts->l1[nl_idx][cg[r * 2U + 0U]])));
    __m128i v_u = unpack_u_vec(st, codec, luts, g, r);

    __m128i w_i8;
    if (lut_len <= 16U) {
        __m128i idx = _mm_or_si128(_mm_slli_epi16(v_lb, (int)u_shift), v_u);
        __m128i t0 = _mm_loadu_si128((const __m128i *)codec->signed_lut);
        w_i8 = _mm_shuffle_epi8(t0, idx);
    } else if (lut_len == 32U) {
        __m128i idx = _mm_or_si128(_mm_slli_epi16(v_lb, (int)u_shift), v_u);
        __m128i lo_idx = _mm_and_si128(idx, _mm_set1_epi8(0x0F));
        __m128i r0 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(codec->signed_lut + 0)), lo_idx);
        __m128i r1 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(codec->signed_lut + 16)), lo_idx);
        w_i8 = _mm_blendv_epi8(r0, r1, _mm_slli_epi16(idx, 3));
    } else if (lut_len == 64U) {
        __m128i idx = _mm_or_si128(_mm_slli_epi16(v_lb, (int)u_shift), v_u);
        __m128i lo_idx = _mm_and_si128(idx, _mm_set1_epi8(0x0F));
        __m128i r0 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(codec->signed_lut + 0)), lo_idx);
        __m128i r1 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(codec->signed_lut + 16)), lo_idx);
        __m128i r2 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(codec->signed_lut + 32)), lo_idx);
        __m128i r3 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(codec->signed_lut + 48)), lo_idx);
        __m128i sel4 = _mm_slli_epi16(idx, 3);
        w_i8 = _mm_blendv_epi8(_mm_blendv_epi8(r0, r1, sel4), _mm_blendv_epi8(r2, r3, sel4),
                               _mm_slli_epi16(idx, 2));
    } else {
        /* Vectorized 128/256/512-entry codebook lookup via 4-byte-aligned AVX2 gather strictly
         * inside signed_lut[0..511] (zero stack spills, zero OOB reads). */
        const int *lut_words = (const int *)(const void *)codec->signed_lut;
        *out_lo = gather_lut8_avx2(lut_words, v_lb, v_u, u_shift);
        *out_hi = gather_lut8_avx2(lut_words, _mm_srli_si128(v_lb, 8), _mm_srli_si128(v_u, 8),
                                   u_shift);
        return;
    }

    *out_lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w_i8));
    *out_hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w_i8, 8)));
}

static void decode_supertile_rows_avx2(
    const uint8_t *st, const vtq_trellis_codec_entry *codec, const vtq_trellis_luts *luts,
    uint32_t n_rows, float w_tile[VTQ_TRELLIS_SUPER_ROWS][VTQ_TRELLIS_TILE_COLS]) {
    const uint32_t nl = codec->nl;
    const uint32_t nl_idx = (nl == 4U) ? 0U : ((nl == 8U) ? 1U : 2U);
    const uint32_t u_shift = (uint32_t)(codec->k_bits - 1U);
    const uint32_t lut_len = nl << u_shift;
    const uint32_t h_bits = codec->h_bits;
    const uint32_t hdr_off = codec->hdr_offset;
    const uint8_t *usb = st + (uint32_t)codec->st_bytes - 16U;
    const float unit_mul = codec->tab_unit * codec->usb_unit;

    for (uint32_t g = 0U; g < 16U; ++g) {
        const uint8_t *cg = st + (g << 5U);
        uint16_t hdr_g[3];
        vtq_trellis_read_hdr_g(st, hdr_off, h_bits, g, hdr_g);
        for (uint32_t r = 0U; r < n_rows; ++r) {
            uint32_t g_idx = vtq_trellis_gain_idx(hdr_g, h_bits, r);
            __m256 vscale = _mm256_set1_ps(codec->gain_f32[g_idx] * ((float)usb[r] * unit_mul));
            __m256 w_lo, w_hi;
            decode_row16_avx2(st, codec, luts, nl_idx, u_shift, lut_len, cg, g, r, &w_lo, &w_hi);
            float *dst = w_tile[r] + (g << 4U);
            _mm256_store_ps(dst + 0U, _mm256_mul_ps(w_lo, vscale));
            _mm256_store_ps(dst + 8U, _mm256_mul_ps(w_hi, vscale));
        }
    }
}

static inline void gemm_tile4_avx2(const float w_tile[VTQ_TRELLIS_SUPER_ROWS][VTQ_TRELLIS_TILE_COLS],
                                   uint32_t n_rows, uint32_t vec_k, uint32_t active_k,
                                   const float *x0, const float *x1, const float *x2,
                                   const float *x3, float *y0, float *y1, float *y2, float *y3) {
    uint32_t r = 0U;
    for (; r + 2U < n_rows; r += 3U) {
        const float *w0 = w_tile[r + 0U];
        const float *w1 = w_tile[r + 1U];
        const float *w2 = w_tile[r + 2U];
        __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
        __m256 a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
        __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
        __m256 a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();
        __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
        __m256 a22 = _mm256_setzero_ps(), a23 = _mm256_setzero_ps();
        for (uint32_t c = 0U; c < vec_k; c += 8U) {
            __m256 wv0 = _mm256_load_ps(w0 + c);
            __m256 wv1 = _mm256_load_ps(w1 + c);
            __m256 wv2 = _mm256_load_ps(w2 + c);
            __m256 xv = _mm256_loadu_ps(x0 + c);
            a00 = _mm256_fmadd_ps(wv0, xv, a00);
            a10 = _mm256_fmadd_ps(wv1, xv, a10);
            a20 = _mm256_fmadd_ps(wv2, xv, a20);
            xv = _mm256_loadu_ps(x1 + c);
            a01 = _mm256_fmadd_ps(wv0, xv, a01);
            a11 = _mm256_fmadd_ps(wv1, xv, a11);
            a21 = _mm256_fmadd_ps(wv2, xv, a21);
            xv = _mm256_loadu_ps(x2 + c);
            a02 = _mm256_fmadd_ps(wv0, xv, a02);
            a12 = _mm256_fmadd_ps(wv1, xv, a12);
            a22 = _mm256_fmadd_ps(wv2, xv, a22);
            xv = _mm256_loadu_ps(x3 + c);
            a03 = _mm256_fmadd_ps(wv0, xv, a03);
            a13 = _mm256_fmadd_ps(wv1, xv, a13);
            a23 = _mm256_fmadd_ps(wv2, xv, a23);
        }
        float s00 = y0[r + 0U] + hsum256_ps(a00);
        float s01 = y1[r + 0U] + hsum256_ps(a01);
        float s02 = y2[r + 0U] + hsum256_ps(a02);
        float s03 = y3[r + 0U] + hsum256_ps(a03);
        float s10 = y0[r + 1U] + hsum256_ps(a10);
        float s11 = y1[r + 1U] + hsum256_ps(a11);
        float s12 = y2[r + 1U] + hsum256_ps(a12);
        float s13 = y3[r + 1U] + hsum256_ps(a13);
        float s20 = y0[r + 2U] + hsum256_ps(a20);
        float s21 = y1[r + 2U] + hsum256_ps(a21);
        float s22 = y2[r + 2U] + hsum256_ps(a22);
        float s23 = y3[r + 2U] + hsum256_ps(a23);
        for (uint32_t c = vec_k; c < active_k; ++c) {
            float fv0 = w0[c], fv1 = w1[c], fv2 = w2[c];
            float cx0 = x0[c], cx1 = x1[c], cx2 = x2[c], cx3 = x3[c];
            s00 += fv0 * cx0; s01 += fv0 * cx1; s02 += fv0 * cx2; s03 += fv0 * cx3;
            s10 += fv1 * cx0; s11 += fv1 * cx1; s12 += fv1 * cx2; s13 += fv1 * cx3;
            s20 += fv2 * cx0; s21 += fv2 * cx1; s22 += fv2 * cx2; s23 += fv2 * cx3;
        }
        y0[r + 0U] = s00; y1[r + 0U] = s01; y2[r + 0U] = s02; y3[r + 0U] = s03;
        y0[r + 1U] = s10; y1[r + 1U] = s11; y2[r + 1U] = s12; y3[r + 1U] = s13;
        y0[r + 2U] = s20; y1[r + 2U] = s21; y2[r + 2U] = s22; y3[r + 2U] = s23;
    }
    for (; r < n_rows; ++r) {
        const float *wr = w_tile[r];
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        for (uint32_t c = 0U; c < vec_k; c += 8U) {
            __m256 wv = _mm256_load_ps(wr + c);
            a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x0 + c), a0);
            a1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x1 + c), a1);
            a2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x2 + c), a2);
            a3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x3 + c), a3);
        }
        float s0 = y0[r] + hsum256_ps(a0), s1 = y1[r] + hsum256_ps(a1);
        float s2 = y2[r] + hsum256_ps(a2), s3 = y3[r] + hsum256_ps(a3);
        for (uint32_t c = vec_k; c < active_k; ++c) {
            float wv = wr[c];
            s0 += wv * x0[c]; s1 += wv * x1[c];
            s2 += wv * x2[c]; s3 += wv * x3[c];
        }
        y0[r] = s0; y1[r] = s1; y2[r] = s2; y3[r] = s3;
    }
}

void vtq_trellis_linear_avx2_f32(const float *x, uint32_t x_stride, uint32_t x_cols,
                                 const uint8_t *w_data, const float *bias, const void *d_row,
                                 bool d_row_f16, const int32_t *slices, uint32_t num_slices,
                                 uint32_t slice_cols, const vtq_trellis_codec_entry *codecs,
                                 float *y, uint32_t y_stride, uint32_t rows, uint32_t orig_m,
                                 uint32_t padded_k, uint32_t bg_start, uint32_t bg_end) {
    if (rows == 0U || orig_m == 0U || bg_start >= bg_end) {
        return;
    }
    const vtq_trellis_luts *luts = vtq_trellis_get_luts();
    const uint32_t nsb = padded_k / VTQ_TRELLIS_TILE_COLS;
    alignas(64) float w_tile[VTQ_TRELLIS_SUPER_ROWS][VTQ_TRELLIS_TILE_COLS];

    uint32_t global_bg = 0U;
    for (uint32_t s = 0U; s < num_slices && global_bg < bg_end; ++s) {
        const int32_t *srow = slices + (size_t)s * slice_cols;
        uint32_t r0 = (uint32_t)srow[0];
        uint32_t r1 = (uint32_t)srow[1];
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
        uint32_t nbg = (r1 - r0 + VTQ_TRELLIS_SUPER_ROWS - 1U) / VTQ_TRELLIS_SUPER_ROWS;

        if (global_bg + nbg <= bg_start) {
            global_bg += nbg;
            continue;
        }
        uint32_t lb0 = (bg_start > global_bg) ? (bg_start - global_bg) : 0U;
        uint32_t lb1 = (bg_end < global_bg + nbg) ? (bg_end - global_bg) : nbg;

        for (uint32_t bg = lb0; bg < lb1; ++bg) {
            uint32_t row_base = r0 + bg * VTQ_TRELLIS_SUPER_ROWS;
            if (row_base >= orig_m) {
                continue;
            }
            uint32_t row_lim = r1 < orig_m ? r1 : orig_m;
            uint32_t n_rows = row_lim - row_base;
            if (n_rows > VTQ_TRELLIS_SUPER_ROWS) {
                n_rows = VTQ_TRELLIS_SUPER_ROWS;
            }

            float dr_band[VTQ_TRELLIS_SUPER_ROWS];
            vtq_trellis_load_drow_band(d_row, d_row_f16, row_base, n_rows, dr_band);

            const uint8_t *bg_base =
                w_data + (size_t)slice_off + (size_t)bg * (size_t)nsb * (size_t)codec->st_bytes;

            if (rows == 1U) {
                __m256 acc_v[VTQ_TRELLIS_SUPER_ROWS];
                for (uint32_t r = 0U; r < n_rows; ++r) {
                    acc_v[r] = _mm256_setzero_ps();
                }
                for (uint32_t sb = 0U; sb < nsb; ++sb) {
                    uint32_t sb_col = sb * VTQ_TRELLIS_TILE_COLS;
                    if (sb_col >= x_cols) break;
                    const uint8_t *st = bg_base + (size_t)sb * (size_t)codec->st_bytes;
                    const uint8_t *usb = st + (uint32_t)codec->st_bytes - 16U;

                    for (uint32_t g = 0U; g < 16U; ++g) {
                        uint32_t col_base = sb_col + (g << 4U);
                        if (col_base >= x_cols) break;
                        __m256 x_lo, x_hi;
                        if (col_base + 16U <= x_cols) {
                            x_lo = _mm256_loadu_ps(x + col_base);
                            x_hi = _mm256_loadu_ps(x + col_base + 8U);
                        } else {
                            alignas(32) float x_tmp[16] = {0.0f};
                            uint32_t rem = x_cols - col_base;
                            memcpy(x_tmp, x + col_base, (size_t)rem * sizeof(float));
                            x_lo = _mm256_load_ps(x_tmp + 0U);
                            x_hi = _mm256_load_ps(x_tmp + 8U);
                        }

                        const uint8_t *cg = st + (g << 5U);
                        uint16_t hdr_g[3];
                        vtq_trellis_read_hdr_g(st, hdr_off, h_bits, g, hdr_g);
                        for (uint32_t r = 0U; r < n_rows; ++r) {
                            uint32_t g_idx = vtq_trellis_gain_idx(hdr_g, h_bits, r);
                            __m256 vscale =
                                _mm256_set1_ps(codec->gain_f32[g_idx] * ((float)usb[r] * unit_mul));
                            __m256 w_lo, w_hi;
                            decode_row16_avx2(st, codec, luts, nl_idx, u_shift, lut_len, cg, g, r,
                                              &w_lo, &w_hi);
                            __m256 prod = _mm256_fmadd_ps(w_lo, x_lo, _mm256_mul_ps(w_hi, x_hi));
                            acc_v[r] = _mm256_fmadd_ps(prod, vscale, acc_v[r]);
                        }
                    }
                }
                float *yt = y + row_base;
                for (uint32_t r = 0U; r < n_rows; ++r) yt[r] = hsum256_ps(acc_v[r]);
                vtq_trellis_apply_epilogue(y, y_stride, 1U, row_base, n_rows, dr_band, bias);
                continue;
            }

            for (uint32_t t = 0U; t < rows; ++t) {
                float *yt = y + (size_t)t * y_stride + row_base;
                for (uint32_t r = 0U; r < n_rows; ++r) {
                    yt[r] = 0.0f;
                }
            }

            for (uint32_t sb = 0U; sb < nsb; ++sb) {
                uint32_t col_base = sb * VTQ_TRELLIS_TILE_COLS;
                if (col_base >= x_cols) {
                    break;
                }
                uint32_t active_k = x_cols - col_base;
                if (active_k > VTQ_TRELLIS_TILE_COLS) {
                    active_k = VTQ_TRELLIS_TILE_COLS;
                }
                uint32_t vec_k = active_k & ~7U;

                decode_supertile_rows_avx2(bg_base + (size_t)sb * (size_t)codec->st_bytes, codec,
                                           luts, n_rows, w_tile);

                uint32_t t = 0U;
                for (; t + 7U < rows; t += 8U) {
                    gemm_tile4_avx2(w_tile, n_rows, vec_k, active_k,
                                    x + (size_t)(t + 0U) * x_stride + col_base,
                                    x + (size_t)(t + 1U) * x_stride + col_base,
                                    x + (size_t)(t + 2U) * x_stride + col_base,
                                    x + (size_t)(t + 3U) * x_stride + col_base,
                                    y + (size_t)(t + 0U) * y_stride + row_base,
                                    y + (size_t)(t + 1U) * y_stride + row_base,
                                    y + (size_t)(t + 2U) * y_stride + row_base,
                                    y + (size_t)(t + 3U) * y_stride + row_base);
                    gemm_tile4_avx2(w_tile, n_rows, vec_k, active_k,
                                    x + (size_t)(t + 4U) * x_stride + col_base,
                                    x + (size_t)(t + 5U) * x_stride + col_base,
                                    x + (size_t)(t + 6U) * x_stride + col_base,
                                    x + (size_t)(t + 7U) * x_stride + col_base,
                                    y + (size_t)(t + 4U) * y_stride + row_base,
                                    y + (size_t)(t + 5U) * y_stride + row_base,
                                    y + (size_t)(t + 6U) * y_stride + row_base,
                                    y + (size_t)(t + 7U) * y_stride + row_base);
                }
                for (; t + 3U < rows; t += 4U) {
                    gemm_tile4_avx2(w_tile, n_rows, vec_k, active_k,
                                    x + (size_t)(t + 0U) * x_stride + col_base,
                                    x + (size_t)(t + 1U) * x_stride + col_base,
                                    x + (size_t)(t + 2U) * x_stride + col_base,
                                    x + (size_t)(t + 3U) * x_stride + col_base,
                                    y + (size_t)(t + 0U) * y_stride + row_base,
                                    y + (size_t)(t + 1U) * y_stride + row_base,
                                    y + (size_t)(t + 2U) * y_stride + row_base,
                                    y + (size_t)(t + 3U) * y_stride + row_base);
                }
                for (; t < rows; ++t) {
                    const float *xt = x + (size_t)t * x_stride + col_base;
                    float *yt = y + (size_t)t * y_stride + row_base;
                    for (uint32_t r = 0U; r < n_rows; ++r) {
                        const float *wr = w_tile[r];
                        __m256 a0 = _mm256_setzero_ps();
                        for (uint32_t c = 0U; c < vec_k; c += 8U) {
                            a0 = _mm256_fmadd_ps(_mm256_load_ps(wr + c), _mm256_loadu_ps(xt + c), a0);
                        }
                        float s0 = yt[r] + hsum256_ps(a0);
                        for (uint32_t c = vec_k; c < active_k; ++c) {
                            s0 += wr[c] * xt[c];
                        }
                        yt[r] = s0;
                    }
                }
            }

            vtq_trellis_apply_epilogue(y, y_stride, rows, row_base, n_rows, dr_band, bias);
        }
        global_bg += nbg;
    }
}
