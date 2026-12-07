#include "formats/vtq/vtq_internal.h"

#include <stdatomic.h>
#include <string.h>

/*
 * Portable C23 `.vtq` Trellis 16x256 Super-Tile Decoder & Linear GEMV/GEMM.
 *
 * Uses GF(2)-linear Galois-1024 LUTs (`lh9 ^ l0 ^ l1`) and 8-token activation batching.
 * Zero heap allocations on the hot path.
 */

static const uint8_t k_vtq_ham_cw8[16] = {
    0x00U, 0xFFU, 0xF0U, 0x0FU, 0xCCU, 0x33U, 0x3CU, 0xC3U,
    0xAAU, 0x55U, 0x5AU, 0xA5U, 0x66U, 0x99U, 0x96U, 0x69U,
};

static inline uint32_t vtq_parity10(uint32_t x) {
    x ^= x >> 8U;
    x ^= x >> 4U;
    x ^= x >> 2U;
    x ^= x >> 1U;
    return x & 1U;
}

static inline uint32_t vtq_galois_label(uint32_t st, uint32_t nl) {
    uint32_t lb = (st & 1U) | (vtq_parity10(st & 0x2CEU) << 1U);
    if (nl == 16U) {
        lb |= (vtq_parity10(st & 0x050U) << 2U) | (vtq_parity10(st & 0x3B6U) << 3U);
    } else if (nl == 8U) {
        lb |= (vtq_parity10(st & 0x39CU) << 2U);
    }
    return lb;
}

static vtq_trellis_luts g_vtq_luts;
static _Atomic uint32_t g_vtq_luts_state = 0U;

const vtq_trellis_luts *vtq_trellis_get_luts(void) {
    if (atomic_load_explicit(&g_vtq_luts_state, memory_order_acquire) == 2U) {
        return &g_vtq_luts;
    }
    uint32_t expected = 0U;
    if (atomic_compare_exchange_strong_explicit(&g_vtq_luts_state, &expected, 1U,
                                                memory_order_acq_rel, memory_order_acquire)) {
        static const uint32_t k_nls[3] = {4U, 8U, 16U};
        memset(&g_vtq_luts, 0, sizeof(g_vtq_luts));
        for (uint32_t ni = 0U; ni < 3U; ++ni) {
            uint32_t nl = k_nls[ni];
            for (uint32_t h9 = 0U; h9 < 512U; ++h9) {
                uint32_t w_h = h9 << 16U;
                for (uint32_t j = 0U; j < 9U; ++j) {
                    uint32_t st_h = (w_h >> (15U - j)) & 0x3FFU;
                    g_vtq_luts.lh9[ni][h9][j] = (uint8_t)vtq_galois_label(st_h, nl);
                }
            }
            for (uint32_t byte = 0U; byte < 256U; ++byte) {
                uint32_t w0 = byte << 8U;
                uint32_t w1 = byte;
                for (uint32_t j = 0U; j < 16U; ++j) {
                    uint32_t sh = 15U - j;
                    g_vtq_luts.l0[ni][byte][j] = (uint8_t)vtq_galois_label((w0 >> sh) & 0x3FFU, nl);
                    g_vtq_luts.l1[ni][byte][j] = (uint8_t)vtq_galois_label((w1 >> sh) & 0x3FFU, nl);
                }
            }
        }
        for (uint32_t hb = 0U; hb < 256U; ++hb) {
            uint8_t cw0 = k_vtq_ham_cw8[hb & 0x0FU];
            uint8_t cw1 = k_vtq_ham_cw8[hb >> 4U];
            for (uint32_t j = 0U; j < 8U; ++j) {
                g_vtq_luts.ham_lut[hb][j] = (uint8_t)((cw0 >> (7U - j)) & 1U);
                g_vtq_luts.ham_lut[hb][8U + j] = (uint8_t)((cw1 >> (7U - j)) & 1U);
            }
        }
        atomic_store_explicit(&g_vtq_luts_state, 2U, memory_order_release);
    } else {
        while (atomic_load_explicit(&g_vtq_luts_state, memory_order_acquire) != 2U) {
            velri_os_cpu_relax();
        }
    }
    return &g_vtq_luts;
}

static inline uint32_t unpack_eo(const uint8_t *plane, uint32_t g, uint32_t r, uint32_t j) {
    uint32_t odd = r & 1U;
    uint32_t p = r >> 1U;
    return ((uint32_t)plane[(g << 5U) + (odd << 4U) + j] >> p) & 1U;
}

static inline uint32_t unpack_u2(const uint8_t *plane, uint32_t g, uint32_t r, uint32_t j) {
    uint32_t hp = r >> 3U;
    uint32_t odd = r & 1U;
    uint32_t k2 = (r >> 1U) & 3U;
    return ((uint32_t)plane[(g << 6U) + (hp << 5U) + (odd << 4U) + j] >> (k2 << 1U)) & 3U;
}

static inline uint32_t unpack_u4(const uint8_t *plane, uint32_t g, uint32_t r, uint32_t j) {
    uint32_t qp = r >> 2U;
    uint32_t odd = r & 1U;
    uint32_t k4 = (r >> 1U) & 1U;
    return ((uint32_t)plane[(g << 7U) + (qp << 5U) + (odd << 4U) + j] >> (k4 << 2U)) & 15U;
}

static inline uint32_t unpack_lsb(const uint8_t *plane, uint8_t frac_kind,
                                  const vtq_trellis_luts *luts, uint32_t g, uint32_t r,
                                  uint32_t j) {
    if (frac_kind == VTQ_TRELLIS_FRAC_PLAIN) {
        return unpack_eo(plane, g, r, j);
    }
    if (frac_kind == VTQ_TRELLIS_FRAC_GOSSET84) {
        return luts->ham_lut[plane[(g << 4U) + r]][j];
    }
    uint32_t byte_idx = (g << 3U) + (r >> 1U);
    uint32_t bit_idx = ((r & 1U) << 2U) | (j >> 2U);
    if (frac_kind == VTQ_TRELLIS_FRAC_D4) {
        uint32_t t = j & 3U;
        if (t < 3U) {
            return ((uint32_t)plane[128U * t + byte_idx] >> bit_idx) & 1U;
        }
        uint8_t xored = (uint8_t)(plane[byte_idx] ^ plane[128U + byte_idx] ^ plane[256U + byte_idx]);
        return ((uint32_t)xored >> bit_idx) & 1U;
    }
    return ((uint32_t)plane[byte_idx] >> bit_idx) & 1U;
}

static inline uint32_t unpack_u_val(const uint8_t *st, const vtq_trellis_codec_entry *codec,
                                    const vtq_trellis_luts *luts, uint32_t g, uint32_t r,
                                    uint32_t j) {
    switch (codec->u_layout) {
    case VTQ_TRELLIS_U_LSB_ONLY:
        return unpack_lsb(st + 512U, codec->frac_kind, luts, g, r, j);
    case VTQ_TRELLIS_U_EO1:
        return unpack_eo(st + 512U, g, r, j);
    case VTQ_TRELLIS_U_EO_U2:
        return (unpack_eo(st + 512U, g, r, j) << 2U) | unpack_u2(st + 1024U, g, r, j);
    case VTQ_TRELLIS_U_EO_U2_EO:
        return (unpack_eo(st + 512U, g, r, j) << 3U) |
               (unpack_eo(st + 2048U, g, r, j) << 2U) | unpack_u2(st + 1024U, g, r, j);
    case VTQ_TRELLIS_U_EO_U4:
        return (unpack_eo(st + 512U, g, r, j) << 4U) | unpack_u4(st + 1024U, g, r, j);
    case VTQ_TRELLIS_U_GENERAL_EO_LSB: {
        uint32_t k_bits = codec->k_bits;
        uint32_t u = unpack_eo(st + 512U, g, r, j) << (k_bits - 2U);
        uint32_t off = 1024U;
        for (int bit = (int)k_bits - 3; bit >= 1; --bit) {
            u |= unpack_eo(st + off, g, r, j) << (uint32_t)bit;
            off += 512U;
        }
        u |= unpack_lsb(st + off, codec->frac_kind, luts, g, r, j);
        return u;
    }
    default:
        return 0U;
    }
}

static inline void decode_group16_row(const uint8_t *st, const vtq_trellis_codec_entry *codec,
                                      const vtq_trellis_luts *luts, uint32_t nl_idx,
                                      uint32_t u_cnt, uint32_t g, uint32_t r, float scale,
                                      float *dst) {
    const uint8_t *cg = st + (g << 5U);
    uint32_t prev_r = (r + 15U) & 15U;
    uint32_t w_prev = (uint32_t)cg[prev_r * 2U] | ((uint32_t)cg[prev_r * 2U + 1U] << 8U);
    const uint8_t *lh = luts->lh9[nl_idx][w_prev & 0x1FFU];
    const uint8_t *l0 = luts->l0[nl_idx][cg[r * 2U + 1U]];
    const uint8_t *l1 = luts->l1[nl_idx][cg[r * 2U + 0U]];
    for (uint32_t j = 0U; j < 16U; ++j) {
        uint32_t lb = (uint32_t)(lh[j] ^ l0[j] ^ l1[j]);
        uint32_t u = unpack_u_val(st, codec, luts, g, r, j);
        dst[j] = (float)codec->signed_lut[lb * u_cnt + u] * scale;
    }
}

static void decode_supertile_rows(const uint8_t *st, const vtq_trellis_codec_entry *codec,
                                  const vtq_trellis_luts *luts, uint32_t n_rows,
                                  float w_tile[VTQ_TRELLIS_SUPER_ROWS][VTQ_TRELLIS_TILE_COLS]) {
    const uint32_t nl = codec->nl;
    const uint32_t nl_idx = (nl == 4U) ? 0U : ((nl == 8U) ? 1U : 2U);
    const uint32_t u_cnt = 1U << (codec->k_bits - 1U);
    const uint32_t h_bits = codec->h_bits;
    const uint32_t hdr_off = codec->hdr_offset;
    const uint8_t *usb = st + (uint32_t)codec->st_bytes - 16U;
    const float unit_mul = codec->tab_unit * codec->usb_unit;

    for (uint32_t g = 0U; g < 16U; ++g) {
        uint16_t hdr_g[3];
        vtq_trellis_read_hdr_g(st, hdr_off, h_bits, g, hdr_g);
        for (uint32_t r = 0U; r < n_rows; ++r) {
            uint32_t g_idx = vtq_trellis_gain_idx(hdr_g, h_bits, r);
            float scale = codec->gain_f32[g_idx] * ((float)usb[r] * unit_mul);
            decode_group16_row(st, codec, luts, nl_idx, u_cnt, g, r, scale, w_tile[r] + (g << 4U));
        }
    }
}

void vtq_trellis_linear_portable_f32(const float *x, uint32_t x_stride, uint32_t x_cols,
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

            for (uint32_t t = 0U; t < rows; ++t) {
                float *yt = y + (size_t)t * y_stride + row_base;
                for (uint32_t r = 0U; r < n_rows; ++r) {
                    yt[r] = 0.0f;
                }
            }

            const uint8_t *bg_base =
                w_data + (size_t)slice_off + (size_t)bg * (size_t)nsb * (size_t)codec->st_bytes;
            for (uint32_t sb = 0U; sb < nsb; ++sb) {
                uint32_t col_base = sb * VTQ_TRELLIS_TILE_COLS;
                if (col_base >= x_cols) {
                    break;
                }
                uint32_t active_k = x_cols - col_base;
                if (active_k > VTQ_TRELLIS_TILE_COLS) {
                    active_k = VTQ_TRELLIS_TILE_COLS;
                }

                decode_supertile_rows(bg_base + (size_t)sb * (size_t)codec->st_bytes, codec, luts,
                                      n_rows, w_tile);

                uint32_t t = 0U;
                for (; t + 7U < rows; t += 8U) {
                    const float *x0 = x + (size_t)(t + 0U) * x_stride + col_base;
                    const float *x1 = x + (size_t)(t + 1U) * x_stride + col_base;
                    const float *x2 = x + (size_t)(t + 2U) * x_stride + col_base;
                    const float *x3 = x + (size_t)(t + 3U) * x_stride + col_base;
                    const float *x4 = x + (size_t)(t + 4U) * x_stride + col_base;
                    const float *x5 = x + (size_t)(t + 5U) * x_stride + col_base;
                    const float *x6 = x + (size_t)(t + 6U) * x_stride + col_base;
                    const float *x7 = x + (size_t)(t + 7U) * x_stride + col_base;
                    float *y0 = y + (size_t)(t + 0U) * y_stride + row_base;
                    float *y1 = y + (size_t)(t + 1U) * y_stride + row_base;
                    float *y2 = y + (size_t)(t + 2U) * y_stride + row_base;
                    float *y3 = y + (size_t)(t + 3U) * y_stride + row_base;
                    float *y4 = y + (size_t)(t + 4U) * y_stride + row_base;
                    float *y5 = y + (size_t)(t + 5U) * y_stride + row_base;
                    float *y6 = y + (size_t)(t + 6U) * y_stride + row_base;
                    float *y7 = y + (size_t)(t + 7U) * y_stride + row_base;
                    for (uint32_t r = 0U; r < n_rows; ++r) {
                        const float *wr = w_tile[r];
                        float a0 = y0[r], a1 = y1[r], a2 = y2[r], a3 = y3[r];
                        float a4 = y4[r], a5 = y5[r], a6 = y6[r], a7 = y7[r];
                        for (uint32_t c = 0U; c < active_k; ++c) {
                            float wv = wr[c];
                            a0 += wv * x0[c];
                            a1 += wv * x1[c];
                            a2 += wv * x2[c];
                            a3 += wv * x3[c];
                            a4 += wv * x4[c];
                            a5 += wv * x5[c];
                            a6 += wv * x6[c];
                            a7 += wv * x7[c];
                        }
                        y0[r] = a0;
                        y1[r] = a1;
                        y2[r] = a2;
                        y3[r] = a3;
                        y4[r] = a4;
                        y5[r] = a5;
                        y6[r] = a6;
                        y7[r] = a7;
                    }
                }
                for (; t + 3U < rows; t += 4U) {
                    const float *x0 = x + (size_t)(t + 0U) * x_stride + col_base;
                    const float *x1 = x + (size_t)(t + 1U) * x_stride + col_base;
                    const float *x2 = x + (size_t)(t + 2U) * x_stride + col_base;
                    const float *x3 = x + (size_t)(t + 3U) * x_stride + col_base;
                    float *y0 = y + (size_t)(t + 0U) * y_stride + row_base;
                    float *y1 = y + (size_t)(t + 1U) * y_stride + row_base;
                    float *y2 = y + (size_t)(t + 2U) * y_stride + row_base;
                    float *y3 = y + (size_t)(t + 3U) * y_stride + row_base;
                    for (uint32_t r = 0U; r < n_rows; ++r) {
                        const float *wr = w_tile[r];
                        float a0 = y0[r], a1 = y1[r], a2 = y2[r], a3 = y3[r];
                        for (uint32_t c = 0U; c < active_k; ++c) {
                            float wv = wr[c];
                            a0 += wv * x0[c];
                            a1 += wv * x1[c];
                            a2 += wv * x2[c];
                            a3 += wv * x3[c];
                        }
                        y0[r] = a0;
                        y1[r] = a1;
                        y2[r] = a2;
                        y3[r] = a3;
                    }
                }
                for (; t < rows; ++t) {
                    const float *xt = x + (size_t)t * x_stride + col_base;
                    float *yt = y + (size_t)t * y_stride + row_base;
                    for (uint32_t r = 0U; r < n_rows; ++r) {
                        const float *wr = w_tile[r];
                        float acc = yt[r];
                        for (uint32_t c = 0U; c < active_k; ++c) {
                            acc += wr[c] * xt[c];
                        }
                        yt[r] = acc;
                    }
                }
            }

            float dr_band[VTQ_TRELLIS_SUPER_ROWS];
            vtq_trellis_load_drow_band(d_row, d_row_f16, row_base, n_rows, dr_band);
            vtq_trellis_apply_epilogue(y, y_stride, rows, row_base, n_rows, dr_band, bias);
        }
        global_bg += nbg;
    }
}

void vtq_trellis_gather_host_f32(const int32_t *ids, const uint8_t *w_data, const void *d_row,
                                 bool d_row_f16, const int32_t *slices, uint32_t num_slices,
                                 uint32_t slice_cols, const vtq_trellis_codec_entry *codecs,
                                 float *y, uint32_t y_stride, uint32_t orig_m, uint32_t padded_k,
                                 uint32_t t_start, uint32_t t_end) {
    if (t_start >= t_end || padded_k == 0U) return;
    const vtq_trellis_luts *luts = vtq_trellis_get_luts();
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
            const uint32_t nl_idx = (codec->nl == 4U) ? 0U : ((codec->nl == 8U) ? 1U : 2U);
            const uint32_t u_cnt = 1U << (codec->k_bits - 1U);
            const uint32_t h_bits = codec->h_bits;
            const uint32_t hdr_off = codec->hdr_offset;
            const float unit_mul = codec->tab_unit * codec->usb_unit;

            float dr = 0.0f;
            vtq_trellis_load_drow_band(d_row, d_row_f16, row_idx, 1U, &dr);

            uint32_t local_r = row_idx - r0;
            uint32_t bg = local_r >> 4U;
            uint32_t r = local_r & 15U;
            const uint8_t *bg_base = w_data + (size_t)(uint32_t)srow[3] +
                                     (size_t)bg * (size_t)nsb * (size_t)codec->st_bytes;

            for (uint32_t sb = 0U; sb < nsb; ++sb) {
                const uint8_t *st = bg_base + (size_t)sb * (size_t)codec->st_bytes;
                const uint8_t *usb = st + (uint32_t)codec->st_bytes - 16U;
                float sb_mul = ((float)usb[r] * unit_mul) * dr;
                float *dst_sb = yt + (size_t)sb * VTQ_TRELLIS_TILE_COLS;

                for (uint32_t g = 0U; g < 16U; ++g) {
                    uint16_t hdr_g[3];
                    vtq_trellis_read_hdr_g(st, hdr_off, h_bits, g, hdr_g);
                    float scale = codec->gain_f32[vtq_trellis_gain_idx(hdr_g, h_bits, r)] * sb_mul;
                    decode_group16_row(st, codec, luts, nl_idx, u_cnt, g, r, scale,
                                       dst_sb + (g << 4U));
                }
            }
            break;
        }
        if (!found) memset(yt, 0, (size_t)padded_k * sizeof(float));
    }
}

void vtq_trellis_dequant_host_f32(const uint8_t *w_data, const void *d_row, bool d_row_f16,
                                  const int32_t *slices, uint32_t num_slices, uint32_t slice_cols,
                                  const vtq_trellis_codec_entry *codecs, float *out,
                                  uint32_t orig_m, uint32_t padded_k) {
    if (!w_data || !d_row || !slices || !codecs || !out || orig_m == 0U || padded_k == 0U) {
        return;
    }
    const vtq_trellis_luts *luts = vtq_trellis_get_luts();
    const uint32_t nsb = padded_k / VTQ_TRELLIS_TILE_COLS;
    alignas(64) float w_tile[VTQ_TRELLIS_SUPER_ROWS][VTQ_TRELLIS_TILE_COLS];

    for (uint32_t s = 0U; s < num_slices; ++s) {
        const int32_t *srow = slices + (size_t)s * (size_t)slice_cols;
        uint32_t r0 = (uint32_t)srow[0];
        uint32_t r1 = (uint32_t)srow[1];
        if (r0 >= orig_m) {
            break;
        }
        uint32_t fi = (uint32_t)srow[2];
        uint32_t slice_off = (uint32_t)srow[3];
        const vtq_trellis_codec_entry *codec = &codecs[fi];
        uint32_t nbg = (r1 - r0 + VTQ_TRELLIS_SUPER_ROWS - 1U) / VTQ_TRELLIS_SUPER_ROWS;

        for (uint32_t bg = 0U; bg < nbg; ++bg) {
            uint32_t row_base = r0 + bg * VTQ_TRELLIS_SUPER_ROWS;
            if (row_base >= orig_m) {
                break;
            }
            uint32_t row_lim = (r1 < orig_m) ? r1 : orig_m;
            uint32_t n_rows = row_lim - row_base;
            if (n_rows > VTQ_TRELLIS_SUPER_ROWS) {
                n_rows = VTQ_TRELLIS_SUPER_ROWS;
            }

            float dr_band[VTQ_TRELLIS_SUPER_ROWS];
            vtq_trellis_load_drow_band(d_row, d_row_f16, row_base, n_rows, dr_band);

            const uint8_t *bg_base =
                w_data + (size_t)slice_off + (size_t)bg * (size_t)nsb * (size_t)codec->st_bytes;
            for (uint32_t sb = 0U; sb < nsb; ++sb) {
                decode_supertile_rows(bg_base + (size_t)sb * (size_t)codec->st_bytes, codec, luts,
                                      n_rows, w_tile);
                uint32_t col_base = sb * VTQ_TRELLIS_TILE_COLS;
                for (uint32_t r = 0U; r < n_rows; ++r) {
                    float dr = dr_band[r];
                    float *dst = out + (size_t)(row_base + r) * (size_t)padded_k + col_base;
                    for (uint32_t c = 0U; c < VTQ_TRELLIS_TILE_COLS; ++c) {
                        dst[c] = w_tile[r][c] * dr;
                    }
                }
            }
        }
    }
}
