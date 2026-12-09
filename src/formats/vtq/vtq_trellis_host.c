#include "formats/vtq/vtq_internal.h"

#if __has_include(<velri_lib/backend_cpu_ext.h>)
#include <velri_lib/backend_cpu_ext.h>
#define VELRI_VTQ_HAS_HOST_ISA_HDR 1
#else
#define VELRI_VTQ_HAS_HOST_ISA_HDR 0
#endif

#include <stdatomic.h>
#include <string.h>

/*
 * Host `.vtq` Trellis GF(2)-Linear Galois-1024 LUT Initializer & Multi-ISA Dispatcher.
 *
 * Dispatches `vtq_trellis_linear_host` across the single-source C23 kernel variants
 * compiled in `vtq_trellis_cpu.c` (`avx512` / `avx2` / `base`).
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
        for (uint32_t nib = 0U; nib < 16U; ++nib) {
            for (uint32_t q = 0U; q < 4U; ++q) {
                uint8_t bit = (uint8_t)((nib >> q) & 1U);
                g_vtq_luts.d4_eq_lut[nib][q * 4U + 0U] = bit;
                g_vtq_luts.d4_eq_lut[nib][q * 4U + 1U] = bit;
                g_vtq_luts.d4_eq_lut[nib][q * 4U + 2U] = bit;
                g_vtq_luts.d4_eq_lut[nib][q * 4U + 3U] = bit;
                for (uint32_t pos = 0U; pos < 4U; ++pos) {
                    g_vtq_luts.d4_pos_lut[pos][nib][q * 4U + pos] = bit;
                }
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

void vtq_trellis_linear_host(const float *x, uint32_t x_stride, uint32_t x_cols,
                             const uint8_t *w_data, const float *bias, const void *d_row,
                             bool d_row_f16, const int32_t *slices, uint32_t num_slices,
                             uint32_t slice_cols, const vtq_trellis_codec_entry *codecs, float *y,
                             uint32_t y_stride, uint32_t rows, uint32_t orig_m, uint32_t padded_k,
                             uint32_t bg_start, uint32_t bg_end, uint32_t host_isa_mask) {
#if defined(VELRI_VTQ_X86_VARIANTS) && VELRI_VTQ_X86_VARIANTS && VELRI_VTQ_HAS_HOST_ISA_HDR
    if ((host_isa_mask & VELRI_EXT_HOST_ISA_AVX512) != 0U) {
        vtq_trellis_linear_avx512(x, x_stride, x_cols, w_data, bias, d_row, d_row_f16, slices,
                                  num_slices, slice_cols, codecs, y, y_stride, rows, orig_m,
                                  padded_k, bg_start, bg_end);
        return;
    }
    if ((host_isa_mask & VELRI_EXT_HOST_ISA_AVX2) != 0U) {
        vtq_trellis_linear_avx2(x, x_stride, x_cols, w_data, bias, d_row, d_row_f16, slices,
                                num_slices, slice_cols, codecs, y, y_stride, rows, orig_m, padded_k,
                                bg_start, bg_end);
        return;
    }
#else
    (void)host_isa_mask;
#endif
    vtq_trellis_linear_base(x, x_stride, x_cols, w_data, bias, d_row, d_row_f16, slices, num_slices,
                            slice_cols, codecs, y, y_stride, rows, orig_m, padded_k, bg_start,
                            bg_end);
}

static inline float vtq_load_suh_elem(const void *suh, bool suh_f16, uint32_t idx) {
    if (suh_f16) {
        uint16_t bits = 0U;
        memcpy(&bits, (const uint8_t *)suh + (size_t)idx * 2U, sizeof(bits));
        return velri_f16_to_f32(bits);
    }
    return ((const float *)suh)[idx];
}

static void vtq_fwht_strided_inplace_f32(float *buf, uint32_t n_pow2, uint32_t stride) {
    for (uint32_t h = 1U; h < n_pow2; h <<= 1U) {
        uint32_t step = h << 1U;
        for (uint32_t p = 0U; p < n_pow2; p += step) {
            for (uint32_t i = 0U; i < h; ++i) {
                float *a = buf + (size_t)(p + i) * (size_t)stride;
                float *b = buf + (size_t)(p + i + h) * (size_t)stride;
                for (uint32_t m = 0U; m < stride; ++m) {
                    float u = a[m];
                    float v = b[m];
                    a[m] = u + v;
                    b[m] = u - v;
                }
            }
        }
    }
    const float inv_sqrt = 1.0f / sqrtf((float)n_pow2);
    const size_t total = (size_t)n_pow2 * (size_t)stride;
    for (size_t i = 0U; i < total; ++i) {
        buf[i] *= inv_sqrt;
    }
}

void vtq_trellis_apply_rot_f32(const float *x, uint32_t x_cols, const void *suh, bool suh_f16,
                               vtq_rot_kind rot_kind, uint32_t rot_block_size, uint32_t padded_k,
                               bool inverse, float *out) {
    if (!x || !out || padded_k == 0U) {
        return;
    }
    const uint32_t copy_cols = (x_cols < padded_k) ? x_cols : padded_k;
    if (!inverse) {
        if (suh) {
            for (uint32_t j = 0U; j < copy_cols; ++j) {
                out[j] = x[j] * vtq_load_suh_elem(suh, suh_f16, j);
            }
        } else if (out != x) {
            memcpy(out, x, (size_t)copy_cols * sizeof(float));
        }
        if (copy_cols < padded_k) {
            memset(out + copy_cols, 0, (size_t)(padded_k - copy_cols) * sizeof(float));
        }
    } else {
        if (out != x) {
            memcpy(out, x, (size_t)copy_cols * sizeof(float));
        }
        if (copy_cols < padded_k) {
            memset(out + copy_cols, 0, (size_t)(padded_k - copy_cols) * sizeof(float));
        }
    }

    if (rot_kind == VTQ_ROT_BLOCK_FWHT) {
        if (rot_block_size > 1U) {
            for (uint32_t c0 = 0U; c0 < padded_k; c0 += rot_block_size) {
                vtq_fwht_strided_inplace_f32(out + c0, rot_block_size, 1U);
            }
        }
    } else if (rot_kind == VTQ_ROT_INNER_DCT) {
        const uint32_t p2 = padded_k & (~padded_k + 1U);
        const uint32_t q = (p2 > 0U) ? (padded_k / p2) : 0U;
        if (q > 1U && q <= 512U) {
            const double pi_over_2q = 3.14159265358979323846 / (2.0 * (double)q);
            const double c0 = sqrt(1.0 / (double)q);
            const double c1 = sqrt(2.0 / (double)q);
            const uint32_t period = 4U * q;
            float dct_tmp[512];
            for (uint32_t p = 0U; p < p2; ++p) {
                float *seg = out + (size_t)p * (size_t)q;
                if (!inverse) {
                    for (uint32_t m = 0U; m < q; ++m) {
                        const double sc = (m == 0U) ? c0 : c1;
                        float acc = 0.0f;
                        for (uint32_t n = 0U; n < q; ++n) {
                            uint32_t num = (m * (2U * n + 1U)) % period;
                            float w = (float)(sc * cos(pi_over_2q * (double)num));
                            acc += w * seg[n];
                        }
                        dct_tmp[m] = acc;
                    }
                } else {
                    for (uint32_t n = 0U; n < q; ++n) {
                        float acc = (float)c0 * seg[0];
                        for (uint32_t m = 1U; m < q; ++m) {
                            uint32_t num = (m * (2U * n + 1U)) % period;
                            float w = (float)(c1 * cos(pi_over_2q * (double)num));
                            acc += w * seg[m];
                        }
                        dct_tmp[n] = acc;
                    }
                }
                memcpy(seg, dct_tmp, (size_t)q * sizeof(float));
            }
        }
        if (p2 > 1U) {
            vtq_fwht_strided_inplace_f32(out, p2, q);
        }
    }

    if (inverse && suh) {
        for (uint32_t j = 0U; j < padded_k; ++j) {
            out[j] *= vtq_load_suh_elem(suh, suh_f16, j);
        }
    }
}

void vtq_trellis_moe_host(const float *x, uint32_t x_t_stride, uint32_t x_r_stride, bool x_is_3d,
                          uint32_t x_cols, const int32_t *topk_ids, uint32_t idx_stride,
                          const float *topk_weights, uint32_t wt_stride,
                          const uint8_t *packed_data, const uint8_t *packed_meta,
                          const vtq_trellis_codec_entry *codecs, float *y, uint32_t y_t_stride,
                          uint32_t y_r_stride, uint32_t active_t, uint32_t r_count, uint32_t orig_m,
                          bool reduce_sum, size_t worker_id, size_t num_workers,
                          uint32_t host_isa_mask) {
#if defined(VELRI_VTQ_X86_VARIANTS) && VELRI_VTQ_X86_VARIANTS && VELRI_VTQ_HAS_HOST_ISA_HDR
    if ((host_isa_mask & VELRI_EXT_HOST_ISA_AVX512) != 0U) {
        vtq_trellis_moe_avx512(x, x_t_stride, x_r_stride, x_is_3d, x_cols, topk_ids, idx_stride,
                               topk_weights, wt_stride, packed_data, packed_meta, codecs, y,
                               y_t_stride, y_r_stride, active_t, r_count, orig_m, reduce_sum,
                               worker_id, num_workers);
        return;
    }
    if ((host_isa_mask & VELRI_EXT_HOST_ISA_AVX2) != 0U) {
        vtq_trellis_moe_avx2(x, x_t_stride, x_r_stride, x_is_3d, x_cols, topk_ids, idx_stride,
                             topk_weights, wt_stride, packed_data, packed_meta, codecs, y,
                             y_t_stride, y_r_stride, active_t, r_count, orig_m, reduce_sum,
                             worker_id, num_workers);
        return;
    }
#else
    (void)host_isa_mask;
#endif
    vtq_trellis_moe_base(x, x_t_stride, x_r_stride, x_is_3d, x_cols, topk_ids, idx_stride,
                         topk_weights, wt_stride, packed_data, packed_meta, codecs, y, y_t_stride,
                         y_r_stride, active_t, r_count, orig_m, reduce_sum, worker_id, num_workers);
}

void vtq_trellis_gather_host_f32(const int32_t *ids, const uint8_t *w_data, const void *d_row,
                                 bool d_row_f16, const int32_t *slices, uint32_t num_slices,
                                 uint32_t slice_cols, const vtq_trellis_codec_entry *codecs,
                                 float *y, uint32_t y_stride, uint32_t orig_m, uint32_t padded_k,
                                 uint32_t t_start, uint32_t t_end) {
    vtq_trellis_gather_base(ids, w_data, d_row, d_row_f16, slices, num_slices, slice_cols, codecs,
                            y, y_stride, orig_m, padded_k, t_start, t_end);
}

void vtq_trellis_dequant_host_f32(const uint8_t *w_data, const void *d_row, bool d_row_f16,
                                  const int32_t *slices, uint32_t num_slices, uint32_t slice_cols,
                                  const vtq_trellis_codec_entry *codecs, float *out,
                                  uint32_t orig_m, uint32_t padded_k) {
    vtq_trellis_dequant_base(w_data, d_row, d_row_f16, slices, num_slices, slice_cols, codecs, out,
                             orig_m, padded_k);
}
