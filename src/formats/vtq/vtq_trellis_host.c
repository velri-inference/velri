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
