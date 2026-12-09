#include "formats/exl3/exl3_internal.h"

#include <stdlib.h>

/*
 * Exact Bit-Accurate EXL3 Reference Decoder, Block-128 Hadamard, and Dense Fallback Materializer.
 *
 * Matches upstream ExLlamaV3 (`codebook.cuh`, `exl3_dq.cuh`, `reconstruct.cu`, `hadamard.cu`):
 *   - 16x16 tiles (`[K/16, N/16, 8*k2]` uint16 words)
 *   - Tail-biting sliding 16-bit trellis windows (integer K in 1..8 and half-integer 1.5/2.5/3.5)
 *   - Procedural codebooks: `3inst` (0), `mcg` (1), `mul1` (2)
 *   - Tensor-core lane permutation (`r = (lane%4)*2 + (j&1) + ((j&2)<<2)`, `c = (lane/4) + ((j&4)<<1)`)
 *   - Block-128 Sylvester Walsh-Hadamard transform with scale `1/sqrt(128)` on both sides
 *   - Effective dense row-major `[N, K]` matrix: `W_orig[n, k] = svh[n] * (H_128 W_trellis^T H_128)[n, k] * suh[k]`
 */

void exl3_unpack_bitfield_f16(const uint16_t *packed_bits, uint32_t count, uint16_t *out_f16) {
    static const uint16_t k_pos_one = 0x3C00U; /* +1.0 in IEEE 754 binary16 */
    static const uint16_t k_neg_one = 0xBC00U; /* -1.0 in IEEE 754 binary16 */
    for (uint32_t i = 0U; i < count; ++i) {
        uint16_t word = packed_bits[i >> 4U];
        uint32_t bit = (uint32_t)((word >> (i & 15U)) & 1U);
        out_f16[i] = bit ? k_neg_one : k_pos_one;
    }
}

void exl3_had128_inplace_f32(float *v, size_t n) {
    const float scale = EXL3_HAD128_SCALE_F32;
    for (size_t base = 0U; base + 128U <= n; base += 128U) {
        float *b = v + base;
        for (size_t step = 1U; step < 128U; step <<= 1U) {
            const size_t stride = step << 1U;
            for (size_t i = 0U; i < 128U; i += stride) {
                for (size_t j = 0U; j < step; ++j) {
                    float x0 = b[i + j];
                    float x1 = b[i + j + step];
                    b[i + j] = x0 + x1;
                    b[i + j + step] = x0 - x1;
                }
            }
        }
        for (size_t i = 0U; i < 128U; ++i) {
            b[i] *= scale;
        }
    }
}

static inline uint32_t exl3_extract_window16(const uint32_t *tile_u32, uint32_t k2,
                                             uint32_t t_idx) {
    const uint32_t words = 4U * k2;
    uint32_t b1 = 0U;
    if ((k2 & 1U) == 0U) {
        const uint32_t bits = k2 >> 1U;
        b1 = (t_idx + 257U) * bits;
    } else {
        const uint32_t ka = k2 >> 1U;
        b1 = 128U * k2 + (t_idx >> 1U) * k2 + (((t_idx & 1U) != 0U) ? k2 : ka);
    }
    const uint32_t b0 = b1 - 16U;
    const uint32_t i0 = b0 >> 5U;
    const uint32_t i1 = (b1 - 1U) >> 5U;
    const uint32_t s0 = ((i1 + 1U) << 5U) - b1;
    const uint32_t a = tile_u32[i0 % words];
    const uint32_t b = tile_u32[i1 % words];
    const uint64_t merged = ((uint64_t)a << 32U) | (uint64_t)b;
    return (uint32_t)(merged >> s0) & 0xFFFFU;
}

static inline float exl3_decode_state_f32(uint32_t state16, uint32_t cb) {
    if (cb == EXL3_CB_MUL1) {
        uint32_t p = state16 * EXL3_MUL1_MULT;
        uint32_t bsum = (p & 0xFFU) + ((p >> 8U) & 0xFFU) + ((p >> 16U) & 0xFFU) + (p >> 24U);
        return (float)bsum * EXL3_MUL1_K_INV_F32 + EXL3_MUL1_UBIAS_F32;
    }
    uint32_t p = (cb == EXL3_CB_MCG) ? (state16 * EXL3_MCG_MULT)
                                     : (state16 * EXL3_3INST_A + EXL3_3INST_B);
    p = (p & EXL3_LOP3_MASK) ^ EXL3_LOP3_XOR;
    return velri_f16_to_f32((uint16_t)(p & 0xFFFFU)) + velri_f16_to_f32((uint16_t)(p >> 16U));
}

void exl3_dequant_tile_f32(const uint32_t *tile_u32, uint32_t k2, uint32_t cb,
                           float out_16x16[256]) {
    for (uint32_t lane = 0U; lane < 32U; ++lane) {
        const uint32_t r_base = (lane & 3U) * 2U;
        const uint32_t c_base = lane >> 2U;
        for (uint32_t j = 0U; j < 8U; ++j) {
            const uint32_t t_idx = lane * 8U + j;
            const uint32_t w16 = exl3_extract_window16(tile_u32, k2, t_idx);
            const float val = exl3_decode_state_f32(w16, cb);
            const uint32_t r = r_base + (j & 1U) + ((j & 2U) << 2U);
            const uint32_t c = c_base + ((j & 4U) << 1U);
            out_16x16[r * 16U + c] = val;
        }
    }
}

void exl3_reconstruct_dense_f32(const uint16_t *trellis, const uint16_t *suh_f16,
                                const uint16_t *svh_f16, uint32_t in_dim, uint32_t out_dim,
                                uint32_t k2, uint32_t cb, float *out_nk_f32) {
    const uint32_t tiles_k = in_dim / EXL3_TILE_DIM;
    const uint32_t tiles_n = out_dim / EXL3_TILE_DIM;
    const size_t tile_u16 = (size_t)exl3_tile_u16_count(k2);
    const size_t tile_u32 = (size_t)exl3_tile_u32_count(k2);

    uint32_t aligned_words[64]; /* max tile_u32 = 4 * 16 = 64 */
    float tile_kn[256];

    /* 1. Unpack every 16x16 tile `[K/16, N/16]` into transposed row-major `[N, K]`. */
    for (uint32_t tk = 0U; tk < tiles_k; ++tk) {
        for (uint32_t tn = 0U; tn < tiles_n; ++tn) {
            const uint16_t *src = trellis + ((size_t)tk * (size_t)tiles_n + (size_t)tn) * tile_u16;
            memcpy(aligned_words, src, tile_u32 * sizeof(uint32_t));
            exl3_dequant_tile_f32(aligned_words, k2, cb, tile_kn);
            for (uint32_t c = 0U; c < 16U; ++c) {
                float *dst_row =
                    out_nk_f32 + ((size_t)tn * 16U + (size_t)c) * (size_t)in_dim + (size_t)tk * 16U;
                for (uint32_t r = 0U; r < 16U; ++r) {
                    dst_row[r] = tile_kn[r * 16U + c];
                }
            }
        }
    }

    /* 2. Apply H_128 along K (each row of `[N, K]`) and multiply by `suh[k]`. */
    for (uint32_t n = 0U; n < out_dim; ++n) {
        float *row = out_nk_f32 + (size_t)n * (size_t)in_dim;
        exl3_had128_inplace_f32(row, (size_t)in_dim);
        for (uint32_t k = 0U; k < in_dim; ++k) {
            row[k] *= velri_f16_to_f32(suh_f16[k]);
        }
    }

    /* 3. Apply H_128 along N (each column of `[N, K]`, in 128-row blocks) and multiply by `svh[n]`. */
    float col_buf[128];
    for (uint32_t n0 = 0U; n0 < out_dim; n0 += 128U) {
        float sv_block[128];
        for (uint32_t i = 0U; i < 128U; ++i) {
            sv_block[i] = velri_f16_to_f32(svh_f16[n0 + i]);
        }
        for (uint32_t k = 0U; k < in_dim; ++k) {
            for (uint32_t i = 0U; i < 128U; ++i) {
                col_buf[i] = out_nk_f32[((size_t)n0 + (size_t)i) * (size_t)in_dim + (size_t)k];
            }
            exl3_had128_inplace_f32(col_buf, 128U);
            for (uint32_t i = 0U; i < 128U; ++i) {
                out_nk_f32[((size_t)n0 + (size_t)i) * (size_t)in_dim + (size_t)k] =
                    col_buf[i] * sv_block[i];
            }
        }
    }
}
