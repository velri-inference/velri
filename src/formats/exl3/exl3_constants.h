#ifndef VELRI_FORMATS_EXL3_CONSTANTS_H
#define VELRI_FORMATS_EXL3_CONSTANTS_H

/*
 * Shared C23 + GLSL 460 constants for the EXL3 trellis quantization format.
 * Compatible with upstream ExLlamaV3 (`mul1`, `mcg`, `3inst`, K in 1..8 + 1.5/2.5/3.5).
 */

#define EXL3_CB_3INST 0
#define EXL3_CB_MCG   1
#define EXL3_CB_MUL1  2

#define EXL3_3INST_A  89226354u
#define EXL3_3INST_B  64248484u
#define EXL3_MCG_MULT 0xCBAC1FEDu
#define EXL3_MUL1_MULT 0x83DCD12Du

#define EXL3_LOP3_MASK 0x8fff8fffu
#define EXL3_LOP3_XOR  0x3b603b60u

/* Exact dyadic FP32 values of upstream ExLlamaV3 FP16 constants:
 *   k_inv  = fp16(0x1eee) = 1774 / 262144 = 0.00676727294921875
 *   k_bias = fp16(0xc931) = -1329 / 128   = -10.3828125
 *   ubias  = 1024 * k_inv + k_bias        = -3.453125 */
#define EXL3_MUL1_K_INV_F32  0.00676727294921875f
#define EXL3_MUL1_K_BIAS_F32 -10.3828125f
#define EXL3_MUL1_UBIAS_F32  -3.453125f
#define EXL3_MUL1_FP16_ACC   0x6400u

#define EXL3_HAD128_SCALE_F32 0.08838834764831843f /* 1 / sqrt(128) */

#define EXL3_TILE_DIM 16u
#define EXL3_HAD_DIM  128u

/* Packed flags in custom op params / SPIR-V push constants */
#define EXL3_FLAG_HAS_BIAS    (1u << 0)
#define EXL3_FLAG_REDUCE_SUM  (1u << 3)
#define EXL3_FLAG_X_IS_3D     (1u << 4)
#define EXL3_FLAG_HAS_WEIGHTS (1u << 5)
#define EXL3_FLAG_FUSED_GU    (1u << 6) /* MoE: 2E stacked slabs (gate, up), out_dim = 2 * slab */
#define EXL3_FLAG_PART_F16    (1u << 7) /* MoE prefill reduce_sum: F16 partials (2x less VRAM) */
#define EXL3_FLAG_PACKED_TR      (1u << 8)  /* MoE prefill: sorted_pairs packs (t << 16) | r */
#define EXL3_FLAG_UNALIGNED_X    (1u << 9)  /* x_addr % 16 != 0 or x stride % 4 != 0 */
#define EXL3_FLAG_UNALIGNED_Y    (1u << 10) /* y_addr % 16 != 0 or y stride % 4 != 0 */
#define EXL3_FLAG_UNALIGNED_BIAS (1u << 11) /* bias_addr % 16 != 0 */
#define EXL3_FLAG_ACT_SILU_GATED (1u << 13) /* Fused silu(gate) * up (`exl3.gated_linear` epilogue / `exl3.moe_linear` input) */
#define EXL3_FLAG_ACT_GELU_GATED (1u << 14) /* Fused gelu_tanh(gate) * up (`exl3.gated_linear` epilogue / `exl3.moe_linear` input) */

#define EXL3_FLAG_ACT_GATED_MASK (EXL3_FLAG_ACT_SILU_GATED | EXL3_FLAG_ACT_GELU_GATED)

#endif /* VELRI_FORMATS_EXL3_CONSTANTS_H */
