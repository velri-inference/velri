#ifndef VELRI_FORMATS_VTQ_TRELLIS_CONSTANTS_H
#define VELRI_FORMATS_VTQ_TRELLIS_CONSTANTS_H

/*
 * Single source of truth for `.vtq` Trellis 16x256 codec constants and POD byte offsets.
 * Included by both host C (`vtq_internal.h`, verified via `static_assert`) and
 * SPIR-V GLSL (`kernels/vtq_trellis.comp`).
 */

#define VTQ_TRELLIS_SUPER_ROWS_VAL        16U
#define VTQ_TRELLIS_TILE_COLS_VAL         256U
#define VTQ_TRELLIS_CODEC_STRIDE_VAL      640U
#define VTQ_TRELLIS_PREFILL_BM_VAL        128U
#define VTQ_TRELLIS_PREFILL_BN_VAL        128U
#define VTQ_MOE_PREFILL_BM_VAL            32U
#define VTQ_MOE_PREFILL_BN_VAL            64U

#define VTQ_TRELLIS_FRAC_PLAIN_VAL        0U
#define VTQ_TRELLIS_FRAC_GOSSET84_VAL     1U
#define VTQ_TRELLIS_FRAC_D4_VAL           2U
#define VTQ_TRELLIS_FRAC_D4_EQ_VAL        3U

#define VTQ_TRELLIS_U_LSB_ONLY_VAL        0U
#define VTQ_TRELLIS_U_EO1_VAL             1U
#define VTQ_TRELLIS_U_EO_U2_VAL           2U
#define VTQ_TRELLIS_U_EO_U2_EO_VAL        3U
#define VTQ_TRELLIS_U_EO_U4_VAL           4U
#define VTQ_TRELLIS_U_GENERAL_EO_LSB_VAL  5U

#define VTQ_TRELLIS_CB_S8_32_VAL          0U
#define VTQ_TRELLIS_CB_U8_VAL             1U
#define VTQ_TRELLIS_CB_AT2_16_16_VAL      2U
#define VTQ_TRELLIS_CB_AT2Z_32_32_VAL     3U

#define VTQ_TRELLIS_CODEC_OFF_K_BITS      0U
#define VTQ_TRELLIS_CODEC_OFF_FRAC_KIND   1U
#define VTQ_TRELLIS_CODEC_OFF_NL          2U
#define VTQ_TRELLIS_CODEC_OFF_H_BITS      3U
#define VTQ_TRELLIS_CODEC_OFF_CB_KIND     4U
#define VTQ_TRELLIS_CODEC_OFF_U_LAYOUT    5U
#define VTQ_TRELLIS_CODEC_OFF_ST_BYTES    6U
#define VTQ_TRELLIS_CODEC_OFF_HDR_OFFSET  8U
#define VTQ_TRELLIS_CODEC_OFF_QMAX        10U
#define VTQ_TRELLIS_CODEC_OFF_TAB_UNIT    12U
#define VTQ_TRELLIS_CODEC_OFF_USB_UNIT    20U
#define VTQ_TRELLIS_CODEC_OFF_GAIN_U8     24U
#define VTQ_TRELLIS_CODEC_OFF_GAIN_F32    32U
#define VTQ_TRELLIS_CODEC_OFF_HW_TA       64U
#define VTQ_TRELLIS_CODEC_OFF_HW_TB       96U
#define VTQ_TRELLIS_CODEC_OFF_SIGNED_LUT  128U

/* Packed Routed MoE (`vtq.moe_trellis_16x256`) POD metadata layout constants. */
#define VTQ_MOE_META_MAGIC_VAL            0x31454F4DU /* "MOE1" */
#define VTQ_MOE_META_HDR_BYTES_VAL        64U
#define VTQ_MOE_EXPERT_DESC_BYTES_VAL     32U
#define VTQ_MOE_MAX_SMEM_K_VAL            4096U
#define VTQ_MOE_MAX_CPU_K_VAL             8192U

#define VTQ_MOE_HDR_OFF_MAGIC             0U
#define VTQ_MOE_HDR_OFF_NUM_EXPERTS       4U
#define VTQ_MOE_HDR_OFF_PADDED_M          8U
#define VTQ_MOE_HDR_OFF_PADDED_K          12U
#define VTQ_MOE_HDR_OFF_TOTAL_SLICES      16U
#define VTQ_MOE_HDR_OFF_SLICE_COLS        20U
#define VTQ_MOE_HDR_OFF_ROT_KIND          24U
#define VTQ_MOE_HDR_OFF_ROT_BLOCK_SIZE    28U
#define VTQ_MOE_HDR_OFF_FLAGS             32U
#define VTQ_MOE_HDR_OFF_DESCS_OFF         36U
#define VTQ_MOE_HDR_OFF_SLICES_OFF        40U
#define VTQ_MOE_HDR_OFF_D_ROW_OFF         44U
#define VTQ_MOE_HDR_OFF_SUH_OFF           48U
#define VTQ_MOE_HDR_OFF_TOTAL_META_BYTES  52U
#define VTQ_MOE_HDR_OFF_TOTAL_DATA_BYTES  56U

#define VTQ_MOE_DESC_OFF_DATA_BYTE_OFF    0U
#define VTQ_MOE_DESC_OFF_DATA_BYTES       8U
#define VTQ_MOE_DESC_OFF_SLICE_OFF        12U
#define VTQ_MOE_DESC_OFF_NUM_SLICES       16U
#define VTQ_MOE_DESC_OFF_D_ROW_OFF        20U
#define VTQ_MOE_DESC_OFF_SUH_OFF          24U

#define VTQ_MOE_FLAG_D_ROW_F16            1U
#define VTQ_MOE_FLAG_HAS_SUH              2U
#define VTQ_MOE_FLAG_SUH_F16              4U
#define VTQ_MOE_FLAG_REDUCE_SUM           8U
#define VTQ_MOE_FLAG_X_IS_3D              16U
#define VTQ_MOE_FLAG_HAS_WEIGHTS          32U
#define VTQ_MOE_FLAG_ROT_OUT_F16          64U
#define VTQ_MOE_FLAG_PART_F16             128U

#endif /* VELRI_FORMATS_VTQ_TRELLIS_CONSTANTS_H */
