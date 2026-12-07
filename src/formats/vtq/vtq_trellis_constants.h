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

#define VTQ_TRELLIS_CODEC_OFF_K_BITS      0U
#define VTQ_TRELLIS_CODEC_OFF_FRAC_KIND   1U
#define VTQ_TRELLIS_CODEC_OFF_NL          2U
#define VTQ_TRELLIS_CODEC_OFF_H_BITS      3U
#define VTQ_TRELLIS_CODEC_OFF_U_LAYOUT    5U
#define VTQ_TRELLIS_CODEC_OFF_ST_BYTES    6U
#define VTQ_TRELLIS_CODEC_OFF_HDR_OFFSET  8U
#define VTQ_TRELLIS_CODEC_OFF_TAB_UNIT    12U
#define VTQ_TRELLIS_CODEC_OFF_USB_UNIT    20U
#define VTQ_TRELLIS_CODEC_OFF_GAIN_U8     24U
#define VTQ_TRELLIS_CODEC_OFF_GAIN_F32    32U
#define VTQ_TRELLIS_CODEC_OFF_HW_TA       64U
#define VTQ_TRELLIS_CODEC_OFF_HW_TB       96U
#define VTQ_TRELLIS_CODEC_OFF_SIGNED_LUT  128U

#endif /* VELRI_FORMATS_VTQ_TRELLIS_CONSTANTS_H */
