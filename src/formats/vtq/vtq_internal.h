#ifndef VELRI_FORMATS_VTQ_INTERNAL_H
#define VELRI_FORMATS_VTQ_INTERNAL_H

#include "formats/format.h"
#include "formats/vtq/vtq_trellis_constants.h"
#include <velri/json.h>
#include "platform/os.h"
#include "util/bytes.h"
#include "util/float16.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

/*
 * Private `.vtq` v2 Container, Trellis Codec Tables, and External Kernel Plugin Definitions.
 *
 * Everything `.vtq`-specific (16x256 Galois-1024 trellis super-tiles, 22 format codes,
 * 5/7-column slices, 640-byte codec entries, multi-ISA C23 + SPIR-V BDA kernels) stays
 * strictly encapsulated inside `src/formats/vtq/`. `velri-lib` knows zero `.vtq` details.
 */

#define VELRI_VTQ_CODECS_TENSOR_NAME "__velri_quant_codecs"
#define VELRI_VTQ_TRELLIS_EXT_OP_NAME "vtq.trellis_16x256"
#define VELRI_VTQ_TRELLIS_GATHER_EXT_OP_NAME "vtq.trellis_gather_16x256"
#define VELRI_VTQ_TRELLIS_MOE_EXT_OP_NAME "vtq.moe_trellis_16x256"

typedef enum {
    VTQ_ROT_NONE = 0,
    VTQ_ROT_BLOCK_FWHT = 1,
    VTQ_ROT_INNER_DCT = 2
} vtq_rot_kind;

typedef enum {
    VTQ_TRELLIS_FRAC_PLAIN = VTQ_TRELLIS_FRAC_PLAIN_VAL,
    VTQ_TRELLIS_FRAC_GOSSET84 = VTQ_TRELLIS_FRAC_GOSSET84_VAL,
    VTQ_TRELLIS_FRAC_D4 = VTQ_TRELLIS_FRAC_D4_VAL,
    VTQ_TRELLIS_FRAC_D4_EQ = VTQ_TRELLIS_FRAC_D4_EQ_VAL
} vtq_trellis_frac_kind;

typedef enum {
    VTQ_TRELLIS_U_LSB_ONLY = VTQ_TRELLIS_U_LSB_ONLY_VAL,
    VTQ_TRELLIS_U_EO1 = VTQ_TRELLIS_U_EO1_VAL,
    VTQ_TRELLIS_U_EO_U2 = VTQ_TRELLIS_U_EO_U2_VAL,
    VTQ_TRELLIS_U_EO_U2_EO = VTQ_TRELLIS_U_EO_U2_EO_VAL,
    VTQ_TRELLIS_U_EO_U4 = VTQ_TRELLIS_U_EO_U4_VAL,
    VTQ_TRELLIS_U_GENERAL_EO_LSB = VTQ_TRELLIS_U_GENERAL_EO_LSB_VAL
} vtq_trellis_u_layout;

typedef enum {
    VTQ_TRELLIS_CB_S8_32 = VTQ_TRELLIS_CB_S8_32_VAL,
    VTQ_TRELLIS_CB_U8 = VTQ_TRELLIS_CB_U8_VAL,
    VTQ_TRELLIS_CB_AT2_16_16 = VTQ_TRELLIS_CB_AT2_16_16_VAL,
    VTQ_TRELLIS_CB_AT2Z_32_32 = VTQ_TRELLIS_CB_AT2Z_32_32_VAL
} vtq_trellis_cb_kind;

enum {
    VTQ_TRELLIS_SUPER_ROWS = VTQ_TRELLIS_SUPER_ROWS_VAL,
    VTQ_TRELLIS_TILE_COLS = VTQ_TRELLIS_TILE_COLS_VAL,
    VTQ_TRELLIS_MAX_CODECS = 64U
};

/*
 * Fixed 640-byte POD codec entry shared byte-for-byte between host C23 and SPIR-V.
 */
typedef struct {
    uint8_t k_bits;
    uint8_t frac_kind;
    uint8_t nl;
    uint8_t h_bits;
    uint8_t cb_kind;
    uint8_t u_layout;
    uint16_t st_bytes;
    uint16_t hdr_offset;
    uint8_t qmax;
    uint8_t reserved0;
    float tab_unit;
    float gain_unit;
    float usb_unit;
    uint8_t gain_u8[8];
    float gain_f32[8];
    uint8_t hw_ta[32];
    uint8_t hw_tb[32];
    int8_t signed_lut[512];
} vtq_trellis_codec_entry;

static_assert(sizeof(vtq_trellis_codec_entry) == VTQ_TRELLIS_CODEC_STRIDE_VAL,
              "vtq_trellis_codec_entry stride mismatch");
static_assert(offsetof(vtq_trellis_codec_entry, k_bits) == VTQ_TRELLIS_CODEC_OFF_K_BITS, "k_bits");
static_assert(offsetof(vtq_trellis_codec_entry, frac_kind) == VTQ_TRELLIS_CODEC_OFF_FRAC_KIND, "frac_kind");
static_assert(offsetof(vtq_trellis_codec_entry, nl) == VTQ_TRELLIS_CODEC_OFF_NL, "nl");
static_assert(offsetof(vtq_trellis_codec_entry, h_bits) == VTQ_TRELLIS_CODEC_OFF_H_BITS, "h_bits");
static_assert(offsetof(vtq_trellis_codec_entry, cb_kind) == VTQ_TRELLIS_CODEC_OFF_CB_KIND, "cb_kind");
static_assert(offsetof(vtq_trellis_codec_entry, u_layout) == VTQ_TRELLIS_CODEC_OFF_U_LAYOUT, "u_layout");
static_assert(offsetof(vtq_trellis_codec_entry, st_bytes) == VTQ_TRELLIS_CODEC_OFF_ST_BYTES, "st_bytes");
static_assert(offsetof(vtq_trellis_codec_entry, hdr_offset) == VTQ_TRELLIS_CODEC_OFF_HDR_OFFSET, "hdr_offset");
static_assert(offsetof(vtq_trellis_codec_entry, qmax) == VTQ_TRELLIS_CODEC_OFF_QMAX, "qmax");
static_assert(offsetof(vtq_trellis_codec_entry, tab_unit) == VTQ_TRELLIS_CODEC_OFF_TAB_UNIT, "tab_unit");
static_assert(offsetof(vtq_trellis_codec_entry, usb_unit) == VTQ_TRELLIS_CODEC_OFF_USB_UNIT, "usb_unit");
static_assert(offsetof(vtq_trellis_codec_entry, gain_u8) == VTQ_TRELLIS_CODEC_OFF_GAIN_U8, "gain_u8");
static_assert(offsetof(vtq_trellis_codec_entry, gain_f32) == VTQ_TRELLIS_CODEC_OFF_GAIN_F32, "gain_f32");
static_assert(offsetof(vtq_trellis_codec_entry, hw_ta) == VTQ_TRELLIS_CODEC_OFF_HW_TA, "hw_ta");
static_assert(offsetof(vtq_trellis_codec_entry, hw_tb) == VTQ_TRELLIS_CODEC_OFF_HW_TB, "hw_tb");
static_assert(offsetof(vtq_trellis_codec_entry, signed_lut) == VTQ_TRELLIS_CODEC_OFF_SIGNED_LUT, "signed_lut");

/* Opaque parameter payload stored in `VELRI_OP_CUSTOM` for `vtq.trellis_16x256`. */
typedef struct {
    uint32_t padded_m;
    uint32_t padded_k;
} vtq_trellis_op_params;

/* Opaque parameter payload stored in `VELRI_OP_CUSTOM` for `vtq.trellis_gather_16x256`. */
typedef struct {
    uint32_t orig_m;
    uint32_t padded_m;
    uint32_t padded_k;
} vtq_trellis_gather_params;

/* Opaque parameter payload stored in `VELRI_OP_CUSTOM` for `vtq.moe_trellis_16x256`. */
typedef struct {
    uint32_t num_experts;
    uint32_t orig_m;
    uint32_t padded_m;
    uint32_t padded_k;
    uint32_t rot_kind;
    uint32_t rot_block_size;
    uint32_t flags; /* Bitmask of VTQ_MOE_FLAG_* */
    uint32_t pad;
} vtq_trellis_moe_params;

/* Packed 64-byte POD header at offset 0 of `<expert_prefix>.<proj_name>.vtq_moe.meta`. */
typedef struct {
    uint32_t magic;
    uint32_t num_experts;
    uint32_t padded_m;
    uint32_t padded_k;
    uint32_t total_slices;
    uint32_t slice_cols;
    uint32_t rot_kind;
    uint32_t rot_block_size;
    uint32_t flags;
    uint32_t descs_byte_off;
    uint32_t slices_byte_off;
    uint32_t d_row_byte_off;
    uint32_t suh_byte_off;
    uint32_t total_meta_bytes;
    uint64_t total_data_bytes;
} vtq_moe_meta_header;

/* Packed 32-byte per-expert descriptor inside `vtq_moe.meta`. */
typedef struct {
    uint64_t data_byte_off;
    uint32_t data_bytes;
    uint32_t slice_off;
    uint32_t num_slices;
    uint32_t d_row_off;
    uint32_t suh_off;
    uint32_t pad;
} vtq_moe_expert_desc;

static_assert(sizeof(vtq_trellis_op_params) <= VELRI_EXT_OP_PARAMS_MAX,
              "vtq_trellis_op_params fits in custom op params");
static_assert(sizeof(vtq_trellis_gather_params) <= VELRI_EXT_OP_PARAMS_MAX,
              "vtq_trellis_gather_params fits in custom op params");
static_assert(sizeof(vtq_trellis_moe_params) <= VELRI_EXT_OP_PARAMS_MAX,
              "vtq_trellis_moe_params fits in custom op params");
static_assert(sizeof(vtq_moe_meta_header) == VTQ_MOE_META_HDR_BYTES_VAL,
              "vtq_moe_meta_header size");
static_assert(offsetof(vtq_moe_meta_header, magic) == VTQ_MOE_HDR_OFF_MAGIC, "moe.magic");
static_assert(offsetof(vtq_moe_meta_header, num_experts) == VTQ_MOE_HDR_OFF_NUM_EXPERTS, "moe.E");
static_assert(offsetof(vtq_moe_meta_header, padded_m) == VTQ_MOE_HDR_OFF_PADDED_M, "moe.pm");
static_assert(offsetof(vtq_moe_meta_header, padded_k) == VTQ_MOE_HDR_OFF_PADDED_K, "moe.pk");
static_assert(offsetof(vtq_moe_meta_header, total_slices) == VTQ_MOE_HDR_OFF_TOTAL_SLICES, "moe.ts");
static_assert(offsetof(vtq_moe_meta_header, slice_cols) == VTQ_MOE_HDR_OFF_SLICE_COLS, "moe.sc");
static_assert(offsetof(vtq_moe_meta_header, rot_kind) == VTQ_MOE_HDR_OFF_ROT_KIND, "moe.rk");
static_assert(offsetof(vtq_moe_meta_header, rot_block_size) == VTQ_MOE_HDR_OFF_ROT_BLOCK_SIZE, "moe.rbs");
static_assert(offsetof(vtq_moe_meta_header, flags) == VTQ_MOE_HDR_OFF_FLAGS, "moe.flags");
static_assert(offsetof(vtq_moe_meta_header, descs_byte_off) == VTQ_MOE_HDR_OFF_DESCS_OFF, "moe.do");
static_assert(offsetof(vtq_moe_meta_header, slices_byte_off) == VTQ_MOE_HDR_OFF_SLICES_OFF, "moe.so");
static_assert(offsetof(vtq_moe_meta_header, d_row_byte_off) == VTQ_MOE_HDR_OFF_D_ROW_OFF, "moe.dro");
static_assert(offsetof(vtq_moe_meta_header, suh_byte_off) == VTQ_MOE_HDR_OFF_SUH_OFF, "moe.suho");
static_assert(offsetof(vtq_moe_meta_header, total_meta_bytes) == VTQ_MOE_HDR_OFF_TOTAL_META_BYTES, "moe.tmb");
static_assert(offsetof(vtq_moe_meta_header, total_data_bytes) == VTQ_MOE_HDR_OFF_TOTAL_DATA_BYTES, "moe.tdb");
static_assert(sizeof(vtq_moe_expert_desc) == VTQ_MOE_EXPERT_DESC_BYTES_VAL,
              "vtq_moe_expert_desc size");
static_assert(offsetof(vtq_moe_expert_desc, data_byte_off) == VTQ_MOE_DESC_OFF_DATA_BYTE_OFF, "desc.dbo");
static_assert(offsetof(vtq_moe_expert_desc, data_bytes) == VTQ_MOE_DESC_OFF_DATA_BYTES, "desc.db");
static_assert(offsetof(vtq_moe_expert_desc, slice_off) == VTQ_MOE_DESC_OFF_SLICE_OFF, "desc.so");
static_assert(offsetof(vtq_moe_expert_desc, num_slices) == VTQ_MOE_DESC_OFF_NUM_SLICES, "desc.ns");
static_assert(offsetof(vtq_moe_expert_desc, d_row_off) == VTQ_MOE_DESC_OFF_D_ROW_OFF, "desc.dro");
static_assert(offsetof(vtq_moe_expert_desc, suh_off) == VTQ_MOE_DESC_OFF_SUH_OFF, "desc.suho");

typedef struct {
    uint32_t num_experts;
    vtq_rot_kind rot_kind;
    uint32_t rot_block_size;
    uint32_t orig_m; /* Min explicit orig_m across experts (0 if 5-col slices) */
    uint32_t orig_k; /* Min explicit orig_k across experts (0 if 5-col slices) */
    uint32_t padded_m;
    uint32_t padded_k;
    velri_dtype d_row_dtype;
    velri_dtype suh_dtype;
    bool has_suh;
    uint32_t slice_cols;
    uint32_t total_slices;
    uint32_t num_codecs;
    size_t total_data_bytes;
    size_t total_meta_bytes;
    uint32_t descs_byte_off;
    uint32_t slices_byte_off;
    uint32_t d_row_byte_off;
    uint32_t suh_byte_off;
} vtq_trellis_moe_info;

typedef struct {
    vtq_rot_kind rot_kind;
    uint32_t rot_block_size;
    uint32_t orig_m; /* Non-zero when 7-column slices specify explicit logical orig_m */
    uint32_t orig_k; /* Non-zero when 7-column slices specify explicit logical orig_k */
    uint32_t padded_m;
    uint32_t padded_k;
    velri_dtype suh_dtype;
    bool has_suh;
    char suh_name[VELRI_MANIFEST_NAME_MAX];
    size_t data_bytes;
    uint32_t num_slices;
    uint32_t slice_cols;
    uint32_t num_codecs;
    velri_dtype d_row_dtype;
    char data_name[VELRI_MANIFEST_NAME_MAX];
    char slices_name[VELRI_MANIFEST_NAME_MAX];
    char d_row_name[VELRI_MANIFEST_NAME_MAX];
    char codecs_name[VELRI_MANIFEST_NAME_MAX];
} vtq_trellis_weight_info;

static inline uint32_t vtq_trellis_lsb_bytes(uint8_t frac_kind) {
    switch (frac_kind) {
    case VTQ_TRELLIS_FRAC_PLAIN:    return 512U;
    case VTQ_TRELLIS_FRAC_GOSSET84: return 256U;
    case VTQ_TRELLIS_FRAC_D4:       return 384U;
    case VTQ_TRELLIS_FRAC_D4_EQ:    return 128U;
    default:                        return 0U;
    }
}

static inline bool vtq_trellis_codec_valid(const vtq_trellis_codec_entry *c) {
    if (!c) {
        return false;
    }
    if (c->k_bits < 2U || c->k_bits > 6U || c->frac_kind > VTQ_TRELLIS_FRAC_D4_EQ ||
        (c->nl != 4U && c->nl != 8U && c->nl != 16U) || c->h_bits < 1U || c->h_bits > 3U ||
        c->cb_kind > VTQ_TRELLIS_CB_AT2Z_32_32 || c->u_layout > VTQ_TRELLIS_U_GENERAL_EO_LSB ||
        c->qmax > 127U) {
        return false;
    }
    uint32_t u_cnt = 1U << (c->k_bits - 1U);
    if ((uint32_t)c->nl * u_cnt > 512U) {
        return false;
    }
    switch (c->cb_kind) {
    case VTQ_TRELLIS_CB_S8_32:
        if (c->k_bits != 2U || c->nl != 16U) return false;
        break;
    case VTQ_TRELLIS_CB_U8: {
        uint32_t m_mag = (uint32_t)c->nl << (c->k_bits - 2U);
        if (m_mag > 32U) return false;
        for (uint32_t i = 0U; i < m_mag; ++i) {
            if (c->hw_ta[i] > 127U) return false;
        }
        break;
    }
    case VTQ_TRELLIS_CB_AT2_16_16:
        if (c->k_bits != 4U || c->nl != 16U) return false;
        break;
    case VTQ_TRELLIS_CB_AT2Z_32_32:
        if ((c->k_bits != 5U && c->k_bits != 6U) || c->nl != 16U) return false;
        break;
    default:
        return false;
    }
    uint32_t lsb_bytes = vtq_trellis_lsb_bytes(c->frac_kind);
    if (lsb_bytes == 0U) {
        return false;
    }
    uint32_t u_bytes = 0U;
    switch (c->u_layout) {
    case VTQ_TRELLIS_U_LSB_ONLY:
        if (c->k_bits != 2U || c->frac_kind == VTQ_TRELLIS_FRAC_PLAIN) return false;
        u_bytes = lsb_bytes;
        break;
    case VTQ_TRELLIS_U_EO1:
        if (c->k_bits != 2U || c->frac_kind != VTQ_TRELLIS_FRAC_PLAIN) return false;
        u_bytes = 512U;
        break;
    case VTQ_TRELLIS_U_EO_U2:
        if (c->k_bits != 4U || c->frac_kind != VTQ_TRELLIS_FRAC_PLAIN) return false;
        u_bytes = 512U + 1024U;
        break;
    case VTQ_TRELLIS_U_EO_U2_EO:
        if (c->k_bits != 5U || c->frac_kind != VTQ_TRELLIS_FRAC_PLAIN) return false;
        u_bytes = 512U + 1024U + 512U;
        break;
    case VTQ_TRELLIS_U_EO_U4:
        if (c->k_bits != 6U || c->frac_kind != VTQ_TRELLIS_FRAC_PLAIN) return false;
        u_bytes = 512U + 2048U;
        break;
    case VTQ_TRELLIS_U_GENERAL_EO_LSB:
        if (c->k_bits < 3U || c->k_bits > 6U) return false;
        u_bytes = 512U + (uint32_t)(c->k_bits - 3U) * 512U + lsb_bytes;
        break;
    default:
        return false;
    }
    uint32_t hdr_bytes = (uint32_t)c->h_bits * 32U;
    uint32_t expected_hdr_off = 512U + u_bytes;
    uint32_t expected_st_bytes = expected_hdr_off + hdr_bytes + 16U;
    if ((uint32_t)c->hdr_offset != expected_hdr_off ||
        (uint32_t)c->st_bytes != expected_st_bytes) {
        return false;
    }
    if (!isfinite(c->tab_unit) || !isfinite(c->gain_unit) || !isfinite(c->usb_unit)) {
        return false;
    }
    uint32_t ng = 1U << c->h_bits;
    for (uint32_t g = 0U; g < ng; ++g) {
        if (!isfinite(c->gain_f32[g])) {
            return false;
        }
    }
    return true;
}

static inline bool vtq_trellis_slices_valid(const int32_t *slices, uint32_t num_slices,
                                            uint32_t slice_cols, uint32_t orig_m,
                                            uint32_t padded_m, uint32_t padded_k,
                                            size_t w_data_bytes,
                                            const vtq_trellis_codec_entry *codecs,
                                            uint32_t num_codecs, uint32_t *out_total_bg) {
    if (!slices || !codecs || num_slices == 0U || (slice_cols != 5U && slice_cols != 7U) ||
        orig_m == 0U || orig_m > padded_m || padded_k < VTQ_TRELLIS_TILE_COLS ||
        (padded_k % VTQ_TRELLIS_TILE_COLS) != 0U || num_codecs == 0U ||
        num_codecs > VTQ_TRELLIS_MAX_CODECS) {
        return false;
    }
    const uint32_t nsb = padded_k / VTQ_TRELLIS_TILE_COLS;
    uint32_t expected_r = 0U;
    uint32_t total_bg = 0U;
    for (uint32_t s = 0U; s < num_slices; ++s) {
        const int32_t *row = slices + (size_t)s * (size_t)slice_cols;
        int32_t r0 = row[0];
        int32_t r1 = row[1];
        int32_t fi = row[2];
        int32_t off = row[3];
        if (r0 < 0 || r1 <= r0 || (uint32_t)r0 != expected_r || (uint32_t)r1 > padded_m ||
            fi < 0 || (uint32_t)fi >= num_codecs || off < 0) {
            return false;
        }
        const vtq_trellis_codec_entry *codec = &codecs[fi];
        if (!vtq_trellis_codec_valid(codec)) {
            return false;
        }
        uint32_t span = (uint32_t)(r1 - r0);
        uint32_t nbg = (span + VTQ_TRELLIS_SUPER_ROWS - 1U) / VTQ_TRELLIS_SUPER_ROWS;
        uint64_t slice_bytes = (uint64_t)nbg * (uint64_t)nsb * (uint64_t)codec->st_bytes;
        if ((uint64_t)(uint32_t)off > (uint64_t)w_data_bytes ||
            slice_bytes > (uint64_t)w_data_bytes - (uint64_t)(uint32_t)off) {
            return false;
        }
        if (nbg > UINT32_MAX - total_bg) {
            return false;
        }
        total_bg += nbg;
        expected_r = (uint32_t)r1;
    }
    if (expected_r < orig_m) {
        return false;
    }
    if (out_total_bg) {
        *out_total_bg = total_bg;
    }
    return true;
}

typedef struct {
    char *path;
    velri_sys_mmap *map;
    const uint8_t *base;
    size_t file_size;
    uint64_t data_off;
    uint64_t header_offset;
    uint64_t header_len;
} vtq_shard;

typedef struct {
    velri_format_tensor_desc desc;
    uint32_t shard_idx;
} vtq_tensor_entry;

typedef struct {
    char name[VELRI_FORMAT_TENSOR_NAME_MAX];
    uint64_t *values;
    size_t len;
} vtq_int_buffer_entry;

struct velri_format_reader {
    vtq_shard *shards;
    uint32_t num_shards;

    vtq_tensor_entry *tensors;
    uint32_t num_tensors;
    uint32_t cap_tensors;

    uint32_t *hash_buckets; /* index + 1 (0 == empty) */
    uint32_t hash_cap;

    velri_format_metadata meta;
    char *chat_template_buf;

    vtq_trellis_codec_entry *codecs;
    uint32_t num_codecs;
    bool has_ring_tensors;
    bool has_int8_rows;

    vtq_int_buffer_entry *int_buffers;
    uint32_t num_int_buffers;
    uint32_t cap_int_buffers;
};

/* Shared GF(2)-linear Galois-1024 + Gosset/D4 LUTs (~53 KiB total, active subset in L1d). */
typedef struct {
    alignas(64) uint8_t lh9[3][512][16];
    alignas(64) uint8_t l0[3][256][16];
    alignas(64) uint8_t l1[3][256][16];
    alignas(64) uint8_t ham_lut[256][16];
    alignas(64) uint8_t d4_eq_lut[16][16];
    alignas(64) uint8_t d4_pos_lut[4][16][16];
} vtq_trellis_luts;

#include "util/errf.h"

bool velri_vtq_has_suffix(const char *s, const char *suffix);
velri_rc velri_vtq_canonicalize_name(const char *native_name, char *out_canonical, size_t out_cap);
velri_rc velri_vtq_find_tensor(const velri_format_reader *reader, const char *name,
                               velri_format_tensor_desc *out_desc, const void **out_data);

static inline void vtq_trellis_load_drow_band(const void *d_row, bool d_row_f16, uint32_t row_base,
                                              uint32_t n_rows, float *out) {
    for (uint32_t r = 0U; r < n_rows; ++r) {
        uint32_t row_idx = row_base + r;
        if (d_row_f16) {
            uint16_t bits = 0U;
            memcpy(&bits, (const uint8_t *)d_row + (size_t)row_idx * 2U, sizeof(bits));
            out[r] = velri_f16_to_f32(bits);
        } else {
            out[r] = ((const float *)d_row)[row_idx];
        }
    }
}

static inline void vtq_trellis_apply_epilogue(float *y, uint32_t y_stride, uint32_t rows,
                                              uint32_t row_base, uint32_t n_rows,
                                              const float *dr_band, const float *bias) {
    for (uint32_t t = 0U; t < rows; ++t) {
        float *yt = y + (size_t)t * y_stride + row_base;
        for (uint32_t r = 0U; r < n_rows; ++r) {
            float v = yt[r] * dr_band[r];
            if (bias) v += bias[row_base + r];
            yt[r] = v;
        }
    }
}

static inline void vtq_trellis_read_hdr_g(const uint8_t *st, uint32_t hdr_off, uint32_t h_bits,
                                          uint32_t g, uint16_t hdr_g[3]) {
    hdr_g[0] = hdr_g[1] = hdr_g[2] = 0U;
    for (uint32_t hb = 0U; hb < h_bits; ++hb) {
        uint32_t pos = hdr_off + (g * h_bits + hb) * 2U;
        hdr_g[hb] = (uint16_t)((uint16_t)st[pos] | ((uint16_t)st[pos + 1U] << 8U));
    }
}

static inline uint32_t vtq_trellis_gain_idx(const uint16_t hdr_g[3], uint32_t h_bits, uint32_t r) {
    uint32_t g_idx = 0U;
    for (uint32_t hb = 0U; hb < h_bits; ++hb) {
        g_idx |= (((uint32_t)hdr_g[hb] >> r) & 1U) << hb;
    }
    return g_idx;
}

/* vtq_codec.c */
velri_rc velri_vtq_parse_quantization(velri_json_reader *r, struct velri_format_reader *rd,
                                      char *err_msg, size_t err_cap);
bool velri_vtq_query_trellis_weight(const velri_format_reader *reader,
                                    const char *logical_weight_name,
                                    vtq_trellis_weight_info *out_info);
bool velri_vtq_query_trellis_moe(const velri_format_reader *reader, const char *expert_prefix,
                                 const char *proj_name, uint32_t num_experts,
                                 vtq_trellis_moe_info *out_info);
velri_rc velri_vtq_read_quant_codecs(const velri_format_reader *reader, const char **out_name,
                                     const void **out_data, size_t *out_bytes);
velri_rc velri_vtq_read_u64_buffer(const velri_format_reader *reader, const char *canonical_name,
                                   const uint64_t **out_data, size_t *out_len);

/* vtq_trellis_host.c & multi-ISA vtq_trellis_cpu.c (base / avx2 / avx512) */
const vtq_trellis_luts *vtq_trellis_get_luts(void);
void vtq_trellis_apply_rot_f32(const float *x, uint32_t x_cols, const void *suh, bool suh_f16,
                               vtq_rot_kind rot_kind, uint32_t rot_block_size, uint32_t padded_k,
                               bool inverse, float *out);
void vtq_trellis_linear_host(const float *x, uint32_t x_stride, uint32_t x_cols,
                             const uint8_t *w_data, const float *bias, const void *d_row,
                             bool d_row_f16, const int32_t *slices, uint32_t num_slices,
                             uint32_t slice_cols, const vtq_trellis_codec_entry *codecs, float *y,
                             uint32_t y_stride, uint32_t rows, uint32_t orig_m, uint32_t padded_k,
                             uint32_t bg_start, uint32_t bg_end, uint32_t host_isa_mask);
void vtq_trellis_moe_host(const float *x, uint32_t x_t_stride, uint32_t x_r_stride, bool x_is_3d,
                          uint32_t x_cols, const int32_t *topk_ids, uint32_t idx_stride,
                          const float *topk_weights, uint32_t wt_stride,
                          const uint8_t *packed_data, const uint8_t *packed_meta,
                          const vtq_trellis_codec_entry *codecs, float *y, uint32_t y_t_stride,
                          uint32_t y_r_stride, uint32_t active_t, uint32_t r_count, uint32_t orig_m,
                          bool reduce_sum, size_t worker_id, size_t num_workers,
                          uint32_t host_isa_mask);
void vtq_trellis_linear_base(const float *x, uint32_t x_stride, uint32_t x_cols,
                             const uint8_t *w_data, const float *bias, const void *d_row,
                             bool d_row_f16, const int32_t *slices, uint32_t num_slices,
                             uint32_t slice_cols, const vtq_trellis_codec_entry *codecs, float *y,
                             uint32_t y_stride, uint32_t rows, uint32_t orig_m, uint32_t padded_k,
                             uint32_t bg_start, uint32_t bg_end);
void vtq_trellis_moe_base(const float *x, uint32_t x_t_stride, uint32_t x_r_stride, bool x_is_3d,
                          uint32_t x_cols, const int32_t *topk_ids, uint32_t idx_stride,
                          const float *topk_weights, uint32_t wt_stride,
                          const uint8_t *packed_data, const uint8_t *packed_meta,
                          const vtq_trellis_codec_entry *codecs, float *y, uint32_t y_t_stride,
                          uint32_t y_r_stride, uint32_t active_t, uint32_t r_count, uint32_t orig_m,
                          bool reduce_sum, size_t worker_id, size_t num_workers);
#if defined(VELRI_VTQ_X86_VARIANTS) && VELRI_VTQ_X86_VARIANTS
void vtq_trellis_linear_avx2(const float *x, uint32_t x_stride, uint32_t x_cols,
                             const uint8_t *w_data, const float *bias, const void *d_row,
                             bool d_row_f16, const int32_t *slices, uint32_t num_slices,
                             uint32_t slice_cols, const vtq_trellis_codec_entry *codecs, float *y,
                             uint32_t y_stride, uint32_t rows, uint32_t orig_m, uint32_t padded_k,
                             uint32_t bg_start, uint32_t bg_end);
void vtq_trellis_moe_avx2(const float *x, uint32_t x_t_stride, uint32_t x_r_stride, bool x_is_3d,
                          uint32_t x_cols, const int32_t *topk_ids, uint32_t idx_stride,
                          const float *topk_weights, uint32_t wt_stride,
                          const uint8_t *packed_data, const uint8_t *packed_meta,
                          const vtq_trellis_codec_entry *codecs, float *y, uint32_t y_t_stride,
                          uint32_t y_r_stride, uint32_t active_t, uint32_t r_count, uint32_t orig_m,
                          bool reduce_sum, size_t worker_id, size_t num_workers);
void vtq_trellis_linear_avx512(const float *x, uint32_t x_stride, uint32_t x_cols,
                               const uint8_t *w_data, const float *bias, const void *d_row,
                               bool d_row_f16, const int32_t *slices, uint32_t num_slices,
                               uint32_t slice_cols, const vtq_trellis_codec_entry *codecs, float *y,
                               uint32_t y_stride, uint32_t rows, uint32_t orig_m, uint32_t padded_k,
                               uint32_t bg_start, uint32_t bg_end);
void vtq_trellis_moe_avx512(const float *x, uint32_t x_t_stride, uint32_t x_r_stride, bool x_is_3d,
                            uint32_t x_cols, const int32_t *topk_ids, uint32_t idx_stride,
                            const float *topk_weights, uint32_t wt_stride,
                            const uint8_t *packed_data, const uint8_t *packed_meta,
                            const vtq_trellis_codec_entry *codecs, float *y, uint32_t y_t_stride,
                            uint32_t y_r_stride, uint32_t active_t, uint32_t r_count,
                            uint32_t orig_m, bool reduce_sum, size_t worker_id, size_t num_workers);
#endif
void vtq_trellis_decode_single_row_base(const uint8_t *bg_data, float dr,
                                        const vtq_trellis_codec_entry *codec, uint32_t local_row,
                                        uint32_t padded_k, float *out_row);
void vtq_trellis_gather_base(const int32_t *ids, const uint8_t *w_data, const void *d_row,
                             bool d_row_f16, const int32_t *slices, uint32_t num_slices,
                             uint32_t slice_cols, const vtq_trellis_codec_entry *codecs, float *y,
                             uint32_t y_stride, uint32_t orig_m, uint32_t padded_k,
                             uint32_t t_start, uint32_t t_end);
void vtq_trellis_dequant_base(const uint8_t *w_data, const void *d_row, bool d_row_f16,
                              const int32_t *slices, uint32_t num_slices, uint32_t slice_cols,
                              const vtq_trellis_codec_entry *codecs, float *out, uint32_t orig_m,
                              uint32_t padded_k);
void vtq_trellis_gather_host_f32(const int32_t *ids, const uint8_t *w_data, const void *d_row,
                                 bool d_row_f16, const int32_t *slices, uint32_t num_slices,
                                 uint32_t slice_cols, const vtq_trellis_codec_entry *codecs,
                                 float *y, uint32_t y_stride, uint32_t orig_m, uint32_t padded_k,
                                 uint32_t t_start, uint32_t t_end);
void vtq_trellis_dequant_host_f32(const uint8_t *w_data, const void *d_row, bool d_row_f16,
                                  const int32_t *slices, uint32_t num_slices, uint32_t slice_cols,
                                  const vtq_trellis_codec_entry *codecs, float *out,
                                  uint32_t orig_m, uint32_t padded_k);

const velri_format_vtable *velri_format_vtq_vtable(void);
void velri_vtq_release_host_pages(const velri_format_reader *reader, const void *data,
                                  size_t bytes);
void velri_vtq_prefetch_host_pages(const velri_format_reader *reader, const void *data,
                                   size_t bytes);

/* vtq_ext.c */
velri_status velri_vtq_register_ext_ops(velri_context *vl_ctx, velri_ext_op_id *out_trellis_id);
velri_status velri_vtq_register_gather_ext_op(velri_context *vl_ctx,
                                              velri_ext_op_id *out_gather_id);
velri_status velri_vtq_register_moe_ext_op(velri_context *vl_ctx, velri_ext_op_id *out_moe_id);
velri_rc velri_vtq_attach_builder(const velri_format_reader *reader, velri_context *vl_ctx,
                                  velri_model_builder *mb, const velri_format_attach_opts *opts,
                                  velri_format_builder_ctx *bctx);
velri_rc velri_vtq_materialize_weight(const velri_format_reader *reader, const char *name,
                                      velri_dtype dst_dtype, uint32_t rank, const size_t *dims,
                                      void *dst, size_t dst_bytes);
bool velri_vtq_split_moe_base(const char *name, size_t suffix_len,
                              char expert_prefix[VELRI_MANIFEST_NAME_MAX],
                              char proj_name[VELRI_MANIFEST_NAME_MAX]);
uint32_t velri_vtq_count_moe_experts(const velri_format_reader *reader, const char *expert_prefix,
                                     const char *proj_name);

/* vtq_disk.c */
void *velri_vtq_disk_open(const velri_format_reader *reader, uint32_t io_threads, char *err_msg,
                          size_t err_cap);
velri_rc velri_vtq_disk_query_table(const velri_format_reader *reader, const char *canonical_name,
                                    velri_format_disk_table_info *out_info);
velri_rc velri_vtq_disk_prepare_table(void *disk_ctx, const char *canonical_name,
                                      void **out_table_handle,
                                      velri_format_disk_table_info *out_info);
velri_rc velri_vtq_disk_read_rows(void *disk_ctx, void *table_handle, const int32_t *row_ids,
                                  size_t num_rows, float *out_f32, size_t row_dim);
void velri_vtq_disk_close(void *disk_ctx);

#if __has_include(<velri_lib/backend_vulkan_ext.h>)
#include <velri_lib/backend_vulkan_ext.h>
const velri_ext_spirv_provider_v1 *velri_vtq_trellis_spirv_provider(void);
const velri_ext_spirv_provider_v1 *velri_vtq_moe_spirv_provider(void);
#endif

#endif /* VELRI_FORMATS_VTQ_INTERNAL_H */
