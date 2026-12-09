#include "formats/vtq/vtq_internal.h"

#if __has_include(<velri_lib/backend_cpu_ext.h>)
#include <velri_lib/backend_cpu_ext.h>
#define VELRI_VTQ_HAS_HOST_EXT 1
#else
#define VELRI_VTQ_HAS_HOST_EXT 0
#endif

#if VELRI_VTQ_HAS_SPIRV && __has_include(<velri_lib/backend_vulkan_ext.h>)
#include <velri_lib/backend_vulkan_ext.h>
#include "vtq_trellis_spv.h"
#define VELRI_VTQ_HAS_SPIRV_EXT 1
#else
#define VELRI_VTQ_HAS_SPIRV_EXT 0
#endif

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * `.vtq` External Operation Plugin (`vtq.trellis_16x256`) & Graph Builder Hook.
 *
 * Bridges `.vtq` container metadata, multi-ISA C23 Trellis kernels, and SPIR-V BDA
 * compute shaders into `velri-lib` through the generic `velri_ext_op_desc` ABI —
 * keeping `velri-lib` 100% format-agnostic and `Velri/src/` 100% backend-name-free.
 */

#if VELRI_VTQ_HAS_SPIRV_EXT
typedef struct {
    uint64_t x;
    uint64_t w_data;
    uint64_t bias;
    uint64_t d_row;
    uint64_t slices;
    uint64_t codecs;
    uint64_t y;
    uint32_t rows;
    uint32_t orig_m;
    uint32_t padded_m;
    uint32_t x_cols;
    uint32_t padded_k;
    uint32_t x_stride;
    uint32_t y_stride;
    uint32_t num_slices;
    uint32_t slice_cols;
    uint32_t flags;
} vtq_spv_linear_args;

typedef struct {
    uint64_t partials;
    uint64_t bias;
    uint64_t d_row;
    uint64_t y;
    uint32_t rows;
    uint32_t orig_m;
    uint32_t y_stride;
    uint32_t split_k;
    uint32_t flags;
    uint32_t pad;
} vtq_spv_splitk_reduce_args;

typedef struct {
    uint64_t ids;
    uint64_t w_data;
    uint64_t d_row;
    uint64_t slices;
    uint64_t codecs;
    uint64_t y;
    uint32_t rows;
    uint32_t orig_m;
    uint32_t padded_k;
    uint32_t y_stride;
    uint32_t num_slices;
    uint32_t slice_cols;
    uint32_t d_row_is_f16;
    uint32_t pad;
} vtq_spv_gather_args;

typedef struct {
    uint64_t x;
    uint64_t topk_ids;
    uint64_t topk_weights;
    uint64_t packed_data;
    uint64_t packed_meta;
    uint64_t codecs;
    uint64_t y;
    uint32_t active_t;
    uint32_t r_count;
    uint32_t orig_m;
    uint32_t x_cols;
    uint32_t x_t_stride;
    uint32_t x_r_stride;
    uint32_t idx_stride;
    uint32_t wt_stride;
    uint32_t y_t_stride;
    uint32_t y_r_stride;
    uint32_t flags;
    uint32_t pad;
} vtq_spv_moe_args;

typedef struct {
    uint64_t topk_ids;
    uint64_t topk_weights;
    uint64_t header;
    uint64_t sorted_tr;
    uint64_t tiles;
    uint32_t active_t;
    uint32_t r_count;
    uint32_t num_experts;
    uint32_t idx_stride;
    uint32_t wt_stride;
    uint32_t flags;
} vtq_spv_moe_bucket_args;

typedef struct {
    uint64_t x;
    uint64_t topk_weights;
    uint64_t packed_data;
    uint64_t packed_meta;
    uint64_t codecs;
    uint64_t y;
    uint64_t header;
    uint64_t sorted_tr;
    uint64_t tiles;
    uint32_t orig_m;
    uint32_t x_cols;
    uint32_t x_t_stride;
    uint32_t x_r_stride;
    uint32_t wt_stride;
    uint32_t y_t_stride;
    uint32_t y_r_stride;
    uint32_t flags;
} vtq_spv_moe_prefill_args;

typedef struct {
    uint64_t topk_ids;
    uint64_t topk_weights;
    uint64_t y_part;
    uint64_t y;
    uint32_t active_t;
    uint32_t r_count;
    uint32_t orig_m;
    uint32_t num_experts;
    uint32_t idx_stride;
    uint32_t wt_stride;
    uint32_t part_r_stride;
    uint32_t y_t_stride;
    uint32_t flags;
    uint32_t pad;
} vtq_spv_moe_reduce_args;

static_assert(sizeof(vtq_spv_linear_args) == 96U, "vtq_spv_linear_args size");
static_assert(offsetof(vtq_spv_linear_args, rows) == 56U, "linear.rows offset");
static_assert(offsetof(vtq_spv_linear_args, flags) == 92U, "linear.flags offset");
static_assert(sizeof(vtq_spv_splitk_reduce_args) == 56U, "vtq_spv_splitk_reduce_args size");
static_assert(sizeof(vtq_spv_splitk_reduce_args) <= VELRI_EXT_SPIRV_MAX_PC_BYTES, "reduce pc limit");
static_assert(sizeof(vtq_spv_gather_args) == 80U, "vtq_spv_gather_args size");
static_assert(offsetof(vtq_spv_gather_args, rows) == 48U, "gather.rows offset");
static_assert(offsetof(vtq_spv_gather_args, d_row_is_f16) == 72U, "gather.d_row_is_f16 offset");
static_assert(sizeof(vtq_spv_moe_args) == 104U, "vtq_spv_moe_args size");
static_assert(offsetof(vtq_spv_moe_args, active_t) == 56U, "moe.active_t offset");
static_assert(offsetof(vtq_spv_moe_args, flags) == 96U, "moe.flags offset");
static_assert(sizeof(vtq_spv_moe_bucket_args) == 64U, "vtq_spv_moe_bucket_args size");
static_assert(offsetof(vtq_spv_moe_bucket_args, active_t) == 40U, "moe_bucket.active_t offset");
static_assert(sizeof(vtq_spv_moe_prefill_args) == 104U, "vtq_spv_moe_prefill_args size");
static_assert(offsetof(vtq_spv_moe_prefill_args, orig_m) == 72U, "moe_prefill.orig_m offset");
static_assert(offsetof(vtq_spv_moe_prefill_args, flags) == 100U, "moe_prefill.flags offset");
static_assert(sizeof(vtq_spv_moe_reduce_args) == 72U, "vtq_spv_moe_reduce_args size");
static_assert(offsetof(vtq_spv_moe_reduce_args, active_t) == 32U, "moe_reduce.active_t offset");
static_assert(sizeof(vtq_spv_linear_args) <= VELRI_EXT_SPIRV_MAX_PC_BYTES, "pc limit");
static_assert(sizeof(vtq_spv_gather_args) <= VELRI_EXT_SPIRV_MAX_PC_BYTES, "gather pc limit");
static_assert(sizeof(vtq_spv_moe_args) <= VELRI_EXT_SPIRV_MAX_PC_BYTES, "moe pc limit");
static_assert(sizeof(vtq_spv_moe_bucket_args) <= VELRI_EXT_SPIRV_MAX_PC_BYTES, "moe bucket pc limit");
static_assert(sizeof(vtq_spv_moe_prefill_args) <= VELRI_EXT_SPIRV_MAX_PC_BYTES, "moe prefill pc limit");
static_assert(sizeof(vtq_spv_moe_reduce_args) <= VELRI_EXT_SPIRV_MAX_PC_BYTES, "moe reduce pc limit");
#endif /* VELRI_VTQ_HAS_SPIRV_EXT */

#if VELRI_VTQ_HAS_HOST_EXT || VELRI_VTQ_HAS_SPIRV_EXT
static inline uint32_t vtq_div_ceil_u32(uint32_t a, uint32_t b) {
    return (a == 0U) ? 0U : 1U + (a - 1U) / b;
}
#endif

static bool vtq_read_custom_params(const velri_resolved_op *op, void *out, size_t sz) {
    if (!op || op->raw.attr.custom.params_size != sz) return false;
    memcpy(out, op->raw.attr.custom.params, sz);
    return true;
}

static bool vtq_trellis_validate_meta_views(const velri_tensor_view *w, const velri_tensor_view *dr,
                                            const velri_tensor_view *sl, const velri_tensor_view *cb,
                                            uint32_t padded_m) {
    if (w->rank != 1U || w->dtype != VELRI_DTYPE_U8 || w->dims[0] == 0U || w->strides[0] != 1U ||
        w->byte_offset != 0U) {
        return false;
    }
    if (dr->rank != 1U || dr->strides[0] != 1U ||
        (dr->dtype != VELRI_DTYPE_F16 && dr->dtype != VELRI_DTYPE_F32) ||
        dr->dims[0] != (size_t)padded_m) {
        return false;
    }
    if (sl->rank != 2U || sl->dtype != VELRI_DTYPE_I32 || sl->dims[0] == 0U ||
        sl->dims[0] > (size_t)padded_m || sl->dims[0] > (size_t)(UINT32_MAX / 7U) ||
        (sl->dims[1] != 5U && sl->dims[1] != 7U) || sl->strides[1] != 1U ||
        sl->strides[0] != sl->dims[1] || sl->byte_offset != 0U ||
        sl->dims[0] * sl->dims[1] * sizeof(int32_t) > (size_t)VELRI_EXT_BIND_SNAPSHOT_MAX) {
        return false;
    }
    if (cb->rank != 1U || cb->dtype != VELRI_DTYPE_U8 || cb->strides[0] != 1U ||
        cb->byte_offset != 0U || cb->dims[0] < sizeof(vtq_trellis_codec_entry) ||
        (cb->dims[0] % sizeof(vtq_trellis_codec_entry)) != 0U ||
        cb->dims[0] / sizeof(vtq_trellis_codec_entry) > VTQ_TRELLIS_MAX_CODECS) {
        return false;
    }
    return true;
}

static velri_status vtq_trellis_validate_bind_common(const velri_ext_bind_check_ctx *ctx,
                                                     uint32_t sl_idx, uint32_t cb_idx,
                                                     uint32_t orig_m, uint32_t padded_m,
                                                     uint32_t padded_k) {
    const size_t cb_expected_bytes = ctx->op->inputs[cb_idx].dims[0];
    const size_t sl_expected_bytes =
        ctx->op->inputs[sl_idx].dims[0] * ctx->op->inputs[sl_idx].dims[1] * sizeof(int32_t);
    uint32_t num_codecs = (uint32_t)(cb_expected_bytes / sizeof(vtq_trellis_codec_entry));
    if (ctx->host_ptrs[cb_idx]) {
        if (ctx->byte_sizes[cb_idx] < cb_expected_bytes ||
            ((uintptr_t)ctx->host_ptrs[cb_idx] % alignof(vtq_trellis_codec_entry)) != 0U) {
            return VELRI_ERR_INVALID;
        }
        if (ctx->binding_input_idx == cb_idx) {
            for (uint32_t i = 0U; i < num_codecs; ++i) {
                vtq_trellis_codec_entry entry;
                memcpy(&entry,
                       (const uint8_t *)ctx->host_ptrs[cb_idx] + (size_t)i * sizeof(entry),
                       sizeof(entry));
                if (!vtq_trellis_codec_valid(&entry)) return VELRI_ERR_INVALID;
            }
        }
    }
    if (ctx->host_ptrs[sl_idx] &&
        (ctx->byte_sizes[sl_idx] < sl_expected_bytes ||
         ((uintptr_t)ctx->host_ptrs[sl_idx] % alignof(int32_t)) != 0U)) {
        return VELRI_ERR_INVALID;
    }
    const int32_t *sl = (const int32_t *)ctx->host_ptrs[sl_idx];
    const vtq_trellis_codec_entry *cb = (const vtq_trellis_codec_entry *)ctx->host_ptrs[cb_idx];
    if (sl && cb &&
        !vtq_trellis_slices_valid(sl, (uint32_t)ctx->op->inputs[sl_idx].dims[0],
                                  (uint32_t)ctx->op->inputs[sl_idx].dims[1], orig_m, padded_m,
                                  padded_k, ctx->op->inputs[1].dims[0], cb, num_codecs, nullptr)) {
        return VELRI_ERR_INVALID;
    }
    return VELRI_OK;
}

static velri_status vtq_trellis_validate_op(const velri_resolved_op *op, void *user_data) {
    (void)user_data;
    vtq_trellis_op_params p;
    if (!vtq_read_custom_params(op, &p, sizeof(p)) || op->num_inputs != 6U ||
        op->num_outputs != 1U || !op->input_present[0] || !op->input_present[1] ||
        !op->input_present[3] || !op->input_present[4] || !op->input_present[5]) {
        return VELRI_ERR_INVALID;
    }
    const velri_tensor_view *x = &op->inputs[0];
    const velri_tensor_view *y = &op->outputs[0];

    if (x->rank != 2U || x->dims[0] == 0U || x->dims[1] == 0U || x->strides[1] != 1U ||
        x->strides[0] < x->dims[1] || x->dims[0] > UINT32_MAX || x->dims[1] > UINT32_MAX ||
        x->strides[0] > UINT32_MAX || x->dtype != VELRI_DTYPE_F32) {
        return VELRI_ERR_INVALID;
    }
    if (y->rank != 2U || y->dims[0] != x->dims[0] || y->dims[1] == 0U || y->strides[1] != 1U ||
        y->strides[0] < y->dims[1] || y->dims[1] > UINT32_MAX || y->strides[0] > UINT32_MAX ||
        y->dtype != VELRI_DTYPE_F32) {
        return VELRI_ERR_INVALID;
    }
    if (p.padded_m == 0U || y->dims[1] > (size_t)p.padded_m ||
        p.padded_k < VTQ_TRELLIS_TILE_COLS || (p.padded_k % VTQ_TRELLIS_TILE_COLS) != 0U ||
        x->dims[1] > (size_t)p.padded_k) {
        return VELRI_ERR_INVALID;
    }
    if (op->input_present[2]) {
        const velri_tensor_view *bias = &op->inputs[2];
        if (bias->rank != 1U || bias->dtype != VELRI_DTYPE_F32 || bias->strides[0] != 1U ||
            bias->dims[0] != y->dims[1]) {
            return VELRI_ERR_INVALID;
        }
    }
    return vtq_trellis_validate_meta_views(&op->inputs[1], &op->inputs[3], &op->inputs[4],
                                           &op->inputs[5], p.padded_m)
               ? VELRI_OK
               : VELRI_ERR_INVALID;
}

static velri_status vtq_trellis_validate_bind(const velri_ext_bind_check_ctx *ctx) {
    vtq_trellis_op_params p;
    if (!ctx || !ctx->op || !vtq_read_custom_params(ctx->op, &p, sizeof(p))) {
        return VELRI_ERR_INVALID;
    }
    return vtq_trellis_validate_bind_common(ctx, 4U, 5U, (uint32_t)ctx->op->outputs[0].dims[1],
                                            p.padded_m, p.padded_k);
}

#if VELRI_VTQ_HAS_HOST_EXT
static void vtq_trellis_host_exec(const velri_ext_host_exec_ctx *ctx, size_t worker_id,
                                  size_t num_workers) {
    if (!ctx || !ctx->op || num_workers == 0U || worker_id >= num_workers) {
        return;
    }
    const velri_resolved_op *op = ctx->op;
    vtq_trellis_op_params p;
    if (!vtq_read_custom_params(op, &p, sizeof(p))) {
        return;
    }
    const int32_t *slices = (const int32_t *)ctx->inputs[4];
    const vtq_trellis_codec_entry *codecs = (const vtq_trellis_codec_entry *)ctx->inputs[5];
    uint32_t num_slices = (uint32_t)op->inputs[4].dims[0];
    uint32_t slice_cols = (uint32_t)op->inputs[4].dims[1];
    uint32_t orig_m = (uint32_t)op->outputs[0].dims[1];
    uint32_t total_bg = 0U;
    for (uint32_t s = 0U; s < num_slices; ++s) {
        int32_t r0 = slices[(size_t)s * slice_cols + 0U];
        int32_t r1 = slices[(size_t)s * slice_cols + 1U];
        if (r0 < 0 || r1 <= r0) {
            return;
        }
        if ((uint32_t)r0 >= orig_m) {
            break;
        }
        uint32_t span = (uint32_t)(r1 - r0);
        total_bg += vtq_div_ceil_u32(span, VTQ_TRELLIS_SUPER_ROWS);
    }

    uint32_t bg0 = (uint32_t)(((uint64_t)total_bg * (uint64_t)worker_id) / (uint64_t)num_workers);
    uint32_t bg1 =
        (uint32_t)(((uint64_t)total_bg * (uint64_t)(worker_id + 1U)) / (uint64_t)num_workers);
    if (bg0 >= bg1) {
        return;
    }

    const float *x = (const float *)ctx->inputs[0];
    const uint8_t *w_data = (const uint8_t *)ctx->inputs[1];
    const float *bias = op->input_present[2] ? (const float *)ctx->inputs[2] : nullptr;
    const void *d_row = ctx->inputs[3];
    bool dr_f16 = (op->inputs[3].dtype == VELRI_DTYPE_F16);
    float *y = (float *)ctx->outputs[0];
    uint32_t xs = (uint32_t)op->inputs[0].strides[0];
    uint32_t x_cols = (uint32_t)op->inputs[0].dims[1];
    uint32_t ys = (uint32_t)op->outputs[0].strides[0];

    vtq_trellis_linear_host(x, xs, x_cols, w_data, bias, d_row, dr_f16, slices, num_slices,
                            slice_cols, codecs, y, ys, ctx->active_rows, orig_m, p.padded_k, bg0,
                            bg1, ctx->host_isa_mask);
}
#endif /* VELRI_VTQ_HAS_HOST_EXT */

#if VELRI_VTQ_HAS_SPIRV_EXT
static const velri_ext_spirv_shader k_vtq_trellis_shaders[4] = {
    {
        .entry_name = "main",
        .spirv_words = spv_vtq_trellis_linear_f32,
        .spirv_bytes = spv_vtq_trellis_linear_f32_bytes,
        .req_caps = VELRI_EXT_SPIRV_CAP_FP16_INT8,
    },
    {
        .entry_name = "main",
        .spirv_words = spv_vtq_trellis_prefill_coopmat_f16,
        .spirv_bytes = spv_vtq_trellis_prefill_coopmat_f16_bytes,
        .req_caps = VELRI_EXT_SPIRV_CAP_FP16_INT8 | VELRI_EXT_SPIRV_CAP_COOPMAT_F16,
    },
    {
        .entry_name = "main",
        .spirv_words = spv_vtq_trellis_linear_sg32_f32,
        .spirv_bytes = spv_vtq_trellis_linear_sg32_f32_bytes,
        .req_caps = VELRI_EXT_SPIRV_CAP_FP16_INT8 | VELRI_EXT_SPIRV_CAP_SUBGROUP_32,
    },
    {
        .entry_name = "main",
        .spirv_words = spv_vtq_trellis_splitk_reduce_f32,
        .spirv_bytes = spv_vtq_trellis_splitk_reduce_f32_bytes,
        .req_caps = VELRI_EXT_SPIRV_CAP_FP16_INT8,
    },
};

static uint32_t vtq_trellis_choose_split_k(uint32_t rows, uint32_t orig_m, uint32_t padded_k,
                                           size_t max_scratch, uint32_t max_gz) {
    if (rows == 0U || rows > 4U || orig_m == 0U || max_scratch == 0U || max_gz < 2U) {
        return 1U;
    }
    const uint32_t n_bands = vtq_div_ceil_u32(orig_m, VTQ_TRELLIS_SUPER_ROWS);
    const uint32_t nsb = padded_k / VTQ_TRELLIS_TILE_COLS;
    if (n_bands >= 600U || nsb < 4U) {
        return 1U;
    }
    uint32_t target = vtq_div_ceil_u32(896U, n_bands);
    uint32_t sk = 1U;
    while (sk < target && sk < 8U) sk <<= 1U;
    uint32_t max_by_k = nsb;
    if (sk > max_by_k) {
        sk = 1U;
        while ((sk << 1U) <= max_by_k && sk < 8U) sk <<= 1U;
    }
    if (sk > max_gz) sk = max_gz;
    while (sk >= 2U) {
        uint64_t bytes = (uint64_t)sk * (uint64_t)rows * (uint64_t)orig_m * sizeof(float);
        if (bytes <= (uint64_t)max_scratch) {
            return sk;
        }
        sk >>= 1U;
    }
    return 1U;
}

static bool vtq_trellis_prefill_coopmat_eligible(uint32_t rows, uint32_t orig_m,
                                                 const velri_ext_spirv_caps *caps) {
    return rows >= 16U && (caps->caps_mask & VELRI_EXT_SPIRV_CAP_COOPMAT_F16) != 0U &&
           vtq_div_ceil_u32(orig_m, VTQ_TRELLIS_PREFILL_BN_VAL) <= caps->max_wg_count[0] &&
           vtq_div_ceil_u32(rows, VTQ_TRELLIS_PREFILL_BM_VAL) <= caps->max_wg_count[1];
}

static void vtq_fill_spv_stage(velri_ext_spirv_stage *stage, uint32_t shader_idx, uint32_t gx,
                               uint32_t gy, uint32_t gz, const void *pc, size_t pc_size) {
    stage->shader_index = shader_idx;
    stage->gx = gx;
    stage->gy = gy;
    stage->gz = gz;
    stage->push_const_size = (uint32_t)pc_size;
    memcpy(stage->push_const, pc, pc_size);
}

static velri_status vtq_trellis_spirv_query(const velri_resolved_op *op,
                                            const velri_ext_spirv_caps *caps,
                                            size_t *out_scratch_bytes, uint32_t *out_builtin_mask,
                                            void *user_data) {
    (void)user_data;
    *out_scratch_bytes = 0U;
    *out_builtin_mask = 0U;
    if (caps->max_push_const_bytes < sizeof(vtq_spv_linear_args)) return VELRI_ERR_UNSUPPORTED;
    vtq_trellis_op_params p;
    if (!vtq_read_custom_params(op, &p, sizeof(p))) return VELRI_ERR_INVALID;
    uint32_t rows = (uint32_t)op->outputs[0].dims[0];
    uint32_t orig_m = (uint32_t)op->outputs[0].dims[1];
    if (vtq_div_ceil_u32(orig_m, VTQ_TRELLIS_SUPER_ROWS) > caps->max_wg_count[0] ||
        vtq_div_ceil_u32(rows, 4U) > caps->max_wg_count[1]) {
        return VELRI_ERR_OVERFLOW;
    }
    if ((caps->caps_mask & VELRI_EXT_SPIRV_CAP_SUBGROUP_32) != 0U && caps->max_scratch_bytes > 0U) {
        uint32_t sk = vtq_trellis_choose_split_k(1U, orig_m, p.padded_k, caps->max_scratch_bytes,
                                                 caps->max_wg_count[2]);
        if (sk >= 2U) {
            *out_scratch_bytes = (size_t)sk * (size_t)orig_m * sizeof(float);
        }
    }
    return VELRI_OK;
}

static velri_status vtq_trellis_spirv_encode(
    const velri_ext_spirv_encode_ctx *ctx, velri_ext_spirv_stage out_stages[VELRI_EXT_SPIRV_MAX_STAGES],
    uint32_t *out_num_stages, size_t *out_scratch_used_bytes) {
    const velri_resolved_op *op = ctx->op;
    vtq_trellis_op_params p;
    if (!vtq_read_custom_params(op, &p, sizeof(p))) return VELRI_ERR_INVALID;
    uint32_t rows = ctx->active_rows;
    uint32_t orig_m = (uint32_t)op->outputs[0].dims[1];
    uint32_t x_cols = (uint32_t)op->inputs[0].dims[1];
    uint32_t xs = (uint32_t)op->inputs[0].strides[0];
    uint32_t ys = (uint32_t)op->outputs[0].strides[0];
    bool has_bias = op->input_present[2];
    bool dr_f16 = (op->inputs[3].dtype == VELRI_DTYPE_F16);
    uint32_t base_flags = (has_bias ? 1U : 0U) | (dr_f16 ? 2U : 0U);

    vtq_spv_linear_args targs = {
        .x = ctx->input_bda[0],
        .w_data = ctx->input_bda[1],
        .bias = has_bias ? ctx->input_bda[2] : 0ULL,
        .d_row = ctx->input_bda[3],
        .slices = ctx->input_bda[4],
        .codecs = ctx->input_bda[5],
        .y = ctx->output_bda[0],
        .rows = rows,
        .orig_m = orig_m,
        .padded_m = p.padded_m,
        .x_cols = x_cols,
        .padded_k = p.padded_k,
        .x_stride = xs,
        .y_stride = ys,
        .num_slices = (uint32_t)op->inputs[4].dims[0],
        .slice_cols = (uint32_t)op->inputs[4].dims[1],
        .flags = base_flags,
    };
    if (vtq_trellis_prefill_coopmat_eligible(rows, orig_m, &ctx->caps)) {
        vtq_fill_spv_stage(&out_stages[0], 1U, vtq_div_ceil_u32(orig_m, VTQ_TRELLIS_PREFILL_BN_VAL),
                           vtq_div_ceil_u32(rows, VTQ_TRELLIS_PREFILL_BM_VAL), 1U, &targs,
                           sizeof(targs));
        *out_num_stages = 1U;
        *out_scratch_used_bytes = 0U;
        return VELRI_OK;
    }
    if (rows == 1U && (ctx->caps.caps_mask & VELRI_EXT_SPIRV_CAP_SUBGROUP_32) != 0U) {
        uint32_t n_bands = vtq_div_ceil_u32(orig_m, VTQ_TRELLIS_SUPER_ROWS);
        uint32_t sk = ctx->allow_scratch
                          ? vtq_trellis_choose_split_k(1U, orig_m, p.padded_k, ctx->scratch_bytes,
                                                       ctx->caps.max_wg_count[2])
                          : 1U;
        if (sk >= 2U && ctx->scratch_bda != 0ULL &&
            vtq_div_ceil_u32(orig_m, 256U) <= ctx->caps.max_wg_count[0]) {
            size_t sk_bytes = (size_t)sk * (size_t)orig_m * sizeof(float);
            targs.y = ctx->scratch_bda;
            targs.flags = base_flags | (sk << 8U);
            vtq_fill_spv_stage(&out_stages[0], 2U, n_bands, 1U, sk, &targs, sizeof(targs));
            vtq_spv_splitk_reduce_args rargs = {
                .partials = ctx->scratch_bda,
                .bias = has_bias ? ctx->input_bda[2] : 0ULL,
                .d_row = ctx->input_bda[3],
                .y = ctx->output_bda[0],
                .rows = 1U,
                .orig_m = orig_m,
                .y_stride = ys,
                .split_k = sk,
                .flags = base_flags,
                .pad = 0U,
            };
            vtq_fill_spv_stage(&out_stages[1], 3U, vtq_div_ceil_u32(orig_m, 256U), 1U, 1U,
                               &rargs, sizeof(rargs));
            *out_num_stages = 2U;
            *out_scratch_used_bytes = sk_bytes;
            return VELRI_OK;
        }
        vtq_fill_spv_stage(&out_stages[0], 2U, n_bands, 1U, 1U, &targs, sizeof(targs));
        *out_num_stages = 1U;
        *out_scratch_used_bytes = 0U;
        return VELRI_OK;
    }
    vtq_fill_spv_stage(&out_stages[0], 0U, vtq_div_ceil_u32(orig_m, VTQ_TRELLIS_SUPER_ROWS),
                       vtq_div_ceil_u32(rows, 4U), 1U, &targs, sizeof(targs));
    *out_num_stages = 1U;
    *out_scratch_used_bytes = 0U;
    return VELRI_OK;
}
#endif /* VELRI_VTQ_HAS_SPIRV */

static const velri_ext_op_desc k_vtq_trellis_ext_op = {
    .name = VELRI_VTQ_TRELLIS_EXT_OP_NAME,
    .user_data = nullptr,
    .flags = VELRI_EXT_OP_FLAG_DYNAMIC_SEQ,
    /* Enforce inputs 1 (w_data), 4 (slices), 5 (codecs) are immutable WEIGHT storages. */
    .weight_storage_mask = (1U << 1U) | (1U << 4U) | (1U << 5U),
    /* Snapshot small metadata inputs 4 (slices) & 5 (codecs) on non-host devices for safe cross-validation. */
    .validate_bind_mask = (1U << 4U) | (1U << 5U),
    .validate_op = vtq_trellis_validate_op,
    .validate_bind = vtq_trellis_validate_bind,
};

#if VELRI_VTQ_HAS_HOST_EXT
static const velri_ext_host_provider_v1 k_vtq_trellis_host_provider = {
    .query = nullptr,
    .exec = vtq_trellis_host_exec,
};
#endif

#if VELRI_VTQ_HAS_SPIRV_EXT
static const velri_ext_spirv_provider_v1 k_vtq_trellis_spirv_provider = {
    .shaders = k_vtq_trellis_shaders,
    .num_shaders = 4U,
    .query = vtq_trellis_spirv_query,
    .encode = vtq_trellis_spirv_encode,
};
#endif

#if __has_include(<velri_lib/backend_vulkan_ext.h>)
const velri_ext_spirv_provider_v1 *velri_vtq_trellis_spirv_provider(void) {
#if VELRI_VTQ_HAS_SPIRV_EXT
    return &k_vtq_trellis_spirv_provider;
#else
    return nullptr;
#endif
}
#endif

static velri_status vtq_register_ext_op_providers(velri_context *vl_ctx,
                                                  const velri_ext_op_desc *desc,
                                                  const void *host_prov, size_t host_size,
                                                  const void *spv_prov, size_t spv_size,
                                                  velri_ext_op_id *out_id) {
    (void)host_prov;
    (void)host_size;
    (void)spv_prov;
    (void)spv_size;
    velri_ext_op_id id = VELRI_EXT_OP_INVALID_ID;
    velri_status st = velri_context_register_ext_op(vl_ctx, desc, &id);
    if (st != VELRI_OK) return st;
#if VELRI_VTQ_HAS_HOST_EXT
    if (host_prov) {
        st = velri_context_register_ext_op_provider(vl_ctx, id, VELRI_EXT_ABI_HOST_V1, host_prov,
                                                    host_size);
    }
#endif
#if VELRI_VTQ_HAS_SPIRV_EXT
    if (st == VELRI_OK && spv_prov) {
        st = velri_context_register_ext_op_provider(vl_ctx, id, VELRI_EXT_ABI_SPIRV_BDA_V1,
                                                    spv_prov, spv_size);
    }
#endif
    if (st == VELRI_OK && out_id) *out_id = id;
    return st;
}

velri_status velri_vtq_register_ext_ops(velri_context *vl_ctx, velri_ext_op_id *out_trellis_id) {
#if VELRI_VTQ_HAS_HOST_EXT
    const void *host = &k_vtq_trellis_host_provider;
    const size_t host_sz = sizeof(k_vtq_trellis_host_provider);
#else
    const void *host = nullptr;
    const size_t host_sz = 0U;
#endif
#if VELRI_VTQ_HAS_SPIRV_EXT
    const void *spv = &k_vtq_trellis_spirv_provider;
    const size_t spv_sz = sizeof(k_vtq_trellis_spirv_provider);
#else
    const void *spv = nullptr;
    const size_t spv_sz = 0U;
#endif
    return vtq_register_ext_op_providers(vl_ctx, &k_vtq_trellis_ext_op, host, host_sz, spv, spv_sz,
                                         out_trellis_id);
}

/* ---- Trellis Gather External Operation (`vtq.trellis_gather_16x256`) ---- */

static velri_status vtq_trellis_gather_validate_op(const velri_resolved_op *op, void *user_data) {
    (void)user_data;
    vtq_trellis_gather_params p;
    if (!vtq_read_custom_params(op, &p, sizeof(p)) || op->num_inputs != 5U ||
        op->num_outputs != 1U || !op->input_present[0] || !op->input_present[1] ||
        !op->input_present[2] || !op->input_present[3] || !op->input_present[4]) {
        return VELRI_ERR_INVALID;
    }
    const velri_tensor_view *ids = &op->inputs[0];
    const velri_tensor_view *y = &op->outputs[0];

    if (ids->rank != 1U || ids->dtype != VELRI_DTYPE_I32 || ids->dims[0] == 0U ||
        ids->dims[0] > UINT32_MAX || ids->strides[0] != 1U) {
        return VELRI_ERR_INVALID;
    }
    if (y->rank != 2U || y->dtype != VELRI_DTYPE_F32 || y->dims[0] != ids->dims[0] ||
        y->dims[1] != (size_t)p.padded_k || y->strides[1] != 1U || y->strides[0] < y->dims[1] ||
        y->strides[0] > UINT32_MAX) {
        return VELRI_ERR_INVALID;
    }
    if (p.orig_m == 0U || p.padded_m == 0U || p.orig_m > p.padded_m ||
        p.padded_k < VTQ_TRELLIS_TILE_COLS || (p.padded_k % VTQ_TRELLIS_TILE_COLS) != 0U) {
        return VELRI_ERR_INVALID;
    }
    return vtq_trellis_validate_meta_views(&op->inputs[1], &op->inputs[2], &op->inputs[3],
                                           &op->inputs[4], p.padded_m)
               ? VELRI_OK
               : VELRI_ERR_INVALID;
}

static velri_status vtq_trellis_gather_validate_bind(const velri_ext_bind_check_ctx *ctx) {
    vtq_trellis_gather_params p;
    if (!ctx || !ctx->op || !vtq_read_custom_params(ctx->op, &p, sizeof(p))) {
        return VELRI_ERR_INVALID;
    }
    return vtq_trellis_validate_bind_common(ctx, 3U, 4U, p.orig_m, p.padded_m, p.padded_k);
}

#if VELRI_VTQ_HAS_HOST_EXT
static void vtq_trellis_gather_host_exec(const velri_ext_host_exec_ctx *ctx, size_t worker_id,
                                         size_t num_workers) {
    if (!ctx || !ctx->op || num_workers == 0U || worker_id >= num_workers) {
        return;
    }
    vtq_trellis_gather_params p;
    if (!vtq_read_custom_params(ctx->op, &p, sizeof(p))) {
        return;
    }
    uint32_t t0 =
        (uint32_t)(((uint64_t)ctx->active_rows * (uint64_t)worker_id) / (uint64_t)num_workers);
    uint32_t t1 = (uint32_t)(((uint64_t)ctx->active_rows * (uint64_t)(worker_id + 1U)) /
                             (uint64_t)num_workers);
    if (t0 >= t1) {
        return;
    }
    vtq_trellis_gather_host_f32(
        (const int32_t *)ctx->inputs[0], (const uint8_t *)ctx->inputs[1], ctx->inputs[2],
        ctx->op->inputs[2].dtype == VELRI_DTYPE_F16, (const int32_t *)ctx->inputs[3],
        (uint32_t)ctx->op->inputs[3].dims[0], (uint32_t)ctx->op->inputs[3].dims[1],
        (const vtq_trellis_codec_entry *)ctx->inputs[4], (float *)ctx->outputs[0],
        (uint32_t)ctx->op->outputs[0].strides[0], p.orig_m, p.padded_k, t0, t1);
}
#endif /* VELRI_VTQ_HAS_HOST_EXT */

#if VELRI_VTQ_HAS_SPIRV_EXT
static const velri_ext_spirv_shader k_vtq_trellis_gather_shaders[1] = {
    {
        .entry_name = "main",
        .spirv_words = spv_vtq_trellis_gather_f32,
        .spirv_bytes = spv_vtq_trellis_gather_f32_bytes,
        .req_caps = VELRI_EXT_SPIRV_CAP_FP16_INT8,
    },
};

static velri_status vtq_trellis_gather_spirv_query(const velri_resolved_op *op,
                                                   const velri_ext_spirv_caps *caps,
                                                   size_t *out_scratch_bytes,
                                                   uint32_t *out_builtin_mask, void *user_data) {
    (void)user_data;
    *out_scratch_bytes = 0U;
    *out_builtin_mask = 0U;
    if (caps->max_push_const_bytes < sizeof(vtq_spv_gather_args)) return VELRI_ERR_UNSUPPORTED;
    vtq_trellis_gather_params p;
    if (!vtq_read_custom_params(op, &p, sizeof(p))) return VELRI_ERR_INVALID;
    uint32_t rows = (uint32_t)op->outputs[0].dims[0];
    uint32_t nsb = p.padded_k / VTQ_TRELLIS_TILE_COLS;
    if (nsb > caps->max_wg_count[0] || rows > caps->max_wg_count[1]) return VELRI_ERR_OVERFLOW;
    return VELRI_OK;
}

static velri_status vtq_trellis_gather_spirv_encode(
    const velri_ext_spirv_encode_ctx *ctx,
    velri_ext_spirv_stage out_stages[VELRI_EXT_SPIRV_MAX_STAGES], uint32_t *out_num_stages,
    size_t *out_scratch_used_bytes) {
    const velri_resolved_op *op = ctx->op;
    vtq_trellis_gather_params p;
    if (!vtq_read_custom_params(op, &p, sizeof(p))) return VELRI_ERR_INVALID;
    uint32_t nsb = p.padded_k / VTQ_TRELLIS_TILE_COLS;
    vtq_spv_gather_args gargs = {
        .ids = ctx->input_bda[0],
        .w_data = ctx->input_bda[1],
        .d_row = ctx->input_bda[2],
        .slices = ctx->input_bda[3],
        .codecs = ctx->input_bda[4],
        .y = ctx->output_bda[0],
        .rows = ctx->active_rows,
        .orig_m = p.orig_m,
        .padded_k = p.padded_k,
        .y_stride = (uint32_t)op->outputs[0].strides[0],
        .num_slices = (uint32_t)op->inputs[3].dims[0],
        .slice_cols = (uint32_t)op->inputs[3].dims[1],
        .d_row_is_f16 = (op->inputs[2].dtype == VELRI_DTYPE_F16) ? 1U : 0U,
        .pad = 0U,
    };
    vtq_fill_spv_stage(&out_stages[0], 0U, nsb, ctx->active_rows, 1U, &gargs, sizeof(gargs));
    *out_num_stages = 1U;
    *out_scratch_used_bytes = 0U;
    return VELRI_OK;
}
#endif /* VELRI_VTQ_HAS_SPIRV */

static const velri_ext_op_desc k_vtq_trellis_gather_ext_op = {
    .name = VELRI_VTQ_TRELLIS_GATHER_EXT_OP_NAME,
    .user_data = nullptr,
    .flags = VELRI_EXT_OP_FLAG_DYNAMIC_SEQ,
    .weight_storage_mask = (1U << 1U) | (1U << 3U) | (1U << 4U),
    .validate_bind_mask = (1U << 3U) | (1U << 4U),
    .validate_op = vtq_trellis_gather_validate_op,
    .validate_bind = vtq_trellis_gather_validate_bind,
};

#if VELRI_VTQ_HAS_HOST_EXT
static const velri_ext_host_provider_v1 k_vtq_trellis_gather_host_provider = {
    .query = nullptr,
    .exec = vtq_trellis_gather_host_exec,
};
#endif

#if VELRI_VTQ_HAS_SPIRV_EXT
static const velri_ext_spirv_provider_v1 k_vtq_trellis_gather_spirv_provider = {
    .shaders = k_vtq_trellis_gather_shaders,
    .num_shaders = 1U,
    .query = vtq_trellis_gather_spirv_query,
    .encode = vtq_trellis_gather_spirv_encode,
};
#endif

velri_status velri_vtq_register_gather_ext_op(velri_context *vl_ctx,
                                              velri_ext_op_id *out_gather_id) {
#if VELRI_VTQ_HAS_HOST_EXT
    const void *host = &k_vtq_trellis_gather_host_provider;
    const size_t host_sz = sizeof(k_vtq_trellis_gather_host_provider);
#else
    const void *host = nullptr;
    const size_t host_sz = 0U;
#endif
#if VELRI_VTQ_HAS_SPIRV_EXT
    const void *spv = &k_vtq_trellis_gather_spirv_provider;
    const size_t spv_sz = sizeof(k_vtq_trellis_gather_spirv_provider);
#else
    const void *spv = nullptr;
    const size_t spv_sz = 0U;
#endif
    return vtq_register_ext_op_providers(vl_ctx, &k_vtq_trellis_gather_ext_op, host, host_sz, spv,
                                         spv_sz, out_gather_id);
}

/* ---- Packed Routed MoE External Operation (`vtq.moe_trellis_16x256`) ---- */

static velri_status vtq_trellis_moe_validate_op(const velri_resolved_op *op, void *user_data) {
    (void)user_data;
    vtq_trellis_moe_params p;
    if (!vtq_read_custom_params(op, &p, sizeof(p)) || op->num_inputs != 6U ||
        op->num_outputs != 1U || !op->input_present[0] || !op->input_present[1] ||
        !op->input_present[3] || !op->input_present[4] || !op->input_present[5]) {
        return VELRI_ERR_INVALID;
    }
    const bool reduce_sum = (p.flags & VTQ_MOE_FLAG_REDUCE_SUM) != 0U;
    if (reduce_sum && !op->input_present[2]) {
        return VELRI_ERR_INVALID;
    }
    if (p.num_experts == 0U || p.orig_m == 0U || p.padded_m == 0U || p.orig_m > p.padded_m ||
        p.padded_k < VTQ_TRELLIS_TILE_COLS || (p.padded_k % VTQ_TRELLIS_TILE_COLS) != 0U ||
        p.rot_kind > (uint32_t)VTQ_ROT_INNER_DCT) {
        return VELRI_ERR_INVALID;
    }
    if (p.rot_kind == (uint32_t)VTQ_ROT_BLOCK_FWHT) {
        uint32_t bs = p.rot_block_size;
        if ((bs != 16U && bs != 32U && bs != 64U && bs != 128U && bs != 256U) ||
            (p.padded_k % bs) != 0U) {
            return VELRI_ERR_INVALID;
        }
    }

    const velri_tensor_view *x = &op->inputs[0];
    const velri_tensor_view *ids = &op->inputs[1];
    const velri_tensor_view *w_data = &op->inputs[3];
    const velri_tensor_view *w_meta = &op->inputs[4];
    const velri_tensor_view *cb = &op->inputs[5];
    const velri_tensor_view *y = &op->outputs[0];

    if (ids->rank != 2U || ids->dtype != VELRI_DTYPE_I32 || ids->dims[0] == 0U ||
        ids->dims[1] == 0U || ids->strides[1] != 1U || ids->strides[0] < ids->dims[1] ||
        ids->dims[0] > UINT32_MAX || ids->dims[1] > UINT32_MAX || ids->strides[0] > UINT32_MAX) {
        return VELRI_ERR_INVALID;
    }
    const size_t t_dim = ids->dims[0];
    const size_t r_dim = ids->dims[1];

    if (x->dtype != VELRI_DTYPE_F32) {
        return VELRI_ERR_INVALID;
    }
    if (x->rank == 2U) {
        if (x->dims[0] != t_dim || x->dims[1] == 0U || x->dims[1] > (size_t)p.padded_k ||
            x->strides[1] != 1U || x->strides[0] < x->dims[1] || x->strides[0] > UINT32_MAX) {
            return VELRI_ERR_INVALID;
        }
    } else if (x->rank == 3U) {
        if (x->dims[0] != t_dim || x->dims[1] != r_dim || x->dims[2] == 0U ||
            x->dims[2] > (size_t)p.padded_k || x->strides[2] != 1U ||
            x->strides[1] < x->dims[2] || x->strides[1] > UINT32_MAX ||
            x->strides[0] < x->dims[1] * x->strides[1] || x->strides[0] > UINT32_MAX) {
            return VELRI_ERR_INVALID;
        }
    } else {
        return VELRI_ERR_INVALID;
    }

    if (op->input_present[2]) {
        const velri_tensor_view *wt = &op->inputs[2];
        if (wt->rank != 2U || wt->dtype != VELRI_DTYPE_F32 || wt->dims[0] != t_dim ||
            wt->dims[1] != r_dim || wt->strides[1] != 1U || wt->strides[0] < r_dim ||
            wt->strides[0] > UINT32_MAX) {
            return VELRI_ERR_INVALID;
        }
    }

    if (y->dtype != VELRI_DTYPE_F32) {
        return VELRI_ERR_INVALID;
    }
    if (reduce_sum) {
        if (y->rank != 2U || y->dims[0] != t_dim || y->dims[1] != (size_t)p.orig_m ||
            y->strides[1] != 1U || y->strides[0] < y->dims[1] || y->strides[0] > UINT32_MAX) {
            return VELRI_ERR_INVALID;
        }
    } else {
        if (y->rank != 3U || y->dims[0] != t_dim || y->dims[1] != r_dim ||
            y->dims[2] != (size_t)p.orig_m || y->strides[2] != 1U ||
            y->strides[1] < y->dims[2] || y->strides[1] > UINT32_MAX ||
            y->strides[0] < y->dims[1] * y->strides[1] || y->strides[0] > UINT32_MAX) {
            return VELRI_ERR_INVALID;
        }
    }

    if (w_data->rank != 1U || w_data->dtype != VELRI_DTYPE_U8 || w_data->dims[0] == 0U ||
        w_data->strides[0] != 1U || w_data->byte_offset != 0U) {
        return VELRI_ERR_INVALID;
    }
    if (w_meta->rank != 1U || w_meta->dtype != VELRI_DTYPE_U8 ||
        w_meta->dims[0] < (size_t)VTQ_MOE_META_HDR_BYTES_VAL || w_meta->strides[0] != 1U ||
        w_meta->byte_offset != 0U) {
        return VELRI_ERR_INVALID;
    }
    if (cb->rank != 1U || cb->dtype != VELRI_DTYPE_U8 || cb->strides[0] != 1U ||
        cb->byte_offset != 0U || cb->dims[0] < sizeof(vtq_trellis_codec_entry) ||
        (cb->dims[0] % sizeof(vtq_trellis_codec_entry)) != 0U ||
        cb->dims[0] / sizeof(vtq_trellis_codec_entry) > VTQ_TRELLIS_MAX_CODECS) {
        return VELRI_ERR_INVALID;
    }
    return VELRI_OK;
}

static bool vtq_moe_slices_basic_valid(const int32_t *slices, uint32_t num_slices,
                                       uint32_t slice_cols, uint32_t orig_m, uint32_t padded_m,
                                       uint32_t data_bytes, uint32_t num_codecs) {
    if (!slices || num_slices == 0U || (slice_cols != 5U && slice_cols != 7U) || orig_m == 0U ||
        orig_m > padded_m || data_bytes == 0U || num_codecs == 0U) {
        return false;
    }
    uint32_t expected_r = 0U;
    for (uint32_t s = 0U; s < num_slices; ++s) {
        const int32_t *row = slices + (size_t)s * (size_t)slice_cols;
        int32_t r0 = row[0];
        int32_t r1 = row[1];
        int32_t fi = row[2];
        int32_t off = row[3];
        if (r0 < 0 || r1 <= r0 || (uint32_t)r0 != expected_r || (uint32_t)r1 > padded_m ||
            fi < 0 || (uint32_t)fi >= num_codecs || off < 0 ||
            (uint32_t)off >= data_bytes) {
            return false;
        }
        expected_r = (uint32_t)r1;
    }
    return expected_r >= orig_m;
}

static velri_status vtq_trellis_moe_validate_bind(const velri_ext_bind_check_ctx *ctx) {
    vtq_trellis_moe_params p;
    if (!ctx || !ctx->op || !vtq_read_custom_params(ctx->op, &p, sizeof(p))) {
        return VELRI_ERR_INVALID;
    }
    const size_t cb_expected_bytes = ctx->op->inputs[5].dims[0];
    const uint32_t num_codecs = (uint32_t)(cb_expected_bytes / sizeof(vtq_trellis_codec_entry));
    if (ctx->host_ptrs[5]) {
        if (ctx->byte_sizes[5] < cb_expected_bytes ||
            ((uintptr_t)ctx->host_ptrs[5] % alignof(vtq_trellis_codec_entry)) != 0U) {
            return VELRI_ERR_INVALID;
        }
        if (ctx->binding_input_idx == 5U) {
            for (uint32_t i = 0U; i < num_codecs; ++i) {
                vtq_trellis_codec_entry entry;
                memcpy(&entry, (const uint8_t *)ctx->host_ptrs[5] + (size_t)i * sizeof(entry),
                       sizeof(entry));
                if (!vtq_trellis_codec_valid(&entry)) return VELRI_ERR_INVALID;
            }
        }
    }
    if ((ctx->binding_input_idx == 4U || (ctx->binding_input_idx == 5U && ctx->host_ptrs[4])) &&
        ctx->host_ptrs[4]) {
        const size_t meta_bytes = ctx->op->inputs[4].dims[0];
        if (ctx->byte_sizes[4] < meta_bytes || meta_bytes < sizeof(vtq_moe_meta_header) ||
            ((uintptr_t)ctx->host_ptrs[4] % alignof(vtq_moe_expert_desc)) != 0U) {
            return VELRI_ERR_INVALID;
        }
        const uint8_t *base = (const uint8_t *)ctx->host_ptrs[4];
        vtq_moe_meta_header hdr;
        memcpy(&hdr, base, sizeof(hdr));
        if (hdr.magic != VTQ_MOE_META_MAGIC_VAL || hdr.num_experts != p.num_experts ||
            hdr.padded_m != p.padded_m || hdr.padded_k != p.padded_k ||
            hdr.rot_kind != p.rot_kind || hdr.rot_block_size != p.rot_block_size ||
            (hdr.slice_cols != 5U && hdr.slice_cols != 7U) ||
            (size_t)hdr.total_meta_bytes != meta_bytes ||
            hdr.total_data_bytes != (uint64_t)ctx->op->inputs[3].dims[0]) {
            return VELRI_ERR_INVALID;
        }
        const bool d_row_f16 = (hdr.flags & VTQ_MOE_FLAG_D_ROW_F16) != 0U;
        const bool has_suh = (hdr.flags & VTQ_MOE_FLAG_HAS_SUH) != 0U;
        const bool suh_f16 = (hdr.flags & VTQ_MOE_FLAG_SUH_F16) != 0U;
        if (((p.flags & VTQ_MOE_FLAG_D_ROW_F16) != 0U) != d_row_f16 ||
            ((p.flags & VTQ_MOE_FLAG_HAS_SUH) != 0U) != has_suh ||
            ((p.flags & VTQ_MOE_FLAG_SUH_F16) != 0U) != suh_f16) {
            return VELRI_ERR_INVALID;
        }
        if ((hdr.descs_byte_off & 15U) != 0U || (hdr.slices_byte_off & 15U) != 0U ||
            (hdr.d_row_byte_off & 15U) != 0U || (has_suh && (hdr.suh_byte_off & 15U) != 0U)) {
            return VELRI_ERR_INVALID;
        }
        if ((size_t)hdr.descs_byte_off > meta_bytes || (size_t)hdr.slices_byte_off > meta_bytes ||
            (size_t)hdr.d_row_byte_off > meta_bytes ||
            (has_suh && (size_t)hdr.suh_byte_off > meta_bytes)) {
            return VELRI_ERR_INVALID;
        }
        if ((size_t)hdr.num_experts >
            (meta_bytes - (size_t)hdr.descs_byte_off) / sizeof(vtq_moe_expert_desc)) {
            return VELRI_ERR_INVALID;
        }
        const size_t slice_row_bytes = (size_t)hdr.slice_cols * sizeof(int32_t);
        if ((size_t)hdr.total_slices >
            (meta_bytes - (size_t)hdr.slices_byte_off) / slice_row_bytes) {
            return VELRI_ERR_INVALID;
        }
        const size_t dr_elem = d_row_f16 ? 2U : 4U;
        if (hdr.padded_m == 0U ||
            (size_t)hdr.num_experts >
                (meta_bytes - (size_t)hdr.d_row_byte_off) / dr_elem / (size_t)hdr.padded_m) {
            return VELRI_ERR_INVALID;
        }
        if (has_suh) {
            const size_t suh_elem = suh_f16 ? 2U : 4U;
            if (hdr.padded_k == 0U ||
                (size_t)hdr.num_experts >
                    (meta_bytes - (size_t)hdr.suh_byte_off) / suh_elem / (size_t)hdr.padded_k) {
                return VELRI_ERR_INVALID;
            }
        }
        const int32_t *all_slices = (const int32_t *)(base + hdr.slices_byte_off);
        const vtq_trellis_codec_entry *cb = (const vtq_trellis_codec_entry *)ctx->host_ptrs[5];
        for (uint32_t e = 0U; e < hdr.num_experts; ++e) {
            vtq_moe_expert_desc ed;
            memcpy(&ed, base + hdr.descs_byte_off + (size_t)e * sizeof(ed), sizeof(ed));
            if ((ed.data_byte_off & 15ULL) != 0ULL || ed.data_bytes == 0U ||
                ed.data_byte_off > hdr.total_data_bytes ||
                (uint64_t)ed.data_bytes > hdr.total_data_bytes - ed.data_byte_off ||
                ed.num_slices == 0U || ed.slice_off > hdr.total_slices ||
                ed.num_slices > hdr.total_slices - ed.slice_off ||
                (uint64_t)ed.d_row_off + (uint64_t)hdr.padded_m >
                    (uint64_t)hdr.num_experts * (uint64_t)hdr.padded_m ||
                (has_suh && (uint64_t)ed.suh_off + (uint64_t)hdr.padded_k >
                                (uint64_t)hdr.num_experts * (uint64_t)hdr.padded_k)) {
                return VELRI_ERR_INVALID;
            }
            const int32_t *exp_slices = all_slices + (size_t)ed.slice_off * (size_t)hdr.slice_cols;
            if (cb) {
                if (!vtq_trellis_slices_valid(exp_slices, ed.num_slices, hdr.slice_cols, p.orig_m,
                                              p.padded_m, p.padded_k, ed.data_bytes, cb, num_codecs,
                                              nullptr)) {
                    return VELRI_ERR_INVALID;
                }
            } else if (!vtq_moe_slices_basic_valid(exp_slices, ed.num_slices, hdr.slice_cols,
                                                   p.orig_m, p.padded_m, ed.data_bytes,
                                                   num_codecs)) {
                return VELRI_ERR_INVALID;
            }
        }
    }
    return VELRI_OK;
}

#if VELRI_VTQ_HAS_HOST_EXT
static velri_status vtq_trellis_moe_host_query(const velri_resolved_op *op, void *user_data) {
    (void)user_data;
    vtq_trellis_moe_params p;
    if (!vtq_read_custom_params(op, &p, sizeof(p))) {
        return VELRI_ERR_INVALID;
    }
    if (p.padded_k > VTQ_MOE_MAX_CPU_K_VAL) {
        return VELRI_ERR_UNSUPPORTED;
    }
    return VELRI_OK;
}

static void vtq_trellis_moe_host_exec(const velri_ext_host_exec_ctx *ctx, size_t worker_id,
                                      size_t num_workers) {
    if (!ctx || !ctx->op || num_workers == 0U || worker_id >= num_workers) {
        return;
    }
    const velri_resolved_op *op = ctx->op;
    vtq_trellis_moe_params p;
    if (!vtq_read_custom_params(op, &p, sizeof(p))) {
        return;
    }
    const bool x_is_3d = (op->inputs[0].rank == 3U);
    const bool reduce_sum = (p.flags & VTQ_MOE_FLAG_REDUCE_SUM) != 0U;
    const uint32_t x_cols = (uint32_t)(x_is_3d ? op->inputs[0].dims[2] : op->inputs[0].dims[1]);
    const uint32_t x_t_stride = (uint32_t)op->inputs[0].strides[0];
    const uint32_t x_r_stride = x_is_3d ? (uint32_t)op->inputs[0].strides[1] : 0U;
    const uint32_t idx_stride = (uint32_t)op->inputs[1].strides[0];
    const float *wt = op->input_present[2] ? (const float *)ctx->inputs[2] : nullptr;
    const uint32_t wt_stride = op->input_present[2] ? (uint32_t)op->inputs[2].strides[0] : 0U;
    const uint32_t y_t_stride = (uint32_t)op->outputs[0].strides[0];
    const uint32_t y_r_stride = reduce_sum ? 0U : (uint32_t)op->outputs[0].strides[1];
    const uint32_t r_count = (uint32_t)op->inputs[1].dims[1];

    vtq_trellis_moe_host(
        (const float *)ctx->inputs[0], x_t_stride, x_r_stride, x_is_3d, x_cols,
        (const int32_t *)ctx->inputs[1], idx_stride, wt, wt_stride, (const uint8_t *)ctx->inputs[3],
        (const uint8_t *)ctx->inputs[4], (const vtq_trellis_codec_entry *)ctx->inputs[5],
        (float *)ctx->outputs[0], y_t_stride, y_r_stride, ctx->active_rows, r_count, p.orig_m,
        reduce_sum, worker_id, num_workers, ctx->host_isa_mask);
}
#endif /* VELRI_VTQ_HAS_HOST_EXT */

#if VELRI_VTQ_HAS_SPIRV_EXT
static const velri_ext_spirv_shader k_vtq_trellis_moe_shaders[6] = {
    {
        .entry_name = "main",
        .spirv_words = spv_vtq_trellis_moe_f32,
        .spirv_bytes = spv_vtq_trellis_moe_f32_bytes,
        .req_caps = VELRI_EXT_SPIRV_CAP_FP16_INT8,
    },
    {
        .entry_name = "main",
        .spirv_words = spv_vtq_trellis_moe_rot_f32,
        .spirv_bytes = spv_vtq_trellis_moe_rot_f32_bytes,
        .req_caps = VELRI_EXT_SPIRV_CAP_FP16_INT8 | VELRI_EXT_SPIRV_CAP_SUBGROUP_32,
    },
    {
        .entry_name = "main",
        .spirv_words = spv_vtq_trellis_moe_decode_sg32_f32,
        .spirv_bytes = spv_vtq_trellis_moe_decode_sg32_f32_bytes,
        .req_caps = VELRI_EXT_SPIRV_CAP_FP16_INT8 | VELRI_EXT_SPIRV_CAP_SUBGROUP_32,
    },
    {
        .entry_name = "main",
        .spirv_words = spv_vtq_trellis_moe_bucket_f32,
        .spirv_bytes = spv_vtq_trellis_moe_bucket_f32_bytes,
        .req_caps = VELRI_EXT_SPIRV_CAP_FP16_INT8,
    },
    {
        .entry_name = "main",
        .spirv_words = spv_vtq_trellis_moe_prefill_coopmat_f16,
        .spirv_bytes = spv_vtq_trellis_moe_prefill_coopmat_f16_bytes,
        .req_caps = VELRI_EXT_SPIRV_CAP_FP16_INT8 | VELRI_EXT_SPIRV_CAP_COOPMAT_F16,
    },
    {
        .entry_name = "main",
        .spirv_words = spv_vtq_trellis_moe_reduce_f32,
        .spirv_bytes = spv_vtq_trellis_moe_reduce_f32_bytes,
        .req_caps = VELRI_EXT_SPIRV_CAP_FP16_INT8,
    },
};

typedef struct {
    uint64_t header_off;
    uint64_t sorted_tr_off;
    uint64_t tiles_off;
    uint64_t rot_off;
    uint64_t part_off;
    uint64_t total_bytes;
    uint32_t max_tiles;
    uint32_t part_r_stride;
    bool part_is_f16;
} vtq_moe_prefill_layout;

static inline uint64_t vtq_align16_u64(uint64_t v) { return (v + 15ULL) & ~15ULL; }

static bool vtq_moe_prefill_scratch_layout(uint32_t active_t, uint32_t r_count,
                                           uint32_t num_experts, uint32_t orig_m,
                                           uint32_t padded_k, bool need_rot, bool reduce_sum,
                                           uint64_t scratch_limit, vtq_moe_prefill_layout *out) {
    if (active_t == 0U || r_count == 0U || r_count > 256U || active_t > 0xFFFFFFU ||
        num_experts == 0U || num_experts > 512U || orig_m == 0U || orig_m > UINT32_MAX - 3U) {
        return false;
    }
    const uint64_t n_pairs = (uint64_t)active_t * (uint64_t)r_count;
    if (n_pairs > (uint64_t)UINT32_MAX) return false;
    const uint64_t num_buckets = (uint64_t)num_experts + (reduce_sum ? 0ULL : 1ULL);
    const uint64_t bm = (uint64_t)VTQ_MOE_PREFILL_BM_VAL;
    uint64_t max_tiles_64 = (n_pairs + num_buckets * (bm - 1ULL)) / bm;
    if (max_tiles_64 > n_pairs) max_tiles_64 = n_pairs;
    if (max_tiles_64 == 0ULL) max_tiles_64 = 1ULL;
    if (max_tiles_64 > (uint64_t)UINT32_MAX) return false;

    uint64_t off = 0ULL;
    out->header_off = off;
    off += 16ULL;
    out->sorted_tr_off = off;
    off += vtq_align16_u64(n_pairs * sizeof(uint32_t));
    out->tiles_off = off;
    off += vtq_align16_u64(max_tiles_64 * 16ULL);
    out->rot_off = off;
    if (need_rot) {
        if ((uint64_t)r_count * (uint64_t)padded_k > (uint64_t)UINT32_MAX) return false;
        off += vtq_align16_u64(n_pairs * (uint64_t)padded_k * 2ULL);
    }
    out->part_off = off;
    out->part_r_stride = (orig_m + 3U) & ~3U;
    out->part_is_f16 = false;
    if (reduce_sum) {
        if ((uint64_t)r_count * (uint64_t)out->part_r_stride > (uint64_t)UINT32_MAX) return false;
        uint64_t part_f32 = vtq_align16_u64(n_pairs * (uint64_t)out->part_r_stride * 4ULL);
        uint64_t part_f16 = vtq_align16_u64(n_pairs * (uint64_t)out->part_r_stride * 2ULL);
        if (off + part_f32 <= scratch_limit) {
            off += part_f32;
            out->part_is_f16 = false;
        } else if (off + part_f16 <= scratch_limit) {
            off += part_f16;
            out->part_is_f16 = true;
        } else {
            return false;
        }
    }
    if (off > scratch_limit) return false;
    out->total_bytes = off;
    out->max_tiles = (uint32_t)max_tiles_64;
    return true;
}

static velri_status vtq_trellis_moe_spirv_query(const velri_resolved_op *op,
                                                const velri_ext_spirv_caps *caps,
                                                size_t *out_scratch_bytes,
                                                uint32_t *out_builtin_mask, void *user_data) {
    (void)user_data;
    *out_scratch_bytes = 0U;
    *out_builtin_mask = 0U;
    if (caps->max_push_const_bytes < sizeof(vtq_spv_moe_args)) return VELRI_ERR_UNSUPPORTED;
    vtq_trellis_moe_params p;
    if (!vtq_read_custom_params(op, &p, sizeof(p))) return VELRI_ERR_INVALID;
    if (p.padded_k > VTQ_MOE_MAX_SMEM_K_VAL) return VELRI_ERR_UNSUPPORTED;
    const bool reduce_sum = (p.flags & VTQ_MOE_FLAG_REDUCE_SUM) != 0U;
    const uint32_t t_max = (uint32_t)op->inputs[1].dims[0];
    const uint32_t r_cnt = (uint32_t)op->inputs[1].dims[1];
    if (vtq_div_ceil_u32(p.orig_m, VTQ_TRELLIS_SUPER_ROWS) > caps->max_wg_count[0] ||
        t_max > caps->max_wg_count[1] || (!reduce_sum && r_cnt > caps->max_wg_count[2])) {
        return VELRI_ERR_OVERFLOW;
    }
    const bool need_rot = (p.rot_kind != 0U) || ((p.flags & VTQ_MOE_FLAG_HAS_SUH) != 0U);
    uint64_t req = 0ULL;
    if ((caps->caps_mask & VELRI_EXT_SPIRV_CAP_SUBGROUP_32) != 0U && caps->max_scratch_bytes > 0U) {
        uint64_t cap = (uint64_t)caps->max_scratch_bytes;
        uint64_t rot_bytes = 0ULL;
        uint64_t one_rot = 0ULL;
        if (need_rot && r_cnt <= caps->max_wg_count[0] && t_max <= caps->max_wg_count[1] &&
            (uint64_t)r_cnt * (uint64_t)p.padded_k <= UINT32_MAX) {
            one_rot = (uint64_t)r_cnt * (uint64_t)p.padded_k * sizeof(float);
            if (one_rot <= cap / (uint64_t)t_max) {
                rot_bytes = vtq_align16_u64((uint64_t)t_max * one_rot);
            } else {
                rot_bytes = cap;
            }
        }
        /* Small-T parallel-r decode partials for reduce_sum (active_t <= 4, r_cnt >= 2). */
        uint64_t part_bytes = 0ULL;
        uint64_t one_part = 0ULL;
        if (reduce_sum && r_cnt >= 2U && r_cnt <= caps->max_wg_count[2] &&
            p.orig_m <= UINT32_MAX - 3U) {
            uint64_t p_stride = (uint64_t)((p.orig_m + 3U) & ~3U);
            if ((uint64_t)r_cnt * p_stride <= UINT32_MAX) {
                uint64_t pt = (t_max < 4U) ? (uint64_t)t_max : 4ULL;
                one_part = vtq_align16_u64((uint64_t)r_cnt * p_stride * sizeof(float));
                part_bytes = vtq_align16_u64(pt * (uint64_t)r_cnt * p_stride * sizeof(float));
            }
        }
        uint64_t total_dec = (rot_bytes <= cap - (part_bytes <= cap ? part_bytes : cap))
                                 ? (rot_bytes + part_bytes)
                                 : cap;
        uint64_t dreq = (total_dec <= cap) ? total_dec : cap;
        uint64_t one_tok = need_rot ? one_rot : one_part;
        if (one_tok > 0ULL && dreq >= one_tok && dreq > req) {
            req = dreq;
        }
    }
    if (t_max >= 16U && p.num_experts <= 512U && r_cnt <= 256U &&
        (caps->caps_mask & VELRI_EXT_SPIRV_CAP_COOPMAT_F16) != 0U &&
        (!need_rot || (caps->caps_mask & VELRI_EXT_SPIRV_CAP_SUBGROUP_32) != 0U) &&
        caps->max_scratch_bytes > 0U) {
        vtq_moe_prefill_layout pl;
        if (vtq_moe_prefill_scratch_layout(t_max, r_cnt, p.num_experts, p.orig_m, p.padded_k,
                                           need_rot, reduce_sum, (uint64_t)caps->max_scratch_bytes,
                                           &pl)) {
            if (pl.total_bytes > req) {
                req = pl.total_bytes;
            }
        } else if ((uint64_t)caps->max_scratch_bytes > req) {
            /* Dynamic active_rows may be smaller than t_max and still fit in max_scratch_bytes. */
            req = (uint64_t)caps->max_scratch_bytes;
        }
    }
    *out_scratch_bytes = (size_t)req;
    return VELRI_OK;
}

static velri_status vtq_trellis_moe_spirv_encode(
    const velri_ext_spirv_encode_ctx *ctx,
    velri_ext_spirv_stage out_stages[VELRI_EXT_SPIRV_MAX_STAGES], uint32_t *out_num_stages,
    size_t *out_scratch_used_bytes) {
    const velri_resolved_op *op = ctx->op;
    vtq_trellis_moe_params p;
    if (!vtq_read_custom_params(op, &p, sizeof(p))) return VELRI_ERR_INVALID;
    const bool x_is_3d = (op->inputs[0].rank == 3U);
    const bool reduce_sum = (p.flags & VTQ_MOE_FLAG_REDUCE_SUM) != 0U;
    const bool has_weights = op->input_present[2];
    const bool need_rot = (p.rot_kind != 0U) || ((p.flags & VTQ_MOE_FLAG_HAS_SUH) != 0U);
    const uint32_t r_count = (uint32_t)op->inputs[1].dims[1];
    const uint32_t n_bands = vtq_div_ceil_u32(p.orig_m, VTQ_TRELLIS_SUPER_ROWS);
    uint32_t eff_flags = p.flags & (VTQ_MOE_FLAG_D_ROW_F16 | VTQ_MOE_FLAG_HAS_SUH |
                                    VTQ_MOE_FLAG_SUH_F16 | VTQ_MOE_FLAG_REDUCE_SUM);
    if (x_is_3d) eff_flags |= VTQ_MOE_FLAG_X_IS_3D;
    if (has_weights) eff_flags |= VTQ_MOE_FLAG_HAS_WEIGHTS;

    vtq_spv_moe_args margs = {
        .x = ctx->input_bda[0],
        .topk_ids = ctx->input_bda[1],
        .topk_weights = has_weights ? ctx->input_bda[2] : 0ULL,
        .packed_data = ctx->input_bda[3],
        .packed_meta = ctx->input_bda[4],
        .codecs = ctx->input_bda[5],
        .y = ctx->output_bda[0],
        .active_t = ctx->active_rows,
        .r_count = r_count,
        .orig_m = p.orig_m,
        .x_cols = (uint32_t)(x_is_3d ? op->inputs[0].dims[2] : op->inputs[0].dims[1]),
        .x_t_stride = (uint32_t)op->inputs[0].strides[0],
        .x_r_stride = x_is_3d ? (uint32_t)op->inputs[0].strides[1] : 0U,
        .idx_stride = (uint32_t)op->inputs[1].strides[0],
        .wt_stride = has_weights ? (uint32_t)op->inputs[2].strides[0] : 0U,
        .y_t_stride = (uint32_t)op->outputs[0].strides[0],
        .y_r_stride = reduce_sum ? 0U : (uint32_t)op->outputs[0].strides[1],
        .flags = eff_flags,
        .pad = 0U,
    };

    /* Grouped-Expert CoopMat F16 MoE Prefill (0 B weight dequant scratch). */
    if (ctx->active_rows >= 16U && (ctx->caps.caps_mask & VELRI_EXT_SPIRV_CAP_COOPMAT_F16) != 0U &&
        (!need_rot || (ctx->caps.caps_mask & VELRI_EXT_SPIRV_CAP_SUBGROUP_32) != 0U) &&
        ctx->allow_scratch && ctx->scratch_bda != 0ULL) {
        vtq_moe_prefill_layout pl;
        const uint32_t n_bn = vtq_div_ceil_u32(p.orig_m, VTQ_MOE_PREFILL_BN_VAL);
        const uint32_t n_red_x = vtq_div_ceil_u32(p.orig_m, 256U);
        if (vtq_moe_prefill_scratch_layout(ctx->active_rows, r_count, p.num_experts, p.orig_m,
                                           p.padded_k, need_rot, reduce_sum,
                                           (uint64_t)ctx->scratch_bytes, &pl) &&
            n_bn <= ctx->caps.max_wg_count[0] && pl.max_tiles <= ctx->caps.max_wg_count[1] &&
            (!need_rot || (r_count <= ctx->caps.max_wg_count[0] &&
                           ctx->active_rows <= ctx->caps.max_wg_count[1])) &&
            (!reduce_sum || (n_red_x <= ctx->caps.max_wg_count[0] &&
                             ctx->active_rows <= ctx->caps.max_wg_count[1]))) {
            uint32_t stg = 0U;

            /* Stage 0: 1-WG expert bucketing & tile descriptor generation (0 global atomics). */
            vtq_spv_moe_bucket_args bargs = {
                .topk_ids = ctx->input_bda[1],
                .topk_weights = has_weights ? ctx->input_bda[2] : 0ULL,
                .header = ctx->scratch_bda + pl.header_off,
                .sorted_tr = ctx->scratch_bda + pl.sorted_tr_off,
                .tiles = ctx->scratch_bda + pl.tiles_off,
                .active_t = ctx->active_rows,
                .r_count = r_count,
                .num_experts = p.num_experts,
                .idx_stride = margs.idx_stride,
                .wt_stride = margs.wt_stride,
                .flags = eff_flags & (VTQ_MOE_FLAG_REDUCE_SUM | VTQ_MOE_FLAG_HAS_WEIGHTS),
            };
            vtq_fill_spv_stage(&out_stages[stg++], 3U, 1U, 1U, 1U, &bargs, sizeof(bargs));

            /* Stage 1 (optional): Hoisted per-expert rotation -> packed F16 x_rot. */
            if (need_rot) {
                vtq_spv_moe_args rot_args = margs;
                rot_args.y = ctx->scratch_bda + pl.rot_off;
                rot_args.y_t_stride = r_count * p.padded_k;
                rot_args.y_r_stride = p.padded_k;
                rot_args.flags = eff_flags | VTQ_MOE_FLAG_ROT_OUT_F16;
                uint32_t rot_gz = 1U;
                vtq_fill_spv_stage(&out_stages[stg++], 1U, r_count, ctx->active_rows, rot_gz,
                                   &rot_args, sizeof(rot_args));
            }

            /* Stage 2: Grouped-Expert CoopMat F16 GEMM (0 B weight dequant scratch). */
            uint32_t pflags = eff_flags & ~(VTQ_MOE_FLAG_HAS_SUH | VTQ_MOE_FLAG_SUH_F16);
            if (need_rot) {
                pflags |= VTQ_MOE_FLAG_X_IS_3D | VTQ_MOE_FLAG_ROT_OUT_F16;
            }
            if (reduce_sum && pl.part_is_f16) {
                pflags |= VTQ_MOE_FLAG_PART_F16;
            }
            vtq_spv_moe_prefill_args pargs = {
                .x = need_rot ? (ctx->scratch_bda + pl.rot_off) : ctx->input_bda[0],
                .topk_weights = has_weights ? ctx->input_bda[2] : 0ULL,
                .packed_data = ctx->input_bda[3],
                .packed_meta = ctx->input_bda[4],
                .codecs = ctx->input_bda[5],
                .y = reduce_sum ? (ctx->scratch_bda + pl.part_off) : ctx->output_bda[0],
                .header = ctx->scratch_bda + pl.header_off,
                .sorted_tr = ctx->scratch_bda + pl.sorted_tr_off,
                .tiles = ctx->scratch_bda + pl.tiles_off,
                .orig_m = p.orig_m,
                .x_cols = need_rot ? p.padded_k : margs.x_cols,
                .x_t_stride = need_rot ? (r_count * p.padded_k) : margs.x_t_stride,
                .x_r_stride = need_rot ? p.padded_k : margs.x_r_stride,
                .wt_stride = margs.wt_stride,
                .y_t_stride = reduce_sum ? (r_count * pl.part_r_stride) : margs.y_t_stride,
                .y_r_stride = reduce_sum ? pl.part_r_stride : margs.y_r_stride,
                .flags = pflags,
            };
            vtq_fill_spv_stage(&out_stages[stg++], 4U, n_bn, pl.max_tiles, 1U, &pargs,
                               sizeof(pargs));

            /* Stage 3 (optional): Deterministic FP32 top-K reduction across slots r=0..R-1. */
            if (reduce_sum) {
                vtq_spv_moe_reduce_args rargs = {
                    .topk_ids = ctx->input_bda[1],
                    .topk_weights = has_weights ? ctx->input_bda[2] : 0ULL,
                    .y_part = ctx->scratch_bda + pl.part_off,
                    .y = ctx->output_bda[0],
                    .active_t = ctx->active_rows,
                    .r_count = r_count,
                    .orig_m = p.orig_m,
                    .num_experts = p.num_experts,
                    .idx_stride = margs.idx_stride,
                    .wt_stride = margs.wt_stride,
                    .part_r_stride = pl.part_r_stride,
                    .y_t_stride = margs.y_t_stride,
                    .flags = (has_weights ? VTQ_MOE_FLAG_HAS_WEIGHTS : 0U) |
                             (pl.part_is_f16 ? VTQ_MOE_FLAG_PART_F16 : 0U),
                    .pad = 0U,
                };
                vtq_fill_spv_stage(&out_stages[stg++], 5U, n_red_x, ctx->active_rows, 1U, &rargs,
                                   sizeof(rargs));
            }

            *out_num_stages = stg;
            *out_scratch_used_bytes = (size_t)pl.total_bytes;
            return VELRI_OK;
        }
    }

    if ((ctx->caps.caps_mask & VELRI_EXT_SPIRV_CAP_SUBGROUP_32) != 0U) {
        const bool stride_ok = (p.orig_m <= UINT32_MAX - 3U);
        const uint32_t part_r_stride = stride_ok ? ((p.orig_m + 3U) & ~3U) : 0U;
        const uint32_t n_red_x = vtq_div_ceil_u32(p.orig_m, 256U);
        const bool want_par_red =
            reduce_sum && stride_ok && ctx->active_rows > 0U && ctx->active_rows <= 4U &&
            r_count >= 2U && r_count <= ctx->caps.max_wg_count[2] &&
            n_red_x <= ctx->caps.max_wg_count[0] &&
            ctx->active_rows <= ctx->caps.max_wg_count[1] &&
            ((uint64_t)r_count * (uint64_t)part_r_stride <= UINT32_MAX);
        const uint64_t part_bytes =
            want_par_red ? vtq_align16_u64((uint64_t)ctx->active_rows * (uint64_t)r_count *
                                           (uint64_t)part_r_stride * sizeof(float))
                         : 0ULL;
        const bool rot_stride_ok = ((uint64_t)r_count * (uint64_t)p.padded_k <= UINT32_MAX);
        uint64_t rot_bytes = 0ULL;
        bool rot_fits = !need_rot;
        if (need_rot && rot_stride_ok && ctx->allow_scratch && ctx->scratch_bda != 0ULL &&
            r_count <= ctx->caps.max_wg_count[0] &&
            ctx->active_rows <= ctx->caps.max_wg_count[1]) {
            uint64_t row_bytes = (uint64_t)r_count * (uint64_t)p.padded_k * sizeof(float);
            if (ctx->active_rows == 0U || row_bytes <= (uint64_t)ctx->scratch_bytes /
                                                           (uint64_t)ctx->active_rows) {
                uint64_t raw_rot = (uint64_t)ctx->active_rows * row_bytes;
                if (raw_rot <= UINT64_MAX - 15ULL) {
                    rot_bytes = vtq_align16_u64(raw_rot);
                    rot_fits = (rot_bytes <= (uint64_t)ctx->scratch_bytes);
                }
            }
        }
        if (rot_fits) {
            const bool use_par_red =
                want_par_red && ctx->allow_scratch && ctx->scratch_bda != 0ULL &&
                part_bytes <= (uint64_t)ctx->scratch_bytes - rot_bytes;
            uint32_t stg = 0U;
            if (need_rot) {
                vtq_spv_moe_args rot_args = margs;
                rot_args.y = ctx->scratch_bda;
                rot_args.y_t_stride = r_count * p.padded_k;
                rot_args.y_r_stride = p.padded_k;
                uint32_t nsb = p.padded_k / VTQ_TRELLIS_TILE_COLS;
                uint32_t rot_gz =
                    (p.rot_kind != 2U && nsb > 1U && nsb <= ctx->caps.max_wg_count[2]) ? nsb : 1U;
                vtq_fill_spv_stage(&out_stages[stg++], 1U, r_count, ctx->active_rows, rot_gz,
                                   &rot_args, sizeof(rot_args));
            }

            vtq_spv_moe_args dec_args = margs;
            if (need_rot) {
                dec_args.x = ctx->scratch_bda;
                dec_args.x_cols = p.padded_k;
                dec_args.x_t_stride = r_count * p.padded_k;
                dec_args.x_r_stride = p.padded_k;
                dec_args.flags = (eff_flags | VTQ_MOE_FLAG_X_IS_3D) &
                                 ~(VTQ_MOE_FLAG_HAS_SUH | VTQ_MOE_FLAG_SUH_F16);
            }
            const uint32_t dec_nsb = p.padded_k / VTQ_TRELLIS_TILE_COLS;
            const uint32_t dec_wpb =
                (dec_nsb >= 8U) ? 8U : ((dec_nsb >= 4U) ? 4U : ((dec_nsb >= 2U) ? 2U : 1U));
            const uint32_t dec_n_wg_x = vtq_div_ceil_u32(n_bands, 8U / dec_wpb);
            if (use_par_red) {
                dec_args.y = ctx->scratch_bda + rot_bytes;
                dec_args.y_t_stride = r_count * part_r_stride;
                dec_args.y_r_stride = part_r_stride;
                dec_args.flags &= ~VTQ_MOE_FLAG_REDUCE_SUM;
                vtq_fill_spv_stage(&out_stages[stg++], 2U, dec_n_wg_x, ctx->active_rows, r_count,
                                   &dec_args, sizeof(dec_args));

                vtq_spv_moe_reduce_args rargs = {
                    .topk_ids = ctx->input_bda[1],
                    .topk_weights = 0ULL,
                    .y_part = ctx->scratch_bda + rot_bytes,
                    .y = ctx->output_bda[0],
                    .active_t = ctx->active_rows,
                    .r_count = r_count,
                    .orig_m = p.orig_m,
                    .num_experts = p.num_experts,
                    .idx_stride = margs.idx_stride,
                    .wt_stride = margs.wt_stride,
                    .part_r_stride = part_r_stride,
                    .y_t_stride = margs.y_t_stride,
                    .flags = 0U,
                    .pad = 0U,
                };
                vtq_fill_spv_stage(&out_stages[stg++], 5U, n_red_x, ctx->active_rows, 1U, &rargs,
                                   sizeof(rargs));
                *out_num_stages = stg;
                *out_scratch_used_bytes = (size_t)(rot_bytes + part_bytes);
                return VELRI_OK;
            }
            vtq_fill_spv_stage(&out_stages[stg++], 2U, dec_n_wg_x, ctx->active_rows,
                               reduce_sum ? 1U : r_count, &dec_args, sizeof(dec_args));
            *out_num_stages = stg;
            *out_scratch_used_bytes = (size_t)rot_bytes;
            return VELRI_OK;
        }
    }

    vtq_fill_spv_stage(&out_stages[0], 0U, n_bands, ctx->active_rows, reduce_sum ? 1U : r_count,
                       &margs, sizeof(margs));
    *out_num_stages = 1U;
    *out_scratch_used_bytes = 0U;
    return VELRI_OK;
}
#endif /* VELRI_VTQ_HAS_SPIRV_EXT */

static const velri_ext_op_desc k_vtq_trellis_moe_ext_op = {
    .name = VELRI_VTQ_TRELLIS_MOE_EXT_OP_NAME,
    .user_data = nullptr,
    .flags = VELRI_EXT_OP_FLAG_DYNAMIC_SEQ,
    .weight_storage_mask = (1U << 3U) | (1U << 4U) | (1U << 5U),
    /* Snapshot only shared codecs (input 5, <=40 KiB); packed_meta validates on its own bind. */
    .validate_bind_mask = (1U << 5U),
    .validate_op = vtq_trellis_moe_validate_op,
    .validate_bind = vtq_trellis_moe_validate_bind,
};

#if VELRI_VTQ_HAS_HOST_EXT
static const velri_ext_host_provider_v1 k_vtq_trellis_moe_host_provider = {
    .query = vtq_trellis_moe_host_query,
    .exec = vtq_trellis_moe_host_exec,
};
#endif

#if VELRI_VTQ_HAS_SPIRV_EXT
static const velri_ext_spirv_provider_v1 k_vtq_trellis_moe_spirv_provider = {
    .shaders = k_vtq_trellis_moe_shaders,
    .num_shaders = 6U,
    .query = vtq_trellis_moe_spirv_query,
    .encode = vtq_trellis_moe_spirv_encode,
};
#endif

#if __has_include(<velri_lib/backend_vulkan_ext.h>)
const velri_ext_spirv_provider_v1 *velri_vtq_moe_spirv_provider(void) {
#if VELRI_VTQ_HAS_SPIRV_EXT
    return &k_vtq_trellis_moe_spirv_provider;
#else
    return nullptr;
#endif
}
#endif

velri_status velri_vtq_register_moe_ext_op(velri_context *vl_ctx, velri_ext_op_id *out_moe_id) {
#if VELRI_VTQ_HAS_HOST_EXT
    const void *host = &k_vtq_trellis_moe_host_provider;
    const size_t host_sz = sizeof(k_vtq_trellis_moe_host_provider);
#else
    const void *host = nullptr;
    const size_t host_sz = 0U;
#endif
#if VELRI_VTQ_HAS_SPIRV_EXT
    const void *spv = &k_vtq_trellis_moe_spirv_provider;
    const size_t spv_sz = sizeof(k_vtq_trellis_moe_spirv_provider);
#else
    const void *spv = nullptr;
    const size_t spv_sz = 0U;
#endif
    return vtq_register_ext_op_providers(vl_ctx, &k_vtq_trellis_moe_ext_op, host, host_sz, spv,
                                         spv_sz, out_moe_id);
}

typedef struct {
    const velri_format_reader *reader;
    velri_ext_op_id trellis_op_id;
    velri_ext_op_id gather_op_id;
    velri_ext_op_id moe_op_id;
    uint32_t pad0;
    uint64_t linear_provider_mask; /* Bit d => device d natively supports trellis_op_id */
    uint64_t gather_provider_mask; /* Bit d => device d natively supports gather_op_id */
    uint64_t moe_provider_mask;    /* Bit d => device d natively supports moe_op_id */
    velri_format_query_consumers_fn query_consumers;
    void *query_consumers_user;
} vtq_builder_attach_state;

static_assert(sizeof(vtq_builder_attach_state) <= sizeof(velri_format_builder_ctx),
              "vtq_builder_attach_state fits in velri_format_builder_ctx");

static bool vtq_format_deq_name(const char *logical_weight_name,
                                char out_name[VELRI_MANIFEST_NAME_MAX]) {
    size_t wlen = strlen(logical_weight_name);
    size_t base_len = velri_vtq_has_suffix(logical_weight_name, ".weight") ? (wlen - 7U) : wlen;
    if (base_len == 0U || base_len > (size_t)INT_MAX) {
        return false;
    }
    int n = snprintf(out_name, VELRI_MANIFEST_NAME_MAX, "%.*s.vtq.deq", (int)base_len,
                     logical_weight_name);
    return n > 0 && (size_t)n < (size_t)VELRI_MANIFEST_NAME_MAX;
}

static velri_status vtq_add_probe_view(velri_graph *g, velri_device_id dev,
                                       velri_storage_kind kind, velri_dtype dt, uint32_t rank,
                                       const size_t *dims, velri_view_id *out_vid) {
    size_t bytes = velri_dtype_bytes(dt);
    for (uint32_t d = 0U; d < rank; ++d) {
        bytes *= dims[d];
    }
    velri_storage_desc sd = {
        .kind = kind,
        .dtype = dt,
        .byte_size = bytes,
        .align = 64U,
        .device_id = dev,
    };
    velri_storage_id sid = VELRI_INVALID_ID;
    velri_status st = velri_graph_add_storage(g, &sd, &sid);
    if (st != VELRI_OK) {
        return st;
    }
    velri_tensor_view tv;
    st = velri_tensor_view_contiguous(sid, dt, rank, dims, 0U, &tv);
    if (st != VELRI_OK) {
        return st;
    }
    return velri_graph_add_view(g, &tv, out_vid);
}

static velri_status vtq_probe_trellis_linear(velri_context *vl_ctx, velri_ext_op_id trellis_id,
                                             velri_device_id dev) {
    velri_graph *g = nullptr;
    velri_status st = velri_graph_create(&g);
    if (st != VELRI_OK) {
        return st;
    }
    const size_t dx[2] = {1U, VTQ_TRELLIS_TILE_COLS};
    const size_t dw[1] = {816U};
    const size_t ddr[1] = {VTQ_TRELLIS_SUPER_ROWS};
    const size_t dsl[2] = {1U, 5U};
    const size_t dcb[1] = {sizeof(vtq_trellis_codec_entry)};
    const size_t dy[2] = {1U, VTQ_TRELLIS_SUPER_ROWS};
    velri_view_id vx, vw, vdr, vsl, vcb, vy;
    st = vtq_add_probe_view(g, dev, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, 2U, dx, &vx);
    if (st == VELRI_OK) st = vtq_add_probe_view(g, dev, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_U8, 1U, dw, &vw);
    if (st == VELRI_OK) st = vtq_add_probe_view(g, dev, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, 1U, ddr, &vdr);
    if (st == VELRI_OK) st = vtq_add_probe_view(g, dev, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_I32, 2U, dsl, &vsl);
    if (st == VELRI_OK) st = vtq_add_probe_view(g, dev, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_U8, 1U, dcb, &vcb);
    if (st == VELRI_OK) st = vtq_add_probe_view(g, dev, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, 2U, dy, &vy);
    if (st == VELRI_OK) {
        velri_op_desc op;
        memset(&op, 0, sizeof(op));
        op.kind = VELRI_OP_CUSTOM;
        op.dynamic_seq = true;
        op.num_inputs = 6U;
        op.num_outputs = 1U;
        for (uint32_t i = 0U; i < VELRI_OP_MAX_INPUTS; ++i) op.inputs[i] = VELRI_INVALID_ID;
        op.inputs[0] = vx;
        op.inputs[1] = vw;
        op.inputs[3] = vdr;
        op.inputs[4] = vsl;
        op.inputs[5] = vcb;
        op.outputs[0] = vy;
        const vtq_trellis_op_params tp = {
            .padded_m = VTQ_TRELLIS_SUPER_ROWS,
            .padded_k = VTQ_TRELLIS_TILE_COLS,
        };
        op.attr.custom.ext_op_id = trellis_id;
        op.attr.custom.params_size = (uint32_t)sizeof(tp);
        memcpy(op.attr.custom.params, &tp, sizeof(tp));
        st = velri_graph_add_op(g, &op, dev, nullptr);
        if (st == VELRI_OK) {
            st = velri_format_device_supports_graph(vl_ctx, g);
        }
    }
    velri_graph_destroy(g);
    return st;
}

static velri_status vtq_probe_trellis_gather(velri_context *vl_ctx, velri_ext_op_id gather_id,
                                             velri_device_id dev) {
    velri_graph *g = nullptr;
    velri_status st = velri_graph_create(&g);
    if (st != VELRI_OK) {
        return st;
    }
    const size_t dids[1] = {1U};
    const size_t dw[1] = {816U};
    const size_t ddr[1] = {VTQ_TRELLIS_SUPER_ROWS};
    const size_t dsl[2] = {1U, 5U};
    const size_t dcb[1] = {sizeof(vtq_trellis_codec_entry)};
    const size_t dy[2] = {1U, VTQ_TRELLIS_TILE_COLS};
    velri_view_id vids, vw, vdr, vsl, vcb, vy;
    st = vtq_add_probe_view(g, dev, VELRI_STORAGE_INPUT, VELRI_DTYPE_I32, 1U, dids, &vids);
    if (st == VELRI_OK) st = vtq_add_probe_view(g, dev, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_U8, 1U, dw, &vw);
    if (st == VELRI_OK) st = vtq_add_probe_view(g, dev, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, 1U, ddr, &vdr);
    if (st == VELRI_OK) st = vtq_add_probe_view(g, dev, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_I32, 2U, dsl, &vsl);
    if (st == VELRI_OK) st = vtq_add_probe_view(g, dev, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_U8, 1U, dcb, &vcb);
    if (st == VELRI_OK) st = vtq_add_probe_view(g, dev, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, 2U, dy, &vy);
    if (st == VELRI_OK) {
        velri_op_desc op;
        memset(&op, 0, sizeof(op));
        op.kind = VELRI_OP_CUSTOM;
        op.dynamic_seq = true;
        op.num_inputs = 5U;
        op.num_outputs = 1U;
        for (uint32_t i = 0U; i < VELRI_OP_MAX_INPUTS; ++i) op.inputs[i] = VELRI_INVALID_ID;
        op.inputs[0] = vids;
        op.inputs[1] = vw;
        op.inputs[2] = vdr;
        op.inputs[3] = vsl;
        op.inputs[4] = vcb;
        op.outputs[0] = vy;
        const vtq_trellis_gather_params gp = {
            .orig_m = VTQ_TRELLIS_SUPER_ROWS,
            .padded_m = VTQ_TRELLIS_SUPER_ROWS,
            .padded_k = VTQ_TRELLIS_TILE_COLS,
        };
        op.attr.custom.ext_op_id = gather_id;
        op.attr.custom.params_size = (uint32_t)sizeof(gp);
        memcpy(op.attr.custom.params, &gp, sizeof(gp));
        st = velri_graph_add_op(g, &op, dev, nullptr);
        if (st == VELRI_OK) {
            st = velri_format_device_supports_graph(vl_ctx, g);
        }
    }
    velri_graph_destroy(g);
    return st;
}

static velri_status vtq_probe_trellis_moe(velri_context *vl_ctx, velri_ext_op_id moe_id,
                                          velri_device_id dev) {
    velri_graph *g = nullptr;
    velri_status st = velri_graph_create(&g);
    if (st != VELRI_OK) {
        return st;
    }
    const size_t dx[2] = {1U, VTQ_TRELLIS_TILE_COLS};
    const size_t dids[2] = {1U, 1U};
    const size_t dw[1] = {816U};
    const size_t dmeta[1] = {VTQ_MOE_META_HDR_BYTES_VAL};
    const size_t dcb[1] = {sizeof(vtq_trellis_codec_entry)};
    const size_t dy[3] = {1U, 1U, VTQ_TRELLIS_SUPER_ROWS};
    velri_view_id vx, vids, vw, vmeta, vcb, vy;
    st = vtq_add_probe_view(g, dev, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, 2U, dx, &vx);
    if (st == VELRI_OK) st = vtq_add_probe_view(g, dev, VELRI_STORAGE_INPUT, VELRI_DTYPE_I32, 2U, dids, &vids);
    if (st == VELRI_OK) st = vtq_add_probe_view(g, dev, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_U8, 1U, dw, &vw);
    if (st == VELRI_OK) st = vtq_add_probe_view(g, dev, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_U8, 1U, dmeta, &vmeta);
    if (st == VELRI_OK) st = vtq_add_probe_view(g, dev, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_U8, 1U, dcb, &vcb);
    if (st == VELRI_OK) st = vtq_add_probe_view(g, dev, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, 3U, dy, &vy);
    if (st == VELRI_OK) {
        velri_op_desc op;
        memset(&op, 0, sizeof(op));
        op.kind = VELRI_OP_CUSTOM;
        op.dynamic_seq = true;
        op.num_inputs = 6U;
        op.num_outputs = 1U;
        for (uint32_t i = 0U; i < VELRI_OP_MAX_INPUTS; ++i) op.inputs[i] = VELRI_INVALID_ID;
        op.inputs[0] = vx;
        op.inputs[1] = vids;
        op.inputs[3] = vw;
        op.inputs[4] = vmeta;
        op.inputs[5] = vcb;
        op.outputs[0] = vy;
        const vtq_trellis_moe_params mp = {
            .num_experts = 1U,
            .orig_m = VTQ_TRELLIS_SUPER_ROWS,
            .padded_m = VTQ_TRELLIS_SUPER_ROWS,
            .padded_k = VTQ_TRELLIS_TILE_COLS,
            .rot_kind = (uint32_t)VTQ_ROT_NONE,
            .rot_block_size = 0U,
            .flags = 0U,
            .pad = 0U,
        };
        op.attr.custom.ext_op_id = moe_id;
        op.attr.custom.params_size = (uint32_t)sizeof(mp);
        memcpy(op.attr.custom.params, &mp, sizeof(mp));
        st = velri_graph_add_op(g, &op, dev, nullptr);
        if (st == VELRI_OK) {
            st = velri_format_device_supports_graph(vl_ctx, g);
        }
    }
    velri_graph_destroy(g);
    return st;
}

static velri_tensor vtq_weight_or_shared(velri_model_builder *mb, const char *name,
                                         velri_dtype dtype, uint32_t rank, const size_t *dims,
                                         bool allow_shared) {
    return (velri_mb_has_manifest(mb) && allow_shared)
               ? velri_mb_weight_shared(mb, name, dtype, rank, dims)
               : velri_mb_weight(mb, name, dtype, rank, dims);
}

static bool vtq_bind_trellis_weights(velri_model_builder *mb, const vtq_trellis_weight_info *qi,
                                     bool allow_shared, velri_tensor *w_data,
                                     velri_tensor *w_d_row, velri_tensor *w_slices,
                                     velri_tensor *w_codecs, velri_tensor *w_suh) {
    const size_t data_dims[1] = {qi->data_bytes};
    const size_t dr_dims[1] = {(size_t)qi->padded_m};
    const size_t sl_dims[2] = {(size_t)qi->num_slices, (size_t)qi->slice_cols};
    const size_t cb_dims[1] = {(size_t)qi->num_codecs * sizeof(vtq_trellis_codec_entry)};
    *w_data = vtq_weight_or_shared(mb, qi->data_name, VELRI_DTYPE_U8, 1U, data_dims, allow_shared);
    *w_d_row =
        vtq_weight_or_shared(mb, qi->d_row_name, qi->d_row_dtype, 1U, dr_dims, allow_shared);
    *w_slices =
        vtq_weight_or_shared(mb, qi->slices_name, VELRI_DTYPE_I32, 2U, sl_dims, allow_shared);
    *w_codecs = vtq_weight_or_shared(mb, qi->codecs_name, VELRI_DTYPE_U8, 1U, cb_dims, true);
    *w_suh = VELRI_TENSOR_NONE;
    if (qi->has_suh) {
        const size_t suh_dims[1] = {(size_t)qi->padded_k};
        *w_suh = vtq_weight_or_shared(mb, qi->suh_name, qi->suh_dtype, 1U, suh_dims, allow_shared);
    }
    return velri_mb_status(mb) == VELRI_OK;
}

static velri_tensor vtq_apply_forward_rot(velri_model_builder *mb, velri_tensor x_f32,
                                          velri_tensor w_suh, const vtq_trellis_weight_info *qi,
                                          bool require_padded_width) {
    if (qi->rot_kind == VTQ_ROT_INNER_DCT) {
        return velri_b_fwht(velri_mb_compute(mb), x_f32, w_suh, 0U, (size_t)qi->padded_k, false);
    }
    if (qi->rot_kind == VTQ_ROT_BLOCK_FWHT) {
        if (qi->rot_block_size == 0U) {
            velri_mb_set_error(mb, VELRI_ERR_INVALID);
            return VELRI_TENSOR_NONE;
        }
        return velri_b_fwht(velri_mb_compute(mb), x_f32, w_suh, (size_t)qi->rot_block_size,
                            (size_t)qi->padded_k, false);
    }
    if (qi->rot_kind == VTQ_ROT_NONE) {
        if (w_suh.valid || (require_padded_width && x_f32.dims[1] < (size_t)qi->padded_k)) {
            return velri_b_fwht(velri_mb_compute(mb), x_f32, w_suh, 1U, (size_t)qi->padded_k,
                                false);
        }
        return x_f32;
    }
    velri_mb_set_error(mb, VELRI_ERR_UNSUPPORTED);
    return VELRI_TENSOR_NONE;
}

static bool vtq_consumers_have_providers(const vtq_builder_attach_state *st,
                                         velri_model_builder *mb, bool is_gather, bool is_tied,
                                         bool *out_use_provider) {
    velri_format_weight_consumers c = {0};
    velri_status qst = st->query_consumers(mb, is_gather, is_tied, st->query_consumers_user, &c);
    if (qst != VELRI_OK) {
        velri_mb_set_error(mb, qst);
        return false;
    }
    if (c.force_fallback || (c.linear_consumers | c.gather_consumers) == 0U) {
        *out_use_provider = false;
        return true;
    }
    bool lin_ok = ((c.linear_consumers & st->linear_provider_mask) == c.linear_consumers);
    bool gat_ok = ((c.gather_consumers & st->gather_provider_mask) == c.gather_consumers);
    *out_use_provider = lin_ok && gat_ok;
    return true;
}

static bool vtq_custom_linear_cb(velri_model_builder *mb, const char *logical_weight_name,
                                 const char *bias_name_or_null, velri_tensor x_f32,
                                 velri_tensor out_or_none, size_t out_dim, bool is_tied,
                                 void *user, velri_tensor *out_result) {
    if (!user || !logical_weight_name || !out_result) {
        return false;
    }
    vtq_builder_attach_state st;
    memcpy(&st, user, sizeof(st));
    if (!st.reader) {
        return false;
    }
    vtq_trellis_weight_info qi;
    if (!velri_vtq_query_trellis_weight(st.reader, logical_weight_name, &qi)) {
        return false;
    }
    if (!x_f32.valid || x_f32.rank != 2U || x_f32.dtype != VELRI_DTYPE_F32 ||
        out_dim == 0U || out_dim > (size_t)qi.padded_m || x_f32.dims[1] > (size_t)qi.padded_k ||
        (qi.orig_m != 0U && out_dim > (size_t)qi.orig_m) ||
        (qi.orig_k != 0U && x_f32.dims[1] > (size_t)qi.orig_k)) {
        velri_mb_set_error(mb, VELRI_ERR_INVALID);
        return true;
    }

    bool use_provider = false;
    if (!vtq_consumers_have_providers(&st, mb, false, is_tied, &use_provider)) {
        return true;
    }

    velri_tensor w_bias = VELRI_TENSOR_NONE;
    if (bias_name_or_null) {
        const size_t bias_dims[1] = {out_dim};
        w_bias = velri_mb_weight(mb, bias_name_or_null, VELRI_DTYPE_F32, 1U, bias_dims);
        if (velri_mb_status(mb) != VELRI_OK) {
            return true;
        }
    }

    if (!use_provider) {
        /* Pure-MatOp fallback: bind host-dequantized F32 weight `[out_dim, padded_k]` + FWHT + LINEAR. */
        char deq_name[VELRI_MANIFEST_NAME_MAX];
        if (!vtq_format_deq_name(logical_weight_name, deq_name)) {
            velri_mb_set_error(mb, VELRI_ERR_OVERFLOW);
            return true;
        }
        const size_t deq_dims[2] = {out_dim, (size_t)qi.padded_k};
        velri_tensor w_deq =
            vtq_weight_or_shared(mb, deq_name, VELRI_DTYPE_F32, 2U, deq_dims, is_tied);
        velri_tensor w_suh = VELRI_TENSOR_NONE;
        if (qi.has_suh) {
            const size_t suh_dims[1] = {(size_t)qi.padded_k};
            w_suh = vtq_weight_or_shared(mb, qi.suh_name, qi.suh_dtype, 1U, suh_dims, is_tied);
        }
        if (velri_mb_status(mb) != VELRI_OK) {
            return true;
        }
        velri_tensor x_in = vtq_apply_forward_rot(mb, x_f32, w_suh, &qi, true);
        if (!x_in.valid) {
            return true;
        }
        *out_result = out_or_none.valid
                          ? velri_b_linear_into(velri_mb_compute(mb), x_in, w_deq, w_bias,
                                                out_or_none)
                          : velri_b_linear(velri_mb_compute(mb), x_in, w_deq, w_bias);
        return true;
    }

    velri_tensor w_data, w_d_row, w_slices, w_codecs, w_suh;
    if (!vtq_bind_trellis_weights(mb, &qi, is_tied, &w_data, &w_d_row, &w_slices, &w_codecs,
                                  &w_suh)) {
        return true;
    }

    velri_tensor x_in = vtq_apply_forward_rot(mb, x_f32, w_suh, &qi, false);
    if (!x_in.valid) {
        return true;
    }

    velri_tensor out = out_or_none;
    if (!out.valid) {
        const size_t out_dims[2] = {x_in.dims[0], out_dim};
        out = velri_b_scratch(velri_mb_compute(mb), VELRI_DTYPE_F32, 2U, out_dims);
        if (!out.valid) {
            return true;
        }
    }

    velri_tensor inputs[6] = {x_in, w_data, w_bias, w_d_row, w_slices, w_codecs};
    vtq_trellis_op_params params = {.padded_m = qi.padded_m, .padded_k = qi.padded_k};
    *out_result = velri_b_custom_op(velri_mb_compute(mb), st.trellis_op_id, inputs, 6U, out,
                                    &params, (uint32_t)sizeof(params), x_in.is_seq_dynamic);
    return true;
}

static bool vtq_custom_gather_cb(velri_model_builder *mb, const char *logical_weight_name,
                                 velri_tensor ids, size_t max_seq_len, size_t vocab_size,
                                 size_t dim, void *user, velri_tensor *out_result) {
    if (!user || !logical_weight_name || !out_result || !ids.valid) {
        return false;
    }
    vtq_builder_attach_state st;
    memcpy(&st, user, sizeof(st));
    if (!st.reader) {
        return false;
    }
    vtq_trellis_weight_info qi;
    if (!velri_vtq_query_trellis_weight(st.reader, logical_weight_name, &qi)) {
        return false;
    }
    if (ids.rank != 1U || ids.dtype != VELRI_DTYPE_I32 ||
        max_seq_len == 0U || ids.dims[0] != max_seq_len || vocab_size == 0U ||
        vocab_size > (size_t)qi.padded_m || dim == 0U || dim > (size_t)qi.padded_k ||
        (qi.orig_m != 0U && vocab_size > (size_t)qi.orig_m) ||
        (qi.orig_k != 0U && dim > (size_t)qi.orig_k)) {
        velri_mb_set_error(mb, VELRI_ERR_INVALID);
        return true;
    }

    bool use_provider = false;
    if (!vtq_consumers_have_providers(&st, mb, true, true, &use_provider)) {
        return true;
    }

    velri_tensor w_suh = VELRI_TENSOR_NONE;
    velri_tensor out_rot = VELRI_TENSOR_NONE;
    if (!use_provider) {
        /* Pure-MatOp fallback: bind host-dequantized F32 table `[vocab_size, padded_k]` + GATHER. */
        char deq_name[VELRI_MANIFEST_NAME_MAX];
        if (!vtq_format_deq_name(logical_weight_name, deq_name)) {
            velri_mb_set_error(mb, VELRI_ERR_OVERFLOW);
            return true;
        }
        const size_t deq_dims[2] = {vocab_size, (size_t)qi.padded_k};
        velri_tensor w_deq =
            vtq_weight_or_shared(mb, deq_name, VELRI_DTYPE_F32, 2U, deq_dims, true);
        if (qi.has_suh) {
            const size_t suh_dims[1] = {(size_t)qi.padded_k};
            w_suh = vtq_weight_or_shared(mb, qi.suh_name, qi.suh_dtype, 1U, suh_dims, true);
        }
        if (velri_mb_status(mb) != VELRI_OK) {
            return true;
        }
        out_rot = velri_b_gather(velri_mb_compute(mb), w_deq, ids, 0U, max_seq_len);
    } else {
        velri_tensor w_data, w_d_row, w_slices, w_codecs;
        if (!vtq_bind_trellis_weights(mb, &qi, true, &w_data, &w_d_row, &w_slices, &w_codecs,
                                      &w_suh)) {
            return true;
        }
        const size_t rot_dims[2] = {max_seq_len, (size_t)qi.padded_k};
        out_rot = velri_b_scratch(velri_mb_compute(mb), VELRI_DTYPE_F32, 2U, rot_dims);
        if (!out_rot.valid) {
            return true;
        }
        velri_tensor inputs[5] = {ids, w_data, w_d_row, w_slices, w_codecs};
        vtq_trellis_gather_params params = {
            .orig_m = (uint32_t)vocab_size,
            .padded_m = qi.padded_m,
            .padded_k = qi.padded_k,
        };
        out_rot = velri_b_custom_op(velri_mb_compute(mb), st.gather_op_id, inputs, 5U, out_rot,
                                    &params, (uint32_t)sizeof(params), true);
    }
    if (!out_rot.valid) {
        return true;
    }

    velri_tensor out = out_rot;
    if (qi.rot_kind == VTQ_ROT_INNER_DCT) {
        out = velri_b_fwht(velri_mb_compute(mb), out_rot, w_suh, 0U, (size_t)qi.padded_k, true);
        if (out.valid && dim < (size_t)qi.padded_k) {
            out = velri_b_fwht(velri_mb_compute(mb), out, VELRI_TENSOR_NONE, 1U, dim, false);
        }
    } else if (qi.rot_kind == VTQ_ROT_BLOCK_FWHT) {
        if (qi.rot_block_size == 0U) {
            velri_mb_set_error(mb, VELRI_ERR_INVALID);
            return true;
        }
        out = velri_b_fwht(velri_mb_compute(mb), out_rot, w_suh, (size_t)qi.rot_block_size,
                           (size_t)qi.padded_k, true);
        if (out.valid && dim < (size_t)qi.padded_k) {
            out = velri_b_fwht(velri_mb_compute(mb), out, VELRI_TENSOR_NONE, 1U, dim, false);
        }
    } else if (qi.rot_kind == VTQ_ROT_NONE) {
        if (w_suh.valid || dim < (size_t)qi.padded_k) {
            velri_tensor suh_eff =
                (w_suh.valid && dim < (size_t)qi.padded_k)
                    ? velri_b_subview_1d(velri_mb_graph(mb), w_suh, 0U, dim)
                    : w_suh;
            out = velri_b_fwht(velri_mb_compute(mb), out_rot, suh_eff, 1U, dim, true);
        }
    } else {
        velri_mb_set_error(mb, VELRI_ERR_UNSUPPORTED);
        return true;
    }
    if (!out.valid) {
        return true;
    }
    *out_result = out;
    return true;
}

static bool vtq_format_moe_weight_name(const char *expert_prefix, const char *proj_name,
                                       const char *suffix,
                                       char out_name[VELRI_MANIFEST_NAME_MAX]) {
    int n = (expert_prefix && expert_prefix[0] != '\0')
                ? snprintf(out_name, VELRI_MANIFEST_NAME_MAX, "%s.%s%s", expert_prefix, proj_name,
                           suffix)
                : snprintf(out_name, VELRI_MANIFEST_NAME_MAX, "%s%s", proj_name, suffix);
    return n > 0 && (size_t)n < (size_t)VELRI_MANIFEST_NAME_MAX;
}

static bool vtq_custom_moe_linear_cb(velri_model_builder *mb, const char *expert_prefix,
                                     const char *proj_name, uint32_t num_experts,
                                     velri_tensor x_f32, velri_tensor topk_ids,
                                     velri_tensor topk_weights_or_none, size_t out_dim,
                                     bool reduce_sum, void *user, velri_tensor *out_result) {
    if (!user || !proj_name || proj_name[0] == '\0' || num_experts == 0U || !out_result) {
        return false;
    }
    vtq_builder_attach_state st;
    memcpy(&st, user, sizeof(st));
    if (!st.reader) {
        return false;
    }
    vtq_trellis_moe_info mi;
    if (!velri_vtq_query_trellis_moe(st.reader, expert_prefix, proj_name, num_experts, &mi)) {
        return false;
    }
    if (!x_f32.valid || x_f32.dtype != VELRI_DTYPE_F32 ||
        (x_f32.rank != 2U && x_f32.rank != 3U) || !topk_ids.valid || topk_ids.rank != 2U ||
        topk_ids.dtype != VELRI_DTYPE_I32 || out_dim == 0U || out_dim > (size_t)mi.padded_m ||
        (mi.orig_m != 0U && out_dim > (size_t)mi.orig_m) ||
        (reduce_sum && !topk_weights_or_none.valid)) {
        velri_mb_set_error(mb, VELRI_ERR_INVALID);
        return true;
    }
    const size_t t_dim = topk_ids.dims[0];
    const size_t r_dim = topk_ids.dims[1];
    const size_t k_dim = (x_f32.rank == 3U) ? x_f32.dims[2] : x_f32.dims[1];
    if (x_f32.dims[0] != t_dim || (x_f32.rank == 3U && x_f32.dims[1] != r_dim) || k_dim == 0U ||
        k_dim > (size_t)mi.padded_k || (mi.orig_k != 0U && k_dim > (size_t)mi.orig_k)) {
        velri_mb_set_error(mb, VELRI_ERR_INVALID);
        return true;
    }

    velri_format_weight_consumers c = {0};
    velri_status qst = st.query_consumers(mb, false, false, st.query_consumers_user, &c);
    if (qst != VELRI_OK) {
        velri_mb_set_error(mb, qst);
        return true;
    }
    bool use_provider = !c.force_fallback && (c.linear_consumers != 0U) &&
                        ((c.linear_consumers & st.moe_provider_mask) == c.linear_consumers);
    /* Also honor kernel K limits (e.g. Vulkan SMEM K<=4096) via pure-MatOp fallback. */
    if (use_provider && mi.padded_k > VTQ_MOE_MAX_SMEM_K_VAL) {
        use_provider = false;
    }

    if (!use_provider) {
        /* Mandatory pure-MatOp fallback: dequantize + inverse-rotate into dense F32 [E, M, K]
         * and execute via `VELRI_OP_INDEXED_LINEAR`. */
        char deq_name[VELRI_MANIFEST_NAME_MAX];
        if (!vtq_format_moe_weight_name(expert_prefix, proj_name, ".vtq_moe.deq", deq_name)) {
            velri_mb_set_error(mb, VELRI_ERR_OVERFLOW);
            return true;
        }
        const size_t deq_dims[3] = {(size_t)num_experts, out_dim, k_dim};
        velri_tensor w_deq =
            vtq_weight_or_shared(mb, deq_name, VELRI_DTYPE_F32, 3U, deq_dims, false);
        if (velri_mb_status(mb) != VELRI_OK) {
            return true;
        }
        *out_result = velri_b_indexed_linear(velri_mb_compute(mb), x_f32, w_deq, topk_ids,
                                             topk_weights_or_none, reduce_sum);
        return true;
    }

    char data_name[VELRI_MANIFEST_NAME_MAX];
    char meta_name[VELRI_MANIFEST_NAME_MAX];
    if (!vtq_format_moe_weight_name(expert_prefix, proj_name, ".vtq_moe.data", data_name) ||
        !vtq_format_moe_weight_name(expert_prefix, proj_name, ".vtq_moe.meta", meta_name)) {
        velri_mb_set_error(mb, VELRI_ERR_OVERFLOW);
        return true;
    }
    const size_t data_dims[1] = {mi.total_data_bytes};
    const size_t meta_dims[1] = {mi.total_meta_bytes};
    const size_t cb_dims[1] = {(size_t)mi.num_codecs * sizeof(vtq_trellis_codec_entry)};
    /* Register shared codecs FIRST so `program.c` binds & snapshots them before `w_meta`. */
    velri_tensor w_codecs =
        vtq_weight_or_shared(mb, VELRI_VTQ_CODECS_TENSOR_NAME, VELRI_DTYPE_U8, 1U, cb_dims, true);
    velri_tensor w_data = vtq_weight_or_shared(mb, data_name, VELRI_DTYPE_U8, 1U, data_dims, false);
    velri_tensor w_meta = vtq_weight_or_shared(mb, meta_name, VELRI_DTYPE_U8, 1U, meta_dims, false);
    if (velri_mb_status(mb) != VELRI_OK) {
        return true;
    }

    velri_tensor out = VELRI_TENSOR_NONE;
    if (reduce_sum) {
        const size_t y_dims[2] = {t_dim, out_dim};
        out = velri_b_scratch(velri_mb_compute(mb), VELRI_DTYPE_F32, 2U, y_dims);
    } else {
        const size_t y_dims[3] = {t_dim, r_dim, out_dim};
        out = velri_b_scratch(velri_mb_compute(mb), VELRI_DTYPE_F32, 3U, y_dims);
    }
    if (!out.valid) {
        return true;
    }
    const bool dyn = x_f32.is_seq_dynamic || topk_ids.is_seq_dynamic ||
                     (topk_weights_or_none.valid && topk_weights_or_none.is_seq_dynamic);
    uint32_t flags = 0U;
    if (mi.d_row_dtype == VELRI_DTYPE_F16) flags |= VTQ_MOE_FLAG_D_ROW_F16;
    if (mi.has_suh) flags |= VTQ_MOE_FLAG_HAS_SUH;
    if (mi.has_suh && mi.suh_dtype == VELRI_DTYPE_F16) flags |= VTQ_MOE_FLAG_SUH_F16;
    if (reduce_sum) flags |= VTQ_MOE_FLAG_REDUCE_SUM;

    velri_tensor inputs[6] = {x_f32, topk_ids, topk_weights_or_none, w_data, w_meta, w_codecs};
    vtq_trellis_moe_params params = {
        .num_experts = num_experts,
        .orig_m = (uint32_t)out_dim,
        .padded_m = mi.padded_m,
        .padded_k = mi.padded_k,
        .rot_kind = (uint32_t)mi.rot_kind,
        .rot_block_size = mi.rot_block_size,
        .flags = flags,
        .pad = 0U,
    };
    *out_result = velri_b_custom_op(velri_mb_compute(mb), st.moe_op_id, inputs, 6U, out, &params,
                                    (uint32_t)sizeof(params), dyn);
    return true;
}

velri_rc velri_vtq_attach_builder(const velri_format_reader *reader, velri_context *vl_ctx,
                                  velri_model_builder *mb, const velri_format_attach_opts *opts,
                                  velri_format_builder_ctx *bctx) {
    if (!reader || !vl_ctx || !mb || !opts || !opts->query_consumers || !bctx) {
        return VELRI_RC_ERR_INVALID;
    }
    if (reader->num_codecs == 0U) {
        return VELRI_RC_OK;
    }
    velri_ext_op_id trellis_id = VELRI_EXT_OP_INVALID_ID;
    velri_ext_op_id gather_id = VELRI_EXT_OP_INVALID_ID;
    velri_ext_op_id moe_id = VELRI_EXT_OP_INVALID_ID;
    velri_status st = velri_vtq_register_ext_ops(vl_ctx, &trellis_id);
    if (st == VELRI_OK) {
        st = velri_vtq_register_gather_ext_op(vl_ctx, &gather_id);
    }
    if (st == VELRI_OK) {
        st = velri_vtq_register_moe_ext_op(vl_ctx, &moe_id);
    }
    if (st != VELRI_OK) {
        return velri_format_rc_from_status(st);
    }

    const uint64_t disabled_mask = opts->disabled_provider_mask;
    uint64_t linear_mask = 0U;
    uint64_t gather_mask = 0U;
    uint64_t moe_mask = 0U;
    uint32_t ndev = velri_context_device_count(vl_ctx);
    if (ndev > 64U) ndev = 64U;
    for (uint32_t d = 0U; d < ndev; ++d) {
        if ((disabled_mask & (UINT64_C(1) << d)) != 0U) {
            continue;
        }
        velri_status pst = vtq_probe_trellis_linear(vl_ctx, trellis_id, d);
        if (pst == VELRI_OK) {
            linear_mask |= (UINT64_C(1) << d);
        } else if (pst != VELRI_ERR_UNSUPPORTED) {
            return velri_format_rc_from_status(pst);
        }
        pst = vtq_probe_trellis_gather(vl_ctx, gather_id, d);
        if (pst == VELRI_OK) {
            gather_mask |= (UINT64_C(1) << d);
        } else if (pst != VELRI_ERR_UNSUPPORTED) {
            return velri_format_rc_from_status(pst);
        }
        pst = vtq_probe_trellis_moe(vl_ctx, moe_id, d);
        if (pst == VELRI_OK) {
            moe_mask |= (UINT64_C(1) << d);
        } else if (pst != VELRI_ERR_UNSUPPORTED) {
            return velri_format_rc_from_status(pst);
        }
    }

    vtq_builder_attach_state state = {
        .reader = reader,
        .trellis_op_id = trellis_id,
        .gather_op_id = gather_id,
        .moe_op_id = moe_id,
        .pad0 = 0U,
        .linear_provider_mask = linear_mask,
        .gather_provider_mask = gather_mask,
        .moe_provider_mask = moe_mask,
        .query_consumers = opts->query_consumers,
        .query_consumers_user = opts->query_consumers_user,
    };
    memcpy(bctx->storage, &state, sizeof(state));
    velri_mb_set_custom_linear(mb, vtq_custom_linear_cb, bctx->storage);
    velri_mb_set_custom_gather(mb, vtq_custom_gather_cb, bctx->storage);
    velri_mb_set_custom_moe_linear(mb, vtq_custom_moe_linear_cb, bctx->storage);
    return VELRI_RC_OK;
}

bool velri_vtq_split_moe_base(const char *name, size_t suffix_len,
                              char expert_prefix[VELRI_MANIFEST_NAME_MAX],
                              char proj_name[VELRI_MANIFEST_NAME_MAX]) {
    size_t nlen = strlen(name);
    if (nlen <= suffix_len) return false;
    size_t base_len = nlen - suffix_len;
    if (base_len == 0U || base_len >= VELRI_MANIFEST_NAME_MAX) return false;
    const char *dot = nullptr;
    for (size_t i = base_len; i > 0U; --i) {
        if (name[i - 1U] == '.') {
            dot = name + (i - 1U);
            break;
        }
    }
    if (dot) {
        size_t pfx_len = (size_t)(dot - name);
        size_t prj_len = base_len - pfx_len - 1U;
        if (prj_len == 0U) return false;
        memcpy(expert_prefix, name, pfx_len);
        expert_prefix[pfx_len] = '\0';
        memcpy(proj_name, dot + 1, prj_len);
        proj_name[prj_len] = '\0';
    } else {
        expert_prefix[0] = '\0';
        memcpy(proj_name, name, base_len);
        proj_name[base_len] = '\0';
    }
    return true;
}

uint32_t velri_vtq_count_moe_experts(const velri_format_reader *reader, const char *expert_prefix,
                                     const char *proj_name) {
    const bool has_pfx = (expert_prefix && expert_prefix[0] != '\0');
    uint32_t e = 0U;
    while (e < UINT32_MAX) {
        char dname[VELRI_MANIFEST_NAME_MAX];
        int n = has_pfx ? snprintf(dname, sizeof(dname), "%s.%u.%s.vtq.data", expert_prefix, e,
                                   proj_name)
                        : snprintf(dname, sizeof(dname), "%u.%s.vtq.data", e, proj_name);
        if (n <= 0 || (size_t)n >= sizeof(dname)) break;
        if (velri_vtq_find_tensor(reader, dname, nullptr, nullptr) != VELRI_RC_OK) break;
        e++;
    }
    return e;
}

typedef struct {
    const velri_format_reader *reader;
    uint32_t shard_idx;
    const uint8_t *base;
    size_t len;
} vtq_evict_coalescer;

static void vtq_evict_flush(vtq_evict_coalescer *c) {
    if (c && c->base && c->len > 0U) {
        velri_vtq_release_host_pages(c->reader, c->base, c->len);
    }
    if (c) {
        c->base = nullptr;
        c->len = 0U;
    }
}

static void vtq_evict_push(vtq_evict_coalescer *c, uint32_t shard_idx, const void *ptr,
                           size_t bytes) {
    if (!c || !ptr || bytes == 0U) {
        return;
    }
    const uint8_t *p = (const uint8_t *)ptr;
    if (c->base && c->shard_idx == shard_idx) {
        uintptr_t cur_end = (uintptr_t)(c->base + c->len);
        uintptr_t next_aligned = (cur_end + 63U) & ~(uintptr_t)63U;
        uintptr_t p_addr = (uintptr_t)p;
        if (p_addr >= cur_end && p_addr <= next_aligned && p_addr <= UINTPTR_MAX - bytes) {
            c->len = (size_t)((p_addr + bytes) - (uintptr_t)c->base);
            return;
        }
        vtq_evict_flush(c);
    } else if (c->base) {
        vtq_evict_flush(c);
    }
    c->shard_idx = shard_idx;
    c->base = p;
    c->len = bytes;
}

typedef struct {
    uint32_t shard_idx;
    const void *ptr;
    size_t bytes;
} vtq_evict_span;

static void vtq_evict_push_sorted(vtq_evict_coalescer *c, vtq_evict_span *spans, uint32_t n) {
    for (uint32_t i = 1U; i < n; ++i) {
        vtq_evict_span key = spans[i];
        uint32_t j = i;
        while (j > 0U && (spans[j - 1U].shard_idx > key.shard_idx ||
                          (spans[j - 1U].shard_idx == key.shard_idx &&
                           (uintptr_t)spans[j - 1U].ptr > (uintptr_t)key.ptr))) {
            spans[j] = spans[j - 1U];
            j--;
        }
        spans[j] = key;
    }
    for (uint32_t i = 0U; i < n; ++i) {
        vtq_evict_push(c, spans[i].shard_idx, spans[i].ptr, spans[i].bytes);
    }
}

static velri_rc vtq_materialize_moe_data(const velri_format_reader *reader, const char *name,
                                         velri_dtype dst_dtype, uint32_t rank, const size_t *dims,
                                         void *dst, size_t dst_bytes) {
    char pfx[VELRI_MANIFEST_NAME_MAX];
    char prj[VELRI_MANIFEST_NAME_MAX];
    if (!velri_vtq_split_moe_base(name, 13U /* ".vtq_moe.data" */, pfx, prj)) {
        return VELRI_RC_ERR_NOT_FOUND;
    }
    uint32_t num_experts = velri_vtq_count_moe_experts(reader, pfx, prj);
    vtq_trellis_moe_info mi;
    if (num_experts == 0U || !velri_vtq_query_trellis_moe(reader, pfx, prj, num_experts, &mi)) {
        return VELRI_RC_ERR_NOT_FOUND;
    }
    if (dst_dtype != VELRI_DTYPE_U8 || rank != 1U || dims[0] != mi.total_data_bytes ||
        dst_bytes != mi.total_data_bytes) {
        return VELRI_RC_ERR_INVALID;
    }
    uint8_t *out = (uint8_t *)dst;
    memset(out, 0, dst_bytes);
    size_t cursor = 0U;
    const bool has_pfx = (pfx[0] != '\0');
    vtq_evict_coalescer ev = {.reader = reader};
    for (uint32_t e = 0U; e < num_experts; ++e) {
        char dname[VELRI_MANIFEST_NAME_MAX];
        int n = has_pfx ? snprintf(dname, sizeof(dname), "%s.%u.%s.vtq.data", pfx, e, prj)
                        : snprintf(dname, sizeof(dname), "%u.%s.vtq.data", e, prj);
        if (n <= 0 || (size_t)n >= sizeof(dname)) {
            vtq_evict_flush(&ev);
            return VELRI_RC_ERR_OVERFLOW;
        }
        velri_format_tensor_desc td;
        const void *ptr = nullptr;
        if (velri_vtq_find_tensor(reader, dname, &td, &ptr) != VELRI_RC_OK || !ptr) {
            vtq_evict_flush(&ev);
            return VELRI_RC_ERR_NOT_FOUND;
        }
        size_t aligned_sz = (td.byte_size + 15U) & ~(size_t)15U;
        if (cursor + aligned_sz > dst_bytes) {
            vtq_evict_flush(&ev);
            return VELRI_RC_ERR_INVALID;
        }
        memcpy(out + cursor, ptr, td.byte_size);
        vtq_evict_push(&ev, td.shard_index, ptr, td.byte_size);
        cursor += aligned_sz;
    }
    vtq_evict_flush(&ev);
    return (cursor == dst_bytes) ? VELRI_RC_OK : VELRI_RC_ERR_INVALID;
}

static velri_rc vtq_materialize_moe_meta(const velri_format_reader *reader, const char *name,
                                         velri_dtype dst_dtype, uint32_t rank, const size_t *dims,
                                         void *dst, size_t dst_bytes) {
    char pfx[VELRI_MANIFEST_NAME_MAX];
    char prj[VELRI_MANIFEST_NAME_MAX];
    if (!velri_vtq_split_moe_base(name, 13U /* ".vtq_moe.meta" */, pfx, prj)) {
        return VELRI_RC_ERR_NOT_FOUND;
    }
    uint32_t num_experts = velri_vtq_count_moe_experts(reader, pfx, prj);
    vtq_trellis_moe_info mi;
    if (num_experts == 0U || !velri_vtq_query_trellis_moe(reader, pfx, prj, num_experts, &mi)) {
        return VELRI_RC_ERR_NOT_FOUND;
    }
    if (dst_dtype != VELRI_DTYPE_U8 || rank != 1U || dims[0] != mi.total_meta_bytes ||
        dst_bytes != mi.total_meta_bytes) {
        return VELRI_RC_ERR_INVALID;
    }
    uint8_t *out = (uint8_t *)dst;
    memset(out, 0, dst_bytes);

    uint32_t flags = 0U;
    if (mi.d_row_dtype == VELRI_DTYPE_F16) flags |= VTQ_MOE_FLAG_D_ROW_F16;
    if (mi.has_suh) flags |= VTQ_MOE_FLAG_HAS_SUH;
    if (mi.has_suh && mi.suh_dtype == VELRI_DTYPE_F16) flags |= VTQ_MOE_FLAG_SUH_F16;

    vtq_moe_meta_header hdr = {
        .magic = VTQ_MOE_META_MAGIC_VAL,
        .num_experts = num_experts,
        .padded_m = mi.padded_m,
        .padded_k = mi.padded_k,
        .total_slices = mi.total_slices,
        .slice_cols = mi.slice_cols,
        .rot_kind = (uint32_t)mi.rot_kind,
        .rot_block_size = mi.rot_block_size,
        .flags = flags,
        .descs_byte_off = mi.descs_byte_off,
        .slices_byte_off = mi.slices_byte_off,
        .d_row_byte_off = mi.d_row_byte_off,
        .suh_byte_off = mi.suh_byte_off,
        .total_meta_bytes = (uint32_t)mi.total_meta_bytes,
        .total_data_bytes = (uint64_t)mi.total_data_bytes,
    };
    memcpy(out, &hdr, sizeof(hdr));

    const size_t dr_elem = (mi.d_row_dtype == VELRI_DTYPE_F16) ? 2U : 4U;
    const size_t suh_elem = (mi.suh_dtype == VELRI_DTYPE_F16) ? 2U : 4U;
    const size_t dr_exp_bytes = (size_t)mi.padded_m * dr_elem;
    const size_t suh_exp_bytes = (size_t)mi.padded_k * suh_elem;

    typedef struct {
        vtq_moe_expert_desc ed;
        const void *sl_ptr;
        const void *dr_ptr;
        const void *suh_ptr;
        size_t sl_bytes;
        size_t dr_bytes;
        size_t suh_bytes;
        uint32_t sl_shard;
        uint32_t dr_shard;
        uint32_t suh_shard;
        uint32_t slice_cursor;
    } vtq_moe_meta_src;

    vtq_moe_meta_src stack_srcs[512];
    vtq_moe_meta_src *srcs = stack_srcs;
    if (num_experts > 512U) {
        srcs = (vtq_moe_meta_src *)malloc((size_t)num_experts * sizeof(*srcs));
        if (!srcs) {
            return VELRI_RC_ERR_NOMEM;
        }
    }

    uint64_t data_cursor = 0ULL;
    uint32_t slice_cursor = 0U;
    const bool has_pfx = (pfx[0] != '\0');
    velri_rc rc = VELRI_RC_OK;

    /* Pass 1: Resolve all expert metadata descriptors in memory and submit asynchronous
     * page-cache prefetch hints upfront so the kernel pipelines all scattered `slices`/`d_row`/
     * `suh` NVMe reads at high queue depth instead of stalling on QD=1 synchronous page faults. */
    for (uint32_t e = 0U; e < num_experts; ++e) {
        char wname[VELRI_MANIFEST_NAME_MAX];
        int n = has_pfx ? snprintf(wname, sizeof(wname), "%s.%u.%s.weight", pfx, e, prj)
                        : snprintf(wname, sizeof(wname), "%u.%s.weight", e, prj);
        if (n <= 0 || (size_t)n >= sizeof(wname)) {
            rc = VELRI_RC_ERR_OVERFLOW;
            goto out;
        }
        vtq_trellis_weight_info qe;
        if (!velri_vtq_query_trellis_weight(reader, wname, &qe)) {
            rc = VELRI_RC_ERR_NOT_FOUND;
            goto out;
        }
        velri_format_tensor_desc sl_td, dr_td, suh_td;
        const void *sl_ptr = nullptr;
        const void *dr_ptr = nullptr;
        const void *suh_ptr = nullptr;
        if (velri_vtq_find_tensor(reader, qe.slices_name, &sl_td, &sl_ptr) != VELRI_RC_OK ||
            velri_vtq_find_tensor(reader, qe.d_row_name, &dr_td, &dr_ptr) != VELRI_RC_OK ||
            !sl_ptr || !dr_ptr) {
            rc = VELRI_RC_ERR_NOT_FOUND;
            goto out;
        }
        memset(&suh_td, 0, sizeof(suh_td));
        if (mi.has_suh) {
            if (velri_vtq_find_tensor(reader, qe.suh_name, &suh_td, &suh_ptr) != VELRI_RC_OK ||
                !suh_ptr) {
                rc = VELRI_RC_ERR_NOT_FOUND;
                goto out;
            }
        }
        srcs[e] = (vtq_moe_meta_src){
            .ed =
                {
                    .data_byte_off = data_cursor,
                    .data_bytes = (uint32_t)qe.data_bytes,
                    .slice_off = slice_cursor,
                    .num_slices = qe.num_slices,
                    .d_row_off = e * mi.padded_m,
                    .suh_off = mi.has_suh ? (e * mi.padded_k) : 0U,
                    .pad = 0U,
                },
            .sl_ptr = sl_ptr,
            .dr_ptr = dr_ptr,
            .suh_ptr = suh_ptr,
            .sl_bytes = sl_td.byte_size,
            .dr_bytes = dr_td.byte_size,
            .suh_bytes = mi.has_suh ? suh_td.byte_size : 0U,
            .sl_shard = sl_td.shard_index,
            .dr_shard = dr_td.shard_index,
            .suh_shard = mi.has_suh ? suh_td.shard_index : 0U,
            .slice_cursor = slice_cursor,
        };

        /* Coalesce this expert's metadata spans into a single `MADV_WILLNEED` hint when adjacent. */
        uintptr_t lo = (uintptr_t)sl_ptr;
        uintptr_t hi = lo + sl_td.byte_size;
        bool single_span = (dr_td.shard_index == sl_td.shard_index);
        if (single_span) {
            uintptr_t d_lo = (uintptr_t)dr_ptr;
            uintptr_t d_hi = d_lo + dr_td.byte_size;
            uintptr_t nlo = (d_lo < lo) ? d_lo : lo;
            uintptr_t nhi = (d_hi > hi) ? d_hi : hi;
            if (nhi - nlo <= 65536U) {
                lo = nlo;
                hi = nhi;
            } else {
                single_span = false;
            }
        }
        if (single_span && mi.has_suh) {
            if (suh_td.shard_index == sl_td.shard_index) {
                uintptr_t s_lo = (uintptr_t)suh_ptr;
                uintptr_t s_hi = s_lo + suh_td.byte_size;
                uintptr_t nlo = (s_lo < lo) ? s_lo : lo;
                uintptr_t nhi = (s_hi > hi) ? s_hi : hi;
                if (nhi - nlo <= 65536U) {
                    lo = nlo;
                    hi = nhi;
                } else {
                    single_span = false;
                }
            } else {
                single_span = false;
            }
        }
        if (single_span) {
            velri_vtq_prefetch_host_pages(reader, (const void *)lo, (size_t)(hi - lo));
        } else {
            velri_vtq_prefetch_host_pages(reader, sl_ptr, sl_td.byte_size);
            velri_vtq_prefetch_host_pages(reader, dr_ptr, dr_td.byte_size);
            if (mi.has_suh) {
                velri_vtq_prefetch_host_pages(reader, suh_ptr, suh_td.byte_size);
            }
        }

        data_cursor += (uint64_t)((qe.data_bytes + 15U) & ~(size_t)15U);
        slice_cursor += qe.num_slices;
    }

    /* Pass 2: Copy prefetched expert metadata into packed destination and evict clean pages. */
    vtq_evict_coalescer ev = {.reader = reader};
    for (uint32_t e = 0U; e < num_experts; ++e) {
        const vtq_moe_meta_src *s = &srcs[e];
        memcpy(out + mi.descs_byte_off + (size_t)e * sizeof(s->ed), &s->ed, sizeof(s->ed));
        memcpy(out + mi.slices_byte_off +
                   (size_t)s->slice_cursor * (size_t)mi.slice_cols * sizeof(int32_t),
               s->sl_ptr, s->sl_bytes);
        memcpy(out + mi.d_row_byte_off + (size_t)e * dr_exp_bytes, s->dr_ptr, dr_exp_bytes);
        vtq_evict_span spans[3];
        uint32_t nspans = 0U;
        spans[nspans++] = (vtq_evict_span){s->sl_shard, s->sl_ptr, s->sl_bytes};
        spans[nspans++] = (vtq_evict_span){s->dr_shard, s->dr_ptr, s->dr_bytes};
        if (mi.has_suh) {
            memcpy(out + mi.suh_byte_off + (size_t)e * suh_exp_bytes, s->suh_ptr, suh_exp_bytes);
            spans[nspans++] = (vtq_evict_span){s->suh_shard, s->suh_ptr, s->suh_bytes};
        }
        vtq_evict_push_sorted(&ev, spans, nspans);
    }
    vtq_evict_flush(&ev);

out:
    if (srcs != stack_srcs) {
        free(srcs);
    }
    return rc;
}

static velri_rc vtq_materialize_moe_deq(const velri_format_reader *reader, const char *name,
                                        velri_dtype dst_dtype, uint32_t rank, const size_t *dims,
                                        void *dst, size_t dst_bytes) {
    char pfx[VELRI_MANIFEST_NAME_MAX];
    char prj[VELRI_MANIFEST_NAME_MAX];
    if (!velri_vtq_split_moe_base(name, 12U /* ".vtq_moe.deq" */, pfx, prj)) {
        return VELRI_RC_ERR_NOT_FOUND;
    }
    if (dst_dtype != VELRI_DTYPE_F32 || rank != 3U || dims[0] == 0U || dims[0] > UINT32_MAX ||
        dims[1] == 0U || dims[2] == 0U) {
        return VELRI_RC_ERR_INVALID;
    }
    const uint32_t num_experts = (uint32_t)dims[0];
    const size_t out_m = dims[1];
    const size_t out_k = dims[2];
    vtq_trellis_moe_info mi;
    if (!velri_vtq_query_trellis_moe(reader, pfx, prj, num_experts, &mi)) {
        return VELRI_RC_ERR_NOT_FOUND;
    }
    if (out_m > (size_t)mi.padded_m || out_k > (size_t)mi.padded_k ||
        (mi.orig_m != 0U && out_m > (size_t)mi.orig_m) ||
        (mi.orig_k != 0U && out_k > (size_t)mi.orig_k)) {
        return VELRI_RC_ERR_INVALID;
    }
    if (out_m > SIZE_MAX / out_k || (out_m * out_k) > SIZE_MAX / (size_t)num_experts ||
        ((size_t)num_experts * out_m * out_k) > SIZE_MAX / sizeof(float) ||
        dst_bytes != (size_t)num_experts * out_m * out_k * sizeof(float)) {
        return VELRI_RC_ERR_INVALID;
    }
    if (out_m > SIZE_MAX / (size_t)mi.padded_k ||
        (out_m * (size_t)mi.padded_k) > SIZE_MAX / sizeof(float)) {
        return VELRI_RC_ERR_OVERFLOW;
    }

    float *exp_rot = (float *)malloc(out_m * (size_t)mi.padded_k * sizeof(float));
    float *row_tmp = (float *)malloc((size_t)mi.padded_k * sizeof(float));
    if (!exp_rot || !row_tmp) {
        free(exp_rot);
        free(row_tmp);
        return VELRI_RC_ERR_NOMEM;
    }

    float *out_f32 = (float *)dst;
    const bool need_unrot = (mi.rot_kind != VTQ_ROT_NONE) || mi.has_suh;
    const bool has_pfx = (pfx[0] != '\0');
    velri_rc rc = VELRI_RC_OK;
    vtq_evict_coalescer ev = {.reader = reader};

    for (uint32_t e = 0U; e < num_experts; ++e) {
        char wname[VELRI_MANIFEST_NAME_MAX];
        int n = has_pfx ? snprintf(wname, sizeof(wname), "%s.%u.%s.weight", pfx, e, prj)
                        : snprintf(wname, sizeof(wname), "%u.%s.weight", e, prj);
        if (n <= 0 || (size_t)n >= sizeof(wname)) {
            rc = VELRI_RC_ERR_OVERFLOW;
            break;
        }
        vtq_trellis_weight_info qe;
        if (!velri_vtq_query_trellis_weight(reader, wname, &qe)) {
            rc = VELRI_RC_ERR_NOT_FOUND;
            break;
        }
        const void *w_data = nullptr;
        const void *d_row = nullptr;
        const void *slices = nullptr;
        const void *suh = nullptr;
        velri_format_tensor_desc data_td, drow_td, sl_td, suh_td;
        if (velri_vtq_find_tensor(reader, qe.data_name, &data_td, &w_data) != VELRI_RC_OK ||
            velri_vtq_find_tensor(reader, qe.d_row_name, &drow_td, &d_row) != VELRI_RC_OK ||
            velri_vtq_find_tensor(reader, qe.slices_name, &sl_td, &slices) != VELRI_RC_OK ||
            !w_data || !d_row || !slices) {
            rc = VELRI_RC_ERR_NOT_FOUND;
            break;
        }
        if (qe.has_suh &&
            (velri_vtq_find_tensor(reader, qe.suh_name, &suh_td, &suh) != VELRI_RC_OK || !suh)) {
            rc = VELRI_RC_ERR_NOT_FOUND;
            break;
        }
        vtq_trellis_dequant_host_f32((const uint8_t *)w_data, d_row,
                                     qe.d_row_dtype == VELRI_DTYPE_F16, (const int32_t *)slices,
                                     qe.num_slices, qe.slice_cols, reader->codecs, exp_rot,
                                     (uint32_t)out_m, qe.padded_k);
        float *dst_e = out_f32 + (size_t)e * out_m * out_k;
        for (size_t m = 0U; m < out_m; ++m) {
            const float *src_row = exp_rot + m * (size_t)qe.padded_k;
            float *dst_row = dst_e + m * out_k;
            if (need_unrot) {
                vtq_trellis_apply_rot_f32(src_row, qe.padded_k, suh,
                                          qe.suh_dtype == VELRI_DTYPE_F16, qe.rot_kind,
                                          qe.rot_block_size, qe.padded_k, true, row_tmp);
                memcpy(dst_row, row_tmp, out_k * sizeof(float));
            } else {
                memcpy(dst_row, src_row, out_k * sizeof(float));
            }
        }
        vtq_evict_span spans[4];
        uint32_t nspans = 0U;
        spans[nspans++] = (vtq_evict_span){data_td.shard_index, w_data, data_td.byte_size};
        spans[nspans++] = (vtq_evict_span){drow_td.shard_index, d_row, drow_td.byte_size};
        spans[nspans++] = (vtq_evict_span){sl_td.shard_index, slices, sl_td.byte_size};
        if (qe.has_suh) {
            spans[nspans++] = (vtq_evict_span){suh_td.shard_index, suh, suh_td.byte_size};
        }
        vtq_evict_push_sorted(&ev, spans, nspans);
    }
    vtq_evict_flush(&ev);

    free(exp_rot);
    free(row_tmp);
    return rc;
}

velri_rc velri_vtq_materialize_weight(const velri_format_reader *reader, const char *name,
                                      velri_dtype dst_dtype, uint32_t rank, const size_t *dims,
                                      void *dst, size_t dst_bytes) {
    if (!reader || !name || !dims || !dst) {
        return VELRI_RC_ERR_INVALID;
    }
    if (reader->num_codecs == 0U) {
        return VELRI_RC_ERR_NOT_FOUND;
    }
    if (velri_vtq_has_suffix(name, ".vtq_moe.data")) {
        return vtq_materialize_moe_data(reader, name, dst_dtype, rank, dims, dst, dst_bytes);
    }
    if (velri_vtq_has_suffix(name, ".vtq_moe.meta")) {
        return vtq_materialize_moe_meta(reader, name, dst_dtype, rank, dims, dst, dst_bytes);
    }
    if (velri_vtq_has_suffix(name, ".vtq_moe.deq")) {
        return vtq_materialize_moe_deq(reader, name, dst_dtype, rank, dims, dst, dst_bytes);
    }
    if (!velri_vtq_has_suffix(name, ".vtq.deq")) {
        return VELRI_RC_ERR_NOT_FOUND;
    }
    size_t nlen = strlen(name);
    size_t base_len = nlen - 8U; /* strip ".vtq.deq" */
    if (base_len == 0U || base_len > (size_t)INT_MAX) {
        return VELRI_RC_ERR_NOT_FOUND;
    }
    char logical_name[VELRI_MANIFEST_NAME_MAX];
    int n = snprintf(logical_name, sizeof(logical_name), "%.*s.weight", (int)base_len, name);
    if (n <= 0 || (size_t)n >= sizeof(logical_name)) {
        return VELRI_RC_ERR_OVERFLOW;
    }
    vtq_trellis_weight_info qi;
    if (!velri_vtq_query_trellis_weight(reader, logical_name, &qi)) {
        return VELRI_RC_ERR_NOT_FOUND;
    }
    if (dst_dtype != VELRI_DTYPE_F32 || rank != 2U || dims[0] == 0U ||
        dims[0] > (size_t)qi.padded_m || dims[1] != (size_t)qi.padded_k ||
        (qi.orig_m != 0U && dims[0] > (size_t)qi.orig_m)) {
        return VELRI_RC_ERR_INVALID;
    }
    if (dims[0] > SIZE_MAX / dims[1] || (dims[0] * dims[1]) > SIZE_MAX / sizeof(float) ||
        dst_bytes != dims[0] * dims[1] * sizeof(float)) {
        return VELRI_RC_ERR_INVALID;
    }

    const void *w_data = nullptr;
    const void *d_row = nullptr;
    const void *slices = nullptr;
    velri_format_tensor_desc data_desc, drow_desc, slices_desc;
    if (velri_vtq_find_tensor(reader, qi.data_name, &data_desc, &w_data) != VELRI_RC_OK ||
        velri_vtq_find_tensor(reader, qi.d_row_name, &drow_desc, &d_row) != VELRI_RC_OK ||
        velri_vtq_find_tensor(reader, qi.slices_name, &slices_desc, &slices) != VELRI_RC_OK ||
        !w_data || !d_row || !slices) {
        return VELRI_RC_ERR_NOT_FOUND;
    }
    vtq_trellis_dequant_host_f32((const uint8_t *)w_data, d_row, qi.d_row_dtype == VELRI_DTYPE_F16,
                                 (const int32_t *)slices, qi.num_slices, qi.slice_cols,
                                 reader->codecs, (float *)dst, (uint32_t)dims[0], qi.padded_k);
    velri_vtq_release_host_pages(reader, w_data, data_desc.byte_size);
    velri_vtq_release_host_pages(reader, d_row, drow_desc.byte_size);
    velri_vtq_release_host_pages(reader, slices, slices_desc.byte_size);
    return VELRI_RC_OK;
}
