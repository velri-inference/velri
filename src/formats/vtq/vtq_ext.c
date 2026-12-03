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
#include <string.h>

/*
 * `.vtq` External Operation Plugin (`vtq.trellis_16x256`) & Graph Builder Hook.
 *
 * Bridges `.vtq` container metadata, host C23/AVX2 Trellis kernels, and SPIR-V BDA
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
    uint64_t w_data;
    uint64_t d_row;
    uint64_t slices;
    uint64_t codecs;
    uint64_t w_f16_out;
    uint32_t orig_m;
    uint32_t padded_m;
    uint32_t padded_k;
    uint32_t num_slices;
    uint32_t slice_cols;
    uint32_t d_row_is_f16;
} vtq_spv_dequant_args;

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

static_assert(sizeof(vtq_spv_linear_args) == 96U, "vtq_spv_linear_args size");
static_assert(offsetof(vtq_spv_linear_args, rows) == 56U, "linear.rows offset");
static_assert(offsetof(vtq_spv_linear_args, flags) == 92U, "linear.flags offset");
static_assert(sizeof(vtq_spv_dequant_args) == 64U, "vtq_spv_dequant_args size");
static_assert(offsetof(vtq_spv_dequant_args, orig_m) == 40U, "dequant.orig_m offset");
static_assert(offsetof(vtq_spv_dequant_args, d_row_is_f16) == 60U, "dequant.d_row_is_f16 offset");
static_assert(sizeof(vtq_spv_gather_args) == 80U, "vtq_spv_gather_args size");
static_assert(offsetof(vtq_spv_gather_args, rows) == 48U, "gather.rows offset");
static_assert(offsetof(vtq_spv_gather_args, d_row_is_f16) == 72U, "gather.d_row_is_f16 offset");
static_assert(sizeof(vtq_spv_linear_args) <= VELRI_EXT_SPIRV_MAX_PC_BYTES, "pc limit");
static_assert(sizeof(vtq_spv_gather_args) <= VELRI_EXT_SPIRV_MAX_PC_BYTES, "gather pc limit");

static inline bool vtq_mul_overflow_size(size_t a, size_t b, size_t *out) {
    if (a != 0U && b > SIZE_MAX / a) {
        return true;
    }
    *out = a * b;
    return false;
}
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

#if VELRI_VTQ_X86_AVX2
    if ((ctx->host_isa_mask & VELRI_EXT_HOST_ISA_AVX2) != 0U) {
        vtq_trellis_linear_avx2_f32(x, xs, x_cols, w_data, bias, d_row, dr_f16, slices, num_slices,
                                    slice_cols, codecs, y, ys, ctx->active_rows, orig_m, p.padded_k,
                                    bg0, bg1);
        return;
    }
#endif
    vtq_trellis_linear_portable_f32(x, xs, x_cols, w_data, bias, d_row, dr_f16, slices, num_slices,
                                    slice_cols, codecs, y, ys, ctx->active_rows, orig_m, p.padded_k,
                                    bg0, bg1);
}
#endif /* VELRI_VTQ_HAS_HOST_EXT */

#if VELRI_VTQ_HAS_SPIRV_EXT
static const velri_ext_spirv_shader k_vtq_trellis_shaders[2] = {
    {
        .entry_name = "main",
        .spirv_words = spv_vtq_trellis_linear_f32,
        .spirv_bytes = spv_vtq_trellis_linear_f32_bytes,
        .req_caps = VELRI_EXT_SPIRV_CAP_FP16_INT8,
    },
    {
        .entry_name = "main",
        .spirv_words = spv_vtq_trellis_dequant_f16,
        .spirv_bytes = spv_vtq_trellis_dequant_f16_bytes,
        .req_caps = VELRI_EXT_SPIRV_CAP_FP16_INT8,
    },
};

static bool vtq_trellis_prefill_eligible(uint32_t rows, uint32_t orig_m, uint32_t padded_k,
                                         const velri_ext_spirv_caps *caps, size_t *out_deq_bytes) {
    size_t deq_bytes = 0U;
    if (rows < 64U || (caps->caps_mask & VELRI_EXT_SPIRV_CAP_COOPMAT_F16) == 0U ||
        vtq_mul_overflow_size((size_t)orig_m, (size_t)padded_k, &deq_bytes) ||
        vtq_mul_overflow_size(deq_bytes, sizeof(uint16_t), &deq_bytes) ||
        deq_bytes > caps->max_scratch_bytes ||
        (padded_k / VTQ_TRELLIS_TILE_COLS) > caps->max_wg_count[1] ||
        vtq_div_ceil_u32(orig_m, 64U) > caps->max_wg_count[0] ||
        vtq_div_ceil_u32(rows, 64U) > caps->max_wg_count[1]) {
        return false;
    }
    *out_deq_bytes = deq_bytes;
    return true;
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
    size_t deq_bytes = 0U;
    if (vtq_trellis_prefill_eligible(rows, orig_m, p.padded_k, caps, &deq_bytes)) {
        *out_scratch_bytes = deq_bytes;
        *out_builtin_mask = VELRI_EXT_SPIRV_BUILTIN_BIT_GEMM_F32X_F16W;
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

    size_t deq_bytes = 0U;
    if (ctx->allow_scratch &&
        vtq_trellis_prefill_eligible(rows, orig_m, p.padded_k, &ctx->caps, &deq_bytes) &&
        ctx->scratch_bda != 0ULL && ctx->scratch_bytes >= deq_bytes) {
        vtq_spv_dequant_args dargs = {
            .w_data = ctx->input_bda[1],
            .d_row = ctx->input_bda[3],
            .slices = ctx->input_bda[4],
            .codecs = ctx->input_bda[5],
            .w_f16_out = ctx->scratch_bda,
            .orig_m = orig_m,
            .padded_m = p.padded_m,
            .padded_k = p.padded_k,
            .num_slices = (uint32_t)op->inputs[4].dims[0],
            .slice_cols = (uint32_t)op->inputs[4].dims[1],
            .d_row_is_f16 = dr_f16 ? 1U : 0U,
        };
        velri_ext_gemm_f32x_f16w_args gargs = {
            .x = ctx->input_bda[0],
            .w = ctx->scratch_bda,
            .bias = has_bias ? ctx->input_bda[2] : 0ULL,
            .y = ctx->output_bda[0],
            .rows = rows,
            .m = orig_m,
            .k = x_cols,
            .x_stride = xs,
            .w_stride = p.padded_k,
            .y_stride = ys,
            .flags = has_bias ? VELRI_EXT_GEMM_FLAG_BIAS : 0U,
            .pad = 0U,
        };
        vtq_fill_spv_stage(&out_stages[0], 1U, vtq_div_ceil_u32(orig_m, VTQ_TRELLIS_SUPER_ROWS),
                           p.padded_k / VTQ_TRELLIS_TILE_COLS, 1U, &dargs, sizeof(dargs));
        vtq_fill_spv_stage(&out_stages[1], VELRI_EXT_SPIRV_BUILTIN_GEMM_F32X_F16W,
                           vtq_div_ceil_u32(orig_m, 64U), vtq_div_ceil_u32(rows, 64U), 1U, &gargs,
                           sizeof(gargs));
        *out_num_stages = 2U;
        *out_scratch_used_bytes = deq_bytes;
        return VELRI_OK;
    }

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
        .flags = (has_bias ? 1U : 0U) | (dr_f16 ? 2U : 0U),
    };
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
    .num_shaders = 2U,
    .query = vtq_trellis_spirv_query,
    .encode = vtq_trellis_spirv_encode,
};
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

typedef struct {
    const velri_format_reader *reader;
    velri_ext_op_id trellis_op_id;
    velri_ext_op_id gather_op_id;
    uint64_t linear_provider_mask; /* Bit d => device d natively supports trellis_op_id */
    uint64_t gather_provider_mask; /* Bit d => device d natively supports gather_op_id */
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
                                             velri_device_id dev,
                                             velri_format_probe_graph_fn probe_fn,
                                             void *probe_user) {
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
            st = probe_fn ? probe_fn(vl_ctx, g, probe_user)
                          : velri_format_device_supports_graph(vl_ctx, g);
        }
    }
    velri_graph_destroy(g);
    return st;
}

static velri_status vtq_probe_trellis_gather(velri_context *vl_ctx, velri_ext_op_id gather_id,
                                             velri_device_id dev,
                                             velri_format_probe_graph_fn probe_fn,
                                             void *probe_user) {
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
            st = probe_fn ? probe_fn(vl_ctx, g, probe_user)
                          : velri_format_device_supports_graph(vl_ctx, g);
        }
    }
    velri_graph_destroy(g);
    return st;
}

static velri_tensor vtq_weight_or_shared(velri_builder *b, const char *name, velri_dtype dtype,
                                         uint32_t rank, const size_t *dims, bool allow_shared) {
    return (velri_b_has_manifest(b) && allow_shared)
               ? velri_b_weight_shared(b, name, dtype, rank, dims)
               : velri_b_weight(b, name, dtype, rank, dims);
}

static bool vtq_bind_trellis_weights(velri_builder *b, const vtq_trellis_weight_info *qi,
                                     bool allow_shared, velri_tensor *w_data,
                                     velri_tensor *w_d_row, velri_tensor *w_slices,
                                     velri_tensor *w_codecs, velri_tensor *w_suh) {
    const size_t data_dims[1] = {qi->data_bytes};
    const size_t dr_dims[1] = {(size_t)qi->padded_m};
    const size_t sl_dims[2] = {(size_t)qi->num_slices, (size_t)qi->slice_cols};
    const size_t cb_dims[1] = {(size_t)qi->num_codecs * sizeof(vtq_trellis_codec_entry)};
    *w_data = vtq_weight_or_shared(b, qi->data_name, VELRI_DTYPE_U8, 1U, data_dims, allow_shared);
    *w_d_row =
        vtq_weight_or_shared(b, qi->d_row_name, qi->d_row_dtype, 1U, dr_dims, allow_shared);
    *w_slices =
        vtq_weight_or_shared(b, qi->slices_name, VELRI_DTYPE_I32, 2U, sl_dims, allow_shared);
    *w_codecs = vtq_weight_or_shared(b, qi->codecs_name, VELRI_DTYPE_U8, 1U, cb_dims, true);
    *w_suh = VELRI_TENSOR_NONE;
    if (qi->has_suh) {
        const size_t suh_dims[1] = {(size_t)qi->padded_k};
        *w_suh = vtq_weight_or_shared(b, qi->suh_name, qi->suh_dtype, 1U, suh_dims, allow_shared);
    }
    return velri_b_status(b) == VELRI_OK;
}

static velri_tensor vtq_apply_forward_rot(velri_builder *b, velri_tensor x_f32, velri_tensor w_suh,
                                          const vtq_trellis_weight_info *qi,
                                          bool require_padded_width) {
    if (qi->rot_kind == VTQ_ROT_INNER_DCT) {
        return velri_b_fwht(b, x_f32, w_suh, 0U, (size_t)qi->padded_k, false);
    }
    if (qi->rot_kind == VTQ_ROT_BLOCK_FWHT) {
        if (qi->rot_block_size == 0U) {
            velri_b_set_error(b, VELRI_ERR_INVALID);
            return VELRI_TENSOR_NONE;
        }
        return velri_b_fwht(b, x_f32, w_suh, (size_t)qi->rot_block_size, (size_t)qi->padded_k,
                            false);
    }
    if (qi->rot_kind == VTQ_ROT_NONE) {
        if (w_suh.valid || (require_padded_width && x_f32.dims[1] < (size_t)qi->padded_k)) {
            return velri_b_fwht(b, x_f32, w_suh, 1U, (size_t)qi->padded_k, false);
        }
        return x_f32;
    }
    velri_b_set_error(b, VELRI_ERR_UNSUPPORTED);
    return VELRI_TENSOR_NONE;
}

static bool vtq_consumers_have_providers(const vtq_builder_attach_state *st, velri_builder *b,
                                         bool is_gather, bool is_tied, bool *out_use_provider) {
    if (!st->query_consumers) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return false;
    }
    velri_format_weight_consumers c = {0};
    velri_status qst = st->query_consumers(b, is_gather, is_tied, st->query_consumers_user, &c);
    if (qst != VELRI_OK) {
        velri_b_set_error(b, qst);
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

static bool vtq_custom_linear_cb(velri_builder *b, const char *logical_weight_name,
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
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return true;
    }

    bool use_provider = false;
    if (!vtq_consumers_have_providers(&st, b, false, is_tied, &use_provider)) {
        return true;
    }

    velri_tensor w_bias = VELRI_TENSOR_NONE;
    if (bias_name_or_null) {
        const size_t bias_dims[1] = {out_dim};
        w_bias = velri_b_weight(b, bias_name_or_null, VELRI_DTYPE_F32, 1U, bias_dims);
        if (velri_b_status(b) != VELRI_OK) {
            return true;
        }
    }

    if (!use_provider) {
        /* Pure-MatOp fallback: bind host-dequantized F32 weight `[out_dim, padded_k]` + FWHT + LINEAR. */
        char deq_name[VELRI_MANIFEST_NAME_MAX];
        if (!vtq_format_deq_name(logical_weight_name, deq_name)) {
            velri_b_set_error(b, VELRI_ERR_OVERFLOW);
            return true;
        }
        const size_t deq_dims[2] = {out_dim, (size_t)qi.padded_k};
        velri_tensor w_deq =
            vtq_weight_or_shared(b, deq_name, VELRI_DTYPE_F32, 2U, deq_dims, is_tied);
        velri_tensor w_suh = VELRI_TENSOR_NONE;
        if (qi.has_suh) {
            const size_t suh_dims[1] = {(size_t)qi.padded_k};
            w_suh = vtq_weight_or_shared(b, qi.suh_name, qi.suh_dtype, 1U, suh_dims, is_tied);
        }
        if (velri_b_status(b) != VELRI_OK) {
            return true;
        }
        velri_tensor x_in = vtq_apply_forward_rot(b, x_f32, w_suh, &qi, true);
        if (!x_in.valid) {
            return true;
        }
        *out_result = out_or_none.valid ? velri_b_linear_into(b, x_in, w_deq, w_bias, out_or_none)
                                        : velri_b_linear(b, x_in, w_deq, w_bias);
        return true;
    }

    velri_tensor w_data, w_d_row, w_slices, w_codecs, w_suh;
    if (!vtq_bind_trellis_weights(b, &qi, is_tied, &w_data, &w_d_row, &w_slices, &w_codecs,
                                  &w_suh)) {
        return true;
    }

    velri_tensor x_in = vtq_apply_forward_rot(b, x_f32, w_suh, &qi, false);
    if (!x_in.valid) {
        return true;
    }

    velri_tensor out = out_or_none;
    if (!out.valid) {
        const size_t out_dims[2] = {x_in.dims[0], out_dim};
        out = velri_b_scratch(b, VELRI_DTYPE_F32, 2U, out_dims);
        if (!out.valid) {
            return true;
        }
    }

    velri_tensor inputs[6] = {x_in, w_data, w_bias, w_d_row, w_slices, w_codecs};
    vtq_trellis_op_params params = {.padded_m = qi.padded_m, .padded_k = qi.padded_k};
    *out_result = velri_b_custom_op(b, st.trellis_op_id, inputs, 6U, out, &params,
                                    (uint32_t)sizeof(params), x_in.is_seq_dynamic);
    return true;
}

static bool vtq_custom_gather_cb(velri_builder *b, const char *logical_weight_name,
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
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return true;
    }

    bool use_provider = false;
    if (!vtq_consumers_have_providers(&st, b, true, true, &use_provider)) {
        return true;
    }

    velri_tensor w_suh = VELRI_TENSOR_NONE;
    velri_tensor out_rot = VELRI_TENSOR_NONE;
    if (!use_provider) {
        /* Pure-MatOp fallback: bind host-dequantized F32 table `[vocab_size, padded_k]` + GATHER. */
        char deq_name[VELRI_MANIFEST_NAME_MAX];
        if (!vtq_format_deq_name(logical_weight_name, deq_name)) {
            velri_b_set_error(b, VELRI_ERR_OVERFLOW);
            return true;
        }
        const size_t deq_dims[2] = {vocab_size, (size_t)qi.padded_k};
        velri_tensor w_deq =
            vtq_weight_or_shared(b, deq_name, VELRI_DTYPE_F32, 2U, deq_dims, true);
        if (qi.has_suh) {
            const size_t suh_dims[1] = {(size_t)qi.padded_k};
            w_suh = vtq_weight_or_shared(b, qi.suh_name, qi.suh_dtype, 1U, suh_dims, true);
        }
        if (velri_b_status(b) != VELRI_OK) {
            return true;
        }
        out_rot = velri_b_embedding(b, w_deq, ids, 0U, max_seq_len);
    } else {
        velri_tensor w_data, w_d_row, w_slices, w_codecs;
        if (!vtq_bind_trellis_weights(b, &qi, true, &w_data, &w_d_row, &w_slices, &w_codecs,
                                      &w_suh)) {
            return true;
        }
        const size_t rot_dims[2] = {max_seq_len, (size_t)qi.padded_k};
        out_rot = velri_b_scratch(b, VELRI_DTYPE_F32, 2U, rot_dims);
        if (!out_rot.valid) {
            return true;
        }
        velri_tensor inputs[5] = {ids, w_data, w_d_row, w_slices, w_codecs};
        vtq_trellis_gather_params params = {
            .orig_m = (uint32_t)vocab_size,
            .padded_m = qi.padded_m,
            .padded_k = qi.padded_k,
        };
        out_rot = velri_b_custom_op(b, st.gather_op_id, inputs, 5U, out_rot, &params,
                                    (uint32_t)sizeof(params), true);
    }
    if (!out_rot.valid) {
        return true;
    }

    velri_tensor out = out_rot;
    if (qi.rot_kind == VTQ_ROT_INNER_DCT) {
        out = velri_b_fwht(b, out_rot, w_suh, 0U, (size_t)qi.padded_k, true);
        if (out.valid && dim < (size_t)qi.padded_k) {
            out = velri_b_fwht(b, out, VELRI_TENSOR_NONE, 1U, dim, false);
        }
    } else if (qi.rot_kind == VTQ_ROT_BLOCK_FWHT) {
        if (qi.rot_block_size == 0U) {
            velri_b_set_error(b, VELRI_ERR_INVALID);
            return true;
        }
        out = velri_b_fwht(b, out_rot, w_suh, (size_t)qi.rot_block_size, (size_t)qi.padded_k, true);
        if (out.valid && dim < (size_t)qi.padded_k) {
            out = velri_b_fwht(b, out, VELRI_TENSOR_NONE, 1U, dim, false);
        }
    } else if (qi.rot_kind == VTQ_ROT_NONE) {
        if (w_suh.valid || dim < (size_t)qi.padded_k) {
            velri_tensor suh_eff =
                (w_suh.valid && dim < (size_t)qi.padded_k)
                    ? velri_b_subview_1d(b, w_suh, 0U, dim)
                    : w_suh;
            out = velri_b_fwht(b, out_rot, suh_eff, 1U, dim, true);
        }
    } else {
        velri_b_set_error(b, VELRI_ERR_UNSUPPORTED);
        return true;
    }
    if (!out.valid) {
        return true;
    }
    *out_result = out;
    return true;
}

velri_rc velri_vtq_attach_builder(const velri_format_reader *reader, velri_context *vl_ctx,
                                  velri_builder *b, const velri_format_attach_opts *opts,
                                  velri_format_builder_ctx *bctx) {
    if (!reader || !vl_ctx || !b || !opts || !opts->query_consumers || !bctx) {
        return VELRI_RC_ERR_INVALID;
    }
    if (reader->num_codecs == 0U) {
        return VELRI_RC_OK;
    }
    velri_ext_op_id trellis_id = VELRI_EXT_OP_INVALID_ID;
    velri_ext_op_id gather_id = VELRI_EXT_OP_INVALID_ID;
    velri_status st = velri_vtq_register_ext_ops(vl_ctx, &trellis_id);
    if (st == VELRI_OK) {
        st = velri_vtq_register_gather_ext_op(vl_ctx, &gather_id);
    }
    if (st != VELRI_OK) {
        return velri_format_rc_from_status(st);
    }

    const uint64_t disabled_mask = opts->disabled_provider_mask;
    uint64_t linear_mask = 0U;
    uint64_t gather_mask = 0U;
    uint32_t ndev = velri_context_device_count(vl_ctx);
    if (ndev > 64U) ndev = 64U;
    for (uint32_t d = 0U; d < ndev; ++d) {
        if ((disabled_mask & (UINT64_C(1) << d)) != 0U) {
            continue;
        }
        velri_status pst = vtq_probe_trellis_linear(vl_ctx, trellis_id, d, opts->probe_graph,
                                                    opts->probe_graph_user);
        if (pst == VELRI_OK) {
            linear_mask |= (UINT64_C(1) << d);
        } else if (pst != VELRI_ERR_UNSUPPORTED) {
            return velri_format_rc_from_status(pst);
        }
        pst = vtq_probe_trellis_gather(vl_ctx, gather_id, d, opts->probe_graph,
                                       opts->probe_graph_user);
        if (pst == VELRI_OK) {
            gather_mask |= (UINT64_C(1) << d);
        } else if (pst != VELRI_ERR_UNSUPPORTED) {
            return velri_format_rc_from_status(pst);
        }
    }

    vtq_builder_attach_state state = {
        .reader = reader,
        .trellis_op_id = trellis_id,
        .gather_op_id = gather_id,
        .linear_provider_mask = linear_mask,
        .gather_provider_mask = gather_mask,
        .query_consumers = opts->query_consumers,
        .query_consumers_user = opts->query_consumers_user,
    };
    memcpy(bctx->storage, &state, sizeof(state));
    velri_b_set_custom_linear(b, vtq_custom_linear_cb, bctx->storage);
    velri_b_set_custom_gather(b, vtq_custom_gather_cb, bctx->storage);
    return VELRI_RC_OK;
}

velri_rc velri_vtq_materialize_weight(const velri_format_reader *reader, const char *name,
                                      velri_dtype dst_dtype, uint32_t rank, const size_t *dims,
                                      void *dst, size_t dst_bytes) {
    if (!reader || !name || !dims || !dst) {
        return VELRI_RC_ERR_INVALID;
    }
    if (reader->num_codecs == 0U || !velri_vtq_has_suffix(name, ".vtq.deq")) {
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
