#include "formats/exl3/exl3_internal.h"

#if __has_include(<velri_lib/backend_cpu_ext.h>)
#include <velri_lib/backend_cpu_ext.h>
#define VELRI_EXL3_HAS_HOST_EXT 1
#else
#define VELRI_EXL3_HAS_HOST_EXT 0
#endif

#if VELRI_EXL3_HAS_SPIRV && __has_include(<velri_lib/backend_vulkan_ext.h>)
#include <velri_lib/backend_vulkan_ext.h>
#include "exl3_spv.h"
#define VELRI_EXL3_HAS_SPIRV_EXT 1
#else
#define VELRI_EXL3_HAS_SPIRV_EXT 0
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * EXL3 Custom Operation Plugin (`exl3.linear`, `exl3.moe_linear`, & `exl3.gated_linear`) &
 * Graph Builder Hooks.
 *
 * Bridges EXL3 safetensors weights, multi-ISA C23 CPU kernels (`avx512vnni`/`avx512`/`avx2`/`base`),
 * and Vulkan SPIR-V BDA compute shaders (`mul1` `dotPacked4x8EXT`, `mcg`/`3inst` FP32, and
 * Reconstruct-F16 + Built-in CoopMat F16 prefill) into `velri-lib` via `velri_ext_op_desc`.
 */

/* ---- Structural & Bind Validators ---- */

static size_t exl3_expected_trellis_bytes(uint32_t in_dim, uint32_t out_dim, uint32_t k2) {
    return (size_t)(in_dim / EXL3_TILE_DIM) * (size_t)(out_dim / EXL3_TILE_DIM) *
           exl3_tile_bytes(k2);
}

/* MoE stack geometry:
 *   - `FUSED_GU`:  `2E` slabs of width `out_dim / 2` (outputs `[T, R, out_dim]`)
 *   - `!FUSED_GU`: `E`  slabs of width `out_dim`     (outputs `[T, R, out_dim]` or `[T, out_dim]`) */
static inline uint32_t exl3_moe_stack_experts(const exl3_moe_op_params *p) {
    return ((p->flags & EXL3_FLAG_FUSED_GU) != 0U) ? 2U * p->num_experts : p->num_experts;
}

static inline uint32_t exl3_moe_slab_dim(const exl3_moe_op_params *p) {
    return ((p->flags & EXL3_FLAG_FUSED_GU) != 0U) ? (p->out_dim / 2U) : p->out_dim;
}

static velri_status exl3_linear_validate_op(const velri_resolved_op *op, void *user_data) {
    (void)user_data;
    if (!op || op->num_inputs != 5U || op->num_outputs != 1U ||
        op->raw.attr.custom.params_size != sizeof(exl3_linear_op_params)) {
        return VELRI_ERR_INVALID;
    }
    exl3_linear_op_params p;
    memcpy(&p, op->raw.attr.custom.params, sizeof(p));
    if (p.in_dim == 0U || p.out_dim == 0U || (p.in_dim % EXL3_HAD_DIM) != 0U ||
        (p.out_dim % EXL3_HAD_DIM) != 0U || !exl3_k2_is_valid(p.k2, p.cb)) {
        return VELRI_ERR_INVALID;
    }
    const velri_tensor_view *x = &op->inputs[0];
    const velri_tensor_view *tr = &op->inputs[1];
    const velri_tensor_view *suh = &op->inputs[2];
    const velri_tensor_view *svh = &op->inputs[3];
    const velri_tensor_view *bias = &op->inputs[4];
    const velri_tensor_view *y = &op->outputs[0];

    if (!op->input_present[0] || x->dtype != VELRI_DTYPE_F32 || x->rank != 2U ||
        x->dims[1] != p.in_dim || x->strides[1] != 1U) {
        return VELRI_ERR_INVALID;
    }
    if (y->dtype != VELRI_DTYPE_F32 || y->rank != 2U || y->dims[0] != x->dims[0] ||
        y->dims[1] != p.out_dim || y->strides[1] != 1U) {
        return VELRI_ERR_INVALID;
    }
    const size_t expect_tr = exl3_expected_trellis_bytes(p.in_dim, p.out_dim, p.k2);
    if (!op->input_present[1] || tr->dtype != VELRI_DTYPE_U8 || tr->rank != 1U ||
        tr->dims[0] < expect_tr) {
        return VELRI_ERR_INVALID;
    }
    if (!op->input_present[2] || suh->dtype != VELRI_DTYPE_F16 || suh->rank != 1U ||
        suh->dims[0] != p.in_dim) {
        return VELRI_ERR_INVALID;
    }
    if (!op->input_present[3] || svh->dtype != VELRI_DTYPE_F16 || svh->rank != 1U ||
        svh->dims[0] != p.out_dim) {
        return VELRI_ERR_INVALID;
    }
    const bool has_bias = (p.flags & EXL3_FLAG_HAS_BIAS) != 0U;
    if (has_bias) {
        if (!op->input_present[4] || bias->dtype != VELRI_DTYPE_F32 || bias->rank != 1U ||
            bias->dims[0] != p.out_dim) {
            return VELRI_ERR_INVALID;
        }
    } else if (op->input_present[4]) {
        return VELRI_ERR_INVALID;
    }
    return VELRI_OK;
}

static velri_status exl3_gated_linear_validate_op(const velri_resolved_op *op, void *user_data) {
    (void)user_data;
    if (!op || op->num_inputs != 6U || op->num_outputs != 1U ||
        op->raw.attr.custom.params_size != sizeof(exl3_gated_linear_op_params)) {
        return VELRI_ERR_INVALID;
    }
    exl3_gated_linear_op_params p;
    memcpy(&p, op->raw.attr.custom.params, sizeof(p));
    const uint32_t act_bits = p.flags & EXL3_FLAG_ACT_GATED_MASK;
    if (p.in_dim == 0U || p.out_dim == 0U || (p.in_dim % EXL3_HAD_DIM) != 0U ||
        (p.out_dim % EXL3_HAD_DIM) != 0U || !exl3_k2_is_valid(p.k2_gate, p.cb_gate) ||
        !exl3_k2_is_valid(p.k2_up, p.cb_up) ||
        (act_bits != EXL3_FLAG_ACT_SILU_GATED && act_bits != EXL3_FLAG_ACT_GELU_GATED)) {
        return VELRI_ERR_INVALID;
    }
    const velri_tensor_view *x = &op->inputs[0];
    const velri_tensor_view *tr_g = &op->inputs[1];
    const velri_tensor_view *tr_u = &op->inputs[2];
    const velri_tensor_view *sc_gu = &op->inputs[3];
    const velri_tensor_view *bg = &op->inputs[4];
    const velri_tensor_view *bu = &op->inputs[5];
    const velri_tensor_view *y = &op->outputs[0];

    if (!op->input_present[0] || x->dtype != VELRI_DTYPE_F32 || x->rank != 2U ||
        x->dims[1] != p.in_dim || x->strides[1] != 1U) {
        return VELRI_ERR_INVALID;
    }
    if (y->dtype != VELRI_DTYPE_F32 || y->rank != 2U || y->dims[0] != x->dims[0] ||
        y->dims[1] != p.out_dim || y->strides[1] != 1U) {
        return VELRI_ERR_INVALID;
    }
    const size_t expect_tr_g = exl3_expected_trellis_bytes(p.in_dim, p.out_dim, p.k2_gate);
    const size_t expect_tr_u = exl3_expected_trellis_bytes(p.in_dim, p.out_dim, p.k2_up);
    if (!op->input_present[1] || tr_g->dtype != VELRI_DTYPE_U8 || tr_g->rank != 1U ||
        tr_g->dims[0] < expect_tr_g) {
        return VELRI_ERR_INVALID;
    }
    if (!op->input_present[2] || tr_u->dtype != VELRI_DTYPE_U8 || tr_u->rank != 1U ||
        tr_u->dims[0] < expect_tr_u) {
        return VELRI_ERR_INVALID;
    }
    const size_t expect_sc = 2U * (size_t)p.in_dim + 2U * (size_t)p.out_dim;
    if (!op->input_present[3] || sc_gu->dtype != VELRI_DTYPE_F16 || sc_gu->rank != 1U ||
        sc_gu->dims[0] != expect_sc) {
        return VELRI_ERR_INVALID;
    }
    const bool has_bias = (p.flags & EXL3_FLAG_HAS_BIAS) != 0U;
    if (has_bias) {
        if (!op->input_present[4] && !op->input_present[5]) {
            return VELRI_ERR_INVALID;
        }
        if (op->input_present[4] &&
            (bg->dtype != VELRI_DTYPE_F32 || bg->rank != 1U || bg->dims[0] != p.out_dim)) {
            return VELRI_ERR_INVALID;
        }
        if (op->input_present[5] &&
            (bu->dtype != VELRI_DTYPE_F32 || bu->rank != 1U || bu->dims[0] != p.out_dim)) {
            return VELRI_ERR_INVALID;
        }
    } else if (op->input_present[4] || op->input_present[5]) {
        return VELRI_ERR_INVALID;
    }
    return VELRI_OK;
}

static velri_status exl3_moe_validate_op(const velri_resolved_op *op, void *user_data) {
    (void)user_data;
    if (!op || op->num_inputs != 6U || op->num_outputs != 1U ||
        op->raw.attr.custom.params_size != sizeof(exl3_moe_op_params)) {
        return VELRI_ERR_INVALID;
    }
    exl3_moe_op_params p;
    memcpy(&p, op->raw.attr.custom.params, sizeof(p));
    const bool fused = (p.flags & EXL3_FLAG_FUSED_GU) != 0U;
    const uint32_t act_bits = p.flags & EXL3_FLAG_ACT_GATED_MASK;
    if (act_bits == EXL3_FLAG_ACT_GATED_MASK || (fused && act_bits != 0U)) {
        return VELRI_ERR_INVALID;
    }
    if (p.num_experts == 0U || p.in_dim == 0U || p.out_dim == 0U ||
        (p.in_dim % EXL3_HAD_DIM) != 0U || (p.out_dim % EXL3_HAD_DIM) != 0U ||
        (exl3_moe_slab_dim(&p) % EXL3_HAD_DIM) != 0U || (fused && (p.out_dim % 2U) != 0U)) {
        return VELRI_ERR_INVALID;
    }
    const velri_tensor_view *x = &op->inputs[0];
    const velri_tensor_view *ids = &op->inputs[1];
    const velri_tensor_view *wts = &op->inputs[2];
    const velri_tensor_view *tr = &op->inputs[3];
    const velri_tensor_view *scales = &op->inputs[4];
    const velri_tensor_view *meta = &op->inputs[5];
    const velri_tensor_view *y = &op->outputs[0];

    const bool reduce_sum = (p.flags & EXL3_FLAG_REDUCE_SUM) != 0U;
    const bool x_is_3d = (p.flags & EXL3_FLAG_X_IS_3D) != 0U;
    if (fused && reduce_sum) {
        return VELRI_ERR_INVALID;
    }
    const uint32_t stack_e = exl3_moe_stack_experts(&p);
    const uint32_t slab_dim = exl3_moe_slab_dim(&p);

    if (!op->input_present[1] || ids->dtype != VELRI_DTYPE_I32 || ids->rank != 2U ||
        ids->strides[1] != 1U) {
        return VELRI_ERR_INVALID;
    }
    const size_t t_dim = ids->dims[0];
    const size_t r_dim = ids->dims[1];
    if (t_dim == 0U || r_dim == 0U) {
        return VELRI_ERR_INVALID;
    }
    if (!op->input_present[0] || x->dtype != VELRI_DTYPE_F32) {
        return VELRI_ERR_INVALID;
    }
    const size_t expect_x_cols = (act_bits != 0U) ? (2U * (size_t)p.in_dim) : (size_t)p.in_dim;
    if (x_is_3d) {
        if (x->rank != 3U || x->dims[0] != t_dim || x->dims[1] != r_dim ||
            x->dims[2] != expect_x_cols || x->strides[2] != 1U) {
            return VELRI_ERR_INVALID;
        }
    } else {
        if (x->rank != 2U || x->dims[0] != t_dim || x->dims[1] != expect_x_cols ||
            x->strides[1] != 1U) {
            return VELRI_ERR_INVALID;
        }
    }
    if (op->input_present[2]) {
        if (wts->dtype != VELRI_DTYPE_F32 || wts->rank != 2U || wts->dims[0] != t_dim ||
            wts->dims[1] != r_dim || wts->strides[1] != 1U) {
            return VELRI_ERR_INVALID;
        }
    }
    if (!op->input_present[3] || tr->dtype != VELRI_DTYPE_U8 || tr->rank != 1U ||
        tr->dims[0] == 0U) {
        return VELRI_ERR_INVALID;
    }
    const size_t expect_scales = (size_t)stack_e * ((size_t)p.in_dim + (size_t)slab_dim);
    if (!op->input_present[4] || scales->dtype != VELRI_DTYPE_F16 || scales->rank != 1U ||
        scales->dims[0] != expect_scales) {
        return VELRI_ERR_INVALID;
    }
    if (!op->input_present[5] || meta->dtype != VELRI_DTYPE_U8 || meta->rank != 1U ||
        meta->dims[0] != (size_t)stack_e * sizeof(exl3_moe_expert_meta)) {
        return VELRI_ERR_INVALID;
    }
    if (y->dtype != VELRI_DTYPE_F32) {
        return VELRI_ERR_INVALID;
    }
    if (reduce_sum) {
        if (y->rank != 2U || y->dims[0] != t_dim || y->dims[1] != p.out_dim ||
            y->strides[1] != 1U) {
            return VELRI_ERR_INVALID;
        }
    } else {
        if (y->rank != 3U || y->dims[0] != t_dim || y->dims[1] != r_dim ||
            y->dims[2] != p.out_dim || y->strides[2] != 1U) {
            return VELRI_ERR_INVALID;
        }
    }
    return VELRI_OK;
}

static velri_status exl3_moe_validate_bind(const velri_ext_bind_check_ctx *ctx) {
    if (!ctx || !ctx->op || ctx->binding_input_idx != 5U) {
        return VELRI_OK;
    }
    exl3_moe_op_params p;
    memcpy(&p, ctx->op->raw.attr.custom.params, sizeof(p));
    const size_t tr_bytes = ctx->op->inputs[3].dims[0];
    const uint32_t stack_e = exl3_moe_stack_experts(&p);
    const size_t meta_bytes = (size_t)stack_e * sizeof(exl3_moe_expert_meta);
    if (!ctx->host_ptrs[5] || ctx->byte_sizes[5] < meta_bytes) {
        return VELRI_ERR_INVALID;
    }
    const exl3_moe_expert_meta *meta = (const exl3_moe_expert_meta *)ctx->host_ptrs[5];
    for (uint32_t e = 0U; e < stack_e; ++e) {
        if (!exl3_k2_is_valid(meta[e].k2, meta[e].cb)) {
            return VELRI_ERR_INVALID;
        }
        if (p.cb_mask != 0U && (meta[e].cb >= 32U || (p.cb_mask & (1U << meta[e].cb)) == 0U)) {
            return VELRI_ERR_INVALID;
        }
        if (p.k2_mask != 0U && (meta[e].k2 >= 32U || (p.k2_mask & (1U << meta[e].k2)) == 0U)) {
            return VELRI_ERR_INVALID;
        }
        if ((meta[e].trellis_byte_off & 15ULL) != 0ULL) {
            return VELRI_ERR_INVALID;
        }
        const size_t eb = exl3_expected_trellis_bytes(p.in_dim, exl3_moe_slab_dim(&p), meta[e].k2);
        if (meta[e].trellis_byte_off > (uint64_t)tr_bytes ||
            (uint64_t)eb > (uint64_t)tr_bytes - meta[e].trellis_byte_off) {
            return VELRI_ERR_INVALID;
        }
    }
    return VELRI_OK;
}

/* ---- CPU Host Provider (`VELRI_EXT_ABI_HOST_V1`) ---- */

#if VELRI_EXL3_HAS_HOST_EXT

static velri_status exl3_host_query(const velri_resolved_op *op, void *user_data) {
    (void)op;
    (void)user_data;
    return VELRI_OK;
}

static void exl3_host_linear_exec(const velri_ext_host_exec_ctx *ctx, size_t worker_id,
                                  size_t num_workers) {
    const velri_resolved_op *op = ctx->op;
    exl3_linear_op_params p;
    memcpy(&p, op->raw.attr.custom.params, sizeof(p));
    const size_t rows = (ctx->active_rows > 0U && ctx->active_rows <= op->inputs[0].dims[0])
                            ? (size_t)ctx->active_rows
                            : op->inputs[0].dims[0];
    const float *x = (const float *)ctx->inputs[0];
    const uint16_t *tr = (const uint16_t *)ctx->inputs[1];
    const uint16_t *suh = (const uint16_t *)ctx->inputs[2];
    const uint16_t *svh = (const uint16_t *)ctx->inputs[3];
    const float *bias = ((p.flags & EXL3_FLAG_HAS_BIAS) != 0U) ? (const float *)ctx->inputs[4]
                                                               : nullptr;
    float *y = (float *)ctx->outputs[0];

    velri_exl3_cpu_linear_dispatch(ctx->host_isa_mask, x, rows, (uint32_t)op->inputs[0].strides[0],
                                   tr, suh, svh, bias, y, (uint32_t)op->outputs[0].strides[0],
                                   p.in_dim, p.out_dim, p.k2, p.cb, worker_id, num_workers);
}

static void exl3_host_gated_linear_exec(const velri_ext_host_exec_ctx *ctx, size_t worker_id,
                                        size_t num_workers) {
    const velri_resolved_op *op = ctx->op;
    exl3_gated_linear_op_params p;
    memcpy(&p, op->raw.attr.custom.params, sizeof(p));
    const size_t rows = (ctx->active_rows > 0U && ctx->active_rows <= op->inputs[0].dims[0])
                            ? (size_t)ctx->active_rows
                            : op->inputs[0].dims[0];
    const float *x = (const float *)ctx->inputs[0];
    const uint16_t *tr_g = (const uint16_t *)ctx->inputs[1];
    const uint16_t *tr_u = (const uint16_t *)ctx->inputs[2];
    const uint16_t *sc_gu = (const uint16_t *)ctx->inputs[3];
    const float *bg = op->input_present[4] ? (const float *)ctx->inputs[4] : nullptr;
    const float *bu = op->input_present[5] ? (const float *)ctx->inputs[5] : nullptr;
    float *y = (float *)ctx->outputs[0];

    velri_exl3_cpu_gated_linear_dispatch(
        ctx->host_isa_mask, x, rows, (uint32_t)op->inputs[0].strides[0], tr_g, tr_u, sc_gu, bg, bu,
        y, (uint32_t)op->outputs[0].strides[0], p.in_dim, p.out_dim, p.k2_gate, p.cb_gate, p.k2_up,
        p.cb_up, p.flags, worker_id, num_workers);
}

static void exl3_host_moe_exec(const velri_ext_host_exec_ctx *ctx, size_t worker_id,
                               size_t num_workers) {
    const velri_resolved_op *op = ctx->op;
    exl3_moe_op_params p;
    memcpy(&p, op->raw.attr.custom.params, sizeof(p));
    const uint32_t active_t = (ctx->active_rows > 0U && ctx->active_rows <= op->inputs[1].dims[0])
                                  ? ctx->active_rows
                                  : (uint32_t)op->inputs[1].dims[0];
    const uint32_t r_count = (uint32_t)op->inputs[1].dims[1];
    const bool x_is_3d = (p.flags & EXL3_FLAG_X_IS_3D) != 0U;
    const bool reduce_sum = (p.flags & EXL3_FLAG_REDUCE_SUM) != 0U;

    const float *x = (const float *)ctx->inputs[0];
    const int32_t *ids = (const int32_t *)ctx->inputs[1];
    const float *wts = op->input_present[2] ? (const float *)ctx->inputs[2] : nullptr;
    const uint8_t *tr = (const uint8_t *)ctx->inputs[3];
    const uint16_t *suh = (const uint16_t *)ctx->inputs[4];
    const exl3_moe_expert_meta *meta = (const exl3_moe_expert_meta *)ctx->inputs[5];
    float *y = (float *)ctx->outputs[0];
    const uint32_t stack_e = exl3_moe_stack_experts(&p);
    const uint16_t *svh = suh + (size_t)stack_e * (size_t)p.in_dim;

    uint32_t flags = p.flags;
    if (wts != nullptr) {
        flags |= EXL3_FLAG_HAS_WEIGHTS;
    }

    velri_exl3_cpu_moe_dispatch(
        ctx->host_isa_mask, x, ids, wts, tr, suh, svh, meta, y, active_t, r_count, p.num_experts,
        p.in_dim, p.out_dim, (uint32_t)op->inputs[0].strides[0],
        x_is_3d ? (uint32_t)op->inputs[0].strides[1] : 0U, (uint32_t)op->inputs[1].strides[0],
        wts ? (uint32_t)op->inputs[2].strides[0] : 0U, (uint32_t)op->outputs[0].strides[0],
        reduce_sum ? 0U : (uint32_t)op->outputs[0].strides[1], flags, worker_id, num_workers);
}

#endif /* VELRI_EXL3_HAS_HOST_EXT */

/* ---- Vulkan SPIR-V Provider (`VELRI_EXT_ABI_SPIRV_BDA_V1`) ---- */

#if VELRI_EXL3_HAS_SPIRV_EXT

typedef struct {
    uint64_t x_addr;
    uint64_t suh_addr;
    uint64_t trellis_addr;
    uint64_t svh_addr;
    uint64_t bias_addr;
    uint64_t y_addr;
    uint64_t partials_addr;
    uint64_t counters_addr;
    uint32_t rows;
    uint32_t in_dim;
    uint32_t out_dim;
    uint32_t x_stride;
    uint32_t y_stride;
    uint32_t k2;
    uint32_t split_k;
    uint32_t flags;
} exl3_spv_gemv_mul1_args;

typedef struct {
    uint64_t x_addr;
    uint64_t trellis_addr;
    uint64_t suh_addr;
    uint64_t svh_addr;
    uint64_t bias_addr;
    uint64_t y_addr;
    uint32_t rows;
    uint32_t in_dim;
    uint32_t out_dim;
    uint32_t x_stride;
    uint32_t y_stride;
    uint32_t k2;
    uint32_t cb;
    uint32_t split_k;
    uint32_t flags;
    uint32_t pad;
} exl3_spv_gemv_fp_args;

typedef struct {
    uint64_t partials_addr;
    uint64_t svh_addr;
    uint64_t bias_addr;
    uint64_t y_addr;
    uint32_t rows;
    uint32_t out_dim;
    uint32_t y_stride;
    uint32_t split_k;
    uint32_t flags;
    uint32_t pad;
} exl3_spv_splitk_reduce_args;

typedef struct {
    uint64_t x_addr;
    uint64_t suh_addr;
    uint64_t out_f16_addr;
    uint32_t rows;
    uint32_t in_dim;
    uint32_t x_stride;
    uint32_t flags;
} exl3_spv_had128_f16_args;

typedef struct {
    uint64_t xh_f16_addr;
    uint64_t trellis_addr;
    uint64_t svh_addr;
    uint64_t bias_addr;
    uint64_t y_addr;
    uint32_t rows;
    uint32_t in_dim;
    uint32_t out_dim;
    uint32_t y_stride;
    uint32_t k2;
    uint32_t cb;
    uint32_t flags;
    uint32_t split_k;
} exl3_spv_gemm_coopmat_args;
static_assert(sizeof(exl3_spv_gemm_coopmat_args) <= 128U, "coopmat PC > 128 B");

typedef struct {
    uint64_t x_addr;
    uint64_t topk_ids_addr;
    uint64_t topk_w_addr;
    uint64_t trellis_stack_addr;
    uint64_t suh_stack_addr;
    uint64_t meta_addr;
    uint64_t y_addr;
    uint64_t partials_addr;
    uint64_t counters_addr;
    uint32_t active_t;
    uint32_t r_sk_packed;
    uint32_t num_experts;
    uint32_t in_dim;
    uint32_t out_dim;
    uint32_t x_t_stride;
    uint32_t x_r_stride;
    uint32_t idx_stride;
    uint32_t wt_stride;
    uint32_t y_t_stride;
    uint32_t y_r_stride;
    uint32_t flags;
} exl3_spv_moe_args;

typedef struct {
    uint64_t partials_addr;
    uint64_t topk_ids_addr;
    uint64_t topk_w_addr;
    uint64_t svh_stack_addr;
    uint64_t y_addr;
    uint32_t active_t;
    uint32_t r_count;
    uint32_t num_experts;
    uint32_t out_dim;
    uint32_t idx_stride;
    uint32_t wt_stride;
    uint32_t y_t_stride;
    uint32_t y_r_stride;
    uint32_t split_k;
    uint32_t flags;
} exl3_spv_moe_reduce_args;

typedef struct {
    uint64_t topk_ids_addr;
    uint64_t offsets_addr;
    uint64_t sorted_pairs_addr;
    uint64_t task_list_addr;
    uint64_t y_or_part_addr;
    uint32_t active_t;
    uint32_t r_count;
    uint32_t num_experts;
    uint32_t out_dim;
    uint32_t idx_stride;
    uint32_t y_t_stride;
    uint32_t y_r_stride;
    uint32_t flags;
} exl3_spv_moe_group_args;
static_assert(sizeof(exl3_spv_moe_group_args) <= 128U, "group PC > 128 B");

typedef struct {
    uint64_t x_addr;
    uint64_t suh_stack_addr;
    uint64_t offsets_addr;
    uint64_t sorted_pairs_addr;
    uint64_t task_list_addr;
    uint64_t xh_f16_addr;
    uint32_t active_t;
    uint32_t r_count;
    uint32_t num_experts;
    uint32_t in_dim;
    uint32_t x_t_stride;
    uint32_t x_r_stride;
    uint32_t flags;
    uint32_t pad;
} exl3_spv_moe_had128_args;
static_assert(sizeof(exl3_spv_moe_had128_args) <= 128U, "had128 PC > 128 B");

typedef struct {
    uint64_t xh_f16_addr;
    uint64_t topk_w_addr;
    uint64_t trellis_stack_addr;
    uint64_t suh_stack_addr;
    uint64_t meta_addr;
    uint64_t offsets_addr;
    uint64_t sorted_pairs_addr;
    uint64_t task_list_addr;
    uint64_t y_or_part_addr;
    uint32_t active_t;
    uint32_t r_count;
    uint32_t num_experts;
    uint32_t in_dim;
    uint32_t out_dim;
    uint32_t wt_stride;
    uint32_t y_t_stride;
    uint32_t y_r_stride;
    uint32_t flags;
    uint32_t pad;
} exl3_spv_moe_prefill_args;
static_assert(sizeof(exl3_spv_moe_prefill_args) <= 128U, "prefill PC > 128 B");

typedef struct {
    uint64_t x_addr;
    uint64_t tr_gate_addr;
    uint64_t tr_up_addr;
    uint64_t scales_gu_addr;
    uint64_t bias_gate_addr;
    uint64_t bias_up_addr;
    uint64_t y_addr;
    uint64_t partials_addr;
    uint64_t counters_addr;
    uint32_t rows;
    uint32_t in_dim;
    uint32_t out_dim;
    uint32_t x_stride;
    uint32_t y_stride;
    uint32_t k2_gate;
    uint32_t k2_up;
    uint32_t split_k;
    uint32_t flags;
    uint32_t pad;
} exl3_spv_gated_gemv_mul1_args;
static_assert(sizeof(exl3_spv_gated_gemv_mul1_args) <= 128U, "gated gemv mul1 PC > 128 B");

typedef struct {
    uint64_t x_addr;
    uint64_t tr_gate_addr;
    uint64_t tr_up_addr;
    uint64_t scales_gu_addr;
    uint64_t bias_gate_addr;
    uint64_t bias_up_addr;
    uint64_t y_addr;
    uint32_t rows;
    uint32_t in_dim;
    uint32_t out_dim;
    uint32_t x_stride;
    uint32_t y_stride;
    uint32_t k2_gate;
    uint32_t k2_up;
    uint32_t cb_gate;
    uint32_t cb_up;
    uint32_t split_k;
    uint32_t flags;
    uint32_t pad;
} exl3_spv_gated_gemv_fp_args;
static_assert(sizeof(exl3_spv_gated_gemv_fp_args) <= 128U, "gated gemv fp PC > 128 B");

typedef struct {
    uint64_t partials_addr;
    uint64_t scales_gu_addr;
    uint64_t bias_gate_addr;
    uint64_t bias_up_addr;
    uint64_t y_addr;
    uint32_t rows;
    uint32_t in_dim;
    uint32_t out_dim;
    uint32_t y_stride;
    uint32_t split_k;
    uint32_t flags;
} exl3_spv_gated_splitk_reduce_args;
static_assert(sizeof(exl3_spv_gated_splitk_reduce_args) == 64U, "gated reduce PC != 64 B");

typedef struct {
    uint64_t x_addr;
    uint64_t scales_gu_addr;
    uint64_t out_f16_addr;
    uint32_t rows;
    uint32_t in_dim;
    uint32_t x_stride;
    uint32_t flags;
} exl3_spv_gated_had128_f16_args;
static_assert(sizeof(exl3_spv_gated_had128_f16_args) <= 128U, "gated had128 PC > 128 B");

typedef struct {
    uint64_t xh_f16_addr;
    uint64_t tr_gate_addr;
    uint64_t tr_up_addr;
    uint64_t scales_gu_addr;
    uint64_t bias_gate_addr;
    uint64_t bias_up_addr;
    uint64_t y_addr;
    uint32_t rows;
    uint32_t in_dim;
    uint32_t out_dim;
    uint32_t y_stride;
    uint32_t k2_gate;
    uint32_t k2_up;
    uint32_t cb_gate;
    uint32_t cb_up;
    uint32_t flags;
    uint32_t split_k;
} exl3_spv_gated_gemm_coopmat_args;
static_assert(sizeof(exl3_spv_gated_gemm_coopmat_args) <= 128U, "gated coopmat PC > 128 B");

static inline size_t exl3_align256(size_t n) {
    return (n + 255U) & ~(size_t)255U;
}

static uint32_t exl3_choose_split_k(uint32_t rows, uint32_t in_dim, uint32_t out_dim,
                                    uint32_t cols_per_wg, uint32_t target_wgs,
                                    size_t avail_partials_bytes) {
    if (rows > 8U) {
        return 1U;
    }
    const uint32_t n_blocks = (out_dim + cols_per_wg - 1U) / cols_per_wg;
    const uint32_t k_blocks = in_dim / 128U;
    if (k_blocks < 2U) {
        return 1U;
    }
    /* Target ~2,240 warps (~32 warps/SM on 70-SM GPUs): 280 WGs for 8-warp mul1 (2 K-groups),
     * 560 WGs for 4-warp FP32 fallback. */
    uint32_t sk = 1U;
    const uint32_t base_wgs = n_blocks * rows;
    if (base_wgs < target_wgs) {
        uint32_t want = (target_wgs + base_wgs - 1U) / base_wgs;
        if (want > 32U) want = 32U;
        if (want > k_blocks) want = k_blocks;
        uint32_t p2 = 1U;
        while (p2 * 2U <= want) {
            p2 <<= 1U;
        }
        sk = p2;
    }
    while (sk > 1U) {
        size_t need = (size_t)sk * (size_t)rows * (size_t)out_dim * sizeof(float);
        if (need <= avail_partials_bytes) {
            break;
        }
        sk >>= 1U;
    }
    return sk;
}

static uint32_t exl3_choose_cm_split_k(uint32_t rows, uint32_t in_dim, uint32_t out_dim,
                                       size_t avail_part_bytes) {
    const uint32_t base_wgs = (out_dim / 128U) * ((rows + 63U) / 64U);
    const uint32_t k_half_blocks = in_dim / 32U;
    if (base_wgs >= 140U || k_half_blocks < 2U) {
        return 1U;
    }
    uint32_t sk = 2U;
    if (base_wgs < 35U && k_half_blocks >= 4U) {
        sk = 4U;
    } else if (base_wgs < 70U && k_half_blocks >= 3U) {
        sk = 3U;
    }
    while (sk > 1U) {
        size_t need = exl3_align256((size_t)sk * (size_t)rows * (size_t)out_dim * sizeof(float));
        if (need <= avail_part_bytes) {
            break;
        }
        --sk;
    }
    return sk;
}

enum {
    EXL3_LIN_SH_GEMV_MUL1 = 0,
    EXL3_LIN_SH_GEMV_MUL1_K14 = 1,
    EXL3_LIN_SH_GEMV_FP = 2,
    EXL3_LIN_SH_SPLITK_RED = 3,
    EXL3_LIN_SH_HAD128_F16 = 4,
    EXL3_LIN_SH_GEMM_COOPMAT = 5,
    EXL3_LIN_SH_GEMM_COOPMAT_MUL1 = 6,
    EXL3_LIN_SH_GEMM_COOPMAT_MUL1_K14 = 7,
    EXL3_LIN_SH_COUNT = 8
};
static_assert((uint32_t)EXL3_LIN_SH_COUNT <= (uint32_t)VELRI_EXT_OP_MAX_SHADERS,
              "linear shader count > cap");

static const velri_ext_spirv_shader k_exl3_linear_shaders[EXL3_LIN_SH_COUNT] = {
    [EXL3_LIN_SH_GEMV_MUL1] =
        {
            .entry_name = "main",
            .spirv_words = spv_exl3_gemv_mul1,
            .spirv_bytes = sizeof(spv_exl3_gemv_mul1),
            .req_caps = VELRI_EXT_SPIRV_CAP_SUBGROUP_32 | VELRI_EXT_SPIRV_CAP_INT_DOT,
        },
    [EXL3_LIN_SH_GEMV_MUL1_K14] =
        {
            .entry_name = "main",
            .spirv_words = spv_exl3_gemv_mul1_k14,
            .spirv_bytes = sizeof(spv_exl3_gemv_mul1_k14),
            .req_caps = VELRI_EXT_SPIRV_CAP_SUBGROUP_32 | VELRI_EXT_SPIRV_CAP_INT_DOT,
        },
    [EXL3_LIN_SH_GEMV_FP] =
        {
            .entry_name = "main",
            .spirv_words = spv_exl3_gemv_fp_f32,
            .spirv_bytes = sizeof(spv_exl3_gemv_fp_f32),
            .req_caps = VELRI_EXT_SPIRV_CAP_SUBGROUP_32,
        },
    [EXL3_LIN_SH_SPLITK_RED] =
        {
            .entry_name = "main",
            .spirv_words = spv_exl3_splitk_reduce_had128,
            .spirv_bytes = sizeof(spv_exl3_splitk_reduce_had128),
            .req_caps = VELRI_EXT_SPIRV_CAP_SUBGROUP_32,
        },
    [EXL3_LIN_SH_HAD128_F16] =
        {
            .entry_name = "main",
            .spirv_words = spv_exl3_had128_f16,
            .spirv_bytes = sizeof(spv_exl3_had128_f16),
            .req_caps = VELRI_EXT_SPIRV_CAP_SUBGROUP_32,
        },
    [EXL3_LIN_SH_GEMM_COOPMAT] =
        {
            .entry_name = "main",
            .spirv_words = spv_exl3_gemm_coopmat_f16,
            .spirv_bytes = sizeof(spv_exl3_gemm_coopmat_f16),
            .req_caps = VELRI_EXT_SPIRV_CAP_SUBGROUP_32 | VELRI_EXT_SPIRV_CAP_COOPMAT_F16 |
                        VELRI_EXT_SPIRV_CAP_FP16_INT8 | VELRI_EXT_SPIRV_CAP_INT_DOT,
        },
    [EXL3_LIN_SH_GEMM_COOPMAT_MUL1] =
        {
            .entry_name = "main",
            .spirv_words = spv_exl3_gemm_coopmat_mul1_f16,
            .spirv_bytes = sizeof(spv_exl3_gemm_coopmat_mul1_f16),
            .req_caps = VELRI_EXT_SPIRV_CAP_SUBGROUP_32 | VELRI_EXT_SPIRV_CAP_COOPMAT_F16 |
                        VELRI_EXT_SPIRV_CAP_FP16_INT8 | VELRI_EXT_SPIRV_CAP_INT_DOT,
        },
    [EXL3_LIN_SH_GEMM_COOPMAT_MUL1_K14] =
        {
            .entry_name = "main",
            .spirv_words = spv_exl3_gemm_coopmat_mul1_k14,
            .spirv_bytes = sizeof(spv_exl3_gemm_coopmat_mul1_k14),
            .req_caps = VELRI_EXT_SPIRV_CAP_SUBGROUP_32 | VELRI_EXT_SPIRV_CAP_COOPMAT_F16 |
                        VELRI_EXT_SPIRV_CAP_FP16_INT8 | VELRI_EXT_SPIRV_CAP_INT_DOT,
        },
};

static size_t exl3_coopmat_prefill_scratch_bytes(uint32_t rows, uint32_t in_dim) {
    return exl3_align256((size_t)rows * (size_t)in_dim * sizeof(uint16_t));
}

static size_t exl3_cm_probe_scratch(uint32_t r, uint32_t in_dim, uint32_t out_dim,
                                    size_t max_scratch_bytes) {
    if (r < 16U) {
        return 0U;
    }
    const size_t xh_b = exl3_coopmat_prefill_scratch_bytes(r, in_dim);
    if (xh_b > max_scratch_bytes) {
        return 0U;
    }
    size_t tot = xh_b;
    const uint32_t cm_sk = exl3_choose_cm_split_k(r, in_dim, out_dim, max_scratch_bytes - xh_b);
    if (cm_sk > 1U) {
        tot += exl3_align256((size_t)cm_sk * (size_t)r * (size_t)out_dim * sizeof(float));
    }
    return (tot <= max_scratch_bytes) ? tot : 0U;
}

static velri_status exl3_spv_linear_query(const velri_resolved_op *op,
                                          const velri_ext_spirv_caps *caps,
                                          size_t *out_scratch_bytes, uint32_t *out_builtin_mask,
                                          void *user_data) {
    (void)user_data;
    if (!op || !caps || (caps->caps_mask & VELRI_EXT_SPIRV_CAP_SUBGROUP_32) == 0U ||
        caps->max_push_const_bytes < sizeof(exl3_spv_gemv_mul1_args) ||
        caps->max_push_const_bytes < sizeof(exl3_spv_gemv_fp_args) ||
        caps->max_push_const_bytes < sizeof(exl3_spv_gemm_coopmat_args)) {
        return VELRI_ERR_UNSUPPORTED;
    }
    exl3_linear_op_params p;
    memcpy(&p, op->raw.attr.custom.params, sizeof(p));
    const uint32_t max_rows = (uint32_t)op->inputs[0].dims[0];
    size_t need = 0U;
    uint32_t builtins = 0U;

    /* Scratch for decode split-K partials only (inline H_128 + quant needs 0 global scratch!).
     * Check across `rows = 1..min(max_rows, 15)` because multi-row decode below the CoopMat
     * threshold (`rows < 16`) can require larger split-K partials than `rows == 1`. */
    const uint32_t cols_wg = 128U;
    const uint32_t max_dec_rows = (max_rows < 15U) ? max_rows : 15U;
    const bool mul1_dot =
        (p.cb == EXL3_CB_MUL1) && ((caps->caps_mask & VELRI_EXT_SPIRV_CAP_INT_DOT) != 0U);
    const uint32_t lin_target = mul1_dot ? 280U : 560U;
    for (uint32_t r = 1U; r <= max_dec_rows; ++r) {
        uint32_t sk = exl3_choose_split_k(r, p.in_dim, p.out_dim, cols_wg, lin_target,
                                          caps->max_scratch_bytes);
        if (sk > 1U) {
            size_t part_b =
                exl3_align256((size_t)sk * (size_t)r * (size_t)p.out_dim * sizeof(float));
            if (part_b <= caps->max_scratch_bytes && part_b > need) {
                need = part_b;
            }
        }
    }

    /* Scratch for fused in-kernel EXL3 Dequant + CoopMat F16 GEMM (`xh_f16` + optional small-N
     * split-K F32 partials when grid < 140 WGs; 0 B W_f16!). Probe `max_rows`, exact split-K
     * step transition points (`sk=4` max `r`, `sk=2` max `r`, and scratch-cap stepdowns), and
     * powers of two so non-power-of-2 dynamic `active_rows` never exceed budgeted scratch. */
    const uint32_t cm_req = VELRI_EXT_SPIRV_CAP_COOPMAT_F16 | VELRI_EXT_SPIRV_CAP_FP16_INT8 |
                            VELRI_EXT_SPIRV_CAP_INT_DOT;
    if (max_rows >= 16U && (caps->caps_mask & cm_req) == cm_req) {
        const uint32_t n_blocks = p.out_dim / 128U;
        uint32_t probes[16];
        uint32_t n_probes = 0U;
        probes[n_probes++] = max_rows;
        const uint32_t r_sk4 = (34U / n_blocks) * 64U;
        if (r_sk4 >= 16U) {
            probes[n_probes++] = (r_sk4 < max_rows) ? r_sk4 : max_rows;
        }
        const uint32_t r_sk3 = (69U / n_blocks) * 64U;
        if (r_sk3 >= 16U) {
            probes[n_probes++] = (r_sk3 < max_rows) ? r_sk3 : max_rows;
        }
        const uint32_t r_sk2 = (139U / n_blocks) * 64U;
        if (r_sk2 >= 16U) {
            probes[n_probes++] = (r_sk2 < max_rows) ? r_sk2 : max_rows;
        }
        for (uint32_t sk = 4U; sk >= 2U; --sk) {
            const size_t denom =
                (size_t)p.in_dim * sizeof(uint16_t) + (size_t)sk * (size_t)p.out_dim * sizeof(float);
            if (denom > 0U) {
                size_t r_cap = caps->max_scratch_bytes / denom;
                if (r_cap > (size_t)max_rows) r_cap = max_rows;
                if (r_cap >= 16U) {
                    probes[n_probes++] = (uint32_t)r_cap;
                    if (r_cap > 16U) {
                        probes[n_probes++] = (uint32_t)(r_cap - 1U);
                    }
                }
            }
        }
        {
            const size_t denom1 = (size_t)p.in_dim * sizeof(uint16_t);
            if (denom1 > 0U) {
                size_t r_cap1 = caps->max_scratch_bytes / denom1;
                if (r_cap1 > (size_t)max_rows) r_cap1 = max_rows;
                if (r_cap1 >= 16U) {
                    probes[n_probes++] = (uint32_t)r_cap1;
                    if (r_cap1 > 16U) {
                        probes[n_probes++] = (uint32_t)(r_cap1 - 1U);
                    }
                }
            }
        }
        for (uint32_t i = 0U; i < n_probes; ++i) {
            size_t tot = exl3_cm_probe_scratch(probes[i], p.in_dim, p.out_dim,
                                               caps->max_scratch_bytes);
            if (tot > need) {
                need = tot;
            }
        }
        for (uint32_t r = 16U; r < max_rows; r <<= 1U) {
            size_t tot = exl3_cm_probe_scratch(r, p.in_dim, p.out_dim, caps->max_scratch_bytes);
            if (tot > need) {
                need = tot;
            }
            if (r > (UINT32_MAX >> 1U)) {
                break;
            }
        }
    }

    if (out_scratch_bytes) {
        *out_scratch_bytes = need;
    }
    if (out_builtin_mask) {
        *out_builtin_mask = builtins;
    }
    return VELRI_OK;
}

static velri_status exl3_spv_linear_encode(const velri_ext_spirv_encode_ctx *ctx,
                                           velri_ext_spirv_stage out_stages[VELRI_EXT_SPIRV_MAX_STAGES],
                                           uint32_t *out_num_stages, size_t *out_scratch_used) {
    const velri_resolved_op *op = ctx->op;
    exl3_linear_op_params p;
    memcpy(&p, op->raw.attr.custom.params, sizeof(p));
    const uint32_t rows = (ctx->active_rows > 0U && ctx->active_rows <= op->inputs[0].dims[0])
                              ? ctx->active_rows
                              : (uint32_t)op->inputs[0].dims[0];
    const uint32_t x_stride = (uint32_t)op->inputs[0].strides[0];
    const uint32_t y_stride = (uint32_t)op->outputs[0].strides[0];
    const bool has_bias = (p.flags & EXL3_FLAG_HAS_BIAS) != 0U;
    const uint64_t bias_bda = has_bias ? ctx->input_bda[4] : 0ULL;

    /* Enforce required BDA alignment for vectorized weight/scratch loads and select scalar F32
     * fallbacks for any non-16B-aligned or non-%4-strided x/y/bias subviews. */
    if ((ctx->input_bda[0] & 3ULL) != 0ULL || (ctx->input_bda[1] & 15ULL) != 0ULL ||
        (ctx->input_bda[2] & 7ULL) != 0ULL || (ctx->input_bda[3] & 7ULL) != 0ULL ||
        (ctx->output_bda[0] & 3ULL) != 0ULL || (has_bias && (bias_bda & 3ULL) != 0ULL) ||
        (ctx->allow_scratch && ctx->scratch_bytes > 0U && (ctx->scratch_bda & 15ULL) != 0ULL)) {
        return VELRI_ERR_UNSUPPORTED;
    }
    uint32_t align_flags = 0U;
    if ((ctx->input_bda[0] & 15ULL) != 0ULL || (x_stride & 3U) != 0U) {
        align_flags |= EXL3_FLAG_UNALIGNED_X;
    }
    if ((ctx->output_bda[0] & 15ULL) != 0ULL || (y_stride & 3U) != 0U) {
        align_flags |= EXL3_FLAG_UNALIGNED_Y;
    }
    if (has_bias && (bias_bda & 15ULL) != 0ULL) {
        align_flags |= EXL3_FLAG_UNALIGNED_BIAS;
    }

    /* Path A: Prefill (`rows >= 16`) via Fused In-Kernel EXL3 Dequant + CoopMat F16 GEMM
     *         (2 or 3 stages total: `had128_f16` + `coopmat[_mul1]` [+ `splitk_reduce`], 0 B W_f16!). */
    const uint32_t cm_req = VELRI_EXT_SPIRV_CAP_COOPMAT_F16 | VELRI_EXT_SPIRV_CAP_FP16_INT8 |
                            VELRI_EXT_SPIRV_CAP_INT_DOT;
    if (rows >= 16U && ctx->allow_scratch && (ctx->caps.caps_mask & cm_req) == cm_req) {
        const size_t xh_b = exl3_coopmat_prefill_scratch_bytes(rows, p.in_dim);
        if (xh_b <= ctx->scratch_bytes) {
            const uint64_t xh_bda = ctx->scratch_bda;
            const uint32_t cm_sk =
                exl3_choose_cm_split_k(rows, p.in_dim, p.out_dim, ctx->scratch_bytes - xh_b);
            const size_t part_b =
                (cm_sk > 1U)
                    ? exl3_align256((size_t)cm_sk * (size_t)rows * (size_t)p.out_dim * sizeof(float))
                    : 0U;
            const uint64_t part_bda = xh_bda + (uint64_t)xh_b;

            /* Stage 0: xh_f16 = F16(H_128(suh * x)) */
            exl3_spv_had128_f16_args h0 = {
                .x_addr = ctx->input_bda[0],
                .suh_addr = ctx->input_bda[2],
                .out_f16_addr = xh_bda,
                .rows = rows,
                .in_dim = p.in_dim,
                .x_stride = x_stride,
                .flags = align_flags,
            };
            out_stages[0].shader_index = EXL3_LIN_SH_HAD128_F16;
            out_stages[0].gx = p.in_dim / 128U;
            out_stages[0].gy = (rows + 7U) / 8U;
            out_stages[0].gz = 1U;
            out_stages[0].push_const_size = sizeof(h0);
            memcpy(out_stages[0].push_const, &h0, sizeof(h0));

            /* Stage 1: Fused on-the-fly dequant + CoopMat F16 GEMM (+ epilogue if split_k == 1) */
            exl3_spv_gemm_coopmat_args ga = {
                .xh_f16_addr = xh_bda,
                .trellis_addr = ctx->input_bda[1],
                .svh_addr = ctx->input_bda[3],
                .bias_addr = bias_bda,
                .y_addr = (cm_sk > 1U) ? part_bda : ctx->output_bda[0],
                .rows = rows,
                .in_dim = p.in_dim,
                .out_dim = p.out_dim,
                .y_stride = y_stride,
                .k2 = p.k2,
                .cb = p.cb,
                .flags = (has_bias ? EXL3_FLAG_HAS_BIAS : 0U) | align_flags,
                .split_k = cm_sk,
            };
            out_stages[1].shader_index =
                (p.cb == EXL3_CB_MUL1)
                    ? ((p.k2 == 14U) ? EXL3_LIN_SH_GEMM_COOPMAT_MUL1_K14
                                     : EXL3_LIN_SH_GEMM_COOPMAT_MUL1)
                    : EXL3_LIN_SH_GEMM_COOPMAT;
            out_stages[1].gx = p.out_dim / 128U;
            out_stages[1].gy = (rows + 63U) / 64U;
            out_stages[1].gz = cm_sk;
            out_stages[1].push_const_size = sizeof(ga);
            memcpy(out_stages[1].push_const, &ga, sizeof(ga));

            if (cm_sk > 1U) {
                exl3_spv_splitk_reduce_args ra = {
                    .partials_addr = part_bda,
                    .svh_addr = ctx->input_bda[3],
                    .bias_addr = bias_bda,
                    .y_addr = ctx->output_bda[0],
                    .rows = rows,
                    .out_dim = p.out_dim,
                    .y_stride = y_stride,
                    .split_k = cm_sk,
                    .flags = (has_bias ? EXL3_FLAG_HAS_BIAS : 0U) | align_flags,
                    .pad = 0U,
                };
                out_stages[2].shader_index = EXL3_LIN_SH_SPLITK_RED;
                out_stages[2].gx = p.out_dim / 128U;
                out_stages[2].gy = (rows + 7U) / 8U;
                out_stages[2].gz = 1U;
                out_stages[2].push_const_size = sizeof(ra);
                memcpy(out_stages[2].push_const, &ra, sizeof(ra));
                *out_num_stages = 3U;
            } else {
                *out_num_stages = 2U;
            }
            *out_scratch_used = xh_b + part_b;
            return VELRI_OK;
        }
    }

    /* Path B: Fast 8-warp `mul1` inline-H_128 int15 GEMV (GDDR7 STREAM, PF=2 on k14). */
    if (p.cb == EXL3_CB_MUL1 && (ctx->caps.caps_mask & VELRI_EXT_SPIRV_CAP_INT_DOT) != 0U) {
        const uint32_t cols_wg = 128U;
        const uint32_t target_wgs = 280U;
        const uint32_t sk =
            ctx->allow_scratch
                ? exl3_choose_split_k(rows, p.in_dim, p.out_dim, cols_wg, target_wgs,
                                      ctx->scratch_bytes)
                : 1U;
        const size_t part_b =
            (sk > 1U) ? exl3_align256((size_t)sk * (size_t)rows * (size_t)p.out_dim * sizeof(float))
                      : 0U;
        const size_t ctr_need = (size_t)rows * (size_t)(p.out_dim / 128U) * sizeof(uint32_t);
        const bool use_atomic_sk =
            (sk > 1U) && (ctx->atomic_counters_bda != 0ULL) &&
            ((ctx->atomic_counters_bda & 3ULL) == 0ULL) &&
            (ctr_need <= ctx->atomic_counters_bytes);

        exl3_spv_gemv_mul1_args ma = {
            .x_addr = ctx->input_bda[0],
            .suh_addr = ctx->input_bda[2],
            .trellis_addr = ctx->input_bda[1],
            .svh_addr = ctx->input_bda[3],
            .bias_addr = bias_bda,
            .y_addr = ctx->output_bda[0],
            .partials_addr = (sk > 1U) ? ctx->scratch_bda : 0ULL,
            .counters_addr = use_atomic_sk ? ctx->atomic_counters_bda : 0ULL,
            .rows = rows,
            .in_dim = p.in_dim,
            .out_dim = p.out_dim,
            .x_stride = x_stride,
            .y_stride = y_stride,
            .k2 = p.k2,
            .split_k = sk,
            .flags = (has_bias ? EXL3_FLAG_HAS_BIAS : 0U) | align_flags,
        };
        out_stages[0].shader_index =
            (p.k2 == 14U) ? EXL3_LIN_SH_GEMV_MUL1_K14 : EXL3_LIN_SH_GEMV_MUL1;
        out_stages[0].gx = (p.out_dim + cols_wg - 1U) / cols_wg;
        out_stages[0].gy = rows;
        out_stages[0].gz = sk;
        out_stages[0].push_const_size = sizeof(ma);
        memcpy(out_stages[0].push_const, &ma, sizeof(ma));

        if (sk > 1U && !use_atomic_sk) {
            exl3_spv_splitk_reduce_args ra = {
                .partials_addr = ctx->scratch_bda,
                .svh_addr = ctx->input_bda[3],
                .bias_addr = bias_bda,
                .y_addr = ctx->output_bda[0],
                .rows = rows,
                .out_dim = p.out_dim,
                .y_stride = y_stride,
                .split_k = sk,
                .flags = (has_bias ? EXL3_FLAG_HAS_BIAS : 0U) | align_flags,
                .pad = 0U,
            };
            out_stages[1].shader_index = EXL3_LIN_SH_SPLITK_RED;
            out_stages[1].gx = p.out_dim / 128U;
            out_stages[1].gy = (rows + 7U) / 8U;
            out_stages[1].gz = 1U;
            out_stages[1].push_const_size = sizeof(ra);
            memcpy(out_stages[1].push_const, &ra, sizeof(ra));
            *out_num_stages = 2U;
        } else {
            *out_num_stages = 1U;
        }
        *out_scratch_used = part_b;
        return VELRI_OK;
    }

    /* Path C: General FP32 GEMV (`mcg`, `3inst`, or `mul1` without INT_DOT / scratch). */
    const uint32_t sk =
        ctx->allow_scratch
            ? exl3_choose_split_k(rows, p.in_dim, p.out_dim, 128U, 560U, ctx->scratch_bytes)
            : 1U;
    const size_t part_b =
        (sk > 1U) ? exl3_align256((size_t)sk * (size_t)rows * (size_t)p.out_dim * sizeof(float))
                  : 0U;
    exl3_spv_gemv_fp_args fa = {
        .x_addr = ctx->input_bda[0],
        .trellis_addr = ctx->input_bda[1],
        .suh_addr = ctx->input_bda[2],
        .svh_addr = ctx->input_bda[3],
        .bias_addr = bias_bda,
        .y_addr = (sk > 1U) ? ctx->scratch_bda : ctx->output_bda[0],
        .rows = rows,
        .in_dim = p.in_dim,
        .out_dim = p.out_dim,
        .x_stride = x_stride,
        .y_stride = y_stride,
        .k2 = p.k2,
        .cb = p.cb,
        .split_k = sk,
        .flags = (has_bias ? EXL3_FLAG_HAS_BIAS : 0U) | align_flags,
        .pad = 0U,
    };
    out_stages[0].shader_index = EXL3_LIN_SH_GEMV_FP;
    out_stages[0].gx = p.out_dim / 128U;
    out_stages[0].gy = rows;
    out_stages[0].gz = sk;
    out_stages[0].push_const_size = sizeof(fa);
    memcpy(out_stages[0].push_const, &fa, sizeof(fa));

    if (sk > 1U) {
        exl3_spv_splitk_reduce_args ra = {
            .partials_addr = ctx->scratch_bda,
            .svh_addr = ctx->input_bda[3],
            .bias_addr = bias_bda,
            .y_addr = ctx->output_bda[0],
            .rows = rows,
            .out_dim = p.out_dim,
            .y_stride = y_stride,
            .split_k = sk,
            .flags = (has_bias ? EXL3_FLAG_HAS_BIAS : 0U) | align_flags,
            .pad = 0U,
        };
        out_stages[1].shader_index = EXL3_LIN_SH_SPLITK_RED;
        out_stages[1].gx = p.out_dim / 128U;
        out_stages[1].gy = (rows + 7U) / 8U;
        out_stages[1].gz = 1U;
        out_stages[1].push_const_size = sizeof(ra);
        memcpy(out_stages[1].push_const, &ra, sizeof(ra));
        *out_num_stages = 2U;
    } else {
        *out_num_stages = 1U;
    }
    *out_scratch_used = part_b;
    return VELRI_OK;
}

/* ---- MoE SPIR-V Provider ---- */

enum {
    EXL3_MOE_SH_GEMV = 0,
    EXL3_MOE_SH_MUL1 = 1,
    EXL3_MOE_SH_FP = 2,
    EXL3_MOE_SH_REDUCE = 3,
    EXL3_MOE_SH_PREFILL_GROUP = 4,
    EXL3_MOE_SH_PREFILL_HAD128 = 5,
    EXL3_MOE_SH_PREFILL_CM = 6,
    EXL3_MOE_SH_PREFILL_CM_MUL1_K6 = 7,
    EXL3_MOE_SH_COUNT = 8
};
static_assert((uint32_t)EXL3_MOE_SH_COUNT <= (uint32_t)VELRI_EXT_OP_MAX_SHADERS,
              "MoE shader count > cap");

static const velri_ext_spirv_shader k_exl3_moe_shaders[EXL3_MOE_SH_COUNT] = {
    [EXL3_MOE_SH_GEMV] =
        {
            .entry_name = "main",
            .spirv_words = spv_exl3_moe_gemv,
            .spirv_bytes = sizeof(spv_exl3_moe_gemv),
            .req_caps = VELRI_EXT_SPIRV_CAP_SUBGROUP_32 | VELRI_EXT_SPIRV_CAP_INT_DOT,
        },
    [EXL3_MOE_SH_MUL1] =
        {
            .entry_name = "main",
            .spirv_words = spv_exl3_moe_mul1,
            .spirv_bytes = sizeof(spv_exl3_moe_mul1),
            .req_caps = VELRI_EXT_SPIRV_CAP_SUBGROUP_32 | VELRI_EXT_SPIRV_CAP_INT_DOT,
        },
    [EXL3_MOE_SH_FP] =
        {
            .entry_name = "main",
            .spirv_words = spv_exl3_moe_fp_f32,
            .spirv_bytes = sizeof(spv_exl3_moe_fp_f32),
            .req_caps = VELRI_EXT_SPIRV_CAP_SUBGROUP_32,
        },
    [EXL3_MOE_SH_REDUCE] =
        {
            .entry_name = "main",
            .spirv_words = spv_exl3_moe_reduce_f32,
            .spirv_bytes = sizeof(spv_exl3_moe_reduce_f32),
            .req_caps = VELRI_EXT_SPIRV_CAP_SUBGROUP_32,
        },
    [EXL3_MOE_SH_PREFILL_GROUP] =
        {
            .entry_name = "main",
            .spirv_words = spv_exl3_moe_prefill_group,
            .spirv_bytes = sizeof(spv_exl3_moe_prefill_group),
            .req_caps = VELRI_EXT_SPIRV_CAP_SUBGROUP_32,
        },
    [EXL3_MOE_SH_PREFILL_HAD128] =
        {
            .entry_name = "main",
            .spirv_words = spv_exl3_moe_prefill_had128,
            .spirv_bytes = sizeof(spv_exl3_moe_prefill_had128),
            .req_caps = VELRI_EXT_SPIRV_CAP_SUBGROUP_32,
        },
    [EXL3_MOE_SH_PREFILL_CM] =
        {
            .entry_name = "main",
            .spirv_words = spv_exl3_moe_prefill_coopmat_f16,
            .spirv_bytes = sizeof(spv_exl3_moe_prefill_coopmat_f16),
            .req_caps = VELRI_EXT_SPIRV_CAP_SUBGROUP_32 | VELRI_EXT_SPIRV_CAP_COOPMAT_F16 |
                        VELRI_EXT_SPIRV_CAP_FP16_INT8 | VELRI_EXT_SPIRV_CAP_INT_DOT,
        },
    [EXL3_MOE_SH_PREFILL_CM_MUL1_K6] =
        {
            .entry_name = "main",
            .spirv_words = spv_exl3_moe_prefill_cm_mul1_k6,
            .spirv_bytes = sizeof(spv_exl3_moe_prefill_cm_mul1_k6),
            .req_caps = VELRI_EXT_SPIRV_CAP_SUBGROUP_32 | VELRI_EXT_SPIRV_CAP_COOPMAT_F16 |
                        VELRI_EXT_SPIRV_CAP_FP16_INT8 | VELRI_EXT_SPIRV_CAP_INT_DOT,
        },
};

static uint32_t exl3_choose_moe_split_k(uint32_t active_t, uint32_t r_count, uint32_t in_dim,
                                        uint32_t out_dim, bool reduce_sum, bool is_8warp,
                                        size_t max_scratch_bytes) {
    if (active_t > 4U) {
        return 1U;
    }
    const uint32_t k_blocks = in_dim / 128U;
    if (k_blocks < 2U) {
        return 1U;
    }
    const uint32_t base_wgs = (out_dim / 128U) * active_t * r_count;
    uint32_t sk = 1U;
    /* Target 512 WGs (up to sk=8) for high SM occupancy on unreduced projections
     * (`gate_up`), and 256 WGs on `reduce_sum` (`down_proj`) where higher split-K adds
     * atomic counter contention across `r_count * sk` WGs. */
    const uint32_t target = is_8warp ? 256U : (reduce_sum ? 256U : 512U);
    if (base_wgs < target) {
        uint32_t want = (target + base_wgs - 1U) / base_wgs;
        if (want > 8U) want = 8U;
        if (want > k_blocks) want = k_blocks;
        uint32_t p2 = 1U;
        while (p2 * 2U <= want) {
            p2 <<= 1U;
        }
        sk = p2;
    }
    while (sk > 1U) {
        size_t need = exl3_align256((size_t)active_t * (size_t)r_count * (size_t)sk *
                                    (size_t)out_dim * sizeof(float));
        if (need <= max_scratch_bytes) {
            break;
        }
        sk >>= 1U;
    }
    return sk;
}

static size_t exl3_moe_prefill_scratch_bytes(size_t active_t, size_t r_dim, uint32_t num_experts,
                                             uint32_t in_dim, uint32_t out_dim, uint32_t flags) {
    const size_t total_pairs = active_t * r_dim;
    size_t max_tasks = (size_t)num_experts + total_pairs / 32U;
    if (total_pairs < max_tasks) max_tasks = total_pairs;
    const size_t off_b = exl3_align256(((size_t)num_experts + 2U) * sizeof(uint32_t));
    const size_t sp_b = exl3_align256(total_pairs * sizeof(uint32_t));
    const size_t tl_b = exl3_align256(max_tasks * 2U * sizeof(uint32_t));
    const size_t part_b = ((flags & EXL3_FLAG_REDUCE_SUM) != 0U)
                              ? exl3_align256(total_pairs * (size_t)out_dim * sizeof(uint16_t))
                              : 0U;
    const size_t num_slabs = ((flags & EXL3_FLAG_FUSED_GU) != 0U) ? 2U : 1U;
    const size_t xh_b = exl3_align256(num_slabs * total_pairs * (size_t)in_dim * sizeof(uint16_t));
    return off_b + sp_b + tl_b + part_b + xh_b;
}

static velri_status exl3_spv_moe_query(const velri_resolved_op *op,
                                       const velri_ext_spirv_caps *caps, size_t *out_scratch_bytes,
                                       uint32_t *out_builtin_mask, void *user_data) {
    (void)user_data;
    if (!op || !caps || (caps->caps_mask & VELRI_EXT_SPIRV_CAP_SUBGROUP_32) == 0U ||
        caps->max_push_const_bytes < sizeof(exl3_spv_moe_args)) {
        return VELRI_ERR_UNSUPPORTED;
    }
    exl3_moe_op_params p;
    memcpy(&p, op->raw.attr.custom.params, sizeof(p));
    const size_t max_t = op->inputs[1].dims[0];
    const size_t r_dim = op->inputs[1].dims[1];
    if (r_dim > 65535U) {
        return VELRI_ERR_UNSUPPORTED;
    }
    size_t need = 0U;
    if ((p.flags & EXL3_FLAG_REDUCE_SUM) != 0U) {
        need = exl3_align256(max_t * r_dim * (size_t)p.out_dim * sizeof(float));
        if (need > caps->max_scratch_bytes) {
            return VELRI_ERR_UNSUPPORTED;
        }
    }
    const bool is_red = (p.flags & EXL3_FLAG_REDUCE_SUM) != 0U;
    const bool is_8w = ((caps->caps_mask & VELRI_EXT_SPIRV_CAP_INT_DOT) != 0U) &&
                       (p.cb_mask == (1U << EXL3_CB_MUL1)) && (p.k2_mask == (1U << 6U));
    const uint32_t max_dec_t = (max_t < 7U) ? (uint32_t)max_t : 7U;
    for (uint32_t t = 1U; t <= max_dec_t; ++t) {
        uint32_t sk = exl3_choose_moe_split_k(t, (uint32_t)r_dim, p.in_dim, p.out_dim, is_red,
                                              is_8w, caps->max_scratch_bytes);
        if (sk > 1U) {
            size_t sk_b = exl3_align256((size_t)t * r_dim * (size_t)sk * (size_t)p.out_dim *
                                        sizeof(float));
            if (sk_b <= caps->max_scratch_bytes && sk_b > need) {
                need = sk_b;
            }
        }
    }
    const uint32_t cm_req = VELRI_EXT_SPIRV_CAP_COOPMAT_F16 | VELRI_EXT_SPIRV_CAP_FP16_INT8 |
                            VELRI_EXT_SPIRV_CAP_INT_DOT;
    if (max_t >= 8U && p.num_experts <= 512U && (caps->caps_mask & cm_req) == cm_req) {
        size_t pf_b = exl3_moe_prefill_scratch_bytes(max_t, r_dim, p.num_experts, p.in_dim,
                                                     p.out_dim, p.flags);
        if (pf_b > caps->max_scratch_bytes) {
            size_t lo = 8U;
            size_t hi = max_t;
            size_t best_b = 0U;
            while (lo <= hi) {
                size_t mid = lo + ((hi - lo) >> 1U);
                size_t cur_b = exl3_moe_prefill_scratch_bytes(mid, r_dim, p.num_experts, p.in_dim,
                                                              p.out_dim, p.flags);
                if (cur_b <= caps->max_scratch_bytes) {
                    best_b = cur_b;
                    lo = mid + 1U;
                } else {
                    if (mid == 0U) break;
                    hi = mid - 1U;
                }
            }
            pf_b = best_b;
        }
        if (pf_b <= caps->max_scratch_bytes && pf_b > need) {
            need = pf_b;
        }
    }
    if (out_scratch_bytes) *out_scratch_bytes = need;
    if (out_builtin_mask) *out_builtin_mask = 0U;
    return VELRI_OK;
}

static velri_status exl3_spv_moe_encode(const velri_ext_spirv_encode_ctx *ctx,
                                        velri_ext_spirv_stage out_stages[VELRI_EXT_SPIRV_MAX_STAGES],
                                        uint32_t *out_num_stages, size_t *out_scratch_used) {
    const velri_resolved_op *op = ctx->op;
    exl3_moe_op_params p;
    memcpy(&p, op->raw.attr.custom.params, sizeof(p));
    const uint32_t active_t = (ctx->active_rows > 0U && ctx->active_rows <= op->inputs[1].dims[0])
                                  ? ctx->active_rows
                                  : (uint32_t)op->inputs[1].dims[0];
    const uint32_t r_count = (uint32_t)op->inputs[1].dims[1];
    const bool reduce_sum = (p.flags & EXL3_FLAG_REDUCE_SUM) != 0U;
    const bool x_is_3d = (p.flags & EXL3_FLAG_X_IS_3D) != 0U;
    const bool has_w = op->input_present[2];
    const uint32_t x_t_stride = (uint32_t)op->inputs[0].strides[0];
    const uint32_t x_r_stride = x_is_3d ? (uint32_t)op->inputs[0].strides[1] : 0U;
    const uint32_t y_t_stride = (uint32_t)op->outputs[0].strides[0];
    const uint32_t y_r_stride = reduce_sum ? 0U : (uint32_t)op->outputs[0].strides[1];
    if ((ctx->input_bda[0] & 3ULL) != 0ULL || (ctx->input_bda[1] & 3ULL) != 0ULL ||
        (has_w && (ctx->input_bda[2] & 3ULL) != 0ULL) || (ctx->input_bda[3] & 15ULL) != 0ULL ||
        (ctx->input_bda[4] & 7ULL) != 0ULL || (ctx->input_bda[5] & 15ULL) != 0ULL ||
        (ctx->output_bda[0] & 3ULL) != 0ULL ||
        (ctx->allow_scratch && ctx->scratch_bytes > 0U && (ctx->scratch_bda & 15ULL) != 0ULL)) {
        return VELRI_ERR_UNSUPPORTED;
    }
    uint32_t align_flags = 0U;
    if ((ctx->input_bda[0] & 15ULL) != 0ULL || (x_t_stride & 3U) != 0U ||
        (x_is_3d && (x_r_stride & 3U) != 0U)) {
        align_flags |= EXL3_FLAG_UNALIGNED_X;
    }
    if ((ctx->output_bda[0] & 15ULL) != 0ULL || (y_t_stride & 3U) != 0U ||
        (!reduce_sum && (y_r_stride & 3U) != 0U)) {
        align_flags |= EXL3_FLAG_UNALIGNED_Y;
    }
    const uint32_t flags = p.flags | (has_w ? EXL3_FLAG_HAS_WEIGHTS : 0U) | align_flags;
    const uint32_t n_blocks = p.out_dim / 128U;
    const uint64_t svh_bda = ctx->input_bda[4] + (uint64_t)exl3_moe_stack_experts(&p) *
                                                     (uint64_t)p.in_dim * sizeof(uint16_t);

    /* Fast Token-Grouped Batched Expert CoopMat F16 Prefill (`active_t >= 8`, `E <= 512`,
     * Approach A `M_TILE=32` + `has_m1` skip for small buckets). */
    const uint32_t cm_req = VELRI_EXT_SPIRV_CAP_COOPMAT_F16 | VELRI_EXT_SPIRV_CAP_FP16_INT8 |
                            VELRI_EXT_SPIRV_CAP_INT_DOT;
    if (active_t >= 8U && p.num_experts <= 512U && ctx->allow_scratch &&
        (ctx->caps.caps_mask & cm_req) == cm_req) {
        const bool pack_tr = (active_t < 65536U && r_count < 65536U);
        const bool use_cm_mul1_k6 =
            pack_tr && (p.cb_mask == (1U << EXL3_CB_MUL1)) && (p.k2_mask == (1U << 6U));
        const size_t total_pairs = (size_t)active_t * (size_t)r_count;
        size_t max_tasks_sz = (size_t)p.num_experts + total_pairs / 32U;
        if (total_pairs < max_tasks_sz) max_tasks_sz = total_pairs;
        const uint32_t max_tasks = (uint32_t)max_tasks_sz;
        const size_t off_b = exl3_align256(((size_t)p.num_experts + 2U) * sizeof(uint32_t));
        const size_t sp_b = exl3_align256(total_pairs * sizeof(uint32_t));
        const size_t tl_b = exl3_align256((size_t)max_tasks * 2U * sizeof(uint32_t));
        const size_t part_b = reduce_sum ? exl3_align256(total_pairs * (size_t)p.out_dim * sizeof(uint16_t))
                                         : 0U;
        const uint32_t num_slabs = ((flags & EXL3_FLAG_FUSED_GU) != 0U) ? 2U : 1U;
        const size_t xh_b = exl3_align256((size_t)num_slabs * total_pairs * (size_t)p.in_dim * sizeof(uint16_t));
        if (max_tasks_sz <= (size_t)ctx->caps.max_wg_count[1] &&
            total_pairs < (UINT64_C(1) << 24) &&
            off_b + sp_b + tl_b + part_b + xh_b <= ctx->scratch_bytes) {
            const uint64_t off_bda = ctx->scratch_bda;
            const uint64_t sp_bda = off_bda + (uint64_t)off_b;
            const uint64_t tl_bda = sp_bda + (uint64_t)sp_b;
            const uint64_t xh_bda = tl_bda + (uint64_t)tl_b;
            const uint64_t y_or_part_bda =
                reduce_sum ? (xh_bda + (uint64_t)xh_b) : ctx->output_bda[0];
            const uint32_t pf_flags = flags | (reduce_sum ? EXL3_FLAG_PART_F16 : 0U) |
                                      (pack_tr ? EXL3_FLAG_PACKED_TR : 0U);

            exl3_spv_moe_group_args ga = {
                .topk_ids_addr = ctx->input_bda[1],
                .offsets_addr = off_bda,
                .sorted_pairs_addr = sp_bda,
                .task_list_addr = tl_bda,
                .y_or_part_addr = y_or_part_bda,
                .active_t = active_t,
                .r_count = r_count,
                .num_experts = p.num_experts,
                .out_dim = p.out_dim,
                .idx_stride = (uint32_t)op->inputs[1].strides[0],
                .y_t_stride = (uint32_t)op->outputs[0].strides[0],
                .y_r_stride = reduce_sum ? 0U : (uint32_t)op->outputs[0].strides[1],
                .flags = pf_flags,
            };
            out_stages[0].shader_index = EXL3_MOE_SH_PREFILL_GROUP;
            out_stages[0].gx = 1U;
            out_stages[0].gy = 1U;
            out_stages[0].gz = 1U;
            out_stages[0].push_const_size = sizeof(ga);
            memcpy(out_stages[0].push_const, &ga, sizeof(ga));

            exl3_spv_moe_had128_args ha = {
                .x_addr = ctx->input_bda[0],
                .suh_stack_addr = ctx->input_bda[4],
                .offsets_addr = off_bda,
                .sorted_pairs_addr = sp_bda,
                .task_list_addr = tl_bda,
                .xh_f16_addr = xh_bda,
                .active_t = active_t,
                .r_count = r_count,
                .num_experts = p.num_experts,
                .in_dim = p.in_dim,
                .x_t_stride = (uint32_t)op->inputs[0].strides[0],
                .x_r_stride = x_is_3d ? (uint32_t)op->inputs[0].strides[1] : 0U,
                .flags = pf_flags,
                .pad = 0U,
            };
            out_stages[1].shader_index = EXL3_MOE_SH_PREFILL_HAD128;
            out_stages[1].gx = p.in_dim / 128U;
            out_stages[1].gy = max_tasks;
            out_stages[1].gz = 1U;
            out_stages[1].push_const_size = sizeof(ha);
            memcpy(out_stages[1].push_const, &ha, sizeof(ha));

            exl3_spv_moe_prefill_args pa = {
                .xh_f16_addr = xh_bda,
                .topk_w_addr = has_w ? ctx->input_bda[2] : 0ULL,
                .trellis_stack_addr = ctx->input_bda[3],
                .suh_stack_addr = ctx->input_bda[4],
                .meta_addr = ctx->input_bda[5],
                .offsets_addr = off_bda,
                .sorted_pairs_addr = sp_bda,
                .task_list_addr = tl_bda,
                .y_or_part_addr = y_or_part_bda,
                .active_t = active_t,
                .r_count = r_count,
                .num_experts = p.num_experts,
                .in_dim = p.in_dim,
                .out_dim = p.out_dim,
                .wt_stride = has_w ? (uint32_t)op->inputs[2].strides[0] : 0U,
                .y_t_stride = (uint32_t)op->outputs[0].strides[0],
                .y_r_stride = reduce_sum ? 0U : (uint32_t)op->outputs[0].strides[1],
                .flags = pf_flags,
                .pad = 0U,
            };
            out_stages[2].shader_index =
                use_cm_mul1_k6 ? EXL3_MOE_SH_PREFILL_CM_MUL1_K6 : EXL3_MOE_SH_PREFILL_CM;
            out_stages[2].gx = n_blocks;
            out_stages[2].gy = max_tasks;
            out_stages[2].gz = 1U;
            out_stages[2].push_const_size = sizeof(pa);
            memcpy(out_stages[2].push_const, &pa, sizeof(pa));

            if (reduce_sum) {
                exl3_spv_moe_reduce_args ra = {
                    .partials_addr = y_or_part_bda,
                    .topk_ids_addr = ctx->input_bda[1],
                    .topk_w_addr = has_w ? ctx->input_bda[2] : 0ULL,
                    .svh_stack_addr = svh_bda,
                    .y_addr = ctx->output_bda[0],
                    .active_t = active_t,
                    .r_count = r_count,
                    .num_experts = p.num_experts,
                    .out_dim = p.out_dim,
                    .idx_stride = (uint32_t)op->inputs[1].strides[0],
                    .wt_stride = has_w ? (uint32_t)op->inputs[2].strides[0] : 0U,
                    .y_t_stride = (uint32_t)op->outputs[0].strides[0],
                    .y_r_stride = 0U,
                    .split_k = 1U,
                    .flags = pf_flags,
                };
                out_stages[3].shader_index = EXL3_MOE_SH_REDUCE;
                out_stages[3].gx = n_blocks;
                out_stages[3].gy = (active_t + 7U) / 8U;
                out_stages[3].gz = 1U;
                out_stages[3].push_const_size = sizeof(ra);
                memcpy(out_stages[3].push_const, &ra, sizeof(ra));
                *out_num_stages = 4U;
            } else {
                *out_num_stages = 3U;
            }
            *out_scratch_used = off_b + sp_b + tl_b + part_b + xh_b;
            return VELRI_OK;
        }
    }

    const bool use_moe_mul1_k6 =
        ((ctx->caps.caps_mask & VELRI_EXT_SPIRV_CAP_INT_DOT) != 0U) &&
        (p.cb_mask == (1U << EXL3_CB_MUL1)) && (p.k2_mask == (1U << 6U));
    const uint32_t sh_idx =
        use_moe_mul1_k6
            ? EXL3_MOE_SH_MUL1
            : (((ctx->caps.caps_mask & VELRI_EXT_SPIRV_CAP_INT_DOT) != 0U) ? EXL3_MOE_SH_GEMV
                                                                           : EXL3_MOE_SH_FP);

    const uint32_t sk = ctx->allow_scratch
                            ? exl3_choose_moe_split_k(active_t, r_count, p.in_dim, p.out_dim,
                                                      reduce_sum, use_moe_mul1_k6,
                                                      ctx->scratch_bytes)
                            : 1U;
    const bool need_reduce = reduce_sum || (sk > 1U);
    size_t scratch_used = 0U;
    if (need_reduce) {
        scratch_used = exl3_align256((size_t)active_t * (size_t)r_count * (size_t)sk *
                                     (size_t)p.out_dim * sizeof(float));
        if (!ctx->allow_scratch || scratch_used > ctx->scratch_bytes) {
            return VELRI_ERR_UNSUPPORTED;
        }
    }
    if (r_count > 65535U) {
        return VELRI_ERR_UNSUPPORTED;
    }
    const size_t ctr_need =
        (size_t)active_t * (size_t)(reduce_sum ? 1U : r_count) * (size_t)n_blocks * sizeof(uint32_t);
    const bool use_atomic_red =
        need_reduce && (sh_idx != EXL3_MOE_SH_FP) && (ctx->atomic_counters_bda != 0ULL) &&
        ((ctx->atomic_counters_bda & 3ULL) == 0ULL) && (ctr_need <= ctx->atomic_counters_bytes);

    exl3_spv_moe_args ma = {
        .x_addr = ctx->input_bda[0],
        .topk_ids_addr = ctx->input_bda[1],
        .topk_w_addr = has_w ? ctx->input_bda[2] : 0ULL,
        .trellis_stack_addr = ctx->input_bda[3],
        .suh_stack_addr = ctx->input_bda[4],
        .meta_addr = ctx->input_bda[5],
        .y_addr = ctx->output_bda[0],
        .partials_addr = need_reduce ? ctx->scratch_bda : 0ULL,
        .counters_addr = use_atomic_red ? ctx->atomic_counters_bda : 0ULL,
        .active_t = active_t,
        .r_sk_packed = (r_count & 0xFFFFU) | ((sk & 0xFFFFU) << 16U),
        .num_experts = p.num_experts,
        .in_dim = p.in_dim,
        .out_dim = p.out_dim,
        .x_t_stride = (uint32_t)op->inputs[0].strides[0],
        .x_r_stride = x_is_3d ? (uint32_t)op->inputs[0].strides[1] : 0U,
        .idx_stride = (uint32_t)op->inputs[1].strides[0],
        .wt_stride = has_w ? (uint32_t)op->inputs[2].strides[0] : 0U,
        .y_t_stride = (uint32_t)op->outputs[0].strides[0],
        .y_r_stride = reduce_sum ? 0U : (uint32_t)op->outputs[0].strides[1],
        .flags = flags,
    };
    out_stages[0].shader_index = sh_idx;
    out_stages[0].gx = n_blocks;
    out_stages[0].gy = active_t;
    out_stages[0].gz = r_count * sk;
    out_stages[0].push_const_size = sizeof(ma);
    memcpy(out_stages[0].push_const, &ma, sizeof(ma));

    if (need_reduce && !use_atomic_red) {
        exl3_spv_moe_reduce_args ra = {
            .partials_addr = ctx->scratch_bda,
            .topk_ids_addr = ctx->input_bda[1],
            .topk_w_addr = has_w ? ctx->input_bda[2] : 0ULL,
            .svh_stack_addr = svh_bda,
            .y_addr = ctx->output_bda[0],
            .active_t = active_t,
            .r_count = r_count,
            .num_experts = p.num_experts,
            .out_dim = p.out_dim,
            .idx_stride = (uint32_t)op->inputs[1].strides[0],
            .wt_stride = has_w ? (uint32_t)op->inputs[2].strides[0] : 0U,
            .y_t_stride = (uint32_t)op->outputs[0].strides[0],
            .y_r_stride = reduce_sum ? 0U : (uint32_t)op->outputs[0].strides[1],
            .split_k = sk,
            .flags = flags,
        };
        out_stages[1].shader_index = EXL3_MOE_SH_REDUCE;
        out_stages[1].gx = n_blocks;
        out_stages[1].gy = (active_t + 7U) / 8U;
        out_stages[1].gz = reduce_sum ? 1U : r_count;
        out_stages[1].push_const_size = sizeof(ra);
        memcpy(out_stages[1].push_const, &ra, sizeof(ra));
        *out_num_stages = 2U;
    } else {
        *out_num_stages = 1U;
    }
    *out_scratch_used = scratch_used;
    return VELRI_OK;
}

/* ---- Fused Gated Linear SPIR-V Provider (`exl3.gated_linear`) ---- */

enum {
    EXL3_GATED_SH_GEMV_MUL1 = 0,
    EXL3_GATED_SH_GEMV_MUL1_K14 = 1,
    EXL3_GATED_SH_GEMV_FP = 2,
    EXL3_GATED_SH_SPLITK_RED = 3,
    EXL3_GATED_SH_HAD128_F16 = 4,
    EXL3_GATED_SH_GEMM_CM_F16 = 5,
    EXL3_GATED_SH_GEMM_CM_MUL1_F16 = 6,
    EXL3_GATED_SH_GEMM_CM_MUL1_K14 = 7,
    EXL3_GATED_SH_COUNT = 8
};
static_assert((uint32_t)EXL3_GATED_SH_COUNT <= (uint32_t)VELRI_EXT_OP_MAX_SHADERS,
              "gated shader count > cap");

static const velri_ext_spirv_shader k_exl3_gated_shaders[EXL3_GATED_SH_COUNT] = {
    [EXL3_GATED_SH_GEMV_MUL1] =
        {
            .entry_name = "main",
            .spirv_words = spv_exl3_gated_gemv_mul1,
            .spirv_bytes = sizeof(spv_exl3_gated_gemv_mul1),
            .req_caps = VELRI_EXT_SPIRV_CAP_SUBGROUP_32 | VELRI_EXT_SPIRV_CAP_INT_DOT,
        },
    [EXL3_GATED_SH_GEMV_MUL1_K14] =
        {
            .entry_name = "main",
            .spirv_words = spv_exl3_gated_gemv_mul1_k14,
            .spirv_bytes = sizeof(spv_exl3_gated_gemv_mul1_k14),
            .req_caps = VELRI_EXT_SPIRV_CAP_SUBGROUP_32 | VELRI_EXT_SPIRV_CAP_INT_DOT,
        },
    [EXL3_GATED_SH_GEMV_FP] =
        {
            .entry_name = "main",
            .spirv_words = spv_exl3_gated_gemv_fp_f32,
            .spirv_bytes = sizeof(spv_exl3_gated_gemv_fp_f32),
            .req_caps = VELRI_EXT_SPIRV_CAP_SUBGROUP_32,
        },
    [EXL3_GATED_SH_SPLITK_RED] =
        {
            .entry_name = "main",
            .spirv_words = spv_exl3_gated_splitk_reduce,
            .spirv_bytes = sizeof(spv_exl3_gated_splitk_reduce),
            .req_caps = VELRI_EXT_SPIRV_CAP_SUBGROUP_32,
        },
    [EXL3_GATED_SH_HAD128_F16] =
        {
            .entry_name = "main",
            .spirv_words = spv_exl3_gated_had128_f16,
            .spirv_bytes = sizeof(spv_exl3_gated_had128_f16),
            .req_caps = VELRI_EXT_SPIRV_CAP_SUBGROUP_32,
        },
    [EXL3_GATED_SH_GEMM_CM_F16] =
        {
            .entry_name = "main",
            .spirv_words = spv_exl3_gated_gemm_coopmat_f16,
            .spirv_bytes = sizeof(spv_exl3_gated_gemm_coopmat_f16),
            .req_caps = VELRI_EXT_SPIRV_CAP_SUBGROUP_32 | VELRI_EXT_SPIRV_CAP_COOPMAT_F16 |
                        VELRI_EXT_SPIRV_CAP_FP16_INT8 | VELRI_EXT_SPIRV_CAP_INT_DOT,
        },
    [EXL3_GATED_SH_GEMM_CM_MUL1_F16] =
        {
            .entry_name = "main",
            .spirv_words = spv_exl3_gated_gemm_coopmat_mul1_f16,
            .spirv_bytes = sizeof(spv_exl3_gated_gemm_coopmat_mul1_f16),
            .req_caps = VELRI_EXT_SPIRV_CAP_SUBGROUP_32 | VELRI_EXT_SPIRV_CAP_COOPMAT_F16 |
                        VELRI_EXT_SPIRV_CAP_FP16_INT8 | VELRI_EXT_SPIRV_CAP_INT_DOT,
        },
    [EXL3_GATED_SH_GEMM_CM_MUL1_K14] =
        {
            .entry_name = "main",
            .spirv_words = spv_exl3_gated_gemm_coopmat_mul1_k14,
            .spirv_bytes = sizeof(spv_exl3_gated_gemm_coopmat_mul1_k14),
            .req_caps = VELRI_EXT_SPIRV_CAP_SUBGROUP_32 | VELRI_EXT_SPIRV_CAP_COOPMAT_F16 |
                        VELRI_EXT_SPIRV_CAP_FP16_INT8 | VELRI_EXT_SPIRV_CAP_INT_DOT,
        },
};

static uint32_t exl3_choose_gated_split_k(uint32_t rows, uint32_t in_dim, uint32_t out_dim,
                                          uint32_t target_wgs, size_t avail_bytes) {
    if (rows > 8U) {
        return 1U;
    }
    const uint32_t n_blocks = out_dim / 128U;
    const uint32_t k_blocks = in_dim / 128U;
    if (k_blocks < 2U) {
        return 1U;
    }
    uint32_t sk = 1U;
    const uint32_t base_wgs = n_blocks * rows;
    if (base_wgs < target_wgs) {
        uint32_t want = (target_wgs + base_wgs - 1U) / base_wgs;
        if (want > 32U) want = 32U;
        if (want > k_blocks) want = k_blocks;
        uint32_t p2 = 1U;
        while (p2 * 2U <= want) {
            p2 <<= 1U;
        }
        sk = p2;
    }
    while (sk > 1U) {
        size_t need = exl3_align256((size_t)sk * 2U * (size_t)rows * (size_t)out_dim * sizeof(float));
        if (need <= avail_bytes) {
            break;
        }
        sk >>= 1U;
    }
    return sk;
}

static uint32_t exl3_choose_gated_cm_split_k(uint32_t rows, uint32_t in_dim, uint32_t out_dim,
                                             size_t avail_part_bytes) {
    const uint32_t base_wgs = (out_dim / 128U) * ((rows + 63U) / 64U);
    const uint32_t k_half_blocks = in_dim / 32U;
    if (base_wgs >= 120U || k_half_blocks < 2U) {
        return 1U;
    }
    /* When cm_sk > 1, gate/up parts split across gz = 2 * cm_sk (2x WGs per split_k). */
    uint32_t sk = 2U;
    if (base_wgs < 24U && k_half_blocks >= 4U) {
        sk = 4U;
    } else if (base_wgs < 40U && k_half_blocks >= 3U) {
        sk = 3U;
    }
    while (sk > 1U) {
        size_t need = exl3_align256((size_t)sk * 2U * (size_t)rows * (size_t)out_dim * sizeof(float));
        if (need <= avail_part_bytes) {
            break;
        }
        --sk;
    }
    return sk;
}

static size_t exl3_gated_cm_probe_scratch(uint32_t r, uint32_t in_dim, uint32_t out_dim,
                                          size_t max_scratch_bytes) {
    if (r < 16U) {
        return 0U;
    }
    const size_t xh_b = exl3_align256(2U * (size_t)r * (size_t)in_dim * sizeof(uint16_t));
    if (xh_b > max_scratch_bytes) {
        return 0U;
    }
    size_t tot = xh_b;
    const uint32_t cm_sk =
        exl3_choose_gated_cm_split_k(r, in_dim, out_dim, max_scratch_bytes - xh_b);
    if (cm_sk > 1U) {
        tot += exl3_align256((size_t)cm_sk * 2U * (size_t)r * (size_t)out_dim * sizeof(float));
    }
    return (tot <= max_scratch_bytes) ? tot : 0U;
}

static velri_status exl3_spv_gated_query(const velri_resolved_op *op,
                                         const velri_ext_spirv_caps *caps,
                                         size_t *out_scratch_bytes, uint32_t *out_builtin_mask,
                                         void *user_data) {
    (void)user_data;
    if (!op || !caps || (caps->caps_mask & VELRI_EXT_SPIRV_CAP_SUBGROUP_32) == 0U ||
        caps->max_push_const_bytes < sizeof(exl3_spv_gated_gemv_mul1_args) ||
        caps->max_push_const_bytes < sizeof(exl3_spv_gated_gemv_fp_args) ||
        caps->max_push_const_bytes < sizeof(exl3_spv_gated_gemm_coopmat_args)) {
        return VELRI_ERR_UNSUPPORTED;
    }
    exl3_gated_linear_op_params p;
    memcpy(&p, op->raw.attr.custom.params, sizeof(p));
    const uint32_t max_rows = (uint32_t)op->inputs[0].dims[0];
    size_t need = 0U;

    const bool mul1_dot = (p.cb_gate == EXL3_CB_MUL1) && (p.cb_up == EXL3_CB_MUL1) &&
                          ((caps->caps_mask & VELRI_EXT_SPIRV_CAP_INT_DOT) != 0U);
    const uint32_t dec_target = mul1_dot ? 32U : 560U;
    const uint32_t max_dec_rows = (max_rows < 15U) ? max_rows : 15U;
    for (uint32_t r = 1U; r <= max_dec_rows; ++r) {
        uint32_t sk =
            exl3_choose_gated_split_k(r, p.in_dim, p.out_dim, dec_target, caps->max_scratch_bytes);
        if (sk > 1U) {
            size_t part_b =
                exl3_align256((size_t)sk * 2U * (size_t)r * (size_t)p.out_dim * sizeof(float));
            if (part_b <= caps->max_scratch_bytes && part_b > need) {
                need = part_b;
            }
        }
    }

    const uint32_t cm_req = VELRI_EXT_SPIRV_CAP_COOPMAT_F16 | VELRI_EXT_SPIRV_CAP_FP16_INT8 |
                            VELRI_EXT_SPIRV_CAP_INT_DOT;
    if (max_rows >= 16U && (caps->caps_mask & cm_req) == cm_req) {
        const uint32_t n_blocks = p.out_dim / 128U;
        uint32_t probes[16];
        uint32_t n_probes = 0U;
        probes[n_probes++] = max_rows;
        const uint32_t r_sk4 = (23U / n_blocks) * 64U;
        if (r_sk4 >= 16U) probes[n_probes++] = (r_sk4 < max_rows) ? r_sk4 : max_rows;
        const uint32_t r_sk3 = (39U / n_blocks) * 64U;
        if (r_sk3 >= 16U) probes[n_probes++] = (r_sk3 < max_rows) ? r_sk3 : max_rows;
        const uint32_t r_sk2 = (119U / n_blocks) * 64U;
        if (r_sk2 >= 16U) probes[n_probes++] = (r_sk2 < max_rows) ? r_sk2 : max_rows;
        for (uint32_t sk = 4U; sk >= 2U; --sk) {
            const size_t denom = 2U * (size_t)p.in_dim * sizeof(uint16_t) +
                                 (size_t)sk * 2U * (size_t)p.out_dim * sizeof(float);
            if (denom > 0U) {
                size_t r_cap = caps->max_scratch_bytes / denom;
                if (r_cap > (size_t)max_rows) r_cap = max_rows;
                if (r_cap >= 16U) {
                    probes[n_probes++] = (uint32_t)r_cap;
                    if (r_cap > 16U) {
                        probes[n_probes++] = (uint32_t)(r_cap - 1U);
                    }
                }
            }
        }
        {
            const size_t denom1 = 2U * (size_t)p.in_dim * sizeof(uint16_t);
            if (denom1 > 0U) {
                size_t r_cap1 = caps->max_scratch_bytes / denom1;
                if (r_cap1 > (size_t)max_rows) r_cap1 = max_rows;
                if (r_cap1 >= 16U) {
                    probes[n_probes++] = (uint32_t)r_cap1;
                    if (r_cap1 > 16U) {
                        probes[n_probes++] = (uint32_t)(r_cap1 - 1U);
                    }
                }
            }
        }
        for (uint32_t i = 0U; i < n_probes; ++i) {
            size_t tot = exl3_gated_cm_probe_scratch(probes[i], p.in_dim, p.out_dim,
                                                     caps->max_scratch_bytes);
            if (tot > need) need = tot;
        }
        for (uint32_t r = 16U; r < max_rows; r <<= 1U) {
            size_t tot =
                exl3_gated_cm_probe_scratch(r, p.in_dim, p.out_dim, caps->max_scratch_bytes);
            if (tot > need) need = tot;
            if (r > (UINT32_MAX >> 1U)) break;
        }
    }

    if (out_scratch_bytes) *out_scratch_bytes = need;
    if (out_builtin_mask) *out_builtin_mask = 0U;
    return VELRI_OK;
}

static velri_status exl3_spv_gated_encode(const velri_ext_spirv_encode_ctx *ctx,
                                          velri_ext_spirv_stage out_stages[VELRI_EXT_SPIRV_MAX_STAGES],
                                          uint32_t *out_num_stages, size_t *out_scratch_used) {
    const velri_resolved_op *op = ctx->op;
    exl3_gated_linear_op_params p;
    memcpy(&p, op->raw.attr.custom.params, sizeof(p));
    const uint32_t rows = (ctx->active_rows > 0U && ctx->active_rows <= op->inputs[0].dims[0])
                              ? ctx->active_rows
                              : (uint32_t)op->inputs[0].dims[0];
    const uint32_t x_stride = (uint32_t)op->inputs[0].strides[0];
    const uint32_t y_stride = (uint32_t)op->outputs[0].strides[0];
    const bool has_bias = (p.flags & EXL3_FLAG_HAS_BIAS) != 0U;
    const uint64_t bg_bda = (has_bias && op->input_present[4]) ? ctx->input_bda[4] : 0ULL;
    const uint64_t bu_bda = (has_bias && op->input_present[5]) ? ctx->input_bda[5] : 0ULL;

    if ((ctx->input_bda[0] & 3ULL) != 0ULL || (ctx->input_bda[1] & 15ULL) != 0ULL ||
        (ctx->input_bda[2] & 15ULL) != 0ULL || (ctx->input_bda[3] & 7ULL) != 0ULL ||
        (ctx->output_bda[0] & 3ULL) != 0ULL || (bg_bda != 0ULL && (bg_bda & 3ULL) != 0ULL) ||
        (bu_bda != 0ULL && (bu_bda & 3ULL) != 0ULL) ||
        (ctx->allow_scratch && ctx->scratch_bytes > 0U && (ctx->scratch_bda & 15ULL) != 0ULL)) {
        return VELRI_ERR_UNSUPPORTED;
    }
    uint32_t align_flags = 0U;
    if ((ctx->input_bda[0] & 15ULL) != 0ULL || (x_stride & 3U) != 0U) {
        align_flags |= EXL3_FLAG_UNALIGNED_X;
    }
    if ((ctx->output_bda[0] & 15ULL) != 0ULL || (y_stride & 3U) != 0U) {
        align_flags |= EXL3_FLAG_UNALIGNED_Y;
    }
    if ((bg_bda != 0ULL && (bg_bda & 15ULL) != 0ULL) ||
        (bu_bda != 0ULL && (bu_bda & 15ULL) != 0ULL)) {
        align_flags |= EXL3_FLAG_UNALIGNED_BIAS;
    }
    const uint32_t flags = p.flags | align_flags;
    const bool both_mul1 = (p.cb_gate == EXL3_CB_MUL1) && (p.cb_up == EXL3_CB_MUL1);

    /* Path A: Prefill (`rows >= 16`) via Fused On-The-Fly CoopMat F16 Gated GEMM (`M_TILE=64`). */
    const uint32_t cm_req = VELRI_EXT_SPIRV_CAP_COOPMAT_F16 | VELRI_EXT_SPIRV_CAP_FP16_INT8 |
                            VELRI_EXT_SPIRV_CAP_INT_DOT;
    if (rows >= 16U && ctx->allow_scratch && (ctx->caps.caps_mask & cm_req) == cm_req) {
        const size_t xh_b = exl3_align256(2U * (size_t)rows * (size_t)p.in_dim * sizeof(uint16_t));
        if (xh_b <= ctx->scratch_bytes) {
            const uint64_t xh_bda = ctx->scratch_bda;
            const uint32_t cm_sk = exl3_choose_gated_cm_split_k(rows, p.in_dim, p.out_dim,
                                                                ctx->scratch_bytes - xh_b);
            const size_t part_b =
                (cm_sk > 1U)
                    ? exl3_align256((size_t)cm_sk * 2U * (size_t)rows * (size_t)p.out_dim *
                                    sizeof(float))
                    : 0U;
            const uint64_t part_bda = xh_bda + (uint64_t)xh_b;

            exl3_spv_gated_had128_f16_args h0 = {
                .x_addr = ctx->input_bda[0],
                .scales_gu_addr = ctx->input_bda[3],
                .out_f16_addr = xh_bda,
                .rows = rows,
                .in_dim = p.in_dim,
                .x_stride = x_stride,
                .flags = align_flags,
            };
            out_stages[0].shader_index = EXL3_GATED_SH_HAD128_F16;
            out_stages[0].gx = p.in_dim / 128U;
            out_stages[0].gy = (rows + 7U) / 8U;
            out_stages[0].gz = 1U;
            out_stages[0].push_const_size = sizeof(h0);
            memcpy(out_stages[0].push_const, &h0, sizeof(h0));

            exl3_spv_gated_gemm_coopmat_args ga = {
                .xh_f16_addr = xh_bda,
                .tr_gate_addr = ctx->input_bda[1],
                .tr_up_addr = ctx->input_bda[2],
                .scales_gu_addr = ctx->input_bda[3],
                .bias_gate_addr = bg_bda,
                .bias_up_addr = bu_bda,
                .y_addr = (cm_sk > 1U) ? part_bda : ctx->output_bda[0],
                .rows = rows,
                .in_dim = p.in_dim,
                .out_dim = p.out_dim,
                .y_stride = y_stride,
                .k2_gate = p.k2_gate,
                .k2_up = p.k2_up,
                .cb_gate = p.cb_gate,
                .cb_up = p.cb_up,
                .flags = flags,
                .split_k = cm_sk,
            };
            out_stages[1].shader_index =
                both_mul1 ? ((p.k2_gate == 14U && p.k2_up == 14U) ? EXL3_GATED_SH_GEMM_CM_MUL1_K14
                                                                  : EXL3_GATED_SH_GEMM_CM_MUL1_F16)
                          : EXL3_GATED_SH_GEMM_CM_F16;
            out_stages[1].gx = p.out_dim / 128U;
            out_stages[1].gy = (rows + 63U) / 64U;
            out_stages[1].gz = (cm_sk > 1U) ? (2U * cm_sk) : 1U;
            out_stages[1].push_const_size = sizeof(ga);
            memcpy(out_stages[1].push_const, &ga, sizeof(ga));

            if (cm_sk > 1U) {
                exl3_spv_gated_splitk_reduce_args ra = {
                    .partials_addr = part_bda,
                    .scales_gu_addr = ctx->input_bda[3],
                    .bias_gate_addr = bg_bda,
                    .bias_up_addr = bu_bda,
                    .y_addr = ctx->output_bda[0],
                    .rows = rows,
                    .in_dim = p.in_dim,
                    .out_dim = p.out_dim,
                    .y_stride = y_stride,
                    .split_k = cm_sk,
                    .flags = flags,
                };
                out_stages[2].shader_index = EXL3_GATED_SH_SPLITK_RED;
                out_stages[2].gx = p.out_dim / 128U;
                out_stages[2].gy = (rows + 7U) / 8U;
                out_stages[2].gz = 1U;
                out_stages[2].push_const_size = sizeof(ra);
                memcpy(out_stages[2].push_const, &ra, sizeof(ra));
                *out_num_stages = 3U;
            } else {
                *out_num_stages = 2U;
            }
            *out_scratch_used = xh_b + part_b;
            return VELRI_OK;
        }
    }

    /* Path B: Fast 8-warp `mul1` fused gated GEMV (`dotPacked4x8EXT`, 1-stage atomic split-K). */
    if (both_mul1 && (ctx->caps.caps_mask & VELRI_EXT_SPIRV_CAP_INT_DOT) != 0U) {
        const uint32_t sk =
            ctx->allow_scratch
                ? exl3_choose_gated_split_k(rows, p.in_dim, p.out_dim, 32U, ctx->scratch_bytes)
                : 1U;
        const size_t part_b =
            (sk > 1U)
                ? exl3_align256((size_t)sk * 2U * (size_t)rows * (size_t)p.out_dim * sizeof(float))
                : 0U;
        const size_t ctr_need = (size_t)rows * (size_t)(p.out_dim / 128U) * sizeof(uint32_t);
        const bool use_atomic_sk =
            (sk > 1U) && (ctx->atomic_counters_bda != 0ULL) &&
            ((ctx->atomic_counters_bda & 3ULL) == 0ULL) &&
            (ctr_need <= ctx->atomic_counters_bytes);

        exl3_spv_gated_gemv_mul1_args ma = {
            .x_addr = ctx->input_bda[0],
            .tr_gate_addr = ctx->input_bda[1],
            .tr_up_addr = ctx->input_bda[2],
            .scales_gu_addr = ctx->input_bda[3],
            .bias_gate_addr = bg_bda,
            .bias_up_addr = bu_bda,
            .y_addr = ctx->output_bda[0],
            .partials_addr = (sk > 1U) ? ctx->scratch_bda : 0ULL,
            .counters_addr = use_atomic_sk ? ctx->atomic_counters_bda : 0ULL,
            .rows = rows,
            .in_dim = p.in_dim,
            .out_dim = p.out_dim,
            .x_stride = x_stride,
            .y_stride = y_stride,
            .k2_gate = p.k2_gate,
            .k2_up = p.k2_up,
            .split_k = sk,
            .flags = flags,
            .pad = 0U,
        };
        out_stages[0].shader_index = (p.k2_gate == 14U && p.k2_up == 14U)
                                         ? EXL3_GATED_SH_GEMV_MUL1_K14
                                         : EXL3_GATED_SH_GEMV_MUL1;
        out_stages[0].gx = p.out_dim / 128U;
        out_stages[0].gy = rows;
        out_stages[0].gz = (sk > 1U) ? (2U * sk) : 1U;
        out_stages[0].push_const_size = sizeof(ma);
        memcpy(out_stages[0].push_const, &ma, sizeof(ma));

        if (sk > 1U && !use_atomic_sk) {
            exl3_spv_gated_splitk_reduce_args ra = {
                .partials_addr = ctx->scratch_bda,
                .scales_gu_addr = ctx->input_bda[3],
                .bias_gate_addr = bg_bda,
                .bias_up_addr = bu_bda,
                .y_addr = ctx->output_bda[0],
                .rows = rows,
                .in_dim = p.in_dim,
                .out_dim = p.out_dim,
                .y_stride = y_stride,
                .split_k = sk,
                .flags = flags,
            };
            out_stages[1].shader_index = EXL3_GATED_SH_SPLITK_RED;
            out_stages[1].gx = p.out_dim / 128U;
            out_stages[1].gy = (rows + 7U) / 8U;
            out_stages[1].gz = 1U;
            out_stages[1].push_const_size = sizeof(ra);
            memcpy(out_stages[1].push_const, &ra, sizeof(ra));
            *out_num_stages = 2U;
        } else {
            *out_num_stages = 1U;
        }
        *out_scratch_used = part_b;
        return VELRI_OK;
    }

    /* Path C: General FP32 fused gated GEMV (`mcg`/`3inst`/no INT_DOT). */
    const uint32_t sk =
        ctx->allow_scratch
            ? exl3_choose_gated_split_k(rows, p.in_dim, p.out_dim, 560U, ctx->scratch_bytes)
            : 1U;
    const size_t part_b =
        (sk > 1U) ? exl3_align256((size_t)sk * 2U * (size_t)rows * (size_t)p.out_dim * sizeof(float))
                  : 0U;
    exl3_spv_gated_gemv_fp_args fa = {
        .x_addr = ctx->input_bda[0],
        .tr_gate_addr = ctx->input_bda[1],
        .tr_up_addr = ctx->input_bda[2],
        .scales_gu_addr = ctx->input_bda[3],
        .bias_gate_addr = bg_bda,
        .bias_up_addr = bu_bda,
        .y_addr = (sk > 1U) ? ctx->scratch_bda : ctx->output_bda[0],
        .rows = rows,
        .in_dim = p.in_dim,
        .out_dim = p.out_dim,
        .x_stride = x_stride,
        .y_stride = y_stride,
        .k2_gate = p.k2_gate,
        .k2_up = p.k2_up,
        .cb_gate = p.cb_gate,
        .cb_up = p.cb_up,
        .split_k = sk,
        .flags = flags,
        .pad = 0U,
    };
    out_stages[0].shader_index = EXL3_GATED_SH_GEMV_FP;
    out_stages[0].gx = p.out_dim / 128U;
    out_stages[0].gy = rows;
    out_stages[0].gz = sk;
    out_stages[0].push_const_size = sizeof(fa);
    memcpy(out_stages[0].push_const, &fa, sizeof(fa));

    if (sk > 1U) {
        exl3_spv_gated_splitk_reduce_args ra = {
            .partials_addr = ctx->scratch_bda,
            .scales_gu_addr = ctx->input_bda[3],
            .bias_gate_addr = bg_bda,
            .bias_up_addr = bu_bda,
            .y_addr = ctx->output_bda[0],
            .rows = rows,
            .in_dim = p.in_dim,
            .out_dim = p.out_dim,
            .y_stride = y_stride,
            .split_k = sk,
            .flags = flags,
        };
        out_stages[1].shader_index = EXL3_GATED_SH_SPLITK_RED;
        out_stages[1].gx = p.out_dim / 128U;
        out_stages[1].gy = (rows + 7U) / 8U;
        out_stages[1].gz = 1U;
        out_stages[1].push_const_size = sizeof(ra);
        memcpy(out_stages[1].push_const, &ra, sizeof(ra));
        *out_num_stages = 2U;
    } else {
        *out_num_stages = 1U;
    }
    *out_scratch_used = part_b;
    return VELRI_OK;
}

#endif /* VELRI_EXL3_HAS_SPIRV_EXT */

/* ---- Custom Op Registration & Dry-Run Device Probing ---- */

static velri_status exl3_register_ext_ops(velri_context *vl_ctx, velri_ext_op_id *out_linear_id,
                                          velri_ext_op_id *out_moe_id,
                                          velri_ext_op_id *out_gated_id) {
    const velri_ext_op_desc lin_desc = {
        .name = VELRI_EXL3_LINEAR_EXT_OP_NAME,
        .user_data = nullptr,
        .flags = VELRI_EXT_OP_FLAG_DYNAMIC_SEQ,
        .weight_storage_mask = (1U << 1) | (1U << 2) | (1U << 3),
        .validate_bind_mask = 0U,
        .validate_op = exl3_linear_validate_op,
        .validate_bind = nullptr,
    };
    velri_ext_op_id lin_id = VELRI_EXT_OP_INVALID_ID;
    velri_status st = velri_context_register_ext_op(vl_ctx, &lin_desc, &lin_id);
    if (st != VELRI_OK) {
        return st;
    }

    const velri_ext_op_desc moe_desc = {
        .name = VELRI_EXL3_MOE_EXT_OP_NAME,
        .user_data = nullptr,
        .flags = VELRI_EXT_OP_FLAG_DYNAMIC_SEQ,
        .weight_storage_mask = (1U << 3) | (1U << 4) | (1U << 5),
        .validate_bind_mask = (1U << 5),
        .validate_op = exl3_moe_validate_op,
        .validate_bind = exl3_moe_validate_bind,
    };
    velri_ext_op_id moe_id = VELRI_EXT_OP_INVALID_ID;
    st = velri_context_register_ext_op(vl_ctx, &moe_desc, &moe_id);
    if (st != VELRI_OK) {
        return st;
    }

    const velri_ext_op_desc gated_desc = {
        .name = VELRI_EXL3_GATED_LINEAR_EXT_OP_NAME,
        .user_data = nullptr,
        .flags = VELRI_EXT_OP_FLAG_DYNAMIC_SEQ,
        .weight_storage_mask = (1U << 1) | (1U << 2) | (1U << 3),
        .validate_bind_mask = 0U,
        .validate_op = exl3_gated_linear_validate_op,
        .validate_bind = nullptr,
    };
    velri_ext_op_id gated_id = VELRI_EXT_OP_INVALID_ID;
    st = velri_context_register_ext_op(vl_ctx, &gated_desc, &gated_id);
    if (st != VELRI_OK) {
        return st;
    }

#if VELRI_EXL3_HAS_HOST_EXT
    static const velri_ext_host_provider_v1 k_host_lin = {
        .query = exl3_host_query,
        .exec = exl3_host_linear_exec,
    };
    static const velri_ext_host_provider_v1 k_host_moe = {
        .query = exl3_host_query,
        .exec = exl3_host_moe_exec,
    };
    static const velri_ext_host_provider_v1 k_host_gated = {
        .query = exl3_host_query,
        .exec = exl3_host_gated_linear_exec,
    };
    st = velri_context_register_ext_op_provider(vl_ctx, lin_id, VELRI_EXT_ABI_HOST_V1, &k_host_lin,
                                                sizeof(k_host_lin));
    if (st != VELRI_OK) return st;
    st = velri_context_register_ext_op_provider(vl_ctx, moe_id, VELRI_EXT_ABI_HOST_V1, &k_host_moe,
                                                sizeof(k_host_moe));
    if (st != VELRI_OK) return st;
    st = velri_context_register_ext_op_provider(vl_ctx, gated_id, VELRI_EXT_ABI_HOST_V1,
                                                &k_host_gated, sizeof(k_host_gated));
    if (st != VELRI_OK) return st;
#endif

#if VELRI_EXL3_HAS_SPIRV_EXT
    static const velri_ext_spirv_provider_v1 k_spv_lin = {
        .shaders = k_exl3_linear_shaders,
        .num_shaders = EXL3_LIN_SH_COUNT,
        .query = exl3_spv_linear_query,
        .encode = exl3_spv_linear_encode,
    };
    static const velri_ext_spirv_provider_v1 k_spv_moe = {
        .shaders = k_exl3_moe_shaders,
        .num_shaders = EXL3_MOE_SH_COUNT,
        .query = exl3_spv_moe_query,
        .encode = exl3_spv_moe_encode,
    };
    static const velri_ext_spirv_provider_v1 k_spv_gated = {
        .shaders = k_exl3_gated_shaders,
        .num_shaders = EXL3_GATED_SH_COUNT,
        .query = exl3_spv_gated_query,
        .encode = exl3_spv_gated_encode,
    };
    st = velri_context_register_ext_op_provider(vl_ctx, lin_id, VELRI_EXT_ABI_SPIRV_BDA_V1,
                                                &k_spv_lin, sizeof(k_spv_lin));
    if (st != VELRI_OK) return st;
    st = velri_context_register_ext_op_provider(vl_ctx, moe_id, VELRI_EXT_ABI_SPIRV_BDA_V1,
                                                &k_spv_moe, sizeof(k_spv_moe));
    if (st != VELRI_OK) return st;
    st = velri_context_register_ext_op_provider(vl_ctx, gated_id, VELRI_EXT_ABI_SPIRV_BDA_V1,
                                                &k_spv_gated, sizeof(k_spv_gated));
    if (st != VELRI_OK) return st;
#endif

    *out_linear_id = lin_id;
    *out_moe_id = moe_id;
    *out_gated_id = gated_id;
    return VELRI_OK;
}

static velri_status exl3_probe_linear_dev(velri_context *vl_ctx, velri_ext_op_id op_id,
                                          velri_device_id dev_id) {
    velri_graph *g = nullptr;
    velri_status st = velri_graph_create(&g);
    if (st != VELRI_OK) return st;
    velri_builder *b = nullptr;
    st = velri_b_create(g, dev_id, dev_id, &b);
    if (st != VELRI_OK) {
        velri_graph_destroy(g);
        return st;
    }
    const size_t x_dims[2] = {1U, 128U};
    const size_t tr_dims[1] = {exl3_expected_trellis_bytes(128U, 128U, 8U)};
    const size_t s_dims[1] = {128U};
    velri_tensor x = velri_b_input(b, VELRI_DTYPE_F32, 2U, x_dims);
    velri_tensor tr = velri_b_weight(b, 0ULL, VELRI_DTYPE_U8, 1U, tr_dims);
    velri_tensor suh = velri_b_weight(b, 0ULL, VELRI_DTYPE_F16, 1U, s_dims);
    velri_tensor svh = velri_b_weight(b, 0ULL, VELRI_DTYPE_F16, 1U, s_dims);
    velri_tensor out = velri_b_output(b, VELRI_DTYPE_F32, 2U, x_dims);
    velri_tensor ins[5] = {x, tr, suh, svh, VELRI_TENSOR_NONE};
    exl3_linear_op_params p = {.in_dim = 128U, .out_dim = 128U, .k2 = 8U, .cb = EXL3_CB_MUL1};
    (void)velri_b_custom_op(b, op_id, ins, 5U, out, &p, (uint32_t)sizeof(p), true);
    st = velri_b_status(b);
    velri_b_destroy(b);
    if (st == VELRI_OK) {
        st = velri_format_device_supports_graph(vl_ctx, g);
    }
    velri_graph_destroy(g);
    return st;
}

static velri_status exl3_probe_moe_dev(velri_context *vl_ctx, velri_ext_op_id op_id,
                                       velri_device_id dev_id) {
    velri_graph *g = nullptr;
    velri_status st = velri_graph_create(&g);
    if (st != VELRI_OK) return st;
    velri_builder *b = nullptr;
    st = velri_b_create(g, dev_id, dev_id, &b);
    if (st != VELRI_OK) {
        velri_graph_destroy(g);
        return st;
    }
    const size_t x_dims[2] = {1U, 128U};
    const size_t id_dims[2] = {1U, 1U};
    const size_t tr_dims[1] = {exl3_expected_trellis_bytes(128U, 128U, 8U)};
    const size_t s_dims[1] = {256U};
    const size_t m_dims[1] = {sizeof(exl3_moe_expert_meta)};
    const size_t y_dims[3] = {1U, 1U, 128U};
    velri_tensor x = velri_b_input(b, VELRI_DTYPE_F32, 2U, x_dims);
    velri_tensor ids = velri_b_input(b, VELRI_DTYPE_I32, 2U, id_dims);
    velri_tensor tr = velri_b_weight(b, 0ULL, VELRI_DTYPE_U8, 1U, tr_dims);
    velri_tensor scales = velri_b_weight(b, 0ULL, VELRI_DTYPE_F16, 1U, s_dims);
    velri_tensor meta = velri_b_weight(b, 0ULL, VELRI_DTYPE_U8, 1U, m_dims);
    velri_tensor out = velri_b_output(b, VELRI_DTYPE_F32, 3U, y_dims);
    velri_tensor ins[6] = {x, ids, VELRI_TENSOR_NONE, tr, scales, meta};
    exl3_moe_op_params p = {.num_experts = 1U, .in_dim = 128U, .out_dim = 128U, .flags = 0U};
    (void)velri_b_custom_op(b, op_id, ins, 6U, out, &p, (uint32_t)sizeof(p), true);
    st = velri_b_status(b);
    velri_b_destroy(b);
    if (st == VELRI_OK) {
        st = velri_format_device_supports_graph(vl_ctx, g);
    }
    velri_graph_destroy(g);
    return st;
}

static velri_status exl3_probe_gated_linear_dev(velri_context *vl_ctx, velri_ext_op_id op_id,
                                                velri_device_id dev_id) {
    velri_graph *g = nullptr;
    velri_status st = velri_graph_create(&g);
    if (st != VELRI_OK) return st;
    velri_builder *b = nullptr;
    st = velri_b_create(g, dev_id, dev_id, &b);
    if (st != VELRI_OK) {
        velri_graph_destroy(g);
        return st;
    }
    const size_t x_dims[2] = {1U, 128U};
    const size_t tr_dims[1] = {exl3_expected_trellis_bytes(128U, 128U, 8U)};
    const size_t s_dims[1] = {512U};
    velri_tensor x = velri_b_input(b, VELRI_DTYPE_F32, 2U, x_dims);
    velri_tensor trg = velri_b_weight(b, 0ULL, VELRI_DTYPE_U8, 1U, tr_dims);
    velri_tensor tru = velri_b_weight(b, 0ULL, VELRI_DTYPE_U8, 1U, tr_dims);
    velri_tensor sc = velri_b_weight(b, 0ULL, VELRI_DTYPE_F16, 1U, s_dims);
    velri_tensor out = velri_b_output(b, VELRI_DTYPE_F32, 2U, x_dims);
    velri_tensor ins[6] = {x, trg, tru, sc, VELRI_TENSOR_NONE, VELRI_TENSOR_NONE};
    exl3_gated_linear_op_params p = {
        .in_dim = 128U,
        .out_dim = 128U,
        .k2_gate = 8U,
        .cb_gate = EXL3_CB_MUL1,
        .k2_up = 8U,
        .cb_up = EXL3_CB_MUL1,
        .flags = EXL3_FLAG_ACT_SILU_GATED,
        .pad = 0U,
    };
    (void)velri_b_custom_op(b, op_id, ins, 6U, out, &p, (uint32_t)sizeof(p), true);
    st = velri_b_status(b);
    velri_b_destroy(b);
    if (st == VELRI_OK) {
        st = velri_format_device_supports_graph(vl_ctx, g);
    }
    velri_graph_destroy(g);
    return st;
}

/* ---- Model Builder Hooks ---- */

typedef struct {
    const velri_format_reader *reader;
    velri_format_query_consumers_fn query_consumers;
    void *query_consumers_user;
    uint64_t linear_provider_mask;
    uint64_t moe_provider_mask;
    uint64_t gated_linear_provider_mask;
    velri_ext_op_id linear_op_id;
    velri_ext_op_id moe_op_id;
    velri_ext_op_id gated_linear_op_id;
    uint32_t pad;
} exl3_builder_attach_state;

static_assert(sizeof(exl3_builder_attach_state) <=
                  sizeof(((velri_format_builder_ctx *)0)->storage),
              "exl3_builder_attach_state exceeds velri_format_builder_ctx storage");

static bool exl3_weight_is_dense_cb(const char *logical_weight_name, void *user) {
    exl3_builder_attach_state st;
    memcpy(&st, user, sizeof(st));
    return exl3_find_linear_by_weight(st.reader, logical_weight_name) == nullptr;
}

static bool exl3_custom_linear_cb(velri_model_builder *mb, const char *logical_weight_name,
                                  const char *bias_name_or_null, velri_tensor x_f32,
                                  velri_tensor out_or_none, size_t out_dim, bool is_tied,
                                  void *user, velri_tensor *out_result) {
    exl3_builder_attach_state st;
    memcpy(&st, user, sizeof(st));
    const exl3_linear_entry *le = exl3_find_linear_by_weight(st.reader, logical_weight_name);
    if (!le) {
        return false;
    }
    if (x_f32.rank != 2U || x_f32.dims[1] != le->in_dim || out_dim != le->out_dim) {
        velri_mb_set_error(mb, VELRI_ERR_INVALID);
        return true;
    }

    velri_format_weight_consumers cons;
    memset(&cons, 0, sizeof(cons));
    velri_status qst = st.query_consumers(mb, false, is_tied, st.query_consumers_user, &cons);
    if (qst != VELRI_OK) {
        velri_mb_set_error(mb, qst);
        return true;
    }

    const bool use_native = !cons.force_fallback && cons.gather_consumers == 0U &&
                            ((cons.linear_consumers & st.linear_provider_mask) ==
                             cons.linear_consumers);

    velri_tensor bias_t = VELRI_TENSOR_NONE;
    if (bias_name_or_null && bias_name_or_null[0] != '\0') {
        const size_t b_dims[1] = {out_dim};
        bias_t = velri_mb_weight(mb, bias_name_or_null, VELRI_DTYPE_F32, 1U, b_dims);
        if (velri_mb_status(mb) != VELRI_OK) {
            return true;
        }
    }

    if (!use_native) {
        /* Mandatory pure-MatOp fallback: materialize dense F32 `[N, K]` on bind. */
        const size_t w_dims[2] = {out_dim, le->in_dim};
        velri_tensor w_f32 =
            is_tied ? velri_mb_weight_shared(mb, logical_weight_name, VELRI_DTYPE_F32, 2U, w_dims)
                    : velri_mb_weight(mb, logical_weight_name, VELRI_DTYPE_F32, 2U, w_dims);
        if (velri_mb_status(mb) != VELRI_OK) {
            return true;
        }
        if (out_or_none.valid) {
            *out_result = velri_b_linear_into(velri_mb_compute(mb), x_f32, w_f32, bias_t,
                                              out_or_none);
        } else {
            *out_result = velri_b_linear(velri_mb_compute(mb), x_f32, w_f32, bias_t);
        }
        return true;
    }

    const size_t tr_dims[1] = {st.reader->raw_tensors[le->trellis_idx].byte_size};
    const size_t suh_dims[1] = {le->in_dim};
    const size_t svh_dims[1] = {le->out_dim};
    velri_tensor tr_t =
        is_tied ? velri_mb_weight_shared(mb, le->trellis_name, VELRI_DTYPE_U8, 1U, tr_dims)
                : velri_mb_weight(mb, le->trellis_name, VELRI_DTYPE_U8, 1U, tr_dims);
    velri_tensor suh_t =
        is_tied ? velri_mb_weight_shared(mb, le->suh_name, VELRI_DTYPE_F16, 1U, suh_dims)
                : velri_mb_weight(mb, le->suh_name, VELRI_DTYPE_F16, 1U, suh_dims);
    velri_tensor svh_t =
        is_tied ? velri_mb_weight_shared(mb, le->svh_name, VELRI_DTYPE_F16, 1U, svh_dims)
                : velri_mb_weight(mb, le->svh_name, VELRI_DTYPE_F16, 1U, svh_dims);
    if (velri_mb_status(mb) != VELRI_OK) {
        return true;
    }

    velri_tensor out = out_or_none;
    if (!out.valid) {
        const size_t y_dims[2] = {x_f32.dims[0], out_dim};
        out = velri_b_scratch(velri_mb_compute(mb), VELRI_DTYPE_F32, 2U, y_dims);
        if (!out.valid) {
            return true;
        }
    }

    velri_tensor inputs[5] = {x_f32, tr_t, suh_t, svh_t, bias_t};
    exl3_linear_op_params params = {
        .in_dim = le->in_dim,
        .out_dim = le->out_dim,
        .k2 = le->k2,
        .cb = le->cb,
        .flags = bias_t.valid ? EXL3_FLAG_HAS_BIAS : 0U,
        .pad = 0U,
    };
    *out_result = velri_b_custom_op(velri_mb_compute(mb), st.linear_op_id, inputs, 5U, out, &params,
                                    (uint32_t)sizeof(params), x_f32.is_seq_dynamic);
    return true;
}

static bool exl3_custom_gated_mlp_cb(velri_model_builder *mb, const char *gate_weight_name,
                                     const char *gate_bias_or_null, const char *up_weight_name,
                                     const char *up_bias_or_null, velri_tensor x_f32,
                                     size_t out_dim, velri_act_kind act, float clamp_limit,
                                     void *user, velri_tensor *out_result) {
    if (clamp_limit != 0.0f || (act != VELRI_ACT_SILU && act != VELRI_ACT_GELU_TANH)) {
        return false;
    }
    exl3_builder_attach_state st;
    memcpy(&st, user, sizeof(st));
    const exl3_linear_entry *ge = exl3_find_linear_by_weight(st.reader, gate_weight_name);
    const exl3_linear_entry *ue = exl3_find_linear_by_weight(st.reader, up_weight_name);
    if (!ge || !ue || ge->in_dim != ue->in_dim || ge->out_dim != ue->out_dim ||
        x_f32.dtype != VELRI_DTYPE_F32 || x_f32.rank != 2U || x_f32.dims[1] != ge->in_dim ||
        out_dim != ge->out_dim) {
        return false;
    }

    velri_format_weight_consumers cons;
    memset(&cons, 0, sizeof(cons));
    velri_status qst = st.query_consumers(mb, false, false, st.query_consumers_user, &cons);
    if (qst != VELRI_OK) {
        velri_mb_set_error(mb, qst);
        return true;
    }
    const bool use_native = !cons.force_fallback && cons.gather_consumers == 0U &&
                            ((cons.linear_consumers & st.gated_linear_provider_mask) ==
                             cons.linear_consumers);
    if (!use_native) {
        return false;
    }

    /* Format virtual packed scales name `<parent>.<gate_leaf>+<up_leaf>.exl3_gu_scales`. */
    const size_t gw_len = strlen(gate_weight_name);
    const size_t uw_len = strlen(up_weight_name);
    if (gw_len <= 7U || uw_len <= 7U || strcmp(gate_weight_name + gw_len - 7U, ".weight") != 0 ||
        strcmp(up_weight_name + uw_len - 7U, ".weight") != 0) {
        return false;
    }
    const size_t g_base_len = gw_len - 7U;
    const size_t u_base_len = uw_len - 7U;
    if (memchr(gate_weight_name, '+', g_base_len) != nullptr ||
        memchr(up_weight_name, '+', u_base_len) != nullptr) {
        return false;
    }
    size_t g_dot = SIZE_MAX;
    size_t u_dot = SIZE_MAX;
    for (size_t i = g_base_len; i > 0U; --i) {
        if (gate_weight_name[i - 1U] == '.') {
            g_dot = i - 1U;
            break;
        }
    }
    for (size_t i = u_base_len; i > 0U; --i) {
        if (up_weight_name[i - 1U] == '.') {
            u_dot = i - 1U;
            break;
        }
    }
    if (g_dot != u_dot || (g_dot != SIZE_MAX && memcmp(gate_weight_name, up_weight_name, g_dot) != 0)) {
        return false;
    }
    const size_t leaf_off = (g_dot == SIZE_MAX) ? 0U : (g_dot + 1U);
    const size_t g_leaf_len = g_base_len - leaf_off;
    const size_t u_leaf_len = u_base_len - leaf_off;
    if (g_leaf_len == 0U || u_leaf_len == 0U) {
        return false;
    }
    char scales_name[VELRI_MANIFEST_NAME_MAX];
    int sn = 0;
    if (g_dot == SIZE_MAX) {
        sn = snprintf(scales_name, sizeof(scales_name), "%.*s+%.*s.exl3_gu_scales", (int)g_leaf_len,
                      gate_weight_name + leaf_off, (int)u_leaf_len, up_weight_name + leaf_off);
    } else {
        sn = snprintf(scales_name, sizeof(scales_name), "%.*s.%.*s+%.*s.exl3_gu_scales",
                      (int)g_dot, gate_weight_name, (int)g_leaf_len, gate_weight_name + leaf_off,
                      (int)u_leaf_len, up_weight_name + leaf_off);
    }
    if (sn <= 0 || (size_t)sn >= sizeof(scales_name)) {
        return false;
    }

    const size_t trg_dims[1] = {st.reader->raw_tensors[ge->trellis_idx].byte_size};
    const size_t tru_dims[1] = {st.reader->raw_tensors[ue->trellis_idx].byte_size};
    const size_t sc_dims[1] = {2U * (size_t)ge->in_dim + 2U * (size_t)ge->out_dim};
    velri_tensor tr_g = velri_mb_weight(mb, ge->trellis_name, VELRI_DTYPE_U8, 1U, trg_dims);
    velri_tensor tr_u = velri_mb_weight(mb, ue->trellis_name, VELRI_DTYPE_U8, 1U, tru_dims);
    velri_tensor sc_gu = velri_mb_weight(mb, scales_name, VELRI_DTYPE_F16, 1U, sc_dims);
    velri_tensor bg_t = VELRI_TENSOR_NONE;
    velri_tensor bu_t = VELRI_TENSOR_NONE;
    if (gate_bias_or_null && gate_bias_or_null[0] != '\0') {
        const size_t b_dims[1] = {out_dim};
        bg_t = velri_mb_weight(mb, gate_bias_or_null, VELRI_DTYPE_F32, 1U, b_dims);
    }
    if (up_bias_or_null && up_bias_or_null[0] != '\0') {
        const size_t b_dims[1] = {out_dim};
        bu_t = velri_mb_weight(mb, up_bias_or_null, VELRI_DTYPE_F32, 1U, b_dims);
    }
    if (velri_mb_status(mb) != VELRI_OK) {
        return true;
    }

    const size_t y_dims[2] = {x_f32.dims[0], out_dim};
    velri_tensor out = velri_b_scratch(velri_mb_compute(mb), VELRI_DTYPE_F32, 2U, y_dims);
    if (!out.valid) {
        return true;
    }

    uint32_t flags =
        (act == VELRI_ACT_SILU) ? EXL3_FLAG_ACT_SILU_GATED : EXL3_FLAG_ACT_GELU_GATED;
    if (bg_t.valid || bu_t.valid) {
        flags |= EXL3_FLAG_HAS_BIAS;
    }
    velri_tensor inputs[6] = {x_f32, tr_g, tr_u, sc_gu, bg_t, bu_t};
    exl3_gated_linear_op_params params = {
        .in_dim = ge->in_dim,
        .out_dim = ge->out_dim,
        .k2_gate = ge->k2,
        .cb_gate = ge->cb,
        .k2_up = ue->k2,
        .cb_up = ue->cb,
        .flags = flags,
        .pad = 0U,
    };
    *out_result = velri_b_custom_op(velri_mb_compute(mb), st.gated_linear_op_id, inputs, 6U, out,
                                    &params, (uint32_t)sizeof(params), x_f32.is_seq_dynamic);
    return true;
}

static bool emit_single_moe_group(velri_model_builder *mb, const exl3_builder_attach_state *st,
                                  const exl3_moe_group *g, velri_tensor x_f32,
                                  velri_tensor topk_ids, velri_tensor topk_weights_or_none,
                                  bool reduce_sum, uint32_t act_flag, velri_tensor *out_result) {
    velri_format_weight_consumers cons;
    memset(&cons, 0, sizeof(cons));
    velri_status qst = st->query_consumers(mb, false, false, st->query_consumers_user, &cons);
    if (qst != VELRI_OK) {
        velri_mb_set_error(mb, qst);
        return true;
    }
    const bool use_native =
        !cons.force_fallback &&
        ((cons.linear_consumers & st->moe_provider_mask) == cons.linear_consumers);

    const uint32_t route_e = g->is_fused_gate_up ? g->num_experts / 2U : g->num_experts;
    const size_t y_cols = g->is_fused_gate_up ? 2U * (size_t)g->out_dim : (size_t)g->out_dim;

    if (act_flag != 0U) {
        if (x_f32.dtype != VELRI_DTYPE_F32 || (x_f32.rank != 2U && x_f32.rank != 3U)) {
            return false;
        }
        const size_t x_cols = (x_f32.rank == 3U) ? x_f32.dims[2] : x_f32.dims[1];
        if (!use_native || g->is_fused_gate_up || x_cols != 2U * (size_t)g->in_dim) {
            return false;
        }
    }

    if (!use_native) {
        const size_t w_dims[3] = {route_e, y_cols, g->in_dim};
        velri_tensor w_f32 = velri_mb_weight(mb, g->fallback_vname, VELRI_DTYPE_F32, 3U, w_dims);
        if (velri_mb_status(mb) != VELRI_OK) {
            return true;
        }
        *out_result = velri_b_indexed_linear(velri_mb_compute(mb), x_f32, w_f32, topk_ids,
                                             topk_weights_or_none, reduce_sum);
        return true;
    }

    const size_t tr_dims[1] = {(size_t)g->total_trellis_bytes};
    const size_t scales_dims[1] = {(size_t)g->num_experts * ((size_t)g->in_dim + (size_t)g->out_dim)};
    const size_t meta_dims[1] = {(size_t)g->num_experts * sizeof(exl3_moe_expert_meta)};

    velri_tensor tr_t = velri_mb_weight(mb, g->trellis_vname, VELRI_DTYPE_U8, 1U, tr_dims);
    velri_tensor scales_t = velri_mb_weight(mb, g->scales_vname, VELRI_DTYPE_F16, 1U, scales_dims);
    velri_tensor meta_t = velri_mb_weight(mb, g->meta_vname, VELRI_DTYPE_U8, 1U, meta_dims);
    if (velri_mb_status(mb) != VELRI_OK) {
        return true;
    }

    const size_t t_dim = topk_ids.dims[0];
    const size_t r_dim = topk_ids.dims[1];
    velri_tensor out = VELRI_TENSOR_NONE;
    if (reduce_sum) {
        const size_t y_dims[2] = {t_dim, y_cols};
        out = velri_b_scratch(velri_mb_compute(mb), VELRI_DTYPE_F32, 2U, y_dims);
    } else {
        const size_t y_dims[3] = {t_dim, r_dim, y_cols};
        out = velri_b_scratch(velri_mb_compute(mb), VELRI_DTYPE_F32, 3U, y_dims);
    }
    if (!out.valid) {
        return true;
    }

    const bool dyn = x_f32.is_seq_dynamic || topk_ids.is_seq_dynamic ||
                     (topk_weights_or_none.valid && topk_weights_or_none.is_seq_dynamic);
    uint32_t flags = act_flag;
    if (reduce_sum) flags |= EXL3_FLAG_REDUCE_SUM;
    if (x_f32.rank == 3U) flags |= EXL3_FLAG_X_IS_3D;
    if (topk_weights_or_none.valid) flags |= EXL3_FLAG_HAS_WEIGHTS;
    if (g->is_fused_gate_up) flags |= EXL3_FLAG_FUSED_GU;

    uint32_t cb_mask = 0U;
    uint32_t k2_mask = 0U;
    for (uint32_t e = 0U; e < g->num_experts; ++e) {
        const exl3_linear_entry *le = &st->reader->linears[g->linear_ids[e]];
        if (le->cb < 32U) cb_mask |= (1U << le->cb);
        if (le->k2 < 32U) k2_mask |= (1U << le->k2);
    }

    velri_tensor inputs[6] = {x_f32, topk_ids, topk_weights_or_none, tr_t, scales_t, meta_t};
    exl3_moe_op_params params = {
        .num_experts = route_e,
        .in_dim = g->in_dim,
        .out_dim = (uint32_t)y_cols,
        .flags = flags,
        .cb_mask = cb_mask,
        .k2_mask = k2_mask,
    };
    *out_result = velri_b_custom_op(velri_mb_compute(mb), st->moe_op_id, inputs, 6U, out, &params,
                                    (uint32_t)sizeof(params), dyn);
    return true;
}

static bool exl3_custom_moe_linear_cb(velri_model_builder *mb, const char *expert_prefix,
                                      const char *proj_name, uint32_t num_experts,
                                      velri_tensor x_f32, velri_tensor topk_ids,
                                      velri_tensor topk_weights_or_none, size_t out_dim,
                                      bool reduce_sum, void *user, velri_tensor *out_result) {
    exl3_builder_attach_state st;
    memcpy(&st, user, sizeof(st));

    const exl3_moe_group *direct =
        exl3_find_moe_group(st.reader, expert_prefix, proj_name, num_experts);
    if (direct) {
        if (direct->out_dim != out_dim) {
            velri_mb_set_error(mb, VELRI_ERR_INVALID);
            return true;
        }
        return emit_single_moe_group(mb, &st, direct, x_f32, topk_ids, topk_weights_or_none,
                                     reduce_sum, 0U, out_result);
    }

    /* Fused `gate_up_proj` synthesized from separate `gate_proj` + `up_proj` EXL3 experts
     * (standard upstream ExLlamaV3 MoE checkpoint layout): one op over `2E` stacked slabs. */
    if (!reduce_sum && strcmp(proj_name, "gate_up_proj") == 0) {
        const exl3_moe_group *fg =
            exl3_find_fused_gate_up_group(st.reader, expert_prefix, num_experts);
        if (fg) {
            if (2U * (size_t)fg->out_dim != out_dim) {
                velri_mb_set_error(mb, VELRI_ERR_INVALID);
                return true;
            }
            return emit_single_moe_group(mb, &st, fg, x_f32, topk_ids, topk_weights_or_none,
                                         false, 0U, out_result);
        }
    }

    return false;
}

static bool exl3_custom_moe_gated_down_cb(velri_model_builder *mb, const char *expert_prefix,
                                          const char *proj_name, uint32_t num_experts,
                                          velri_tensor gate_up_f32, velri_tensor topk_ids,
                                          velri_tensor topk_weights_or_none, size_t out_dim,
                                          velri_act_kind act, float clamp_limit, bool reduce_sum,
                                          void *user, velri_tensor *out_result) {
    if (clamp_limit != 0.0f || (act != VELRI_ACT_SILU && act != VELRI_ACT_GELU_TANH)) {
        return false;
    }
    exl3_builder_attach_state st;
    memcpy(&st, user, sizeof(st));

    const exl3_moe_group *direct =
        exl3_find_moe_group(st.reader, expert_prefix, proj_name, num_experts);
    if (!direct || direct->is_fused_gate_up || direct->out_dim != out_dim) {
        return false;
    }
    const uint32_t act_flag =
        (act == VELRI_ACT_SILU) ? EXL3_FLAG_ACT_SILU_GATED : EXL3_FLAG_ACT_GELU_GATED;
    return emit_single_moe_group(mb, &st, direct, gate_up_f32, topk_ids, topk_weights_or_none,
                                 reduce_sum, act_flag, out_result);
}

velri_rc velri_exl3_attach_builder(const velri_format_reader *reader, velri_context *vl_ctx,
                                   velri_model_builder *mb, const velri_format_attach_opts *opts,
                                   velri_format_builder_ctx *bctx) {
    if (!reader || !vl_ctx || !mb || !opts || !opts->query_consumers || !bctx) {
        return VELRI_RC_ERR_INVALID;
    }
    if (reader->num_linears == 0U) {
        return VELRI_RC_OK;
    }

    velri_ext_op_id linear_id = VELRI_EXT_OP_INVALID_ID;
    velri_ext_op_id moe_id = VELRI_EXT_OP_INVALID_ID;
    velri_ext_op_id gated_id = VELRI_EXT_OP_INVALID_ID;
    velri_status st = exl3_register_ext_ops(vl_ctx, &linear_id, &moe_id, &gated_id);
    if (st != VELRI_OK) {
        return velri_format_rc_from_status(st);
    }

    const uint64_t disabled_mask = opts->disabled_provider_mask;
    uint64_t linear_mask = 0U;
    uint64_t moe_mask = 0U;
    uint64_t gated_mask = 0U;
    uint32_t ndev = velri_context_device_count(vl_ctx);
    if (ndev > 64U) {
        ndev = 64U;
    }
    for (uint32_t d = 0U; d < ndev; ++d) {
        if ((disabled_mask & (UINT64_C(1) << d)) != 0U) {
            continue;
        }
        velri_status pst = exl3_probe_linear_dev(vl_ctx, linear_id, d);
        if (pst == VELRI_OK) {
            linear_mask |= (UINT64_C(1) << d);
        } else if (pst != VELRI_ERR_UNSUPPORTED) {
            return velri_format_rc_from_status(pst);
        }
        pst = exl3_probe_moe_dev(vl_ctx, moe_id, d);
        if (pst == VELRI_OK) {
            moe_mask |= (UINT64_C(1) << d);
        } else if (pst != VELRI_ERR_UNSUPPORTED) {
            return velri_format_rc_from_status(pst);
        }
        pst = exl3_probe_gated_linear_dev(vl_ctx, gated_id, d);
        if (pst == VELRI_OK) {
            gated_mask |= (UINT64_C(1) << d);
        } else if (pst != VELRI_ERR_UNSUPPORTED) {
            return velri_format_rc_from_status(pst);
        }
    }

    exl3_builder_attach_state state = {
        .reader = reader,
        .query_consumers = opts->query_consumers,
        .query_consumers_user = opts->query_consumers_user,
        .linear_provider_mask = linear_mask,
        .moe_provider_mask = moe_mask,
        .gated_linear_provider_mask = gated_mask,
        .linear_op_id = linear_id,
        .moe_op_id = moe_id,
        .gated_linear_op_id = gated_id,
        .pad = 0U,
    };
    memcpy(bctx->storage, &state, sizeof(state));
    velri_mb_set_custom_linear(mb, exl3_custom_linear_cb, bctx->storage);
    velri_mb_set_custom_moe_linear(mb, exl3_custom_moe_linear_cb, bctx->storage);
    velri_mb_set_custom_moe_gated_down(mb, exl3_custom_moe_gated_down_cb, bctx->storage);
    velri_mb_set_custom_gated_mlp(mb, exl3_custom_gated_mlp_cb, bctx->storage);
    velri_mb_set_weight_is_dense(mb, exl3_weight_is_dense_cb, bctx->storage);
    return VELRI_RC_OK;
}
