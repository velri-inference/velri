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
 * EXL3 Custom Operation Plugin (`exl3.linear` & `exl3.moe_linear`) & Graph Builder Hook.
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

static velri_status exl3_moe_validate_op(const velri_resolved_op *op, void *user_data) {
    (void)user_data;
    if (!op || op->num_inputs != 6U || op->num_outputs != 1U ||
        op->raw.attr.custom.params_size != sizeof(exl3_moe_op_params)) {
        return VELRI_ERR_INVALID;
    }
    exl3_moe_op_params p;
    memcpy(&p, op->raw.attr.custom.params, sizeof(p));
    if (p.num_experts == 0U || p.in_dim == 0U || p.out_dim == 0U ||
        (p.in_dim % EXL3_HAD_DIM) != 0U || (p.out_dim % EXL3_HAD_DIM) != 0U) {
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
    if (x_is_3d) {
        if (x->rank != 3U || x->dims[0] != t_dim || x->dims[1] != r_dim || x->dims[2] != p.in_dim ||
            x->strides[2] != 1U) {
            return VELRI_ERR_INVALID;
        }
    } else {
        if (x->rank != 2U || x->dims[0] != t_dim || x->dims[1] != p.in_dim || x->strides[1] != 1U) {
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
    const size_t expect_scales =
        (size_t)p.num_experts * ((size_t)p.in_dim + (size_t)p.out_dim);
    if (!op->input_present[4] || scales->dtype != VELRI_DTYPE_F16 || scales->rank != 1U ||
        scales->dims[0] != expect_scales) {
        return VELRI_ERR_INVALID;
    }
    if (!op->input_present[5] || meta->dtype != VELRI_DTYPE_U8 || meta->rank != 1U ||
        meta->dims[0] != (size_t)p.num_experts * sizeof(exl3_moe_expert_meta)) {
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
    const size_t meta_bytes = (size_t)p.num_experts * sizeof(exl3_moe_expert_meta);
    if (!ctx->host_ptrs[5] || ctx->byte_sizes[5] < meta_bytes) {
        return VELRI_ERR_INVALID;
    }
    const exl3_moe_expert_meta *meta = (const exl3_moe_expert_meta *)ctx->host_ptrs[5];
    for (uint32_t e = 0U; e < p.num_experts; ++e) {
        if (!exl3_k2_is_valid(meta[e].k2, meta[e].cb)) {
            return VELRI_ERR_INVALID;
        }
        if ((meta[e].trellis_byte_off & 15ULL) != 0ULL) {
            return VELRI_ERR_INVALID;
        }
        const size_t eb = exl3_expected_trellis_bytes(p.in_dim, p.out_dim, meta[e].k2);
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
    const uint16_t *svh = suh + (size_t)p.num_experts * (size_t)p.in_dim;
    const exl3_moe_expert_meta *meta = (const exl3_moe_expert_meta *)ctx->inputs[5];
    float *y = (float *)ctx->outputs[0];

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
    uint32_t pad;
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
} exl3_spv_gemm_coopmat_args;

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

typedef struct {
    uint64_t x_addr;
    uint64_t topk_w_addr;
    uint64_t trellis_stack_addr;
    uint64_t suh_stack_addr;
    uint64_t meta_addr;
    uint64_t offsets_addr;
    uint64_t sorted_pairs_addr;
    uint64_t y_or_part_addr;
    uint32_t active_t;
    uint32_t r_count;
    uint32_t num_experts;
    uint32_t in_dim;
    uint32_t out_dim;
    uint32_t x_t_stride;
    uint32_t x_r_stride;
    uint32_t wt_stride;
    uint32_t y_t_stride;
    uint32_t y_r_stride;
    uint32_t flags;
    uint32_t pad;
} exl3_spv_moe_prefill_args;

static inline size_t exl3_align256(size_t n) {
    return (n + 255U) & ~(size_t)255U;
}

static uint32_t exl3_choose_split_k(uint32_t rows, uint32_t in_dim, uint32_t out_dim,
                                    uint32_t cols_per_wg, size_t avail_partials_bytes) {
    if (rows > 8U) {
        return 1U;
    }
    const uint32_t n_blocks = (out_dim + cols_per_wg - 1U) / cols_per_wg;
    const uint32_t k_blocks = in_dim / 128U;
    if (k_blocks < 4U) {
        return 1U;
    }
    /* At 128 cols/WG (4 warps), target >= 560 WGs (~32 warps/SM on 70-SM GPUs) to
     * saturate DRAM latency and eliminate partial-wave tail effects. */
    uint32_t sk = 1U;
    const uint32_t base_wgs = n_blocks * rows;
    if (base_wgs < 560U) {
        uint32_t want = (560U + base_wgs - 1U) / base_wgs;
        if (want > 16U) want = 16U;
        uint32_t max_k_sk = k_blocks / 2U;
        if (max_k_sk < 1U) max_k_sk = 1U;
        if (want > max_k_sk) want = max_k_sk;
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

enum {
    EXL3_LIN_SH_GEMV_MUL1_K4W = 0,
    EXL3_LIN_SH_GEMV_MUL1_K35W = 1,
    EXL3_LIN_SH_GEMV_MUL1_K3W = 2,
    EXL3_LIN_SH_GEMV_MUL1 = 3,
    EXL3_LIN_SH_GEMV_FP = 4,
    EXL3_LIN_SH_SPLITK_RED = 5,
    EXL3_LIN_SH_HAD128_F16 = 6,
    EXL3_LIN_SH_GEMM_COOPMAT = 7,
    EXL3_LIN_SH_COUNT = 8
};

static const velri_ext_spirv_shader k_exl3_linear_shaders[EXL3_LIN_SH_COUNT] = {
    [EXL3_LIN_SH_GEMV_MUL1_K4W] =
        {
            .entry_name = "main",
            .spirv_words = spv_exl3_gemv_mul1_k4_wide,
            .spirv_bytes = sizeof(spv_exl3_gemv_mul1_k4_wide),
            .req_caps = VELRI_EXT_SPIRV_CAP_SUBGROUP_32 | VELRI_EXT_SPIRV_CAP_INT_DOT,
        },
    [EXL3_LIN_SH_GEMV_MUL1_K35W] =
        {
            .entry_name = "main",
            .spirv_words = spv_exl3_gemv_mul1_k35_wide,
            .spirv_bytes = sizeof(spv_exl3_gemv_mul1_k35_wide),
            .req_caps = VELRI_EXT_SPIRV_CAP_SUBGROUP_32 | VELRI_EXT_SPIRV_CAP_INT_DOT,
        },
    [EXL3_LIN_SH_GEMV_MUL1_K3W] =
        {
            .entry_name = "main",
            .spirv_words = spv_exl3_gemv_mul1_k3_wide,
            .spirv_bytes = sizeof(spv_exl3_gemv_mul1_k3_wide),
            .req_caps = VELRI_EXT_SPIRV_CAP_SUBGROUP_32 | VELRI_EXT_SPIRV_CAP_INT_DOT,
        },
    [EXL3_LIN_SH_GEMV_MUL1] =
        {
            .entry_name = "main",
            .spirv_words = spv_exl3_gemv_mul1_i8,
            .spirv_bytes = sizeof(spv_exl3_gemv_mul1_i8),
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
};

static size_t exl3_coopmat_prefill_scratch_bytes(uint32_t rows, uint32_t in_dim) {
    return exl3_align256((size_t)rows * (size_t)in_dim * sizeof(uint16_t));
}

static velri_status exl3_spv_linear_query(const velri_resolved_op *op,
                                          const velri_ext_spirv_caps *caps,
                                          size_t *out_scratch_bytes, uint32_t *out_builtin_mask,
                                          void *user_data) {
    (void)user_data;
    if (!op || !caps || (caps->caps_mask & VELRI_EXT_SPIRV_CAP_SUBGROUP_32) == 0U ||
        caps->max_push_const_bytes < sizeof(exl3_spv_gemv_mul1_args) ||
        caps->max_push_const_bytes < sizeof(exl3_spv_gemv_fp_args)) {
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
    for (uint32_t r = 1U; r <= max_dec_rows; ++r) {
        uint32_t sk = exl3_choose_split_k(r, p.in_dim, p.out_dim, cols_wg, caps->max_scratch_bytes);
        if (sk > 1U) {
            size_t part_b =
                exl3_align256((size_t)sk * (size_t)r * (size_t)p.out_dim * sizeof(float));
            if (part_b <= caps->max_scratch_bytes && part_b > need) {
                need = part_b;
            }
        }
    }

    /* Scratch for fused in-kernel EXL3 Dequant + CoopMat F16 GEMM (ONLY xh_f16; 0 B W_f16!). */
    const uint32_t cm_req = VELRI_EXT_SPIRV_CAP_COOPMAT_F16 | VELRI_EXT_SPIRV_CAP_FP16_INT8 |
                            VELRI_EXT_SPIRV_CAP_INT_DOT;
    if (max_rows >= 16U && (caps->caps_mask & cm_req) == cm_req) {
        size_t cm_b = exl3_coopmat_prefill_scratch_bytes(max_rows, p.in_dim);
        if (cm_b <= caps->max_scratch_bytes && cm_b > need) {
            need = cm_b;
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

    /* Path A: Prefill (`rows >= 16`) via Fused In-Kernel EXL3 Dequant + CoopMat F16 GEMM
     *         (2 stages total: `exl3_had128_f16` + `exl3_gemm_coopmat_f16`, 0 B W_f16 scratch!). */
    const uint32_t cm_req = VELRI_EXT_SPIRV_CAP_COOPMAT_F16 | VELRI_EXT_SPIRV_CAP_FP16_INT8 |
                            VELRI_EXT_SPIRV_CAP_INT_DOT;
    if (rows >= 16U && ctx->allow_scratch && (ctx->caps.caps_mask & cm_req) == cm_req) {
        const size_t xh_b = exl3_coopmat_prefill_scratch_bytes(rows, p.in_dim);
        if (xh_b <= ctx->scratch_bytes) {
            const uint64_t xh_bda = ctx->scratch_bda;

            /* Stage 0: xh_f16 = F16(H_128(suh * x)) */
            exl3_spv_had128_f16_args h0 = {
                .x_addr = ctx->input_bda[0],
                .suh_addr = ctx->input_bda[2],
                .out_f16_addr = xh_bda,
                .rows = rows,
                .in_dim = p.in_dim,
                .x_stride = x_stride,
                .pad = 0U,
            };
            out_stages[0].shader_index = EXL3_LIN_SH_HAD128_F16;
            out_stages[0].gx = p.in_dim / 128U;
            out_stages[0].gy = rows;
            out_stages[0].gz = 1U;
            out_stages[0].push_const_size = sizeof(h0);
            memcpy(out_stages[0].push_const, &h0, sizeof(h0));

            /* Stage 1: Fused on-the-fly dequant + CoopMat F16 GEMM + svh * H_128(y) + bias */
            exl3_spv_gemm_coopmat_args ga = {
                .xh_f16_addr = xh_bda,
                .trellis_addr = ctx->input_bda[1],
                .svh_addr = ctx->input_bda[3],
                .bias_addr = bias_bda,
                .y_addr = ctx->output_bda[0],
                .rows = rows,
                .in_dim = p.in_dim,
                .out_dim = p.out_dim,
                .y_stride = y_stride,
                .k2 = p.k2,
                .cb = p.cb,
                .flags = has_bias ? EXL3_FLAG_HAS_BIAS : 0U,
            };
            out_stages[1].shader_index = EXL3_LIN_SH_GEMM_COOPMAT;
            out_stages[1].gx = p.out_dim / 128U;
            out_stages[1].gy = (rows + 63U) / 64U;
            out_stages[1].gz = 1U;
            out_stages[1].push_const_size = sizeof(ga);
            memcpy(out_stages[1].push_const, &ga, sizeof(ga));

            *out_num_stages = 2U;
            *out_scratch_used = xh_b;
            return VELRI_OK;
        }
    }

    /* Path B: Fast `mul1` inline-H_128 INT8 residual `dotPacked4x8EXT` GEMV (GDDR7 STREAM). */
    if (p.cb == EXL3_CB_MUL1 && (ctx->caps.caps_mask & VELRI_EXT_SPIRV_CAP_INT_DOT) != 0U) {
        uint32_t sh_idx = EXL3_LIN_SH_GEMV_MUL1;
        if (p.k2 == 8U) {
            sh_idx = EXL3_LIN_SH_GEMV_MUL1_K4W;
        } else if (p.k2 == 7U) {
            sh_idx = EXL3_LIN_SH_GEMV_MUL1_K35W;
        } else if (p.k2 == 6U) {
            sh_idx = EXL3_LIN_SH_GEMV_MUL1_K3W;
        }
        const uint32_t cols_wg = 128U;
        const uint32_t sk =
            ctx->allow_scratch
                ? exl3_choose_split_k(rows, p.in_dim, p.out_dim, cols_wg, ctx->scratch_bytes)
                : 1U;
        const size_t part_b =
            (sk > 1U) ? exl3_align256((size_t)sk * (size_t)rows * (size_t)p.out_dim * sizeof(float))
                      : 0U;
        const size_t ctr_need = (size_t)rows * (size_t)(p.out_dim / 128U) * sizeof(uint32_t);
        const bool use_atomic_sk =
            (sk > 1U) && (ctx->atomic_counters_bda != 0ULL) &&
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
            .flags = EXL3_FLAG_RESIDUAL_I8 | (has_bias ? EXL3_FLAG_HAS_BIAS : 0U),
        };
        out_stages[0].shader_index = sh_idx;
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
                .flags = has_bias ? EXL3_FLAG_HAS_BIAS : 0U,
                .pad = 0U,
            };
            out_stages[1].shader_index = EXL3_LIN_SH_SPLITK_RED;
            out_stages[1].gx = p.out_dim / 128U;
            out_stages[1].gy = rows;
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
    const uint32_t sk = ctx->allow_scratch
                            ? exl3_choose_split_k(rows, p.in_dim, p.out_dim, 128U, ctx->scratch_bytes)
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
        .flags = has_bias ? EXL3_FLAG_HAS_BIAS : 0U,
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
            .flags = has_bias ? EXL3_FLAG_HAS_BIAS : 0U,
            .pad = 0U,
        };
        out_stages[1].shader_index = EXL3_LIN_SH_SPLITK_RED;
        out_stages[1].gx = p.out_dim / 128U;
        out_stages[1].gy = rows;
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
    EXL3_MOE_SH_MUL1 = 0,
    EXL3_MOE_SH_FP = 1,
    EXL3_MOE_SH_REDUCE = 2,
    EXL3_MOE_SH_PREFILL_GROUP = 3,
    EXL3_MOE_SH_PREFILL_CM = 4,
    EXL3_MOE_SH_COUNT = 5
};

static const velri_ext_spirv_shader k_exl3_moe_shaders[EXL3_MOE_SH_COUNT] = {
    [EXL3_MOE_SH_MUL1] =
        {
            .entry_name = "main",
            .spirv_words = spv_exl3_moe_mul1_i8,
            .spirv_bytes = sizeof(spv_exl3_moe_mul1_i8),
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
    [EXL3_MOE_SH_PREFILL_CM] =
        {
            .entry_name = "main",
            .spirv_words = spv_exl3_moe_prefill_coopmat_f16,
            .spirv_bytes = sizeof(spv_exl3_moe_prefill_coopmat_f16),
            .req_caps = VELRI_EXT_SPIRV_CAP_SUBGROUP_32 | VELRI_EXT_SPIRV_CAP_COOPMAT_F16 |
                        VELRI_EXT_SPIRV_CAP_FP16_INT8 | VELRI_EXT_SPIRV_CAP_INT_DOT,
        },
};

static uint32_t exl3_choose_moe_split_k(uint32_t active_t, uint32_t r_count, uint32_t in_dim,
                                        uint32_t out_dim, size_t max_scratch_bytes) {
    if (active_t > 4U) {
        return 1U;
    }
    const uint32_t k_blocks = in_dim / 128U;
    if (k_blocks < 2U) {
        return 1U;
    }
    const uint32_t base_wgs = (out_dim / 128U) * active_t * r_count;
    uint32_t sk = 1U;
    if (base_wgs < 512U) {
        uint32_t want = (512U + base_wgs - 1U) / base_wgs;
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
    size_t need = 0U;
    if ((p.flags & EXL3_FLAG_REDUCE_SUM) != 0U) {
        need = exl3_align256(max_t * r_dim * (size_t)p.out_dim * sizeof(float));
        if (need > caps->max_scratch_bytes) {
            return VELRI_ERR_UNSUPPORTED;
        }
    }
    const uint32_t max_dec_t = (max_t < 7U) ? (uint32_t)max_t : 7U;
    for (uint32_t t = 1U; t <= max_dec_t; ++t) {
        uint32_t sk = exl3_choose_moe_split_k(t, (uint32_t)r_dim, p.in_dim, p.out_dim,
                                              caps->max_scratch_bytes);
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
        size_t off_b = exl3_align256(((size_t)p.num_experts + 1U) * sizeof(uint32_t));
        size_t sp_b = exl3_align256(max_t * r_dim * sizeof(uint32_t));
        size_t part_b = ((p.flags & EXL3_FLAG_REDUCE_SUM) != 0U)
                            ? exl3_align256(max_t * r_dim * (size_t)p.out_dim * sizeof(float))
                            : 0U;
        size_t pf_b = off_b + sp_b + part_b;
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
    const uint32_t flags = p.flags | (has_w ? EXL3_FLAG_HAS_WEIGHTS : 0U);
    const uint32_t n_blocks = p.out_dim / 128U;
    const uint64_t svh_bda =
        ctx->input_bda[4] + (uint64_t)p.num_experts * (uint64_t)p.in_dim * sizeof(uint16_t);

    /* Fast Token-Grouped Batched Expert CoopMat F16 Prefill (`active_t >= 8`, `E <= 512`). */
    const uint32_t cm_req = VELRI_EXT_SPIRV_CAP_COOPMAT_F16 | VELRI_EXT_SPIRV_CAP_FP16_INT8 |
                            VELRI_EXT_SPIRV_CAP_INT_DOT;
    if (active_t >= 8U && p.num_experts <= 512U && ctx->allow_scratch &&
        (ctx->caps.caps_mask & cm_req) == cm_req) {
        const size_t off_b = exl3_align256(((size_t)p.num_experts + 1U) * sizeof(uint32_t));
        const size_t sp_b = exl3_align256((size_t)active_t * (size_t)r_count * sizeof(uint32_t));
        const size_t part_b = reduce_sum ? exl3_align256((size_t)active_t * (size_t)r_count *
                                                         (size_t)p.out_dim * sizeof(float))
                                         : 0U;
        if (off_b + sp_b + part_b <= ctx->scratch_bytes) {
            const uint64_t off_bda = ctx->scratch_bda;
            const uint64_t sp_bda = off_bda + (uint64_t)off_b;
            const uint64_t y_or_part_bda =
                reduce_sum ? (sp_bda + (uint64_t)sp_b) : ctx->output_bda[0];

            exl3_spv_moe_group_args ga = {
                .topk_ids_addr = ctx->input_bda[1],
                .offsets_addr = off_bda,
                .sorted_pairs_addr = sp_bda,
                .y_or_part_addr = y_or_part_bda,
                .active_t = active_t,
                .r_count = r_count,
                .num_experts = p.num_experts,
                .out_dim = p.out_dim,
                .idx_stride = (uint32_t)op->inputs[1].strides[0],
                .y_t_stride = (uint32_t)op->outputs[0].strides[0],
                .y_r_stride = reduce_sum ? 0U : (uint32_t)op->outputs[0].strides[1],
                .flags = flags,
            };
            out_stages[0].shader_index = EXL3_MOE_SH_PREFILL_GROUP;
            out_stages[0].gx = 1U;
            out_stages[0].gy = 1U;
            out_stages[0].gz = 1U;
            out_stages[0].push_const_size = sizeof(ga);
            memcpy(out_stages[0].push_const, &ga, sizeof(ga));

            exl3_spv_moe_prefill_args pa = {
                .x_addr = ctx->input_bda[0],
                .topk_w_addr = has_w ? ctx->input_bda[2] : 0ULL,
                .trellis_stack_addr = ctx->input_bda[3],
                .suh_stack_addr = ctx->input_bda[4],
                .meta_addr = ctx->input_bda[5],
                .offsets_addr = off_bda,
                .sorted_pairs_addr = sp_bda,
                .y_or_part_addr = y_or_part_bda,
                .active_t = active_t,
                .r_count = r_count,
                .num_experts = p.num_experts,
                .in_dim = p.in_dim,
                .out_dim = p.out_dim,
                .x_t_stride = (uint32_t)op->inputs[0].strides[0],
                .x_r_stride = x_is_3d ? (uint32_t)op->inputs[0].strides[1] : 0U,
                .wt_stride = has_w ? (uint32_t)op->inputs[2].strides[0] : 0U,
                .y_t_stride = (uint32_t)op->outputs[0].strides[0],
                .y_r_stride = reduce_sum ? 0U : (uint32_t)op->outputs[0].strides[1],
                .flags = flags,
                .pad = 0U,
            };
            out_stages[1].shader_index = EXL3_MOE_SH_PREFILL_CM;
            out_stages[1].gx = n_blocks;
            out_stages[1].gy = p.num_experts;
            out_stages[1].gz = 1U;
            out_stages[1].push_const_size = sizeof(pa);
            memcpy(out_stages[1].push_const, &pa, sizeof(pa));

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
                    .flags = flags,
                };
                out_stages[2].shader_index = EXL3_MOE_SH_REDUCE;
                out_stages[2].gx = n_blocks;
                out_stages[2].gy = active_t;
                out_stages[2].gz = 1U;
                out_stages[2].push_const_size = sizeof(ra);
                memcpy(out_stages[2].push_const, &ra, sizeof(ra));
                *out_num_stages = 3U;
            } else {
                *out_num_stages = 2U;
            }
            *out_scratch_used = off_b + sp_b + part_b;
            return VELRI_OK;
        }
    }

    const uint32_t sh_idx =
        ((ctx->caps.caps_mask & VELRI_EXT_SPIRV_CAP_INT_DOT) != 0U) ? EXL3_MOE_SH_MUL1
                                                                    : EXL3_MOE_SH_FP;

    const uint32_t sk = ctx->allow_scratch
                            ? exl3_choose_moe_split_k(active_t, r_count, p.in_dim, p.out_dim,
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
    const size_t ctr_need =
        (size_t)active_t * (size_t)(reduce_sum ? 1U : r_count) * (size_t)n_blocks * sizeof(uint32_t);
    const bool use_atomic_red =
        need_reduce && (sh_idx == EXL3_MOE_SH_MUL1) && (ctx->atomic_counters_bda != 0ULL) &&
        (ctr_need <= ctx->atomic_counters_bytes);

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
        out_stages[1].gy = active_t;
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

#endif /* VELRI_EXL3_HAS_SPIRV_EXT */

/* ---- Custom Op Registration & Dry-Run Device Probing ---- */

static velri_status exl3_register_ext_ops(velri_context *vl_ctx, velri_ext_op_id *out_linear_id,
                                          velri_ext_op_id *out_moe_id) {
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

#if VELRI_EXL3_HAS_HOST_EXT
    static const velri_ext_host_provider_v1 k_host_lin = {
        .query = exl3_host_query,
        .exec = exl3_host_linear_exec,
    };
    static const velri_ext_host_provider_v1 k_host_moe = {
        .query = exl3_host_query,
        .exec = exl3_host_moe_exec,
    };
    st = velri_context_register_ext_op_provider(vl_ctx, lin_id, VELRI_EXT_ABI_HOST_V1, &k_host_lin,
                                                sizeof(k_host_lin));
    if (st != VELRI_OK) return st;
    st = velri_context_register_ext_op_provider(vl_ctx, moe_id, VELRI_EXT_ABI_HOST_V1, &k_host_moe,
                                                sizeof(k_host_moe));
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
    st = velri_context_register_ext_op_provider(vl_ctx, lin_id, VELRI_EXT_ABI_SPIRV_BDA_V1,
                                                &k_spv_lin, sizeof(k_spv_lin));
    if (st != VELRI_OK) return st;
    st = velri_context_register_ext_op_provider(vl_ctx, moe_id, VELRI_EXT_ABI_SPIRV_BDA_V1,
                                                &k_spv_moe, sizeof(k_spv_moe));
    if (st != VELRI_OK) return st;
#endif

    *out_linear_id = lin_id;
    *out_moe_id = moe_id;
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

/* ---- Model Builder Hooks ---- */

typedef struct {
    const velri_format_reader *reader;
    velri_ext_op_id linear_op_id;
    velri_ext_op_id moe_op_id;
    uint64_t linear_provider_mask;
    uint64_t moe_provider_mask;
    velri_format_query_consumers_fn query_consumers;
    void *query_consumers_user;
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

static bool emit_single_moe_group(velri_model_builder *mb, const exl3_builder_attach_state *st,
                                  const exl3_moe_group *g, velri_tensor x_f32,
                                  velri_tensor topk_ids, velri_tensor topk_weights_or_none,
                                  bool reduce_sum, velri_tensor out_or_none,
                                  velri_tensor *out_result) {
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

    if (!use_native) {
        const size_t w_dims[3] = {g->num_experts, g->out_dim, g->in_dim};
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
    velri_tensor out = out_or_none;
    if (!out.valid) {
        if (reduce_sum) {
            const size_t y_dims[2] = {t_dim, g->out_dim};
            out = velri_b_scratch(velri_mb_compute(mb), VELRI_DTYPE_F32, 2U, y_dims);
        } else {
            const size_t y_dims[3] = {t_dim, r_dim, g->out_dim};
            out = velri_b_scratch(velri_mb_compute(mb), VELRI_DTYPE_F32, 3U, y_dims);
        }
        if (!out.valid) {
            return true;
        }
    }

    const bool dyn = x_f32.is_seq_dynamic || topk_ids.is_seq_dynamic ||
                     (topk_weights_or_none.valid && topk_weights_or_none.is_seq_dynamic);
    uint32_t flags = 0U;
    if (reduce_sum) flags |= EXL3_FLAG_REDUCE_SUM;
    if (x_f32.rank == 3U) flags |= EXL3_FLAG_X_IS_3D;
    if (topk_weights_or_none.valid) flags |= EXL3_FLAG_HAS_WEIGHTS;

    velri_tensor inputs[6] = {x_f32, topk_ids, topk_weights_or_none, tr_t, scales_t, meta_t};
    exl3_moe_op_params params = {
        .num_experts = g->num_experts,
        .in_dim = g->in_dim,
        .out_dim = g->out_dim,
        .flags = flags,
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
                                     reduce_sum, VELRI_TENSOR_NONE, out_result);
    }

    /* Synthesize fused `gate_up_proj` from separate `gate_proj` + `up_proj` EXL3 experts
     * (standard upstream ExLlamaV3 MoE checkpoint layout). */
    if (!reduce_sum && strcmp(proj_name, "gate_up_proj") == 0 && (out_dim & 1U) == 0U) {
        const size_t half_dim = out_dim / 2U;
        const exl3_moe_group *gg =
            exl3_find_moe_group(st.reader, expert_prefix, "gate_proj", num_experts);
        const exl3_moe_group *ug =
            exl3_find_moe_group(st.reader, expert_prefix, "up_proj", num_experts);
        if (gg && ug && gg->out_dim == half_dim && ug->out_dim == half_dim) {
            velri_format_weight_consumers cons;
            memset(&cons, 0, sizeof(cons));
            velri_status qst = st.query_consumers(mb, false, false, st.query_consumers_user, &cons);
            if (qst != VELRI_OK) {
                velri_mb_set_error(mb, qst);
                return true;
            }
            const bool use_native =
                !cons.force_fallback &&
                ((cons.linear_consumers & st.moe_provider_mask) == cons.linear_consumers);
            if (!use_native) {
                char gu_fb[VELRI_MANIFEST_NAME_MAX];
                if (snprintf(gu_fb, sizeof(gu_fb), "%s.gate_up_proj.exl3_f32", expert_prefix) >=
                    (int)sizeof(gu_fb)) {
                    velri_mb_set_error(mb, VELRI_ERR_OVERFLOW);
                    return true;
                }
                const size_t w_dims[3] = {num_experts, out_dim, gg->in_dim};
                velri_tensor w_f32 = velri_mb_weight(mb, gu_fb, VELRI_DTYPE_F32, 3U, w_dims);
                if (velri_mb_status(mb) != VELRI_OK) {
                    return true;
                }
                *out_result = velri_b_indexed_linear(velri_mb_compute(mb), x_f32, w_f32, topk_ids,
                                                     topk_weights_or_none, false);
                return true;
            }
            const size_t y_dims[3] = {topk_ids.dims[0], topk_ids.dims[1], out_dim};
            velri_tensor y_full = velri_b_scratch(velri_mb_compute(mb), VELRI_DTYPE_F32, 3U, y_dims);
            if (!y_full.valid) {
                return true;
            }
            velri_tensor y_gate = velri_b_subview_3d_cols(velri_mb_compute(mb), y_full, 0U, half_dim);
            velri_tensor y_up =
                velri_b_subview_3d_cols(velri_mb_compute(mb), y_full, half_dim, half_dim);
            velri_tensor r0 = VELRI_TENSOR_NONE;
            velri_tensor r1 = VELRI_TENSOR_NONE;
            emit_single_moe_group(mb, &st, gg, x_f32, topk_ids, topk_weights_or_none, false, y_gate,
                                  &r0);
            emit_single_moe_group(mb, &st, ug, x_f32, topk_ids, topk_weights_or_none, false, y_up,
                                  &r1);
            *out_result = y_full;
            return true;
        }
    }

    return false;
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
    velri_status st = exl3_register_ext_ops(vl_ctx, &linear_id, &moe_id);
    if (st != VELRI_OK) {
        return velri_format_rc_from_status(st);
    }

    const uint64_t disabled_mask = opts->disabled_provider_mask;
    uint64_t linear_mask = 0U;
    uint64_t moe_mask = 0U;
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
    }

    exl3_builder_attach_state state = {
        .reader = reader,
        .linear_op_id = linear_id,
        .moe_op_id = moe_id,
        .linear_provider_mask = linear_mask,
        .moe_provider_mask = moe_mask,
        .query_consumers = opts->query_consumers,
        .query_consumers_user = opts->query_consumers_user,
    };
    memcpy(bctx->storage, &state, sizeof(state));
    velri_mb_set_custom_linear(mb, exl3_custom_linear_cb, bctx->storage);
    velri_mb_set_custom_moe_linear(mb, exl3_custom_moe_linear_cb, bctx->storage);
    velri_mb_set_weight_is_dense(mb, exl3_weight_is_dense_cb, bctx->storage);
    return VELRI_RC_OK;
}
