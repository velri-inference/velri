#ifndef VELRI_ENGINE_BLOCKS_INTERNAL_H
#define VELRI_ENGINE_BLOCKS_INTERNAL_H

#include "blocks/blocks.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Private helpers shared across `src/blocks/`.
 * Strictly uses public `velri-lib` headers only (zero private velri-lib headers).
 */

struct velri_model_builder {
    velri_builder *gb;
    velri_manifest *manifest; /* Optional; when non-null, IO & named entries are recorded */

    velri_device_id default_store_dev;
    velri_device_id default_compute_dev;
    velri_device_id cur_store_dev;
    velri_device_id cur_compute_dev;
    velri_placement_resolve_fn resolve_fn;
    void *resolve_user;
    velri_placement_is_disk_fn is_disk_fn;
    void *is_disk_user;

    const char *scopes[VELRI_BUILDER_MAX_SCOPE_DEPTH];
    uint32_t scope_depth;
    uint32_t skipped_scope_pushes;
    int32_t current_layer;
    int32_t layer_stack[VELRI_BUILDER_MAX_SCOPE_DEPTH];
    uint32_t layer_depth;
    uint32_t skipped_layer_pushes;

    velri_custom_linear_fn custom_linear_fn;
    void *custom_linear_user;
    velri_custom_gather_fn custom_gather_fn;
    void *custom_gather_user;
    velri_custom_moe_linear_fn custom_moe_linear_fn;
    void *custom_moe_linear_user;
    velri_custom_moe_gated_down_fn custom_moe_gated_down_fn;
    void *custom_moe_gated_down_user;
    velri_custom_gated_mlp_fn custom_gated_mlp_fn;
    void *custom_gated_mlp_user;
    velri_weight_is_dense_fn weight_is_dense_fn;
    void *weight_is_dense_user;

    /* Deferred in-place residual add (`pending_res += pending_delta` on `pending_dev`),
     * consumed by the immediately following RMSNorm into `VELRI_REGION_ADD_RMSNORM` or
     * automatically flushed before any other operation/graph access/teardown. */
    bool has_pending_add;
    velri_tensor pending_res;
    velri_tensor pending_delta;
    velri_device_id pending_dev;
};

/* A format hook can register multiple slabs for one logical projection. Annotate only
 * new bindings, never unrelated weights or previously registered shared tensors. */
static inline uint32_t velri_blocks_weight_count(const velri_model_builder *mb) {
    return mb->manifest ? mb->manifest->num_weights : 0U;
}

static inline void velri_blocks_sparse_weights(velri_model_builder *mb, uint32_t first,
                                                size_t active, size_t total) {
    for (uint32_t i = first; i < velri_blocks_weight_count(mb); ++i) {
        velri_manifest_entry *e = &mb->manifest->weights[i];
        e->active_parts = active;
        e->total_parts = total;
    }
}

static inline bool velri_blocks_mul_overflow_size(size_t a, size_t b, size_t *out) {
    if (a != 0U && b > SIZE_MAX / a) {
        return true;
    }
    *out = a * b;
    return false;
}

static inline bool velri_blocks_add_overflow_size(size_t a, size_t b, size_t *out) {
    if (b > SIZE_MAX - a) {
        return true;
    }
    *out = a + b;
    return false;
}

static inline bool velri_blocks_vec_ensure(void *old_ptr, void **out_new_ptr, uint32_t *cap,
                                           uint32_t count, uint32_t add, size_t elem_size) {
    if (count > UINT32_MAX - add) {
        return false;
    }
    uint32_t need = count + add;
    if (need <= *cap) {
        *out_new_ptr = old_ptr;
        return true;
    }
    uint32_t next = (*cap == 0U) ? 16U : *cap;
    while (next < need) {
        if (next > UINT32_MAX / 2U) {
            next = need;
            break;
        }
        next *= 2U;
    }
    size_t bytes = 0U;
    if (velri_blocks_mul_overflow_size((size_t)next, elem_size, &bytes)) {
        return false;
    }
    void *p = realloc(old_ptr, bytes);
    if (!p) {
        return false;
    }
    *cap = next;
    *out_new_ptr = p;
    return true;
}

/* Resolve current scope's store device, sync it onto `mb->gb`, and return it in `*out_store`. */
bool velri_mb_prepare_store_device(velri_model_builder *mb, velri_device_id *out_store);

/* Internal compute-device resolver that does NOT flush `pending_add`. */
velri_builder *velri_mb_compute_raw(velri_model_builder *mb);
/* Record a deferred in-place F32 residual add on `dev` (`res.device_id == dev`). */
void velri_blocks_defer_add(velri_model_builder *mb, velri_tensor res, velri_tensor delta,
                            velri_device_id dev);
/* Materialize any deferred residual add as `VELRI_OP_VEC_AXPBY` on `pending_dev`, updating
 * optional `*io_x` when it references the deferred residual tensor. */
void velri_blocks_flush_pending_add_for(velri_model_builder *mb, velri_tensor *io_x);
void velri_blocks_flush_pending_add(velri_model_builder *mb);

static inline bool velri_blocks_format_name(velri_model_builder *mb,
                                            char out[VELRI_MANIFEST_NAME_MAX], const char *prefix,
                                            const char *sub, const char *suffix) {
    if (!sub || sub[0] == '\0') {
        velri_mb_set_error(mb, VELRI_ERR_INVALID);
        return false;
    }
    const char *suf = suffix ? suffix : "";
    int n = 0;
    if (prefix && prefix[0] != '\0') {
        n = snprintf(out, VELRI_MANIFEST_NAME_MAX, "%s.%s%s", prefix, sub, suf);
    } else {
        n = snprintf(out, VELRI_MANIFEST_NAME_MAX, "%s%s", sub, suf);
    }
    if (n < 0 || (size_t)n >= VELRI_MANIFEST_NAME_MAX) {
        velri_mb_set_error(mb, VELRI_ERR_OVERFLOW);
        return false;
    }
    return true;
}

static inline bool velri_blocks_format_layer_prefix(velri_model_builder *mb,
                                                    char out[VELRI_MANIFEST_NAME_MAX],
                                                    const char *prefix, uint32_t layer_idx) {
    int n = 0;
    if (prefix && prefix[0] != '\0') {
        n = snprintf(out, VELRI_MANIFEST_NAME_MAX, "%s.%u", prefix, layer_idx);
    } else {
        n = snprintf(out, VELRI_MANIFEST_NAME_MAX, "%u", layer_idx);
    }
    if (n < 0 || (size_t)n >= VELRI_MANIFEST_NAME_MAX) {
        velri_mb_set_error(mb, VELRI_ERR_OVERFLOW);
        return false;
    }
    return true;
}

/* Prepared lazily for projections that share the same unmodified activation.
 * For W8A8 weights, QUANTIZE_ROW is deferred until the first non-custom linear
 * consumes the input so `custom_linear_fn` never leaves a dead quantization op. */
typedef struct {
    velri_tensor values;
    velri_tensor scale;
    velri_tensor f32_values;
    velri_dtype target_w_dtype;
    bool quantized;
} velri_projection_input;

velri_projection_input velri_blocks_projection_input(velri_model_builder *mb, velri_tensor x,
                                                     velri_dtype w_dtype);
static inline velri_projection_input velri_blocks_projection_input_prequant(
    velri_tensor f32_values, velri_tensor q_values, velri_tensor scale, velri_dtype w_dtype) {
    return (velri_projection_input){
        .values = q_values,
        .scale = scale,
        .f32_values = f32_values,
        .target_w_dtype = w_dtype,
        .quantized = true,
    };
}
bool velri_blocks_materialize_projection_input(velri_model_builder *mb,
                                               velri_projection_input *input);
velri_tensor velri_blocks_project(velri_model_builder *mb, velri_projection_input *input,
                                  const char *prefix, const char *name, velri_dtype w_dtype,
                                  size_t out_dim, bool bias);
velri_tensor velri_blocks_project_or_residual(velri_model_builder *mb,
                                              velri_projection_input *input, const char *prefix,
                                              const char *name, velri_dtype w_dtype, size_t out_dim,
                                              bool bias, velri_tensor residual_or_none,
                                              bool *out_fused_residual);
velri_tensor velri_blocks_linear_into(velri_model_builder *mb, velri_projection_input input,
                                      velri_tensor w, velri_tensor bias, velri_tensor weight_scale,
                                      velri_tensor out);

/* Internal region-aware block helpers shared across `src/blocks/`. */
velri_tensor velri_blocks_norm_or_add_norm_quant(velri_model_builder *mb, velri_tensor *io_x,
                                                 const char *prefix, const char *norm_name,
                                                 const velri_norm_spec *spec, bool want_quant,
                                                 velri_tensor *out_q, velri_tensor *out_scale);
velri_tensor velri_blocks_dense_attention_with_input(velri_model_builder *mb,
                                                     velri_projection_input input,
                                                     const char *prefix,
                                                     const velri_attention_spec *spec,
                                                     velri_tensor residual_or_none,
                                                     bool *out_fused_residual);
velri_tensor velri_blocks_mlp_with_input(velri_model_builder *mb, velri_projection_input input,
                                         const char *prefix, const velri_mlp_spec *spec,
                                         velri_tensor residual_or_none,
                                         bool *out_fused_residual);

static inline velri_tensor velri_blocks_weight_scale(velri_model_builder *mb, const char *prefix,
                                                     const char *name, const char *suffix,
                                                     velri_tensor weight) {
    if (weight.dtype != VELRI_DTYPE_I8) {
        return VELRI_TENSOR_NONE;
    }
    char scale_name[VELRI_MANIFEST_NAME_MAX];
    if (!velri_blocks_format_name(mb, scale_name, prefix, name, suffix)) {
        return VELRI_TENSOR_NONE;
    }
    return velri_mb_weight(mb, scale_name, VELRI_DTYPE_F32, 1U, weight.dims);
}

static inline bool velri_blocks_weight_is_dense(const velri_model_builder *mb,
                                                const char *logical_weight_name) {
    if (!mb || !logical_weight_name) {
        return false;
    }
    if (!mb->custom_linear_fn) {
        return true;
    }
    if (!mb->weight_is_dense_fn) {
        return false;
    }
    return mb->weight_is_dense_fn(logical_weight_name, mb->weight_is_dense_user);
}

/* Central activation/output dtype promotion contract for Linear projections. */
static inline velri_dtype velri_blocks_linear_out_dtype(velri_dtype x_dtype, velri_dtype w_dtype) {
    return (x_dtype == VELRI_DTYPE_F64 && w_dtype == VELRI_DTYPE_F64) ? VELRI_DTYPE_F64
                                                                      : VELRI_DTYPE_F32;
}

static inline bool velri_blocks_validate_norm_spec(velri_model_builder *mb,
                                                   const velri_norm_spec *norm) {
    if (!norm || !(norm->eps > 0.0f) || !isfinite(norm->eps)) {
        velri_mb_set_error(mb, VELRI_ERR_INVALID);
        return false;
    }
    if (norm->kind != VELRI_NORM_LAYER && norm->kind != VELRI_NORM_RMS) {
        velri_mb_set_error(mb, VELRI_ERR_UNSUPPORTED);
        return false;
    }
    if (norm->kind == VELRI_NORM_RMS && norm->has_bias) {
        velri_mb_set_error(mb, VELRI_ERR_INVALID);
        return false;
    }
    return true;
}

/* Null-safe weight + optional bias registration for linear projections (`<prefix>.<proj>.weight/bias`). */
static inline bool velri_blocks_make_proj_weights(velri_model_builder *mb, const char *prefix,
                                                  const char *proj_name, velri_dtype w_dtype,
                                                  velri_dtype b_dtype, size_t out_dim,
                                                  size_t in_dim, bool has_bias,
                                                  velri_tensor *out_w, velri_tensor *out_b) {
    *out_w = VELRI_TENSOR_NONE;
    if (out_b) {
        *out_b = VELRI_TENSOR_NONE;
    }

    char w_name[VELRI_MANIFEST_NAME_MAX];
    if (!velri_blocks_format_name(mb, w_name, prefix, proj_name, ".weight")) {
        return false;
    }
    const size_t dim_w[2] = {out_dim, in_dim};
    *out_w = velri_mb_weight(mb, w_name, w_dtype, 2U, dim_w);
    if (!out_w->valid) {
        return false;
    }

    if (has_bias) {
        if (!out_b) {
            velri_mb_set_error(mb, VELRI_ERR_INVALID);
            return false;
        }
        char b_name[VELRI_MANIFEST_NAME_MAX];
        if (!velri_blocks_format_name(mb, b_name, prefix, proj_name, ".bias")) {
            return false;
        }
        const size_t dim_b[1] = {out_dim};
        *out_b = velri_mb_weight(mb, b_name, b_dtype, 1U, dim_b);
        if (!out_b->valid) {
            return false;
        }
    }
    return true;
}

static inline bool velri_blocks_make_proj_arg(velri_model_builder *mb, const char *prefix,
                                              const char *proj_name, velri_dtype w_dtype,
                                              velri_dtype act_dtype, size_t out_dim, size_t in_dim,
                                              bool has_bias, velri_linear_proj_arg *out_arg) {
    *out_arg = (velri_linear_proj_arg){
        .w = VELRI_TENSOR_NONE,
        .bias_or_none = VELRI_TENSOR_NONE,
        .w_scale_or_none = VELRI_TENSOR_NONE,
    };
    if (!velri_blocks_make_proj_weights(mb, prefix, proj_name, w_dtype, act_dtype, out_dim, in_dim,
                                        has_bias, &out_arg->w, &out_arg->bias_or_none)) {
        return false;
    }
    out_arg->w_scale_or_none =
        velri_blocks_weight_scale(mb, prefix, proj_name, ".weight_scale", out_arg->w);
    return velri_mb_status(mb) == VELRI_OK;
}

#endif /* VELRI_ENGINE_BLOCKS_INTERNAL_H */
