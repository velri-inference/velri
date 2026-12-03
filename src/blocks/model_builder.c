#include "blocks/internal.h"

#include <stdlib.h>

/* ---- Model Builder Lifecycle & Accessors ---- */

velri_status velri_mb_create(velri_graph *graph, velri_manifest *manifest,
                             velri_device_id default_store_dev, velri_device_id default_compute_dev,
                             velri_placement_resolve_fn resolve_fn, void *resolve_user,
                             velri_model_builder **out_mb) {
    if (!out_mb) {
        return VELRI_ERR_INVALID;
    }
    *out_mb = nullptr;
    if (!graph) {
        return VELRI_ERR_INVALID;
    }
    velri_model_builder *mb = (velri_model_builder *)calloc(1U, sizeof(*mb));
    if (!mb) {
        return VELRI_ERR_NOMEM;
    }
    velri_status st = velri_b_create(graph, manifest, default_store_dev, default_compute_dev,
                                     resolve_fn, resolve_user, &mb->gb);
    if (st != VELRI_OK) {
        free(mb);
        return st;
    }
    mb->manifest = manifest;
    *out_mb = mb;
    return VELRI_OK;
}

void velri_mb_destroy(velri_model_builder *mb) {
    if (!mb) {
        return;
    }
    velri_b_destroy(mb->gb);
    free(mb);
}

velri_builder *velri_mb_graph(velri_model_builder *mb) {
    return mb ? mb->gb : nullptr;
}

velri_builder *velri_mb_compute(velri_model_builder *mb) {
    return mb ? mb->gb : nullptr;
}

bool velri_mb_has_manifest(const velri_model_builder *mb) {
    return mb && mb->manifest != nullptr;
}

void velri_mb_set_custom_linear(velri_model_builder *mb, velri_custom_linear_fn fn, void *user) {
    if (!mb) {
        return;
    }
    mb->custom_linear_fn = fn;
    mb->custom_linear_user = user;
}

void velri_mb_set_custom_gather(velri_model_builder *mb, velri_custom_gather_fn fn, void *user) {
    if (!mb) {
        return;
    }
    mb->custom_gather_fn = fn;
    mb->custom_gather_user = user;
}

velri_status velri_mb_status(const velri_model_builder *mb) {
    return mb ? velri_b_status(mb->gb) : VELRI_ERR_INVALID;
}

void velri_mb_set_error(velri_model_builder *mb, velri_status err) {
    if (mb) {
        velri_b_set_error(mb->gb, err);
    }
}

void velri_mb_push_scope(velri_model_builder *mb, const char *name) {
    if (mb) {
        velri_b_push_scope(mb->gb, name);
    }
}

void velri_mb_pop_scope(velri_model_builder *mb) {
    if (mb) {
        velri_b_pop_scope(mb->gb);
    }
}

void velri_mb_push_layer(velri_model_builder *mb, int32_t layer_idx) {
    if (mb) {
        velri_b_push_layer(mb->gb, layer_idx);
    }
}

void velri_mb_pop_layer(velri_model_builder *mb) {
    if (mb) {
        velri_b_pop_layer(mb->gb);
    }
}

void velri_mb_devices(const velri_model_builder *mb, velri_device_id *out_store,
                      velri_device_id *out_compute) {
    velri_b_devices(mb ? mb->gb : nullptr, out_store, out_compute);
}

velri_status velri_mb_resolve_devices(velri_model_builder *mb, velri_device_id *out_store,
                                      velri_device_id *out_compute) {
    return velri_b_resolve_devices(mb ? mb->gb : nullptr, out_store, out_compute);
}

velri_tensor velri_mb_weight(velri_model_builder *mb, const char *name, velri_dtype dtype,
                             uint32_t rank, const size_t *dims) {
    return mb ? velri_b_weight(mb->gb, name, dtype, rank, dims) : VELRI_TENSOR_NONE;
}

velri_tensor velri_mb_weight_shared(velri_model_builder *mb, const char *name, velri_dtype dtype,
                                    uint32_t rank, const size_t *dims) {
    return mb ? velri_b_weight_shared(mb->gb, name, dtype, rank, dims) : VELRI_TENSOR_NONE;
}

velri_tensor velri_mb_weight_tied(velri_model_builder *mb, const char *name, const char *tie_to,
                                  velri_dtype dtype, uint32_t rank, const size_t *dims) {
    return mb ? velri_b_weight_tied(mb->gb, name, tie_to, dtype, rank, dims) : VELRI_TENSOR_NONE;
}

velri_tensor velri_mb_state(velri_model_builder *mb, const char *name, velri_dtype dtype,
                            uint32_t rank, const size_t *dims) {
    return mb ? velri_b_state(mb->gb, name, dtype, rank, dims) : VELRI_TENSOR_NONE;
}

velri_tensor velri_mb_state_ex(velri_model_builder *mb, const char *name, velri_dtype dtype,
                               uint32_t rank, const size_t *dims, uint32_t storage_flags) {
    return mb ? velri_b_state_ex(mb->gb, name, dtype, rank, dims, storage_flags)
              : VELRI_TENSOR_NONE;
}

/* ---- Shared Projection Helpers & Format Hook Dispatch ---- */

velri_projection_input velri_blocks_projection_input(velri_model_builder *mb, velri_tensor x,
                                                     velri_dtype w_dtype) {
    if (velri_mb_status(mb) != VELRI_OK) {
        return (velri_projection_input){0};
    }
    if (w_dtype == VELRI_DTYPE_I8 && (!x.valid || x.rank != 2U || x.dtype != VELRI_DTYPE_F32)) {
        velri_mb_set_error(mb, VELRI_ERR_INVALID);
        return (velri_projection_input){0};
    }
    return (velri_projection_input){
        .values = x,
        .scale = VELRI_TENSOR_NONE,
        .f32_values = x,
        .target_w_dtype = w_dtype,
        .quantized = false,
    };
}

bool velri_blocks_materialize_projection_input(velri_model_builder *mb,
                                               velri_projection_input *input) {
    if (velri_mb_status(mb) != VELRI_OK || !input) {
        return false;
    }
    if (input->target_w_dtype != VELRI_DTYPE_I8 || input->quantized) {
        return input->values.valid;
    }
    velri_tensor q = VELRI_TENSOR_NONE;
    velri_tensor scale = VELRI_TENSOR_NONE;
    if (!velri_b_quantize_row(velri_mb_compute(mb), input->f32_values, &q, &scale)) {
        return false;
    }
    input->values = q;
    input->scale = scale;
    input->quantized = true;
    return true;
}

velri_tensor velri_blocks_linear_into(velri_model_builder *mb, velri_projection_input input,
                                      velri_tensor w, velri_tensor bias_or_none,
                                      velri_tensor weight_scale, velri_tensor out) {
    return velri_b_linear_scaled_into(velri_mb_compute(mb), input.values, input.scale, w,
                                      weight_scale, bias_or_none, out);
}

velri_tensor velri_blocks_project(velri_model_builder *mb, velri_projection_input *input,
                                  const char *prefix, const char *proj_name, velri_dtype w_dtype,
                                  size_t out_dim, bool has_bias) {
    if (velri_mb_status(mb) != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    velri_tensor x_in = input ? input->values : VELRI_TENSOR_NONE;
    if (!input || !x_in.valid || x_in.rank != 2U || out_dim == 0U ||
        velri_dtype_bytes(w_dtype) == 0U || !proj_name || proj_name[0] == '\0') {
        velri_mb_set_error(mb, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }

    if (mb->custom_linear_fn) {
        char w_name[VELRI_MANIFEST_NAME_MAX];
        if (!velri_blocks_format_name(mb, w_name, prefix, proj_name, ".weight")) {
            return VELRI_TENSOR_NONE;
        }
        char b_name[VELRI_MANIFEST_NAME_MAX];
        const char *bias_arg = nullptr;
        if (has_bias) {
            if (!velri_blocks_format_name(mb, b_name, prefix, proj_name, ".bias")) {
                return VELRI_TENSOR_NONE;
            }
            bias_arg = b_name;
        }
        velri_tensor qx = input->f32_values.valid ? input->f32_values : x_in;
        velri_tensor custom_out = VELRI_TENSOR_NONE;
        if (mb->custom_linear_fn(mb, w_name, bias_arg, qx, VELRI_TENSOR_NONE, out_dim, false,
                                 mb->custom_linear_user, &custom_out)) {
            return (velri_mb_status(mb) == VELRI_OK) ? custom_out : VELRI_TENSOR_NONE;
        }
        if (velri_mb_status(mb) != VELRI_OK) {
            return VELRI_TENSOR_NONE;
        }
    }

    if (!velri_blocks_materialize_projection_input(mb, input)) {
        return VELRI_TENSOR_NONE;
    }
    velri_tensor x = input->values;
    velri_dtype act_dtype = velri_blocks_linear_out_dtype(x.dtype, w_dtype);
    velri_tensor w = VELRI_TENSOR_NONE;
    velri_tensor bias = VELRI_TENSOR_NONE;
    if (!velri_blocks_make_proj_weights(mb, prefix, proj_name, w_dtype, act_dtype, out_dim,
                                        x.dims[1], has_bias, &w, &bias)) {
        return VELRI_TENSOR_NONE;
    }
    velri_tensor scale = velri_blocks_weight_scale(mb, prefix, proj_name, ".weight_scale", w);
    const size_t dims[2] = {x.dims[0], out_dim};
    velri_tensor out = velri_b_scratch(velri_mb_compute(mb), act_dtype, 2U, dims);
    return velri_blocks_linear_into(mb, *input, w, bias, scale, out);
}

velri_tensor velri_block_linear(velri_model_builder *mb, velri_tensor x, const char *prefix,
                                const char *proj_name, velri_dtype w_dtype, size_t out_dim,
                                bool has_bias) {
    velri_projection_input input = velri_blocks_projection_input(mb, x, w_dtype);
    return velri_blocks_project(mb, &input, prefix, proj_name, w_dtype, out_dim, has_bias);
}
