#include "blocks/internal.h"

#include <stdlib.h>

/* ---- Scope Path Formatting & Placement Resolution ---- */

static size_t current_scope_path_len(const velri_model_builder *mb) {
    size_t len = 0U;
    for (uint32_t i = 0U; i < mb->scope_depth; ++i) {
        if (i > 0U) {
            len += 1U;
        }
        len += strlen(mb->scopes[i]);
    }
    return len;
}

static void format_scope_path(const velri_model_builder *mb,
                              char out_path[VELRI_BUILDER_MAX_SCOPE_PATH]) {
    size_t pos = 0U;
    out_path[0] = '\0';
    for (uint32_t i = 0U; i < mb->scope_depth; ++i) {
        if (i > 0U && pos + 1U < VELRI_BUILDER_MAX_SCOPE_PATH) {
            out_path[pos++] = '/';
        }
        const char *seg = mb->scopes[i];
        size_t slen = strlen(seg);
        size_t avail = (VELRI_BUILDER_MAX_SCOPE_PATH - 1U) - pos;
        if (slen > avail) {
            slen = avail;
        }
        if (slen > 0U) {
            memcpy(out_path + pos, seg, slen);
            pos += slen;
        }
    }
    out_path[pos] = '\0';
}

static velri_status current_devices(const velri_model_builder *mb, velri_device_id *out_store,
                                    velri_device_id *out_compute) {
    velri_device_id store = mb ? mb->default_store_dev : 0U;
    velri_device_id compute = mb ? mb->default_compute_dev : 0U;
    velri_status st = velri_mb_status(mb);

    if (st == VELRI_OK && mb->resolve_fn) {
        char path[VELRI_BUILDER_MAX_SCOPE_PATH];
        format_scope_path(mb, path);
        st = mb->resolve_fn(path, mb->current_layer, mb->resolve_user,
                            out_store ? &store : nullptr, out_compute ? &compute : nullptr);
        if (st != VELRI_OK) {
            store = mb->default_store_dev;
            compute = mb->default_compute_dev;
        }
    }
    if (out_store) {
        *out_store = store;
    }
    if (out_compute) {
        *out_compute = compute;
    }
    return st;
}

bool velri_mb_prepare_store_device(velri_model_builder *mb, velri_device_id *out_store) {
    if (!mb || velri_b_status(mb->gb) != VELRI_OK) {
        return false;
    }
    velri_device_id store_dev = mb->default_store_dev;
    if (velri_mb_resolve_devices(mb, &store_dev, nullptr) != VELRI_OK) {
        return false;
    }
    mb->cur_store_dev = store_dev;
    velri_b_set_devices(mb->gb, mb->cur_store_dev, mb->cur_compute_dev);
    if (out_store) {
        *out_store = store_dev;
    }
    return true;
}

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
    velri_status st = velri_b_create(graph, default_store_dev, default_compute_dev, &mb->gb);
    if (st != VELRI_OK) {
        free(mb);
        return st;
    }
    mb->manifest = manifest;
    mb->default_store_dev = default_store_dev;
    mb->default_compute_dev = default_compute_dev;
    mb->cur_store_dev = default_store_dev;
    mb->cur_compute_dev = default_compute_dev;
    mb->resolve_fn = resolve_fn;
    mb->resolve_user = resolve_user;
    mb->current_layer = -1;
    *out_mb = mb;
    return VELRI_OK;
}

void velri_blocks_defer_add(velri_model_builder *mb, velri_tensor res, velri_tensor delta,
                            velri_device_id dev) {
    if (!mb) {
        return;
    }
    velri_blocks_flush_pending_add(mb);
    mb->has_pending_add = true;
    mb->pending_res = res;
    mb->pending_delta = delta;
    mb->pending_dev = dev;
}

void velri_blocks_flush_pending_add_for(velri_model_builder *mb, velri_tensor *io_x) {
    if (!mb || !mb->has_pending_add) {
        return;
    }
    velri_tensor res = mb->pending_res;
    velri_tensor delta = mb->pending_delta;
    velri_device_id dev = mb->pending_dev;
    mb->has_pending_add = false;
    mb->pending_res = VELRI_TENSOR_NONE;
    mb->pending_delta = VELRI_TENSOR_NONE;
    mb->pending_dev = 0U;

    if (velri_b_status(mb->gb) != VELRI_OK) {
        return;
    }
    velri_device_id prev_store = mb->cur_store_dev;
    velri_device_id prev_compute = mb->cur_compute_dev;
    velri_b_set_devices(mb->gb, prev_store, dev);
    velri_tensor updated = velri_b_add_inplace(mb->gb, res, delta);
    velri_b_set_devices(mb->gb, prev_store, prev_compute);
    if (io_x && updated.valid && io_x->valid && io_x->storage_id == res.storage_id &&
        io_x->view_id == res.view_id) {
        *io_x = updated;
    }
}

void velri_blocks_flush_pending_add(velri_model_builder *mb) {
    velri_blocks_flush_pending_add_for(mb, nullptr);
}

void velri_mb_destroy(velri_model_builder *mb) {
    if (!mb) {
        return;
    }
    velri_blocks_flush_pending_add(mb);
    velri_b_destroy(mb->gb);
    free(mb);
}

velri_builder *velri_mb_graph(velri_model_builder *mb) {
    if (!mb) {
        return nullptr;
    }
    velri_blocks_flush_pending_add(mb);
    return mb->gb;
}

velri_builder *velri_mb_compute_raw(velri_model_builder *mb) {
    if (!mb) {
        return nullptr;
    }
    if (velri_b_status(mb->gb) != VELRI_OK) {
        return mb->gb;
    }
    velri_device_id compute_dev = mb->default_compute_dev;
    if (velri_mb_resolve_devices(mb, nullptr, &compute_dev) == VELRI_OK) {
        mb->cur_compute_dev = compute_dev;
        velri_b_set_devices(mb->gb, mb->cur_store_dev, mb->cur_compute_dev);
    }
    return mb->gb;
}

velri_builder *velri_mb_compute(velri_model_builder *mb) {
    if (!mb) {
        return nullptr;
    }
    velri_blocks_flush_pending_add(mb);
    return velri_mb_compute_raw(mb);
}

bool velri_mb_has_manifest(const velri_model_builder *mb) {
    return mb && mb->manifest != nullptr;
}

void velri_mb_set_disk_resolver(velri_model_builder *mb, velri_placement_is_disk_fn fn, void *user) {
    if (!mb) {
        return;
    }
    mb->is_disk_fn = fn;
    mb->is_disk_user = user;
}

bool velri_mb_store_is_disk(const velri_model_builder *mb) {
    if (!mb || !mb->is_disk_fn || velri_mb_status(mb) != VELRI_OK) {
        return false;
    }
    char path[VELRI_BUILDER_MAX_SCOPE_PATH];
    format_scope_path(mb, path);
    return mb->is_disk_fn(path, mb->current_layer, mb->is_disk_user);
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

void velri_mb_set_custom_moe_linear(velri_model_builder *mb, velri_custom_moe_linear_fn fn,
                                    void *user) {
    if (!mb) {
        return;
    }
    mb->custom_moe_linear_fn = fn;
    mb->custom_moe_linear_user = user;
}

void velri_mb_set_custom_moe_gated_down(velri_model_builder *mb,
                                        velri_custom_moe_gated_down_fn fn, void *user) {
    if (!mb) {
        return;
    }
    mb->custom_moe_gated_down_fn = fn;
    mb->custom_moe_gated_down_user = user;
}

void velri_mb_set_custom_gated_mlp(velri_model_builder *mb, velri_custom_gated_mlp_fn fn,
                                   void *user) {
    if (!mb) {
        return;
    }
    mb->custom_gated_mlp_fn = fn;
    mb->custom_gated_mlp_user = user;
}

void velri_mb_set_weight_is_dense(velri_model_builder *mb, velri_weight_is_dense_fn fn, void *user) {
    if (!mb) {
        return;
    }
    mb->weight_is_dense_fn = fn;
    mb->weight_is_dense_user = user;
}

bool velri_mb_try_custom_moe_linear(velri_model_builder *mb, const char *expert_prefix,
                                    const char *proj_name, uint32_t num_experts, velri_tensor x_f32,
                                    velri_tensor topk_ids, velri_tensor topk_weights_or_none,
                                    size_t out_dim, bool reduce_sum, velri_tensor *out_result) {
    if (!mb || !mb->custom_moe_linear_fn || !out_result || velri_mb_status(mb) != VELRI_OK) {
        return false;
    }
    velri_blocks_flush_pending_add(mb);
    return mb->custom_moe_linear_fn(mb, expert_prefix, proj_name, num_experts, x_f32, topk_ids,
                                    topk_weights_or_none, out_dim, reduce_sum,
                                    mb->custom_moe_linear_user, out_result);
}

bool velri_mb_try_custom_moe_gated_down(velri_model_builder *mb, const char *expert_prefix,
                                        const char *proj_name, uint32_t num_experts,
                                        velri_tensor gate_up_f32, velri_tensor topk_ids,
                                        velri_tensor topk_weights_or_none, size_t out_dim,
                                        velri_act_kind act, float clamp_limit, bool reduce_sum,
                                        velri_tensor *out_result) {
    if (!mb || !mb->custom_moe_gated_down_fn || !out_result || velri_mb_status(mb) != VELRI_OK) {
        return false;
    }
    velri_blocks_flush_pending_add(mb);
    return mb->custom_moe_gated_down_fn(mb, expert_prefix, proj_name, num_experts, gate_up_f32,
                                        topk_ids, topk_weights_or_none, out_dim, act, clamp_limit,
                                        reduce_sum, mb->custom_moe_gated_down_user, out_result);
}

bool velri_mb_try_custom_gated_mlp(velri_model_builder *mb, const char *prefix,
                                   const char *gate_name, const char *up_name, bool has_bias,
                                   velri_tensor x_f32, size_t out_dim, velri_act_kind act,
                                   float clamp_limit, velri_tensor *out_result) {
    if (!mb || !mb->custom_gated_mlp_fn || !out_result || velri_mb_status(mb) != VELRI_OK) {
        return false;
    }
    velri_blocks_flush_pending_add(mb);
    char gate_w[VELRI_MANIFEST_NAME_MAX];
    char up_w[VELRI_MANIFEST_NAME_MAX];
    if (!velri_blocks_format_name(mb, gate_w, prefix, gate_name, ".weight") ||
        !velri_blocks_format_name(mb, up_w, prefix, up_name, ".weight")) {
        return false;
    }
    char gate_b[VELRI_MANIFEST_NAME_MAX];
    char up_b[VELRI_MANIFEST_NAME_MAX];
    const char *gb_arg = nullptr;
    const char *ub_arg = nullptr;
    if (has_bias) {
        if (!velri_blocks_format_name(mb, gate_b, prefix, gate_name, ".bias") ||
            !velri_blocks_format_name(mb, up_b, prefix, up_name, ".bias")) {
            return false;
        }
        gb_arg = gate_b;
        ub_arg = up_b;
    }
    return mb->custom_gated_mlp_fn(mb, gate_w, gb_arg, up_w, ub_arg, x_f32, out_dim, act,
                                   clamp_limit, mb->custom_gated_mlp_user, out_result);
}

velri_status velri_mb_status(const velri_model_builder *mb) {
    return mb ? velri_b_status(mb->gb) : VELRI_ERR_INVALID;
}

void velri_mb_set_error(velri_model_builder *mb, velri_status err) {
    if (mb) {
        velri_b_set_error(mb->gb, err);
    }
}

/* ---- Scope & Layer Stack ---- */

void velri_mb_push_scope(velri_model_builder *mb, const char *name) {
    if (!mb) {
        return;
    }
    if (velri_mb_status(mb) != VELRI_OK) {
        mb->skipped_scope_pushes++;
        return;
    }
    if (!name || name[0] == '\0') {
        velri_mb_set_error(mb, VELRI_ERR_INVALID);
        mb->skipped_scope_pushes++;
        return;
    }
    if (mb->scope_depth >= VELRI_BUILDER_MAX_SCOPE_DEPTH) {
        velri_mb_set_error(mb, VELRI_ERR_OVERFLOW);
        mb->skipped_scope_pushes++;
        return;
    }
    size_t cur_len = current_scope_path_len(mb);
    size_t add_len = strlen(name) + (mb->scope_depth > 0U ? 1U : 0U);
    if (add_len >= VELRI_BUILDER_MAX_SCOPE_PATH ||
        cur_len >= VELRI_BUILDER_MAX_SCOPE_PATH - add_len) {
        velri_mb_set_error(mb, VELRI_ERR_OVERFLOW);
        mb->skipped_scope_pushes++;
        return;
    }
    mb->scopes[mb->scope_depth++] = name;
}

void velri_mb_pop_scope(velri_model_builder *mb) {
    if (!mb) {
        return;
    }
    if (mb->skipped_scope_pushes > 0U) {
        mb->skipped_scope_pushes--;
        return;
    }
    if (mb->scope_depth == 0U) {
        velri_mb_set_error(mb, VELRI_ERR_INVALID);
        return;
    }
    mb->scope_depth--;
    mb->scopes[mb->scope_depth] = nullptr;
}

void velri_mb_push_layer(velri_model_builder *mb, int32_t layer_idx) {
    if (!mb) {
        return;
    }
    if (velri_mb_status(mb) != VELRI_OK) {
        mb->skipped_layer_pushes++;
        return;
    }
    if (layer_idx < 0) {
        velri_mb_set_error(mb, VELRI_ERR_INVALID);
        mb->skipped_layer_pushes++;
        return;
    }
    if (mb->layer_depth >= VELRI_BUILDER_MAX_SCOPE_DEPTH) {
        velri_mb_set_error(mb, VELRI_ERR_OVERFLOW);
        mb->skipped_layer_pushes++;
        return;
    }
    mb->layer_stack[mb->layer_depth++] = mb->current_layer;
    mb->current_layer = layer_idx;
}

void velri_mb_pop_layer(velri_model_builder *mb) {
    if (!mb) {
        return;
    }
    if (mb->skipped_layer_pushes > 0U) {
        mb->skipped_layer_pushes--;
        return;
    }
    if (mb->layer_depth == 0U) {
        velri_mb_set_error(mb, VELRI_ERR_INVALID);
        return;
    }
    mb->layer_depth--;
    mb->current_layer = mb->layer_stack[mb->layer_depth];
    mb->layer_stack[mb->layer_depth] = 0;
}

void velri_mb_devices(const velri_model_builder *mb, velri_device_id *out_store,
                      velri_device_id *out_compute) {
    (void)current_devices(mb, out_store, out_compute);
}

velri_status velri_mb_resolve_devices(velri_model_builder *mb, velri_device_id *out_store,
                                      velri_device_id *out_compute) {
    velri_status st = current_devices(mb, out_store, out_compute);
    velri_mb_set_error(mb, st);
    return st;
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

velri_tensor velri_blocks_project_or_residual(velri_model_builder *mb,
                                              velri_projection_input *input, const char *prefix,
                                              const char *proj_name, velri_dtype w_dtype,
                                              size_t out_dim, bool has_bias,
                                              velri_tensor residual_or_none,
                                              bool *out_fused_residual) {
    if (out_fused_residual) {
        *out_fused_residual = false;
    }
    if (velri_mb_status(mb) != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!residual_or_none.valid || mb->custom_linear_fn ||
        residual_or_none.dtype != VELRI_DTYPE_F32 || residual_or_none.rank != 2U) {
        return velri_blocks_project(mb, input, prefix, proj_name, w_dtype, out_dim, has_bias);
    }
    velri_builder *gb = velri_mb_compute(mb);
    if (velri_mb_status(mb) != VELRI_OK || residual_or_none.device_id != mb->cur_compute_dev) {
        return velri_blocks_project(mb, input, prefix, proj_name, w_dtype, out_dim, has_bias);
    }
    if (!velri_blocks_materialize_projection_input(mb, input)) {
        return VELRI_TENSOR_NONE;
    }
    velri_tensor x = input->values;
    velri_dtype act_dtype = velri_blocks_linear_out_dtype(x.dtype, w_dtype);
    if (act_dtype != VELRI_DTYPE_F32 || residual_or_none.dims[0] != x.dims[0] ||
        residual_or_none.dims[1] != out_dim) {
        return velri_blocks_project(mb, input, prefix, proj_name, w_dtype, out_dim, has_bias);
    }
    velri_linear_proj_arg arg;
    if (!velri_blocks_make_proj_arg(mb, prefix, proj_name, w_dtype, act_dtype, out_dim, x.dims[1],
                                    has_bias, &arg)) {
        return VELRI_TENSOR_NONE;
    }
    velri_tensor res = velri_region_linear_residual(gb, x, input->scale, &arg, residual_or_none);
    if (velri_mb_status(mb) == VELRI_OK && out_fused_residual) {
        *out_fused_residual = true;
    }
    return res;
}

velri_tensor velri_block_linear(velri_model_builder *mb, velri_tensor x, const char *prefix,
                                const char *proj_name, velri_dtype w_dtype, size_t out_dim,
                                bool has_bias) {
    velri_blocks_flush_pending_add(mb);
    velri_projection_input input = velri_blocks_projection_input(mb, x, w_dtype);
    return velri_blocks_project(mb, &input, prefix, proj_name, w_dtype, out_dim, has_bias);
}
