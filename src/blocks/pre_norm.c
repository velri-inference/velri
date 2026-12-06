#include "blocks/internal.h"

#include <limits.h>

velri_tensor velri_layer_pre_norm(velri_model_builder *mb, velri_tensor x,
                                  const char *layer_prefix, uint32_t layer_idx,
                                  const velri_layer_spec *spec) {
    if (velri_mb_status(mb) != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!x.valid || x.rank != 2U || !spec || !spec->norm1_name || spec->norm1_name[0] == '\0' ||
        !spec->norm2_name || spec->norm2_name[0] == '\0') {
        velri_mb_set_error(mb, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    if (!velri_blocks_validate_norm_spec(mb, &spec->norm)) {
        return VELRI_TENSOR_NONE;
    }
    if (layer_idx > (uint32_t)INT32_MAX) {
        velri_mb_set_error(mb, VELRI_ERR_OVERFLOW);
        return VELRI_TENSOR_NONE;
    }

    char layer_pfx[VELRI_MANIFEST_NAME_MAX];
    if (!velri_blocks_format_layer_prefix(mb, layer_pfx, layer_prefix, layer_idx)) {
        return VELRI_TENSOR_NONE;
    }

    bool pushed_scope = false;
    bool pushed_layer = false;
    bool pushed_sub = false;

    if (spec->scope) {
        velri_mb_push_scope(mb, spec->scope);
        if (velri_mb_status(mb) != VELRI_OK) {
            goto cleanup;
        }
        pushed_scope = true;
    }
    velri_mb_push_layer(mb, (int32_t)layer_idx);
    if (velri_mb_status(mb) != VELRI_OK) {
        goto cleanup;
    }
    pushed_layer = true;

    /* Attention sub-block: optional attn_scope around norm1 + attention + residual add. */
    if (spec->attn_scope) {
        velri_mb_push_scope(mb, spec->attn_scope);
        if (velri_mb_status(mb) != VELRI_OK) {
            goto cleanup;
        }
        pushed_sub = true;
    }
    const bool attn_want_quant =
        !spec->attn.latent_kv && spec->attn.dtype == VELRI_DTYPE_I8 && !mb->custom_linear_fn &&
        x.dtype == VELRI_DTYPE_F32;
    velri_tensor q_h = VELRI_TENSOR_NONE;
    velri_tensor s_h = VELRI_TENSOR_NONE;
    velri_tensor h = velri_blocks_norm_or_add_norm_quant(mb, &x, layer_pfx, spec->norm1_name,
                                                         &spec->norm, attn_want_quant, &q_h, &s_h);
    if (velri_mb_status(mb) != VELRI_OK) {
        goto cleanup;
    }
    const bool has_post_attn_norm =
        (spec->post_attn_norm_name && spec->post_attn_norm_name[0] != '\0');
    const bool want_attn_res_region =
        !spec->attn.latent_kv && !mb->custom_linear_fn && !has_post_attn_norm &&
        (spec->last_row_only || spec->norm.kind != VELRI_NORM_RMS) && x.dtype == VELRI_DTYPE_F32;
    bool attn_fused_res = false;
    if (attn_want_quant) {
        velri_projection_input attn_in =
            velri_blocks_projection_input_prequant(h, q_h, s_h, spec->attn.dtype);
        h = velri_blocks_dense_attention_with_input(
            mb, attn_in, layer_pfx, &spec->attn, want_attn_res_region ? x : VELRI_TENSOR_NONE,
            &attn_fused_res);
    } else if (!spec->attn.latent_kv && want_attn_res_region) {
        velri_projection_input attn_in = velri_blocks_projection_input(mb, h, spec->attn.dtype);
        h = velri_blocks_dense_attention_with_input(mb, attn_in, layer_pfx, &spec->attn, x,
                                                    &attn_fused_res);
    } else {
        h = velri_block_attention(mb, h, layer_pfx, &spec->attn);
    }
    if (velri_mb_status(mb) == VELRI_OK && has_post_attn_norm) {
        h = velri_block_norm(mb, h, layer_pfx, spec->post_attn_norm_name, &spec->norm);
    }
    if (velri_mb_status(mb) != VELRI_OK) {
        goto cleanup;
    }
    velri_builder *add_gb = velri_mb_compute_raw(mb);
    if (velri_mb_status(mb) != VELRI_OK) {
        goto cleanup;
    }
    if (attn_fused_res) {
        x = h;
    } else {
        const bool can_defer_attn_add =
            !spec->last_row_only && spec->norm.kind == VELRI_NORM_RMS &&
            x.dtype == VELRI_DTYPE_F32 && h.dtype == VELRI_DTYPE_F32 &&
            x.device_id == mb->cur_compute_dev && x.storage_id != h.storage_id &&
            x.dims[0] == h.dims[0] && x.dims[1] == h.dims[1];
        if (can_defer_attn_add) {
            x.is_seq_dynamic = x.is_seq_dynamic || h.is_seq_dynamic;
            velri_blocks_defer_add(mb, x, h, mb->cur_compute_dev);
        } else {
            x = velri_b_add_inplace(add_gb, x, h);
            if (velri_mb_status(mb) != VELRI_OK) {
                goto cleanup;
            }
        }
    }
    if (pushed_sub) {
        velri_mb_pop_scope(mb);
        pushed_sub = false;
    }

    /* MLP sub-block: optional mlp_scope around norm2 + mlp + residual add. */
    if (spec->last_row_only) {
        x = velri_b_copy_last_row(velri_mb_graph(mb), x);
        if (!x.valid) {
            goto cleanup;
        }
    }
    if (spec->mlp_scope) {
        velri_mb_push_scope(mb, spec->mlp_scope);
        if (velri_mb_status(mb) != VELRI_OK) {
            goto cleanup;
        }
        pushed_sub = true;
    }
    const bool mlp_want_quant =
        spec->mlp.dtype == VELRI_DTYPE_I8 && !mb->custom_linear_fn && x.dtype == VELRI_DTYPE_F32;
    q_h = VELRI_TENSOR_NONE;
    s_h = VELRI_TENSOR_NONE;
    h = velri_blocks_norm_or_add_norm_quant(mb, &x, layer_pfx, spec->norm2_name, &spec->norm,
                                            mlp_want_quant, &q_h, &s_h);
    if (velri_mb_status(mb) != VELRI_OK) {
        goto cleanup;
    }
    const bool has_post_mlp_norm =
        (spec->post_mlp_norm_name && spec->post_mlp_norm_name[0] != '\0');
    const bool want_mlp_res_region =
        !mb->custom_linear_fn && !has_post_mlp_norm && spec->norm.kind != VELRI_NORM_RMS &&
        x.dtype == VELRI_DTYPE_F32;
    bool mlp_fused_res = false;
    if (mlp_want_quant) {
        velri_projection_input mlp_in =
            velri_blocks_projection_input_prequant(h, q_h, s_h, spec->mlp.dtype);
        h = velri_blocks_mlp_with_input(mb, mlp_in, layer_pfx, &spec->mlp,
                                        want_mlp_res_region ? x : VELRI_TENSOR_NONE,
                                        &mlp_fused_res);
    } else if (want_mlp_res_region) {
        velri_projection_input mlp_in = velri_blocks_projection_input(mb, h, spec->mlp.dtype);
        h = velri_blocks_mlp_with_input(mb, mlp_in, layer_pfx, &spec->mlp, x, &mlp_fused_res);
    } else {
        h = velri_block_mlp(mb, h, layer_pfx, &spec->mlp);
    }
    if (velri_mb_status(mb) == VELRI_OK && has_post_mlp_norm) {
        h = velri_block_norm(mb, h, layer_pfx, spec->post_mlp_norm_name, &spec->norm);
    }
    if (velri_mb_status(mb) != VELRI_OK) {
        goto cleanup;
    }
    add_gb = velri_mb_compute_raw(mb);
    if (velri_mb_status(mb) != VELRI_OK) {
        goto cleanup;
    }
    if (mlp_fused_res) {
        x = h;
    } else {
        const bool can_defer_mlp_add =
            spec->norm.kind == VELRI_NORM_RMS && x.dtype == VELRI_DTYPE_F32 &&
            h.dtype == VELRI_DTYPE_F32 && x.device_id == mb->cur_compute_dev &&
            x.storage_id != h.storage_id && x.dims[0] == h.dims[0] && x.dims[1] == h.dims[1];
        if (can_defer_mlp_add) {
            x.is_seq_dynamic = x.is_seq_dynamic || h.is_seq_dynamic;
            velri_blocks_defer_add(mb, x, h, mb->cur_compute_dev);
        } else {
            x = velri_b_add_inplace(add_gb, x, h);
            if (velri_mb_status(mb) != VELRI_OK) {
                goto cleanup;
            }
        }
    }
    if (pushed_sub) {
        velri_mb_pop_scope(mb);
        pushed_sub = false;
    }

cleanup:
    if (pushed_sub) {
        velri_mb_pop_scope(mb);
    }
    if (pushed_layer) {
        velri_mb_pop_layer(mb);
    }
    if (pushed_scope) {
        velri_mb_pop_scope(mb);
    }
    return (velri_mb_status(mb) == VELRI_OK) ? x : VELRI_TENSOR_NONE;
}
