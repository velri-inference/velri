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
    velri_tensor h = velri_block_norm(mb, x, layer_pfx, spec->norm1_name, &spec->norm);
    h = velri_block_attention(mb, h, layer_pfx, &spec->attn);
    if (velri_mb_status(mb) == VELRI_OK && spec->post_attn_norm_name &&
        spec->post_attn_norm_name[0] != '\0') {
        h = velri_block_norm(mb, h, layer_pfx, spec->post_attn_norm_name, &spec->norm);
    }
    x = velri_b_add_inplace(velri_mb_compute(mb), x, h);
    if (velri_mb_status(mb) != VELRI_OK) {
        goto cleanup;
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
    h = velri_block_norm(mb, x, layer_pfx, spec->norm2_name, &spec->norm);
    h = velri_block_mlp(mb, h, layer_pfx, &spec->mlp);
    if (velri_mb_status(mb) == VELRI_OK && spec->post_mlp_norm_name &&
        spec->post_mlp_norm_name[0] != '\0') {
        h = velri_block_norm(mb, h, layer_pfx, spec->post_mlp_norm_name, &spec->norm);
    }
    x = velri_b_add_inplace(velri_mb_compute(mb), x, h);
    if (velri_mb_status(mb) != VELRI_OK) {
        goto cleanup;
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
