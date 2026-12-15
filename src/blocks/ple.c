#include "blocks/internal.h"

/*
 * Composable N-gram Per-Layer Embedding (PLE) Injection Block.
 *
 * Supports both:
 *   - `store: "disk"` (zero-RAM random-access NVMe row streaming into a `[T, ple_embed_dim]` INPUT)
 *   - Resident RAM/VRAM tables (one `[T]` I32 INPUT per n-gram head gathered directly into
 *     strided column subviews of `[T, ple_embed_dim]`).
 *
 * Purely composed from `velri-lib` MatOps (`GATHER`, `LINEAR`, `RMSNORM`, `VEC_MUL`,
 * `AXIS_OP`, `ACTIVATION`, `CONV1D`, `VEC_AXPBY`).
 */

velri_tensor velri_block_ple(velri_model_builder *mb, velri_tensor hidden_hc, const char *prefix,
                             const velri_ple_spec *spec) {
    velri_blocks_flush_pending_add(mb);
    if (velri_mb_status(mb) != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!hidden_hc.valid || hidden_hc.rank != 2U || hidden_hc.dtype != VELRI_DTYPE_F32 || !spec ||
        !spec->module_name || spec->module_name[0] == '\0' || spec->hc_count == 0U ||
        spec->hidden_size == 0U || spec->ple_embed_dim == 0U || spec->n_heads == 0U ||
        spec->n_heads > VELRI_MAX_PLE_HEADS || (spec->ple_embed_dim % spec->n_heads) != 0U ||
        spec->table_vocab_size == 0U || spec->conv_kernel_size == 0U ||
        spec->conv_kernel_size > 16U || spec->conv_dilation == 0U || spec->max_seq_len == 0U ||
        !(spec->norm_eps > 0.0f) || !isfinite(spec->norm_eps) ||
        velri_dtype_bytes(spec->dtype) == 0U ||
        hidden_hc.dims[1] != (size_t)spec->hc_count * (size_t)spec->hidden_size) {
        velri_mb_set_error(mb, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }

    bool pushed_scope = false;
    bool pushed_table = false;
    velri_tensor out = VELRI_TENSOR_NONE;

    if (spec->scope) {
        velri_mb_push_scope(mb, spec->scope);
        if (velri_mb_status(mb) != VELRI_OK) {
            goto cleanup;
        }
        pushed_scope = true;
    }

    char mod_prefix[VELRI_MANIFEST_NAME_MAX];
    char table_name[VELRI_MANIFEST_NAME_MAX];
    if (!velri_blocks_format_name(mb, mod_prefix, prefix, spec->module_name, nullptr) ||
        !velri_blocks_format_name(mb, table_name, mod_prefix, "ple_embedding.ngram_embedding",
                                  ".weight")) {
        goto cleanup;
    }

    const uint32_t row_dim = spec->ple_embed_dim / spec->n_heads;
    velri_tensor emb = VELRI_TENSOR_NONE;

    /* 1. N-gram embedding lookup under optional table sub-scope (e.g. `ple/table`). */
    if (spec->table_scope) {
        velri_mb_push_scope(mb, spec->table_scope);
        if (velri_mb_status(mb) != VELRI_OK) {
            goto cleanup;
        }
        pushed_table = true;
    }

    if (velri_mb_store_is_disk(mb)) {
        const size_t dim_emb[2] = {spec->max_seq_len, spec->ple_embed_dim};
        velri_tensor disk_in = velri_b_input(velri_mb_compute(mb), VELRI_DTYPE_F32, 2U, dim_emb);
        if (!disk_in.valid) {
            goto cleanup;
        }
        disk_in.is_seq_dynamic = true;
        if (velri_mb_register_disk_input_ex(
                mb, table_name, VELRI_DISK_INPUT_ROW_IDS, disk_in, spec->table_vocab_size,
                spec->ple_embed_dim, spec->n_heads, row_dim, spec->max_seq_len,
                spec->ple_layer_index) != VELRI_OK) {
            goto cleanup;
        }
        emb = disk_in;
    } else {
        const size_t dim_tbl[2] = {spec->table_vocab_size, row_dim};
        const uint32_t first = velri_blocks_weight_count(mb);
        velri_tensor tbl_w = velri_mb_weight(mb, table_name, VELRI_DTYPE_F32, 2U, dim_tbl);
        velri_blocks_sparse_weights(mb, first, spec->n_heads, spec->table_vocab_size);
        const size_t dim_emb[2] = {spec->max_seq_len, spec->ple_embed_dim};
        emb = velri_b_scratch(velri_mb_compute(mb), VELRI_DTYPE_F32, 2U, dim_emb);
        if (!tbl_w.valid || !emb.valid) {
            goto cleanup;
        }
        emb.is_seq_dynamic = true;

        velri_storage_id row_ids_sids[VELRI_MAX_PLE_HEADS];
        const size_t dim_id[1] = {spec->max_seq_len};
        for (uint32_t h = 0U; h < spec->n_heads; ++h) {
            velri_tensor ids_h = velri_b_input(velri_mb_compute(mb), VELRI_DTYPE_I32, 1U, dim_id);
            if (!ids_h.valid) {
                goto cleanup;
            }
            ids_h.is_seq_dynamic = true;
            row_ids_sids[h] = ids_h.storage_id;
            velri_tensor emb_h =
                velri_b_subview_2d_cols(velri_mb_graph(mb), emb, (size_t)h * (size_t)row_dim,
                                        (size_t)row_dim);
            (void)velri_b_gather_into(velri_mb_compute(mb), tbl_w, ids_h, 0U, emb_h);
            if (velri_mb_status(mb) != VELRI_OK) {
                goto cleanup;
            }
        }
        if (velri_mb_register_ple_input(mb, spec->ple_layer_index, spec->n_heads,
                                        spec->max_seq_len, row_ids_sids) != VELRI_OK) {
            goto cleanup;
        }
    }

    if (pushed_table) {
        velri_mb_pop_scope(mb);
        pushed_table = false;
    }

    /* 2. Key / Query projections & grouped zero-centered RMSNorms. */
    const size_t hc_dim = (size_t)spec->hc_count * (size_t)spec->hidden_size;
    velri_tensor key =
        velri_block_linear(mb, emb, mod_prefix, "key_proj", spec->dtype, hc_dim, false);
    velri_tensor value =
        velri_block_linear(mb, emb, mod_prefix, "value_proj", spec->dtype, spec->hidden_size, false);

    char nk_name[VELRI_MANIFEST_NAME_MAX];
    char nq_name[VELRI_MANIFEST_NAME_MAX];
    char nc_name[VELRI_MANIFEST_NAME_MAX];
    if (!velri_blocks_format_name(mb, nk_name, mod_prefix, "norm_key", ".weight") ||
        !velri_blocks_format_name(mb, nq_name, mod_prefix, "norm_query", ".weight") ||
        !velri_blocks_format_name(mb, nc_name, mod_prefix, "norm_conv", ".weight")) {
        goto cleanup;
    }
    const size_t dim_hcn[1] = {hc_dim};
    velri_tensor w_nk = velri_mb_weight(mb, nk_name, VELRI_DTYPE_F32, 1U, dim_hcn);
    velri_tensor w_nq = velri_mb_weight(mb, nq_name, VELRI_DTYPE_F32, 1U, dim_hcn);
    velri_tensor w_nc = velri_mb_weight(mb, nc_name, VELRI_DTYPE_F32, 1U, dim_hcn);

    velri_tensor key_n = velri_b_rmsnorm_grouped_inplace(velri_mb_compute(mb), key, w_nk,
                                                         spec->hc_count, spec->norm_eps, true);
    velri_tensor qry_n = velri_b_rmsnorm_grouped(velri_mb_compute(mb), hidden_hc, w_nq,
                                                 spec->hc_count, spec->norm_eps, true);
    if (velri_mb_status(mb) != VELRI_OK) {
        goto cleanup;
    }

    /* 3. Per-stream gate: sigmoid(signed_sqrt(sum_d(key_n * qry_n) / sqrt(D))) -> `[T, hc, 1]`. */
    velri_tensor kq = velri_b_mul_inplace(velri_mb_compute(mb), key_n, qry_n);
    velri_tensor kq3 =
        velri_b_reshape_2d_to_3d(velri_mb_graph(mb), kq, spec->hc_count, spec->hidden_size);
    const float inv_sqrt_d = 1.0f / sqrtf((float)spec->hidden_size);
    velri_tensor s = velri_b_axis_op(velri_mb_compute(mb), kq3, VELRI_TENSOR_NONE,
                                     VELRI_AXIS_SUM_D, 0U, inv_sqrt_d);
    s = velri_b_activation_inplace(velri_mb_compute(mb), s, VELRI_ACT_SIGNED_SQRT);
    velri_tensor gate = velri_b_activation_inplace(velri_mb_compute(mb), s, VELRI_ACT_SIGMOID);

    /* 4. Broadcast-gated value across streams: `[T, hc, D]`. */
    velri_tensor val3 = velri_b_reshape_2d_to_3d(velri_mb_graph(mb), value, 1U, spec->hidden_size);
    velri_tensor gated3 =
        velri_b_axis_op(velri_mb_compute(mb), val3, gate, VELRI_AXIS_BCAST_MUL, 0U, 1.0f);
    velri_tensor gated2 = velri_b_reshape_3d_to_2d(velri_mb_graph(mb), gated3);

    /* 5. Grouped zero-centered norm_conv + dilated causal Conv1D + SiLU. */
    velri_tensor normed = velri_b_rmsnorm_grouped(velri_mb_compute(mb), gated2, w_nc,
                                                  spec->hc_count, spec->norm_eps, true);

    char conv_w_name[VELRI_MANIFEST_NAME_MAX];
    if (!velri_blocks_format_name(mb, conv_w_name, mod_prefix, "conv1d", ".weight")) {
        goto cleanup;
    }
    const size_t dim_cw[2] = {hc_dim, spec->conv_kernel_size};
    velri_tensor conv_w = velri_mb_weight(mb, conv_w_name, VELRI_DTYPE_F32, 2U, dim_cw);

    const char *spfx =
        (spec->state_prefix && spec->state_prefix[0] != '\0') ? spec->state_prefix : spec->module_name;
    velri_tensor conv_state = VELRI_TENSOR_NONE;
    if (spec->conv_kernel_size > 1U) {
        char cs_name[VELRI_MANIFEST_NAME_MAX];
        if (!velri_blocks_format_name(mb, cs_name, prefix, spfx, ".ple_conv_state")) {
            goto cleanup;
        }
        const size_t hist = (size_t)(spec->conv_kernel_size - 1U) * (size_t)spec->conv_dilation;
        const size_t dim_cs[2] = {hc_dim, hist};
        conv_state = velri_mb_state(mb, cs_name, VELRI_DTYPE_F32, 2U, dim_cs);
    }

    velri_tensor conv_out = velri_b_conv1d(velri_mb_compute(mb), normed, conv_w, conv_state,
                                           spec->conv_kernel_size, spec->conv_dilation);
    conv_out = velri_b_activation_inplace(velri_mb_compute(mb), conv_out, VELRI_ACT_SILU);

    /* 6. Residual injection: hidden_hc += gated + conv_out. */
    velri_tensor res = velri_b_add_inplace(velri_mb_compute(mb), hidden_hc, gated2);
    out = velri_b_add_inplace(velri_mb_compute(mb), res, conv_out);

cleanup:
    if (pushed_table) {
        velri_mb_pop_scope(mb);
    }
    if (pushed_scope) {
        velri_mb_pop_scope(mb);
    }
    return (velri_mb_status(mb) == VELRI_OK) ? out : VELRI_TENSOR_NONE;
}
