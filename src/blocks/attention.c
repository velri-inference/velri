#include "blocks/internal.h"

#include <limits.h>

/* ---- High-Level Attention Blocks ---- */

static bool validate_attention_dims_scale(velri_model_builder *mb, uint32_t n_heads,
                                          uint32_t n_kv_heads, uint32_t head_dim_k,
                                          uint32_t head_dim_v, float scale) {
    if (n_heads == 0U || n_kv_heads == 0U || head_dim_k == 0U ||
        head_dim_k > VELRI_ATTN_MAX_HEAD_DIM || head_dim_v > VELRI_ATTN_MAX_HEAD_DIM ||
        (n_heads % n_kv_heads) != 0U) {
        velri_mb_set_error(mb, VELRI_ERR_INVALID);
        return false;
    }
    if (scale != 0.0f && (!(scale > 0.0f) || !isfinite(scale))) {
        velri_mb_set_error(mb, VELRI_ERR_INVALID);
        return false;
    }
    return true;
}

static bool validate_attention_common(velri_model_builder *mb, velri_tensor x,
                                      const velri_attention_spec *spec, size_t *out_q_dim,
                                      size_t *out_kv_dim, size_t *out_qkv_dim) {
    size_t row_cap =
        (spec && spec->kv_cache_capacity > spec->max_ctx) ? (size_t)spec->kv_cache_capacity
                                                          : (spec ? (size_t)spec->max_ctx : 0U);
    if (!x.valid || x.rank != 2U || !spec || spec->max_ctx == 0U ||
        x.dims[0] > row_cap || velri_dtype_bytes(spec->dtype) == 0U ||
        !spec->o_name || spec->o_name[0] == '\0') {
        velri_mb_set_error(mb, VELRI_ERR_INVALID);
        return false;
    }
    if (!validate_attention_dims_scale(mb, spec->n_heads, spec->n_kv_heads, spec->head_dim,
                                       spec->head_dim, spec->scale)) {
        return false;
    }
    if (spec->fused_qkv) {
        if (!spec->qkv_name || spec->qkv_name[0] == '\0') {
            velri_mb_set_error(mb, VELRI_ERR_INVALID);
            return false;
        }
    } else {
        if (!spec->q_name || spec->q_name[0] == '\0' || !spec->k_name || spec->k_name[0] == '\0' ||
            !spec->v_name || spec->v_name[0] == '\0') {
            velri_mb_set_error(mb, VELRI_ERR_INVALID);
            return false;
        }
    }

    size_t q_dim = 0U;
    size_t kv_dim = 0U;
    if (velri_blocks_mul_overflow_size((size_t)spec->n_heads, (size_t)spec->head_dim, &q_dim) ||
        velri_blocks_mul_overflow_size((size_t)spec->n_kv_heads, (size_t)spec->head_dim, &kv_dim) ||
        q_dim > (size_t)UINT32_MAX || kv_dim > (size_t)UINT32_MAX) {
        velri_mb_set_error(mb, VELRI_ERR_OVERFLOW);
        return false;
    }
    size_t qkv_dim = 0U;
    if (spec->fused_qkv) {
        size_t two_kv = 0U;
        if (velri_blocks_mul_overflow_size(2U, kv_dim, &two_kv) ||
            velri_blocks_add_overflow_size(q_dim, two_kv, &qkv_dim) ||
            qkv_dim > (size_t)UINT32_MAX) {
            velri_mb_set_error(mb, VELRI_ERR_OVERFLOW);
            return false;
        }
    }

    *out_q_dim = q_dim;
    *out_kv_dim = kv_dim;
    *out_qkv_dim = qkv_dim;
    return true;
}

static size_t resolve_kv_slots(velri_manifest *manifest, const velri_attention_spec *spec,
                               size_t max_t, bool *out_ring_kv) {
    *out_ring_kv = false;
    if (spec->kv_cache_capacity > 0U) {
        return (size_t)spec->kv_cache_capacity;
    }
    if (spec->sliding_window == 0U || spec->sliding_window >= spec->max_ctx) {
        return (size_t)spec->max_ctx;
    }
    size_t step_tokens =
        (spec->kv_ring_step_tokens > 0U && (size_t)spec->kv_ring_step_tokens > max_t)
            ? (size_t)spec->kv_ring_step_tokens
            : max_t;
    size_t need = (size_t)spec->sliding_window + step_tokens - 1U;
    size_t aligned = (need <= SIZE_MAX - 15U) ? ((need + 15U) & ~(size_t)15U) : need;
    if (aligned >= (size_t)spec->max_ctx) {
        return (size_t)spec->max_ctx;
    }
    if (manifest && (!manifest->min_ring_slots || aligned < manifest->min_ring_slots)) {
        manifest->min_ring_slots = (uint32_t)aligned;
    }
    *out_ring_kv = true;
    return aligned;
}

static velri_tensor alloc_cache_state(velri_model_builder *mb, const char *prefix,
                                      const char *state_prefix, const char *suffix,
                                      const char *kv_cache_scope, velri_dtype dtype,
                                      const size_t dims[3]) {
    const char *spfx = (state_prefix && state_prefix[0] != '\0') ? state_prefix : "attn";
    char name[VELRI_MANIFEST_NAME_MAX];
    if (!velri_blocks_format_name(mb, name, prefix, spfx, suffix)) {
        return VELRI_TENSOR_NONE;
    }

    bool pushed_kv = false;
    velri_tensor state = VELRI_TENSOR_NONE;
    if (kv_cache_scope) {
        velri_mb_push_scope(mb, kv_cache_scope);
        if (velri_mb_status(mb) != VELRI_OK) {
            goto cleanup;
        }
        pushed_kv = true;
    }
    /* KV cache slots are always written by SLICE_WRITE before any active position reads them. */
    state = velri_mb_state_ex(mb, name, dtype, 3U, dims, VELRI_STORAGE_FLAG_NO_ZERO_INIT);

cleanup:
    if (pushed_kv) {
        velri_mb_pop_scope(mb);
    }
    return (velri_mb_status(mb) == VELRI_OK) ? state : VELRI_TENSOR_NONE;
}

velri_tensor velri_block_latent_attention(velri_model_builder *mb, velri_tensor x,
                                          velri_tensor h_lat, const char *prefix,
                                          const velri_attention_spec *spec) {
    velri_blocks_flush_pending_add(mb);
    if (velri_mb_status(mb) != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }

    size_t q_dim = 0U, kv_dim = 0U, qkv_dim = 0U;
    if (!validate_attention_common(mb, x, spec, &q_dim, &kv_dim, &qkv_dim)) {
        return VELRI_TENSOR_NONE;
    }
    if (spec->rope.enabled || spec->f16_kv || mb->custom_linear_fn != nullptr) {
        velri_mb_set_error(mb, VELRI_ERR_UNSUPPORTED);
        return VELRI_TENSOR_NONE;
    }
    if (!h_lat.valid || h_lat.rank != 2U || h_lat.dims[0] != x.dims[0] || h_lat.dims[1] == 0U) {
        velri_mb_set_error(mb, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    if (x.dtype != VELRI_DTYPE_F32 || h_lat.dtype != VELRI_DTYPE_F32 ||
        spec->dtype != VELRI_DTYPE_F32) {
        velri_mb_set_error(mb, VELRI_ERR_UNSUPPORTED);
        return VELRI_TENSOR_NONE;
    }
    if (h_lat.dims[1] > VELRI_ATTN_MAX_HEAD_DIM) {
        velri_mb_set_error(mb, VELRI_ERR_UNSUPPORTED);
        return VELRI_TENSOR_NONE;
    }
    /* Fused [Q|K|V] projection expects a single shared input tensor (`h_lat == x`). */
    if (spec->fused_qkv && (h_lat.storage_id != x.storage_id || h_lat.view_id != x.view_id)) {
        velri_mb_set_error(mb, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }

    bool pushed_scope = false;
    velri_tensor out = VELRI_TENSOR_NONE;

    if (spec->scope) {
        velri_mb_push_scope(mb, spec->scope);
        if (velri_mb_status(mb) != VELRI_OK) {
            goto cleanup;
        }
        pushed_scope = true;
    }

    size_t d_model = x.dims[1];
    uint32_t d_lat = (uint32_t)h_lat.dims[1];

    velri_tensor q = VELRI_TENSOR_NONE;
    velri_tensor w_k = VELRI_TENSOR_NONE;
    velri_tensor w_v = VELRI_TENSOR_NONE;
    velri_tensor b_v = VELRI_TENSOR_NONE;

    if (spec->fused_qkv) {
        velri_tensor qkv_w = VELRI_TENSOR_NONE;
        velri_tensor qkv_b = VELRI_TENSOR_NONE;
        if (!velri_blocks_make_proj_weights(mb, prefix, spec->qkv_name, VELRI_DTYPE_F32,
                                            VELRI_DTYPE_F32, qkv_dim, d_model, spec->qkv_bias,
                                            &qkv_w, &qkv_b)) {
            goto cleanup;
        }
        velri_builder *gb = velri_mb_graph(mb);
        velri_tensor w_q = velri_b_subview_2d_rows(gb, qkv_w, 0U, q_dim);
        w_k = velri_b_subview_2d_rows(gb, qkv_w, q_dim, kv_dim);
        w_v = velri_b_subview_2d_rows(gb, qkv_w, q_dim + kv_dim, kv_dim);
        velri_tensor b_q = VELRI_TENSOR_NONE;
        if (spec->qkv_bias) {
            b_q = velri_b_subview_1d(gb, qkv_b, 0U, q_dim);
            b_v = velri_b_subview_1d(gb, qkv_b, q_dim + kv_dim, kv_dim);
        }
        q = velri_b_linear(velri_mb_compute(mb), x, w_q, b_q);
    } else {
        q = velri_block_linear(mb, x, prefix, spec->q_name, VELRI_DTYPE_F32, q_dim, spec->qkv_bias);
        if (!q.valid ||
            !velri_blocks_make_proj_weights(mb, prefix, spec->k_name, VELRI_DTYPE_F32,
                                            VELRI_DTYPE_F32, kv_dim, d_lat, false, &w_k, nullptr) ||
            !velri_blocks_make_proj_weights(mb, prefix, spec->v_name, VELRI_DTYPE_F32,
                                            VELRI_DTYPE_F32, kv_dim, d_lat, spec->qkv_bias, &w_v,
                                            &b_v)) {
            goto cleanup;
        }
    }
    if (velri_mb_status(mb) != VELRI_OK) {
        goto cleanup;
    }

    velri_tensor q_abs =
        velri_b_batched_linear(velri_mb_compute(mb), q, w_k, VELRI_TENSOR_NONE, spec->n_heads,
                               spec->n_kv_heads, spec->head_dim, d_lat, true);

    bool ring_kv = false;
    const size_t kv_slots = resolve_kv_slots(mb->manifest, spec, x.dims[0], &ring_kv);
    const size_t dim_h[3] = {kv_slots, 1U, d_lat};
    velri_tensor h_cache = alloc_cache_state(mb, prefix, spec->state_prefix, ".h_cache",
                                             spec->kv_cache_scope, VELRI_DTYPE_F32, dim_h);
    if (!h_cache.valid) {
        goto cleanup;
    }

    const velri_sdpa_params sdpa = {
        .n_heads = spec->n_heads,
        .n_kv_heads = 1U,
        .head_dim_k = d_lat,
        .head_dim_v = d_lat,
        .sliding_window = spec->sliding_window,
        .max_ctx = ring_kv ? spec->max_ctx : 0U,
        .scale = (spec->scale > 0.0f) ? spec->scale : (1.0f / sqrtf((float)spec->head_dim)),
        .causal = spec->causal,
        .ring_kv = ring_kv,
        .inplace_q = true,
    };
    velri_tensor h_bar =
        velri_region_sdpa(velri_mb_compute(mb), q_abs, h_lat, h_lat, h_cache, h_cache, &sdpa);

    velri_tensor attn =
        velri_b_batched_linear(velri_mb_compute(mb), h_bar, w_v, b_v, spec->n_heads,
                               spec->n_kv_heads, d_lat, spec->head_dim, false);
    out = velri_block_linear(mb, attn, prefix, spec->o_name, VELRI_DTYPE_F32, d_model, spec->o_bias);

cleanup:
    if (pushed_scope) {
        velri_mb_pop_scope(mb);
    }
    return (velri_mb_status(mb) == VELRI_OK) ? out : VELRI_TENSOR_NONE;
}

static void emit_qsa_indexer_qk_prep(velri_model_builder *mb, const char *prefix,
                                     const char *idx_prefix, const velri_attention_spec *spec,
                                     uint32_t eff_rdim, velri_tensor qk_idx,
                                     velri_tensor *out_q_idx_rot, velri_tensor *out_idx_k_pool) {
    const uint32_t idx_nh = spec->indexer_n_heads;
    const uint32_t idx_d = spec->indexer_head_dim;
    const uint32_t comp = spec->indexer_compress_ratio;
    const size_t q_idx_dim = (size_t)idx_nh * (size_t)idx_d;
    const size_t k_idx_dim = (size_t)idx_d;
    const velri_norm_spec idx_norm = {
        .kind = VELRI_NORM_RMS,
        .eps = spec->qk_norm.eps > 0.0f ? spec->qk_norm.eps : 1e-6f,
        .has_bias = false,
        .rms_unit_offset = spec->qk_norm.rms_unit_offset,
    };

    velri_builder *gb = velri_mb_graph(mb);
    velri_tensor q_idx_2d = velri_b_subview_2d_cols(gb, qk_idx, 0U, q_idx_dim);
    velri_tensor k_raw = velri_b_subview_2d_cols(gb, qk_idx, q_idx_dim, k_idx_dim);

    const size_t half_rot = (size_t)(eff_rdim / 2U);
    const size_t cos_dims[2] = {spec->rope.freq_mode ? 2U : spec->max_ctx, half_rot};
    const size_t sin_dims[2] = {spec->rope.freq_mode ? 1U : spec->max_ctx,
                                spec->rope.freq_mode ? 2U : half_rot};
    velri_tensor idx_cos_tbl =
        velri_mb_weight_shared(mb, spec->rope.cos_name, VELRI_DTYPE_F32, 2U, cos_dims);
    velri_tensor idx_sin_tbl =
        velri_mb_weight_shared(mb, spec->rope.sin_name, VELRI_DTYPE_F32, 2U, sin_dims);

    velri_tensor q_idx_3d = velri_b_reshape_2d_to_3d(gb, q_idx_2d, idx_nh, idx_d);
    q_idx_3d = velri_block_norm(mb, q_idx_3d, idx_prefix, "q_layernorm", &idx_norm);
    q_idx_3d = spec->rope.freq_mode
                   ? velri_b_rope_freq_inplace(velri_mb_compute(mb), q_idx_3d, idx_cos_tbl,
                                               idx_sin_tbl, eff_rdim, 0U, spec->rope.mode)
                   : velri_b_rope_inplace(velri_mb_compute(mb), q_idx_3d, idx_cos_tbl, idx_sin_tbl,
                                          eff_rdim, 0U, spec->rope.mode);
    velri_tensor q_idx_rot = velri_b_reshape_3d_to_2d(gb, q_idx_3d);

    const size_t max_blocks = (spec->max_ctx >= comp) ? ((size_t)spec->max_ctx / (size_t)comp) : 1U;
    const char *spfx =
        (spec->state_prefix && spec->state_prefix[0] != '\0') ? spec->state_prefix : "attn";
    velri_tensor idx_conv_state = VELRI_TENSOR_NONE;
    velri_tensor idx_k_pool = VELRI_TENSOR_NONE;
    /* Keep tiny fixed conv1d state (`idx_d * (comp - 1)` = ~1.5 KiB) in indexer scope (VRAM),
     * while placing the sequence-length `O(max_ctx)` `idx_k_pool` under `indexer_keys_scope`. */
    if (velri_mb_status(mb) == VELRI_OK && comp > 1U) {
        char cs_name[VELRI_MANIFEST_NAME_MAX];
        if (velri_blocks_format_name(mb, cs_name, prefix, spfx, ".idx_conv_state")) {
            const size_t dim_cs[2] = {idx_d, (size_t)(comp - 1U)};
            idx_conv_state = velri_mb_state(mb, cs_name, VELRI_DTYPE_F32, 2U, dim_cs);
        }
    }
    {
        bool pushed_keys = false;
        if (spec->indexer_keys_scope) {
            velri_mb_push_scope(mb, spec->indexer_keys_scope);
            if (velri_mb_status(mb) == VELRI_OK) {
                pushed_keys = true;
            }
        }
        if (velri_mb_status(mb) == VELRI_OK) {
            char kp_name[VELRI_MANIFEST_NAME_MAX];
            if (velri_blocks_format_name(mb, kp_name, prefix, spfx, ".idx_k_pool")) {
                const size_t dim_kp[3] = {max_blocks, 1U, idx_d};
                const velri_dtype kp_dtype = spec->f16_kv ? VELRI_DTYPE_F16 : VELRI_DTYPE_F32;
                idx_k_pool = velri_mb_state_ex(mb, kp_name, kp_dtype, 3U, dim_kp,
                                               VELRI_STORAGE_FLAG_NO_ZERO_INIT);
            }
        }
        if (pushed_keys) {
            velri_mb_pop_scope(mb);
        }
    }
    if (velri_mb_status(mb) != VELRI_OK) {
        return;
    }

    const size_t dim_mw[2] = {idx_d, comp};
    velri_tensor mean_w =
        velri_mb_weight_shared(mb, spec->indexer_mean_w_name, VELRI_DTYPE_F32, 2U, dim_mw);
    velri_tensor k_mean =
        velri_b_conv1d(velri_mb_compute(mb), k_raw, mean_w, idx_conv_state, comp, 1U);
    velri_tensor k_norm =
        velri_block_norm_inplace(mb, k_mean, idx_prefix, "k_layernorm", &idx_norm);
    velri_tensor k_norm_3d = velri_b_reshape_2d_to_3d(gb, k_norm, 1U, idx_d);
    velri_tensor cos_sh =
        velri_mb_weight_shared(mb, spec->indexer_cos_name, VELRI_DTYPE_F32, 2U, cos_dims);
    velri_tensor sin_sh =
        velri_mb_weight_shared(mb, spec->indexer_sin_name, VELRI_DTYPE_F32, 2U, sin_dims);
    velri_tensor k_rot_3d =
        spec->rope.freq_mode
            ? velri_b_rope_freq_inplace(velri_mb_compute(mb), k_norm_3d, cos_sh, sin_sh, eff_rdim,
                                        0U, spec->rope.mode)
            : velri_b_rope_inplace(velri_mb_compute(mb), k_norm_3d, cos_sh, sin_sh, eff_rdim, 0U,
                                   spec->rope.mode);
    velri_tensor k_rot_2d = velri_b_reshape_3d_to_2d(gb, k_rot_3d);
    (void)velri_b_slice_write_strided(velri_mb_compute(mb), k_rot_2d, idx_k_pool, comp,
                                      spec->max_ctx);

    *out_q_idx_rot = q_idx_rot;
    *out_idx_k_pool = idx_k_pool;
}

velri_tensor velri_blocks_dense_attention_with_input(velri_model_builder *mb,
                                                     velri_projection_input input,
                                                     const char *prefix,
                                                     const velri_attention_spec *spec,
                                                     velri_tensor residual_or_none,
                                                     bool *out_fused_residual) {
    if (out_fused_residual) {
        *out_fused_residual = false;
    }
    velri_blocks_flush_pending_add(mb);
    if (velri_mb_status(mb) != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }

    velri_tensor x = input.f32_values.valid ? input.f32_values : input.values;
    size_t q_dim = 0U, kv_dim = 0U, qkv_dim = 0U;
    if (!validate_attention_common(mb, x, spec, &q_dim, &kv_dim, &qkv_dim)) {
        return VELRI_TENSOR_NONE;
    }

    bool pushed_scope = false;
    velri_tensor out = VELRI_TENSOR_NONE;

    if (spec->scope) {
        velri_mb_push_scope(mb, spec->scope);
        if (velri_mb_status(mb) != VELRI_OK) {
            goto cleanup;
        }
        pushed_scope = true;
    }

    size_t d_model = x.dims[1];
    velri_dtype act_dtype = velri_blocks_linear_out_dtype(x.dtype, spec->dtype);

    velri_tensor q = VELRI_TENSOR_NONE;
    velri_tensor k = VELRI_TENSOR_NONE;
    velri_tensor v = VELRI_TENSOR_NONE;
    velri_tensor q_full = VELRI_TENSOR_NONE;
    velri_tensor q3_s = VELRI_TENSOR_NONE;
    velri_tensor g3_s = VELRI_TENSOR_NONE;
    velri_tensor q_gate = VELRI_TENSOR_NONE;
    const bool has_q_norm = (spec->q_norm_name && spec->q_norm_name[0] != '\0');
    const bool has_k_norm = (spec->k_norm_name && spec->k_norm_name[0] != '\0');
    const bool has_indexer = (spec->indexer_budget > 0U);
    const uint32_t eff_rdim = spec->rope.rotary_dim ? spec->rope.rotary_dim : spec->head_dim;
    bool rope_emitted_in_qkv = false;

    if (spec->gated_q && spec->fused_qkv) {
        velri_mb_set_error(mb, VELRI_ERR_UNSUPPORTED);
        goto cleanup;
    }
    if (spec->rope.enabled) {
        if (eff_rdim == 0U || (eff_rdim & 1U) != 0U || eff_rdim > spec->head_dim ||
            !spec->rope.cos_name || spec->rope.cos_name[0] == '\0' || !spec->rope.sin_name ||
            spec->rope.sin_name[0] == '\0') {
            velri_mb_set_error(mb, VELRI_ERR_INVALID);
            goto cleanup;
        }
    }
    if (has_indexer) {
        if (!spec->rope.enabled || spec->indexer_n_heads == 0U ||
            spec->indexer_kv_heads != 1U || spec->indexer_head_dim == 0U ||
            spec->indexer_compress_ratio == 0U ||
            (spec->indexer_budget % spec->indexer_compress_ratio) != 0U ||
            eff_rdim > spec->indexer_head_dim || !spec->indexer_name ||
            spec->indexer_name[0] == '\0' || !spec->indexer_mean_w_name ||
            spec->indexer_mean_w_name[0] == '\0' || !spec->indexer_cos_name ||
            spec->indexer_cos_name[0] == '\0' || !spec->indexer_sin_name ||
            spec->indexer_sin_name[0] == '\0') {
            velri_mb_set_error(mb, VELRI_ERR_INVALID);
            goto cleanup;
        }
    }

    /* Check whether the sparse indexer resolves to the same compute device as attention; if so,
     * interleave index_qk_proj with Q/K/V (Wave 0) and indexer Q/K prep with QK-norm/RoPE (Wave 1)
     * so independent projections and prep ops overlap barrier-free. */
    bool interleave_indexer = false;
    char idx_prefix[VELRI_MANIFEST_NAME_MAX];
    idx_prefix[0] = '\0';
    if (has_indexer) {
        if (!velri_blocks_format_name(mb, idx_prefix, prefix, spec->indexer_name, nullptr)) {
            goto cleanup;
        }
        if (!spec->fused_qkv) {
            velri_device_id main_dev = mb->cur_compute_dev;
            velri_mb_devices(mb, nullptr, &main_dev);
            velri_device_id idx_dev = main_dev;
            if (spec->indexer_scope) {
                velri_mb_push_scope(mb, spec->indexer_scope);
                velri_mb_devices(mb, nullptr, &idx_dev);
                velri_mb_pop_scope(mb);
            }
            if (velri_mb_status(mb) != VELRI_OK) {
                goto cleanup;
            }
            interleave_indexer = (main_dev == idx_dev);
        }
    }

    velri_tensor qk_idx = VELRI_TENSOR_NONE;
    velri_tensor q_idx_rot = VELRI_TENSOR_NONE;
    velri_tensor idx_k_pool = VELRI_TENSOR_NONE;

    /* Wave 0: Q/K/V projections (plus index_qk_proj when interleaved on the same device). */
    if (spec->fused_qkv) {
        velri_tensor qkv = velri_blocks_project(mb, &input, prefix, spec->qkv_name, spec->dtype,
                                                qkv_dim, spec->qkv_bias);
        velri_builder *gb = velri_mb_graph(mb);
        q = velri_b_subview_2d_cols(gb, qkv, 0U, q_dim);
        k = velri_b_subview_2d_cols(gb, qkv, q_dim, kv_dim);
        v = velri_b_subview_2d_cols(gb, qkv, q_dim + kv_dim, kv_dim);
    } else if (spec->gated_q) {
        size_t two_q_dim = 0U;
        if (velri_blocks_mul_overflow_size(2U, q_dim, &two_q_dim) ||
            two_q_dim > (size_t)UINT32_MAX) {
            velri_mb_set_error(mb, VELRI_ERR_OVERFLOW);
            goto cleanup;
        }
        q_full = velri_blocks_project(mb, &input, prefix, spec->q_name, spec->dtype, two_q_dim,
                                      spec->qkv_bias);
        k = velri_blocks_project(mb, &input, prefix, spec->k_name, spec->dtype, kv_dim,
                                 spec->qkv_bias);
        v = velri_blocks_project(mb, &input, prefix, spec->v_name, spec->dtype, kv_dim,
                                 spec->qkv_bias);
        if (velri_mb_status(mb) != VELRI_OK) {
            goto cleanup;
        }
        velri_builder *gb = velri_mb_graph(mb);
        velri_tensor q_full3 =
            velri_b_reshape_2d_to_3d(gb, q_full, spec->n_heads, 2U * (size_t)spec->head_dim);
        q3_s = velri_b_subview_3d_cols(gb, q_full3, 0U, spec->head_dim);
        g3_s = velri_b_subview_3d_cols(gb, q_full3, spec->head_dim, spec->head_dim);
    } else if (!mb->custom_linear_fn && act_dtype == VELRI_DTYPE_F32) {
        if (!velri_blocks_materialize_projection_input(mb, &input)) {
            goto cleanup;
        }
        velri_linear_proj_arg projs[3];
        if (!velri_blocks_make_proj_arg(mb, prefix, spec->q_name, spec->dtype, act_dtype, q_dim,
                                        d_model, spec->qkv_bias, &projs[0]) ||
            !velri_blocks_make_proj_arg(mb, prefix, spec->k_name, spec->dtype, act_dtype, kv_dim,
                                        d_model, spec->qkv_bias, &projs[1]) ||
            !velri_blocks_make_proj_arg(mb, prefix, spec->v_name, spec->dtype, act_dtype, kv_dim,
                                        d_model, spec->qkv_bias, &projs[2])) {
            goto cleanup;
        }
        if (spec->rope.enabled && !has_q_norm && !has_k_norm) {
            const size_t half_rot = (size_t)(eff_rdim / 2U);
            const size_t cos_dims[2] = {spec->rope.freq_mode ? 2U : spec->max_ctx, half_rot};
            const size_t sin_dims[2] = {spec->rope.freq_mode ? 1U : spec->max_ctx,
                                        spec->rope.freq_mode ? 2U : half_rot};
            velri_tensor cos_tbl =
                velri_mb_weight_shared(mb, spec->rope.cos_name, VELRI_DTYPE_F32, 2U, cos_dims);
            velri_tensor sin_tbl =
                velri_mb_weight_shared(mb, spec->rope.sin_name, VELRI_DTYPE_F32, 2U, sin_dims);
            const velri_qkv_proj_params qp = {
                .n_heads = spec->n_heads,
                .n_kv_heads = spec->n_kv_heads,
                .head_dim = spec->head_dim,
                .has_rope = true,
                .rotary_dim = eff_rdim,
                .pos_offset = 0U,
                .rope_mode = spec->rope.mode,
                .freq_mode = spec->rope.freq_mode,
            };
            velri_region_qkv_proj(velri_mb_compute(mb), input.values, input.scale, projs, cos_tbl,
                                  sin_tbl, &qp, &q, &k, &v);
            rope_emitted_in_qkv = true;
        } else {
            velri_tensor ys[3];
            velri_region_multi_linear(velri_mb_compute(mb), input.values, input.scale, projs, 3U,
                                      ys);
            q = ys[0];
            k = ys[1];
            v = ys[2];
        }
    } else {
        q = velri_blocks_project(mb, &input, prefix, spec->q_name, spec->dtype, q_dim,
                                 spec->qkv_bias);
        k = velri_blocks_project(mb, &input, prefix, spec->k_name, spec->dtype, kv_dim,
                                 spec->qkv_bias);
        v = velri_blocks_project(mb, &input, prefix, spec->v_name, spec->dtype, kv_dim,
                                 spec->qkv_bias);
    }
    if (velri_mb_status(mb) != VELRI_OK) {
        goto cleanup;
    }

    /* Wave 0d + Wave 1a: Overlap index_qk_proj with Q/K/V and indexer Q/K prep with QK-norm/RoPE. */
    if (has_indexer && interleave_indexer) {
        bool pushed_idx = false;
        if (spec->indexer_scope) {
            velri_mb_push_scope(mb, spec->indexer_scope);
            if (velri_mb_status(mb) != VELRI_OK) {
                goto cleanup;
            }
            pushed_idx = true;
        }
        const size_t qk_idx_dim =
            ((size_t)spec->indexer_n_heads + 1U) * (size_t)spec->indexer_head_dim;
        qk_idx = velri_block_linear(mb, x, idx_prefix, "index_qk_proj", spec->dtype, qk_idx_dim,
                                    false);
        if (velri_mb_status(mb) == VELRI_OK) {
            emit_qsa_indexer_qk_prep(mb, prefix, idx_prefix, spec, eff_rdim, qk_idx, &q_idx_rot,
                                     &idx_k_pool);
        }
        if (pushed_idx) {
            velri_mb_pop_scope(mb);
        }
        if (velri_mb_status(mb) != VELRI_OK) {
            goto cleanup;
        }
    }

    /* Wave 1b: Main Q/K RMSNorm + RoPE (kept consecutive so backends fuse QK-norm+RoPE). */
    if (spec->gated_q) {
        velri_builder *gb = velri_mb_graph(mb);
        velri_tensor q3_c =
            has_q_norm
                ? velri_block_norm(mb, q3_s, prefix, spec->q_norm_name, &spec->qk_norm)
                : velri_b_axis_op(velri_mb_compute(mb), q3_s, VELRI_TENSOR_NONE,
                                  VELRI_AXIS_REPEAT_G, 0U, 1.0f);
        q = velri_b_reshape_3d_to_2d(gb, q3_c);
        if (velri_mb_status(mb) != VELRI_OK) {
            goto cleanup;
        }
    }

    velri_tensor cos_tbl_shared = VELRI_TENSOR_NONE;
    velri_tensor sin_tbl_shared = VELRI_TENSOR_NONE;

    if ((has_q_norm && !spec->gated_q) || has_k_norm ||
        (spec->rope.enabled && !rope_emitted_in_qkv)) {
        velri_builder *gb = velri_mb_graph(mb);
        velri_tensor q3 = velri_b_reshape_2d_to_3d(gb, q, spec->n_heads, spec->head_dim);
        velri_tensor k3 = velri_b_reshape_2d_to_3d(gb, k, spec->n_kv_heads, spec->head_dim);
        if (velri_mb_status(mb) != VELRI_OK) {
            goto cleanup;
        }
        velri_tensor q3_cur = q3;
        velri_tensor k3_cur = k3;
        if (has_q_norm && !spec->gated_q) {
            q3_cur = velri_block_norm_inplace(mb, q3_cur, prefix, spec->q_norm_name, &spec->qk_norm);
        }
        if (has_k_norm) {
            k3_cur = velri_block_norm_inplace(mb, k3_cur, prefix, spec->k_norm_name, &spec->qk_norm);
        }
        if (velri_mb_status(mb) != VELRI_OK) {
            goto cleanup;
        }
        if (spec->rope.enabled && !rope_emitted_in_qkv) {
            const size_t half_rot = (size_t)(eff_rdim / 2U);
            const size_t cos_dims[2] = {spec->rope.freq_mode ? 2U : spec->max_ctx, half_rot};
            const size_t sin_dims[2] = {spec->rope.freq_mode ? 1U : spec->max_ctx,
                                        spec->rope.freq_mode ? 2U : half_rot};
            cos_tbl_shared =
                velri_mb_weight_shared(mb, spec->rope.cos_name, VELRI_DTYPE_F32, 2U, cos_dims);
            sin_tbl_shared =
                velri_mb_weight_shared(mb, spec->rope.sin_name, VELRI_DTYPE_F32, 2U, sin_dims);
            const velri_rope_qk_params rp = {
                .rotary_dim = eff_rdim,
                .pos_offset = 0U,
                .mode = spec->rope.mode,
                .inplace = true,
                .freq_mode = spec->rope.freq_mode,
            };
            velri_tensor q3_out = VELRI_TENSOR_NONE;
            velri_tensor k3_out = VELRI_TENSOR_NONE;
            velri_region_rope_qk(velri_mb_compute(mb), q3_cur, k3_cur, cos_tbl_shared,
                                 sin_tbl_shared, &rp, &q3_out, &k3_out);
            q3_cur = q3_out;
            k3_cur = k3_out;
            if (velri_mb_status(mb) != VELRI_OK) {
                goto cleanup;
            }
        }
        if (q3_cur.storage_id != q.storage_id || q3_cur.view_id != q3.view_id) {
            q = velri_b_reshape_3d_to_2d(gb, q3_cur);
        }
        if (k3_cur.storage_id != k.storage_id || k3_cur.view_id != k3.view_id) {
            k = velri_b_reshape_3d_to_2d(gb, k3_cur);
        }
        if (velri_mb_status(mb) != VELRI_OK) {
            goto cleanup;
        }
    }

    /* For single-token sparse gated attention, defer gate extraction until right before SDPA and
     * write SDPA output in-place into `q` so `q_full` stays live and disjoint from `attn`,
     * enabling full gate-copy + sigmoid fusion. For multi-token prefill / non-sparse attention,
     * extract the gate right here in Wave 1c so `q_full` is freed before indexer scoring. */
    const bool defer_decode_sparse_gate = (spec->gated_q && has_indexer && x.dims[0] == 1U);
    if (spec->gated_q && !defer_decode_sparse_gate) {
        velri_builder *gb = velri_mb_graph(mb);
        velri_tensor g3_c = velri_b_axis_op(velri_mb_compute(mb), g3_s, VELRI_TENSOR_NONE,
                                            VELRI_AXIS_REPEAT_G, 0U, 1.0f);
        velri_tensor g2 = velri_b_reshape_3d_to_2d(gb, g3_c);
        q_gate = velri_b_activation_inplace(velri_mb_compute(mb), g2, VELRI_ACT_SIGMOID);
        if (velri_mb_status(mb) != VELRI_OK) {
            goto cleanup;
        }
    }

    bool ring_kv = false;
    const size_t kv_slots = resolve_kv_slots(mb->manifest, spec, x.dims[0], &ring_kv);
    const size_t dim_kv[3] = {kv_slots, spec->n_kv_heads, spec->head_dim};
    const velri_dtype cache_dtype = spec->f16_kv ? VELRI_DTYPE_F16 : act_dtype;
    velri_tensor k_cache = alloc_cache_state(mb, prefix, spec->state_prefix, ".k_cache",
                                             spec->kv_cache_scope, cache_dtype, dim_kv);
    velri_tensor v_cache = alloc_cache_state(mb, prefix, spec->state_prefix, ".v_cache",
                                             spec->kv_cache_scope, cache_dtype, dim_kv);
    if (!k_cache.valid || !v_cache.valid) {
        goto cleanup;
    }

    /* Wave 2: Indexer BMM + ReLU + Mean + TopK (plus non-interleaved indexer prep if off-device). */
    velri_tensor sparse_blocks = VELRI_TENSOR_NONE;
    if (has_indexer) {
        bool pushed_idx = false;
        if (spec->indexer_scope) {
            velri_mb_push_scope(mb, spec->indexer_scope);
            if (velri_mb_status(mb) != VELRI_OK) {
                goto cleanup;
            }
            pushed_idx = true;
        }

        const uint32_t idx_nh = spec->indexer_n_heads;
        const uint32_t idx_d = spec->indexer_head_dim;
        const uint32_t comp = spec->indexer_compress_ratio;
        const size_t max_blocks = (spec->max_ctx >= comp) ? ((size_t)spec->max_ctx / (size_t)comp) : 1U;

        if (!interleave_indexer) {
            const size_t qk_idx_dim = ((size_t)idx_nh + 1U) * (size_t)idx_d;
            qk_idx = velri_block_linear(mb, x, idx_prefix, "index_qk_proj", spec->dtype, qk_idx_dim,
                                        false);
            if (velri_mb_status(mb) == VELRI_OK) {
                emit_qsa_indexer_qk_prep(mb, prefix, idx_prefix, spec, eff_rdim, qk_idx, &q_idx_rot,
                                         &idx_k_pool);
            }
            if (velri_mb_status(mb) != VELRI_OK) {
                if (pushed_idx) velri_mb_pop_scope(mb);
                goto cleanup;
            }
        }

        uint32_t k_blocks = spec->indexer_budget / comp;
        if ((size_t)k_blocks > max_blocks) {
            k_blocks = (uint32_t)max_blocks;
        }
        const velri_sparse_index_topk_params sit_p = {
            .n_heads = idx_nh,
            .head_dim = idx_d,
            .k = k_blocks,
            .kv_block_div = comp,
            .max_ctx = spec->max_ctx,
            .scale = 1.0f / sqrtf((float)idx_d),
            .out_scale = 1.0f,
            .kv_causal = true,
        };
        (void)velri_region_sparse_index_topk(velri_mb_compute(mb), q_idx_rot, idx_k_pool, &sit_p,
                                             &sparse_blocks, nullptr);

        if (pushed_idx) {
            velri_mb_pop_scope(mb);
        }
        if (velri_mb_status(mb) != VELRI_OK) {
            goto cleanup;
        }
    }

    if (defer_decode_sparse_gate) {
        velri_builder *gb = velri_mb_graph(mb);
        velri_tensor g3_c = velri_b_axis_op(velri_mb_compute(mb), g3_s, VELRI_TENSOR_NONE,
                                            VELRI_AXIS_REPEAT_G, 0U, 1.0f);
        velri_tensor g2 = velri_b_reshape_3d_to_2d(gb, g3_c);
        q_gate = velri_b_activation_inplace(velri_mb_compute(mb), g2, VELRI_ACT_SIGMOID);
        if (velri_mb_status(mb) != VELRI_OK) {
            goto cleanup;
        }
    }

    const velri_sdpa_params sdpa = {
        .n_heads = spec->n_heads,
        .n_kv_heads = spec->n_kv_heads,
        .head_dim_k = spec->head_dim,
        .head_dim_v = spec->head_dim,
        .sliding_window = spec->sliding_window,
        .max_ctx = ring_kv ? spec->max_ctx : 0U,
        .scale = spec->scale,
        .causal = spec->causal,
        .ring_kv = ring_kv,
        .inplace_q = defer_decode_sparse_gate,
        .sparse_block_size = has_indexer ? spec->indexer_compress_ratio : 0U,
        .sparse_keep_tail = has_indexer,
    };
    velri_tensor attn =
        has_indexer
            ? velri_region_sdpa_sparse(velri_mb_compute(mb), q, k, v, k_cache, v_cache,
                                       sparse_blocks, &sdpa)
            : velri_region_sdpa(velri_mb_compute(mb), q, k, v, k_cache, v_cache, &sdpa);
    if (spec->gated_q) {
        attn = velri_b_mul_inplace(velri_mb_compute(mb), attn, q_gate);
    }
    velri_projection_input o_in = velri_blocks_projection_input(mb, attn, spec->dtype);
    out = velri_blocks_project_or_residual(mb, &o_in, prefix, spec->o_name, spec->dtype, d_model,
                                           spec->o_bias, residual_or_none, out_fused_residual);

cleanup:
    if (pushed_scope) {
        velri_mb_pop_scope(mb);
    }
    return (velri_mb_status(mb) == VELRI_OK) ? out : VELRI_TENSOR_NONE;
}

velri_tensor velri_block_dense_attention(velri_model_builder *mb, velri_tensor x,
                                         const char *prefix, const velri_attention_spec *spec) {
    velri_blocks_flush_pending_add(mb);
    if (velri_mb_status(mb) != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    velri_projection_input input =
        velri_blocks_projection_input(mb, x, spec ? spec->dtype : VELRI_DTYPE_F32);
    return velri_blocks_dense_attention_with_input(mb, input, prefix, spec, VELRI_TENSOR_NONE,
                                                   nullptr);
}

velri_tensor velri_block_attention(velri_model_builder *mb, velri_tensor x, const char *prefix,
                                   const velri_attention_spec *spec) {
    velri_blocks_flush_pending_add(mb);
    if (velri_mb_status(mb) != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (spec && spec->latent_kv) {
        return velri_block_latent_attention(mb, x, x, prefix, spec);
    }
    return velri_block_dense_attention(mb, x, prefix, spec);
}
