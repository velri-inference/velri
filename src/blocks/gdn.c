#include "blocks/internal.h"

/*
 * Composable GatedDeltaNet (GDN) Linear-Attention Block.
 *
 * Composes strictly from pure `velri-lib` MatOps (`LINEAR`, `CONV1D`, `DELTA_RULE`,
 * `RMSNORM`, `ACTIVATION`, `VEC_MUL`, `AXIS_OP`) with persistent `conv_state` and
 * `ssm_state` session states.
 */

velri_tensor velri_block_gdn(velri_model_builder *mb, velri_tensor x, const char *prefix,
                             const velri_gdn_spec *spec) {
    velri_blocks_flush_pending_add(mb);
    if (velri_mb_status(mb) != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!x.valid || x.rank != 2U || x.dtype != VELRI_DTYPE_F32 || !spec || !spec->module_name ||
        spec->module_name[0] == '\0' || spec->n_k_heads == 0U || spec->n_v_heads == 0U ||
        (spec->n_v_heads % spec->n_k_heads) != 0U || spec->head_dim_k == 0U ||
        spec->head_dim_v == 0U || spec->conv_kernel_size == 0U || spec->conv_kernel_size > 16U ||
        !(spec->norm_eps > 0.0f) || !isfinite(spec->norm_eps) ||
        velri_dtype_bytes(spec->dtype) == 0U) {
        velri_mb_set_error(mb, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }

    size_t key_dim = 0U, val_dim = 0U, two_key = 0U, conv_dim = 0U;
    if (velri_blocks_mul_overflow_size((size_t)spec->n_k_heads, (size_t)spec->head_dim_k,
                                       &key_dim) ||
        velri_blocks_mul_overflow_size((size_t)spec->n_v_heads, (size_t)spec->head_dim_v,
                                       &val_dim) ||
        velri_blocks_mul_overflow_size(2U, key_dim, &two_key) ||
        velri_blocks_add_overflow_size(two_key, val_dim, &conv_dim) ||
        conv_dim > (size_t)UINT32_MAX) {
        velri_mb_set_error(mb, VELRI_ERR_OVERFLOW);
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

    char mod_prefix[VELRI_MANIFEST_NAME_MAX];
    if (!velri_blocks_format_name(mb, mod_prefix, prefix, spec->module_name, nullptr)) {
        goto cleanup;
    }
    const size_t d_model = x.dims[1];

    /* 1. Input projections (qkv, z) + recurrent gates (beta, g). */
    velri_tensor qkv =
        velri_block_linear(mb, x, mod_prefix, "in_proj_qkv", spec->dtype, conv_dim, false);
    velri_tensor z =
        velri_block_linear(mb, x, mod_prefix, "in_proj_z", spec->dtype, val_dim, false);
    if (velri_mb_status(mb) != VELRI_OK) {
        goto cleanup;
    }

    char dt_name[VELRI_MANIFEST_NAME_MAX];
    char alog_name[VELRI_MANIFEST_NAME_MAX];
    char wb_name[VELRI_MANIFEST_NAME_MAX];
    char wa_name[VELRI_MANIFEST_NAME_MAX];
    if (!velri_blocks_format_name(mb, dt_name, mod_prefix, "dt_bias", nullptr) ||
        !velri_blocks_format_name(mb, alog_name, mod_prefix, "A_log", nullptr) ||
        !velri_blocks_format_name(mb, wb_name, mod_prefix, "in_proj_b", ".weight") ||
        !velri_blocks_format_name(mb, wa_name, mod_prefix, "in_proj_a", ".weight")) {
        goto cleanup;
    }
    const size_t dim_hv3[3] = {1U, 1U, spec->n_v_heads};
    velri_tensor dt_bias = velri_mb_weight(mb, dt_name, VELRI_DTYPE_F32, 3U, dim_hv3);
    velri_tensor a_log = velri_mb_weight(mb, alog_name, VELRI_DTYPE_F32, 3U, dim_hv3);

    velri_tensor beta = VELRI_TENSOR_NONE;
    velri_tensor g = VELRI_TENSOR_NONE;
    const bool can_fuse_rec_gate =
        (spec->dtype == VELRI_DTYPE_F32 || spec->dtype == VELRI_DTYPE_F16 ||
         spec->dtype == VELRI_DTYPE_BF16) &&
        velri_blocks_weight_is_dense(mb, wb_name) &&
        velri_blocks_weight_is_dense(mb, wa_name);
    if (can_fuse_rec_gate) {
        const size_t dim_wg[2] = {spec->n_v_heads, d_model};
        velri_tensor w_b = velri_mb_weight(mb, wb_name, spec->dtype, 2U, dim_wg);
        velri_tensor w_a = velri_mb_weight(mb, wa_name, spec->dtype, 2U, dim_wg);
        (void)velri_region_recurrent_gate(velri_mb_compute(mb), x, w_b, w_a, dt_bias, a_log, &beta,
                                          &g);
    } else {
        velri_tensor b =
            velri_block_linear(mb, x, mod_prefix, "in_proj_b", spec->dtype, spec->n_v_heads, false);
        velri_tensor a =
            velri_block_linear(mb, x, mod_prefix, "in_proj_a", spec->dtype, spec->n_v_heads, false);
        if (velri_mb_status(mb) != VELRI_OK) {
            goto cleanup;
        }
        beta = velri_b_activation_inplace(velri_mb_compute(mb), b, VELRI_ACT_SIGMOID);
        velri_tensor a3 = velri_b_reshape_2d_to_3d(velri_mb_graph(mb), a, 1U, spec->n_v_heads);
        velri_tensor a_biased =
            velri_b_axis_op(velri_mb_compute(mb), a3, dt_bias, VELRI_AXIS_BCAST_ADD, 0U, 1.0f);
        velri_tensor a_sp =
            velri_b_activation_inplace(velri_mb_compute(mb), a_biased, VELRI_ACT_SOFTPLUS);
        velri_tensor exp_a = velri_b_activation(velri_mb_compute(mb), a_log, VELRI_ACT_EXP);
        velri_tensor g3 =
            velri_b_axis_op(velri_mb_compute(mb), a_sp, exp_a, VELRI_AXIS_BCAST_MUL, 0U, -1.0f);
        g = velri_b_reshape_3d_to_2d(velri_mb_graph(mb), g3);
    }
    if (velri_mb_status(mb) != VELRI_OK) {
        goto cleanup;
    }

    /* 3. Depthwise causal Conv1D + SiLU on qkv with persistent conv_state. */
    char conv_w_name[VELRI_MANIFEST_NAME_MAX];
    if (!velri_blocks_format_name(mb, conv_w_name, mod_prefix, "conv1d", ".weight")) {
        goto cleanup;
    }
    const size_t dim_conv_w[2] = {conv_dim, spec->conv_kernel_size};
    velri_tensor conv_w = velri_mb_weight(mb, conv_w_name, VELRI_DTYPE_F32, 2U, dim_conv_w);

    const char *spfx =
        (spec->state_prefix && spec->state_prefix[0] != '\0') ? spec->state_prefix : spec->module_name;
    velri_tensor conv_state = VELRI_TENSOR_NONE;
    if (spec->conv_kernel_size > 1U) {
        char cs_name[VELRI_MANIFEST_NAME_MAX];
        if (!velri_blocks_format_name(mb, cs_name, prefix, spfx, ".conv_state")) {
            goto cleanup;
        }
        const size_t dim_cs[2] = {conv_dim, (size_t)(spec->conv_kernel_size - 1U)};
        conv_state = velri_mb_state(mb, cs_name, VELRI_DTYPE_F32, 2U, dim_cs);
    }
    velri_builder *conv_gb = velri_mb_compute(mb);
    if (velri_mb_status(mb) != VELRI_OK) {
        goto cleanup;
    }
    velri_tensor qkv_conv = VELRI_TENSOR_NONE;
    if (!conv_state.valid || conv_state.device_id == mb->cur_compute_dev) {
        qkv_conv = velri_region_conv1d_act(conv_gb, qkv, conv_w, conv_state,
                                           spec->conv_kernel_size, 1U, VELRI_ACT_SILU);
    } else {
        qkv_conv = velri_b_conv1d(conv_gb, qkv, conv_w, conv_state, spec->conv_kernel_size, 1U);
        qkv_conv = velri_b_activation_inplace(conv_gb, qkv_conv, VELRI_ACT_SILU);
    }
    if (velri_mb_status(mb) != VELRI_OK) {
        goto cleanup;
    }

    /* 4. Zero-copy strided column subviews for Q, K, V -> Gated Delta Rule recurrence. */
    velri_builder *gb = velri_mb_graph(mb);
    velri_tensor q = velri_b_subview_2d_cols(gb, qkv_conv, 0U, key_dim);
    velri_tensor k = velri_b_subview_2d_cols(gb, qkv_conv, key_dim, key_dim);
    velri_tensor v = velri_b_subview_2d_cols(gb, qkv_conv, two_key, val_dim);

    char ssm_name[VELRI_MANIFEST_NAME_MAX];
    if (!velri_blocks_format_name(mb, ssm_name, prefix, spfx, ".ssm_state")) {
        goto cleanup;
    }
    const size_t dim_ssm[3] = {spec->n_v_heads, spec->head_dim_k, spec->head_dim_v};
    velri_tensor ssm_state = velri_mb_state(mb, ssm_name, VELRI_DTYPE_F32, 3U, dim_ssm);

    velri_tensor core_out = velri_b_delta_rule(velri_mb_compute(mb), q, k, v, g, beta, ssm_state,
                                               spec->n_k_heads, spec->n_v_heads, spec->head_dim_k,
                                               spec->head_dim_v, 1e-6f, 0.0f, true);
    if (velri_mb_status(mb) != VELRI_OK) {
        goto cleanup;
    }

    /* 5. Per-head gated RMSNorm (`unit_offset = false`): w * rms(core_out) * act(z). */
    char norm_w_name[VELRI_MANIFEST_NAME_MAX];
    if (!velri_blocks_format_name(mb, norm_w_name, mod_prefix, "norm", ".weight")) {
        goto cleanup;
    }
    const size_t dim_nw[1] = {spec->head_dim_v};
    velri_tensor norm_w = velri_mb_weight(mb, norm_w_name, VELRI_DTYPE_F32, 1U, dim_nw);

    const velri_gated_rmsnorm_params gr_params = {
        .num_groups = spec->n_v_heads,
        .eps = spec->norm_eps,
        .unit_offset = false,
        .act_kind = spec->output_gate_act,
        .inplace_x = true,
    };
    velri_tensor gated =
        velri_region_gated_rmsnorm(velri_mb_compute(mb), core_out, z, norm_w, &gr_params);
    if (velri_mb_status(mb) != VELRI_OK) {
        goto cleanup;
    }

    /* 6. Output projection: `[T, val_dim] -> [T, hidden_size]`. */
    out = velri_block_linear(mb, gated, mod_prefix, "out_proj", spec->dtype, d_model, false);

cleanup:
    if (pushed_scope) {
        velri_mb_pop_scope(mb);
    }
    return (velri_mb_status(mb) == VELRI_OK) ? out : VELRI_TENSOR_NONE;
}
