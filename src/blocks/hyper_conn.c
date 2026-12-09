#include "blocks/internal.h"

/*
 * Composable Hyper-Connections Blocks (multi-stream gated residual mixing, `hc_count > 1`).
 *
 * Strictly composed from pure `velri-lib` MatOps (`RMSNORM`, `LINEAR`, `ACTIVATION`,
 * `VEC_MUL`, `VEC_AXPBY`, `AXIS_OP`) with zero model- or backend-specific assumptions.
 */

velri_tensor velri_block_hc_expand(velri_model_builder *mb, velri_tensor x, uint32_t hc_count) {
    velri_blocks_flush_pending_add(mb);
    if (velri_mb_status(mb) != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!x.valid || x.rank != 2U || x.dtype != VELRI_DTYPE_F32 || hc_count == 0U) {
        velri_mb_set_error(mb, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    if (hc_count == 1U) {
        return x;
    }
    velri_builder *gb = velri_mb_compute(mb);
    if (velri_mb_status(mb) != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    velri_tensor x3 = velri_b_reshape_2d_to_3d(gb, x, 1U, x.dims[1]);
    velri_tensor rep =
        velri_b_axis_op(gb, x3, VELRI_TENSOR_NONE, VELRI_AXIS_REPEAT_G, hc_count, 1.0f);
    velri_tensor out = velri_b_reshape_3d_to_2d(gb, rep);
    return (velri_mb_status(mb) == VELRI_OK) ? out : VELRI_TENSOR_NONE;
}

velri_tensor velri_block_hc_mix(velri_model_builder *mb, velri_tensor res_hc, const char *prefix,
                                const char *hc_name, const velri_hc_spec *spec,
                                velri_tensor *out_inject_or_null) {
    if (out_inject_or_null) {
        *out_inject_or_null = VELRI_TENSOR_NONE;
    }
    velri_blocks_flush_pending_add(mb);
    if (velri_mb_status(mb) != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!res_hc.valid || res_hc.rank != 2U || res_hc.dtype != VELRI_DTYPE_F32 || !hc_name ||
        hc_name[0] == '\0' || !spec || spec->hc_count == 0U || spec->hc_lowrank == 0U ||
        !(spec->eps > 0.0f) || !isfinite(spec->eps) || velri_dtype_bytes(spec->dtype) == 0U ||
        (res_hc.dims[1] % (size_t)spec->hc_count) != 0U ||
        (spec->has_inject && !out_inject_or_null)) {
        velri_mb_set_error(mb, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }

    bool pushed_scope = false;
    velri_tensor mixed = VELRI_TENSOR_NONE;

    if (spec->scope) {
        velri_mb_push_scope(mb, spec->scope);
        if (velri_mb_status(mb) != VELRI_OK) {
            goto cleanup;
        }
        pushed_scope = true;
    }

    char mod_prefix[VELRI_MANIFEST_NAME_MAX];
    if (!velri_blocks_format_name(mb, mod_prefix, prefix, hc_name, nullptr)) {
        goto cleanup;
    }

    const size_t hc_dim = res_hc.dims[1];
    const size_t hidden_dim = hc_dim / (size_t)spec->hc_count;
    const float inv_hc = 1.0f / (float)spec->hc_count;

    /* 1. Grouped zero-centered RMSNorm across `hc_count` streams: `[T, hc*D]`. */
    char norm_w_name[VELRI_MANIFEST_NAME_MAX];
    char wd_name[VELRI_MANIFEST_NAME_MAX];
    char wu_name[VELRI_MANIFEST_NAME_MAX];
    char wi_name[VELRI_MANIFEST_NAME_MAX];
    if (!velri_blocks_format_name(mb, norm_w_name, mod_prefix, "hc_norm", ".weight") ||
        !velri_blocks_format_name(mb, wd_name, mod_prefix, "input_mix_weight_down", ".weight") ||
        !velri_blocks_format_name(mb, wu_name, mod_prefix, "input_mix_weight_up", ".weight") ||
        (spec->has_inject &&
         !velri_blocks_format_name(mb, wi_name, mod_prefix, "block_inject_weight", ".weight"))) {
        goto cleanup;
    }
    const size_t dim_norm[1] = {hc_dim};
    velri_tensor norm_w = velri_mb_weight(mb, norm_w_name, VELRI_DTYPE_F32, 1U, dim_norm);

    const bool can_fuse_stream_mix =
        (spec->dtype == VELRI_DTYPE_F32 || spec->dtype == VELRI_DTYPE_F16 ||
         spec->dtype == VELRI_DTYPE_BF16) &&
        velri_blocks_weight_is_dense(mb, wd_name) &&
        velri_blocks_weight_is_dense(mb, wu_name) &&
        (!spec->has_inject || velri_blocks_weight_is_dense(mb, wi_name));
    if (can_fuse_stream_mix) {
        const size_t dim_wd[2] = {spec->hc_lowrank, hc_dim};
        const size_t dim_wu[2] = {hc_dim, spec->hc_lowrank};
        const size_t dim_wi[2] = {spec->hc_count, hc_dim};
        velri_tensor w_down = velri_mb_weight(mb, wd_name, spec->dtype, 2U, dim_wd);
        velri_tensor w_up = velri_mb_weight(mb, wu_name, spec->dtype, 2U, dim_wu);
        velri_tensor w_inj = spec->has_inject
                                 ? velri_mb_weight(mb, wi_name, spec->dtype, 2U, dim_wi)
                                 : VELRI_TENSOR_NONE;
        const velri_stream_mix_params sp = {
            .num_streams = spec->hc_count,
            .eps = spec->eps,
            .unit_offset = true,
            .down_scale = inv_hc,
            .inject_in_scale = inv_hc,
            .inject_out_scale = 2.0f,
            .has_inject = spec->has_inject,
        };
        mixed = velri_region_stream_mix(velri_mb_compute(mb), res_hc, norm_w, w_down, w_up, w_inj,
                                        &sp, spec->has_inject ? out_inject_or_null : nullptr);
        goto cleanup;
    }

    velri_tensor xn =
        velri_b_rmsnorm_grouped(velri_mb_compute(mb), res_hc, norm_w, spec->hc_count, spec->eps, true);
    if (velri_mb_status(mb) != VELRI_OK) {
        goto cleanup;
    }

    /* 2. Low-rank stream mixing gate: sigmoid(W_up @ silu((W_down @ xn) / hc)). */
    velri_tensor lo = velri_block_linear(mb, xn, mod_prefix, "input_mix_weight_down", spec->dtype,
                                         spec->hc_lowrank, false);
    lo = velri_b_scale_inplace(velri_mb_compute(mb), lo, inv_hc);
    lo = velri_b_activation_inplace(velri_mb_compute(mb), lo, VELRI_ACT_SILU);

    velri_tensor gate =
        velri_block_linear(mb, lo, mod_prefix, "input_mix_weight_up", spec->dtype, hc_dim, false);
    gate = velri_b_activation_inplace(velri_mb_compute(mb), gate, VELRI_ACT_SIGMOID);

    /* 3. Weighted stream mean: mean_g(xn * gate) -> `[T, D]`. */
    velri_tensor prod = velri_b_mul_inplace(velri_mb_compute(mb), gate, xn);
    velri_tensor prod3 =
        velri_b_reshape_2d_to_3d(velri_mb_graph(mb), prod, spec->hc_count, hidden_dim);
    velri_tensor mean3 =
        velri_b_axis_op(velri_mb_compute(mb), prod3, VELRI_TENSOR_NONE, VELRI_AXIS_MEAN_G, 0U, 1.0f);
    mixed = velri_b_reshape_3d_to_2d(velri_mb_graph(mb), mean3);
    if (velri_mb_status(mb) != VELRI_OK) {
        goto cleanup;
    }

    /* 4. Optional block injection weights: 2 * sigmoid((W_inject @ xn) / hc) -> `[T, hc]`. */
    if (spec->has_inject) {
        velri_tensor inj = velri_block_linear(mb, xn, mod_prefix, "block_inject_weight",
                                              spec->dtype, spec->hc_count, false);
        inj = velri_b_scale_inplace(velri_mb_compute(mb), inj, inv_hc);
        inj = velri_b_activation_inplace(velri_mb_compute(mb), inj, VELRI_ACT_SIGMOID);
        inj = velri_b_scale_inplace(velri_mb_compute(mb), inj, 2.0f);
        if (velri_mb_status(mb) != VELRI_OK) {
            goto cleanup;
        }
        *out_inject_or_null = inj;
    }

cleanup:
    if (pushed_scope) {
        velri_mb_pop_scope(mb);
    }
    return (velri_mb_status(mb) == VELRI_OK) ? mixed : VELRI_TENSOR_NONE;
}

velri_tensor velri_block_hc_combine(velri_model_builder *mb, velri_tensor res_hc,
                                    velri_tensor block_out, velri_tensor inject,
                                    uint32_t hc_count) {
    velri_blocks_flush_pending_add(mb);
    if (velri_mb_status(mb) != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!res_hc.valid || !block_out.valid || !inject.valid || res_hc.rank != 2U ||
        block_out.rank != 2U || inject.rank != 2U || res_hc.dtype != VELRI_DTYPE_F32 ||
        block_out.dtype != VELRI_DTYPE_F32 || inject.dtype != VELRI_DTYPE_F32 || hc_count == 0U ||
        inject.dims[1] != (size_t)hc_count || res_hc.dims[0] != block_out.dims[0] ||
        res_hc.dims[0] != inject.dims[0] ||
        res_hc.dims[1] != (size_t)hc_count * block_out.dims[1]) {
        velri_mb_set_error(mb, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }

    velri_builder *gb = velri_mb_compute(mb);
    if (velri_mb_status(mb) != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    velri_tensor updated = VELRI_TENSOR_NONE;
    if (res_hc.device_id == mb->cur_compute_dev) {
        updated = velri_region_stream_combine(gb, res_hc, block_out, inject, hc_count);
    } else {
        velri_tensor out3 = velri_b_reshape_2d_to_3d(gb, block_out, 1U, block_out.dims[1]);
        velri_tensor inj3 = velri_b_reshape_2d_to_3d(gb, inject, hc_count, 1U);
        velri_tensor scaled3 = velri_b_axis_op(gb, out3, inj3, VELRI_AXIS_BCAST_MUL, 0U, 1.0f);
        velri_tensor scaled2 = velri_b_reshape_3d_to_2d(gb, scaled3);
        updated = velri_b_add_inplace(gb, res_hc, scaled2);
    }
    return (velri_mb_status(mb) == VELRI_OK) ? updated : VELRI_TENSOR_NONE;
}
