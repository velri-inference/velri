#include "blocks/internal.h"

velri_tensor velri_blocks_mlp_with_input(velri_model_builder *mb, velri_projection_input input,
                                         const char *prefix, const velri_mlp_spec *spec,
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
    if (!x.valid || x.rank != 2U || !spec || spec->intermediate_size == 0U ||
        velri_dtype_bytes(spec->dtype) == 0U || !spec->up_name || spec->up_name[0] == '\0' ||
        !spec->down_name || spec->down_name[0] == '\0') {
        velri_mb_set_error(mb, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    if (spec->is_gated && (!spec->gate_name || spec->gate_name[0] == '\0' ||
                           !isfinite(spec->clamp_limit) || spec->clamp_limit < 0.0f)) {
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
    size_t d_inter = (size_t)spec->intermediate_size;
    velri_dtype act_dtype = velri_blocks_linear_out_dtype(x.dtype, spec->dtype);

    velri_tensor h = VELRI_TENSOR_NONE;
    if (!spec->is_gated) {
        h = velri_blocks_project(mb, &input, prefix, spec->up_name, spec->dtype, d_inter,
                                 spec->has_bias);
        h = velri_b_activation_inplace(velri_mb_compute(mb), h, spec->act);
        velri_projection_input down_in = velri_blocks_projection_input(mb, h, spec->dtype);
        out = velri_blocks_project_or_residual(mb, &down_in, prefix, spec->down_name, spec->dtype,
                                               d_model, spec->has_bias, residual_or_none,
                                               out_fused_residual);
    } else {
        const bool want_quant_down =
            spec->dtype == VELRI_DTYPE_I8 && !mb->custom_linear_fn && act_dtype == VELRI_DTYPE_F32;
        velri_tensor q_h = VELRI_TENSOR_NONE;
        velri_tensor s_h = VELRI_TENSOR_NONE;
        if (!mb->custom_linear_fn && act_dtype == VELRI_DTYPE_F32) {
            if (!velri_blocks_materialize_projection_input(mb, &input)) {
                goto cleanup;
            }
            velri_linear_proj_arg gate_arg, up_arg;
            if (!velri_blocks_make_proj_arg(mb, prefix, spec->gate_name, spec->dtype, act_dtype,
                                            d_inter, d_model, spec->has_bias, &gate_arg) ||
                !velri_blocks_make_proj_arg(mb, prefix, spec->up_name, spec->dtype, act_dtype,
                                            d_inter, d_model, spec->has_bias, &up_arg)) {
                goto cleanup;
            }
            const velri_gated_mlp_params mp = {
                .act_kind = spec->act,
                .clamp_limit = spec->clamp_limit,
                .quantize_out = want_quant_down,
            };
            h = velri_region_gated_mlp(velri_mb_compute(mb), input.values, input.scale, &gate_arg,
                                       &up_arg, &mp, want_quant_down ? &q_h : nullptr,
                                       want_quant_down ? &s_h : nullptr);
        } else if (!velri_mb_try_custom_gated_mlp(mb, prefix, spec->gate_name, spec->up_name,
                                                  spec->has_bias, x, d_inter, spec->act,
                                                  spec->clamp_limit, &h)) {
            if (velri_mb_status(mb) != VELRI_OK) {
                goto cleanup;
            }
            velri_tensor g = velri_blocks_project(mb, &input, prefix, spec->gate_name, spec->dtype,
                                                  d_inter, spec->has_bias);
            velri_tensor u = velri_blocks_project(mb, &input, prefix, spec->up_name, spec->dtype,
                                                  d_inter, spec->has_bias);
            const velri_gated_act_params gp = {
                .act_kind = spec->act,
                .clamp_limit = spec->clamp_limit,
                .inplace_gate = true,
                .quantize_out = want_quant_down,
            };
            h = velri_region_gated_act(velri_mb_compute(mb), g, u, &gp,
                                       want_quant_down ? &q_h : nullptr,
                                       want_quant_down ? &s_h : nullptr);
        }
        velri_projection_input down_in =
            want_quant_down ? velri_blocks_projection_input_prequant(h, q_h, s_h, spec->dtype)
                            : velri_blocks_projection_input(mb, h, spec->dtype);
        out = velri_blocks_project_or_residual(mb, &down_in, prefix, spec->down_name, spec->dtype,
                                               d_model, spec->has_bias, residual_or_none,
                                               out_fused_residual);
    }

cleanup:
    if (pushed_scope) {
        velri_mb_pop_scope(mb);
    }
    return (velri_mb_status(mb) == VELRI_OK) ? out : VELRI_TENSOR_NONE;
}

velri_tensor velri_block_mlp(velri_model_builder *mb, velri_tensor x, const char *prefix,
                             const velri_mlp_spec *spec) {
    velri_blocks_flush_pending_add(mb);
    if (velri_mb_status(mb) != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    velri_projection_input input =
        velri_blocks_projection_input(mb, x, spec ? spec->dtype : VELRI_DTYPE_F32);
    return velri_blocks_mlp_with_input(mb, input, prefix, spec, VELRI_TENSOR_NONE, nullptr);
}

velri_tensor velri_block_moe(velri_model_builder *mb, velri_tensor x, const char *prefix,
                             const velri_moe_spec *spec) {
    velri_blocks_flush_pending_add(mb);
    if (velri_mb_status(mb) != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!x.valid || x.rank != 2U || x.dtype != VELRI_DTYPE_F32 || !spec || !spec->router_name ||
        spec->router_name[0] == '\0' || !spec->experts_prefix || spec->experts_prefix[0] == '\0' ||
        spec->num_experts == 0U || spec->num_experts_per_tok == 0U ||
        spec->num_experts_per_tok > spec->num_experts || spec->moe_intermediate_size == 0U ||
        velri_dtype_bytes(spec->dtype) == 0U) {
        velri_mb_set_error(mb, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    if (spec->shared_intermediate_size > 0U &&
        (!spec->shared_prefix || spec->shared_prefix[0] == '\0')) {
        velri_mb_set_error(mb, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }

    size_t two_inter = 0U;
    if (velri_blocks_mul_overflow_size(2U, (size_t)spec->moe_intermediate_size, &two_inter) ||
        two_inter > (size_t)UINT32_MAX) {
        velri_mb_set_error(mb, VELRI_ERR_OVERFLOW);
        return VELRI_TENSOR_NONE;
    }

    bool pushed_scope = false;
    bool pushed_routed = false;
    bool pushed_shared = false;
    velri_tensor out = VELRI_TENSOR_NONE;

    if (spec->scope) {
        velri_mb_push_scope(mb, spec->scope);
        if (velri_mb_status(mb) != VELRI_OK) {
            goto cleanup;
        }
        pushed_scope = true;
    }

    const size_t d_model = x.dims[1];
    const velri_dtype dense_exp_dtype =
        (spec->dtype == VELRI_DTYPE_I8) ? VELRI_DTYPE_F32 : spec->dtype;

    /* Check whether router, routed experts, and shared expert resolve to the same compute device;
     * if so, wave-schedule independent stages so the planner overlaps them barrier-free:
     *   Wave 0: shared gate/up (or fused gated MLP) || router + topk
     *   Wave 1: routed gate_up || shared down_proj (or shared gated_act if unfused)
     *   Wave 2: routed gated_down (or routed gated_act + routed down_proj)
     *   Wave 3: remaining shared down_proj (if unfused) + shared_gate + sigmoid + bcast_mul + add */
    bool interleave_shared = false;
    if (spec->shared_intermediate_size > 0U) {
        velri_device_id router_dev = mb->cur_compute_dev;
        velri_mb_devices(mb, nullptr, &router_dev);
        velri_device_id routed_dev = router_dev;
        velri_device_id shared_dev = router_dev;
        if (spec->routed_scope) {
            velri_mb_push_scope(mb, spec->routed_scope);
            velri_mb_devices(mb, nullptr, &routed_dev);
            velri_mb_pop_scope(mb);
        }
        if (spec->shared_scope) {
            velri_mb_push_scope(mb, spec->shared_scope);
            velri_mb_devices(mb, nullptr, &shared_dev);
            velri_mb_pop_scope(mb);
        }
        if (velri_mb_status(mb) != VELRI_OK) {
            goto cleanup;
        }
        interleave_shared = (routed_dev == shared_dev && router_dev == shared_dev);
    }

    char sh_prefix[VELRI_MANIFEST_NAME_MAX];
    sh_prefix[0] = '\0';
    if (spec->shared_intermediate_size > 0U &&
        !velri_blocks_format_name(mb, sh_prefix, prefix, spec->shared_prefix, nullptr)) {
        goto cleanup;
    }

    /* Wave 0a: emit shared gate/up (or fused GATED_MLP) before router+topk so sh_h strictly
     * overlaps router_logits / topk_ids in scratch lifetime and overlaps the Top-K tail. */
    velri_tensor sh_g = VELRI_TENSOR_NONE;
    velri_tensor sh_u = VELRI_TENSOR_NONE;
    velri_tensor sh_h = VELRI_TENSOR_NONE;
    velri_tensor sh_qh = VELRI_TENSOR_NONE;
    velri_tensor sh_sh = VELRI_TENSOR_NONE;
    velri_tensor shexp = VELRI_TENSOR_NONE;
    bool sh_want_qdown = false;
    if (interleave_shared) {
        if (spec->shared_scope) {
            velri_mb_push_scope(mb, spec->shared_scope);
            if (velri_mb_status(mb) != VELRI_OK) {
                goto cleanup;
            }
            pushed_shared = true;
        }
        const size_t sh_inter = (size_t)spec->shared_intermediate_size;
        const velri_dtype sh_act_dt = velri_blocks_linear_out_dtype(x.dtype, spec->dtype);
        sh_want_qdown = (spec->dtype == VELRI_DTYPE_I8 && !mb->custom_linear_fn &&
                         sh_act_dt == VELRI_DTYPE_F32);
        velri_projection_input sh_in = velri_blocks_projection_input(mb, x, spec->dtype);
        if (!mb->custom_linear_fn && sh_act_dt == VELRI_DTYPE_F32) {
            if (!velri_blocks_materialize_projection_input(mb, &sh_in)) {
                goto cleanup;
            }
            velri_linear_proj_arg ga, ua;
            if (!velri_blocks_make_proj_arg(mb, sh_prefix, "gate_proj", spec->dtype, sh_act_dt,
                                            sh_inter, d_model, false, &ga) ||
                !velri_blocks_make_proj_arg(mb, sh_prefix, "up_proj", spec->dtype, sh_act_dt,
                                            sh_inter, d_model, false, &ua)) {
                goto cleanup;
            }
            const velri_gated_mlp_params mp = {
                .act_kind = spec->act,
                .clamp_limit = 0.0f,
                .quantize_out = sh_want_qdown,
            };
            sh_h = velri_region_gated_mlp(velri_mb_compute(mb), sh_in.values, sh_in.scale, &ga, &ua,
                                          &mp, sh_want_qdown ? &sh_qh : nullptr,
                                          sh_want_qdown ? &sh_sh : nullptr);
        } else if (!velri_mb_try_custom_gated_mlp(mb, sh_prefix, "gate_proj", "up_proj", false, x,
                                                  sh_inter, spec->act, 0.0f, &sh_h)) {
            if (velri_mb_status(mb) != VELRI_OK) {
                goto cleanup;
            }
            sh_g = velri_blocks_project(mb, &sh_in, sh_prefix, "gate_proj", spec->dtype, sh_inter,
                                        false);
            sh_u = velri_blocks_project(mb, &sh_in, sh_prefix, "up_proj", spec->dtype, sh_inter,
                                        false);
        }
        if (pushed_shared) {
            velri_mb_pop_scope(mb);
            pushed_shared = false;
        }
        if (velri_mb_status(mb) != VELRI_OK) {
            goto cleanup;
        }
    }

    /* Wave 0b: Top-K Router: softmax(router(x)) -> topk_ids [T, R], topk_weights [T, R]. */
    velri_tensor router_logits = velri_block_linear(mb, x, prefix, spec->router_name, spec->dtype,
                                                    spec->num_experts, false);
    velri_tensor topk_ids = VELRI_TENSOR_NONE;
    velri_tensor topk_weights = VELRI_TENSOR_NONE;
    if (!velri_b_topk(velri_mb_compute(mb), router_logits, spec->num_experts_per_tok,
                      VELRI_TOPK_ACT_SOFTMAX, spec->norm_topk_prob, false, 0U, false, &topk_ids,
                      &topk_weights) ||
        velri_mb_status(mb) != VELRI_OK) {
        goto cleanup;
    }

    /* Wave 1a: Routed experts gate_up under optional `routed_scope`. */
    if (spec->routed_scope) {
        velri_mb_push_scope(mb, spec->routed_scope);
        if (velri_mb_status(mb) != VELRI_OK) {
            goto cleanup;
        }
        pushed_routed = true;
    }

    char exp_prefix[VELRI_MANIFEST_NAME_MAX];
    if (!velri_blocks_format_name(mb, exp_prefix, prefix, spec->experts_prefix, nullptr)) {
        goto cleanup;
    }

    uint32_t routed_start = velri_blocks_weight_count(mb);
    velri_tensor gate_up = VELRI_TENSOR_NONE;
    if (!velri_mb_try_custom_moe_linear(mb, exp_prefix, "gate_up_proj", spec->num_experts, x,
                                        topk_ids, VELRI_TENSOR_NONE, two_inter, false, &gate_up)) {
        if (velri_mb_status(mb) != VELRI_OK) {
            goto cleanup;
        }
        char gu_name[VELRI_MANIFEST_NAME_MAX];
        if (!velri_blocks_format_name(mb, gu_name, exp_prefix, "gate_up_proj", nullptr)) {
            goto cleanup;
        }
        const size_t dim_gu[3] = {spec->num_experts, two_inter, d_model};
        velri_tensor w_gu = velri_mb_weight(mb, gu_name, dense_exp_dtype, 3U, dim_gu);
        gate_up = velri_b_indexed_linear(velri_mb_compute(mb), x, w_gu, topk_ids,
                                         VELRI_TENSOR_NONE, false);
    }
    if (velri_mb_status(mb) != VELRI_OK) {
        goto cleanup;
    }

    velri_blocks_sparse_weights(mb, routed_start, spec->num_experts_per_tok, spec->num_experts);

    /* Wave 1b: Overlap shared down_proj (or shared gated_act if unfused) with routed gate_up. */
    if (interleave_shared) {
        if (pushed_routed) {
            velri_mb_pop_scope(mb);
            pushed_routed = false;
        }
        if (spec->shared_scope) {
            velri_mb_push_scope(mb, spec->shared_scope);
            if (velri_mb_status(mb) != VELRI_OK) {
                goto cleanup;
            }
            pushed_shared = true;
        }
        if (sh_h.valid) {
            velri_projection_input down_in =
                sh_want_qdown
                    ? velri_blocks_projection_input_prequant(sh_h, sh_qh, sh_sh, spec->dtype)
                    : velri_blocks_projection_input(mb, sh_h, spec->dtype);
            shexp = velri_blocks_project(mb, &down_in, sh_prefix, "down_proj", spec->dtype, d_model,
                                         false);
        } else {
            const velri_gated_act_params gp = {
                .act_kind = spec->act,
                .clamp_limit = 0.0f,
                .inplace_gate = true,
                .quantize_out = sh_want_qdown,
            };
            sh_h = velri_region_gated_act(velri_mb_compute(mb), sh_g, sh_u, &gp,
                                          sh_want_qdown ? &sh_qh : nullptr,
                                          sh_want_qdown ? &sh_sh : nullptr);
        }
        if (pushed_shared) {
            velri_mb_pop_scope(mb);
            pushed_shared = false;
        }
        if (velri_mb_status(mb) != VELRI_OK) {
            goto cleanup;
        }
        if (spec->routed_scope) {
            velri_mb_push_scope(mb, spec->routed_scope);
            if (velri_mb_status(mb) != VELRI_OK) {
                goto cleanup;
            }
            pushed_routed = true;
        }
    }

    /* Wave 2: Routed gated_down (format-plugin input-fused when available, else pure-MatOp). */
    routed_start = velri_blocks_weight_count(mb);
    velri_tensor moe_out = VELRI_TENSOR_NONE;
    const bool fused_moe_down = velri_mb_try_custom_moe_gated_down(
        mb, exp_prefix, "down_proj", spec->num_experts, gate_up, topk_ids, topk_weights, d_model,
        spec->act, 0.0f, true, &moe_out);
    if (velri_mb_status(mb) != VELRI_OK) {
        goto cleanup;
    }

    if (!fused_moe_down) {
        /* Split [T, R, 2*M] -> act(gate) * up using zero-copy 3D column subviews. */
        velri_builder *gb = velri_mb_graph(mb);
        velri_tensor gate_s = velri_b_subview_3d_cols(gb, gate_up, 0U, spec->moe_intermediate_size);
        velri_tensor up_s = velri_b_subview_3d_cols(gb, gate_up, spec->moe_intermediate_size,
                                                    spec->moe_intermediate_size);
        const velri_gated_act_params moe_gp = {
            .act_kind = spec->act,
            .clamp_limit = 0.0f,
            .inplace_gate = false,
            .quantize_out = false,
        };
        velri_tensor mid =
            velri_region_gated_act(velri_mb_compute(mb), gate_s, up_s, &moe_gp, nullptr, nullptr);
        if (velri_mb_status(mb) != VELRI_OK) {
            goto cleanup;
        }
        if (!velri_mb_try_custom_moe_linear(mb, exp_prefix, "down_proj", spec->num_experts, mid,
                                            topk_ids, topk_weights, d_model, true, &moe_out)) {
            if (velri_mb_status(mb) != VELRI_OK) {
                goto cleanup;
            }
            char dn_name[VELRI_MANIFEST_NAME_MAX];
            if (!velri_blocks_format_name(mb, dn_name, exp_prefix, "down_proj", nullptr)) {
                goto cleanup;
            }
            const size_t dim_dn[3] = {spec->num_experts, d_model, spec->moe_intermediate_size};
            velri_tensor w_dn = velri_mb_weight(mb, dn_name, dense_exp_dtype, 3U, dim_dn);
            moe_out = velri_b_indexed_linear(velri_mb_compute(mb), mid, w_dn, topk_ids,
                                             topk_weights, true);
        }
        if (velri_mb_status(mb) != VELRI_OK) {
            goto cleanup;
        }
    }

    velri_blocks_sparse_weights(mb, routed_start, spec->num_experts_per_tok, spec->num_experts);

    if (pushed_routed) {
        velri_mb_pop_scope(mb);
        pushed_routed = false;
    }

    out = moe_out;

    /* Wave 3: Remaining shared expert work (if not interleaved or unfused) + shared gate & add. */
    if (spec->shared_intermediate_size > 0U) {
        if (spec->shared_scope) {
            velri_mb_push_scope(mb, spec->shared_scope);
            if (velri_mb_status(mb) != VELRI_OK) {
                goto cleanup;
            }
            pushed_shared = true;
        }

        if (!shexp.valid) {
            if (interleave_shared) {
                velri_projection_input down_in =
                    sh_want_qdown
                        ? velri_blocks_projection_input_prequant(sh_h, sh_qh, sh_sh, spec->dtype)
                        : velri_blocks_projection_input(mb, sh_h, spec->dtype);
                shexp = velri_blocks_project(mb, &down_in, sh_prefix, "down_proj", spec->dtype,
                                             d_model, false);
            } else {
                const velri_mlp_spec sh_spec = {
                    .scope = nullptr,
                    .gate_name = "gate_proj",
                    .up_name = "up_proj",
                    .down_name = "down_proj",
                    .intermediate_size = spec->shared_intermediate_size,
                    .act = spec->act,
                    .clamp_limit = 0.0f,
                    .is_gated = true,
                    .has_bias = false,
                    .dtype = spec->dtype,
                };
                shexp = velri_block_mlp(mb, x, sh_prefix, &sh_spec);
            }
            if (velri_mb_status(mb) != VELRI_OK) {
                goto cleanup;
            }
        }

        if (spec->shared_gate_name && spec->shared_gate_name[0] != '\0') {
            velri_tensor sg =
                velri_block_linear(mb, x, prefix, spec->shared_gate_name, spec->dtype, 1U, false);
            sg = velri_b_activation_inplace(velri_mb_compute(mb), sg, VELRI_ACT_SIGMOID);
            velri_tensor sh3 = velri_b_reshape_2d_to_3d(velri_mb_graph(mb), shexp, 1U, d_model);
            velri_tensor sg3 = velri_b_reshape_2d_to_3d(velri_mb_graph(mb), sg, 1U, 1U);
            velri_tensor sh_gated3 =
                velri_b_axis_op(velri_mb_compute(mb), sh3, sg3, VELRI_AXIS_BCAST_MUL, 0U, 1.0f);
            shexp = velri_b_reshape_3d_to_2d(velri_mb_graph(mb), sh_gated3);
        }

        if (pushed_shared) {
            velri_mb_pop_scope(mb);
            pushed_shared = false;
        }

        out = velri_b_add_inplace(velri_mb_compute(mb), out, shexp);
    }

cleanup:
    if (pushed_shared) {
        velri_mb_pop_scope(mb);
    }
    if (pushed_routed) {
        velri_mb_pop_scope(mb);
    }
    if (pushed_scope) {
        velri_mb_pop_scope(mb);
    }
    return (velri_mb_status(mb) == VELRI_OK) ? out : VELRI_TENSOR_NONE;
}
