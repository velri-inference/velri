#include "models/layers.h"
#include "models/layers/hybrid_internal.h"
#include "config/placement_scopes.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

velri_tensor velri_layer_embedding(velri_model_builder *b, const velri_model_params *p,
                                   const char *token_weight, const char *pos_weight) {
    if (velri_mb_status(b) != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!p) {
        velri_mb_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    if (pos_weight != nullptr && p->max_ctx > p->max_position_embeddings) {
        velri_mb_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    const velri_embedding_spec spec = {
        .scope = VELRI_SCOPE_INPUT_LAYER,
        .token_weight = token_weight,
        .pos_weight = pos_weight,
        .vocab_size = p->vocab_size,
        .max_pos = p->max_position_embeddings,
        .dim = p->hidden_size,
        .max_seq_len = p->max_seq_len,
        .dtype = p->dtype == VELRI_DTYPE_I8 ? VELRI_DTYPE_F32 : p->dtype,
        .embed_scale = p->embed_scale,
    };
    return velri_block_embedding(b, &spec);
}

velri_tensor velri_layers_pre_norm_repeat(velri_model_builder *b, velri_tensor x,
                                          const velri_model_params *p,
                                          const velri_pre_norm_layer_desc *desc, bool last_row_only) {
    if (velri_mb_status(b) != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!p || !desc || p->num_hidden_layers == 0U) {
        velri_mb_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    if (desc->has_rope && p->latent_kv) {
        velri_mb_set_error(b, VELRI_ERR_UNSUPPORTED);
        return VELRI_TENSOR_NONE;
    }

    const float attn_scale = (p->query_pre_attn_scalar > 0.0f)
                                 ? (1.0f / sqrtf(p->query_pre_attn_scalar))
                                 : 0.0f;
    velri_layer_spec spec = {
        .scope = VELRI_SCOPE_HIDDEN_LAYERS,
        .attn_scope = VELRI_SCOPE_KEY_ATTENTION,
        .mlp_scope = VELRI_SCOPE_KEY_DENSE_MLP,
        .norm1_name = desc->norm1,
        .norm2_name = desc->norm2,
        .post_attn_norm_name = desc->post_attn_norm,
        .post_mlp_norm_name = desc->post_mlp_norm,
        .norm = {
            .kind = desc->norm_kind,
            .eps = p->norm_eps,
            .has_bias = desc->norm_bias,
            .rms_unit_offset = desc->rms_unit_offset,
        },
        .attn = {
            .scope = nullptr,
            .kv_cache_scope = VELRI_SCOPE_KEY_KV_CACHE,
            .state_prefix = desc->state_prefix,
            .qkv_name = desc->qkv,
            .q_name = desc->q_proj,
            .k_name = desc->k_proj,
            .v_name = desc->v_proj,
            .o_name = desc->o_proj,
            .n_heads = p->num_attention_heads,
            .n_kv_heads = p->num_key_value_heads,
            .head_dim = p->head_dim,
            .max_ctx = p->max_ctx,
            .kv_cache_capacity = p->kv_cache_capacity,
            .sliding_window = p->sliding_window,
            .kv_ring_step_tokens = p->kv_ring_step_tokens,
            .scale = attn_scale,
            .causal = true,
            .fused_qkv = desc->fused_qkv,
            .qkv_bias = desc->qkv_bias,
            .o_bias = desc->o_bias,
            .latent_kv = p->latent_kv,
            .f16_kv = p->f16_kv,
            .rope = {
                .enabled = desc->has_rope,
                .freq_mode = p->rope_freq_mode,
                .rotary_dim = p->rotary_dim,
                .mode = p->rope_mode,
                .cos_name = VELRI_WEIGHT_ROPE_COS,
                .sin_name = VELRI_WEIGHT_ROPE_SIN,
            },
            .dtype = p->dtype,
            .q_norm_name = desc->q_norm,
            .k_norm_name = desc->k_norm,
            .qk_norm = {
                .kind = VELRI_NORM_RMS,
                .eps = p->norm_eps,
                .has_bias = false,
                .rms_unit_offset = desc->rms_unit_offset,
            },
        },
        .mlp = {
            .scope = nullptr,
            .gate_name = desc->gate_proj,
            .up_name = desc->up_proj,
            .down_name = desc->down_proj,
            .intermediate_size = p->intermediate_size,
            .act = p->hidden_act,
            .clamp_limit = desc->mlp_clamp,
            .is_gated = desc->mlp_gated,
            .has_bias = desc->mlp_bias,
            .dtype = p->dtype,
        },
    };

    const bool has_local_rope = (p->rope_local_theta > 0.0f && p->rope_local_theta != p->rope_theta);
    for (uint32_t i = 0U; i < p->num_hidden_layers; ++i) {
        const bool is_global =
            (p->sliding_window_pattern > 0U) && (((i + 1U) % p->sliding_window_pattern) == 0U);
        spec.attn.sliding_window = is_global ? 0U : p->sliding_window;
        if (desc->has_rope) {
            const bool use_local = has_local_rope && !is_global && spec.attn.sliding_window > 0U;
            spec.attn.rope.cos_name = use_local ? VELRI_WEIGHT_ROPE_LOCAL_COS : VELRI_WEIGHT_ROPE_COS;
            spec.attn.rope.sin_name = use_local ? VELRI_WEIGHT_ROPE_LOCAL_SIN : VELRI_WEIGHT_ROPE_SIN;
        }
        spec.last_row_only = last_row_only && !p->full_seq_logits &&
                             i + 1U == p->num_hidden_layers && p->max_seq_len > 1U;
        x = velri_layer_pre_norm(b, x, desc->prefix, i, &spec);
        if (velri_mb_status(b) != VELRI_OK) {
            return VELRI_TENSOR_NONE;
        }
    }
    return (velri_mb_status(b) == VELRI_OK) ? x : VELRI_TENSOR_NONE;
}

static bool find_ple_ordinal(const velri_model_desc *d, uint32_t layer_idx, uint32_t *out_ord) {
    for (uint32_t j = 0U; j < d->ple_num_layers; ++j) {
        if (d->ple_layer_ids[j] == layer_idx + 1U) {
            *out_ord = j;
            return true;
        }
    }
    return false;
}

velri_tensor velri_hybrid_layer_begin(velri_model_builder *b, velri_tensor x, uint32_t layer_idx,
                                      const velri_model_params *p,
                                      const velri_hybrid_layer_desc *cfg,
                                      char lpfx[VELRI_MANIFEST_NAME_MAX], velri_tensor *out_res,
                                      velri_tensor *out_inj) {
    const velri_model_desc *d = p->desc;
    const uint32_t hc_count = (d->hc_count > 1U) ? d->hc_count : 1U;
    const bool use_hc = (hc_count > 1U);
    const char *pfx = cfg->prefix ? cfg->prefix : "model.layers";

    int n = snprintf(lpfx, VELRI_MANIFEST_NAME_MAX, "%s.%u", pfx, layer_idx);
    if (n < 0 || (size_t)n >= VELRI_MANIFEST_NAME_MAX) {
        velri_mb_set_error(b, VELRI_ERR_OVERFLOW);
        return VELRI_TENSOR_NONE;
    }

    /* Optional PLE injection (top-level `ple` / `ple/table` scope, BEFORE token mixer HC). */
    uint32_t ple_ord = 0U;
    if (find_ple_ordinal(d, layer_idx, &ple_ord)) {
        velri_ple_hash_plan hp;
        velri_status hst = velri_ple_build_hash_plan(d, ple_ord, &hp);
        if (hst != VELRI_OK) {
            velri_mb_set_error(b, hst);
            return VELRI_TENSOR_NONE;
        }
        const char *ple_mod = cfg->ple_module ? cfg->ple_module : "ple";
        const velri_ple_spec ple_spec = {
            .scope = VELRI_SCOPE_PLE,
            .table_scope = VELRI_SCOPE_KEY_TABLE,
            .module_name = ple_mod,
            .table_name = hp.table_name,
            .state_prefix = ple_mod,
            .ple_layer_index = ple_ord,
            .hc_count = hc_count,
            .hidden_size = p->hidden_size,
            .ple_embed_dim = d->ple_embed_dim,
            .n_heads = hp.n_heads,
            .table_vocab_size = hp.padded_vocab_size,
            .conv_kernel_size = d->ple_conv_kernel_size ? d->ple_conv_kernel_size : 4U,
            .conv_dilation = d->ngram_size ? d->ngram_size : 3U,
            .max_seq_len = p->max_seq_len,
            .norm_eps = p->norm_eps,
            .dtype = p->dtype,
        };
        x = velri_block_ple(b, x, lpfx, &ple_spec);
        if (velri_mb_status(b) != VELRI_OK) {
            return VELRI_TENSOR_NONE;
        }
    }

    velri_mb_push_scope(b, VELRI_SCOPE_HIDDEN_LAYERS);
    velri_mb_push_layer(b, (int32_t)layer_idx);
    *out_res = x;
    *out_inj = VELRI_TENSOR_NONE;

    if (use_hc) {
        const velri_hc_spec hc_spec = {
            .scope = nullptr,
            .hc_count = hc_count,
            .hc_lowrank = d->hc_lowrank,
            .eps = p->norm_eps,
            .dtype = p->dtype,
            .has_inject = true,
        };
        const char *hc_name = cfg->attn_hc_name ? cfg->attn_hc_name : "attn_hyper_connection";
        return velri_block_hc_mix(b, x, lpfx, hc_name, &hc_spec, out_inj);
    }
    const velri_norm_spec norm = {
        .kind = VELRI_NORM_RMS,
        .eps = p->norm_eps,
        .has_bias = false,
        .rms_unit_offset = d->rms_unit_offset,
    };
    return velri_block_norm(b, x, lpfx, cfg->norm1 ? cfg->norm1 : "input_layernorm", &norm);
}

velri_tensor velri_hybrid_layer_end(velri_model_builder *b, velri_tensor res, velri_tensor tok_out,
                                    velri_tensor tok_inj, const char *lpfx,
                                    const velri_model_params *p,
                                    const velri_hybrid_layer_desc *cfg) {
    const velri_model_desc *d = p->desc;
    const uint32_t hc_count = (d->hc_count > 1U) ? d->hc_count : 1U;
    const bool use_hc = (hc_count > 1U);

    velri_tensor x = use_hc ? velri_block_hc_combine(b, res, tok_out, tok_inj, hc_count)
                            : velri_b_add_inplace(velri_mb_compute(b), res, tok_out);

    /* Optionally slice [T, ...] -> [1, ...] after token mixer once all caches/states are updated. */
    if (cfg->last_row_only && x.dims[0] > 1U) {
        x = velri_b_copy_last_row(velri_mb_graph(b), x);
    }

    velri_tensor mlp_inj = VELRI_TENSOR_NONE;
    velri_tensor mlp_in = VELRI_TENSOR_NONE;
    if (use_hc) {
        const velri_hc_spec hc_spec = {
            .scope = nullptr,
            .hc_count = hc_count,
            .hc_lowrank = d->hc_lowrank,
            .eps = p->norm_eps,
            .dtype = p->dtype,
            .has_inject = true,
        };
        const char *hc_name = cfg->mlp_hc_name ? cfg->mlp_hc_name : "mlp_hyper_connection";
        mlp_in = velri_block_hc_mix(b, x, lpfx, hc_name, &hc_spec, &mlp_inj);
    } else {
        const velri_norm_spec norm = {
            .kind = VELRI_NORM_RMS,
            .eps = p->norm_eps,
            .has_bias = false,
            .rms_unit_offset = d->rms_unit_offset,
        };
        mlp_in = velri_block_norm(b, x, lpfx, cfg->norm2 ? cfg->norm2 : "post_attention_layernorm",
                                  &norm);
    }

    velri_tensor mlp_out = VELRI_TENSOR_NONE;
    if (d->num_experts > 0U) {
        const velri_moe_spec moe_spec = {
            .scope = VELRI_SCOPE_KEY_MOE,
            .routed_scope = VELRI_SCOPE_KEY_ROUTED_EXP,
            .shared_scope = VELRI_SCOPE_KEY_SHARED_EXP,
            .router_name = cfg->moe_router ? cfg->moe_router : "mlp.gate",
            .experts_prefix = cfg->moe_experts ? cfg->moe_experts : "mlp.experts",
            .shared_prefix = cfg->moe_shared ? cfg->moe_shared : "mlp.shared_expert",
            .shared_gate_name = d->has_shared_expert_gate
                                    ? (cfg->moe_shared_gate ? cfg->moe_shared_gate
                                                            : "mlp.shared_expert_gate")
                                    : nullptr,
            .num_experts = d->num_experts,
            .num_experts_per_tok = d->num_experts_per_tok,
            .moe_intermediate_size = d->moe_intermediate_size,
            .shared_intermediate_size = d->shared_expert_intermediate_size,
            .act = p->hidden_act,
            .norm_topk_prob = d->norm_topk_prob,
            .dtype = p->dtype,
        };
        mlp_out = velri_block_moe(b, mlp_in, lpfx, &moe_spec);
    } else {
        const velri_mlp_spec mlp_spec = {
            .scope = VELRI_SCOPE_KEY_DENSE_MLP,
            .gate_name = cfg->mlp_gate ? cfg->mlp_gate : "mlp.gate_proj",
            .up_name = cfg->mlp_up ? cfg->mlp_up : "mlp.up_proj",
            .down_name = cfg->mlp_down ? cfg->mlp_down : "mlp.down_proj",
            .intermediate_size = p->intermediate_size,
            .act = p->hidden_act,
            .clamp_limit = p->mlp_clamp,
            .is_gated = true,
            .has_bias = p->mlp_bias,
            .dtype = p->dtype,
        };
        mlp_out = velri_block_mlp(b, mlp_in, lpfx, &mlp_spec);
    }

    x = use_hc ? velri_block_hc_combine(b, x, mlp_out, mlp_inj, hc_count)
               : velri_b_add_inplace(velri_mb_compute(b), x, mlp_out);

    velri_mb_pop_layer(b);
    velri_mb_pop_scope(b);
    return (velri_mb_status(b) == VELRI_OK) ? x : VELRI_TENSOR_NONE;
}

velri_tensor velri_layer_lm_head(velri_model_builder *b, velri_tensor x, const velri_model_params *p,
                                 const velri_lm_head_desc *desc) {
    if (velri_mb_status(b) != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!p || !desc) {
        velri_mb_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    const velri_lm_head_spec spec = {
        .scope = VELRI_SCOPE_LM_HEAD,
        .norm_name = desc->norm_name,
        .norm = {
            .kind = desc->norm_kind,
            .eps = p->norm_eps,
            .has_bias = desc->norm_bias,
            .rms_unit_offset = desc->rms_unit_offset,
        },
        .weight_name = desc->weight_name,
        .tie_to = p->tie_word_embeddings ? desc->tie_to_if_tied : nullptr,
        .vocab_size = p->vocab_size,
        .dim = p->hidden_size,
        .dtype = p->tie_word_embeddings && p->dtype == VELRI_DTYPE_I8 ? VELRI_DTYPE_F32 : p->dtype,
        .full_seq_logits = desc->full_seq_logits || p->full_seq_logits,
        .has_bias = desc->has_bias,
    };
    return velri_block_lm_head(b, x, &spec);
}

static velri_status compute_rope_inv_freq(uint32_t max_ctx, uint32_t rotary_dim, float theta,
                                          const velri_rope_scaling_cfg *scaling, double *inv_freq,
                                          double *out_attn_factor) {
    if (max_ctx == 0U || rotary_dim == 0U || (rotary_dim & 1U) != 0U || !inv_freq ||
        !out_attn_factor) {
        return VELRI_ERR_INVALID;
    }
    if (theta != 0.0f && (!(theta > 0.0f) || !isfinite(theta))) {
        return VELRI_ERR_INVALID;
    }
    uint32_t sc_type = scaling ? scaling->type : 0U;
    double sc_factor = scaling ? (double)scaling->factor : 1.0;
    double sc_low = (scaling && scaling->low_freq_factor > 0.0f) ? (double)scaling->low_freq_factor
                                                                  : 1.0;
    double sc_high = (scaling && scaling->high_freq_factor > 0.0f) ? (double)scaling->high_freq_factor
                                                                    : 4.0;
    double sc_orig = scaling ? (double)scaling->original_max_pos : 0.0;
    double yarn_bfast = (scaling && scaling->yarn_beta_fast > 0.0f) ? (double)scaling->yarn_beta_fast
                                                                     : 32.0;
    double yarn_bslow = (scaling && scaling->yarn_beta_slow > 0.0f) ? (double)scaling->yarn_beta_slow
                                                                     : 1.0;
    double yarn_mscale = (scaling && scaling->yarn_mscale > 0.0f) ? (double)scaling->yarn_mscale
                                                                   : 0.0;
    if (sc_type != 0U) {
        if (!isfinite(sc_factor) || sc_factor <= 0.0) {
            return VELRI_ERR_INVALID;
        }
        if (sc_type == 2U) {
            if (!isfinite(sc_low) || !isfinite(sc_high) || sc_low <= 0.0 || sc_high <= sc_low ||
                sc_orig <= 0.0) {
                return VELRI_ERR_INVALID;
            }
        } else if (sc_type == 3U) {
            if (!isfinite(yarn_bfast) || !isfinite(yarn_bslow) || yarn_bslow <= 0.0 ||
                yarn_bfast <= yarn_bslow) {
                return VELRI_ERR_INVALID;
            }
        } else if (sc_type != 1U && sc_type != 4U) {
            return VELRI_ERR_UNSUPPORTED;
        }
    }

    double base = (theta == 0.0f) ? 10000.0 : (double)theta;
    uint32_t half = rotary_dim / 2U;
    const double two_pi = 6.283185307179586476925286766559;
    const double low_wavelen = (sc_type == 2U) ? (sc_orig / sc_low) : 0.0;
    const double high_wavelen = (sc_type == 2U) ? (sc_orig / sc_high) : 0.0;
    double eff_base = base;
    if (sc_type == 4U && rotary_dim > 2U) {
        double orig_d = (sc_orig > 0.0) ? sc_orig : (double)max_ctx;
        double ntk_scale = ((double)max_ctx > orig_d)
                               ? (sc_factor * (double)max_ctx / orig_d - (sc_factor - 1.0))
                               : sc_factor;
        if (ntk_scale > 1.0) {
            eff_base = base * pow(ntk_scale, (double)rotary_dim / (double)(rotary_dim - 2U));
        }
    }
    double yarn_low_dim = 0.0, yarn_high_dim = 0.0, attn_factor = 1.0;
    if (sc_type == 3U) {
        double orig_d = (sc_orig > 0.0) ? sc_orig : (double)max_ctx;
        double log_base = log(base);
        yarn_low_dim = floor((double)rotary_dim * log(orig_d / (yarn_bfast * two_pi)) / (2.0 * log_base));
        yarn_high_dim = ceil((double)rotary_dim * log(orig_d / (yarn_bslow * two_pi)) / (2.0 * log_base));
        if (yarn_low_dim < 0.0) yarn_low_dim = 0.0;
        if (yarn_high_dim > (double)(half - 1U)) yarn_high_dim = (double)(half - 1U);
        if (yarn_mscale > 0.0) {
            attn_factor = yarn_mscale;
        } else if (sc_factor > 1.0) {
            attn_factor = 0.1 * log(sc_factor) + 1.0;
        }
    }
    for (uint32_t i = 0U; i < half; ++i) {
        double f = pow(eff_base, -2.0 * (double)i / (double)rotary_dim);
        if (sc_type == 1U) {
            f /= sc_factor;
        } else if (sc_type == 2U) {
            double wavelen = two_pi / f;
            if (wavelen > low_wavelen) {
                f /= sc_factor;
            } else if (wavelen >= high_wavelen) {
                double smooth = (sc_orig / wavelen - sc_low) / (sc_high - sc_low);
                f = (1.0 - smooth) * (f / sc_factor) + smooth * f;
            }
        } else if (sc_type == 3U) {
            double span = yarn_high_dim - yarn_low_dim;
            if (span < 1e-3) span = 1e-3;
            double ramp = ((double)i - yarn_low_dim) / span;
            if (ramp < 0.0) ramp = 0.0;
            if (ramp > 1.0) ramp = 1.0;
            f = (f / sc_factor) * ramp + f * (1.0 - ramp);
        }
        inv_freq[i] = f;
    }
    *out_attn_factor = attn_factor;
    return VELRI_OK;
}

velri_status velri_fill_rope_freqs_ex(float *freq_out, float *meta_out, uint32_t max_ctx,
                                      uint32_t rotary_dim, float theta,
                                      const velri_rope_scaling_cfg *scaling, uint32_t pos_shift) {
    if (!freq_out || !meta_out || max_ctx == 0U || rotary_dim == 0U || (rotary_dim & 1U) != 0U) {
        return VELRI_ERR_INVALID;
    }
    const uint32_t half = rotary_dim / 2U;
    double stack_inv[256];
    double *inv_freq = stack_inv;
    if (half > (uint32_t)(sizeof(stack_inv) / sizeof(stack_inv[0]))) {
        inv_freq = (double *)malloc((size_t)half * sizeof(double));
        if (!inv_freq) return VELRI_ERR_NOMEM;
    }
    double attn_factor = 1.0;
    velri_status st =
        compute_rope_inv_freq(max_ctx, rotary_dim, theta, scaling, inv_freq, &attn_factor);
    if (st == VELRI_OK) {
        const double inv_two_pi = 1.0 / 6.283185307179586476925286766559;
        for (uint32_t i = 0U; i < half; ++i) {
            double turns = inv_freq[i] * inv_two_pi;
            float tf = (float)turns;
            uint32_t bits = 0U;
            memcpy(&bits, &tf, sizeof(bits));
            bits &= 0xFFFFF000U;
            float hi = 0.0f;
            memcpy(&hi, &bits, sizeof(hi));
            float lo = (float)(turns - (double)hi);
            freq_out[i] = hi;
            freq_out[(size_t)half + i] = lo;
        }
        meta_out[0] = (float)attn_factor;
        meta_out[1] = (float)pos_shift;
    }
    if (inv_freq != stack_inv) free(inv_freq);
    return st;
}

velri_status velri_fill_rope_tables_ex(float *cos_out, float *sin_out, uint32_t max_ctx,
                                       uint32_t rotary_dim, float theta,
                                       const velri_rope_scaling_cfg *scaling) {
    if (!cos_out || !sin_out || max_ctx == 0U || rotary_dim == 0U || (rotary_dim & 1U) != 0U) {
        return VELRI_ERR_INVALID;
    }
    uint32_t half = rotary_dim / 2U;
    if ((size_t)max_ctx > SIZE_MAX / (size_t)half) {
        return VELRI_ERR_OVERFLOW;
    }
    double stack_inv[256];
    double *inv_freq = stack_inv;
    if (half > (uint32_t)(sizeof(stack_inv) / sizeof(stack_inv[0]))) {
        inv_freq = (double *)malloc((size_t)half * sizeof(double));
        if (!inv_freq) return VELRI_ERR_NOMEM;
    }
    double attn_factor = 1.0;
    velri_status st =
        compute_rope_inv_freq(max_ctx, rotary_dim, theta, scaling, inv_freq, &attn_factor);
    if (st == VELRI_OK) {
        for (uint32_t pos = 0U; pos < max_ctx; ++pos) {
            size_t row = (size_t)pos * (size_t)half;
            double dpos = (double)pos;
            for (uint32_t i = 0U; i < half; ++i) {
                double angle = dpos * inv_freq[i];
                cos_out[row + i] = (float)(cos(angle) * attn_factor);
                sin_out[row + i] = (float)(sin(angle) * attn_factor);
            }
        }
    }
    if (inv_freq != stack_inv) {
        free(inv_freq);
    }
    return st;
}

velri_status velri_fill_rope_tables(float *cos_out, float *sin_out, uint32_t max_ctx,
                                    uint32_t rotary_dim, float theta) {
    return velri_fill_rope_tables_ex(cos_out, sin_out, max_ctx, rotary_dim, theta, nullptr);
}

/* ---- N-gram PLE Prime Table & SplitMix64 Host Hash ---- */

static uint64_t ple_splitmix64(uint64_t x) {
    x += UINT64_C(0x9E3779B97F4A7C15);
    x = (x ^ (x >> 30U)) * UINT64_C(0xBF58476D1CE4E5B9);
    x = (x ^ (x >> 27U)) * UINT64_C(0x94D049BB133111EB);
    return x ^ (x >> 31U);
}

static bool ple_is_prime(uint64_t v) {
    if (v < 2ULL) {
        return false;
    }
    if ((v & 1ULL) == 0ULL) {
        return v == 2ULL;
    }
    for (uint64_t d = 3ULL; d <= v / d; d += 2ULL) {
        if ((v % d) == 0ULL) {
            return false;
        }
    }
    return true;
}

static uint64_t ple_find_nth_prime_after(uint64_t start, uint32_t count) {
    uint64_t p = start;
    for (uint32_t i = 0U; i < count; ++i) {
        p++;
        while (!ple_is_prime(p)) {
            p++;
        }
    }
    return p;
}

velri_status velri_ple_build_hash_plan(const velri_model_desc *desc, uint32_t ple_layer_index,
                                       velri_ple_hash_plan *out) {
    if (!desc || !out) {
        return VELRI_ERR_INVALID;
    }
    const uint32_t ngram_size = desc->ngram_size;
    const uint32_t heads_per = desc->heads_per_ngram;
    if (ngram_size < 2U || ngram_size > VELRI_MAX_NGRAM_SIZE || heads_per == 0U ||
        desc->vocab_size == 0U || desc->ngram_vocab_size_base == 0U) {
        return VELRI_ERR_INVALID;
    }
    const uint32_t n_heads = (ngram_size - 1U) * heads_per;
    if (n_heads == 0U || n_heads > VELRI_MAX_PLE_HEADS) {
        return VELRI_ERR_INVALID;
    }

    velri_ple_hash_plan plan = {
        .ngram_size = ngram_size,
        .heads_per_ngram = heads_per,
        .n_heads = n_heads,
        .eos_token_id = desc->eos_token_id,
    };

    if (ple_layer_index >= desc->ple_num_layers || ple_layer_index >= VELRI_MAX_PLE_LAYERS ||
        !desc->ple_layer_ids[ple_layer_index] ||
        desc->ple_layer_ids[ple_layer_index] > desc->num_hidden_layers) {
        return VELRI_ERR_INVALID;
    }
    int n = snprintf(plan.table_name, sizeof(plan.table_name),
                     "model.layers.%u.ple.ple_embedding.ngram_embedding.weight",
                     desc->ple_layer_ids[ple_layer_index] - 1U);
    if (n <= 0 || (size_t)n >= sizeof(plan.table_name)) return VELRI_ERR_OVERFLOW;

    const uint64_t max_long = (UINT64_C(1) << 63U) - 1ULL;
    const uint64_t mult_max = max_long / (uint64_t)desc->vocab_size;
    const uint64_t half_bound = (mult_max / 2ULL) > 1ULL ? (mult_max / 2ULL) : 1ULL;
    const uint64_t base_seed =
        (uint64_t)desc->ple_seed + UINT64_C(10007) * (uint64_t)ple_layer_index;
    for (uint32_t idx = 0U; idx < ngram_size; ++idx) {
        uint64_t val = base_seed + UINT64_C(0x9E3779B97F4A7C15) * (uint64_t)(idx + 1U);
        plan.multipliers[idx] = 2ULL * (ple_splitmix64(val) % half_bound) + 1ULL;
    }

    uint64_t total_vocab = 0ULL;
    const uint64_t start_prime_base = (uint64_t)desc->ngram_vocab_size_base - 1ULL;
    for (uint32_t h = 0U; h < n_heads; ++h) {
        uint32_t global_h = ple_layer_index * n_heads + h;
        uint64_t sz = ple_find_nth_prime_after(start_prime_base, global_h + 1U);
        if (sz > (uint64_t)UINT32_MAX || total_vocab > (uint64_t)UINT32_MAX - sz) {
            return VELRI_ERR_OVERFLOW;
        }
        plan.vocab_sizes[h] = sz;
        plan.offsets[h] = total_vocab;
        total_vocab += sz;
    }

    uint64_t div = desc->make_ngram_vocab_size_divisible_by
                       ? (uint64_t)desc->make_ngram_vocab_size_divisible_by
                       : 1ULL;
    uint64_t padded = ((total_vocab + div - 1ULL) / div) * div;
    if (padded == 0ULL || padded > (uint64_t)INT32_MAX) {
        return VELRI_ERR_OVERFLOW;
    }
    plan.padded_vocab_size = (uint32_t)padded;
    *out = plan;
    return VELRI_OK;
}

velri_status velri_ple_buffer_name(const velri_ple_hash_plan *plan, unsigned index,
                                    char name[VELRI_MANIFEST_NAME_MAX]) {
    static const char *const suffixes[] = {"layer_multipliers", "ngram_heads_offsets",
                                          "ngram_heads_vocab_sizes"};
    if (index >= VELRI_PLE_BUFFER_COUNT) return VELRI_ERR_INVALID;
    const char *suffix = strstr(plan->table_name, "ngram_embedding.weight");
    if (!suffix) return VELRI_ERR_INVALID;
    int n = snprintf(name, VELRI_MANIFEST_NAME_MAX, "%.*s%s", (int)(suffix - plan->table_name),
                     plan->table_name, suffixes[index]);
    return n > 0 && n < VELRI_MANIFEST_NAME_MAX ? VELRI_OK : VELRI_ERR_OVERFLOW;
}

velri_status velri_ple_apply_buffers(velri_ple_hash_plan *plan, const velri_ple_buffer *buffers,
                                     size_t table_rows) {
    const velri_ple_buffer m = buffers[VELRI_PLE_MULTIPLIERS];
    const velri_ple_buffer o = buffers[VELRI_PLE_OFFSETS];
    const velri_ple_buffer v = buffers[VELRI_PLE_VOCABS];
    if (!m.data || !o.data || !v.data || m.count != plan->ngram_size ||
        o.count != plan->n_heads || v.count != plan->n_heads) return VELRI_ERR_INVALID;
    if (!table_rows || table_rows > plan->padded_vocab_size) table_rows = plan->padded_vocab_size;
    for (size_t i = 0; i < v.count; ++i) {
        if (!v.data[i] || v.data[i] > INT32_MAX || o.data[i] > INT32_MAX ||
            o.data[i] > table_rows || v.data[i] > table_rows - o.data[i]) return VELRI_ERR_INVALID;
    }
    memcpy(plan->multipliers, m.data, m.count * sizeof(*m.data));
    memcpy(plan->offsets, o.data, o.count * sizeof(*o.data));
    memcpy(plan->vocab_sizes, v.data, v.count * sizeof(*v.data));
    plan->padded_vocab_size = (uint32_t)table_rows;
    return VELRI_OK;
}

void velri_ple_hash_chunk(const velri_ple_hash_plan *plan, const int32_t *committed_tokens,
                          uint32_t kv_pos, const int32_t *chunk_tokens, uint32_t num_tokens,
                          int32_t *out_row_ids, bool head_major, uint32_t head_stride) {
    if (!plan || !chunk_tokens || !out_row_ids || num_tokens == 0U) {
        return;
    }
    const uint32_t ngram_size = plan->ngram_size;
    const uint32_t heads_per = plan->heads_per_ngram;
    const uint32_t n_heads = plan->n_heads;
    const int32_t eos = plan->eos_token_id;
    uint64_t ctx[VELRI_MAX_NGRAM_SIZE];

    for (uint32_t i = 0U; i < num_tokens; ++i) {
        ctx[0] = (uint64_t)(uint32_t)chunk_tokens[i];
        bool cut = false;
        for (uint32_t s = 1U; s < ngram_size; ++s) {
            if (cut) {
                ctx[s] = (uint64_t)(uint32_t)eos;
                continue;
            }
            int32_t prev = eos;
            if (i >= s) {
                prev = chunk_tokens[i - s];
            } else {
                uint32_t back = s - i;
                if (committed_tokens && kv_pos >= back) {
                    prev = committed_tokens[kv_pos - back];
                } else {
                    cut = true;
                    ctx[s] = (uint64_t)(uint32_t)eos;
                    continue;
                }
            }
            if (prev == eos) {
                cut = true;
                ctx[s] = (uint64_t)(uint32_t)eos;
            } else {
                ctx[s] = (uint64_t)(uint32_t)prev;
            }
        }

        uint64_t mixed = ctx[0] * plan->multipliers[0];
        for (uint32_t n = 2U; n <= ngram_size; ++n) {
            mixed ^= ctx[n - 1U] * plan->multipliers[n - 1U];
            uint32_t base_h = (n - 2U) * heads_per;
            for (uint32_t g = 0U; g < heads_per; ++g) {
                uint32_t hi = base_h + g;
                int32_t row_id = (int32_t)((mixed % plan->vocab_sizes[hi]) + plan->offsets[hi]);
                if (head_major) {
                    out_row_ids[(size_t)hi * (size_t)head_stride + (size_t)i] = row_id;
                } else {
                    out_row_ids[(size_t)i * (size_t)n_heads + (size_t)hi] = row_id;
                }
            }
        }
    }
}
