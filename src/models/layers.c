#include "models/layers.h"
#include "config/placement_scopes.h"

#include <math.h>
#include <stdlib.h>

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

velri_status velri_fill_rope_tables_ex(float *cos_out, float *sin_out, uint32_t max_ctx,
                                       uint32_t rotary_dim, float theta,
                                       const velri_rope_scaling_cfg *scaling) {
    if (!cos_out || !sin_out || max_ctx == 0U || rotary_dim == 0U || (rotary_dim & 1U) != 0U) {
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
    if ((size_t)max_ctx > SIZE_MAX / (size_t)half) {
        return VELRI_ERR_OVERFLOW;
    }

    /* Hoist inv_freq[0..half-1] out of the position loop (O(rotary_dim) pow() calls instead of
     * O(max_ctx * rotary_dim), avoiding ~8.4M pow() calls at 128k context). */
    double stack_inv[256];
    double *inv_freq = stack_inv;
    if (half > (uint32_t)(sizeof(stack_inv) / sizeof(stack_inv[0]))) {
        inv_freq = (double *)malloc((size_t)half * sizeof(double));
        if (!inv_freq) {
            return VELRI_ERR_NOMEM;
        }
    }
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

    for (uint32_t pos = 0U; pos < max_ctx; ++pos) {
        size_t row = (size_t)pos * (size_t)half;
        double dpos = (double)pos;
        for (uint32_t i = 0U; i < half; ++i) {
            double angle = dpos * inv_freq[i];
            cos_out[row + i] = (float)(cos(angle) * attn_factor);
            sin_out[row + i] = (float)(sin(angle) * attn_factor);
        }
    }
    if (inv_freq != stack_inv) {
        free(inv_freq);
    }
    return VELRI_OK;
}

velri_status velri_fill_rope_tables(float *cos_out, float *sin_out, uint32_t max_ctx,
                                    uint32_t rotary_dim, float theta) {
    return velri_fill_rope_tables_ex(cos_out, sin_out, max_ctx, rotary_dim, theta, nullptr);
}
