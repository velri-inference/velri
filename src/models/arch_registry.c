#include "models/arch_registry.h"

#include "models.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

const velri_arch_ops *velri_arch_find(velri_arch arch) {
    for (size_t i = 0U; k_arch_table[i]; ++i) {
        if (k_arch_table[i]->arch == arch) {
            return k_arch_table[i];
        }
    }
    return nullptr;
}

const velri_arch_ops *velri_arch_find_by_hf_type(const char *model_type) {
    if (!model_type || !model_type[0]) {
        return nullptr;
    }
    for (size_t i = 0U; k_arch_table[i]; ++i) {
        const velri_arch_ops *ops = k_arch_table[i];
        if (ops->policy && ops->policy->hf_model_types) {
            for (size_t j = 0U; ops->policy->hf_model_types[j]; ++j) {
                if (strcmp(model_type, ops->policy->hf_model_types[j]) == 0) {
                    return ops;
                }
            }
        }
        if (ops->name && strcmp(model_type, ops->name) == 0) {
            return ops;
        }
    }
    return nullptr;
}

velri_rc velri_arch_from_name(const char *name, velri_arch *out_arch) {
    if (!name || !*name || !out_arch) {
        return VELRI_RC_ERR_INVALID;
    }
    for (size_t i = 0U; k_arch_table[i]; ++i) {
        const velri_arch_ops *ops = k_arch_table[i];
        if (strcmp(name, ops->name) == 0) {
            *out_arch = ops->arch;
            return VELRI_RC_OK;
        }
    }
    return VELRI_RC_ERR_NOT_FOUND;
}

const char *velri_arch_name(velri_arch arch) {
    const velri_arch_ops *ops = velri_arch_find(arch);
    return ops ? ops->name : nullptr;
}

void velri_arch_copy_hf_common(const velri_hf_config *raw, velri_model_desc *d) {
    d->vocab_size = raw->vocab_size;
    d->max_position_embeddings = raw->max_position_embeddings;
    d->hidden_size = raw->hidden_size;
    d->num_hidden_layers = raw->num_hidden_layers;
    d->num_attention_heads = raw->num_attention_heads;
    d->num_key_value_heads =
        raw->num_key_value_heads ? raw->num_key_value_heads : raw->num_attention_heads;
    d->head_dim = raw->head_dim
                      ? raw->head_dim
                      : (raw->num_attention_heads ? raw->hidden_size / raw->num_attention_heads : 0U);
    d->intermediate_size = raw->intermediate_size;
    d->sliding_window = raw->sliding_window;
    d->sliding_window_pattern = raw->sliding_window_pattern;
    d->mlp_clamp = raw->mlp_clamp;
    d->query_pre_attn_scalar = raw->query_pre_attn_scalar;
    d->attn_logit_softcap = raw->attn_logit_softcap;
    d->final_logit_softcap = raw->final_logit_softcap;
}

velri_rc velri_arch_copy_hf_hybrid(const velri_hf_config *raw, velri_model_desc *d, char *err_buf,
                                   size_t err_cap) {
    /* Hyper-Connections */
    d->hc_count = raw->hc_count;
    d->hc_lowrank = raw->hc_lowrank;

    /* Hybrid layer types (explicit list or periodic full_attention_interval) */
    d->full_attention_interval = raw->full_attention_interval;
    if (raw->num_layer_types > 0U) {
        uint32_t n = raw->num_layer_types;
        if (n > VELRI_MAX_LAYERS) {
            n = VELRI_MAX_LAYERS;
        }
        memcpy(d->layer_types, raw->layer_types, n);
    } else if (d->full_attention_interval > 0U && d->num_hidden_layers <= VELRI_MAX_LAYERS) {
        for (uint32_t i = 0U; i < d->num_hidden_layers; ++i) {
            bool is_full = (((i + 1U) % d->full_attention_interval) == 0U);
            d->layer_types[i] =
                is_full ? (uint8_t)VELRI_LAYER_FULL_ATTN : (uint8_t)VELRI_LAYER_LINEAR_ATTN;
        }
    }

    /* GatedDeltaNet linear attention */
    d->linear_conv_kernel_dim = raw->linear_conv_kernel_dim ? raw->linear_conv_kernel_dim : 4U;
    d->linear_key_head_dim = raw->linear_key_head_dim;
    d->linear_value_head_dim = raw->linear_value_head_dim;
    d->linear_num_key_heads = raw->linear_num_key_heads;
    d->linear_num_value_heads = raw->linear_num_value_heads;
    if (raw->output_gate_type[0] != '\0') {
        if (strcmp(raw->output_gate_type, "sigmoid") == 0) {
            d->linear_output_gate_sigmoid = true;
        } else if (strcmp(raw->output_gate_type, "silu") == 0) {
            d->linear_output_gate_sigmoid = false;
        } else {
            if (err_buf && err_cap > 0U) {
                snprintf(err_buf, err_cap, "unsupported output_gate_type '%s'",
                         raw->output_gate_type);
            }
            return VELRI_RC_ERR_UNSUPPORTED;
        }
    } else {
        d->linear_output_gate_sigmoid = false;
    }

    /* Mixture-of-Experts (num_experts == 0 => dense MLP) */
    d->num_experts = raw->num_experts;
    d->num_experts_per_tok = raw->num_experts_per_tok;
    d->moe_intermediate_size = raw->moe_intermediate_size;
    d->shared_expert_intermediate_size = raw->shared_expert_intermediate_size;
    d->norm_topk_prob = raw->has_norm_topk_prob ? raw->norm_topk_prob : true;
    d->has_shared_expert_gate = (d->shared_expert_intermediate_size > 0U);

    /* QSA Sparse Attention Indexer */
    d->indexer_n_heads = raw->indexer_n_heads;
    d->indexer_kv_heads = raw->indexer_kv_heads;
    d->indexer_head_dim = raw->indexer_head_dim;
    d->indexer_budget = raw->indexer_budget;
    d->indexer_compress_ratio = raw->indexer_compress_ratio;

    /* Optional N-gram PLE */
    d->ple_num_layers = raw->ple_num_layers;
    if (d->ple_num_layers > VELRI_MAX_PLE_LAYERS) {
        d->ple_num_layers = VELRI_MAX_PLE_LAYERS;
    }
    for (uint32_t i = 0U; i < d->ple_num_layers; ++i) {
        d->ple_layer_ids[i] = raw->ple_layer_ids[i];
    }
    d->ple_embed_dim = raw->ple_embed_dim;
    d->ple_conv_kernel_size = raw->ple_conv_kernel_size ? raw->ple_conv_kernel_size : 4U;
    d->ngram_size = raw->ngram_size ? raw->ngram_size : 3U;
    d->heads_per_ngram = raw->heads_per_ngram;
    d->ngram_vocab_size_base = raw->ngram_vocab_size_base;
    d->make_ngram_vocab_size_divisible_by =
        raw->make_ngram_vocab_size_divisible_by ? raw->make_ngram_vocab_size_divisible_by : 128U;
    d->ple_seed = raw->has_ple_seed ? raw->ple_seed : 1234U;
    d->eos_token_id = raw->has_eos_token_id ? raw->eos_token_id : 0;
    return VELRI_RC_OK;
}

velri_status velri_arch_build_rms_pre_norm_graph(velri_model_builder *b, const velri_model_params *p,
                                                 bool force_rms_unit_offset) {
    if (!p) {
        velri_mb_set_error(b, VELRI_ERR_INVALID);
        return velri_mb_status(b);
    }
    const bool rms_unit = force_rms_unit_offset || p->rms_unit_offset;
    const velri_pre_norm_layer_desc layer_desc = {
        .norm_kind = VELRI_NORM_RMS,
        .norm_bias = false,
        .rms_unit_offset = rms_unit,
        .has_rope = true,
        .fused_qkv = p->fused_qkv,
        .qkv_bias = p->qkv_bias,
        .o_bias = p->o_bias,
        .mlp_gated = true,
        .mlp_bias = p->mlp_bias,
        .mlp_clamp = p->mlp_clamp,
        .prefix = "model.layers",
        .state_prefix = "self_attn",
        .norm1 = "input_layernorm",
        .norm2 = p->post_layer_norms ? "pre_feedforward_layernorm" : "post_attention_layernorm",
        .post_attn_norm = p->post_layer_norms ? "post_attention_layernorm" : nullptr,
        .post_mlp_norm = p->post_layer_norms ? "post_feedforward_layernorm" : nullptr,
        .q_norm = p->qk_norm ? "self_attn.q_norm" : nullptr,
        .k_norm = p->qk_norm ? "self_attn.k_norm" : nullptr,
        .qkv = p->fused_qkv ? "self_attn.qkv_proj" : nullptr,
        .q_proj = "self_attn.q_proj",
        .k_proj = "self_attn.k_proj",
        .v_proj = "self_attn.v_proj",
        .o_proj = "self_attn.o_proj",
        .gate_proj = "mlp.gate_proj",
        .up_proj = "mlp.up_proj",
        .down_proj = "mlp.down_proj",
    };
    const velri_lm_head_desc lm = {
        .norm_name = "model.norm",
        .norm_kind = VELRI_NORM_RMS,
        .norm_bias = false,
        .rms_unit_offset = rms_unit,
        .weight_name = "lm_head.weight",
        .tie_to_if_tied = "model.embed_tokens.weight",
    };
    velri_tensor x = velri_layer_embedding(b, p, "model.embed_tokens.weight", nullptr);
    x = velri_layers_pre_norm_repeat(b, x, p, &layer_desc, !lm.full_seq_logits);
    (void)velri_layer_lm_head(b, x, p, &lm);
    return velri_mb_status(b);
}

void velri_arch_detect_rms_pre_norm_tensors(const velri_hf_config *raw,
                                            velri_arch_has_tensor_fn has_tensor,
                                            const void *tensor_ctx, velri_model_desc *io_desc) {
    if (!has_tensor || !io_desc) {
        return;
    }
    if ((!raw || !raw->has_qk_norm) && !io_desc->qk_norm &&
        has_tensor(tensor_ctx, "model.layers.0.self_attn.q_norm.weight")) {
        io_desc->qk_norm = true;
    }
    if (!io_desc->fused_qkv &&
        has_tensor(tensor_ctx, "model.layers.0.self_attn.qkv_proj.weight")) {
        io_desc->fused_qkv = true;
    }
}

velri_rc velri_arch_parse_hf_activation(const char *hidden_act, velri_activation def_act,
                                        velri_activation *out, char *err_buf, size_t err_cap) {
    if (!out) {
        return VELRI_RC_ERR_INVALID;
    }
    if (!hidden_act || hidden_act[0] == '\0') {
        *out = def_act;
        return VELRI_RC_OK;
    }
    if (strcmp(hidden_act, "silu") == 0 || strcmp(hidden_act, "swish") == 0) {
        *out = VELRI_ACTIVATION_SILU;
    } else if (strcmp(hidden_act, "gelu_pytorch_tanh") == 0 || strcmp(hidden_act, "gelu_new") == 0 ||
               strcmp(hidden_act, "gelu_fast") == 0) {
        *out = VELRI_ACTIVATION_GELU_TANH;
    } else if (strcmp(hidden_act, "gelu") == 0) {
        *out = VELRI_ACTIVATION_GELU_EXACT;
    } else if (strcmp(hidden_act, "relu") == 0) {
        *out = VELRI_ACTIVATION_RELU;
    } else if (strcmp(hidden_act, "relu2") == 0) {
        *out = VELRI_ACTIVATION_RELU2;
    } else {
        if (err_buf && err_cap > 0U) {
            snprintf(err_buf, err_cap, "unsupported hidden_act '%s'", hidden_act);
        }
        return VELRI_RC_ERR_UNSUPPORTED;
    }
    return VELRI_RC_OK;
}

velri_rc velri_arch_apply_hf_rotary(const velri_hf_config *raw, velri_model_desc *d, char *err_buf,
                                    size_t err_cap) {
    d->rope_theta = raw->rope_theta > 0.0f ? raw->rope_theta : 10000.0f;
    d->rope_local_theta = raw->rope_local_theta;
    if (raw->has_partial_rotary && d->head_dim > 0U) {
        uint32_t rdim = (uint32_t)floor((double)d->head_dim * raw->partial_rotary_factor + 0.5);
        rdim &= ~1U;
        if (rdim == 0U || rdim > d->head_dim) {
            if (err_buf && err_cap > 0U) {
                snprintf(err_buf, err_cap,
                         "partial_rotary_factor yields invalid rotary_dim %u for head_dim %u", rdim,
                         d->head_dim);
            }
            return VELRI_RC_ERR_INVALID;
        }
        d->rotary_dim = rdim;
    } else {
        d->rotary_dim = d->head_dim;
    }
    d->rope_mode = VELRI_ROTARY_HALF;
    d->rope_scaling_type = raw->rope_scaling_type;
    d->rope_scaling_factor = raw->rope_scaling_factor;
    d->rope_low_freq_factor = raw->rope_low_freq_factor;
    d->rope_high_freq_factor = raw->rope_high_freq_factor;
    d->rope_original_max_pos = raw->rope_original_max_pos;
    d->rope_yarn_beta_fast = raw->rope_yarn_beta_fast;
    d->rope_yarn_beta_slow = raw->rope_yarn_beta_slow;
    d->rope_yarn_mscale = raw->rope_yarn_mscale;
    return VELRI_RC_OK;
}

velri_rc velri_arch_validate_rope_desc(velri_model_desc *norm, char *err_buf, size_t err_cap) {
    if (norm->rope_theta == 0.0f) {
        norm->rope_theta = 10000.0f;
    }
    if (!isfinite(norm->rope_theta) || norm->rope_theta <= 0.0f) {
        snprintf(err_buf, err_cap, "rope_theta must be finite and > 0");
        return VELRI_RC_ERR_INVALID;
    }
    if (norm->rope_local_theta != 0.0f &&
        (!isfinite(norm->rope_local_theta) || norm->rope_local_theta <= 0.0f)) {
        snprintf(err_buf, err_cap, "rope_local_theta must be finite and > 0");
        return VELRI_RC_ERR_INVALID;
    }
    if (norm->rotary_dim == 0U) {
        norm->rotary_dim = norm->head_dim;
    }
    if (norm->rotary_dim > norm->head_dim || (norm->rotary_dim & 1U) != 0U) {
        snprintf(err_buf, err_cap, "rotary_dim (%u) must be even and <= head_dim (%u)",
                 norm->rotary_dim, norm->head_dim);
        return VELRI_RC_ERR_INVALID;
    }
    if (norm->rope_scaling_type == VELRI_ROPE_SCALING_LINEAR ||
        norm->rope_scaling_type == VELRI_ROPE_SCALING_DYNAMIC) {
        if (!isfinite(norm->rope_scaling_factor) || norm->rope_scaling_factor <= 0.0f) {
            snprintf(err_buf, err_cap, "rope_scaling requires finite factor > 0");
            return VELRI_RC_ERR_INVALID;
        }
    } else if (norm->rope_scaling_type == VELRI_ROPE_SCALING_LLAMA3) {
        if (norm->rope_low_freq_factor == 0.0f) norm->rope_low_freq_factor = 1.0f;
        if (norm->rope_high_freq_factor == 0.0f) norm->rope_high_freq_factor = 4.0f;
        if (!isfinite(norm->rope_scaling_factor) || norm->rope_scaling_factor <= 0.0f ||
            !isfinite(norm->rope_low_freq_factor) || !isfinite(norm->rope_high_freq_factor) ||
            norm->rope_low_freq_factor <= 0.0f ||
            norm->rope_high_freq_factor <= norm->rope_low_freq_factor ||
            norm->rope_original_max_pos == 0U) {
            snprintf(err_buf, err_cap, "invalid llama3 rope_scaling parameters");
            return VELRI_RC_ERR_INVALID;
        }
    } else if (norm->rope_scaling_type == VELRI_ROPE_SCALING_YARN) {
        if (norm->rope_yarn_beta_fast == 0.0f) norm->rope_yarn_beta_fast = 32.0f;
        if (norm->rope_yarn_beta_slow == 0.0f) norm->rope_yarn_beta_slow = 1.0f;
        if (!isfinite(norm->rope_scaling_factor) || norm->rope_scaling_factor <= 0.0f ||
            !isfinite(norm->rope_yarn_beta_fast) || !isfinite(norm->rope_yarn_beta_slow) ||
            norm->rope_yarn_beta_slow <= 0.0f ||
            norm->rope_yarn_beta_fast <= norm->rope_yarn_beta_slow) {
            snprintf(err_buf, err_cap, "invalid yarn rope_scaling parameters");
            return VELRI_RC_ERR_INVALID;
        }
    } else if (norm->rope_scaling_type != VELRI_ROPE_SCALING_NONE) {
        snprintf(err_buf, err_cap, "unsupported rope_scaling_type %d", (int)norm->rope_scaling_type);
        return VELRI_RC_ERR_UNSUPPORTED;
    }
    return VELRI_RC_OK;
}

velri_rc velri_arch_validate_hybrid_desc(velri_model_desc *norm, char *err_buf, size_t err_cap) {
    velri_rc rc = velri_arch_validate_rope_desc(norm, err_buf, err_cap);
    if (rc != VELRI_RC_OK) {
        return rc;
    }
    if (norm->num_hidden_layers > VELRI_MAX_LAYERS) {
        snprintf(err_buf, err_cap, "num_hidden_layers (%u) exceeds VELRI_MAX_LAYERS (%u)",
                 norm->num_hidden_layers, (unsigned)VELRI_MAX_LAYERS);
        return VELRI_RC_ERR_INVALID;
    }
    if (norm->hc_count > 1U && norm->hc_lowrank == 0U) {
        snprintf(err_buf, err_cap, "hc_count=%u requires hc_lowrank > 0", norm->hc_count);
        return VELRI_RC_ERR_INVALID;
    }

    bool any_linear = false;
    bool any_full = false;
    for (uint32_t i = 0U; i < norm->num_hidden_layers; ++i) {
        if (norm->layer_types[i] == (uint8_t)VELRI_LAYER_LINEAR_ATTN) {
            any_linear = true;
        } else if (norm->layer_types[i] == (uint8_t)VELRI_LAYER_FULL_ATTN) {
            any_full = true;
        } else {
            snprintf(err_buf, err_cap, "invalid layer_types[%u]=%u", i,
                     (unsigned)norm->layer_types[i]);
            return VELRI_RC_ERR_INVALID;
        }
    }
    if (any_linear) {
        if (norm->linear_conv_kernel_dim == 0U) {
            norm->linear_conv_kernel_dim = 4U;
        }
        if (norm->linear_num_key_heads == 0U || norm->linear_num_value_heads == 0U ||
            (norm->linear_num_value_heads % norm->linear_num_key_heads) != 0U ||
            norm->linear_key_head_dim == 0U || norm->linear_value_head_dim == 0U ||
            norm->linear_conv_kernel_dim > 16U) {
            snprintf(err_buf, err_cap, "invalid GatedDeltaNet linear_attention parameters");
            return VELRI_RC_ERR_INVALID;
        }
    }
    if (any_full && norm->indexer_budget > 0U) {
        if (norm->indexer_n_heads == 0U || norm->indexer_kv_heads != 1U ||
            norm->indexer_head_dim == 0U || norm->indexer_compress_ratio == 0U ||
            norm->indexer_compress_ratio > 16U ||
            (norm->indexer_budget % norm->indexer_compress_ratio) != 0U ||
            norm->rotary_dim > norm->indexer_head_dim) {
            snprintf(err_buf, err_cap, "invalid QSA indexer parameters");
            return VELRI_RC_ERR_INVALID;
        }
    }
    if (norm->num_experts > 0U) {
        if (norm->num_experts_per_tok == 0U || norm->num_experts_per_tok > norm->num_experts ||
            norm->moe_intermediate_size == 0U) {
            snprintf(err_buf, err_cap, "invalid MoE parameters");
            return VELRI_RC_ERR_INVALID;
        }
    } else if (norm->intermediate_size == 0U) {
        snprintf(err_buf, err_cap, "dense model requires intermediate_size > 0");
        return VELRI_RC_ERR_INVALID;
    }
    if (norm->ple_num_layers > 0U) {
        if (norm->ple_num_layers > VELRI_MAX_PLE_LAYERS) {
            snprintf(err_buf, err_cap, "ple_num_layers (%u) exceeds %u", norm->ple_num_layers,
                     (unsigned)VELRI_MAX_PLE_LAYERS);
            return VELRI_RC_ERR_INVALID;
        }
        if (norm->ple_conv_kernel_size == 0U) {
            norm->ple_conv_kernel_size = 4U;
        }
        if (norm->ngram_size == 0U) {
            norm->ngram_size = 3U;
        }
        if (norm->ple_embed_dim == 0U || norm->heads_per_ngram == 0U ||
            norm->ngram_vocab_size_base == 0U || norm->ple_conv_kernel_size > 16U) {
            snprintf(err_buf, err_cap, "invalid PLE parameters");
            return VELRI_RC_ERR_INVALID;
        }
        for (uint32_t j = 0U; j < norm->ple_num_layers; ++j) {
            if (norm->ple_layer_ids[j] == 0U || norm->ple_layer_ids[j] > norm->num_hidden_layers) {
                snprintf(err_buf, err_cap, "ple_layer_ids[%u]=%u out of range [1, %u]", j,
                         norm->ple_layer_ids[j], norm->num_hidden_layers);
                return VELRI_RC_ERR_INVALID;
            }
            velri_ple_hash_plan hp;
            if (velri_ple_build_hash_plan(norm, j, &hp) != VELRI_OK ||
                (norm->ple_embed_dim % hp.n_heads) != 0U) {
                snprintf(err_buf, err_cap, "invalid PLE hash/head geometry for ple_layer %u", j);
                return VELRI_RC_ERR_INVALID;
            }
        }
    }
    return VELRI_RC_OK;
}
