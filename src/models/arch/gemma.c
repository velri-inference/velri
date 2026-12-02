#include "models/arch_registry.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

static const char *const k_gemma_hf_types[] = {
    "gemma", "gemma2", "gemma3", "gemma3_text", nullptr,
};

static velri_rc parse_hf_config(const velri_hf_config *raw, velri_model_desc *d, char *err_buf,
                                size_t err_cap) {
    const bool is_gemma2 = (strcmp(raw->model_type, "gemma2") == 0);
    const bool is_gemma3 =
        (strcmp(raw->model_type, "gemma3") == 0 || strcmp(raw->model_type, "gemma3_text") == 0);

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
    d->sliding_window_pattern = raw->sliding_window_pattern
                                    ? raw->sliding_window_pattern
                                    : (is_gemma3 ? 6U : (is_gemma2 ? 2U : 0U));
    d->norm_eps = raw->norm_eps > 0.0f ? raw->norm_eps : 1e-6f;
    d->tie_word_embeddings = raw->has_tie_word_embeddings ? raw->tie_word_embeddings : true;
    d->qkv_bias = raw->has_attention_bias ? raw->attention_bias : false;
    d->o_bias = false;
    d->mlp_bias = raw->has_mlp_bias ? raw->mlp_bias : false;
    d->rms_unit_offset = true;
    d->post_layer_norms = (is_gemma2 || is_gemma3);
    d->qk_norm = raw->has_qk_norm ? raw->qk_norm : is_gemma3;
    d->embed_scale = (raw->hidden_size > 0U) ? sqrtf((float)raw->hidden_size) : 0.0f;
    d->mlp_clamp = raw->mlp_clamp;
    d->query_pre_attn_scalar = raw->query_pre_attn_scalar;
    d->attn_logit_softcap = raw->attn_logit_softcap;
    d->final_logit_softcap = raw->final_logit_softcap;

    velri_rc rc = velri_arch_apply_hf_rotary(raw, d, err_buf, err_cap);
    if (rc != VELRI_RC_OK) {
        return rc;
    }
    if (is_gemma3 && d->rope_local_theta == 0.0f) {
        d->rope_local_theta = 10000.0f;
    }
    return velri_arch_parse_hf_activation(raw->hidden_act, VELRI_ACTIVATION_GELU_TANH,
                                          &d->hidden_act, err_buf, err_cap);
}

static velri_rc validate_desc(velri_model_desc *norm, char *err_buf, size_t err_cap) {
    if (norm->attn_logit_softcap > 0.0f || norm->final_logit_softcap > 0.0f) {
        snprintf(err_buf, err_cap, "gemma logit softcapping is not yet supported");
        return VELRI_RC_ERR_UNSUPPORTED;
    }
    if (norm->embed_scale == 0.0f && norm->hidden_size > 0U) {
        norm->embed_scale = sqrtf((float)norm->hidden_size);
    }
    norm->rms_unit_offset = true;
    return velri_arch_validate_rope_desc(norm, err_buf, err_cap);
}

static const velri_arch_policy arch_policy = {
    .has_auto_rope = true,
    .hf_model_types = k_gemma_hf_types,
    .parse_hf_config = parse_hf_config,
    .validate_desc = validate_desc,
};

static velri_status build_graph(velri_builder *b, const velri_model_params *p) {
    if (!p) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return velri_b_status(b);
    }
    const velri_pre_norm_layer_desc layer_desc = {
        .norm_kind = VELRI_NORM_RMS,
        .norm_bias = false,
        .rms_unit_offset = true,
        .has_rope  = true,
        .fused_qkv = p->fused_qkv,
        .qkv_bias  = p->qkv_bias,
        .o_bias    = p->o_bias,
        .mlp_gated = true,
        .mlp_bias  = p->mlp_bias,
        .mlp_clamp = p->mlp_clamp,
        .prefix    = "model.layers",
        .state_prefix = "self_attn",
        .norm1     = "input_layernorm",
        .norm2     = p->post_layer_norms ? "pre_feedforward_layernorm" : "post_attention_layernorm",
        .post_attn_norm = p->post_layer_norms ? "post_attention_layernorm" : nullptr,
        .post_mlp_norm  = p->post_layer_norms ? "post_feedforward_layernorm" : nullptr,
        .q_norm    = p->qk_norm ? "self_attn.q_norm" : nullptr,
        .k_norm    = p->qk_norm ? "self_attn.k_norm" : nullptr,
        .qkv       = p->fused_qkv ? "self_attn.qkv_proj" : nullptr,
        .q_proj    = "self_attn.q_proj",
        .k_proj    = "self_attn.k_proj",
        .v_proj    = "self_attn.v_proj",
        .o_proj    = "self_attn.o_proj",
        .gate_proj = "mlp.gate_proj",
        .up_proj   = "mlp.up_proj",
        .down_proj = "mlp.down_proj",
    };
    const velri_lm_head_desc lm_head = {
        .norm_name       = "model.norm",
        .norm_kind       = VELRI_NORM_RMS,
        .norm_bias       = false,
        .rms_unit_offset = true,
        .weight_name     = "lm_head.weight",
        .tie_to_if_tied  = "model.embed_tokens.weight",
    };

    velri_tensor x = velri_layer_embedding(b, p, "model.embed_tokens.weight", nullptr);
    x = velri_layers_pre_norm_repeat(b, x, p, &layer_desc, !lm_head.full_seq_logits);
    (void)velri_layer_lm_head(b, x, p, &lm_head);
    return velri_b_status(b);
}
