#include "models/arch_registry.h"

#include <stdio.h>
#include <string.h>

static const char *const k_gpt2_hf_types[] = {"gpt2", nullptr};

static velri_rc parse_hf_config(const velri_hf_config *raw, velri_model_desc *d, char *err_buf,
                                size_t err_cap) {
    d->vocab_size = raw->vocab_size;
    d->max_position_embeddings = raw->max_position_embeddings ? raw->max_position_embeddings : 1024U;
    d->hidden_size = raw->hidden_size;
    d->num_hidden_layers = raw->num_hidden_layers;
    d->num_attention_heads = raw->num_attention_heads;
    d->num_key_value_heads = raw->num_attention_heads;
    d->head_dim = raw->num_attention_heads ? raw->hidden_size / raw->num_attention_heads : 0U;
    d->intermediate_size =
        raw->intermediate_size
            ? raw->intermediate_size
            : (raw->hidden_size <= UINT32_MAX / 4U ? raw->hidden_size * 4U : 0U);
    d->norm_eps = raw->norm_eps > 0.0f ? raw->norm_eps : 1e-5f;
    d->tie_word_embeddings = raw->has_tie_word_embeddings ? raw->tie_word_embeddings : true;
    d->qkv_bias = true;
    d->o_bias = true;
    d->mlp_bias = true;
    d->fused_qkv = true;
    return velri_arch_parse_hf_activation(raw->hidden_act, VELRI_ACTIVATION_GELU_TANH,
                                          &d->hidden_act, err_buf, err_cap);
}

static velri_rc validate_desc(velri_model_desc *norm, char *err_buf, size_t err_cap) {
    if (norm->qk_norm || norm->post_layer_norms || norm->rms_unit_offset ||
        norm->mlp_clamp != 0.0f || norm->rope_theta != 0.0f || norm->rope_local_theta != 0.0f ||
        norm->rope_scaling_factor != 0.0f || norm->rotary_dim != 0U) {
        snprintf(err_buf, err_cap,
                 "gpt2 does not support qk_norm, post_layer_norms, rms_unit_offset, mlp_clamp, or RoPE");
        return VELRI_RC_ERR_UNSUPPORTED;
    }
    return VELRI_RC_OK;
}

static const velri_arch_policy arch_policy = {
    .enforces_max_pos_ctx = true,
    .hf_model_types = k_gpt2_hf_types,
    .parse_hf_config = parse_hf_config,
    .validate_desc = validate_desc,
};

static const velri_lm_head_desc k_gpt2_lm_head = {
    .norm_name      = "transformer.ln_f",
    .norm_kind      = VELRI_NORM_LAYER,
    .norm_bias      = true,
    .weight_name    = "lm_head.weight",
    .tie_to_if_tied = "transformer.wte.weight",
};

/*
 * token_ids -> Embedding(wte + wpe) -> N x Pre-LN(Causal MHA + MLP) -> LMHead(ln_f, wte)
 */
static velri_status build_graph(velri_model_builder *b, const velri_model_params *p) {
    if (!p) {
        velri_mb_set_error(b, VELRI_ERR_INVALID);
        return velri_mb_status(b);
    }
    const velri_pre_norm_layer_desc layer = {
        .norm_kind = VELRI_NORM_LAYER,
        .norm_bias = true,
        .has_rope  = false,
        .fused_qkv = p->fused_qkv,
        .qkv_bias  = p->qkv_bias,
        .o_bias    = p->o_bias,
        .mlp_gated = false,
        .mlp_bias  = p->mlp_bias,
        .prefix    = "transformer.h",
        .norm1     = "ln_1",
        .norm2     = "ln_2",
        .qkv       = p->fused_qkv ? "attn.c_attn" : nullptr,
        .q_proj    = "attn.q_proj",
        .k_proj    = "attn.k_proj",
        .v_proj    = "attn.v_proj",
        .o_proj    = "attn.c_proj",
        .up_proj   = "mlp.c_fc",
        .down_proj = "mlp.c_proj",
    };
    velri_tensor x = velri_layer_embedding(b, p, "transformer.wte.weight", "transformer.wpe.weight");
    x = velri_layers_pre_norm_repeat(b, x, p, &layer, !k_gpt2_lm_head.full_seq_logits);
    (void)velri_layer_lm_head(b, x, p, &k_gpt2_lm_head);
    return velri_mb_status(b);
}
