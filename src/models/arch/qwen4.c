#include "config/placement_scopes.h"
#include "models/arch_registry.h"

static const char *const k_qwen4_hf_types[] = {
    "qwen4_moe", "qwen4_moe_text", "qwen4", "qwen4_text", "qwen4_exp", "qwen4_exp_text", nullptr,
};

static velri_rc parse_hf_config(const velri_hf_config *raw, velri_model_desc *d, char *err_buf,
                                size_t err_cap) {
    velri_arch_copy_hf_common(raw, d);
    velri_rc rc = velri_arch_copy_hf_hybrid(raw, d, err_buf, err_cap);
    if (rc != VELRI_RC_OK) return rc;
    d->norm_eps = raw->norm_eps > 0.0f ? raw->norm_eps : 1e-6f;
    d->tie_word_embeddings = raw->has_tie_word_embeddings ? raw->tie_word_embeddings : false;
    d->qkv_bias = raw->has_attention_bias ? raw->attention_bias : false;
    d->o_bias = d->qkv_bias;
    d->mlp_bias = raw->has_mlp_bias ? raw->mlp_bias : false;
    d->qk_norm = true;
    d->rms_unit_offset = true;
    d->attn_gated_q = true;
    if (d->hc_count == 0U) d->hc_count = 4U;

    rc = velri_arch_apply_hf_rotary(raw, d, err_buf, err_cap);
    if (rc != VELRI_RC_OK) return rc;
    return velri_arch_parse_hf_activation(raw->hidden_act, VELRI_ACTIVATION_SILU, &d->hidden_act,
                                          err_buf, err_cap);
}

static velri_rc validate_desc(velri_model_desc *norm, char *err_buf, size_t err_cap) {
    return velri_arch_validate_hybrid_desc(norm, err_buf, err_cap);
}

static const velri_arch_policy arch_policy = {
    .has_auto_rope = true,
    .hf_model_types = k_qwen4_hf_types,
    .parse_hf_config = parse_hf_config,
    .validate_desc = validate_desc,
};

static const velri_hybrid_layer_desc k_qwen4_layer = {
    .prefix = "model.layers",
    .attn_hc_name = "attn_hyper_connection",
    .mlp_hc_name = "mlp_hyper_connection",
    .norm1 = "input_layernorm",
    .norm2 = "post_attention_layernorm",
    .ple_module = "ple",
    .gdn_module = "linear_attn",
    .attn_state_prefix = "self_attn",
    .q_proj = "self_attn.q_proj",
    .k_proj = "self_attn.k_proj",
    .v_proj = "self_attn.v_proj",
    .o_proj = "self_attn.o_proj",
    .q_norm = "self_attn.q_norm",
    .k_norm = "self_attn.k_norm",
    .indexer_name = "self_attn.indexer",
    .moe_router = "mlp.gate",
    .moe_experts = "mlp.experts",
    .moe_shared = "mlp.shared_expert",
    .moe_shared_gate = "mlp.shared_expert_gate",
    .mlp_gate = "mlp.gate_proj",
    .mlp_up = "mlp.up_proj",
    .mlp_down = "mlp.down_proj",
};

/*
 * token_ids -> Embedding -> [HC Expand] -> N x ([PLE] -> GDN | QSA + MoE | MLP) ->
 * [HC Mixer] -> LMHead
 */
static velri_status build_graph(velri_model_builder *b, const velri_model_params *p) {
    if (!p || !p->desc) {
        velri_mb_set_error(b, VELRI_ERR_INVALID);
        return velri_mb_status(b);
    }
    const velri_model_desc *d = p->desc;
    const uint32_t hc_count = (d->hc_count > 1U) ? d->hc_count : 1U;
    const bool use_hc = (hc_count > 1U);

    velri_tensor x = velri_layer_embedding(b, p, "model.embed_tokens.weight", nullptr);
    if (use_hc) x = velri_block_hc_expand(b, x, hc_count);

    velri_hybrid_layer_desc layer = k_qwen4_layer;
    for (uint32_t i = 0U; i < p->num_hidden_layers; ++i) {
        layer.last_row_only = (i + 1U == p->num_hidden_layers && !p->full_seq_logits);
        const bool is_linear = (d->layer_types[i] == (uint8_t)VELRI_LAYER_LINEAR_ATTN);
        x = is_linear ? velri_layer_gdn(b, x, i, p, &layer)
                      : velri_layer_qsa(b, x, i, p, &layer);
        if (velri_mb_status(b) != VELRI_OK) return velri_mb_status(b);
    }

    if (use_hc) {
        if (!p->full_seq_logits && x.dims[0] > 1U) x = velri_b_copy_last_row(velri_mb_graph(b), x);
        const velri_hc_spec final_hc = {
            .scope = VELRI_SCOPE_LM_HEAD,
            .hc_count = hc_count,
            .hc_lowrank = d->hc_lowrank,
            .eps = p->norm_eps,
            .dtype = p->dtype,
            .has_inject = false,
        };
        x = velri_block_hc_mix(b, x, "model", "hyper_connection_mixer", &final_hc, nullptr);
    }

    const velri_lm_head_desc lm = {
        .norm_name = use_hc ? nullptr : "model.norm",
        .norm_kind = VELRI_NORM_RMS,
        .rms_unit_offset = d->rms_unit_offset,
        .weight_name = "lm_head.weight",
        .tie_to_if_tied = "model.embed_tokens.weight",
        .full_seq_logits = p->full_seq_logits,
    };
    (void)velri_layer_lm_head(b, x, p, &lm);
    return velri_mb_status(b);
}
