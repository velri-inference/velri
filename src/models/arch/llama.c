#include "models/arch_registry.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

static const char *const k_llama_hf_types[] = {
    "llama", "qwen2", "qwen3", "mistral", "phi3", nullptr,
};

static velri_rc parse_hf_config(const velri_hf_config *raw, velri_model_desc *d, char *err_buf,
                                size_t err_cap) {
    const bool is_qwen2 = (strcmp(raw->model_type, "qwen2") == 0);
    const bool is_qwen3 = (strcmp(raw->model_type, "qwen3") == 0);
    const bool is_phi3 = (strcmp(raw->model_type, "phi3") == 0);

    velri_arch_copy_hf_common(raw, d);
    d->norm_eps = raw->norm_eps > 0.0f ? raw->norm_eps : 1e-5f;
    d->tie_word_embeddings = raw->has_tie_word_embeddings ? raw->tie_word_embeddings : false;
    d->qkv_bias = raw->has_attention_bias ? raw->attention_bias : is_qwen2;
    d->o_bias = false;
    d->mlp_bias = raw->has_mlp_bias ? raw->mlp_bias : false;
    d->fused_qkv = is_phi3;
    d->qk_norm = raw->has_qk_norm ? raw->qk_norm : is_qwen3;

    velri_rc rc = velri_arch_apply_hf_rotary(raw, d, err_buf, err_cap);
    if (rc != VELRI_RC_OK) return rc;
    return velri_arch_parse_hf_activation(raw->hidden_act, VELRI_ACTIVATION_SILU, &d->hidden_act,
                                          err_buf, err_cap);
}

static velri_rc validate_desc(velri_model_desc *norm, char *err_buf, size_t err_cap) {
    if (norm->attn_logit_softcap > 0.0f || norm->final_logit_softcap > 0.0f) {
        snprintf(err_buf, err_cap, "logit softcapping is not yet supported");
        return VELRI_RC_ERR_UNSUPPORTED;
    }
    return velri_arch_validate_rope_desc(norm, err_buf, err_cap);
}

static const velri_arch_policy arch_policy = {
    .has_auto_rope = true,
    .hf_model_types = k_llama_hf_types,
    .parse_hf_config = parse_hf_config,
    .validate_desc = validate_desc,
};

static velri_status build_graph(velri_builder *b, const velri_model_params *p) {
    return velri_arch_build_rms_pre_norm_graph(b, p, false);
}
