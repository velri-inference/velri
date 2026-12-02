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

    velri_arch_copy_hf_common(raw, d);
    if (d->sliding_window_pattern == 0U) {
        d->sliding_window_pattern = is_gemma3 ? 6U : (is_gemma2 ? 2U : 0U);
    }
    d->norm_eps = raw->norm_eps > 0.0f ? raw->norm_eps : 1e-6f;
    d->tie_word_embeddings = raw->has_tie_word_embeddings ? raw->tie_word_embeddings : true;
    d->qkv_bias = raw->has_attention_bias ? raw->attention_bias : false;
    d->o_bias = false;
    d->mlp_bias = raw->has_mlp_bias ? raw->mlp_bias : false;
    d->rms_unit_offset = true;
    d->post_layer_norms = (is_gemma2 || is_gemma3);
    d->qk_norm = raw->has_qk_norm ? raw->qk_norm : is_gemma3;
    d->embed_scale = (raw->hidden_size > 0U) ? sqrtf((float)raw->hidden_size) : 0.0f;

    velri_rc rc = velri_arch_apply_hf_rotary(raw, d, err_buf, err_cap);
    if (rc != VELRI_RC_OK) return rc;
    if (is_gemma3 && d->rope_local_theta == 0.0f) d->rope_local_theta = 10000.0f;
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
    return velri_arch_build_rms_pre_norm_graph(b, p, true);
}
