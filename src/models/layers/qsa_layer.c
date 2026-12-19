#include "models/layers/hybrid_internal.h"
#include "config/placement_scopes.h"

#include <math.h>

void velri_qsa_fill_mean_kernel(float *kernel, size_t channels, size_t ratio) {
    const float mean = 1.0f / (float)ratio;
    for (size_t i = 0; i < channels * ratio; ++i) {
        kernel[i] = mean;
    }
}

velri_tensor velri_layer_qsa(velri_model_builder *b, velri_tensor x, uint32_t layer_idx,
                             const velri_model_params *p, const velri_hybrid_layer_desc *cfg) {
    if (velri_mb_status(b) != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!p || !p->desc || !cfg) {
        velri_mb_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }

    char lpfx[VELRI_MANIFEST_NAME_MAX];
    velri_tensor res = VELRI_TENSOR_NONE;
    velri_tensor tok_inj = VELRI_TENSOR_NONE;
    velri_tensor tok_in = velri_hybrid_layer_begin(b, x, layer_idx, p, cfg, lpfx, &res, &tok_inj);
    if (velri_mb_status(b) != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }

    const velri_model_desc *d = p->desc;
    const velri_norm_spec qk_norm = {
        .kind = VELRI_NORM_RMS,
        .eps = p->norm_eps,
        .has_bias = false,
        .rms_unit_offset = d->rms_unit_offset,
    };
    const velri_attention_spec attn_spec = {
        .scope = VELRI_SCOPE_KEY_ATTENTION,
        .kv_cache_scope = VELRI_SCOPE_KEY_KV_CACHE,
        .state_prefix = cfg->attn_state_prefix ? cfg->attn_state_prefix : "self_attn",
        .q_name = cfg->q_proj ? cfg->q_proj : "self_attn.q_proj",
        .k_name = cfg->k_proj ? cfg->k_proj : "self_attn.k_proj",
        .v_name = cfg->v_proj ? cfg->v_proj : "self_attn.v_proj",
        .o_name = cfg->o_proj ? cfg->o_proj : "self_attn.o_proj",
        .n_heads = p->num_attention_heads,
        .n_kv_heads = p->num_key_value_heads,
        .head_dim = p->head_dim,
        .max_ctx = p->max_ctx,
        .kv_cache_capacity = p->kv_cache_capacity,
        .sliding_window = p->sliding_window,
        .kv_ring_step_tokens = p->kv_ring_step_tokens,
        .scale = (p->query_pre_attn_scalar > 0.0f) ? (1.0f / sqrtf(p->query_pre_attn_scalar)) : 0.0f,
        .causal = true,
        .qkv_bias = p->qkv_bias,
        .o_bias = p->o_bias,
        .rope = {
            .enabled = true,
            .freq_mode = p->rope_freq_mode,
            .rotary_dim = p->rotary_dim,
            .mode = p->rope_mode,
            .cos_name = VELRI_WEIGHT_ROPE_COS,
            .sin_name = VELRI_WEIGHT_ROPE_SIN,
        },
        .dtype = p->dtype,
        .f16_kv = p->f16_kv,
        .q_norm_name = d->qk_norm ? (cfg->q_norm ? cfg->q_norm : "self_attn.q_norm") : nullptr,
        .k_norm_name = d->qk_norm ? (cfg->k_norm ? cfg->k_norm : "self_attn.k_norm") : nullptr,
        .qk_norm = qk_norm,
        .gated_q = d->attn_gated_q,
        .indexer_scope = VELRI_SCOPE_KEY_INDEXER,
        .indexer_keys_scope = VELRI_SCOPE_KEY_KEYS,
        .indexer_name = cfg->indexer_name ? cfg->indexer_name : "self_attn.indexer",
        .indexer_mean_w_name = VELRI_WEIGHT_QSA_MEAN_W,
        .indexer_cos_name = VELRI_WEIGHT_ROPE_SHIFTED_COS,
        .indexer_sin_name = VELRI_WEIGHT_ROPE_SHIFTED_SIN,
        .indexer_n_heads = d->indexer_n_heads,
        .indexer_kv_heads = d->indexer_kv_heads,
        .indexer_head_dim = d->indexer_head_dim,
        .indexer_budget = d->indexer_budget,
        .indexer_compress_ratio = d->indexer_compress_ratio,
    };
    velri_tensor tok_out = velri_block_dense_attention(b, tok_in, lpfx, &attn_spec);
    return velri_hybrid_layer_end(b, res, tok_out, tok_inj, lpfx, p, cfg);
}
