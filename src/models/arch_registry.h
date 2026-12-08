#ifndef VELRI_MODEL_ARCH_REGISTRY_H
#define VELRI_MODEL_ARCH_REGISTRY_H

#include "models/layers.h"
#include "velri/velri.h"

#include <stddef.h>
#include <stdint.h>

/* Parsed HuggingFace-style config.json fields passed generically from format loaders
 * into architecture-owned `parse_hf_config` hooks (zero model_type switches in formats/). */
typedef struct {
    char model_type[64];
    char hidden_act[64];
    uint32_t vocab_size;
    uint32_t max_position_embeddings;
    uint32_t hidden_size;
    uint32_t num_hidden_layers;
    uint32_t num_attention_heads;
    uint32_t num_key_value_heads;
    uint32_t head_dim;
    uint32_t intermediate_size;
    uint32_t sliding_window;
    uint32_t sliding_window_pattern;
    float norm_eps;
    float rope_theta;
    float rope_local_theta;
    double partial_rotary_factor;
    bool has_partial_rotary;
    velri_rope_scaling_type rope_scaling_type;
    float rope_scaling_factor;
    float rope_low_freq_factor;
    float rope_high_freq_factor;
    uint32_t rope_original_max_pos;
    float rope_yarn_beta_fast;
    float rope_yarn_beta_slow;
    float rope_yarn_mscale;
    bool tie_word_embeddings;
    bool has_tie_word_embeddings;
    bool attention_bias;
    bool has_attention_bias;
    bool mlp_bias;
    bool has_mlp_bias;
    float query_pre_attn_scalar;
    float attn_logit_softcap;
    float final_logit_softcap;
    float mlp_clamp;
    bool qk_norm;
    bool has_qk_norm;

    /* Extended hybrid / Hyper-Connections / GDN / MoE / QSA / PLE fields. */
    uint8_t layer_types[VELRI_MAX_LAYERS];
    uint32_t num_layer_types;
    uint32_t full_attention_interval;
    uint32_t hc_count;
    uint32_t hc_lowrank;
    uint32_t linear_conv_kernel_dim;
    uint32_t linear_key_head_dim;
    uint32_t linear_value_head_dim;
    uint32_t linear_num_key_heads;
    uint32_t linear_num_value_heads;
    char output_gate_type[32];
    uint32_t num_experts;
    uint32_t num_experts_per_tok;
    uint32_t moe_intermediate_size;
    uint32_t shared_expert_intermediate_size;
    bool norm_topk_prob;
    bool has_norm_topk_prob;
    uint32_t indexer_n_heads;
    uint32_t indexer_kv_heads;
    uint32_t indexer_head_dim;
    uint32_t indexer_budget;
    uint32_t indexer_compress_ratio;
    uint32_t ple_layer_ids[VELRI_MAX_PLE_LAYERS];
    uint32_t ple_num_layers;
    uint32_t ple_embed_dim;
    uint32_t ple_conv_kernel_size;
    uint32_t ngram_size;
    uint32_t heads_per_ngram;
    uint32_t ngram_vocab_size_base;
    uint32_t make_ngram_vocab_size_divisible_by;
    uint32_t ple_seed;
    bool has_ple_seed;
    int32_t eos_token_id;
    bool has_eos_token_id;
} velri_hf_config;

typedef bool (*velri_arch_has_tensor_fn)(const void *ctx, const char *name);

typedef struct {
    bool has_auto_rope;
    bool enforces_max_pos_ctx;
    const char *const *hf_model_types; /* Null-terminated list of HF model_type strings */
    velri_rc (*parse_hf_config)(const velri_hf_config *raw, velri_model_desc *out, char *err_buf,
                                size_t err_cap);
    void (*detect_from_tensors)(const velri_hf_config *raw, velri_arch_has_tensor_fn has_tensor,
                                const void *tensor_ctx, velri_model_desc *io_desc);
    velri_rc (*validate_desc)(velri_model_desc *norm, char *err_buf, size_t err_cap);
} velri_arch_policy;

typedef struct {
    velri_arch arch;
    const char *name;
    const velri_arch_policy *policy;
    velri_status (*build_graph)(velri_model_builder *b, const velri_model_params *params);
} velri_arch_ops;

const velri_arch_ops *velri_arch_find(velri_arch arch);
const velri_arch_ops *velri_arch_find_by_hf_type(const char *model_type);

/* Shared architecture config/validation/graph helpers. */
void velri_arch_copy_hf_common(const velri_hf_config *raw, velri_model_desc *d);
velri_rc velri_arch_copy_hf_hybrid(const velri_hf_config *raw, velri_model_desc *d, char *err_buf,
                                   size_t err_cap);
velri_rc velri_arch_parse_hf_activation(const char *hidden_act, velri_activation def_act,
                                        velri_activation *out, char *err_buf, size_t err_cap);
velri_rc velri_arch_apply_hf_rotary(const velri_hf_config *raw, velri_model_desc *d, char *err_buf,
                                    size_t err_cap);
velri_rc velri_arch_validate_rope_desc(velri_model_desc *norm, char *err_buf, size_t err_cap);
velri_rc velri_arch_validate_hybrid_desc(velri_model_desc *norm, char *err_buf, size_t err_cap);
velri_status velri_arch_build_rms_pre_norm_graph(velri_model_builder *b, const velri_model_params *p,
                                                 bool force_rms_unit_offset);
void velri_arch_detect_rms_pre_norm_tensors(const velri_hf_config *raw,
                                            velri_arch_has_tensor_fn has_tensor,
                                            const void *tensor_ctx, velri_model_desc *io_desc);

#endif /* VELRI_MODEL_ARCH_REGISTRY_H */
