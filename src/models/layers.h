#ifndef VELRI_MODEL_LAYERS_H
#define VELRI_MODEL_LAYERS_H

#include "blocks/blocks.h"
#include "velri/velri.h"

/* Canonical synthetic/precomputed RoPE & QSA constant weight names shared between layers & runtime. */
#define VELRI_WEIGHT_ROPE_COS "model.rope.cos"
#define VELRI_WEIGHT_ROPE_SIN "model.rope.sin"
#define VELRI_WEIGHT_ROPE_LOCAL_COS "model.rope.local.cos"
#define VELRI_WEIGHT_ROPE_LOCAL_SIN "model.rope.local.sin"
#define VELRI_WEIGHT_ROPE_SHIFTED_COS "model.rope.shifted.cos"
#define VELRI_WEIGHT_ROPE_SHIFTED_SIN "model.rope.shifted.sin"
#define VELRI_WEIGHT_QSA_MEAN_W "model.qsa.mean_w"

void velri_qsa_fill_mean_kernel(float *kernel, size_t channels, size_t ratio);

/*
 * Velri Engine Model Metadata Parameters, Placement Scope Conventions, and
 * Metadata-Driven Layer Composition Helpers.
 *
 * Lives strictly in `Velri` (`src/models/`), keeping engine JSON placement schema keys
 * ("input-layer", "hidden-layers", "attention", "kv-cache", "dense-mlp", "lm-head")
 * and HuggingFace-style model config out of the standalone `VelriLib` library.
 */

typedef struct {
    uint32_t vocab_size;
    uint32_t max_position_embeddings;
    uint32_t hidden_size;
    uint32_t num_hidden_layers;
    uint32_t num_attention_heads;
    uint32_t num_key_value_heads;
    uint32_t head_dim;
    uint32_t intermediate_size;
    uint32_t sliding_window;
    float norm_eps;
    velri_act_kind hidden_act;
    bool tie_word_embeddings;
    velri_dtype dtype;

    /* RoPE & optional Q/K/V bias parameters (Llama / Qwen / Mistral / Gemma / Phi). */
    float rope_theta;          /* 0.0f => 10000.0f */
    float rope_local_theta;    /* 0.0f => same as rope_theta (dual local/global RoPE) */
    uint32_t rotary_dim;       /* 0 => head_dim */
    velri_rope_mode rope_mode; /* VELRI_ROPE_HALF (0) or VELRI_ROPE_INTERLEAVED (1) */
    bool rope_freq_mode;       /* True => compact on-the-fly frequency mode (256 B instead of max_ctx table) */
    bool qkv_bias;             /* Optional Q/K/V projection bias (e.g. true for Qwen2, false for Llama) */
    bool o_bias;
    bool mlp_bias;
    bool fused_qkv;
    bool qk_norm;
    bool rms_unit_offset;
    bool post_layer_norms;
    float embed_scale;
    float mlp_clamp;
    float query_pre_attn_scalar;
    uint32_t sliding_window_pattern; /* 0 => uniform; N => every N-th layer is global */

    /* Runtime execution & memory-policy knobs (from placement/session config). */
    uint32_t max_seq_len;
    uint32_t max_ctx;
    uint32_t kv_cache_capacity;   /* Optional explicit physical KV rows for paged pool (0 => max_ctx) */
    uint32_t kv_ring_step_tokens; /* Optional step-size hint for ring-KV sizing (0 => max_seq_len) */
    bool full_seq_logits;         /* True => emit [max_seq_len, vocab] logits for ragged batches */
    bool latent_kv; /* Cache single latent input H_cache + exact W_K/W_V absorption (no RoPE, d_lat <= 2048). */
    bool f16_kv;

    /* Pointer to full validated model descriptor (avoids duplicating extended arch fields). */
    const velri_model_desc *desc;
} velri_model_params;

typedef struct {
    velri_norm_kind norm_kind;
    bool norm_bias;
    bool rms_unit_offset;
    bool has_rope;         /* True when attention applies Rotary Position Embeddings to Q and K */
    bool fused_qkv;
    bool qkv_bias;
    bool o_bias;
    bool mlp_gated;
    bool mlp_bias;
    float mlp_clamp;

    const char *prefix;       /* e.g. "transformer.h" or "model.layers" */
    const char *state_prefix; /* Optional KV state prefix inside layer (nullptr => "attn") */
    const char *norm1;        /* e.g. "ln_1" or "input_layernorm" */
    const char *norm2;        /* e.g. "ln_2" or "post_attention_layernorm" */
    const char *post_attn_norm; /* Optional post-attention norm (4-norm layers) */
    const char *post_mlp_norm;  /* Optional post-MLP norm (4-norm layers) */
    const char *q_norm;       /* Optional per-head Q-Norm (e.g. "self_attn.q_norm") */
    const char *k_norm;       /* Optional per-head K-Norm (e.g. "self_attn.k_norm") */
    const char *qkv;          /* Fused QKV projection prefix (when fused_qkv) */
    const char *q_proj;       /* Split Q/K/V prefixes (when !fused_qkv) */
    const char *k_proj;
    const char *v_proj;
    const char *o_proj;       /* Attention output projection prefix */
    const char *gate_proj;    /* MLP gate projection prefix (when mlp_gated) */
    const char *up_proj;      /* MLP up / fc projection prefix */
    const char *down_proj;    /* MLP down / output projection prefix */
} velri_pre_norm_layer_desc;

typedef struct {
    const char *norm_name;      /* Optional final norm prefix (e.g. "transformer.ln_f") */
    velri_norm_kind norm_kind;
    bool norm_bias;
    bool rms_unit_offset;
    const char *weight_name;    /* Untied weight name (e.g. "lm_head.weight") */
    const char *tie_to_if_tied; /* Source weight name when `p->tie_word_embeddings` is true */
    bool full_seq_logits;
    bool has_bias;
} velri_lm_head_desc;

typedef struct {
    const char *prefix;            /* e.g. "model.layers" */
    const char *attn_hc_name;      /* e.g. "attn_hyper_connection" (when hc_count > 1) */
    const char *mlp_hc_name;       /* e.g. "mlp_hyper_connection" (when hc_count > 1) */
    const char *norm1;             /* Fallback when hc_count <= 1, e.g. "input_layernorm" */
    const char *norm2;             /* Fallback when hc_count <= 1, e.g. "post_attention_layernorm" */
    const char *ple_module;        /* e.g. "ple" */
    const char *gdn_module;        /* e.g. "linear_attn" */
    const char *attn_state_prefix; /* e.g. "self_attn" */
    const char *q_proj;            /* e.g. "self_attn.q_proj" */
    const char *k_proj;            /* e.g. "self_attn.k_proj" */
    const char *v_proj;            /* e.g. "self_attn.v_proj" */
    const char *o_proj;            /* e.g. "self_attn.o_proj" */
    const char *q_norm;            /* e.g. "self_attn.q_norm" */
    const char *k_norm;            /* e.g. "self_attn.k_norm" */
    const char *indexer_name;      /* e.g. "self_attn.indexer" */
    const char *moe_router;        /* e.g. "mlp.gate" */
    const char *moe_experts;       /* e.g. "mlp.experts" */
    const char *moe_shared;        /* e.g. "mlp.shared_expert" */
    const char *moe_shared_gate;   /* e.g. "mlp.shared_expert_gate" */
    const char *mlp_gate;          /* e.g. "mlp.gate_proj" */
    const char *mlp_up;            /* e.g. "mlp.up_proj" */
    const char *mlp_down;          /* e.g. "mlp.down_proj" */
    bool last_row_only;            /* Slice [T, ...] -> [1, ...] after token mixer */
} velri_hybrid_layer_desc;

velri_tensor velri_layer_embedding(velri_model_builder *b, const velri_model_params *p,
                                   const char *token_weight, const char *pos_weight);

velri_tensor velri_layers_pre_norm_repeat(velri_model_builder *b, velri_tensor x,
                                          const velri_model_params *p,
                                          const velri_pre_norm_layer_desc *desc, bool last_row_only);

/* Reusable hybrid decoder layer templates ([optional PLE] -> HC/Norm -> GDN|QSA -> HC/Add ->
 * [optional last_row_only] -> HC/Norm -> MoE|MLP -> HC/Add). */
velri_tensor velri_layer_gdn(velri_model_builder *b, velri_tensor x, uint32_t layer_idx,
                             const velri_model_params *p, const velri_hybrid_layer_desc *cfg);
velri_tensor velri_layer_qsa(velri_model_builder *b, velri_tensor x, uint32_t layer_idx,
                             const velri_model_params *p, const velri_hybrid_layer_desc *cfg);

velri_tensor velri_layer_lm_head(velri_model_builder *b, velri_tensor x, const velri_model_params *p,
                                 const velri_lm_head_desc *desc);

typedef struct {
    uint32_t type; /* 0=none, 1=linear, 2=llama3, 3=yarn, 4=dynamic (matches velri_rope_scaling_type) */
    float factor;
    float low_freq_factor;
    float high_freq_factor;
    uint32_t original_max_pos;
    float yarn_beta_fast;
    float yarn_beta_slow;
    float yarn_mscale;
} velri_rope_scaling_cfg;

/* Populate precomputed RoPE cos/sin tables (`[max_ctx, rotary_dim / 2]` F32) in FP64 precision. */
velri_status velri_fill_rope_tables(float *cos_out, float *sin_out, uint32_t max_ctx,
                                    uint32_t rotary_dim, float theta);
velri_status velri_fill_rope_tables_ex(float *cos_out, float *sin_out, uint32_t max_ctx,
                                       uint32_t rotary_dim, float theta,
                                       const velri_rope_scaling_cfg *scaling);
/* Populate compact on-the-fly RoPE double-float turns `freq_out[2, rotary_dim/2]` (hi, lo)
 * and `meta_out[2]` (`{attn_factor, (float)pos_shift}`). */
velri_status velri_fill_rope_freqs_ex(float *freq_out, float *meta_out, uint32_t max_ctx,
                                      uint32_t rotary_dim, float theta,
                                      const velri_rope_scaling_cfg *scaling, uint32_t pos_shift);

/* Precomputed N-gram PLE hash parameters (built once at prepare/create; 0 B hot-path allocs). */
enum { VELRI_MAX_NGRAM_SIZE = 16U };

typedef struct {
    char table_name[VELRI_MANIFEST_NAME_MAX];
    uint32_t ngram_size;
    uint32_t heads_per_ngram;
    uint32_t n_heads;
    uint32_t padded_vocab_size;
    int32_t eos_token_id;
    uint64_t multipliers[VELRI_MAX_NGRAM_SIZE];
    uint64_t vocab_sizes[VELRI_MAX_PLE_HEADS];
    uint64_t offsets[VELRI_MAX_PLE_HEADS];
} velri_ple_hash_plan;

velri_status velri_ple_build_hash_plan(const velri_model_desc *desc, uint32_t ple_layer_index,
                                       velri_ple_hash_plan *out);
typedef struct {
    const uint64_t *data;
    size_t count;
} velri_ple_buffer;

enum { VELRI_PLE_MULTIPLIERS, VELRI_PLE_OFFSETS, VELRI_PLE_VOCABS, VELRI_PLE_BUFFER_COUNT };
velri_status velri_ple_buffer_name(const velri_ple_hash_plan *plan, unsigned index,
                                    char name[VELRI_MANIFEST_NAME_MAX]);
velri_status velri_ple_apply_buffers(velri_ple_hash_plan *plan, const velri_ple_buffer *buffers,
                                     size_t table_rows);
void velri_ple_hash_chunk(const velri_ple_hash_plan *plan, const int32_t *committed_tokens,
                          uint32_t kv_pos, const int32_t *chunk_tokens, uint32_t num_tokens,
                          int32_t *out_row_ids, bool head_major, uint32_t head_stride);

#endif /* VELRI_MODEL_LAYERS_H */
