#ifndef VELRI_BLOCKS_BLOCKS_H
#define VELRI_BLOCKS_BLOCKS_H

#include <velri_lib/velri_lib.h>

/*
 * Velri Engine Model Builder & Reusable Neural Network Blocks (Engine-Internal).
 *
 * Composes high-level model blocks (Norm, Embedding, Attention, MLP, LMHead) and
 * transformer layers (Pre-Norm) purely from public `velri-lib` MatOps and semantic
 * region emitters (`velri_region_sdpa`), while owning model-level concerns:
 *   - Named weight/state registration (`velri_manifest`)
 *   - Component/layer scope stack and cascading placement resolution
 *   - Format plugin projection/gather hooks (`velri_custom_linear_fn`, `velri_custom_gather_fn`)
 *   - KV-cache sizing policy (linear, paged capacity, ring-buffered sliding window)
 *
 * Strictly engine-internal (`src/blocks/`): never exposed in `include/velri/` and
 * never depends on backend names or private `velri-lib` headers.
 */

enum {
    VELRI_BUILDER_MAX_SCOPE_DEPTH = 8,
    VELRI_BUILDER_MAX_SCOPE_PATH = 256,
    VELRI_MANIFEST_NAME_MAX = 128,
    VELRI_MAX_PLE_HEADS = 64
};

/* ---- Named Weight & State Manifest (populated automatically by engine blocks) ---- */

typedef struct {
    const char *name;        /* Logical tensor name (e.g. "transformer.wte.weight") */
    const char *source_name; /* Canonical weight name for a replica on another device ("" if canonical) */
    uint64_t logical_id;     /* Deterministic 64-bit ID matching storage_desc.logical_id */
    velri_storage_id storage_id;
    velri_view_id view_id;
    velri_dtype dtype;
    uint32_t rank;
    size_t dims[VELRI_MAX_RANK];
    velri_device_id device_id;
    /* Fraction of this binding needed for one decode token. Zero denominator means dense. */
    size_t active_parts;
    size_t total_parts;
} velri_manifest_entry;

static inline const char *velri_manifest_weight_source(const velri_manifest_entry *entry) {
    if (!entry) {
        return "";
    }
    return (entry->source_name && entry->source_name[0]) ? entry->source_name
                                                         : (entry->name ? entry->name : "");
}

typedef enum {
    VELRI_DISK_INPUT_TOKEN_EMBED = 0, /* Indexed by step token_ids [T] */
    VELRI_DISK_INPUT_ROW_IDS     = 1  /* Indexed by explicit host row IDs [T * rows_per_token] (e.g. PLE) */
} velri_disk_input_kind;

typedef struct {
    const char *name;            /* Canonical weight name (e.g. "model.embed_tokens.weight") */
    velri_disk_input_kind kind;
    velri_storage_id storage_id; /* VELRI_STORAGE_INPUT [max_seq_len, dim] F32 on compute_dev */
    velri_device_id device_id;   /* Target compute device receiving staged F32 rows */
    uint32_t vocab_size;         /* Number of logical rows in table */
    uint32_t dim;                /* Output F32 columns per token (= rows_per_token * row_dim) */
    uint32_t rows_per_token;     /* 1 for token embed; e.g. 16 for PLE */
    uint32_t row_dim;            /* Columns per table row (dim / rows_per_token) */
    uint32_t max_seq_len;        /* Max active rows per step in this plan */
    uint32_t ple_layer_index;    /* 0-based PLE ordinal for VELRI_DISK_INPUT_ROW_IDS */
} velri_manifest_disk_input;

typedef struct {
    uint32_t ple_layer_index; /* 0-based PLE ordinal */
    uint32_t n_heads;         /* Number of hashed n-gram heads (<= VELRI_MAX_PLE_HEADS) */
    uint32_t max_seq_len;     /* Max active tokens per step */
    velri_storage_id row_ids_in[VELRI_MAX_PLE_HEADS]; /* One [max_seq_len] I32 INPUT per head */
} velri_manifest_ple_input;

typedef struct {
    velri_storage_id token_ids_in;
    velri_storage_id logits_out;

    velri_manifest_entry *weights;
    uint32_t num_weights;
    uint32_t cap_weights;

    velri_manifest_entry *states;
    uint32_t num_states;
    uint32_t cap_states;

    velri_manifest_disk_input *disk_inputs;
    uint32_t num_disk_inputs;
    uint32_t cap_disk_inputs;

    velri_manifest_ple_input *ple_inputs;
    uint32_t num_ple_inputs;
    uint32_t cap_ple_inputs;

    struct velri_manifest_index *index; /* O(1) hash tables, alias table & string arena. */
} velri_manifest;

void velri_manifest_init(velri_manifest *m);
void velri_manifest_destroy(velri_manifest *m);
/* weights[] lists one binding per source and device. Remote tied names also resolve here. */
const velri_manifest_entry *velri_manifest_find_weight(const velri_manifest *m, const char *name);
const velri_manifest_entry *velri_manifest_find_state(const velri_manifest *m, const char *name);
const velri_manifest_disk_input *velri_manifest_find_disk_input(const velri_manifest *m,
                                                                const char *name);

/* Checked placement resolver: only the requested placement outputs are non-null.
 * A failing resolver aborts the tensor or operation being built and sets the builder error. */
typedef velri_status (*velri_placement_resolve_fn)(
    const char *scope_path, int32_t layer_idx, void *user, velri_device_id *out_store,
    velri_device_id *out_compute);

/* Optional disk-storage query resolver for row-gathered tables (`store: "disk"`). */
typedef bool (*velri_placement_is_disk_fn)(const char *scope_path, int32_t layer_idx, void *user);

typedef struct velri_model_builder velri_model_builder;

/* Optional format-plugin linear projection hook: if `logical_weight_name` uses a custom
 * weight representation (registered via `velri_context_register_ext_op`), the callback
 * emits the required operations into `mb` (writing `[T, out_dim]` F32 into `out_or_none`
 * if valid, or allocating a new F32 scratch tensor), stores it in `*out_result`, and
 * returns `true`. Returning `false` falls back to built-in dense/W8A8 linear projections. */
typedef bool (*velri_custom_linear_fn)(velri_model_builder *mb, const char *logical_weight_name,
                                       const char *bias_name_or_null, velri_tensor x_f32,
                                       velri_tensor out_or_none, size_t out_dim, bool is_tied,
                                       void *user, velri_tensor *out_result);

/* Optional format-plugin token-embedding gather hook: if `logical_weight_name` uses a custom
 * weight representation, emits the gather operations into `mb` returning a contiguous
 * `[max_seq_len, dim]` F32 tensor (`is_seq_dynamic = true`) in `*out_result` and returns
 * `true`. Returning `false` falls back to built-in dense `VELRI_OP_GATHER`. */
typedef bool (*velri_custom_gather_fn)(velri_model_builder *mb, const char *logical_weight_name,
                                       velri_tensor ids, size_t max_seq_len, size_t vocab_size,
                                       size_t dim, void *user, velri_tensor *out_result);

/* Optional format-plugin routed MoE linear hook:
 * Projects `x_f32` (`[T, K]` or `[T, R, K]`) through `num_experts` experts named
 * `<expert_prefix>.<e>.<proj_name>.weight` selected by `topk_ids` (`[T, R]` I32),
 * optionally reducing by `topk_weights_or_none` (`[T, R]` F32) when `reduce_sum` is true.
 * Writes `[T, R, out_dim]` (if `!reduce_sum`) or `[T, out_dim]` (if `reduce_sum`) into `*out_result`
 * and returns `true`. Returning `false` falls back to built-in dense `VELRI_OP_INDEXED_LINEAR`. */
typedef bool (*velri_custom_moe_linear_fn)(
    velri_model_builder *mb, const char *expert_prefix, const char *proj_name,
    uint32_t num_experts, velri_tensor x_f32, velri_tensor topk_ids,
    velri_tensor topk_weights_or_none, size_t out_dim, bool reduce_sum,
    void *user, velri_tensor *out_result);

/* Optional format-plugin input-fused MoE gated-activation + down projection hook:
 * Consumes concatenated `[T, R, 2*M]` (or `[T, 2*M]`) `gate_up_f32`, fuses `act(gate) * up`
 * on-the-fly with the routed projection `<expert_prefix>.<e>.<proj_name>.weight`, and writes
 * `[T, out_dim]` (if `reduce_sum`) or `[T, R, out_dim]` into `*out_result`, returning `true`.
 * Returning `false` falls back to `velri_region_gated_act` + `velri_mb_try_custom_moe_linear`. */
typedef bool (*velri_custom_moe_gated_down_fn)(
    velri_model_builder *mb, const char *expert_prefix, const char *proj_name,
    uint32_t num_experts, velri_tensor gate_up_f32, velri_tensor topk_ids,
    velri_tensor topk_weights_or_none, size_t out_dim, velri_act_kind act, float clamp_limit,
    bool reduce_sum, void *user, velri_tensor *out_result);

/* Optional format-plugin fused gated MLP hook (`act(gate(x)) * up(x)`):
 * Projects `x_f32` (`[T, K]`) through two custom-represented weights (`gate_weight_name`,
 * `up_weight_name`, with optional biases) and applies `act(gate) * up` directly into
 * `[T, out_dim]` F32 in `*out_result`, returning `true`. Returning `false` falls back to
 * separate linear projections + `velri_region_gated_act`. */
typedef bool (*velri_custom_gated_mlp_fn)(
    velri_model_builder *mb, const char *gate_weight_name, const char *gate_bias_or_null,
    const char *up_weight_name, const char *up_bias_or_null, velri_tensor x_f32, size_t out_dim,
    velri_act_kind act, float clamp_limit, void *user, velri_tensor *out_result);

/* Optional format-provided predicate returning true when `logical_weight_name` is stored as a
 * dense F32/F16/BF16 2D weight (not intercepted by `velri_custom_linear_fn`). */
typedef bool (*velri_weight_is_dense_fn)(const char *logical_weight_name, void *user);

/* ---- Model Builder Lifecycle, Scopes, Hooks & Named Storage ---- */

velri_status velri_mb_create(velri_graph *graph, velri_manifest *manifest,
                             velri_device_id default_store_dev, velri_device_id default_compute_dev,
                             velri_placement_resolve_fn resolve_fn, void *resolve_user,
                             velri_model_builder **out_mb);
void velri_mb_destroy(velri_model_builder *mb);

/* Underlying `velri-lib` graph builder (does NOT invoke placement resolver). */
velri_builder *velri_mb_graph(velri_model_builder *mb);
/* Resolve current scope's compute device onto the underlying graph builder and return it. */
velri_builder *velri_mb_compute(velri_model_builder *mb);

bool velri_mb_has_manifest(const velri_model_builder *mb);
void velri_mb_set_disk_resolver(velri_model_builder *mb, velri_placement_is_disk_fn fn, void *user);
bool velri_mb_store_is_disk(const velri_model_builder *mb);
velri_status velri_mb_register_disk_input(velri_model_builder *mb, const char *name,
                                          velri_disk_input_kind kind, velri_tensor input_tensor,
                                          uint32_t vocab_size, uint32_t dim,
                                          uint32_t rows_per_token, uint32_t row_dim,
                                          uint32_t max_seq_len);
velri_status velri_mb_register_disk_input_ex(velri_model_builder *mb, const char *name,
                                             velri_disk_input_kind kind, velri_tensor input_tensor,
                                             uint32_t vocab_size, uint32_t dim,
                                             uint32_t rows_per_token, uint32_t row_dim,
                                             uint32_t max_seq_len, uint32_t ple_layer_index);
velri_status velri_mb_register_ple_input(velri_model_builder *mb, uint32_t ple_layer_index,
                                         uint32_t n_heads, uint32_t max_seq_len,
                                         const velri_storage_id *row_ids_in);
void velri_mb_set_custom_linear(velri_model_builder *mb, velri_custom_linear_fn fn, void *user);
void velri_mb_set_custom_gather(velri_model_builder *mb, velri_custom_gather_fn fn, void *user);
void velri_mb_set_custom_moe_linear(velri_model_builder *mb, velri_custom_moe_linear_fn fn,
                                    void *user);
void velri_mb_set_custom_moe_gated_down(velri_model_builder *mb,
                                        velri_custom_moe_gated_down_fn fn, void *user);
void velri_mb_set_custom_gated_mlp(velri_model_builder *mb, velri_custom_gated_mlp_fn fn,
                                   void *user);
void velri_mb_set_weight_is_dense(velri_model_builder *mb, velri_weight_is_dense_fn fn, void *user);
bool velri_mb_try_custom_moe_linear(velri_model_builder *mb, const char *expert_prefix,
                                    const char *proj_name, uint32_t num_experts, velri_tensor x_f32,
                                    velri_tensor topk_ids, velri_tensor topk_weights_or_none,
                                    size_t out_dim, bool reduce_sum, velri_tensor *out_result);
bool velri_mb_try_custom_moe_gated_down(velri_model_builder *mb, const char *expert_prefix,
                                        const char *proj_name, uint32_t num_experts,
                                        velri_tensor gate_up_f32, velri_tensor topk_ids,
                                        velri_tensor topk_weights_or_none, size_t out_dim,
                                        velri_act_kind act, float clamp_limit, bool reduce_sum,
                                        velri_tensor *out_result);
bool velri_mb_try_custom_gated_mlp(velri_model_builder *mb, const char *prefix,
                                   const char *gate_name, const char *up_name, bool has_bias,
                                   velri_tensor x_f32, size_t out_dim, velri_act_kind act,
                                   float clamp_limit, velri_tensor *out_result);
velri_status velri_mb_status(const velri_model_builder *mb);
void velri_mb_set_error(velri_model_builder *mb, velri_status err);

void velri_mb_push_scope(velri_model_builder *mb, const char *name);
void velri_mb_pop_scope(velri_model_builder *mb);
void velri_mb_push_layer(velri_model_builder *mb, int32_t layer_idx);
void velri_mb_pop_layer(velri_model_builder *mb);
/* Read the current scope's placement, returning defaults when the resolver fails or errored. */
void velri_mb_devices(const velri_model_builder *mb, velri_device_id *out_store,
                      velri_device_id *out_compute);
/* Resolve placement for graph construction and retain a failure as the builder's first error. */
velri_status velri_mb_resolve_devices(velri_model_builder *mb, velri_device_id *out_store,
                                      velri_device_id *out_compute);

velri_tensor velri_mb_weight(velri_model_builder *mb, const char *name, velri_dtype dtype,
                             uint32_t rank, const size_t *dims);
velri_tensor velri_mb_weight_shared(velri_model_builder *mb, const char *name, velri_dtype dtype,
                                    uint32_t rank, const size_t *dims);
velri_tensor velri_mb_weight_tied(velri_model_builder *mb, const char *name, const char *tie_to,
                                  velri_dtype dtype, uint32_t rank, const size_t *dims);
velri_tensor velri_mb_state(velri_model_builder *mb, const char *name, velri_dtype dtype,
                            uint32_t rank, const size_t *dims);
velri_tensor velri_mb_state_ex(velri_model_builder *mb, const char *name, velri_dtype dtype,
                               uint32_t rank, const size_t *dims, uint32_t storage_flags);

/* ---- High-Level Reusable Blocks (model- & backend-agnostic) ---- */

typedef enum {
    VELRI_NORM_LAYER = 0,
    VELRI_NORM_RMS = 1
} velri_norm_kind;

typedef struct {
    velri_norm_kind kind;
    float eps;
    bool has_bias;
    bool rms_unit_offset;
} velri_norm_spec;

typedef struct {
    const char *scope;        /* Optional scope name */
    const char *token_weight; /* Required weight tensor name */
    const char *pos_weight;   /* Optional learned positional embedding table name */
    uint32_t vocab_size;
    uint32_t max_pos;         /* Required if pos_weight != nullptr */
    uint32_t dim;
    uint32_t max_seq_len;
    velri_dtype dtype;
    float embed_scale;        /* Optional post-gather scale (0.0f or 1.0f => no scaling) */
} velri_embedding_spec;

typedef struct {
    bool enabled;
    bool freq_mode;       /* True => on-the-fly frequency mode ([2, half] + [1, 2]) */
    uint32_t rotary_dim;  /* 0 => head_dim */
    velri_rope_mode mode; /* VELRI_ROPE_HALF (0) or VELRI_ROPE_INTERLEAVED (1) */
    const char *cos_name; /* Required when enabled: shared cos/freq table manifest name */
    const char *sin_name; /* Required when enabled: shared sin/meta table manifest name */
} velri_rope_spec;

typedef struct {
    const char *scope;          /* Optional sub-scope pushed around the attention block */
    const char *kv_cache_scope; /* Optional sub-scope pushed around KV/latent cache state creation */
    const char *state_prefix;   /* Optional state name prefix inside layer (nullptr => "attn") */
    const char *qkv_name;       /* Prefix for fused QKV (expects ".weight", optional ".bias") */
    const char *q_name;         /* Prefixes for split Q/K/V (when !fused_qkv) */
    const char *k_name;
    const char *v_name;
    const char *o_name;         /* Output projection prefix */
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t max_ctx;
    uint32_t kv_cache_capacity;   /* Optional explicit physical KV rows for paged pool (0 => max_ctx) */
    uint32_t sliding_window;
    uint32_t kv_ring_step_tokens; /* Optional max step tokens for ring-KV sizing (0 => x.dims[0]) */
    float scale;                  /* 0.0f => 1.0f / sqrt(head_dim) */
    bool causal;
    bool fused_qkv;
    bool qkv_bias;              /* Bias on Q/K/V projection (or fused QKV) */
    bool o_bias;                /* Bias on output projection (decoupled from qkv_bias) */
    bool latent_kv;             /* True => cache single input `h_cache` + exact weight absorption */
    velri_rope_spec rope;       /* Optional Rotary Position Embeddings applied to Q and K */
    velri_dtype dtype;
    bool f16_kv;                /* Store dense K/V state in IEEE binary16. Zero uses activation dtype. */
    const char *q_norm_name;    /* Optional per-head Q-Norm prefix (e.g. "self_attn.q_norm") */
    const char *k_norm_name;    /* Optional per-head K-Norm prefix (e.g. "self_attn.k_norm") */
    velri_norm_spec qk_norm;    /* Used when q_norm_name or k_norm_name is non-null */
    bool gated_q;               /* True => q_proj outputs [T, n_heads, 2, head_dim] -> q & sigmoid(gate) */

    /* Optional QSA Sparse Attention Indexer (indexer_budget == 0 => dense attention). */
    const char *indexer_scope;       /* Optional sub-scope pushed inside attention (e.g. "indexer") */
    const char *indexer_keys_scope;  /* Optional state sub-scope inside indexer (e.g. "keys") */
    const char *indexer_name;        /* Module prefix inside layer (e.g. "self_attn.indexer") */
    const char *indexer_mean_w_name; /* Shared [idx_dim, compress_ratio] mean kernel weight name */
    const char *indexer_cos_name;    /* Shared shifted RoPE cos table [max_ctx, rotary_dim/2] */
    const char *indexer_sin_name;    /* Shared shifted RoPE sin table [max_ctx, rotary_dim/2] */
    uint32_t indexer_n_heads;
    uint32_t indexer_kv_heads;       /* Must be 1 when enabled */
    uint32_t indexer_head_dim;
    uint32_t indexer_budget;
    uint32_t indexer_compress_ratio;
} velri_attention_spec;

typedef struct {
    const char *scope;       /* Optional sub-scope */
    const char *gate_name;   /* Prefix for gate proj (when is_gated) */
    const char *up_name;     /* Prefix for up/fc proj */
    const char *down_name;   /* Prefix for down/output proj */
    uint32_t intermediate_size;
    velri_act_kind act;
    float clamp_limit;
    bool is_gated;
    bool has_bias;
    velri_dtype dtype;
} velri_mlp_spec;

typedef struct {
    const char *scope;            /* Optional container scope (e.g. "moe") */
    const char *routed_scope;     /* Optional scope for routed experts (e.g. "routed-experts") */
    const char *shared_scope;     /* Optional scope for shared expert (e.g. "shared-expert") */
    const char *router_name;      /* Router linear prefix (e.g. "mlp.gate") */
    const char *experts_prefix;   /* Experts prefix (e.g. "mlp.experts") */
    const char *shared_prefix;    /* Shared expert prefix (e.g. "mlp.shared_expert") */
    const char *shared_gate_name; /* Optional shared expert gate prefix (e.g. "mlp.shared_expert_gate") */
    uint32_t num_experts;
    uint32_t num_experts_per_tok;
    uint32_t moe_intermediate_size;
    uint32_t shared_intermediate_size; /* 0 => no shared expert */
    velri_act_kind act;
    bool norm_topk_prob;
    velri_dtype dtype;
} velri_moe_spec;

typedef struct {
    const char *scope; /* Optional scope name */
    uint32_t hc_count;
    uint32_t hc_lowrank;
    float eps;
    velri_dtype dtype;
    bool has_inject;   /* True => compute 2*sigmoid(block_inject_weight @ xn / hc); False => final mixer */
} velri_hc_spec;

typedef struct {
    const char *scope;           /* Optional sub-scope (e.g. "gdn") */
    const char *module_name;     /* Module prefix inside layer (e.g. "linear_attn") */
    const char *state_prefix;    /* Optional state prefix inside layer (nullptr => module_name) */
    uint32_t n_k_heads;
    uint32_t n_v_heads;
    uint32_t head_dim_k;
    uint32_t head_dim_v;
    uint32_t conv_kernel_size;
    float norm_eps;
    velri_act_kind output_gate_act; /* VELRI_ACT_SIGMOID (Qwen4) or VELRI_ACT_SILU (Qwen3.5) */
    velri_dtype dtype;
} velri_gdn_spec;

typedef struct {
    const char *scope;       /* Optional outer scope (e.g. "ple") */
    const char *table_scope; /* Optional table sub-scope (e.g. "table") */
    const char *module_name; /* Module prefix inside layer (e.g. "ple") */
    const char *state_prefix;/* Optional state prefix inside layer (nullptr => module_name) */
    uint32_t ple_layer_index;
    uint32_t hc_count;
    uint32_t hidden_size;
    uint32_t ple_embed_dim;
    uint32_t n_heads;          /* (ngram_size - 1) * heads_per_ngram */
    uint32_t table_vocab_size; /* Padded n-gram table rows */
    uint32_t conv_kernel_size;
    uint32_t conv_dilation;    /* ngram_size */
    uint32_t max_seq_len;
    float norm_eps;
    velri_dtype dtype;
} velri_ple_spec;

typedef struct {
    const char *scope;       /* Optional container scope around the layer */
    const char *attn_scope;  /* Optional scope around norm1 + attention + residual add */
    const char *mlp_scope;   /* Optional scope around norm2 + mlp + residual add */
    const char *norm1_name;  /* Prefix inside layer (e.g. "ln_1") */
    const char *norm2_name;  /* Prefix inside layer (e.g. "ln_2") */
    const char *post_attn_norm_name; /* Optional post-attention norm (e.g. Gemma-2/3 4-norm) */
    const char *post_mlp_norm_name;  /* Optional post-MLP norm (e.g. Gemma-2/3 4-norm) */
    velri_norm_spec norm;
    velri_attention_spec attn;
    velri_mlp_spec mlp;
    bool last_row_only;      /* Return the last active row. Attention still updates the entire KV cache. */
} velri_layer_spec;

typedef struct {
    const char *scope;       /* Optional scope name */
    const char *norm_name;   /* Optional final norm prefix (e.g. "transformer.ln_f") */
    velri_norm_spec norm;
    const char *weight_name; /* Weight tensor name if untied (e.g. "lm_head.weight") */
    const char *tie_to;      /* Optional existing weight name to share (e.g. "transformer.wte.weight") */
    uint32_t vocab_size;
    uint32_t dim;
    velri_dtype dtype;
    bool full_seq_logits;    /* False (default) => last-row [1, vocab]; True => full [max_seq, vocab] */
    bool has_bias;           /* Optional bias on untied LM head */
} velri_lm_head_spec;

/* Named normalization block (LayerNorm or RMSNorm with automatic weight/bias registration). */
velri_tensor velri_block_norm(velri_model_builder *mb, velri_tensor x, const char *prefix,
                              const char *norm_name, const velri_norm_spec *spec);
velri_tensor velri_block_norm_inplace(velri_model_builder *mb, velri_tensor x, const char *prefix,
                                      const char *norm_name, const velri_norm_spec *spec);

/* Named linear projection block (registers `<prefix>.<proj_name>.weight` + optional `.bias`). */
velri_tensor velri_block_linear(velri_model_builder *mb, velri_tensor x, const char *prefix,
                                const char *proj_name, velri_dtype w_dtype, size_t out_dim,
                                bool has_bias);

/* Creates INPUT token_ids [max_seq_len] (recorded in manifest->token_ids_in) and embeds tokens (+ optional pos). */
velri_tensor velri_block_embedding(velri_model_builder *mb, const velri_embedding_spec *spec);

/* Dense attention wrapper: fused or split Q/K/V proj -> k/v_cache -> velri_region_sdpa -> o_proj. */
velri_tensor velri_block_dense_attention(velri_model_builder *mb, velri_tensor x,
                                         const char *prefix, const velri_attention_spec *spec);

/* Latent weight-absorbed attention wrapper: Q proj -> BatchedLinear(Q, W_K) -> single h_cache ->
 * velri_region_sdpa (K==V==h_cache) -> BatchedLinear(h_bar, W_V, b_V) -> o_proj. */
velri_tensor velri_block_latent_attention(velri_model_builder *mb, velri_tensor x,
                                          velri_tensor h_lat, const char *prefix,
                                          const velri_attention_spec *spec);

/* Convenience attention dispatcher selecting dense vs latent wrapper based on `spec->latent_kv`. */
velri_tensor velri_block_attention(velri_model_builder *mb, velri_tensor x, const char *prefix,
                                   const velri_attention_spec *spec);

/* MLP block: standard 2-linear (in-place act) or gated 3-linear (in-place gated act). */
velri_tensor velri_block_mlp(velri_model_builder *mb, velri_tensor x, const char *prefix,
                             const velri_mlp_spec *spec);

/* Mixture-of-Experts MLP block: Top-K router + routed experts (VTQ or dense) + optional gated shared expert. */
velri_tensor velri_block_moe(velri_model_builder *mb, velri_tensor x, const char *prefix,
                             const velri_moe_spec *spec);

/* Hyper-Connections blocks: expand [T, D] -> [T, hc*D], gated residual mix (+ inject), and combine. */
velri_tensor velri_block_hc_expand(velri_model_builder *mb, velri_tensor x, uint32_t hc_count);
velri_tensor velri_block_hc_mix(velri_model_builder *mb, velri_tensor res_hc, const char *prefix,
                                const char *hc_name, const velri_hc_spec *spec,
                                velri_tensor *out_inject_or_null);
velri_tensor velri_block_hc_combine(velri_model_builder *mb, velri_tensor res_hc,
                                    velri_tensor block_out, velri_tensor inject, uint32_t hc_count);

/* GatedDeltaNet linear-attention block (Conv1D + DeltaRule + per-head gated RMSNorm + out_proj). */
velri_tensor velri_block_gdn(velri_model_builder *mb, velri_tensor x, const char *prefix,
                             const velri_gdn_spec *spec);

/* Optional N-gram Per-Layer Embedding (PLE) injection block (supports `store: "disk"` and RAM/VRAM tables). */
velri_tensor velri_block_ple(velri_model_builder *mb, velri_tensor hidden_hc, const char *prefix,
                             const velri_ple_spec *spec);

/* Generic pre-norm transformer layer: norm1 -> attention -> residual += -> norm2 -> mlp -> residual +=. */
velri_tensor velri_layer_pre_norm(velri_model_builder *mb, velri_tensor x,
                                  const char *layer_prefix, uint32_t layer_idx,
                                  const velri_layer_spec *spec);

/* Output LM head: optional copy_last_row -> optional final norm -> linear into OUTPUT logits. */
velri_tensor velri_block_lm_head(velri_model_builder *mb, velri_tensor x,
                                 const velri_lm_head_spec *spec);

#endif /* VELRI_BLOCKS_BLOCKS_H */
