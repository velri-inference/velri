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
    VELRI_MANIFEST_NAME_MAX = 128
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
} velri_manifest_entry;

static inline const char *velri_manifest_weight_source(const velri_manifest_entry *entry) {
    if (!entry) {
        return "";
    }
    return (entry->source_name && entry->source_name[0]) ? entry->source_name
                                                         : (entry->name ? entry->name : "");
}

typedef struct {
    velri_storage_id token_ids_in;
    velri_storage_id logits_out;

    velri_manifest_entry *weights;
    uint32_t num_weights;
    uint32_t cap_weights;

    velri_manifest_entry *states;
    uint32_t num_states;
    uint32_t cap_states;

    struct velri_manifest_index *index; /* O(1) hash tables, alias table & string arena. */
} velri_manifest;

void velri_manifest_init(velri_manifest *m);
void velri_manifest_destroy(velri_manifest *m);
/* weights[] lists one binding per source and device. Remote tied names also resolve here. */
const velri_manifest_entry *velri_manifest_find_weight(const velri_manifest *m, const char *name);
const velri_manifest_entry *velri_manifest_find_state(const velri_manifest *m, const char *name);

/* Checked placement resolver: only the requested placement outputs are non-null.
 * A failing resolver aborts the tensor or operation being built and sets the builder error. */
typedef velri_status (*velri_placement_resolve_fn)(
    const char *scope_path, int32_t layer_idx, void *user, velri_device_id *out_store,
    velri_device_id *out_compute);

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
void velri_mb_set_custom_linear(velri_model_builder *mb, velri_custom_linear_fn fn, void *user);
void velri_mb_set_custom_gather(velri_model_builder *mb, velri_custom_gather_fn fn, void *user);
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
    uint32_t rotary_dim;  /* 0 => head_dim */
    velri_rope_mode mode; /* VELRI_ROPE_HALF (0) or VELRI_ROPE_INTERLEAVED (1) */
    const char *cos_name; /* Required when enabled: shared cos table manifest name */
    const char *sin_name; /* Required when enabled: shared sin table manifest name */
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

typedef struct {
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim_k;     /* Key/query dim d_k (1..VELRI_ATTN_MAX_HEAD_DIM) */
    uint32_t head_dim_v;     /* Value/output dim d_v (0 => head_dim_k) */
    uint32_t sliding_window;
    uint32_t max_ctx;        /* Logical max_ctx when ring_kv==true (0 => cache_len) */
    float scale;             /* 0.0f => 1.0f / sqrt(head_dim_k) */
    bool causal;
    bool ring_kv;            /* True => KV cache is a ring buffer indexed mod cache_len */
    bool inplace_q;          /* Write output in-place into `q` when head_dim_k == head_dim_v */
} velri_attention_core_spec;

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

/* Unified attention core block: appends K/V into cache (supports d_k != d_v & shared K==V cache)
 * and computes scaled dot-product online-softmax attention via `velri_region_sdpa`. */
velri_tensor velri_block_attention_core(velri_model_builder *mb, velri_tensor q, velri_tensor k_in,
                                        velri_tensor v_in, velri_tensor k_cache,
                                        velri_tensor v_cache,
                                        const velri_attention_core_spec *spec);

/* Dense attention wrapper: fused or split Q/K/V proj -> k/v_cache -> attention_core -> o_proj. */
velri_tensor velri_block_dense_attention(velri_model_builder *mb, velri_tensor x,
                                         const char *prefix, const velri_attention_spec *spec);

/* Latent weight-absorbed attention wrapper: Q proj -> BatchedLinear(Q, W_K) -> single h_cache ->
 * unified attention_core (K==V==h_cache) -> BatchedLinear(h_bar, W_V, b_V) -> o_proj. */
velri_tensor velri_block_latent_attention(velri_model_builder *mb, velri_tensor x,
                                          velri_tensor h_lat, const char *prefix,
                                          const velri_attention_spec *spec);

/* Convenience attention dispatcher selecting dense vs latent wrapper based on `spec->latent_kv`. */
velri_tensor velri_block_attention(velri_model_builder *mb, velri_tensor x, const char *prefix,
                                   const velri_attention_spec *spec);

/* MLP block: standard 2-linear (in-place act) or gated 3-linear (in-place gated act). */
velri_tensor velri_block_mlp(velri_model_builder *mb, velri_tensor x, const char *prefix,
                             const velri_mlp_spec *spec);

/* Generic pre-norm transformer layer: norm1 -> attention -> residual += -> norm2 -> mlp -> residual +=. */
velri_tensor velri_layer_pre_norm(velri_model_builder *mb, velri_tensor x,
                                  const char *layer_prefix, uint32_t layer_idx,
                                  const velri_layer_spec *spec);

/* Output LM head: optional copy_last_row -> optional final norm -> linear into OUTPUT logits. */
velri_tensor velri_block_lm_head(velri_model_builder *mb, velri_tensor x,
                                 const velri_lm_head_spec *spec);

#endif /* VELRI_BLOCKS_BLOCKS_H */
