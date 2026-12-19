#ifndef VELRI_H
#define VELRI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Velri Engine Public C23 API (`docs/EN/api.md`).
 *
 * Design guarantees:
 *   - Pure C23 header with zero backend, GPU, SIMD, or third-party types.
 *   - Strict opaque handle hierarchy: `velri_ctx` -> `velri_model` -> `velri_program` ->
 *     `velri_session`. Destroying a parent with live dependents returns `VELRI_RC_ERR_BUSY`.
 *   - Never calls `abort`/`exit` and never uses `longjmp`. Every fallible function returns a
 *     `velri_rc` status code and records thread-safe diagnostic context on `velri_ctx`.
 *   - Synchronous `velri_session_step` with 0 B hot-path heap/device allocations and explicit
 *     buffer ownership/lifetime rules.
 *
 * Thread safety:
 *   - `velri_ctx`: safe to query and create child `velri_model`/`velri_program` concurrently;
 *     `velri_ctx_destroy` must be serialized against all operations on `ctx`.
 *   - `velri_model`: immutable once a `velri_program` is prepared from it; safe to share across
 *     multiple programs and threads. `velri_model_bind_weight` is rejected with `VELRI_RC_ERR_BUSY`
 *     while any dependent `velri_program` is alive. Binding a weight also takes exclusive access.
 *     A competing bind or prepare may return `VELRI_RC_ERR_BUSY`. Serialize destruction with
 *     all other operations on the same model.
 *   - `velri_program`: immutable after `velri_program_prepare`; safe to share across multiple
 *     concurrent `velri_session`s.
 *   - `velri_session`: at most one call (`step` / `reset`) may run concurrently on a given
 *     session (concurrent `step`/`reset` returns `VELRI_RC_ERR_BUSY`); `velri_session_destroy`
 *     must be serialized against all other calls on that session. Independent sessions on the
 *     same `velri_program` / `velri_ctx` may execute concurrently.
 *   - `velri_cancel`: `velri_cancel_trigger` and `velri_cancel_triggered` are lock-free and safe
 *     to invoke from any thread while a `velri_session_step` is in flight. `velri_cancel_reset`
 *     is atomic (`memory_order_release`).
 */

typedef struct velri_config velri_config;
typedef struct velri_ctx velri_ctx;
typedef struct velri_model velri_model;
typedef struct velri_program velri_program;
typedef struct velri_session velri_session;
typedef struct velri_cancel velri_cancel;
typedef struct velri_tokenizer velri_tokenizer;

/* ---- Status Codes & Diagnostics ---- */

typedef enum {
    VELRI_RC_OK = 0,
    VELRI_RC_ERR_INVALID = 1,
    VELRI_RC_ERR_OVERFLOW = 2,
    VELRI_RC_ERR_UNSUPPORTED = 3,
    VELRI_RC_ERR_NOMEM = 4,
    VELRI_RC_ERR_CANCELLED = 5,
    VELRI_RC_ERR_EXEC = 6,
    VELRI_RC_ERR_BUSY = 7,
    VELRI_RC_ERR_NOT_FOUND = 8,
    VELRI_RC_ERR_IO = 9
} velri_rc;

/*
 * Minimal Zero-Dependency Streaming C23 JSON Scanner (RFC 8259).
 *
 * Guarantees:
 *   - 0 B heap allocations across all operations.
 *   - Works directly on non-null-terminated `(data, len)` buffers.
 *   - Non-recursive `velri_json_skip` bounded by `VELRI_JSON_MAX_DEPTH`.
 *   - Strict RFC 8259 validation (strings, UTF-16 surrogates, numbers, trailing commas/garbage).
 */

enum {
    VELRI_JSON_MAX_DEPTH = 64,
    VELRI_JSON_ERR_MSG_MAX = 160
};

typedef enum {
    VELRI_JSON_INVALID = 0,
    VELRI_JSON_OBJECT,
    VELRI_JSON_ARRAY,
    VELRI_JSON_STRING,
    VELRI_JSON_NUMBER,
    VELRI_JSON_BOOL,
    VELRI_JSON_NULL
} velri_json_type;

/* Zero-copy raw JSON string slice (content between quotes, unescaped on demand). */
typedef struct {
    const char *ptr;
    size_t len;
    bool has_escapes;
} velri_json_str;

typedef struct {
    bool first;
    bool done;
} velri_json_iter;

typedef struct {
    const char *data;
    size_t len;
    size_t pos;
    uint32_t depth;
    uint32_t line;
    uint32_t col;
    size_t err_offset;
    char err_msg[VELRI_JSON_ERR_MSG_MAX];
} velri_json_reader;

void velri_json_init(velri_json_reader *r, const char *data, size_t len);

/* Inspect the type of the next JSON value (skipping leading whitespace). */
velri_json_type velri_json_peek(velri_json_reader *r);

/* Object iteration: begin_object -> loop next_member until !has_more. */
velri_rc velri_json_begin_object(velri_json_reader *r, velri_json_iter *it);
velri_rc velri_json_next_member(velri_json_reader *r, velri_json_iter *it,
                                velri_json_str *out_key, bool *out_has_more);

/* Array iteration: begin_array -> loop next_elem until !has_more. */
velri_rc velri_json_begin_array(velri_json_reader *r, velri_json_iter *it);
velri_rc velri_json_next_elem(velri_json_reader *r, velri_json_iter *it, bool *out_has_more);

/* Scalar readers. */
velri_rc velri_json_read_string(velri_json_reader *r, velri_json_str *out);
velri_rc velri_json_read_string_buf(velri_json_reader *r, char *dst, size_t dst_cap,
                                    size_t *out_len);
velri_rc velri_json_read_i64(velri_json_reader *r, int64_t *out);
velri_rc velri_json_read_u64(velri_json_reader *r, uint64_t *out);
velri_rc velri_json_read_f64(velri_json_reader *r, double *out);
velri_rc velri_json_read_bool(velri_json_reader *r, bool *out);
velri_rc velri_json_read_null(velri_json_reader *r);

/* Non-recursive O(n), 0 B-allocation skip of any valid JSON value. */
velri_rc velri_json_skip(velri_json_reader *r);

/* Ensure only whitespace remains after the top-level JSON value. */
velri_rc velri_json_finish(velri_json_reader *r);

/* String & UTF-8 helpers (handling escape decoding when `s.has_escapes` is true). */
velri_rc velri_json_str_decode(velri_json_str s, char *dst, size_t dst_cap, size_t *out_len);
bool velri_json_str_eq(velri_json_str s, const char *lit);

/* Sink callback invoked sequentially by `velri_json_write_str` to emit JSON string chunks. */
typedef bool (*velri_json_write_fn)(void *ctx, const char *data, size_t len);

/* Write `s[0..len)` as an RFC 8259 JSON string literal via `write_fn` (0 B heap allocs), escaping
 * control characters and replacing any invalid/truncated UTF-8 byte sequence with U+FFFD. */
bool velri_json_write_str(const char *s, size_t len, velri_json_write_fn write_fn, void *ctx);

const char *velri_rc_str(velri_rc rc);

/* Engine semantic version string generated from CMake PROJECT_VERSION. */
const char *velri_version_string(void);

/* Monotonic steady clock in nanoseconds for latency/throughput measurements. */
uint64_t velri_monotonic_ns(void);

/* ---- Cancellation Handle ---- */

velri_rc velri_cancel_create(velri_cancel **out_cancel);
void velri_cancel_destroy(velri_cancel *cancel);
void velri_cancel_trigger(velri_cancel *cancel);
void velri_cancel_reset(velri_cancel *cancel);
bool velri_cancel_triggered(const velri_cancel *cancel);

/* ---- Context (Devices, Generic Backend Options, Diagnostics) ---- */

typedef struct {
    const char *backend_name; /* Target backend name (e.g. "cpu", "vulkan", "metal") */
    const char *key;          /* Backend-private option key */
    const char *value;        /* Option value as UTF-8 string */
} velri_backend_opt;

typedef struct {
    /* Optional backend allowlist (nullptr / 0 => open all compiled-in backends). */
    const char *const *backends;
    uint32_t num_backends;
    /* Optional generic key-value options forwarded to owning backend bricks. */
    const velri_backend_opt *backend_options;
    uint32_t num_backend_options;
} velri_ctx_options;

typedef struct {
    uint32_t device_id;
    uint32_t local_index;
    char backend_name[32];
    char device_name[128];
    bool is_host_memory;
    bool is_uma;
    uint64_t total_memory_bytes; /* 0 when unknown */
    uint32_t worker_count;       /* Host pool size including caller; 0 for accelerators */
} velri_device_info;

/* `opts` may be nullptr for defaults (all compiled-in backends with default options). */
velri_rc velri_ctx_create(const velri_ctx_options *opts, velri_ctx **out_ctx);

/* Parse and validate an engine JSON config once; reuse across context, model, and program setup. */
velri_rc velri_config_parse(const char *json, size_t json_len, velri_config **out_cfg,
                            char *err_msg, size_t err_cap);
void velri_config_destroy(velri_config *cfg);

/* Apply JSON `backends.*` options before opening backend devices. Accepts a full engine config or
 * a backend-only object. Explicit `opts->backend_options` and JSON options for the same
 * `(backend_name, key)` must agree. JSON is borrowed for the call; `err_msg` is optional. */
velri_rc velri_ctx_create_from_json(const velri_ctx_options *opts, const char *json, size_t json_len,
                                    velri_ctx **out_ctx, char *err_msg, size_t err_cap);
velri_rc velri_ctx_create_from_config(const velri_ctx_options *opts, const velri_config *cfg,
                                      velri_ctx **out_ctx, char *err_msg, size_t err_cap);

/* Fails with `VELRI_RC_ERR_BUSY` (leaving `ctx` alive) if any Model or Program still depends on it. */
velri_rc velri_ctx_destroy(velri_ctx *ctx);

uint32_t velri_ctx_device_count(const velri_ctx *ctx);
velri_rc velri_ctx_device_info(const velri_ctx *ctx, uint32_t device_id,
                               velri_device_info *out_info);

/* Returns a thread-local copy of the last diagnostic message recorded on `ctx` (never nullptr). */
const char *velri_ctx_last_error(const velri_ctx *ctx);

/* ---- Model (Topology, Metadata, Immutable Weight Registry) ---- */

typedef enum {
    VELRI_ARCH_GPT2 = 0,
    VELRI_ARCH_LLAMA = 1,
    VELRI_ARCH_QWEN4 = 2,
    VELRI_ARCH_ID_MAX = INT32_MAX /* Upper bound for architecture IDs. */
} velri_arch;

/* Look up a compiled-in architecture by its exact name. Returns VELRI_RC_ERR_NOT_FOUND
 * for an unknown name and writes out_arch only on success. */
velri_rc velri_arch_from_name(const char *name, velri_arch *out_arch);

/* Return the canonical registered name for `arch`, or nullptr if unknown. */
const char *velri_arch_name(velri_arch arch);

typedef enum {
    VELRI_TYPE_F32 = 0,
    VELRI_TYPE_F16 = 1,
    VELRI_TYPE_BF16 = 2,
    /* Bind linear .weight as row-major int8_t [out,in] and .weight_scale as float [out].
     * Each output channel represents weight[i,j] * weight_scale[i]. Activations are
     * quantized per token. Embeddings, norms, biases and a tied output head use F32. */
    VELRI_TYPE_W8A8 = 3
} velri_type;

typedef enum {
    VELRI_ACTIVATION_SILU = 0,
    VELRI_ACTIVATION_GELU_TANH = 1,
    VELRI_ACTIVATION_RELU2 = 2,
    VELRI_ACTIVATION_GELU_EXACT = 3,
    VELRI_ACTIVATION_RELU = 4
} velri_activation;

typedef enum {
    VELRI_ROTARY_HALF = 0,
    VELRI_ROTARY_INTERLEAVED = 1
} velri_rotary_mode;

typedef enum {
    VELRI_ROPE_SCALING_NONE = 0,
    VELRI_ROPE_SCALING_LINEAR = 1,
    VELRI_ROPE_SCALING_LLAMA3 = 2,
    VELRI_ROPE_SCALING_YARN = 3,
    VELRI_ROPE_SCALING_DYNAMIC = 4
} velri_rope_scaling_type;

enum {
    VELRI_MAX_LAYERS = 256U,
    VELRI_MAX_PLE_LAYERS = 8U
};

typedef enum {
    VELRI_LAYER_FULL_ATTN = 0,
    VELRI_LAYER_LINEAR_ATTN = 1
} velri_layer_type;

typedef struct {
    velri_arch arch;
    uint32_t vocab_size;
    uint32_t max_position_embeddings;
    uint32_t hidden_size;
    uint32_t num_hidden_layers;
    uint32_t num_attention_heads;
    uint32_t num_key_value_heads; /* 0 => num_attention_heads */
    uint32_t head_dim;            /* 0 => hidden_size / num_attention_heads */
    uint32_t intermediate_size;
    uint32_t sliding_window;      /* 0 => full causal context */
    float norm_eps;               /* 0.0f => 1e-5f */
    velri_activation hidden_act;
    bool tie_word_embeddings;
    velri_type weight_type;
    bool is_quantized; /* True for container-quantized models (e.g. VTQ Trellis) */

    /* RoPE and Q/K/V bias options (used by RoPE architectures). */
    float rope_theta;             /* 0.0f => 10000.0f */
    uint32_t rotary_dim;          /* 0 => head_dim */
    velri_rotary_mode rope_mode;
    velri_rope_scaling_type rope_scaling_type;
    float rope_scaling_factor;       /* > 0 when scaling != NONE */
    float rope_low_freq_factor;      /* Llama-3 scaling (default 1.0) */
    float rope_high_freq_factor;     /* Llama-3 scaling (default 4.0) */
    uint32_t rope_original_max_pos;  /* Llama-3 / YaRN / Dynamic scaling */
    bool qkv_bias;

    /* Extended zero-default geometry options (Qwen3, Gemma-2/3, Phi-3/4, YaRN, hybrid sliding). */
    bool o_bias;
    bool mlp_bias;
    bool fused_qkv;
    bool qk_norm;                    /* Per-head RMSNorm on Q and K before RoPE */
    bool rms_unit_offset;            /* (1 + w) * rms(x) convention (Gemma family) */
    bool post_layer_norms;           /* 4 norms/layer: pre+post attn and pre+post MLP (Gemma-2/3) */
    float embed_scale;               /* 0.0f or 1.0f => disabled; e.g. sqrt(hidden_size) */
    float mlp_clamp;                 /* 0.0f => disabled; symmetric activation clamp */
    float attn_logit_softcap;        /* 0.0f => disabled */
    float final_logit_softcap;       /* 0.0f => disabled */
    float query_pre_attn_scalar;     /* 0.0f => head_dim (scale = 1/sqrt(scalar)) */
    float rope_local_theta;          /* 0.0f => same as rope_theta (dual local/global RoPE) */
    uint32_t sliding_window_pattern; /* 0 => uniform; N => every N-th layer is global full-attn */
    float rope_yarn_beta_fast;       /* 0.0f => 32.0f */
    float rope_yarn_beta_slow;       /* 0.0f => 1.0f */
    float rope_yarn_mscale;          /* 0.0f => auto */

    /* Hybrid recurrent/attention, Hyper-Connections, MoE, QSA Indexer & PLE (zero-default). */
    uint8_t layer_types[VELRI_MAX_LAYERS]; /* velri_layer_type per layer (0 = full/indexed, 1 = linear) */
    uint32_t full_attention_interval;      /* Fallback if layer_types all 0: every N-th layer is full */
    bool attn_gated_q;                     /* q_proj outputs [q | gate] interleaved per head (2*n_heads*D) */

    /* Hyper-Connections (hc_count <= 1 => standard single residual stream). */
    uint32_t hc_count;
    uint32_t hc_lowrank;

    /* Linear attention (GatedDeltaNet). */
    uint32_t linear_conv_kernel_dim;
    uint32_t linear_key_head_dim;
    uint32_t linear_value_head_dim;
    uint32_t linear_num_key_heads;
    uint32_t linear_num_value_heads;
    bool linear_output_gate_sigmoid; /* True => sigmoid (Qwen4); False => hidden_act/silu */

    /* Mixture-of-Experts (num_experts == 0 => dense MLP). */
    uint32_t num_experts;
    uint32_t num_experts_per_tok;
    uint32_t moe_intermediate_size;
    uint32_t shared_expert_intermediate_size;
    bool norm_topk_prob;
    bool has_shared_expert_gate;

    /* QSA Sparse Attention Indexer (indexer_budget == 0 => dense attention). */
    uint32_t indexer_n_heads;
    uint32_t indexer_kv_heads;
    uint32_t indexer_head_dim;
    uint32_t indexer_budget;
    uint32_t indexer_compress_ratio;

    /* Optional N-gram Per-Layer Embeddings (ple_num_layers == 0 => disabled). */
    uint32_t ple_num_layers;
    uint32_t ple_layer_ids[VELRI_MAX_PLE_LAYERS]; /* 1-indexed HF layer IDs (e.g. [2] => layer 1) */
    uint32_t ple_embed_dim;
    uint32_t ple_conv_kernel_size;
    uint32_t ngram_size;
    uint32_t heads_per_ngram;
    uint32_t ngram_vocab_size_base;
    uint32_t make_ngram_vocab_size_divisible_by;
    uint32_t ple_seed;
    int32_t eos_token_id;
} velri_model_desc;

velri_rc velri_model_create_synthetic(velri_ctx *ctx, const velri_model_desc *desc,
                                      velri_model **out_model);

/* Load a model container file (format detected by magic bytes; automatically loads all shards
 * when given any shard path like `model-00001-of-00004.vtq`). Directories are rejected. */
velri_rc velri_model_load_file(velri_ctx *ctx, const char *path, velri_model **out_model);

/* Parse `model.path` from an engine JSON config and load the model container (including shards). */
velri_rc velri_model_load_from_config(velri_ctx *ctx, const char *config_json,
                                      size_t config_json_len, velri_model **out_model);

/* Fails with `VELRI_RC_ERR_BUSY` (leaving `model` alive) if any Program still depends on it. */
velri_rc velri_model_destroy(velri_model *model);

/*
 * Register an immutable host weight buffer by canonical tensor name.
 *
 * Ownership & lifetime: `host_data` is BORROWED (zero-copy) and must remain valid and unmodified
 * for the entire lifetime of `model` and all `velri_program`s prepared from it.
 * Fails with `VELRI_RC_ERR_BUSY` if any `velri_program` currently depends on `model`.
 */
velri_rc velri_model_bind_weight(velri_model *model, const char *name, const void *host_data,
                                 size_t byte_size);

uint32_t velri_model_weight_count(const velri_model *model);
velri_rc velri_model_get_desc(const velri_model *model, velri_model_desc *out_desc);

/* ---- Program (Validated Execution Plan, Cascading Placement, Memory Accounting) ---- */

enum { VELRI_PROGRAM_MAX_DEVICES = 16 };

typedef enum {
    VELRI_PREPARE_STAGE_PLAN = 0,    /* Graph build, plan lowering & backend pipelines */
    VELRI_PREPARE_STAGE_WEIGHTS = 1, /* Streaming/uploading weights to target devices */
    VELRI_PREPARE_STAGE_DONE = 2     /* Program preparation finished */
} velri_prepare_stage;

typedef void (*velri_prepare_progress_fn)(void *user_ctx, velri_prepare_stage stage,
                                          uint64_t bytes_done, uint64_t bytes_total,
                                          uint32_t tensors_done, uint32_t tensors_total);

typedef struct {
    uint32_t max_ctx;            /* 0 => from JSON config or model `max_position_embeddings` */
    uint32_t prefill_chunk_size; /* 0 => from JSON config or default `min(max_ctx, 512)` */
    bool allow_host_fallback;    /* Default false: unsupported op on chosen device returns error */
    bool strict_layer_selectors; /* Default false: selectors beyond model layers are noted, not fatal */
    bool latent_kv;              /* Enable weight-absorbed single-cache latent KV attention */
    bool dry_run;                /* True => compute placement & memory report with 0 B device allocs / weight I/O */
    const velri_config *config;  /* Optional pre-parsed config (preferred over `placement_json`) */
    const char *placement_json;  /* Optional UTF-8 JSON config (borrowed during `prepare` only) */
    size_t placement_json_len;   /* Byte length of `placement_json` (0 when nullptr) */
    velri_prepare_progress_fn progress_cb; /* Optional preparation progress callback */
    void *progress_ctx;                    /* Borrowed user context passed to `progress_cb` */
} velri_program_options;

enum { VELRI_SERVER_MAX_CONCURRENT_REQUESTS = 64U };

typedef struct {
    char host[256];                   /* Default: "127.0.0.1" */
    uint16_t port;                    /* Default: 8080 */
    uint32_t max_concurrent_requests; /* Default: 1 (max VELRI_SERVER_MAX_CONCURRENT_REQUESTS) */
    char model_path[512];             /* `model.path` from config (empty if omitted) */
    char chat_template[64];           /* `chat-template.name` override (empty => "auto") */
    bool enable_thinking;             /* `chat-template.kwargs.enable_thinking` (default: true) */
} velri_server_config;

/* Extract `server`, `chat-template`, and `model.path` settings from a pre-parsed config.
 * Passing `cfg == nullptr` populates the canonical server defaults. */
velri_rc velri_config_get_server(const velri_config *cfg, velri_server_config *out_cfg);

typedef struct {
    uint32_t device_id;
    bool is_uma;
    size_t weight_bytes;           /* Physical weight bytes (1x, shared across decode+prefill) */
    size_t state_bytes;            /* Per-session persistent state bytes (1x, shared across decode+prefill) */
    size_t input_output_bytes;     /* Per-session IO arena bytes (sum across concurrently live plans) */
    size_t scratch_packed_bytes;   /* Per-session packed scratch bytes (sum across live plans) */
    size_t scratch_unpacked_bytes; /* Sum of declared scratch storages */
    size_t allocator_overhead_bytes;
} velri_program_device_mem;

enum {
    VELRI_PROGRAM_MAX_REPLICATED_WEIGHTS = 8,
    VELRI_PROGRAM_MAX_OUT_OF_RANGE_SELECTORS = 8
};

typedef struct {
    char raw_key[64];   /* Layer selector text (e.g. "32-47") */
    uint32_t max_layer; /* Highest referenced layer index (>= model num_hidden_layers) */
} velri_out_of_range_selector_info;

typedef struct {
    char name[128];        /* Replicated weight entry (e.g. "lm_head.weight") */
    char source_name[128]; /* Source shared/tied weight (e.g. "transformer.wte.weight") */
    uint32_t source_device_id;
    uint32_t replica_device_id;
    size_t byte_size;
} velri_replicated_weight_info;

typedef struct {
    uint32_t num_devices;
    velri_program_device_mem devices[VELRI_PROGRAM_MAX_DEVICES];
    size_t ram_staging_bytes;
    uint32_t num_ram_transfers_decode;
    uint32_t num_ram_transfers_prefill;
    size_t total_physical_bytes; /* Exact de-duplicated concurrent budget (1x weights + 1x state) */
    size_t disk_bytes;           /* File-backed random-access table bytes (`store: "disk"`; direct I/O buffers in ram_staging_bytes) */
    bool has_distinct_prefill_plan;
    uint32_t max_ctx;
    uint32_t prefill_chunk_size;
    uint32_t num_replicated_weights; /* Cross-device tied/shared weight replicas in this program */
    size_t replicated_weight_bytes;  /* Extra physical bytes caused by cross-device replication */
    velri_replicated_weight_info replicated_weights[VELRI_PROGRAM_MAX_REPLICATED_WEIGHTS];
    uint32_t num_out_of_range_selectors; /* Layer selectors referencing indices >= num_hidden_layers */
    velri_out_of_range_selector_info
        out_of_range_selectors[VELRI_PROGRAM_MAX_OUT_OF_RANGE_SELECTORS];
    /* Estimated logical resident weight reads per decode token (uniform routing; excludes
     * disk inputs, backend-private packing/padding and cache effects). Not physical traffic. */
    size_t decode_active_weight_bytes;
} velri_program_mem_report;

typedef struct {
    float temperature; /* 0.0f => deterministic greedy argmax; > 0.0f => stochastic sampling */
    float top_p;       /* [0, 1]; 0.0f or 1.0f => disabled */
    uint32_t top_k;    /* 0 => disabled */
    float min_p;       /* [0, 1]; 0.0f => disabled */
    uint64_t seed;     /* Applied only when `reseed == true` (otherwise advances session PRNG) */
    bool reseed;
    bool skip_logits;  /* True => caller only needs `sampled_token` (enables 4B GPU greedy argmax) */
} velri_sampling_params;

/* `opts` may be nullptr for default placement & workload limits. */
velri_rc velri_program_prepare(velri_ctx *ctx, velri_model *model,
                               const velri_program_options *opts, velri_program **out_prog);

/* Fails with `VELRI_RC_ERR_BUSY` (leaving `prog` alive) if any Session still depends on it. */
velri_rc velri_program_destroy(velri_program *prog);

velri_rc velri_program_memory_report(const velri_program *prog,
                                     velri_program_mem_report *out_report);

/* Format a human-readable inspect summary (devices, placement provenance, memory plan).
 * Writes at most `out_cap` bytes (NUL-terminated) and returns bytes written (excluding NUL). */
size_t velri_program_inspect(const velri_program *prog, char *out_buf, size_t out_cap);

bool velri_program_has_distinct_prefill(const velri_program *prog);
velri_rc velri_program_default_sampling(const velri_program *prog,
                                        velri_sampling_params *out_params);

/* ---- Session (Mutable Sequence State, Synchronous Step, Sampling) ---- */

typedef struct {
    uint64_t prng_seed; /* Initial PRNG seed when `has_prng_seed == true` */
    bool has_prng_seed;
} velri_session_options;

typedef enum {
    VELRI_STEP_STOP_OK = 0,
    VELRI_STEP_STOP_CANCELLED = 1,
    VELRI_STEP_STOP_ERROR = 2
} velri_step_stop;

typedef struct {
    velri_step_stop stop_reason;
    const float *logits;              /* Borrowed view [vocab_size]; valid until next mutating call or destroy */
    uint32_t vocab_size;
    int32_t sampled_token;            /* Sampled token ID (>= 0) when `sampling != nullptr`, else -1 */
    uint32_t kv_len;                  /* Total sequence tokens committed in this session */
    uint32_t tokens_processed;        /* Input tokens committed during this step */
    uint64_t last_step_allocs;        /* Backend device allocations during this step (0 on hot path) */
    uint64_t last_step_graph_replays; /* Persistent captured launch-graph replays during this step */
    uint64_t last_step_transfer_bytes; /* Explicit plan transfer payload across all chunks, not bus traffic */
    uint64_t last_step_wait_ns;        /* Host time inside backend completion waits, including useful work */
} velri_step_result;

/* `opts` may be nullptr to inherit seed from JSON config (or deterministic default). */
velri_rc velri_session_create(velri_program *prog, const velri_session_options *opts,
                              velri_session **out_sess);

/* Fails with `VELRI_RC_ERR_BUSY` if a step is concurrently executing on `sess`. */
velri_rc velri_session_destroy(velri_session *sess);

/*
 * Execute a synchronous forward step over `token_ids[0..num_tokens-1]`.
 *
 * Ownership & lifetime:
 *   - `token_ids` is borrowed only until this function returns.
 *   - `out_result->logits` is a borrowed view owned by `sess`, valid until the next call to
 *     `velri_session_step`, `velri_session_reset`, or `velri_session_destroy`.
 *   - `sampling` is optional (nullptr skips sampling and sets `sampled_token = -1`).
 *   - `cancel` is optional (nullptr disables cancellation polling).
 *
 * Multi-token inputs are automatically chunked by `prefill_chunk_size`. When `prog` has a distinct
 * `prefill-compute` placement, `num_tokens > 1` executes on the prefill plan and `num_tokens == 1`
 * executes on the decode plan over the SAME shared weight slabs and persistent KV-cache arenas.
 */
velri_rc velri_session_step(velri_session *sess, const int32_t *token_ids, uint32_t num_tokens,
                            const velri_sampling_params *sampling, velri_cancel *cancel,
                            velri_step_result *out_result);

/* Zero persistent sequence state (KV cache), clear `needs_reset`, and restore initial PRNG seed. */
velri_rc velri_session_reset(velri_session *sess);

/* Compute the longest common committed token prefix between `token_ids[0..num_tokens-1]` and
 * `sess`'s live KV cache (returns 0 if `sess` needs reset, is invalid, or shares no prefix). */
uint32_t velri_session_common_prefix(const velri_session *sess, const int32_t *token_ids,
                                     uint32_t num_tokens);

/* Rewind logical KV length to `prefix_len <= velri_session_kv_len(sess)` without clearing valid
 * earlier KV cache entries, enabling O(delta) prefix-cached prefill. If the model uses a wrapped
 * sliding-window ring KV (`kv_len` exceeds the smallest physical ring capacity)
 * and `prefix_len < kv_len`, falls back safely to a full `velri_session_reset`
 * (leaving `velri_session_kv_len(sess) == 0`). Returns
 * `VELRI_RC_ERR_UNSUPPORTED` when `prefix_len > 0` (and `< kv_len`) on models with persistent
 * recurrent state (e.g. GatedDeltaNet, Conv1D, or PLE), since recurrent states cannot be unwound
 * mid-sequence; `prefix_len == 0` always resets cleanly. */
velri_rc velri_session_rewind_to(velri_session *sess, uint32_t prefix_len);

bool velri_session_needs_reset(const velri_session *sess);
uint32_t velri_session_kv_len(const velri_session *sess);
uint32_t velri_session_max_ctx(const velri_session *sess);

/* ---- Shared Paged KV Block Pool & Continuous Batching (`B > 1`) ---- */

typedef struct velri_batch_engine velri_batch_engine;

typedef struct {
    uint32_t max_batch_seqs;   /* Max concurrent active sequences (0 => 4) */
    uint32_t max_batch_tokens; /* Max packed tokens per step (0 => max(prefill_chunk, max_seqs)) */
    uint32_t kv_block_size;    /* Tokens per KV block, power of 2 in 4..64 (0 => 16) */
    uint32_t num_kv_blocks;    /* Total physical KV blocks in shared pool (0 => auto) */
} velri_batch_options;

typedef struct {
    uint32_t total_blocks;      /* Total physical KV blocks in shared pool */
    uint32_t active_blocks;     /* Blocks currently pinned by in-flight sequences */
    uint32_t cached_blocks;     /* Unpinned full blocks retained in LRU prefix cache */
    uint32_t free_blocks;       /* Completely unused blocks */
    uint32_t kv_block_size;     /* Tokens per block */
    uint32_t max_batch_tokens;  /* Max packed tokens per continuous-batch step */
    uint32_t max_ctx;           /* Logical per-sequence max context length */
    uint64_t prefix_hit_blocks; /* Cumulative full-block LRU prefix cache hits */
} velri_batch_pool_stats;

typedef struct {
    uint32_t seq_id;
    const int32_t *token_ids; /* Tokens to append for this sequence in this step (>= 1) */
    uint32_t num_tokens;
    const velri_sampling_params *sampling; /* Optional; nullptr skips sampling for this seq */
    bool want_logits; /* True => expose final-token logits (suppressed if `sampling->skip_logits`) */
} velri_batch_seq_step_in;

typedef struct {
    uint32_t seq_id;
    int32_t sampled_token; /* Sampled token ID (>= 0) when `sampling != nullptr`, else -1 */
    uint32_t kv_len;       /* Updated committed KV length for this sequence */
    const float *logits;   /* Borrowed [vocab_size] when requested and not skipped, else nullptr */
} velri_batch_seq_step_out;

/* Create a shared paged KV block pool and ragged batch execution engine sharing 100% of
 * physical weight slabs with `prog`. Idle concurrent request slots consume 0 KV blocks. */
velri_rc velri_batch_engine_create(velri_program *prog, const velri_batch_options *opts,
                                   velri_batch_engine **out_eng);
velri_rc velri_batch_engine_destroy(velri_batch_engine *eng);
velri_rc velri_batch_engine_stats(const velri_batch_engine *eng,
                                  velri_batch_pool_stats *out_stats);
velri_rc velri_batch_engine_memory_report(const velri_batch_engine *eng,
                                          velri_program_mem_report *out_report);

/* Compute the exact per-device memory report for a shared paged-KV batch engine configured with
 * `opts` against `prog` without allocating device memory (works on both dry-run and live programs). */
velri_rc velri_program_batch_memory_report(velri_program *prog, const velri_batch_options *opts,
                                           velri_program_mem_report *out_report);

/* Allocate a logical sequence handle, immediately matching any full prefix blocks in the
 * shared LRU prefix cache (always leaving at least the last prompt token for forward eval).
 * When `has_prng_seed` is true, `prng_seed` (including 0) seeds the sequence; otherwise the
 * program's default seed (from config JSON or the engine default) is used. */
velri_rc velri_batch_seq_alloc(velri_batch_engine *eng, const int32_t *prompt_ids,
                               uint32_t num_prompt_tokens, bool has_prng_seed, uint64_t prng_seed,
                               uint32_t *out_seq_id, uint32_t *out_cached_tokens);

/* Release a logical sequence handle, returning full blocks to the LRU prefix cache and
 * partial tail blocks immediately to the free head. */
velri_rc velri_batch_seq_free(velri_batch_engine *eng, uint32_t seq_id);

/* Execute ONE ragged forward pass over `num_seqs` active sequences sharing all model weights. */
velri_rc velri_batch_step(velri_batch_engine *eng, const velri_batch_seq_step_in *inputs,
                          uint32_t num_seqs, velri_cancel *cancel,
                          velri_batch_seq_step_out *outputs, uint64_t *out_allocs);

/* ---- Tokenizer (Zero-Dependency BPE from Model Container Metadata or HuggingFace `tokenizer.json`) ---- */

velri_rc velri_tokenizer_load_from_model(const velri_model *model, velri_tokenizer **out_tok);
velri_rc velri_tokenizer_load_from_file(const char *path, velri_tokenizer **out_tok,
                                        char *err_msg, size_t err_cap);
velri_rc velri_tokenizer_load_from_json(const char *json, size_t json_len,
                                        velri_tokenizer **out_tok, char *err_msg, size_t err_cap);
void velri_tokenizer_destroy(velri_tokenizer *tok);

uint32_t velri_tokenizer_vocab_size(const velri_tokenizer *tok);
int32_t velri_tokenizer_bos_id(const velri_tokenizer *tok);
int32_t velri_tokenizer_eos_id(const velri_tokenizer *tok);
bool velri_tokenizer_is_eos(const velri_tokenizer *tok, int32_t token_id);
const char *velri_tokenizer_chat_template(const velri_tokenizer *tok);

typedef enum {
    VELRI_TOKENIZE_NONE = 0U,
    VELRI_TOKENIZE_ADD_BOS = 1U << 0,
    VELRI_TOKENIZE_PARSE_SPECIAL = 1U << 1
} velri_tokenize_flags;

typedef struct {
    size_t start; /* inclusive byte offset into text */
    size_t end;   /* exclusive byte offset (start <= end <= text_len) */
} velri_byte_range;

/* Two-call sizing: if `out_ids == nullptr` or `out_cap < needed`, writes required count to
 * `*out_len` and returns `VELRI_RC_ERR_OVERFLOW` (or `VELRI_RC_OK` when `out_ids == nullptr`).
 * Non-special added tokens always match like HuggingFace `tokenizers`. Special tokens
 * (`special: true`) match only when `VELRI_TOKENIZE_PARSE_SPECIAL` is set and the entire match
 * lies outside all `untrusted_ranges`; otherwise those bytes are tokenized as ordinary text
 * together with adjacent text in a single whole-text pre-tokenization and BPE pass. */
velri_rc velri_tokenize(const velri_tokenizer *tok, const char *text, size_t text_len,
                        uint32_t flags, const velri_byte_range *untrusted_ranges,
                        size_t num_untrusted, int32_t *out_ids, size_t out_cap, size_t *out_len);

/* Convenience wrapper around `velri_tokenize` with `VELRI_TOKENIZE_PARSE_SPECIAL` and optional
 * `VELRI_TOKENIZE_ADD_BOS`. */
velri_rc velri_tokenizer_encode(const velri_tokenizer *tok, const char *text, size_t text_len,
                                bool add_bos, int32_t *out_ids, size_t out_cap, size_t *out_len);

/* Spec-exact encode: when `add_special_tokens` is true, executes the tokenizer's
 * PostProcessor (e.g. TemplateProcessing); when false, emits raw model token IDs. */
velri_rc velri_tokenizer_encode_ex(const velri_tokenizer *tok, const char *text, size_t text_len,
                                   bool add_special_tokens, int32_t *out_ids, size_t out_cap,
                                   size_t *out_len);

/* Two-call sizing: writes decoded UTF-8 bytes (excluding NUL) and NUL-terminates `out_text`
 * whenever `out_cap > *out_len`. Returns `VELRI_RC_ERR_OVERFLOW` if `out_cap <= *out_len`. */
velri_rc velri_tokenizer_decode(const velri_tokenizer *tok, const int32_t *ids, size_t num_ids,
                                bool skip_special, char *out_text, size_t out_cap, size_t *out_len);

/* Streaming single-token decode: only strips a Metaspace dummy prefix space when `is_first`. */
velri_rc velri_tokenizer_decode_piece(const velri_tokenizer *tok, int32_t id, bool skip_special,
                                      bool is_first, char *out_text, size_t out_cap,
                                      size_t *out_len);

#ifdef __cplusplus
}
#endif

#endif /* VELRI_H */
