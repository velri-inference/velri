#ifndef VELRI_FORMATS_FORMAT_H
#define VELRI_FORMATS_FORMAT_H

#include "blocks/blocks.h"
#include "tokenizer/tokenizer_source.h"
#include "velri/velri.h"

#include <stddef.h>
#include <stdint.h>

/*
 * Pluggable Model Weight Container Registry (`src/formats/`).
 *
 * Keeps file format parsers (`.vtq`, `.safetensors`, etc.) completely
 * decoupled from `src/runtime/` and `src/models/`. Each format is one directory
 * (`src/formats/<name>/`, or `tests/formats/<name>/` in test builds) auto-discovered
 * by CMake and exporting `velri_format_<name>_vtable()`.
 *
 * Canonical Tensor Name Contract:
 *   - Model architectures (`src/models/arch/<family>.c`) and runtime (`src/runtime/`) address
 *     all model weights exclusively by canonical HuggingFace tensor names (e.g.
 *     `model.embed_tokens.weight`, `model.layers.N.self_attn.q_proj.weight`,
 *     `model.layers.N.mlp.gate_proj.weight`, `model.norm.weight`, `lm_head.weight`;
 *     GPT-2: `transformer.wte.weight`, `transformer.h.N.attn.c_attn.weight`, etc.).
 *   - Each format MUST map its native container tensor names to canonical HuggingFace
 *     names internally so that:
 *       1. `tensor_at()` returns the canonical name in `out_desc->name`.
 *       2. `find_tensor()` and `stream_tensor()` accept canonical names.
 *       3. `read_desc()` passes canonical-name lookup (e.g. `velri_format_has_tensor_cb`)
 *          into `arch->policy->detect_from_tensors()`.
 *       4. Optional `canonical_name()` exposes native -> canonical translation directly
 *          (`nullptr` denotes identity when native names are already canonical HF names).
 *   - Format-private auxiliary tensors (e.g. quantized payloads consumed by `attach_builder`)
 *     are scoped to the owning format and use `<canonical_base>.<format_suffix>`.
 */

enum {
    VELRI_FORMAT_NAME_MAX = 32,
    VELRI_FORMAT_TENSOR_NAME_MAX = 128,
    VELRI_FORMAT_MAX_RANK = 8
};

typedef struct velri_format_reader velri_format_reader;

typedef enum {
    VELRI_FMT_DTYPE_F32 = 0,
    VELRI_FMT_DTYPE_F16 = 1,
    VELRI_FMT_DTYPE_BF16 = 2,
    VELRI_FMT_DTYPE_I32 = 3,
    VELRI_FMT_DTYPE_I8 = 4,
    VELRI_FMT_DTYPE_U8 = 5
} velri_format_raw_dtype;

typedef struct {
    char name[VELRI_FORMAT_TENSOR_NAME_MAX];
    velri_type type;
    velri_format_raw_dtype raw_dtype;
    uint32_t rank;
    size_t dims[VELRI_FORMAT_MAX_RANK];
    uint32_t shard_index;
    uint64_t byte_offset;
    size_t byte_size;
} velri_format_tensor_desc;

/* Container metadata borrowed from the format reader (valid until `close`).
 * Formats may supply a typed `tokenizer_source` (zero JSON required) and/or borrowed
 * HuggingFace UTF-8 JSON slices (consumed by the HF JSON tokenizer producer). */
typedef struct {
    const velri_tokenizer_source *tokenizer_source;
    const char *config_json;
    size_t config_len;
    const char *tokenizer_json;
    size_t tokenizer_len;
    const char *tokenizer_config_json;
    size_t tokenizer_config_len;
    const char *generation_config_json;
    size_t generation_config_len;
    const char *chat_template;
    size_t chat_template_len;
    const char *container_path; /* Borrowed path to primary container file/shard (optional) */
    bool has_quantized_weights;
    bool has_unsupported_ring_weights;
} velri_format_metadata;

/* Consumer compute-device masks for the weight being emitted at the builder's current scope
 * across ALL plans sharing weights in a program (decode, prefill, batch, plus tied scopes).
 *
 * One-Representation-Per-Weight Rule:
 *   A logical weight MUST use ONE representation across every graph and every compute device
 *   that consumes it. Format plugins may emit the native quantized `VELRI_OP_CUSTOM` path ONLY
 *   when `!force_fallback` AND every device in `linear_consumers` supports the linear provider
 *   AND every device in `gather_consumers` supports the gather provider. If any consumer device
 *   lacks a required provider, every graph sharing that weight MUST uniformly emit the
 *   pure-MatOp fallback so cross-plan weight sharing (`share_weights_from`) and tied-weight
 *   sharing succeed with one consistent storage layout. */
typedef struct {
    uint64_t linear_consumers; /* Bit d => device d runs linear ops on this weight */
    uint64_t gather_consumers; /* Bit d => device d runs gather ops on this weight */
    bool force_fallback;       /* True if any consumer device ID >= 64 cannot fit in bitmasks */
} velri_format_weight_consumers;

typedef velri_status (*velri_format_query_consumers_fn)(
    velri_model_builder *mb, bool is_gather, bool is_tied, void *user,
    velri_format_weight_consumers *out_consumers);

/* Per-program options passed to `velri_format_vtable.attach_builder` (mandatory). */
typedef struct {
    /* Bitmask of compute device IDs whose custom-op providers are suppressed for this
     * context/program (0 = all devices allowed; bit `d` suppresses device `d`). */
    uint64_t disabled_provider_mask;
    /* Mandatory per-weight consumer query callback returning all compute devices consuming
     * the weight across every plan sharing weights (decode + prefill + batch + tied scopes).
     * `attach_builder` MUST return `VELRI_RC_ERR_INVALID` when `opts` or
     * `opts->query_consumers` is nullptr. */
    velri_format_query_consumers_fn query_consumers;
    void *query_consumers_user;
} velri_format_attach_opts;

/* Opaque stack-allocated scratch context passed to `attach_builder`. */
typedef struct {
    alignas(8) uint8_t storage[64];
} velri_format_builder_ctx;

/* Chunk callback invoked with disjoint `[dst_offset, dst_offset + bytes)` slices covering
 * `[0, total_bytes)` (in sequential or disk-offset order) by `velri_format_vtable.stream_tensor`. */
typedef velri_rc (*velri_format_chunk_fn)(void *ctx, size_t dst_offset, const void *data,
                                          size_t bytes);

struct velri_sys_row_reader;
struct velri_sys_row_source;
struct velri_sys_row_table;
/* Logical shape and accounting for eager validation and dry runs. */
typedef struct {
    uint64_t disk_bytes; /* Physical on-disk bytes for this table (including aux scales/headers) */
    uint32_t num_rows;   /* Logical rows available in the table */
    uint32_t cols;       /* Columns per row (exact when `!cols_padded`, padded upper bound when true) */
    bool cols_padded;    /* True when container stores padded columns without explicit orig_k */
} velri_format_disk_table_info;

struct velri_sys_mmap;
typedef void (*velri_format_range_fn)(void *ctx, const struct velri_sys_mmap *map,
                                      size_t offset, size_t bytes);

typedef struct velri_format_vtable {
    const char *name;
    bool (*probe)(const uint8_t *magic, size_t magic_len);
    /* Optional directory probe for multi-file container layouts (e.g. HuggingFace EXL3
     * safetensors directories). Invoked by `velri_format_probe_file` when `path` is a directory. */
    bool (*probe_dir)(const char *dir_path);
    velri_rc (*open)(const char *path, velri_format_reader **out_reader, char *err_msg,
                     size_t err_cap);
    velri_rc (*read_desc)(const velri_format_reader *reader, velri_model_desc *out_desc,
                          char *err_msg, size_t err_cap);
    velri_rc (*find_tensor)(const velri_format_reader *reader, const char *name,
                            velri_format_tensor_desc *out_desc, const void **out_data);
    void (*close)(velri_format_reader *reader);
    /* Optional native-to-canonical HuggingFace tensor name mapper (may be nullptr when native
     * names are already canonical HF names, e.g. `.vtq`). Writes a NUL-terminated canonical name
     * into `out_canonical[0..out_cap-1]` and returns `VELRI_RC_OK`, `VELRI_RC_ERR_NOT_FOUND` if
     * `native_name` has no canonical mapping, or `VELRI_RC_ERR_OVERFLOW` if `out_cap` is too small. */
    velri_rc (*canonical_name)(const velri_format_reader *reader, const char *native_name,
                               char *out_canonical, size_t out_cap);
    /* Optional metadata and indexed enumeration extensions (may be nullptr). */
    uint32_t (*tensor_count)(const velri_format_reader *reader);
    velri_rc (*tensor_at)(const velri_format_reader *reader, uint32_t index,
                          velri_format_tensor_desc *out_desc, const void **out_data);
    velri_rc (*read_metadata)(const velri_format_reader *reader, velri_format_metadata *out_meta);
    /* Optional format-specific graph builder / custom-op plugin attachment (may be nullptr).
     * `opts` and `opts->query_consumers` are mandatory (`attach_builder` MUST return
     * `VELRI_RC_ERR_INVALID` if either is nullptr). Every format emitting `VELRI_OP_CUSTOM` MUST
     * provide a pure-MatOp fallback (probing device support via
     * `velri_format_device_supports_graph()` and enforcing the One-Representation-Per-Weight Rule
     * across all consumer devices reported by `opts->query_consumers`) paired with
     * `materialize_weight` so any backend or dual-plan placement runs the model without returning
     * `UNSUPPORTED` or layout-mismatch `INVALID` merely because a provider is absent on some
     * consumer device. */
    velri_rc (*attach_builder)(const velri_format_reader *reader, velri_context *vl_ctx,
                               velri_model_builder *mb, const velri_format_attach_opts *opts,
                               velri_format_builder_ctx *bctx);
    /* Optional on-demand weight materializer (may be nullptr). Invoked during program weight
     * binding for manifest weights declared by a format's pure-MatOp fallback that are not
     * directly enumerated in `tensor_at()` (e.g. dequantizing a quantized weight to F32).
     * Writes exactly `dst_bytes` matching `(dst_dtype, rank, dims)` into `dst`, or returns
     * `VELRI_RC_ERR_NOT_FOUND` if `name` is not a fallback weight owned by this format.
     *
     * Memory Cost Contract:
     *   - Fallback materialization expands each quantized weight into a dense F32 buffer
     *     (4 B/element, e.g. `4 * out_dim * padded_k` bytes — roughly 8-16x the compressed
     *     VTQ size) owned per prepared `velri_program` on every store device that holds it
     *     (host `owned_host_weights` on RAM, or device weight arena on VRAM).
     *   - For off-host store devices, prepare additionally allocates a transient host staging
     *     buffer whose peak size equals the largest materialized tensor (freed before
     *     `velri_program_prepare` returns).
     *   - The generic runtime does not call `release_host_pages` after materialization (it does
     *     not know a format's quantized source ranges). `materialize_weight` MAY advise the OS
     *     to evict its own clean quantized source mmap pages immediately after dequantizing
     *     (VTQ does so via `release_host_pages`); otherwise those quantized pages stay mapped
     *     until model teardown. */
    velri_rc (*materialize_weight)(const velri_format_reader *reader, const char *name,
                                   velri_dtype dst_dtype, uint32_t rank, const size_t *dims,
                                   void *dst, size_t dst_bytes);
    velri_rc (*read_quant_codecs)(const velri_format_reader *reader, const char **out_name,
                                  const void **out_data, size_t *out_bytes);
    /* Optional read-only access to 64-bit unsigned integer metadata buffers stored in the
     * container footer (e.g. Qwen4 PLE hash multipliers / n-gram offsets in `.vtq` v2).
     * Borrowed pointer remains valid until `close`. Returns `VELRI_RC_ERR_NOT_FOUND` if absent. */
    velri_rc (*read_u64_buffer)(const velri_format_reader *reader, const char *canonical_name,
                                const uint64_t **out_data, size_t *out_len);
    /* Optional: advise OS to evict clean file-backed pages for `[data, data + bytes)` after
     * copying a tensor off-host (e.g. into discrete GPU VRAM). Passing `data == nullptr, bytes == 0`
     * evicts the entire tensor payload area of all shards while preserving container metadata. */
    void (*release_host_pages)(const velri_format_reader *reader, const void *data, size_t bytes);
    /* Optional: enumerate mapped inputs of a binding, including virtual tensors.
     * Maps belong to the reader. Missing hints never change materialization. */
    void (*weight_ranges)(const velri_format_reader *reader, const char *name,
                          velri_format_range_fn emit, void *ctx);
    /* Optional sequential streaming reader (e.g. double-buffered direct I/O) for uploading
     * off-host tensors without faulting container payloads through the OS page cache.
     * `io_threads == 0` selects the format's default worker count.
     * `stream_begin` may return nullptr when streaming is unavailable or not beneficial. */
    void *(*stream_begin)(const velri_format_reader *reader, uint32_t io_threads);
    velri_rc (*stream_tensor)(void *stream, const char *name, velri_format_chunk_fn cb,
                              void *cb_ctx);
    void (*stream_end)(void *stream);
    /* Optional container disk-order hint for streamed virtual/synthesized tensors not directly
     * enumerated in `tensor_at()`. Returns `VELRI_RC_OK` with earliest `(shard_index, byte_offset)`
     * so weight binding sorts streamed payloads strictly in ascending container order. */
    velri_rc (*stream_order_key)(const velri_format_reader *reader, const char *name,
                                 uint32_t *out_shard, uint64_t *out_offset);
    /* Describe layout and transformation only. source is null for inspect. */
    velri_rc (*disk_query_table)(const velri_format_reader *reader, const char *canonical_name,
                                 velri_format_disk_table_info *info,
                                 struct velri_sys_row_source *source);
} velri_format_vtable;

velri_rc velri_format_prepare_table(const velri_format_vtable *vt, const velri_format_reader *rd,
                                    struct velri_sys_row_reader *io, const char *name,
                                    struct velri_sys_row_table **table,
                                    velri_format_disk_table_info *info);
velri_rc velri_format_read_rows(struct velri_sys_row_table *table, const int32_t *ids,
                                size_t count, float *dst, size_t cols);

const velri_format_vtable *velri_format_find(const char *name);
const velri_format_vtable *velri_format_probe(const uint8_t *magic, size_t magic_len);
velri_rc velri_format_probe_file(const char *path, const velri_format_vtable **out_vt,
                                 char *err_msg, size_t err_cap);

/* Resolve a format's native tensor name to its canonical HuggingFace name (identity copy when
 * `vt->canonical_name == nullptr`). */
velri_rc velri_format_canonical_name(const velri_format_vtable *vt,
                                     const velri_format_reader *reader, const char *native_name,
                                     char *out_canonical, size_t out_cap);

/* Canonical-name tensor probe adapter for `arch->policy->detect_from_tensors`. */
typedef struct {
    const velri_format_vtable *vt;
    const velri_format_reader *reader;
} velri_format_tensor_probe;

bool velri_format_has_tensor_cb(const void *ctx, const char *canonical_name);

/* Probe whether `vl_ctx` natively executes `probe_graph` without host fallback (dry-run,
 * 0 B device allocations). Returns `VELRI_OK` when a native provider supports the graph,
 * `VELRI_ERR_UNSUPPORTED` when no native provider exists on the target device (triggering
 * pure-MatOp fallback), or any other `velri_status` (`VELRI_ERR_INVALID`, `VELRI_ERR_NOMEM`,
 * `VELRI_ERR_NOT_FOUND`, etc.) which format plugins MUST propagate out of `attach_builder`
 * rather than silently falling back. */
velri_status velri_format_device_supports_graph(velri_context *vl_ctx,
                                                const velri_graph *probe_graph);

/* Convert a `velri-lib` status code into the corresponding engine `velri_rc`. */
velri_rc velri_format_rc_from_status(velri_status st);

/* Build a tokenizer from container metadata (implemented in `src/runtime/model.c`). */
velri_rc velri_tokenizer_load_from_metadata(const velri_format_metadata *meta,
                                            velri_tokenizer **out_tok, char *err_msg,
                                            size_t err_cap);

/* Parse a HuggingFace `config.json` UTF-8 slice into a typed `velri_model_desc` using the
 * registered architecture policies and `detect_from_tensors` probe (shared across HF-based
 * weight formats such as `.vtq` and `exl3`). Does not set `out_desc->weight_type` or
 * `out_desc->is_quantized` — caller sets format-specific weight precision metadata. */
velri_rc velri_format_read_hf_desc(const char *config_json, size_t config_len,
                                   const velri_format_vtable *vt,
                                   const velri_format_reader *reader, velri_model_desc *out_desc,
                                   char *err_msg, size_t err_cap);

#endif /* VELRI_FORMATS_FORMAT_H */
