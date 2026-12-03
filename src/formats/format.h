#ifndef VELRI_FORMATS_FORMAT_H
#define VELRI_FORMATS_FORMAT_H

#include "velri/velri.h"

#include <velri_lib/blocks.h>

#include <stddef.h>
#include <stdint.h>

/*
 * Pluggable Model Weight Container Registry (`src/formats/`).
 *
 * Keeps file format parsers (`.vtq`, `.gguf`, `.safetensors`, etc.) completely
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
    VELRI_FORMAT_MAX_RANK = 4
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

/* Borrowed UTF-8 JSON slices from the container metadata (valid until `close`). */
typedef struct {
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
    bool has_quantized_weights;
    bool has_unsupported_ring_weights;
} velri_format_metadata;

/* Opaque stack-allocated scratch context passed to `attach_builder`. */
typedef struct {
    alignas(8) uint8_t storage[32];
} velri_format_builder_ctx;

/* Chunk callback invoked sequentially by `velri_format_vtable.stream_tensor`. */
typedef velri_rc (*velri_format_chunk_fn)(void *ctx, size_t dst_offset, const void *data,
                                          size_t bytes);

typedef struct velri_format_vtable {
    const char *name;
    bool (*probe)(const uint8_t *magic, size_t magic_len);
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
    /* Optional format-specific graph builder / custom-op plugin attachment (may be nullptr). */
    velri_rc (*attach_builder)(const velri_format_reader *reader, velri_context *vl_ctx,
                               velri_builder *b, velri_format_builder_ctx *bctx);
    velri_rc (*read_quant_codecs)(const velri_format_reader *reader, const char **out_name,
                                  const void **out_data, size_t *out_bytes);
    /* Optional: advise OS to evict clean file-backed pages for `[data, data + bytes)` after
     * copying a tensor off-host (e.g. into discrete GPU VRAM). Passing `data == nullptr, bytes == 0`
     * evicts the entire tensor payload area of all shards while preserving container metadata. */
    void (*release_host_pages)(const velri_format_reader *reader, const void *data, size_t bytes);
    /* Optional sequential streaming reader (e.g. double-buffered direct I/O) for uploading
     * off-host tensors without faulting container payloads through the OS page cache.
     * `io_threads == 0` selects the format's default worker count.
     * `stream_begin` may return nullptr when streaming is unavailable or not beneficial. */
    void *(*stream_begin)(const velri_format_reader *reader, uint32_t io_threads);
    velri_rc (*stream_tensor)(void *stream, const char *name, velri_format_chunk_fn cb,
                              void *cb_ctx);
    void (*stream_end)(void *stream);
} velri_format_vtable;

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

#endif /* VELRI_FORMATS_FORMAT_H */
