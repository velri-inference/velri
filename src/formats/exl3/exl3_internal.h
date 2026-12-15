#ifndef VELRI_FORMATS_EXL3_INTERNAL_H
#define VELRI_FORMATS_EXL3_INTERNAL_H

#include "formats/exl3/exl3_constants.h"
#include "formats/format.h"
#include "platform/os.h"
#include "util/bytes.h"
#include "util/errf.h"
#include "util/float16.h"

#include <velri/json.h>

#include <stddef.h>
#include <stdint.h>
#include <string.h>

/*
 * Native HuggingFace EXL3 Format Plugin (`src/formats/exl3/`).
 *
 * Reads multi-shard or single-shard HuggingFace EXL3 `.safetensors` directories
 * directly (`config.json`, `model*.safetensors`, `model.safetensors.index.json`,
 * `tokenizer.json`, `tokenizer_config.json`, `generation_config.json`,
 * `chat_template.jinja`) with zero conversion.
 *
 * Supports:
 *   - Codebooks: `mul1` (primary fast-path on GPU `dotPacked4x8EXT` + CPU AVX-512 VNNI /
 *     AVX2 / NEON), plus `mcg` and `3inst` for full community HuggingFace compatibility.
 *   - Bitrates: integer K in 1..8 (all codebooks) and half-integer K in {1.5, 2.5, 3.5} (`mul1`).
 *   - Dense linear projections AND routed MoE expert projections (including mixed per-expert
 *     bitrates and fused `gate_up_proj` synthesis from separate `gate_proj` + `up_proj`).
 *   - Mandatory pure-MatOp fallback (`materialize_weight` -> dense F32) when any consumer
 *     device lacks a native provider.
 */

#define VELRI_EXL3_LINEAR_EXT_OP_NAME       "exl3.linear"
#define VELRI_EXL3_MOE_EXT_OP_NAME          "exl3.moe_linear"
#define VELRI_EXL3_GATED_LINEAR_EXT_OP_NAME "exl3.gated_linear"

typedef enum {
    EXL3_ST_DTYPE_F32 = 0,
    EXL3_ST_DTYPE_F16 = 1,
    EXL3_ST_DTYPE_BF16 = 2,
    EXL3_ST_DTYPE_I32 = 3,
    EXL3_ST_DTYPE_I16 = 4,
    EXL3_ST_DTYPE_U16 = 5,
    EXL3_ST_DTYPE_I8 = 6,
    EXL3_ST_DTYPE_U8 = 7,
    EXL3_ST_DTYPE_U32 = 8,
    EXL3_ST_DTYPE_I64 = 9,
    EXL3_ST_DTYPE_U64 = 10,
    EXL3_ST_DTYPE_BOOL = 11
} exl3_st_dtype;

typedef struct {
    char *path;
    velri_sys_mmap *map;
    size_t data_base_off; /* 8 + header_len */
    size_t data_size;
} exl3_shard;

typedef struct {
    char *name; /* Canonical HF name (e.g. `model.layers.0.self_attn.q_proj.trellis`) */
    uint32_t shard_idx;
    exl3_st_dtype st_dtype;
    uint32_t rank;
    size_t dims[VELRI_FORMAT_MAX_RANK];
    uint64_t byte_offset; /* Relative to shard file start (data_base_off + start) */
    size_t byte_size;
} exl3_st_tensor;

typedef struct {
    char *base_name; /* e.g. `model.layers.0.self_attn.q_proj` */
    char *logical_weight_name; /* `<base_name>.weight` */
    char *trellis_name;
    char *suh_name;
    char *svh_name;
    uint32_t trellis_idx;
    uint32_t suh_idx; /* UINT32_MAX if only legacy `su` bitfield exists */
    uint32_t svh_idx; /* UINT32_MAX if only legacy `sv` bitfield exists */
    uint32_t su_idx;  /* Legacy packed bitfield `I16[K/16]`, UINT32_MAX if absent */
    uint32_t sv_idx;  /* Legacy packed bitfield `I16[N/16]`, UINT32_MAX if absent */
    uint32_t in_dim;  /* K (divisible by 128) */
    uint32_t out_dim; /* N (divisible by 128) */
    uint32_t k2;      /* 2*bits + half: in {2,3,4,5,6,7,8,10,12,14,16} */
    uint32_t cb;      /* EXL3_CB_3INST / EXL3_CB_MCG / EXL3_CB_MUL1 */
} exl3_linear_entry;

/* Per-expert metadata packed into the GPU/CPU MoE descriptor buffer (`16 B` aligned). */
typedef struct {
    uint64_t trellis_byte_off; /* Byte offset inside stacked MoE trellis buffer */
    uint32_t k2;
    uint32_t cb;
} exl3_moe_expert_meta;

typedef struct {
    char *prefix;        /* e.g. `model.layers.0.mlp.experts` */
    char *proj_name;     /* e.g. `gate_proj`, `up_proj`, `down_proj`, `gate_up_proj` */
    char *trellis_vname; /* Virtual stacked tensor name */
    char *scales_vname;  /* Virtual stacked F16 `[E*in_dim + E*out_dim]` (`suh` then `svh`) */
    char *meta_vname;
    char *fallback_vname; /* Virtual dense F32 `[E, N, K]` fallback name */
    uint32_t num_experts; /* Stacked slabs (`2E` for a fused `gate_up_proj` group) */
    uint32_t in_dim;
    uint32_t out_dim; /* Per-slab output width (`N / 2` for a fused group) */
    /* True when synthesized from separate `gate_proj` + `up_proj`: slabs `[0, E)` are the gate
     * experts, `[E, 2E)` the up experts (consumed by `EXL3_FLAG_FUSED_GU` ops). Its
     * `fallback_vname` is served by the dedicated `[E, 2 * out_dim, K]` fused fallback. */
    bool is_fused_gate_up;
    uint32_t *linear_ids; /* `[num_experts]` linear entry index per slab */
    uint64_t total_trellis_bytes;
} exl3_moe_group;

typedef struct {
    char *logical_name;
    uint32_t raw_idx;
    velri_format_tensor_desc desc;
} exl3_exposed_tensor;

/* Hash table slot (open addressing, FNV-1a 64-bit). */
typedef struct {
    uint64_t hash;
    uint32_t value; /* index + 1 (0 = empty) */
} exl3_hash_slot;

struct velri_format_reader {
    char *root_path;
    bool is_dir;

    exl3_shard *shards;
    uint32_t num_shards;

    /* Sidecar memory-mapped metadata files (owned by reader). */
    velri_sys_mmap *config_map;
    velri_sys_mmap *tokenizer_map;
    velri_sys_mmap *tokenizer_cfg_map;
    velri_sys_mmap *gen_cfg_map;
    velri_sys_mmap *chat_tmpl_map;

    velri_format_metadata meta;

    exl3_st_tensor *raw_tensors;
    uint32_t num_raw_tensors;
    exl3_hash_slot *raw_hash;
    uint32_t raw_hash_mask;

    exl3_linear_entry *linears;
    uint32_t num_linears;
    exl3_hash_slot *linear_by_weight_hash; /* keyed by `<base>.weight` */
    uint32_t linear_hash_mask;

    exl3_moe_group *moe_groups;
    uint32_t num_moe_groups;

    /* Optional out-of-line `exl3_ngram_trellis` file (`ngram_embedding.safetensors`),
     * opened strictly via positional `pread` (0 B full-table RAM/VRAM). */
    bool has_ngram;
    struct {
        char *file_path;
        char table_name[VELRI_FORMAT_TENSOR_NAME_MAX];
        char mult_name[VELRI_FORMAT_TENSOR_NAME_MAX];
        char offs_name[VELRI_FORMAT_TENSOR_NAME_MAX];
        char vsz_name[VELRI_FORMAT_TENSOR_NAME_MAX];
        uint32_t k_bits;
        uint32_t row_dim;
        uint32_t words_per_row;
        uint64_t total_rows;
        uint64_t shard_rows;
        uint32_t num_shards;
        uint64_t *shard_offsets;
        uint64_t *shard_row_counts;
        uint32_t num_heads;
        float *head_bias_f32;
        uint64_t *head_offsets;
        uint64_t *head_vocab_sizes;
        uint32_t num_layer_mults;
        uint64_t *layer_multipliers;
        uint64_t file_size;
    } ngram;

    /* Optional rotated-group trellis token embedding (`<key>.trellis` I16 `[rows, G*(1+16K)]` +
     * `<key>.signs` F16 `[G, 256]`), served as logical `<key>.weight` `[rows, G*256]` via disk
     * row streaming or dense materialization (exllamav3 `ngram_codec` token-embedding form). */
    bool has_qembed;
    struct {
        char weight_name[VELRI_FORMAT_TENSOR_NAME_MAX];
        uint32_t trellis_idx;
        uint32_t signs_idx;
        uint32_t rows;
        uint32_t groups;
        uint32_t k_bits;
        uint32_t words_per_row;
    } qembed;

    /* Dense/exposed tensors visible via `tensor_count()` / `tensor_at()` / `find_tensor()`. */
    exl3_exposed_tensor *exposed;
    uint32_t num_exposed;
    exl3_hash_slot *exposed_hash;
    uint32_t exposed_hash_mask;
};

/* Custom-op params stored in `velri_op_custom_params.params` (<= 64 bytes). */
typedef struct {
    uint32_t in_dim;
    uint32_t out_dim;
    uint32_t k2;
    uint32_t cb;
    uint32_t flags;
    uint32_t pad;
} exl3_linear_op_params;

typedef struct {
    uint32_t num_experts;
    uint32_t in_dim;
    uint32_t out_dim;
    uint32_t flags;
    uint32_t cb_mask; /* Bitmask of (1U << cb) across stacked slabs, or 0 for general */
    uint32_t k2_mask; /* Bitmask of (1U << k2) across stacked slabs, or 0 for general */
} exl3_moe_op_params;
static_assert(sizeof(exl3_moe_op_params) <= 64U, "exl3_moe_op_params exceeds 64 B");

typedef struct {
    uint32_t in_dim;
    uint32_t out_dim;
    uint32_t k2_gate;
    uint32_t cb_gate;
    uint32_t k2_up;
    uint32_t cb_up;
    uint32_t flags;
    uint32_t pad;
} exl3_gated_linear_op_params;
static_assert(sizeof(exl3_gated_linear_op_params) <= 64U,
              "exl3_gated_linear_op_params exceeds 64 B");

static inline bool exl3_k2_is_valid(uint32_t k2, uint32_t cb) {
    if (k2 < 2U || k2 > 16U) {
        return false;
    }
    if ((k2 & 1U) != 0U) {
        /* Half-integer rates 1.5, 2.5, 3.5 (`k2` = 3, 5, 7) are `mul1`-only. */
        return (cb == EXL3_CB_MUL1) && (k2 == 3U || k2 == 5U || k2 == 7U);
    }
    return true;
}

static inline uint32_t exl3_tile_u16_count(uint32_t k2) {
    return 8U * k2;
}

static inline uint32_t exl3_tile_u32_count(uint32_t k2) {
    return 4U * k2;
}

static inline size_t exl3_tile_bytes(uint32_t k2) {
    return (size_t)k2 * 16U;
}

static inline const uint8_t *exl3_raw_tensor_ptr(const velri_format_reader *rd, uint32_t idx) {
    const exl3_st_tensor *t = &rd->raw_tensors[idx];
    return velri_sys_mmap_data(rd->shards[t->shard_idx].map) + t->byte_offset;
}

/* ---- Safetensors Loader (`exl3_safetensors.c`) ---- */
uint64_t exl3_fnv1a64(const char *s);
bool exl3_probe_safetensors_file(const uint8_t *magic, size_t magic_len);
bool exl3_probe_dir_impl(const char *dir_path);
velri_rc exl3_load_container(velri_format_reader *rd, const char *path, char *err_msg,
                             size_t err_cap);
uint32_t exl3_find_raw_tensor(const velri_format_reader *rd, const char *name);
const exl3_linear_entry *exl3_find_linear_by_weight(const velri_format_reader *rd,
                                                    const char *logical_weight_name);
const exl3_moe_group *exl3_find_moe_group(const velri_format_reader *rd, const char *prefix,
                                          const char *proj_name, uint32_t num_experts);
/* Synthesized fused `gate_up_proj` group (`2 * num_experts` slabs), or nullptr. */
const exl3_moe_group *exl3_find_fused_gate_up_group(const velri_format_reader *rd,
                                                    const char *prefix, uint32_t num_experts);

/* ---- Reference Scalar Decoder & Materializer (`exl3_ref.c`) ---- */
void exl3_unpack_bitfield_f16(const uint16_t *packed_bits, uint32_t count, uint16_t *out_f16);
void exl3_had128_inplace_f32(float *v, size_t n);
void exl3_dequant_tile_f32(const uint32_t *tile_u32, uint32_t k2, uint32_t cb,
                           float out_16x16[256]);
void exl3_reconstruct_dense_f32(const uint16_t *trellis, const uint16_t *suh_f16,
                                const uint16_t *svh_f16, uint32_t in_dim, uint32_t out_dim,
                                uint32_t k2, uint32_t cb, float *out_nk_f32);

/* ---- Multi-ISA CPU Kernels (`exl3_cpu.c`) ---- */
void velri_exl3_cpu_linear_dispatch(uint32_t host_isa_mask, const float *x, size_t rows,
                                    uint32_t x_stride, const uint16_t *trellis,
                                    const uint16_t *suh_f16, const uint16_t *svh_f16,
                                    const float *bias_or_null, float *y, uint32_t y_stride,
                                    uint32_t in_dim, uint32_t out_dim, uint32_t k2, uint32_t cb,
                                    size_t worker_id, size_t num_workers);

void velri_exl3_cpu_moe_dispatch(uint32_t host_isa_mask, const float *x, const int32_t *topk_ids,
                                 const float *topk_weights_or_null, const uint8_t *trellis_stack,
                                 const uint16_t *suh_stack, const uint16_t *svh_stack,
                                 const exl3_moe_expert_meta *meta, float *y, uint32_t active_t,
                                 uint32_t r_count, uint32_t num_experts, uint32_t in_dim,
                                 uint32_t out_dim, uint32_t x_t_stride, uint32_t x_r_stride,
                                 uint32_t idx_stride, uint32_t wt_stride, uint32_t y_t_stride,
                                 uint32_t y_r_stride, uint32_t flags, size_t worker_id,
                                 size_t num_workers);

void velri_exl3_cpu_gated_linear_dispatch(uint32_t host_isa_mask, const float *x, size_t rows,
                                          uint32_t x_stride, const uint16_t *tr_gate,
                                          const uint16_t *tr_up, const uint16_t *scales_gu,
                                          const float *bias_gate_or_null,
                                          const float *bias_up_or_null, float *y, uint32_t y_stride,
                                          uint32_t in_dim, uint32_t out_dim, uint32_t k2_gate,
                                          uint32_t cb_gate, uint32_t k2_up, uint32_t cb_up,
                                          uint32_t flags, size_t worker_id, size_t num_workers);

/* ---- Custom Op Plugin & Builder Attachment (`exl3_ext.c`) ---- */
velri_rc velri_exl3_attach_builder(const velri_format_reader *reader, velri_context *vl_ctx,
                                   velri_model_builder *mb, const velri_format_attach_opts *opts,
                                   velri_format_builder_ctx *bctx);

/* ---- Disk Random-Access Row Streaming & `exl3_ngram_trellis` (`exl3_disk.c`) ---- */
velri_rc exl3_load_ngram_sidecar(velri_format_reader *rd, const char *dir_path, char *err_msg,
                                 size_t err_cap);
void exl3_free_ngram_sidecar(velri_format_reader *rd);
velri_rc exl3_read_u64_buffer_impl(const velri_format_reader *rd, const char *canonical_name,
                                   const uint64_t **out_data, size_t *out_len);
void *exl3_disk_open_impl(const velri_format_reader *rd, uint32_t io_threads, char *err_msg,
                          size_t err_cap);
velri_rc exl3_disk_query_table_impl(const velri_format_reader *rd, const char *canonical_name,
                                    velri_format_disk_table_info *out_info);
velri_rc exl3_disk_prepare_table_impl(void *disk_ctx, const char *canonical_name,
                                      void **out_table_handle,
                                      velri_format_disk_table_info *out_info);
velri_rc exl3_disk_read_rows_impl(void *disk_ctx, void *table_handle, const int32_t *row_ids,
                                  size_t num_rows, float *out_f32, size_t row_dim);
void exl3_disk_close_impl(void *disk_ctx);
/* Decodes one packed rotated-group embedding row (`qembed.words_per_row` words) into
 * `qembed.groups * 256` F32 values. */
void exl3_qembed_decode_row(const velri_format_reader *rd, const uint16_t *packed_row,
                            float *out_f32);

/* ---- Public VTable (`exl3.c`) ---- */
const velri_format_vtable *velri_format_exl3_vtable(void);

#endif /* VELRI_FORMATS_EXL3_INTERNAL_H */
