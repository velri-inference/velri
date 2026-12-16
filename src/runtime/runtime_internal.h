#ifndef VELRI_RUNTIME_INTERNAL_H
#define VELRI_RUNTIME_INTERNAL_H

#include "config/placement.h"
#include "formats/format.h"
#include "models/arch_registry.h"
#include "platform/os.h"
#include "runtime/sampler.h"
#include "velri/velri.h"

#include <velri_lib/velri_lib.h>

#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

/* An exclusive owner (destruction or weight binding) excludes all child readers. */
enum { VELRI_EXCLUSIVE_BIT = 0x80000000U };

struct velri_config {
    velri_engine_config cfg;
};

struct velri_cancel {
    velri_cancel_token tok;
};

struct velri_ctx {
    uint64_t id;
    velri_context *vl_ctx;
    velri_cfg_backend_option *active_options;
    uint32_t num_active_options;
    uint64_t custom_provider_disable_mask; /* Per-context device-ID bitmask suppressing custom providers (0 = none) */
    _Atomic uint32_t live_children; /* Models + Programs; high bit = VELRI_EXCLUSIVE_BIT */
    atomic_flag err_lock;
    char last_error[256];
};

typedef struct {
    char name[VELRI_MANIFEST_NAME_MAX];
    const void *host_ptr;
    size_t byte_size;
    velri_format_raw_dtype raw_dtype;
    uint32_t file_shard;
    uint64_t file_offset;
    bool from_container;
} velri_rt_weight_entry;

struct velri_model {
    velri_ctx *ctx;
    velri_model_desc desc;
    const velri_arch_ops *arch_ops;
    velri_dtype vl_dtype;
    velri_act_kind vl_act;
    velri_rope_mode vl_rope;

    velri_rt_weight_entry *weights;
    _Atomic uint32_t num_weights;
    uint32_t cap_weights;
    _Atomic uint32_t live_programs; /* Programs; high bit = VELRI_EXCLUSIVE_BIT */

    const velri_format_vtable *format_vt;
    velri_format_reader *format_reader;
};

struct velri_program {
    velri_ctx *ctx;
    velri_model *model;
    velri_engine_config cfg;
    velri_placement_plan placement;

    velri_manifest decode_manifest;
    velri_plan *decode_plan;

    bool has_distinct_prefill;
    bool dry_run;
    bool latent_kv;
    bool allow_host_fallback;
    velri_manifest prefill_manifest;
    velri_plan *prefill_plan;

    float *auto_rope_cos;
    float *auto_rope_sin;
    size_t auto_rope_bytes;
    size_t auto_rope_sin_bytes;
    float *auto_rope_local_cos;
    float *auto_rope_local_sin;
    size_t auto_rope_local_bytes;
    size_t auto_rope_local_sin_bytes;
    float *auto_rope_shifted_cos;
    float *auto_rope_shifted_sin;
    size_t auto_rope_shifted_bytes;
    size_t auto_rope_shifted_sin_bytes;
    bool auto_rope_freq_mode;
    float *auto_qsa_mean_w;
    size_t auto_qsa_mean_bytes;

    bool has_recurrent_state;
    velri_ple_hash_plan ple_hash_plans[VELRI_MAX_PLE_LAYERS];
    uint32_t num_ple_hash_plans;

    void **owned_host_weights;
    uint32_t num_owned_host_weights;
    uint32_t cap_owned_host_weights;

    /* File-backed random-access row reader for `store: "disk"` tables. */
    void *disk_ctx;
    struct {
        char name[VELRI_MANIFEST_NAME_MAX];
        void *handle;
        uint64_t disk_bytes;
    } *disk_tables;
    uint32_t num_disk_tables;
    uint64_t disk_bytes_total;

    uint32_t max_ctx;
    uint32_t prefill_chunk_size;
    uint32_t vocab_size;
    uint64_t default_seed;
    bool has_default_seed;

    velri_program_mem_report mem_report;
    _Atomic uint32_t live_sessions; /* Sessions; high bit = VELRI_EXCLUSIVE_BIT */
};

struct velri_session {
    velri_program *prog;
    velri_slot *decode_slot;
    velri_slot *prefill_slot; /* Non-null when prog->has_distinct_prefill; shares STATE */

    int32_t *token_ids_buf;
    size_t token_ids_bytes;
    float *logits_buf;
    size_t logits_bytes;
    int32_t *committed_tokens; /* [max_ctx] committed token history for O(delta) prefix reuse */

    /* Pre-allocated host F32 staging for `store: "disk"` inputs (0 B hot-path allocs). */
    float *disk_staging_buf;
    size_t disk_staging_bytes;
    size_t *decode_disk_offsets;
    void **decode_disk_handles;
    size_t *prefill_disk_offsets;
    void **prefill_disk_handles;

    /* Pre-allocated host PLE row-ID buffers (0 B hot-path allocs). */
    int32_t *ple_row_ids_buf;
    size_t ple_row_ids_elems;
    size_t *decode_ple_offsets;
    size_t *prefill_ple_offsets;
    int32_t *ple_disk_ids_scratch;
    size_t ple_disk_ids_cap;

    velri_sampler sampler;

    _Atomic uint32_t kv_pos;
    uint32_t max_ctx;
    uint32_t prefill_chunk_size;
    uint32_t vocab_size;
    uint32_t sliding_window;
    _Atomic bool needs_reset;
    _Atomic bool in_step;
};

static inline bool velri_rt_try_acquire_child(_Atomic uint32_t *counter) {
    uint32_t cur = atomic_load_explicit(counter, memory_order_acquire);
    for (;;) {
        if ((cur & VELRI_EXCLUSIVE_BIT) != 0U || cur >= (VELRI_EXCLUSIVE_BIT - 1U)) {
            return false;
        }
        if (atomic_compare_exchange_weak_explicit(counter, &cur, cur + 1U, memory_order_acq_rel,
                                                  memory_order_acquire)) {
            return true;
        }
    }
}

static inline void velri_rt_release_child(_Atomic uint32_t *counter) {
    atomic_fetch_sub_explicit(counter, 1U, memory_order_acq_rel);
}

static inline bool velri_rt_try_acquire_exclusive(_Atomic uint32_t *counter) {
    uint32_t expected = 0U;
    return atomic_compare_exchange_strong_explicit(counter, &expected, VELRI_EXCLUSIVE_BIT,
                                                   memory_order_acq_rel, memory_order_acquire);
}

static inline size_t velri_rt_sat_add_size(size_t a, size_t b) {
    return (a > SIZE_MAX - b) ? SIZE_MAX : (a + b);
}

static inline uint64_t velri_rt_default_seed(const velri_program *prog, bool has_seed,
                                             uint64_t seed) {
    if (has_seed) {
        return seed;
    }
    if (prog && prog->has_default_seed) {
        return prog->default_seed;
    }
    return UINT64_C(0x56454C52495F3031); /* Deterministic default ("VELRI_01") */
}

/* Cross-TU runtime helpers (defined in context.c, weights.c, and program.c). */
velri_rc velri_rt_rc_from_vl(velri_status st);
velri_rc velri_rt_program_build_batch_plan(velri_program *prog, uint32_t max_batch_tokens,
                                           uint32_t kv_cache_capacity, bool force_dry_run,
                                           velri_manifest *out_manifest, velri_plan **out_plan);
velri_rc velri_rt_fill_batch_memory_report(const velri_program *prog, const velri_plan *batch_plan,
                                           velri_program_mem_report *out_report);
void *velri_rt_program_find_disk_table(const velri_program *prog, const char *name);
velri_rc velri_rt_check_backend_options(const velri_ctx *ctx,
                                        const velri_cfg_backend_option *req_opts,
                                        uint32_t num_req_opts, char *err_msg, size_t err_cap);
void velri_rt_ctx_set_error(velri_ctx *ctx, const char *fmt, ...);
void velri_rt_ctx_clear_tls_error(const velri_ctx *ctx);
const velri_rt_weight_entry *velri_rt_model_find_weight(const velri_model *model, const char *name);
velri_rc velri_rt_model_bind_weight_typed(velri_model *model, const char *name,
                                          const void *host_data, size_t byte_size,
                                          velri_format_raw_dtype raw_dtype, bool from_container,
                                          uint32_t file_shard, uint64_t file_offset);
void velri_rt_convert_f16_to_f32(const uint16_t *src, float *dst, size_t elems);
void velri_rt_convert_bf16_to_f32(const uint16_t *src, float *dst, size_t elems);
void velri_rt_convert_f32_to_f16(const float *src, uint16_t *dst, size_t elems);
void velri_rt_convert_f32_to_bf16(const float *src, uint16_t *dst, size_t elems);
void velri_rt_convert_f16_to_bf16(const uint16_t *src, uint16_t *dst, size_t elems);
void velri_rt_convert_bf16_to_f16(const uint16_t *src, uint16_t *dst, size_t elems);

#endif /* VELRI_RUNTIME_INTERNAL_H */
