#ifndef VELRI_CONFIG_PLACEMENT_H
#define VELRI_CONFIG_PLACEMENT_H

#include <velri_lib/velri_lib.h>

/*
 * Velri Engine Configuration & Cascading Device Placement.
 *
 * Parses JSON configs (via `<velri/json.h>` with 0 external dependencies), validates
 * schema keys, placement locations (`store`: `vram:<index>` | `ram:0` | `disk` on supported
 * row-gathered scopes; `compute`/`prefill-compute`: `<backend>:<index>`, rejecting ambiguous
 * `device:N`), non-overlapping layer selectors (`"N"`, `"N-M"`), and generic `backends.<name>.*`
 * options validated by each owning backend brick.
 */

enum {
    VELRI_CFG_PATH_MAX = 512,
    VELRI_CFG_BACKEND_NAME_MAX = 32,
    VELRI_CFG_OPT_KEY_MAX = 64,
    VELRI_CFG_OPT_VAL_MAX = 128,
    VELRI_CFG_SCOPE_MAX = 128,
    VELRI_CFG_RULE_LABEL_MAX = 160,
    VELRI_CFG_ERR_MAX = 256
};

typedef enum {
    VELRI_LOC_UNSET = 0,
    VELRI_LOC_BACKEND = 1, /* "<backend>:<index>" (compute / prefill-compute only) */
    VELRI_LOC_RAM = 2,     /* "ram:0"             (store-only; maps to host-memory device) */
    VELRI_LOC_VRAM = 3,    /* "vram:<index>"      (store-only; maps to N-th non-host device) */
    VELRI_LOC_DISK = 4     /* "disk"              (store-only; random-access row streaming) */
} velri_loc_kind;

typedef struct {
    velri_loc_kind kind;
    char backend_name[VELRI_CFG_BACKEND_NAME_MAX];
    uint32_t local_index;
} velri_device_spec;

typedef enum {
    VELRI_ATTN_MECH_AUTO = 0,
    VELRI_ATTN_MECH_LATENT_KV = 1
} velri_attn_mechanism;

typedef struct {
    float temperature;
    float top_p;
    uint32_t top_k;
    float min_p;
    uint64_t seed;
    bool has_seed;
} velri_sampling_config;

typedef struct {
    char backend_name[VELRI_CFG_BACKEND_NAME_MAX];
    char key[VELRI_CFG_OPT_KEY_MAX];
    char value[VELRI_CFG_OPT_VAL_MAX];
} velri_cfg_backend_option;

typedef struct {
    uint32_t start;
    uint32_t end; /* inclusive */
} velri_layer_range;

typedef struct {
    char raw_key[64];
    velri_layer_range *ranges;
    uint32_t num_ranges;
} velri_layer_selector;

typedef struct {
    char scope_path[VELRI_CFG_SCOPE_MAX];
    char display_rule[VELRI_CFG_RULE_LABEL_MAX];
    int32_t selector_idx; /* -1 for non-selector rules, >= 0 into selectors[] */
    velri_device_spec store;
    velri_device_spec compute;
    velri_device_spec prefill_compute;
} velri_placement_rule;

typedef struct {
    char model_path[VELRI_CFG_PATH_MAX];
    velri_sampling_config sampling;
    uint32_t context_size;       /* 0 => unset */
    uint32_t prefill_chunk_size; /* 0 => unset */
    uint32_t kv_k_bits;          /* 0 => unset (defaults to 16-bit F16 for dense attention) */
    uint32_t kv_v_bits;          /* 0 => unset (defaults to 16-bit F16 for dense attention) */
    velri_attn_mechanism attn_mechanism;
    char chat_template_name[64];
    bool chat_template_enable_thinking;

    velri_cfg_backend_option *backend_options;
    uint32_t num_backend_options;
    uint32_t cap_backend_options;

    uint32_t disk_io_threads;
    uint32_t disk_prefetch_mib; /* zero: adaptive */

    char server_host[256];
    uint16_t server_port;
    uint32_t server_max_concurrent_requests;

    velri_layer_selector *selectors;
    uint32_t num_selectors;
    uint32_t cap_selectors;

    velri_placement_rule *rules;
    uint32_t num_rules;
    uint32_t cap_rules;
} velri_engine_config;

/* Resolved placement for one (scope_path, layer_idx) query. */
typedef struct {
    velri_device_spec store_spec;
    velri_device_spec compute_spec;
    velri_device_spec prefill_spec;

    velri_device_id store_dev;
    velri_device_id compute_dev;
    velri_device_id prefill_dev;
    bool store_is_disk;

    char store_source[VELRI_CFG_RULE_LABEL_MAX];
    char compute_source[VELRI_CFG_RULE_LABEL_MAX];
    char prefill_source[VELRI_CFG_RULE_LABEL_MAX];
} velri_resolved_placement;

/* Placement plan bound to a live `velri_context` (device IDs verified against registry). */
typedef struct {
    const velri_engine_config *cfg; /* Borrowed; must outlive plan */
    const velri_context *ctx;       /* Borrowed; must outlive plan */
    velri_device_id default_store_dev;
    velri_device_id default_compute_dev;
    velri_device_id host_ram_dev;
    bool has_host_ram_dev;
} velri_placement_plan;

/* Reports whether compute placements actually requested during graph construction differ. */
typedef struct {
    const velri_placement_plan *plan;
    bool is_prefill;
    bool distinct_compute;
    bool prefill_transfers_host_weight;
    velri_device_id last_decode_dev;
    velri_device_id last_prefill_dev;
    char err_msg[VELRI_CFG_ERR_MAX];
} velri_placement_builder_adapter;

/* ---- Lifecycle & Parsing ---- */

void velri_engine_config_init(velri_engine_config *cfg);
void velri_engine_config_destroy(velri_engine_config *cfg);
velri_status velri_engine_config_clone(const velri_engine_config *src, velri_engine_config *dst);

/* Look up a backend option in a raw option slice or parsed config (nullptr if absent). */
const char *velri_cfg_find_backend_opt_in(const velri_cfg_backend_option *opts, uint32_t count,
                                          const char *backend_name, const char *key);
const char *velri_engine_config_find_backend_opt(const velri_engine_config *cfg,
                                                 const char *backend_name, const char *key);

/* Parse full JSON config (requires top-level `model` object). `out_cfg` must have been
 * initialized with `velri_engine_config_init` (prior contents are replaced on success). */
velri_status velri_engine_config_parse(const char *json_data, size_t json_len,
                                       velri_engine_config *out_cfg, char *err_msg,
                                       size_t err_cap);

/* Same schema before context creation (`model` section is optional; `out_cfg` must be initialized). */
velri_status velri_engine_config_parse_backends(const char *json_data, size_t json_len,
                                                velri_engine_config *out_cfg, char *err_msg,
                                                size_t err_cap);

/* Parse a placement location string:
 * - `is_store == true`  (`store`):                     `vram:<index>`, `ram:0`, or `disk`.
 * - `is_store == false` (`compute`/`prefill-compute`): `<backend>:<index>`. */
velri_status velri_device_spec_parse(const char *text, bool is_store,
                                     velri_device_spec *out_spec, char *err_msg, size_t err_cap);

/* Format a device spec into a human-readable string. */
void velri_device_spec_format(const velri_device_spec *spec, char *out, size_t out_cap);

/* Validate layer selectors against a concrete model's `num_hidden_layers`. */
velri_status velri_engine_config_validate_layers(const velri_engine_config *cfg,
                                                 uint32_t num_hidden_layers, bool strict,
                                                 char *err_msg, size_t err_cap);

/* Map between a context device ID and its 0-based `vram:N` index among non-host devices. */
bool velri_placement_vram_index(const velri_context *ctx, velri_device_id dev,
                                uint32_t *out_vram_idx);
bool velri_placement_vram_dev(const velri_context *ctx, uint32_t vram_idx,
                              velri_device_id *out_dev, uint32_t *out_vram_count);

/* ---- Context Binding, Resolution & Inspection ---- */

velri_status velri_placement_plan_bind(const velri_engine_config *cfg, const velri_context *ctx,
                                       velri_device_id fallback_dev, velri_placement_plan *out_plan,
                                       char *err_msg, size_t err_cap);

velri_status velri_placement_resolve(const velri_placement_plan *plan, const char *scope_path,
                                     int32_t layer_idx, velri_resolved_placement *out,
                                     char *err_msg, size_t err_cap);

velri_status velri_placement_builder_cb(const char *scope_path, int32_t layer_idx, void *user,
                                        velri_device_id *out_store, velri_device_id *out_compute);

bool velri_placement_builder_is_disk_cb(const char *scope_path, int32_t layer_idx, void *user);

size_t velri_placement_format_inspect(const velri_placement_plan *plan, uint32_t num_hidden_layers,
                                      const velri_memory_report *mem_report, char *out_buf,
                                      size_t out_cap);

#endif /* VELRI_CONFIG_PLACEMENT_H */
