#include "runtime/runtime_internal.h"
#include "velri_version_gen.h"

#include <stdarg.h>
#include <stdio.h>
#include <string.h>

/* ---- Status Translation ---- */

velri_rc velri_rt_rc_from_vl(velri_status st) {
    switch (st) {
    case VELRI_OK:
        return VELRI_RC_OK;
    case VELRI_ERR_INVALID:
        return VELRI_RC_ERR_INVALID;
    case VELRI_ERR_OVERFLOW:
        return VELRI_RC_ERR_OVERFLOW;
    case VELRI_ERR_UNSUPPORTED:
        return VELRI_RC_ERR_UNSUPPORTED;
    case VELRI_ERR_NOMEM:
        return VELRI_RC_ERR_NOMEM;
    case VELRI_ERR_CANCELLED:
        return VELRI_RC_ERR_CANCELLED;
    case VELRI_ERR_IO:
        return VELRI_RC_ERR_IO;
    case VELRI_ERR_EXEC:
        return VELRI_RC_ERR_EXEC;
    case VELRI_ERR_BUSY:
        return VELRI_RC_ERR_BUSY;
    case VELRI_ERR_NOT_FOUND:
        return VELRI_RC_ERR_NOT_FOUND;
    default:
        return VELRI_RC_ERR_EXEC;
    }
}

const char *velri_rc_str(velri_rc rc) {
    switch (rc) {
    case VELRI_RC_OK:
        return "ok";
    case VELRI_RC_ERR_INVALID:
        return "invalid argument";
    case VELRI_RC_ERR_OVERFLOW:
        return "numeric or capacity overflow";
    case VELRI_RC_ERR_UNSUPPORTED:
        return "unsupported operation or configuration";
    case VELRI_RC_ERR_NOMEM:
        return "out of memory";
    case VELRI_RC_ERR_CANCELLED:
        return "cancelled";
    case VELRI_RC_ERR_EXEC:
        return "execution error";
    case VELRI_RC_ERR_BUSY:
        return "resource busy or requires reset";
    case VELRI_RC_ERR_NOT_FOUND:
        return "not found";
    case VELRI_RC_ERR_IO:
        return "I/O error";
    default:
        return "unknown error";
    }
}

const char *velri_version_string(void) { return VELRI_VERSION_STRING; }

uint64_t velri_monotonic_ns(void) { return velri_os_monotonic_ns(); }

/* ---- Thread-Local + Context-Backed Diagnostics ---- */

typedef struct {
    uint64_t owner_id;
    char msg[256];
} tls_err_slot;

static _Atomic uint64_t g_next_ctx_id = 0ULL;
static thread_local tls_err_slot g_tls_err = {.owner_id = 0ULL, .msg = {0}};

static inline void err_lock_acquire(velri_ctx *ctx) {
    while (atomic_flag_test_and_set_explicit(&ctx->err_lock, memory_order_acquire)) {
        /* Held only for <= 256-byte memcpy. */
    }
}

static inline void err_lock_release(velri_ctx *ctx) {
    atomic_flag_clear_explicit(&ctx->err_lock, memory_order_release);
}

void velri_rt_ctx_set_error(velri_ctx *ctx, const char *fmt, ...) {
    if (!ctx || !fmt) {
        return;
    }
    char tmp[sizeof(ctx->last_error)];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(tmp, sizeof(tmp), fmt, ap);
    va_end(ap);
    tmp[sizeof(tmp) - 1U] = '\0';

    g_tls_err.owner_id = ctx->id;
    memcpy(g_tls_err.msg, tmp, sizeof(tmp));

    err_lock_acquire(ctx);
    memcpy(ctx->last_error, tmp, sizeof(tmp));
    err_lock_release(ctx);
}

void velri_rt_ctx_clear_tls_error(const velri_ctx *ctx) {
    if (ctx && g_tls_err.owner_id == ctx->id) {
        g_tls_err.msg[0] = '\0';
    }
}

/* Overwrite `err_msg` unconditionally (unlike `velri_set_errf`, which preserves the first error). */
static void overwrite_errf(char *err_msg, size_t err_cap, const char *fmt, ...) {
    if (!err_msg || err_cap == 0U) {
        return;
    }
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err_msg, err_cap, fmt, ap);
    va_end(ap);
}

/* ---- Cancel Handle API ---- */

velri_rc velri_cancel_create(velri_cancel **out_cancel) {
    if (!out_cancel) {
        return VELRI_RC_ERR_INVALID;
    }
    *out_cancel = nullptr;
    velri_cancel *c = (velri_cancel *)calloc(1U, sizeof(*c));
    if (!c) {
        return VELRI_RC_ERR_NOMEM;
    }
    velri_cancel_init(&c->tok);
    *out_cancel = c;
    return VELRI_RC_OK;
}

void velri_cancel_destroy(velri_cancel *cancel) {
    free(cancel);
}

void velri_cancel_trigger(velri_cancel *cancel) {
    if (cancel) {
        velri_cancel_request(&cancel->tok);
    }
}

void velri_cancel_reset(velri_cancel *cancel) {
    if (cancel) {
        velri_cancel_clear(&cancel->tok);
    }
}

bool velri_cancel_triggered(const velri_cancel *cancel) {
    return cancel ? velri_cancel_is_requested(&cancel->tok) : false;
}

/* ---- Generic Backend Option Merging & Conflict Validation ---- */

static bool ctx_has_backend(const velri_ctx *ctx, const char *backend_name) {
    uint32_t n = velri_context_device_count(ctx->vl_ctx);
    for (uint32_t d = 0U; d < n; ++d) {
        velri_device_caps caps;
        if (velri_context_device_caps(ctx->vl_ctx, d, &caps) == VELRI_OK &&
            strcmp(caps.backend_name, backend_name) == 0) {
            return true;
        }
    }
    return false;
}

velri_rc velri_rt_check_backend_options(const velri_ctx *ctx,
                                        const velri_cfg_backend_option *req_opts,
                                        uint32_t num_req_opts, char *err_msg, size_t err_cap) {
    if (!ctx) {
        return VELRI_RC_ERR_INVALID;
    }
    for (uint32_t i = 0U; i < num_req_opts; ++i) {
        const velri_cfg_backend_option *req = &req_opts[i];
        /* Options targeting a backend not active in this context do not conflict. */
        if (!ctx_has_backend(ctx, req->backend_name)) {
            continue;
        }
        const char *active =
            velri_cfg_find_backend_opt_in(ctx->active_options, ctx->num_active_options,
                                          req->backend_name, req->key);
        if (velri_backend_option_compatible(req->backend_name, req->key, active, req->value)) {
            continue;
        }
        if (active) {
            overwrite_errf(err_msg, err_cap,
                         "backends.%s.%s='%s' conflicts with context setting '%s'",
                         req->backend_name, req->key, req->value, active);
        } else {
            overwrite_errf(
                err_msg, err_cap,
                "backends.%s.%s='%s' conflicts with context defaults (set at context creation)",
                req->backend_name, req->key, req->value);
        }
        return VELRI_RC_ERR_INVALID;
    }
    return VELRI_RC_OK;
}

static velri_rc merge_backend_options(const velri_ctx_options *opts,
                                      const velri_cfg_backend_option *json_opts,
                                      uint32_t num_json_opts,
                                      velri_cfg_backend_option **out_merged,
                                      uint32_t *out_count, char *err_msg, size_t err_cap) {
    *out_merged = nullptr;
    *out_count = 0U;

    uint32_t n_explicit = (opts && opts->backend_options) ? opts->num_backend_options : 0U;
    if (opts && opts->num_backend_options > 0U && !opts->backend_options) {
        overwrite_errf(err_msg, err_cap, "backend_options is null with num_backend_options > 0");
        return VELRI_RC_ERR_INVALID;
    }
    if (opts && opts->num_backends > 0U) {
        if (!opts->backends) {
            overwrite_errf(err_msg, err_cap, "backends allowlist is null with num_backends > 0");
            return VELRI_RC_ERR_INVALID;
        }
        for (uint32_t i = 0U; i < opts->num_backends; ++i) {
            if (!opts->backends[i] || opts->backends[i][0] == '\0') {
                overwrite_errf(err_msg, err_cap, "backends[%u]: null or empty backend name", i);
                return VELRI_RC_ERR_INVALID;
            }
        }
    }

    uint32_t max_total = n_explicit + num_json_opts;
    if (max_total < n_explicit) {
        return VELRI_RC_ERR_OVERFLOW;
    }
    if (max_total == 0U) {
        return VELRI_RC_OK;
    }

    velri_cfg_backend_option *merged =
        (velri_cfg_backend_option *)calloc(max_total, sizeof(*merged));
    if (!merged) {
        return VELRI_RC_ERR_NOMEM;
    }
    uint32_t count = 0U;

    for (uint32_t i = 0U; i < n_explicit; ++i) {
        const velri_backend_opt *eo = &opts->backend_options[i];
        if (!eo->backend_name || !eo->backend_name[0] || !eo->key || !eo->key[0] || !eo->value) {
            overwrite_errf(err_msg, err_cap, "backend_options[%u]: null or empty field", i);
            free(merged);
            return VELRI_RC_ERR_INVALID;
        }
        if (strlen(eo->backend_name) >= VELRI_CFG_BACKEND_NAME_MAX ||
            strlen(eo->key) >= VELRI_CFG_OPT_KEY_MAX ||
            strlen(eo->value) >= VELRI_CFG_OPT_VAL_MAX) {
            overwrite_errf(err_msg, err_cap, "backend_options[%u]: field exceeds maximum length", i);
            free(merged);
            return VELRI_RC_ERR_OVERFLOW;
        }
        if (velri_cfg_find_backend_opt_in(merged, count, eo->backend_name, eo->key) != nullptr) {
            overwrite_errf(err_msg, err_cap, "duplicate context option backends.%s.%s",
                         eo->backend_name, eo->key);
            free(merged);
            return VELRI_RC_ERR_INVALID;
        }
        if (velri_builtin_backend_exists(eo->backend_name)) {
            char opt_err[256] = {0};
            velri_status vst = velri_backend_validate_option(eo->backend_name, eo->key, eo->value,
                                                             opt_err, sizeof(opt_err));
            if (vst != VELRI_OK) {
                overwrite_errf(err_msg, err_cap, "%s",
                             opt_err[0] ? opt_err : "invalid backend option");
                free(merged);
                return velri_rt_rc_from_vl(vst);
            }
        }
        snprintf(merged[count].backend_name, sizeof(merged[count].backend_name), "%s",
                 eo->backend_name);
        snprintf(merged[count].key, sizeof(merged[count].key), "%s", eo->key);
        snprintf(merged[count].value, sizeof(merged[count].value), "%s", eo->value);
        count++;
    }

    for (uint32_t i = 0U; i < num_json_opts; ++i) {
        const velri_cfg_backend_option *jo = &json_opts[i];
        const char *existing =
            velri_cfg_find_backend_opt_in(merged, count, jo->backend_name, jo->key);
        if (existing) {
            if (!velri_backend_option_compatible(jo->backend_name, jo->key, existing, jo->value)) {
                overwrite_errf(err_msg, err_cap,
                             "backends.%s.%s='%s' conflicts with context option '%s'",
                             jo->backend_name, jo->key, jo->value, existing);
                free(merged);
                return VELRI_RC_ERR_INVALID;
            }
            continue;
        }
        merged[count++] = *jo;
    }

    *out_merged = merged;
    *out_count = count;
    return VELRI_RC_OK;
}

/* ---- Context API ---- */

static velri_rc create_context_with_options(const velri_ctx_options *opts,
                                            velri_cfg_backend_option *merged_opts,
                                            uint32_t num_merged_opts, velri_ctx **out_ctx,
                                            char *err_msg, size_t err_cap) {
    if (!out_ctx) {
        free(merged_opts);
        return VELRI_RC_ERR_INVALID;
    }
    *out_ctx = nullptr;

    velri_ctx *ctx = (velri_ctx *)calloc(1U, sizeof(*ctx));
    if (!ctx) {
        free(merged_opts);
        return VELRI_RC_ERR_NOMEM;
    }
    ctx->id = atomic_fetch_add_explicit(&g_next_ctx_id, 1ULL, memory_order_relaxed) + 1ULL;
    atomic_init(&ctx->live_children, 0U);
    atomic_flag_clear(&ctx->err_lock);
    ctx->active_options = merged_opts;
    ctx->num_active_options = num_merged_opts;

    velri_backend_option *vl_opts = nullptr;
    if (num_merged_opts > 0U) {
        vl_opts = (velri_backend_option *)calloc(num_merged_opts, sizeof(*vl_opts));
        if (!vl_opts) {
            free(ctx->active_options);
            free(ctx);
            return VELRI_RC_ERR_NOMEM;
        }
        for (uint32_t i = 0U; i < num_merged_opts; ++i) {
            vl_opts[i] = (velri_backend_option){
                .backend_name = ctx->active_options[i].backend_name,
                .key = ctx->active_options[i].key,
                .value = ctx->active_options[i].value,
            };
        }
    }

    velri_context_config vcfg = {
        .options = vl_opts,
        .num_options = num_merged_opts,
        .enabled_backends = opts ? opts->backends : nullptr,
        .num_enabled_backends = opts ? opts->num_backends : 0U,
    };
    velri_status st = velri_context_create(&vcfg, &ctx->vl_ctx);
    free(vl_opts);
    if (st != VELRI_OK) {
        velri_rc rc = velri_rt_rc_from_vl(st);
        overwrite_errf(err_msg, err_cap, "failed to open context: %s", velri_rc_str(rc));
        free(ctx->active_options);
        free(ctx);
        return rc;
    }

    *out_ctx = ctx;
    return VELRI_RC_OK;
}

velri_rc velri_ctx_create(const velri_ctx_options *opts, velri_ctx **out_ctx) {
    if (!out_ctx) {
        return VELRI_RC_ERR_INVALID;
    }
    *out_ctx = nullptr;
    velri_cfg_backend_option *merged = nullptr;
    uint32_t num_merged = 0U;
    velri_rc rc = merge_backend_options(opts, nullptr, 0U, &merged, &num_merged, nullptr, 0U);
    if (rc != VELRI_RC_OK) {
        return rc;
    }
    return create_context_with_options(opts, merged, num_merged, out_ctx, nullptr, 0U);
}

velri_rc velri_config_parse(const char *json, size_t json_len, velri_config **out_cfg,
                            char *err_msg, size_t err_cap) {
    if (err_msg && err_cap > 0U) {
        err_msg[0] = '\0';
    }
    if (!out_cfg || !json || json_len == 0U) {
        overwrite_errf(err_msg, err_cap, "config_parse: invalid arguments");
        return VELRI_RC_ERR_INVALID;
    }
    *out_cfg = nullptr;
    velri_config *c = (velri_config *)calloc(1U, sizeof(*c));
    if (!c) {
        overwrite_errf(err_msg, err_cap, "config_parse: out of memory");
        return VELRI_RC_ERR_NOMEM;
    }
    velri_engine_config_init(&c->cfg);
    char parse_err[VELRI_CFG_ERR_MAX] = {0};
    velri_status st =
        velri_engine_config_parse(json, json_len, &c->cfg, parse_err, sizeof(parse_err));
    if (st != VELRI_OK) {
        overwrite_errf(err_msg, err_cap, "%s", parse_err[0] ? parse_err : "invalid config JSON");
        velri_engine_config_destroy(&c->cfg);
        free(c);
        return velri_rt_rc_from_vl(st);
    }
    *out_cfg = c;
    return VELRI_RC_OK;
}

void velri_config_destroy(velri_config *cfg) {
    if (!cfg) {
        return;
    }
    velri_engine_config_destroy(&cfg->cfg);
    free(cfg);
}

velri_rc velri_config_get_server(const velri_config *cfg, velri_server_config *out_cfg) {
    if (!out_cfg) {
        return VELRI_RC_ERR_INVALID;
    }
    velri_engine_config def;
    const velri_engine_config *src = nullptr;
    if (cfg) {
        src = &cfg->cfg;
    } else {
        velri_engine_config_init(&def);
        src = &def;
    }
    memset(out_cfg, 0, sizeof(*out_cfg));
    snprintf(out_cfg->host, sizeof(out_cfg->host), "%s", src->server_host);
    out_cfg->port = src->server_port;
    out_cfg->max_concurrent_requests = src->server_max_concurrent_requests;
    snprintf(out_cfg->model_path, sizeof(out_cfg->model_path), "%s", src->model_path);
    snprintf(out_cfg->chat_template, sizeof(out_cfg->chat_template), "%s", src->chat_template_name);
    out_cfg->enable_thinking = src->chat_template_enable_thinking;
    return VELRI_RC_OK;
}

velri_rc velri_ctx_create_from_config(const velri_ctx_options *opts, const velri_config *cfg,
                                      velri_ctx **out_ctx, char *err_msg, size_t err_cap) {
    if (err_msg && err_cap > 0U) {
        err_msg[0] = '\0';
    }
    if (!out_ctx || !cfg) {
        overwrite_errf(err_msg, err_cap, "ctx_create_from_config: invalid arguments");
        return VELRI_RC_ERR_INVALID;
    }
    *out_ctx = nullptr;
    velri_cfg_backend_option *merged = nullptr;
    uint32_t num_merged = 0U;
    velri_rc rc =
        merge_backend_options(opts, cfg->cfg.backend_options, cfg->cfg.num_backend_options, &merged,
                              &num_merged, err_msg, err_cap);
    if (rc != VELRI_RC_OK) {
        return rc;
    }
    return create_context_with_options(opts, merged, num_merged, out_ctx, err_msg, err_cap);
}

velri_rc velri_ctx_create_from_json(const velri_ctx_options *opts, const char *json, size_t json_len,
                                    velri_ctx **out_ctx, char *err_msg, size_t err_cap) {
    if (err_msg && err_cap > 0U) {
        err_msg[0] = '\0';
    }
    if (!out_ctx) {
        return VELRI_RC_ERR_INVALID;
    }
    *out_ctx = nullptr;

    velri_engine_config cfg;
    velri_engine_config_init(&cfg);
    velri_status st =
        velri_engine_config_parse_backends(json, json_len, &cfg, err_msg, err_cap);
    if (st != VELRI_OK) {
        velri_engine_config_destroy(&cfg);
        return velri_rt_rc_from_vl(st);
    }

    velri_cfg_backend_option *merged = nullptr;
    uint32_t num_merged = 0U;
    velri_rc rc = merge_backend_options(opts, cfg.backend_options, cfg.num_backend_options, &merged,
                                        &num_merged, err_msg, err_cap);
    velri_engine_config_destroy(&cfg);
    if (rc != VELRI_RC_OK) {
        return rc;
    }
    return create_context_with_options(opts, merged, num_merged, out_ctx, err_msg, err_cap);
}

velri_rc velri_ctx_destroy(velri_ctx *ctx) {
    if (!ctx) {
        return VELRI_RC_OK;
    }
    if (!velri_rt_try_acquire_exclusive(&ctx->live_children)) {
        uint32_t lc = atomic_load_explicit(&ctx->live_children, memory_order_acquire) &
                      ~VELRI_EXCLUSIVE_BIT;
        velri_rt_ctx_set_error(ctx,
                               "ctx_destroy: cannot destroy context with %u live dependent object(s)",
                               lc);
        return VELRI_RC_ERR_BUSY;
    }
    if (g_tls_err.owner_id == ctx->id) {
        g_tls_err.owner_id = 0ULL;
        g_tls_err.msg[0] = '\0';
    }
    velri_context_destroy(ctx->vl_ctx);
    free(ctx->active_options);
    free(ctx);
    return VELRI_RC_OK;
}

uint32_t velri_ctx_device_count(const velri_ctx *ctx) {
    return (ctx && ctx->vl_ctx) ? velri_context_device_count(ctx->vl_ctx) : 0U;
}

velri_rc velri_ctx_device_info(const velri_ctx *ctx, uint32_t device_id,
                               velri_device_info *out_info) {
    if (!ctx || !ctx->vl_ctx || !out_info) {
        return VELRI_RC_ERR_INVALID;
    }
    if (device_id >= velri_context_device_count(ctx->vl_ctx)) {
        /* Diagnostic cache is logically mutable on query errors. */
        velri_rt_ctx_set_error((velri_ctx *)ctx, "ctx_device_info: device %u not found", device_id);
        return VELRI_RC_ERR_NOT_FOUND;
    }
    velri_device_caps caps;
    velri_status st = velri_context_device_caps(ctx->vl_ctx, device_id, &caps);
    if (st != VELRI_OK) {
        velri_rt_ctx_set_error((velri_ctx *)ctx, "ctx_device_info: failed querying device %u",
                               device_id);
        return velri_rt_rc_from_vl(st);
    }
    memset(out_info, 0, sizeof(*out_info));
    out_info->device_id = device_id;
    out_info->local_index = caps.local_index;
    snprintf(out_info->backend_name, sizeof(out_info->backend_name), "%s", caps.backend_name);
    snprintf(out_info->device_name, sizeof(out_info->device_name), "%s", caps.device_name);
    out_info->is_host_memory = caps.is_host_memory;
    out_info->worker_count = caps.worker_count;
    out_info->is_uma = caps.is_uma;
    out_info->total_memory_bytes = caps.mem_total_known ? caps.mem_total_bytes : 0ULL;
    return VELRI_RC_OK;
}

const char *velri_ctx_last_error(const velri_ctx *ctx) {
    static thread_local char fallback_buf[256];
    if (!ctx) {
        fallback_buf[0] = '\0';
        return fallback_buf;
    }
    if (g_tls_err.owner_id == ctx->id) {
        return g_tls_err.msg;
    }
    velri_ctx *mctx = (velri_ctx *)ctx;
    err_lock_acquire(mctx);
    memcpy(fallback_buf, mctx->last_error, sizeof(fallback_buf));
    err_lock_release(mctx);
    fallback_buf[sizeof(fallback_buf) - 1U] = '\0';
    return fallback_buf;
}
