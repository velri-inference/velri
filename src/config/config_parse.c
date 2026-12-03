#include "config/placement_internal.h"
#include "config/sampling_limits.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- Shared Enum Tables & Diagnostic/JSON Helpers ---- */

typedef struct {
    const char *name;
    int value;
} cfg_enum_entry;

static const cfg_enum_entry k_attn_mech_table[] = {
    {"latent-kv", VELRI_ATTN_MECH_LATENT_KV},
    {"auto", VELRI_ATTN_MECH_AUTO},
};

static bool lookup_enum_str(const cfg_enum_entry *table, size_t count, const char *text,
                            int *out_value) {
    for (size_t i = 0U; i < count; ++i) {
        if (strcmp(table[i].name, text) == 0) {
            *out_value = table[i].value;
            return true;
        }
    }
    return false;
}

void velri_cfg_join_label4(char *dst, size_t cap, const char *a, const char *b, const char *c,
                           const char *d) {
    if (!dst || cap == 0U) {
        return;
    }
    size_t pos = 0U;
    const char *parts[4] = {a, b, c, d};
    for (size_t i = 0U; i < 4U; ++i) {
        if (!parts[i]) {
            continue;
        }
        size_t n = strlen(parts[i]);
        size_t avail = (cap - 1U) - pos;
        if (n > avail) {
            n = avail;
        }
        if (n > 0U) {
            memcpy(dst + pos, parts[i], n);
            pos += n;
        }
    }
    dst[pos] = '\0';
}

velri_status velri_cfg_decode_cstr_buf(velri_json_str s, char *dst, size_t dst_cap,
                                       const char *path, char *err_msg, size_t err_cap) {
    size_t len = 0U;
    velri_status st = velri_cfg_st_from_rc(velri_json_str_decode(s, dst, dst_cap, &len));
    if (st != VELRI_OK) {
        velri_set_errf(err_msg, err_cap, "%s: string exceeds maximum length", path);
        return st;
    }
    if (memchr(dst, '\0', len) != nullptr) {
        velri_set_errf(err_msg, err_cap, "%s: embedded NUL character not allowed", path);
        return VELRI_ERR_INVALID;
    }
    return VELRI_OK;
}

velri_status velri_cfg_read_cstr_buf(velri_json_reader *r, char *dst, size_t dst_cap,
                                     const char *path, char *err_msg, size_t err_cap) {
    velri_json_str s;
    velri_status st = velri_cfg_st_from_rc(velri_json_read_string(r, &s));
    if (st != VELRI_OK) {
        velri_set_errf(err_msg, err_cap, "%s: %s", path, r->err_msg);
        return st;
    }
    return velri_cfg_decode_cstr_buf(s, dst, dst_cap, path, err_msg, err_cap);
}

static velri_status read_attn_mech(velri_json_reader *r, velri_attn_mechanism *out_value,
                                   char *err_msg, size_t err_cap) {
    char buf[48];
    velri_status st =
        velri_cfg_read_cstr_buf(r, buf, sizeof(buf), "attention-mechanism", err_msg, err_cap);
    if (st != VELRI_OK) {
        return st;
    }
    if (strcmp(buf, "flash-attention") == 0) {
        velri_set_errf(
            err_msg, err_cap,
            "attention-mechanism: 'flash-attention' is not yet implemented as a distinct option; "
            "omit or use 'auto' or 'latent-kv'");
        return VELRI_ERR_UNSUPPORTED;
    }
    int v = VELRI_ATTN_MECH_AUTO;
    if (!lookup_enum_str(k_attn_mech_table, VELRI_CFG_ARRAY_COUNT(k_attn_mech_table), buf, &v)) {
        velri_set_errf(err_msg, err_cap, "attention-mechanism: unsupported value '%s'", buf);
        return VELRI_ERR_INVALID;
    }
    *out_value = (velri_attn_mechanism)v;
    return VELRI_OK;
}

velri_status velri_cfg_fail_unknown_key(velri_json_str key, const char *prefix, char *err_msg,
                                        size_t err_cap) {
    char kbuf[64] = {0};
    size_t len = 0U;
    if (velri_json_str_decode(key, kbuf, sizeof(kbuf), &len) != VELRI_RC_OK ||
        memchr(kbuf, '\0', len) != nullptr) {
        size_t n = (key.len < 60U) ? key.len : 60U;
        for (size_t i = 0U; i < n; ++i) {
            unsigned char c = (unsigned char)key.ptr[i];
            kbuf[i] = (c >= 0x20U && c < 0x7FU) ? (char)c : '?';
        }
        if (key.len > n) {
            memcpy(kbuf + n, "...", 3U);
            n += 3U;
        }
        kbuf[n] = '\0';
    }
    if (prefix && prefix[0] != '\0') {
        velri_set_errf(err_msg, err_cap, "%s: unknown key '%s'", prefix, kbuf);
    } else {
        velri_set_errf(err_msg, err_cap, "unknown top-level config key '%s'", kbuf);
    }
    return VELRI_ERR_INVALID;
}

bool velri_cfg_check_dup(uint32_t *seen, uint32_t bit, const char *obj, const char *key,
                         char *err_msg, size_t err_cap) {
    if ((*seen & bit) != 0U) {
        velri_set_errf(err_msg, err_cap, "%s: duplicate '%s'", obj, key);
        return false;
    }
    *seen |= bit;
    return true;
}

bool velri_cfg_grow_array(void *old_ptr, void **out_ptr, uint32_t *cap, uint32_t count,
                          size_t elem_size) {
    if (count < *cap) {
        *out_ptr = old_ptr;
        return true;
    }
    if (count == UINT32_MAX) {
        return false;
    }
    uint32_t nc = (*cap == 0U) ? 8U : ((*cap <= UINT32_MAX / 2U) ? (*cap * 2U) : UINT32_MAX);
    if (nc < count + 1U) {
        nc = count + 1U;
    }
    size_t nc_sz = nc;
    if (nc_sz > SIZE_MAX / elem_size) {
        return false;
    }
    void *np = realloc(old_ptr, nc_sz * elem_size);
    if (!np) {
        return false;
    }
    *out_ptr = np;
    *cap = nc;
    return true;
}

bool velri_cfg_is_valid_ident(const char *s, size_t len) {
    if (len == 0U) {
        return false;
    }
    for (size_t i = 0U; i < len; ++i) {
        char c = s[i];
        if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-')) {
            return false;
        }
    }
    return true;
}

static velri_status read_u32_range(velri_json_reader *r, uint32_t *out, uint32_t min_v,
                                   uint32_t max_v, const char *path, char *err_msg,
                                   size_t err_cap) {
    uint64_t v = 0U;
    velri_status st = velri_cfg_st_from_rc(velri_json_read_u64(r, &v));
    if (st != VELRI_OK) {
        velri_set_errf(err_msg, err_cap, "%s: %s", path, r->err_msg);
        return st;
    }
    if (v > (uint64_t)UINT32_MAX) {
        velri_set_errf(err_msg, err_cap, "%s: value exceeds uint32 range", path);
        return VELRI_ERR_OVERFLOW;
    }
    uint32_t u = (uint32_t)v;
    if (u < min_v || u > max_v) {
        velri_set_errf(err_msg, err_cap, "%s: value %u out of range %u..%u", path, u, min_v,
                           max_v);
        return VELRI_ERR_INVALID;
    }
    *out = u;
    return VELRI_OK;
}

static velri_status read_sampling_float(velri_json_reader *r, float *out, bool (*valid)(double),
                                        const char *path, char *err_msg, size_t err_cap) {
    double v = 0.0;
    velri_status st = velri_cfg_st_from_rc(velri_json_read_f64(r, &v));
    if (st != VELRI_OK) {
        velri_set_errf(err_msg, err_cap, "%s: %s", path, r->err_msg);
        return st;
    }
    if (!valid(v)) {
        velri_set_errf(err_msg, err_cap, "%s: expected finite float in range", path);
        return VELRI_ERR_INVALID;
    }
    *out = (float)v;
    return VELRI_OK;
}

/* ---- Top-Level Config Section Parsers ---- */

typedef struct {
    const char *key;
    uint32_t *target;
    uint32_t min_v;
    uint32_t max_v;
    const char *path;
} u32_obj_field;

static velri_status parse_u32_object(velri_json_reader *r, const char *obj_name,
                                     const u32_obj_field *fields, uint32_t n_fields, char *err_msg,
                                     size_t err_cap) {
    velri_json_iter it;
    velri_status st = velri_cfg_st_from_rc(velri_json_begin_object(r, &it));
    if (st != VELRI_OK) {
        velri_set_errf(err_msg, err_cap, "%s: %s", obj_name, r->err_msg);
        return st;
    }
    uint32_t seen = 0U;
    bool more = false;
    velri_json_str key;
    while ((st = velri_cfg_st_from_rc(velri_json_next_member(r, &it, &key, &more))) == VELRI_OK &&
           more) {
        bool hit = false;
        for (uint32_t i = 0U; i < n_fields; ++i) {
            if (velri_json_str_eq(key, fields[i].key)) {
                if (!velri_cfg_check_dup(&seen, 1U << i, obj_name, fields[i].key, err_msg, err_cap)) {
                    return VELRI_ERR_INVALID;
                }
                st = read_u32_range(r, fields[i].target, fields[i].min_v, fields[i].max_v,
                                    fields[i].path, err_msg, err_cap);
                hit = true;
                break;
            }
        }
        if (!hit) {
            if (strcmp(obj_name, "context") == 0 && velri_json_str_eq(key, "max-seq-len")) {
                velri_set_errf(
                    err_msg, err_cap,
                    "context.max-seq-len was renamed to context.prefill-chunk-size");
                return VELRI_ERR_INVALID;
            }
            return velri_cfg_fail_unknown_key(key, obj_name, err_msg, err_cap);
        }
        if (st != VELRI_OK) {
            return st;
        }
    }
    if (st != VELRI_OK) {
        velri_set_errf(err_msg, err_cap, "%s: %s", obj_name, r->err_msg);
    }
    return st;
}

static velri_status parse_server_object(velri_json_reader *r, velri_engine_config *cfg,
                                        char *err_msg, size_t err_cap) {
    enum {
        SRV_SEEN_HOST = 1U << 0,
        SRV_SEEN_PORT = 1U << 1,
        SRV_SEEN_MAX_CONC = 1U << 2,
    };
    velri_json_iter it;
    velri_status st = velri_cfg_st_from_rc(velri_json_begin_object(r, &it));
    if (st != VELRI_OK) {
        velri_set_errf(err_msg, err_cap, "server: %s", r->err_msg);
        return st;
    }
    uint32_t seen = 0U;
    bool more = false;
    velri_json_str key;
    while ((st = velri_cfg_st_from_rc(velri_json_next_member(r, &it, &key, &more))) == VELRI_OK &&
           more) {
        if (velri_json_str_eq(key, "host")) {
            if (!velri_cfg_check_dup(&seen, SRV_SEEN_HOST, "server", "host", err_msg, err_cap)) {
                return VELRI_ERR_INVALID;
            }
            st = velri_cfg_read_cstr_buf(r, cfg->server_host, sizeof(cfg->server_host),
                                         "server.host", err_msg, err_cap);
            if (st == VELRI_OK && cfg->server_host[0] == '\0') {
                velri_set_errf(err_msg, err_cap, "server.host: must not be empty");
                return VELRI_ERR_INVALID;
            }
        } else if (velri_json_str_eq(key, "port")) {
            if (!velri_cfg_check_dup(&seen, SRV_SEEN_PORT, "server", "port", err_msg, err_cap)) {
                return VELRI_ERR_INVALID;
            }
            uint32_t port = 0U;
            st = read_u32_range(r, &port, 1U, 65535U, "server.port", err_msg, err_cap);
            if (st == VELRI_OK) {
                cfg->server_port = (uint16_t)port;
            }
        } else if (velri_json_str_eq(key, "max-concurrent-requests")) {
            if (!velri_cfg_check_dup(&seen, SRV_SEEN_MAX_CONC, "server", "max-concurrent-requests",
                                     err_msg, err_cap)) {
                return VELRI_ERR_INVALID;
            }
            st = read_u32_range(r, &cfg->server_max_concurrent_requests, 1U,
                                (uint32_t)VELRI_SERVER_MAX_CONCURRENT_REQUESTS,
                                "server.max-concurrent-requests", err_msg, err_cap);
        } else {
            return velri_cfg_fail_unknown_key(key, "server", err_msg, err_cap);
        }
        if (st != VELRI_OK) {
            return st;
        }
    }
    if (st != VELRI_OK) {
        velri_set_errf(err_msg, err_cap, "server: %s", r->err_msg);
    }
    return st;
}

static velri_status parse_chat_template_kwargs(velri_json_reader *r, velri_engine_config *cfg,
                                               char *err_msg, size_t err_cap) {
    enum { KW_SEEN_ENABLE_THINKING = 1U << 0 };
    velri_json_iter it;
    velri_status st = velri_cfg_st_from_rc(velri_json_begin_object(r, &it));
    if (st != VELRI_OK) {
        velri_set_errf(err_msg, err_cap, "chat-template.kwargs: %s", r->err_msg);
        return st;
    }
    uint32_t seen = 0U;
    bool more = false;
    velri_json_str key;
    while ((st = velri_cfg_st_from_rc(velri_json_next_member(r, &it, &key, &more))) == VELRI_OK &&
           more) {
        if (velri_json_str_eq(key, "enable_thinking")) {
            if (!velri_cfg_check_dup(&seen, KW_SEEN_ENABLE_THINKING, "chat-template.kwargs",
                                     "enable_thinking", err_msg, err_cap)) {
                return VELRI_ERR_INVALID;
            }
            st = velri_cfg_st_from_rc(
                velri_json_read_bool(r, &cfg->chat_template_enable_thinking));
            if (st != VELRI_OK) {
                velri_set_errf(err_msg, err_cap, "chat-template.kwargs.enable_thinking: %s",
                               r->err_msg);
                return st;
            }
        } else {
            return velri_cfg_fail_unknown_key(key, "chat-template.kwargs", err_msg, err_cap);
        }
    }
    if (st != VELRI_OK) {
        velri_set_errf(err_msg, err_cap, "chat-template.kwargs: %s", r->err_msg);
    }
    return st;
}

static velri_status parse_chat_template_object(velri_json_reader *r, velri_engine_config *cfg,
                                               char *err_msg, size_t err_cap) {
    enum {
        CT_SEEN_NAME = 1U << 0,
        CT_SEEN_KWARGS = 1U << 1,
    };
    velri_json_iter it;
    velri_status st = velri_cfg_st_from_rc(velri_json_begin_object(r, &it));
    if (st != VELRI_OK) {
        velri_set_errf(err_msg, err_cap, "chat-template: %s", r->err_msg);
        return st;
    }
    uint32_t seen = 0U;
    bool more = false;
    velri_json_str key;
    while ((st = velri_cfg_st_from_rc(velri_json_next_member(r, &it, &key, &more))) == VELRI_OK &&
           more) {
        if (velri_json_str_eq(key, "name")) {
            if (!velri_cfg_check_dup(&seen, CT_SEEN_NAME, "chat-template", "name", err_msg,
                                     err_cap)) {
                return VELRI_ERR_INVALID;
            }
            st = velri_cfg_read_cstr_buf(r, cfg->chat_template_name,
                                         sizeof(cfg->chat_template_name), "chat-template.name",
                                         err_msg, err_cap);
            if (st == VELRI_OK && cfg->chat_template_name[0] == '\0') {
                velri_set_errf(err_msg, err_cap, "chat-template.name: must not be empty");
                return VELRI_ERR_INVALID;
            }
        } else if (velri_json_str_eq(key, "kwargs")) {
            if (!velri_cfg_check_dup(&seen, CT_SEEN_KWARGS, "chat-template", "kwargs", err_msg,
                                     err_cap)) {
                return VELRI_ERR_INVALID;
            }
            st = parse_chat_template_kwargs(r, cfg, err_msg, err_cap);
        } else {
            return velri_cfg_fail_unknown_key(key, "chat-template", err_msg, err_cap);
        }
        if (st != VELRI_OK) {
            return st;
        }
    }
    if (st != VELRI_OK) {
        velri_set_errf(err_msg, err_cap, "chat-template: %s", r->err_msg);
    }
    return st;
}

velri_status velri_cfg_parse_sampling(velri_json_reader *r, velri_sampling_config *out,
                                      char *err_msg, size_t err_cap) {
    enum {
        SAMP_SEEN_TEMP = 1U << 0,
        SAMP_SEEN_TOP_P = 1U << 1,
        SAMP_SEEN_TOP_K = 1U << 2,
        SAMP_SEEN_MIN_P = 1U << 3,
        SAMP_SEEN_SEED = 1U << 4,
    };
    velri_json_iter it;
    velri_status st = velri_cfg_st_from_rc(velri_json_begin_object(r, &it));
    if (st != VELRI_OK) {
        velri_set_errf(err_msg, err_cap, "model.sampling: %s", r->err_msg);
        return st;
    }
    uint32_t seen = 0U;
    bool more = false;
    velri_json_str key;
    while ((st = velri_cfg_st_from_rc(velri_json_next_member(r, &it, &key, &more))) == VELRI_OK &&
           more) {
        if (velri_json_str_eq(key, "temperature")) {
            if (!velri_cfg_check_dup(&seen, SAMP_SEEN_TEMP, "model.sampling", "temperature",
                                     err_msg, err_cap)) {
                return VELRI_ERR_INVALID;
            }
            st = read_sampling_float(r, &out->temperature, velri_sampling_valid_temperature,
                                     "model.sampling.temperature", err_msg, err_cap);
        } else if (velri_json_str_eq(key, "top-p")) {
            if (!velri_cfg_check_dup(&seen, SAMP_SEEN_TOP_P, "model.sampling", "top-p", err_msg,
                                     err_cap)) {
                return VELRI_ERR_INVALID;
            }
            st = read_sampling_float(r, &out->top_p, velri_sampling_valid_top_p,
                                     "model.sampling.top-p", err_msg, err_cap);
        } else if (velri_json_str_eq(key, "top-k")) {
            if (!velri_cfg_check_dup(&seen, SAMP_SEEN_TOP_K, "model.sampling", "top-k", err_msg,
                                     err_cap)) {
                return VELRI_ERR_INVALID;
            }
            st = read_u32_range(r, &out->top_k, 0U, UINT32_MAX, "model.sampling.top-k", err_msg,
                                err_cap);
        } else if (velri_json_str_eq(key, "min-p")) {
            if (!velri_cfg_check_dup(&seen, SAMP_SEEN_MIN_P, "model.sampling", "min-p", err_msg,
                                     err_cap)) {
                return VELRI_ERR_INVALID;
            }
            st = read_sampling_float(r, &out->min_p, velri_sampling_valid_probability,
                                     "model.sampling.min-p", err_msg, err_cap);
        } else if (velri_json_str_eq(key, "seed")) {
            if (!velri_cfg_check_dup(&seen, SAMP_SEEN_SEED, "model.sampling", "seed", err_msg,
                                     err_cap)) {
                return VELRI_ERR_INVALID;
            }
            st = velri_cfg_st_from_rc(velri_json_read_u64(r, &out->seed));
            if (st != VELRI_OK) {
                velri_set_errf(err_msg, err_cap, "model.sampling.seed: %s", r->err_msg);
            } else {
                out->has_seed = true;
            }
        } else {
            return velri_cfg_fail_unknown_key(key, "model.sampling", err_msg, err_cap);
        }
        if (st != VELRI_OK) {
            return st;
        }
    }
    if (st != VELRI_OK) {
        velri_set_errf(err_msg, err_cap, "model.sampling: %s", r->err_msg);
    }
    return st;
}

/* ---- Generic Backend-Agnostic `backends.<name>` Parser ---- */

static velri_status append_backend_opt(velri_engine_config *cfg, const char *backend_name,
                                       const char *key, const char *value) {
    void *np = nullptr;
    if (!velri_cfg_grow_array(cfg->backend_options, &np, &cfg->cap_backend_options,
                              cfg->num_backend_options, sizeof(*cfg->backend_options))) {
        return VELRI_ERR_NOMEM;
    }
    cfg->backend_options = (velri_cfg_backend_option *)np;
    velri_cfg_backend_option *slot = &cfg->backend_options[cfg->num_backend_options++];
    memset(slot, 0, sizeof(*slot));
    snprintf(slot->backend_name, sizeof(slot->backend_name), "%s", backend_name);
    snprintf(slot->key, sizeof(slot->key), "%s", key);
    snprintf(slot->value, sizeof(slot->value), "%s", value);
    return VELRI_OK;
}

static velri_status parse_single_backend_section(velri_json_reader *r, const char *bname,
                                                 velri_engine_config *cfg, char *err_msg,
                                                 size_t err_cap) {
    char section_path[VELRI_CFG_BACKEND_NAME_MAX + 16];
    velri_cfg_join_label4(section_path, sizeof(section_path), "backends.", bname, nullptr, nullptr);

    velri_json_iter it;
    velri_status st = velri_cfg_st_from_rc(velri_json_begin_object(r, &it));
    if (st != VELRI_OK) {
        velri_set_errf(err_msg, err_cap, "%s: %s", section_path, r->err_msg);
        return st;
    }

    bool is_builtin = velri_builtin_backend_exists(bname);
    char seen_keys[64][VELRI_CFG_OPT_KEY_MAX];
    uint32_t num_seen_keys = 0U;
    bool more = false;
    velri_json_str key;
    while ((st = velri_cfg_st_from_rc(velri_json_next_member(r, &it, &key, &more))) == VELRI_OK &&
           more) {
        char kbuf[VELRI_CFG_OPT_KEY_MAX];
        st = velri_cfg_decode_cstr_buf(key, kbuf, sizeof(kbuf), section_path, err_msg, err_cap);
        if (st != VELRI_OK) {
            return st;
        }
        if (kbuf[0] == '\0') {
            velri_set_errf(err_msg, err_cap, "%s: empty option key not allowed", section_path);
            return VELRI_ERR_INVALID;
        }
        for (uint32_t i = 0U; i < num_seen_keys; ++i) {
            if (strcmp(seen_keys[i], kbuf) == 0) {
                velri_set_errf(err_msg, err_cap, "%s: duplicate '%s'", section_path, kbuf);
                return VELRI_ERR_INVALID;
            }
        }
        if (num_seen_keys >= (uint32_t)VELRI_CFG_ARRAY_COUNT(seen_keys)) {
            velri_set_errf(err_msg, err_cap, "%s: too many options in section", section_path);
            return VELRI_ERR_OVERFLOW;
        }
        snprintf(seen_keys[num_seen_keys++], sizeof(seen_keys[0]), "%s", kbuf);

        char opt_path[VELRI_CFG_BACKEND_NAME_MAX + VELRI_CFG_OPT_KEY_MAX + 16];
        velri_cfg_join_label4(opt_path, sizeof(opt_path), section_path, ".", kbuf, nullptr);

        char vbuf[VELRI_CFG_OPT_VAL_MAX];
        velri_json_type vt = velri_json_peek(r);
        if (vt == VELRI_JSON_STRING) {
            st = velri_cfg_read_cstr_buf(r, vbuf, sizeof(vbuf), opt_path, err_msg, err_cap);
        } else if (vt == VELRI_JSON_BOOL) {
            bool bv = false;
            st = velri_cfg_st_from_rc(velri_json_read_bool(r, &bv));
            if (st != VELRI_OK) {
                velri_set_errf(err_msg, err_cap, "%s: %s", opt_path, r->err_msg);
            } else {
                snprintf(vbuf, sizeof(vbuf), "%s", bv ? "true" : "false");
            }
        } else if (vt == VELRI_JSON_NUMBER) {
            size_t start = r->pos;
            st = velri_cfg_st_from_rc(velri_json_skip(r));
            if (st != VELRI_OK) {
                velri_set_errf(err_msg, err_cap, "%s: %s", opt_path, r->err_msg);
            } else {
                size_t nlen = r->pos - start;
                if (nlen == 0U || nlen >= sizeof(vbuf)) {
                    velri_set_errf(err_msg, err_cap, "%s: numeric option exceeds maximum length",
                                       opt_path);
                    return VELRI_ERR_OVERFLOW;
                }
                memcpy(vbuf, r->data + start, nlen);
                vbuf[nlen] = '\0';
            }
        } else if (!is_builtin && (vt == VELRI_JSON_OBJECT || vt == VELRI_JSON_ARRAY ||
                                   vt == VELRI_JSON_NULL)) {
            st = velri_cfg_st_from_rc(velri_json_skip(r));
            if (st != VELRI_OK) {
                velri_set_errf(err_msg, err_cap, "%s: %s", opt_path, r->err_msg);
                return st;
            }
            continue;
        } else {
            velri_set_errf(err_msg, err_cap, "%s: expected scalar option value", opt_path);
            return VELRI_ERR_INVALID;
        }
        if (st != VELRI_OK) {
            return st;
        }

        if (is_builtin) {
            char opt_err[VELRI_CFG_ERR_MAX] = {0};
            velri_status vst = velri_backend_validate_option(bname, kbuf, vbuf, opt_err,
                                                             sizeof(opt_err));
            if (vst != VELRI_OK) {
                velri_set_errf(err_msg, err_cap, "%s",
                                   opt_err[0] ? opt_err : "invalid backend option");
                return vst;
            }
        }
        st = append_backend_opt(cfg, bname, kbuf, vbuf);
        if (st != VELRI_OK) {
            return st;
        }
    }
    if (st != VELRI_OK) {
        velri_set_errf(err_msg, err_cap, "%s: %s", section_path, r->err_msg);
    }
    return st;
}

static velri_status parse_backends_object(velri_json_reader *r, velri_engine_config *cfg,
                                          char *err_msg, size_t err_cap) {
    velri_json_iter it;
    velri_status st = velri_cfg_st_from_rc(velri_json_begin_object(r, &it));
    if (st != VELRI_OK) {
        velri_set_errf(err_msg, err_cap, "backends: %s", r->err_msg);
        return st;
    }

    char seen_names[32][VELRI_CFG_BACKEND_NAME_MAX];
    uint32_t num_seen = 0U;
    bool more = false;
    velri_json_str key;
    while ((st = velri_cfg_st_from_rc(velri_json_next_member(r, &it, &key, &more))) == VELRI_OK &&
           more) {
        char bname[VELRI_CFG_BACKEND_NAME_MAX];
        st = velri_cfg_decode_cstr_buf(key, bname, sizeof(bname), "backends", err_msg, err_cap);
        if (st != VELRI_OK) {
            return st;
        }
        if (!velri_cfg_is_valid_ident(bname, strlen(bname))) {
            velri_set_errf(err_msg, err_cap, "backends: invalid backend section name '%s'",
                               bname);
            return VELRI_ERR_INVALID;
        }
        for (uint32_t i = 0U; i < num_seen; ++i) {
            if (strcmp(seen_names[i], bname) == 0) {
                velri_set_errf(err_msg, err_cap, "backends: duplicate '%s'", bname);
                return VELRI_ERR_INVALID;
            }
        }
        if (num_seen >= (uint32_t)VELRI_CFG_ARRAY_COUNT(seen_names)) {
            velri_set_errf(err_msg, err_cap, "backends: too many backend sections");
            return VELRI_ERR_OVERFLOW;
        }
        snprintf(seen_names[num_seen++], sizeof(seen_names[0]), "%s", bname);

        st = parse_single_backend_section(r, bname, cfg, err_msg, err_cap);
        if (st != VELRI_OK) {
            return st;
        }
    }
    if (st != VELRI_OK) {
        velri_set_errf(err_msg, err_cap, "backends: %s", r->err_msg);
    }
    return st;
}

/* ---- Public Lifecycle & Parse API ---- */

void velri_engine_config_init(velri_engine_config *cfg) {
    if (!cfg) {
        return;
    }
    memset(cfg, 0, sizeof(*cfg));
    cfg->sampling.top_p = 1.0f;
    cfg->chat_template_enable_thinking = true;
    snprintf(cfg->server_host, sizeof(cfg->server_host), "127.0.0.1");
    cfg->server_port = 8080U;
    cfg->server_max_concurrent_requests = 1U;
}

void velri_engine_config_destroy(velri_engine_config *cfg) {
    if (!cfg) {
        return;
    }
    for (uint32_t i = 0U; i < cfg->num_selectors; ++i) {
        free(cfg->selectors[i].ranges);
    }
    free(cfg->selectors);
    free(cfg->rules);
    free(cfg->backend_options);
    velri_engine_config_init(cfg);
}

velri_status velri_engine_config_clone(const velri_engine_config *src, velri_engine_config *dst) {
    if (!src || !dst) {
        return VELRI_ERR_INVALID;
    }
    velri_engine_config tmp = *src;
    tmp.backend_options = nullptr;
    tmp.num_backend_options = 0U;
    tmp.cap_backend_options = 0U;
    tmp.selectors = nullptr;
    tmp.num_selectors = 0U;
    tmp.cap_selectors = 0U;
    tmp.rules = nullptr;
    tmp.num_rules = 0U;
    tmp.cap_rules = 0U;

    if (src->num_backend_options > 0U) {
        tmp.backend_options = (velri_cfg_backend_option *)malloc(
            (size_t)src->num_backend_options * sizeof(*tmp.backend_options));
        if (!tmp.backend_options) {
            velri_engine_config_destroy(&tmp);
            return VELRI_ERR_NOMEM;
        }
        memcpy(tmp.backend_options, src->backend_options,
               (size_t)src->num_backend_options * sizeof(*tmp.backend_options));
        tmp.num_backend_options = src->num_backend_options;
        tmp.cap_backend_options = src->num_backend_options;
    }
    if (src->num_rules > 0U) {
        tmp.rules = (velri_placement_rule *)malloc((size_t)src->num_rules * sizeof(*tmp.rules));
        if (!tmp.rules) {
            velri_engine_config_destroy(&tmp);
            return VELRI_ERR_NOMEM;
        }
        memcpy(tmp.rules, src->rules, (size_t)src->num_rules * sizeof(*tmp.rules));
        tmp.num_rules = src->num_rules;
        tmp.cap_rules = src->num_rules;
    }
    if (src->num_selectors > 0U) {
        tmp.selectors =
            (velri_layer_selector *)calloc(src->num_selectors, sizeof(*tmp.selectors));
        if (!tmp.selectors) {
            velri_engine_config_destroy(&tmp);
            return VELRI_ERR_NOMEM;
        }
        tmp.cap_selectors = src->num_selectors;
        for (uint32_t i = 0U; i < src->num_selectors; ++i) {
            memcpy(tmp.selectors[i].raw_key, src->selectors[i].raw_key,
                   sizeof(tmp.selectors[i].raw_key));
            uint32_t nr = src->selectors[i].num_ranges;
            if (nr > 0U) {
                tmp.selectors[i].ranges =
                    (velri_layer_range *)malloc((size_t)nr * sizeof(*tmp.selectors[i].ranges));
                if (!tmp.selectors[i].ranges) {
                    tmp.num_selectors = i;
                    velri_engine_config_destroy(&tmp);
                    return VELRI_ERR_NOMEM;
                }
                memcpy(tmp.selectors[i].ranges, src->selectors[i].ranges,
                       (size_t)nr * sizeof(*tmp.selectors[i].ranges));
                tmp.selectors[i].num_ranges = nr;
            }
            tmp.num_selectors = i + 1U;
        }
    }
    velri_engine_config_destroy(dst);
    *dst = tmp;
    return VELRI_OK;
}

const char *velri_cfg_find_backend_opt_in(const velri_cfg_backend_option *opts, uint32_t count,
                                          const char *backend_name, const char *key) {
    if (!opts || !backend_name || !key) {
        return nullptr;
    }
    for (uint32_t i = 0U; i < count; ++i) {
        if (strcmp(opts[i].backend_name, backend_name) == 0 && strcmp(opts[i].key, key) == 0) {
            return opts[i].value;
        }
    }
    return nullptr;
}

const char *velri_engine_config_find_backend_opt(const velri_engine_config *cfg,
                                                 const char *backend_name, const char *key) {
    return cfg ? velri_cfg_find_backend_opt_in(cfg->backend_options, cfg->num_backend_options,
                                               backend_name, key)
               : nullptr;
}

static velri_status parse_config(const char *json_data, size_t json_len, bool require_model,
                                 velri_engine_config *out_cfg, char *err_msg, size_t err_cap) {
    enum {
        TOP_SEEN_MODEL = 1U << 0,
        TOP_SEEN_CHAT_TEMPLATE = 1U << 1,
        TOP_SEEN_CONTEXT = 1U << 2,
        TOP_SEEN_KV_QUANT = 1U << 3,
        TOP_SEEN_BACKENDS = 1U << 4,
        TOP_SEEN_DISK = 1U << 5,
        TOP_SEEN_SERVER = 1U << 6,
        TOP_SEEN_ATTN_MECH = 1U << 7,
    };

    if (err_msg && err_cap > 0U) {
        err_msg[0] = '\0';
    }
    if (!json_data || !out_cfg) {
        velri_set_errf(err_msg, err_cap, "invalid arguments to velri_engine_config_parse");
        return VELRI_ERR_INVALID;
    }

    velri_engine_config tmp;
    velri_engine_config_init(&tmp);
    velri_json_reader r;
    velri_json_init(&r, json_data, json_len);

    velri_json_iter it;
    velri_status st = velri_cfg_st_from_rc(velri_json_begin_object(&r, &it));
    if (st != VELRI_OK) {
        velri_set_errf(err_msg, err_cap, "%s", r.err_msg);
        velri_engine_config_destroy(&tmp);
        return st;
    }

    const u32_obj_field ctx_fields[] = {
        {"size", &tmp.context_size, 1U, UINT32_MAX, "context.size"},
        {"prefill-chunk-size", &tmp.prefill_chunk_size, 1U, UINT32_MAX,
         "context.prefill-chunk-size"},
    };
    const u32_obj_field kvq_fields[] = {
        {"k-bits", &tmp.kv_k_bits, 1U, 16U, "kv-quantization.k-bits"},
        {"v-bits", &tmp.kv_v_bits, 1U, 16U, "kv-quantization.v-bits"},
    };
    const u32_obj_field disk_fields[] = {
        {"io-threads", &tmp.disk_io_threads, 1U, UINT32_MAX, "disk.io-threads"},
    };

    uint32_t seen_top = 0U;
    bool more = false;
    velri_json_str key;
    while ((st = velri_cfg_st_from_rc(velri_json_next_member(&r, &it, &key, &more))) == VELRI_OK &&
           more) {
        if (velri_json_str_eq(key, "model")) {
            if (!velri_cfg_check_dup(&seen_top, TOP_SEEN_MODEL, "root", "model", err_msg, err_cap)) {
                st = VELRI_ERR_INVALID;
            } else {
                st = velri_cfg_parse_model_object(&r, &tmp, err_msg, err_cap);
            }
        } else if (velri_json_str_eq(key, "chat-template")) {
            if (!velri_cfg_check_dup(&seen_top, TOP_SEEN_CHAT_TEMPLATE, "root", "chat-template",
                                     err_msg, err_cap)) {
                st = VELRI_ERR_INVALID;
            } else {
                st = parse_chat_template_object(&r, &tmp, err_msg, err_cap);
            }
        } else if (velri_json_str_eq(key, "context")) {
            if (!velri_cfg_check_dup(&seen_top, TOP_SEEN_CONTEXT, "root", "context", err_msg,
                                     err_cap)) {
                st = VELRI_ERR_INVALID;
            } else {
                st = parse_u32_object(&r, "context", ctx_fields, VELRI_CFG_ARRAY_COUNT(ctx_fields),
                                      err_msg, err_cap);
            }
        } else if (velri_json_str_eq(key, "kv-quantization")) {
            if (!velri_cfg_check_dup(&seen_top, TOP_SEEN_KV_QUANT, "root", "kv-quantization",
                                     err_msg, err_cap)) {
                st = VELRI_ERR_INVALID;
            } else {
                st = parse_u32_object(&r, "kv-quantization", kvq_fields,
                                      VELRI_CFG_ARRAY_COUNT(kvq_fields), err_msg, err_cap);
                if (st == VELRI_OK && (tmp.kv_k_bits != 0U || tmp.kv_v_bits != 0U) &&
                    (tmp.kv_k_bits != 16U || tmp.kv_v_bits != 16U)) {
                    velri_set_errf(
                        err_msg, err_cap,
                        "kv-quantization: requires k-bits=16 and v-bits=16 (got %u, %u)",
                        tmp.kv_k_bits, tmp.kv_v_bits);
                    st = VELRI_ERR_UNSUPPORTED;
                }
            }
        } else if (velri_json_str_eq(key, "backends")) {
            if (!velri_cfg_check_dup(&seen_top, TOP_SEEN_BACKENDS, "root", "backends", err_msg,
                                     err_cap)) {
                st = VELRI_ERR_INVALID;
            } else {
                st = parse_backends_object(&r, &tmp, err_msg, err_cap);
            }
        } else if (velri_json_str_eq(key, "disk")) {
            if (!velri_cfg_check_dup(&seen_top, TOP_SEEN_DISK, "root", "disk", err_msg, err_cap)) {
                st = VELRI_ERR_INVALID;
            } else {
                st = parse_u32_object(&r, "disk", disk_fields, VELRI_CFG_ARRAY_COUNT(disk_fields),
                                      err_msg, err_cap);
            }
        } else if (velri_json_str_eq(key, "server")) {
            if (!velri_cfg_check_dup(&seen_top, TOP_SEEN_SERVER, "root", "server", err_msg,
                                     err_cap)) {
                st = VELRI_ERR_INVALID;
            } else {
                st = parse_server_object(&r, &tmp, err_msg, err_cap);
            }
        } else if (velri_json_str_eq(key, "attention-mechanism")) {
            if (!velri_cfg_check_dup(&seen_top, TOP_SEEN_ATTN_MECH, "root", "attention-mechanism",
                                     err_msg, err_cap)) {
                st = VELRI_ERR_INVALID;
            } else {
                st = read_attn_mech(&r, &tmp.attn_mechanism, err_msg, err_cap);
            }
        } else {
            st = velri_cfg_fail_unknown_key(key, nullptr, err_msg, err_cap);
        }
        if (st != VELRI_OK) {
            break;
        }
    }

    if (st == VELRI_OK) {
        st = velri_cfg_st_from_rc(velri_json_finish(&r));
    }
    if (st != VELRI_OK) {
        velri_set_errf(err_msg, err_cap, "%s", r.err_msg);
        velri_engine_config_destroy(&tmp);
        return st;
    }
    if (require_model && (seen_top & TOP_SEEN_MODEL) == 0U) {
        velri_set_errf(err_msg, err_cap, "missing required top-level 'model' object");
        velri_engine_config_destroy(&tmp);
        return VELRI_ERR_INVALID;
    }

    velri_engine_config_destroy(out_cfg);
    *out_cfg = tmp;
    return VELRI_OK;
}

velri_status velri_engine_config_parse(const char *json_data, size_t json_len,
                                       velri_engine_config *out_cfg, char *err_msg, size_t err_cap) {
    return parse_config(json_data, json_len, true, out_cfg, err_msg, err_cap);
}

velri_status velri_engine_config_parse_backends(const char *json_data, size_t json_len,
                                                velri_engine_config *out_cfg, char *err_msg,
                                                size_t err_cap) {
    return parse_config(json_data, json_len, false, out_cfg, err_msg, err_cap);
}
