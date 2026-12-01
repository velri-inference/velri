#include "config/placement_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- Device Spec Parsing & Formatting ---- */

velri_status velri_device_spec_parse(const char *text, bool is_store,
                                     velri_device_spec *out_spec, char *err_msg, size_t err_cap) {
    if (err_msg && err_cap > 0U) {
        err_msg[0] = '\0';
    }
    if (!text || text[0] == '\0' || !out_spec) {
        velri_cfg_set_errf(err_msg, err_cap, "empty device specification");
        return VELRI_ERR_INVALID;
    }
    memset(out_spec, 0, sizeof(*out_spec));

    if (strcmp(text, "disk") == 0) {
        if (!is_store) {
            velri_cfg_set_errf(err_msg, err_cap, "'disk' is store-only and cannot be used for compute");
            return VELRI_ERR_INVALID;
        }
        out_spec->kind = VELRI_LOC_DISK;
        return VELRI_OK;
    }

    const char *colon = strchr(text, ':');
    if (!colon || colon == text || colon[1] == '\0' || strchr(colon + 1, ':') != nullptr) {
        if (is_store) {
            velri_cfg_set_errf(err_msg, err_cap,
                               "invalid store location '%s': expected 'vram:<index>', 'ram:0', or 'disk'",
                               text);
        } else {
            velri_cfg_set_errf(err_msg, err_cap,
                               "invalid compute device spec '%s': expected '<backend>:<index>'",
                               text);
        }
        return VELRI_ERR_INVALID;
    }

    size_t blen = (size_t)(colon - text);
    if (blen >= VELRI_CFG_BACKEND_NAME_MAX) {
        velri_cfg_set_errf(err_msg, err_cap, "device spec prefix too long in '%s'", text);
        return VELRI_ERR_OVERFLOW;
    }
    if (!velri_cfg_is_valid_ident(text, blen)) {
        velri_cfg_set_errf(err_msg, err_cap, "invalid character in device spec '%s'", text);
        return VELRI_ERR_INVALID;
    }
    char bname[VELRI_CFG_BACKEND_NAME_MAX];
    memcpy(bname, text, blen);
    bname[blen] = '\0';

    const char *idx_s = colon + 1;
    uint64_t idx = 0U;
    if (idx_s[0] == '0' && idx_s[1] != '\0') {
        velri_cfg_set_errf(err_msg, err_cap, "invalid device index in '%s' (leading zero)", text);
        return VELRI_ERR_INVALID;
    }
    for (const char *p = idx_s; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') {
            velri_cfg_set_errf(err_msg, err_cap, "invalid device index in '%s'", text);
            return VELRI_ERR_INVALID;
        }
        idx = idx * 10U + (uint64_t)(*p - '0');
        if (idx > (uint64_t)UINT32_MAX) {
            velri_cfg_set_errf(err_msg, err_cap, "device index overflow in '%s'", text);
            return VELRI_ERR_OVERFLOW;
        }
    }

    if (strcmp(bname, "disk") == 0) {
        if (!is_store) {
            velri_cfg_set_errf(err_msg, err_cap,
                               "'%s' is store-only and cannot be used for compute", text);
        } else {
            velri_cfg_set_errf(err_msg, err_cap,
                               "use 'disk' without a device index (got '%s')", text);
        }
        return VELRI_ERR_INVALID;
    }

    if (is_store) {
        if (strcmp(bname, "ram") == 0) {
            if (idx != 0U) {
                velri_cfg_set_errf(err_msg, err_cap,
                                   "only 'ram:0' is supported for host RAM storage (got '%s')",
                                   text);
                return VELRI_ERR_INVALID;
            }
            out_spec->kind = VELRI_LOC_RAM;
            return VELRI_OK;
        }
        if (strcmp(bname, "vram") == 0) {
            out_spec->kind = VELRI_LOC_VRAM;
            out_spec->local_index = (uint32_t)idx;
            return VELRI_OK;
        }
        velri_cfg_set_errf(err_msg, err_cap,
                           "'store' expects a storage location ('vram:<index>', 'ram:0', or 'disk'), "
                           "not '%s'",
                           text);
        return VELRI_ERR_INVALID;
    }

    if (strcmp(bname, "ram") == 0 || strcmp(bname, "vram") == 0) {
        velri_cfg_set_errf(err_msg, err_cap,
                           "'%s' is store-only; specify a compute backend ('<backend>:%u')", text,
                           (uint32_t)idx);
        return VELRI_ERR_INVALID;
    }
    if (!velri_builtin_backend_exists(bname) && strcmp(bname, "cuda") == 0) {
        velri_cfg_set_errf(err_msg, err_cap,
                           "legacy device name '%s' is not supported; migrate to '<backend>:%u'",
                           text, (uint32_t)idx);
        return VELRI_ERR_INVALID;
    }
    if (strcmp(bname, "device") == 0) {
        velri_cfg_set_errf(err_msg, err_cap,
                           "ambiguous device name '%s' is disallowed; specify explicit '<backend>:%u'",
                           text, (uint32_t)idx);
        return VELRI_ERR_INVALID;
    }

    out_spec->kind = VELRI_LOC_BACKEND;
    memcpy(out_spec->backend_name, bname, blen + 1U);
    out_spec->local_index = (uint32_t)idx;
    return VELRI_OK;
}

void velri_device_spec_format(const velri_device_spec *spec, char *out, size_t out_cap) {
    if (!out || out_cap == 0U) {
        return;
    }
    if (!spec || spec->kind == VELRI_LOC_UNSET) {
        snprintf(out, out_cap, "<unset>");
    } else if (spec->kind == VELRI_LOC_RAM) {
        snprintf(out, out_cap, "ram:0");
    } else if (spec->kind == VELRI_LOC_VRAM) {
        snprintf(out, out_cap, "vram:%u", spec->local_index);
    } else if (spec->kind == VELRI_LOC_DISK) {
        snprintf(out, out_cap, "disk");
    } else {
        snprintf(out, out_cap, "%s:%u", spec->backend_name, spec->local_index);
    }
}

/* ---- Layer Selector Parsing & Overlap Validation ---- */

static bool parse_u32_slice(const char *s, size_t len, uint32_t *out) {
    if (len == 0U || (len > 1U && s[0] == '0')) {
        return false;
    }
    uint64_t v = 0U;
    for (size_t i = 0U; i < len; ++i) {
        if (s[i] < '0' || s[i] > '9') {
            return false;
        }
        v = v * 10U + (uint64_t)(s[i] - '0');
        if (v > 65535U) {
            return false;
        }
    }
    *out = (uint32_t)v;
    return true;
}

static bool ranges_overlap(velri_layer_range a, velri_layer_range b, uint32_t *out_layer) {
    uint32_t lo = (a.start > b.start) ? a.start : b.start;
    uint32_t hi = (a.end < b.end) ? a.end : b.end;
    if (lo <= hi) {
        if (out_layer) {
            *out_layer = lo;
        }
        return true;
    }
    return false;
}

static velri_status parse_layer_range_segment(const char *seg, size_t seg_len, const char *key,
                                              velri_layer_range *out_range, char *err_msg,
                                              size_t err_cap) {
    if (seg_len == 0U) {
        velri_cfg_set_errf(err_msg, err_cap, "empty segment in layer selector '%s'", key);
        return VELRI_ERR_INVALID;
    }
    const char *dash = (const char *)memchr(seg, '-', seg_len);
    uint32_t lo = 0U;
    uint32_t hi = 0U;
    if (!dash) {
        if (!parse_u32_slice(seg, seg_len, &lo)) {
            velri_cfg_set_errf(err_msg, err_cap, "invalid layer index in selector '%s'", key);
            return VELRI_ERR_INVALID;
        }
        hi = lo;
    } else {
        size_t left = (size_t)(dash - seg);
        size_t right = seg_len - left - 1U;
        if (memchr(dash + 1, '-', right) != nullptr || !parse_u32_slice(seg, left, &lo) ||
            !parse_u32_slice(dash + 1, right, &hi) || lo > hi) {
            velri_cfg_set_errf(err_msg, err_cap, "invalid layer range in selector '%s'", key);
            return VELRI_ERR_INVALID;
        }
    }
    *out_range = (velri_layer_range){.start = lo, .end = hi};
    return VELRI_OK;
}

static velri_status check_range_overlaps(const velri_engine_config *cfg,
                                         const velri_layer_range *ranges, uint32_t num_ranges,
                                         velri_layer_range nr, const char *key, char *err_msg,
                                         size_t err_cap) {
    uint32_t dup = 0U;
    for (uint32_t i = 0U; i < num_ranges; ++i) {
        if (ranges_overlap(ranges[i], nr, &dup)) {
            velri_cfg_set_errf(err_msg, err_cap, "layer %u duplicated inside selector '%s'", dup,
                               key);
            return VELRI_ERR_INVALID;
        }
    }
    for (uint32_t s = 0U; s < cfg->num_selectors; ++s) {
        const velri_layer_selector *other = &cfg->selectors[s];
        for (uint32_t j = 0U; j < other->num_ranges; ++j) {
            if (ranges_overlap(other->ranges[j], nr, &dup)) {
                velri_cfg_set_errf(err_msg, err_cap,
                                   "overlapping layer selectors '%s' and '%s' at layer %u",
                                   other->raw_key, key, dup);
                return VELRI_ERR_INVALID;
            }
        }
    }
    return VELRI_OK;
}

static velri_status parse_layer_selector(const char *key, velri_engine_config *cfg,
                                         int32_t *out_sel_idx, char *err_msg, size_t err_cap) {
    size_t klen = strlen(key);
    if (klen == 0U || klen >= sizeof(cfg->selectors[0].raw_key)) {
        velri_cfg_set_errf(err_msg, err_cap, "invalid layer selector '%s'", key);
        return VELRI_ERR_INVALID;
    }

    velri_layer_range *ranges = nullptr;
    uint32_t num_ranges = 0U;
    uint32_t cap_ranges = 0U;
    velri_status st = VELRI_OK;

    size_t pos = 0U;
    while (pos < klen) {
        size_t seg_start = pos;
        while (pos < klen && key[pos] != ',') {
            pos++;
        }
        velri_layer_range nr;
        st = parse_layer_range_segment(key + seg_start, pos - seg_start, key, &nr, err_msg, err_cap);
        if (st == VELRI_OK) {
            st = check_range_overlaps(cfg, ranges, num_ranges, nr, key, err_msg, err_cap);
        }
        if (st != VELRI_OK) {
            break;
        }

        void *np = nullptr;
        if (!velri_cfg_grow_array(ranges, &np, &cap_ranges, num_ranges, sizeof(*ranges))) {
            st = VELRI_ERR_NOMEM;
            break;
        }
        ranges = (velri_layer_range *)np;
        ranges[num_ranges++] = nr;

        if (pos < klen) {
            pos++;
            if (pos == klen) {
                velri_cfg_set_errf(err_msg, err_cap, "trailing comma in layer selector '%s'", key);
                st = VELRI_ERR_INVALID;
                break;
            }
        }
    }

    void *np = nullptr;
    if (st == VELRI_OK &&
        !velri_cfg_grow_array(cfg->selectors, &np, &cfg->cap_selectors, cfg->num_selectors,
                              sizeof(*cfg->selectors))) {
        st = VELRI_ERR_NOMEM;
    }
    if (st != VELRI_OK) {
        free(ranges);
        return st;
    }

    cfg->selectors = (velri_layer_selector *)np;
    velri_layer_selector *sel = &cfg->selectors[cfg->num_selectors];
    memset(sel, 0, sizeof(*sel));
    memcpy(sel->raw_key, key, klen + 1U);
    sel->ranges = ranges;
    sel->num_ranges = num_ranges;
    *out_sel_idx = (int32_t)cfg->num_selectors++;
    return VELRI_OK;
}

bool velri_cfg_selector_matches_layer(const velri_layer_selector *sel, uint32_t layer) {
    for (uint32_t i = 0U; i < sel->num_ranges; ++i) {
        if (layer >= sel->ranges[i].start && layer <= sel->ranges[i].end) {
            return true;
        }
    }
    return false;
}

/* ---- Declarative Table-Driven Placement Subtree Parser ---- */

static velri_status append_rule(velri_engine_config *cfg, const char *scope_path,
                                const char *display_rule, int32_t selector_idx, uint32_t *out_idx) {
    void *np = nullptr;
    if (!velri_cfg_grow_array(cfg->rules, &np, &cfg->cap_rules, cfg->num_rules,
                              sizeof(*cfg->rules))) {
        return VELRI_ERR_NOMEM;
    }
    cfg->rules = (velri_placement_rule *)np;
    velri_placement_rule *rule = &cfg->rules[cfg->num_rules];
    memset(rule, 0, sizeof(*rule));
    snprintf(rule->scope_path, sizeof(rule->scope_path), "%s", scope_path);
    snprintf(rule->display_rule, sizeof(rule->display_rule), "%s", display_rule);
    rule->selector_idx = selector_idx;
    *out_idx = cfg->num_rules++;
    return VELRI_OK;
}

static velri_status read_placement_field(velri_json_reader *r, const char *field_name,
                                         bool is_store, velri_device_spec *target,
                                         const char *display_rule, char *err_msg, size_t err_cap) {
    if (target->kind != VELRI_LOC_UNSET) {
        velri_cfg_set_errf(err_msg, err_cap, "%s: duplicate '%s' key", display_rule, field_name);
        return VELRI_ERR_INVALID;
    }
    char path[VELRI_CFG_RULE_LABEL_MAX + 32];
    char val[96];
    char spec_err[VELRI_CFG_ERR_MAX] = {0};
    velri_cfg_join_label4(path, sizeof(path), display_rule, ".", field_name, nullptr);
    velri_status st = velri_cfg_read_cstr_buf(r, val, sizeof(val), path, err_msg, err_cap);
    if (st != VELRI_OK) {
        return st;
    }
    st = velri_device_spec_parse(val, is_store, target, spec_err, sizeof(spec_err));
    if (st != VELRI_OK) {
        velri_cfg_set_errf(err_msg, err_cap, "%s: %s", path, spec_err);
    }
    return st;
}

bool velri_cfg_scope_is_store_only(const char *scope_path) {
    if (!scope_path) {
        return false;
    }
    return strcmp(scope_path, VELRI_SCOPE_INPUT_LAYER) == 0 ||
           strcmp(scope_path, VELRI_SCOPE_HL_KV_CACHE) == 0 ||
           strcmp(scope_path, VELRI_SCOPE_PLE_TABLE) == 0 ||
           strcmp(scope_path, VELRI_SCOPE_HL_INDEXER_KEYS) == 0;
}

static bool try_read_placement_field(velri_json_reader *r, velri_json_str key,
                                     velri_placement_rule *rule, const char *display_rule,
                                     bool store_only, velri_status *out_st, char *err_msg,
                                     size_t err_cap) {
    if (velri_json_str_eq(key, "store")) {
        *out_st = read_placement_field(r, "store", true, &rule->store, display_rule, err_msg, err_cap);
        return true;
    }
    if (velri_json_str_eq(key, "compute")) {
        if (store_only) {
            velri_cfg_set_errf(err_msg, err_cap,
                               "%s.compute: scope is store-only and does not accept 'compute'",
                               display_rule);
            *out_st = VELRI_ERR_INVALID;
            return true;
        }
        *out_st = read_placement_field(r, "compute", false, &rule->compute, display_rule, err_msg,
                                       err_cap);
        return true;
    }
    if (velri_json_str_eq(key, "prefill-compute")) {
        if (store_only) {
            velri_cfg_set_errf(
                err_msg, err_cap,
                "%s.prefill-compute: scope is store-only and does not accept 'prefill-compute'",
                display_rule);
            *out_st = VELRI_ERR_INVALID;
            return true;
        }
        *out_st = read_placement_field(r, "prefill-compute", false, &rule->prefill_compute,
                                       display_rule, err_msg, err_cap);
        return true;
    }
    return false;
}

typedef struct placement_schema placement_schema;
typedef struct {
    const char *key;
    const placement_schema *child;
} placement_child;

struct placement_schema {
    const placement_child *children;
    uint32_t num_children;
    bool allow_selectors;
    bool store_only;
};

static const placement_schema k_schema_leaf = {nullptr, 0U, false, false};
static const placement_schema k_schema_store_leaf = {nullptr, 0U, false, true};
static const placement_child k_indexer_ch[] = {
    {VELRI_SCOPE_KEY_KEYS, &k_schema_store_leaf},
};
static const placement_schema k_schema_indexer = {
    k_indexer_ch, VELRI_CFG_ARRAY_COUNT(k_indexer_ch), false, false};
static const placement_child k_attn_ch[] = {
    {VELRI_SCOPE_KEY_KV_CACHE, &k_schema_store_leaf},
    {VELRI_SCOPE_KEY_INDEXER, &k_schema_indexer},
};
static const placement_schema k_schema_attn = {
    k_attn_ch, VELRI_CFG_ARRAY_COUNT(k_attn_ch), false, false};
static const placement_child k_moe_ch[] = {
    {VELRI_SCOPE_KEY_ROUTER, &k_schema_leaf},
    {VELRI_SCOPE_KEY_SHARED_EXP, &k_schema_leaf},
    {VELRI_SCOPE_KEY_ROUTED_EXP, &k_schema_leaf},
};
static const placement_schema k_schema_moe = {
    k_moe_ch, VELRI_CFG_ARRAY_COUNT(k_moe_ch), false, false};
static const placement_child k_ple_ch[] = {
    {VELRI_SCOPE_KEY_TABLE, &k_schema_store_leaf},
};
static const placement_schema k_schema_ple = {
    k_ple_ch, VELRI_CFG_ARRAY_COUNT(k_ple_ch), false, false};
static const placement_child k_hl_ch[] = {
    {VELRI_SCOPE_KEY_ATTENTION, &k_schema_attn},
    {VELRI_SCOPE_KEY_DENSE_MLP, &k_schema_leaf},
    {VELRI_SCOPE_KEY_MOE, &k_schema_moe},
    {VELRI_SCOPE_KEY_GDN, &k_schema_leaf},
    {VELRI_SCOPE_KEY_CONV, &k_schema_leaf},
};
static const placement_schema k_schema_hl_sub = {
    k_hl_ch, VELRI_CFG_ARRAY_COUNT(k_hl_ch), false, false};
static const placement_schema k_schema_hl_root = {
    k_hl_ch, VELRI_CFG_ARRAY_COUNT(k_hl_ch), true, false};
static const placement_child k_model_ch[] = {
    {VELRI_SCOPE_INPUT_LAYER, &k_schema_store_leaf},
    {VELRI_SCOPE_LM_HEAD, &k_schema_leaf},
    {VELRI_SCOPE_PLE, &k_schema_ple},
    {VELRI_SCOPE_HIDDEN_LAYERS, &k_schema_hl_root},
};

static_assert(VELRI_CFG_ARRAY_COUNT(k_hl_ch) < 32U, "seen_ch bitmask fits uint32_t");
static_assert(VELRI_CFG_ARRAY_COUNT(k_model_ch) < 32U, "model seen_ch bitmask fits uint32_t");

static bool key_starts_with_digit(velri_json_str key) {
    if (key.len == 0U) {
        return false;
    }
    if (key.ptr[0] >= '0' && key.ptr[0] <= '9') {
        return true;
    }
    if (!key.has_escapes) {
        return false;
    }
    char probe[64];
    size_t plen = 0U;
    return velri_json_str_decode(key, probe, sizeof(probe), &plen) == VELRI_OK && plen > 0U &&
           probe[0] >= '0' && probe[0] <= '9';
}

static velri_status parse_placement_node(velri_json_reader *r, velri_engine_config *cfg,
                                         const placement_schema *schema, const char *scope_path,
                                         const char *display_rule, int32_t selector_idx,
                                         char *err_msg, size_t err_cap) {
    velri_json_iter it;
    velri_status st = velri_json_begin_object(r, &it);
    if (st != VELRI_OK) {
        velri_cfg_set_errf(err_msg, err_cap, "%s: %s", display_rule, r->err_msg);
        return st;
    }
    uint32_t rule_idx = 0U;
    st = append_rule(cfg, scope_path, display_rule, selector_idx, &rule_idx);
    if (st != VELRI_OK) {
        return st;
    }

    uint32_t seen_ch = 0U;
    bool more = false;
    velri_json_str key;
    while ((st = velri_json_next_member(r, &it, &key, &more)) == VELRI_OK && more) {
        if (try_read_placement_field(r, key, &cfg->rules[rule_idx], display_rule,
                                     schema->store_only, &st, err_msg, err_cap)) {
            if (st != VELRI_OK) {
                return st;
            }
            continue;
        }

        bool matched = false;
        for (uint32_t c = 0U; c < schema->num_children; ++c) {
            if (velri_json_str_eq(key, schema->children[c].key)) {
                if (!velri_cfg_check_dup(&seen_ch, 1U << c, display_rule, schema->children[c].key,
                                         err_msg, err_cap)) {
                    return VELRI_ERR_INVALID;
                }
                char sub_scope[VELRI_CFG_SCOPE_MAX];
                char sub_disp[VELRI_CFG_RULE_LABEL_MAX];
                const char *sep = (scope_path[0] != '\0') ? "/" : nullptr;
                velri_cfg_join_label4(sub_scope, sizeof(sub_scope), scope_path, sep,
                                      schema->children[c].key, nullptr);
                velri_cfg_join_label4(sub_disp, sizeof(sub_disp), display_rule, ".",
                                      schema->children[c].key, nullptr);
                st = parse_placement_node(r, cfg, schema->children[c].child, sub_scope, sub_disp,
                                          selector_idx, err_msg, err_cap);
                matched = true;
                break;
            }
        }
        if (matched) {
            if (st != VELRI_OK) {
                return st;
            }
            continue;
        }

        if (schema->allow_selectors && key_starts_with_digit(key)) {
            char kbuf[64] = {0};
            st = velri_cfg_decode_cstr_buf(key, kbuf, sizeof(kbuf), display_rule, err_msg, err_cap);
            if (st != VELRI_OK) {
                return st;
            }
            int32_t sub_sel = -1;
            st = parse_layer_selector(kbuf, cfg, &sub_sel, err_msg, err_cap);
            if (st != VELRI_OK) {
                return st;
            }
            char sub_disp[VELRI_CFG_RULE_LABEL_MAX];
            velri_cfg_join_label4(sub_disp, sizeof(sub_disp), display_rule, "[", kbuf, "]");
            st = parse_placement_node(r, cfg, &k_schema_hl_sub, scope_path, sub_disp, sub_sel,
                                      err_msg, err_cap);
            if (st != VELRI_OK) {
                return st;
            }
            continue;
        }
        return velri_cfg_fail_unknown_key(key, display_rule, err_msg, err_cap);
    }
    if (st != VELRI_OK) {
        velri_cfg_set_errf(err_msg, err_cap, "%s: %s", display_rule, r->err_msg);
    }
    return st;
}

velri_status velri_cfg_parse_model_object(velri_json_reader *r, velri_engine_config *cfg,
                                          char *err_msg, size_t err_cap) {
    enum {
        MODEL_SEEN_PATH = 1U << 0,
        MODEL_SEEN_SAMPLING = 1U << 1,
    };
    velri_json_iter it;
    velri_status st = velri_json_begin_object(r, &it);
    if (st != VELRI_OK) {
        velri_cfg_set_errf(err_msg, err_cap, "model: %s", r->err_msg);
        return st;
    }
    uint32_t root_idx = 0U;
    st = append_rule(cfg, VELRI_SCOPE_ROOT, "model", -1, &root_idx);
    if (st != VELRI_OK) {
        return st;
    }

    uint32_t seen_ch = 0U;
    uint32_t seen_meta = 0U;
    bool more = false;
    velri_json_str key;
    while ((st = velri_json_next_member(r, &it, &key, &more)) == VELRI_OK && more) {
        if (try_read_placement_field(r, key, &cfg->rules[root_idx], "model", false, &st, err_msg,
                                     err_cap)) {
            if (st != VELRI_OK) {
                return st;
            }
            continue;
        }
        bool hit = false;
        for (uint32_t c = 0U; c < (uint32_t)VELRI_CFG_ARRAY_COUNT(k_model_ch); ++c) {
            if (velri_json_str_eq(key, k_model_ch[c].key)) {
                if (!velri_cfg_check_dup(&seen_ch, 1U << c, "model", k_model_ch[c].key, err_msg,
                                         err_cap)) {
                    return VELRI_ERR_INVALID;
                }
                char disp[VELRI_CFG_RULE_LABEL_MAX];
                velri_cfg_join_label4(disp, sizeof(disp), "model.", k_model_ch[c].key, nullptr,
                                      nullptr);
                st = parse_placement_node(r, cfg, k_model_ch[c].child, k_model_ch[c].key, disp, -1,
                                          err_msg, err_cap);
                hit = true;
                break;
            }
        }
        if (!hit && velri_json_str_eq(key, "path")) {
            if (!velri_cfg_check_dup(&seen_meta, MODEL_SEEN_PATH, "model", "path", err_msg,
                                     err_cap)) {
                return VELRI_ERR_INVALID;
            }
            st = velri_cfg_read_cstr_buf(r, cfg->model_path, sizeof(cfg->model_path), "model.path",
                                         err_msg, err_cap);
            hit = true;
        } else if (!hit && velri_json_str_eq(key, "sampling")) {
            if (!velri_cfg_check_dup(&seen_meta, MODEL_SEEN_SAMPLING, "model", "sampling", err_msg,
                                     err_cap)) {
                return VELRI_ERR_INVALID;
            }
            st = velri_cfg_parse_sampling(r, &cfg->sampling, err_msg, err_cap);
            hit = true;
        }
        if (!hit) {
            return velri_cfg_fail_unknown_key(key, "model", err_msg, err_cap);
        }
        if (st != VELRI_OK) {
            return st;
        }
    }
    if (st != VELRI_OK) {
        velri_cfg_set_errf(err_msg, err_cap, "model: %s", r->err_msg);
    }
    return st;
}

velri_status velri_engine_config_validate_layers(const velri_engine_config *cfg,
                                                 uint32_t num_hidden_layers, bool strict,
                                                 char *err_msg, size_t err_cap) {
    if (err_msg && err_cap > 0U) {
        err_msg[0] = '\0';
    }
    if (!cfg || num_hidden_layers == 0U) {
        velri_cfg_set_errf(err_msg, err_cap, "invalid arguments to validate_layers");
        return VELRI_ERR_INVALID;
    }
    if (!strict) {
        return VELRI_OK;
    }
    for (uint32_t i = 0U; i < cfg->num_selectors; ++i) {
        const velri_layer_selector *sel = &cfg->selectors[i];
        for (uint32_t r = 0U; r < sel->num_ranges; ++r) {
            if (sel->ranges[r].end >= num_hidden_layers) {
                velri_cfg_set_errf(err_msg, err_cap,
                                   "layer selector '%s' references layer %u, out of range for %u layers",
                                   sel->raw_key, sel->ranges[r].end, num_hidden_layers);
                return VELRI_ERR_INVALID;
            }
        }
    }
    return VELRI_OK;
}
