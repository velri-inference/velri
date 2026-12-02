#include "config/placement_internal.h"

#include <stdio.h>
#include <string.h>

/* ---- Context Binding & Cascading Resolution ---- */

bool velri_placement_vram_index(const velri_context *ctx, velri_device_id dev,
                                uint32_t *out_vram_idx) {
    if (!ctx) {
        return false;
    }
    uint32_t n_dev = velri_context_device_count(ctx);
    if (dev >= n_dev) {
        return false;
    }
    uint32_t vram_cnt = 0U;
    for (uint32_t d = 0U; d < n_dev; ++d) {
        velri_device_caps caps;
        if (velri_context_device_caps(ctx, d, &caps) != VELRI_OK || caps.is_host_memory) {
            continue;
        }
        if (d == dev) {
            if (out_vram_idx) {
                *out_vram_idx = vram_cnt;
            }
            return true;
        }
        vram_cnt++;
    }
    return false;
}

bool velri_placement_vram_dev(const velri_context *ctx, uint32_t vram_idx,
                              velri_device_id *out_dev, uint32_t *out_vram_count) {
    if (!ctx) {
        if (out_vram_count) {
            *out_vram_count = 0U;
        }
        return false;
    }
    uint32_t n_dev = velri_context_device_count(ctx);
    uint32_t vram_cnt = 0U;
    bool found = false;
    for (uint32_t d = 0U; d < n_dev; ++d) {
        velri_device_caps caps;
        if (velri_context_device_caps(ctx, d, &caps) != VELRI_OK || caps.is_host_memory) {
            continue;
        }
        if (vram_cnt == vram_idx) {
            if (out_dev) {
                *out_dev = d;
            }
            found = true;
        }
        vram_cnt++;
    }
    if (out_vram_count) {
        *out_vram_count = vram_cnt;
    }
    return found;
}

static velri_status resolve_spec_to_dev(const velri_context *ctx, velri_device_id host_ram_dev,
                                        bool has_host_ram_dev, const velri_device_spec *spec,
                                        const char *rule_label, const char *field_name,
                                        velri_device_id *out_dev, bool *out_is_disk, char *err_msg,
                                        size_t err_cap) {
    if (out_is_disk) {
        *out_is_disk = false;
    }
    if (spec->kind == VELRI_LOC_UNSET) {
        return VELRI_OK;
    }
    if (spec->kind == VELRI_LOC_DISK) {
        if (out_is_disk) {
            *out_is_disk = true;
        }
        if (out_dev) {
            *out_dev = VELRI_INVALID_ID;
        }
        return VELRI_OK;
    }
    if (spec->kind == VELRI_LOC_RAM) {
        if (!has_host_ram_dev) {
            velri_set_errf(err_msg, err_cap,
                               "%s.%s: 'ram:0' requires a host-memory device in context",
                               rule_label, field_name);
            return VELRI_ERR_NOT_FOUND;
        }
        if (out_dev) {
            *out_dev = host_ram_dev;
        }
        return VELRI_OK;
    }
    if (spec->kind == VELRI_LOC_VRAM) {
        uint32_t vram_cnt = 0U;
        if (velri_placement_vram_dev(ctx, spec->local_index, out_dev, &vram_cnt)) {
            return VELRI_OK;
        }
        velri_set_errf(err_msg, err_cap,
                       "%s.%s: 'vram:%u' not found (%u VRAM device(s) available)",
                       rule_label, field_name, spec->local_index, vram_cnt);
        return VELRI_ERR_NOT_FOUND;
    }

    velri_device_id dev_id = VELRI_INVALID_ID;
    if (velri_context_find_device(ctx, spec->backend_name, spec->local_index, &dev_id) != VELRI_OK) {
        uint32_t n_dev = velri_context_device_count(ctx);
        uint32_t cnt = 0U;
        for (uint32_t d = 0U; d < n_dev; ++d) {
            velri_device_caps caps;
            if (velri_context_device_caps(ctx, d, &caps) == VELRI_OK &&
                strcmp(caps.backend_name, spec->backend_name) == 0) {
                cnt++;
            }
        }
        if (cnt == 0U) {
            velri_set_errf(err_msg, err_cap,
                               "%s.%s: backend '%s' is not available or not enabled in this build/context",
                               rule_label, field_name, spec->backend_name);
        } else {
            velri_set_errf(err_msg, err_cap,
                               "%s.%s: device '%s:%u' not found (%u '%s' device(s) available)",
                               rule_label, field_name, spec->backend_name, spec->local_index, cnt,
                               spec->backend_name);
        }
        return VELRI_ERR_NOT_FOUND;
    }
    if (out_dev) {
        *out_dev = dev_id;
    }
    return VELRI_OK;
}

velri_status velri_placement_plan_bind(const velri_engine_config *cfg, const velri_context *ctx,
                                       velri_device_id fallback_dev, velri_placement_plan *out_plan,
                                       char *err_msg, size_t err_cap) {
    if (err_msg && err_cap > 0U) {
        err_msg[0] = '\0';
    }
    if (!cfg || !ctx || !out_plan) {
        velri_set_errf(err_msg, err_cap, "invalid arguments to velri_placement_plan_bind");
        return VELRI_ERR_INVALID;
    }
    uint32_t n_dev = velri_context_device_count(ctx);
    if (fallback_dev >= n_dev) {
        velri_set_errf(err_msg, err_cap,
                           "fallback device %u out of range (context has %u devices)", fallback_dev,
                           n_dev);
        return VELRI_ERR_NOT_FOUND;
    }

    velri_device_id host_dev = VELRI_INVALID_ID;
    bool has_host = false;
    bool has_disk = false;
    for (uint32_t d = 0U; d < n_dev; ++d) {
        velri_device_caps caps;
        if (velri_context_device_caps(ctx, d, &caps) == VELRI_OK && caps.is_host_memory) {
            host_dev = d;
            has_host = true;
            break;
        }
    }

    for (uint32_t i = 0U; i < cfg->num_rules; ++i) {
        const velri_placement_rule *rule = &cfg->rules[i];
        bool is_disk = false;
        velri_status st = resolve_spec_to_dev(ctx, host_dev, has_host, &rule->store,
                                              rule->display_rule, "store", nullptr, &is_disk,
                                              err_msg, err_cap);
        if (st == VELRI_OK) {
            st = resolve_spec_to_dev(ctx, host_dev, has_host, &rule->compute, rule->display_rule,
                                     "compute", nullptr, nullptr, err_msg, err_cap);
        }
        if (st == VELRI_OK) {
            st = resolve_spec_to_dev(ctx, host_dev, has_host, &rule->prefill_compute,
                                     rule->display_rule, "prefill-compute", nullptr, nullptr,
                                     err_msg, err_cap);
        }
        if (st != VELRI_OK) {
            return st;
        }
        if (is_disk) {
            has_disk = true;
        }
    }

    *out_plan = (velri_placement_plan){
        .cfg = cfg,
        .ctx = ctx,
        .default_store_dev = fallback_dev,
        .default_compute_dev = fallback_dev,
        .host_ram_dev = host_dev,
        .has_host_ram_dev = has_host,
        .has_disk_rules = has_disk,
    };

    /* Couple an omitted root `store` or `compute` to the explicitly specified root device so
     * configs like `{"model":{"compute":"cpu:0"}}` or `{"model":{"store":"ram:0"}}` do not
     * silently split storage and compute across GPU and CPU. */
    const velri_placement_rule *root_rule = nullptr;
    for (uint32_t i = 0U; i < cfg->num_rules; ++i) {
        if (cfg->rules[i].selector_idx == -1 && cfg->rules[i].scope_path[0] == '\0') {
            root_rule = &cfg->rules[i];
            break;
        }
    }
    bool root_has_store = (root_rule && root_rule->store.kind != VELRI_LOC_UNSET);
    bool root_has_compute = (root_rule && root_rule->compute.kind != VELRI_LOC_UNSET);

    velri_device_id root_store_dev = fallback_dev;
    bool root_store_is_disk = false;
    if (root_has_store &&
        resolve_spec_to_dev(ctx, host_dev, has_host, &root_rule->store, root_rule->display_rule,
                            "store", &root_store_dev, &root_store_is_disk, err_msg,
                            err_cap) == VELRI_OK &&
        !root_store_is_disk && root_store_dev != VELRI_INVALID_ID) {
        out_plan->default_store_dev = root_store_dev;
    }

    velri_device_id root_comp_dev = fallback_dev;
    if (root_has_compute &&
        resolve_spec_to_dev(ctx, host_dev, has_host, &root_rule->compute, root_rule->display_rule,
                            "compute", &root_comp_dev, nullptr, err_msg, err_cap) == VELRI_OK &&
        root_comp_dev != VELRI_INVALID_ID) {
        out_plan->default_compute_dev = root_comp_dev;
    }

    if (root_has_compute && !root_has_store) {
        out_plan->default_store_dev = out_plan->default_compute_dev;
    } else if (root_has_store && !root_has_compute) {
        if (!root_store_is_disk) {
            out_plan->default_compute_dev = out_plan->default_store_dev;
        } else if (has_host) {
            out_plan->default_compute_dev = host_dev;
        }
    }
    return VELRI_OK;
}

typedef struct {
    bool store;
    bool compute;
    bool prefill;
} placement_found;

static const velri_placement_rule *find_rule(const velri_engine_config *cfg, const char *scope_path,
                                             size_t scope_len, int32_t selector_idx) {
    for (uint32_t i = 0U; i < cfg->num_rules; ++i) {
        const velri_placement_rule *rule = &cfg->rules[i];
        if (rule->selector_idx == selector_idx && strlen(rule->scope_path) == scope_len &&
            (scope_len == 0U || memcmp(rule->scope_path, scope_path, scope_len) == 0)) {
            return rule;
        }
    }
    return nullptr;
}

static void apply_rule_cascade(const velri_placement_rule *rule, velri_resolved_placement *out,
                               placement_found *found) {
    if (!rule) {
        return;
    }
    if (!found->store && rule->store.kind != VELRI_LOC_UNSET) {
        found->store = true;
        out->store_spec = rule->store;
        velri_cfg_join_label4(out->store_source, sizeof(out->store_source), rule->display_rule,
                              ".store", nullptr, nullptr);
    }
    if (!found->compute && rule->compute.kind != VELRI_LOC_UNSET) {
        found->compute = true;
        out->compute_spec = rule->compute;
        velri_cfg_join_label4(out->compute_source, sizeof(out->compute_source), rule->display_rule,
                              ".compute", nullptr, nullptr);
    }
    if (!found->prefill) {
        if (rule->prefill_compute.kind != VELRI_LOC_UNSET) {
            found->prefill = true;
            out->prefill_spec = rule->prefill_compute;
            velri_cfg_join_label4(out->prefill_source, sizeof(out->prefill_source),
                                  rule->display_rule, ".prefill-compute", nullptr, nullptr);
        } else if (rule->compute.kind != VELRI_LOC_UNSET) {
            found->prefill = true;
            out->prefill_spec = rule->compute;
            velri_cfg_join_label4(out->prefill_source, sizeof(out->prefill_source),
                                  rule->display_rule, ".compute", nullptr, nullptr);
        }
    }
}

static void fill_device_spec(const velri_context *ctx, velri_device_id dev, bool is_store,
                             velri_device_spec *spec) {
    velri_device_caps caps;
    if (velri_context_device_caps(ctx, dev, &caps) == VELRI_OK) {
        if (is_store) {
            if (caps.is_host_memory) {
                spec->kind = VELRI_LOC_RAM;
                spec->local_index = 0U;
            } else {
                uint32_t vram_idx = 0U;
                if (velri_placement_vram_index(ctx, dev, &vram_idx)) {
                    spec->kind = VELRI_LOC_VRAM;
                    spec->local_index = vram_idx;
                }
            }
        } else {
            spec->kind = VELRI_LOC_BACKEND;
            snprintf(spec->backend_name, sizeof(spec->backend_name), "%s", caps.backend_name);
            spec->local_index = caps.local_index;
        }
    }
}

static void fill_default_spec(const velri_context *ctx, velri_device_id dev, bool is_store,
                              velri_device_spec *spec, char *src, size_t src_cap) {
    fill_device_spec(ctx, dev, is_store, spec);
    snprintf(src, src_cap, "<default>");
}

velri_status velri_placement_resolve(const velri_placement_plan *plan, const char *scope_path,
                                     int32_t layer_idx, velri_resolved_placement *out,
                                     char *err_msg, size_t err_cap) {
    if (err_msg && err_cap > 0U) {
        err_msg[0] = '\0';
    }
    if (!plan || !plan->cfg || !plan->ctx || !out) {
        velri_set_errf(err_msg, err_cap, "invalid arguments to velri_placement_resolve");
        return VELRI_ERR_INVALID;
    }
    memset(out, 0, sizeof(*out));
    const char *path = scope_path ? scope_path : VELRI_SCOPE_ROOT;
    size_t plen = strlen(path);

    size_t prefix_lens[16];
    uint32_t num_prefixes = 0U;
    for (size_t cur = plen; cur > 0U && num_prefixes < VELRI_CFG_ARRAY_COUNT(prefix_lens);) {
        prefix_lens[num_prefixes++] = cur;
        while (cur > 0U && path[cur - 1U] != '/') {
            cur--;
        }
        if (cur > 0U) {
            cur--;
        }
    }

    placement_found found = {false, false, false};
    const size_t k_hl_len = sizeof(VELRI_SCOPE_HIDDEN_LAYERS) - 1U;
    bool in_hidden = (plen >= k_hl_len && memcmp(path, VELRI_SCOPE_HIDDEN_LAYERS, k_hl_len) == 0 &&
                      (plen == k_hl_len || path[k_hl_len] == '/'));
    if (in_hidden && layer_idx >= 0) {
        for (uint32_t s = 0U; s < plan->cfg->num_selectors; ++s) {
            if (velri_cfg_selector_matches_layer(&plan->cfg->selectors[s], (uint32_t)layer_idx)) {
                for (uint32_t p = 0U; p < num_prefixes; ++p) {
                    apply_rule_cascade(find_rule(plan->cfg, path, prefix_lens[p], (int32_t)s), out,
                                       &found);
                }
                break;
            }
        }
    }
    for (uint32_t p = 0U; p < num_prefixes; ++p) {
        apply_rule_cascade(find_rule(plan->cfg, path, prefix_lens[p], -1), out, &found);
    }
    apply_rule_cascade(find_rule(plan->cfg, VELRI_SCOPE_ROOT, 0U, -1), out, &found);

    velri_status st = VELRI_OK;
    if (found.store) {
        st = resolve_spec_to_dev(plan->ctx, plan->host_ram_dev, plan->has_host_ram_dev,
                                 &out->store_spec, out->store_source, "store", &out->store_dev,
                                 &out->store_is_disk, err_msg, err_cap);
        if (st != VELRI_OK) {
            return st;
        }
    } else {
        out->store_dev = plan->default_store_dev;
        fill_default_spec(plan->ctx, out->store_dev, true, &out->store_spec, out->store_source,
                          sizeof(out->store_source));
    }

    if (velri_cfg_scope_is_store_only(path)) {
        out->compute_dev = out->store_is_disk
                               ? (plan->has_host_ram_dev ? plan->host_ram_dev
                                                         : plan->default_compute_dev)
                               : out->store_dev;
        out->prefill_dev = out->compute_dev;
        fill_device_spec(plan->ctx, out->compute_dev, false, &out->compute_spec);
        out->prefill_spec = out->compute_spec;
        snprintf(out->compute_source, sizeof(out->compute_source), "%s",
                 out->store_is_disk ? "host-fallback" : "store-local");
        snprintf(out->prefill_source, sizeof(out->prefill_source), "%s", out->compute_source);
        return VELRI_OK;
    }

    if (found.compute) {
        st = resolve_spec_to_dev(plan->ctx, plan->host_ram_dev, plan->has_host_ram_dev,
                                 &out->compute_spec, out->compute_source, "compute",
                                 &out->compute_dev, nullptr, err_msg, err_cap);
        if (st != VELRI_OK) {
            return st;
        }
    } else {
        out->compute_dev = plan->default_compute_dev;
        fill_default_spec(plan->ctx, out->compute_dev, false, &out->compute_spec,
                          out->compute_source, sizeof(out->compute_source));
    }

    if (found.prefill) {
        return resolve_spec_to_dev(plan->ctx, plan->host_ram_dev, plan->has_host_ram_dev,
                                   &out->prefill_spec, out->prefill_source, "prefill-compute",
                                   &out->prefill_dev, nullptr, err_msg, err_cap);
    }
    out->prefill_spec = out->compute_spec;
    out->prefill_dev = out->compute_dev;
    snprintf(out->prefill_source, sizeof(out->prefill_source), "%s", out->compute_source);
    return VELRI_OK;
}

velri_status velri_placement_builder_cb(const char *scope_path, int32_t layer_idx, void *user,
                                        velri_device_id *out_store, velri_device_id *out_compute) {
    velri_placement_builder_adapter *ad = user;
    if (!ad || !ad->plan) {
        return VELRI_ERR_INVALID;
    }
    velri_resolved_placement res;
    velri_status st = velri_placement_resolve(ad->plan, scope_path, layer_idx, &res, ad->err_msg,
                                              sizeof(ad->err_msg));
    if (st != VELRI_OK) {
        return st;
    }
    if (out_store) {
        if (res.store_is_disk) {
            velri_set_errf(ad->err_msg, sizeof(ad->err_msg),
                               "scope '%s' (layer %d): 'disk' storage streaming is not yet implemented",
                               scope_path ? scope_path : "", layer_idx);
            return VELRI_ERR_UNSUPPORTED;
        }
        *out_store = res.store_dev;
    }
    if (out_compute) {
        *out_compute = ad->is_prefill ? res.prefill_dev : res.compute_dev;
        ad->distinct_compute |= res.prefill_dev != res.compute_dev;
    }
    if (ad->plan->has_host_ram_dev && res.store_dev == ad->plan->host_ram_dev &&
        res.prefill_dev != res.store_dev) {
        ad->prefill_transfers_host_weight = true;
    }
    return VELRI_OK;
}
