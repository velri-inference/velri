#include "formats/format.h"
#include <velri_lib/io.h>
#include "models/arch_registry.h"
#include "util/errf.h"

#include <velri/json.h>

#include <math.h>
#include <stddef.h>
#include <string.h>

velri_rc velri_format_canonical_name(const velri_format_vtable *vt,
                                     const velri_format_reader *reader, const char *native_name,
                                     char *out_canonical, size_t out_cap) {
    if (!vt || !native_name || native_name[0] == '\0' || !out_canonical || out_cap == 0U) {
        return VELRI_RC_ERR_INVALID;
    }
    out_canonical[0] = '\0';
    if (vt->canonical_name) {
        return vt->canonical_name(reader, native_name, out_canonical, out_cap);
    }
    size_t n = strlen(native_name);
    if (n >= out_cap) {
        return VELRI_RC_ERR_OVERFLOW;
    }
    memcpy(out_canonical, native_name, n + 1U);
    return VELRI_RC_OK;
}

bool velri_format_has_tensor_cb(const void *ctx, const char *canonical_name) {
    const velri_format_tensor_probe *probe = (const velri_format_tensor_probe *)ctx;
    if (!probe || !probe->vt || !probe->vt->find_tensor || !probe->reader || !canonical_name) {
        return false;
    }
    return probe->vt->find_tensor(probe->reader, canonical_name, nullptr, nullptr) == VELRI_RC_OK;
}

velri_status velri_format_device_supports_graph(velri_context *vl_ctx,
                                                const velri_graph *probe_graph) {
    if (!vl_ctx || !probe_graph) {
        return VELRI_ERR_INVALID;
    }
    const velri_plan_options popts = {
        .allow_host_fallback = false,
        .share_weights_from = nullptr,
    };
    velri_plan *plan = nullptr;
    velri_status st =
        velri_plan_prepare_ex(vl_ctx, probe_graph, &popts, VELRI_PLAN_DRY_RUN, &plan);
    if (plan) {
        velri_plan_destroy(plan);
    }
    return st;
}

velri_rc velri_format_rc_from_status(velri_status st) {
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

static velri_rc hf_parse_rope_scaling(velri_json_reader *r, velri_hf_config *cfg, char *err_msg,
                                      size_t err_cap) {
    if (velri_json_peek(r) == VELRI_JSON_NULL) {
        (void)velri_json_read_null(r);
        return VELRI_RC_OK;
    }
    velri_json_iter rs_it;
    if (velri_json_begin_object(r, &rs_it) != VELRI_RC_OK) {
        velri_set_errf(err_msg, err_cap, "config: invalid rope_scaling object");
        return VELRI_RC_ERR_INVALID;
    }
    static const struct {
        const char *key;
        size_t off;
    } k_rs_f32[] = {
        {"factor", offsetof(velri_hf_config, rope_scaling_factor)},
        {"low_freq_factor", offsetof(velri_hf_config, rope_low_freq_factor)},
        {"high_freq_factor", offsetof(velri_hf_config, rope_high_freq_factor)},
        {"beta_fast", offsetof(velri_hf_config, rope_yarn_beta_fast)},
        {"beta_slow", offsetof(velri_hf_config, rope_yarn_beta_slow)},
        {"mscale", offsetof(velri_hf_config, rope_yarn_mscale)},
        {"rope_theta", offsetof(velri_hf_config, rope_theta)},
    };
    char rs_type_str[64] = {0};
    bool has_rope_type_key = false;
    bool rs_more = false;
    velri_json_str rk;
    velri_rc rst;
    while ((rst = velri_json_next_member(r, &rs_it, &rk, &rs_more)) == VELRI_RC_OK && rs_more) {
        if (velri_json_str_eq(rk, "rope_type") ||
            (!has_rope_type_key && velri_json_str_eq(rk, "type"))) {
            if (velri_json_peek(r) == VELRI_JSON_NULL) {
                (void)velri_json_read_null(r);
            } else {
                size_t rlen = 0U;
                if (velri_json_read_string_buf(r, rs_type_str, sizeof(rs_type_str), &rlen) !=
                    VELRI_RC_OK) {
                    velri_set_errf(err_msg, err_cap, "config: invalid rope_scaling type");
                    return VELRI_RC_ERR_INVALID;
                }
                if (velri_json_str_eq(rk, "rope_type")) {
                    has_rope_type_key = true;
                }
            }
        } else if (velri_json_str_eq(rk, "partial_rotary_factor")) {
            if (velri_json_peek(r) == VELRI_JSON_NULL) {
                (void)velri_json_read_null(r);
            } else {
                double dv = 0.0;
                if (velri_json_read_f64(r, &dv) != VELRI_RC_OK || !isfinite(dv) || dv <= 0.0 ||
                    dv > 1.0) {
                    velri_set_errf(err_msg, err_cap,
                                   "config: invalid rope_parameters.partial_rotary_factor");
                    return VELRI_RC_ERR_INVALID;
                }
                cfg->partial_rotary_factor = dv;
                cfg->has_partial_rotary = true;
            }
        } else if (velri_json_str_eq(rk, "original_max_position_embeddings")) {
            if (velri_json_peek(r) == VELRI_JSON_NULL) {
                (void)velri_json_read_null(r);
            } else {
                uint64_t uv = 0U;
                if (velri_json_read_u64(r, &uv) != VELRI_RC_OK || uv == 0U || uv > UINT32_MAX) {
                    velri_set_errf(err_msg, err_cap,
                                   "config: invalid rope_scaling.original_max_position_embeddings");
                    return VELRI_RC_ERR_INVALID;
                }
                cfg->rope_original_max_pos = (uint32_t)uv;
            }
        } else {
            bool matched = false;
            for (size_t i = 0U; i < sizeof(k_rs_f32) / sizeof(k_rs_f32[0]); ++i) {
                if (!velri_json_str_eq(rk, k_rs_f32[i].key)) {
                    continue;
                }
                if (velri_json_peek(r) == VELRI_JSON_NULL) {
                    (void)velri_json_read_null(r);
                } else {
                    double dv = 0.0;
                    if (velri_json_read_f64(r, &dv) != VELRI_RC_OK || !isfinite(dv) || dv <= 0.0) {
                        velri_set_errf(err_msg, err_cap, "config: invalid rope_scaling.%s",
                                       k_rs_f32[i].key);
                        return VELRI_RC_ERR_INVALID;
                    }
                    *(float *)((uint8_t *)cfg + k_rs_f32[i].off) = (float)dv;
                }
                matched = true;
                break;
            }
            if (!matched && velri_json_skip(r) != VELRI_RC_OK) {
                velri_set_errf(err_msg, err_cap, "config: rope_scaling: %s", r->err_msg);
                return VELRI_RC_ERR_INVALID;
            }
        }
    }
    if (rst != VELRI_RC_OK) {
        velri_set_errf(err_msg, err_cap, "config: rope_scaling: %s", r->err_msg);
        return VELRI_RC_ERR_INVALID;
    }
    if (rs_type_str[0] == '\0' || strcmp(rs_type_str, "default") == 0 ||
        strcmp(rs_type_str, "none") == 0) {
        if (rs_type_str[0] != '\0') {
            cfg->rope_scaling_type = VELRI_ROPE_SCALING_NONE;
        }
        return VELRI_RC_OK;
    }
    static const struct {
        const char *name;
        velri_rope_scaling_type type;
        bool need_orig_pos;
    } k_rs_types[] = {
        {"linear", VELRI_ROPE_SCALING_LINEAR, false},
        {"llama3", VELRI_ROPE_SCALING_LLAMA3, true},
        {"yarn", VELRI_ROPE_SCALING_YARN, false},
        {"dynamic", VELRI_ROPE_SCALING_DYNAMIC, false},
    };
    for (size_t i = 0U; i < sizeof(k_rs_types) / sizeof(k_rs_types[0]); ++i) {
        if (strcmp(rs_type_str, k_rs_types[i].name) != 0) {
            continue;
        }
        if (!(cfg->rope_scaling_factor > 0.0f) ||
            (k_rs_types[i].need_orig_pos && cfg->rope_original_max_pos == 0U)) {
            velri_set_errf(
                err_msg, err_cap,
                k_rs_types[i].need_orig_pos
                    ? "config: rope_scaling type='%s' requires factor and original_max_position_embeddings"
                    : "config: rope_scaling type='%s' requires positive factor",
                k_rs_types[i].name);
            return VELRI_RC_ERR_INVALID;
        }
        cfg->rope_scaling_type = k_rs_types[i].type;
        return VELRI_RC_OK;
    }
    velri_set_errf(err_msg, err_cap,
                   "config: unsupported rope_scaling type '%s' "
                   "(supported: default, linear, llama3, yarn, dynamic)",
                   rs_type_str);
    return VELRI_RC_ERR_UNSUPPORTED;
}

static velri_rc hf_parse_config_obj(velri_json_reader *r, velri_hf_config *cfg, uint32_t depth,
                                    char *err_msg, size_t err_cap) {
    if (depth > 4U) {
        velri_set_errf(err_msg, err_cap, "config: nesting too deep");
        return VELRI_RC_ERR_INVALID;
    }
    velri_json_iter it;
    if (velri_json_begin_object(r, &it) != VELRI_RC_OK) {
        velri_set_errf(err_msg, err_cap, "config: %s", r->err_msg);
        return VELRI_RC_ERR_INVALID;
    }
    static const struct {
        const char *key;
        size_t off;
        bool nullable;
        bool only_if_zero;
    } k_u32_fields[] = {
        {"vocab_size", offsetof(velri_hf_config, vocab_size), false, false},
        {"max_position_embeddings", offsetof(velri_hf_config, max_position_embeddings), false, false},
        {"n_positions", offsetof(velri_hf_config, max_position_embeddings), false, true},
        {"n_ctx", offsetof(velri_hf_config, max_position_embeddings), false, true},
        {"hidden_size", offsetof(velri_hf_config, hidden_size), false, false},
        {"n_embd", offsetof(velri_hf_config, hidden_size), false, false},
        {"num_hidden_layers", offsetof(velri_hf_config, num_hidden_layers), false, false},
        {"n_layer", offsetof(velri_hf_config, num_hidden_layers), false, false},
        {"num_attention_heads", offsetof(velri_hf_config, num_attention_heads), false, false},
        {"n_head", offsetof(velri_hf_config, num_attention_heads), false, false},
        {"num_key_value_heads", offsetof(velri_hf_config, num_key_value_heads), true, false},
        {"head_dim", offsetof(velri_hf_config, head_dim), true, false},
        {"intermediate_size", offsetof(velri_hf_config, intermediate_size), true, false},
        {"n_inner", offsetof(velri_hf_config, intermediate_size), true, false},
        {"sliding_window", offsetof(velri_hf_config, sliding_window), true, false},
        {"sliding_window_pattern", offsetof(velri_hf_config, sliding_window_pattern), true, false},
        {"full_attention_interval", offsetof(velri_hf_config, full_attention_interval), true, false},
        {"hc_count", offsetof(velri_hf_config, hc_count), true, false},
        {"hc_lowrank", offsetof(velri_hf_config, hc_lowrank), true, false},
        {"linear_conv_kernel_dim", offsetof(velri_hf_config, linear_conv_kernel_dim), true, false},
        {"linear_key_head_dim", offsetof(velri_hf_config, linear_key_head_dim), true, false},
        {"linear_value_head_dim", offsetof(velri_hf_config, linear_value_head_dim), true, false},
        {"linear_num_key_heads", offsetof(velri_hf_config, linear_num_key_heads), true, false},
        {"linear_num_value_heads", offsetof(velri_hf_config, linear_num_value_heads), true, false},
        {"num_experts", offsetof(velri_hf_config, num_experts), true, false},
        {"num_experts_per_tok", offsetof(velri_hf_config, num_experts_per_tok), true, false},
        {"moe_intermediate_size", offsetof(velri_hf_config, moe_intermediate_size), true, false},
        {"shared_expert_intermediate_size",
         offsetof(velri_hf_config, shared_expert_intermediate_size), true, false},
        {"indexer_n_heads", offsetof(velri_hf_config, indexer_n_heads), true, false},
        {"indexer_kv_heads", offsetof(velri_hf_config, indexer_kv_heads), true, false},
        {"indexer_head_dim", offsetof(velri_hf_config, indexer_head_dim), true, false},
        {"indexer_budget", offsetof(velri_hf_config, indexer_budget), true, false},
        {"indexer_compress_ratio", offsetof(velri_hf_config, indexer_compress_ratio), true, false},
        {"ple_embed_dim", offsetof(velri_hf_config, ple_embed_dim), true, false},
        {"ple_conv_kernel_size", offsetof(velri_hf_config, ple_conv_kernel_size), true, false},
        {"ngram_size", offsetof(velri_hf_config, ngram_size), true, false},
        {"heads_per_ngram", offsetof(velri_hf_config, heads_per_ngram), true, false},
        {"ngram_vocab_size_base", offsetof(velri_hf_config, ngram_vocab_size_base), true, false},
        {"make_ngram_vocab_size_divisible_by",
         offsetof(velri_hf_config, make_ngram_vocab_size_divisible_by), true, false},
    };
    static const struct {
        const char *key;
        size_t off;
        bool nullable;
        bool allow_zero;
    } k_f32_fields[] = {
        {"rms_norm_eps", offsetof(velri_hf_config, norm_eps), false, false},
        {"layer_norm_epsilon", offsetof(velri_hf_config, norm_eps), false, false},
        {"rope_theta", offsetof(velri_hf_config, rope_theta), true, false},
        {"rope_local_base_freq", offsetof(velri_hf_config, rope_local_theta), true, false},
        {"query_pre_attn_scalar", offsetof(velri_hf_config, query_pre_attn_scalar), true, false},
        {"attn_logit_softcapping", offsetof(velri_hf_config, attn_logit_softcap), true, true},
        {"final_logit_softcapping", offsetof(velri_hf_config, final_logit_softcap), true, true},
    };
    static const struct {
        const char *key;
        size_t val_off;
        size_t has_off;
    } k_bool_fields[] = {
        {"tie_word_embeddings", offsetof(velri_hf_config, tie_word_embeddings),
         offsetof(velri_hf_config, has_tie_word_embeddings)},
        {"attention_bias", offsetof(velri_hf_config, attention_bias),
         offsetof(velri_hf_config, has_attention_bias)},
        {"mlp_bias", offsetof(velri_hf_config, mlp_bias), offsetof(velri_hf_config, has_mlp_bias)},
        {"qk_norm", offsetof(velri_hf_config, qk_norm), offsetof(velri_hf_config, has_qk_norm)},
        {"norm_topk_prob", offsetof(velri_hf_config, norm_topk_prob),
         offsetof(velri_hf_config, has_norm_topk_prob)},
    };

    bool more = false;
    velri_json_str k;
    velri_rc st;
    while ((st = velri_json_next_member(r, &it, &k, &more)) == VELRI_RC_OK && more) {
        if (velri_json_str_eq(k, "text_config")) {
            if (velri_json_peek(r) == VELRI_JSON_NULL) {
                (void)velri_json_read_null(r);
            } else if (velri_json_peek(r) == VELRI_JSON_OBJECT) {
                velri_rc rc = hf_parse_config_obj(r, cfg, depth + 1U, err_msg, err_cap);
                if (rc != VELRI_RC_OK) return rc;
            } else if (velri_json_skip(r) != VELRI_RC_OK) {
                velri_set_errf(err_msg, err_cap, "config: text_config: %s", r->err_msg);
                return VELRI_RC_ERR_INVALID;
            }
            continue;
        }
        if (velri_json_str_eq(k, "model_type")) {
            if (velri_json_peek(r) == VELRI_JSON_NULL) {
                (void)velri_json_read_null(r);
            } else {
                char mt_buf[64] = {0};
                size_t len = 0U;
                if (velri_json_read_string_buf(r, mt_buf, sizeof(mt_buf), &len) != VELRI_RC_OK) {
                    velri_set_errf(err_msg, err_cap, "config: invalid model_type");
                    return VELRI_RC_ERR_INVALID;
                }
                if (depth > 0U || cfg->model_type[0] == '\0') {
                    memcpy(cfg->model_type, mt_buf, sizeof(cfg->model_type));
                }
            }
            continue;
        }
        if (velri_json_str_eq(k, "hidden_activation") || velri_json_str_eq(k, "hidden_act") ||
            velri_json_str_eq(k, "activation_function")) {
            if (velri_json_peek(r) == VELRI_JSON_NULL) {
                (void)velri_json_read_null(r);
            } else {
                char act_buf[64] = {0};
                size_t len = 0U;
                if (velri_json_read_string_buf(r, act_buf, sizeof(act_buf), &len) != VELRI_RC_OK) {
                    velri_set_errf(err_msg, err_cap, "config: invalid activation string");
                    return VELRI_RC_ERR_INVALID;
                }
                if (cfg->hidden_act[0] == '\0' || velri_json_str_eq(k, "hidden_activation")) {
                    memcpy(cfg->hidden_act, act_buf, sizeof(cfg->hidden_act));
                }
            }
            continue;
        }
        if (velri_json_str_eq(k, "partial_rotary_factor")) {
            if (velri_json_peek(r) == VELRI_JSON_NULL) {
                (void)velri_json_read_null(r);
            } else {
                double dv = 0.0;
                if (velri_json_read_f64(r, &dv) != VELRI_RC_OK || !isfinite(dv) || dv <= 0.0 ||
                    dv > 1.0) {
                    velri_set_errf(err_msg, err_cap, "config: invalid partial_rotary_factor");
                    return VELRI_RC_ERR_INVALID;
                }
                cfg->partial_rotary_factor = dv;
                cfg->has_partial_rotary = true;
            }
            continue;
        }
        if (velri_json_str_eq(k, "rope_scaling") || velri_json_str_eq(k, "rope_parameters")) {
            velri_rc rc = hf_parse_rope_scaling(r, cfg, err_msg, err_cap);
            if (rc != VELRI_RC_OK) return rc;
            continue;
        }
        if (velri_json_str_eq(k, "output_gate_type")) {
            if (velri_json_peek(r) == VELRI_JSON_NULL) {
                (void)velri_json_read_null(r);
            } else {
                size_t len = 0U;
                if (velri_json_read_string_buf(r, cfg->output_gate_type,
                                               sizeof(cfg->output_gate_type), &len) != VELRI_RC_OK) {
                    velri_set_errf(err_msg, err_cap, "config: invalid output_gate_type");
                    return VELRI_RC_ERR_INVALID;
                }
            }
            continue;
        }
        if (velri_json_str_eq(k, "seed") || velri_json_str_eq(k, "ple_seed")) {
            if (velri_json_peek(r) == VELRI_JSON_NULL) {
                (void)velri_json_read_null(r);
            } else {
                uint64_t v = 0U;
                if (velri_json_read_u64(r, &v) != VELRI_RC_OK || v > UINT32_MAX) {
                    velri_set_errf(err_msg, err_cap, "config: invalid seed");
                    return VELRI_RC_ERR_INVALID;
                }
                cfg->ple_seed = (uint32_t)v;
                cfg->has_ple_seed = true;
            }
            continue;
        }
        if (velri_json_str_eq(k, "eos_token_id")) {
            velri_json_type jt = velri_json_peek(r);
            if (jt == VELRI_JSON_NULL) {
                (void)velri_json_read_null(r);
            } else if (jt == VELRI_JSON_ARRAY) {
                velri_json_iter ait;
                if (velri_json_begin_array(r, &ait) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
                bool amore = false;
                bool got_first = false;
                while (velri_json_next_elem(r, &ait, &amore) == VELRI_RC_OK && amore) {
                    int64_t iv = 0;
                    if (velri_json_read_i64(r, &iv) != VELRI_RC_OK || iv < 0 || iv > INT32_MAX) {
                        return VELRI_RC_ERR_INVALID;
                    }
                    if (!got_first) {
                        cfg->eos_token_id = (int32_t)iv;
                        cfg->has_eos_token_id = true;
                        got_first = true;
                    }
                }
            } else {
                int64_t iv = 0;
                if (velri_json_read_i64(r, &iv) != VELRI_RC_OK || iv < 0 || iv > INT32_MAX) {
                    return VELRI_RC_ERR_INVALID;
                }
                cfg->eos_token_id = (int32_t)iv;
                cfg->has_eos_token_id = true;
            }
            continue;
        }
        if (velri_json_str_eq(k, "layer_types")) {
            if (velri_json_peek(r) == VELRI_JSON_NULL) {
                (void)velri_json_read_null(r);
            } else {
                velri_json_iter ait;
                if (velri_json_begin_array(r, &ait) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
                cfg->num_layer_types = 0U;
                bool amore = false;
                while (velri_json_next_elem(r, &ait, &amore) == VELRI_RC_OK && amore) {
                    char lbuf[64] = {0};
                    size_t llen = 0U;
                    if (velri_json_read_string_buf(r, lbuf, sizeof(lbuf), &llen) != VELRI_RC_OK) {
                        return VELRI_RC_ERR_INVALID;
                    }
                    if (cfg->num_layer_types >= VELRI_MAX_LAYERS) {
                        velri_set_errf(err_msg, err_cap, "config: layer_types exceeds %u",
                                       (unsigned)VELRI_MAX_LAYERS);
                        return VELRI_RC_ERR_OVERFLOW;
                    }
                    if (strcmp(lbuf, "linear_attention") == 0) {
                        cfg->layer_types[cfg->num_layer_types++] = (uint8_t)VELRI_LAYER_LINEAR_ATTN;
                    } else if (strcmp(lbuf, "indexed_attention") == 0 ||
                               strcmp(lbuf, "full_attention") == 0) {
                        cfg->layer_types[cfg->num_layer_types++] = (uint8_t)VELRI_LAYER_FULL_ATTN;
                    } else {
                        velri_set_errf(err_msg, err_cap, "config: unsupported layer_type '%s'",
                                       lbuf);
                        return VELRI_RC_ERR_UNSUPPORTED;
                    }
                }
            }
            continue;
        }
        if (velri_json_str_eq(k, "ple_layer_ids")) {
            if (velri_json_peek(r) == VELRI_JSON_NULL) {
                (void)velri_json_read_null(r);
            } else {
                velri_json_iter ait;
                if (velri_json_begin_array(r, &ait) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
                cfg->ple_num_layers = 0U;
                bool amore = false;
                while (velri_json_next_elem(r, &ait, &amore) == VELRI_RC_OK && amore) {
                    uint64_t lid = 0U;
                    if (velri_json_read_u64(r, &lid) != VELRI_RC_OK || lid == 0U ||
                        lid > VELRI_MAX_LAYERS) {
                        return VELRI_RC_ERR_INVALID;
                    }
                    if (cfg->ple_num_layers >= VELRI_MAX_PLE_LAYERS) {
                        velri_set_errf(err_msg, err_cap, "config: ple_layer_ids exceeds %u",
                                       (unsigned)VELRI_MAX_PLE_LAYERS);
                        return VELRI_RC_ERR_OVERFLOW;
                    }
                    cfg->ple_layer_ids[cfg->ple_num_layers++] = (uint32_t)lid;
                }
            }
            continue;
        }
        bool matched = false;
        for (size_t i = 0U; i < sizeof(k_u32_fields) / sizeof(k_u32_fields[0]); ++i) {
            if (!velri_json_str_eq(k, k_u32_fields[i].key)) continue;
            matched = true;
            if (k_u32_fields[i].nullable && velri_json_peek(r) == VELRI_JSON_NULL) {
                (void)velri_json_read_null(r);
            } else {
                uint64_t v = 0U;
                if (velri_json_read_u64(r, &v) != VELRI_RC_OK || v > UINT32_MAX) {
                    return VELRI_RC_ERR_INVALID;
                }
                uint32_t *dst = (uint32_t *)((uint8_t *)cfg + k_u32_fields[i].off);
                if (!k_u32_fields[i].only_if_zero || *dst == 0U) *dst = (uint32_t)v;
            }
            break;
        }
        for (size_t i = 0U; !matched && i < sizeof(k_f32_fields) / sizeof(k_f32_fields[0]); ++i) {
            if (!velri_json_str_eq(k, k_f32_fields[i].key)) continue;
            matched = true;
            if (k_f32_fields[i].nullable && velri_json_peek(r) == VELRI_JSON_NULL) {
                (void)velri_json_read_null(r);
            } else {
                double dv = 0.0;
                if (velri_json_read_f64(r, &dv) != VELRI_RC_OK || !isfinite(dv) ||
                    (k_f32_fields[i].allow_zero ? (dv < 0.0) : (dv <= 0.0))) {
                    return VELRI_RC_ERR_INVALID;
                }
                *(float *)((uint8_t *)cfg + k_f32_fields[i].off) = (float)dv;
            }
            break;
        }
        for (size_t i = 0U; !matched && i < sizeof(k_bool_fields) / sizeof(k_bool_fields[0]); ++i) {
            if (!velri_json_str_eq(k, k_bool_fields[i].key)) continue;
            matched = true;
            bool *dst = (bool *)((uint8_t *)cfg + k_bool_fields[i].val_off);
            if (velri_json_read_bool(r, dst) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
            *(bool *)((uint8_t *)cfg + k_bool_fields[i].has_off) = true;
            break;
        }
        if (!matched && velri_json_skip(r) != VELRI_RC_OK) {
            velri_set_errf(err_msg, err_cap, "config: %s", r->err_msg);
            return VELRI_RC_ERR_INVALID;
        }
    }
    if (st != VELRI_RC_OK) {
        velri_set_errf(err_msg, err_cap, "config: %s", r->err_msg);
        return VELRI_RC_ERR_INVALID;
    }
    return VELRI_RC_OK;
}

velri_rc velri_format_read_hf_desc(const char *config_json, size_t config_len,
                                   const velri_format_vtable *vt,
                                   const velri_format_reader *reader, velri_model_desc *out_desc,
                                   char *err_msg, size_t err_cap) {
    if (!config_json || config_len == 0U || !vt || !reader || !out_desc) {
        return VELRI_RC_ERR_INVALID;
    }
    velri_json_reader r;
    velri_json_init(&r, config_json, config_len);
    velri_hf_config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.partial_rotary_factor = 1.0;

    velri_rc rc = hf_parse_config_obj(&r, &cfg, 0U, err_msg, err_cap);
    if (rc != VELRI_RC_OK) {
        return rc;
    }
    if (velri_json_finish(&r) != VELRI_RC_OK) {
        velri_set_errf(err_msg, err_cap, "config: %s", r.err_msg);
        return VELRI_RC_ERR_INVALID;
    }

    const velri_arch_ops *arch = velri_arch_find_by_hf_type(cfg.model_type);
    if (!arch || !arch->policy || !arch->policy->parse_hf_config) {
        velri_set_errf(err_msg, err_cap, "unsupported model_type '%s'",
                       cfg.model_type[0] ? cfg.model_type : "<missing>");
        return VELRI_RC_ERR_UNSUPPORTED;
    }

    velri_model_desc d;
    memset(&d, 0, sizeof(d));
    d.arch = arch->arch;
    char arch_err[256] = {0};
    rc = arch->policy->parse_hf_config(&cfg, &d, arch_err, sizeof(arch_err));
    if (rc != VELRI_RC_OK) {
        velri_set_errf(err_msg, err_cap, "%s", arch_err[0] ? arch_err : "invalid model config");
        return rc;
    }

    if (arch->policy->detect_from_tensors) {
        const velri_format_tensor_probe probe = {
            .vt = vt,
            .reader = reader,
        };
        arch->policy->detect_from_tensors(&cfg, velri_format_has_tensor_cb, &probe, &d);
    }

    *out_desc = d;
    return VELRI_RC_OK;
}

static velri_rc row_status(velri_sys_io_status st) {
    if (st == VELRI_SYS_IO_OK) return VELRI_RC_OK;
    if (st == VELRI_SYS_IO_ERR_INVALID) return VELRI_RC_ERR_INVALID;
    if (st == VELRI_SYS_IO_ERR_NOMEM) return VELRI_RC_ERR_NOMEM;
    return VELRI_RC_ERR_IO;
}

velri_rc velri_format_prepare_table(const velri_format_vtable *vt, const velri_format_reader *rd,
                                    velri_sys_row_reader *io, const char *name,
                                    velri_sys_row_table **table, velri_format_disk_table_info *info) {
    if (!vt || !vt->disk_query_table || !info) return VELRI_RC_ERR_INVALID;
    velri_sys_row_source src = {0};
    velri_rc rc = vt->disk_query_table(rd, name, info, &src);
    if (rc != VELRI_RC_OK) return rc;
    size_t cols = info->cols;
    if (cols > SIZE_MAX / sizeof(float)) return VELRI_RC_ERR_INVALID;
    src.rows = info->num_rows;
    src.output_bytes = cols * sizeof(float);
    return row_status(velri_sys_rows_add(io, &src, table));
}

velri_rc velri_format_read_rows(velri_sys_row_table *table, const int32_t *ids,
                                size_t count, float *dst, size_t cols) {
    if (cols > SIZE_MAX / sizeof(float)) return VELRI_RC_ERR_INVALID;
    return row_status(velri_sys_rows_read(table, ids, count, dst, cols * sizeof(float)));
}
