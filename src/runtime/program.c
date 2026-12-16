#include "runtime/runtime_internal.h"
#include "config/inspect.h"
#include "config/placement_scopes.h"

#include <errno.h>
#include <stdio.h>
#include <string.h>

static_assert((uint32_t)VELRI_PROGRAM_MAX_DEVICES == (uint32_t)VELRI_MAX_REPORT_DEVICES,
              "VELRI_PROGRAM_MAX_DEVICES must match VELRI_MAX_REPORT_DEVICES");

/* ---- Config Validation & Limits Resolution Helpers ---- */

static velri_device_id select_default_device(const velri_ctx *ctx) {
    uint32_t n_dev = velri_context_device_count(ctx->vl_ctx);
    for (uint32_t d = 0U; d < n_dev; ++d) {
        velri_device_caps caps;
        if (velri_context_device_caps(ctx->vl_ctx, d, &caps) == VELRI_OK && !caps.is_host_memory) {
            return d;
        }
    }
    return 0U;
}

static velri_rc program_parse_and_validate_config(velri_program *prog,
                                                  const velri_program_options *opts) {
    velri_ctx *ctx = prog->ctx;
    char err_buf[VELRI_CFG_ERR_MAX] = {0};

    if (opts && opts->config && opts->placement_json) {
        velri_rt_ctx_set_error(
            ctx, "program_prepare: cannot specify both 'config' and 'placement_json'");
        return VELRI_RC_ERR_INVALID;
    }
    if (opts && opts->config) {
        velri_status st = velri_engine_config_clone(&opts->config->cfg, &prog->cfg);
        if (st != VELRI_OK) {
            velri_rt_ctx_set_error(ctx, "program_prepare: out of memory cloning config");
            return velri_rt_rc_from_vl(st);
        }
    } else if (opts && opts->placement_json && opts->placement_json_len > 0U) {
        velri_status st = velri_engine_config_parse(opts->placement_json, opts->placement_json_len,
                                                    &prog->cfg, err_buf, sizeof(err_buf));
        if (st != VELRI_OK) {
            velri_rt_ctx_set_error(ctx, "program_prepare: %s",
                                   err_buf[0] ? err_buf : "invalid placement JSON");
            return velri_rt_rc_from_vl(st);
        }
    }

    velri_rc opt_rc = velri_rt_check_backend_options(
        ctx, prog->cfg.backend_options, prog->cfg.num_backend_options, err_buf, sizeof(err_buf));
    if (opt_rc != VELRI_RC_OK) {
        velri_rt_ctx_set_error(ctx, "program_prepare: %s", err_buf);
        return opt_rc;
    }

    bool strict_layers = opts ? opts->strict_layer_selectors : false;
    velri_status st = velri_engine_config_validate_layers(
        &prog->cfg, prog->model->desc.num_hidden_layers, strict_layers, err_buf, sizeof(err_buf));
    if (st != VELRI_OK) {
        velri_rt_ctx_set_error(ctx, "program_prepare: %s",
                               err_buf[0] ? err_buf : "layer selector validation failed");
        return velri_rt_rc_from_vl(st);
    }

    st = velri_placement_plan_bind(&prog->cfg, ctx->vl_ctx, select_default_device(ctx),
                                   &prog->placement, err_buf, sizeof(err_buf));
    if (st != VELRI_OK) {
        velri_rt_ctx_set_error(ctx, "program_prepare: %s",
                               err_buf[0] ? err_buf : "placement bind failed");
        return velri_rt_rc_from_vl(st);
    }
    return VELRI_RC_OK;
}

static void add_unique_dev(velri_device_id *devs, uint32_t *count, uint32_t cap,
                           velri_device_id dev) {
    if (dev == VELRI_INVALID_ID) {
        return;
    }
    for (uint32_t i = 0U; i < *count; ++i) {
        if (devs[i] == dev) {
            return;
        }
    }
    if (*count < cap) {
        devs[(*count)++] = dev;
    }
}

static velri_rc program_resolve_limits(velri_program *prog, const velri_program_options *opts) {
    const velri_model_desc *d = &prog->model->desc;
    const velri_arch_ops *ops = prog->model->arch_ops;

    uint32_t max_ctx = d->max_position_embeddings;
    if (opts && opts->max_ctx > 0U) {
        max_ctx = opts->max_ctx;
    } else if (prog->cfg.context_size > 0U) {
        max_ctx = prog->cfg.context_size;
    }
    if (max_ctx == 0U || (ops->policy->enforces_max_pos_ctx && max_ctx > d->max_position_embeddings)) {
        velri_rt_ctx_set_error(prog->ctx, "program_prepare: invalid max_ctx (%u) for model '%s'",
                               max_ctx, ops->name);
        return VELRI_RC_ERR_INVALID;
    }

    uint32_t chunk = 512U;
    if (opts && opts->prefill_chunk_size > 0U) {
        chunk = opts->prefill_chunk_size;
    } else {
        /* Inspect active compute scopes' prefill devices so per-scope `prefill-compute`
         * overrides honor their owning backend's `backends.<name>.prefill-chunk-size`. */
        velri_device_id active_devs[VELRI_PROGRAM_MAX_DEVICES];
        uint32_t num_active = 0U;
        velri_resolved_placement res;
        if (velri_placement_resolve(&prog->placement, VELRI_SCOPE_LM_HEAD, -1, &res, nullptr,
                                    0U) == VELRI_OK) {
            add_unique_dev(active_devs, &num_active, VELRI_PROGRAM_MAX_DEVICES, res.prefill_dev);
        }
        for (uint32_t l = 0U; l < d->num_hidden_layers; ++l) {
            if (velri_placement_resolve(&prog->placement, VELRI_SCOPE_HL_ATTENTION, (int32_t)l,
                                        &res, nullptr, 0U) == VELRI_OK) {
                add_unique_dev(active_devs, &num_active, VELRI_PROGRAM_MAX_DEVICES,
                               res.prefill_dev);
            }
            if (velri_placement_resolve(&prog->placement, VELRI_SCOPE_HL_DENSE_MLP, (int32_t)l,
                                        &res, nullptr, 0U) == VELRI_OK) {
                add_unique_dev(active_devs, &num_active, VELRI_PROGRAM_MAX_DEVICES,
                               res.prefill_dev);
            }
        }
        if (num_active == 0U) {
            velri_device_id root_dev = prog->placement.default_compute_dev;
            if (velri_placement_resolve(&prog->placement, VELRI_SCOPE_ROOT, -1, &res, nullptr,
                                        0U) == VELRI_OK) {
                root_dev = res.prefill_dev;
            }
            add_unique_dev(active_devs, &num_active, VELRI_PROGRAM_MAX_DEVICES, root_dev);
        }

        velri_backend_option stack_opts[32];
        velri_backend_option *vl_opts = stack_opts;
        uint32_t n_opts = prog->cfg.num_backend_options;
        if (n_opts > 32U) {
            vl_opts = (velri_backend_option *)malloc((size_t)n_opts * sizeof(*vl_opts));
            if (!vl_opts) {
                velri_rt_ctx_set_error(prog->ctx, "program_prepare: out of memory");
                return VELRI_RC_ERR_NOMEM;
            }
        }
        for (uint32_t i = 0U; i < n_opts; ++i) {
            vl_opts[i] = (velri_backend_option){
                .backend_name = prog->cfg.backend_options[i].backend_name,
                .key = prog->cfg.backend_options[i].key,
                .value = prog->cfg.backend_options[i].value,
            };
        }

        /* Preserve precedence: any explicit program-level `backends.<x>.prefill-chunk-size`
         * beats every device's context/preferred chunk (taking min across explicit overrides),
         * while keeping value parsing strictly inside each owning backend's `apply_program_options`. */
        uint32_t explicit_chunk = 0U;
        uint32_t preferred_chunk = 0U;
        for (uint32_t i = 0U; i < num_active; ++i) {
            velri_device_caps caps;
            if (velri_context_device_caps_with_options(prog->ctx->vl_ctx, active_devs[i], vl_opts,
                                                       n_opts, &caps) != VELRI_OK) {
                continue;
            }
            if (caps.preferred_prefill_chunk == 0U) {
                continue;
            }
            bool is_explicit = (velri_engine_config_find_backend_opt(
                                    &prog->cfg, caps.backend_name, "prefill-chunk-size") != nullptr);
            if (is_explicit) {
                if (explicit_chunk == 0U || caps.preferred_prefill_chunk < explicit_chunk) {
                    explicit_chunk = caps.preferred_prefill_chunk;
                }
            } else if (preferred_chunk == 0U || caps.preferred_prefill_chunk < preferred_chunk) {
                preferred_chunk = caps.preferred_prefill_chunk;
            }
        }
        if (vl_opts != stack_opts) {
            free(vl_opts);
        }
        uint32_t backend_chunk = (explicit_chunk > 0U) ? explicit_chunk : preferred_chunk;
        if (backend_chunk > 0U) {
            chunk = backend_chunk;
            if (prog->cfg.prefill_chunk_size > 0U && chunk > prog->cfg.prefill_chunk_size) {
                chunk = prog->cfg.prefill_chunk_size;
            }
        } else if (prog->cfg.prefill_chunk_size > 0U) {
            chunk = prog->cfg.prefill_chunk_size;
        }
    }
    if (chunk > max_ctx) {
        chunk = max_ctx;
    }
    if (chunk == 0U) {
        chunk = 1U;
    }

    prog->max_ctx = max_ctx;
    prog->prefill_chunk_size = chunk;
    prog->default_seed = prog->cfg.sampling.seed;
    prog->has_default_seed = prog->cfg.sampling.has_seed;
    return VELRI_RC_OK;
}

/* ---- Graph Building & Plan Compilation ---- */

typedef struct {
    const velri_placement_builder_adapter *ad;
    bool can_prefill;
    bool tie_word_embeddings;
    uint64_t tied_gather_consumers;
    uint64_t tied_linear_consumers;
    bool tied_force_fallback;
} program_format_consumers;

static void add_consumer_dev(velri_device_id dev, uint64_t *mask, bool *force_fallback) {
    if (dev < 64U) {
        *mask |= (UINT64_C(1) << dev);
    } else {
        *force_fallback = true;
    }
}

static velri_status program_query_weight_consumers(velri_model_builder *mb, bool is_gather,
                                                   bool is_tied, void *user,
                                                   velri_format_weight_consumers *out) {
    const program_format_consumers *fc = (const program_format_consumers *)user;
    if (!mb || !fc || !fc->ad || !out) {
        return VELRI_ERR_INVALID;
    }
    memset(out, 0, sizeof(*out));
    velri_status st = velri_mb_resolve_devices(mb, nullptr, nullptr);
    if (st != VELRI_OK) {
        return st;
    }
    uint64_t scope_mask = 0U;
    bool force_fb = false;
    add_consumer_dev(fc->ad->last_decode_dev, &scope_mask, &force_fb);
    if (fc->can_prefill) {
        add_consumer_dev(fc->ad->last_prefill_dev, &scope_mask, &force_fb);
    }
    if (is_gather) {
        out->gather_consumers = scope_mask;
        if (fc->tie_word_embeddings) {
            out->gather_consumers |= fc->tied_gather_consumers;
            out->linear_consumers = fc->tied_linear_consumers;
            force_fb |= fc->tied_force_fallback;
        }
    } else {
        out->linear_consumers = scope_mask;
        if (is_tied && fc->tie_word_embeddings) {
            out->linear_consumers |= fc->tied_linear_consumers;
            out->gather_consumers = fc->tied_gather_consumers;
            force_fb |= fc->tied_force_fallback;
        }
    }
    out->force_fallback = force_fb;
    return VELRI_OK;
}

static bool program_weight_is_dense(const char *logical_weight_name, void *user) {
    const velri_model *m = (const velri_model *)user;
    if (!m || !logical_weight_name || !m->format_vt || !m->format_reader ||
        !m->format_vt->find_tensor) {
        return false;
    }
    velri_format_tensor_desc td;
    if (m->format_vt->find_tensor(m->format_reader, logical_weight_name, &td, nullptr) !=
        VELRI_RC_OK) {
        return false;
    }
    return td.rank == 2U &&
           (td.raw_dtype == VELRI_FMT_DTYPE_F32 || td.raw_dtype == VELRI_FMT_DTYPE_F16 ||
            td.raw_dtype == VELRI_FMT_DTYPE_BF16);
}

static velri_rc build_program_graph_ex(velri_program *prog, bool is_prefill, uint32_t max_seq_len,
                                       uint32_t kv_cache_capacity, bool full_seq_logits,
                                       bool latent_kv, velri_manifest *out_manifest,
                                       velri_graph **out_graph, bool *out_distinct_compute,
                                       bool *out_prefill_xfer_host_weight) {
    velri_graph *g = nullptr;
    velri_status st = velri_graph_create(&g);
    if (st != VELRI_OK) {
        velri_rt_ctx_set_error(prog->ctx, "program_prepare: graph creation failed (%s)",
                               velri_rc_str(velri_rt_rc_from_vl(st)));
        return velri_rt_rc_from_vl(st);
    }

    velri_placement_builder_adapter ad = {.plan = &prog->placement, .is_prefill = is_prefill};
    velri_format_builder_ctx fmt_bctx;
    memset(&fmt_bctx, 0, sizeof(fmt_bctx));
    velri_model_builder *b = nullptr;
    st = velri_mb_create(g, out_manifest, prog->placement.default_store_dev,
                         prog->placement.default_compute_dev, velri_placement_builder_cb, &ad, &b);
    if (st != VELRI_OK) {
        velri_rt_ctx_set_error(prog->ctx, "program_prepare: builder creation failed (%s)",
                               velri_rc_str(velri_rt_rc_from_vl(st)));
        velri_graph_destroy(g);
        return velri_rt_rc_from_vl(st);
    }
    velri_mb_set_disk_resolver(b, velri_placement_builder_is_disk_cb, &ad);
    program_format_consumers fmt_consumers = {
        .ad = &ad,
        .can_prefill = prog->max_ctx > 1U,
        .tie_word_embeddings = prog->model->desc.tie_word_embeddings,
    };
    if (fmt_consumers.tie_word_embeddings) {
        velri_resolved_placement res;
        if (velri_placement_resolve(&prog->placement, VELRI_SCOPE_INPUT_LAYER, -1, &res, nullptr,
                                    0U) == VELRI_OK &&
            !res.store_is_disk) {
            add_consumer_dev(res.compute_dev, &fmt_consumers.tied_gather_consumers,
                             &fmt_consumers.tied_force_fallback);
            if (fmt_consumers.can_prefill) {
                add_consumer_dev(res.prefill_dev, &fmt_consumers.tied_gather_consumers,
                                 &fmt_consumers.tied_force_fallback);
            }
        }
        if (velri_placement_resolve(&prog->placement, VELRI_SCOPE_LM_HEAD, -1, &res, nullptr,
                                    0U) == VELRI_OK) {
            add_consumer_dev(res.compute_dev, &fmt_consumers.tied_linear_consumers,
                             &fmt_consumers.tied_force_fallback);
            if (fmt_consumers.can_prefill) {
                add_consumer_dev(res.prefill_dev, &fmt_consumers.tied_linear_consumers,
                                 &fmt_consumers.tied_force_fallback);
            }
        }
    }
    if (prog->model->format_vt && prog->model->format_reader &&
        prog->model->format_vt->find_tensor) {
        velri_mb_set_weight_is_dense(b, program_weight_is_dense, (void *)prog->model);
    }
    if (prog->model->format_vt && prog->model->format_reader &&
        prog->model->format_vt->attach_builder) {
        const velri_format_attach_opts attach_opts = {
            .disabled_provider_mask = prog->ctx->custom_provider_disable_mask,
            .query_consumers = program_query_weight_consumers,
            .query_consumers_user = &fmt_consumers,
        };
        velri_rc arc = prog->model->format_vt->attach_builder(
            prog->model->format_reader, prog->ctx->vl_ctx, b, &attach_opts, &fmt_bctx);
        if (arc != VELRI_RC_OK) {
            velri_rt_ctx_set_error(prog->ctx, "program_prepare: format plugin attach failed (%s)",
                                   velri_rc_str(arc));
            velri_mb_destroy(b);
            velri_graph_destroy(g);
            return arc;
        }
    }

    const velri_model *m = prog->model;
    const velri_model_desc *d = &m->desc;
    const bool has_custom_rope =
        (velri_rt_model_find_weight(m, VELRI_WEIGHT_ROPE_COS) != nullptr) ||
        (velri_rt_model_find_weight(m, VELRI_WEIGHT_ROPE_SIN) != nullptr);
    const bool rope_freq_mode = m->arch_ops->policy->has_auto_rope && !has_custom_rope;
    prog->auto_rope_freq_mode = rope_freq_mode;

    const velri_model_params mp = {
        .vocab_size = d->vocab_size,
        .max_position_embeddings = d->max_position_embeddings,
        .hidden_size = d->hidden_size,
        .num_hidden_layers = d->num_hidden_layers,
        .num_attention_heads = d->num_attention_heads,
        .num_key_value_heads = d->num_key_value_heads,
        .head_dim = d->head_dim,
        .intermediate_size = d->intermediate_size,
        .sliding_window = d->sliding_window,
        .norm_eps = d->norm_eps,
        .hidden_act = m->vl_act,
        .tie_word_embeddings = d->tie_word_embeddings,
        .dtype = m->vl_dtype,
        .rope_theta = d->rope_theta,
        .rope_local_theta = d->rope_local_theta,
        .rotary_dim = d->rotary_dim,
        .rope_mode = m->vl_rope,
        .rope_freq_mode = rope_freq_mode,
        .qkv_bias = d->qkv_bias,
        .o_bias = d->o_bias,
        .mlp_bias = d->mlp_bias,
        .fused_qkv = d->fused_qkv,
        .qk_norm = d->qk_norm,
        .rms_unit_offset = d->rms_unit_offset,
        .post_layer_norms = d->post_layer_norms,
        .embed_scale = d->embed_scale,
        .mlp_clamp = d->mlp_clamp,
        .query_pre_attn_scalar = d->query_pre_attn_scalar,
        .sliding_window_pattern = d->sliding_window_pattern,
        .max_seq_len = max_seq_len,
        .max_ctx = prog->max_ctx,
        .kv_cache_capacity = kv_cache_capacity,
        .kv_ring_step_tokens = prog->prefill_chunk_size,
        .full_seq_logits = full_seq_logits,
        .latent_kv = latent_kv,
        .f16_kv = (prog->cfg.kv_k_bits == 16U) || (prog->cfg.kv_k_bits == 0U && !latent_kv),
        .desc = d,
    };

    const char *phase = is_prefill ? "prefill" : "decode";
    st = m->arch_ops->build_graph(b, &mp);
    velri_mb_destroy(b);
    if (st != VELRI_OK) {
        if (ad.err_msg[0] != '\0') {
            velri_rt_ctx_set_error(prog->ctx, "program_prepare: %s", ad.err_msg);
        } else {
            velri_rt_ctx_set_error(prog->ctx, "program_prepare: failed building %s graph (%s)",
                                   phase, velri_rc_str(velri_rt_rc_from_vl(st)));
        }
        velri_graph_destroy(g);
        return velri_rt_rc_from_vl(st);
    }
    if ((out_manifest->token_ids_in == VELRI_INVALID_ID && out_manifest->num_disk_inputs == 0U) ||
        out_manifest->logits_out == VELRI_INVALID_ID) {
        velri_rt_ctx_set_error(prog->ctx,
                               "program_prepare: graph missing token_ids input or logits output");
        velri_graph_destroy(g);
        return VELRI_RC_ERR_INVALID;
    }

    *out_graph = g;
    if (out_distinct_compute) {
        *out_distinct_compute = ad.distinct_compute;
    }
    if (out_prefill_xfer_host_weight) {
        *out_prefill_xfer_host_weight = ad.prefill_transfers_host_weight;
    }
    return VELRI_RC_OK;
}

static velri_rc build_program_graph(velri_program *prog, bool is_prefill, uint32_t max_seq_len,
                                    bool latent_kv, velri_manifest *out_manifest,
                                    velri_graph **out_graph, bool *out_distinct_compute,
                                    bool *out_prefill_xfer_host_weight) {
    return build_program_graph_ex(prog, is_prefill, max_seq_len, 0U, false, latent_kv,
                                  out_manifest, out_graph, out_distinct_compute,
                                  out_prefill_xfer_host_weight);
}

static velri_rc compile_program_plan(velri_program *prog, velri_graph *g, const char *phase,
                                     bool allow_host_fb, bool pack_weights, bool force_dry_run,
                                     velri_plan *share_weights_from, velri_plan **out_plan) {
    velri_plan_options popts = {
        .allow_host_fallback = allow_host_fb,
        .share_weights_from = share_weights_from,
    };
    uint32_t plan_flags = 0U;
    if (pack_weights && !share_weights_from && prog->model->desc.weight_type == VELRI_TYPE_W8A8) {
        plan_flags |= VELRI_PLAN_PACK_WEIGHTS;
    }
    if (prog->dry_run || force_dry_run) {
        plan_flags |= VELRI_PLAN_DRY_RUN;
    }
    velri_status st = velri_plan_prepare_ex(prog->ctx->vl_ctx, g, &popts, plan_flags, out_plan);
    if (st != VELRI_OK) {
        velri_rt_ctx_set_error(prog->ctx, "program_prepare: %s plan preparation failed (%s)", phase,
                               velri_rc_str(velri_rt_rc_from_vl(st)));
        return velri_rt_rc_from_vl(st);
    }
    return VELRI_RC_OK;
}

static velri_rc prepare_program_plans(velri_program *prog, bool latent_kv, bool allow_host_fb) {
    /* Build the chunk-sized graph once. Whenever `max_ctx > 1` and either placement uses distinct
     * prefill compute OR `prefill_chunk_size > 1`, also compile a dedicated `max_t = 1` decode
     * plan sharing weights and session state so backends can lower `T = 1` decode-only fused
     * regions (`RMS_QKV`, `RMS_GATED_GEMV`, `STREAM_MIX`, `RECURRENT_GATE`, `LINEAR_RESIDUAL`)
     * with tight decode scratch. */
    bool can_prefill = prog->max_ctx > 1U;
    bool distinct_compute = false;
    bool prefill_xfer_host_weight = false;
    velri_graph *chunk_graph = nullptr;
    velri_rc rc = build_program_graph(prog, can_prefill, prog->prefill_chunk_size, latent_kv,
                                      &prog->decode_manifest, &chunk_graph, &distinct_compute,
                                      &prefill_xfer_host_weight);
    if (rc != VELRI_RC_OK) {
        return rc;
    }
    prog->has_distinct_prefill = can_prefill && distinct_compute;
    const bool split_decode_prefill =
        can_prefill && (distinct_compute || prog->prefill_chunk_size > 1U);
    if (split_decode_prefill) {
        prog->prefill_manifest = prog->decode_manifest;
        velri_manifest_init(&prog->decode_manifest);
        velri_graph *decode_graph = nullptr;
        rc = build_program_graph(prog, false, 1U, latent_kv, &prog->decode_manifest,
                                 &decode_graph, nullptr, nullptr);
        /* Decide upfront whether host W8A8 weights can be packed: if prefill transfers any
         * host-stored weight off-host, keep host weights raw so both plans share one layout
         * without a wasted compile-fail-retry round. */
        bool allow_pack = !prefill_xfer_host_weight;
        if (rc == VELRI_RC_OK) {
            rc = compile_program_plan(prog, decode_graph, "decode", allow_host_fb, allow_pack,
                                      false, nullptr, &prog->decode_plan);
        }
        if (rc == VELRI_RC_OK) {
            rc = compile_program_plan(prog, chunk_graph, "prefill", allow_host_fb, false, false,
                                      prog->decode_plan, &prog->prefill_plan);
        }
        velri_graph_destroy(decode_graph);
    } else {
        rc = compile_program_plan(prog, chunk_graph, "decode", allow_host_fb, true, false, nullptr,
                                  &prog->decode_plan);
    }
    velri_graph_destroy(chunk_graph);
    return rc;
}

velri_rc velri_rt_program_build_batch_plan(velri_program *prog, uint32_t max_batch_tokens,
                                           uint32_t kv_cache_capacity, bool force_dry_run,
                                           velri_manifest *out_manifest, velri_plan **out_plan) {
    if (!prog || !out_manifest || !out_plan || max_batch_tokens == 0U || kv_cache_capacity == 0U) {
        return VELRI_RC_ERR_INVALID;
    }
    *out_plan = nullptr;
    velri_manifest_init(out_manifest);
    velri_graph *g = nullptr;
    velri_rc rc = build_program_graph_ex(prog, false, max_batch_tokens, kv_cache_capacity, true,
                                         prog->latent_kv, out_manifest, &g, nullptr, nullptr);
    if (rc != VELRI_RC_OK) {
        velri_manifest_destroy(out_manifest);
        return rc;
    }
    rc = compile_program_plan(prog, g, "batch", prog->allow_host_fallback, false, force_dry_run,
                              prog->decode_plan, out_plan);
    velri_graph_destroy(g);
    if (rc != VELRI_RC_OK) {
        velri_manifest_destroy(out_manifest);
    }
    return rc;
}

/* ---- Weight Binding & Auto-RoPE Synthesis ---- */

static velri_rc ensure_auto_rope_pair(velri_program *prog, bool is_local) {
    float **pcos = is_local ? &prog->auto_rope_local_cos : &prog->auto_rope_cos;
    float **psin = is_local ? &prog->auto_rope_local_sin : &prog->auto_rope_sin;
    size_t *pbytes = is_local ? &prog->auto_rope_local_bytes : &prog->auto_rope_bytes;
    size_t *psbytes = is_local ? &prog->auto_rope_local_sin_bytes : &prog->auto_rope_sin_bytes;
    if (*pcos && *psin) {
        return VELRI_RC_OK;
    }
    uint32_t half = prog->model->desc.rotary_dim / 2U;
    if (half == 0U) {
        velri_rt_ctx_set_error(prog->ctx, "program_prepare: invalid RoPE rotary_dim");
        return VELRI_RC_ERR_INVALID;
    }
    const velri_model_desc *md = &prog->model->desc;
    const float use_theta = (is_local && md->rope_local_theta > 0.0f) ? md->rope_local_theta
                                                                       : md->rope_theta;
    const velri_rope_scaling_cfg rsc = {
        .type = is_local ? 0U : (uint32_t)md->rope_scaling_type,
        .factor = md->rope_scaling_factor,
        .low_freq_factor = md->rope_low_freq_factor,
        .high_freq_factor = md->rope_high_freq_factor,
        .original_max_pos = md->rope_original_max_pos,
        .yarn_beta_fast = md->rope_yarn_beta_fast,
        .yarn_beta_slow = md->rope_yarn_beta_slow,
        .yarn_mscale = md->rope_yarn_mscale,
    };

    if (prog->auto_rope_freq_mode) {
        size_t cbytes = 2U * (size_t)half * sizeof(float);
        size_t sbytes = 2U * sizeof(float);
        float *c = (float *)velri_os_aligned_alloc(64U, cbytes);
        float *s = (float *)velri_os_aligned_alloc(64U, sbytes);
        if (!c || !s) {
            velri_os_aligned_free(c);
            velri_os_aligned_free(s);
            velri_rt_ctx_set_error(prog->ctx, "program_prepare: out of memory allocating RoPE freqs");
            return VELRI_RC_ERR_NOMEM;
        }
        velri_status st = velri_fill_rope_freqs_ex(c, s, prog->max_ctx, md->rotary_dim, use_theta,
                                                   is_local ? nullptr : &rsc, 0U);
        if (st != VELRI_OK) {
            velri_os_aligned_free(c);
            velri_os_aligned_free(s);
            velri_rt_ctx_set_error(prog->ctx, "program_prepare: failed generating RoPE freqs");
            return velri_rt_rc_from_vl(st);
        }
        *pcos = c;
        *psin = s;
        *pbytes = cbytes;
        *psbytes = sbytes;
        return VELRI_RC_OK;
    }

    if ((size_t)prog->max_ctx > SIZE_MAX / (size_t)half) {
        velri_rt_ctx_set_error(prog->ctx, "program_prepare: RoPE table size overflow");
        return VELRI_RC_ERR_OVERFLOW;
    }
    size_t elems = (size_t)prog->max_ctx * (size_t)half;
    if (elems > SIZE_MAX / sizeof(float)) {
        velri_rt_ctx_set_error(prog->ctx, "program_prepare: RoPE table byte size overflow");
        return VELRI_RC_ERR_OVERFLOW;
    }
    size_t bytes = elems * sizeof(float);
    float *c = (float *)velri_os_aligned_alloc(64U, bytes);
    float *s = (float *)velri_os_aligned_alloc(64U, bytes);
    if (!c || !s) {
        velri_os_aligned_free(c);
        velri_os_aligned_free(s);
        velri_rt_ctx_set_error(prog->ctx,
                               "program_prepare: out of memory allocating auto RoPE tables");
        return VELRI_RC_ERR_NOMEM;
    }
    velri_status st = velri_fill_rope_tables_ex(c, s, prog->max_ctx, md->rotary_dim, use_theta,
                                                is_local ? nullptr : &rsc);
    if (st != VELRI_OK) {
        velri_os_aligned_free(c);
        velri_os_aligned_free(s);
        velri_rt_ctx_set_error(prog->ctx, "program_prepare: failed generating RoPE tables");
        return velri_rt_rc_from_vl(st);
    }
    *pcos = c;
    *psin = s;
    *pbytes = bytes;
    *psbytes = bytes;
    return VELRI_RC_OK;
}

static velri_rc ensure_auto_rope_shifted_pair(velri_program *prog) {
    if (prog->auto_rope_shifted_cos && prog->auto_rope_shifted_sin) {
        return VELRI_RC_OK;
    }
    velri_rc rc = ensure_auto_rope_pair(prog, false);
    if (rc != VELRI_RC_OK) {
        return rc;
    }
    const uint32_t half = prog->model->desc.rotary_dim / 2U;
    const uint32_t comp = prog->model->desc.indexer_compress_ratio;
    const uint32_t shift = (comp > 1U) ? (comp - 1U) : 0U;
    if (prog->auto_rope_freq_mode) {
        const size_t cbytes = prog->auto_rope_bytes;
        const size_t sbytes = prog->auto_rope_sin_bytes;
        float *sc = (float *)velri_os_aligned_alloc(64U, cbytes);
        float *ss = (float *)velri_os_aligned_alloc(64U, sbytes);
        if (!sc || !ss) {
            velri_os_aligned_free(sc);
            velri_os_aligned_free(ss);
            velri_rt_ctx_set_error(prog->ctx, "program_prepare: out of memory allocating shifted RoPE");
            return VELRI_RC_ERR_NOMEM;
        }
        memcpy(sc, prog->auto_rope_cos, cbytes);
        ss[0] = prog->auto_rope_sin[0];
        ss[1] = (float)shift;
        prog->auto_rope_shifted_cos = sc;
        prog->auto_rope_shifted_sin = ss;
        prog->auto_rope_shifted_bytes = cbytes;
        prog->auto_rope_shifted_sin_bytes = sbytes;
        return VELRI_RC_OK;
    }
    const size_t bytes = prog->auto_rope_bytes;
    float *sc = (float *)velri_os_aligned_alloc(64U, bytes);
    float *ss = (float *)velri_os_aligned_alloc(64U, bytes);
    if (!sc || !ss) {
        velri_os_aligned_free(sc);
        velri_os_aligned_free(ss);
        velri_rt_ctx_set_error(prog->ctx, "program_prepare: out of memory allocating shifted RoPE");
        return VELRI_RC_ERR_NOMEM;
    }
    for (uint32_t p = 0U; p < prog->max_ctx; ++p) {
        uint32_t src_p = (p >= shift) ? (p - shift) : 0U;
        memcpy(sc + (size_t)p * (size_t)half, prog->auto_rope_cos + (size_t)src_p * (size_t)half,
               (size_t)half * sizeof(float));
        memcpy(ss + (size_t)p * (size_t)half, prog->auto_rope_sin + (size_t)src_p * (size_t)half,
               (size_t)half * sizeof(float));
    }
    prog->auto_rope_shifted_cos = sc;
    prog->auto_rope_shifted_sin = ss;
    prog->auto_rope_shifted_bytes = bytes;
    prog->auto_rope_shifted_sin_bytes = bytes;
    return VELRI_RC_OK;
}

static velri_rc ensure_auto_qsa_mean_w(velri_program *prog) {
    if (prog->auto_qsa_mean_w) {
        return VELRI_RC_OK;
    }
    const uint32_t idx_d = prog->model->desc.indexer_head_dim;
    const uint32_t comp = prog->model->desc.indexer_compress_ratio;
    if (idx_d == 0U || comp == 0U || (size_t)idx_d > SIZE_MAX / (size_t)comp) {
        return VELRI_RC_ERR_INVALID;
    }
    size_t elems = (size_t)idx_d * (size_t)comp;
    if (elems > SIZE_MAX / sizeof(float)) {
        return VELRI_RC_ERR_OVERFLOW;
    }
    size_t bytes = elems * sizeof(float);
    float *w = (float *)velri_os_aligned_alloc(64U, bytes);
    if (!w) {
        velri_rt_ctx_set_error(prog->ctx, "program_prepare: out of memory allocating QSA mean kernel");
        return VELRI_RC_ERR_NOMEM;
    }
    const float inv_c = 1.0f / (float)comp;
    for (size_t i = 0U; i < elems; ++i) {
        w[i] = inv_c;
    }
    prog->auto_qsa_mean_w = w;
    prog->auto_qsa_mean_bytes = bytes;
    return VELRI_RC_OK;
}

static bool push_owned_host_weight(velri_program *prog, void *ptr) {
    if (prog->num_owned_host_weights == prog->cap_owned_host_weights) {
        if (prog->cap_owned_host_weights > UINT32_MAX / 2U) {
            return false;
        }
        uint32_t nc = prog->cap_owned_host_weights ? prog->cap_owned_host_weights * 2U : 64U;
        void **np = (void **)realloc(prog->owned_host_weights, (size_t)nc * sizeof(void *));
        if (!np) {
            return false;
        }
        prog->owned_host_weights = np;
        prog->cap_owned_host_weights = nc;
    }
    prog->owned_host_weights[prog->num_owned_host_weights++] = ptr;
    return true;
}

typedef struct {
    uint32_t manifest_idx;
    uint32_t file_shard;
    uint64_t file_offset;
    bool from_container;
    bool host_direct_cand;
} weight_bind_item;

static int compare_weight_bind_items(const void *pa, const void *pb) {
    const weight_bind_item *a = (const weight_bind_item *)pa;
    const weight_bind_item *b = (const weight_bind_item *)pb;
    if (a->from_container != b->from_container) {
        return a->from_container ? -1 : 1;
    }
    if (a->from_container) {
        if (a->file_shard != b->file_shard) {
            return (a->file_shard < b->file_shard) ? -1 : 1;
        }
        if (a->file_offset != b->file_offset) {
            return (a->file_offset < b->file_offset) ? -1 : 1;
        }
    }
    if (a->manifest_idx != b->manifest_idx) {
        return (a->manifest_idx < b->manifest_idx) ? -1 : 1;
    }
    return 0;
}

typedef enum {
    WCONV_NONE = 0,
    WCONV_F16_TO_F32,
    WCONV_BF16_TO_F32,
    WCONV_F32_TO_F16,
    WCONV_F32_TO_BF16,
    WCONV_F16_TO_BF16,
    WCONV_BF16_TO_F16
} weight_conv_kind;

enum { PROGRAM_CONV_CHUNK_BYTES = 4U * 1024U * 1024U };

static size_t weight_conv_src_elem_bytes(weight_conv_kind conv) {
    return (conv == WCONV_F32_TO_F16 || conv == WCONV_F32_TO_BF16) ? 4U : 2U;
}

static size_t weight_conv_dst_elem_bytes(weight_conv_kind conv) {
    return (conv == WCONV_F16_TO_F32 || conv == WCONV_BF16_TO_F32) ? 4U : 2U;
}

static void apply_weight_conv(weight_conv_kind conv, const void *src, void *dst, size_t elems) {
    switch (conv) {
    case WCONV_F16_TO_F32:
        velri_rt_convert_f16_to_f32((const uint16_t *)src, (float *)dst, elems);
        break;
    case WCONV_BF16_TO_F32:
        velri_rt_convert_bf16_to_f32((const uint16_t *)src, (float *)dst, elems);
        break;
    case WCONV_F32_TO_F16:
        velri_rt_convert_f32_to_f16((const float *)src, (uint16_t *)dst, elems);
        break;
    case WCONV_F32_TO_BF16:
        velri_rt_convert_f32_to_bf16((const float *)src, (uint16_t *)dst, elems);
        break;
    case WCONV_F16_TO_BF16:
        velri_rt_convert_f16_to_bf16((const uint16_t *)src, (uint16_t *)dst, elems);
        break;
    case WCONV_BF16_TO_F16:
        velri_rt_convert_bf16_to_f16((const uint16_t *)src, (uint16_t *)dst, elems);
        break;
    case WCONV_NONE:
    default:
        break;
    }
}

static bool weight_classify_conv(const velri_manifest_entry *e, const velri_rt_weight_entry *mw,
                                 weight_conv_kind *out_conv, size_t *out_target_bytes) {
    *out_conv = WCONV_NONE;
    *out_target_bytes = mw ? mw->byte_size : 0U;
    if (!e || !mw) {
        return true;
    }
    weight_conv_kind conv = WCONV_NONE;
    if (mw->from_container) {
        if (e->dtype == VELRI_DTYPE_F32 && mw->raw_dtype == VELRI_FMT_DTYPE_F16) {
            conv = WCONV_F16_TO_F32;
        } else if (e->dtype == VELRI_DTYPE_F32 && mw->raw_dtype == VELRI_FMT_DTYPE_BF16) {
            conv = WCONV_BF16_TO_F32;
        } else if (e->dtype == VELRI_DTYPE_F16 && mw->raw_dtype == VELRI_FMT_DTYPE_F32) {
            conv = WCONV_F32_TO_F16;
        } else if (e->dtype == VELRI_DTYPE_BF16 && mw->raw_dtype == VELRI_FMT_DTYPE_F32) {
            conv = WCONV_F32_TO_BF16;
        } else if (e->dtype == VELRI_DTYPE_BF16 && mw->raw_dtype == VELRI_FMT_DTYPE_F16) {
            conv = WCONV_F16_TO_BF16;
        } else if (e->dtype == VELRI_DTYPE_F16 && mw->raw_dtype == VELRI_FMT_DTYPE_BF16) {
            conv = WCONV_BF16_TO_F16;
        }
    } else {
        /* Synthetic F16/BF16 models bind untyped host buffers; distinguish exact match vs
         * upcast/downcast by element byte count. */
        size_t elems = 1U;
        for (uint32_t d = 0U; d < e->rank; ++d) {
            if (e->dims[d] == 0U || elems > SIZE_MAX / e->dims[d]) {
                return true;
            }
            elems *= e->dims[d];
        }
        size_t want_eb = velri_dtype_bytes(e->dtype);
        if (want_eb > 0U && elems <= SIZE_MAX / want_eb && mw->byte_size != elems * want_eb) {
            if (e->dtype == VELRI_DTYPE_F32 && elems <= SIZE_MAX / 2U &&
                mw->byte_size == elems * 2U) {
                if (mw->raw_dtype == VELRI_FMT_DTYPE_F16) conv = WCONV_F16_TO_F32;
                else if (mw->raw_dtype == VELRI_FMT_DTYPE_BF16) conv = WCONV_BF16_TO_F32;
            } else if ((e->dtype == VELRI_DTYPE_F16 || e->dtype == VELRI_DTYPE_BF16) &&
                       elems <= SIZE_MAX / 4U && mw->byte_size == elems * 4U) {
                conv = (e->dtype == VELRI_DTYPE_F16) ? WCONV_F32_TO_F16 : WCONV_F32_TO_BF16;
            }
        }
    }
    if (conv == WCONV_NONE) {
        return true;
    }
    size_t src_eb = weight_conv_src_elem_bytes(conv);
    size_t dst_eb = weight_conv_dst_elem_bytes(conv);
    if (mw->byte_size == 0U || (mw->byte_size % src_eb) != 0U) {
        return false;
    }
    size_t elems = mw->byte_size / src_eb;
    if (elems > SIZE_MAX / dst_eb) {
        return false;
    }
    *out_conv = conv;
    *out_target_bytes = elems * dst_eb;
    return true;
}

typedef struct {
    const velri_format_vtable *fmt_vt;
    void *fmt_stream;
    const char *lookup;
    const void *mmap_src;
    size_t mmap_src_bytes;
    weight_conv_kind conv;
    uint8_t **tmp_conv;
    size_t *tmp_conv_cap;
    velri_weight_write_fn write_chunk;
    void *write_ctx;
    velri_status write_status;
    velri_rc stream_rc;
    velri_prepare_progress_fn progress_cb;
    void *progress_ctx;
    uint64_t *bytes_done;
    uint64_t bytes_total;
    uint32_t tensors_done;
    uint32_t tensors_total;
} program_weight_stream_ctx;

static bool ensure_tmp_conv(uint8_t **buf, size_t *cap, size_t need) {
    if (need <= *cap) return true;
    velri_os_aligned_free(*buf);
    *buf = (uint8_t *)velri_os_aligned_alloc(64U, need);
    if (!*buf) {
        *cap = 0U;
        return false;
    }
    *cap = need;
    return true;
}

static void report_weight_progress(program_weight_stream_ctx *sc, size_t delta_bytes) {
    if (!sc->bytes_done) return;
    *sc->bytes_done += (uint64_t)delta_bytes;
    if (sc->progress_cb) {
        sc->progress_cb(sc->progress_ctx, VELRI_PREPARE_STAGE_WEIGHTS, *sc->bytes_done,
                        sc->bytes_total, sc->tensors_done, sc->tensors_total);
    }
}

static velri_rc program_weight_chunk_cb(void *raw_ctx, size_t src_offset, const void *data,
                                        size_t bytes) {
    program_weight_stream_ctx *sc = (program_weight_stream_ctx *)raw_ctx;
    if (bytes == 0U) return VELRI_RC_OK;
    if (sc->conv == WCONV_NONE) {
        velri_status wst = sc->write_chunk(sc->write_ctx, src_offset, data, bytes);
        if (wst != VELRI_OK) {
            sc->write_status = wst;
            return velri_rt_rc_from_vl(wst);
        }
        report_weight_progress(sc, bytes);
        return VELRI_RC_OK;
    }

    size_t src_eb = weight_conv_src_elem_bytes(sc->conv);
    size_t dst_eb = weight_conv_dst_elem_bytes(sc->conv);
    if ((src_offset % src_eb) != 0U || (bytes % src_eb) != 0U ||
        ((uintptr_t)data % src_eb) != 0U) {
        sc->write_status = VELRI_ERR_INVALID;
        return VELRI_RC_ERR_INVALID;
    }
    size_t src_elem_off = src_offset / src_eb;
    size_t total_elems = bytes / src_eb;
    if (src_elem_off > SIZE_MAX / dst_eb || total_elems > (SIZE_MAX / dst_eb) - src_elem_off) {
        sc->write_status = VELRI_ERR_OVERFLOW;
        return VELRI_RC_ERR_OVERFLOW;
    }

    size_t max_chunk_elems = PROGRAM_CONV_CHUNK_BYTES / dst_eb;
    size_t alloc_bytes = (total_elems < max_chunk_elems ? total_elems : max_chunk_elems) * dst_eb;
    if (!ensure_tmp_conv(sc->tmp_conv, sc->tmp_conv_cap, alloc_bytes)) {
        sc->write_status = VELRI_ERR_NOMEM;
        return VELRI_RC_ERR_NOMEM;
    }

    const uint8_t *src_bytes = (const uint8_t *)data;
    size_t done_elems = 0U;
    while (done_elems < total_elems) {
        size_t chunk_elems = total_elems - done_elems;
        if (chunk_elems > max_chunk_elems) chunk_elems = max_chunk_elems;
        size_t out_bytes = chunk_elems * dst_eb;
        size_t out_offset = (src_elem_off + done_elems) * dst_eb;
        apply_weight_conv(sc->conv, src_bytes + done_elems * src_eb, *sc->tmp_conv, chunk_elems);
        velri_status wst = sc->write_chunk(sc->write_ctx, out_offset, *sc->tmp_conv, out_bytes);
        if (wst != VELRI_OK) {
            sc->write_status = wst;
            return velri_rt_rc_from_vl(wst);
        }
        report_weight_progress(sc, out_bytes);
        done_elems += chunk_elems;
    }
    return VELRI_RC_OK;
}

static velri_status program_weight_stream_cb(void *raw_ctx, size_t total_bytes,
                                             velri_weight_write_fn write_chunk, void *write_ctx) {
    (void)total_bytes;
    program_weight_stream_ctx *sc = (program_weight_stream_ctx *)raw_ctx;
    sc->write_chunk = write_chunk;
    sc->write_ctx = write_ctx;
    sc->write_status = VELRI_OK;
    if (sc->mmap_src) {
        sc->stream_rc = program_weight_chunk_cb(sc, 0U, sc->mmap_src, sc->mmap_src_bytes);
    } else {
        sc->stream_rc =
            sc->fmt_vt->stream_tensor(sc->fmt_stream, sc->lookup, program_weight_chunk_cb, sc);
    }
    if (sc->stream_rc != VELRI_RC_OK) {
        if (sc->write_status != VELRI_OK) return sc->write_status;
        return (sc->stream_rc == VELRI_RC_ERR_NOT_FOUND) ? VELRI_ERR_UNSUPPORTED : VELRI_ERR_EXEC;
    }
    return VELRI_OK;
}

typedef struct {
    uint8_t *dst;
    size_t dst_bytes;
    size_t written;
} program_host_stream_ctx;

static velri_rc program_host_stream_chunk_cb(void *raw_ctx, size_t dst_offset, const void *data,
                                             size_t bytes) {
    program_host_stream_ctx *hc = (program_host_stream_ctx *)raw_ctx;
    if (dst_offset > hc->dst_bytes || bytes > hc->dst_bytes - dst_offset ||
        bytes > hc->dst_bytes - hc->written) {
        return VELRI_RC_ERR_INVALID;
    }
    if (bytes > 0U) {
        memcpy(hc->dst + dst_offset, data, bytes);
        hc->written += bytes;
    }
    return VELRI_RC_OK;
}

typedef struct {
    const int8_t *src_i8;
    const float *scales;
    size_t rows;
    size_t cols;
    uint8_t **tmp_conv;
    size_t *tmp_conv_cap;
    velri_prepare_progress_fn progress_cb;
    void *progress_ctx;
    uint64_t *bytes_done;
    uint64_t bytes_total;
    uint32_t tensors_done;
    uint32_t tensors_total;
} program_aux_i8_stream_ctx;

static void dequant_aux_i8_rows(const int8_t *src_i8, const float *scales, float *dst_f32,
                                size_t row_start, size_t num_rows, size_t cols) {
    for (size_t r = 0U; r < num_rows; ++r) {
        const float sc = scales[row_start + r];
        const int8_t *sr = src_i8 + (row_start + r) * cols;
        float *dr = dst_f32 + r * cols;
        for (size_t c = 0U; c < cols; ++c) {
            dr[c] = (float)sr[c] * sc;
        }
    }
}

static velri_status program_aux_i8_stream_cb(void *raw_ctx, size_t total_bytes,
                                             velri_weight_write_fn write_chunk, void *write_ctx) {
    (void)total_bytes;
    program_aux_i8_stream_ctx *sc = (program_aux_i8_stream_ctx *)raw_ctx;
    const size_t row_bytes = sc->cols * sizeof(float);
    if (row_bytes == 0U) {
        return VELRI_ERR_INVALID;
    }
    size_t max_chunk_rows = PROGRAM_CONV_CHUNK_BYTES / row_bytes;
    if (max_chunk_rows == 0U) {
        max_chunk_rows = 1U;
    }
    size_t alloc_rows = (sc->rows < max_chunk_rows) ? sc->rows : max_chunk_rows;
    if (!ensure_tmp_conv(sc->tmp_conv, sc->tmp_conv_cap, alloc_rows * row_bytes)) {
        return VELRI_ERR_NOMEM;
    }
    float *dst_f32 = (float *)(*sc->tmp_conv);
    size_t done_rows = 0U;
    while (done_rows < sc->rows) {
        size_t chunk_rows = sc->rows - done_rows;
        if (chunk_rows > max_chunk_rows) {
            chunk_rows = max_chunk_rows;
        }
        dequant_aux_i8_rows(sc->src_i8, sc->scales, dst_f32, done_rows, chunk_rows, sc->cols);
        size_t out_offset = done_rows * row_bytes;
        size_t out_bytes = chunk_rows * row_bytes;
        velri_status wst = write_chunk(write_ctx, out_offset, dst_f32, out_bytes);
        if (wst != VELRI_OK) {
            return wst;
        }
        if (sc->bytes_done) {
            *sc->bytes_done += (uint64_t)out_bytes;
            if (sc->progress_cb) {
                sc->progress_cb(sc->progress_ctx, VELRI_PREPARE_STAGE_WEIGHTS, *sc->bytes_done,
                                sc->bytes_total, sc->tensors_done, sc->tensors_total);
            }
        }
        done_rows += chunk_rows;
    }
    return VELRI_OK;
}

static void queue_evict_host_pages(const velri_model *model, const uint32_t *direct_host_refs,
                                   const velri_rt_weight_entry *w, const uint8_t **evict_base,
                                   size_t *evict_len, size_t evict_stream_bytes,
                                   size_t evict_folio_align) {
    if (!model || !w || !w->from_container || !model->format_vt ||
        !model->format_vt->release_host_pages) {
        return;
    }
    size_t w_idx = (size_t)(w - model->weights);
    if (direct_host_refs && direct_host_refs[w_idx] > 0U) {
        return;
    }
    const uint8_t *wptr = (const uint8_t *)w->host_ptr;
    size_t wbytes = w->byte_size;
    if (*evict_base && wptr == *evict_base + *evict_len) {
        *evict_len += wbytes;
    } else {
        if (*evict_base && *evict_len > 0U) {
            model->format_vt->release_host_pages(model->format_reader, *evict_base, *evict_len);
        }
        *evict_base = wptr;
        *evict_len = wbytes;
    }
    if (*evict_len >= evict_stream_bytes) {
        /* Flush a folio-aligned prefix so the tail merges seamlessly with the next contiguous
         * tensor without stranding a 2 MiB boundary folio. */
        uintptr_t end_addr = (uintptr_t)(*evict_base + *evict_len);
        uintptr_t flush_end = end_addr & ~(uintptr_t)(evict_folio_align - 1U);
        if (flush_end > (uintptr_t)(*evict_base)) {
            size_t flen = (size_t)(flush_end - (uintptr_t)(*evict_base));
            model->format_vt->release_host_pages(model->format_reader, *evict_base, flen);
            *evict_base += flen;
            *evict_len -= flen;
        }
    }
}

static bool placement_has_offhost_store(const velri_program *prog) {
    velri_device_caps caps;
    if (velri_context_device_caps(prog->ctx->vl_ctx, prog->placement.default_store_dev, &caps) ==
            VELRI_OK &&
        !caps.is_host_memory) {
        return true;
    }
    for (uint32_t i = 0U; i < prog->cfg.num_rules; ++i) {
        if (prog->cfg.rules[i].store.kind == VELRI_LOC_VRAM) {
            return true;
        }
    }
    return false;
}

static bool manifest_entry_byte_size(const velri_manifest_entry *e, size_t *out_bytes) {
    if (!e || !out_bytes || e->rank == 0U) {
        return false;
    }
    size_t elem_sz = velri_dtype_bytes(e->dtype);
    if (elem_sz == 0U) {
        return false;
    }
    size_t elems = 1U;
    for (uint32_t d = 0U; d < e->rank; ++d) {
        if (e->dims[d] == 0U || elems > SIZE_MAX / e->dims[d]) {
            return false;
        }
        elems *= e->dims[d];
    }
    if (elems > SIZE_MAX / elem_sz) {
        return false;
    }
    *out_bytes = elems * elem_sz;
    return true;
}

static bool is_auto_rope_weight_name(const char *name) {
    return name != nullptr &&
           (strcmp(name, VELRI_WEIGHT_ROPE_COS) == 0 ||
            strcmp(name, VELRI_WEIGHT_ROPE_SIN) == 0 ||
            strcmp(name, VELRI_WEIGHT_ROPE_LOCAL_COS) == 0 ||
            strcmp(name, VELRI_WEIGHT_ROPE_LOCAL_SIN) == 0 ||
            strcmp(name, VELRI_WEIGHT_ROPE_SHIFTED_COS) == 0 ||
            strcmp(name, VELRI_WEIGHT_ROPE_SHIFTED_SIN) == 0 ||
            strcmp(name, VELRI_WEIGHT_QSA_MEAN_W) == 0);
}

static const velri_rt_weight_entry *find_aux_i8_scale_weight(const velri_model *model,
                                                             const velri_manifest_entry *e,
                                                             const velri_rt_weight_entry *mw,
                                                             const char *lookup) {
    if (!model || !e || !mw || !lookup || e->dtype != VELRI_DTYPE_F32 ||
        mw->raw_dtype != VELRI_FMT_DTYPE_I8 || e->rank != 2U || e->dims[0] == 0U ||
        e->dims[1] == 0U || e->dims[0] > SIZE_MAX / e->dims[1] ||
        mw->byte_size != e->dims[0] * e->dims[1]) {
        return nullptr;
    }
    char sname[VELRI_MANIFEST_NAME_MAX];
    int n = snprintf(sname, sizeof(sname), "%s_scale", lookup);
    if (n <= 0 || (size_t)n >= sizeof(sname)) {
        return nullptr;
    }
    const velri_rt_weight_entry *sw = velri_rt_model_find_weight(model, sname);
    if (!sw || sw->raw_dtype != VELRI_FMT_DTYPE_F32 ||
        sw->byte_size != e->dims[0] * sizeof(float)) {
        return nullptr;
    }
    return sw;
}

static velri_rc bind_program_weights(velri_program *prog, void *early_stream,
                                     velri_prepare_progress_fn progress_cb, void *progress_ctx,
                                     uint64_t *out_total_bytes) {
    if (out_total_bytes) {
        *out_total_bytes = 0ULL;
    }
    velri_rc rc = VELRI_RC_OK;
    uint8_t *tmp_conv = nullptr;
    size_t tmp_conv_cap = 0U;
    void *fmt_stream = early_stream;
    weight_bind_item *order = nullptr;
    uint32_t *direct_host_refs = nullptr;

    bool has_auto_rope = prog->model->arch_ops->policy->has_auto_rope;
    if (has_auto_rope) {
        bool has_cos = (velri_rt_model_find_weight(prog->model, VELRI_WEIGHT_ROPE_COS) != nullptr);
        bool has_sin = (velri_rt_model_find_weight(prog->model, VELRI_WEIGHT_ROPE_SIN) != nullptr);
        if (has_cos != has_sin) {
            velri_rt_ctx_set_error(
                prog->ctx,
                "program_prepare: must bind both '%s' and '%s' (or omit both for auto-generation)",
                VELRI_WEIGHT_ROPE_COS, VELRI_WEIGHT_ROPE_SIN);
            rc = VELRI_RC_ERR_INVALID;
            goto out;
        }
    }
    bool auto_rope_on_host = false;
    bool any_host_direct_mmap = false;
    bool any_offhost_container = false;
    uint64_t total_weight_bytes = 0ULL;
    uint64_t bytes_done = 0ULL;
    uint32_t tensors_done = 0U;
    /* Coalesce contiguous off-host or host-converted container weight ranges before evicting OS
     * page cache so Linux large folios (up to 2 MiB) straddling neighboring tensors are fully
     * reclaimed, while streaming eviction every 64 MiB caps peak page cache on huge models. */
    const size_t evict_stream_bytes = 64U * 1024U * 1024U;
    const size_t evict_folio_align = 2U * 1024U * 1024U;
    const uint8_t *evict_base = nullptr;
    size_t evict_len = 0U;
    const velri_manifest *m = &prog->decode_manifest;

    /* Sort manifest bindings by ascending container (shard, byte_offset) so both direct-I/O
     * double-buffered prefetching and mmap fallback read the model file strictly sequentially. */
    if (m->num_weights > 0U) {
        order = (weight_bind_item *)malloc((size_t)m->num_weights * sizeof(*order));
        if (!order) {
            velri_rt_ctx_set_error(prog->ctx, "program_prepare: out of memory sorting weights");
            rc = VELRI_RC_ERR_NOMEM;
            goto out;
        }
        if (prog->model->cap_weights > 0U && prog->model->format_vt &&
            prog->model->format_vt->release_host_pages) {
            direct_host_refs = (uint32_t *)calloc(prog->model->cap_weights, sizeof(uint32_t));
            if (!direct_host_refs) {
                velri_rt_ctx_set_error(prog->ctx, "program_prepare: out of memory tracking host refs");
                rc = VELRI_RC_ERR_NOMEM;
                goto out;
            }
        }
        uint64_t auto_rope_est = (uint64_t)prog->max_ctx *
                                 (uint64_t)(prog->model->desc.rotary_dim / 2U) * sizeof(float);
        for (uint32_t i = 0U; i < m->num_weights; ++i) {
            const velri_manifest_entry *e = &m->weights[i];
            const char *lookup = velri_manifest_weight_source(e);
            const velri_rt_weight_entry *mw = velri_rt_model_find_weight(prog->model, lookup);
            velri_device_caps caps;
            bool is_host =
                (velri_context_device_caps(prog->ctx->vl_ctx, e->device_id, &caps) != VELRI_OK ||
                 caps.is_host_memory);
            bool host_direct_cand = false;
            if (mw) {
                weight_conv_kind conv = WCONV_NONE;
                size_t tbytes = mw->byte_size;
                const velri_rt_weight_entry *aux_sc =
                    find_aux_i8_scale_weight(prog->model, e, mw, lookup);
                if (aux_sc) {
                    if (manifest_entry_byte_size(e, &tbytes)) {
                        total_weight_bytes += (uint64_t)tbytes;
                    }
                } else if (weight_classify_conv(e, mw, &conv, &tbytes)) {
                    total_weight_bytes += (uint64_t)tbytes;
                    if (is_host && mw->from_container && conv == WCONV_NONE &&
                        !velri_plan_weight_is_packed(prog->decode_plan, e->storage_id)) {
                        host_direct_cand = true;
                        if (direct_host_refs) {
                            direct_host_refs[(size_t)(mw - prog->model->weights)]++;
                        }
                    }
                } else {
                    total_weight_bytes += (uint64_t)mw->byte_size;
                }
            } else if (has_auto_rope && is_auto_rope_weight_name(lookup)) {
                total_weight_bytes += auto_rope_est;
            } else if (prog->model->format_vt && prog->model->format_reader &&
                       prog->model->format_vt->materialize_weight) {
                size_t mbytes = 0U;
                if (manifest_entry_byte_size(e, &mbytes)) {
                    total_weight_bytes += (uint64_t)mbytes;
                }
            } else if (has_auto_rope) {
                total_weight_bytes += auto_rope_est;
            }
            uint32_t fshard = 0U;
            uint64_t foff = 0ULL;
            bool has_disk_order = false;
            if (mw && mw->from_container) {
                fshard = mw->file_shard;
                foff = mw->file_offset;
                has_disk_order = true;
            } else if (!mw && prog->model->format_vt && prog->model->format_reader &&
                       prog->model->format_vt->stream_order_key &&
                       prog->model->format_vt->stream_order_key(prog->model->format_reader, lookup,
                                                                &fshard, &foff) == VELRI_RC_OK) {
                has_disk_order = true;
            }
            order[i] = (weight_bind_item){
                .manifest_idx = i,
                .file_shard = fshard,
                .file_offset = foff,
                .from_container = has_disk_order,
                .host_direct_cand = host_direct_cand,
            };
            if (!is_host && has_disk_order) {
                any_offhost_container = true;
            }
        }
        qsort(order, (size_t)m->num_weights, sizeof(*order), compare_weight_bind_items);
    }

    if (out_total_bytes) {
        *out_total_bytes = total_weight_bytes;
    }
    if (progress_cb) {
        progress_cb(progress_ctx, VELRI_PREPARE_STAGE_WEIGHTS, 0ULL, total_weight_bytes, 0U,
                    m->num_weights);
    }

    if (any_offhost_container) {
        if (!fmt_stream && prog->model->format_vt && prog->model->format_reader &&
            prog->model->format_vt->stream_begin && prog->model->format_vt->stream_tensor &&
            prog->model->format_vt->stream_end) {
            fmt_stream = prog->model->format_vt->stream_begin(prog->model->format_reader,
                                                              prog->cfg.disk_io_threads);
        }
    } else if (fmt_stream) {
        prog->model->format_vt->stream_end(fmt_stream);
        fmt_stream = nullptr;
    }

    for (uint32_t oi = 0U; oi < m->num_weights; ++oi) {
        uint32_t i = order[oi].manifest_idx;
        const velri_manifest_entry *e = &m->weights[i];
        const char *lookup = velri_manifest_weight_source(e);
        const void *ptr = nullptr;
        size_t bytes = 0U;
        bool is_auto_rope = false;
        bool did_copy_or_convert = false;
        bool streamed_via_mmap = false;

        velri_device_caps caps;
        bool is_host =
            (velri_context_device_caps(prog->ctx->vl_ctx, e->device_id, &caps) != VELRI_OK ||
             caps.is_host_memory);

        const velri_rt_weight_entry *mw = velri_rt_model_find_weight(prog->model, lookup);
        const velri_rt_weight_entry *aux_sc = nullptr;
        if (mw) {
            aux_sc = find_aux_i8_scale_weight(prog->model, e, mw, lookup);
            if (aux_sc) {
                size_t target_bytes = 0U;
                if (!manifest_entry_byte_size(e, &target_bytes)) {
                    velri_rt_ctx_set_error(prog->ctx, "program_prepare: aux_int8 '%s' size overflow",
                                           lookup);
                    rc = VELRI_RC_ERR_OVERFLOW;
                    goto out;
                }
                const int8_t *src_i8 = (const int8_t *)mw->host_ptr;
                const float *scales = (const float *)aux_sc->host_ptr;
                const size_t rows = e->dims[0];
                const size_t cols = e->dims[1];
                did_copy_or_convert = true;
                if (!is_host) {
                    /* Stream off-host aux_int8 dequantization in <= 4 MiB row chunks (matching
                     * WCONV_*), avoiding multi-GB transient host allocations on huge PLE tables. */
                    uint64_t saved_done = bytes_done;
                    program_aux_i8_stream_ctx ac = {
                        .src_i8 = src_i8,
                        .scales = scales,
                        .rows = rows,
                        .cols = cols,
                        .tmp_conv = &tmp_conv,
                        .tmp_conv_cap = &tmp_conv_cap,
                        .progress_cb = progress_cb,
                        .progress_ctx = progress_ctx,
                        .bytes_done = &bytes_done,
                        .bytes_total = total_weight_bytes,
                        .tensors_done = tensors_done,
                        .tensors_total = m->num_weights,
                    };
                    velri_status sst = velri_plan_bind_weight_stream(
                        prog->decode_plan, e->storage_id, target_bytes, program_aux_i8_stream_cb,
                        &ac);
                    if (sst == VELRI_OK) {
                        streamed_via_mmap = true;
                        bytes = target_bytes;
                    } else if (sst == VELRI_ERR_UNSUPPORTED) {
                        bytes_done = saved_done;
                        if (!ensure_tmp_conv(&tmp_conv, &tmp_conv_cap, target_bytes)) {
                            velri_rt_ctx_set_error(
                                prog->ctx, "program_prepare: out of memory dequantizing '%s'",
                                lookup);
                            rc = VELRI_RC_ERR_NOMEM;
                            goto out;
                        }
                        dequant_aux_i8_rows(src_i8, scales, (float *)tmp_conv, 0U, rows, cols);
                        ptr = tmp_conv;
                        bytes = target_bytes;
                    } else {
                        velri_rt_ctx_set_error(
                            prog->ctx, "program_prepare: failed binding weight '%s' (%zu B): %s",
                            lookup, target_bytes, velri_rc_str(velri_rt_rc_from_vl(sst)));
                        rc = velri_rt_rc_from_vl(sst);
                        goto out;
                    }
                } else {
                    float *dst_f32 = (float *)velri_os_aligned_alloc(64U, target_bytes);
                    if (!dst_f32 || !push_owned_host_weight(prog, dst_f32)) {
                        velri_os_aligned_free(dst_f32);
                        velri_rt_ctx_set_error(
                            prog->ctx, "program_prepare: out of memory dequantizing '%s'", lookup);
                        rc = VELRI_RC_ERR_NOMEM;
                        goto out;
                    }
                    dequant_aux_i8_rows(src_i8, scales, dst_f32, 0U, rows, cols);
                    ptr = dst_f32;
                    bytes = target_bytes;
                }
            } else {
            weight_conv_kind conv = WCONV_NONE;
            size_t target_bytes = mw->byte_size;
            if (!weight_classify_conv(e, mw, &conv, &target_bytes)) {
                velri_rt_ctx_set_error(prog->ctx, "program_prepare: tensor '%s' size overflow",
                                       lookup);
                rc = VELRI_RC_ERR_OVERFLOW;
                goto out;
            }

            if (!is_host && mw->from_container && fmt_stream) {
                uint64_t saved_done = bytes_done;
                program_weight_stream_ctx sctx = {
                    .fmt_vt = prog->model->format_vt,
                    .fmt_stream = fmt_stream,
                    .lookup = lookup,
                    .conv = conv,
                    .tmp_conv = &tmp_conv,
                    .tmp_conv_cap = &tmp_conv_cap,
                    .write_status = VELRI_OK,
                    .stream_rc = VELRI_RC_OK,
                    .progress_cb = progress_cb,
                    .progress_ctx = progress_ctx,
                    .bytes_done = &bytes_done,
                    .bytes_total = total_weight_bytes,
                    .tensors_done = tensors_done,
                    .tensors_total = m->num_weights,
                };
                velri_status sst = velri_plan_bind_weight_stream(
                    prog->decode_plan, e->storage_id, target_bytes, program_weight_stream_cb,
                    &sctx);
                if (sst == VELRI_OK) {
                    tensors_done++;
                    if (progress_cb) {
                        progress_cb(progress_ctx, VELRI_PREPARE_STAGE_WEIGHTS, bytes_done,
                                    total_weight_bytes, tensors_done, m->num_weights);
                    }
                    continue;
                }
                bytes_done = saved_done;
                if (sctx.stream_rc == VELRI_RC_ERR_IO && mw->host_ptr != nullptr) {
                    /* Direct-I/O streaming failed (e.g. stricter FS alignment): shut down the
                     * streamer and cleanly fall back to the already-validated mmap pointer. */
                    prog->model->format_vt->stream_end(fmt_stream);
                    fmt_stream = nullptr;
                } else if (sst != VELRI_ERR_UNSUPPORTED) {
                    velri_rc err_rc = (sctx.stream_rc != VELRI_RC_OK) ? sctx.stream_rc
                                                                      : velri_rt_rc_from_vl(sst);
                    velri_rt_ctx_set_error(prog->ctx,
                                           "program_prepare: failed streaming weight '%s' (%zu B): %s",
                                           lookup, target_bytes, velri_rc_str(err_rc));
                    rc = err_rc;
                    goto out;
                }
                /* VELRI_ERR_UNSUPPORTED (e.g. bind-snapshot metadata tensor) or O_DIRECT IO
                 * fallback: bind directly from mmap. */
            }

            ptr = mw->host_ptr;
            bytes = mw->byte_size;
            if (conv != WCONV_NONE) {
                did_copy_or_convert = true;
                size_t src_eb = weight_conv_src_elem_bytes(conv);
                size_t elems = mw->byte_size / src_eb;
                if (!is_host) {
                    /* Bounded 4 MiB chunked streaming conversion from mmap directly to device
                     * (eliminates multi-GB temporary host buffers on large matrices). */
                    uint64_t saved_done = bytes_done;
                    program_weight_stream_ctx mc = {
                        .mmap_src = mw->host_ptr,
                        .mmap_src_bytes = mw->byte_size,
                        .conv = conv,
                        .tmp_conv = &tmp_conv,
                        .tmp_conv_cap = &tmp_conv_cap,
                        .progress_cb = progress_cb,
                        .progress_ctx = progress_ctx,
                        .bytes_done = &bytes_done,
                        .bytes_total = total_weight_bytes,
                        .tensors_done = tensors_done,
                        .tensors_total = m->num_weights,
                    };
                    velri_status sst = velri_plan_bind_weight_stream(
                        prog->decode_plan, e->storage_id, target_bytes, program_weight_stream_cb,
                        &mc);
                    if (sst == VELRI_OK) {
                        streamed_via_mmap = true;
                        bytes = target_bytes;
                    } else if (sst == VELRI_ERR_UNSUPPORTED) {
                        bytes_done = saved_done;
                        if (!ensure_tmp_conv(&tmp_conv, &tmp_conv_cap, target_bytes)) {
                            velri_rt_ctx_set_error(
                                prog->ctx, "program_prepare: out of memory converting '%s'", lookup);
                            rc = VELRI_RC_ERR_NOMEM;
                            goto out;
                        }
                        apply_weight_conv(conv, mw->host_ptr, tmp_conv, elems);
                        ptr = tmp_conv;
                        bytes = target_bytes;
                    } else {
                        velri_rt_ctx_set_error(
                            prog->ctx, "program_prepare: failed binding weight '%s' (%zu B): %s",
                            lookup, target_bytes, velri_rc_str(velri_rt_rc_from_vl(sst)));
                        rc = velri_rt_rc_from_vl(sst);
                        goto out;
                    }
                } else {
                    void *hbuf = velri_os_aligned_alloc(64U, target_bytes);
                    if (!hbuf || !push_owned_host_weight(prog, hbuf)) {
                        velri_os_aligned_free(hbuf);
                        velri_rt_ctx_set_error(prog->ctx,
                                               "program_prepare: out of memory converting '%s'",
                                               lookup);
                        rc = VELRI_RC_ERR_NOMEM;
                        goto out;
                    }
                    apply_weight_conv(conv, mw->host_ptr, hbuf, elems);
                    ptr = hbuf;
                    bytes = target_bytes;
                }
            }
            }
        } else if (has_auto_rope && is_auto_rope_weight_name(lookup)) {
            if (strcmp(lookup, VELRI_WEIGHT_QSA_MEAN_W) == 0) {
                velri_rc qrc = ensure_auto_qsa_mean_w(prog);
                if (qrc != VELRI_RC_OK) {
                    rc = qrc;
                    goto out;
                }
                ptr = (const void *)prog->auto_qsa_mean_w;
                bytes = prog->auto_qsa_mean_bytes;
                is_auto_rope = true;
            } else if (strcmp(lookup, VELRI_WEIGHT_ROPE_SHIFTED_COS) == 0 ||
                       strcmp(lookup, VELRI_WEIGHT_ROPE_SHIFTED_SIN) == 0) {
                bool is_scos = (strcmp(lookup, VELRI_WEIGHT_ROPE_SHIFTED_COS) == 0);
                velri_rc src = ensure_auto_rope_shifted_pair(prog);
                if (src != VELRI_RC_OK) {
                    rc = src;
                    goto out;
                }
                ptr = is_scos ? (const void *)prog->auto_rope_shifted_cos
                              : (const void *)prog->auto_rope_shifted_sin;
                bytes = is_scos ? prog->auto_rope_shifted_bytes : prog->auto_rope_shifted_sin_bytes;
                is_auto_rope = true;
            } else {
                bool is_cos = (strcmp(lookup, VELRI_WEIGHT_ROPE_COS) == 0);
                bool is_sin = (!is_cos && strcmp(lookup, VELRI_WEIGHT_ROPE_SIN) == 0);
                bool is_lcos =
                    (!is_cos && !is_sin && strcmp(lookup, VELRI_WEIGHT_ROPE_LOCAL_COS) == 0);
                bool is_local = (is_lcos || (!is_cos && !is_sin));
                velri_rc rrc = ensure_auto_rope_pair(prog, is_local);
                if (rrc != VELRI_RC_OK) {
                    rc = rrc;
                    goto out;
                }
                ptr = is_local ? (is_lcos ? (const void *)prog->auto_rope_local_cos
                                          : (const void *)prog->auto_rope_local_sin)
                               : (is_cos ? (const void *)prog->auto_rope_cos
                                         : (const void *)prog->auto_rope_sin);
                bytes = is_local
                            ? (is_lcos ? prog->auto_rope_local_bytes : prog->auto_rope_local_sin_bytes)
                            : (is_cos ? prog->auto_rope_bytes : prog->auto_rope_sin_bytes);
                is_auto_rope = true;
            }
        } else if (prog->model->format_vt && prog->model->format_reader &&
                   prog->model->format_vt->materialize_weight) {
            size_t target_bytes = 0U;
            if (!manifest_entry_byte_size(e, &target_bytes)) {
                velri_rt_ctx_set_error(prog->ctx, "program_prepare: fallback weight '%s' size overflow",
                                       lookup);
                rc = VELRI_RC_ERR_OVERFLOW;
                goto out;
            }
            if (!is_host && fmt_stream && prog->model->format_vt->stream_tensor) {
                uint64_t saved_done = bytes_done;
                program_weight_stream_ctx sctx = {
                    .fmt_vt = prog->model->format_vt,
                    .fmt_stream = fmt_stream,
                    .lookup = lookup,
                    .conv = WCONV_NONE,
                    .tmp_conv = &tmp_conv,
                    .tmp_conv_cap = &tmp_conv_cap,
                    .write_status = VELRI_OK,
                    .stream_rc = VELRI_RC_OK,
                    .progress_cb = progress_cb,
                    .progress_ctx = progress_ctx,
                    .bytes_done = &bytes_done,
                    .bytes_total = total_weight_bytes,
                    .tensors_done = tensors_done,
                    .tensors_total = m->num_weights,
                };
                velri_status sst = velri_plan_bind_weight_stream(
                    prog->decode_plan, e->storage_id, target_bytes, program_weight_stream_cb,
                    &sctx);
                if (sst == VELRI_OK) {
                    tensors_done++;
                    if (progress_cb) {
                        progress_cb(progress_ctx, VELRI_PREPARE_STAGE_WEIGHTS, bytes_done,
                                    total_weight_bytes, tensors_done, m->num_weights);
                    }
                    continue;
                }
                bytes_done = saved_done;
                if (sctx.stream_rc == VELRI_RC_ERR_IO) {
                    prog->model->format_vt->stream_end(fmt_stream);
                    fmt_stream = nullptr;
                } else if (sst != VELRI_ERR_UNSUPPORTED) {
                    velri_rc err_rc = (sctx.stream_rc != VELRI_RC_OK) ? sctx.stream_rc
                                                                      : velri_rt_rc_from_vl(sst);
                    velri_rt_ctx_set_error(prog->ctx,
                                           "program_prepare: failed streaming weight '%s' (%zu B): %s",
                                           lookup, target_bytes, velri_rc_str(err_rc));
                    rc = err_rc;
                    goto out;
                }
            }
            void *dst_buf = nullptr;
            if (!is_host) {
                if (!ensure_tmp_conv(&tmp_conv, &tmp_conv_cap, target_bytes)) {
                    velri_rt_ctx_set_error(prog->ctx,
                                           "program_prepare: out of memory materializing '%s'",
                                           lookup);
                    rc = VELRI_RC_ERR_NOMEM;
                    goto out;
                }
                dst_buf = tmp_conv;
            } else {
                dst_buf = velri_os_aligned_alloc(64U, target_bytes);
                if (!dst_buf) {
                    velri_rt_ctx_set_error(prog->ctx,
                                           "program_prepare: out of memory materializing '%s'",
                                           lookup);
                    rc = VELRI_RC_ERR_NOMEM;
                    goto out;
                }
            }
            bool host_streamed = false;
            if (is_host && fmt_stream && prog->model->format_vt->stream_tensor) {
                program_host_stream_ctx hc = {
                    .dst = (uint8_t *)dst_buf,
                    .dst_bytes = target_bytes,
                    .written = 0U,
                };
                velri_rc src = prog->model->format_vt->stream_tensor(
                    fmt_stream, lookup, program_host_stream_chunk_cb, &hc);
                if (src == VELRI_RC_OK && hc.written == target_bytes) {
                    host_streamed = true;
                } else if (src == VELRI_RC_ERR_IO) {
                    prog->model->format_vt->stream_end(fmt_stream);
                    fmt_stream = nullptr;
                } else if (src != VELRI_RC_ERR_NOT_FOUND) {
                    velri_os_aligned_free(dst_buf);
                    velri_rc err_rc = (src == VELRI_RC_OK) ? VELRI_RC_ERR_INVALID : src;
                    velri_rt_ctx_set_error(prog->ctx,
                                           "program_prepare: failed streaming host weight '%s' (%s)",
                                           lookup, velri_rc_str(err_rc));
                    rc = err_rc;
                    goto out;
                }
            }
            velri_rc mrc = host_streamed
                               ? VELRI_RC_OK
                               : prog->model->format_vt->materialize_weight(
                                     prog->model->format_reader, lookup, e->dtype, e->rank, e->dims,
                                     dst_buf, target_bytes);
            if (mrc != VELRI_RC_OK) {
                if (is_host) {
                    velri_os_aligned_free(dst_buf);
                }
                if (mrc == VELRI_RC_ERR_NOT_FOUND) {
                    velri_rt_ctx_set_error(prog->ctx,
                                           "program_prepare: missing required weight '%s'", lookup);
                } else {
                    velri_rt_ctx_set_error(
                        prog->ctx,
                        "program_prepare: failed materializing fallback weight '%s' (%s)", lookup,
                        velri_rc_str(mrc));
                }
                rc = mrc;
                goto out;
            }
            if (is_host && !push_owned_host_weight(prog, dst_buf)) {
                velri_os_aligned_free(dst_buf);
                velri_rt_ctx_set_error(prog->ctx,
                                       "program_prepare: out of memory tracking fallback weight '%s'",
                                       lookup);
                rc = VELRI_RC_ERR_NOMEM;
                goto out;
            }
            ptr = dst_buf;
            bytes = target_bytes;
            did_copy_or_convert = true;
        } else {
            velri_rt_ctx_set_error(prog->ctx, "program_prepare: missing required weight '%s'",
                                   lookup);
            rc = VELRI_RC_ERR_NOT_FOUND;
            goto out;
        }

        if (!streamed_via_mmap) {
            velri_status st =
                velri_plan_bind_weight_host(prog->decode_plan, e->storage_id, ptr, bytes);
            if (st != VELRI_OK) {
                velri_rt_ctx_set_error(
                    prog->ctx, "program_prepare: failed binding weight '%s' (%zu B): %s", lookup,
                    bytes, velri_rc_str(velri_rt_rc_from_vl(st)));
                rc = velri_rt_rc_from_vl(st);
                goto out;
            }
        }

        /* A host-resident tensor that was NOT copied/converted and is still borrowed by the plan
         * keeps the container mmap directly; if it was uploaded off-host, packed, or copied/promoted
         * by the plan, its clean file-backed mmap pages can be evicted immediately. */
        bool host_borrows_mmap =
            (is_host && mw && mw->from_container && !did_copy_or_convert &&
             velri_plan_weight_is_borrowed(prog->decode_plan, e->storage_id));
        if (host_borrows_mmap) {
            any_host_direct_mmap = true;
        } else if (mw && mw->from_container && order[oi].host_direct_cand && direct_host_refs) {
            size_t mw_idx = (size_t)(mw - prog->model->weights);
            if (direct_host_refs[mw_idx] > 0U) {
                direct_host_refs[mw_idx]--;
            }
        }
        if (!host_borrows_mmap) {
            queue_evict_host_pages(prog->model, direct_host_refs, mw, &evict_base, &evict_len,
                                   evict_stream_bytes, evict_folio_align);
        }
        if (aux_sc) {
            queue_evict_host_pages(prog->model, direct_host_refs, aux_sc, &evict_base, &evict_len,
                                   evict_stream_bytes, evict_folio_align);
        }

        if (is_auto_rope && is_host) {
            auto_rope_on_host = true;
        }
        if (!streamed_via_mmap) {
            bytes_done += (uint64_t)bytes;
        }
        tensors_done++;
        if (progress_cb) {
            progress_cb(progress_ctx, VELRI_PREPARE_STAGE_WEIGHTS, bytes_done, total_weight_bytes,
                        tensors_done, m->num_weights);
        }
    }

    if (prog->model->format_vt && prog->model->format_vt->release_host_pages) {
        if (!any_host_direct_mmap) {
            prog->model->format_vt->release_host_pages(prog->model->format_reader, nullptr, 0U);
        } else if (evict_base && evict_len > 0U) {
            prog->model->format_vt->release_host_pages(prog->model->format_reader, evict_base,
                                                       evict_len);
        }
    }

    if (!auto_rope_on_host &&
        (prog->auto_rope_cos || prog->auto_rope_sin || prog->auto_rope_local_cos ||
         prog->auto_rope_local_sin || prog->auto_rope_shifted_cos || prog->auto_rope_shifted_sin ||
         prog->auto_qsa_mean_w)) {
        velri_os_aligned_free(prog->auto_rope_cos);
        velri_os_aligned_free(prog->auto_rope_sin);
        velri_os_aligned_free(prog->auto_rope_local_cos);
        velri_os_aligned_free(prog->auto_rope_local_sin);
        velri_os_aligned_free(prog->auto_rope_shifted_cos);
        velri_os_aligned_free(prog->auto_rope_shifted_sin);
        velri_os_aligned_free(prog->auto_qsa_mean_w);
        prog->auto_rope_cos = nullptr;
        prog->auto_rope_sin = nullptr;
        prog->auto_rope_bytes = 0U;
        prog->auto_rope_local_cos = nullptr;
        prog->auto_rope_local_sin = nullptr;
        prog->auto_rope_local_bytes = 0U;
        prog->auto_rope_shifted_cos = nullptr;
        prog->auto_rope_shifted_sin = nullptr;
        prog->auto_rope_shifted_bytes = 0U;
        prog->auto_qsa_mean_w = nullptr;
        prog->auto_qsa_mean_bytes = 0U;
    }

out:
    if (fmt_stream) {
        prog->model->format_vt->stream_end(fmt_stream);
    }
    free(direct_host_refs);
    free(order);
    velri_os_aligned_free(tmp_conv);
    return rc;
}

/* ---- De-Duplicated Dual-Plan Memory Report ---- */

static velri_program_device_mem *find_or_add_device_mem(velri_program_mem_report *rep,
                                                        uint32_t device_id, bool is_uma) {
    for (uint32_t i = 0U; i < rep->num_devices; ++i) {
        if (rep->devices[i].device_id == device_id) {
            return &rep->devices[i];
        }
    }
    if (rep->num_devices >= VELRI_PROGRAM_MAX_DEVICES) {
        return nullptr;
    }
    velri_program_device_mem *slot = &rep->devices[rep->num_devices++];
    memset(slot, 0, sizeof(*slot));
    slot->device_id = device_id;
    slot->is_uma = is_uma;
    return slot;
}

static velri_rc compute_program_memory_report(velri_program *prog) {
    velri_memory_report dec_rep;
    velri_status st = velri_plan_memory_report(prog->decode_plan, &dec_rep);
    if (st != VELRI_OK) {
        return velri_rt_rc_from_vl(st);
    }

    velri_program_mem_report *out = &prog->mem_report;
    memset(out, 0, sizeof(*out));
    out->num_devices = (dec_rep.num_devices <= VELRI_PROGRAM_MAX_DEVICES)
                           ? dec_rep.num_devices
                           : VELRI_PROGRAM_MAX_DEVICES;
    out->has_distinct_prefill_plan = prog->has_distinct_prefill;
    out->max_ctx = prog->max_ctx;
    out->prefill_chunk_size = prog->prefill_chunk_size;
    out->num_ram_transfers_decode = dec_rep.num_ram_transfers;
    out->ram_staging_bytes = dec_rep.ram_staging_bytes;
    out->disk_bytes =
        (prog->disk_bytes_total > (uint64_t)SIZE_MAX) ? SIZE_MAX : (size_t)prog->disk_bytes_total;

    for (uint32_t d = 0U; d < out->num_devices; ++d) {
        out->devices[d] = velri_device_memory_from_plan(&dec_rep.devices[d]);
    }

    if (prog->prefill_plan) {
        velri_memory_report pre_rep;
        st = velri_plan_memory_report(prog->prefill_plan, &pre_rep);
        if (st != VELRI_OK) {
            return velri_rt_rc_from_vl(st);
        }
        out->num_ram_transfers_prefill = pre_rep.num_ram_transfers;
        out->ram_staging_bytes =
            velri_rt_sat_add_size(out->ram_staging_bytes, pre_rep.ram_staging_bytes);

        uint32_t pnd = (pre_rep.num_devices <= VELRI_PROGRAM_MAX_DEVICES)
                           ? pre_rep.num_devices
                           : VELRI_PROGRAM_MAX_DEVICES;
        for (uint32_t p = 0U; p < pnd; ++p) {
            const velri_device_memory_report *ps = &pre_rep.devices[p];
            velri_program_device_mem *dm =
                find_or_add_device_mem(out, ps->device_id, ps->is_uma);
            if (!dm) {
                continue;
            }
            velri_device_caps caps;
            bool is_host =
                (velri_context_device_caps(prog->ctx->vl_ctx, ps->device_id, &caps) == VELRI_OK &&
                 caps.is_host_memory);
            if (is_host) {
                if (ps->input_output_bytes > dm->input_output_bytes) {
                    dm->input_output_bytes = ps->input_output_bytes;
                }
            } else {
                dm->input_output_bytes =
                    velri_rt_sat_add_size(dm->input_output_bytes, ps->input_output_bytes);
            }
            dm->scratch_packed_bytes =
                velri_rt_sat_add_size(dm->scratch_packed_bytes, ps->scratch_packed_bytes);
            dm->scratch_unpacked_bytes =
                velri_rt_sat_add_size(dm->scratch_unpacked_bytes, ps->scratch_unpacked_bytes);
            size_t pre_extra_ovh = (ps->allocator_overhead_bytes > ps->state_overhead_bytes)
                                       ? (ps->allocator_overhead_bytes - ps->state_overhead_bytes)
                                       : 0U;
            dm->allocator_overhead_bytes =
                velri_rt_sat_add_size(dm->allocator_overhead_bytes, pre_extra_ovh);
        }
    }

    size_t total = out->ram_staging_bytes;
    for (uint32_t d = 0U; d < out->num_devices; ++d) {
        const velri_program_device_mem *dm = &out->devices[d];
        total = velri_rt_sat_add_size(total, dm->weight_bytes);
        total = velri_rt_sat_add_size(total, dm->state_bytes);
        total = velri_rt_sat_add_size(total, dm->input_output_bytes);
        total = velri_rt_sat_add_size(total, dm->scratch_packed_bytes);
        total = velri_rt_sat_add_size(total, dm->allocator_overhead_bytes);
    }
    out->total_physical_bytes = total;

    /* Record any tied/shared weights that had to be replicated across distinct store devices. */
    const velri_manifest *dm = &prog->decode_manifest;
    for (uint32_t i = 0U; i < dm->num_weights; ++i) {
        const velri_manifest_entry *e = &dm->weights[i];
        size_t logical = 0U;
        if (manifest_entry_byte_size(e, &logical)) {
            const char *source = velri_manifest_weight_source(e);
            if (e->total_parts && e->active_parts < e->total_parts) {
                /* Fractional sizes are estimates for mixed-width expert banks. */
                logical = (size_t)((double)logical * ((double)e->active_parts / (double)e->total_parts));
            } else if (is_auto_rope_weight_name(source) && strcmp(source, VELRI_WEIGHT_QSA_MEAN_W) != 0) {
                if (!prog->auto_rope_freq_mode) {
                    logical /= e->dims[0];
                }
            }
            out->decode_active_weight_bytes =
                velri_rt_sat_add_size(out->decode_active_weight_bytes, logical);
        }
        if (!e->source_name || e->source_name[0] == '\0') {
            continue;
        }
        uint32_t src_dev = e->device_id;
        const velri_manifest_entry *src_e = velri_manifest_find_weight(dm, e->source_name);
        if (src_e && (!src_e->source_name || src_e->source_name[0] == '\0')) {
            src_dev = src_e->device_id;
        }
        size_t elem_sz = velri_dtype_bytes(e->dtype);
        size_t wbytes = elem_sz;
        if (elem_sz > 0U) {
            for (uint32_t r = 0U; r < e->rank; ++r) {
                if (e->dims[r] == 0U || wbytes > SIZE_MAX / e->dims[r]) {
                    wbytes = 0U;
                    break;
                }
                wbytes *= e->dims[r];
            }
        }
        if (wbytes == 0U) {
            const velri_rt_weight_entry *mw =
                velri_rt_model_find_weight(prog->model, e->source_name);
            if (mw) {
                wbytes = mw->byte_size;
            }
        }
        out->replicated_weight_bytes = velri_rt_sat_add_size(out->replicated_weight_bytes, wbytes);
        if (out->num_replicated_weights < VELRI_PROGRAM_MAX_REPLICATED_WEIGHTS) {
            velri_replicated_weight_info *ri =
                &out->replicated_weights[out->num_replicated_weights];
            memset(ri, 0, sizeof(*ri));
            snprintf(ri->name, sizeof(ri->name), "%s", e->name);
            snprintf(ri->source_name, sizeof(ri->source_name), "%s", e->source_name);
            ri->source_device_id = src_dev;
            ri->replica_device_id = e->device_id;
            ri->byte_size = wbytes;
        }
        out->num_replicated_weights++;
    }

    /* Record out-of-range layer selectors structurally for CLI / UI reporting without text scraping. */
    uint32_t n_layers = prog->model->desc.num_hidden_layers;
    for (uint32_t i = 0U; i < prog->cfg.num_selectors; ++i) {
        const velri_layer_selector *sel = &prog->cfg.selectors[i];
        uint32_t max_end = 0U;
        bool oob = false;
        for (uint32_t r = 0U; r < sel->num_ranges; ++r) {
            if (sel->ranges[r].end >= n_layers) {
                oob = true;
                if (sel->ranges[r].end > max_end) {
                    max_end = sel->ranges[r].end;
                }
            }
        }
        if (oob) {
            if (out->num_out_of_range_selectors < VELRI_PROGRAM_MAX_OUT_OF_RANGE_SELECTORS) {
                velri_out_of_range_selector_info *oi =
                    &out->out_of_range_selectors[out->num_out_of_range_selectors];
                memset(oi, 0, sizeof(*oi));
                snprintf(oi->raw_key, sizeof(oi->raw_key), "%s", sel->raw_key);
                oi->max_layer = max_end;
            }
            out->num_out_of_range_selectors++;
        }
    }
    return VELRI_RC_OK;
}

velri_rc velri_rt_fill_batch_memory_report(const velri_program *prog, const velri_plan *batch_plan,
                                           velri_program_mem_report *out_report) {
    if (!prog || !batch_plan || !out_report) {
        return VELRI_RC_ERR_INVALID;
    }
    velri_memory_report brep;
    velri_status st = velri_plan_memory_report(batch_plan, &brep);
    if (st != VELRI_OK) {
        return velri_rt_rc_from_vl(st);
    }
    velri_memory_report drep;
    st = velri_plan_memory_report(prog->decode_plan, &drep);
    if (st != VELRI_OK) {
        return velri_rt_rc_from_vl(st);
    }

    *out_report = prog->mem_report;
    out_report->has_distinct_prefill_plan = false;
    out_report->ram_staging_bytes = brep.ram_staging_bytes;
    out_report->num_ram_transfers_decode = brep.num_ram_transfers;
    out_report->num_ram_transfers_prefill = 0U;

    /* Reset per-device runtime arenas (keep 1x physical weight_bytes from decode_plan). */
    for (uint32_t d = 0U; d < out_report->num_devices; ++d) {
        velri_program_device_mem *dm = &out_report->devices[d];
        dm->state_bytes = 0U;
        dm->input_output_bytes = 0U;
        dm->scratch_packed_bytes = 0U;
        dm->scratch_unpacked_bytes = 0U;
        /* Keep only decode_plan's weight slab overhead (exclude decode state overhead). */
        dm->allocator_overhead_bytes = 0U;
    }
    uint32_t dnd = (drep.num_devices <= VELRI_PROGRAM_MAX_DEVICES)
                       ? drep.num_devices
                       : (uint32_t)VELRI_PROGRAM_MAX_DEVICES;
    for (uint32_t d = 0U; d < dnd; ++d) {
        const velri_device_memory_report *ds = &drep.devices[d];
        velri_program_device_mem *dm = find_or_add_device_mem(out_report, ds->device_id, ds->is_uma);
        if (!dm) continue;
        dm->weight_bytes = ds->weight_bytes;
        size_t w_ovh = (ds->allocator_overhead_bytes > ds->state_overhead_bytes)
                           ? (ds->allocator_overhead_bytes - ds->state_overhead_bytes)
                           : 0U;
        dm->allocator_overhead_bytes = velri_rt_sat_add_size(dm->allocator_overhead_bytes, w_ovh);
    }

    uint32_t bnd = (brep.num_devices <= VELRI_PROGRAM_MAX_DEVICES)
                       ? brep.num_devices
                       : (uint32_t)VELRI_PROGRAM_MAX_DEVICES;
    for (uint32_t b = 0U; b < bnd; ++b) {
        const velri_device_memory_report *bs = &brep.devices[b];
        velri_program_device_mem *dm = find_or_add_device_mem(out_report, bs->device_id, bs->is_uma);
        if (!dm) continue;
        dm->state_bytes = bs->state_bytes;
        dm->input_output_bytes = bs->input_output_bytes;
        dm->scratch_packed_bytes = bs->scratch_packed_bytes;
        dm->scratch_unpacked_bytes = bs->scratch_unpacked_bytes;
        dm->allocator_overhead_bytes =
            velri_rt_sat_add_size(dm->allocator_overhead_bytes, bs->allocator_overhead_bytes);
    }

    size_t total = out_report->ram_staging_bytes;
    for (uint32_t d = 0U; d < out_report->num_devices; ++d) {
        const velri_program_device_mem *dm = &out_report->devices[d];
        total = velri_rt_sat_add_size(total, dm->weight_bytes);
        total = velri_rt_sat_add_size(total, dm->state_bytes);
        total = velri_rt_sat_add_size(total, dm->input_output_bytes);
        total = velri_rt_sat_add_size(total, dm->scratch_packed_bytes);
        total = velri_rt_sat_add_size(total, dm->allocator_overhead_bytes);
    }
    out_report->total_physical_bytes = total;
    return VELRI_RC_OK;
}

static void program_cleanup_partial(velri_program *prog) {
    if (!prog) {
        return;
    }
    if (prog->disk_ctx && prog->model && prog->model->format_vt &&
        prog->model->format_vt->disk_close) {
        prog->model->format_vt->disk_close(prog->disk_ctx);
        prog->disk_ctx = nullptr;
    }
    free(prog->disk_tables);
    prog->disk_tables = nullptr;
    prog->num_disk_tables = 0U;
    if (prog->prefill_plan) {
        velri_plan_destroy(prog->prefill_plan);
    }
    if (prog->decode_plan) {
        velri_plan_destroy(prog->decode_plan);
    }
    velri_manifest_destroy(&prog->prefill_manifest);
    velri_manifest_destroy(&prog->decode_manifest);
    velri_os_aligned_free(prog->auto_rope_cos);
    velri_os_aligned_free(prog->auto_rope_sin);
    velri_os_aligned_free(prog->auto_rope_local_cos);
    velri_os_aligned_free(prog->auto_rope_local_sin);
    velri_os_aligned_free(prog->auto_rope_shifted_cos);
    velri_os_aligned_free(prog->auto_rope_shifted_sin);
    velri_os_aligned_free(prog->auto_qsa_mean_w);
    for (uint32_t i = 0U; i < prog->num_owned_host_weights; ++i) {
        velri_os_aligned_free(prog->owned_host_weights[i]);
    }
    free(prog->owned_host_weights);
    velri_engine_config_destroy(&prog->cfg);
    free(prog);
}

void *velri_rt_program_find_disk_table(const velri_program *prog, const char *name) {
    if (!prog || !name || name[0] == '\0') {
        return nullptr;
    }
    for (uint32_t i = 0U; i < prog->num_disk_tables; ++i) {
        if (strcmp(prog->disk_tables[i].name, name) == 0) {
            return prog->disk_tables[i].handle;
        }
    }
    return nullptr;
}

static velri_rc collect_unique_disk_inputs(const velri_manifest *m,
                                           const velri_manifest_disk_input **out_list,
                                           uint32_t *io_count, uint32_t cap) {
    if (!m) {
        return VELRI_RC_OK;
    }
    for (uint32_t i = 0U; i < m->num_disk_inputs; ++i) {
        const velri_manifest_disk_input *di = &m->disk_inputs[i];
        bool dup = false;
        for (uint32_t j = 0U; j < *io_count; ++j) {
            if (strcmp(out_list[j]->name, di->name) == 0) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            if (*io_count >= cap) {
                return VELRI_RC_ERR_OVERFLOW;
            }
            out_list[(*io_count)++] = di;
        }
    }
    return VELRI_RC_OK;
}

static bool validate_disk_table_shape(velri_ctx *ctx, const velri_manifest_disk_input *di,
                                      const velri_format_disk_table_info *info) {
    bool cols_ok = info->cols_padded ? (info->cols >= di->row_dim) : (info->cols == di->row_dim);
    if (info->num_rows < di->vocab_size || !cols_ok) {
        velri_rt_ctx_set_error(
            ctx,
            "program_prepare: disk table '%s' shape [%u, %u] incompatible with expected [%u, %u]",
            di->name, info->num_rows, info->cols, di->vocab_size, di->row_dim);
        return false;
    }
    return true;
}

static velri_rc prepare_program_disk_tables(velri_program *prog) {
    const velri_manifest_disk_input *unique[32];
    uint32_t num_unique = 0U;
    velri_rc rc = collect_unique_disk_inputs(&prog->decode_manifest, unique, &num_unique, 32U);
    if (rc == VELRI_RC_OK && prog->prefill_plan) {
        rc = collect_unique_disk_inputs(&prog->prefill_manifest, unique, &num_unique, 32U);
    }
    if (rc != VELRI_RC_OK) {
        velri_rt_ctx_set_error(prog->ctx, "program_prepare: too many disk-backed input tables");
        return rc;
    }
    if (num_unique == 0U) {
        return VELRI_RC_OK;
    }

    const velri_format_vtable *fvt = prog->model->format_vt;
    const velri_format_reader *frd = prog->model->format_reader;
    const bool has_disk_vt = (fvt && frd && fvt->disk_open && fvt->disk_prepare_table &&
                              fvt->disk_read_rows && fvt->disk_close);

    if (prog->dry_run) {
        uint64_t total_disk = 0ULL;
        for (uint32_t i = 0U; i < num_unique; ++i) {
            uint64_t tbytes = 0ULL;
            if (fvt && frd && fvt->disk_query_table) {
                velri_format_disk_table_info info;
                rc = fvt->disk_query_table(frd, unique[i]->name, &info);
                if (rc != VELRI_RC_OK) {
                    velri_rt_ctx_set_error(prog->ctx,
                                           "program_prepare: disk table '%s' query failed (%s)",
                                           unique[i]->name, velri_rc_str(rc));
                    return rc;
                }
                if (!validate_disk_table_shape(prog->ctx, unique[i], &info)) {
                    return VELRI_RC_ERR_INVALID;
                }
                tbytes = info.disk_bytes;
            } else {
                const velri_rt_weight_entry *mw =
                    velri_rt_model_find_weight(prog->model, unique[i]->name);
                if (mw) {
                    tbytes = (uint64_t)mw->byte_size;
                } else {
                    size_t eb = velri_dtype_bytes(prog->model->vl_dtype);
                    if (eb == 0U) eb = sizeof(float);
                    tbytes = (uint64_t)unique[i]->vocab_size * (uint64_t)unique[i]->row_dim *
                             (uint64_t)eb;
                }
            }
            total_disk += tbytes;
        }
        prog->disk_bytes_total = total_disk;
        return VELRI_RC_OK;
    }

    if (!has_disk_vt) {
        velri_rt_ctx_set_error(
            prog->ctx, "program_prepare: store: 'disk' requires a file-backed model container");
        return VELRI_RC_ERR_UNSUPPORTED;
    }

    char err_buf[VELRI_CFG_ERR_MAX] = {0};
    prog->disk_ctx = fvt->disk_open(frd, prog->cfg.disk_io_threads, err_buf, sizeof(err_buf));
    if (!prog->disk_ctx) {
        velri_rt_ctx_set_error(prog->ctx, "program_prepare: %s",
                               err_buf[0] ? err_buf : "failed opening disk row reader");
        return VELRI_RC_ERR_IO;
    }

    prog->disk_tables = calloc((size_t)num_unique, sizeof(*prog->disk_tables));
    if (!prog->disk_tables) {
        velri_rt_ctx_set_error(prog->ctx, "program_prepare: out of memory allocating disk table list");
        return VELRI_RC_ERR_NOMEM;
    }

    uint64_t total_disk = 0ULL;
    for (uint32_t i = 0U; i < num_unique; ++i) {
        void *handle = nullptr;
        velri_format_disk_table_info info;
        rc = fvt->disk_prepare_table(prog->disk_ctx, unique[i]->name, &handle, &info);
        if (rc != VELRI_RC_OK || !handle) {
            velri_rt_ctx_set_error(prog->ctx,
                                   "program_prepare: failed preparing disk table '%s' (%s)",
                                   unique[i]->name, velri_rc_str(rc));
            return (rc != VELRI_RC_OK) ? rc : VELRI_RC_ERR_IO;
        }
        if (!validate_disk_table_shape(prog->ctx, unique[i], &info)) {
            return VELRI_RC_ERR_INVALID;
        }
        snprintf(prog->disk_tables[i].name, sizeof(prog->disk_tables[i].name), "%s",
                 unique[i]->name);
        prog->disk_tables[i].handle = handle;
        prog->disk_tables[i].disk_bytes = info.disk_bytes;
        prog->num_disk_tables++;
        total_disk += info.disk_bytes;
    }
    prog->disk_bytes_total = total_disk;
    return VELRI_RC_OK;
}

/* ---- Program Public API ---- */

velri_rc velri_program_prepare(velri_ctx *ctx, velri_model *model,
                               const velri_program_options *opts, velri_program **out_prog) {
    if (!out_prog) {
        return VELRI_RC_ERR_INVALID;
    }
    *out_prog = nullptr;
    if (!ctx || !model) {
        if (ctx) {
            velri_rt_ctx_set_error(ctx, "program_prepare: null model");
        }
        return VELRI_RC_ERR_INVALID;
    }
    velri_rt_ctx_clear_tls_error(ctx);

    if (model->ctx != ctx) {
        velri_rt_ctx_set_error(ctx, "program_prepare: model belongs to a different context");
        return VELRI_RC_ERR_INVALID;
    }
    if (opts && ((opts->placement_json == nullptr) != (opts->placement_json_len == 0U))) {
        velri_rt_ctx_set_error(
            ctx,
            "program_prepare: placement_json and placement_json_len must both be set or both empty");
        return VELRI_RC_ERR_INVALID;
    }

    if (!velri_rt_try_acquire_child(&ctx->live_children)) {
        velri_rt_ctx_set_error(ctx, "program_prepare: context is being destroyed");
        return VELRI_RC_ERR_BUSY;
    }
    if (!velri_rt_try_acquire_child(&model->live_programs)) {
        velri_rt_ctx_set_error(ctx, "program_prepare: model is being modified or destroyed");
        velri_rt_release_child(&ctx->live_children);
        return VELRI_RC_ERR_BUSY;
    }

    velri_program *prog = (velri_program *)calloc(1U, sizeof(*prog));
    if (!prog) {
        velri_rt_ctx_set_error(ctx, "program_prepare: out of memory");
        velri_rt_release_child(&model->live_programs);
        velri_rt_release_child(&ctx->live_children);
        return VELRI_RC_ERR_NOMEM;
    }
    prog->ctx = ctx;
    prog->model = model;
    prog->vocab_size = model->desc.vocab_size;
    velri_engine_config_init(&prog->cfg);
    velri_manifest_init(&prog->decode_manifest);
    velri_manifest_init(&prog->prefill_manifest);
    atomic_init(&prog->live_sessions, 0U);

    /* Detect persistent recurrent state (GDN, PLE conv, or QSA conv/pool) and precompute PLE hash
     * plans (overriding with authoritative container `quantization.int_buffers` when present). */
    velri_rc fail_rc = VELRI_RC_OK;
    {
        const velri_model_desc *md = &model->desc;
        bool has_rec = (md->ple_num_layers > 0U || md->indexer_budget > 0U);
        for (uint32_t i = 0U; !has_rec && i < md->num_hidden_layers && i < VELRI_MAX_LAYERS; ++i) {
            if (md->layer_types[i] == (uint8_t)VELRI_LAYER_LINEAR_ATTN) {
                has_rec = true;
            }
        }
        prog->has_recurrent_state = has_rec;

        if (md->ple_num_layers > VELRI_MAX_PLE_LAYERS) {
            velri_rt_ctx_set_error(ctx, "program_prepare: ple_num_layers (%u) exceeds %u",
                                   md->ple_num_layers, (unsigned)VELRI_MAX_PLE_LAYERS);
            fail_rc = VELRI_RC_ERR_INVALID;
            goto fail;
        }
        for (uint32_t j = 0U; j < md->ple_num_layers; ++j) {
            velri_ple_hash_plan *hp = &prog->ple_hash_plans[j];
            velri_status hst = velri_ple_build_hash_plan(md, j, hp);
            if (hst != VELRI_OK) {
                velri_rt_ctx_set_error(ctx, "program_prepare: failed building PLE hash plan %u", j);
                fail_rc = velri_rt_rc_from_vl(hst);
                goto fail;
            }
            if (model->format_vt && model->format_reader && model->format_vt->read_u64_buffer) {
                if (md->ple_layer_ids[j] == 0U || md->ple_layer_ids[j] > md->num_hidden_layers) {
                    velri_rt_ctx_set_error(ctx, "program_prepare: ple_layer_ids[%u]=%u out of range",
                                           j, md->ple_layer_ids[j]);
                    fail_rc = VELRI_RC_ERR_INVALID;
                    goto fail;
                }
                const uint32_t layer_idx = md->ple_layer_ids[j] - 1U;
                char name_m[VELRI_MANIFEST_NAME_MAX];
                char name_o[VELRI_MANIFEST_NAME_MAX];
                char name_v[VELRI_MANIFEST_NAME_MAX];
                int nm = snprintf(name_m, sizeof(name_m),
                                  "model.layers.%u.ple.ple_embedding.layer_multipliers", layer_idx);
                int no = snprintf(name_o, sizeof(name_o),
                                  "model.layers.%u.ple.ple_embedding.ngram_heads_offsets",
                                  layer_idx);
                int nv = snprintf(name_v, sizeof(name_v),
                                  "model.layers.%u.ple.ple_embedding.ngram_heads_vocab_sizes",
                                  layer_idx);
                if (nm <= 0 || (size_t)nm >= sizeof(name_m) || no <= 0 ||
                    (size_t)no >= sizeof(name_o) || nv <= 0 || (size_t)nv >= sizeof(name_v)) {
                    velri_rt_ctx_set_error(ctx, "program_prepare: PLE int_buffer name overflow");
                    fail_rc = VELRI_RC_ERR_OVERFLOW;
                    goto fail;
                }
                const uint64_t *m_buf = nullptr, *o_buf = nullptr, *v_buf = nullptr;
                size_t m_len = 0U, o_len = 0U, v_len = 0U;
                velri_rc rc_m =
                    model->format_vt->read_u64_buffer(model->format_reader, name_m, &m_buf, &m_len);
                velri_rc rc_o =
                    model->format_vt->read_u64_buffer(model->format_reader, name_o, &o_buf, &o_len);
                velri_rc rc_v =
                    model->format_vt->read_u64_buffer(model->format_reader, name_v, &v_buf, &v_len);
                if (rc_m != VELRI_RC_OK && rc_m != VELRI_RC_ERR_NOT_FOUND) {
                    velri_rt_ctx_set_error(ctx, "program_prepare: error reading '%s'", name_m);
                    fail_rc = rc_m;
                    goto fail;
                }
                if (rc_o != VELRI_RC_OK && rc_o != VELRI_RC_ERR_NOT_FOUND) {
                    velri_rt_ctx_set_error(ctx, "program_prepare: error reading '%s'", name_o);
                    fail_rc = rc_o;
                    goto fail;
                }
                if (rc_v != VELRI_RC_OK && rc_v != VELRI_RC_ERR_NOT_FOUND) {
                    velri_rt_ctx_set_error(ctx, "program_prepare: error reading '%s'", name_v);
                    fail_rc = rc_v;
                    goto fail;
                }
                const bool have_m = (rc_m == VELRI_RC_OK);
                const bool have_o = (rc_o == VELRI_RC_OK);
                const bool have_v = (rc_v == VELRI_RC_OK);
                if (have_m || have_o || have_v) {
                    if (!have_m || !have_o || !have_v || !m_buf || !o_buf || !v_buf ||
                        m_len != (size_t)hp->ngram_size || o_len != (size_t)hp->n_heads ||
                        v_len != (size_t)hp->n_heads) {
                        velri_rt_ctx_set_error(
                            ctx,
                            "program_prepare: incomplete or mismatched PLE int_buffers for layer %u "
                            "(expected lens %u/%u/%u, got %zu/%zu/%zu)",
                            layer_idx, hp->ngram_size, hp->n_heads, hp->n_heads, m_len, o_len,
                            v_len);
                        fail_rc = VELRI_RC_ERR_INVALID;
                        goto fail;
                    }
                    uint64_t max_table_rows = (uint64_t)hp->padded_vocab_size;
                    char emb_name[VELRI_MANIFEST_NAME_MAX];
                    int en = snprintf(emb_name, sizeof(emb_name),
                                      "model.layers.%u.ple.ple_embedding.ngram_embedding.weight",
                                      layer_idx);
                    if (en > 0 && (size_t)en < sizeof(emb_name) && model->format_vt->find_tensor) {
                        velri_format_tensor_desc td;
                        const void *td_ptr = nullptr;
                        if (model->format_vt->find_tensor(model->format_reader, emb_name, &td,
                                                          &td_ptr) == VELRI_RC_OK &&
                            td.rank == 2U && td.dims[0] > 0U &&
                            (uint64_t)td.dims[0] < max_table_rows) {
                            max_table_rows = (uint64_t)td.dims[0];
                        }
                    }
                    for (uint32_t h = 0U; h < hp->n_heads; ++h) {
                        if (v_buf[h] == 0ULL || v_buf[h] > (uint64_t)INT32_MAX ||
                            o_buf[h] > (uint64_t)INT32_MAX || o_buf[h] > max_table_rows ||
                            v_buf[h] > max_table_rows - o_buf[h]) {
                            velri_rt_ctx_set_error(
                                ctx,
                                "program_prepare: invalid PLE int_buffers bounds for layer %u head %u",
                                layer_idx, h);
                            fail_rc = VELRI_RC_ERR_INVALID;
                            goto fail;
                        }
                    }
                    for (uint32_t k = 0U; k < hp->ngram_size; ++k) {
                        hp->multipliers[k] = m_buf[k];
                    }
                    for (uint32_t h = 0U; h < hp->n_heads; ++h) {
                        hp->offsets[h] = o_buf[h];
                        hp->vocab_sizes[h] = v_buf[h];
                    }
                    hp->padded_vocab_size = (uint32_t)max_table_rows;
                }
            }
            prog->num_ple_hash_plans++;
        }
    }

    fail_rc = program_parse_and_validate_config(prog, opts);
    if (fail_rc != VELRI_RC_OK) {
        goto fail;
    }
    fail_rc = program_resolve_limits(prog, opts);
    if (fail_rc != VELRI_RC_OK) {
        goto fail;
    }

    bool latent_kv =
        (opts && opts->latent_kv) || (prog->cfg.attn_mechanism == VELRI_ATTN_MECH_LATENT_KV);
    bool allow_host_fb = opts ? opts->allow_host_fallback : false;
    prog->latent_kv = latent_kv;
    prog->allow_host_fallback = allow_host_fb;
    prog->dry_run = opts ? opts->dry_run : false;
    velri_prepare_progress_fn progress_cb = opts ? opts->progress_cb : nullptr;
    void *progress_ctx = opts ? opts->progress_ctx : nullptr;
    if (progress_cb) {
        progress_cb(progress_ctx, VELRI_PREPARE_STAGE_PLAN, 0ULL, 0ULL, 0U, 0U);
    }
    /* Start direct-I/O weight prefetch before graph/pipeline setup so NVMe fills the RAM ring
     * in parallel with VRAM allocation and pipeline preparation. */
    void *early_stream = nullptr;
    if (!prog->dry_run && prog->model->format_vt && prog->model->format_reader &&
        prog->model->format_vt->stream_begin && prog->model->format_vt->stream_tensor &&
        prog->model->format_vt->stream_end && placement_has_offhost_store(prog)) {
        early_stream = prog->model->format_vt->stream_begin(prog->model->format_reader,
                                                            prog->cfg.disk_io_threads);
    }
    fail_rc = prepare_program_plans(prog, latent_kv, allow_host_fb);
    if (fail_rc == VELRI_RC_OK) {
        fail_rc = prepare_program_disk_tables(prog);
    }
    if (fail_rc != VELRI_RC_OK) {
        if (early_stream) {
            prog->model->format_vt->stream_end(early_stream);
        }
        goto fail;
    }

    uint64_t total_weight_bytes = 0ULL;
    if (!prog->dry_run) {
        fail_rc = bind_program_weights(prog, early_stream, progress_cb, progress_ctx,
                                       &total_weight_bytes);
        if (fail_rc != VELRI_RC_OK) {
            goto fail;
        }
    }
    fail_rc = compute_program_memory_report(prog);
    if (fail_rc != VELRI_RC_OK) {
        velri_rt_ctx_set_error(ctx, "program_prepare: failed computing memory report");
        goto fail;
    }

    if (progress_cb) {
        progress_cb(progress_ctx, VELRI_PREPARE_STAGE_DONE, total_weight_bytes, total_weight_bytes,
                    prog->decode_manifest.num_weights, prog->decode_manifest.num_weights);
    }

    *out_prog = prog;
    return VELRI_RC_OK;

fail:
    program_cleanup_partial(prog);
    velri_rt_release_child(&model->live_programs);
    velri_rt_release_child(&ctx->live_children);
    return fail_rc;
}

velri_rc velri_program_destroy(velri_program *prog) {
    if (!prog) {
        return VELRI_RC_OK;
    }
    if (!velri_rt_try_acquire_exclusive(&prog->live_sessions)) {
        uint32_t ls = atomic_load_explicit(&prog->live_sessions, memory_order_acquire) &
                      ~VELRI_EXCLUSIVE_BIT;
        velri_rt_ctx_set_error(prog->ctx,
                               "program_destroy: cannot destroy program with %u live session(s)",
                               ls);
        return VELRI_RC_ERR_BUSY;
    }
    velri_model *model = prog->model;
    velri_ctx *ctx = prog->ctx;
    program_cleanup_partial(prog);
    velri_rt_release_child(&model->live_programs);
    velri_rt_release_child(&ctx->live_children);
    return VELRI_RC_OK;
}

velri_rc velri_program_memory_report(const velri_program *prog,
                                     velri_program_mem_report *out_report) {
    if (!prog || !out_report) {
        return VELRI_RC_ERR_INVALID;
    }
    *out_report = prog->mem_report;
    return VELRI_RC_OK;
}

static void format_dev_store_name(const velri_context *ctx, uint32_t dev_id, char *out,
                                  size_t cap) {
    velri_device_caps caps;
    if (velri_context_device_caps(ctx, dev_id, &caps) != VELRI_OK) {
        snprintf(out, cap, "dev:%u", dev_id);
        return;
    }
    if (caps.is_host_memory) {
        snprintf(out, cap, "ram:0");
        return;
    }
    uint32_t vram_idx = 0U;
    if (velri_placement_vram_index(ctx, dev_id, &vram_idx)) {
        snprintf(out, cap, "vram:%u", vram_idx);
    } else {
        snprintf(out, cap, "dev:%u", dev_id);
    }
}

size_t velri_program_inspect(const velri_program *prog, char *out_buf, size_t out_cap) {
    if (!prog || !out_buf || out_cap == 0U) {
        return 0U;
    }
    velri_text_writer text = {.buf = out_buf, .cap = out_cap};
    text.pos = velri_placement_format_inspect(&prog->placement, prog->model->desc.num_hidden_layers,
                                               nullptr, out_buf, out_cap);

    const velri_program_mem_report *mr = &prog->mem_report;
    velri_inspect_memory_summary(
        &text, mr->total_physical_bytes, mr->disk_bytes, mr->ram_staging_bytes,
        (uint64_t)mr->num_ram_transfers_decode + mr->num_ram_transfers_prefill);
    for (uint32_t d = 0U; d < mr->num_devices; ++d) {
        velri_inspect_memory_device(&text, prog->ctx->vl_ctx, &mr->devices[d]);
    }
    if (mr->num_replicated_weights > 0U) {
        velri_text_appendf(&text,
                           "  [warn] %u tied/shared weight(s) duplicated across devices (+%zu B):\n",
                           mr->num_replicated_weights, mr->replicated_weight_bytes);
        uint32_t shown = (mr->num_replicated_weights < VELRI_PROGRAM_MAX_REPLICATED_WEIGHTS)
                             ? mr->num_replicated_weights
                             : (uint32_t)VELRI_PROGRAM_MAX_REPLICATED_WEIGHTS;
        for (uint32_t i = 0U; i < shown; ++i) {
            const velri_replicated_weight_info *ri = &mr->replicated_weights[i];
            char src_s[24], dst_s[24];
            format_dev_store_name(prog->ctx->vl_ctx, ri->source_device_id, src_s, sizeof(src_s));
            format_dev_store_name(prog->ctx->vl_ctx, ri->replica_device_id, dst_s, sizeof(dst_s));
            velri_text_appendf(&text, "    %s (%s) -> %s (%s) | %zu B\n", ri->source_name, src_s,
                               ri->name, dst_s, ri->byte_size);
        }
        if (mr->num_replicated_weights > shown) {
            velri_text_appendf(&text, "    ... (%u more)\n", mr->num_replicated_weights - shown);
        }
    }

    uint32_t dec_ops = 0U;
    uint32_t dec_elided = 0U;
    (void)velri_plan_barrier_stats(prog->decode_plan, &dec_ops, &dec_elided);
    const char *arch_name = prog->model->arch_ops->name;
    if (prog->prefill_plan) {
        uint32_t pre_ops = 0U;
        uint32_t pre_elided = 0U;
        (void)velri_plan_barrier_stats(prog->prefill_plan, &pre_ops, &pre_elided);
        velri_text_appendf(&text,
                        "Program: arch=%s | max_ctx=%u | prefill_chunk=%u | mode=%s "
                        "(shared weights+state) | decode_ops=%u (elided_barriers=%u) | "
                        "prefill_ops=%u (elided_barriers=%u)\n",
                        arch_name, prog->max_ctx, prog->prefill_chunk_size,
                        prog->has_distinct_prefill ? "dual-plan" : "split-decode/prefill", dec_ops,
                        dec_elided, pre_ops, pre_elided);
    } else {
        velri_text_appendf(&text,
                        "Program: arch=%s | max_ctx=%u | prefill_chunk=%u | mode=unified | "
                        "ops=%u (elided_barriers=%u)\n",
                        arch_name, prog->max_ctx, prog->prefill_chunk_size, dec_ops, dec_elided);
    }
    return text.pos;
}

bool velri_program_has_distinct_prefill(const velri_program *prog) {
    return prog ? prog->has_distinct_prefill : false;
}

velri_rc velri_program_default_sampling(const velri_program *prog,
                                        velri_sampling_params *out_params) {
    if (!prog || !out_params) {
        return VELRI_RC_ERR_INVALID;
    }
    *out_params = (velri_sampling_params){
        .temperature = prog->cfg.sampling.temperature,
        .top_p = prog->cfg.sampling.top_p,
        .top_k = prog->cfg.sampling.top_k,
        .min_p = prog->cfg.sampling.min_p,
        .seed = prog->cfg.sampling.seed,
        .reseed = false,
    };
    return VELRI_RC_OK;
}
