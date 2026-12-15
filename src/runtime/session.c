#include "runtime/runtime_internal.h"

#include <string.h>

static void session_cleanup_partial(velri_session *sess) {
    if (!sess) {
        return;
    }
    if (sess->prefill_slot) {
        velri_slot_destroy(sess->prefill_slot);
    }
    if (sess->decode_slot) {
        velri_slot_destroy(sess->decode_slot);
    }
    velri_sampler_destroy(&sess->sampler);
    velri_os_aligned_free(sess->token_ids_buf);
    velri_os_aligned_free(sess->logits_buf);
    velri_os_aligned_free(sess->disk_staging_buf);
    free(sess->decode_disk_offsets);
    free(sess->decode_disk_handles);
    free(sess->prefill_disk_offsets);
    free(sess->prefill_disk_handles);
    velri_os_aligned_free(sess->ple_row_ids_buf);
    free(sess->decode_ple_offsets);
    free(sess->prefill_ple_offsets);
    velri_os_aligned_free(sess->ple_disk_ids_scratch);
    free(sess->committed_tokens);
    free(sess);
}

static velri_rc prepare_manifest_ple_bindings(const velri_manifest *m, size_t **out_offsets,
                                              size_t *out_total_elems, size_t *io_max_disk_ids) {
    *out_offsets = nullptr;
    *out_total_elems = 0U;
    if (!m) {
        return VELRI_RC_OK;
    }
    for (uint32_t i = 0U; i < m->num_disk_inputs; ++i) {
        const velri_manifest_disk_input *di = &m->disk_inputs[i];
        if (di->kind != VELRI_DISK_INPUT_ROW_IDS) {
            continue;
        }
        if ((size_t)di->max_seq_len > SIZE_MAX / (size_t)di->rows_per_token) {
            return VELRI_RC_ERR_OVERFLOW;
        }
        size_t need = (size_t)di->max_seq_len * (size_t)di->rows_per_token;
        if (need > *io_max_disk_ids) {
            *io_max_disk_ids = need;
        }
    }
    if (m->num_ple_inputs == 0U) {
        return VELRI_RC_OK;
    }
    size_t *offsets = (size_t *)calloc((size_t)m->num_ple_inputs, sizeof(*offsets));
    if (!offsets) {
        return VELRI_RC_ERR_NOMEM;
    }
    size_t cur_off = 0U;
    for (uint32_t i = 0U; i < m->num_ple_inputs; ++i) {
        const velri_manifest_ple_input *pi = &m->ple_inputs[i];
        if ((size_t)pi->n_heads > SIZE_MAX / (size_t)pi->max_seq_len) {
            free(offsets);
            return VELRI_RC_ERR_OVERFLOW;
        }
        size_t elems = (size_t)pi->n_heads * (size_t)pi->max_seq_len;
        if (elems > SIZE_MAX - 15U) {
            free(offsets);
            return VELRI_RC_ERR_OVERFLOW;
        }
        size_t aligned = (elems + 15U) & ~(size_t)15U;
        if (cur_off > SIZE_MAX - aligned) {
            free(offsets);
            return VELRI_RC_ERR_OVERFLOW;
        }
        offsets[i] = cur_off;
        cur_off += aligned;
    }
    *out_offsets = offsets;
    *out_total_elems = cur_off;
    return VELRI_RC_OK;
}

static velri_rc prepare_manifest_disk_bindings(const velri_program *prog, const velri_manifest *m,
                                               size_t **out_offsets, void ***out_handles,
                                               size_t *out_total_floats) {
    *out_offsets = nullptr;
    *out_handles = nullptr;
    *out_total_floats = 0U;
    if (!m || m->num_disk_inputs == 0U) {
        return VELRI_RC_OK;
    }
    size_t *offsets = (size_t *)calloc((size_t)m->num_disk_inputs, sizeof(*offsets));
    void **handles = (void **)calloc((size_t)m->num_disk_inputs, sizeof(*handles));
    if (!offsets || !handles) {
        free(offsets);
        free(handles);
        return VELRI_RC_ERR_NOMEM;
    }
    size_t cur_off = 0U;
    for (uint32_t i = 0U; i < m->num_disk_inputs; ++i) {
        const velri_manifest_disk_input *di = &m->disk_inputs[i];
        void *h = velri_rt_program_find_disk_table(prog, di->name);
        if (!h) {
            free(offsets);
            free(handles);
            return VELRI_RC_ERR_NOT_FOUND;
        }
        if ((size_t)di->max_seq_len > SIZE_MAX / (size_t)di->dim) {
            free(offsets);
            free(handles);
            return VELRI_RC_ERR_OVERFLOW;
        }
        size_t elems = (size_t)di->max_seq_len * (size_t)di->dim;
        if (elems > SIZE_MAX - 15U) {
            free(offsets);
            free(handles);
            return VELRI_RC_ERR_OVERFLOW;
        }
        size_t aligned = (elems + 15U) & ~(size_t)15U;
        if (cur_off > SIZE_MAX - aligned) {
            free(offsets);
            free(handles);
            return VELRI_RC_ERR_OVERFLOW;
        }
        offsets[i] = cur_off;
        handles[i] = h;
        cur_off += aligned;
    }
    *out_offsets = offsets;
    *out_handles = handles;
    *out_total_floats = cur_off;
    return VELRI_RC_OK;
}

static velri_status bind_slot_io(velri_slot *slot, const velri_manifest *m, const size_t *disk_offs,
                                 const size_t *ple_offs, velri_session *sess) {
    velri_status st = VELRI_OK;
    if (m->token_ids_in != VELRI_INVALID_ID) {
        st = velri_slot_bind_host(slot, m->token_ids_in, sess->token_ids_buf, sess->token_ids_bytes);
    }
    for (uint32_t i = 0U; st == VELRI_OK && i < m->num_disk_inputs; ++i) {
        const velri_manifest_disk_input *di = &m->disk_inputs[i];
        size_t bytes = (size_t)di->max_seq_len * (size_t)di->dim * sizeof(float);
        st = velri_slot_bind_host(slot, di->storage_id, sess->disk_staging_buf + disk_offs[i],
                                  bytes);
    }
    for (uint32_t i = 0U; st == VELRI_OK && i < m->num_ple_inputs; ++i) {
        const velri_manifest_ple_input *pi = &m->ple_inputs[i];
        int32_t *base = sess->ple_row_ids_buf + ple_offs[i];
        size_t head_bytes = (size_t)pi->max_seq_len * sizeof(int32_t);
        for (uint32_t h = 0U; st == VELRI_OK && h < pi->n_heads; ++h) {
            st = velri_slot_bind_host(slot, pi->row_ids_in[h],
                                      base + (size_t)h * (size_t)pi->max_seq_len, head_bytes);
        }
    }
    if (st == VELRI_OK) {
        st = velri_slot_bind_host(slot, m->logits_out, sess->logits_buf, sess->logits_bytes);
    }
    return st;
}

/* Pure pre-accept validation: failures here never mutate session KV or sampler state. */
static velri_rc session_validate_step(const velri_session *sess, uint32_t cur_kv,
                                      const int32_t *token_ids, uint32_t num_tokens,
                                      const velri_sampling_params *sampling,
                                      const velri_cancel *cancel, velri_step_result *out_result) {
    velri_ctx *ctx = sess->prog->ctx;
    if (atomic_load_explicit(&sess->needs_reset, memory_order_acquire)) {
        velri_rt_ctx_set_error(ctx,
                               "session_step: session requires velri_session_reset() before continuing");
        return VELRI_RC_ERR_BUSY;
    }
    if (sampling) {
        velri_rc rc = velri_sampler_validate_params(sampling);
        if (rc != VELRI_RC_OK) {
            velri_rt_ctx_set_error(ctx, "session_step: invalid sampling parameters");
            return rc;
        }
    }
    if (num_tokens > sess->max_ctx || cur_kv > sess->max_ctx - num_tokens) {
        velri_rt_ctx_set_error(ctx, "session_step: sequence length (%u + %u) exceeds max_ctx (%u)",
                               cur_kv, num_tokens, sess->max_ctx);
        return VELRI_RC_ERR_OVERFLOW;
    }
    for (uint32_t i = 0U; i < num_tokens; ++i) {
        if (token_ids[i] < 0 || (uint32_t)token_ids[i] >= sess->vocab_size) {
            velri_rt_ctx_set_error(ctx, "session_step: token_ids[%u]=%d out of range [0, %u)", i,
                                   token_ids[i], sess->vocab_size);
            return VELRI_RC_ERR_INVALID;
        }
    }
    if (cancel && velri_cancel_is_requested(&cancel->tok)) {
        out_result->stop_reason = VELRI_STEP_STOP_CANCELLED;
        return VELRI_RC_ERR_CANCELLED;
    }
    return VELRI_RC_OK;
}

static velri_rc session_execute_chunks(velri_session *sess, velri_slot *active_slot,
                                       const velri_manifest *active_manifest,
                                       const size_t *disk_offsets, void *const *disk_handles,
                                       const size_t *ple_offsets, const int32_t *token_ids,
                                       uint32_t num_tokens, velri_cancel_token *vl_cancel,
                                       int32_t *greedy_argmax_out,
                                       const void **borrowed_logits_out, velri_step_result *out) {
    bool any_chunk_committed = false;
    const velri_format_vtable *fvt = sess->prog->model->format_vt;

    while (out->tokens_processed < num_tokens) {
        if (vl_cancel && velri_cancel_is_requested(vl_cancel)) {
            if (any_chunk_committed) {
                atomic_store_explicit(&sess->needs_reset, true, memory_order_release);
            }
            out->stop_reason = VELRI_STEP_STOP_CANCELLED;
            return VELRI_RC_ERR_CANCELLED;
        }

        uint32_t offset = out->tokens_processed;
        uint32_t rem = num_tokens - offset;
        uint32_t chunk = (rem > sess->prefill_chunk_size) ? sess->prefill_chunk_size : rem;
        bool is_last_chunk = (offset + chunk >= num_tokens);
        if (active_manifest->token_ids_in != VELRI_INVALID_ID) {
            memcpy(sess->token_ids_buf, token_ids + offset, (size_t)chunk * sizeof(int32_t));
        }
        for (uint32_t i = 0U; i < active_manifest->num_disk_inputs; ++i) {
            const velri_manifest_disk_input *di = &active_manifest->disk_inputs[i];
            const int32_t *row_ids_ptr = nullptr;
            size_t total_rows = 0U;
            if (di->kind == VELRI_DISK_INPUT_TOKEN_EMBED) {
                row_ids_ptr = token_ids + offset;
                total_rows = (size_t)chunk;
            } else if (di->kind == VELRI_DISK_INPUT_ROW_IDS) {
                if (di->ple_layer_index >= sess->prog->num_ple_hash_plans ||
                    !sess->ple_disk_ids_scratch) {
                    if (any_chunk_committed) {
                        atomic_store_explicit(&sess->needs_reset, true, memory_order_release);
                    }
                    out->stop_reason = VELRI_STEP_STOP_ERROR;
                    velri_rt_ctx_set_error(sess->prog->ctx,
                                           "session_step: missing PLE hash plan for '%s'", di->name);
                    return VELRI_RC_ERR_INVALID;
                }
                velri_ple_hash_chunk(&sess->prog->ple_hash_plans[di->ple_layer_index],
                                     sess->committed_tokens, out->kv_len, token_ids + offset, chunk,
                                     sess->ple_disk_ids_scratch, false, 0U);
                row_ids_ptr = sess->ple_disk_ids_scratch;
                total_rows = (size_t)chunk * (size_t)di->rows_per_token;
            } else {
                continue;
            }
            velri_rc drc = fvt->disk_read_rows(sess->prog->disk_ctx, disk_handles[i], row_ids_ptr,
                                               total_rows,
                                               sess->disk_staging_buf + disk_offsets[i],
                                               (size_t)di->row_dim);
            if (drc != VELRI_RC_OK) {
                if (any_chunk_committed) {
                    atomic_store_explicit(&sess->needs_reset, true, memory_order_release);
                }
                out->stop_reason = VELRI_STEP_STOP_ERROR;
                velri_rt_ctx_set_error(sess->prog->ctx,
                                       "session_step: disk row read failed for '%s' (%s)", di->name,
                                       velri_rc_str(drc));
                return drc;
            }
        }
        for (uint32_t i = 0U; i < active_manifest->num_ple_inputs; ++i) {
            const velri_manifest_ple_input *pi = &active_manifest->ple_inputs[i];
            if (pi->ple_layer_index >= sess->prog->num_ple_hash_plans || !sess->ple_row_ids_buf) {
                if (any_chunk_committed) {
                    atomic_store_explicit(&sess->needs_reset, true, memory_order_release);
                }
                out->stop_reason = VELRI_STEP_STOP_ERROR;
                velri_rt_ctx_set_error(sess->prog->ctx,
                                       "session_step: missing PLE hash plan for layer %u",
                                       pi->ple_layer_index);
                return VELRI_RC_ERR_INVALID;
            }
            velri_ple_hash_chunk(&sess->prog->ple_hash_plans[pi->ple_layer_index],
                                 sess->committed_tokens, out->kv_len, token_ids + offset, chunk,
                                 sess->ple_row_ids_buf + ple_offsets[i], true, pi->max_seq_len);
        }

        velri_step_params sp = {
            .pos_offset_override = (size_t)out->kv_len,
            .has_pos_offset = true,
            .seq_len_override = (size_t)chunk,
            .has_seq_len = true,
            .kv_len_override = (size_t)out->kv_len,
            .has_kv_len = true,
            .skip_outputs = !is_last_chunk,
            .output_argmax_out = is_last_chunk ? greedy_argmax_out : nullptr,
            .output_borrow_out = is_last_chunk ? borrowed_logits_out : nullptr,
        };
        velri_status st = velri_slot_run(active_slot, &sp, vl_cancel);
        out->last_step_transfer_bytes += velri_slot_last_run_transfer_bytes(active_slot);
        out->last_step_wait_ns += velri_slot_last_run_wait_ns(active_slot);
        out->last_step_allocs += velri_slot_last_run_allocs(active_slot);
        out->last_step_graph_replays += velri_slot_last_run_graph_replays(active_slot);

        if (st != VELRI_OK) {
            if (velri_slot_needs_reset(active_slot) || any_chunk_committed) {
                atomic_store_explicit(&sess->needs_reset, true, memory_order_release);
            }
            velri_rc rc = velri_rt_rc_from_vl(st);
            out->stop_reason =
                (st == VELRI_ERR_CANCELLED) ? VELRI_STEP_STOP_CANCELLED : VELRI_STEP_STOP_ERROR;
            if (st != VELRI_ERR_CANCELLED) {
                velri_rt_ctx_set_error(sess->prog->ctx,
                                       "session_step: slot execution failed at offset %u (%s)",
                                       offset, velri_rc_str(rc));
            }
            return rc;
        }

        if (sess->committed_tokens && out->kv_len + chunk <= sess->max_ctx) {
            memcpy(sess->committed_tokens + out->kv_len, token_ids + offset,
                   (size_t)chunk * sizeof(int32_t));
        }
        out->kv_len += chunk;
        atomic_store_explicit(&sess->kv_pos, out->kv_len, memory_order_release);
        out->tokens_processed += chunk;
        any_chunk_committed = true;
    }
    return VELRI_RC_OK;
}

/* ---- Session Public API ---- */

velri_rc velri_session_create(velri_program *prog, const velri_session_options *opts,
                              velri_session **out_sess) {
    if (!out_sess) {
        return VELRI_RC_ERR_INVALID;
    }
    *out_sess = nullptr;
    if (!prog) {
        return VELRI_RC_ERR_INVALID;
    }
    velri_rt_ctx_clear_tls_error(prog->ctx);
    if (prog->dry_run) {
        velri_rt_ctx_set_error(prog->ctx,
                               "session_create: cannot create session from a dry-run program");
        return VELRI_RC_ERR_INVALID;
    }

    if (!velri_rt_try_acquire_child(&prog->live_sessions)) {
        velri_rt_ctx_set_error(prog->ctx, "session_create: program is being destroyed");
        return VELRI_RC_ERR_BUSY;
    }

    velri_session *sess = nullptr;
    velri_rc fail_rc = VELRI_RC_OK;
    size_t chunk_sz = prog->prefill_chunk_size;
    size_t vocab_sz = prog->vocab_size;

    if (chunk_sz > SIZE_MAX / sizeof(int32_t) || vocab_sz > SIZE_MAX / sizeof(float)) {
        velri_rt_ctx_set_error(prog->ctx, "session_create: IO buffer size overflow");
        fail_rc = VELRI_RC_ERR_OVERFLOW;
        goto fail;
    }

    sess = (velri_session *)calloc(1U, sizeof(*sess));
    if (!sess) {
        velri_rt_ctx_set_error(prog->ctx, "session_create: out of memory");
        fail_rc = VELRI_RC_ERR_NOMEM;
        goto fail;
    }
    sess->prog = prog;
    sess->max_ctx = prog->max_ctx;
    sess->prefill_chunk_size = prog->prefill_chunk_size;
    sess->vocab_size = prog->vocab_size;
    sess->sliding_window = prog->model ? prog->model->desc.sliding_window : 0U;
    sess->token_ids_bytes = chunk_sz * sizeof(int32_t);
    sess->logits_bytes = vocab_sz * sizeof(float);
    atomic_init(&sess->kv_pos, 0U);
    atomic_init(&sess->needs_reset, false);
    atomic_init(&sess->in_step, false);

    sess->token_ids_buf = (int32_t *)velri_os_aligned_alloc(64U, sess->token_ids_bytes);
    sess->logits_buf = (float *)velri_os_aligned_alloc(64U, sess->logits_bytes);
    sess->committed_tokens = (int32_t *)calloc((size_t)sess->max_ctx, sizeof(int32_t));
    if (!sess->token_ids_buf || !sess->logits_buf || !sess->committed_tokens) {
        velri_rt_ctx_set_error(prog->ctx, "session_create: out of memory allocating IO buffers");
        fail_rc = VELRI_RC_ERR_NOMEM;
        goto fail;
    }
    memset(sess->token_ids_buf, 0, sess->token_ids_bytes);
    memset(sess->logits_buf, 0, sess->logits_bytes);

    size_t dec_disk_floats = 0U;
    size_t pre_disk_floats = 0U;
    fail_rc = prepare_manifest_disk_bindings(prog, &prog->decode_manifest,
                                             &sess->decode_disk_offsets, &sess->decode_disk_handles,
                                             &dec_disk_floats);
    if (fail_rc == VELRI_RC_OK && prog->prefill_plan) {
        fail_rc = prepare_manifest_disk_bindings(prog, &prog->prefill_manifest,
                                                 &sess->prefill_disk_offsets,
                                                 &sess->prefill_disk_handles, &pre_disk_floats);
    }
    if (fail_rc != VELRI_RC_OK) {
        velri_rt_ctx_set_error(prog->ctx, "session_create: disk input staging setup failed (%s)",
                               velri_rc_str(fail_rc));
        goto fail;
    }
    size_t max_disk_floats = (pre_disk_floats > dec_disk_floats) ? pre_disk_floats : dec_disk_floats;
    if (max_disk_floats > 0U) {
        if (max_disk_floats > SIZE_MAX / sizeof(float)) {
            velri_rt_ctx_set_error(prog->ctx, "session_create: disk staging buffer overflow");
            fail_rc = VELRI_RC_ERR_OVERFLOW;
            goto fail;
        }
        sess->disk_staging_bytes = max_disk_floats * sizeof(float);
        sess->disk_staging_buf = (float *)velri_os_aligned_alloc(64U, sess->disk_staging_bytes);
        if (!sess->disk_staging_buf) {
            velri_rt_ctx_set_error(prog->ctx,
                                   "session_create: out of memory allocating disk staging buffer");
            fail_rc = VELRI_RC_ERR_NOMEM;
            goto fail;
        }
        memset(sess->disk_staging_buf, 0, sess->disk_staging_bytes);
    }

    size_t dec_ple_elems = 0U;
    size_t pre_ple_elems = 0U;
    size_t max_disk_ids = 0U;
    fail_rc = prepare_manifest_ple_bindings(&prog->decode_manifest, &sess->decode_ple_offsets,
                                            &dec_ple_elems, &max_disk_ids);
    if (fail_rc == VELRI_RC_OK && prog->prefill_plan) {
        fail_rc = prepare_manifest_ple_bindings(&prog->prefill_manifest, &sess->prefill_ple_offsets,
                                                &pre_ple_elems, &max_disk_ids);
    }
    if (fail_rc != VELRI_RC_OK) {
        velri_rt_ctx_set_error(prog->ctx, "session_create: PLE row-ID buffer setup failed (%s)",
                               velri_rc_str(fail_rc));
        goto fail;
    }
    size_t max_ple_elems = (pre_ple_elems > dec_ple_elems) ? pre_ple_elems : dec_ple_elems;
    if (max_ple_elems > 0U) {
        if (max_ple_elems > SIZE_MAX / sizeof(int32_t)) {
            fail_rc = VELRI_RC_ERR_OVERFLOW;
            goto fail;
        }
        sess->ple_row_ids_elems = max_ple_elems;
        sess->ple_row_ids_buf =
            (int32_t *)velri_os_aligned_alloc(64U, max_ple_elems * sizeof(int32_t));
        if (!sess->ple_row_ids_buf) {
            fail_rc = VELRI_RC_ERR_NOMEM;
            goto fail;
        }
        memset(sess->ple_row_ids_buf, 0, max_ple_elems * sizeof(int32_t));
    }
    if (max_disk_ids > 0U) {
        if (max_disk_ids > SIZE_MAX / sizeof(int32_t)) {
            fail_rc = VELRI_RC_ERR_OVERFLOW;
            goto fail;
        }
        sess->ple_disk_ids_cap = max_disk_ids;
        sess->ple_disk_ids_scratch =
            (int32_t *)velri_os_aligned_alloc(64U, max_disk_ids * sizeof(int32_t));
        if (!sess->ple_disk_ids_scratch) {
            fail_rc = VELRI_RC_ERR_NOMEM;
            goto fail;
        }
        memset(sess->ple_disk_ids_scratch, 0, max_disk_ids * sizeof(int32_t));
    }

    uint64_t seed =
        velri_rt_default_seed(prog, opts && opts->has_prng_seed, opts ? opts->prng_seed : 0ULL);
    fail_rc = velri_sampler_init(&sess->sampler, prog->vocab_size, seed);
    if (fail_rc != VELRI_RC_OK) {
        velri_rt_ctx_set_error(prog->ctx, "session_create: sampler init failed");
        goto fail;
    }

    velri_status st = velri_slot_create(prog->decode_plan, &sess->decode_slot);
    if (st == VELRI_OK) {
        st = bind_slot_io(sess->decode_slot, &prog->decode_manifest, sess->decode_disk_offsets,
                          sess->decode_ple_offsets, sess);
    }
    if (st != VELRI_OK) {
        velri_rt_ctx_set_error(prog->ctx, "session_create: decode slot setup failed (%s)",
                               velri_rc_str(velri_rt_rc_from_vl(st)));
        fail_rc = velri_rt_rc_from_vl(st);
        goto fail;
    }

    if (prog->prefill_plan) {
        st = velri_slot_create_ex(prog->prefill_plan, sess->decode_slot, VELRI_SLOT_NO_CAPTURE,
                                  &sess->prefill_slot);
        if (st == VELRI_OK) {
            st = bind_slot_io(sess->prefill_slot, &prog->prefill_manifest,
                              sess->prefill_disk_offsets, sess->prefill_ple_offsets, sess);
        }
        if (st != VELRI_OK) {
            velri_rt_ctx_set_error(prog->ctx,
                                   "session_create: shared-state prefill slot setup failed (%s)",
                                   velri_rc_str(velri_rt_rc_from_vl(st)));
            fail_rc = velri_rt_rc_from_vl(st);
            goto fail;
        }
    }

    *out_sess = sess;
    return VELRI_RC_OK;

fail:
    session_cleanup_partial(sess);
    velri_rt_release_child(&prog->live_sessions);
    return fail_rc;
}

velri_rc velri_session_destroy(velri_session *sess) {
    if (!sess) {
        return VELRI_RC_OK;
    }
    bool expected = false;
    if (!atomic_compare_exchange_strong_explicit(&sess->in_step, &expected, true,
                                                 memory_order_acq_rel, memory_order_acquire)) {
        velri_rt_ctx_set_error(sess->prog->ctx,
                               "session_destroy: cannot destroy session during active step");
        return VELRI_RC_ERR_BUSY;
    }
    velri_program *prog = sess->prog;
    session_cleanup_partial(sess);
    velri_rt_release_child(&prog->live_sessions);
    return VELRI_RC_OK;
}

velri_rc velri_session_step(velri_session *sess, const int32_t *token_ids, uint32_t num_tokens,
                            const velri_sampling_params *sampling, velri_cancel *cancel,
                            velri_step_result *out_result) {
    if (!out_result) {
        return VELRI_RC_ERR_INVALID;
    }
    *out_result = (velri_step_result){
        .stop_reason = VELRI_STEP_STOP_ERROR,
        .sampled_token = -1,
    };
    if (!sess || !token_ids || num_tokens == 0U) {
        if (sess) {
            velri_rt_ctx_set_error(sess->prog->ctx,
                                   "session_step: invalid token_ids or num_tokens == 0");
        }
        return VELRI_RC_ERR_INVALID;
    }

    bool expected = false;
    if (!atomic_compare_exchange_strong_explicit(&sess->in_step, &expected, true,
                                                 memory_order_acq_rel, memory_order_acquire)) {
        velri_rt_ctx_set_error(sess->prog->ctx, "session_step: concurrent call on the same session");
        return VELRI_RC_ERR_BUSY;
    }

    uint32_t cur_kv = atomic_load_explicit(&sess->kv_pos, memory_order_relaxed);
    out_result->vocab_size = sess->vocab_size;
    out_result->kv_len = cur_kv;

    velri_rc rc =
        session_validate_step(sess, cur_kv, token_ids, num_tokens, sampling, cancel, out_result);
    if (rc != VELRI_RC_OK) {
        goto done;
    }

    bool use_prefill = (num_tokens > 1U && sess->prefill_slot != nullptr);
    velri_slot *active_slot = use_prefill ? sess->prefill_slot : sess->decode_slot;
    const velri_manifest *active_manifest =
        use_prefill ? &sess->prog->prefill_manifest : &sess->prog->decode_manifest;
    const size_t *active_disk_offs =
        use_prefill ? sess->prefill_disk_offsets : sess->decode_disk_offsets;
    void *const *active_disk_handles =
        use_prefill ? sess->prefill_disk_handles : sess->decode_disk_handles;
    const size_t *active_ple_offs =
        use_prefill ? sess->prefill_ple_offsets : sess->decode_ple_offsets;
    velri_cancel_token *vl_cancel = cancel ? &cancel->tok : nullptr;

    int32_t gpu_argmax = -1;
    const void *borrowed_logits_raw = nullptr;
    bool want_gpu_argmax = (sampling != nullptr && sampling->temperature == 0.0f &&
                            sampling->skip_logits);
    rc = session_execute_chunks(sess, active_slot, active_manifest, active_disk_offs,
                                active_disk_handles, active_ple_offs, token_ids, num_tokens,
                                vl_cancel, want_gpu_argmax ? &gpu_argmax : nullptr,
                                want_gpu_argmax ? nullptr : &borrowed_logits_raw, out_result);
    if (rc != VELRI_RC_OK) {
        goto done;
    }

    int32_t sampled = -1;
    bool skipped_logits = (sampling != nullptr && sampling->skip_logits);
    const float *step_logits =
        borrowed_logits_raw ? (const float *)borrowed_logits_raw : sess->logits_buf;
    if (sampling) {
        if (want_gpu_argmax && gpu_argmax >= 0) {
            if (sampling->reseed) {
                sess->sampler.rng_state = sampling->seed;
            }
            sampled = gpu_argmax;
        } else {
            rc = velri_sampler_sample(&sess->sampler, step_logits, sampling, &sampled);
            if (rc != VELRI_RC_OK) {
                atomic_store_explicit(&sess->needs_reset, true, memory_order_release);
                velri_rt_ctx_set_error(sess->prog->ctx, "session_step: sampling failed (%s)",
                                       velri_rc_str(rc));
                goto done;
            }
        }
    }

    out_result->stop_reason = VELRI_STEP_STOP_OK;
    out_result->logits = skipped_logits ? nullptr : step_logits;
    out_result->sampled_token = sampled;

done:
    atomic_store_explicit(&sess->in_step, false, memory_order_release);
    return rc;
}

velri_rc velri_session_reset(velri_session *sess) {
    if (!sess) {
        return VELRI_RC_ERR_INVALID;
    }
    bool expected = false;
    if (!atomic_compare_exchange_strong_explicit(&sess->in_step, &expected, true,
                                                 memory_order_acq_rel, memory_order_acquire)) {
        velri_rt_ctx_set_error(sess->prog->ctx, "session_reset: concurrent call during active step");
        return VELRI_RC_ERR_BUSY;
    }

    velri_status st = velri_slot_reset(sess->decode_slot);
    bool decode_reset_ok = (st == VELRI_OK);
    if (decode_reset_ok && sess->prefill_slot) {
        st = velri_slot_reset(sess->prefill_slot);
    }
    velri_rc rc = velri_rt_rc_from_vl(st);

    if (st == VELRI_OK) {
        atomic_store_explicit(&sess->kv_pos, 0U, memory_order_release);
        atomic_store_explicit(&sess->needs_reset, false, memory_order_release);
        velri_sampler_reset(&sess->sampler);
    } else {
        if (decode_reset_ok) {
            atomic_store_explicit(&sess->kv_pos, 0U, memory_order_release);
        }
        atomic_store_explicit(&sess->needs_reset, true, memory_order_release);
        velri_rt_ctx_set_error(sess->prog->ctx, "session_reset: slot reset failed (%s)",
                               velri_rc_str(rc));
    }
    atomic_store_explicit(&sess->in_step, false, memory_order_release);
    return rc;
}

uint32_t velri_session_common_prefix(const velri_session *sess, const int32_t *token_ids,
                                     uint32_t num_tokens) {
    if (!sess || !token_ids || num_tokens == 0U || !sess->committed_tokens) {
        return 0U;
    }
    if (atomic_load_explicit(&sess->needs_reset, memory_order_acquire) ||
        atomic_load_explicit(&sess->in_step, memory_order_acquire)) {
        return 0U;
    }
    uint32_t cur_kv = atomic_load_explicit(&sess->kv_pos, memory_order_acquire);
    if (cur_kv == 0U) {
        return 0U;
    }
    /* Models with persistent recurrent state (GDN/PLE/QSA) or wrapped ring-buffered sliding-window
     * KV cannot be rewound earlier than `cur_kv`; only an exact extension at `cur_kv` is valid. */
    if ((sess->prog && sess->prog->has_recurrent_state) ||
        (sess->sliding_window > 0U && cur_kv > sess->sliding_window)) {
        if (num_tokens < cur_kv) {
            return 0U;
        }
        for (uint32_t i = 0U; i < cur_kv; ++i) {
            if (sess->committed_tokens[i] != token_ids[i]) {
                return 0U;
            }
        }
        return cur_kv;
    }
    uint32_t lim = (cur_kv < num_tokens) ? cur_kv : num_tokens;
    uint32_t match = 0U;
    while (match < lim && sess->committed_tokens[match] == token_ids[match]) {
        match++;
    }
    return match;
}

velri_rc velri_session_rewind_to(velri_session *sess, uint32_t prefix_len) {
    if (!sess) {
        return VELRI_RC_ERR_INVALID;
    }
    if (prefix_len == 0U || atomic_load_explicit(&sess->needs_reset, memory_order_acquire)) {
        return velri_session_reset(sess);
    }
    bool expected = false;
    if (!atomic_compare_exchange_strong_explicit(&sess->in_step, &expected, true,
                                                 memory_order_acq_rel, memory_order_acquire)) {
        velri_rt_ctx_set_error(sess->prog->ctx,
                               "session_rewind_to: concurrent call during active step");
        return VELRI_RC_ERR_BUSY;
    }
    uint32_t cur_kv = atomic_load_explicit(&sess->kv_pos, memory_order_acquire);
    if (prefix_len > cur_kv) {
        atomic_store_explicit(&sess->in_step, false, memory_order_release);
        velri_rt_ctx_set_error(sess->prog->ctx,
                               "session_rewind_to: prefix_len (%u) exceeds live kv_len (%u)",
                               prefix_len, cur_kv);
        return VELRI_RC_ERR_INVALID;
    }
    if (sess->prog && sess->prog->has_recurrent_state && prefix_len < cur_kv) {
        atomic_store_explicit(&sess->in_step, false, memory_order_release);
        velri_rt_ctx_set_error(
            sess->prog->ctx,
            "session_rewind_to: partial prefix rewind (%u < %u) is unsupported for recurrent-state models; use velri_session_reset()",
            prefix_len, cur_kv);
        return VELRI_RC_ERR_UNSUPPORTED;
    }
    if (sess->sliding_window > 0U && cur_kv > sess->sliding_window && prefix_len < cur_kv) {
        /* Wrapped ring buffer cannot rewind earlier than `cur_kv`; fall back to clean reset. */
        atomic_store_explicit(&sess->in_step, false, memory_order_release);
        return velri_session_reset(sess);
    }
    atomic_store_explicit(&sess->kv_pos, prefix_len, memory_order_release);
    velri_sampler_reset(&sess->sampler);
    atomic_store_explicit(&sess->in_step, false, memory_order_release);
    return VELRI_RC_OK;
}

bool velri_session_needs_reset(const velri_session *sess) {
    return sess ? atomic_load_explicit(&sess->needs_reset, memory_order_acquire) : false;
}

uint32_t velri_session_kv_len(const velri_session *sess) {
    return sess ? atomic_load_explicit(&sess->kv_pos, memory_order_acquire) : 0U;
}

uint32_t velri_session_max_ctx(const velri_session *sess) {
    return sess ? sess->max_ctx : 0U;
}
