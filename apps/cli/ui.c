#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "ui.h"

#include <velri/json.h>

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(_WIN32)
#include <io.h>
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <pthread.h>
#include <unistd.h>
#endif

#define C_RESET  "\x1b[0m"
#define C_BOLD   "\x1b[1m"
#define C_DIM    "\x1b[2m"
#define C_CYAN   "\x1b[36m"
#define C_GREEN  "\x1b[32m"
#define C_YELLOW "\x1b[33m"
#define C_RED    "\x1b[31m"
#define C_BLUE   "\x1b[34m"

#if !defined(_WIN32)
static pthread_mutex_t g_log_mtx = PTHREAD_MUTEX_INITIALIZER;
#else
static SRWLOCK g_log_mtx = SRWLOCK_INIT;
#endif

static void log_lock(void) {
#if !defined(_WIN32)
    pthread_mutex_lock(&g_log_mtx);
#else
    AcquireSRWLockExclusive(&g_log_mtx);
#endif
}

static void log_unlock(void) {
#if !defined(_WIN32)
    pthread_mutex_unlock(&g_log_mtx);
#else
    ReleaseSRWLockExclusive(&g_log_mtx);
#endif
}

void cli_ui_init_term(bool no_color, bool *out_is_tty, bool *out_use_color) {
#if defined(_WIN32)
    bool tty = (_isatty(_fileno(stderr)) != 0);
#else
    bool tty = (isatty(STDERR_FILENO) != 0);
#endif
    bool color = tty && !no_color && (getenv("NO_COLOR") == nullptr);
    if (out_is_tty) *out_is_tty = tty;
    if (out_use_color) *out_use_color = color;
}

static void fmt_bytes(uint64_t bytes, char *buf, size_t cap) {
    const double d = (double)bytes;
    if (bytes >= UINT64_C(1024) * 1024U * 1024U) {
        snprintf(buf, cap, "%.2f GiB", d / (1024.0 * 1024.0 * 1024.0));
    } else if (bytes >= UINT64_C(1024) * 1024U) {
        snprintf(buf, cap, "%.1f MiB", d / (1024.0 * 1024.0));
    } else if (bytes >= 1024U) {
        snprintf(buf, cap, "%.1f KiB", d / 1024.0);
    } else {
        snprintf(buf, cap, "%" PRIu64 " B", bytes);
    }
}

static void fmt_mem_or_host(uint64_t bytes, char *out, size_t cap) {
    if (bytes > 0ULL) fmt_bytes(bytes, out, cap);
    else snprintf(out, cap, "shared/host");
}

static const char *arch_name(velri_arch a) {
    const char *n = velri_arch_name(a);
    return (n && n[0]) ? n : "custom";
}

static const char *dtype_name(velri_type t) {
    switch (t) {
    case VELRI_TYPE_F32:  return "F32";
    case VELRI_TYPE_F16:  return "F16";
    case VELRI_TYPE_BF16: return "BF16";
    case VELRI_TYPE_W8A8: return "W8A8";
    default:              return "Unknown";
    }
}

static bool file_json_sink(void *ctx, const char *data, size_t len) {
    FILE *out = (FILE *)ctx;
    return len == 0U || fwrite(data, 1U, len, out) == len;
}

void cli_ui_print_banner(const char *subcmd, const char *config_label, bool use_color) {
    const char *b = use_color ? C_BOLD C_CYAN : "";
    const char *d = use_color ? C_DIM : "";
    const char *r = use_color ? C_RESET : "";
    fprintf(stderr, "\n%sVelri v%s%s %s(%s) — Native C23 LLM Engine (CPU + Vulkan)%s\n", b,
            velri_version_string(), r, d, subcmd ? subcmd : "cli", r);
    if (config_label && config_label[0]) {
        fprintf(stderr, "Config: %s\n", config_label);
    }
    fputc('\n', stderr);
    fflush(stderr);
}

static void draw_bar(FILE *out, double frac, int width, bool use_color, const char *bar_color) {
    if (frac < 0.0) frac = 0.0;
    if (frac > 1.0) frac = 1.0;
    int filled = (int)(frac * (double)width + 0.5);
    if (filled > width) filled = width;
    if (use_color && bar_color) fputs(bar_color, out);
    fputc('[', out);
    for (int i = 0; i < width; ++i) {
        fputs(i < filled ? "█" : "░", out);
    }
    fputc(']', out);
    if (use_color && bar_color) fputs(C_RESET, out);
}

void cli_prepare_progress_cb(void *user_ctx, velri_prepare_stage stage, uint64_t bytes_done,
                             uint64_t bytes_total, uint32_t tensors_done, uint32_t tensors_total) {
    cli_progress_state *ps = (cli_progress_state *)user_ctx;
    if (!ps) return;
    uint64_t now = velri_monotonic_ns();

    if (stage == VELRI_PREPARE_STAGE_PLAN) {
        ps->plan_start_ns = now;
        if (!ps->quiet && ps->is_tty) {
            fprintf(stderr, "  Preparing graph & device pipelines...");
            fflush(stderr);
        }
        return;
    }

    if (stage == VELRI_PREPARE_STAGE_WEIGHTS) {
        if (!ps->weights_started) {
            ps->weights_started = true;
            ps->weights_start_ns = now;
            if (ps->plan_start_ns > 0ULL && now >= ps->plan_start_ns) {
                ps->plan_ms = (double)(now - ps->plan_start_ns) * 1e-6;
            }
            ps->last_draw_ns = 0ULL;
            ps->last_pct_bucket = UINT32_MAX;
        }
        ps->weight_bytes = bytes_total;
        ps->weight_tensors = tensors_total;
        if (ps->quiet) return;

        double frac = (bytes_total > 0ULL) ? ((double)bytes_done / (double)bytes_total) : 1.0;
        if (frac > 1.0) frac = 1.0;
        double elapsed_s = (double)(now - ps->weights_start_ns) * 1e-9;
        double gbps = (elapsed_s > 1e-4) ? ((double)bytes_done / (1e9 * elapsed_s)) : 0.0;

        bool is_end = (bytes_done >= bytes_total && tensors_done >= tensors_total);
        if (ps->is_tty) {
            if (!is_end && ps->last_draw_ns != 0ULL && (now - ps->last_draw_ns) < 25000000ULL) {
                return;
            }
            ps->last_draw_ns = now;
            char done_s[32], tot_s[32];
            fmt_bytes(bytes_done, done_s, sizeof(done_s));
            fmt_bytes(bytes_total, tot_s, sizeof(tot_s));
            fputs("\r  Weights ", stderr);
            draw_bar(stderr, frac, 30, ps->use_color, C_CYAN);
            fprintf(stderr, " %5.1f%%  %s / %s  %5.2f GB/s  (%u/%u tensors)\x1b[K", frac * 100.0,
                    done_s, tot_s, gbps, tensors_done, tensors_total);
            fflush(stderr);
        } else {
            uint32_t bucket = (uint32_t)(frac * 4.0);
            if ((bucket < 4U && bucket != ps->last_pct_bucket) ||
                (is_end && ps->last_pct_bucket != 4U)) {
                ps->last_pct_bucket = is_end ? 4U : bucket;
                char done_s[32], tot_s[32];
                fmt_bytes(bytes_done, done_s, sizeof(done_s));
                fmt_bytes(bytes_total, tot_s, sizeof(tot_s));
                fprintf(stderr, "  Weights: %5.1f%%  %s / %s  (%.2f GB/s, %u/%u tensors)\n",
                        frac * 100.0, done_s, tot_s, gbps, tensors_done, tensors_total);
                fflush(stderr);
            }
        }
        return;
    }

    if (stage == VELRI_PREPARE_STAGE_DONE) {
        if (ps->weights_started && now >= ps->weights_start_ns) {
            ps->weights_ms = (double)(now - ps->weights_start_ns) * 1e-6;
        } else if (ps->plan_start_ns > 0ULL && now >= ps->plan_start_ns) {
            /* Dry-run mode skips the WEIGHTS stage and jumps straight from PLAN to DONE. */
            ps->plan_ms = (double)(now - ps->plan_start_ns) * 1e-6;
        }
        ps->weight_bytes = bytes_total;
        ps->weight_tensors = tensors_total;
        if (!ps->quiet && ps->is_tty) {
            if (ps->weights_started) {
                char tot_s[32];
                fmt_bytes(bytes_total, tot_s, sizeof(tot_s));
                double gbps =
                    (ps->weights_ms > 0.1) ? ((double)bytes_total / (1e6 * ps->weights_ms)) : 0.0;
                fputs("\r  Weights ", stderr);
                draw_bar(stderr, 1.0, 30, ps->use_color, C_GREEN);
                fprintf(stderr, " 100.0%%  %s  %5.2f GB/s  (%u tensors)\x1b[K\n", tot_s, gbps,
                        tensors_total);
            } else {
                fprintf(stderr, " done (dry-run, %.1f ms)\n", ps->plan_ms);
            }
            fflush(stderr);
        }
    }
}

void cli_ui_print_load_graph(const cli_load_timings *t, uint32_t concurrency, bool use_color) {
    const char *hdr = use_color ? C_BOLD C_CYAN : "";
    const char *dim = use_color ? C_DIM : "";
    const char *rst = use_color ? C_RESET : "";

    double denom = (t->total_ms > 1e-3) ? t->total_ms : 1.0;
    char sess_lbl[32];
    snprintf(sess_lbl, sizeof(sess_lbl), "Session pool (x%u)", concurrency);

    struct {
        const char *label;
        double ms;
    } rows[] = {
        {"Context init", t->ctx_ms},
        {"Container (.vtq)", t->model_ms},
        {"Tokenizer", t->tokenizer_ms},
        {"Plan & Pipelines", t->plan_ms},
        {"Weights -> Device", t->weights_ms},
        {sess_lbl, t->session_ms},
    };

    fprintf(stderr, "\n%sModel Load Timings%s %s(total %.1f ms)%s\n", hdr, rst, dim, t->total_ms,
            rst);
    for (size_t i = 0U; i < sizeof(rows) / sizeof(rows[0]); ++i) {
        double pct = (rows[i].ms / denom) * 100.0;
        fprintf(stderr, "  %-18s : %8.2f ms %s(%5.1f%%)%s", rows[i].label, rows[i].ms, dim, pct,
                rst);
        if (i == 4U && t->weight_bytes > 0ULL && t->weights_ms > 0.1) {
            double gbps = (double)t->weight_bytes / (1e6 * t->weights_ms);
            char sz[32];
            fmt_bytes(t->weight_bytes, sz, sizeof(sz));
            fprintf(stderr, "  %s @ %.2f GB/s", sz, gbps);
        }
        fputc('\n', stderr);
    }
    fflush(stderr);
}

static void format_store_label(bool is_host, bool *seen_ram, uint32_t *vram_idx,
                               const char *empty_val, char *out, size_t cap) {
    if (is_host) {
        if (!*seen_ram) {
            snprintf(out, cap, "ram:0");
            *seen_ram = true;
        } else {
            snprintf(out, cap, "%s", empty_val);
        }
    } else {
        snprintf(out, cap, "vram:%u", (*vram_idx)++);
    }
}

static void format_ctx_device_store(const velri_ctx *ctx, uint32_t dev_id, char *out, size_t cap) {
    velri_device_info di;
    if (velri_ctx_device_info(ctx, dev_id, &di) != VELRI_RC_OK) {
        snprintf(out, cap, "dev:%u", dev_id);
        return;
    }
    if (di.is_host_memory) {
        snprintf(out, cap, "ram:0");
        return;
    }
    uint32_t vram_idx = 0U;
    uint32_t nd = velri_ctx_device_count(ctx);
    for (uint32_t d = 0U; d < dev_id && d < nd; ++d) {
        velri_device_info od;
        if (velri_ctx_device_info(ctx, d, &od) == VELRI_RC_OK && !od.is_host_memory) {
            vram_idx++;
        }
    }
    snprintf(out, cap, "vram:%u", vram_idx);
}

static const char *model_weight_label(const velri_model_desc *md) {
    if (md && md->is_quantized) {
        return "VTQ-Trellis";
    }
    return dtype_name(md ? md->weight_type : VELRI_TYPE_F32);
}

void cli_ui_print_server_info(const velri_ctx *ctx, const velri_model *model,
                              const velri_program *prog, const velri_oai_server *srv,
                              const char *model_path, bool use_color) {
    const char *hdr = use_color ? C_BOLD C_CYAN : "";
    const char *grn = use_color ? C_BOLD C_GREEN : "";
    const char *wrn = use_color ? C_BOLD C_YELLOW : "";
    const char *dim = use_color ? C_DIM : "";
    const char *rst = use_color ? C_RESET : "";

    velri_model_desc md;
    memset(&md, 0, sizeof(md));
    (void)velri_model_get_desc(model, &md);

    velri_program_mem_report mr;
    memset(&mr, 0, sizeof(mr));
    bool uses_batch = false;
    if (velri_oai_server_memory_report(srv, &mr, &uses_batch) != VELRI_RC_OK) {
        (void)velri_program_memory_report(prog, &mr);
    }

    velri_sampling_params sp;
    memset(&sp, 0, sizeof(sp));
    (void)velri_program_default_sampling(prog, &sp);

    uint32_t conc = velri_oai_server_concurrency(srv);
    if (conc == 0U) conc = 1U;

    fprintf(stderr, "\n%sModel & Hardware%s\n", hdr, rst);
    fprintf(stderr, "  Model          : %s (%s, %s)\n", model_path ? model_path : "(unknown)",
            arch_name(md.arch), model_weight_label(&md));
    fprintf(stderr,
            "  Architecture   : layers=%u, hidden=%u, heads=%u/%u (head_dim=%u), ffn=%u, vocab=%u\n",
            md.num_hidden_layers, md.hidden_size, md.num_attention_heads, md.num_key_value_heads,
            md.head_dim, md.intermediate_size, md.vocab_size);
    fprintf(stderr, "  Context        : max_ctx=%u, prefill_chunk=%u%s\n", mr.max_ctx,
            mr.prefill_chunk_size, mr.has_distinct_prefill_plan ? " (dual prefill/decode plans)" : "");
    fprintf(stderr, "  Default sample : temp=%.2f, top_p=%.2f, top_k=%u, min_p=%.2f\n",
            (double)sp.temperature, (double)sp.top_p, sp.top_k, (double)sp.min_p);

    uint32_t ndev = velri_ctx_device_count(ctx);
    uint32_t vram_idx = 0U;
    bool seen_ram = false;
    for (uint32_t d = 0U; d < ndev; ++d) {
        velri_device_info di;
        if (velri_ctx_device_info(ctx, d, &di) != VELRI_RC_OK) continue;
        char store_s[24];
        format_store_label(di.is_host_memory, &seen_ram, &vram_idx, "-", store_s, sizeof(store_s));
        char mem_s[32];
        fmt_mem_or_host(di.total_memory_bytes, mem_s, sizeof(mem_s));
        if (di.worker_count > 0U) {
            fprintf(stderr, "  Device [%u]     : %s:%u (store=%s) — %s (%s, workers=%u)\n",
                    di.device_id, di.backend_name, di.local_index, store_s, di.device_name, mem_s,
                    di.worker_count);
        } else {
            fprintf(stderr, "  Device [%u]     : %s:%u (store=%s) — %s (%s)\n", di.device_id,
                    di.backend_name, di.local_index, store_s, di.device_name, mem_s);
        }
    }

    char tot_s[32];
    fmt_bytes((uint64_t)mr.total_physical_bytes, tot_s, sizeof(tot_s));
    if (uses_batch) {
        fprintf(stderr, "  Memory Plan    : total(paged-batch, conc=%u)=%s", conc, tot_s);
    } else if (conc > 1U) {
        fprintf(stderr, "  Memory Plan    : total(per-session, conc=%u)=%s", conc, tot_s);
    } else {
        fprintf(stderr, "  Memory Plan    : total=%s", tot_s);
    }
    for (uint32_t i = 0U; i < mr.num_devices; ++i) {
        const velri_program_device_mem *dm = &mr.devices[i];
        if (dm->weight_bytes == 0U && dm->state_bytes == 0U && dm->scratch_packed_bytes == 0U &&
            dm->input_output_bytes == 0U) {
            continue;
        }
        velri_device_info di;
        const char *bname = "dev";
        uint32_t lidx = dm->device_id;
        if (velri_ctx_device_info(ctx, dm->device_id, &di) == VELRI_RC_OK) {
            bname = di.backend_name;
            lidx = di.local_index;
        }
        char ws[32], ss[32], scs[32];
        fmt_bytes((uint64_t)dm->weight_bytes, ws, sizeof(ws));
        fmt_bytes((uint64_t)dm->state_bytes, ss, sizeof(ss));
        fmt_bytes((uint64_t)dm->scratch_packed_bytes, scs, sizeof(scs));
        fprintf(stderr, " | %s:%u(w=%s, kv=%s, scratch=%s)", bname, lidx, ws, ss, scs);
    }
    if (mr.disk_bytes > 0U) {
        char ds[32];
        fmt_bytes((uint64_t)mr.disk_bytes, ds, sizeof(ds));
        fprintf(stderr, " | disk=%s", ds);
    }
    fputc('\n', stderr);

    /* Surface any out-of-range layer selector warnings from the structured memory report. */
    if (mr.num_out_of_range_selectors > 0U) {
        uint32_t shown = (mr.num_out_of_range_selectors < VELRI_PROGRAM_MAX_OUT_OF_RANGE_SELECTORS)
                             ? mr.num_out_of_range_selectors
                             : (uint32_t)VELRI_PROGRAM_MAX_OUT_OF_RANGE_SELECTORS;
        for (uint32_t i = 0U; i < shown; ++i) {
            const velri_out_of_range_selector_info *oi = &mr.out_of_range_selectors[i];
            fprintf(stderr,
                    "\n%sWarning%s: layer selector \"%s\" references layer %u (model has %u "
                    "layers; out-of-range layers ignored)\n",
                    wrn, rst, oi->raw_key, oi->max_layer, md.num_hidden_layers);
        }
        if (mr.num_out_of_range_selectors > shown) {
            fprintf(stderr, "  ... (%u more out-of-range layer selector(s))\n",
                    mr.num_out_of_range_selectors - shown);
        }
    }

    if (mr.num_replicated_weights > 0U) {
        char dup_s[32];
        fmt_bytes((uint64_t)mr.replicated_weight_bytes, dup_s, sizeof(dup_s));
        fprintf(stderr,
                "\n%sWarning%s: %u tied/shared weight(s) duplicated across devices (+%s)\n", wrn,
                rst, mr.num_replicated_weights, dup_s);
        uint32_t shown = (mr.num_replicated_weights < VELRI_PROGRAM_MAX_REPLICATED_WEIGHTS)
                             ? mr.num_replicated_weights
                             : (uint32_t)VELRI_PROGRAM_MAX_REPLICATED_WEIGHTS;
        for (uint32_t i = 0U; i < shown; ++i) {
            const velri_replicated_weight_info *ri = &mr.replicated_weights[i];
            char src_s[24], dst_s[24], sz_s[32];
            format_ctx_device_store(ctx, ri->source_device_id, src_s, sizeof(src_s));
            format_ctx_device_store(ctx, ri->replica_device_id, dst_s, sizeof(dst_s));
            fmt_bytes((uint64_t)ri->byte_size, sz_s, sizeof(sz_s));
            fprintf(stderr, "  %s (%s) -> %s (%s)  [%s]\n", ri->source_name, src_s, ri->name,
                    dst_s, sz_s);
        }
        if (mr.num_replicated_weights > shown) {
            fprintf(stderr, "  ... (%u more)\n", mr.num_replicated_weights - shown);
        }
        if (md.tie_word_embeddings) {
            fprintf(stderr,
                    "  %sHint: model has tie_word_embeddings=true; put 'input-layer' and 'lm-head' "
                    "on the same 'store' to keep a single copy.%s\n",
                    dim, rst);
        } else {
            fprintf(stderr,
                    "  %sHint: place scopes that share weights on the same 'store' to avoid "
                    "duplication.%s\n",
                    dim, rst);
        }
    }

    const char *host = velri_oai_server_host(srv);
    uint16_t port = velri_oai_server_bound_port(srv);
    fprintf(stderr, "\n%sOpenAI-Compatible Server Ready%s\n", grn, rst);
    fprintf(stderr, "  Listen URL     : http://%s:%u\n", host, (unsigned)port);
    fprintf(stderr, "  Model ID       : %s\n", velri_oai_server_model_id(srv));
    fprintf(stderr, "  Concurrency    : %u max concurrent request(s)%s\n", conc,
            uses_batch ? " (shared paged-KV batch engine)" : "");
    fprintf(stderr, "  Endpoints      : POST /v1/chat/completions\n");
    fprintf(stderr, "                   POST /v1/completions\n");
    fprintf(stderr, "                   GET  /v1/models\n");
    fprintf(stderr, "                   GET  /health\n");
    fprintf(stderr, "\n%sWaiting for requests (Ctrl+C to stop)...%s\n\n", dim, rst);
    fflush(stderr);
}

void cli_oai_request_log_cb(void *user_ctx, const velri_oai_request_stats *st) {
    if (!st) return;
    bool use_color = user_ctx ? *(const bool *)user_ctx : false;

    time_t now = time(nullptr);
    struct tm lt;
    memset(&lt, 0, sizeof(lt));
#if defined(_WIN32)
    localtime_s(&lt, &now);
#else
    localtime_r(&now, &lt);
#endif
    char tbuf[16];
    snprintf(tbuf, sizeof(tbuf), "%02d:%02d:%02d", lt.tm_hour, lt.tm_min, lt.tm_sec);

    const char *st_col = "";
    if (use_color) {
        st_col = (st->http_status >= 200 && st->http_status < 300) ? C_GREEN
                 : (st->http_status >= 400 && st->http_status < 500) ? C_YELLOW
                                                                      : C_RED;
    }
    const char *cyn = use_color ? C_CYAN : "";
    const char *dim = use_color ? C_DIM : "";
    const char *rst = use_color ? C_RESET : "";

    log_lock();
    fprintf(stderr, "%s[%s]%s #%" PRIu64 " %s %s [%s] %s%d%s (%s)\n", dim, tbuf, rst,
            st->request_id, st->method, st->endpoint, st->stream ? "stream" : "sync", st_col,
            st->http_status, rst, st->finish_reason[0] ? st->finish_reason : "-");
    if (st->prompt_tokens > 0U || st->completion_tokens > 0U) {
        fprintf(stderr, "           %sPrefill%s: %5u tok | %8.2f ms | %8.2f tok/s | TTFT: %.2f ms\n",
                cyn, rst, st->prompt_tokens, st->prefill_ms, st->prefill_tok_s, st->ttft_ms);
        if (st->decode_steps > 0U) {
            fprintf(stderr,
                    "           %sDecode %s: %5u tok | %8.2f ms | %8.2f tok/s | Total: %.2f ms\n",
                    cyn, rst, st->decode_steps, st->decode_ms, st->decode_tok_s, st->total_ms);
        } else {
            fprintf(stderr,
                    "           %sDecode %s: %5u tok |      n/a    |        n/a     | Total: %.2f ms\n",
                    cyn, rst, st->completion_tokens, st->total_ms);
        }
    }
    fflush(stderr);
    log_unlock();
}

/* ---- Pure Data Output for `velri inspect` (stdout only) ---- */

static void fput_devices_json(FILE *out, const velri_ctx *ctx, bool include_spec) {
    uint32_t ndev = velri_ctx_device_count(ctx);
    uint32_t vram_idx = 0U;
    bool seen_ram = false;
    bool first = true;
    for (uint32_t d = 0U; d < ndev; ++d) {
        velri_device_info di;
        if (velri_ctx_device_info(ctx, d, &di) != VELRI_RC_OK) continue;
        if (!first) fputc(',', out);
        first = false;
        char store_s[24];
        format_store_label(di.is_host_memory, &seen_ram, &vram_idx, "", store_s, sizeof(store_s));
        fprintf(out, "{\"device_id\":%u", di.device_id);
        if (include_spec) {
            char spec[64];
            snprintf(spec, sizeof(spec), "%s:%u", di.backend_name, di.local_index);
            fputs(",\"spec\":", out);
            (void)velri_json_write_str(spec, strlen(spec), file_json_sink, out);
        }
        fputs(",\"store\":", out);
        (void)velri_json_write_str(store_s, strlen(store_s), file_json_sink, out);
        fputs(",\"backend\":", out);
        (void)velri_json_write_str(di.backend_name, strlen(di.backend_name), file_json_sink, out);
        fprintf(out, ",\"local_index\":%u,\"name\":", di.local_index);
        (void)velri_json_write_str(di.device_name, strlen(di.device_name), file_json_sink, out);
        fprintf(out,
                ",\"is_host_memory\":%s,\"is_uma\":%s,\"total_memory_bytes\":%" PRIu64
                ",\"worker_count\":%u}",
                di.is_host_memory ? "true" : "false", di.is_uma ? "true" : "false",
                di.total_memory_bytes, di.worker_count);
    }
}

void cli_ui_print_inspect_devices(const velri_ctx *ctx, bool as_json) {
    if (as_json) {
        fputs("{\"devices\":[", stdout);
        fput_devices_json(stdout, ctx, true);
        fputs("]}\n", stdout);
        fflush(stdout);
        return;
    }

    uint32_t ndev = velri_ctx_device_count(ctx);
    uint32_t vram_idx = 0U;
    bool seen_ram = false;
    printf("Velri Devices (%u):\n", ndev);
    for (uint32_t d = 0U; d < ndev; ++d) {
        velri_device_info di;
        if (velri_ctx_device_info(ctx, d, &di) != VELRI_RC_OK) continue;
        char spec[64], store_s[24], mem_s[32];
        snprintf(spec, sizeof(spec), "%s:%u", di.backend_name, di.local_index);
        format_store_label(di.is_host_memory, &seen_ram, &vram_idx, "-", store_s, sizeof(store_s));
        fmt_mem_or_host(di.total_memory_bytes, mem_s, sizeof(mem_s));
        printf("  [%u] %-10s store=%-7s %s (mem=%s, host=%s, uma=%s", di.device_id, spec, store_s,
               di.device_name, mem_s, di.is_host_memory ? "yes" : "no", di.is_uma ? "yes" : "no");
        if (di.worker_count > 0U) printf(", workers=%u", di.worker_count);
        printf(")\n");
    }
    fflush(stdout);
}

void cli_ui_print_inspect_program(const velri_ctx *ctx, const velri_model *model,
                                  velri_program *prog, const velri_server_config *srv_cfg,
                                  const char *model_path, const cli_load_timings *timings,
                                  bool as_json) {
    velri_model_desc md;
    memset(&md, 0, sizeof(md));
    (void)velri_model_get_desc(model, &md);

    velri_program_mem_report mr;
    memset(&mr, 0, sizeof(mr));
    (void)velri_program_memory_report(prog, &mr);

    velri_server_config eff_srv;
    if (srv_cfg) {
        eff_srv = *srv_cfg;
    } else {
        (void)velri_config_get_server(nullptr, &eff_srv);
    }
    uint32_t srv_conc = eff_srv.max_concurrent_requests ? eff_srv.max_concurrent_requests : 1U;
    velri_program_mem_report srv_mr = mr;
    bool srv_uses_batch = false;
    if (srv_conc > 1U) {
        velri_batch_options bopts;
        if (velri_oai_batch_options(prog, srv_conc, &bopts) == VELRI_RC_OK &&
            velri_program_batch_memory_report(prog, &bopts, &srv_mr) == VELRI_RC_OK) {
            srv_uses_batch = true;
        }
    }

    velri_sampling_params sp;
    memset(&sp, 0, sizeof(sp));
    (void)velri_program_default_sampling(prog, &sp);

    if (as_json) {
        const char *mpath = model_path ? model_path : "";
        const char *aname = arch_name(md.arch);
        const char *wlbl = model_weight_label(&md);
        fputs("{\"model\":{\"path\":", stdout);
        (void)velri_json_write_str(mpath, strlen(mpath), file_json_sink, stdout);
        fputs(",\"arch\":", stdout);
        (void)velri_json_write_str(aname, strlen(aname), file_json_sink, stdout);
        fputs(",\"weight_type\":", stdout);
        (void)velri_json_write_str(wlbl, strlen(wlbl), file_json_sink, stdout);
        fprintf(stdout,
                ",\"is_quantized\":%s,\"layers\":%u,\"hidden_size\":%u,\"attention_heads\":%u,"
                "\"kv_heads\":%u,\"head_dim\":%u,\"intermediate_size\":%u,\"vocab_size\":%u,"
                "\"max_position_embeddings\":%u,\"tie_word_embeddings\":%s},"
                "\"context\":{\"max_ctx\":%u,\"prefill_chunk_size\":%u,"
                "\"distinct_prefill_plan\":%s},"
                "\"sampling\":{\"temperature\":%.4f,\"top_p\":%.4f,\"top_k\":%u,\"min_p\":%.4f},"
                "\"server\":{\"host\":",
                md.is_quantized ? "true" : "false", md.num_hidden_layers, md.hidden_size,
                md.num_attention_heads, md.num_key_value_heads, md.head_dim, md.intermediate_size,
                md.vocab_size, md.max_position_embeddings, md.tie_word_embeddings ? "true" : "false",
                mr.max_ctx, mr.prefill_chunk_size, mr.has_distinct_prefill_plan ? "true" : "false",
                (double)sp.temperature, (double)sp.top_p, sp.top_k, (double)sp.min_p);
        (void)velri_json_write_str(eff_srv.host, strlen(eff_srv.host), file_json_sink, stdout);
        fprintf(stdout, ",\"port\":%u,\"max_concurrent_requests\":%u,\"mode\":\"%s\"},\"devices\":[",
                (unsigned)eff_srv.port, srv_conc,
                srv_uses_batch ? "paged-batch" : "single-session");

        fput_devices_json(stdout, ctx, false);

        fprintf(stdout,
                "],\"memory\":{\"total_physical_bytes\":%zu,\"server_total_physical_bytes\":%zu,"
                "\"disk_bytes\":%zu,"
                "\"ram_staging_bytes\":%zu,\"ram_transfers_decode\":%u,\"ram_transfers_prefill\":%u,"
                "\"num_replicated_weights\":%u,\"replicated_weight_bytes\":%zu,"
                "\"replicated_weights\":[",
                mr.total_physical_bytes, srv_mr.total_physical_bytes, mr.disk_bytes,
                mr.ram_staging_bytes, mr.num_ram_transfers_decode, mr.num_ram_transfers_prefill,
                mr.num_replicated_weights, mr.replicated_weight_bytes);
        uint32_t r_shown = (mr.num_replicated_weights < VELRI_PROGRAM_MAX_REPLICATED_WEIGHTS)
                               ? mr.num_replicated_weights
                               : (uint32_t)VELRI_PROGRAM_MAX_REPLICATED_WEIGHTS;
        for (uint32_t i = 0U; i < r_shown; ++i) {
            const velri_replicated_weight_info *ri = &mr.replicated_weights[i];
            char src_s[24], dst_s[24];
            format_ctx_device_store(ctx, ri->source_device_id, src_s, sizeof(src_s));
            format_ctx_device_store(ctx, ri->replica_device_id, dst_s, sizeof(dst_s));
            if (i > 0U) fputc(',', stdout);
            fputs("{\"source\":", stdout);
            (void)velri_json_write_str(ri->source_name, strlen(ri->source_name), file_json_sink,
                                       stdout);
            fputs(",\"replica\":", stdout);
            (void)velri_json_write_str(ri->name, strlen(ri->name), file_json_sink, stdout);
            fputs(",\"source_store\":", stdout);
            (void)velri_json_write_str(src_s, strlen(src_s), file_json_sink, stdout);
            fputs(",\"replica_store\":", stdout);
            (void)velri_json_write_str(dst_s, strlen(dst_s), file_json_sink, stdout);
            fprintf(stdout, ",\"byte_size\":%zu}", ri->byte_size);
        }
        fputs("],\"out_of_range_selectors\":[", stdout);
        uint32_t o_shown = (mr.num_out_of_range_selectors < VELRI_PROGRAM_MAX_OUT_OF_RANGE_SELECTORS)
                               ? mr.num_out_of_range_selectors
                               : (uint32_t)VELRI_PROGRAM_MAX_OUT_OF_RANGE_SELECTORS;
        for (uint32_t i = 0U; i < o_shown; ++i) {
            const velri_out_of_range_selector_info *oi = &mr.out_of_range_selectors[i];
            if (i > 0U) fputc(',', stdout);
            fputs("{\"key\":", stdout);
            (void)velri_json_write_str(oi->raw_key, strlen(oi->raw_key), file_json_sink, stdout);
            fprintf(stdout, ",\"max_layer\":%u}", oi->max_layer);
        }
        fputs("],\"per_device\":[", stdout);
        for (uint32_t i = 0U; i < mr.num_devices; ++i) {
            const velri_program_device_mem *dm = &mr.devices[i];
            if (i > 0U) fputc(',', stdout);
            fprintf(stdout,
                    "{\"device_id\":%u,\"is_uma\":%s,\"weight_bytes\":%zu,\"state_bytes\":%zu,"
                    "\"input_output_bytes\":%zu,\"scratch_packed_bytes\":%zu,"
                    "\"allocator_overhead_bytes\":%zu}",
                    dm->device_id, dm->is_uma ? "true" : "false", dm->weight_bytes, dm->state_bytes,
                    dm->input_output_bytes, dm->scratch_packed_bytes,
                    dm->allocator_overhead_bytes);
        }
        fprintf(stdout,
                "]},\"load_ms\":{\"context\":%.2f,\"container\":%.2f,\"plan\":%.2f,"
                "\"weights\":%.2f,\"total\":%.2f}}\n",
                timings ? timings->ctx_ms : 0.0, timings ? timings->model_ms : 0.0,
                timings ? timings->plan_ms : 0.0, timings ? timings->weights_ms : 0.0,
                timings ? timings->total_ms : 0.0);
        fflush(stdout);
        return;
    }

    /* Human-readable inspect report on stdout (growable buffer prevents silent truncation). */
    size_t cap = 16384U;
    char *ibuf = nullptr;
    size_t n = 0U;
    for (;;) {
        char *nb = (char *)realloc(ibuf, cap);
        if (!nb) break;
        ibuf = nb;
        n = velri_program_inspect(prog, ibuf, cap);
        if (n + 1U < cap || cap >= 4U * 1024U * 1024U) break;
        cap *= 2U;
    }
    if (ibuf && n > 0U) {
        fwrite(ibuf, 1U, n, stdout);
        if (ibuf[n - 1U] != '\n') putchar('\n');
    }
    free(ibuf);
    printf("Model Topology:\n");
    printf("  Path         : %s (%s, %s)\n", model_path ? model_path : "(unknown)",
           arch_name(md.arch), model_weight_label(&md));
    printf("  Shape        : layers=%u, hidden=%u, heads=%u/%u (head_dim=%u), ffn=%u, vocab=%u\n",
           md.num_hidden_layers, md.hidden_size, md.num_attention_heads, md.num_key_value_heads,
           md.head_dim, md.intermediate_size, md.vocab_size);
    printf("  Context      : max_ctx=%u, prefill_chunk=%u, distinct_prefill=%s\n", mr.max_ctx,
           mr.prefill_chunk_size, mr.has_distinct_prefill_plan ? "yes" : "no");
    printf("  Sampling     : temp=%.2f, top_p=%.2f, top_k=%u, min_p=%.2f\n",
           (double)sp.temperature, (double)sp.top_p, sp.top_k, (double)sp.min_p);
    if (srv_cfg) {
        printf("Server Config:\n");
        printf("  Listen       : http://%s:%u (max_concurrent_requests=%u)\n", eff_srv.host,
               (unsigned)eff_srv.port, srv_conc);
        if (srv_conc > 1U) {
            char stot_s[32];
            fmt_bytes((uint64_t)srv_mr.total_physical_bytes, stot_s, sizeof(stot_s));
            if (srv_uses_batch) {
                printf("  Server Mem   : %s total (shared paged-KV batch engine, up to %u concurrent requests)\n",
                       stot_s, srv_conc);
            } else {
                printf("  Server Mem   : %s per session (up to %u concurrent requests)\n", stot_s,
                       srv_conc);
            }
        }
    }
    fflush(stdout);
}
