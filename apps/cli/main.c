#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "ui.h"
#include "velri_oai.h"
#include <velri/velri.h>

#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <time.h>
#include <unistd.h>
#endif

static volatile sig_atomic_t g_stop_requested = 0;

static void on_signal(int sig) {
    (void)sig;
    g_stop_requested = 1;
}

static void sleep_ms(uint32_t ms) {
#if defined(_WIN32)
    Sleep(ms);
#else
    struct timespec ts = {
        .tv_sec = (time_t)(ms / 1000U),
        .tv_nsec = (long)((ms % 1000U) * 1000000U),
    };
    (void)nanosleep(&ts, nullptr);
#endif
}

/* ---- Usage & Help ---- */

static void print_root_usage(FILE *out, const char *prog) {
    fprintf(out,
            "Usage:\n"
            "  %s <command> [options]\n\n"
            "Commands:\n"
            "  serve      Start OpenAI-compatible HTTP/SSE server for a model config\n"
            "  inspect    Inspect devices, placement plan, and memory budget (stdout)\n\n"
            "Global Options:\n"
            "  -h, --help       Show help (use '%s <command> --help' for command options)\n"
            "  -V, --version    Show Velri version\n",
            prog, prog);
}

static void print_serve_usage(FILE *out, const char *prog) {
    fprintf(out,
            "Usage:\n"
            "  %s serve -c <config.json|-> [options]\n"
            "  %s serve --config-path <config.json|-> [options]\n\n"
            "Options:\n"
            "  -c, --config-path, -cpath <path|->  Path to Velri JSON config ('-' reads stdin)\n"
            "  --host <addr>                       Override server.host from config\n"
            "  --port <port>                       Override server.port from config\n"
            "  --model-id <name>                   Override exposed OpenAI model ID\n"
            "  --chat-template <name>              Chat template (auto|chatml|llama3|llama2|mistral|gemma|phi3|deepseek|zephyr|raw)\n"
            "  -q, --quiet                         Suppress load banner/timings/progress on stderr\n"
            "  --no-color                          Disable ANSI colors\n"
            "  -h, --help                          Show this help message\n",
            prog, prog);
}

static void print_inspect_usage(FILE *out, const char *prog) {
    fprintf(out,
            "Usage:\n"
            "  %s inspect [options]\n"
            "  %s inspect -c <config.json|-> [--json]\n\n"
            "Options:\n"
            "  -c, --config-path, -cpath <path|->  Optional JSON config ('-' reads stdin)\n"
            "  --json                              Emit machine-readable JSON to stdout\n"
            "  -q, --quiet                         Suppress load progress on stderr\n"
            "  --no-color                          Disable ANSI colors\n"
            "  -h, --help                          Show this help message\n",
            prog, prog);
}

/* ---- Config & Path Helpers ---- */

static char *read_stream_all(FILE *f, size_t *out_len) {
    *out_len = 0U;
    size_t cap = 4096U;
    size_t len = 0U;
    char *buf = (char *)malloc(cap);
    if (!buf) return nullptr;
    for (;;) {
        if (len + 4096U >= cap) {
            if (cap > 32U * 1024U * 1024U) {
                free(buf);
                return nullptr;
            }
            cap *= 2U;
            char *nb = (char *)realloc(buf, cap);
            if (!nb) {
                free(buf);
                return nullptr;
            }
            buf = nb;
        }
        size_t got = fread(buf + len, 1U, cap - len - 1U, f);
        len += got;
        if (got == 0U) {
            if (ferror(f)) {
                free(buf);
                return nullptr;
            }
            break;
        }
    }
    buf[len] = '\0';
    *out_len = len;
    return buf;
}

static char *read_config_source(const char *path, size_t *out_len) {
    if (strcmp(path, "-") == 0) {
        return read_stream_all(stdin, out_len);
    }
    FILE *f = fopen(path, "rb");
    if (!f) return nullptr;
    char *buf = read_stream_all(f, out_len);
    fclose(f);
    return buf;
}

static bool file_exists_readable(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    fclose(f);
    return true;
}

static void resolve_model_path(const char *config_path, const char *raw_model_path, char *out,
                               size_t out_cap) {
    if (!raw_model_path || !raw_model_path[0]) {
        if (out_cap > 0U) out[0] = '\0';
        return;
    }
    if (raw_model_path[0] == '/' || raw_model_path[0] == '\\' ||
        (raw_model_path[0] != '\0' && raw_model_path[1] == ':') ||
        strcmp(config_path, "-") == 0 || file_exists_readable(raw_model_path)) {
        snprintf(out, out_cap, "%s", raw_model_path);
        return;
    }
    const char *last_sep = nullptr;
    for (const char *p = config_path; p && *p != '\0'; ++p) {
        if (*p == '/' || *p == '\\') last_sep = p;
    }
    if (last_sep) {
        size_t dir_len = (size_t)(last_sep - config_path);
        char cand[1024];
        snprintf(cand, sizeof(cand), "%.*s/%s", (int)dir_len, config_path, raw_model_path);
        if (file_exists_readable(cand)) {
            snprintf(out, out_cap, "%s", cand);
            return;
        }
    }
    snprintf(out, out_cap, "%s", raw_model_path);
}

static void derive_model_id(const char *model_path, char *out, size_t out_cap) {
    const char *base = model_path;
    for (const char *p = model_path; p && *p != '\0'; ++p) {
        if (*p == '/' || *p == '\\') base = p + 1;
    }
    if (!base || !base[0]) {
        snprintf(out, out_cap, "velri-model");
        return;
    }
    size_t len = strlen(base);
    if (len > 4U && strcmp(base + len - 4U, ".vtq") == 0) {
        len -= 4U;
    }
    const char *of_pos = nullptr;
    for (size_t i = 0U; i + 4U <= len; ++i) {
        if (memcmp(base + i, "-of-", 4U) == 0) of_pos = base + i;
    }
    if (of_pos && of_pos > base) {
        const char *p = of_pos;
        while (p > base && p[-1] >= '0' && p[-1] <= '9') p--;
        if (p > base && p[-1] == '-') {
            len = (size_t)((p - 1) - base);
        }
    }
    if (len == 0U) {
        snprintf(out, out_cap, "velri-model");
        return;
    }
    if (len >= out_cap) len = out_cap - 1U;
    memcpy(out, base, len);
    out[len] = '\0';
}

static bool match_config_flag(const char *arg, int argc, char **argv, int *io_i,
                              const char **out_path) {
    if (strcmp(arg, "-c") == 0 || strcmp(arg, "--config") == 0 ||
        strcmp(arg, "--config-path") == 0 || strcmp(arg, "-cpath") == 0) {
        if (*io_i + 1 >= argc) {
            fprintf(stderr, "velri: %s requires a file path (or '-' for stdin)\n", arg);
            return false;
        }
        *out_path = argv[++(*io_i)];
        return true;
    }
    if (strncmp(arg, "--config-path=", 14U) == 0) {
        *out_path = arg + 14U;
        return true;
    }
    if (strncmp(arg, "--config=", 9U) == 0) {
        *out_path = arg + 9U;
        return true;
    }
    if (strncmp(arg, "-cpath=", 7U) == 0) {
        *out_path = arg + 7U;
        return true;
    }
    return false;
}

/* ---- Subcommand: `velri serve` ---- */

static int cmd_serve(const char *prog_name, int argc, char **argv) {
    const char *config_path = nullptr;
    const char *override_host = nullptr;
    const char *override_model_id = nullptr;
    const char *override_chat_template = nullptr;
    uint16_t override_port = 0U;
    bool has_override_port = false;
    bool no_color = false;
    bool quiet = false;

    for (int i = 0; i < argc; ++i) {
        const char *arg = argv[i];
        if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
            print_serve_usage(stdout, prog_name);
            return 0;
        }
        if (strcmp(arg, "-c") == 0 || strcmp(arg, "--config") == 0 ||
            strcmp(arg, "--config-path") == 0 || strcmp(arg, "-cpath") == 0 ||
            strncmp(arg, "--config-path=", 14U) == 0 || strncmp(arg, "--config=", 9U) == 0 ||
            strncmp(arg, "-cpath=", 7U) == 0) {
            if (!match_config_flag(arg, argc, argv, &i, &config_path)) return 2;
        } else if (strcmp(arg, "--host") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "velri serve: --host requires an address\n");
                return 2;
            }
            override_host = argv[++i];
        } else if (strcmp(arg, "--port") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "velri serve: --port requires a port number\n");
                return 2;
            }
            const char *pval = argv[++i];
            if (!pval || pval[0] < '0' || pval[0] > '9') {
                fprintf(stderr, "velri serve: invalid port number\n");
                return 2;
            }
            errno = 0;
            char *end = nullptr;
            unsigned long p = strtoul(pval, &end, 10);
            if (errno != 0 || !end || *end != '\0' || p > 65535UL) {
                fprintf(stderr, "velri serve: invalid port number\n");
                return 2;
            }
            override_port = (uint16_t)p;
            has_override_port = true;
        } else if (strcmp(arg, "--model-id") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "velri serve: --model-id requires a name\n");
                return 2;
            }
            override_model_id = argv[++i];
        } else if (strcmp(arg, "--chat-template") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "velri serve: --chat-template requires a template name\n");
                return 2;
            }
            override_chat_template = argv[++i];
        } else if (strcmp(arg, "-q") == 0 || strcmp(arg, "--quiet") == 0) {
            quiet = true;
        } else if (strcmp(arg, "--no-color") == 0) {
            no_color = true;
        } else {
            fprintf(stderr, "velri serve: unknown option '%s'\n\n", arg);
            print_serve_usage(stderr, prog_name);
            return 2;
        }
    }

    if (!config_path || !config_path[0]) {
        fprintf(stderr, "velri serve: missing required -c / --config-path argument\n\n");
        print_serve_usage(stderr, prog_name);
        return 2;
    }

    bool is_tty = false;
    bool use_color = false;
    cli_ui_init_term(no_color, &is_tty, &use_color);
    if (!quiet) {
        cli_ui_print_banner("serve", strcmp(config_path, "-") == 0 ? "<stdin>" : config_path,
                            use_color);
    }

    size_t cfg_len = 0U;
    char *cfg_json = read_config_source(config_path, &cfg_len);
    if (!cfg_json || cfg_len == 0U) {
        fprintf(stderr, "velri serve: failed reading config '%s'\n", config_path);
        free(cfg_json);
        return 1;
    }

    char err_msg[512] = {0};
    velri_config *vcfg = nullptr;
    velri_rc rc = velri_config_parse(cfg_json, cfg_len, &vcfg, err_msg, sizeof(err_msg));
    free(cfg_json);
    cfg_json = nullptr;
    if (rc != VELRI_RC_OK) {
        fprintf(stderr, "velri serve: invalid config '%s': %s\n", config_path,
                err_msg[0] ? err_msg : velri_rc_str(rc));
        return 1;
    }
    velri_server_config srv_cfg;
    rc = velri_config_get_server(vcfg, &srv_cfg);
    if (rc != VELRI_RC_OK) {
        fprintf(stderr, "velri serve: invalid server config '%s': %s\n", config_path,
                velri_rc_str(rc));
        velri_config_destroy(vcfg);
        return 1;
    }
    if (srv_cfg.model_path[0] == '\0') {
        fprintf(stderr, "velri serve: config '%s' is missing required 'model.path'\n", config_path);
        velri_config_destroy(vcfg);
        return 1;
    }

    char resolved_model_path[1024];
    resolve_model_path(config_path, srv_cfg.model_path, resolved_model_path,
                       sizeof(resolved_model_path));

    char model_id[256];
    if (override_model_id && override_model_id[0]) {
        snprintf(model_id, sizeof(model_id), "%s", override_model_id);
    } else {
        derive_model_id(resolved_model_path, model_id, sizeof(model_id));
    }

    cli_load_timings timings;
    memset(&timings, 0, sizeof(timings));
    uint64_t t_all0 = cli_monotonic_ns();

    velri_ctx *ctx = nullptr;
    uint64_t t0 = cli_monotonic_ns();
    rc = velri_ctx_create_from_config(nullptr, vcfg, &ctx, err_msg, sizeof(err_msg));
    timings.ctx_ms = (double)(cli_monotonic_ns() - t0) * 1e-6;
    if (rc != VELRI_RC_OK) {
        fprintf(stderr, "velri serve: context init failed: %s\n",
                err_msg[0] ? err_msg : velri_rc_str(rc));
        velri_config_destroy(vcfg);
        return 1;
    }

    velri_model *model = nullptr;
    t0 = cli_monotonic_ns();
    rc = velri_model_load_file(ctx, resolved_model_path, &model);
    timings.model_ms = (double)(cli_monotonic_ns() - t0) * 1e-6;
    if (rc != VELRI_RC_OK) {
        fprintf(stderr, "velri serve: model load failed ('%s'): %s\n", resolved_model_path,
                velri_ctx_last_error(ctx));
        (void)velri_ctx_destroy(ctx);
        velri_config_destroy(vcfg);
        return 1;
    }

    velri_tokenizer *tok = nullptr;
    t0 = cli_monotonic_ns();
    rc = velri_tokenizer_load_from_model(model, &tok);
    timings.tokenizer_ms = (double)(cli_monotonic_ns() - t0) * 1e-6;
    if (rc != VELRI_RC_OK) {
        fprintf(stderr, "velri serve: tokenizer load failed: %s\n", velri_ctx_last_error(ctx));
        (void)velri_model_destroy(model);
        (void)velri_ctx_destroy(ctx);
        velri_config_destroy(vcfg);
        return 1;
    }

    cli_progress_state prog_ui;
    memset(&prog_ui, 0, sizeof(prog_ui));
    prog_ui.is_tty = is_tty;
    prog_ui.use_color = use_color;
    prog_ui.quiet = quiet;

    velri_program_options popts = {
        .config = vcfg,
        .progress_cb = cli_prepare_progress_cb,
        .progress_ctx = &prog_ui,
    };
    velri_program *prog = nullptr;
    rc = velri_program_prepare(ctx, model, &popts, &prog);
    velri_config_destroy(vcfg);
    vcfg = nullptr;
    if (rc != VELRI_RC_OK) {
        if (!quiet && is_tty) fputc('\n', stderr);
        fprintf(stderr, "velri serve: program prepare failed: %s\n", velri_ctx_last_error(ctx));
        velri_tokenizer_destroy(tok);
        (void)velri_model_destroy(model);
        (void)velri_ctx_destroy(ctx);
        return 1;
    }
    timings.plan_ms = prog_ui.plan_ms;
    timings.weights_ms = prog_ui.weights_ms;
    timings.weight_bytes = prog_ui.weight_bytes;
    timings.weight_tensors = prog_ui.weight_tensors;

    velri_oai_config oai_cfg = {
        .host = (override_host && override_host[0]) ? override_host : srv_cfg.host,
        .port = has_override_port ? override_port : srv_cfg.port,
        .max_concurrent_requests = srv_cfg.max_concurrent_requests,
        .model_id = model_id,
        .chat_template = override_chat_template,
        .on_request = cli_oai_request_log_cb,
        .on_request_ctx = &use_color,
    };
    velri_oai_server *srv = nullptr;
    t0 = cli_monotonic_ns();
    rc = velri_oai_server_create(prog, tok, &oai_cfg, &srv, err_msg, sizeof(err_msg));
    timings.session_ms = (double)(cli_monotonic_ns() - t0) * 1e-6;
    timings.total_ms = (double)(cli_monotonic_ns() - t_all0) * 1e-6;
    if (rc != VELRI_RC_OK) {
        fprintf(stderr, "velri serve: OAI server init failed: %s\n",
                err_msg[0] ? err_msg : velri_rc_str(rc));
        (void)velri_program_destroy(prog);
        velri_tokenizer_destroy(tok);
        (void)velri_model_destroy(model);
        (void)velri_ctx_destroy(ctx);
        return 1;
    }

    rc = velri_oai_server_start(srv, err_msg, sizeof(err_msg));
    if (rc != VELRI_RC_OK) {
        fprintf(stderr, "velri serve: failed to start listener: %s\n",
                err_msg[0] ? err_msg : velri_rc_str(rc));
        velri_oai_server_destroy(srv);
        (void)velri_program_destroy(prog);
        velri_tokenizer_destroy(tok);
        (void)velri_model_destroy(model);
        (void)velri_ctx_destroy(ctx);
        return 1;
    }

    if (!quiet) {
        cli_ui_print_load_graph(&timings, velri_oai_server_concurrency(srv), use_color);
        cli_ui_print_server_info(ctx, model, prog, srv, resolved_model_path, use_color);
    }

    while (!g_stop_requested) {
        sleep_ms(100U);
    }

    if (!quiet) {
        fprintf(stderr, "\nShutting down Velri server...\n");
        fflush(stderr);
    }

    velri_oai_server_stop(srv);
    velri_oai_server_destroy(srv);
    (void)velri_program_destroy(prog);
    velri_tokenizer_destroy(tok);
    (void)velri_model_destroy(model);
    (void)velri_ctx_destroy(ctx);
    return 0;
}

/* ---- Subcommand: `velri inspect` ---- */

static int cmd_inspect(const char *prog_name, int argc, char **argv) {
    const char *config_path = nullptr;
    bool as_json = false;
    bool no_color = false;
    bool quiet = false;

    for (int i = 0; i < argc; ++i) {
        const char *arg = argv[i];
        if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
            print_inspect_usage(stdout, prog_name);
            return 0;
        }
        if (strcmp(arg, "-c") == 0 || strcmp(arg, "--config") == 0 ||
            strcmp(arg, "--config-path") == 0 || strcmp(arg, "-cpath") == 0 ||
            strncmp(arg, "--config-path=", 14U) == 0 || strncmp(arg, "--config=", 9U) == 0 ||
            strncmp(arg, "-cpath=", 7U) == 0) {
            if (!match_config_flag(arg, argc, argv, &i, &config_path)) return 2;
        } else if (strcmp(arg, "--json") == 0) {
            as_json = true;
        } else if (strcmp(arg, "-q") == 0 || strcmp(arg, "--quiet") == 0) {
            quiet = true;
        } else if (strcmp(arg, "--no-color") == 0) {
            no_color = true;
        } else {
            fprintf(stderr, "velri inspect: unknown option '%s'\n\n", arg);
            print_inspect_usage(stderr, prog_name);
            return 2;
        }
    }

    /* Hardware-only probe when no config is supplied. */
    if (!config_path || !config_path[0]) {
        velri_ctx *ctx = nullptr;
        velri_rc rc = velri_ctx_create(nullptr, &ctx);
        if (rc != VELRI_RC_OK) {
            fprintf(stderr, "velri inspect: context init failed (%s)\n", velri_rc_str(rc));
            return 1;
        }
        cli_ui_print_inspect_devices(ctx, as_json);
        (void)velri_ctx_destroy(ctx);
        return 0;
    }

    bool is_tty = false;
    bool use_color = false;
    cli_ui_init_term(no_color, &is_tty, &use_color);

    size_t cfg_len = 0U;
    char *cfg_json = read_config_source(config_path, &cfg_len);
    if (!cfg_json || cfg_len == 0U) {
        fprintf(stderr, "velri inspect: failed reading config '%s'\n", config_path);
        free(cfg_json);
        return 1;
    }

    char err_msg[512] = {0};
    velri_config *vcfg = nullptr;
    velri_rc rc = velri_config_parse(cfg_json, cfg_len, &vcfg, err_msg, sizeof(err_msg));
    free(cfg_json);
    cfg_json = nullptr;
    if (rc != VELRI_RC_OK) {
        fprintf(stderr, "velri inspect: invalid config '%s': %s\n", config_path,
                err_msg[0] ? err_msg : velri_rc_str(rc));
        return 1;
    }
    velri_server_config srv_cfg;
    rc = velri_config_get_server(vcfg, &srv_cfg);
    if (rc != VELRI_RC_OK) {
        fprintf(stderr, "velri inspect: invalid server config '%s': %s\n", config_path,
                velri_rc_str(rc));
        velri_config_destroy(vcfg);
        return 1;
    }
    if (srv_cfg.model_path[0] == '\0') {
        fprintf(stderr, "velri inspect: config '%s' is missing required 'model.path'\n",
                config_path);
        velri_config_destroy(vcfg);
        return 1;
    }

    char resolved_model_path[1024];
    resolve_model_path(config_path, srv_cfg.model_path, resolved_model_path,
                       sizeof(resolved_model_path));

    cli_load_timings timings;
    memset(&timings, 0, sizeof(timings));
    uint64_t t_all0 = cli_monotonic_ns();

    velri_ctx *ctx = nullptr;
    uint64_t t0 = cli_monotonic_ns();
    rc = velri_ctx_create_from_config(nullptr, vcfg, &ctx, err_msg, sizeof(err_msg));
    timings.ctx_ms = (double)(cli_monotonic_ns() - t0) * 1e-6;
    if (rc != VELRI_RC_OK) {
        fprintf(stderr, "velri inspect: context init failed: %s\n",
                err_msg[0] ? err_msg : velri_rc_str(rc));
        velri_config_destroy(vcfg);
        return 1;
    }

    velri_model *model = nullptr;
    t0 = cli_monotonic_ns();
    rc = velri_model_load_file(ctx, resolved_model_path, &model);
    timings.model_ms = (double)(cli_monotonic_ns() - t0) * 1e-6;
    if (rc != VELRI_RC_OK) {
        fprintf(stderr, "velri inspect: model load failed ('%s'): %s\n", resolved_model_path,
                velri_ctx_last_error(ctx));
        (void)velri_ctx_destroy(ctx);
        velri_config_destroy(vcfg);
        return 1;
    }

    cli_progress_state prog_ui;
    memset(&prog_ui, 0, sizeof(prog_ui));
    prog_ui.is_tty = is_tty;
    prog_ui.use_color = use_color;
    prog_ui.quiet = quiet || as_json;

    velri_program_options popts = {
        .dry_run = true,
        .config = vcfg,
        .progress_cb = cli_prepare_progress_cb,
        .progress_ctx = &prog_ui,
    };
    velri_program *prog = nullptr;
    rc = velri_program_prepare(ctx, model, &popts, &prog);
    velri_config_destroy(vcfg);
    vcfg = nullptr;
    timings.plan_ms = prog_ui.plan_ms;
    timings.weights_ms = prog_ui.weights_ms;
    timings.weight_bytes = prog_ui.weight_bytes;
    timings.weight_tensors = prog_ui.weight_tensors;
    timings.total_ms = (double)(cli_monotonic_ns() - t_all0) * 1e-6;
    if (rc != VELRI_RC_OK) {
        if (!prog_ui.quiet && is_tty) fputc('\n', stderr);
        fprintf(stderr, "velri inspect: program prepare failed: %s\n", velri_ctx_last_error(ctx));
        (void)velri_model_destroy(model);
        (void)velri_ctx_destroy(ctx);
        return 1;
    }

    /* Emit pure inspection data to stdout (pipeable into less / grep / jq). */
    cli_ui_print_inspect_program(ctx, model, prog, &srv_cfg, resolved_model_path, &timings,
                                 as_json);

    (void)velri_program_destroy(prog);
    (void)velri_model_destroy(model);
    (void)velri_ctx_destroy(ctx);
    return 0;
}

/* ---- Entry Point ---- */

int main(int argc, char **argv) {
#if !defined(_WIN32)
    signal(SIGPIPE, SIG_IGN);
#endif
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);

    if (argc < 2) {
        print_root_usage(stderr, argv[0]);
        return 2;
    }

    const char *cmd = argv[1];
    if (strcmp(cmd, "-h") == 0 || strcmp(cmd, "--help") == 0) {
        print_root_usage(stdout, argv[0]);
        return 0;
    }
    if (strcmp(cmd, "-V") == 0 || strcmp(cmd, "--version") == 0) {
        printf("velri 0.2.0\n");
        return 0;
    }
    if (strcmp(cmd, "serve") == 0) {
        return cmd_serve(argv[0], argc - 2, argv + 2);
    }
    if (strcmp(cmd, "inspect") == 0) {
        return cmd_inspect(argv[0], argc - 2, argv + 2);
    }

    fprintf(stderr, "velri: unknown command '%s'\n\n", cmd);
    print_root_usage(stderr, argv[0]);
    return 2;
}
