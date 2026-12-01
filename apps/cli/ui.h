#ifndef VELRI_CLI_UI_H
#define VELRI_CLI_UI_H

#include "velri_oai.h"
#include <velri/velri.h>

#include <stddef.h>
#include <stdint.h>

typedef struct {
    double ctx_ms;
    double model_ms;
    double tokenizer_ms;
    double plan_ms;
    double weights_ms;
    double session_ms;
    double total_ms;
    uint64_t weight_bytes;
    uint32_t weight_tensors;
} cli_load_timings;

typedef struct {
    bool use_color;
    bool is_tty;
    bool quiet;
    uint64_t weights_start_ns;
    uint64_t plan_start_ns;
    uint64_t last_draw_ns;
    double plan_ms;
    double weights_ms;
    uint64_t weight_bytes;
    uint32_t weight_tensors;
    bool weights_started;
    uint32_t last_pct_bucket;
} cli_progress_state;

uint64_t cli_monotonic_ns(void);
/* Inspect stderr TTY/color capabilities (all status/progress/logs go to stderr per UNIX convention). */
void cli_ui_init_term(bool no_color, bool *out_is_tty, bool *out_use_color);
void cli_ui_print_banner(const char *subcmd, const char *config_label, bool use_color);

/* Progress callback compatible with `velri_program_options.progress_cb` (writes to stderr). */
void cli_prepare_progress_cb(void *user_ctx, velri_prepare_stage stage, uint64_t bytes_done,
                             uint64_t bytes_total, uint32_t tensors_done, uint32_t tensors_total);

/* Visual model load profile graph and server dashboard (writes to stderr). */
void cli_ui_print_load_graph(const cli_load_timings *t, uint32_t concurrency, bool use_color);
void cli_ui_print_server_info(const velri_ctx *ctx, const velri_model *model,
                              const velri_program *prog, const velri_oai_server *srv,
                              const char *model_path, bool use_color);

/* Thread-safe per-request Prefill/Decode speed logger (writes to stderr). */
void cli_oai_request_log_cb(void *user_ctx, const velri_oai_request_stats *stats);

/* Pure data output for `velri inspect` (writes strictly to stdout for pipe/jq composition). */
void cli_ui_print_inspect_devices(const velri_ctx *ctx, bool as_json);
void cli_ui_print_inspect_program(const velri_ctx *ctx, const velri_model *model,
                                  const velri_program *prog, const velri_server_config *srv_cfg,
                                  const char *model_path, const cli_load_timings *timings,
                                  bool as_json);

#endif /* VELRI_CLI_UI_H */
