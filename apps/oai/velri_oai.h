#ifndef VELRI_OAI_H
#define VELRI_OAI_H

#include <velri/velri.h>

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Standalone OpenAI-Compatible HTTP/1.1 + SSE Server Module (`velri_oai`).
 *
 * Talks strictly to the public Velri C23 API (`<velri/velri.h>`) with zero external
 * dependencies. Exposes:
 *   - GET  /health
 *   - GET  /v1/models
 *   - GET  /v1/models/<id>
 *   - POST /v1/completions      (sync JSON and streaming SSE)
 *   - POST /v1/chat/completions (sync JSON and streaming SSE)
 *   - POST /tokenize            (also /v1/tokenize; llama.cpp & vLLM compatible)
 *   - POST /detokenize          (also /v1/detokenize; llama.cpp & vLLM compatible)
 *
 * Mid-stream SSE error contract:
 *   Once HTTP 200 + `text/event-stream` headers are committed, if a backend/engine error occurs
 *   during prefill or decode, the server emits one JSON error event
 *     `data: {"error":{"message":"...","type":"server_error","param":null,"code":null}}\n\n`
 *   and closes the connection WITHOUT emitting `data: [DONE]\n\n`. The request callback receives
 *   `http_status = 500` and `finish_reason = "error"`.
 */

typedef struct velri_oai_server velri_oai_server;

typedef struct {
    uint64_t request_id;
    char method[16];
    char endpoint[64];
    int http_status;
    bool stream;
    char finish_reason[32]; /* "stop", "length", "cancelled", "error", or "" */
    uint32_t prompt_tokens;
    uint32_t cached_prompt_tokens; /* Prompt tokens satisfied from session KV prefix cache */
    uint32_t completion_tokens;
    uint32_t decode_steps;
    double prefill_ms;
    double prefill_tok_s;
    double decode_ms;
    double decode_tok_s;
    double ttft_ms;
    double total_ms;
} velri_oai_request_stats;

typedef void (*velri_oai_request_cb)(void *user_ctx, const velri_oai_request_stats *stats);

typedef struct {
    const char *host;                 /* Default from velri_config_get_server(nullptr) */
    uint16_t port;                    /* 0 => OS-assigned ephemeral port */
    uint32_t max_concurrent_requests; /* Default: 1 (1..VELRI_SERVER_MAX_CONCURRENT_REQUESTS;
                                       * >1 uses a shared paged-KV continuous batch engine) */
    const char *model_id;             /* Model ID reported in /v1/models and responses */
    const char *chat_template;        /* Optional override: "auto" (default), "chatml", "llama3",
                                       * "llama2", "mistral", "gemma", "phi3", "deepseek",
                                       * "zephyr", or "raw" */
    bool disable_thinking;            /* True => pass enable_thinking=false to Jinja templates */
    velri_oai_request_cb on_request;  /* Optional per-request Prefill/Decode stats callback */
    void *on_request_ctx;             /* Borrowed user context passed to `on_request` */
} velri_oai_config;

/* Initialize server state and allocate the execution backend (single `velri_session` when
 * `max_concurrent_requests == 1`, or shared paged-KV `velri_batch_engine` when > 1). Does not
 * bind the listening socket yet. `prog` and `tok` are borrowed and must outlive the server. */
velri_rc velri_oai_server_create(velri_program *prog, const velri_tokenizer *tok,
                                 const velri_oai_config *cfg, velri_oai_server **out_srv,
                                 char *err_msg, size_t err_cap);

/* Bind TCP listener socket and launch accept/worker threads. Non-blocking. */
velri_rc velri_oai_server_start(velri_oai_server *srv, char *err_msg, size_t err_cap);

/* Signal shutdown, cancel active generations, join all threads, and close listening socket. */
void velri_oai_server_stop(velri_oai_server *srv);

/* Stop (if running) and free all server resources including the execution session or batch engine. */
void velri_oai_server_destroy(velri_oai_server *srv);

uint16_t velri_oai_server_bound_port(const velri_oai_server *srv);
const char *velri_oai_server_host(const velri_oai_server *srv);
const char *velri_oai_server_model_id(const velri_oai_server *srv);
uint32_t velri_oai_server_concurrency(const velri_oai_server *srv);

/* Populate the server's canonical paged-KV batch options for `prog` and `concurrency`
 * (`1..VELRI_SERVER_MAX_CONCURRENT_REQUESTS`). */
velri_rc velri_oai_batch_options(const velri_program *prog, uint32_t concurrency,
                                 velri_batch_options *out_opts);

/* Return the active server's exact per-device memory report (shared paged-KV batch engine when
 * active, or single-session program report otherwise). */
velri_rc velri_oai_server_memory_report(const velri_oai_server *srv,
                                        velri_program_mem_report *out_report,
                                        bool *out_uses_batch_engine);

#ifdef __cplusplus
}
#endif

#endif /* VELRI_OAI_H */
