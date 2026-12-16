#ifndef VELRI_OAI_INTERNAL_H
#define VELRI_OAI_INTERNAL_H

#include "velri_oai.h"

#include <stddef.h>
#include <stdint.h>

enum {
    OAI_MAX_CONCURRENCY = VELRI_SERVER_MAX_CONCURRENT_REQUESTS,
    OAI_MAX_CONNS = 256U,
    OAI_MAX_CLIENT_STOPS = 8U,
    OAI_MAX_STOPS = 12U, /* Up to 8 client stops + 4 reserved chat-template stops */
    OAI_MAX_STOP_LEN = 128U,
    OAI_MAX_HEADER_BYTES = 64U * 1024U,
    OAI_MAX_BODY_BYTES = 16U * 1024U * 1024U,
    OAI_DEFAULT_MAX_TOKENS = 256U,
    OAI_SEND_STALL_TIMEOUT_MS = 30000,
    OAI_KEEPALIVE_TIMEOUT_MS = 15000,
    OAI_KEEPALIVE_MAX_REQS = 128U
};

/* ---- Dynamic Growable Byte Buffer ---- */

typedef struct {
    char *data;
    size_t len;
    size_t cap;
} oai_buf;

void oai_buf_init(oai_buf *b);
void oai_buf_free(oai_buf *b);
void oai_buf_clear(oai_buf *b);
bool oai_buf_reserve(oai_buf *b, size_t extra);
bool oai_buf_append(oai_buf *b, const char *s, size_t n);
bool oai_buf_append_cstr(oai_buf *b, const char *s);
bool oai_buf_appendf(oai_buf *b, const char *fmt, ...);
bool oai_buf_append_json_str(oai_buf *b, const char *s, size_t n);

/* ---- Trust-Annotated Byte Buffer (Special-Token Safety) ---- */

typedef struct {
    size_t len;
    bool trusted;
} oai_trust_span;

typedef struct {
    oai_buf text;
    oai_trust_span *spans;
    size_t num_spans;
    size_t cap_spans;
} oai_tbuf;

void oai_tbuf_init(oai_tbuf *tb);
void oai_tbuf_free(oai_tbuf *tb);
void oai_tbuf_clear(oai_tbuf *tb);
bool oai_tbuf_append(oai_tbuf *tb, const char *s, size_t n, bool trusted);
bool oai_tbuf_append_cstr(oai_tbuf *tb, const char *s, bool trusted);
bool oai_tbuf_append_spans(oai_tbuf *tb, const char *s, size_t n, const oai_trust_span *spans,
                           size_t num_spans, bool uniform_trusted);
bool oai_tbuf_append_json_str(oai_tbuf *tb, const char *s, size_t n, bool trusted);

/* ---- Portable Sockets, Clock & Threading (`oai_net.c`) ---- */

typedef intptr_t oai_socket;
#define OAI_INVALID_SOCKET ((oai_socket)-1)

typedef struct oai_thread oai_thread;
typedef struct oai_mutex oai_mutex;
typedef struct oai_cond oai_cond;
typedef void (*oai_thread_fn)(void *arg);

typedef struct oai_wakeup oai_wakeup;

enum {
    OAI_POLL_IN = 1U << 0,
    OAI_POLL_ERR = 1U << 1,
    OAI_POLL_HUP = 1U << 2
};

typedef struct {
    oai_socket fd;
    uint32_t events;
    uint32_t revents;
} oai_poll_item;

bool oai_net_global_init(void);
bool oai_net_listen(const char *host, uint16_t port, oai_socket *out_sock,
                    uint16_t *out_bound_port, char *err_msg, size_t err_cap);
/* Accept one pending client without blocking. Returns 1 if accepted, 0 if would-block, -1 on error. */
int oai_net_accept_nb(oai_socket listen_sock, oai_socket *out_client);
void oai_net_configure_client(oai_socket sock);
bool oai_net_set_nonblock(oai_socket sock, bool nonblock);
/* Non-blocking recv: returns >0 bytes, 0 on orderly EOF, -1 on EAGAIN/would-block, -2 on error. */
ptrdiff_t oai_net_recv_nb(oai_socket sock, void *dst, size_t cap);
bool oai_net_send_all(oai_socket sock, const void *src, size_t len);
bool oai_net_peer_closed(oai_socket sock);
/* Portable poll/WSAPoll over `items[0..count-1]`. Returns >= 0 ready count, -1 on fatal error. */
int oai_net_poll(oai_poll_item *items, size_t count, int timeout_ms);
void oai_net_shutdown(oai_socket sock);
void oai_net_shutdown_close(oai_socket sock);

bool oai_wakeup_create(oai_wakeup **out_w);
void oai_wakeup_destroy(oai_wakeup *w);
oai_socket oai_wakeup_poll_fd(const oai_wakeup *w);
void oai_wakeup_signal(oai_wakeup *w);
void oai_wakeup_drain(oai_wakeup *w);

int64_t oai_unix_time_sec(void);

/* Stack size of every thread `oai_thread_spawn` creates (a reservation, committed lazily). The
 * default differs per platform (8 MiB glibc, 512 KiB macOS secondary threads, 1 MiB Windows), and
 * the chat-template evaluator sizes its recursion budget from this value (`oai_jinja.h`). */
enum { OAI_THREAD_STACK_BYTES = 8U * 1024U * 1024U };

bool oai_thread_spawn(oai_thread **out_t, oai_thread_fn fn, void *arg);
/* `oai_thread_spawn` with an explicit stack size in bytes (tests use small stacks). */
bool oai_thread_spawn_sized(oai_thread **out_t, oai_thread_fn fn, void *arg, size_t stack_bytes);
/* Bytes of native stack left below the caller's frame on the current thread (stacks grow down on
 * every supported target). False when the platform cannot report the current thread's stack. */
bool oai_thread_stack_remaining(size_t *out_bytes);
void oai_thread_join(oai_thread *t);
bool oai_mutex_create(oai_mutex **out_m);
void oai_mutex_destroy(oai_mutex *m);
void oai_mutex_lock(oai_mutex *m);
void oai_mutex_unlock(oai_mutex *m);
bool oai_cond_create(oai_cond **out_c);
void oai_cond_destroy(oai_cond *c);
void oai_cond_wait(oai_cond *c, oai_mutex *m);
void oai_cond_signal(oai_cond *c);
void oai_cond_broadcast(oai_cond *c);

/* ---- OpenAI Request Parsing (`oai_json.c`) ---- */

typedef struct {
    char role[32];
    char *content;
    size_t content_len;
    bool has_content;
    bool content_is_null;
    char *name;
    size_t name_len;
    char *tool_call_id;
    size_t tool_call_id_len;
    char *reasoning_content;
    size_t reasoning_content_len;
    char *tool_calls_json;
    size_t tool_calls_json_len;
} oai_chat_message;

typedef struct {
    bool is_chat;
    char model[256];
    bool has_model;
    char *prompt; /* Used for /v1/completions */
    size_t prompt_len;
    oai_chat_message *messages; /* Used for /v1/chat/completions */
    size_t num_messages;
    size_t cap_messages;

    char *tools_json;
    size_t tools_json_len;
    char *tool_choice_json;
    size_t tool_choice_json_len;
    char *chat_template_kwargs_json;
    size_t chat_template_kwargs_json_len;

    velri_sampling_params sampling;
    bool has_seed;

    uint32_t max_tokens;
    bool has_max_tokens;
    bool has_max_completion_tokens;
    bool stream;
    bool include_usage;

    bool has_reasoning_effort;
    bool reasoning_effort_enable_thinking;
    char reasoning_effort[16];

    char stops[OAI_MAX_STOPS][OAI_MAX_STOP_LEN];
    uint32_t num_stops;
} oai_gen_request;

void oai_gen_request_init(oai_gen_request *req, bool is_chat,
                          const velri_sampling_params *defaults);
void oai_gen_request_free(oai_gen_request *req);
bool oai_parse_gen_request(const char *json, size_t json_len, bool is_chat,
                           const velri_sampling_params *defaults, oai_gen_request *out_req,
                           char *err_msg, size_t err_cap);

typedef struct {
    char model[256];
    bool has_model;
    char *content;
    size_t content_len;
    bool add_special;
    bool parse_special;
    bool with_pieces;
} oai_tokenize_request;

void oai_tokenize_request_free(oai_tokenize_request *req);
bool oai_parse_tokenize_request(const char *json, size_t json_len, oai_tokenize_request *out_req,
                                char *err_msg, size_t err_cap);

typedef struct {
    char model[256];
    bool has_model;
    int32_t *tokens;
    size_t num_tokens;
    bool skip_special;
} oai_detokenize_request;

void oai_detokenize_request_free(oai_detokenize_request *req);
bool oai_parse_detokenize_request(const char *json, size_t json_len, uint32_t vocab_size,
                                  oai_detokenize_request *out_req, char *err_msg, size_t err_cap);

/* Parse the inner body of a `<tool_call>...</tool_call>` block (supports both standard JSON
 * `{"name": "...", "arguments": ...}` and Qwen4/Qwen3.5 XML
 * `<function=name><parameter=k>v</parameter></function>`). Writes unescaped function name into
 * `out_name` and normalized JSON-encoded arguments string into `out_args_json`. */
bool oai_parse_tool_call_body(const char *body, size_t body_len, oai_buf *out_name,
                              oai_buf *out_args_json);

/* ---- Chat Formatting, UTF-8 Streaming & Stop Matching (`oai_chat.c`) ---- */

typedef struct oai_jinja_prog oai_jinja_prog;

typedef struct {
    const oai_chat_message *messages;
    size_t num_messages;
    const char *tools_json;
    size_t tools_json_len;
    const char *tool_choice_json;
    size_t tool_choice_json_len;
    const char *kwargs_json;
    size_t kwargs_json_len;
    bool add_generation_prompt;
    bool enable_thinking;
    const char *reasoning_effort; /* optional: "none", "minimal", "low", "medium", "high" */
    const char *bos_token;
    const char *eos_token;
    int64_t now_unix_sec; /* 0 => current UTC time; !=0 => deterministic UTC timestamp */
} oai_jinja_inputs;

bool oai_chat_template_valid(const char *name);
bool oai_format_chat_prompt(const velri_tokenizer *tok, const char *template_override,
                            const oai_jinja_prog *compiled_tpl, const oai_jinja_inputs *inputs,
                            oai_tbuf *out_prompt,
                            char extra_stops[OAI_MAX_STOPS][OAI_MAX_STOP_LEN],
                            uint32_t *io_num_stops, bool *out_add_bos, char *err_msg,
                            size_t err_cap);

/* Encode a trust-annotated prompt in a single whole-text `velri_tokenize` call, passing the
 * prompt's untrusted spans as `velri_byte_range` intervals. Uses two-call sizing matching
 * `velri_tokenize`. */
velri_rc oai_encode_trusted_prompt(const velri_tokenizer *tok, const oai_tbuf *prompt, bool add_bos,
                                   int32_t *out_ids, size_t out_cap, size_t *out_len);

/* Return largest prefix length <= `len` ending on a complete UTF-8 codepoint boundary. */
size_t oai_utf8_complete_prefix(const char *s, size_t len);

/* Find earliest occurrence of any stop string in `s[0..len)`. Returns true if matched and writes
 * match offset to `*out_pos`. Also computes max partial-match holdback length into `*out_hold`. */
bool oai_match_stop(const char *s, size_t len, const char stops[][OAI_MAX_STOP_LEN],
                    uint32_t num_stops, size_t *out_pos, size_t *out_hold);

#endif /* VELRI_OAI_INTERNAL_H */
