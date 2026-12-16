#include "oai_internal.h"
#include "oai_jinja.h"

#include <ctype.h>
#include <inttypes.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- Non-Blocking HTTP/1.1 Reactor, Keep-Alive & Prefix-Aware Session Pool ---- */

typedef struct {
    oai_socket sock;
    oai_buf tail;
    uint32_t reqs_served;
    bool keep_alive;
} oai_returned_conn;

typedef struct {
    oai_socket sock;
    bool is_chat;
    bool prompt_opens_think;
    bool http_keep_alive;
    bool keep_alive;
    uint32_t reqs_served;
    oai_buf raw_body; /* Unparsed HTTP body moved off the reactor thread */
    oai_buf tail;     /* Any pipelined bytes already read past this request's body */
    uint64_t req_id;
    uint64_t t_req_start;
    char method[16];
    char endpoint[64];
    oai_gen_request greq;
    int32_t *prompt_ids;
    size_t prompt_tok_count;
} oai_gen_job;

typedef enum {
    OAI_THINK_NONE = 0,       /* Non-chat or no leading <think> tag */
    OAI_THINK_MAYBE_OPEN = 1, /* Start of chat reply: may begin with <think> */
    OAI_THINK_INSIDE = 2,     /* Inside <think>...</think>: emit to reasoning_content */
    OAI_THINK_CLOSED = 3      /* Past </think>: emit to content */
} oai_think_state;

typedef struct {
    velri_session *sess;
    velri_cancel *cancel;
    oai_cond *cv;
    oai_gen_job *assigned_job;
    oai_socket active_sock;
    bool busy;
    bool peer_dead;

    /* Per-request reasoning (<think>...</think>) & tool-call (<tool_call>...</tool_call>) state. */
    oai_think_state think_state;
    bool trim_content_leading_nl;
    bool parse_tool_calls;
    bool in_tool_call;
    uint32_t num_tool_calls;

    /* Persistent per-slot scratch buffers (0 heap allocations per streamed SSE token). */
    oai_buf full_text;
    oai_buf full_reasoning;
    oai_buf full_tool_calls_json;
    oai_buf tool_buf;
    oai_buf tool_name;
    oai_buf tool_args;
    oai_buf pending;
    oai_buf tok_vis;
    oai_buf tok_raw;
    oai_buf probe;
    oai_buf sse_buf;
    oai_buf resp_buf;
} oai_session_slot;

typedef struct {
    velri_oai_server *srv;
    uint32_t idx;
} oai_worker_arg;

typedef enum {
    OAI_CHUNK_SIZE = 0,
    OAI_CHUNK_DATA = 1,
    OAI_CHUNK_DATA_CRLF = 2,
    OAI_CHUNK_TRAILERS = 3,
    OAI_CHUNK_DONE = 4
} oai_chunk_state;

typedef struct {
    oai_chunk_state state;
    size_t pos;
    size_t rem_chunk;
    size_t trailer_bytes;
} oai_chunk_parser;

typedef enum {
    OAI_CONN_HEADERS = 0,
    OAI_CONN_BODY_CL = 1,
    OAI_CONN_BODY_CHUNKED = 2
} oai_conn_phase;

typedef struct {
    bool in_use;
    oai_socket sock;
    oai_conn_phase phase;
    oai_buf raw;
    oai_buf body;
    size_t hdr_scanned;
    oai_chunk_parser cp;
    char method[16];
    char path[256];
    size_t content_length;
    bool keep_alive;
    uint32_t reqs_served;
    uint64_t last_activity_ns;
} oai_conn;

struct velri_oai_server {
    velri_program *prog;
    const velri_tokenizer *tok;
    velri_sampling_params default_sampling;

    char host[256];
    uint16_t requested_port;
    uint16_t bound_port;
    uint32_t concurrency;
    uint32_t max_ctx;
    char model_id[256];
    char system_fingerprint[32];
    char chat_template[64];
    oai_jinja_prog *compiled_tpl;
    bool enable_thinking;
    bool map_developer_to_system;
    int64_t created_ts;

    velri_oai_request_cb on_request;
    void *on_request_ctx;

    /* Dedicated request-preparation queue/thread (JSON parse, Jinja render, BPE tokenize off reactor). */
    oai_gen_job **prep_queue;
    uint32_t prep_cap;
    uint32_t prep_head;
    uint32_t prep_tail;
    uint32_t prep_count;
    oai_mutex *prep_mtx;
    oai_cond *prep_cv;
    oai_thread *prep_thread;

    /* Shared paged KV continuous-batching engine (active when concurrency > 1). */
    velri_batch_engine *batch_eng;
    oai_cond *batch_cv;
    oai_thread *batch_thread;

    oai_session_slot *slots;
    oai_mutex *slot_mtx;

    /* Dedicated generation queue serviced by `concurrency` gen workers (1:1 with slots[]). */
    oai_gen_job **gen_queue;
    uint32_t gen_cap;
    uint32_t gen_head;
    uint32_t gen_tail;
    uint32_t gen_count;
    oai_mutex *gen_mtx;

    /* Sockets returned by gen workers to the reactor for Keep-Alive reuse or orderly close. */
    oai_returned_conn *ret_queue;
    uint32_t ret_cap;
    uint32_t ret_head;
    uint32_t ret_tail;
    uint32_t ret_count;
    oai_mutex *ret_mtx;

    oai_socket listen_sock;
    oai_wakeup *wakeup;
    oai_conn *conns;

    oai_thread *reactor_thread;
    oai_thread **gen_workers;
    oai_worker_arg *gen_args;

    _Atomic bool running;
    _Atomic bool stopping;
    _Atomic uint64_t next_req_id;
    _Atomic uint64_t rng_nonce;
};

static uint64_t next_random_seed(velri_oai_server *srv) {
    uint64_t n = atomic_fetch_add_explicit(&srv->rng_nonce, 1ULL, memory_order_relaxed) + 1ULL;
    uint64_t x = velri_monotonic_ns() ^ ((uint64_t)oai_unix_time_sec() << 21U) ^
                 (n * UINT64_C(0x9E3779B97F4A7C15));
    x ^= x >> 30U;
    x *= UINT64_C(0xBF58476D1CE4E5B9);
    x ^= x >> 27U;
    x *= UINT64_C(0x94D049BB133111EB);
    x ^= x >> 31U;
    return x ? x : UINT64_C(0x9E3779B97F4A7C15);
}

/* ---- Case-Insensitive ASCII Helpers & HTTP Response Utilities ---- */

static bool ascii_ieq(const char *a, size_t alen, const char *b) {
    size_t blen = strlen(b);
    if (alen != blen) return false;
    for (size_t i = 0U; i < alen; ++i) {
        if (tolower((unsigned char)a[i]) != tolower((unsigned char)b[i])) return false;
    }
    return true;
}

static bool ascii_icontains(const char *hay, size_t hlen, const char *needle) {
    size_t nlen = strlen(needle);
    if (nlen == 0U || hlen < nlen) return false;
    for (size_t i = 0U; i <= hlen - nlen; ++i) {
        if (ascii_ieq(hay + i, nlen, needle)) return true;
    }
    return false;
}

static const char *http_status_text(int code) {
    switch (code) {
    case 200: return "OK";
    case 204: return "No Content";
    case 400: return "Bad Request";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 413: return "Payload Too Large";
    case 429: return "Too Many Requests";
    case 500: return "Internal Server Error";
    case 503: return "Service Unavailable";
    default:  return "Error";
    }
}

static bool send_http_response(oai_socket sock, int status, const char *content_type,
                               const char *body, size_t body_len, bool keep_alive) {
    char hdr[640];
    const char *conn_hdr = keep_alive
                               ? "Connection: keep-alive\r\nKeep-Alive: timeout=15, max=128\r\n\r\n"
                               : "Connection: close\r\n\r\n";
    int n = 0;
    if (status == 204) {
        n = snprintf(hdr, sizeof(hdr),
                     "HTTP/1.1 204 No Content\r\n"
                     "Access-Control-Allow-Origin: *\r\n"
                     "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                     "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                     "%s",
                     conn_hdr);
        if (n <= 0 || (size_t)n >= sizeof(hdr)) return false;
        return oai_net_send_all(sock, hdr, (size_t)n);
    }

    n = snprintf(hdr, sizeof(hdr),
                 "HTTP/1.1 %d %s\r\n"
                 "Content-Type: %s\r\n"
                 "Content-Length: %zu\r\n"
                 "Access-Control-Allow-Origin: *\r\n"
                 "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                 "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                 "%s",
                 status, http_status_text(status), content_type, body_len, conn_hdr);
    if (n <= 0 || (size_t)n >= sizeof(hdr)) return false;
    if (!oai_net_send_all(sock, hdr, (size_t)n)) return false;
    if (body_len > 0U && !oai_net_send_all(sock, body, body_len)) return false;
    return true;
}

static bool send_oai_error(oai_socket sock, int status, const char *type, const char *msg,
                           bool keep_alive) {
    oai_buf b;
    oai_buf_init(&b);
    (void)oai_buf_append_cstr(&b, "{\"error\":{\"message\":");
    (void)oai_buf_append_json_str(&b, msg ? msg : "request failed",
                                  msg ? strlen(msg) : 14U);
    (void)oai_buf_append_cstr(&b, ",\"type\":");
    (void)oai_buf_append_json_str(&b, type ? type : "invalid_request_error",
                                  type ? strlen(type) : 21U);
    (void)oai_buf_append_cstr(&b, ",\"param\":null,\"code\":null}}");
    bool ok = send_http_response(sock, status, "application/json; charset=utf-8",
                                 b.data ? b.data : "{}", b.len, keep_alive);
    oai_buf_free(&b);
    return ok;
}

static bool send_sse_headers(oai_socket sock) {
    static const char k_sse_hdr[] =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "X-Accel-Buffering: no\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Connection: close\r\n\r\n";
    return oai_net_send_all(sock, k_sse_hdr, sizeof(k_sse_hdr) - 1U);
}

/* ---- Incremental RFC 9112 HTTP/1.1 Parser Utilities ---- */

static const char *find_crlf_bin(const char *p, const char *end) {
    while (p < end) {
        const char *cr = (const char *)memchr(p, '\r', (size_t)(end - p));
        if (!cr || cr + 1 >= end) {
            return nullptr;
        }
        if (cr[1] == '\n') {
            return cr;
        }
        p = cr + 1;
    }
    return nullptr;
}

static bool parse_strict_dec_size(const char *s, size_t len, size_t max_val, size_t *out_val,
                                  bool *out_overflow) {
    *out_val = 0U;
    *out_overflow = false;
    if (len == 0U) {
        return false;
    }
    size_t acc = 0U;
    for (size_t i = 0U; i < len; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (c < '0' || c > '9') {
            return false;
        }
        size_t d = (size_t)(c - '0');
        if (acc > (max_val - d) / 10U) {
            *out_overflow = true;
            return false;
        }
        acc = acc * 10U + d;
    }
    *out_val = acc;
    return true;
}

static void buf_consume_prefix(oai_buf *b, size_t n) {
    if (!b || n == 0U) return;
    if (n >= b->len) {
        oai_buf_clear(b);
        return;
    }
    size_t rem = b->len - n;
    memmove(b->data, b->data + n, rem);
    b->len = rem;
    b->data[rem] = '\0';
}

/* Incremental O(N) RFC 9112 chunked transfer decoder. Returns 200 on progress/complete,
 * 400 on malformed framing, 413 on size limit exceeded, or 500 on OOM. */
static int advance_chunked_body(oai_chunk_parser *cp, oai_buf *raw, oai_buf *out) {
    for (;;) {
        const char *base = raw->data ? raw->data : "";
        size_t avail = raw->len - cp->pos;
        const char *cur = base + cp->pos;
        const char *end = base + raw->len;

        if (cp->state == OAI_CHUNK_SIZE) {
            const char *crlf = find_crlf_bin(cur, end);
            if (!crlf) {
                if (avail > (size_t)OAI_MAX_HEADER_BYTES) return 400;
                break;
            }
            size_t line_len = (size_t)(crlf - cur);
            if (line_len == 0U || line_len > (size_t)OAI_MAX_HEADER_BYTES) return 400;

            size_t i = 0U;
            size_t chunk_sz = 0U;
            size_t hex_digits = 0U;
            while (i < line_len) {
                unsigned char c = (unsigned char)cur[i];
                size_t d = 0U;
                if (c >= '0' && c <= '9') d = (size_t)(c - '0');
                else if (c >= 'a' && c <= 'f') d = (size_t)(c - 'a' + 10);
                else if (c >= 'A' && c <= 'F') d = (size_t)(c - 'A' + 10);
                else break;
                if (chunk_sz > ((size_t)OAI_MAX_BODY_BYTES - d) / 16U) return 413;
                chunk_sz = chunk_sz * 16U + d;
                hex_digits++;
                i++;
            }
            if (hex_digits == 0U) return 400;
            /* Allow optional BWS before chunk extension `;...` (RFC 9112 §7.1.1). */
            while (i < line_len && (cur[i] == ' ' || cur[i] == '\t')) i++;
            if (i < line_len && cur[i] != ';') return 400;

            cp->pos = (size_t)(crlf - base) + 2U;
            if (chunk_sz == 0U) {
                cp->state = OAI_CHUNK_TRAILERS;
            } else {
                if (out->len + chunk_sz > (size_t)OAI_MAX_BODY_BYTES) return 413;
                cp->rem_chunk = chunk_sz;
                cp->state = OAI_CHUNK_DATA;
            }
        } else if (cp->state == OAI_CHUNK_DATA) {
            if (avail == 0U) break;
            size_t take = (avail < cp->rem_chunk) ? avail : cp->rem_chunk;
            if (!oai_buf_append(out, cur, take)) return 500;
            cp->pos += take;
            cp->rem_chunk -= take;
            if (cp->rem_chunk == 0U) {
                cp->state = OAI_CHUNK_DATA_CRLF;
            }
        } else if (cp->state == OAI_CHUNK_DATA_CRLF) {
            if (avail < 2U) break;
            if (cur[0] != '\r' || cur[1] != '\n') return 400;
            cp->pos += 2U;
            cp->state = OAI_CHUNK_SIZE;
        } else if (cp->state == OAI_CHUNK_TRAILERS) {
            const char *crlf = find_crlf_bin(cur, end);
            if (!crlf) {
                if (cp->trailer_bytes + avail > (size_t)OAI_MAX_HEADER_BYTES) return 400;
                break;
            }
            size_t line_len = (size_t)(crlf - cur);
            cp->pos = (size_t)(crlf - base) + 2U;
            if (line_len == 0U) {
                cp->state = OAI_CHUNK_DONE;
                break;
            }
            cp->trailer_bytes += line_len + 2U;
            if (cp->trailer_bytes > (size_t)OAI_MAX_HEADER_BYTES) return 400;
        } else {
            break;
        }
    }

    if (cp->pos > 0U) {
        buf_consume_prefix(raw, cp->pos);
        cp->pos = 0U;
    }
    return 200;
}

static void free_gen_job(oai_gen_job *job) {
    if (!job) return;
    free(job->prompt_ids);
    oai_buf_free(&job->raw_body);
    oai_buf_free(&job->tail);
    oai_gen_request_free(&job->greq);
    free(job);
}

static void return_socket_to_reactor(velri_oai_server *srv, oai_socket sock, oai_buf *tail,
                                     uint32_t reqs_served, bool keep_alive) {
    if (sock == OAI_INVALID_SOCKET) {
        if (tail) oai_buf_free(tail);
        return;
    }
    oai_mutex_lock(srv->ret_mtx);
    bool pushed = false;
    if (srv->ret_count < srv->ret_cap) {
        oai_returned_conn *rc = &srv->ret_queue[srv->ret_tail];
        rc->sock = sock;
        if (tail) {
            rc->tail = *tail;
            oai_buf_init(tail);
        } else {
            oai_buf_init(&rc->tail);
        }
        rc->reqs_served = reqs_served;
        rc->keep_alive = keep_alive;
        srv->ret_tail = (srv->ret_tail + 1U) % srv->ret_cap;
        srv->ret_count++;
        pushed = true;
    }
    oai_mutex_unlock(srv->ret_mtx);

    if (pushed) {
        oai_wakeup_signal(srv->wakeup);
    } else {
        if (tail) oai_buf_free(tail);
        oai_net_shutdown_close(sock);
    }
}

/* ---- SSE Chunk Emitters (Zero Per-Token Heap Allocations via Slot Buffer) ---- */

static bool append_json_envelope(oai_buf *b, const char *prefix, const char *cmpl_id,
                                 const char *obj_type, int64_t created, const char *model_id,
                                 const char *sys_fp) {
    bool ok = true;
    ok &= oai_buf_append_cstr(b, prefix);
    ok &= oai_buf_append_json_str(b, cmpl_id, strlen(cmpl_id));
    ok &= oai_buf_appendf(b, ",\"object\":\"%s\",\"created\":%" PRId64 ",\"model\":", obj_type,
                          created);
    ok &= oai_buf_append_json_str(b, model_id, strlen(model_id));
    if (sys_fp && sys_fp[0]) {
        ok &= oai_buf_append_cstr(b, ",\"system_fingerprint\":");
        ok &= oai_buf_append_json_str(b, sys_fp, strlen(sys_fp));
    }
    return ok;
}

static bool emit_sse_error_event(oai_socket sock, oai_buf *b, const char *msg) {
    oai_buf_clear(b);
    const char *m = (msg && msg[0]) ? msg : "generation failed";
    bool ok = oai_buf_append_cstr(b, "data: {\"error\":{\"message\":");
    ok &= oai_buf_append_json_str(b, m, strlen(m));
    ok &= oai_buf_append_cstr(b, ",\"type\":\"server_error\",\"param\":null,\"code\":null}}\n\n");
    return ok && oai_net_send_all(sock, b->data, b->len);
}

static bool append_usage_timings(oai_buf *b, const velri_oai_request_stats *st,
                                 const char *suffix) {
    return oai_buf_appendf(
        b,
        ",\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u,"
        "\"prompt_tokens_details\":{\"cached_tokens\":%u}},"
        "\"timings\":{\"prompt_n\":%u,\"cache_n\":%u,\"prompt_ms\":%.3f,"
        "\"prompt_per_second\":%.2f,\"predicted_n\":%u,\"predicted_ms\":%.3f,"
        "\"predicted_per_second\":%.2f}%s",
        st->prompt_tokens, st->completion_tokens, st->prompt_tokens + st->completion_tokens,
        st->cached_prompt_tokens, st->prompt_tokens, st->cached_prompt_tokens, st->prefill_ms,
        st->prefill_tok_s, st->decode_steps, st->decode_ms, st->decode_tok_s, suffix);
}

static bool emit_sse_chunk(oai_socket sock, oai_buf *b, bool is_chat, const char *cmpl_id,
                           int64_t created, const char *model_id, const char *sys_fp,
                           const char *role_or_null, const char *field_or_null, const char *text,
                           size_t text_len, const char *finish_reason_or_null) {
    oai_buf_clear(b);
    bool ok = append_json_envelope(b, "data: {\"id\":", cmpl_id,
                                   is_chat ? "chat.completion.chunk" : "text_completion", created,
                                   model_id, sys_fp);
    if (is_chat) {
        ok &= oai_buf_append_cstr(b, ",\"choices\":[{\"index\":0,\"delta\":{");
        if (role_or_null) {
            ok &= oai_buf_append_cstr(b, "\"role\":");
            ok &= oai_buf_append_json_str(b, role_or_null, strlen(role_or_null));
        }
        if (text != nullptr) {
            if (role_or_null) ok &= oai_buf_append_cstr(b, ",");
            const char *field = field_or_null ? field_or_null : "content";
            ok &= oai_buf_append_cstr(b, "\"");
            ok &= oai_buf_append_cstr(b, field);
            ok &= oai_buf_append_cstr(b, "\":");
            ok &= oai_buf_append_json_str(b, text, text_len);
        }
        ok &= oai_buf_append_cstr(b, "},\"finish_reason\":");
    } else {
        ok &= oai_buf_append_cstr(b, ",\"choices\":[{\"index\":0,\"text\":");
        ok &= oai_buf_append_json_str(b, text ? text : "", text ? text_len : 0U);
        ok &= oai_buf_append_cstr(b, ",\"logprobs\":null,\"finish_reason\":");
    }
    ok &= finish_reason_or_null
              ? oai_buf_append_json_str(b, finish_reason_or_null, strlen(finish_reason_or_null))
              : oai_buf_append_cstr(b, "null");
    ok &= oai_buf_append_cstr(b, "}]}\n\n");
    return ok && oai_net_send_all(sock, b->data, b->len);
}

static bool emit_sse_usage(oai_socket sock, oai_buf *b, bool is_chat, const char *cmpl_id,
                           int64_t created, const char *model_id, const char *sys_fp,
                           const velri_oai_request_stats *st) {
    oai_buf_clear(b);
    bool ok = append_json_envelope(b, "data: {\"id\":", cmpl_id,
                                   is_chat ? "chat.completion.chunk" : "text_completion", created,
                                   model_id, sys_fp);
    ok &= oai_buf_append_cstr(b, ",\"choices\":[]");
    ok &= append_usage_timings(b, st, "}\n\n");
    return ok && oai_net_send_all(sock, b->data, b->len);
}

static bool oai_start_sse_stream(const velri_oai_server *srv, oai_session_slot *slot,
                                 const oai_gen_job *job, const char *cmpl_id, int64_t created,
                                 bool *out_started) {
    if (!send_sse_headers(job->sock)) return false;
    *out_started = true;
    return !job->is_chat || emit_sse_chunk(job->sock, &slot->sse_buf, true, cmpl_id, created,
                                           srv->model_id, srv->system_fingerprint, "assistant",
                                           "content", "", 0U, nullptr);
}

static bool emit_sse_tool_call_chunk(oai_socket sock, oai_buf *b, const char *cmpl_id,
                                     int64_t created, const char *model_id, const char *sys_fp,
                                     uint32_t tc_index, const char *call_id, const char *fn_name,
                                     size_t fn_name_len, const char *fn_args, size_t fn_args_len) {
    oai_buf_clear(b);
    bool ok = append_json_envelope(b, "data: {\"id\":", cmpl_id, "chat.completion.chunk", created,
                                   model_id, sys_fp);
    ok &= oai_buf_appendf(b, ",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":%u,\"id\":",
                          tc_index);
    ok &= oai_buf_append_json_str(b, call_id, strlen(call_id));
    ok &= oai_buf_append_cstr(b, ",\"type\":\"function\",\"function\":{\"name\":");
    ok &= oai_buf_append_json_str(b, fn_name, fn_name_len);
    ok &= oai_buf_append_cstr(b, ",\"arguments\":");
    ok &= oai_buf_append_json_str(b, fn_args, fn_args_len);
    ok &= oai_buf_append_cstr(b, "}}]},\"finish_reason\":null}]}\n\n");
    return ok && oai_net_send_all(sock, b->data, b->len);
}

static bool oai_emit_text(const velri_oai_server *srv, oai_session_slot *slot,
                          const oai_gen_job *job, const char *cmpl_id, int64_t created,
                          const char *data, size_t len, bool is_reasoning, bool *out_client_gone) {
    if (!is_reasoning && slot->trim_content_leading_nl) {
        while (len > 0U && (*data == '\n' || *data == '\r')) {
            data++;
            len--;
        }
        if (len > 0U) slot->trim_content_leading_nl = false;
    }
    if (len == 0U) return true;
    if (job->greq.stream) {
        const char *field = (job->is_chat && is_reasoning) ? "reasoning_content" : "content";
        if (!emit_sse_chunk(job->sock, &slot->sse_buf, job->is_chat, cmpl_id, created,
                            srv->model_id, srv->system_fingerprint, nullptr, field, data, len,
                            nullptr)) {
            *out_client_gone = true;
            return false;
        }
        return true;
    }
    (void)oai_buf_append((job->is_chat && is_reasoning) ? &slot->full_reasoning : &slot->full_text,
                         data, len);
    return true;
}

static bool oai_finish_tool_call(const velri_oai_server *srv, oai_session_slot *slot,
                                 const oai_gen_job *job, const char *cmpl_id, int64_t created,
                                 bool *out_client_gone) {
    bool parsed = oai_parse_tool_call_body(slot->tool_buf.data ? slot->tool_buf.data : "",
                                           slot->tool_buf.len, &slot->tool_name, &slot->tool_args);
    if (!parsed) {
        /* Fallback: preserve malformed `<tool_call>...</tool_call>` verbatim in `content`. */
        static const char k_tc_open[] = "<tool_call>";
        static const char k_tc_close[] = "</tool_call>";
        bool ok = oai_emit_text(srv, slot, job, cmpl_id, created, k_tc_open, sizeof(k_tc_open) - 1U,
                                false, out_client_gone);
        if (ok && slot->tool_buf.len > 0U) {
            ok = oai_emit_text(srv, slot, job, cmpl_id, created, slot->tool_buf.data,
                               slot->tool_buf.len, false, out_client_gone);
        }
        if (ok) {
            ok = oai_emit_text(srv, slot, job, cmpl_id, created, k_tc_close,
                               sizeof(k_tc_close) - 1U, false, out_client_gone);
        }
        oai_buf_clear(&slot->tool_buf);
        return ok;
    }

    uint32_t tc_idx = slot->num_tool_calls++;
    char call_id[64];
    snprintf(call_id, sizeof(call_id), "call_%" PRIu64 "_%u", job->req_id, tc_idx);
    const char *fn_name = slot->tool_name.data ? slot->tool_name.data : "";
    const char *fn_args = slot->tool_args.data ? slot->tool_args.data : "{}";
    size_t fn_args_len = slot->tool_args.data ? slot->tool_args.len : 2U;

    oai_buf_clear(&slot->tool_buf);
    if (job->greq.stream) {
        if (!emit_sse_tool_call_chunk(job->sock, &slot->sse_buf, cmpl_id, created, srv->model_id,
                                      srv->system_fingerprint, tc_idx, call_id, fn_name,
                                      slot->tool_name.len, fn_args, fn_args_len)) {
            *out_client_gone = true;
            return false;
        }
        return true;
    }

    if (tc_idx > 0U) {
        (void)oai_buf_append_cstr(&slot->full_tool_calls_json, ",");
    }
    (void)oai_buf_append_cstr(&slot->full_tool_calls_json, "{\"id\":");
    (void)oai_buf_append_json_str(&slot->full_tool_calls_json, call_id, strlen(call_id));
    (void)oai_buf_append_cstr(&slot->full_tool_calls_json,
                              ",\"type\":\"function\",\"function\":{\"name\":");
    (void)oai_buf_append_json_str(&slot->full_tool_calls_json, fn_name, slot->tool_name.len);
    (void)oai_buf_append_cstr(&slot->full_tool_calls_json, ",\"arguments\":");
    (void)oai_buf_append_json_str(&slot->full_tool_calls_json, fn_args, fn_args_len);
    (void)oai_buf_append_cstr(&slot->full_tool_calls_json, "}}");
    return true;
}

static bool oai_job_wants_tool_calls(const oai_gen_job *job) {
    if (!job || !job->is_chat || !job->greq.tools_json || job->greq.tools_json_len <= 2U) {
        return false;
    }
    if (job->greq.tool_choice_json && job->greq.tool_choice_json_len > 0U) {
        const char *p = job->greq.tool_choice_json;
        size_t n = job->greq.tool_choice_json_len;
        while (n > 0U && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) { p++; n--; }
        while (n > 0U && (p[n - 1U] == ' ' || p[n - 1U] == '\t' || p[n - 1U] == '\n' ||
                          p[n - 1U] == '\r')) { n--; }
        if (n == 6U && memcmp(p, "\"none\"", 6U) == 0) return false;
    }
    return true;
}

static void oai_clear_slot_scratch(oai_session_slot *slot, const oai_gen_job *job) {
    bool is_chat = job ? job->is_chat : false;
    bool prompt_opens_think = job ? job->prompt_opens_think : false;
    slot->think_state =
        !is_chat ? OAI_THINK_NONE : (prompt_opens_think ? OAI_THINK_INSIDE : OAI_THINK_MAYBE_OPEN);
    slot->trim_content_leading_nl = false;
    slot->parse_tool_calls = oai_job_wants_tool_calls(job);
    slot->in_tool_call = false;
    slot->num_tool_calls = 0U;
    oai_buf_clear(&slot->full_text);
    oai_buf_clear(&slot->full_reasoning);
    oai_buf_clear(&slot->full_tool_calls_json);
    oai_buf_clear(&slot->tool_buf);
    oai_buf_clear(&slot->tool_name);
    oai_buf_clear(&slot->tool_args);
    oai_buf_clear(&slot->pending);
    oai_buf_clear(&slot->tok_vis);
    oai_buf_clear(&slot->tok_raw);
    oai_buf_clear(&slot->probe);
}

static size_t oai_find_substr(const char *hay, size_t hay_len, const char *needle,
                              size_t needle_len) {
    if (needle_len == 0U || hay_len < needle_len) return hay_len;
    for (size_t i = 0U; i + needle_len <= hay_len; ++i) {
        if (hay[i] == needle[0] && memcmp(hay + i, needle, needle_len) == 0) return i;
    }
    return hay_len;
}

static size_t oai_partial_suffix_overlap(const char *s, size_t len, const char *tag, size_t tag_len) {
    size_t max_k = (tag_len > 1U) ? (tag_len - 1U) : 0U;
    if (max_k > len) max_k = len;
    for (size_t k = max_k; k > 0U; --k) {
        if (memcmp(s + len - k, tag, k) == 0) return k;
    }
    return 0U;
}

static bool tbuf_ends_with_trusted_think(const oai_tbuf *tb) {
    if (!tb || !tb->text.data || tb->text.len == 0U || tb->num_spans == 0U) return false;
    size_t end = tb->text.len;
    while (end > 0U && (tb->text.data[end - 1U] == '\n' || tb->text.data[end - 1U] == '\r' ||
                        tb->text.data[end - 1U] == ' ' || tb->text.data[end - 1U] == '\t')) {
        end--;
    }
    static const char k_open[] = "<think>";
    const size_t k_len = sizeof(k_open) - 1U;
    if (end < k_len || memcmp(tb->text.data + end - k_len, k_open, k_len) != 0) return false;
    size_t tag_start = end - k_len;
    size_t pos = 0U;
    for (size_t i = 0U; i < tb->num_spans; ++i) {
        size_t s_end = pos + tb->spans[i].len;
        if (s_end > tag_start && pos < end && !tb->spans[i].trusted) return false;
        pos = s_end;
    }
    return true;
}

/* Drain `slot->pending` respecting `<think>...</think>` transitions, stop holdback, and UTF-8
 * boundaries. When `flush_all` is true (stop/EOS/finalization), flushes everything remaining. */
static bool oai_drain_pending(const velri_oai_server *srv, oai_session_slot *slot,
                              const oai_gen_job *job, const char *cmpl_id, int64_t created,
                              size_t stop_hold, bool flush_all, bool *out_client_gone) {
    static const char k_open[] = "<think>";
    static const char k_close[] = "</think>";
    const size_t k_open_len = sizeof(k_open) - 1U;
    const size_t k_close_len = sizeof(k_close) - 1U;

    while (slot->pending.len > 0U) {
        if (slot->think_state == OAI_THINK_MAYBE_OPEN) {
            size_t cmp_n = (slot->pending.len < k_open_len) ? slot->pending.len : k_open_len;
            if (memcmp(slot->pending.data, k_open, cmp_n) == 0) {
                if (slot->pending.len < k_open_len) {
                    if (!flush_all) return true; /* Wait for more bytes to confirm <think> */
                    slot->think_state = OAI_THINK_NONE;
                } else {
                    buf_consume_prefix(&slot->pending, k_open_len);
                    slot->think_state = OAI_THINK_INSIDE;
                    continue;
                }
            } else {
                slot->think_state = OAI_THINK_NONE;
            }
        }

        if (slot->think_state == OAI_THINK_INSIDE) {
            size_t close_pos =
                oai_find_substr(slot->pending.data, slot->pending.len, k_close, k_close_len);
            if (close_pos < slot->pending.len) {
                if (close_pos > 0U &&
                    !oai_emit_text(srv, slot, job, cmpl_id, created, slot->pending.data, close_pos,
                                   true, out_client_gone)) {
                    return false;
                }
                buf_consume_prefix(&slot->pending, close_pos + k_close_len);
                slot->think_state = OAI_THINK_CLOSED;
                slot->trim_content_leading_nl = true;
                continue;
            }
            if (flush_all) {
                bool ok = oai_emit_text(srv, slot, job, cmpl_id, created, slot->pending.data,
                                        slot->pending.len, true, out_client_gone);
                oai_buf_clear(&slot->pending);
                return ok;
            }
            size_t tag_hold = oai_partial_suffix_overlap(slot->pending.data, slot->pending.len,
                                                         k_close, k_close_len);
            size_t hold = (stop_hold > tag_hold) ? stop_hold : tag_hold;
            if (slot->pending.len > hold) {
                size_t emit_len =
                    oai_utf8_complete_prefix(slot->pending.data, slot->pending.len - hold);
                if (emit_len > 0U) {
                    if (!oai_emit_text(srv, slot, job, cmpl_id, created, slot->pending.data,
                                       emit_len, true, out_client_gone)) {
                        return false;
                    }
                    buf_consume_prefix(&slot->pending, emit_len);
                }
            }
            return true;
        }

        /* OAI_THINK_NONE or OAI_THINK_CLOSED: emit normal content or parse <tool_call>. */
        if (slot->parse_tool_calls) {
            static const char k_tc_open[] = "<tool_call>";
            static const char k_tc_close[] = "</tool_call>";
            const size_t k_tc_open_len = sizeof(k_tc_open) - 1U;
            const size_t k_tc_close_len = sizeof(k_tc_close) - 1U;

            if (slot->in_tool_call) {
                size_t close_pos = oai_find_substr(slot->pending.data, slot->pending.len,
                                                   k_tc_close, k_tc_close_len);
                if (close_pos < slot->pending.len) {
                    if (close_pos > 0U) {
                        (void)oai_buf_append(&slot->tool_buf, slot->pending.data, close_pos);
                    }
                    buf_consume_prefix(&slot->pending, close_pos + k_tc_close_len);
                    slot->in_tool_call = false;
                    slot->trim_content_leading_nl = true;
                    if (!oai_finish_tool_call(srv, slot, job, cmpl_id, created, out_client_gone)) {
                        return false;
                    }
                    continue;
                }
                if (flush_all) {
                    if (slot->pending.len > 0U) {
                        (void)oai_buf_append(&slot->tool_buf, slot->pending.data,
                                             slot->pending.len);
                        oai_buf_clear(&slot->pending);
                    }
                    slot->in_tool_call = false;
                    bool ok = oai_emit_text(srv, slot, job, cmpl_id, created, k_tc_open,
                                            k_tc_open_len, false, out_client_gone);
                    if (ok && slot->tool_buf.len > 0U) {
                        ok = oai_emit_text(srv, slot, job, cmpl_id, created, slot->tool_buf.data,
                                           slot->tool_buf.len, false, out_client_gone);
                    }
                    oai_buf_clear(&slot->tool_buf);
                    return ok;
                }
                size_t tag_hold = oai_partial_suffix_overlap(slot->pending.data, slot->pending.len,
                                                             k_tc_close, k_tc_close_len);
                size_t hold = (stop_hold > tag_hold) ? stop_hold : tag_hold;
                if (slot->pending.len > hold) {
                    size_t take = slot->pending.len - hold;
                    (void)oai_buf_append(&slot->tool_buf, slot->pending.data, take);
                    buf_consume_prefix(&slot->pending, take);
                }
                return true;
            }

            size_t open_pos = oai_find_substr(slot->pending.data, slot->pending.len, k_tc_open,
                                              k_tc_open_len);
            if (open_pos < slot->pending.len) {
                if (open_pos > 0U &&
                    !oai_emit_text(srv, slot, job, cmpl_id, created, slot->pending.data, open_pos,
                                   false, out_client_gone)) {
                    return false;
                }
                buf_consume_prefix(&slot->pending, open_pos + k_tc_open_len);
                slot->in_tool_call = true;
                oai_buf_clear(&slot->tool_buf);
                continue;
            }
            if (flush_all) {
                bool ok = oai_emit_text(srv, slot, job, cmpl_id, created, slot->pending.data,
                                        slot->pending.len, false, out_client_gone);
                oai_buf_clear(&slot->pending);
                return ok;
            }
            size_t tag_hold = oai_partial_suffix_overlap(slot->pending.data, slot->pending.len,
                                                         k_tc_open, k_tc_open_len);
            size_t hold = (stop_hold > tag_hold) ? stop_hold : tag_hold;
            if (slot->pending.len > hold) {
                size_t emit_len =
                    oai_utf8_complete_prefix(slot->pending.data, slot->pending.len - hold);
                if (emit_len > 0U) {
                    if (!oai_emit_text(srv, slot, job, cmpl_id, created, slot->pending.data,
                                       emit_len, false, out_client_gone)) {
                        return false;
                    }
                    buf_consume_prefix(&slot->pending, emit_len);
                }
            }
            return true;
        }

        if (flush_all) {
            bool ok = oai_emit_text(srv, slot, job, cmpl_id, created, slot->pending.data,
                                    slot->pending.len, false, out_client_gone);
            oai_buf_clear(&slot->pending);
            return ok;
        }
        if (slot->pending.len > stop_hold) {
            size_t emit_len =
                oai_utf8_complete_prefix(slot->pending.data, slot->pending.len - stop_hold);
            if (emit_len > 0U) {
                if (!oai_emit_text(srv, slot, job, cmpl_id, created, slot->pending.data, emit_len,
                                   false, out_client_gone)) {
                    return false;
                }
                buf_consume_prefix(&slot->pending, emit_len);
            }
        }
        return true;
    }
    if (flush_all && slot->in_tool_call) {
        static const char k_tc_open[] = "<tool_call>";
        slot->in_tool_call = false;
        bool ok = oai_emit_text(srv, slot, job, cmpl_id, created, k_tc_open, sizeof(k_tc_open) - 1U,
                                false, out_client_gone);
        if (ok && slot->tool_buf.len > 0U) {
            ok = oai_emit_text(srv, slot, job, cmpl_id, created, slot->tool_buf.data,
                               slot->tool_buf.len, false, out_client_gone);
        }
        oai_buf_clear(&slot->tool_buf);
        return ok;
    }
    return true;
}

/* ---- Inference Handler (`/v1/completions` & `/v1/chat/completions`) ---- */

static bool decode_single_tok(const velri_tokenizer *tok, int32_t id, bool skip_special,
                              bool is_first, oai_buf *out) {
    oai_buf_clear(out);
    char stack_buf[256];
    size_t plen = 0U;
    velri_rc drc = velri_tokenizer_decode_piece(tok, id, skip_special, is_first, stack_buf,
                                                sizeof(stack_buf), &plen);
    if (drc == VELRI_RC_OK) {
        return plen == 0U || oai_buf_append(out, stack_buf, plen);
    }
    if (drc == VELRI_RC_ERR_OVERFLOW && plen > 0U) {
        char *heap_p = (char *)malloc(plen + 1U);
        if (!heap_p) return false;
        bool ok = (velri_tokenizer_decode_piece(tok, id, skip_special, is_first, heap_p, plen + 1U,
                                                &plen) == VELRI_RC_OK) &&
                  oai_buf_append(out, heap_p, plen);
        free(heap_p);
        return ok;
    }
    return false;
}

/* Decode one sampled token, apply stop matching & UTF-8-safe streaming emission.
 * Returns true if the sequence terminated (EOS, stop sequence, or dead client). */
static bool oai_process_sampled_token(const velri_oai_server *srv, oai_session_slot *slot,
                                      const oai_gen_job *job, const char *cmpl_id, int64_t created,
                                      int32_t tok, uint32_t *io_completion_tokens,
                                      char *finish_reason, size_t fr_cap, bool *out_client_gone) {
    if (velri_tokenizer_is_eos(srv->tok, tok)) {
        snprintf(finish_reason, fr_cap, "stop");
        return true;
    }

    bool is_first_tok = (*io_completion_tokens == 0U);
    (void)decode_single_tok(srv->tok, tok, true, is_first_tok, &slot->tok_vis);
    if (slot->tok_vis.len == 0U) {
        bool have_raw = false;
        if (job->greq.num_stops > 0U || job->is_chat) {
            have_raw = decode_single_tok(srv->tok, tok, false, is_first_tok, &slot->tok_raw) &&
                       slot->tok_raw.len > 0U;
        }
        if (have_raw && job->greq.num_stops > 0U) {
            oai_buf_clear(&slot->probe);
            if (slot->pending.len > 0U) {
                (void)oai_buf_append(&slot->probe, slot->pending.data, slot->pending.len);
            }
            (void)oai_buf_append(&slot->probe, slot->tok_raw.data, slot->tok_raw.len);
            size_t match_pos = slot->probe.len, hold = 0U;
            if (oai_match_stop(slot->probe.data ? slot->probe.data : "", slot->probe.len,
                               job->greq.stops, job->greq.num_stops, &match_pos, &hold)) {
                if (match_pos < slot->pending.len) slot->pending.len = match_pos;
                (void)oai_drain_pending(srv, slot, job, cmpl_id, created, 0U, true,
                                        out_client_gone);
                snprintf(finish_reason, fr_cap, "stop");
                return true;
            }
        }
        if (have_raw && job->is_chat) {
            static const char k_open[] = "<think>";
            static const char k_close[] = "</think>";
            static const char k_tc_open[] = "<tool_call>";
            static const char k_tc_close[] = "</tool_call>";
            if (slot->think_state == OAI_THINK_INSIDE &&
                slot->tok_raw.len == sizeof(k_close) - 1U &&
                memcmp(slot->tok_raw.data, k_close, sizeof(k_close) - 1U) == 0) {
                if (!oai_drain_pending(srv, slot, job, cmpl_id, created, 0U, true,
                                       out_client_gone)) {
                    snprintf(finish_reason, fr_cap, "cancelled");
                    return true;
                }
                slot->think_state = OAI_THINK_CLOSED;
                slot->trim_content_leading_nl = true;
            } else if (slot->think_state == OAI_THINK_MAYBE_OPEN && slot->pending.len == 0U &&
                       slot->tok_raw.len == sizeof(k_open) - 1U &&
                       memcmp(slot->tok_raw.data, k_open, sizeof(k_open) - 1U) == 0) {
                slot->think_state = OAI_THINK_INSIDE;
            } else if (slot->parse_tool_calls && slot->think_state != OAI_THINK_INSIDE) {
                if (!slot->in_tool_call && slot->tok_raw.len == sizeof(k_tc_open) - 1U &&
                    memcmp(slot->tok_raw.data, k_tc_open, sizeof(k_tc_open) - 1U) == 0) {
                    if (slot->think_state == OAI_THINK_MAYBE_OPEN) {
                        slot->think_state = OAI_THINK_NONE;
                    }
                    if (slot->pending.len > 0U &&
                        !oai_drain_pending(srv, slot, job, cmpl_id, created, 0U, true,
                                           out_client_gone)) {
                        snprintf(finish_reason, fr_cap, "cancelled");
                        return true;
                    }
                    slot->in_tool_call = true;
                    oai_buf_clear(&slot->tool_buf);
                } else if (slot->in_tool_call && slot->tok_raw.len == sizeof(k_tc_close) - 1U &&
                           memcmp(slot->tok_raw.data, k_tc_close, sizeof(k_tc_close) - 1U) == 0) {
                    if (slot->pending.len > 0U) {
                        (void)oai_buf_append(&slot->tool_buf, slot->pending.data,
                                             slot->pending.len);
                        oai_buf_clear(&slot->pending);
                    }
                    slot->in_tool_call = false;
                    slot->trim_content_leading_nl = true;
                    if (!oai_finish_tool_call(srv, slot, job, cmpl_id, created, out_client_gone)) {
                        snprintf(finish_reason, fr_cap, "cancelled");
                        return true;
                    }
                }
            }
        }
        (*io_completion_tokens)++;
        return false;
    }

    (*io_completion_tokens)++;
    (void)oai_buf_append(&slot->pending, slot->tok_vis.data, slot->tok_vis.len);

    size_t match_pos = slot->pending.len, hold = 0U;
    if (oai_match_stop(slot->pending.data ? slot->pending.data : "", slot->pending.len,
                       job->greq.stops, job->greq.num_stops, &match_pos, &hold)) {
        slot->pending.len = match_pos;
        (void)oai_drain_pending(srv, slot, job, cmpl_id, created, 0U, true, out_client_gone);
        snprintf(finish_reason, fr_cap, "stop");
        return true;
    }

    if (!oai_drain_pending(srv, slot, job, cmpl_id, created, hold, false, out_client_gone)) {
        snprintf(finish_reason, fr_cap, "cancelled");
        return true;
    }
    return false;
}

/* Flush trailing pending text and send final SSE trailer or JSON HTTP response. */
static bool oai_finalize_response(const velri_oai_server *srv, oai_session_slot *slot,
                                  const oai_gen_job *job, const char *cmpl_id, int64_t created,
                                  bool stream_started, bool client_gone, bool had_error,
                                  const char *err_msg_or_null, char *finish_reason, size_t fr_cap,
                                  velri_oai_request_stats *stats) {
    bool keep_alive_ok = false;
    if (!client_gone && !had_error && (slot->pending.len > 0U || slot->in_tool_call)) {
        if (!oai_drain_pending(srv, slot, job, cmpl_id, created, 0U, true, &client_gone)) {
            snprintf(finish_reason, fr_cap, "cancelled");
        }
    }
    if (!client_gone && !had_error && slot->num_tool_calls > 0U &&
        strcmp(finish_reason, "stop") == 0) {
        snprintf(finish_reason, fr_cap, "tool_calls");
    }
    snprintf(stats->finish_reason, sizeof(stats->finish_reason), "%s", finish_reason);

    oai_socket sock = job->sock;
    bool is_chat = job->is_chat;
    if (job->greq.stream) {
        if (had_error) {
            if (stream_started) {
                (void)emit_sse_error_event(sock, &slot->sse_buf,
                                           err_msg_or_null ? err_msg_or_null : "generation failed");
            } else {
                (void)send_oai_error(sock, 500, "server_error",
                                     err_msg_or_null ? err_msg_or_null : "generation failed",
                                     false);
            }
            stats->http_status = 500;
        } else if (!client_gone) {
            (void)emit_sse_chunk(sock, &slot->sse_buf, is_chat, cmpl_id, created, srv->model_id,
                                 srv->system_fingerprint, nullptr, nullptr, is_chat ? nullptr : "",
                                 0U, finish_reason);
            if (job->greq.include_usage) {
                (void)emit_sse_usage(sock, &slot->sse_buf, is_chat, cmpl_id, created, srv->model_id,
                                     srv->system_fingerprint, stats);
            }
            static const char k_done[] = "data: [DONE]\n\n";
            (void)oai_net_send_all(sock, k_done, sizeof(k_done) - 1U);
            stats->http_status = 200;
        } else {
            stats->http_status = 499;
        }
        return false;
    }

    if (had_error) {
        stats->http_status = 500;
        (void)send_oai_error(sock, 500, "server_error",
                             err_msg_or_null ? err_msg_or_null : "generation failed", false);
        return false;
    }
    if (client_gone) {
        stats->http_status = 499;
        return false;
    }

    oai_buf *resp = &slot->resp_buf;
    oai_buf_clear(resp);
    bool ok = append_json_envelope(resp, "{\"id\":", cmpl_id,
                                   is_chat ? "chat.completion" : "text_completion", created,
                                   srv->model_id, srv->system_fingerprint);
    if (is_chat) {
        ok &= oai_buf_append_cstr(resp, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",");
        if (slot->full_reasoning.len > 0U) {
            ok &= oai_buf_append_cstr(resp, "\"reasoning_content\":");
            ok &= oai_buf_append_json_str(resp, slot->full_reasoning.data, slot->full_reasoning.len);
            ok &= oai_buf_append_cstr(resp, ",");
        }
        ok &= oai_buf_append_cstr(resp, "\"content\":");
        if (slot->num_tool_calls > 0U && slot->full_text.len == 0U) {
            ok &= oai_buf_append_cstr(resp, "null");
        } else {
            ok &= oai_buf_append_json_str(resp, slot->full_text.data ? slot->full_text.data : "",
                                          slot->full_text.len);
        }
        if (slot->num_tool_calls > 0U) {
            ok &= oai_buf_append_cstr(resp, ",\"tool_calls\":[");
            ok &= oai_buf_append(resp, slot->full_tool_calls_json.data,
                                 slot->full_tool_calls_json.len);
            ok &= oai_buf_append_cstr(resp, "]");
        }
        ok &= oai_buf_append_cstr(resp, "},\"finish_reason\":");
    } else {
        ok &= oai_buf_append_cstr(resp, ",\"choices\":[{\"index\":0,\"text\":");
        ok &= oai_buf_append_json_str(resp, slot->full_text.data ? slot->full_text.data : "",
                                      slot->full_text.len);
        ok &= oai_buf_append_cstr(resp, ",\"logprobs\":null,\"finish_reason\":");
    }
    ok &= oai_buf_append_json_str(resp, finish_reason, strlen(finish_reason));
    ok &= oai_buf_append_cstr(resp, "}]");
    ok &= append_usage_timings(resp, stats, "}");
    if (ok) {
        stats->http_status = 200;
        bool want_ka = job->keep_alive &&
                       !atomic_load_explicit(&srv->stopping, memory_order_acquire);
        if (send_http_response(sock, 200, "application/json; charset=utf-8", resp->data, resp->len,
                               want_ka)) {
            keep_alive_ok = want_ka;
        }
    } else {
        stats->http_status = 500;
        (void)send_oai_error(sock, 500, "server_error", "out of memory formatting response", false);
    }
    return keep_alive_ok;
}

/* Returns true if the socket stays eligible for HTTP/1.1 Keep-Alive reuse. */
static bool run_generation_job(velri_oai_server *srv, uint32_t slot_idx, oai_gen_job *job) {
    oai_socket sock = job->sock;
    bool is_chat = job->is_chat;
    bool keep_alive_ok = false;

    velri_oai_request_stats stats;
    memset(&stats, 0, sizeof(stats));
    stats.request_id = job->req_id;
    stats.stream = job->greq.stream;
    stats.prompt_tokens = (uint32_t)job->prompt_tok_count;
    snprintf(stats.method, sizeof(stats.method), "%s", job->method);
    snprintf(stats.endpoint, sizeof(stats.endpoint), "%s", job->endpoint);

    oai_session_slot *slot = &srv->slots[slot_idx];
    velri_session *sess = slot->sess;
    velri_cancel *cancel = slot->cancel;
    uint32_t max_ctx = velri_session_max_ctx(sess);

    /* Atomically check shutdown + arm cancel + register active_sock so reactor monitors disconnect
     * asynchronously during BOTH prefill and decode. */
    oai_mutex_lock(srv->slot_mtx);
    if (atomic_load_explicit(&srv->stopping, memory_order_acquire)) {
        oai_mutex_unlock(srv->slot_mtx);
        stats.http_status = 503;
        snprintf(stats.finish_reason, sizeof(stats.finish_reason), "cancelled");
        (void)send_oai_error(sock, 503, "server_error", "server shutting down", false);
        goto report;
    }
    slot->active_sock = sock;
    slot->peer_dead = false;
    velri_cancel_reset(cancel);
    oai_mutex_unlock(srv->slot_mtx);
    oai_wakeup_signal(srv->wakeup);

    if (oai_net_peer_closed(sock)) {
        velri_cancel_trigger(cancel);
        stats.http_status = 499;
        snprintf(stats.finish_reason, sizeof(stats.finish_reason), "cancelled");
        goto cleanup_slot;
    }

    uint32_t prompt_n = (uint32_t)job->prompt_tok_count;
    uint32_t avail_gen = max_ctx - prompt_n + 1U;
    uint32_t max_gen = (job->greq.max_tokens < avail_gen) ? job->greq.max_tokens : avail_gen;

    /* ---- KV Prefix Cache Match & O(delta) Rewind ---- */
    uint32_t common = velri_session_common_prefix(sess, job->prompt_ids, prompt_n);
    uint32_t reuse = (common >= prompt_n) ? (prompt_n - 1U) : common;
    uint32_t cached_tokens = 0U;
    bool need_reset = false;
    if (reuse > 0U) {
        if (velri_session_rewind_to(sess, reuse) == VELRI_RC_OK) {
            cached_tokens = velri_session_kv_len(sess);
        } else {
            need_reset = true;
        }
    } else if (velri_session_kv_len(sess) > 0U || velri_session_needs_reset(sess)) {
        need_reset = true;
    }
    if (need_reset && velri_session_reset(sess) != VELRI_RC_OK) {
        stats.http_status = 500;
        snprintf(stats.finish_reason, sizeof(stats.finish_reason), "error");
        (void)send_oai_error(sock, 500, "server_error", "session reset failed", false);
        goto cleanup_slot;
    }
    stats.cached_prompt_tokens = cached_tokens;

    char cmpl_id[64];
    int64_t created = oai_unix_time_sec();
    snprintf(cmpl_id, sizeof(cmpl_id), "%s-%" PRId64 "-%" PRIu64,
             is_chat ? "chatcmpl" : "cmpl", created, job->req_id);

    velri_sampling_params step_samp = job->greq.sampling;
    step_samp.skip_logits = true;
    if (!job->greq.has_seed) step_samp.seed = next_random_seed(srv);
    step_samp.reseed = true;

    bool stream_started = false;
    if (job->greq.stream &&
        !oai_start_sse_stream(srv, slot, job, cmpl_id, created, &stream_started)) {
        stats.http_status = 499;
        snprintf(stats.finish_reason, sizeof(stats.finish_reason), "cancelled");
        goto cleanup_slot;
    }

    /* ---- Prefill Delta Suffix Only ---- */
    uint32_t delta_n = prompt_n - cached_tokens;
    const int32_t *delta_ids = job->prompt_ids + cached_tokens;

    velri_step_result sres;
    uint64_t t_pre0 = velri_monotonic_ns();
    velri_rc rc = velri_session_step(sess, delta_ids, delta_n, &step_samp, cancel, &sres);
    uint64_t t_pre1 = velri_monotonic_ns();

    stats.prefill_ms = (double)(t_pre1 - t_pre0) * 1e-6;
    stats.ttft_ms = stats.prefill_ms;
    stats.prefill_tok_s =
        (stats.prefill_ms > 0.0) ? ((double)delta_n * 1000.0 / stats.prefill_ms) : 0.0;
    step_samp.reseed = false;

    if (rc != VELRI_RC_OK) {
        if (velri_session_needs_reset(sess)) (void)velri_session_reset(sess);
        if (rc == VELRI_RC_ERR_CANCELLED) {
            stats.http_status = 499;
            snprintf(stats.finish_reason, sizeof(stats.finish_reason), "cancelled");
        } else {
            stats.http_status = 500;
            snprintf(stats.finish_reason, sizeof(stats.finish_reason), "error");
            if (stream_started) {
                char perr[128];
                snprintf(perr, sizeof(perr), "prefill failed (%s)", velri_rc_str(rc));
                (void)emit_sse_error_event(sock, &slot->sse_buf, perr);
            } else {
                (void)send_oai_error(sock, 500, "server_error", velri_rc_str(rc), false);
            }
        }
        goto cleanup_slot;
    }

    /* ---- Decode Loop + UTF-8 Safe Streaming + Stop Matching (Reusing Slot Buffers) ---- */
    oai_clear_slot_scratch(slot, job);

    char finish_reason[32] = "length";
    bool client_gone = false;
    bool had_error = false;
    uint64_t decode_ns_accum = 0ULL;
    uint32_t decode_steps = 0U;
    uint32_t completion_tokens = 0U;
    int32_t next_tok = sres.sampled_token;

    for (uint32_t step = 0U; step < max_gen; ++step) {
        if (step > 0U) {
            if (atomic_load_explicit(&srv->stopping, memory_order_acquire) ||
                velri_cancel_triggered(cancel) || oai_net_peer_closed(sock)) {
                velri_cancel_trigger(cancel);
                client_gone = true;
                snprintf(finish_reason, sizeof(finish_reason), "cancelled");
                break;
            }
            uint64_t td0 = velri_monotonic_ns();
            rc = velri_session_step(sess, &next_tok, 1U, &step_samp, cancel, &sres);
            uint64_t td1 = velri_monotonic_ns();
            if (rc != VELRI_RC_OK) {
                if (rc == VELRI_RC_ERR_CANCELLED) {
                    client_gone = true;
                    snprintf(finish_reason, sizeof(finish_reason), "cancelled");
                } else {
                    had_error = true;
                    snprintf(finish_reason, sizeof(finish_reason), "error");
                }
                break;
            }
            decode_ns_accum += (td1 - td0);
            decode_steps++;
            next_tok = sres.sampled_token;
        }
        if (oai_process_sampled_token(srv, slot, job, cmpl_id, created, next_tok,
                                      &completion_tokens, finish_reason, sizeof(finish_reason),
                                      &client_gone)) {
            break;
        }
    }

    if (velri_session_needs_reset(sess)) (void)velri_session_reset(sess);

    stats.completion_tokens = completion_tokens;
    stats.decode_steps = decode_steps;
    stats.decode_ms = (double)decode_ns_accum * 1e-6;
    stats.decode_tok_s =
        (decode_steps > 0U && stats.decode_ms > 0.0)
            ? ((double)decode_steps * 1000.0 / stats.decode_ms)
            : 0.0;

    keep_alive_ok =
        oai_finalize_response(srv, slot, job, cmpl_id, created, stream_started, client_gone,
                              had_error, nullptr, finish_reason, sizeof(finish_reason), &stats);

cleanup_slot:
    oai_mutex_lock(srv->slot_mtx);
    slot->active_sock = OAI_INVALID_SOCKET;
    slot->peer_dead = false;
    oai_mutex_unlock(srv->slot_mtx);

report:
    stats.total_ms = (double)(velri_monotonic_ns() - job->t_req_start) * 1e-6;
    if (srv->on_request) {
        srv->on_request(srv->on_request_ctx, &stats);
    }
    return keep_alive_ok;
}

/* ---- Non-Blocking HTTP Reactor Helpers ---- */

static void conn_release(oai_conn *c, bool close_sock) {
    if (!c) return;
    if (close_sock && c->sock != OAI_INVALID_SOCKET) {
        oai_net_shutdown_close(c->sock);
    }
    c->sock = OAI_INVALID_SOCKET;
    c->in_use = false;
    c->phase = OAI_CONN_HEADERS;
    c->hdr_scanned = 0U;
    c->content_length = 0U;
    c->keep_alive = false;
    c->reqs_served = 0U;
    oai_buf_clear(&c->raw);
    oai_buf_clear(&c->body);
    memset(&c->cp, 0, sizeof(c->cp));
}

static oai_conn *conn_acquire(velri_oai_server *srv, oai_socket sock, uint32_t reqs_served,
                              oai_buf *initial_raw) {
    for (uint32_t i = 0U; i < OAI_MAX_CONNS; ++i) {
        if (!srv->conns[i].in_use) {
            oai_conn *c = &srv->conns[i];
            c->in_use = true;
            c->sock = sock;
            c->phase = OAI_CONN_HEADERS;
            c->hdr_scanned = 0U;
            c->content_length = 0U;
            c->keep_alive = true;
            c->reqs_served = reqs_served;
            c->last_activity_ns = velri_monotonic_ns();
            oai_buf_clear(&c->raw);
            oai_buf_clear(&c->body);
            memset(&c->cp, 0, sizeof(c->cp));
            if (initial_raw && initial_raw->len > 0U) {
                (void)oai_buf_append(&c->raw, initial_raw->data, initial_raw->len);
            }
            return c;
        }
    }
    return nullptr;
}

/* Parse JSON, validate model ID, render chat template, tokenize, and hand off to generation
 * workers/scheduler — runs on the dedicated prepare thread so the reactor never blocks. */
static void prepare_and_enqueue_job(velri_oai_server *srv, oai_gen_job *job) {
    velri_oai_request_stats stats;
    memset(&stats, 0, sizeof(stats));
    stats.request_id = job->req_id;
    snprintf(stats.method, sizeof(stats.method), "%s", job->method);
    snprintf(stats.endpoint, sizeof(stats.endpoint), "%s", job->endpoint);

    oai_tbuf prompt_buf;
    oai_tbuf_init(&prompt_buf);
    int err_status = 500;
    const char *err_type = "server_error";
    const char *err_msg = "out of memory";
    const char *err_reason = "error";
    bool err_ka = false;
    char emsg[600];

    char parse_err[256] = {0};
    bool parsed = oai_parse_gen_request(job->raw_body.data ? job->raw_body.data : "",
                                        job->raw_body.len, job->is_chat, &srv->default_sampling,
                                        &job->greq, parse_err, sizeof(parse_err));
    oai_buf_free(&job->raw_body);
    if (!parsed) {
        err_status = 400;
        err_type = "invalid_request_error";
        err_msg = parse_err;
        err_ka = job->http_keep_alive;
        goto fail_err;
    }
    stats.stream = job->greq.stream;

    /* Strict OpenAI model validation: reject unknown explicit "model" with 404. */
    if (job->greq.has_model && strcmp(job->greq.model, srv->model_id) != 0) {
        snprintf(emsg, sizeof(emsg), "model '%s' not found (loaded model: '%s')", job->greq.model,
                 srv->model_id);
        err_status = 404;
        err_type = "invalid_request_error";
        err_msg = emsg;
        err_ka = job->http_keep_alive;
        goto fail_err;
    }

    bool add_bos = false;
    if (job->is_chat) {
        if (srv->map_developer_to_system) {
            for (size_t i = 0U; i < job->greq.num_messages; ++i) {
                if (strcmp(job->greq.messages[i].role, "developer") == 0) {
                    snprintf(job->greq.messages[i].role, sizeof(job->greq.messages[i].role),
                             "system");
                }
            }
        }
        oai_jinja_inputs jin = {
            .messages = job->greq.messages,
            .num_messages = job->greq.num_messages,
            .tools_json = job->greq.tools_json,
            .tools_json_len = job->greq.tools_json_len,
            .tool_choice_json = job->greq.tool_choice_json,
            .tool_choice_json_len = job->greq.tool_choice_json_len,
            .kwargs_json = job->greq.chat_template_kwargs_json,
            .kwargs_json_len = job->greq.chat_template_kwargs_json_len,
            .add_generation_prompt = true,
            .enable_thinking = job->greq.has_reasoning_effort
                                   ? job->greq.reasoning_effort_enable_thinking
                                   : srv->enable_thinking,
            .reasoning_effort = job->greq.has_reasoning_effort ? job->greq.reasoning_effort : nullptr,
        };
        char tpl_err[512] = {0};
        if (!oai_format_chat_prompt(srv->tok, srv->chat_template, srv->compiled_tpl, &jin,
                                    &prompt_buf, job->greq.stops, &job->greq.num_stops, &add_bos,
                                    tpl_err, sizeof(tpl_err))) {
            snprintf(emsg, sizeof(emsg), "%s",
                     tpl_err[0] ? tpl_err : "failed formatting chat prompt");
            err_status = 400;
            err_type = "invalid_request_error";
            err_msg = emsg;
            err_ka = job->http_keep_alive;
            goto fail_err;
        }
        job->prompt_opens_think = tbuf_ends_with_trusted_think(&prompt_buf);
    } else {
        int32_t bos = velri_tokenizer_bos_id(srv->tok);
        add_bos = (bos >= 0 && !velri_tokenizer_is_eos(srv->tok, bos));
        if (!oai_tbuf_append(&prompt_buf, job->greq.prompt ? job->greq.prompt : "",
                             job->greq.prompt_len, true)) {
            goto fail_err;
        }
    }

    uint32_t max_ctx = srv->max_ctx;
    size_t est_cap = prompt_buf.text.len + 1U;
    if (est_cap > (size_t)max_ctx) est_cap = (size_t)max_ctx;
    if (est_cap == 0U) est_cap = 1U;
    job->prompt_ids = (int32_t *)malloc(est_cap * sizeof(int32_t));
    if (!job->prompt_ids) goto fail_err;

    size_t prompt_tok_count = 0U;
    velri_rc trc = oai_encode_trusted_prompt(srv->tok, &prompt_buf, add_bos, job->prompt_ids,
                                             est_cap, &prompt_tok_count);
    if (trc == VELRI_RC_ERR_OVERFLOW && prompt_tok_count <= (size_t)max_ctx &&
        prompt_tok_count > est_cap) {
        int32_t *grown = (int32_t *)realloc(job->prompt_ids, prompt_tok_count * sizeof(int32_t));
        if (!grown) goto fail_err;
        job->prompt_ids = grown;
        trc = oai_encode_trusted_prompt(srv->tok, &prompt_buf, add_bos, job->prompt_ids,
                                        prompt_tok_count, &prompt_tok_count);
    }
    oai_tbuf_free(&prompt_buf);

    if (trc == VELRI_RC_ERR_OVERFLOW || prompt_tok_count > (size_t)max_ctx) {
        snprintf(emsg, sizeof(emsg), "prompt length (%zu) exceeds context window (%u)",
                 prompt_tok_count, max_ctx);
        err_status = 400;
        err_type = "invalid_request_error";
        err_msg = emsg;
        err_ka = job->http_keep_alive;
        goto fail_err;
    }
    if (trc != VELRI_RC_OK || prompt_tok_count == 0U) {
        err_status = (trc == VELRI_RC_OK) ? 400 : 500;
        err_type = (trc == VELRI_RC_OK) ? "invalid_request_error" : "server_error";
        err_msg = (trc == VELRI_RC_OK) ? "prompt encoded to 0 tokens" : "tokenization failed";
        err_ka = job->http_keep_alive && err_status == 400;
        goto fail_err;
    }
    job->prompt_tok_count = prompt_tok_count;
    job->keep_alive = (!job->greq.stream && job->http_keep_alive);

    /* Prefix-aware dispatch: route directly to best-prefix idle slot if one exists; else queue. */
    oai_mutex_lock(srv->gen_mtx);
    if (atomic_load_explicit(&srv->stopping, memory_order_acquire)) {
        oai_mutex_unlock(srv->gen_mtx);
        err_status = 503;
        err_reason = "cancelled";
        err_msg = "server shutting down";
        goto fail_err;
    }

    int best_idle = -1;
    uint32_t best_pref = 0U;
    if (!srv->batch_eng) {
        for (uint32_t i = 0U; i < srv->concurrency; ++i) {
            if (!srv->slots[i].busy && srv->slots[i].assigned_job == nullptr) {
                uint32_t pref = velri_session_common_prefix(srv->slots[i].sess, job->prompt_ids,
                                                            (uint32_t)job->prompt_tok_count);
                if (best_idle < 0 || pref > best_pref) {
                    best_idle = (int)i;
                    best_pref = pref;
                }
            }
        }
    }

    if (best_idle < 0 && srv->gen_count >= srv->gen_cap) {
        oai_mutex_unlock(srv->gen_mtx);
        err_status = 429;
        err_type = "rate_limit_error";
        err_msg = "generation queue full";
        err_ka = job->http_keep_alive;
        goto fail_err;
    }

    if (best_idle >= 0) {
        srv->slots[best_idle].assigned_job = job;
        oai_cond_signal(srv->slots[best_idle].cv);
    } else {
        srv->gen_queue[srv->gen_tail] = job;
        srv->gen_tail = (srv->gen_tail + 1U) % srv->gen_cap;
        srv->gen_count++;
        if (srv->batch_cv) {
            oai_cond_signal(srv->batch_cv);
        }
    }
    oai_mutex_unlock(srv->gen_mtx);
    return;

fail_err:
    oai_tbuf_free(&prompt_buf);
    stats.http_status = err_status;
    snprintf(stats.finish_reason, sizeof(stats.finish_reason), "%s", err_reason);
    bool ka_ok = send_oai_error(job->sock, err_status, err_type, err_msg, err_ka) && err_ka;
    stats.total_ms = (double)(velri_monotonic_ns() - job->t_req_start) * 1e-6;
    if (srv->on_request) {
        srv->on_request(srv->on_request_ctx, &stats);
    }
    oai_socket sock = job->sock;
    uint32_t next_reqs = job->reqs_served + 1U;
    oai_buf tail = job->tail;
    oai_buf_init(&job->tail);
    job->sock = OAI_INVALID_SOCKET;
    free_gen_job(job);
    return_socket_to_reactor(srv, sock, &tail, next_reqs, ka_ok);
}

static void prep_worker_thread_main(void *raw) {
    velri_oai_server *srv = (velri_oai_server *)raw;
    for (;;) {
        oai_mutex_lock(srv->prep_mtx);
        while (srv->prep_count == 0U &&
               !atomic_load_explicit(&srv->stopping, memory_order_acquire)) {
            oai_cond_wait(srv->prep_cv, srv->prep_mtx);
        }
        if (atomic_load_explicit(&srv->stopping, memory_order_acquire)) {
            oai_mutex_unlock(srv->prep_mtx);
            return;
        }
        oai_gen_job *job = srv->prep_queue[srv->prep_head];
        srv->prep_queue[srv->prep_head] = nullptr;
        srv->prep_head = (srv->prep_head + 1U) % srv->prep_cap;
        srv->prep_count--;
        oai_mutex_unlock(srv->prep_mtx);

        if (job) {
            prepare_and_enqueue_job(srv, job);
        }
    }
}

/* O(1) reactor handoff: move raw HTTP body & pipelined tail into `prep_queue` without blocking
 * the reactor on JSON parsing, Jinja evaluation, or BPE tokenization.
 * Returns:
 *   1 -> socket ownership handed off to prepare worker (caller must detach `conn`)
 *   0 -> synchronous error sent; keep-alive allowed if `*out_keep_alive` is true
 *  -1 -> error sent or write failed; caller must close `conn` */
static int dispatch_generation_from_conn(velri_oai_server *srv, oai_conn *c, bool is_chat,
                                         bool *out_keep_alive) {
    *out_keep_alive = false;
    uint64_t t_req_start = velri_monotonic_ns();
    uint64_t req_id =
        atomic_fetch_add_explicit(&srv->next_req_id, 1ULL, memory_order_relaxed) + 1ULL;

    int err_status = 500;
    const char *err_type = "server_error";
    const char *err_msg = "out of memory";
    const char *err_reason = "error";
    bool err_ka = false;

    oai_gen_job *job = (oai_gen_job *)calloc(1U, sizeof(*job));
    if (!job) goto fail_err;
    job->sock = c->sock;
    job->is_chat = is_chat;
    job->http_keep_alive = c->keep_alive;
    job->reqs_served = c->reqs_served;
    job->req_id = req_id;
    job->t_req_start = t_req_start;
    snprintf(job->method, sizeof(job->method), "%.*s", (int)(sizeof(job->method) - 1U), c->method);
    snprintf(job->endpoint, sizeof(job->endpoint), "%.*s", (int)(sizeof(job->endpoint) - 1U),
             c->path);

    oai_mutex_lock(srv->prep_mtx);
    if (atomic_load_explicit(&srv->stopping, memory_order_acquire)) {
        oai_mutex_unlock(srv->prep_mtx);
        err_status = 503;
        err_reason = "cancelled";
        err_msg = "server shutting down";
        goto fail_err;
    }
    if (srv->prep_count >= srv->prep_cap) {
        oai_mutex_unlock(srv->prep_mtx);
        err_status = 429;
        err_type = "rate_limit_error";
        err_msg = "generation queue full";
        err_ka = c->keep_alive;
        goto fail_err;
    }
    job->raw_body = c->body;
    oai_buf_init(&c->body);
    if (c->raw.len > 0U) {
        job->tail = c->raw;
        oai_buf_init(&c->raw);
    }
    srv->prep_queue[srv->prep_tail] = job;
    srv->prep_tail = (srv->prep_tail + 1U) % srv->prep_cap;
    srv->prep_count++;
    oai_cond_signal(srv->prep_cv);
    oai_mutex_unlock(srv->prep_mtx);
    return 1;

fail_err:
    free_gen_job(job);
    velri_oai_request_stats stats;
    memset(&stats, 0, sizeof(stats));
    stats.request_id = req_id;
    snprintf(stats.method, sizeof(stats.method), "%.*s", (int)(sizeof(stats.method) - 1U),
             c->method);
    snprintf(stats.endpoint, sizeof(stats.endpoint), "%.*s", (int)(sizeof(stats.endpoint) - 1U),
             c->path);
    stats.http_status = err_status;
    snprintf(stats.finish_reason, sizeof(stats.finish_reason), "%s", err_reason);
    *out_keep_alive = send_oai_error(c->sock, err_status, err_type, err_msg, err_ka) && err_ka;
    stats.total_ms = (double)(velri_monotonic_ns() - t_req_start) * 1e-6;
    if (srv->on_request) {
        srv->on_request(srv->on_request_ctx, &stats);
    }
    return *out_keep_alive ? 0 : -1;
}

static bool is_valid_utf8(const char *s, size_t len) {
    const unsigned char *u = (const unsigned char *)s;
    size_t i = 0U;
    while (i < len) {
        unsigned char b0 = u[i];
        if (b0 < 0x80U) {
            i += 1U;
        } else if (b0 >= 0xC2U && b0 <= 0xDFU) {
            if (i + 1U >= len || (u[i + 1U] & 0xC0U) != 0x80U) return false;
            i += 2U;
        } else if (b0 >= 0xE0U && b0 <= 0xEFU) {
            if (i + 2U >= len || (u[i + 1U] & 0xC0U) != 0x80U || (u[i + 2U] & 0xC0U) != 0x80U) {
                return false;
            }
            uint32_t cp = ((uint32_t)(b0 & 0x0FU) << 12U) | ((uint32_t)(u[i + 1U] & 0x3FU) << 6U) |
                          (uint32_t)(u[i + 2U] & 0x3FU);
            if (cp < 0x800U || (cp >= 0xD800U && cp <= 0xDFFFU)) return false;
            i += 3U;
        } else if (b0 >= 0xF0U && b0 <= 0xF4U) {
            if (i + 3U >= len || (u[i + 1U] & 0xC0U) != 0x80U || (u[i + 2U] & 0xC0U) != 0x80U ||
                (u[i + 3U] & 0xC0U) != 0x80U) {
                return false;
            }
            uint32_t cp = ((uint32_t)(b0 & 0x07U) << 18U) | ((uint32_t)(u[i + 1U] & 0x3FU) << 12U) |
                          ((uint32_t)(u[i + 2U] & 0x3FU) << 6U) | (uint32_t)(u[i + 3U] & 0x3FU);
            if (cp < 0x10000U || cp > 0x10FFFFU) return false;
            i += 4U;
        } else {
            return false;
        }
    }
    return true;
}

/* Handle POST /tokenize and POST /v1/tokenize (llama.cpp + vLLM compatible). */
static bool handle_tokenize_endpoint(const velri_oai_server *srv, oai_conn *c, bool ka) {
    char perr[256] = {0};
    oai_tokenize_request treq;
    if (!oai_parse_tokenize_request(c->body.data ? c->body.data : "", c->body.len, &treq, perr,
                                    sizeof(perr))) {
        return send_oai_error(c->sock, 400, "invalid_request_error", perr, ka);
    }
    if (treq.has_model && strcmp(treq.model, srv->model_id) != 0) {
        char emsg[640];
        snprintf(emsg, sizeof(emsg), "model '%s' not found (loaded model: '%s')", treq.model,
                 srv->model_id);
        oai_tokenize_request_free(&treq);
        return send_oai_error(c->sock, 404, "invalid_request_error", emsg, ka);
    }
    int32_t bos = velri_tokenizer_bos_id(srv->tok);
    bool emit_bos = treq.add_special && bos >= 0 && !velri_tokenizer_is_eos(srv->tok, bos);
    uint32_t flags = (emit_bos ? VELRI_TOKENIZE_ADD_BOS : VELRI_TOKENIZE_NONE) |
                     (treq.parse_special ? VELRI_TOKENIZE_PARSE_SPECIAL : VELRI_TOKENIZE_NONE);
    size_t n_toks = 0U;
    velri_rc rc = velri_tokenize(srv->tok, treq.content, treq.content_len, flags, nullptr, 0U,
                                 nullptr, 0U, &n_toks);
    if (rc != VELRI_RC_OK) {
        oai_tokenize_request_free(&treq);
        return send_oai_error(c->sock, 500, "server_error", "tokenization failed", ka);
    }
    int32_t *ids = (int32_t *)malloc((n_toks ? n_toks : 1U) * sizeof(int32_t));
    if (!ids) {
        oai_tokenize_request_free(&treq);
        return send_oai_error(c->sock, 500, "server_error", "out of memory", ka);
    }
    if (n_toks > 0U) {
        rc = velri_tokenize(srv->tok, treq.content, treq.content_len, flags, nullptr, 0U, ids,
                            n_toks, &n_toks);
    }
    if (rc != VELRI_RC_OK) {
        free(ids);
        oai_tokenize_request_free(&treq);
        return send_oai_error(c->sock, 500, "server_error", "tokenization failed", ka);
    }

    oai_buf resp, piece_b;
    oai_buf_init(&resp);
    oai_buf_init(&piece_b);
    bool ok = oai_buf_append_cstr(&resp, "{\"tokens\":[");
    for (size_t i = 0U; ok && i < n_toks; ++i) {
        if (i > 0U) ok &= oai_buf_append_cstr(&resp, ",");
        if (treq.with_pieces) {
            (void)decode_single_tok(srv->tok, ids[i], false, false, &piece_b);
            ok &= oai_buf_appendf(&resp, "{\"id\":%" PRId32 ",\"piece\":", ids[i]);
            if (is_valid_utf8(piece_b.data ? piece_b.data : "", piece_b.len)) {
                ok &= oai_buf_append_json_str(&resp, piece_b.data ? piece_b.data : "", piece_b.len);
            } else {
                ok &= oai_buf_append_cstr(&resp, "[");
                for (size_t b = 0U; ok && b < piece_b.len; ++b) {
                    if (b > 0U) ok &= oai_buf_append_cstr(&resp, ",");
                    ok &= oai_buf_appendf(&resp, "%u", (unsigned)(unsigned char)piece_b.data[b]);
                }
                ok &= oai_buf_append_cstr(&resp, "]");
            }
            ok &= oai_buf_append_cstr(&resp, "}");
        } else {
            ok &= oai_buf_appendf(&resp, "%" PRId32, ids[i]);
        }
    }
    ok &= oai_buf_appendf(&resp, "],\"count\":%zu,\"max_model_len\":%u}", n_toks, srv->max_ctx);
    bool sent = ok ? send_http_response(c->sock, 200, "application/json; charset=utf-8", resp.data,
                                        resp.len, ka)
                   : send_oai_error(c->sock, 500, "server_error", "out of memory", ka);
    oai_buf_free(&piece_b);
    oai_buf_free(&resp);
    free(ids);
    oai_tokenize_request_free(&treq);
    return sent;
}

/* Handle POST /detokenize and POST /v1/detokenize (llama.cpp + vLLM compatible). */
static bool handle_detokenize_endpoint(const velri_oai_server *srv, oai_conn *c, bool ka) {
    char perr[256] = {0};
    oai_detokenize_request dreq;
    if (!oai_parse_detokenize_request(c->body.data ? c->body.data : "", c->body.len,
                                      velri_tokenizer_vocab_size(srv->tok), &dreq, perr,
                                      sizeof(perr))) {
        return send_oai_error(c->sock, 400, "invalid_request_error", perr, ka);
    }
    if (dreq.has_model && strcmp(dreq.model, srv->model_id) != 0) {
        char emsg[640];
        snprintf(emsg, sizeof(emsg), "model '%s' not found (loaded model: '%s')", dreq.model,
                 srv->model_id);
        oai_detokenize_request_free(&dreq);
        return send_oai_error(c->sock, 404, "invalid_request_error", emsg, ka);
    }

    size_t dlen = 0U;
    velri_rc rc = velri_tokenizer_decode(srv->tok, dreq.tokens, dreq.num_tokens, dreq.skip_special,
                                         nullptr, 0U, &dlen);
    if (rc != VELRI_RC_OK && rc != VELRI_RC_ERR_OVERFLOW) {
        oai_detokenize_request_free(&dreq);
        return send_oai_error(c->sock, 500, "server_error", "detokenization failed", ka);
    }
    char *text = (char *)malloc(dlen + 1U);
    if (!text) {
        oai_detokenize_request_free(&dreq);
        return send_oai_error(c->sock, 500, "server_error", "out of memory", ka);
    }
    text[0] = '\0';
    if (dreq.num_tokens > 0U) {
        rc = velri_tokenizer_decode(srv->tok, dreq.tokens, dreq.num_tokens, dreq.skip_special, text,
                                    dlen + 1U, &dlen);
        if (rc != VELRI_RC_OK) {
            free(text);
            oai_detokenize_request_free(&dreq);
            return send_oai_error(c->sock, 500, "server_error", "detokenization failed", ka);
        }
    }

    oai_buf resp;
    oai_buf_init(&resp);
    bool ok = oai_buf_append_cstr(&resp, "{\"content\":");
    ok &= oai_buf_append_json_str(&resp, text, dlen);
    ok &= oai_buf_append_cstr(&resp, ",\"prompt\":");
    ok &= oai_buf_append_json_str(&resp, text, dlen);
    ok &= oai_buf_append_cstr(&resp, "}");
    bool sent = ok ? send_http_response(c->sock, 200, "application/json; charset=utf-8", resp.data,
                                        resp.len, ka)
                   : send_oai_error(c->sock, 500, "server_error", "out of memory", ka);
    oai_buf_free(&resp);
    free(text);
    oai_detokenize_request_free(&dreq);
    return sent;
}

/* Dispatch a fully-parsed HTTP request on `c`. Returns true if `c` remains active on Keep-Alive. */
static bool dispatch_http_request(velri_oai_server *srv, oai_conn *c) {
    bool sent = false;
    bool ka = c->keep_alive;

    if (strcmp(c->method, "OPTIONS") == 0) {
        sent = send_http_response(c->sock, 204, "text/plain", "", 0U, ka);
    } else if (strcmp(c->method, "GET") == 0 && strcmp(c->path, "/health") == 0) {
        oai_buf b;
        oai_buf_init(&b);
        (void)oai_buf_append_cstr(&b, "{\"status\":\"ok\",\"model\":");
        (void)oai_buf_append_json_str(&b, srv->model_id, strlen(srv->model_id));
        (void)oai_buf_append_cstr(&b, "}");
        sent = send_http_response(c->sock, 200, "application/json; charset=utf-8",
                                  b.data ? b.data : "{}", b.len, ka);
        oai_buf_free(&b);
    } else if (strcmp(c->method, "GET") == 0 &&
               (strcmp(c->path, "/v1/models") == 0 || strcmp(c->path, "/models") == 0)) {
        oai_buf b;
        oai_buf_init(&b);
        (void)oai_buf_append_cstr(&b, "{\"object\":\"list\",\"data\":[{\"id\":");
        (void)oai_buf_append_json_str(&b, srv->model_id, strlen(srv->model_id));
        (void)oai_buf_appendf(&b, ",\"object\":\"model\",\"created\":%" PRId64
                                  ",\"owned_by\":\"velri\"}]}",
                              srv->created_ts);
        sent = send_http_response(c->sock, 200, "application/json; charset=utf-8",
                                  b.data ? b.data : "{}", b.len, ka);
        oai_buf_free(&b);
    } else if (strcmp(c->method, "GET") == 0 && strncmp(c->path, "/v1/models/", 11U) == 0) {
        const char *req_id = c->path + 11U;
        if (strcmp(req_id, srv->model_id) == 0) {
            oai_buf b;
            oai_buf_init(&b);
            (void)oai_buf_append_cstr(&b, "{\"id\":");
            (void)oai_buf_append_json_str(&b, srv->model_id, strlen(srv->model_id));
            (void)oai_buf_appendf(&b, ",\"object\":\"model\",\"created\":%" PRId64
                                      ",\"owned_by\":\"velri\"}",
                                  srv->created_ts);
            sent = send_http_response(c->sock, 200, "application/json; charset=utf-8",
                                      b.data ? b.data : "{}", b.len, ka);
            oai_buf_free(&b);
        } else {
            sent = send_oai_error(c->sock, 404, "invalid_request_error", "model not found", ka);
        }
    } else if (strcmp(c->method, "POST") == 0 &&
               (strcmp(c->path, "/v1/chat/completions") == 0 ||
                strcmp(c->path, "/chat/completions") == 0 ||
                strcmp(c->path, "/v1/completions") == 0 || strcmp(c->path, "/completions") == 0)) {
        bool is_chat = (strstr(c->path, "chat") != nullptr);
        bool allow_ka = false;
        int drc = dispatch_generation_from_conn(srv, c, is_chat, &allow_ka);
        if (drc == 1) {
            conn_release(c, false);
            return false;
        }
        sent = (drc == 0);
        ka = allow_ka;
    } else if (strcmp(c->method, "POST") == 0 &&
               (strcmp(c->path, "/tokenize") == 0 || strcmp(c->path, "/v1/tokenize") == 0)) {
        sent = handle_tokenize_endpoint(srv, c, ka);
    } else if (strcmp(c->method, "POST") == 0 &&
               (strcmp(c->path, "/detokenize") == 0 || strcmp(c->path, "/v1/detokenize") == 0)) {
        sent = handle_detokenize_endpoint(srv, c, ka);
    } else if (strcmp(c->path, "/v1/chat/completions") == 0 ||
               strcmp(c->path, "/v1/completions") == 0 || strcmp(c->path, "/v1/models") == 0 ||
               strcmp(c->path, "/health") == 0 || strcmp(c->path, "/tokenize") == 0 ||
               strcmp(c->path, "/v1/tokenize") == 0 || strcmp(c->path, "/detokenize") == 0 ||
               strcmp(c->path, "/v1/detokenize") == 0) {
        sent = send_oai_error(c->sock, 405, "invalid_request_error", "method not allowed", ka);
    } else {
        sent = send_oai_error(c->sock, 404, "invalid_request_error", "endpoint not found", ka);
    }

    if (sent && ka) {
        c->reqs_served++;
        c->phase = OAI_CONN_HEADERS;
        c->hdr_scanned = 0U;
        c->content_length = 0U;
        c->method[0] = '\0';
        c->path[0] = '\0';
        oai_buf_clear(&c->body);
        memset(&c->cp, 0, sizeof(c->cp));
        c->last_activity_ns = velri_monotonic_ns();
        return true;
    }

    conn_release(c, true);
    return false;
}

static int parse_conn_headers(oai_conn *c, size_t hdr_end) {
    if (memchr(c->raw.data, '\0', hdr_end) != nullptr) {
        return 400;
    }
    const char *hdr_limit = c->raw.data + hdr_end;
    const char *line_end = find_crlf_bin(c->raw.data, hdr_limit);
    if (!line_end) return 400;

    const char *sp1 = (const char *)memchr(c->raw.data, ' ', (size_t)(line_end - c->raw.data));
    if (!sp1) return 400;
    const char *sp2 = (const char *)memchr(sp1 + 1, ' ', (size_t)(line_end - (sp1 + 1)));
    if (!sp2) return 400;

    size_t mlen = (size_t)(sp1 - c->raw.data);
    size_t plen = (size_t)(sp2 - (sp1 + 1));
    size_t vlen = (size_t)(line_end - (sp2 + 1));
    if (mlen == 0U || mlen >= sizeof(c->method) || plen == 0U || vlen < 7U ||
        memcmp(sp2 + 1, "HTTP/1.", 7U) != 0) {
        return 400;
    }
    bool is_http10 = (vlen == 8U && sp2[8] == '0');

    memcpy(c->method, c->raw.data, mlen);
    c->method[mlen] = '\0';

    const char *qmark = (const char *)memchr(sp1 + 1, '?', plen);
    size_t clean_plen = qmark ? (size_t)(qmark - (sp1 + 1)) : plen;
    if (clean_plen >= sizeof(c->path)) clean_plen = sizeof(c->path) - 1U;
    memcpy(c->path, sp1 + 1, clean_plen);
    c->path[clean_plen] = '\0';

    size_t content_length = 0U;
    bool has_content_length = false;
    bool is_chunked = false;
    bool expect_100 = false;
    bool conn_close = false;
    bool conn_keep_alive = false;

    const char *p = line_end + 2;
    const char *hend = c->raw.data + hdr_end - 2;
    while (p < hend) {
        const char *nl = find_crlf_bin(p, hend);
        if (!nl || nl == p) break;
        const char *colon = (const char *)memchr(p, ':', (size_t)(nl - p));
        if (colon) {
            size_t klen = (size_t)(colon - p);
            const char *v = colon + 1;
            while (v < nl && (*v == ' ' || *v == '\t')) v++;
            size_t hvlen = (size_t)(nl - v);
            while (hvlen > 0U && (v[hvlen - 1U] == ' ' || v[hvlen - 1U] == '\t')) hvlen--;

            if (ascii_ieq(p, klen, "content-length")) {
                size_t cl = 0U;
                bool cl_ovf = false;
                if (!parse_strict_dec_size(v, hvlen, (size_t)OAI_MAX_BODY_BYTES, &cl, &cl_ovf)) {
                    return cl_ovf ? 413 : 400;
                }
                if (has_content_length && cl != content_length) {
                    return 400;
                }
                content_length = cl;
                has_content_length = true;
            } else if (ascii_ieq(p, klen, "transfer-encoding") &&
                       ascii_icontains(v, hvlen, "chunked")) {
                is_chunked = true;
            } else if (ascii_ieq(p, klen, "expect") &&
                       ascii_icontains(v, hvlen, "100-continue")) {
                expect_100 = true;
            } else if (ascii_ieq(p, klen, "connection")) {
                if (ascii_icontains(v, hvlen, "close")) conn_close = true;
                if (ascii_icontains(v, hvlen, "keep-alive")) conn_keep_alive = true;
            }
        }
        p = nl + 2;
    }

    if (has_content_length && is_chunked) {
        return 400;
    }

    c->keep_alive = is_http10 ? (conn_keep_alive && !conn_close) : !conn_close;
    if (c->reqs_served + 1U >= OAI_KEEPALIVE_MAX_REQS) {
        c->keep_alive = false;
    }

    buf_consume_prefix(&c->raw, hdr_end);
    oai_buf_clear(&c->body);

    if (expect_100) {
        static const char k_100[] = "HTTP/1.1 100 Continue\r\n\r\n";
        (void)oai_net_send_all(c->sock, k_100, sizeof(k_100) - 1U);
    }

    if (is_chunked) {
        c->phase = OAI_CONN_BODY_CHUNKED;
        memset(&c->cp, 0, sizeof(c->cp));
        c->cp.state = OAI_CHUNK_SIZE;
    } else if (has_content_length && content_length > 0U) {
        c->phase = OAI_CONN_BODY_CL;
        c->content_length = content_length;
        if (!oai_buf_reserve(&c->body, content_length)) {
            return 500;
        }
    } else {
        c->content_length = 0U;
    }
    return 200;
}

/* Advance parser state machine on any bytes already buffered in `c->raw`. */
static void process_conn_buffer(velri_oai_server *srv, oai_conn *c) {
    while (c->in_use) {
        if (c->phase == OAI_CONN_HEADERS) {
            if (c->raw.len < 4U) break;
            size_t hdr_end = 0U;
            size_t scan_start = (c->hdr_scanned >= 3U) ? (c->hdr_scanned - 3U) : 0U;
            for (size_t i = scan_start; i + 3U < c->raw.len; ++i) {
                if (c->raw.data[i] == '\r' && c->raw.data[i + 1U] == '\n' &&
                    c->raw.data[i + 2U] == '\r' && c->raw.data[i + 3U] == '\n') {
                    hdr_end = i + 4U;
                    break;
                }
            }
            if (hdr_end == 0U) {
                c->hdr_scanned = c->raw.len;
                if (c->raw.len > (size_t)OAI_MAX_HEADER_BYTES) {
                    (void)send_oai_error(c->sock, 413, "invalid_request_error",
                                         "request headers too large", false);
                    conn_release(c, true);
                }
                break;
            }
            c->hdr_scanned = 0U;
            if (hdr_end > (size_t)OAI_MAX_HEADER_BYTES) {
                (void)send_oai_error(c->sock, 413, "invalid_request_error",
                                     "request headers too large", false);
                conn_release(c, true);
                break;
            }
            int hst = parse_conn_headers(c, hdr_end);
            if (hst != 200) {
                (void)send_oai_error(c->sock, hst,
                                     hst == 500 ? "server_error" : "invalid_request_error",
                                     hst == 413 ? "request body too large" : "malformed HTTP request",
                                     false);
                conn_release(c, true);
                break;
            }
            if (c->phase == OAI_CONN_HEADERS) {
                /* Zero-body request completed immediately. */
                if (!dispatch_http_request(srv, c)) break;
                continue;
            }
        }

        if (c->phase == OAI_CONN_BODY_CL) {
            size_t need = c->content_length - c->body.len;
            if (need > 0U && c->raw.len > 0U) {
                size_t take = (c->raw.len < need) ? c->raw.len : need;
                if (!oai_buf_append(&c->body, c->raw.data, take)) {
                    (void)send_oai_error(c->sock, 500, "server_error", "out of memory", false);
                    conn_release(c, true);
                    break;
                }
                buf_consume_prefix(&c->raw, take);
            }
            if (c->body.len < c->content_length) break;
            if (!dispatch_http_request(srv, c)) break;
        } else if (c->phase == OAI_CONN_BODY_CHUNKED) {
            int cst = advance_chunked_body(&c->cp, &c->raw, &c->body);
            if (cst != 200) {
                (void)send_oai_error(c->sock, cst,
                                     cst == 500 ? "server_error" : "invalid_request_error",
                                     cst == 413 ? "request body too large" : "malformed chunked body",
                                     false);
                conn_release(c, true);
                break;
            }
            if (c->cp.state != OAI_CHUNK_DONE) break;
            if (!dispatch_http_request(srv, c)) break;
        }
    }
}

static void handle_conn_readable(velri_oai_server *srv, oai_conn *c) {
    char tmp[4096];
    for (;;) {
        ptrdiff_t n = oai_net_recv_nb(c->sock, tmp, sizeof(tmp));
        if (n > 0) {
            c->last_activity_ns = velri_monotonic_ns();
            if (c->raw.len + (size_t)n >
                (size_t)OAI_MAX_HEADER_BYTES + (size_t)OAI_MAX_BODY_BYTES) {
                (void)send_oai_error(c->sock, 413, "invalid_request_error",
                                     "request body too large", false);
                conn_release(c, true);
                return;
            }
            if (!oai_buf_append(&c->raw, tmp, (size_t)n)) {
                (void)send_oai_error(c->sock, 500, "server_error", "out of memory", false);
                conn_release(c, true);
                return;
            }
            process_conn_buffer(srv, c);
            if (!c->in_use) return;
            continue;
        }
        if (n == -1) {
            /* EAGAIN / would-block: wait for next poll readiness. */
            return;
        }
        /* Orderly EOF (n == 0) or socket error (n == -2). */
        if (n == 0 && (c->phase != OAI_CONN_HEADERS || c->raw.len > 0U)) {
            (void)send_oai_error(c->sock, 400, "invalid_request_error", "truncated HTTP request",
                                 false);
        }
        conn_release(c, true);
        return;
    }
}

static void drain_returned_conns(velri_oai_server *srv) {
    for (;;) {
        oai_returned_conn rc;
        oai_mutex_lock(srv->ret_mtx);
        if (srv->ret_count == 0U) {
            oai_mutex_unlock(srv->ret_mtx);
            break;
        }
        rc = srv->ret_queue[srv->ret_head];
        srv->ret_head = (srv->ret_head + 1U) % srv->ret_cap;
        srv->ret_count--;
        oai_mutex_unlock(srv->ret_mtx);

        if (rc.keep_alive && !atomic_load_explicit(&srv->stopping, memory_order_acquire)) {
            oai_conn *c = conn_acquire(srv, rc.sock, rc.reqs_served, &rc.tail);
            oai_buf_free(&rc.tail);
            if (c) {
                if (c->raw.len > 0U) {
                    process_conn_buffer(srv, c);
                }
                continue;
            }
        } else {
            oai_buf_free(&rc.tail);
        }
        oai_net_shutdown_close(rc.sock);
    }
}

/* ---- Reactor Thread & Dedicated Prefix-Aware Generation Workers ---- */

static void reactor_thread_main(void *raw) {
    velri_oai_server *srv = (velri_oai_server *)raw;
    const size_t max_poll = 2U + (size_t)OAI_MAX_CONNS + (size_t)OAI_MAX_CONCURRENCY;
    oai_poll_item *items = (oai_poll_item *)malloc(max_poll * sizeof(*items));
    uint32_t *conn_idx_map = (uint32_t *)malloc((size_t)OAI_MAX_CONNS * sizeof(uint32_t));
    uint32_t *slot_idx_map = (uint32_t *)malloc((size_t)OAI_MAX_CONCURRENCY * sizeof(uint32_t));
    if (!items || !conn_idx_map || !slot_idx_map) {
        free(items);
        free(conn_idx_map);
        free(slot_idx_map);
        return;
    }

    while (!atomic_load_explicit(&srv->stopping, memory_order_acquire)) {
        drain_returned_conns(srv);

        size_t n_items = 0U;
        items[n_items++] = (oai_poll_item){
            .fd = oai_wakeup_poll_fd(srv->wakeup),
            .events = OAI_POLL_IN,
            .revents = 0U,
        };
        size_t listen_pos = n_items;
        items[n_items++] = (oai_poll_item){
            .fd = srv->listen_sock,
            .events = OAI_POLL_IN,
            .revents = 0U,
        };

        size_t conn_start = n_items;
        size_t n_conns = 0U;
        for (uint32_t i = 0U; i < OAI_MAX_CONNS; ++i) {
            if (srv->conns[i].in_use && srv->conns[i].sock != OAI_INVALID_SOCKET) {
                conn_idx_map[n_conns++] = i;
                items[n_items++] = (oai_poll_item){
                    .fd = srv->conns[i].sock,
                    .events = OAI_POLL_IN,
                    .revents = 0U,
                };
            }
        }

        /* Snapshot active generation sockets for async client disconnect cancellation. */
        size_t slot_start = n_items;
        size_t n_slots = 0U;
        oai_mutex_lock(srv->slot_mtx);
        for (uint32_t s = 0U; s < srv->concurrency; ++s) {
            if (srv->slots[s].active_sock != OAI_INVALID_SOCKET && !srv->slots[s].peer_dead) {
                slot_idx_map[n_slots++] = s;
                items[n_items++] = (oai_poll_item){
                    .fd = srv->slots[s].active_sock,
                    .events = OAI_POLL_IN,
                    .revents = 0U,
                };
            }
        }
        oai_mutex_unlock(srv->slot_mtx);

        int timeout_ms = (n_conns > 0U) ? 100 : 500;
        int prc = oai_net_poll(items, n_items, timeout_ms);
        if (prc < 0) break;

        if ((items[0].revents & OAI_POLL_IN) != 0U) {
            oai_wakeup_drain(srv->wakeup);
        }
        if (atomic_load_explicit(&srv->stopping, memory_order_acquire)) {
            break;
        }

        /* 1. Accept all pending incoming TCP connections without blocking. */
        if ((items[listen_pos].revents & OAI_POLL_IN) != 0U) {
            for (;;) {
                oai_socket cs = OAI_INVALID_SOCKET;
                int arc = oai_net_accept_nb(srv->listen_sock, &cs);
                if (arc <= 0) break;
                oai_net_configure_client(cs);
                (void)oai_net_set_nonblock(cs, true);
                if (!conn_acquire(srv, cs, 0U, nullptr)) {
                    (void)send_oai_error(cs, 429, "rate_limit_error",
                                         "server connection limit reached", false);
                    oai_net_shutdown_close(cs);
                }
            }
        }

        /* 2. Drive non-blocking HTTP parsing & dispatch on ready connections. */
        for (size_t k = 0U; k < n_conns; ++k) {
            uint32_t rev = items[conn_start + k].revents;
            if (rev == 0U) continue;
            oai_conn *c = &srv->conns[conn_idx_map[k]];
            if (!c->in_use) continue;
            if ((rev & OAI_POLL_IN) != 0U) {
                handle_conn_readable(srv, c);
            } else if ((rev & (OAI_POLL_ERR | OAI_POLL_HUP)) != 0U) {
                conn_release(c, true);
            }
        }

        /* 3. Cancel in-flight prefill/decode immediately if client closed its TCP connection. */
        for (size_t k = 0U; k < n_slots; ++k) {
            uint32_t rev = items[slot_start + k].revents;
            if (rev == 0U) continue;
            oai_socket watched = items[slot_start + k].fd;
            bool dead = ((rev & (OAI_POLL_ERR | OAI_POLL_HUP)) != 0U) ||
                        (((rev & OAI_POLL_IN) != 0U) && oai_net_peer_closed(watched));
            if (dead) {
                uint32_t sidx = slot_idx_map[k];
                oai_mutex_lock(srv->slot_mtx);
                if (srv->slots[sidx].active_sock == watched) {
                    srv->slots[sidx].peer_dead = true;
                    velri_cancel_trigger(srv->slots[sidx].cancel);
                }
                oai_mutex_unlock(srv->slot_mtx);
            }
        }

        /* 4. Reap idle Keep-Alive and Slowloris connections past timeout. */
        uint64_t now_ns = velri_monotonic_ns();
        uint64_t idle_limit_ns = (uint64_t)OAI_KEEPALIVE_TIMEOUT_MS * UINT64_C(1000000);
        for (uint32_t i = 0U; i < OAI_MAX_CONNS; ++i) {
            if (srv->conns[i].in_use && now_ns - srv->conns[i].last_activity_ns >= idle_limit_ns) {
                conn_release(&srv->conns[i], true);
            }
        }
    }

    /* Close all reactor-owned HTTP connections cleanly before exiting. */
    for (uint32_t i = 0U; i < OAI_MAX_CONNS; ++i) {
        if (srv->conns[i].in_use) {
            conn_release(&srv->conns[i], true);
        }
    }
    drain_returned_conns(srv);

    free(slot_idx_map);
    free(conn_idx_map);
    free(items);
}

static void gen_worker_thread_main(void *raw) {
    oai_worker_arg *arg = (oai_worker_arg *)raw;
    velri_oai_server *srv = arg->srv;
    uint32_t slot_idx = arg->idx;
    oai_session_slot *slot = &srv->slots[slot_idx];

    for (;;) {
        oai_gen_job *job = nullptr;
        oai_mutex_lock(srv->gen_mtx);
        for (;;) {
            if (atomic_load_explicit(&srv->stopping, memory_order_acquire)) {
                oai_mutex_unlock(srv->gen_mtx);
                return;
            }
            if (slot->assigned_job != nullptr) {
                job = slot->assigned_job;
                slot->assigned_job = nullptr;
                slot->busy = true;
                break;
            }
            if (srv->gen_count > 0U) {
                /* Pick the queued job with the longest common KV prefix for this slot (FIFO tie). */
                uint32_t best_off = 0U;
                uint32_t best_pref = 0U;
                for (uint32_t k = 0U; k < srv->gen_count; ++k) {
                    uint32_t idx = (srv->gen_head + k) % srv->gen_cap;
                    oai_gen_job *cand = srv->gen_queue[idx];
                    uint32_t pref = velri_session_common_prefix(
                        slot->sess, cand->prompt_ids, (uint32_t)cand->prompt_tok_count);
                    if (k == 0U || pref > best_pref) {
                        best_off = k;
                        best_pref = pref;
                    }
                }
                uint32_t pick_idx = (srv->gen_head + best_off) % srv->gen_cap;
                job = srv->gen_queue[pick_idx];
                /* Shift earlier elements right by 1 to preserve FIFO order of remaining items. */
                for (uint32_t k = best_off; k > 0U; --k) {
                    uint32_t dst = (srv->gen_head + k) % srv->gen_cap;
                    uint32_t src = (srv->gen_head + k - 1U) % srv->gen_cap;
                    srv->gen_queue[dst] = srv->gen_queue[src];
                }
                srv->gen_queue[srv->gen_head] = nullptr;
                srv->gen_head = (srv->gen_head + 1U) % srv->gen_cap;
                srv->gen_count--;
                slot->busy = true;
                break;
            }
            oai_cond_wait(slot->cv, srv->gen_mtx);
        }
        oai_mutex_unlock(srv->gen_mtx);

        bool ka_ok = run_generation_job(srv, slot_idx, job);
        oai_socket sock = job->sock;
        uint32_t next_reqs = job->reqs_served + 1U;
        oai_buf tail = job->tail;
        oai_buf_init(&job->tail);
        job->sock = OAI_INVALID_SOCKET;

        oai_mutex_lock(srv->gen_mtx);
        slot->busy = false;
        oai_mutex_unlock(srv->gen_mtx);

        return_socket_to_reactor(srv, sock, &tail, next_reqs, ka_ok);
        free_gen_job(job);
    }
}

/* ---- Ragged Continuous Batching Scheduler (`concurrency > 1`) ---- */

typedef struct {
    oai_gen_job *job;
    uint32_t seq_id;
    velri_oai_request_stats stats;
    velri_sampling_params step_samp;
    char cmpl_id[64];
    int64_t created;
    uint32_t prefill_pos;
    uint32_t max_gen;
    uint32_t emitted_steps;
    uint32_t completion_tokens;
    uint32_t decode_steps;
    uint64_t prefill_ns_accum;
    uint64_t decode_ns_accum;
    int32_t next_tok;
    bool in_decode;
    bool stream_started;
    char finish_reason[32];
} oai_active_batch_seq;

/* Process one sampled token for a continuous-batch slot.
 * Returns true if the sequence has terminated (EOS, stop, max_gen, or dead client). */
static bool batch_process_token(velri_oai_server *srv, uint32_t slot_idx, oai_active_batch_seq *a,
                                int32_t tok, bool *out_client_gone) {
    *out_client_gone = false;
    if (oai_process_sampled_token(srv, &srv->slots[slot_idx], a->job, a->cmpl_id, a->created, tok,
                                  &a->completion_tokens, a->finish_reason, sizeof(a->finish_reason),
                                  out_client_gone)) {
        return true;
    }
    a->emitted_steps++;
    return (a->emitted_steps >= a->max_gen);
}

static void batch_finalize_slot(velri_oai_server *srv, uint32_t slot_idx, oai_active_batch_seq *a,
                                bool client_gone, bool had_error, const char *err_msg_or_null) {
    oai_session_slot *slot = &srv->slots[slot_idx];
    oai_gen_job *job = a->job;
    oai_socket sock = job->sock;

    uint32_t delta_n = (uint32_t)job->prompt_tok_count - a->stats.cached_prompt_tokens;
    a->stats.prefill_ms = (double)a->prefill_ns_accum * 1e-6;
    a->stats.ttft_ms = a->stats.prefill_ms;
    a->stats.prefill_tok_s =
        (a->stats.prefill_ms > 0.0 && delta_n > 0U)
            ? ((double)delta_n * 1000.0 / a->stats.prefill_ms)
            : 0.0;
    a->stats.completion_tokens = a->completion_tokens;
    a->stats.decode_steps = a->decode_steps;
    a->stats.decode_ms = (double)a->decode_ns_accum * 1e-6;
    a->stats.decode_tok_s =
        (a->decode_steps > 0U && a->stats.decode_ms > 0.0)
            ? ((double)a->decode_steps * 1000.0 / a->stats.decode_ms)
            : 0.0;

    bool keep_alive_ok = oai_finalize_response(
        srv, slot, job, a->cmpl_id, a->created, a->stream_started, client_gone, had_error,
        err_msg_or_null, a->finish_reason, sizeof(a->finish_reason), &a->stats);

    (void)velri_batch_seq_free(srv->batch_eng, a->seq_id);

    oai_mutex_lock(srv->slot_mtx);
    slot->active_sock = OAI_INVALID_SOCKET;
    slot->peer_dead = false;
    oai_mutex_unlock(srv->slot_mtx);

    a->stats.total_ms = (double)(velri_monotonic_ns() - job->t_req_start) * 1e-6;
    if (srv->on_request) {
        srv->on_request(srv->on_request_ctx, &a->stats);
    }

    uint32_t next_reqs = job->reqs_served + 1U;
    oai_buf tail = job->tail;
    oai_buf_init(&job->tail);
    job->sock = OAI_INVALID_SOCKET;
    return_socket_to_reactor(srv, sock, &tail, next_reqs, keep_alive_ok);
    free_gen_job(job);
    memset(a, 0, sizeof(*a));
}

static void batch_scheduler_thread_main(void *raw) {
    velri_oai_server *srv = (velri_oai_server *)raw;
    velri_batch_pool_stats pstats;
    memset(&pstats, 0, sizeof(pstats));
    (void)velri_batch_engine_stats(srv->batch_eng, &pstats);
    const uint32_t max_batch_tokens = pstats.max_batch_tokens ? pstats.max_batch_tokens : 64U;

    oai_active_batch_seq *active =
        (oai_active_batch_seq *)calloc((size_t)srv->concurrency, sizeof(*active));
    velri_batch_seq_step_in *step_in =
        (velri_batch_seq_step_in *)calloc((size_t)srv->concurrency, sizeof(*step_in));
    velri_batch_seq_step_out *step_out =
        (velri_batch_seq_step_out *)calloc((size_t)srv->concurrency, sizeof(*step_out));
    uint32_t *slot_map = (uint32_t *)calloc((size_t)srv->concurrency, sizeof(uint32_t));
    if (!active || !step_in || !step_out || !slot_map) {
        free(slot_map);
        free(step_out);
        free(step_in);
        free(active);
        return;
    }

    uint32_t n_active = 0U;
    for (;;) {
        /* 1. Wait for work when idle; admit queued jobs into free slots. */
        oai_mutex_lock(srv->gen_mtx);
        while (n_active == 0U && srv->gen_count == 0U &&
               !atomic_load_explicit(&srv->stopping, memory_order_acquire)) {
            oai_cond_wait(srv->batch_cv, srv->gen_mtx);
        }
        if (atomic_load_explicit(&srv->stopping, memory_order_acquire)) {
            oai_mutex_unlock(srv->gen_mtx);
            break;
        }
        uint32_t newly_admitted[OAI_MAX_CONCURRENCY];
        uint32_t n_admitted = 0U;
        while (n_active < srv->concurrency && srv->gen_count > 0U) {
            uint32_t free_s = srv->concurrency;
            for (uint32_t s = 0U; s < srv->concurrency; ++s) {
                if (!active[s].job) {
                    free_s = s;
                    break;
                }
            }
            if (free_s >= srv->concurrency) break;

            oai_gen_job *job = srv->gen_queue[srv->gen_head];
            uint64_t seed = job->greq.has_seed ? job->greq.sampling.seed : next_random_seed(srv);
            uint32_t seq_id = 0U;
            uint32_t cached = 0U;
            velri_rc arc = velri_batch_seq_alloc(srv->batch_eng, job->prompt_ids,
                                                 (uint32_t)job->prompt_tok_count, true, seed,
                                                 &seq_id, &cached);
            if (arc != VELRI_RC_OK) {
                break; /* Retry after an active sequence releases KV blocks/slot. */
            }
            srv->gen_queue[srv->gen_head] = nullptr;
            srv->gen_head = (srv->gen_head + 1U) % srv->gen_cap;
            srv->gen_count--;

            oai_active_batch_seq *a = &active[free_s];
            memset(a, 0, sizeof(*a));
            a->job = job;
            a->seq_id = seq_id;
            a->prefill_pos = cached;
            a->stats.request_id = job->req_id;
            a->stats.stream = job->greq.stream;
            a->stats.prompt_tokens = (uint32_t)job->prompt_tok_count;
            a->stats.cached_prompt_tokens = cached;
            snprintf(a->stats.method, sizeof(a->stats.method), "%s", job->method);
            snprintf(a->stats.endpoint, sizeof(a->stats.endpoint), "%s", job->endpoint);
            a->created = oai_unix_time_sec();
            snprintf(a->cmpl_id, sizeof(a->cmpl_id), "%s-%" PRId64 "-%" PRIu64,
                     job->is_chat ? "chatcmpl" : "cmpl", a->created, job->req_id);
            a->step_samp = job->greq.sampling;
            a->step_samp.skip_logits = true;
            a->step_samp.seed = seed;
            a->step_samp.reseed = true;
            uint32_t avail_gen = srv->max_ctx - (uint32_t)job->prompt_tok_count + 1U;
            a->max_gen = (job->greq.max_tokens < avail_gen) ? job->greq.max_tokens : avail_gen;
            snprintf(a->finish_reason, sizeof(a->finish_reason), "length");

            oai_session_slot *slot = &srv->slots[free_s];
            oai_clear_slot_scratch(slot, job);

            oai_mutex_lock(srv->slot_mtx);
            slot->active_sock = job->sock;
            slot->peer_dead = false;
            velri_cancel_reset(slot->cancel);
            oai_mutex_unlock(srv->slot_mtx);
            oai_wakeup_signal(srv->wakeup);
            n_active++;
            newly_admitted[n_admitted++] = free_s;
        }
        oai_mutex_unlock(srv->gen_mtx);

        /* Start SSE headers/opening chunk off `gen_mtx` so a slow client cannot stall dispatch. */
        for (uint32_t i = 0U; i < n_admitted; ++i) {
            uint32_t s = newly_admitted[i];
            oai_active_batch_seq *a = &active[s];
            oai_session_slot *slot = &srv->slots[s];
            if (a->job->greq.stream &&
                !oai_start_sse_stream(srv, slot, a->job, a->cmpl_id, a->created,
                                      &a->stream_started)) {
                snprintf(a->finish_reason, sizeof(a->finish_reason), "cancelled");
                batch_finalize_slot(srv, s, a, true, false, nullptr);
                n_active--;
            }
        }

        if (n_active == 0U) continue;

        /* 2. Drop disconnected/cancelled sequences before running GPU/CPU compute. */
        for (uint32_t s = 0U; s < srv->concurrency; ++s) {
            if (!active[s].job) continue;
            if (velri_cancel_triggered(srv->slots[s].cancel) ||
                oai_net_peer_closed(active[s].job->sock)) {
                snprintf(active[s].finish_reason, sizeof(active[s].finish_reason), "cancelled");
                batch_finalize_slot(srv, s, &active[s], true, false, nullptr);
                n_active--;
            }
        }
        if (n_active == 0U) continue;

        /* 3. Pack ONE ragged batch across all active decode + prefill sequences. */
        uint32_t n_batch = 0U;
        uint32_t tok_budget = max_batch_tokens;
        for (uint32_t s = 0U; s < srv->concurrency && tok_budget > 0U; ++s) {
            oai_active_batch_seq *a = &active[s];
            if (!a->job || !a->in_decode) continue;
            slot_map[n_batch] = s;
            step_in[n_batch] = (velri_batch_seq_step_in){
                .seq_id = a->seq_id,
                .token_ids = &a->next_tok,
                .num_tokens = 1U,
                .sampling = &a->step_samp,
                .want_logits = false,
            };
            n_batch++;
            tok_budget--;
        }
        for (uint32_t s = 0U; s < srv->concurrency && tok_budget > 0U; ++s) {
            oai_active_batch_seq *a = &active[s];
            if (!a->job || a->in_decode) continue;
            uint32_t prompt_n = (uint32_t)a->job->prompt_tok_count;
            uint32_t rem = prompt_n - a->prefill_pos;
            uint32_t take = (rem < tok_budget) ? rem : tok_budget;
            bool last_chunk = (a->prefill_pos + take >= prompt_n);
            slot_map[n_batch] = s;
            step_in[n_batch] = (velri_batch_seq_step_in){
                .seq_id = a->seq_id,
                .token_ids = a->job->prompt_ids + a->prefill_pos,
                .num_tokens = take,
                .sampling = last_chunk ? &a->step_samp : nullptr,
                .want_logits = false,
            };
            n_batch++;
            tok_budget -= take;
        }
        if (n_batch == 0U) continue;

        /* 4. Execute ONE shared-weight forward step across all `n_batch` sequences. */
        uint64_t t0 = velri_monotonic_ns();
        velri_rc brc = velri_batch_step(srv->batch_eng, step_in, n_batch, nullptr, step_out,
                                        nullptr);
        uint64_t step_ns = velri_monotonic_ns() - t0;

        if (brc == VELRI_RC_ERR_NOMEM && n_batch > 1U) {
            /* Graceful overcommit recovery: step single sequence so it finishes and frees blocks. */
            t0 = velri_monotonic_ns();
            brc = velri_batch_step(srv->batch_eng, step_in, 1U, nullptr, step_out, nullptr);
            step_ns = velri_monotonic_ns() - t0;
            if (brc == VELRI_RC_OK) {
                n_batch = 1U;
            }
        }
        if (brc != VELRI_RC_OK) {
            for (uint32_t k = 0U; k < n_batch; ++k) {
                uint32_t s = slot_map[k];
                snprintf(active[s].finish_reason, sizeof(active[s].finish_reason), "error");
                batch_finalize_slot(srv, s, &active[s], false, true, velri_rc_str(brc));
                n_active--;
            }
            continue;
        }

        /* 5. Advance each sequence's streaming/JSON state and retire completed sequences. */
        for (uint32_t k = 0U; k < n_batch; ++k) {
            uint32_t s = slot_map[k];
            oai_active_batch_seq *a = &active[s];
            if (!a->in_decode) {
                a->prefill_pos += step_in[k].num_tokens;
                a->prefill_ns_accum += step_ns;
                if (step_in[k].sampling != nullptr) {
                    a->in_decode = true;
                    a->step_samp.reseed = false;
                    a->next_tok = step_out[k].sampled_token;
                    bool gone = false;
                    if (batch_process_token(srv, s, a, a->next_tok, &gone)) {
                        batch_finalize_slot(srv, s, a, gone, false, nullptr);
                        n_active--;
                    }
                }
            } else {
                a->decode_ns_accum += step_ns;
                a->decode_steps++;
                a->next_tok = step_out[k].sampled_token;
                bool gone = false;
                if (batch_process_token(srv, s, a, a->next_tok, &gone)) {
                    batch_finalize_slot(srv, s, a, gone, false, nullptr);
                    n_active--;
                }
            }
        }
    }

    for (uint32_t s = 0U; s < srv->concurrency; ++s) {
        if (active[s].job) {
            snprintf(active[s].finish_reason, sizeof(active[s].finish_reason), "cancelled");
            batch_finalize_slot(srv, s, &active[s], true, false, nullptr);
        }
    }
    free(slot_map);
    free(step_out);
    free(step_in);
    free(active);
}

/* ---- Public Lifecycle API ---- */

static bool probe_needs_developer_to_system(const velri_oai_server *srv) {
    if (strcmp(srv->chat_template, "auto") == 0) {
        const char *raw_tpl = velri_tokenizer_chat_template(srv->tok);
        if (raw_tpl && raw_tpl[0] && !srv->compiled_tpl) {
            return false; /* Broken template: compile error is surfaced per request. */
        }
    }
    static const char k_sentinel[] = "__VELRI_DEV_PROBE_SENTINEL__";
    oai_chat_message pmsgs[2];
    memset(pmsgs, 0, sizeof(pmsgs));
    snprintf(pmsgs[0].role, sizeof(pmsgs[0].role), "developer");
    pmsgs[0].content = (char *)k_sentinel;
    pmsgs[0].content_len = sizeof(k_sentinel) - 1U;
    pmsgs[0].has_content = true;
    snprintf(pmsgs[1].role, sizeof(pmsgs[1].role), "user");
    pmsgs[1].content = (char *)"hi";
    pmsgs[1].content_len = 2U;
    pmsgs[1].has_content = true;

    oai_jinja_inputs pin = {
        .messages = pmsgs,
        .num_messages = 2U,
        .add_generation_prompt = true,
        .enable_thinking = srv->enable_thinking,
    };
    oai_tbuf pout;
    oai_tbuf_init(&pout);
    char stops[OAI_MAX_STOPS][OAI_MAX_STOP_LEN];
    uint32_t nstops = 0U;
    bool add_bos = false;
    bool ok = oai_format_chat_prompt(srv->tok, srv->chat_template, srv->compiled_tpl, &pin, &pout,
                                     stops, &nstops, &add_bos, nullptr, 0U);
    bool emitted = ok && pout.text.data && strstr(pout.text.data, k_sentinel) != nullptr;
    oai_tbuf_free(&pout);
    return !emitted;
}

velri_rc velri_oai_server_create(velri_program *prog, const velri_tokenizer *tok,
                                 const velri_oai_config *cfg, velri_oai_server **out_srv,
                                 char *err_msg, size_t err_cap) {
    if (err_msg && err_cap > 0U) err_msg[0] = '\0';
    if (!out_srv) return VELRI_RC_ERR_INVALID;
    *out_srv = nullptr;
    if (!prog || !tok) {
        if (err_msg && err_cap > 0U) snprintf(err_msg, err_cap, "oai: null program or tokenizer");
        return VELRI_RC_ERR_INVALID;
    }

    const char *tpl = (cfg && cfg->chat_template && cfg->chat_template[0]) ? cfg->chat_template : "auto";
    if (!oai_chat_template_valid(tpl)) {
        if (err_msg && err_cap > 0U) {
            snprintf(err_msg, err_cap,
                     "oai: unsupported chat_template '%s' (expected auto, chatml, llama3, llama2, "
                     "mistral, gemma, phi3, deepseek, zephyr, or raw)",
                     tpl);
        }
        return VELRI_RC_ERR_INVALID;
    }

    uint32_t conc = (cfg && cfg->max_concurrent_requests > 0U) ? cfg->max_concurrent_requests : 1U;
    if (conc > OAI_MAX_CONCURRENCY) {
        if (err_msg && err_cap > 0U) {
            snprintf(err_msg, err_cap,
                     "oai: max_concurrent_requests (%u) exceeds maximum supported (%u)", conc,
                     (unsigned)OAI_MAX_CONCURRENCY);
        }
        return VELRI_RC_ERR_INVALID;
    }

    velri_server_config def_sc;
    (void)velri_config_get_server(nullptr, &def_sc);

    velri_oai_server *srv = (velri_oai_server *)calloc(1U, sizeof(*srv));
    if (!srv) return VELRI_RC_ERR_NOMEM;

    srv->prog = prog;
    srv->tok = tok;
    if (velri_program_default_sampling(prog, &srv->default_sampling) != VELRI_RC_OK) {
        srv->default_sampling.temperature = 0.0f;
        srv->default_sampling.top_p = 1.0f;
    }
    snprintf(srv->host, sizeof(srv->host), "%s",
             (cfg && cfg->host && cfg->host[0]) ? cfg->host : def_sc.host);
    srv->requested_port = cfg ? cfg->port : def_sc.port;
    srv->concurrency = conc;
    snprintf(srv->model_id, sizeof(srv->model_id), "%s",
             (cfg && cfg->model_id && cfg->model_id[0]) ? cfg->model_id : "velri-model");
    snprintf(srv->chat_template, sizeof(srv->chat_template), "%s", tpl);
    srv->enable_thinking = !(cfg && cfg->disable_thinking);
    if (strcmp(tpl, "auto") == 0) {
        const char *raw_tpl = velri_tokenizer_chat_template(tok);
        if (raw_tpl && raw_tpl[0]) {
            srv->compiled_tpl = oai_jinja_compile(raw_tpl, strlen(raw_tpl));
        }
    }
    srv->map_developer_to_system = probe_needs_developer_to_system(srv);
    if (srv->map_developer_to_system) {
        fprintf(stderr,
                "[velri] chat template does not emit 'developer' role; mapping 'developer' -> 'system'\n");
    }
    srv->created_ts = oai_unix_time_sec();
    srv->on_request = cfg ? cfg->on_request : nullptr;
    srv->on_request_ctx = cfg ? cfg->on_request_ctx : nullptr;
    srv->listen_sock = OAI_INVALID_SOCKET;
    atomic_init(&srv->running, false);
    atomic_init(&srv->stopping, false);
    atomic_init(&srv->next_req_id, 0ULL);
    atomic_init(&srv->rng_nonce, 0ULL);

    srv->gen_cap = (conc * 4U > 32U) ? (conc * 4U) : 32U;
    srv->prep_cap = srv->gen_cap;
    srv->ret_cap = OAI_MAX_CONNS + conc + 16U;

    srv->prep_queue = (oai_gen_job **)calloc((size_t)srv->prep_cap, sizeof(oai_gen_job *));
    srv->gen_queue = (oai_gen_job **)calloc((size_t)srv->gen_cap, sizeof(oai_gen_job *));
    srv->ret_queue = (oai_returned_conn *)calloc((size_t)srv->ret_cap, sizeof(*srv->ret_queue));
    srv->conns = (oai_conn *)calloc((size_t)OAI_MAX_CONNS, sizeof(*srv->conns));
    srv->slots = (oai_session_slot *)calloc((size_t)conc, sizeof(*srv->slots));
    srv->gen_workers = (oai_thread **)calloc((size_t)conc, sizeof(oai_thread *));
    srv->gen_args = (oai_worker_arg *)calloc((size_t)conc, sizeof(oai_worker_arg));
    if (!srv->prep_queue || !srv->gen_queue || !srv->ret_queue || !srv->conns || !srv->slots ||
        !srv->gen_workers || !srv->gen_args || !oai_mutex_create(&srv->prep_mtx) ||
        !oai_cond_create(&srv->prep_cv) || !oai_mutex_create(&srv->slot_mtx) ||
        !oai_mutex_create(&srv->gen_mtx) || !oai_mutex_create(&srv->ret_mtx) ||
        !oai_wakeup_create(&srv->wakeup)) {
        velri_oai_server_destroy(srv);
        if (err_msg && err_cap > 0U) snprintf(err_msg, err_cap, "oai: out of memory");
        return VELRI_RC_ERR_NOMEM;
    }

    velri_program_mem_report mrep;
    memset(&mrep, 0, sizeof(mrep));
    if (velri_program_memory_report(prog, &mrep) != VELRI_RC_OK || mrep.max_ctx == 0U) {
        velri_oai_server_destroy(srv);
        if (err_msg && err_cap > 0U) snprintf(err_msg, err_cap, "oai: invalid program memory report");
        return VELRI_RC_ERR_INVALID;
    }
    srv->max_ctx = mrep.max_ctx;
    {
        /* Compute deterministic OpenAI `system_fingerprint` ("fp_<16-hex>"). */
        uint64_t h = UINT64_C(14695981039346656037);
        const char *parts[] = {srv->model_id, srv->chat_template};
        for (size_t pi = 0U; pi < 2U; ++pi) {
            for (const unsigned char *p = (const unsigned char *)parts[pi]; *p; ++p) {
                h ^= (uint64_t)*p;
                h *= UINT64_C(1099511628211);
            }
            h ^= 0xFFULL;
            h *= UINT64_C(1099511628211);
        }
        uint64_t mix = ((uint64_t)srv->max_ctx << 32U) ^
                       ((uint64_t)velri_tokenizer_vocab_size(tok) << 8U) ^ (uint64_t)srv->concurrency;
        h ^= mix;
        h *= UINT64_C(1099511628211);
        snprintf(srv->system_fingerprint, sizeof(srv->system_fingerprint), "fp_%016" PRIx64, h);
    }

    for (uint32_t i = 0U; i < OAI_MAX_CONNS; ++i) {
        srv->conns[i].sock = OAI_INVALID_SOCKET;
        oai_buf_init(&srv->conns[i].raw);
        oai_buf_init(&srv->conns[i].body);
    }

    /* When concurrency > 1, prefer a shared paged KV block pool + continuous batching engine
     * (0 KV blocks held by idle slots, shared weight reads across active requests). */
    if (conc > 1U) {
        velri_batch_options bopts;
        velri_rc brc = velri_oai_batch_options(prog, conc, &bopts);
        if (brc == VELRI_RC_OK) {
            brc = velri_batch_engine_create(prog, &bopts, &srv->batch_eng);
        }
        if (brc == VELRI_RC_OK) {
            if (!oai_cond_create(&srv->batch_cv)) {
                velri_oai_server_destroy(srv);
                if (err_msg && err_cap > 0U) snprintf(err_msg, err_cap, "oai: out of memory");
                return VELRI_RC_ERR_NOMEM;
            }
        } else if (brc != VELRI_RC_ERR_UNSUPPORTED) {
            if (err_msg && err_cap > 0U) {
                snprintf(err_msg, err_cap, "oai: failed creating paged batch engine (%s)",
                         velri_rc_str(brc));
            }
            velri_oai_server_destroy(srv);
            return brc;
        }
    }

    for (uint32_t i = 0U; i < conc; ++i) {
        oai_session_slot *sl = &srv->slots[i];
        sl->active_sock = OAI_INVALID_SOCKET;
        oai_buf_init(&sl->full_text);
        oai_buf_init(&sl->full_reasoning);
        oai_buf_init(&sl->full_tool_calls_json);
        oai_buf_init(&sl->tool_buf);
        oai_buf_init(&sl->tool_name);
        oai_buf_init(&sl->tool_args);
        oai_buf_init(&sl->pending);
        oai_buf_init(&sl->tok_vis);
        oai_buf_init(&sl->tok_raw);
        oai_buf_init(&sl->probe);
        oai_buf_init(&sl->sse_buf);
        oai_buf_init(&sl->resp_buf);
        (void)oai_buf_reserve(&sl->sse_buf, 1024U);
        (void)oai_buf_reserve(&sl->tok_vis, 256U);
        (void)oai_buf_reserve(&sl->tok_raw, 256U);
        (void)oai_buf_reserve(&sl->pending, 256U);
        (void)oai_buf_reserve(&sl->probe, 256U);
        srv->gen_args[i] = (oai_worker_arg){.srv = srv, .idx = i};

        velri_rc rc = VELRI_RC_OK;
        if (!srv->batch_eng) {
            rc = velri_session_create(prog, nullptr, &sl->sess);
            if (rc == VELRI_RC_OK && !oai_cond_create(&sl->cv)) rc = VELRI_RC_ERR_NOMEM;
        }
        if (rc == VELRI_RC_OK) rc = velri_cancel_create(&sl->cancel);
        if (rc != VELRI_RC_OK) {
            if (err_msg && err_cap > 0U) {
                snprintf(err_msg, err_cap, "oai: failed creating session slot %u (%s)", i,
                         velri_rc_str(rc));
            }
            velri_oai_server_destroy(srv);
            return rc;
        }
    }

    *out_srv = srv;
    return VELRI_RC_OK;
}

velri_rc velri_oai_server_start(velri_oai_server *srv, char *err_msg, size_t err_cap) {
    if (err_msg && err_cap > 0U) err_msg[0] = '\0';
    if (!srv) return VELRI_RC_ERR_INVALID;
    if (atomic_load_explicit(&srv->running, memory_order_acquire)) {
        return VELRI_RC_ERR_BUSY;
    }

    atomic_store_explicit(&srv->stopping, false, memory_order_release);
    if (!oai_net_listen(srv->host, srv->requested_port, &srv->listen_sock, &srv->bound_port,
                        err_msg, err_cap)) {
        return VELRI_RC_ERR_IO;
    }
    (void)oai_net_set_nonblock(srv->listen_sock, true);

    atomic_store_explicit(&srv->running, true, memory_order_release);
    if (srv->batch_eng) {
        if (!oai_thread_spawn(&srv->batch_thread, batch_scheduler_thread_main, srv)) {
            if (err_msg && err_cap > 0U) {
                snprintf(err_msg, err_cap, "oai: failed spawning continuous batch scheduler");
            }
            velri_oai_server_stop(srv);
            return VELRI_RC_ERR_EXEC;
        }
    } else {
        for (uint32_t i = 0U; i < srv->concurrency; ++i) {
            if (!oai_thread_spawn(&srv->gen_workers[i], gen_worker_thread_main,
                                  &srv->gen_args[i])) {
                if (err_msg && err_cap > 0U) {
                    snprintf(err_msg, err_cap, "oai: failed spawning gen worker");
                }
                velri_oai_server_stop(srv);
                return VELRI_RC_ERR_EXEC;
            }
        }
    }
    if (!oai_thread_spawn(&srv->prep_thread, prep_worker_thread_main, srv)) {
        if (err_msg && err_cap > 0U) snprintf(err_msg, err_cap, "oai: failed spawning prepare worker");
        velri_oai_server_stop(srv);
        return VELRI_RC_ERR_EXEC;
    }
    if (!oai_thread_spawn(&srv->reactor_thread, reactor_thread_main, srv)) {
        if (err_msg && err_cap > 0U) snprintf(err_msg, err_cap, "oai: failed spawning HTTP reactor");
        velri_oai_server_stop(srv);
        return VELRI_RC_ERR_EXEC;
    }
    return VELRI_RC_OK;
}

void velri_oai_server_stop(velri_oai_server *srv) {
    if (!srv) return;
    if (!atomic_exchange_explicit(&srv->running, false, memory_order_acq_rel) &&
        srv->listen_sock == OAI_INVALID_SOCKET) {
        return;
    }

    if (srv->slot_mtx) {
        oai_mutex_lock(srv->slot_mtx);
        atomic_store_explicit(&srv->stopping, true, memory_order_release);
        if (srv->slots) {
            for (uint32_t i = 0U; i < srv->concurrency; ++i) {
                if (srv->slots[i].cancel) velri_cancel_trigger(srv->slots[i].cancel);
                if (srv->slots[i].active_sock != OAI_INVALID_SOCKET) {
                    oai_net_shutdown(srv->slots[i].active_sock);
                }
            }
        }
        oai_mutex_unlock(srv->slot_mtx);
    } else {
        atomic_store_explicit(&srv->stopping, true, memory_order_release);
    }

    oai_wakeup_signal(srv->wakeup);

    if (srv->prep_mtx) {
        oai_mutex_lock(srv->prep_mtx);
        if (srv->prep_cv) oai_cond_broadcast(srv->prep_cv);
        oai_mutex_unlock(srv->prep_mtx);
    }
    if (srv->gen_mtx) {
        oai_mutex_lock(srv->gen_mtx);
        if (srv->batch_cv) oai_cond_broadcast(srv->batch_cv);
        if (srv->slots) {
            for (uint32_t i = 0U; i < srv->concurrency; ++i) {
                if (srv->slots[i].cv) oai_cond_broadcast(srv->slots[i].cv);
            }
        }
        oai_mutex_unlock(srv->gen_mtx);
    }

    if (srv->reactor_thread) {
        oai_thread_join(srv->reactor_thread);
        srv->reactor_thread = nullptr;
    }
    if (srv->listen_sock != OAI_INVALID_SOCKET) {
        oai_net_shutdown_close(srv->listen_sock);
        srv->listen_sock = OAI_INVALID_SOCKET;
    }

    if (srv->prep_thread) {
        oai_thread_join(srv->prep_thread);
        srv->prep_thread = nullptr;
    }

    if (srv->batch_thread) {
        oai_thread_join(srv->batch_thread);
        srv->batch_thread = nullptr;
    }
    if (srv->gen_workers) {
        for (uint32_t i = 0U; i < srv->concurrency; ++i) {
            if (srv->gen_workers[i]) {
                oai_thread_join(srv->gen_workers[i]);
                srv->gen_workers[i] = nullptr;
            }
        }
    }

    /* All threads have exited; safely drain any unserved jobs & returned sockets. */
    if (srv->prep_queue) {
        while (srv->prep_count > 0U) {
            oai_gen_job *job = srv->prep_queue[srv->prep_head];
            srv->prep_queue[srv->prep_head] = nullptr;
            srv->prep_head = (srv->prep_head + 1U) % srv->prep_cap;
            srv->prep_count--;
            if (job) {
                oai_net_shutdown_close(job->sock);
                free_gen_job(job);
            }
        }
    }
    if (srv->slots) {
        for (uint32_t i = 0U; i < srv->concurrency; ++i) {
            if (srv->slots[i].assigned_job) {
                oai_net_shutdown_close(srv->slots[i].assigned_job->sock);
                free_gen_job(srv->slots[i].assigned_job);
                srv->slots[i].assigned_job = nullptr;
            }
        }
    }
    if (srv->gen_queue) {
        while (srv->gen_count > 0U) {
            oai_gen_job *job = srv->gen_queue[srv->gen_head];
            srv->gen_queue[srv->gen_head] = nullptr;
            srv->gen_head = (srv->gen_head + 1U) % srv->gen_cap;
            srv->gen_count--;
            if (job) {
                oai_net_shutdown_close(job->sock);
                free_gen_job(job);
            }
        }
    }
    if (srv->ret_queue) {
        while (srv->ret_count > 0U) {
            oai_returned_conn rc = srv->ret_queue[srv->ret_head];
            srv->ret_head = (srv->ret_head + 1U) % srv->ret_cap;
            srv->ret_count--;
            oai_buf_free(&rc.tail);
            oai_net_shutdown_close(rc.sock);
        }
    }
}

void velri_oai_server_destroy(velri_oai_server *srv) {
    if (!srv) return;
    velri_oai_server_stop(srv);
    if (srv->conns) {
        for (uint32_t i = 0U; i < OAI_MAX_CONNS; ++i) {
            if (srv->conns[i].in_use) conn_release(&srv->conns[i], true);
            oai_buf_free(&srv->conns[i].raw);
            oai_buf_free(&srv->conns[i].body);
        }
        free(srv->conns);
    }
    if (srv->slots) {
        for (uint32_t i = 0U; i < srv->concurrency; ++i) {
            oai_session_slot *sl = &srv->slots[i];
            if (sl->sess) (void)velri_session_destroy(sl->sess);
            if (sl->cancel) velri_cancel_destroy(sl->cancel);
            if (sl->cv) oai_cond_destroy(sl->cv);
            oai_buf_free(&sl->full_text);
            oai_buf_free(&sl->full_reasoning);
            oai_buf_free(&sl->full_tool_calls_json);
            oai_buf_free(&sl->tool_buf);
            oai_buf_free(&sl->tool_name);
            oai_buf_free(&sl->tool_args);
            oai_buf_free(&sl->pending);
            oai_buf_free(&sl->tok_vis);
            oai_buf_free(&sl->tok_raw);
            oai_buf_free(&sl->probe);
            oai_buf_free(&sl->sse_buf);
            oai_buf_free(&sl->resp_buf);
        }
        free(srv->slots);
    }
    if (srv->batch_eng) {
        (void)velri_batch_engine_destroy(srv->batch_eng);
    }
    oai_jinja_free(srv->compiled_tpl);
    oai_cond_destroy(srv->batch_cv);
    oai_cond_destroy(srv->prep_cv);
    free(srv->prep_queue);
    free(srv->gen_workers);
    free(srv->gen_args);
    free(srv->gen_queue);
    free(srv->ret_queue);
    oai_wakeup_destroy(srv->wakeup);
    oai_mutex_destroy(srv->prep_mtx);
    oai_mutex_destroy(srv->ret_mtx);
    oai_mutex_destroy(srv->slot_mtx);
    oai_mutex_destroy(srv->gen_mtx);
    free(srv);
}

uint16_t velri_oai_server_bound_port(const velri_oai_server *srv) {
    return srv ? srv->bound_port : 0U;
}

const char *velri_oai_server_host(const velri_oai_server *srv) {
    return srv ? srv->host : "";
}

const char *velri_oai_server_model_id(const velri_oai_server *srv) {
    return srv ? srv->model_id : "";
}

uint32_t velri_oai_server_concurrency(const velri_oai_server *srv) {
    return srv ? srv->concurrency : 0U;
}

velri_rc velri_oai_batch_options(const velri_program *prog, uint32_t concurrency,
                                 velri_batch_options *out_opts) {
    if (!prog || !out_opts || concurrency == 0U || concurrency > (uint32_t)OAI_MAX_CONCURRENCY) {
        return VELRI_RC_ERR_INVALID;
    }
    velri_program_mem_report mrep;
    memset(&mrep, 0, sizeof(mrep));
    velri_rc rc = velri_program_memory_report(prog, &mrep);
    if (rc != VELRI_RC_OK) {
        return rc;
    }
    if (mrep.max_ctx == 0U) {
        return VELRI_RC_ERR_INVALID;
    }
    *out_opts = (velri_batch_options){
        .max_batch_seqs = concurrency,
        .max_batch_tokens = 0U,
        .kv_block_size = (mrep.max_ctx <= 256U) ? 4U : 16U,
        .num_kv_blocks = 0U,
    };
    return VELRI_RC_OK;
}

velri_rc velri_oai_server_memory_report(const velri_oai_server *srv,
                                        velri_program_mem_report *out_report,
                                        bool *out_uses_batch_engine) {
    if (!srv || !out_report) {
        return VELRI_RC_ERR_INVALID;
    }
    if (srv->batch_eng) {
        if (out_uses_batch_engine) *out_uses_batch_engine = true;
        return velri_batch_engine_memory_report(srv->batch_eng, out_report);
    }
    if (out_uses_batch_engine) *out_uses_batch_engine = false;
    return velri_program_memory_report(srv->prog, out_report);
}
