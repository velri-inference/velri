#include "oai_internal.h"

#include <ctype.h>
#include <inttypes.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- Session Slot Pool, HTTP Worker Pool & Dedicated Generation Queue ---- */

typedef struct {
    velri_session *sess;
    velri_cancel *cancel;
    oai_socket active_sock;
} oai_session_slot;

typedef struct {
    oai_socket sock;
    bool is_chat;
    uint64_t req_id;
    uint64_t t_req_start;
    char method[16];
    char endpoint[64];
    oai_gen_request greq;
    int32_t *prompt_ids;
    size_t prompt_tok_count;
} oai_gen_job;

typedef struct {
    velri_oai_server *srv;
    uint32_t idx;
} oai_worker_arg;

struct velri_oai_server {
    velri_program *prog;
    const velri_tokenizer *tok;
    velri_sampling_params default_sampling;

    char host[256];
    uint16_t requested_port;
    uint16_t bound_port;
    uint32_t concurrency;
    char model_id[256];
    int64_t created_ts;

    velri_oai_request_cb on_request;
    void *on_request_ctx;

    oai_session_slot *slots;
    oai_mutex *slot_mtx;

    /* Dedicated generation queue serviced by `concurrency` gen workers (1:1 with slots[]). */
    oai_gen_job **gen_queue;
    uint32_t gen_cap;
    uint32_t gen_head;
    uint32_t gen_tail;
    uint32_t gen_count;
    oai_mutex *gen_mtx;
    oai_cond *gen_cv;

    /* Lightweight HTTP connection queue (never blocks on generation slots). */
    oai_socket listen_sock;
    oai_socket *conn_queue;
    uint32_t q_cap;
    uint32_t q_head;
    uint32_t q_tail;
    uint32_t q_count;
    oai_mutex *q_mtx;
    oai_cond *q_cv;

    oai_socket *active_http_socks;
    oai_mutex *sock_mtx;

    oai_thread *accept_thread;
    oai_thread **http_workers;
    oai_worker_arg *http_args;
    uint32_t num_http_workers;
    oai_thread **gen_workers;
    oai_worker_arg *gen_args;

    _Atomic bool running;
    _Atomic bool stopping;
    _Atomic uint64_t next_req_id;
    _Atomic uint64_t rng_nonce;
};

static uint64_t next_random_seed(velri_oai_server *srv) {
    uint64_t n = atomic_fetch_add_explicit(&srv->rng_nonce, 1ULL, memory_order_relaxed) + 1ULL;
    uint64_t x = oai_monotonic_ns() ^ ((uint64_t)oai_unix_time_sec() << 21U) ^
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
                               const char *body, size_t body_len) {
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
                     "HTTP/1.1 %d %s\r\n"
                     "Content-Type: %s\r\n"
                     "Content-Length: %zu\r\n"
                     "Access-Control-Allow-Origin: *\r\n"
                     "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                     "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                     "Connection: close\r\n\r\n",
                     status, http_status_text(status), content_type, body_len);
    if (n <= 0 || (size_t)n >= sizeof(hdr)) return false;
    if (!oai_net_send_all(sock, hdr, (size_t)n)) return false;
    if (body_len > 0U && !oai_net_send_all(sock, body, body_len)) return false;
    return true;
}

static void send_oai_error(oai_socket sock, int status, const char *type, const char *msg) {
    oai_buf b;
    oai_buf_init(&b);
    (void)oai_buf_append_cstr(&b, "{\"error\":{\"message\":");
    (void)oai_buf_append_json_str(&b, msg ? msg : "request failed",
                                  msg ? strlen(msg) : 14U);
    (void)oai_buf_append_cstr(&b, ",\"type\":");
    (void)oai_buf_append_json_str(&b, type ? type : "invalid_request_error",
                                  type ? strlen(type) : 21U);
    (void)oai_buf_append_cstr(&b, ",\"param\":null,\"code\":null}}");
    (void)send_http_response(sock, status, "application/json; charset=utf-8",
                             b.data ? b.data : "{}", b.len);
    oai_buf_free(&b);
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

/* ---- HTTP/1.1 Request Reader (Supports Content-Length, Chunked, Expect: 100-continue) ---- */

typedef struct {
    char method[16];
    char path[256];
    oai_buf body;
} oai_http_request;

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

    /* Compact consumed prefix so `raw` stays bounded to at most one partial header/chunk. */
    if (cp->pos > 0U) {
        size_t rem = raw->len - cp->pos;
        if (rem > 0U) {
            memmove(raw->data, raw->data + cp->pos, rem);
        }
        raw->len = rem;
        if (raw->data) raw->data[rem] = '\0';
        cp->pos = 0U;
    }
    return 200;
}

static int read_http_request(oai_socket sock, oai_http_request *req) {
    memset(req, 0, sizeof(*req));
    oai_buf_init(&req->body);

    oai_buf raw;
    oai_buf_init(&raw);
    size_t hdr_end = 0U;
    char tmp[4096];

    for (;;) {
        ptrdiff_t n = oai_net_recv(sock, tmp, sizeof(tmp));
        if (n <= 0) {
            oai_buf_free(&raw);
            return (raw.len == 0U) ? 0 : 400;
        }
        if (raw.len + (size_t)n > (size_t)OAI_MAX_HEADER_BYTES + (size_t)OAI_MAX_BODY_BYTES) {
            oai_buf_free(&raw);
            return 413;
        }
        size_t scan_from = (raw.len >= 3U) ? (raw.len - 3U) : 0U;
        if (!oai_buf_append(&raw, tmp, (size_t)n)) {
            oai_buf_free(&raw);
            return 500;
        }
        for (size_t i = scan_from; i + 3U < raw.len; ++i) {
            if (raw.data[i] == '\r' && raw.data[i + 1U] == '\n' && raw.data[i + 2U] == '\r' &&
                raw.data[i + 3U] == '\n') {
                hdr_end = i + 4U;
                break;
            }
        }
        if (hdr_end > 0U) break;
        if (raw.len > (size_t)OAI_MAX_HEADER_BYTES) {
            oai_buf_free(&raw);
            return 413;
        }
    }

    /* Reject embedded NUL bytes anywhere in the HTTP header block. */
    if (memchr(raw.data, '\0', hdr_end) != nullptr) {
        oai_buf_free(&raw);
        return 400;
    }

    /* Parse request line: METHOD TARGET HTTP/1.x\r\n */
    const char *hdr_limit = raw.data + hdr_end;
    const char *line_end = find_crlf_bin(raw.data, hdr_limit);
    if (!line_end) {
        oai_buf_free(&raw);
        return 400;
    }
    const char *sp1 = (const char *)memchr(raw.data, ' ', (size_t)(line_end - raw.data));
    if (!sp1) {
        oai_buf_free(&raw);
        return 400;
    }
    const char *sp2 = (const char *)memchr(sp1 + 1, ' ', (size_t)(line_end - (sp1 + 1)));
    if (!sp2) {
        oai_buf_free(&raw);
        return 400;
    }
    size_t mlen = (size_t)(sp1 - raw.data);
    size_t plen = (size_t)(sp2 - (sp1 + 1));
    if (mlen == 0U || mlen >= sizeof(req->method) || plen == 0U) {
        oai_buf_free(&raw);
        return 400;
    }
    memcpy(req->method, raw.data, mlen);
    req->method[mlen] = '\0';

    /* Strip query string from target path. */
    const char *qmark = (const char *)memchr(sp1 + 1, '?', plen);
    size_t clean_plen = qmark ? (size_t)(qmark - (sp1 + 1)) : plen;
    if (clean_plen >= sizeof(req->path)) clean_plen = sizeof(req->path) - 1U;
    memcpy(req->path, sp1 + 1, clean_plen);
    req->path[clean_plen] = '\0';

    /* Parse headers */
    size_t content_length = 0U;
    bool has_content_length = false;
    bool is_chunked = false;
    bool expect_100 = false;

    const char *p = line_end + 2;
    const char *hend = raw.data + hdr_end - 2;
    while (p < hend) {
        const char *nl = find_crlf_bin(p, hend);
        if (!nl || nl == p) break;
        const char *colon = (const char *)memchr(p, ':', (size_t)(nl - p));
        if (colon) {
            size_t klen = (size_t)(colon - p);
            const char *v = colon + 1;
            while (v < nl && (*v == ' ' || *v == '\t')) v++;
            size_t vlen = (size_t)(nl - v);
            while (vlen > 0U && (v[vlen - 1U] == ' ' || v[vlen - 1U] == '\t')) vlen--;

            if (ascii_ieq(p, klen, "content-length")) {
                size_t cl = 0U;
                bool cl_ovf = false;
                if (!parse_strict_dec_size(v, vlen, (size_t)OAI_MAX_BODY_BYTES, &cl, &cl_ovf)) {
                    oai_buf_free(&raw);
                    return cl_ovf ? 413 : 400;
                }
                if (has_content_length && cl != content_length) {
                    oai_buf_free(&raw);
                    return 400;
                }
                content_length = cl;
                has_content_length = true;
            } else if (ascii_ieq(p, klen, "transfer-encoding") &&
                       ascii_icontains(v, vlen, "chunked")) {
                is_chunked = true;
            } else if (ascii_ieq(p, klen, "expect") &&
                       ascii_icontains(v, vlen, "100-continue")) {
                expect_100 = true;
            }
        }
        p = nl + 2;
    }

    if (expect_100) {
        static const char k_100[] = "HTTP/1.1 100 Continue\r\n\r\n";
        (void)oai_net_send_all(sock, k_100, sizeof(k_100) - 1U);
    }

    if (is_chunked) {
        oai_buf chunk_raw;
        oai_buf_init(&chunk_raw);
        if (raw.len > hdr_end &&
            !oai_buf_append(&chunk_raw, raw.data + hdr_end, raw.len - hdr_end)) {
            oai_buf_free(&chunk_raw);
            oai_buf_free(&raw);
            return 500;
        }
        oai_chunk_parser cp = {.state = OAI_CHUNK_SIZE};
        for (;;) {
            int cst = advance_chunked_body(&cp, &chunk_raw, &req->body);
            if (cst != 200) {
                oai_buf_free(&chunk_raw);
                oai_buf_free(&raw);
                return cst;
            }
            if (cp.state == OAI_CHUNK_DONE) break;
            ptrdiff_t n = oai_net_recv(sock, tmp, sizeof(tmp));
            if (n <= 0) {
                oai_buf_free(&chunk_raw);
                oai_buf_free(&raw);
                return 400;
            }
            if (!oai_buf_append(&chunk_raw, tmp, (size_t)n)) {
                oai_buf_free(&chunk_raw);
                oai_buf_free(&raw);
                return 500;
            }
        }
        oai_buf_free(&chunk_raw);
    } else if (has_content_length && content_length > 0U) {
        size_t have = raw.len - hdr_end;
        size_t take = (have < content_length) ? have : content_length;
        if (!oai_buf_reserve(&req->body, content_length) ||
            (take > 0U && !oai_buf_append(&req->body, raw.data + hdr_end, take))) {
            oai_buf_free(&raw);
            return 500;
        }
        while (req->body.len < content_length) {
            size_t rem = content_length - req->body.len;
            size_t ask = (rem < sizeof(tmp)) ? rem : sizeof(tmp);
            ptrdiff_t n = oai_net_recv(sock, tmp, ask);
            if (n <= 0) {
                oai_buf_free(&raw);
                return 400;
            }
            if (!oai_buf_append(&req->body, tmp, (size_t)n)) {
                oai_buf_free(&raw);
                return 500;
            }
        }
    }

    oai_buf_free(&raw);
    return 200;
}

static void free_gen_job(oai_gen_job *job) {
    if (!job) return;
    free(job->prompt_ids);
    oai_gen_request_free(&job->greq);
    free(job);
}

/* ---- SSE Chunk Emitters ---- */

static bool emit_sse_chunk(oai_socket sock, bool is_chat, const char *cmpl_id, int64_t created,
                           const char *model_id, const char *role_or_null, const char *text,
                           size_t text_len, const char *finish_reason_or_null) {
    oai_buf b;
    oai_buf_init(&b);
    bool ok = true;
    ok &= oai_buf_append_cstr(&b, "data: {\"id\":");
    ok &= oai_buf_append_json_str(&b, cmpl_id, strlen(cmpl_id));
    ok &= oai_buf_appendf(&b, ",\"object\":\"%s\",\"created\":%" PRId64 ",\"model\":",
                          is_chat ? "chat.completion.chunk" : "text_completion", created);
    ok &= oai_buf_append_json_str(&b, model_id, strlen(model_id));
    if (is_chat) {
        ok &= oai_buf_append_cstr(&b, ",\"choices\":[{\"index\":0,\"delta\":{");
        bool first = true;
        if (role_or_null) {
            ok &= oai_buf_append_cstr(&b, "\"role\":");
            ok &= oai_buf_append_json_str(&b, role_or_null, strlen(role_or_null));
            first = false;
        }
        if (text != nullptr) {
            if (!first) ok &= oai_buf_append_cstr(&b, ",");
            ok &= oai_buf_append_cstr(&b, "\"content\":");
            ok &= oai_buf_append_json_str(&b, text, text_len);
        }
        ok &= oai_buf_append_cstr(&b, "},\"finish_reason\":");
    } else {
        ok &= oai_buf_append_cstr(&b, ",\"choices\":[{\"index\":0,\"text\":");
        ok &= oai_buf_append_json_str(&b, text ? text : "", text ? text_len : 0U);
        ok &= oai_buf_append_cstr(&b, ",\"logprobs\":null,\"finish_reason\":");
    }
    if (finish_reason_or_null) {
        ok &= oai_buf_append_json_str(&b, finish_reason_or_null, strlen(finish_reason_or_null));
    } else {
        ok &= oai_buf_append_cstr(&b, "null");
    }
    ok &= oai_buf_append_cstr(&b, "}]}\n\n");

    bool sent = ok && oai_net_send_all(sock, b.data, b.len);
    oai_buf_free(&b);
    return sent;
}

static bool emit_sse_usage(oai_socket sock, bool is_chat, const char *cmpl_id, int64_t created,
                           const char *model_id, const velri_oai_request_stats *st) {
    oai_buf b;
    oai_buf_init(&b);
    bool ok = true;
    ok &= oai_buf_append_cstr(&b, "data: {\"id\":");
    ok &= oai_buf_append_json_str(&b, cmpl_id, strlen(cmpl_id));
    ok &= oai_buf_appendf(&b, ",\"object\":\"%s\",\"created\":%" PRId64 ",\"model\":",
                          is_chat ? "chat.completion.chunk" : "text_completion", created);
    ok &= oai_buf_append_json_str(&b, model_id, strlen(model_id));
    ok &= oai_buf_appendf(
        &b,
        ",\"choices\":[],\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,"
        "\"total_tokens\":%u},\"timings\":{\"prompt_n\":%u,\"prompt_ms\":%.3f,"
        "\"prompt_per_second\":%.2f,\"predicted_n\":%u,\"predicted_ms\":%.3f,"
        "\"predicted_per_second\":%.2f}}\n\n",
        st->prompt_tokens, st->completion_tokens, st->prompt_tokens + st->completion_tokens,
        st->prompt_tokens, st->prefill_ms, st->prefill_tok_s, st->decode_steps, st->decode_ms,
        st->decode_tok_s);
    bool sent = ok && oai_net_send_all(sock, b.data, b.len);
    oai_buf_free(&b);
    return sent;
}

/* ---- Inference Handler (`/v1/completions` & `/v1/chat/completions`) ---- */

static bool decode_single_tok(const velri_tokenizer *tok, int32_t id, bool skip_special,
                              oai_buf *out) {
    oai_buf_clear(out);
    char stack_buf[256];
    size_t plen = 0U;
    velri_rc drc =
        velri_tokenizer_decode(tok, &id, 1U, skip_special, stack_buf, sizeof(stack_buf), &plen);
    if (drc == VELRI_RC_OK) {
        return plen == 0U || oai_buf_append(out, stack_buf, plen);
    }
    if (drc == VELRI_RC_ERR_OVERFLOW && plen > 0U) {
        char *heap_p = (char *)malloc(plen + 1U);
        if (!heap_p) return false;
        bool ok = (velri_tokenizer_decode(tok, &id, 1U, skip_special, heap_p, plen + 1U, &plen) ==
                   VELRI_RC_OK) &&
                  oai_buf_append(out, heap_p, plen);
        free(heap_p);
        return ok;
    }
    return false;
}

static void run_generation_job(velri_oai_server *srv, uint32_t slot_idx, oai_gen_job *job) {
    oai_socket sock = job->sock;
    bool is_chat = job->is_chat;
    velri_oai_request_stats stats;
    memset(&stats, 0, sizeof(stats));
    stats.request_id = job->req_id;
    stats.stream = job->greq.stream;
    stats.prompt_tokens = (uint32_t)job->prompt_tok_count;
    snprintf(stats.method, sizeof(stats.method), "%s", job->method);
    snprintf(stats.endpoint, sizeof(stats.endpoint), "%s", job->endpoint);

    velri_session *sess = srv->slots[slot_idx].sess;
    velri_cancel *cancel = srv->slots[slot_idx].cancel;
    uint32_t max_ctx = velri_session_max_ctx(sess);

    /* Atomically check shutdown + reset cancel under `slot_mtx` so shutdown trigger cannot be lost. */
    oai_mutex_lock(srv->slot_mtx);
    if (atomic_load_explicit(&srv->stopping, memory_order_acquire)) {
        oai_mutex_unlock(srv->slot_mtx);
        stats.http_status = 503;
        snprintf(stats.finish_reason, sizeof(stats.finish_reason), "cancelled");
        send_oai_error(sock, 503, "server_error", "server shutting down");
        goto report;
    }
    srv->slots[slot_idx].active_sock = sock;
    velri_cancel_reset(cancel);
    oai_mutex_unlock(srv->slot_mtx);

    /* Prefill consumes `prompt_tok_count` KV slots and samples token 0 without another KV write;
     * generating `K` tokens writes `K - 1` additional KV entries, so `max_ctx - prompt + 1` fit. */
    uint32_t avail_gen = max_ctx - (uint32_t)job->prompt_tok_count + 1U;
    uint32_t max_gen = job->greq.max_tokens;
    if (max_gen > avail_gen) max_gen = avail_gen;

    if (velri_session_reset(sess) != VELRI_RC_OK) {
        stats.http_status = 500;
        snprintf(stats.finish_reason, sizeof(stats.finish_reason), "error");
        send_oai_error(sock, 500, "server_error", "session reset failed");
        goto cleanup_slot;
    }

    char cmpl_id[64];
    int64_t created = oai_unix_time_sec();
    snprintf(cmpl_id, sizeof(cmpl_id), "%s-%" PRId64 "-%" PRIu64,
             is_chat ? "chatcmpl" : "cmpl", created, job->req_id);

    velri_sampling_params step_samp = job->greq.sampling;
    if (!job->greq.has_seed) {
        /* Fresh per-request seed prevents unseeded stochastic requests from repeating forever. */
        step_samp.seed = next_random_seed(srv);
        step_samp.reseed = true;
    }

    bool stream_started = false;
    if (job->greq.stream) {
        if (!send_sse_headers(sock)) {
            stats.http_status = 499;
            snprintf(stats.finish_reason, sizeof(stats.finish_reason), "cancelled");
            goto cleanup_slot;
        }
        stream_started = true;
        if (is_chat &&
            !emit_sse_chunk(sock, true, cmpl_id, created, srv->model_id, "assistant", "", 0U,
                            nullptr)) {
            stats.http_status = 499;
            snprintf(stats.finish_reason, sizeof(stats.finish_reason), "cancelled");
            goto cleanup_slot;
        }
    }

    /* ---- Prefill Step ---- */
    velri_step_result sres;
    uint64_t t_pre0 = oai_monotonic_ns();
    velri_rc rc = velri_session_step(sess, job->prompt_ids, (uint32_t)job->prompt_tok_count,
                                     &step_samp, cancel, &sres);
    uint64_t t_pre1 = oai_monotonic_ns();

    stats.prefill_ms = (double)(t_pre1 - t_pre0) * 1e-6;
    stats.ttft_ms = stats.prefill_ms;
    stats.prefill_tok_s =
        (stats.prefill_ms > 0.0) ? ((double)stats.prompt_tokens * 1000.0 / stats.prefill_ms) : 0.0;
    /* Only reseed on the first step; subsequent steps advance the session PRNG. */
    step_samp.reseed = false;

    if (rc != VELRI_RC_OK) {
        if (velri_session_needs_reset(sess)) {
            (void)velri_session_reset(sess);
        }
        if (rc == VELRI_RC_ERR_CANCELLED) {
            stats.http_status = 499;
            snprintf(stats.finish_reason, sizeof(stats.finish_reason), "cancelled");
        } else {
            stats.http_status = 500;
            snprintf(stats.finish_reason, sizeof(stats.finish_reason), "error");
            if (stream_started) {
                static const char k_sse_err[] =
                    "data: {\"error\":{\"message\":\"prefill failed\",\"type\":\"server_error\"}}\n\n";
                (void)oai_net_send_all(sock, k_sse_err, sizeof(k_sse_err) - 1U);
            } else {
                send_oai_error(sock, 500, "server_error", velri_rc_str(rc));
            }
        }
        goto cleanup_slot;
    }

    /* ---- Decode Loop + UTF-8 Safe Streaming + Stop Matching (incl. Special Tokens) ---- */
    oai_buf full_text;
    oai_buf pending;
    oai_buf tok_vis;
    oai_buf tok_raw;
    oai_buf probe;
    oai_buf_init(&full_text);
    oai_buf_init(&pending);
    oai_buf_init(&tok_vis);
    oai_buf_init(&tok_raw);
    oai_buf_init(&probe);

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
                oai_net_peer_closed(sock)) {
                velri_cancel_trigger(cancel);
                client_gone = true;
                snprintf(finish_reason, sizeof(finish_reason), "cancelled");
                break;
            }
            uint64_t td0 = oai_monotonic_ns();
            rc = velri_session_step(sess, &next_tok, 1U, &step_samp, cancel, &sres);
            uint64_t td1 = oai_monotonic_ns();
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

        if (velri_tokenizer_is_eos(srv->tok, next_tok)) {
            snprintf(finish_reason, sizeof(finish_reason), "stop");
            break;
        }

        (void)decode_single_tok(srv->tok, next_tok, true, &tok_vis);
        if (tok_vis.len == 0U) {
            /* Non-EOS special token: check stop sequences against its raw text without emitting it. */
            if (job->greq.num_stops > 0U &&
                decode_single_tok(srv->tok, next_tok, false, &tok_raw) && tok_raw.len > 0U) {
                oai_buf_clear(&probe);
                if (pending.len > 0U) {
                    (void)oai_buf_append(&probe, pending.data, pending.len);
                }
                (void)oai_buf_append(&probe, tok_raw.data, tok_raw.len);
                size_t match_pos = probe.len;
                size_t hold = 0U;
                if (oai_match_stop(probe.data ? probe.data : "", probe.len, job->greq.stops,
                                   job->greq.num_stops, &match_pos, &hold)) {
                    size_t flush_n = (match_pos < pending.len) ? match_pos : pending.len;
                    if (flush_n > 0U) {
                        if (job->greq.stream) {
                            if (!emit_sse_chunk(sock, is_chat, cmpl_id, created, srv->model_id,
                                                nullptr, pending.data, flush_n, nullptr)) {
                                client_gone = true;
                            }
                        } else {
                            (void)oai_buf_append(&full_text, pending.data, flush_n);
                        }
                    }
                    oai_buf_clear(&pending);
                    snprintf(finish_reason, sizeof(finish_reason), "stop");
                    break;
                }
            }
            completion_tokens++;
            continue;
        }

        completion_tokens++;
        (void)oai_buf_append(&pending, tok_vis.data, tok_vis.len);

        size_t match_pos = pending.len;
        size_t hold = 0U;
        bool stopped = oai_match_stop(pending.data ? pending.data : "", pending.len,
                                      job->greq.stops, job->greq.num_stops, &match_pos, &hold);
        if (stopped) {
            if (match_pos > 0U) {
                if (job->greq.stream) {
                    if (!emit_sse_chunk(sock, is_chat, cmpl_id, created, srv->model_id, nullptr,
                                        pending.data, match_pos, nullptr)) {
                        client_gone = true;
                    }
                } else {
                    (void)oai_buf_append(&full_text, pending.data, match_pos);
                }
            }
            oai_buf_clear(&pending);
            snprintf(finish_reason, sizeof(finish_reason), "stop");
            break;
        }

        if (pending.len > hold) {
            size_t emit_len = oai_utf8_complete_prefix(pending.data, pending.len - hold);
            if (emit_len > 0U) {
                if (job->greq.stream) {
                    if (!emit_sse_chunk(sock, is_chat, cmpl_id, created, srv->model_id, nullptr,
                                        pending.data, emit_len, nullptr)) {
                        client_gone = true;
                        snprintf(finish_reason, sizeof(finish_reason), "cancelled");
                        break;
                    }
                } else {
                    (void)oai_buf_append(&full_text, pending.data, emit_len);
                }
                size_t rem = pending.len - emit_len;
                if (rem > 0U) memmove(pending.data, pending.data + emit_len, rem);
                pending.len = rem;
                pending.data[rem] = '\0';
            }
        }
    }

    /* Flush any held tail bytes ONLY on normal completion (not on client cancel or decode error). */
    if (!client_gone && !had_error && pending.len > 0U) {
        if (job->greq.stream) {
            if (!emit_sse_chunk(sock, is_chat, cmpl_id, created, srv->model_id, nullptr,
                                pending.data, pending.len, nullptr)) {
                client_gone = true;
                snprintf(finish_reason, sizeof(finish_reason), "cancelled");
            }
        } else {
            (void)oai_buf_append(&full_text, pending.data, pending.len);
        }
    }

    if (velri_session_needs_reset(sess)) {
        (void)velri_session_reset(sess);
    }

    stats.completion_tokens = completion_tokens;
    stats.decode_steps = decode_steps;
    stats.decode_ms = (double)decode_ns_accum * 1e-6;
    stats.decode_tok_s =
        (decode_steps > 0U && stats.decode_ms > 0.0)
            ? ((double)decode_steps * 1000.0 / stats.decode_ms)
            : 0.0;
    snprintf(stats.finish_reason, sizeof(stats.finish_reason), "%s", finish_reason);

    if (job->greq.stream) {
        if (had_error) {
            static const char k_sse_err[] =
                "data: {\"error\":{\"message\":\"generation failed\",\"type\":\"server_error\"}}\n\n";
            (void)oai_net_send_all(sock, k_sse_err, sizeof(k_sse_err) - 1U);
            stats.http_status = 500;
        } else if (!client_gone) {
            (void)emit_sse_chunk(sock, is_chat, cmpl_id, created, srv->model_id, nullptr,
                                 is_chat ? nullptr : "", 0U, finish_reason);
            if (job->greq.include_usage) {
                (void)emit_sse_usage(sock, is_chat, cmpl_id, created, srv->model_id, &stats);
            }
            static const char k_done[] = "data: [DONE]\n\n";
            (void)oai_net_send_all(sock, k_done, sizeof(k_done) - 1U);
            stats.http_status = 200;
        } else {
            stats.http_status = 499;
        }
    } else if (had_error) {
        stats.http_status = 500;
        send_oai_error(sock, 500, "server_error", "generation failed");
    } else if (client_gone) {
        stats.http_status = 499;
    } else {
        oai_buf resp;
        oai_buf_init(&resp);
        bool ok = true;
        ok &= oai_buf_append_cstr(&resp, "{\"id\":");
        ok &= oai_buf_append_json_str(&resp, cmpl_id, strlen(cmpl_id));
        ok &= oai_buf_appendf(&resp, ",\"object\":\"%s\",\"created\":%" PRId64 ",\"model\":",
                              is_chat ? "chat.completion" : "text_completion", created);
        ok &= oai_buf_append_json_str(&resp, srv->model_id, strlen(srv->model_id));
        if (is_chat) {
            ok &= oai_buf_append_cstr(
                &resp, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
            ok &= oai_buf_append_json_str(&resp, full_text.data ? full_text.data : "",
                                          full_text.len);
            ok &= oai_buf_append_cstr(&resp, "},\"finish_reason\":");
        } else {
            ok &= oai_buf_append_cstr(&resp, ",\"choices\":[{\"index\":0,\"text\":");
            ok &= oai_buf_append_json_str(&resp, full_text.data ? full_text.data : "",
                                          full_text.len);
            ok &= oai_buf_append_cstr(&resp, ",\"logprobs\":null,\"finish_reason\":");
        }
        ok &= oai_buf_append_json_str(&resp, finish_reason, strlen(finish_reason));
        ok &= oai_buf_appendf(
            &resp,
            "}],\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u},"
            "\"timings\":{\"prompt_n\":%u,\"prompt_ms\":%.3f,\"prompt_per_second\":%.2f,"
            "\"predicted_n\":%u,\"predicted_ms\":%.3f,\"predicted_per_second\":%.2f}}",
            stats.prompt_tokens, stats.completion_tokens,
            stats.prompt_tokens + stats.completion_tokens, stats.prompt_tokens, stats.prefill_ms,
            stats.prefill_tok_s, stats.decode_steps, stats.decode_ms, stats.decode_tok_s);
        if (ok) {
            stats.http_status = 200;
            (void)send_http_response(sock, 200, "application/json; charset=utf-8", resp.data,
                                     resp.len);
        } else {
            stats.http_status = 500;
            send_oai_error(sock, 500, "server_error", "out of memory formatting response");
        }
        oai_buf_free(&resp);
    }

    oai_buf_free(&probe);
    oai_buf_free(&tok_raw);
    oai_buf_free(&tok_vis);
    oai_buf_free(&pending);
    oai_buf_free(&full_text);

cleanup_slot:
    oai_mutex_lock(srv->slot_mtx);
    srv->slots[slot_idx].active_sock = OAI_INVALID_SOCKET;
    oai_mutex_unlock(srv->slot_mtx);

report:
    stats.total_ms = (double)(oai_monotonic_ns() - job->t_req_start) * 1e-6;
    if (srv->on_request) {
        srv->on_request(srv->on_request_ctx, &stats);
    }
}

/* Parse, validate, tokenize and enqueue a generation request without blocking HTTP workers.
 * Returns true if socket ownership was transferred to `gen_queue`, false if HTTP worker must close it. */
static bool enqueue_generation_request(velri_oai_server *srv, uint32_t http_wid, oai_socket sock,
                                       bool is_chat, const oai_http_request *hreq, uint64_t req_id) {
    uint64_t t_req_start = oai_monotonic_ns();
    velri_oai_request_stats stats;
    memset(&stats, 0, sizeof(stats));
    stats.request_id = req_id;
    snprintf(stats.method, sizeof(stats.method), "%.*s", (int)(sizeof(stats.method) - 1U),
             hreq->method);
    snprintf(stats.endpoint, sizeof(stats.endpoint), "%.*s", (int)(sizeof(stats.endpoint) - 1U),
             hreq->path);

    oai_gen_job *job = (oai_gen_job *)calloc(1U, sizeof(*job));
    if (!job) {
        stats.http_status = 500;
        snprintf(stats.finish_reason, sizeof(stats.finish_reason), "error");
        send_oai_error(sock, 500, "server_error", "out of memory");
        goto fail_report;
    }
    job->sock = sock;
    job->is_chat = is_chat;
    job->req_id = req_id;
    job->t_req_start = t_req_start;
    snprintf(job->method, sizeof(job->method), "%.*s", (int)(sizeof(job->method) - 1U),
             hreq->method);
    snprintf(job->endpoint, sizeof(job->endpoint), "%.*s", (int)(sizeof(job->endpoint) - 1U),
             hreq->path);

    char parse_err[256] = {0};
    if (!oai_parse_gen_request(hreq->body.data ? hreq->body.data : "", hreq->body.len, is_chat,
                               &srv->default_sampling, &job->greq, parse_err, sizeof(parse_err))) {
        stats.http_status = 400;
        snprintf(stats.finish_reason, sizeof(stats.finish_reason), "error");
        send_oai_error(sock, 400, "invalid_request_error", parse_err);
        free_gen_job(job);
        goto fail_report;
    }
    stats.stream = job->greq.stream;

    oai_buf prompt_buf;
    oai_buf_init(&prompt_buf);
    bool add_bos = false;
    if (is_chat) {
        if (!oai_format_chat_prompt(srv->tok, job->greq.messages, job->greq.num_messages,
                                    &prompt_buf, job->greq.stops, &job->greq.num_stops, &add_bos)) {
            oai_buf_free(&prompt_buf);
            free_gen_job(job);
            stats.http_status = 500;
            snprintf(stats.finish_reason, sizeof(stats.finish_reason), "error");
            send_oai_error(sock, 500, "server_error", "failed formatting chat prompt");
            goto fail_report;
        }
    } else {
        int32_t bos = velri_tokenizer_bos_id(srv->tok);
        add_bos = (bos >= 0 && !velri_tokenizer_is_eos(srv->tok, bos));
        if (!oai_buf_append(&prompt_buf, job->greq.prompt ? job->greq.prompt : "",
                            job->greq.prompt_len)) {
            oai_buf_free(&prompt_buf);
            free_gen_job(job);
            stats.http_status = 500;
            snprintf(stats.finish_reason, sizeof(stats.finish_reason), "error");
            send_oai_error(sock, 500, "server_error", "out of memory");
            goto fail_report;
        }
    }

    size_t prompt_tok_count = 0U;
    velri_rc trc = velri_tokenizer_encode(srv->tok, prompt_buf.data ? prompt_buf.data : "",
                                          prompt_buf.len, add_bos, nullptr, 0U, &prompt_tok_count);
    if (trc != VELRI_RC_OK || prompt_tok_count == 0U) {
        oai_buf_free(&prompt_buf);
        free_gen_job(job);
        stats.http_status = 400;
        snprintf(stats.finish_reason, sizeof(stats.finish_reason), "error");
        send_oai_error(sock, 400, "invalid_request_error", "prompt encoded to 0 tokens");
        goto fail_report;
    }

    uint32_t max_ctx = velri_session_max_ctx(srv->slots[0].sess);
    if (prompt_tok_count > (size_t)max_ctx) {
        oai_buf_free(&prompt_buf);
        free_gen_job(job);
        stats.http_status = 400;
        snprintf(stats.finish_reason, sizeof(stats.finish_reason), "error");
        char emsg[128];
        snprintf(emsg, sizeof(emsg), "prompt length (%zu) exceeds context window (%u)",
                 prompt_tok_count, max_ctx);
        send_oai_error(sock, 400, "invalid_request_error", emsg);
        goto fail_report;
    }

    job->prompt_ids = (int32_t *)malloc(prompt_tok_count * sizeof(int32_t));
    if (!job->prompt_ids) {
        oai_buf_free(&prompt_buf);
        free_gen_job(job);
        stats.http_status = 500;
        snprintf(stats.finish_reason, sizeof(stats.finish_reason), "error");
        send_oai_error(sock, 500, "server_error", "out of memory");
        goto fail_report;
    }
    trc = velri_tokenizer_encode(srv->tok, prompt_buf.data ? prompt_buf.data : "", prompt_buf.len,
                                 add_bos, job->prompt_ids, prompt_tok_count, &prompt_tok_count);
    oai_buf_free(&prompt_buf);
    if (trc != VELRI_RC_OK) {
        free_gen_job(job);
        stats.http_status = 500;
        snprintf(stats.finish_reason, sizeof(stats.finish_reason), "error");
        send_oai_error(sock, 500, "server_error", "tokenization failed");
        goto fail_report;
    }
    job->prompt_tok_count = prompt_tok_count;

    /* Hand off socket ownership from HTTP worker to `gen_queue` without blocking. */
    oai_mutex_lock(srv->gen_mtx);
    if (atomic_load_explicit(&srv->stopping, memory_order_acquire)) {
        oai_mutex_unlock(srv->gen_mtx);
        free_gen_job(job);
        stats.http_status = 503;
        snprintf(stats.finish_reason, sizeof(stats.finish_reason), "cancelled");
        send_oai_error(sock, 503, "server_error", "server shutting down");
        goto fail_report;
    }
    if (srv->gen_count >= srv->gen_cap) {
        oai_mutex_unlock(srv->gen_mtx);
        free_gen_job(job);
        stats.http_status = 429;
        snprintf(stats.finish_reason, sizeof(stats.finish_reason), "error");
        send_oai_error(sock, 429, "rate_limit_error", "generation queue full");
        goto fail_report;
    }
    oai_mutex_lock(srv->sock_mtx);
    srv->active_http_socks[http_wid] = OAI_INVALID_SOCKET;
    oai_mutex_unlock(srv->sock_mtx);

    srv->gen_queue[srv->gen_tail] = job;
    srv->gen_tail = (srv->gen_tail + 1U) % srv->gen_cap;
    srv->gen_count++;
    oai_cond_signal(srv->gen_cv);
    oai_mutex_unlock(srv->gen_mtx);
    return true;

fail_report:
    stats.total_ms = (double)(oai_monotonic_ns() - t_req_start) * 1e-6;
    if (srv->on_request) {
        srv->on_request(srv->on_request_ctx, &stats);
    }
    return false;
}

/* ---- HTTP Router ---- */

static void handle_client_socket(velri_oai_server *srv, uint32_t http_wid, oai_socket sock) {
    oai_net_configure_client(sock, OAI_RECV_TIMEOUT_MS);
    oai_mutex_lock(srv->sock_mtx);
    srv->active_http_socks[http_wid] = sock;
    bool stopping = atomic_load_explicit(&srv->stopping, memory_order_acquire);
    oai_mutex_unlock(srv->sock_mtx);
    if (stopping) {
        oai_mutex_lock(srv->sock_mtx);
        srv->active_http_socks[http_wid] = OAI_INVALID_SOCKET;
        oai_mutex_unlock(srv->sock_mtx);
        oai_net_shutdown_close(sock);
        return;
    }

    oai_http_request hreq;
    int read_st = read_http_request(sock, &hreq);
    bool handed_off = false;
    if (read_st == 0) {
        goto done;
    }
    if (read_st != 200) {
        send_oai_error(sock, read_st, "invalid_request_error",
                       read_st == 413 ? "request body too large" : "malformed HTTP request");
        goto done;
    }

    if (strcmp(hreq.method, "OPTIONS") == 0) {
        (void)send_http_response(sock, 204, "text/plain", "", 0U);
    } else if (strcmp(hreq.method, "GET") == 0 && strcmp(hreq.path, "/health") == 0) {
        oai_buf b;
        oai_buf_init(&b);
        (void)oai_buf_append_cstr(&b, "{\"status\":\"ok\",\"model\":");
        (void)oai_buf_append_json_str(&b, srv->model_id, strlen(srv->model_id));
        (void)oai_buf_append_cstr(&b, "}");
        (void)send_http_response(sock, 200, "application/json; charset=utf-8",
                                 b.data ? b.data : "{}", b.len);
        oai_buf_free(&b);
    } else if (strcmp(hreq.method, "GET") == 0 &&
               (strcmp(hreq.path, "/v1/models") == 0 || strcmp(hreq.path, "/models") == 0)) {
        oai_buf b;
        oai_buf_init(&b);
        (void)oai_buf_append_cstr(&b, "{\"object\":\"list\",\"data\":[{\"id\":");
        (void)oai_buf_append_json_str(&b, srv->model_id, strlen(srv->model_id));
        (void)oai_buf_appendf(&b, ",\"object\":\"model\",\"created\":%" PRId64
                                  ",\"owned_by\":\"velri\"}]}",
                              srv->created_ts);
        (void)send_http_response(sock, 200, "application/json; charset=utf-8",
                                 b.data ? b.data : "{}", b.len);
        oai_buf_free(&b);
    } else if (strcmp(hreq.method, "GET") == 0 &&
               strncmp(hreq.path, "/v1/models/", 11U) == 0) {
        const char *req_id = hreq.path + 11U;
        if (strcmp(req_id, srv->model_id) == 0) {
            oai_buf b;
            oai_buf_init(&b);
            (void)oai_buf_append_cstr(&b, "{\"id\":");
            (void)oai_buf_append_json_str(&b, srv->model_id, strlen(srv->model_id));
            (void)oai_buf_appendf(&b, ",\"object\":\"model\",\"created\":%" PRId64
                                      ",\"owned_by\":\"velri\"}",
                                  srv->created_ts);
            (void)send_http_response(sock, 200, "application/json; charset=utf-8",
                                     b.data ? b.data : "{}", b.len);
            oai_buf_free(&b);
        } else {
            send_oai_error(sock, 404, "invalid_request_error", "model not found");
        }
    } else if (strcmp(hreq.method, "POST") == 0 &&
               (strcmp(hreq.path, "/v1/chat/completions") == 0 ||
                strcmp(hreq.path, "/chat/completions") == 0)) {
        uint64_t rid = atomic_fetch_add_explicit(&srv->next_req_id, 1ULL, memory_order_relaxed) + 1ULL;
        handed_off = enqueue_generation_request(srv, http_wid, sock, true, &hreq, rid);
    } else if (strcmp(hreq.method, "POST") == 0 &&
               (strcmp(hreq.path, "/v1/completions") == 0 ||
                strcmp(hreq.path, "/completions") == 0)) {
        uint64_t rid = atomic_fetch_add_explicit(&srv->next_req_id, 1ULL, memory_order_relaxed) + 1ULL;
        handed_off = enqueue_generation_request(srv, http_wid, sock, false, &hreq, rid);
    } else if (strcmp(hreq.path, "/v1/chat/completions") == 0 ||
               strcmp(hreq.path, "/v1/completions") == 0 ||
               strcmp(hreq.path, "/v1/models") == 0 || strcmp(hreq.path, "/health") == 0) {
        send_oai_error(sock, 405, "invalid_request_error", "method not allowed");
    } else {
        send_oai_error(sock, 404, "invalid_request_error", "endpoint not found");
    }

done:
    oai_buf_free(&hreq.body);
    if (!handed_off) {
        oai_mutex_lock(srv->sock_mtx);
        srv->active_http_socks[http_wid] = OAI_INVALID_SOCKET;
        oai_mutex_unlock(srv->sock_mtx);
        oai_net_shutdown_close(sock);
    }
}

/* ---- Accept, HTTP & Dedicated Generation Worker Threads ---- */

static void http_worker_thread_main(void *raw) {
    oai_worker_arg *arg = (oai_worker_arg *)raw;
    velri_oai_server *srv = arg->srv;
    uint32_t wid = arg->idx;
    for (;;) {
        oai_mutex_lock(srv->q_mtx);
        while (srv->q_count == 0U && !atomic_load_explicit(&srv->stopping, memory_order_acquire)) {
            oai_cond_wait(srv->q_cv, srv->q_mtx);
        }
        if (srv->q_count == 0U) {
            oai_mutex_unlock(srv->q_mtx);
            break;
        }
        oai_socket cs = srv->conn_queue[srv->q_head];
        srv->q_head = (srv->q_head + 1U) % srv->q_cap;
        srv->q_count--;
        oai_mutex_unlock(srv->q_mtx);

        handle_client_socket(srv, wid, cs);
    }
}

static void gen_worker_thread_main(void *raw) {
    oai_worker_arg *arg = (oai_worker_arg *)raw;
    velri_oai_server *srv = arg->srv;
    uint32_t slot_idx = arg->idx;
    for (;;) {
        oai_mutex_lock(srv->gen_mtx);
        while (srv->gen_count == 0U &&
               !atomic_load_explicit(&srv->stopping, memory_order_acquire)) {
            oai_cond_wait(srv->gen_cv, srv->gen_mtx);
        }
        if (srv->gen_count == 0U || atomic_load_explicit(&srv->stopping, memory_order_acquire)) {
            oai_mutex_unlock(srv->gen_mtx);
            break;
        }
        oai_gen_job *job = srv->gen_queue[srv->gen_head];
        srv->gen_head = (srv->gen_head + 1U) % srv->gen_cap;
        srv->gen_count--;
        oai_mutex_unlock(srv->gen_mtx);

        run_generation_job(srv, slot_idx, job);
        oai_net_shutdown_close(job->sock);
        free_gen_job(job);
    }
}

static void accept_thread_main(void *raw) {
    velri_oai_server *srv = (velri_oai_server *)raw;
    while (!atomic_load_explicit(&srv->stopping, memory_order_acquire)) {
        oai_socket cs = OAI_INVALID_SOCKET;
        int rc = oai_net_accept_poll(srv->listen_sock, 50, &cs);
        if (rc == 0) continue;
        if (rc < 0) break;

        oai_mutex_lock(srv->q_mtx);
        if (srv->q_count >= srv->q_cap ||
            atomic_load_explicit(&srv->stopping, memory_order_acquire)) {
            oai_mutex_unlock(srv->q_mtx);
            send_oai_error(cs, 429, "rate_limit_error", "server request queue full");
            oai_net_shutdown_close(cs);
            continue;
        }
        srv->conn_queue[srv->q_tail] = cs;
        srv->q_tail = (srv->q_tail + 1U) % srv->q_cap;
        srv->q_count++;
        oai_cond_signal(srv->q_cv);
        oai_mutex_unlock(srv->q_mtx);
    }
}

/* ---- Public Lifecycle API ---- */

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

    uint32_t conc = (cfg && cfg->max_concurrent_requests > 0U) ? cfg->max_concurrent_requests : 1U;
    if (conc > OAI_MAX_CONCURRENCY) conc = OAI_MAX_CONCURRENCY;

    velri_oai_server *srv = (velri_oai_server *)calloc(1U, sizeof(*srv));
    if (!srv) return VELRI_RC_ERR_NOMEM;

    srv->prog = prog;
    srv->tok = tok;
    if (velri_program_default_sampling(prog, &srv->default_sampling) != VELRI_RC_OK) {
        srv->default_sampling.temperature = 0.0f;
        srv->default_sampling.top_p = 1.0f;
    }
    snprintf(srv->host, sizeof(srv->host), "%s",
             (cfg && cfg->host && cfg->host[0]) ? cfg->host : "127.0.0.1");
    srv->requested_port = cfg ? cfg->port : 8080U;
    srv->concurrency = conc;
    snprintf(srv->model_id, sizeof(srv->model_id), "%s",
             (cfg && cfg->model_id && cfg->model_id[0]) ? cfg->model_id : "velri-model");
    srv->created_ts = oai_unix_time_sec();
    srv->on_request = cfg ? cfg->on_request : nullptr;
    srv->on_request_ctx = cfg ? cfg->on_request_ctx : nullptr;
    srv->listen_sock = OAI_INVALID_SOCKET;
    atomic_init(&srv->running, false);
    atomic_init(&srv->stopping, false);
    atomic_init(&srv->next_req_id, 0ULL);
    atomic_init(&srv->rng_nonce, 0ULL);

    srv->q_cap = (conc * 4U > 16U) ? (conc * 4U) : 16U;
    srv->gen_cap = srv->q_cap;
    srv->num_http_workers = conc + 4U;

    srv->conn_queue = (oai_socket *)malloc((size_t)srv->q_cap * sizeof(oai_socket));
    srv->gen_queue = (oai_gen_job **)calloc((size_t)srv->gen_cap, sizeof(oai_gen_job *));
    srv->slots = (oai_session_slot *)calloc((size_t)conc, sizeof(*srv->slots));
    srv->active_http_socks = (oai_socket *)malloc((size_t)srv->num_http_workers * sizeof(oai_socket));
    srv->http_workers = (oai_thread **)calloc((size_t)srv->num_http_workers, sizeof(oai_thread *));
    srv->http_args = (oai_worker_arg *)calloc((size_t)srv->num_http_workers, sizeof(oai_worker_arg));
    srv->gen_workers = (oai_thread **)calloc((size_t)conc, sizeof(oai_thread *));
    srv->gen_args = (oai_worker_arg *)calloc((size_t)conc, sizeof(oai_worker_arg));
    if (!srv->conn_queue || !srv->gen_queue || !srv->slots || !srv->active_http_socks ||
        !srv->http_workers || !srv->http_args || !srv->gen_workers || !srv->gen_args ||
        !oai_mutex_create(&srv->slot_mtx) || !oai_mutex_create(&srv->gen_mtx) ||
        !oai_cond_create(&srv->gen_cv) || !oai_mutex_create(&srv->q_mtx) ||
        !oai_cond_create(&srv->q_cv) || !oai_mutex_create(&srv->sock_mtx)) {
        velri_oai_server_destroy(srv);
        if (err_msg && err_cap > 0U) snprintf(err_msg, err_cap, "oai: out of memory");
        return VELRI_RC_ERR_NOMEM;
    }

    for (uint32_t i = 0U; i < srv->num_http_workers; ++i) {
        srv->active_http_socks[i] = OAI_INVALID_SOCKET;
        srv->http_args[i] = (oai_worker_arg){.srv = srv, .idx = i};
    }
    for (uint32_t i = 0U; i < conc; ++i) {
        srv->slots[i].active_sock = OAI_INVALID_SOCKET;
        srv->gen_args[i] = (oai_worker_arg){.srv = srv, .idx = i};
        velri_rc rc = velri_session_create(prog, nullptr, &srv->slots[i].sess);
        if (rc == VELRI_RC_OK) rc = velri_cancel_create(&srv->slots[i].cancel);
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

    atomic_store_explicit(&srv->running, true, memory_order_release);
    for (uint32_t i = 0U; i < srv->concurrency; ++i) {
        if (!oai_thread_spawn(&srv->gen_workers[i], gen_worker_thread_main, &srv->gen_args[i])) {
            if (err_msg && err_cap > 0U) snprintf(err_msg, err_cap, "oai: failed spawning gen worker");
            velri_oai_server_stop(srv);
            return VELRI_RC_ERR_EXEC;
        }
    }
    for (uint32_t i = 0U; i < srv->num_http_workers; ++i) {
        if (!oai_thread_spawn(&srv->http_workers[i], http_worker_thread_main, &srv->http_args[i])) {
            if (err_msg && err_cap > 0U) snprintf(err_msg, err_cap, "oai: failed spawning http worker");
            velri_oai_server_stop(srv);
            return VELRI_RC_ERR_EXEC;
        }
    }
    if (!oai_thread_spawn(&srv->accept_thread, accept_thread_main, srv)) {
        if (err_msg && err_cap > 0U) snprintf(err_msg, err_cap, "oai: failed spawning accept loop");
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

    /* Set stopping + cancel in-flight generation slots atomically under `slot_mtx` so a gen
     * worker cannot race and wipe the trigger with `velri_cancel_reset`. */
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

    /* Unblock any HTTP worker waiting in `recv()` on an idle client socket immediately. */
    if (srv->sock_mtx && srv->active_http_socks) {
        oai_mutex_lock(srv->sock_mtx);
        for (uint32_t i = 0U; i < srv->num_http_workers; ++i) {
            if (srv->active_http_socks[i] != OAI_INVALID_SOCKET) {
                oai_net_shutdown(srv->active_http_socks[i]);
            }
        }
        oai_mutex_unlock(srv->sock_mtx);
    }

    if (srv->q_mtx && srv->q_cv) {
        oai_mutex_lock(srv->q_mtx);
        oai_cond_broadcast(srv->q_cv);
        oai_mutex_unlock(srv->q_mtx);
    }
    if (srv->gen_mtx && srv->gen_cv) {
        oai_mutex_lock(srv->gen_mtx);
        oai_cond_broadcast(srv->gen_cv);
        oai_mutex_unlock(srv->gen_mtx);
    }

    if (srv->accept_thread) {
        oai_thread_join(srv->accept_thread);
        srv->accept_thread = nullptr;
    }
    if (srv->listen_sock != OAI_INVALID_SOCKET) {
        oai_net_shutdown_close(srv->listen_sock);
        srv->listen_sock = OAI_INVALID_SOCKET;
    }

    /* Drain any queued unserved sockets before joining HTTP workers. */
    if (srv->q_mtx && srv->q_cv) {
        oai_mutex_lock(srv->q_mtx);
        while (srv->q_count > 0U) {
            oai_socket cs = srv->conn_queue[srv->q_head];
            srv->q_head = (srv->q_head + 1U) % srv->q_cap;
            srv->q_count--;
            oai_net_shutdown_close(cs);
        }
        oai_cond_broadcast(srv->q_cv);
        oai_mutex_unlock(srv->q_mtx);
    }
    if (srv->http_workers) {
        for (uint32_t i = 0U; i < srv->num_http_workers; ++i) {
            if (srv->http_workers[i]) {
                oai_thread_join(srv->http_workers[i]);
                srv->http_workers[i] = nullptr;
            }
        }
    }

    /* All HTTP workers exited; drain pending generation jobs and join generation workers. */
    if (srv->gen_mtx && srv->gen_cv) {
        oai_mutex_lock(srv->gen_mtx);
        while (srv->gen_count > 0U) {
            oai_gen_job *job = srv->gen_queue[srv->gen_head];
            srv->gen_head = (srv->gen_head + 1U) % srv->gen_cap;
            srv->gen_count--;
            if (job) {
                oai_net_shutdown_close(job->sock);
                free_gen_job(job);
            }
        }
        oai_cond_broadcast(srv->gen_cv);
        oai_mutex_unlock(srv->gen_mtx);
    }
    if (srv->gen_workers) {
        for (uint32_t i = 0U; i < srv->concurrency; ++i) {
            if (srv->gen_workers[i]) {
                oai_thread_join(srv->gen_workers[i]);
                srv->gen_workers[i] = nullptr;
            }
        }
    }
}

void velri_oai_server_destroy(velri_oai_server *srv) {
    if (!srv) return;
    velri_oai_server_stop(srv);
    if (srv->slots) {
        for (uint32_t i = 0U; i < srv->concurrency; ++i) {
            if (srv->slots[i].sess) (void)velri_session_destroy(srv->slots[i].sess);
            if (srv->slots[i].cancel) velri_cancel_destroy(srv->slots[i].cancel);
        }
        free(srv->slots);
    }
    free(srv->gen_workers);
    free(srv->gen_args);
    free(srv->http_workers);
    free(srv->http_args);
    free(srv->active_http_socks);
    free(srv->gen_queue);
    free(srv->conn_queue);
    oai_mutex_destroy(srv->sock_mtx);
    oai_mutex_destroy(srv->slot_mtx);
    oai_cond_destroy(srv->gen_cv);
    oai_mutex_destroy(srv->gen_mtx);
    oai_cond_destroy(srv->q_cv);
    oai_mutex_destroy(srv->q_mtx);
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
