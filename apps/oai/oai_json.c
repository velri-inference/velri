#include "oai_internal.h"

#include <velri/json.h>

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- Growable Byte Buffer ---- */

void oai_buf_init(oai_buf *b) {
    b->data = nullptr;
    b->len = 0U;
    b->cap = 0U;
}

void oai_buf_free(oai_buf *b) {
    if (!b) return;
    free(b->data);
    b->data = nullptr;
    b->len = 0U;
    b->cap = 0U;
}

void oai_buf_clear(oai_buf *b) {
    if (!b) return;
    b->len = 0U;
    if (b->data) b->data[0] = '\0';
}

bool oai_buf_reserve(oai_buf *b, size_t extra) {
    if (extra > SIZE_MAX - b->len - 1U) {
        return false;
    }
    size_t need = b->len + extra + 1U;
    if (need <= b->cap) {
        return true;
    }
    size_t nc = b->cap ? b->cap * 2U : 256U;
    while (nc < need) {
        if (nc > SIZE_MAX / 2U) {
            nc = need;
            break;
        }
        nc *= 2U;
    }
    char *nd = (char *)realloc(b->data, nc);
    if (!nd) {
        return false;
    }
    b->data = nd;
    b->cap = nc;
    return true;
}

bool oai_buf_append(oai_buf *b, const char *s, size_t n) {
    if (n == 0U) {
        if (!b->data && !oai_buf_reserve(b, 0U)) return false;
        if (b->data) b->data[b->len] = '\0';
        return true;
    }
    if (!s || !oai_buf_reserve(b, n)) {
        return false;
    }
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
    return true;
}

bool oai_buf_append_cstr(oai_buf *b, const char *s) {
    return oai_buf_append(b, s, s ? strlen(s) : 0U);
}

bool oai_buf_appendf(oai_buf *b, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    va_list ap2;
    va_copy(ap2, ap);
    int need = vsnprintf(nullptr, 0U, fmt, ap);
    va_end(ap);
    if (need < 0) {
        va_end(ap2);
        return false;
    }
    size_t un = (size_t)need;
    if (!oai_buf_reserve(b, un)) {
        va_end(ap2);
        return false;
    }
    (void)vsnprintf(b->data + b->len, un + 1U, fmt, ap2);
    va_end(ap2);
    b->len += un;
    return true;
}

static bool oai_buf_json_sink(void *ctx, const char *data, size_t len) {
    return oai_buf_append((oai_buf *)ctx, data, len);
}

bool oai_buf_append_json_str(oai_buf *b, const char *s, size_t n) {
    return b && velri_json_write_str(s, n, oai_buf_json_sink, b);
}

/* ---- Trust-Annotated Byte Buffer ---- */

void oai_tbuf_init(oai_tbuf *tb) {
    oai_buf_init(&tb->text);
    tb->spans = nullptr;
    tb->num_spans = 0U;
    tb->cap_spans = 0U;
}

void oai_tbuf_free(oai_tbuf *tb) {
    if (!tb) return;
    oai_buf_free(&tb->text);
    free(tb->spans);
    tb->spans = nullptr;
    tb->num_spans = 0U;
    tb->cap_spans = 0U;
}

void oai_tbuf_clear(oai_tbuf *tb) {
    if (!tb) return;
    oai_buf_clear(&tb->text);
    tb->num_spans = 0U;
}

bool oai_tbuf_append(oai_tbuf *tb, const char *s, size_t n, bool trusted) {
    if (!tb) return false;
    if (n == 0U) {
        return oai_buf_append(&tb->text, "", 0U);
    }
    if (!oai_buf_append(&tb->text, s, n)) return false;
    if (tb->num_spans > 0U && tb->spans[tb->num_spans - 1U].trusted == trusted) {
        tb->spans[tb->num_spans - 1U].len += n;
        return true;
    }
    if (tb->num_spans == tb->cap_spans) {
        size_t nc = tb->cap_spans ? tb->cap_spans * 2U : 16U;
        oai_trust_span *ns = (oai_trust_span *)realloc(tb->spans, nc * sizeof(*ns));
        if (!ns) {
            tb->text.len -= n;
            tb->text.data[tb->text.len] = '\0';
            return false;
        }
        tb->spans = ns;
        tb->cap_spans = nc;
    }
    tb->spans[tb->num_spans++] = (oai_trust_span){.len = n, .trusted = trusted};
    return true;
}

bool oai_tbuf_append_cstr(oai_tbuf *tb, const char *s, bool trusted) {
    return oai_tbuf_append(tb, s, s ? strlen(s) : 0U, trusted);
}

bool oai_tbuf_append_spans(oai_tbuf *tb, const char *s, size_t n, const oai_trust_span *spans,
                           size_t num_spans, bool uniform_trusted) {
    if (!tb) return false;
    if (n == 0U) return oai_buf_append(&tb->text, "", 0U);
    if (!spans || num_spans == 0U) {
        return oai_tbuf_append(tb, s, n, uniform_trusted);
    }
    size_t off = 0U;
    for (size_t i = 0U; i < num_spans && off < n; ++i) {
        size_t take = spans[i].len;
        if (take > n - off) take = n - off;
        if (!oai_tbuf_append(tb, s + off, take, spans[i].trusted)) return false;
        off += take;
    }
    if (off < n) {
        return oai_tbuf_append(tb, s + off, n - off, uniform_trusted);
    }
    return true;
}

typedef struct {
    oai_tbuf *tb;
    bool trusted;
} oai_tbuf_json_ctx;

static bool oai_tbuf_json_sink(void *ctx, const char *data, size_t len) {
    oai_tbuf_json_ctx *jc = (oai_tbuf_json_ctx *)ctx;
    return oai_tbuf_append(jc->tb, data, len, jc->trusted);
}

bool oai_tbuf_append_json_str(oai_tbuf *tb, const char *s, size_t n, bool trusted) {
    if (!tb) return false;
    oai_tbuf_json_ctx jc = {.tb = tb, .trusted = trusted};
    return velri_json_write_str(s, n, oai_tbuf_json_sink, &jc);
}

/* ---- Streaming JSON Helpers (delegating to `<velri/json.h>`) ---- */

static void j_set_err(velri_json_reader *r, const char *msg) {
    if (r->err_msg[0] == '\0') {
        snprintf(r->err_msg, sizeof(r->err_msg), "%s", msg ? msg : "invalid JSON request");
    }
}

static bool j_try_null(velri_json_reader *r) {
    if (velri_json_peek(r) != VELRI_JSON_NULL) return false;
    return velri_json_read_null(r) == VELRI_RC_OK;
}

static bool j_read_str_buf(velri_json_reader *r, oai_buf *out) {
    velri_json_str s;
    if (velri_json_read_string(r, &s) != VELRI_RC_OK) return false;
    if (!out) return true;
    oai_buf_clear(out);
    if (!oai_buf_reserve(out, s.len)) {
        j_set_err(r, "out of memory");
        return false;
    }
    size_t dlen = 0U;
    if (velri_json_str_decode(s, out->data, out->cap, &dlen) != VELRI_RC_OK) {
        j_set_err(r, "invalid JSON string");
        return false;
    }
    out->len = dlen;
    return true;
}

/* ---- OpenAI Request Parsing ---- */

void oai_gen_request_init(oai_gen_request *req, bool is_chat,
                          const velri_sampling_params *defaults) {
    memset(req, 0, sizeof(*req));
    req->is_chat = is_chat;
    if (defaults) {
        req->sampling = *defaults;
    } else {
        req->sampling.temperature = 0.0f;
        req->sampling.top_p = 1.0f;
    }
    req->max_tokens = OAI_DEFAULT_MAX_TOKENS;
}

void oai_gen_request_free(oai_gen_request *req) {
    if (!req) return;
    free(req->prompt);
    for (size_t i = 0U; i < req->num_messages; ++i) {
        free(req->messages[i].content);
    }
    free(req->messages);
    memset(req, 0, sizeof(*req));
}

static bool add_stop_str(velri_json_reader *r, oai_gen_request *req, const char *s, size_t n) {
    if (n == 0U) return true;
    if (req->num_stops >= OAI_MAX_CLIENT_STOPS) {
        j_set_err(r, "too many stop sequences (maximum 8)");
        return false;
    }
    if (n >= OAI_MAX_STOP_LEN) {
        j_set_err(r, "stop sequence exceeds maximum length (127 bytes)");
        return false;
    }
    memcpy(req->stops[req->num_stops], s, n);
    req->stops[req->num_stops][n] = '\0';
    req->num_stops++;
    return true;
}

static bool parse_stop_field(velri_json_reader *r, oai_gen_request *req) {
    velri_json_type t = velri_json_peek(r);
    if (t == VELRI_JSON_NULL) return velri_json_read_null(r) == VELRI_RC_OK;
    oai_buf tmp;
    oai_buf_init(&tmp);
    bool ok = false;
    if (t == VELRI_JSON_STRING) {
        ok = j_read_str_buf(r, &tmp) && add_stop_str(r, req, tmp.data ? tmp.data : "", tmp.len);
    } else if (t == VELRI_JSON_ARRAY) {
        velri_json_iter it;
        if (velri_json_begin_array(r, &it) == VELRI_RC_OK) {
            bool more = false;
            velri_rc rc = VELRI_RC_OK;
            ok = true;
            while ((rc = velri_json_next_elem(r, &it, &more)) == VELRI_RC_OK && more) {
                if (!j_read_str_buf(r, &tmp) ||
                    !add_stop_str(r, req, tmp.data ? tmp.data : "", tmp.len)) {
                    ok = false;
                    break;
                }
            }
            if (rc != VELRI_RC_OK) ok = false;
        }
    } else {
        j_set_err(r, "'stop' must be string, array of strings, or null");
    }
    oai_buf_free(&tmp);
    return ok;
}

static bool parse_stream_options(velri_json_reader *r, oai_gen_request *req) {
    if (j_try_null(r)) return true;
    velri_json_iter it;
    if (velri_json_begin_object(r, &it) != VELRI_RC_OK) {
        r->err_msg[0] = '\0';
        j_set_err(r, "'stream_options' must be an object or null");
        return false;
    }
    velri_json_str k;
    bool more = false;
    velri_rc rc = VELRI_RC_OK;
    while ((rc = velri_json_next_member(r, &it, &k, &more)) == VELRI_RC_OK && more) {
        velri_rc vrc = velri_json_str_eq(k, "include_usage")
                           ? velri_json_read_bool(r, &req->include_usage)
                           : velri_json_skip(r);
        if (vrc != VELRI_RC_OK) return false;
    }
    return rc == VELRI_RC_OK;
}

static bool parse_response_format(velri_json_reader *r) {
    if (j_try_null(r)) return true;
    velri_json_iter it;
    if (velri_json_begin_object(r, &it) != VELRI_RC_OK) {
        r->err_msg[0] = '\0';
        j_set_err(r, "'response_format' must be an object or null");
        return false;
    }
    bool is_plain_text = false;
    velri_json_str k;
    bool more = false;
    velri_rc rc = VELRI_RC_OK;
    while ((rc = velri_json_next_member(r, &it, &k, &more)) == VELRI_RC_OK && more) {
        if (velri_json_str_eq(k, "type")) {
            velri_json_str v;
            if (velri_json_read_string(r, &v) != VELRI_RC_OK) return false;
            is_plain_text = velri_json_str_eq(v, "text");
        } else if (velri_json_skip(r) != VELRI_RC_OK) {
            return false;
        }
    }
    if (rc != VELRI_RC_OK || !is_plain_text) {
        j_set_err(r, "unsupported 'response_format' (only type=\"text\" is supported)");
        return false;
    }
    return true;
}

static bool parse_message_content(velri_json_reader *r, oai_buf *out_content) {
    oai_buf_clear(out_content);
    velri_json_type t = velri_json_peek(r);
    if (t == VELRI_JSON_NULL) return velri_json_read_null(r) == VELRI_RC_OK;
    if (t == VELRI_JSON_STRING) return j_read_str_buf(r, out_content);
    if (t != VELRI_JSON_ARRAY) {
        j_set_err(r, "message.content must be string, array, or null");
        return false;
    }
    /* Support OpenAI structured content arrays: [{"type":"text","text":"..."}] */
    velri_json_iter ait;
    if (velri_json_begin_array(r, &ait) != VELRI_RC_OK) return false;
    oai_buf part;
    oai_buf_init(&part);
    bool amore = false;
    velri_rc arc = VELRI_RC_OK;
    while ((arc = velri_json_next_elem(r, &ait, &amore)) == VELRI_RC_OK && amore) {
        velri_json_iter oit;
        if (velri_json_begin_object(r, &oit) != VELRI_RC_OK) {
            oai_buf_free(&part);
            return false;
        }
        velri_json_str k;
        bool omore = false;
        velri_rc orc = VELRI_RC_OK;
        while ((orc = velri_json_next_member(r, &oit, &k, &omore)) == VELRI_RC_OK && omore) {
            if (velri_json_str_eq(k, "text")) {
                if (!j_read_str_buf(r, &part) ||
                    !oai_buf_append(out_content, part.data ? part.data : "", part.len)) {
                    oai_buf_free(&part);
                    return false;
                }
            } else if (velri_json_skip(r) != VELRI_RC_OK) {
                oai_buf_free(&part);
                return false;
            }
        }
        if (orc != VELRI_RC_OK) {
            oai_buf_free(&part);
            return false;
        }
    }
    oai_buf_free(&part);
    return arc == VELRI_RC_OK;
}

static bool parse_messages_array(velri_json_reader *r, oai_gen_request *req) {
    velri_json_iter ait;
    if (velri_json_begin_array(r, &ait) != VELRI_RC_OK) {
        r->err_msg[0] = '\0';
        j_set_err(r, "'messages' must be a JSON array");
        return false;
    }
    oai_buf role_b, content_b;
    oai_buf_init(&role_b);
    oai_buf_init(&content_b);

    bool amore = false;
    velri_rc arc = VELRI_RC_OK;
    while ((arc = velri_json_next_elem(r, &ait, &amore)) == VELRI_RC_OK && amore) {
        velri_json_iter oit;
        if (velri_json_begin_object(r, &oit) != VELRI_RC_OK) {
            r->err_msg[0] = '\0';
            j_set_err(r, "each message must be a JSON object");
            goto fail;
        }
        oai_buf_clear(&role_b);
        oai_buf_clear(&content_b);
        bool has_role = false;
        velri_json_str k;
        bool omore = false;
        velri_rc orc = VELRI_RC_OK;
        while ((orc = velri_json_next_member(r, &oit, &k, &omore)) == VELRI_RC_OK && omore) {
            if (velri_json_str_eq(k, "role")) {
                if (!j_read_str_buf(r, &role_b)) goto fail;
                has_role = true;
            } else if (velri_json_str_eq(k, "content")) {
                if (!parse_message_content(r, &content_b)) goto fail;
            } else if (velri_json_skip(r) != VELRI_RC_OK) {
                goto fail;
            }
        }
        if (orc != VELRI_RC_OK) goto fail;
        if (!has_role || role_b.len == 0U) {
            j_set_err(r, "message missing required 'role'");
            goto fail;
        }
        if (req->num_messages == req->cap_messages) {
            size_t nc = req->cap_messages ? req->cap_messages * 2U : 8U;
            oai_chat_message *nm =
                (oai_chat_message *)realloc(req->messages, nc * sizeof(*req->messages));
            if (!nm) {
                j_set_err(r, "out of memory");
                goto fail;
            }
            req->messages = nm;
            req->cap_messages = nc;
        }
        oai_chat_message *dst = &req->messages[req->num_messages];
        memset(dst, 0, sizeof(*dst));
        snprintf(dst->role, sizeof(dst->role), "%s", role_b.data ? role_b.data : "user");
        dst->content = (char *)malloc(content_b.len + 1U);
        if (!dst->content) {
            j_set_err(r, "out of memory");
            goto fail;
        }
        if (content_b.len > 0U && content_b.data) memcpy(dst->content, content_b.data, content_b.len);
        dst->content[content_b.len] = '\0';
        dst->content_len = content_b.len;
        req->num_messages++;
    }
    if (arc != VELRI_RC_OK) goto fail;
    if (req->num_messages == 0U) {
        j_set_err(r, "'messages' must not be empty");
        goto fail;
    }
    oai_buf_free(&role_b);
    oai_buf_free(&content_b);
    return true;

fail:
    oai_buf_free(&role_b);
    oai_buf_free(&content_b);
    return false;
}

static bool parse_prompt_field(velri_json_reader *r, oai_gen_request *req) {
    velri_json_type t = velri_json_peek(r);
    oai_buf tmp;
    oai_buf_init(&tmp);
    bool ok = false;
    if (t == VELRI_JSON_STRING) {
        ok = j_read_str_buf(r, &tmp);
    } else if (t == VELRI_JSON_ARRAY) {
        velri_json_iter it;
        if (velri_json_begin_array(r, &it) == VELRI_RC_OK) {
            bool more = false;
            if (velri_json_next_elem(r, &it, &more) == VELRI_RC_OK) {
                if (!more) {
                    j_set_err(r, "'prompt' array must not be empty");
                } else if (j_read_str_buf(r, &tmp)) {
                    if (velri_json_next_elem(r, &it, &more) == VELRI_RC_OK) {
                        if (more) {
                            j_set_err(r, "only a single prompt is supported");
                        } else {
                            ok = true;
                        }
                    }
                }
            }
        }
    } else {
        j_set_err(r, "'prompt' must be a string or non-empty string array");
    }
    if (ok) {
        free(req->prompt);
        req->prompt = (char *)malloc(tmp.len + 1U);
        if (!req->prompt) {
            j_set_err(r, "out of memory");
            ok = false;
        } else {
            if (tmp.len > 0U && tmp.data) memcpy(req->prompt, tmp.data, tmp.len);
            req->prompt[tmp.len] = '\0';
            req->prompt_len = tmp.len;
        }
    }
    oai_buf_free(&tmp);
    return ok;
}

static bool j_read_opt_pos_f32(velri_json_reader *r, double hi, float *out, const char *err_msg) {
    if (j_try_null(r)) return true;
    double v = 0.0;
    if (velri_json_read_f64(r, &v) != VELRI_RC_OK || v < 0.0 || v > hi ||
        (v > 0.0 && (float)v == 0.0f)) {
        r->err_msg[0] = '\0';
        j_set_err(r, err_msg);
        return false;
    }
    *out = (float)v;
    return true;
}

static bool j_read_opt_u32(velri_json_reader *r, int64_t lo, int64_t hi, uint32_t *out,
                           const char *err_msg) {
    if (j_try_null(r)) return true;
    int64_t v = 0;
    if (velri_json_read_i64(r, &v) != VELRI_RC_OK || v < lo || v > hi) {
        r->err_msg[0] = '\0';
        j_set_err(r, err_msg);
        return false;
    }
    if (out) *out = (uint32_t)v;
    return true;
}

bool oai_parse_gen_request(const char *json, size_t json_len, bool is_chat,
                           const velri_sampling_params *defaults, oai_gen_request *out_req,
                           char *err_msg, size_t err_cap) {
    if (err_msg && err_cap > 0U) err_msg[0] = '\0';
    oai_gen_request tmp;
    oai_gen_request_init(&tmp, is_chat, defaults);

    velri_json_reader r;
    velri_json_init(&r, json, json_len);
    velri_json_iter it;
    if (velri_json_begin_object(&r, &it) != VELRI_RC_OK) {
        r.err_msg[0] = '\0';
        j_set_err(&r, "request body must be a JSON object");
        goto fail;
    }

    velri_json_str key;
    bool more = false;
    velri_rc rc = VELRI_RC_OK;
    while ((rc = velri_json_next_member(&r, &it, &key, &more)) == VELRI_RC_OK && more) {
        if (velri_json_str_eq(key, "model")) {
            if (!j_try_null(&r)) {
                size_t mlen = 0U;
                if (velri_json_read_string_buf(&r, tmp.model, sizeof(tmp.model), &mlen) !=
                        VELRI_RC_OK ||
                    mlen == 0U) {
                    r.err_msg[0] = '\0';
                    j_set_err(&r, "'model' must be a non-empty string under 256 bytes");
                    goto fail;
                }
                tmp.has_model = true;
            }
        } else if (!is_chat && velri_json_str_eq(key, "prompt")) {
            if (!parse_prompt_field(&r, &tmp)) goto fail;
        } else if (is_chat && velri_json_str_eq(key, "messages")) {
            if (!parse_messages_array(&r, &tmp)) goto fail;
        } else if (velri_json_str_eq(key, "max_tokens") ||
                   velri_json_str_eq(key, "max_completion_tokens")) {
            if (!j_read_opt_u32(&r, 1, 1048576, &tmp.max_tokens,
                                "max_tokens must be integer in 1..1048576")) {
                goto fail;
            }
        } else if (velri_json_str_eq(key, "temperature")) {
            if (!j_read_opt_pos_f32(
                    &r, 100.0, &tmp.sampling.temperature,
                    "temperature must be 0 or representable positive float in 0..100")) {
                goto fail;
            }
        } else if (velri_json_str_eq(key, "top_p")) {
            if (!j_read_opt_pos_f32(&r, 1.0, &tmp.sampling.top_p,
                                    "top_p must be 0 or representable positive float in 0..1")) {
                goto fail;
            }
        } else if (velri_json_str_eq(key, "top_k")) {
            if (!j_read_opt_u32(&r, 0, (int64_t)UINT32_MAX, &tmp.sampling.top_k,
                                "top_k must be non-negative integer")) {
                goto fail;
            }
        } else if (velri_json_str_eq(key, "min_p")) {
            if (!j_read_opt_pos_f32(&r, 1.0, &tmp.sampling.min_p,
                                    "min_p must be 0 or representable positive float in 0..1")) {
                goto fail;
            }
        } else if (velri_json_str_eq(key, "seed")) {
            if (!j_try_null(&r)) {
                int64_t v = 0;
                if (velri_json_read_i64(&r, &v) != VELRI_RC_OK) goto fail;
                tmp.sampling.seed = (uint64_t)v;
                tmp.sampling.reseed = true;
                tmp.has_seed = true;
            }
        } else if (velri_json_str_eq(key, "stream")) {
            if (!j_try_null(&r) && velri_json_read_bool(&r, &tmp.stream) != VELRI_RC_OK) goto fail;
        } else if (velri_json_str_eq(key, "stream_options")) {
            if (!parse_stream_options(&r, &tmp)) goto fail;
        } else if (velri_json_str_eq(key, "stop")) {
            if (!parse_stop_field(&r, &tmp)) goto fail;
        } else if (velri_json_str_eq(key, "n")) {
            if (!j_read_opt_u32(&r, 1, 1, nullptr, "only n=1 is supported")) goto fail;
        } else if (velri_json_str_eq(key, "best_of")) {
            if (!j_read_opt_u32(&r, 1, 1, nullptr, "only best_of=1 is supported")) goto fail;
        } else if (velri_json_str_eq(key, "presence_penalty") ||
                   velri_json_str_eq(key, "frequency_penalty")) {
            const char *pname =
                velri_json_str_eq(key, "presence_penalty") ? "presence_penalty" : "frequency_penalty";
            if (!j_try_null(&r)) {
                double v = 0.0;
                if (velri_json_read_f64(&r, &v) != VELRI_RC_OK) goto fail;
                if (v != 0.0) {
                    char ebuf[128];
                    snprintf(ebuf, sizeof(ebuf), "unsupported non-zero parameter '%s'", pname);
                    j_set_err(&r, ebuf);
                    goto fail;
                }
            }
        } else if (velri_json_str_eq(key, "logprobs")) {
            if (!j_try_null(&r)) {
                velri_json_type lt = velri_json_peek(&r);
                bool bv = false;
                int64_t iv = -1;
                bool ok_noop = (lt == VELRI_JSON_BOOL && velri_json_read_bool(&r, &bv) == VELRI_RC_OK &&
                                !bv) ||
                               (lt == VELRI_JSON_NUMBER &&
                                velri_json_read_i64(&r, &iv) == VELRI_RC_OK && iv == 0);
                if (!ok_noop) {
                    r.err_msg[0] = '\0';
                    j_set_err(&r, "unsupported parameter 'logprobs'");
                    goto fail;
                }
            }
        } else if (velri_json_str_eq(key, "echo")) {
            bool bv = false;
            if (!j_try_null(&r) && (velri_json_read_bool(&r, &bv) != VELRI_RC_OK || bv)) {
                r.err_msg[0] = '\0';
                j_set_err(&r, "unsupported parameter 'echo'");
                goto fail;
            }
        } else if (velri_json_str_eq(key, "response_format")) {
            if (!parse_response_format(&r)) goto fail;
        } else {
            static const char *const k_unsup_keys[] = {
                "tools", "tool_choice", "functions", "function_call",
                "top_logprobs", "logit_bias", "suffix",
            };
            const char *unsup = nullptr;
            for (size_t ui = 0U; ui < sizeof(k_unsup_keys) / sizeof(k_unsup_keys[0]); ++ui) {
                if (velri_json_str_eq(key, k_unsup_keys[ui])) {
                    unsup = k_unsup_keys[ui];
                    break;
                }
            }
            if (unsup) {
                if (!j_try_null(&r)) {
                    char ebuf[128];
                    snprintf(ebuf, sizeof(ebuf), "unsupported parameter '%s'", unsup);
                    j_set_err(&r, ebuf);
                    goto fail;
                }
            } else if (velri_json_skip(&r) != VELRI_RC_OK) {
                goto fail;
            }
        }
    }
    if (rc != VELRI_RC_OK) goto fail;

    if (velri_json_finish(&r) != VELRI_RC_OK) {
        goto fail;
    }
    if (is_chat ? (tmp.num_messages == 0U) : !tmp.prompt) {
        j_set_err(&r, is_chat ? "missing required field 'messages'"
                              : "missing required field 'prompt'");
        goto fail;
    }

    *out_req = tmp;
    return true;

fail:
    oai_gen_request_free(&tmp);
    if (err_msg && err_cap > 0U) {
        snprintf(err_msg, err_cap, "%s", r.err_msg[0] ? r.err_msg : "invalid JSON request");
    }
    return false;
}
