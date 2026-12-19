#include "oai_internal.h"

#include <velri/velri.h>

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

/* ---- Streaming JSON Helpers (delegating to `<velri/velri.h>`) ---- */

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
        free(req->messages[i].name);
        free(req->messages[i].tool_call_id);
        free(req->messages[i].reasoning_content);
        free(req->messages[i].tool_calls_json);
    }
    free(req->messages);
    free(req->tools_json);
    free(req->tool_choice_json);
    free(req->chat_template_kwargs_json);
    memset(req, 0, sizeof(*req));
}

static char *oai_dup_slice(const char *s, size_t n) {
    char *p = (char *)malloc(n + 1U);
    if (!p) return nullptr;
    if (n > 0U && s) memcpy(p, s, n);
    p[n] = '\0';
    return p;
}

static bool oai_role_valid(const char *role, size_t len) {
    return (len == 6U && memcmp(role, "system", 6U) == 0) ||
           (len == 9U && memcmp(role, "developer", 9U) == 0) ||
           (len == 4U && memcmp(role, "user", 4U) == 0) ||
           (len == 9U && memcmp(role, "assistant", 9U) == 0) ||
           (len == 4U && memcmp(role, "tool", 4U) == 0);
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

static bool parse_message_content(velri_json_reader *r, oai_buf *out_content,
                                  bool *out_has_content, bool *out_is_null) {
    oai_buf_clear(out_content);
    *out_has_content = false;
    *out_is_null = false;
    velri_json_type t = velri_json_peek(r);
    if (t == VELRI_JSON_NULL) {
        if (velri_json_read_null(r) != VELRI_RC_OK) return false;
        *out_is_null = true;
        return true;
    }
    if (t == VELRI_JSON_STRING) {
        if (!j_read_str_buf(r, out_content)) return false;
        *out_has_content = true;
        return true;
    }
    if (t != VELRI_JSON_ARRAY) {
        j_set_err(r, "message.content must be string, array, or null");
        return false;
    }
    /* Support OpenAI structured content arrays: strictly [{"type":"text","text":"..."}].
     * Any non-text part type (image_url, input_audio, file, etc.) MUST return 400 (no silent drop). */
    velri_json_iter ait;
    if (velri_json_begin_array(r, &ait) != VELRI_RC_OK) return false;
    oai_buf part_text, part_type;
    oai_buf_init(&part_text);
    oai_buf_init(&part_type);
    bool amore = false;
    velri_rc arc = VELRI_RC_OK;
    while ((arc = velri_json_next_elem(r, &ait, &amore)) == VELRI_RC_OK && amore) {
        velri_json_iter oit;
        if (velri_json_begin_object(r, &oit) != VELRI_RC_OK) {
            r->err_msg[0] = '\0';
            j_set_err(r, "each content part must be a JSON object");
            goto part_fail;
        }
        oai_buf_clear(&part_text);
        oai_buf_clear(&part_type);
        bool has_type = false;
        bool has_text = false;
        velri_json_str k;
        bool omore = false;
        velri_rc orc = VELRI_RC_OK;
        while ((orc = velri_json_next_member(r, &oit, &k, &omore)) == VELRI_RC_OK && omore) {
            if (velri_json_str_eq(k, "type")) {
                if (!j_read_str_buf(r, &part_type)) {
                    r->err_msg[0] = '\0';
                    j_set_err(r, "content part 'type' must be a string");
                    goto part_fail;
                }
                has_type = true;
            } else if (velri_json_str_eq(k, "text")) {
                if (!j_read_str_buf(r, &part_text)) {
                    r->err_msg[0] = '\0';
                    j_set_err(r, "content part 'text' must be a string");
                    goto part_fail;
                }
                has_text = true;
            } else if (velri_json_skip(r) != VELRI_RC_OK) {
                goto part_fail;
            }
        }
        if (orc != VELRI_RC_OK) goto part_fail;
        if (!has_type || part_type.len != 4U || memcmp(part_type.data, "text", 4U) != 0) {
            j_set_err(r, "unsupported content part type (only 'text' is supported)");
            goto part_fail;
        }
        if (!has_text) {
            j_set_err(r, "text content part missing required 'text' string");
            goto part_fail;
        }
        if (!oai_buf_append(out_content, part_text.data ? part_text.data : "", part_text.len)) {
            j_set_err(r, "out of memory");
            goto part_fail;
        }
    }
    oai_buf_free(&part_text);
    oai_buf_free(&part_type);
    if (arc != VELRI_RC_OK) return false;
    *out_has_content = true;
    return true;

part_fail:
    oai_buf_free(&part_text);
    oai_buf_free(&part_type);
    return false;
}

static bool json_str_is_valid_object(const char *s, size_t n) {
    velri_json_reader tr;
    velri_json_init(&tr, s, n);
    if (velri_json_peek(&tr) != VELRI_JSON_OBJECT) return false;
    return velri_json_skip(&tr) == VELRI_RC_OK && velri_json_finish(&tr) == VELRI_RC_OK;
}

static bool parse_message_tool_calls(velri_json_reader *r, oai_buf *out_json, bool *out_present) {
    oai_buf_clear(out_json);
    *out_present = false;
    if (j_try_null(r)) return true;

    velri_json_iter ait;
    if (velri_json_begin_array(r, &ait) != VELRI_RC_OK) {
        r->err_msg[0] = '\0';
        j_set_err(r, "message.tool_calls must be a JSON array or null");
        return false;
    }
    if (!oai_buf_append_cstr(out_json, "[")) {
        j_set_err(r, "out of memory");
        return false;
    }

    oai_buf id_b, type_b, fn_name_b, fn_args_b;
    oai_buf_init(&id_b);
    oai_buf_init(&type_b);
    oai_buf_init(&fn_name_b);
    oai_buf_init(&fn_args_b);

    size_t idx = 0U;
    bool amore = false;
    velri_rc arc = VELRI_RC_OK;
    while ((arc = velri_json_next_elem(r, &ait, &amore)) == VELRI_RC_OK && amore) {
        velri_json_iter oit;
        if (velri_json_begin_object(r, &oit) != VELRI_RC_OK) {
            r->err_msg[0] = '\0';
            j_set_err(r, "each element of tool_calls must be a JSON object");
            goto tc_fail;
        }
        oai_buf_clear(&id_b);
        oai_buf_clear(&type_b);
        oai_buf_clear(&fn_name_b);
        oai_buf_clear(&fn_args_b);
        bool has_id = false, has_type = false, has_fn = false, has_name = false, has_args = false;
        bool args_is_raw_json = false;

        velri_json_str k;
        bool omore = false;
        velri_rc orc = VELRI_RC_OK;
        while ((orc = velri_json_next_member(r, &oit, &k, &omore)) == VELRI_RC_OK && omore) {
            if (velri_json_str_eq(k, "id")) {
                if (!j_try_null(r)) {
                    if (!j_read_str_buf(r, &id_b)) goto tc_fail;
                    has_id = true;
                }
            } else if (velri_json_str_eq(k, "type")) {
                if (!j_read_str_buf(r, &type_b)) goto tc_fail;
                if (type_b.len != 8U || memcmp(type_b.data, "function", 8U) != 0) {
                    j_set_err(r, "tool_call.type must be 'function'");
                    goto tc_fail;
                }
                has_type = true;
            } else if (velri_json_str_eq(k, "function")) {
                velri_json_iter fit;
                if (velri_json_begin_object(r, &fit) != VELRI_RC_OK) {
                    r->err_msg[0] = '\0';
                    j_set_err(r, "tool_call.function must be a JSON object");
                    goto tc_fail;
                }
                has_fn = true;
                velri_json_str fk;
                bool fmore = false;
                velri_rc frc = VELRI_RC_OK;
                while ((frc = velri_json_next_member(r, &fit, &fk, &fmore)) == VELRI_RC_OK &&
                       fmore) {
                    if (velri_json_str_eq(fk, "name")) {
                        if (!j_read_str_buf(r, &fn_name_b) || fn_name_b.len == 0U) {
                            r->err_msg[0] = '\0';
                            j_set_err(r, "tool_call.function.name must be a non-empty string");
                            goto tc_fail;
                        }
                        has_name = true;
                    } else if (velri_json_str_eq(fk, "arguments")) {
                        velri_json_type at = velri_json_peek(r);
                        if (at == VELRI_JSON_STRING) {
                            if (!j_read_str_buf(r, &fn_args_b)) goto tc_fail;
                            args_is_raw_json =
                                json_str_is_valid_object(fn_args_b.data ? fn_args_b.data : "",
                                                         fn_args_b.len);
                            has_args = true;
                        } else if (at == VELRI_JSON_OBJECT) {
                            size_t a0 = r->pos;
                            if (velri_json_skip(r) != VELRI_RC_OK) goto tc_fail;
                            size_t a1 = r->pos;
                            oai_buf_clear(&fn_args_b);
                            if (!oai_buf_append(&fn_args_b, r->data + a0, a1 - a0)) {
                                j_set_err(r, "out of memory");
                                goto tc_fail;
                            }
                            args_is_raw_json = true;
                            has_args = true;
                        } else {
                            j_set_err(r, "tool_call.function.arguments must be a string or object");
                            goto tc_fail;
                        }
                    } else if (velri_json_skip(r) != VELRI_RC_OK) {
                        goto tc_fail;
                    }
                }
                if (frc != VELRI_RC_OK) goto tc_fail;
            } else if (velri_json_skip(r) != VELRI_RC_OK) {
                goto tc_fail;
            }
        }
        if (orc != VELRI_RC_OK) goto tc_fail;
        if (!has_fn || !has_name || !has_args) {
            j_set_err(r, "tool_call missing required function.name or function.arguments");
            goto tc_fail;
        }
        bool ok = true;
        if (idx > 0U) ok &= oai_buf_append_cstr(out_json, ",");
        ok &= oai_buf_append_cstr(out_json, "{");
        if (has_id) {
            ok &= oai_buf_append_cstr(out_json, "\"id\":");
            ok &= oai_buf_append_json_str(out_json, id_b.data ? id_b.data : "", id_b.len);
            ok &= oai_buf_append_cstr(out_json, ",");
        }
        ok &= oai_buf_append_cstr(out_json, "\"type\":");
        ok &= oai_buf_append_json_str(out_json, has_type ? type_b.data : "function",
                                      has_type ? type_b.len : 8U);
        ok &= oai_buf_append_cstr(out_json, ",\"function\":{\"name\":");
        ok &= oai_buf_append_json_str(out_json, fn_name_b.data, fn_name_b.len);
        ok &= oai_buf_append_cstr(out_json, ",\"arguments\":");
        if (args_is_raw_json) {
            ok &= oai_buf_append(out_json, fn_args_b.data, fn_args_b.len);
        } else {
            ok &= oai_buf_append_json_str(out_json, fn_args_b.data ? fn_args_b.data : "",
                                          fn_args_b.len);
        }
        ok &= oai_buf_append_cstr(out_json, "}}");
        if (!ok) {
            j_set_err(r, "out of memory");
            goto tc_fail;
        }
        idx++;
    }
    if (arc != VELRI_RC_OK) goto tc_fail;
    if (!oai_buf_append_cstr(out_json, "]")) {
        j_set_err(r, "out of memory");
        goto tc_fail;
    }
    oai_buf_free(&id_b);
    oai_buf_free(&type_b);
    oai_buf_free(&fn_name_b);
    oai_buf_free(&fn_args_b);
    *out_present = true;
    return true;

tc_fail:
    oai_buf_free(&id_b);
    oai_buf_free(&type_b);
    oai_buf_free(&fn_name_b);
    oai_buf_free(&fn_args_b);
    return false;
}

static bool parse_messages_array(velri_json_reader *r, oai_gen_request *req) {
    velri_json_iter ait;
    if (velri_json_begin_array(r, &ait) != VELRI_RC_OK) {
        r->err_msg[0] = '\0';
        j_set_err(r, "'messages' must be a JSON array");
        return false;
    }
    oai_buf role_b, content_b, name_b, tcid_b, reason_b, tc_b;
    oai_buf_init(&role_b);
    oai_buf_init(&content_b);
    oai_buf_init(&name_b);
    oai_buf_init(&tcid_b);
    oai_buf_init(&reason_b);
    oai_buf_init(&tc_b);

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
        oai_buf_clear(&name_b);
        oai_buf_clear(&tcid_b);
        oai_buf_clear(&reason_b);
        oai_buf_clear(&tc_b);
        bool has_role = false;
        bool has_content = false, content_is_null = false;
        bool has_name = false, has_tcid = false, has_reason = false, has_tc = false;
        velri_json_str k;
        bool omore = false;
        velri_rc orc = VELRI_RC_OK;
        while ((orc = velri_json_next_member(r, &oit, &k, &omore)) == VELRI_RC_OK && omore) {
            if (velri_json_str_eq(k, "role")) {
                if (!j_read_str_buf(r, &role_b)) goto fail;
                has_role = true;
            } else if (velri_json_str_eq(k, "content")) {
                if (!parse_message_content(r, &content_b, &has_content, &content_is_null)) goto fail;
            } else if (velri_json_str_eq(k, "name")) {
                if (!j_try_null(r)) {
                    if (!j_read_str_buf(r, &name_b)) {
                        r->err_msg[0] = '\0';
                        j_set_err(r, "message.name must be a string or null");
                        goto fail;
                    }
                    has_name = true;
                }
            } else if (velri_json_str_eq(k, "tool_call_id")) {
                if (!j_try_null(r)) {
                    if (!j_read_str_buf(r, &tcid_b)) {
                        r->err_msg[0] = '\0';
                        j_set_err(r, "message.tool_call_id must be a string or null");
                        goto fail;
                    }
                    has_tcid = true;
                }
            } else if (velri_json_str_eq(k, "reasoning_content")) {
                if (!j_try_null(r)) {
                    if (!j_read_str_buf(r, &reason_b)) {
                        r->err_msg[0] = '\0';
                        j_set_err(r, "message.reasoning_content must be a string or null");
                        goto fail;
                    }
                    has_reason = true;
                }
            } else if (velri_json_str_eq(k, "tool_calls")) {
                if (!parse_message_tool_calls(r, &tc_b, &has_tc)) goto fail;
            } else if (velri_json_skip(r) != VELRI_RC_OK) {
                goto fail;
            }
        }
        if (orc != VELRI_RC_OK) goto fail;
        if (!has_role || role_b.len == 0U) {
            j_set_err(r, "message missing required 'role'");
            goto fail;
        }
        if (!oai_role_valid(role_b.data, role_b.len)) {
            j_set_err(r, "invalid message role (must be system, developer, user, assistant, or tool)");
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
        snprintf(dst->role, sizeof(dst->role), "%s", role_b.data);
        dst->has_content = has_content;
        dst->content_is_null = content_is_null;
        if (has_content) {
            dst->content = oai_dup_slice(content_b.data, content_b.len);
            if (!dst->content) {
                j_set_err(r, "out of memory");
                goto fail;
            }
            dst->content_len = content_b.len;
        }
        if (has_name) {
            dst->name = oai_dup_slice(name_b.data, name_b.len);
            if (!dst->name) { j_set_err(r, "out of memory"); goto fail; }
            dst->name_len = name_b.len;
        }
        if (has_tcid) {
            dst->tool_call_id = oai_dup_slice(tcid_b.data, tcid_b.len);
            if (!dst->tool_call_id) { j_set_err(r, "out of memory"); goto fail; }
            dst->tool_call_id_len = tcid_b.len;
        }
        if (has_reason) {
            dst->reasoning_content = oai_dup_slice(reason_b.data, reason_b.len);
            if (!dst->reasoning_content) { j_set_err(r, "out of memory"); goto fail; }
            dst->reasoning_content_len = reason_b.len;
        }
        if (has_tc) {
            dst->tool_calls_json = oai_dup_slice(tc_b.data, tc_b.len);
            if (!dst->tool_calls_json) { j_set_err(r, "out of memory"); goto fail; }
            dst->tool_calls_json_len = tc_b.len;
        }
        req->num_messages++;
    }
    if (arc != VELRI_RC_OK) goto fail;
    if (req->num_messages == 0U) {
        j_set_err(r, "'messages' must not be empty");
        goto fail;
    }
    oai_buf_free(&role_b);
    oai_buf_free(&content_b);
    oai_buf_free(&name_b);
    oai_buf_free(&tcid_b);
    oai_buf_free(&reason_b);
    oai_buf_free(&tc_b);
    return true;

fail:
    oai_buf_free(&role_b);
    oai_buf_free(&content_b);
    oai_buf_free(&name_b);
    oai_buf_free(&tcid_b);
    oai_buf_free(&reason_b);
    oai_buf_free(&tc_b);
    return false;
}

static bool parse_tools_field(velri_json_reader *r, oai_gen_request *req) {
    if (j_try_null(r)) return true;
    if (!req->is_chat) {
        j_set_err(r, "unsupported parameter 'tools'");
        return false;
    }
    if (velri_json_peek(r) != VELRI_JSON_ARRAY) {
        j_set_err(r, "'tools' must be a JSON array or null");
        return false;
    }
    size_t raw_start = r->pos;
    velri_json_iter ait;
    if (velri_json_begin_array(r, &ait) != VELRI_RC_OK) return false;
    bool amore = false;
    velri_rc arc = VELRI_RC_OK;
    while ((arc = velri_json_next_elem(r, &ait, &amore)) == VELRI_RC_OK && amore) {
        velri_json_iter oit;
        if (velri_json_begin_object(r, &oit) != VELRI_RC_OK) {
            r->err_msg[0] = '\0';
            j_set_err(r, "each tool must be a JSON object");
            return false;
        }
        bool is_fn_type = false;
        bool has_fn_name = false;
        velri_json_str k;
        bool omore = false;
        velri_rc orc = VELRI_RC_OK;
        while ((orc = velri_json_next_member(r, &oit, &k, &omore)) == VELRI_RC_OK && omore) {
            if (velri_json_str_eq(k, "type")) {
                velri_json_str tv;
                if (velri_json_read_string(r, &tv) != VELRI_RC_OK ||
                    !velri_json_str_eq(tv, "function")) {
                    r->err_msg[0] = '\0';
                    j_set_err(r, "tool.type must be 'function'");
                    return false;
                }
                is_fn_type = true;
            } else if (velri_json_str_eq(k, "function")) {
                velri_json_iter fit;
                if (velri_json_begin_object(r, &fit) != VELRI_RC_OK) {
                    r->err_msg[0] = '\0';
                    j_set_err(r, "tool.function must be a JSON object");
                    return false;
                }
                velri_json_str fk;
                bool fmore = false;
                velri_rc frc = VELRI_RC_OK;
                while ((frc = velri_json_next_member(r, &fit, &fk, &fmore)) == VELRI_RC_OK &&
                       fmore) {
                    if (velri_json_str_eq(fk, "name")) {
                        velri_json_str nv;
                        if (velri_json_read_string(r, &nv) != VELRI_RC_OK || nv.len == 0U) {
                            r->err_msg[0] = '\0';
                            j_set_err(r, "tool.function.name must be a non-empty string");
                            return false;
                        }
                        has_fn_name = true;
                    } else if (velri_json_str_eq(fk, "description")) {
                        if (!j_try_null(r)) {
                            velri_json_str dv;
                            if (velri_json_read_string(r, &dv) != VELRI_RC_OK) {
                                r->err_msg[0] = '\0';
                                j_set_err(r, "tool.function.description must be a string or null");
                                return false;
                            }
                        }
                    } else if (velri_json_str_eq(fk, "parameters")) {
                        if (!j_try_null(r)) {
                            if (velri_json_peek(r) != VELRI_JSON_OBJECT) {
                                r->err_msg[0] = '\0';
                                j_set_err(r, "tool.function.parameters must be a JSON object or null");
                                return false;
                            }
                            /* Keep the reader's own error (e.g. maximum nesting depth) on failure. */
                            if (velri_json_skip(r) != VELRI_RC_OK) return false;
                        }
                    } else if (velri_json_skip(r) != VELRI_RC_OK) {
                        return false;
                    }
                }
                if (frc != VELRI_RC_OK) return false;
            } else if (velri_json_skip(r) != VELRI_RC_OK) {
                return false;
            }
        }
        if (orc != VELRI_RC_OK) return false;
        if (!is_fn_type || !has_fn_name) {
            j_set_err(r, "tool must specify type='function' and function.name");
            return false;
        }
    }
    if (arc != VELRI_RC_OK) return false;
    size_t raw_end = r->pos;
    free(req->tools_json);
    req->tools_json = oai_dup_slice(r->data + raw_start, raw_end - raw_start);
    if (!req->tools_json) {
        j_set_err(r, "out of memory");
        return false;
    }
    req->tools_json_len = raw_end - raw_start;
    return true;
}

static bool parse_tool_choice_field(velri_json_reader *r, oai_gen_request *req) {
    if (j_try_null(r)) return true;
    if (!req->is_chat) {
        j_set_err(r, "unsupported parameter 'tool_choice'");
        return false;
    }
    velri_json_type t = velri_json_peek(r);
    size_t raw_start = r->pos;
    if (t == VELRI_JSON_STRING) {
        velri_json_str v;
        if (velri_json_read_string(r, &v) != VELRI_RC_OK ||
            (!velri_json_str_eq(v, "none") && !velri_json_str_eq(v, "auto") &&
             !velri_json_str_eq(v, "required"))) {
            r->err_msg[0] = '\0';
            j_set_err(r, "tool_choice string must be 'none', 'auto', or 'required'");
            return false;
        }
    } else if (t == VELRI_JSON_OBJECT) {
        velri_json_iter it;
        if (velri_json_begin_object(r, &it) != VELRI_RC_OK) return false;
        bool is_fn = false, has_name = false;
        velri_json_str k;
        bool more = false;
        velri_rc rc = VELRI_RC_OK;
        while ((rc = velri_json_next_member(r, &it, &k, &more)) == VELRI_RC_OK && more) {
            if (velri_json_str_eq(k, "type")) {
                velri_json_str tv;
                if (velri_json_read_string(r, &tv) != VELRI_RC_OK ||
                    !velri_json_str_eq(tv, "function")) {
                    r->err_msg[0] = '\0';
                    j_set_err(r, "tool_choice.type must be 'function'");
                    return false;
                }
                is_fn = true;
            } else if (velri_json_str_eq(k, "function")) {
                velri_json_iter fit;
                if (velri_json_begin_object(r, &fit) != VELRI_RC_OK) return false;
                velri_json_str fk;
                bool fmore = false;
                velri_rc frc = VELRI_RC_OK;
                while ((frc = velri_json_next_member(r, &fit, &fk, &fmore)) == VELRI_RC_OK &&
                       fmore) {
                    if (velri_json_str_eq(fk, "name")) {
                        velri_json_str nv;
                        if (velri_json_read_string(r, &nv) != VELRI_RC_OK || nv.len == 0U) {
                            r->err_msg[0] = '\0';
                            j_set_err(r, "tool_choice.function.name must be a non-empty string");
                            return false;
                        }
                        has_name = true;
                    } else if (velri_json_skip(r) != VELRI_RC_OK) {
                        return false;
                    }
                }
                if (frc != VELRI_RC_OK) return false;
            } else if (velri_json_skip(r) != VELRI_RC_OK) {
                return false;
            }
        }
        if (rc != VELRI_RC_OK || !is_fn || !has_name) {
            j_set_err(r, "tool_choice object must specify type='function' and function.name");
            return false;
        }
    } else {
        j_set_err(r, "'tool_choice' must be string, object, or null");
        return false;
    }
    size_t raw_end = r->pos;
    free(req->tool_choice_json);
    req->tool_choice_json = oai_dup_slice(r->data + raw_start, raw_end - raw_start);
    if (!req->tool_choice_json) {
        j_set_err(r, "out of memory");
        return false;
    }
    req->tool_choice_json_len = raw_end - raw_start;
    return true;
}

static bool parse_chat_template_kwargs(velri_json_reader *r, oai_gen_request *req) {
    if (j_try_null(r)) return true;
    if (velri_json_peek(r) != VELRI_JSON_OBJECT) {
        j_set_err(r, "'chat_template_kwargs' must be a JSON object or null");
        return false;
    }
    size_t raw_start = r->pos;
    if (velri_json_skip(r) != VELRI_RC_OK) return false;
    size_t raw_end = r->pos;
    free(req->chat_template_kwargs_json);
    req->chat_template_kwargs_json = oai_dup_slice(r->data + raw_start, raw_end - raw_start);
    if (!req->chat_template_kwargs_json) {
        j_set_err(r, "out of memory");
        return false;
    }
    req->chat_template_kwargs_json_len = raw_end - raw_start;
    return true;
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
        } else if (velri_json_str_eq(key, "max_tokens")) {
            if (!j_try_null(&r)) {
                if (!j_read_opt_u32(&r, 1, 1048576, &tmp.max_tokens,
                                    "max_tokens must be integer in 1..1048576")) {
                    goto fail;
                }
                tmp.has_max_tokens = true;
            }
        } else if (velri_json_str_eq(key, "max_completion_tokens")) {
            if (!j_try_null(&r)) {
                if (!is_chat) {
                    j_set_err(&r, "'max_completion_tokens' is only supported on /v1/chat/completions");
                    goto fail;
                }
                if (!j_read_opt_u32(&r, 1, 1048576, &tmp.max_tokens,
                                    "max_completion_tokens must be integer in 1..1048576")) {
                    goto fail;
                }
                tmp.has_max_completion_tokens = true;
            }
        } else if (velri_json_str_eq(key, "user")) {
            if (!j_try_null(&r)) {
                velri_json_str us;
                if (velri_json_read_string(&r, &us) != VELRI_RC_OK) {
                    r.err_msg[0] = '\0';
                    j_set_err(&r, "'user' must be a string or null");
                    goto fail;
                }
            }
        } else if (velri_json_str_eq(key, "metadata")) {
            if (!j_try_null(&r)) {
                velri_json_iter mit;
                if (velri_json_begin_object(&r, &mit) != VELRI_RC_OK) {
                    r.err_msg[0] = '\0';
                    j_set_err(&r, "'metadata' must be a JSON object of strings or null");
                    goto fail;
                }
                velri_json_str mk;
                bool mm = false;
                velri_rc mrc = VELRI_RC_OK;
                while ((mrc = velri_json_next_member(&r, &mit, &mk, &mm)) == VELRI_RC_OK && mm) {
                    velri_json_str mv;
                    if (velri_json_read_string(&r, &mv) != VELRI_RC_OK) {
                        r.err_msg[0] = '\0';
                        j_set_err(&r, "'metadata' values must be strings");
                        goto fail;
                    }
                }
                if (mrc != VELRI_RC_OK) goto fail;
            }
        } else if (velri_json_str_eq(key, "store")) {
            bool sv = false;
            if (!j_try_null(&r) && velri_json_read_bool(&r, &sv) != VELRI_RC_OK) {
                r.err_msg[0] = '\0';
                j_set_err(&r, "'store' must be a boolean or null");
                goto fail;
            }
        } else if (velri_json_str_eq(key, "parallel_tool_calls")) {
            bool pv = false;
            if (!j_try_null(&r) && velri_json_read_bool(&r, &pv) != VELRI_RC_OK) {
                r.err_msg[0] = '\0';
                j_set_err(&r, "'parallel_tool_calls' must be a boolean or null");
                goto fail;
            }
        } else if (velri_json_str_eq(key, "reasoning_effort")) {
            if (!j_try_null(&r)) {
                size_t elen = 0U;
                if (velri_json_read_string_buf(&r, tmp.reasoning_effort,
                                               sizeof(tmp.reasoning_effort), &elen) != VELRI_RC_OK) {
                    r.err_msg[0] = '\0';
                    j_set_err(&r, "'reasoning_effort' must be one of 'none', 'minimal', 'low', 'medium', 'high', or null");
                    goto fail;
                }
                if (strcmp(tmp.reasoning_effort, "none") == 0) {
                    tmp.has_reasoning_effort = true;
                    tmp.reasoning_effort_enable_thinking = false;
                } else if (strcmp(tmp.reasoning_effort, "minimal") == 0 ||
                           strcmp(tmp.reasoning_effort, "low") == 0 ||
                           strcmp(tmp.reasoning_effort, "medium") == 0 ||
                           strcmp(tmp.reasoning_effort, "high") == 0) {
                    tmp.has_reasoning_effort = true;
                    tmp.reasoning_effort_enable_thinking = true;
                } else {
                    j_set_err(&r, "'reasoning_effort' must be one of 'none', 'minimal', 'low', 'medium', 'high', or null");
                    goto fail;
                }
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
        } else if (velri_json_str_eq(key, "tools")) {
            if (!parse_tools_field(&r, &tmp)) goto fail;
        } else if (velri_json_str_eq(key, "tool_choice")) {
            if (!parse_tool_choice_field(&r, &tmp)) goto fail;
        } else if (velri_json_str_eq(key, "chat_template_kwargs")) {
            if (!parse_chat_template_kwargs(&r, &tmp)) goto fail;
        } else {
            static const char *const k_unsup_keys[] = {
                "functions", "function_call", "top_logprobs", "logit_bias", "suffix",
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
    if (tmp.has_max_tokens && tmp.has_max_completion_tokens) {
        j_set_err(&r, "cannot specify both 'max_tokens' and 'max_completion_tokens'");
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

/* ---- /tokenize & /detokenize Request Parsing (llama.cpp + vLLM Compatible) ---- */

void oai_tokenize_request_free(oai_tokenize_request *req) {
    if (!req) return;
    free(req->content);
    memset(req, 0, sizeof(*req));
}

bool oai_parse_tokenize_request(const char *json, size_t json_len, oai_tokenize_request *out_req,
                                char *err_msg, size_t err_cap) {
    if (err_msg && err_cap > 0U) err_msg[0] = '\0';
    oai_tokenize_request tmp;
    memset(&tmp, 0, sizeof(tmp));
    tmp.parse_special = true; /* llama.cpp default: parse_special=true */

    velri_json_reader r;
    velri_json_init(&r, json, json_len);
    velri_json_iter it;
    if (velri_json_begin_object(&r, &it) != VELRI_RC_OK) {
        r.err_msg[0] = '\0';
        j_set_err(&r, "request body must be a JSON object");
        goto fail;
    }

    oai_buf text_b;
    oai_buf_init(&text_b);
    bool has_text = false;
    velri_json_str key;
    bool more = false;
    velri_rc rc = VELRI_RC_OK;
    while ((rc = velri_json_next_member(&r, &it, &key, &more)) == VELRI_RC_OK && more) {
        if (velri_json_str_eq(key, "content") || velri_json_str_eq(key, "prompt")) {
            if (!j_read_str_buf(&r, &text_b)) {
                r.err_msg[0] = '\0';
                j_set_err(&r, "'content'/'prompt' must be a string");
                oai_buf_free(&text_b);
                goto fail;
            }
            has_text = true;
        } else if (velri_json_str_eq(key, "model")) {
            if (!j_try_null(&r)) {
                size_t ml = 0U;
                if (velri_json_read_string_buf(&r, tmp.model, sizeof(tmp.model), &ml) !=
                        VELRI_RC_OK ||
                    ml == 0U) {
                    r.err_msg[0] = '\0';
                    j_set_err(&r, "'model' must be a non-empty string under 256 bytes");
                    oai_buf_free(&text_b);
                    goto fail;
                }
                tmp.has_model = true;
            }
        } else if (velri_json_str_eq(key, "add_special") ||
                   velri_json_str_eq(key, "add_special_tokens")) {
            if (!j_try_null(&r) && velri_json_read_bool(&r, &tmp.add_special) != VELRI_RC_OK) {
                r.err_msg[0] = '\0';
                j_set_err(&r, "'add_special' must be a boolean");
                oai_buf_free(&text_b);
                goto fail;
            }
        } else if (velri_json_str_eq(key, "parse_special")) {
            if (!j_try_null(&r) && velri_json_read_bool(&r, &tmp.parse_special) != VELRI_RC_OK) {
                r.err_msg[0] = '\0';
                j_set_err(&r, "'parse_special' must be a boolean");
                oai_buf_free(&text_b);
                goto fail;
            }
        } else if (velri_json_str_eq(key, "with_pieces")) {
            if (!j_try_null(&r) && velri_json_read_bool(&r, &tmp.with_pieces) != VELRI_RC_OK) {
                r.err_msg[0] = '\0';
                j_set_err(&r, "'with_pieces' must be a boolean");
                oai_buf_free(&text_b);
                goto fail;
            }
        } else if (velri_json_skip(&r) != VELRI_RC_OK) {
            oai_buf_free(&text_b);
            goto fail;
        }
    }
    if (rc != VELRI_RC_OK || velri_json_finish(&r) != VELRI_RC_OK) {
        oai_buf_free(&text_b);
        goto fail;
    }
    if (!has_text) {
        oai_buf_free(&text_b);
        j_set_err(&r, "missing required string field 'content' or 'prompt'");
        goto fail;
    }
    tmp.content = oai_dup_slice(text_b.data, text_b.len);
    tmp.content_len = text_b.len;
    oai_buf_free(&text_b);
    if (!tmp.content) {
        j_set_err(&r, "out of memory");
        goto fail;
    }
    *out_req = tmp;
    return true;

fail:
    oai_tokenize_request_free(&tmp);
    if (err_msg && err_cap > 0U) {
        snprintf(err_msg, err_cap, "%s", r.err_msg[0] ? r.err_msg : "invalid JSON request");
    }
    return false;
}

void oai_detokenize_request_free(oai_detokenize_request *req) {
    if (!req) return;
    free(req->tokens);
    memset(req, 0, sizeof(*req));
}

bool oai_parse_detokenize_request(const char *json, size_t json_len, uint32_t vocab_size,
                                  oai_detokenize_request *out_req, char *err_msg, size_t err_cap) {
    if (err_msg && err_cap > 0U) err_msg[0] = '\0';
    oai_detokenize_request tmp;
    memset(&tmp, 0, sizeof(tmp));

    velri_json_reader r;
    velri_json_init(&r, json, json_len);
    velri_json_iter it;
    if (velri_json_begin_object(&r, &it) != VELRI_RC_OK) {
        r.err_msg[0] = '\0';
        j_set_err(&r, "request body must be a JSON object");
        goto fail;
    }

    bool has_tokens = false;
    size_t cap = 0U;
    velri_json_str key;
    bool more = false;
    velri_rc rc = VELRI_RC_OK;
    while ((rc = velri_json_next_member(&r, &it, &key, &more)) == VELRI_RC_OK && more) {
        if (velri_json_str_eq(key, "tokens")) {
            velri_json_iter ait;
            if (velri_json_begin_array(&r, &ait) != VELRI_RC_OK) {
                r.err_msg[0] = '\0';
                j_set_err(&r, "'tokens' must be a JSON array of integers");
                goto fail;
            }
            has_tokens = true;
            tmp.num_tokens = 0U;
            bool am = false;
            velri_rc arc = VELRI_RC_OK;
            while ((arc = velri_json_next_elem(&r, &ait, &am)) == VELRI_RC_OK && am) {
                int64_t tid = -1;
                if (velri_json_read_i64(&r, &tid) != VELRI_RC_OK || tid < 0 ||
                    (uint64_t)tid >= (uint64_t)vocab_size) {
                    r.err_msg[0] = '\0';
                    j_set_err(&r, "token id out of vocabulary range or not an integer");
                    goto fail;
                }
                if (tmp.num_tokens == cap) {
                    size_t nc = cap ? cap * 2U : 32U;
                    int32_t *nt = (int32_t *)realloc(tmp.tokens, nc * sizeof(*nt));
                    if (!nt) { j_set_err(&r, "out of memory"); goto fail; }
                    tmp.tokens = nt;
                    cap = nc;
                }
                tmp.tokens[tmp.num_tokens++] = (int32_t)tid;
            }
            if (arc != VELRI_RC_OK) goto fail;
        } else if (velri_json_str_eq(key, "model")) {
            if (!j_try_null(&r)) {
                size_t ml = 0U;
                if (velri_json_read_string_buf(&r, tmp.model, sizeof(tmp.model), &ml) !=
                        VELRI_RC_OK ||
                    ml == 0U) {
                    r.err_msg[0] = '\0';
                    j_set_err(&r, "'model' must be a non-empty string under 256 bytes");
                    goto fail;
                }
                tmp.has_model = true;
            }
        } else if (velri_json_str_eq(key, "skip_special") ||
                   velri_json_str_eq(key, "skip_special_tokens")) {
            if (!j_try_null(&r) && velri_json_read_bool(&r, &tmp.skip_special) != VELRI_RC_OK) {
                r.err_msg[0] = '\0';
                j_set_err(&r, "'skip_special_tokens' must be a boolean");
                goto fail;
            }
        } else if (velri_json_skip(&r) != VELRI_RC_OK) {
            goto fail;
        }
    }
    if (rc != VELRI_RC_OK || velri_json_finish(&r) != VELRI_RC_OK) goto fail;
    if (!has_tokens) {
        j_set_err(&r, "missing required array field 'tokens'");
        goto fail;
    }
    *out_req = tmp;
    return true;

fail:
    oai_detokenize_request_free(&tmp);
    if (err_msg && err_cap > 0U) {
        snprintf(err_msg, err_cap, "%s", r.err_msg[0] ? r.err_msg : "invalid JSON request");
    }
    return false;
}

/* ---- Assistant Tool-Call Body Parser (JSON + Qwen4 XML) ---- */

static bool oai_is_ws(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

static void oai_trim_slice(const char **p, size_t *len) {
    const char *s = *p;
    size_t n = *len;
    while (n > 0U && oai_is_ws(*s)) {
        s++;
        n--;
    }
    while (n > 0U && oai_is_ws(s[n - 1U])) {
        n--;
    }
    *p = s;
    *len = n;
}

static size_t oai_find_lit(const char *hay, size_t hay_len, const char *lit, size_t lit_len) {
    if (lit_len == 0U || hay_len < lit_len) return hay_len;
    for (size_t i = 0U; i + lit_len <= hay_len; ++i) {
        if (hay[i] == lit[0] && memcmp(hay + i, lit, lit_len) == 0) return i;
    }
    return hay_len;
}

static bool oai_decode_jstr_into(velri_json_str js, oai_buf *dst) {
    oai_buf_clear(dst);
    if (!js.has_escapes) {
        return oai_buf_append(dst, js.ptr, js.len);
    }
    if (!oai_buf_reserve(dst, js.len + 1U)) return false;
    size_t out_len = 0U;
    if (velri_json_str_decode(js, dst->data, dst->cap, &out_len) != VELRI_RC_OK) return false;
    dst->len = out_len;
    dst->data[out_len] = '\0';
    return true;
}

static bool oai_is_raw_json_non_string_value(const char *s, size_t len) {
    if (len == 0U) return false;
    char c = s[0];
    if (c != '{' && c != '[' && c != 't' && c != 'f' && c != 'n' && c != '-' &&
        (c < '0' || c > '9')) {
        return false;
    }
    velri_json_reader r;
    velri_json_init(&r, s, len);
    return velri_json_skip(&r) == VELRI_RC_OK && velri_json_finish(&r) == VELRI_RC_OK;
}

static bool oai_parse_tool_call_json(const char *s, size_t len, oai_buf *out_name,
                                     oai_buf *out_args_json) {
    velri_json_reader r;
    velri_json_init(&r, s, len);
    velri_json_iter it;
    if (velri_json_begin_object(&r, &it) != VELRI_RC_OK) return false;

    bool has_name = false;
    bool has_args = false;
    velri_json_str key;
    bool more = false;
    velri_rc rc = VELRI_RC_OK;
    while ((rc = velri_json_next_member(&r, &it, &key, &more)) == VELRI_RC_OK && more) {
        if (velri_json_str_eq(key, "name")) {
            velri_json_str ns;
            if (velri_json_read_string(&r, &ns) != VELRI_RC_OK ||
                !oai_decode_jstr_into(ns, out_name) || out_name->len == 0U) {
                return false;
            }
            has_name = true;
        } else if (velri_json_str_eq(key, "arguments")) {
            velri_json_type vt = velri_json_peek(&r);
            if (vt == VELRI_JSON_NULL) {
                if (velri_json_read_null(&r) != VELRI_RC_OK) return false;
                oai_buf_clear(out_args_json);
                if (!oai_buf_append_cstr(out_args_json, "{}")) return false;
                has_args = true;
            } else if (vt == VELRI_JSON_STRING) {
                velri_json_str as;
                if (velri_json_read_string(&r, &as) != VELRI_RC_OK ||
                    !oai_decode_jstr_into(as, out_args_json)) {
                    return false;
                }
                if (out_args_json->len == 0U && !oai_buf_append_cstr(out_args_json, "{}")) {
                    return false;
                }
                has_args = true;
            } else {
                size_t raw_start = r.pos;
                if (velri_json_skip(&r) != VELRI_RC_OK) return false;
                size_t raw_end = r.pos;
                const char *rs = r.data + raw_start;
                size_t rlen = raw_end - raw_start;
                oai_trim_slice(&rs, &rlen);
                oai_buf_clear(out_args_json);
                if (!oai_buf_append(out_args_json, rs, rlen)) return false;
                has_args = true;
            }
        } else {
            if (velri_json_skip(&r) != VELRI_RC_OK) return false;
        }
    }
    if (rc != VELRI_RC_OK || velri_json_finish(&r) != VELRI_RC_OK || !has_name) return false;
    if (!has_args) {
        oai_buf_clear(out_args_json);
        if (!oai_buf_append_cstr(out_args_json, "{}")) return false;
    }
    return true;
}

static bool oai_parse_tool_call_xml(const char *s, size_t len, oai_buf *out_name,
                                    oai_buf *out_args_json) {
    static const char k_fn_open[] = "<function=";
    static const char k_fn_close[] = "</function>";
    static const char k_p_open[] = "<parameter=";
    static const char k_p_close[] = "</parameter>";
    const size_t fn_open_len = sizeof(k_fn_open) - 1U;
    const size_t fn_close_len = sizeof(k_fn_close) - 1U;
    const size_t p_open_len = sizeof(k_p_open) - 1U;
    const size_t p_close_len = sizeof(k_p_close) - 1U;

    if (len <= fn_open_len || memcmp(s, k_fn_open, fn_open_len) != 0) return false;
    size_t gt = oai_find_lit(s + fn_open_len, len - fn_open_len, ">", 1U);
    if (gt >= len - fn_open_len) return false;

    const char *nm = s + fn_open_len;
    size_t nm_len = gt;
    oai_trim_slice(&nm, &nm_len);
    if (nm_len == 0U) return false;
    oai_buf_clear(out_name);
    if (!oai_buf_append(out_name, nm, nm_len)) return false;

    const char *body = s + fn_open_len + gt + 1U;
    size_t rem = len - (fn_open_len + gt + 1U);
    size_t fn_end = oai_find_lit(body, rem, k_fn_close, fn_close_len);
    if (fn_end < rem) rem = fn_end;

    oai_buf_clear(out_args_json);
    if (!oai_buf_append_cstr(out_args_json, "{")) return false;

    size_t pos = 0U;
    uint32_t nparams = 0U;
    while (pos < rem) {
        size_t off = oai_find_lit(body + pos, rem - pos, k_p_open, p_open_len);
        if (off >= rem - pos) break;
        pos += off + p_open_len;

        size_t k_gt = oai_find_lit(body + pos, rem - pos, ">", 1U);
        if (k_gt >= rem - pos) return false;
        const char *kp = body + pos;
        size_t klen = k_gt;
        oai_trim_slice(&kp, &klen);
        pos += k_gt + 1U;

        size_t v_end = oai_find_lit(body + pos, rem - pos, k_p_close, p_close_len);
        if (v_end >= rem - pos) return false;
        const char *vp = body + pos;
        size_t vlen = v_end;
        pos += v_end + p_close_len;

        /* Strip single template framing newline (`<parameter=k>\nVALUE\n</parameter>`). */
        if (vlen > 0U && vp[0] == '\r') { vp++; vlen--; }
        if (vlen > 0U && vp[0] == '\n') { vp++; vlen--; }
        if (vlen > 0U && vp[vlen - 1U] == '\n') { vlen--; }
        if (vlen > 0U && vp[vlen - 1U] == '\r') { vlen--; }

        if (klen == 0U) continue;
        if (nparams > 0U && !oai_buf_append_cstr(out_args_json, ",")) return false;
        if (!oai_buf_append_json_str(out_args_json, kp, klen) ||
            !oai_buf_append_cstr(out_args_json, ":")) {
            return false;
        }
        const char *vt = vp;
        size_t vt_len = vlen;
        oai_trim_slice(&vt, &vt_len);
        if (oai_is_raw_json_non_string_value(vt, vt_len)) {
            if (!oai_buf_append(out_args_json, vt, vt_len)) return false;
        } else {
            if (!oai_buf_append_json_str(out_args_json, vp, vlen)) return false;
        }
        nparams++;
    }
    return oai_buf_append_cstr(out_args_json, "}");
}

bool oai_parse_tool_call_body(const char *body, size_t body_len, oai_buf *out_name,
                              oai_buf *out_args_json) {
    if (!body || !out_name || !out_args_json) return false;
    const char *s = body;
    size_t len = body_len;
    oai_trim_slice(&s, &len);
    if (len == 0U) return false;
    if (s[0] == '{') {
        return oai_parse_tool_call_json(s, len, out_name, out_args_json);
    }
    if (s[0] == '<') {
        return oai_parse_tool_call_xml(s, len, out_name, out_args_json);
    }
    return false;
}
