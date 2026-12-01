#include "oai_internal.h"

#include <ctype.h>
#include <errno.h>
#include <math.h>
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

static size_t valid_utf8_seq_len(const unsigned char *p, size_t rem) {
    if (rem == 0U) return 0U;
    unsigned char b0 = p[0];
    if (b0 < 0x80U) return 1U;
    if (b0 >= 0xC2U && b0 <= 0xDFU) {
        if (rem >= 2U && (p[1] & 0xC0U) == 0x80U) return 2U;
        return 0U;
    }
    if (b0 >= 0xE0U && b0 <= 0xEFU) {
        if (rem < 3U) return 0U;
        unsigned char b1 = p[1], b2 = p[2];
        if ((b1 & 0xC0U) != 0x80U || (b2 & 0xC0U) != 0x80U) return 0U;
        if (b0 == 0xE0U && b1 < 0xA0U) return 0U; /* overlong */
        if (b0 == 0xEDU && b1 >= 0xA0U) return 0U; /* UTF-16 surrogate */
        return 3U;
    }
    if (b0 >= 0xF0U && b0 <= 0xF4U) {
        if (rem < 4U) return 0U;
        unsigned char b1 = p[1], b2 = p[2], b3 = p[3];
        if ((b1 & 0xC0U) != 0x80U || (b2 & 0xC0U) != 0x80U || (b3 & 0xC0U) != 0x80U) return 0U;
        if (b0 == 0xF0U && b1 < 0x90U) return 0U; /* overlong */
        if (b0 == 0xF4U && b1 > 0x8FU) return 0U; /* > U+10FFFF */
        return 4U;
    }
    return 0U;
}

bool oai_buf_append_json_str(oai_buf *b, const char *s, size_t n) {
    static const char k_fffd[3] = {'\xEF', '\xBF', '\xBD'};
    if (!oai_buf_append(b, "\"", 1U)) return false;
    for (size_t i = 0U; i < n;) {
        size_t run = i;
        while (run < n) {
            unsigned char ch = (unsigned char)s[run];
            if (ch < 0x20U || ch >= 0x80U || ch == '"' || ch == '\\') break;
            run++;
        }
        if (run > i) {
            if (!oai_buf_append(b, s + i, run - i)) return false;
            i = run;
            continue;
        }
        unsigned char c = (unsigned char)s[i];
        if (c < 0x80U) {
            switch (c) {
            case '"':
                if (!oai_buf_append(b, "\\\"", 2U)) return false;
                break;
            case '\\':
                if (!oai_buf_append(b, "\\\\", 2U)) return false;
                break;
            case '\b':
                if (!oai_buf_append(b, "\\b", 2U)) return false;
                break;
            case '\f':
                if (!oai_buf_append(b, "\\f", 2U)) return false;
                break;
            case '\n':
                if (!oai_buf_append(b, "\\n", 2U)) return false;
                break;
            case '\r':
                if (!oai_buf_append(b, "\\r", 2U)) return false;
                break;
            case '\t':
                if (!oai_buf_append(b, "\\t", 2U)) return false;
                break;
            default: {
                char esc[7];
                snprintf(esc, sizeof(esc), "\\u%04x", (unsigned)c);
                if (!oai_buf_append(b, esc, 6U)) return false;
                break;
            }
            }
            i++;
        } else {
            size_t ulen = valid_utf8_seq_len((const unsigned char *)(s + i), n - i);
            if (ulen > 0U) {
                if (!oai_buf_append(b, s + i, ulen)) return false;
                i += ulen;
            } else {
                /* Replace any invalid/truncated UTF-8 byte sequence with U+FFFD (RFC 8259). */
                if (!oai_buf_append(b, k_fffd, sizeof(k_fffd))) return false;
                i++;
            }
        }
    }
    return oai_buf_append(b, "\"", 1U);
}

void velri_oai_fput_json_str(FILE *out, const char *s) {
    if (!out) return;
    static const char k_fffd[3] = {'\xEF', '\xBF', '\xBD'};
    fputc('"', out);
    if (s) {
        size_t n = strlen(s);
        for (size_t i = 0U; i < n;) {
            size_t run = i;
            while (run < n) {
                unsigned char ch = (unsigned char)s[run];
                if (ch < 0x20U || ch >= 0x80U || ch == '"' || ch == '\\') break;
                run++;
            }
            if (run > i) {
                fwrite(s + i, 1U, run - i, out);
                i = run;
                continue;
            }
            unsigned char c = (unsigned char)s[i];
            if (c < 0x80U) {
                switch (c) {
                case '"':  fputs("\\\"", out); break;
                case '\\': fputs("\\\\", out); break;
                case '\b': fputs("\\b", out);  break;
                case '\f': fputs("\\f", out);  break;
                case '\n': fputs("\\n", out);  break;
                case '\r': fputs("\\r", out);  break;
                case '\t': fputs("\\t", out);  break;
                default:   fprintf(out, "\\u%04x", (unsigned)c); break;
                }
                i++;
            } else {
                size_t ulen = valid_utf8_seq_len((const unsigned char *)(s + i), n - i);
                if (ulen > 0U) {
                    fwrite(s + i, 1U, ulen, out);
                    i += ulen;
                } else {
                    fwrite(k_fffd, 1U, sizeof(k_fffd), out);
                    i++;
                }
            }
        }
    }
    fputc('"', out);
}

/* ---- Minimal Zero-Dependency RFC 8259 JSON Scanner ---- */

typedef struct {
    const char *s;
    size_t len;
    size_t pos;
    uint32_t depth;
    char err[192];
} jscan;

static void j_err(jscan *j, const char *msg) {
    if (j->err[0] == '\0') {
        snprintf(j->err, sizeof(j->err), "%s (at byte %zu)", msg, j->pos);
    }
}

static void j_ws(jscan *j) {
    while (j->pos < j->len) {
        char c = j->s[j->pos];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            j->pos++;
        } else {
            break;
        }
    }
}

static bool j_peek(jscan *j, char *out) {
    j_ws(j);
    if (j->pos >= j->len) return false;
    *out = j->s[j->pos];
    return true;
}

static bool j_hex4(const char *p, uint32_t *out) {
    uint32_t v = 0U;
    for (int i = 0; i < 4; ++i) {
        char c = p[i];
        uint32_t d = 0U;
        if (c >= '0' && c <= '9') d = (uint32_t)(c - '0');
        else if (c >= 'a' && c <= 'f') d = (uint32_t)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') d = (uint32_t)(c - 'A' + 10);
        else return false;
        v = (v << 4U) | d;
    }
    *out = v;
    return true;
}

static bool j_append_utf8(oai_buf *out, uint32_t cp) {
    char tmp[4];
    size_t n = 0U;
    if (cp <= 0x7FU) {
        tmp[0] = (char)cp;
        n = 1U;
    } else if (cp <= 0x7FFU) {
        tmp[0] = (char)(0xC0U | (cp >> 6U));
        tmp[1] = (char)(0x80U | (cp & 0x3FU));
        n = 2U;
    } else if (cp <= 0xFFFFU) {
        tmp[0] = (char)(0xE0U | (cp >> 12U));
        tmp[1] = (char)(0x80U | ((cp >> 6U) & 0x3FU));
        tmp[2] = (char)(0x80U | (cp & 0x3FU));
        n = 3U;
    } else if (cp <= 0x10FFFFU) {
        tmp[0] = (char)(0xF0U | (cp >> 18U));
        tmp[1] = (char)(0x80U | ((cp >> 12U) & 0x3FU));
        tmp[2] = (char)(0x80U | ((cp >> 6U) & 0x3FU));
        tmp[3] = (char)(0x80U | (cp & 0x3FU));
        n = 4U;
    } else {
        return false;
    }
    return oai_buf_append(out, tmp, n);
}

static bool j_read_string(jscan *j, oai_buf *out) {
    if (out) oai_buf_clear(out);
    j_ws(j);
    if (j->pos >= j->len || j->s[j->pos] != '"') {
        j_err(j, "expected JSON string");
        return false;
    }
    j->pos++;
    while (j->pos < j->len) {
        size_t run = j->pos;
        while (run < j->len) {
            unsigned char ch = (unsigned char)j->s[run];
            if (ch == '"' || ch == '\\' || ch < 0x20U) break;
            run++;
        }
        if (run > j->pos) {
            if (out && !oai_buf_append(out, j->s + j->pos, run - j->pos)) {
                j_err(j, "out of memory");
                return false;
            }
            j->pos = run;
            if (j->pos >= j->len) break;
        }
        unsigned char c = (unsigned char)j->s[j->pos++];
        if (c == '"') {
            if (out && !out->data) (void)oai_buf_append(out, "", 0U);
            return true;
        }
        if (c < 0x20U) {
            j_err(j, "unescaped control character in string");
            return false;
        }
        if (j->pos >= j->len) {
            j_err(j, "unterminated escape in string");
            return false;
        }
        char esc = j->s[j->pos++];
        switch (esc) {
        case '"':
        case '\\':
        case '/':
            if (out && !oai_buf_append(out, &esc, 1U)) return false;
            break;
        case 'b':
            if (out && !oai_buf_append(out, "\b", 1U)) return false;
            break;
        case 'f':
            if (out && !oai_buf_append(out, "\f", 1U)) return false;
            break;
        case 'n':
            if (out && !oai_buf_append(out, "\n", 1U)) return false;
            break;
        case 'r':
            if (out && !oai_buf_append(out, "\r", 1U)) return false;
            break;
        case 't':
            if (out && !oai_buf_append(out, "\t", 1U)) return false;
            break;
        case 'u': {
            if (j->pos + 4U > j->len) {
                j_err(j, "truncated \\u escape");
                return false;
            }
            uint32_t u1 = 0U;
            if (!j_hex4(j->s + j->pos, &u1)) {
                j_err(j, "invalid hex in \\u escape");
                return false;
            }
            j->pos += 4U;
            uint32_t cp = u1;
            if (u1 >= 0xD800U && u1 <= 0xDBFFU) {
                if (j->pos + 6U > j->len || j->s[j->pos] != '\\' || j->s[j->pos + 1U] != 'u') {
                    j_err(j, "unpaired UTF-16 high surrogate");
                    return false;
                }
                uint32_t u2 = 0U;
                if (!j_hex4(j->s + j->pos + 2U, &u2) || u2 < 0xDC00U || u2 > 0xDFFFU) {
                    j_err(j, "invalid UTF-16 low surrogate");
                    return false;
                }
                j->pos += 6U;
                cp = 0x10000U + (((u1 - 0xD800U) << 10U) | (u2 - 0xDC00U));
            } else if (u1 >= 0xDC00U && u1 <= 0xDFFFU) {
                j_err(j, "unexpected UTF-16 low surrogate");
                return false;
            }
            if (out && !j_append_utf8(out, cp)) {
                j_err(j, "out of memory");
                return false;
            }
            break;
        }
        default:
            j_err(j, "invalid JSON string escape");
            return false;
        }
    }
    j_err(j, "unterminated JSON string");
    return false;
}

static bool j_read_bool(jscan *j, bool *out) {
    j_ws(j);
    if (j->pos + 4U <= j->len && memcmp(j->s + j->pos, "true", 4U) == 0) {
        j->pos += 4U;
        *out = true;
        return true;
    }
    if (j->pos + 5U <= j->len && memcmp(j->s + j->pos, "false", 5U) == 0) {
        j->pos += 5U;
        *out = false;
        return true;
    }
    j_err(j, "expected JSON boolean");
    return false;
}

static bool j_read_null(jscan *j) {
    j_ws(j);
    if (j->pos + 4U <= j->len && memcmp(j->s + j->pos, "null", 4U) == 0) {
        j->pos += 4U;
        return true;
    }
    return false;
}

static bool j_read_number_token(jscan *j, char *buf, size_t cap) {
    j_ws(j);
    size_t start = j->pos;
    if (j->pos < j->len && j->s[j->pos] == '-') j->pos++;
    if (j->pos >= j->len || !isdigit((unsigned char)j->s[j->pos])) {
        j_err(j, "expected JSON number");
        return false;
    }
    if (j->s[j->pos] == '0') {
        j->pos++;
    } else {
        while (j->pos < j->len && isdigit((unsigned char)j->s[j->pos])) j->pos++;
    }
    if (j->pos < j->len && j->s[j->pos] == '.') {
        j->pos++;
        if (j->pos >= j->len || !isdigit((unsigned char)j->s[j->pos])) {
            j_err(j, "invalid JSON fraction");
            return false;
        }
        while (j->pos < j->len && isdigit((unsigned char)j->s[j->pos])) j->pos++;
    }
    if (j->pos < j->len && (j->s[j->pos] == 'e' || j->s[j->pos] == 'E')) {
        j->pos++;
        if (j->pos < j->len && (j->s[j->pos] == '+' || j->s[j->pos] == '-')) j->pos++;
        if (j->pos >= j->len || !isdigit((unsigned char)j->s[j->pos])) {
            j_err(j, "invalid JSON exponent");
            return false;
        }
        while (j->pos < j->len && isdigit((unsigned char)j->s[j->pos])) j->pos++;
    }
    size_t n = j->pos - start;
    if (n == 0U || n >= cap) {
        j_err(j, "JSON number too long");
        return false;
    }
    memcpy(buf, j->s + start, n);
    buf[n] = '\0';
    return true;
}

/* Locale-independent ASCII decimal-to-IEEE-754 double parser (immune to LC_NUMERIC). */
static bool j_parse_ascii_f64(const char *s, size_t nlen, double *out) {
    size_t i = 0U;
    bool neg = (i < nlen && s[i] == '-');
    if (neg) i++;

    uint64_t sig = 0U;
    uint32_t sig_digits = 0U;
    int64_t exp10 = 0;
    bool in_frac = false;

    while (i < nlen) {
        char c = s[i];
        if (c == '.') {
            in_frac = true;
            i++;
            continue;
        }
        if (c < '0' || c > '9') break;
        uint32_t d = (uint32_t)(c - '0');
        i++;
        if (sig == 0U && d == 0U) {
            if (in_frac && exp10 > -1000000) exp10--;
            continue;
        }
        if (sig_digits < 19U) {
            sig = sig * 10U + (uint64_t)d;
            sig_digits++;
            if (in_frac && exp10 > -1000000) exp10--;
        } else if (!in_frac && exp10 < 1000000) {
            exp10++;
        }
    }

    if (i < nlen && (s[i] == 'e' || s[i] == 'E')) {
        i++;
        bool eneg = (i < nlen && s[i] == '-');
        if (i < nlen && (s[i] == '+' || s[i] == '-')) i++;
        int64_t eval = 0;
        while (i < nlen && s[i] >= '0' && s[i] <= '9') {
            if (eval < 1000000) eval = eval * 10 + (int64_t)(s[i] - '0');
            i++;
        }
        exp10 += eneg ? -eval : eval;
    }

    if (sig == 0U) {
        *out = neg ? -0.0 : 0.0;
        return true;
    }
    int64_t sci_exp = exp10 + (int64_t)sig_digits - 1;
    if (sci_exp > 309) return false;
    if (sci_exp < -326) {
        *out = neg ? -0.0 : 0.0;
        return true;
    }

    double v = (double)sig;
    if (exp10 > 300) {
        v = v * pow(10.0, (double)(exp10 - 300)) * 1e300;
    } else if (exp10 > 0) {
        v *= pow(10.0, (double)exp10);
    } else if (exp10 >= -22) {
        v /= pow(10.0, (double)(-exp10));
    } else if (exp10 < -300) {
        v = v * pow(10.0, (double)(exp10 + 300)) * 1e-300;
    } else {
        v *= pow(10.0, (double)exp10);
    }

    if (!isfinite(v)) return false;
    *out = neg ? -v : v;
    return true;
}

static bool j_read_double(jscan *j, double *out) {
    char tok[96];
    if (!j_read_number_token(j, tok, sizeof(tok))) return false;
    double v = 0.0;
    if (!j_parse_ascii_f64(tok, strlen(tok), &v)) {
        j_err(j, "invalid finite number");
        return false;
    }
    *out = v;
    return true;
}

static bool j_read_i64(jscan *j, int64_t *out) {
    char tok[96];
    if (!j_read_number_token(j, tok, sizeof(tok))) return false;
    if (strchr(tok, '.') || strchr(tok, 'e') || strchr(tok, 'E')) {
        j_err(j, "expected integer");
        return false;
    }
    errno = 0;
    char *end = nullptr;
    long long v = strtoll(tok, &end, 10);
    if (errno != 0 || !end || *end != '\0') {
        j_err(j, "integer out of range");
        return false;
    }
    *out = (int64_t)v;
    return true;
}

static bool j_skip_value(jscan *j) {
    if (j->depth >= 64U) {
        j_err(j, "JSON nesting too deep");
        return false;
    }
    char c = '\0';
    if (!j_peek(j, &c)) {
        j_err(j, "unexpected end of JSON");
        return false;
    }
    if (c == '"') {
        return j_read_string(j, nullptr);
    }
    if (c == 't' || c == 'f') {
        bool b = false;
        return j_read_bool(j, &b);
    }
    if (c == 'n') {
        if (!j_read_null(j)) {
            j_err(j, "invalid literal");
            return false;
        }
        return true;
    }
    if (c == '-' || isdigit((unsigned char)c)) {
        char tok[96];
        return j_read_number_token(j, tok, sizeof(tok));
    }
    if (c == '[') {
        j->pos++;
        j->depth++;
        if (j_peek(j, &c) && c == ']') {
            j->pos++;
            j->depth--;
            return true;
        }
        for (;;) {
            if (!j_skip_value(j)) return false;
            if (!j_peek(j, &c)) {
                j_err(j, "unterminated array");
                return false;
            }
            if (c == ',') {
                j->pos++;
                continue;
            }
            if (c == ']') {
                j->pos++;
                j->depth--;
                return true;
            }
            j_err(j, "expected ',' or ']' in array");
            return false;
        }
    }
    if (c == '{') {
        j->pos++;
        j->depth++;
        if (j_peek(j, &c) && c == '}') {
            j->pos++;
            j->depth--;
            return true;
        }
        for (;;) {
            if (!j_read_string(j, nullptr)) {
                return false;
            }
            if (!j_peek(j, &c) || c != ':') {
                j_err(j, "expected ':' in object");
                return false;
            }
            j->pos++;
            if (!j_skip_value(j)) {
                return false;
            }
            if (!j_peek(j, &c)) {
                j_err(j, "unterminated object");
                return false;
            }
            if (c == ',') {
                j->pos++;
                continue;
            }
            if (c == '}') {
                j->pos++;
                j->depth--;
                return true;
            }
            j_err(j, "expected ',' or '}' in object");
            return false;
        }
    }
    j_err(j, "unexpected JSON token");
    return false;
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

static bool add_stop_str(jscan *j, oai_gen_request *req, const char *s, size_t n) {
    if (n == 0U) return true;
    if (req->num_stops >= OAI_MAX_CLIENT_STOPS) {
        j_err(j, "too many stop sequences (maximum 8)");
        return false;
    }
    if (n >= OAI_MAX_STOP_LEN) {
        j_err(j, "stop sequence exceeds maximum length (127 bytes)");
        return false;
    }
    memcpy(req->stops[req->num_stops], s, n);
    req->stops[req->num_stops][n] = '\0';
    req->num_stops++;
    return true;
}

static bool parse_stop_field(jscan *j, oai_gen_request *req) {
    char c = '\0';
    if (!j_peek(j, &c)) return false;
    if (c == 'n') return j_read_null(j);
    oai_buf tmp;
    oai_buf_init(&tmp);
    if (c == '"') {
        bool ok = j_read_string(j, &tmp);
        if (ok) ok = add_stop_str(j, req, tmp.data ? tmp.data : "", tmp.len);
        oai_buf_free(&tmp);
        return ok;
    }
    if (c == '[') {
        j->pos++;
        if (j_peek(j, &c) && c == ']') {
            j->pos++;
            oai_buf_free(&tmp);
            return true;
        }
        for (;;) {
            if (!j_read_string(j, &tmp) ||
                !add_stop_str(j, req, tmp.data ? tmp.data : "", tmp.len)) {
                oai_buf_free(&tmp);
                return false;
            }
            if (!j_peek(j, &c)) {
                oai_buf_free(&tmp);
                j_err(j, "unterminated stop array");
                return false;
            }
            if (c == ',') {
                j->pos++;
                continue;
            }
            if (c == ']') {
                j->pos++;
                oai_buf_free(&tmp);
                return true;
            }
            oai_buf_free(&tmp);
            j_err(j, "invalid stop array");
            return false;
        }
    }
    oai_buf_free(&tmp);
    j_err(j, "'stop' must be string, array of strings, or null");
    return false;
}

static bool parse_stream_options(jscan *j, oai_gen_request *req) {
    char c = '\0';
    if (!j_peek(j, &c)) return false;
    if (c == 'n') return j_read_null(j);
    if (c != '{') {
        j_err(j, "'stream_options' must be an object or null");
        return false;
    }
    j->pos++;
    if (j_peek(j, &c) && c == '}') {
        j->pos++;
        return true;
    }
    oai_buf k;
    oai_buf_init(&k);
    for (;;) {
        if (!j_read_string(j, &k) || !j_peek(j, &c) || c != ':') {
            oai_buf_free(&k);
            j_err(j, "invalid stream_options object");
            return false;
        }
        j->pos++;
        if (k.data && strcmp(k.data, "include_usage") == 0) {
            if (!j_read_bool(j, &req->include_usage)) {
                oai_buf_free(&k);
                return false;
            }
        } else if (!j_skip_value(j)) {
            oai_buf_free(&k);
            return false;
        }
        if (!j_peek(j, &c)) {
            oai_buf_free(&k);
            return false;
        }
        if (c == ',') {
            j->pos++;
            continue;
        }
        if (c == '}') {
            j->pos++;
            oai_buf_free(&k);
            return true;
        }
        oai_buf_free(&k);
        j_err(j, "invalid stream_options object");
        return false;
    }
}

static bool parse_message_content(jscan *j, oai_buf *out_content) {
    oai_buf_clear(out_content);
    char c = '\0';
    if (!j_peek(j, &c)) return false;
    if (c == 'n') {
        return j_read_null(j);
    }
    if (c == '"') {
        return j_read_string(j, out_content);
    }
    /* Support OpenAI structured content arrays: [{"type":"text","text":"..."}] */
    if (c == '[') {
        j->pos++;
        if (j_peek(j, &c) && c == ']') {
            j->pos++;
            return true;
        }
        oai_buf k, v;
        oai_buf_init(&k);
        oai_buf_init(&v);
        for (;;) {
            if (!j_peek(j, &c) || c != '{') {
                oai_buf_free(&k);
                oai_buf_free(&v);
                j_err(j, "content array item must be an object");
                return false;
            }
            j->pos++;
            if (!(j_peek(j, &c) && c == '}')) {
                for (;;) {
                    if (!j_read_string(j, &k) || !j_peek(j, &c) || c != ':') {
                        oai_buf_free(&k);
                        oai_buf_free(&v);
                        return false;
                    }
                    j->pos++;
                    if (k.data && strcmp(k.data, "text") == 0) {
                        if (!j_read_string(j, &v)) {
                            oai_buf_free(&k);
                            oai_buf_free(&v);
                            return false;
                        }
                        if (!oai_buf_append(out_content, v.data ? v.data : "", v.len)) {
                            oai_buf_free(&k);
                            oai_buf_free(&v);
                            return false;
                        }
                    } else if (!j_skip_value(j)) {
                        oai_buf_free(&k);
                        oai_buf_free(&v);
                        return false;
                    }
                    if (!j_peek(j, &c)) {
                        oai_buf_free(&k);
                        oai_buf_free(&v);
                        return false;
                    }
                    if (c == ',') {
                        j->pos++;
                        continue;
                    }
                    if (c == '}') break;
                    oai_buf_free(&k);
                    oai_buf_free(&v);
                    j_err(j, "invalid content part object");
                    return false;
                }
            }
            j->pos++; /* consume '}' */
            if (!j_peek(j, &c)) {
                oai_buf_free(&k);
                oai_buf_free(&v);
                return false;
            }
            if (c == ',') {
                j->pos++;
                continue;
            }
            if (c == ']') {
                j->pos++;
                oai_buf_free(&k);
                oai_buf_free(&v);
                return true;
            }
            oai_buf_free(&k);
            oai_buf_free(&v);
            j_err(j, "expected ',' or ']' in content array");
            return false;
        }
    }
    j_err(j, "message.content must be string, array, or null");
    return false;
}

static bool parse_messages_array(jscan *j, oai_gen_request *req) {
    char c = '\0';
    if (!j_peek(j, &c) || c != '[') {
        j_err(j, "'messages' must be a JSON array");
        return false;
    }
    j->pos++;
    if (j_peek(j, &c) && c == ']') {
        j->pos++;
        j_err(j, "'messages' must not be empty");
        return false;
    }
    oai_buf k, role_b, content_b;
    oai_buf_init(&k);
    oai_buf_init(&role_b);
    oai_buf_init(&content_b);

    for (;;) {
        if (!j_peek(j, &c) || c != '{') {
            j_err(j, "each message must be a JSON object");
            goto fail;
        }
        j->pos++;
        oai_buf_clear(&role_b);
        oai_buf_clear(&content_b);
        bool has_role = false;
        if (!(j_peek(j, &c) && c == '}')) {
            for (;;) {
                if (!j_read_string(j, &k) || !j_peek(j, &c) || c != ':') {
                    goto fail;
                }
                j->pos++;
                if (k.data && strcmp(k.data, "role") == 0) {
                    if (!j_read_string(j, &role_b)) goto fail;
                    has_role = true;
                } else if (k.data && strcmp(k.data, "content") == 0) {
                    if (!parse_message_content(j, &content_b)) goto fail;
                } else if (!j_skip_value(j)) {
                    goto fail;
                }
                if (!j_peek(j, &c)) goto fail;
                if (c == ',') {
                    j->pos++;
                    continue;
                }
                if (c == '}') break;
                j_err(j, "expected ',' or '}' in message");
                goto fail;
            }
        }
        j->pos++; /* consume '}' */
        if (!has_role || role_b.len == 0U) {
            j_err(j, "message missing required 'role'");
            goto fail;
        }

        if (req->num_messages == req->cap_messages) {
            size_t nc = req->cap_messages ? req->cap_messages * 2U : 8U;
            oai_chat_message *nm =
                (oai_chat_message *)realloc(req->messages, nc * sizeof(*req->messages));
            if (!nm) {
                j_err(j, "out of memory");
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
            j_err(j, "out of memory");
            goto fail;
        }
        if (content_b.len > 0U && content_b.data) {
            memcpy(dst->content, content_b.data, content_b.len);
        }
        dst->content[content_b.len] = '\0';
        dst->content_len = content_b.len;
        req->num_messages++;

        if (!j_peek(j, &c)) {
            j_err(j, "unterminated messages array");
            goto fail;
        }
        if (c == ',') {
            j->pos++;
            continue;
        }
        if (c == ']') {
            j->pos++;
            oai_buf_free(&k);
            oai_buf_free(&role_b);
            oai_buf_free(&content_b);
            return true;
        }
        j_err(j, "expected ',' or ']' in messages");
        goto fail;
    }

fail:
    oai_buf_free(&k);
    oai_buf_free(&role_b);
    oai_buf_free(&content_b);
    return false;
}

static bool parse_prompt_field(jscan *j, oai_gen_request *req) {
    char c = '\0';
    if (!j_peek(j, &c)) return false;
    oai_buf tmp;
    oai_buf_init(&tmp);
    if (c == '"') {
        if (!j_read_string(j, &tmp)) {
            oai_buf_free(&tmp);
            return false;
        }
    } else if (c == '[') {
        j->pos++;
        if (j_peek(j, &c) && c == ']') {
            j->pos++;
            oai_buf_free(&tmp);
            j_err(j, "'prompt' array must not be empty");
            return false;
        }
        if (!j_read_string(j, &tmp)) {
            oai_buf_free(&tmp);
            return false;
        }
        if (j_peek(j, &c) && c == ',') {
            oai_buf_free(&tmp);
            j_err(j, "only a single prompt is supported");
            return false;
        }
        if (!j_peek(j, &c) || c != ']') {
            oai_buf_free(&tmp);
            j_err(j, "unterminated prompt array");
            return false;
        }
        j->pos++;
    } else {
        oai_buf_free(&tmp);
        j_err(j, "'prompt' must be a string or non-empty string array");
        return false;
    }
    free(req->prompt);
    req->prompt = (char *)malloc(tmp.len + 1U);
    if (!req->prompt) {
        oai_buf_free(&tmp);
        j_err(j, "out of memory");
        return false;
    }
    if (tmp.len > 0U && tmp.data) memcpy(req->prompt, tmp.data, tmp.len);
    req->prompt[tmp.len] = '\0';
    req->prompt_len = tmp.len;
    oai_buf_free(&tmp);
    return true;
}

bool oai_parse_gen_request(const char *json, size_t json_len, bool is_chat,
                           const velri_sampling_params *defaults, oai_gen_request *out_req,
                           char *err_msg, size_t err_cap) {
    if (err_msg && err_cap > 0U) err_msg[0] = '\0';
    oai_gen_request tmp;
    oai_gen_request_init(&tmp, is_chat, defaults);

    jscan j = {.s = json, .len = json_len, .pos = 0U, .depth = 0U, .err = {0}};
    char c = '\0';
    if (!j_peek(&j, &c) || c != '{') {
        j_err(&j, "request body must be a JSON object");
        goto fail;
    }
    j.pos++;

    oai_buf key;
    oai_buf_init(&key);
    if (!(j_peek(&j, &c) && c == '}')) {
        for (;;) {
            if (!j_read_string(&j, &key) || !j_peek(&j, &c) || c != ':') {
                oai_buf_free(&key);
                j_err(&j, "expected object key and ':'");
                goto fail;
            }
            j.pos++;
            const char *ks = key.data ? key.data : "";

            if (strcmp(ks, "model") == 0) {
                if (!j_read_null(&j)) {
                    oai_buf mb;
                    oai_buf_init(&mb);
                    if (!j_read_string(&j, &mb)) {
                        oai_buf_free(&mb);
                        oai_buf_free(&key);
                        goto fail;
                    }
                    if (mb.len == 0U || mb.len >= sizeof(tmp.model)) {
                        oai_buf_free(&mb);
                        oai_buf_free(&key);
                        j_err(&j, "'model' must be a non-empty string under 256 bytes");
                        goto fail;
                    }
                    memcpy(tmp.model, mb.data, mb.len);
                    tmp.model[mb.len] = '\0';
                    tmp.has_model = true;
                    oai_buf_free(&mb);
                }
            } else if (!is_chat && strcmp(ks, "prompt") == 0) {
                if (!parse_prompt_field(&j, &tmp)) {
                    oai_buf_free(&key);
                    goto fail;
                }
            } else if (is_chat && strcmp(ks, "messages") == 0) {
                if (!parse_messages_array(&j, &tmp)) {
                    oai_buf_free(&key);
                    goto fail;
                }
            } else if (strcmp(ks, "max_tokens") == 0 || strcmp(ks, "max_completion_tokens") == 0) {
                if (!j_read_null(&j)) {
                    int64_t v = 0;
                    if (!j_read_i64(&j, &v) || v < 1 || v > 1048576) {
                        oai_buf_free(&key);
                        j_err(&j, "max_tokens must be integer in 1..1048576");
                        goto fail;
                    }
                    tmp.max_tokens = (uint32_t)v;
                    tmp.has_max_tokens = true;
                }
            } else if (strcmp(ks, "temperature") == 0) {
                if (!j_read_null(&j)) {
                    double v = 0.0;
                    if (!j_read_double(&j, &v) || v < 0.0 || v > 100.0 ||
                        (v > 0.0 && (float)v == 0.0f)) {
                        oai_buf_free(&key);
                        j_err(&j, "temperature must be 0 or representable positive float in 0..100");
                        goto fail;
                    }
                    tmp.sampling.temperature = (float)v;
                    tmp.has_temperature = true;
                }
            } else if (strcmp(ks, "top_p") == 0) {
                if (!j_read_null(&j)) {
                    double v = 0.0;
                    if (!j_read_double(&j, &v) || v < 0.0 || v > 1.0 ||
                        (v > 0.0 && (float)v == 0.0f)) {
                        oai_buf_free(&key);
                        j_err(&j, "top_p must be 0 or representable positive float in 0..1");
                        goto fail;
                    }
                    tmp.sampling.top_p = (float)v;
                    tmp.has_top_p = true;
                }
            } else if (strcmp(ks, "top_k") == 0) {
                if (!j_read_null(&j)) {
                    int64_t v = 0;
                    if (!j_read_i64(&j, &v) || v < 0 || v > (int64_t)UINT32_MAX) {
                        oai_buf_free(&key);
                        j_err(&j, "top_k must be non-negative integer");
                        goto fail;
                    }
                    tmp.sampling.top_k = (uint32_t)v;
                    tmp.has_top_k = true;
                }
            } else if (strcmp(ks, "min_p") == 0) {
                if (!j_read_null(&j)) {
                    double v = 0.0;
                    if (!j_read_double(&j, &v) || v < 0.0 || v > 1.0 ||
                        (v > 0.0 && (float)v == 0.0f)) {
                        oai_buf_free(&key);
                        j_err(&j, "min_p must be 0 or representable positive float in 0..1");
                        goto fail;
                    }
                    tmp.sampling.min_p = (float)v;
                    tmp.has_min_p = true;
                }
            } else if (strcmp(ks, "seed") == 0) {
                if (!j_read_null(&j)) {
                    int64_t v = 0;
                    if (!j_read_i64(&j, &v)) {
                        oai_buf_free(&key);
                        goto fail;
                    }
                    tmp.sampling.seed = (uint64_t)v;
                    tmp.sampling.reseed = true;
                    tmp.has_seed = true;
                }
            } else if (strcmp(ks, "stream") == 0) {
                if (!j_read_null(&j) && !j_read_bool(&j, &tmp.stream)) {
                    oai_buf_free(&key);
                    goto fail;
                }
            } else if (strcmp(ks, "stream_options") == 0) {
                if (!parse_stream_options(&j, &tmp)) {
                    oai_buf_free(&key);
                    goto fail;
                }
            } else if (strcmp(ks, "stop") == 0) {
                if (!parse_stop_field(&j, &tmp)) {
                    oai_buf_free(&key);
                    goto fail;
                }
            } else if (strcmp(ks, "n") == 0) {
                if (!j_read_null(&j)) {
                    int64_t v = 1;
                    if (!j_read_i64(&j, &v) || v != 1) {
                        oai_buf_free(&key);
                        j_err(&j, "only n=1 is supported");
                        goto fail;
                    }
                }
            } else if (strcmp(ks, "best_of") == 0) {
                if (!j_read_null(&j)) {
                    int64_t v = 1;
                    if (!j_read_i64(&j, &v) || v != 1) {
                        oai_buf_free(&key);
                        j_err(&j, "only best_of=1 is supported");
                        goto fail;
                    }
                }
            } else if (strcmp(ks, "presence_penalty") == 0 ||
                       strcmp(ks, "frequency_penalty") == 0) {
                if (!j_read_null(&j)) {
                    double v = 0.0;
                    if (!j_read_double(&j, &v)) {
                        oai_buf_free(&key);
                        goto fail;
                    }
                    if (v != 0.0) {
                        char ebuf[128];
                        snprintf(ebuf, sizeof(ebuf),
                                 "unsupported non-zero parameter '%s'", ks);
                        oai_buf_free(&key);
                        j_err(&j, ebuf);
                        goto fail;
                    }
                }
            } else if (strcmp(ks, "logprobs") == 0) {
                if (!j_read_null(&j)) {
                    char pc = '\0';
                    bool ok_noop = false;
                    if (j_peek(&j, &pc)) {
                        if (pc == 'f') {
                            bool bv = false;
                            if (j_read_bool(&j, &bv) && !bv) ok_noop = true;
                        } else if (pc == '0') {
                            int64_t iv = -1;
                            if (j_read_i64(&j, &iv) && iv == 0) ok_noop = true;
                        }
                    }
                    if (!ok_noop) {
                        oai_buf_free(&key);
                        j_err(&j, "unsupported parameter 'logprobs'");
                        goto fail;
                    }
                }
            } else if (strcmp(ks, "echo") == 0) {
                if (!j_read_null(&j)) {
                    bool bv = false;
                    if (!j_read_bool(&j, &bv) || bv) {
                        oai_buf_free(&key);
                        j_err(&j, "unsupported parameter 'echo'");
                        goto fail;
                    }
                }
            } else if (strcmp(ks, "response_format") == 0) {
                if (!j_read_null(&j)) {
                    /* Allow default {"type":"text"}; reject json_object / json_schema explicitly. */
                    char pc = '\0';
                    if (!j_peek(&j, &pc) || pc != '{') {
                        oai_buf_free(&key);
                        j_err(&j, "'response_format' must be an object or null");
                        goto fail;
                    }
                    j.pos++;
                    oai_buf rk, rv;
                    oai_buf_init(&rk);
                    oai_buf_init(&rv);
                    bool is_plain_text = false;
                    bool ok_obj = true;
                    if (!(j_peek(&j, &pc) && pc == '}')) {
                        for (;;) {
                            if (!j_read_string(&j, &rk) || !j_peek(&j, &pc) || pc != ':') {
                                ok_obj = false;
                                break;
                            }
                            j.pos++;
                            if (rk.data && strcmp(rk.data, "type") == 0) {
                                if (!j_read_string(&j, &rv)) {
                                    ok_obj = false;
                                    break;
                                }
                                is_plain_text = (rv.data && strcmp(rv.data, "text") == 0);
                            } else if (!j_skip_value(&j)) {
                                ok_obj = false;
                                break;
                            }
                            if (!j_peek(&j, &pc)) {
                                ok_obj = false;
                                break;
                            }
                            if (pc == ',') {
                                j.pos++;
                                continue;
                            }
                            if (pc == '}') break;
                            ok_obj = false;
                            break;
                        }
                    }
                    if (ok_obj) j.pos++;
                    oai_buf_free(&rk);
                    oai_buf_free(&rv);
                    if (!ok_obj || !is_plain_text) {
                        oai_buf_free(&key);
                        j_err(&j, "unsupported 'response_format' (only type=\"text\" is supported)");
                        goto fail;
                    }
                }
            } else if (strcmp(ks, "tools") == 0 || strcmp(ks, "tool_choice") == 0 ||
                       strcmp(ks, "functions") == 0 || strcmp(ks, "function_call") == 0 ||
                       strcmp(ks, "top_logprobs") == 0 || strcmp(ks, "logit_bias") == 0 ||
                       strcmp(ks, "suffix") == 0) {
                if (!j_read_null(&j)) {
                    char ebuf[128];
                    snprintf(ebuf, sizeof(ebuf), "unsupported parameter '%s'", ks);
                    oai_buf_free(&key);
                    j_err(&j, ebuf);
                    goto fail;
                }
            } else {
                if (!j_skip_value(&j)) {
                    oai_buf_free(&key);
                    goto fail;
                }
            }

            if (!j_peek(&j, &c)) {
                oai_buf_free(&key);
                j_err(&j, "unterminated JSON object");
                goto fail;
            }
            if (c == ',') {
                j.pos++;
                continue;
            }
            if (c == '}') break;
            oai_buf_free(&key);
            j_err(&j, "expected ',' or '}'");
            goto fail;
        }
    }
    j.pos++; /* consume '}' */
    oai_buf_free(&key);

    j_ws(&j);
    if (j.pos != j.len) {
        j_err(&j, "trailing data after JSON object");
        goto fail;
    }

    if (is_chat) {
        if (tmp.num_messages == 0U) {
            j_err(&j, "missing required field 'messages'");
            goto fail;
        }
    } else {
        if (!tmp.prompt) {
            j_err(&j, "missing required field 'prompt'");
            goto fail;
        }
    }

    *out_req = tmp;
    return true;

fail:
    oai_gen_request_free(&tmp);
    if (err_msg && err_cap > 0U) {
        snprintf(err_msg, err_cap, "%s", j.err[0] ? j.err : "invalid JSON request");
    }
    return false;
}
