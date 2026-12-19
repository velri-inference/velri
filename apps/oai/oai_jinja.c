#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#elif !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "oai_jinja.h"
#include "oai_jinja_casemap.h"

#include <velri/velri.h>

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ---- Arena Allocator (Zero-Leak Single-Sweep Cleanup) ---- */

typedef struct j_chunk {
    struct j_chunk *next;
    size_t used;
    size_t cap;
    alignas(max_align_t) unsigned char data[];
} j_chunk;

typedef struct {
    j_chunk *head;
    size_t total_bytes;
    bool oom;
    bool too_deep; /* a value was nested deeper than JV_MAX_WALK_DEPTH for str/repr */
} j_arena;

static void *j_alloc(j_arena *a, size_t n) {
    if (a->oom) return nullptr;
    if (n == 0U) n = 1U;
    size_t aligned = (n + 7U) & ~(size_t)7U;
    if (aligned > OAI_JINJA_MAX_ARENA || a->total_bytes > OAI_JINJA_MAX_ARENA - aligned) {
        a->oom = true;
        return nullptr;
    }
    if (!a->head || aligned > a->head->cap - a->head->used) {
        size_t cap = aligned > 8192U ? aligned : 8192U;
        j_chunk *c = (j_chunk *)malloc(sizeof(*c) + cap);
        if (!c) {
            a->oom = true;
            return nullptr;
        }
        c->next = a->head;
        c->used = 0U;
        c->cap = cap;
        a->head = c;
    }
    void *p = a->head->data + a->head->used;
    a->head->used += aligned;
    a->total_bytes += aligned;
    return p;
}

static char *j_strdup_n(j_arena *a, const char *s, size_t len) {
    char *p = (char *)j_alloc(a, len + 1U);
    if (!p) return nullptr;
    if (len > 0U) memcpy(p, s, len);
    p[len] = '\0';
    return p;
}

static void j_arena_free(j_arena *a) {
    j_chunk *c = a->head;
    while (c) {
        j_chunk *next = c->next;
        free(c);
        c = next;
    }
    a->head = nullptr;
    a->total_bytes = 0U;
}

/* ---- Runtime Values ---- */

typedef enum {
    JV_NONE = 0,
    JV_UNDEF = 1,
    JV_BOOL = 2,
    JV_INT = 3,
    JV_FLOAT = 4,
    JV_STR = 5,
    JV_LIST = 6,
    JV_DICT = 7,
    JV_MACRO = 8
} jv_kind;

typedef struct jv jv;
typedef struct jv_kv jv_kv;
typedef struct jv_macro jv_macro;

typedef struct {
    jv *items;
    size_t len;
    size_t cap;
    bool is_tuple;
} jv_list;

typedef struct {
    jv_kv *entries;
    size_t len;
    size_t cap;
} jv_dict;

typedef struct {
    const char *ptr;
    size_t len;
    const oai_trust_span *spans; /* nullptr => uniform trust given by `trusted` */
    size_t num_spans;
    bool trusted;
} jv_str;

struct jv {
    jv_kind kind;
    bool untrusted; /* true for values originating from the request */
    union {
        bool b;
        int64_t i;
        double f;
        jv_str s;
        jv_list *list;
        jv_dict *dict;
        jv_macro *macro;
    } u;
};

struct jv_kv {
    const char *key;
    size_t key_len;
    bool key_trusted;
    jv val;
};

static jv jv_none(void) { return (jv){.kind = JV_NONE}; }
static jv jv_undef(void) { return (jv){.kind = JV_UNDEF}; }
static jv jv_bool(bool b) { return (jv){.kind = JV_BOOL, .u.b = b}; }
static jv jv_int(int64_t i) { return (jv){.kind = JV_INT, .u.i = i}; }
static jv jv_float(double f) { return (jv){.kind = JV_FLOAT, .u.f = f}; }

static jv jv_str_view_t(const char *p, size_t n, bool trusted) {
    return (jv){
        .kind = JV_STR,
        .untrusted = !trusted,
        .u.s = {.ptr = p ? p : "", .len = n, .spans = nullptr, .num_spans = 0U, .trusted = trusted},
    };
}

static jv jv_str_view(const char *p, size_t n) { return jv_str_view_t(p, n, true); }

static jv jv_str_copy_t(j_arena *a, const char *p, size_t n, bool trusted) {
    char *c = j_strdup_n(a, p ? p : "", n);
    if (!c) return jv_none();
    return jv_str_view_t(c, n, trusted);
}

static jv jv_str_from_tbuf_consume(j_arena *a, oai_tbuf *tb) {
    char *c = j_strdup_n(a, tb->text.data ? tb->text.data : "", tb->text.len);
    if (!c) {
        oai_tbuf_free(tb);
        return jv_none();
    }
    jv res = jv_str_view_t(c, tb->text.len, true);
    if (tb->num_spans == 0U) {
        res.u.s.trusted = true;
        res.untrusted = false;
    } else if (tb->num_spans == 1U) {
        res.u.s.trusted = tb->spans[0].trusted;
        res.untrusted = !tb->spans[0].trusted;
    } else {
        oai_trust_span *sp = (oai_trust_span *)j_alloc(a, tb->num_spans * sizeof(*sp));
        if (!sp) {
            oai_tbuf_free(tb);
            return jv_none();
        }
        memcpy(sp, tb->spans, tb->num_spans * sizeof(*sp));
        res.u.s.spans = sp;
        res.u.s.num_spans = tb->num_spans;
        res.u.s.trusted = false;
        res.untrusted = true;
    }
    oai_tbuf_free(tb);
    return res;
}

static jv jv_str_slice_t(j_arena *a, jv_str s, size_t start, size_t len) {
    if (len == 0U || !s.spans || s.num_spans == 0U) {
        return jv_str_view_t(s.ptr + start, len, s.trusted);
    }
    size_t end = start + len;
    oai_trust_span *tmp = (oai_trust_span *)j_alloc(a, s.num_spans * sizeof(*tmp));
    if (!tmp) return jv_none();
    size_t n = 0U;
    size_t off = 0U;
    for (size_t i = 0U; i < s.num_spans && off < end; ++i) {
        size_t sp_end = off + s.spans[i].len;
        if (sp_end > start) {
            size_t lo = (off > start) ? off : start;
            size_t hi = (sp_end < end) ? sp_end : end;
            if (hi > lo) {
                if (n > 0U && tmp[n - 1U].trusted == s.spans[i].trusted) {
                    tmp[n - 1U].len += (hi - lo);
                } else {
                    tmp[n++] = (oai_trust_span){.len = hi - lo, .trusted = s.spans[i].trusted};
                }
            }
        }
        off = sp_end;
    }
    if (n == 0U) return jv_str_view_t(s.ptr + start, len, s.trusted);
    if (n == 1U) return jv_str_view_t(s.ptr + start, len, tmp[0].trusted);
    return (jv){
        .kind = JV_STR,
        .untrusted = true,
        .u.s = {.ptr = s.ptr + start, .len = len, .spans = tmp, .num_spans = n, .trusted = false},
    };
}

static bool jv_str_byte_trusted(jv_str s, size_t idx) {
    if (!s.spans || s.num_spans == 0U) return s.trusted;
    size_t off = 0U;
    for (size_t i = 0U; i < s.num_spans; ++i) {
        if (idx < off + s.spans[i].len) return s.spans[i].trusted;
        off += s.spans[i].len;
    }
    return s.trusted;
}

static bool j_grow_array(j_arena *a, void **ptr, size_t len, size_t *cap, size_t elem_sz) {
    if (len < *cap) return true;
    size_t nc = *cap ? *cap * 2U : 4U;
    void *np = j_alloc(a, nc * elem_sz);
    if (!np) return false;
    if (len > 0U && *ptr) memcpy(np, *ptr, len * elem_sz);
    *ptr = np;
    *cap = nc;
    return true;
}

static jv_list *jv_list_new(j_arena *a, size_t cap) {
    jv_list *l = (jv_list *)j_alloc(a, sizeof(*l));
    if (!l) return nullptr;
    l->len = 0U;
    l->cap = cap > 0U ? cap : 4U;
    l->is_tuple = false;
    l->items = (jv *)j_alloc(a, l->cap * sizeof(jv));
    return l->items ? l : nullptr;
}

static bool jv_list_push(j_arena *a, jv_list *l, jv v) {
    void *p = l ? (void *)l->items : nullptr;
    if (!l || !j_grow_array(a, &p, l->len, &l->cap, sizeof(jv))) return false;
    l->items = (jv *)p;
    l->items[l->len++] = v;
    return true;
}

static jv_dict *jv_dict_new(j_arena *a, size_t cap) {
    jv_dict *d = (jv_dict *)j_alloc(a, sizeof(*d));
    if (!d) return nullptr;
    d->len = 0U;
    d->cap = cap > 0U ? cap : 4U;
    d->entries = (jv_kv *)j_alloc(a, d->cap * sizeof(jv_kv));
    return d->entries ? d : nullptr;
}

static bool jv_dict_set_t(j_arena *a, jv_dict *d, const char *k, size_t klen, bool key_trusted,
                          jv v) {
    if (!d) return false;
    for (size_t i = 0U; i < d->len; ++i) {
        if (d->entries[i].key_len == klen && memcmp(d->entries[i].key, k, klen) == 0) {
            d->entries[i].val = v;
            return true;
        }
    }
    void *p = (void *)d->entries;
    if (!j_grow_array(a, &p, d->len, &d->cap, sizeof(jv_kv))) return false;
    d->entries = (jv_kv *)p;
    char *kc = j_strdup_n(a, k, klen);
    if (!kc) return false;
    d->entries[d->len++] =
        (jv_kv){.key = kc, .key_len = klen, .key_trusted = key_trusted, .val = v};
    return true;
}

static bool jv_dict_set(j_arena *a, jv_dict *d, const char *k, size_t klen, jv v) {
    return jv_dict_set_t(a, d, k, klen, true, v);
}

static size_t j_utf8_step(const char *s, size_t len, size_t off) {
    if (off >= len) return 0U;
    unsigned char b = (unsigned char)s[off];
    size_t step = 1U;
    if ((b & 0xE0U) == 0xC0U) step = 2U;
    else if ((b & 0xF0U) == 0xE0U) step = 3U;
    else if ((b & 0xF8U) == 0xF0U) step = 4U;
    return (off + step <= len) ? step : (len - off);
}

static size_t j_utf8_cp_count(const char *s, size_t len) {
    size_t count = 0U;
    for (size_t off = 0U; off < len;) {
        off += j_utf8_step(s, len, off);
        count++;
    }
    return count;
}

static size_t jv_len(jv v) {
    if (v.kind == JV_STR) return j_utf8_cp_count(v.u.s.ptr, v.u.s.len);
    if (v.kind == JV_LIST && v.u.list) return v.u.list->len;
    if (v.kind == JV_DICT && v.u.dict) return v.u.dict->len;
    return 0U;
}

static bool jv_dict_get(const jv_dict *d, const char *k, size_t klen, jv *out) {
    if (!d) return false;
    for (size_t i = 0U; i < d->len; ++i) {
        if (d->entries[i].key_len == klen && memcmp(d->entries[i].key, k, klen) == 0) {
            *out = d->entries[i].val;
            return true;
        }
    }
    return false;
}

static bool jv_truthy(jv v) {
    switch (v.kind) {
    case JV_NONE:
    case JV_UNDEF: return false;
    case JV_BOOL:  return v.u.b;
    case JV_INT:   return v.u.i != 0;
    case JV_FLOAT: return v.u.f != 0.0;
    case JV_STR:   return v.u.s.len > 0U;
    case JV_LIST:  return v.u.list && v.u.list->len > 0U;
    case JV_DICT:  return v.u.dict && v.u.dict->len > 0U;
    case JV_MACRO: return true;
    }
    return false;
}

static bool jv_is_num(jv v) {
    return v.kind == JV_INT || v.kind == JV_FLOAT || v.kind == JV_BOOL;
}

static double jv_as_double(jv v) {
    if (v.kind == JV_FLOAT) return v.u.f;
    if (v.kind == JV_INT) return (double)v.u.i;
    if (v.kind == JV_BOOL) return v.u.b ? 1.0 : 0.0;
    return 0.0;
}

/* Value walkers that recurse (equality, ordering, repr, JSON) stop at JV_MAX_WALK_DEPTH nested
 * containers, so their native stack use is bounded (about 64 small frames) whatever nesting a
 * template builds; deeper values make the operation fail instead of overflowing the stack. */
enum { JV_MAX_WALK_DEPTH = 64 };

static bool jv_equal_depth(jv a, jv b, uint32_t depth, bool *too_deep) {
    if (depth > JV_MAX_WALK_DEPTH) {
        *too_deep = true;
        return false;
    }
    if (jv_is_num(a) && jv_is_num(b)) {
        if (a.kind == JV_FLOAT || b.kind == JV_FLOAT) {
            return jv_as_double(a) == jv_as_double(b);
        }
        int64_t ai = (a.kind == JV_BOOL) ? (int64_t)a.u.b : a.u.i;
        int64_t bi = (b.kind == JV_BOOL) ? (int64_t)b.u.b : b.u.i;
        return ai == bi;
    }
    if (a.kind != b.kind) return false;
    switch (a.kind) {
    case JV_NONE:  return true;
    case JV_BOOL:  return a.u.b == b.u.b;
    case JV_INT:   return a.u.i == b.u.i;
    case JV_FLOAT: return a.u.f == b.u.f;
    case JV_STR:
        return a.u.s.len == b.u.s.len &&
               (a.u.s.len == 0U || memcmp(a.u.s.ptr, b.u.s.ptr, a.u.s.len) == 0);
    case JV_LIST:
        if (!a.u.list || !b.u.list || a.u.list->is_tuple != b.u.list->is_tuple ||
            a.u.list->len != b.u.list->len) {
            return false;
        }
        for (size_t i = 0U; i < a.u.list->len; ++i) {
            if (!jv_equal_depth(a.u.list->items[i], b.u.list->items[i], depth + 1U, too_deep)) {
                return false;
            }
        }
        return true;
    case JV_DICT: {
        if (a.u.dict == b.u.dict) return true;
        if (!a.u.dict || !b.u.dict || a.u.dict->len != b.u.dict->len) return false;
        for (size_t i = 0U; i < a.u.dict->len; ++i) {
            jv bv;
            if (!jv_dict_get(b.u.dict, a.u.dict->entries[i].key, a.u.dict->entries[i].key_len,
                             &bv) ||
                !jv_equal_depth(a.u.dict->entries[i].val, bv, depth + 1U, too_deep)) {
                return false;
            }
        }
        return true;
    }
    case JV_MACRO: return a.u.macro == b.u.macro;
    case JV_UNDEF: return true;
    }
    return false;
}

static int jv_cmp_vals_depth(jv a, jv b, bool case_sensitive, bool *out_ok, uint32_t depth,
                             bool *too_deep) {
    if (depth > JV_MAX_WALK_DEPTH) {
        *too_deep = true;
        *out_ok = false;
        return 0;
    }
    *out_ok = true;
    if (jv_is_num(a) && jv_is_num(b)) {
        if (a.kind == JV_FLOAT || b.kind == JV_FLOAT) {
            double da = jv_as_double(a), db = jv_as_double(b);
            return (da < db) ? -1 : (da > db ? 1 : 0);
        }
        int64_t ai = (a.kind == JV_BOOL) ? (int64_t)a.u.b : a.u.i;
        int64_t bi = (b.kind == JV_BOOL) ? (int64_t)b.u.b : b.u.i;
        return (ai < bi) ? -1 : (ai > bi ? 1 : 0);
    }
    if (a.kind == JV_STR && b.kind == JV_STR) {
        size_t n = (a.u.s.len < b.u.s.len) ? a.u.s.len : b.u.s.len;
        for (size_t i = 0U; i < n; ++i) {
            unsigned char ca = (unsigned char)a.u.s.ptr[i];
            unsigned char cb = (unsigned char)b.u.s.ptr[i];
            if (!case_sensitive) {
                ca = (unsigned char)tolower(ca);
                cb = (unsigned char)tolower(cb);
            }
            if (ca != cb) return (ca < cb) ? -1 : 1;
        }
        return (a.u.s.len < b.u.s.len) ? -1 : (a.u.s.len > b.u.s.len ? 1 : 0);
    }
    if (a.kind == JV_LIST && b.kind == JV_LIST && a.u.list && b.u.list &&
        a.u.list->is_tuple == b.u.list->is_tuple) {
        size_t n = (a.u.list->len < b.u.list->len) ? a.u.list->len : b.u.list->len;
        for (size_t i = 0U; i < n; ++i) {
            if (jv_equal_depth(a.u.list->items[i], b.u.list->items[i], depth + 1U, too_deep)) {
                continue;
            }
            if (*too_deep) {
                *out_ok = false;
                return 0;
            }
            bool elem_ok = false;
            int c = jv_cmp_vals_depth(a.u.list->items[i], b.u.list->items[i], case_sensitive,
                                      &elem_ok, depth + 1U, too_deep);
            if (!elem_ok) {
                *out_ok = false;
                return 0;
            }
            if (c != 0) return c;
        }
        return (a.u.list->len < b.u.list->len) ? -1
             : (a.u.list->len > b.u.list->len) ? 1
                                               : 0;
    }
    *out_ok = false;
    return 0;
}

static size_t format_py_float(double f, char *buf, size_t cap) {
    if (cap < 8U) return 0U;
    if (isnan(f)) {
        memcpy(buf, "nan", 4U);
        return 3U;
    }
    if (isinf(f)) {
        if (f < 0.0) {
            memcpy(buf, "-inf", 5U);
            return 4U;
        }
        memcpy(buf, "inf", 4U);
        return 3U;
    }
    if (f == 0.0) {
        if (signbit(f)) {
            memcpy(buf, "-0.0", 5U);
            return 4U;
        }
        memcpy(buf, "0.0", 4U);
        return 3U;
    }

    bool neg = signbit(f);
    double a = fabs(f);
    char ebuf[64] = {0};
    bool found = false;
    for (int prec = 1; prec <= 17; ++prec) {
        int n = snprintf(ebuf, sizeof(ebuf), "%.*e", prec - 1, a);
        if (n <= 0 || (size_t)n >= sizeof(ebuf)) continue;
        if (strtod(ebuf, nullptr) == a) {
            found = true;
            break;
        }
        /* Handle exact halfway ties where +/- 1 ULP in the last digit still round-trips. */
        char *ep = strchr(ebuf, 'e');
        if (ep && ep > ebuf) {
            char orig = ep[-1];
            if (orig >= '1' && orig <= '9') {
                ep[-1] = (char)(orig - 1);
                if (strtod(ebuf, nullptr) == a) { found = true; break; }
            }
            if (orig >= '0' && orig <= '8') {
                ep[-1] = (char)(orig + 1);
                if (strtod(ebuf, nullptr) == a) { found = true; break; }
            }
            ep[-1] = orig;
        }
    }
    if (!found) {
        int n = snprintf(ebuf, sizeof(ebuf), "%.16e", a);
        if (n <= 0 || (size_t)n >= sizeof(ebuf)) return 0U;
    }

    char digits[32];
    size_t ndig = 0U;
    char *ep = strchr(ebuf, 'e');
    if (!ep) ep = strchr(ebuf, 'E');
    if (!ep) return 0U;
    for (char *p = ebuf; p < ep && ndig + 1U < sizeof(digits); ++p) {
        if (*p >= '0' && *p <= '9') digits[ndig++] = *p;
    }
    while (ndig > 1U && digits[ndig - 1U] == '0') ndig--;
    digits[ndig] = '\0';
    long exp10 = strtol(ep + 1, nullptr, 10);

    size_t out = 0U;
    if (neg && out + 1U < cap) buf[out++] = '-';

    /* Python repr(float): fixed notation for -4 <= exp10 < 16; scientific otherwise. */
    if (exp10 >= -4 && exp10 < 16) {
        if (exp10 >= 0) {
            size_t int_d = (size_t)exp10 + 1U;
            if (int_d >= ndig) {
                for (size_t i = 0U; i < ndig && out + 1U < cap; ++i) buf[out++] = digits[i];
                for (size_t i = ndig; i < int_d && out + 1U < cap; ++i) buf[out++] = '0';
                if (out + 2U < cap) {
                    buf[out++] = '.';
                    buf[out++] = '0';
                }
            } else {
                for (size_t i = 0U; i < int_d && out + 1U < cap; ++i) buf[out++] = digits[i];
                if (out + 1U < cap) buf[out++] = '.';
                for (size_t i = int_d; i < ndig && out + 1U < cap; ++i) buf[out++] = digits[i];
            }
        } else {
            if (out + 2U < cap) {
                buf[out++] = '0';
                buf[out++] = '.';
            }
            for (long z = 0; z < (-exp10 - 1) && out + 1U < cap; ++z) buf[out++] = '0';
            for (size_t i = 0U; i < ndig && out + 1U < cap; ++i) buf[out++] = digits[i];
        }
    } else {
        if (out + 1U < cap) buf[out++] = digits[0];
        if (ndig > 1U) {
            if (out + 1U < cap) buf[out++] = '.';
            for (size_t i = 1U; i < ndig && out + 1U < cap; ++i) buf[out++] = digits[i];
        }
        int en = snprintf(buf + out, cap - out, "e%+03ld", exp10);
        if (en > 0 && (size_t)en < cap - out) out += (size_t)en;
    }
    buf[out] = '\0';
    return out;
}

static bool jv_str_append_py_repr(jv_str s, oai_tbuf *out) {
    bool has_sq = (memchr(s.ptr, '\'', s.len) != nullptr);
    bool has_dq = (memchr(s.ptr, '"', s.len) != nullptr);
    char q = (has_sq && !has_dq) ? '"' : '\'';
    bool q_tr = (!s.spans || s.num_spans == 0U) ? s.trusted : false;
    if (!oai_tbuf_append(out, &q, 1U, q_tr)) return false;
    for (size_t i = 0U; i < s.len; ++i) {
        unsigned char c = (unsigned char)s.ptr[i];
        bool tr = jv_str_byte_trusted(s, i);
        if (c == '\\') {
            if (!oai_tbuf_append(out, "\\\\", 2U, tr)) return false;
        } else if (c == (unsigned char)q) {
            char esc[2] = {'\\', q};
            if (!oai_tbuf_append(out, esc, 2U, tr)) return false;
        } else if (c == '\n') {
            if (!oai_tbuf_append(out, "\\n", 2U, tr)) return false;
        } else if (c == '\r') {
            if (!oai_tbuf_append(out, "\\r", 2U, tr)) return false;
        } else if (c == '\t') {
            if (!oai_tbuf_append(out, "\\t", 2U, tr)) return false;
        } else if (c < 0x20U || c == 0x7FU) {
            char hx[5];
            snprintf(hx, sizeof(hx), "\\x%02x", (unsigned)c);
            if (!oai_tbuf_append(out, hx, 4U, tr)) return false;
        } else {
            if (!oai_tbuf_append(out, s.ptr + i, 1U, tr)) return false;
        }
    }
    return oai_tbuf_append(out, &q, 1U, q_tr);
}

static bool jv_append_py_repr(jv v, oai_tbuf *out, uint32_t depth) {
    if (depth > JV_MAX_WALK_DEPTH) return false;
    bool tr = !v.untrusted;
    char tmp[64];
    switch (v.kind) {
    case JV_NONE:  return oai_tbuf_append_cstr(out, "None", tr);
    case JV_UNDEF: return oai_tbuf_append_cstr(out, "Undefined", tr);
    case JV_BOOL:  return oai_tbuf_append_cstr(out, v.u.b ? "True" : "False", tr);
    case JV_INT: {
        int n = snprintf(tmp, sizeof(tmp), "%lld", (long long)v.u.i);
        return n > 0 && oai_tbuf_append(out, tmp, (size_t)n, tr);
    }
    case JV_FLOAT: {
        size_t n = format_py_float(v.u.f, tmp, sizeof(tmp));
        return n > 0U && oai_tbuf_append(out, tmp, n, tr);
    }
    case JV_STR: return jv_str_append_py_repr(v.u.s, out);
    case JV_LIST: {
        bool is_tup = (v.u.list && v.u.list->is_tuple);
        if (!oai_tbuf_append_cstr(out, is_tup ? "(" : "[", tr)) return false;
        if (v.u.list) {
            for (size_t i = 0U; i < v.u.list->len; ++i) {
                if (i > 0U && !oai_tbuf_append_cstr(out, ", ", tr)) return false;
                if (!jv_append_py_repr(v.u.list->items[i], out, depth + 1U)) return false;
            }
            if (is_tup && v.u.list->len == 1U) {
                if (!oai_tbuf_append_cstr(out, ",", tr)) return false;
            }
        }
        return oai_tbuf_append_cstr(out, is_tup ? ")" : "]", tr);
    }
    case JV_DICT:
        if (!oai_tbuf_append_cstr(out, "{", tr)) return false;
        if (v.u.dict) {
            for (size_t i = 0U; i < v.u.dict->len; ++i) {
                if (i > 0U && !oai_tbuf_append_cstr(out, ", ", tr)) return false;
                jv_str ks = {
                    .ptr = v.u.dict->entries[i].key,
                    .len = v.u.dict->entries[i].key_len,
                    .spans = nullptr,
                    .num_spans = 0U,
                    .trusted = v.u.dict->entries[i].key_trusted,
                };
                if (!jv_str_append_py_repr(ks, out) || !oai_tbuf_append_cstr(out, ": ", tr) ||
                    !jv_append_py_repr(v.u.dict->entries[i].val, out, depth + 1U)) {
                    return false;
                }
            }
        }
        return oai_tbuf_append_cstr(out, "}", tr);
    case JV_MACRO: return oai_tbuf_append_cstr(out, "<macro>", tr);
    }
    return false;
}

static jv jv_to_repr(j_arena *a, jv v) {
    oai_tbuf tmp;
    oai_tbuf_init(&tmp);
    if (!jv_append_py_repr(v, &tmp, 0U)) {
        oai_tbuf_free(&tmp);
        a->too_deep = true; /* fails the evaluation at the next vm_tick / at its end */
        return jv_str_view_t("", 0U, !v.untrusted);
    }
    return jv_str_from_tbuf_consume(a, &tmp);
}

static jv jv_to_str(j_arena *a, jv v) {
    char tmp[64];
    bool tr = !v.untrusted;
    switch (v.kind) {
    case JV_NONE:  return jv_str_view_t("None", 4U, tr);
    case JV_UNDEF: return jv_str_view_t("", 0U, tr);
    case JV_BOOL:  return v.u.b ? jv_str_view_t("True", 4U, tr) : jv_str_view_t("False", 5U, tr);
    case JV_INT: {
        int n = snprintf(tmp, sizeof(tmp), "%lld", (long long)v.u.i);
        return jv_str_copy_t(a, tmp, n > 0 ? (size_t)n : 0U, tr);
    }
    case JV_FLOAT: {
        size_t n = format_py_float(v.u.f, tmp, sizeof(tmp));
        return jv_str_copy_t(a, tmp, n, tr);
    }
    case JV_STR: return v;
    case JV_LIST:
    case JV_DICT:  return jv_to_repr(a, v);
    case JV_MACRO: return jv_str_view_t("", 0U, tr);
    }
    return jv_str_view_t("", 0U, tr);
}

typedef struct {
    int indent;
    bool ensure_ascii;
    bool sort_keys;
    const char *item_sep;
    size_t item_sep_len;
    const char *key_sep;
    size_t key_sep_len;
} jv_json_opts;

static bool append_json_escaped_span(oai_tbuf *out, const char *s, size_t len, bool trusted,
                                     bool ensure_ascii) {
    for (size_t i = 0U; i < len;) {
        unsigned char c = (unsigned char)s[i];
        if (c == '"' || c == '\\') {
            char esc[2] = {'\\', (char)c};
            if (!oai_tbuf_append(out, esc, 2U, trusted)) return false;
            i++;
        } else if (c == '\b') {
            if (!oai_tbuf_append(out, "\\b", 2U, trusted)) return false;
            i++;
        } else if (c == '\f') {
            if (!oai_tbuf_append(out, "\\f", 2U, trusted)) return false;
            i++;
        } else if (c == '\n') {
            if (!oai_tbuf_append(out, "\\n", 2U, trusted)) return false;
            i++;
        } else if (c == '\r') {
            if (!oai_tbuf_append(out, "\\r", 2U, trusted)) return false;
            i++;
        } else if (c == '\t') {
            if (!oai_tbuf_append(out, "\\t", 2U, trusted)) return false;
            i++;
        } else if (c < 0x20U) {
            char hx[7];
            snprintf(hx, sizeof(hx), "\\u%04x", (unsigned)c);
            if (!oai_tbuf_append(out, hx, 6U, trusted)) return false;
            i++;
        } else if (ensure_ascii && c >= 0x80U) {
            size_t step = j_utf8_step(s, len, i);
            uint32_t cp = 0xFFFDU;
            if (step == 2U && ((unsigned char)s[i + 1U] & 0xC0U) == 0x80U) {
                cp = ((uint32_t)(c & 0x1FU) << 6U) | (uint32_t)((unsigned char)s[i + 1U] & 0x3FU);
            } else if (step == 3U && ((unsigned char)s[i + 1U] & 0xC0U) == 0x80U &&
                       ((unsigned char)s[i + 2U] & 0xC0U) == 0x80U) {
                cp = ((uint32_t)(c & 0x0FU) << 12U) |
                     ((uint32_t)((unsigned char)s[i + 1U] & 0x3FU) << 6U) |
                     (uint32_t)((unsigned char)s[i + 2U] & 0x3FU);
            } else if (step == 4U && ((unsigned char)s[i + 1U] & 0xC0U) == 0x80U &&
                       ((unsigned char)s[i + 2U] & 0xC0U) == 0x80U &&
                       ((unsigned char)s[i + 3U] & 0xC0U) == 0x80U) {
                cp = ((uint32_t)(c & 0x07U) << 18U) |
                     ((uint32_t)((unsigned char)s[i + 1U] & 0x3FU) << 12U) |
                     ((uint32_t)((unsigned char)s[i + 2U] & 0x3FU) << 6U) |
                     (uint32_t)((unsigned char)s[i + 3U] & 0x3FU);
            }
            if (cp <= 0xFFFFU) {
                char hx[7];
                snprintf(hx, sizeof(hx), "\\u%04x", (unsigned)cp);
                if (!oai_tbuf_append(out, hx, 6U, trusted)) return false;
            } else if (cp <= 0x10FFFFU) {
                uint32_t u = cp - 0x10000U;
                uint32_t hi = 0xD800U + (u >> 10U);
                uint32_t lo = 0xDC00U + (u & 0x3FFU);
                char hx[13];
                snprintf(hx, sizeof(hx), "\\u%04x\\u%04x", (unsigned)hi, (unsigned)lo);
                if (!oai_tbuf_append(out, hx, 12U, trusted)) return false;
            }
            i += step;
        } else {
            if (!oai_tbuf_append(out, s + i, 1U, trusted)) return false;
            i++;
        }
    }
    return true;
}

static bool jv_str_append_json(jv_str s, oai_tbuf *out, bool ensure_ascii) {
    bool q_tr = (!s.spans || s.num_spans == 0U) ? s.trusted : false;
    if (!oai_tbuf_append(out, "\"", 1U, q_tr)) return false;
    if (!s.spans || s.num_spans == 0U) {
        if (!append_json_escaped_span(out, s.ptr, s.len, s.trusted, ensure_ascii)) return false;
    } else {
        size_t off = 0U;
        for (size_t i = 0U; i < s.num_spans && off < s.len; ++i) {
            size_t take = s.spans[i].len;
            if (take > s.len - off) take = s.len - off;
            if (!append_json_escaped_span(out, s.ptr + off, take, s.spans[i].trusted,
                                          ensure_ascii)) {
                return false;
            }
            off += take;
        }
    }
    return oai_tbuf_append(out, "\"", 1U, q_tr);
}

static bool append_json_indent(oai_tbuf *out, int indent, uint32_t depth, bool tr) {
    if (indent < 0) return true;
    if (!oai_tbuf_append(out, "\n", 1U, tr)) return false;
    size_t spaces = (size_t)indent * (size_t)depth;
    static const char k_sp[] = "                                ";
    while (spaces > 0U) {
        size_t take = (spaces < 32U) ? spaces : 32U;
        if (!oai_tbuf_append(out, k_sp, take, tr)) return false;
        spaces -= take;
    }
    return true;
}

static bool jv_to_json(jv v, oai_tbuf *out, uint32_t depth, const jv_json_opts *opts,
                       bool *out_undef) {
    if (depth > JV_MAX_WALK_DEPTH) return false;
    bool tr = !v.untrusted;
    char nbuf[64];
    switch (v.kind) {
    case JV_UNDEF:
        if (out_undef) *out_undef = true;
        return false;
    case JV_NONE:
    case JV_MACRO: return oai_tbuf_append_cstr(out, "null", tr);
    case JV_BOOL:  return oai_tbuf_append_cstr(out, v.u.b ? "true" : "false", tr);
    case JV_INT: {
        int n = snprintf(nbuf, sizeof(nbuf), "%lld", (long long)v.u.i);
        return n > 0 && oai_tbuf_append(out, nbuf, (size_t)n, tr);
    }
    case JV_FLOAT: {
        size_t n = format_py_float(v.u.f, nbuf, sizeof(nbuf));
        return n > 0U && oai_tbuf_append(out, nbuf, n, tr);
    }
    case JV_STR: return jv_str_append_json(v.u.s, out, opts->ensure_ascii);
    case JV_LIST:
        if (!v.u.list || v.u.list->len == 0U) return oai_tbuf_append_cstr(out, "[]", tr);
        if (!oai_tbuf_append_cstr(out, "[", tr)) return false;
        for (size_t i = 0U; i < v.u.list->len; ++i) {
            if (i > 0U) {
                if (!oai_tbuf_append(out, opts->item_sep, opts->item_sep_len, tr)) return false;
            }
            if (opts->indent >= 0 && !append_json_indent(out, opts->indent, depth + 1U, tr)) {
                return false;
            }
            if (!jv_to_json(v.u.list->items[i], out, depth + 1U, opts, out_undef)) return false;
        }
        if (opts->indent >= 0 && !append_json_indent(out, opts->indent, depth, tr)) return false;
        return oai_tbuf_append_cstr(out, "]", tr);
    case JV_DICT: {
        if (!v.u.dict || v.u.dict->len == 0U) return oai_tbuf_append_cstr(out, "{}", tr);
        size_t dlen = v.u.dict->len;
        size_t stack_idx[64];
        size_t *order = stack_idx;
        if (opts->sort_keys) {
            if (dlen > 64U) {
                order = (size_t *)malloc(dlen * sizeof(size_t));
                if (!order) return false;
            }
            for (size_t i = 0U; i < dlen; ++i) order[i] = i;
            for (size_t i = 1U; i < dlen; ++i) {
                size_t cur = order[i];
                const jv_kv *ce = &v.u.dict->entries[cur];
                size_t j = i;
                while (j > 0U) {
                    const jv_kv *pe = &v.u.dict->entries[order[j - 1U]];
                    size_t ml = (pe->key_len < ce->key_len) ? pe->key_len : ce->key_len;
                    int cmp = (ml > 0U) ? memcmp(pe->key, ce->key, ml) : 0;
                    if (cmp == 0) cmp = (pe->key_len < ce->key_len) ? -1
                                      : (pe->key_len > ce->key_len) ? 1
                                                                    : 0;
                    if (cmp <= 0) break;
                    order[j] = order[j - 1U];
                    j--;
                }
                order[j] = cur;
            }
        }
        bool ok = oai_tbuf_append_cstr(out, "{", tr);
        for (size_t i = 0U; ok && i < dlen; ++i) {
            size_t ei = opts->sort_keys ? order[i] : i;
            if (i > 0U) {
                ok = oai_tbuf_append(out, opts->item_sep, opts->item_sep_len, tr);
            }
            if (ok && opts->indent >= 0) {
                ok = append_json_indent(out, opts->indent, depth + 1U, tr);
            }
            if (ok) {
                jv_str ks = {
                    .ptr = v.u.dict->entries[ei].key,
                    .len = v.u.dict->entries[ei].key_len,
                    .spans = nullptr,
                    .num_spans = 0U,
                    .trusted = v.u.dict->entries[ei].key_trusted,
                };
                ok = jv_str_append_json(ks, out, opts->ensure_ascii) &&
                     oai_tbuf_append(out, opts->key_sep, opts->key_sep_len, tr) &&
                     jv_to_json(v.u.dict->entries[ei].val, out, depth + 1U, opts, out_undef);
            }
        }
        if (ok && opts->indent >= 0) {
            ok = append_json_indent(out, opts->indent, depth, tr);
        }
        if (ok) ok = oai_tbuf_append_cstr(out, "}", tr);
        if (opts->sort_keys && order != stack_idx) free(order);
        return ok;
    }
    }
    return false;
}

/* ---- Template Tokenization (Text / Expr / Stmt) ---- */

typedef enum {
    JTOK_TEXT = 0,
    JTOK_EXPR = 1,
    JTOK_STMT = 2
} j_tpl_tok_kind;

typedef struct {
    j_tpl_tok_kind kind;
    const char *ptr;
    size_t len;
} j_tpl_tok;

static bool is_jspace(char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

static bool tokenize_template(j_arena *a, const char *tpl, size_t len, j_tpl_tok **out_toks,
                              size_t *out_n) {
    /* HF ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True):
     * keep_trailing_newline defaults to False in Jinja2 (strips one trailing \r\n or \n). */
    if (len > 0U && tpl[len - 1U] == '\n') {
        len--;
        if (len > 0U && tpl[len - 1U] == '\r') len--;
    }

    size_t cap = 64U, n = 0U;
    j_tpl_tok *toks = (j_tpl_tok *)j_alloc(a, cap * sizeof(*toks));
    if (!toks) return false;

    size_t pos = 0U;
    bool trim_next_all = false;
    bool trim_next_nl = false;
    while (pos < len) {
        size_t tag = pos;
        char kind_ch = '\0';
        while (tag + 1U < len) {
            if (tpl[tag] == '{' &&
                (tpl[tag + 1U] == '{' || tpl[tag + 1U] == '%' || tpl[tag + 1U] == '#')) {
                kind_ch = tpl[tag + 1U];
                break;
            }
            tag++;
        }
        if (kind_ch == '\0') tag = len;

        /* Emit preceding text slice with HF trim_blocks=True + lstrip_blocks=True semantics. */
        size_t t_start = pos, t_end = tag;
        if (trim_next_all) {
            while (t_start < t_end && is_jspace(tpl[t_start])) t_start++;
            trim_next_all = false;
            trim_next_nl = false;
        } else if (trim_next_nl) {
            if (t_start < t_end && tpl[t_start] == '\r' && t_start + 1U < t_end &&
                tpl[t_start + 1U] == '\n') {
                t_start += 2U;
            } else if (t_start < t_end && tpl[t_start] == '\n') {
                t_start += 1U;
            }
            trim_next_nl = false;
        }

        bool ltrim = (kind_ch != '\0' && tag + 2U < len && tpl[tag + 2U] == '-');
        bool lkeep = (kind_ch != '\0' && tag + 2U < len && tpl[tag + 2U] == '+');
        if (ltrim) {
            while (t_end > t_start && is_jspace(tpl[t_end - 1U])) t_end--;
        } else if (!lkeep && (kind_ch == '%' || kind_ch == '#')) {
            /* lstrip_blocks=True: strip leading spaces/tabs on the same line before {% / {#. */
            size_t scan = t_end;
            while (scan > t_start && (tpl[scan - 1U] == ' ' || tpl[scan - 1U] == '\t')) {
                scan--;
            }
            if (scan == t_start && (scan == 0U || tpl[scan - 1U] == '\n')) {
                t_end = scan;
            } else if (scan > t_start && tpl[scan - 1U] == '\n') {
                t_end = scan;
            }
        }
        if (t_end > t_start) {
            void *tp = (void *)toks;
            if (!j_grow_array(a, &tp, n, &cap, sizeof(*toks))) return false;
            toks = (j_tpl_tok *)tp;
            toks[n++] = (j_tpl_tok){.kind = JTOK_TEXT, .ptr = tpl + t_start, .len = t_end - t_start};
        }
        if (kind_ch == '\0') break;

        /* Find matching closing delimiter while skipping quoted strings and nested `{ ... }`
         * dict literals inside `{{ ... }}` / `{% ... %}`. */
        char close_ch = (kind_ch == '{') ? '}' : kind_ch;
        size_t body_start = tag + 2U + ((ltrim || lkeep) ? 1U : 0U);
        size_t p = body_start;
        char in_q = '\0';
        uint32_t brace_depth = 0U;
        bool found = false;
        while (p + 1U < len) {
            if (kind_ch != '#') {
                if (in_q) {
                    if (tpl[p] == '\\' && p + 1U < len) {
                        p += 2U;
                        continue;
                    }
                    if (tpl[p] == in_q) in_q = '\0';
                    p++;
                    continue;
                }
                if (tpl[p] == '\'' || tpl[p] == '"') {
                    in_q = tpl[p++];
                    continue;
                }
                if (kind_ch == '{') {
                    if (tpl[p] == '{') {
                        brace_depth++;
                        p++;
                        continue;
                    }
                    if (tpl[p] == '}' && brace_depth > 0U) {
                        brace_depth--;
                        p++;
                        continue;
                    }
                }
            }
            if (brace_depth == 0U && tpl[p] == close_ch && tpl[p + 1U] == '}') {
                found = true;
                break;
            }
            p++;
        }
        if (!found) return false;

        size_t body_end = p;
        bool rtrim = (body_end > body_start && tpl[body_end - 1U] == '-');
        bool rkeep = (body_end > body_start && tpl[body_end - 1U] == '+');
        if (rtrim || rkeep) body_end--;
        trim_next_all = rtrim;
        trim_next_nl = (!rtrim && !rkeep && (kind_ch == '%' || kind_ch == '#'));
        pos = p + 2U;

        if (kind_ch == '#') continue;

        while (body_start < body_end && is_jspace(tpl[body_start])) body_start++;
        while (body_end > body_start && is_jspace(tpl[body_end - 1U])) body_end--;

        /* Handle {% raw %}...{% endraw %} directly in the template tokenizer. */
        if (kind_ch == '%' && body_end - body_start == 3U &&
            memcmp(tpl + body_start, "raw", 3U) == 0) {
            size_t rstart = pos;
            if (trim_next_all) {
                while (rstart < len && is_jspace(tpl[rstart])) rstart++;
                trim_next_all = false;
                trim_next_nl = false;
            } else if (trim_next_nl) {
                if (rstart + 1U < len && tpl[rstart] == '\r' && tpl[rstart + 1U] == '\n') rstart += 2U;
                else if (rstart < len && tpl[rstart] == '\n') rstart += 1U;
                trim_next_nl = false;
            }
            size_t scan = rstart;
            bool end_found = false;
            size_t rend = rstart;
            while (scan + 1U < len) {
                if (tpl[scan] == '{' && tpl[scan + 1U] == '%') {
                    size_t bs = scan + 2U;
                    bool eltrim = (bs < len && tpl[bs] == '-');
                    bool elkeep = (bs < len && tpl[bs] == '+');
                    if (eltrim || elkeep) bs++;
                    size_t q = bs;
                    while (q + 1U < len && !(tpl[q] == '%' && tpl[q + 1U] == '}')) q++;
                    if (q + 1U < len) {
                        size_t be = q;
                        bool ertrim = (be > bs && tpl[be - 1U] == '-');
                        bool erkeep = (be > bs && tpl[be - 1U] == '+');
                        if (ertrim || erkeep) be--;
                        while (bs < be && is_jspace(tpl[bs])) bs++;
                        while (be > bs && is_jspace(tpl[be - 1U])) be--;
                        if (be - bs == 6U && memcmp(tpl + bs, "endraw", 6U) == 0) {
                            rend = scan;
                            if (eltrim) {
                                while (rend > rstart && is_jspace(tpl[rend - 1U])) rend--;
                            }
                            trim_next_all = ertrim;
                            trim_next_nl = (!ertrim && !erkeep);
                            pos = q + 2U;
                            end_found = true;
                            break;
                        }
                    }
                }
                scan++;
            }
            if (!end_found) return false;
            if (rend > rstart) {
                void *tp = (void *)toks;
                if (!j_grow_array(a, &tp, n, &cap, sizeof(*toks))) return false;
                toks = (j_tpl_tok *)tp;
                toks[n++] = (j_tpl_tok){.kind = JTOK_TEXT, .ptr = tpl + rstart, .len = rend - rstart};
            }
            continue;
        }

        void *tp = (void *)toks;
        if (!j_grow_array(a, &tp, n, &cap, sizeof(*toks))) return false;
        toks = (j_tpl_tok *)tp;
        toks[n++] = (j_tpl_tok){
            .kind = (kind_ch == '{') ? JTOK_EXPR : JTOK_STMT,
            .ptr = tpl + body_start,
            .len = body_end - body_start,
        };
    }

    *out_toks = toks;
    *out_n = n;
    return true;
}

/* ---- VM State & Scoped Environment ---- */

struct jv_macro {
    const j_tpl_tok *toks;
    size_t body_start;
    size_t body_end;
    const char *param_names[16];
    size_t param_lens[16];
    const char *param_defaults[16];
    size_t param_def_lens[16];
    bool has_default[16];
    size_t n_params;
};

typedef enum {
    JFLOW_NONE = 0,
    JFLOW_BREAK = 1,
    JFLOW_CONTINUE = 2
} j_flow_kind;

typedef struct {
    j_arena arena;
    jv_dict *scopes[OAI_JINJA_MAX_SCOPES];
    uint32_t num_scopes;
    uint32_t steps;
    uint32_t depth;
    uint32_t block_depth;
    uint32_t macro_depth;
    uintptr_t stack_base; /* frame address of oai_jinja_eval: origin of the native stack budget */
    size_t stack_budget;  /* bytes below stack_base this evaluation may use (oai_jinja.h) */
    bool failed;
    j_flow_kind flow;
    jv_macro *pending_caller;
    char err_msg[512];
    int64_t now_unix_sec;
    oai_tbuf *out;
} j_vm;

static void vm_set_err(j_vm *vm, const char *msg) {
    if (vm->err_msg[0] == '\0' && msg && msg[0]) {
        snprintf(vm->err_msg, sizeof(vm->err_msg), "%s", msg);
    }
}

/* Expression, block and macro recursion share one native stack budget, measured in bytes from the
 * evaluation's entry frame. Counting levels per kind cannot bound the sum (a macro restarts the
 * expression and block counters) and frame sizes differ per build (ASan inflates them); the bytes
 * actually used bound every mix. The budget comes from the stack the calling thread really has
 * left (`vm_stack_budget`), so it is far above what realistic templates need on a request thread
 * and still below the stack that exists on any thread, whatever its size. */
static bool vm_stack_ok(j_vm *vm) {
    const uintptr_t here = (uintptr_t)__builtin_frame_address(0);
    const uintptr_t used = (here > vm->stack_base) ? (here - vm->stack_base) : (vm->stack_base - here);
    if (used <= vm->stack_budget) return true;
    vm_set_err(vm, "chat template nesting exceeds the native stack budget");
    vm->failed = true;
    return false;
}

static size_t vm_stack_budget(void) {
    size_t left = 0U;
    if (!oai_thread_stack_remaining(&left)) return OAI_JINJA_FALLBACK_STACK_BYTES;
    const size_t headroom =
        (left / 2U < OAI_JINJA_STACK_HEADROOM_BYTES) ? left / 2U : OAI_JINJA_STACK_HEADROOM_BYTES;
    const size_t budget = left - headroom;
    return (budget < OAI_JINJA_MAX_STACK_BYTES) ? budget : OAI_JINJA_MAX_STACK_BYTES;
}

static bool vm_equal(j_vm *vm, jv a, jv b) {
    bool too_deep = false;
    const bool eq = jv_equal_depth(a, b, 0U, &too_deep);
    if (too_deep) {
        vm_set_err(vm, "chat template value nesting too deep to compare");
        vm->failed = true;
    }
    return eq;
}

/* Python ordering of two values; `*out_ok` false when they are not orderable. Values nested deeper
 * than JV_MAX_WALK_DEPTH fail the evaluation with their own message. */
static int jv_cmp_vals(j_vm *vm, jv a, jv b, bool case_sensitive, bool *out_ok) {
    bool too_deep = false;
    const int c = jv_cmp_vals_depth(a, b, case_sensitive, out_ok, 0U, &too_deep);
    if (too_deep) {
        vm_set_err(vm, "chat template value nesting too deep to compare");
        vm->failed = true;
    }
    return c;
}

static bool vm_tick(j_vm *vm) {
    if (vm->failed || vm->arena.oom || vm->arena.too_deep) {
        if (vm->arena.oom) {
            vm_set_err(vm, "chat template arena limit exceeded");
        } else if (vm->arena.too_deep) {
            vm_set_err(vm, "chat template value nesting too deep to convert to string");
        }
        vm->failed = true;
        return false;
    }
    if (++vm->steps > OAI_JINJA_MAX_STEPS) {
        vm_set_err(vm, "chat template step limit exceeded");
        vm->failed = true;
        return false;
    }
    return true;
}

static bool vm_push_scope(j_vm *vm) {
    if (vm->num_scopes >= OAI_JINJA_MAX_SCOPES) {
        vm_set_err(vm, "chat template scope depth limit exceeded");
        vm->failed = true;
        return false;
    }
    jv_dict *d = jv_dict_new(&vm->arena, 8U);
    if (!d) {
        vm_set_err(vm, "chat template arena limit exceeded");
        vm->failed = true;
        return false;
    }
    vm->scopes[vm->num_scopes++] = d;
    return true;
}

static void vm_pop_scope(j_vm *vm) {
    if (vm->num_scopes > 1U) vm->num_scopes--;
}

static jv vm_get_var(const j_vm *vm, const char *name, size_t len) {
    for (uint32_t i = vm->num_scopes; i > 0U; --i) {
        jv out;
        if (jv_dict_get(vm->scopes[i - 1U], name, len, &out)) {
            return out;
        }
    }
    return jv_undef();
}

static bool vm_set_var(j_vm *vm, const char *name, size_t len, jv val) {
    if (vm->num_scopes == 0U) return false;
    return jv_dict_set(&vm->arena, vm->scopes[vm->num_scopes - 1U], name, len, val);
}

static bool vm_emit_trusted(j_vm *vm, const char *s, size_t len) {
    if (len == 0U) return true;
    if (vm->out->text.len + len > OAI_JINJA_MAX_OUTPUT) {
        vm_set_err(vm, "chat template output size limit exceeded");
        vm->failed = true;
        return false;
    }
    if (!oai_tbuf_append(vm->out, s, len, true)) {
        vm_set_err(vm, "chat template output allocation failed");
        vm->failed = true;
        return false;
    }
    return true;
}

static bool vm_emit_jv_str(j_vm *vm, jv_str s) {
    if (s.len == 0U) return true;
    if (vm->out->text.len + s.len > OAI_JINJA_MAX_OUTPUT) {
        vm_set_err(vm, "chat template output size limit exceeded");
        vm->failed = true;
        return false;
    }
    if (!oai_tbuf_append_spans(vm->out, s.ptr, s.len, s.spans, s.num_spans, s.trusted)) {
        vm_set_err(vm, "chat template output allocation failed");
        vm->failed = true;
        return false;
    }
    return true;
}

/* ---- Expression Parser & Evaluator ---- */

typedef struct {
    j_vm *vm;
    const char *src;
    size_t len;
    size_t pos;
    bool skip;
    bool neg_lit; /* a '-' directly precedes the integer literal parse_primary reads next */
    bool min_lit; /* parse_primary returned INT64_MIN for `-9223372036854775808` (sign included) */
} j_expr;

static void ex_ws(j_expr *e) {
    while (e->pos < e->len && is_jspace(e->src[e->pos])) e->pos++;
}

static bool is_id_start(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

static bool is_id_cont(char c) {
    return is_id_start(c) || (c >= '0' && c <= '9');
}

static bool ex_match_kw(j_expr *e, const char *kw) {
    ex_ws(e);
    size_t kl = strlen(kw);
    if (e->pos + kl > e->len || memcmp(e->src + e->pos, kw, kl) != 0) return false;
    if (e->pos + kl < e->len && is_id_cont(e->src[e->pos + kl])) return false;
    e->pos += kl;
    return true;
}

static bool ex_match_op(j_expr *e, const char *op) {
    ex_ws(e);
    size_t ol = strlen(op);
    if (e->pos + ol > e->len || memcmp(e->src + e->pos, op, ol) != 0) return false;
    e->pos += ol;
    return true;
}

static bool ex_read_ident(j_expr *e, const char **out_p, size_t *out_l) {
    ex_ws(e);
    if (e->pos >= e->len || !is_id_start(e->src[e->pos])) return false;
    size_t start = e->pos++;
    while (e->pos < e->len && is_id_cont(e->src[e->pos])) e->pos++;
    *out_p = e->src + start;
    *out_l = e->pos - start;
    return true;
}

static bool eq_s(const char *p, size_t l, const char *lit) {
    size_t ll = strlen(lit);
    return l == ll && memcmp(p, lit, ll) == 0;
}

static jv parse_expr(j_expr *e);
static jv eval_expr_str(j_vm *vm, const char *s, size_t len);
static bool exec_range(j_vm *vm, const j_tpl_tok *toks, size_t start, size_t end);
static bool eval_in(j_vm *vm, jv needle, jv hay);
static jv py_str_percent_fmt(j_vm *vm, jv_str fmt, jv rhs);

static bool i64_add_checked(int64_t a, int64_t b, int64_t *out) {
    if ((b > 0 && a > INT64_MAX - b) || (b < 0 && a < INT64_MIN - b)) return false;
    *out = a + b;
    return true;
}

static bool i64_sub_checked(int64_t a, int64_t b, int64_t *out) {
    if ((b < 0 && a > INT64_MAX + b) || (b > 0 && a < INT64_MIN + b)) return false;
    *out = a - b;
    return true;
}

static bool i64_mul_checked(int64_t a, int64_t b, int64_t *out) {
    if (a == 0 || b == 0) {
        *out = 0;
        return true;
    }
    if (a > 0) {
        if (b > 0) {
            if (a > INT64_MAX / b) return false;
        } else {
            if (b < INT64_MIN / a) return false;
        }
    } else {
        if (b > 0) {
            if (a < INT64_MIN / b) return false;
        } else {
            if (b < INT64_MAX / a) return false;
        }
    }
    *out = a * b;
    return true;
}

static size_t j_utf8_decode(const char *s, size_t len, size_t off, uint32_t *out_cp) {
    if (off >= len) return 0U;
    unsigned char b0 = (unsigned char)s[off];
    if (b0 < 0x80U) {
        *out_cp = (uint32_t)b0;
        return 1U;
    }
    if ((b0 & 0xE0U) == 0xC0U && off + 1U < len) {
        unsigned char b1 = (unsigned char)s[off + 1U];
        if ((b1 & 0xC0U) == 0x80U) {
            uint32_t cp = ((uint32_t)(b0 & 0x1FU) << 6U) | (uint32_t)(b1 & 0x3FU);
            if (cp >= 0x80U) {
                *out_cp = cp;
                return 2U;
            }
        }
    } else if ((b0 & 0xF0U) == 0xE0U && off + 2U < len) {
        unsigned char b1 = (unsigned char)s[off + 1U];
        unsigned char b2 = (unsigned char)s[off + 2U];
        if ((b1 & 0xC0U) == 0x80U && (b2 & 0xC0U) == 0x80U) {
            uint32_t cp = ((uint32_t)(b0 & 0x0FU) << 12U) | ((uint32_t)(b1 & 0x3FU) << 6U) |
                          (uint32_t)(b2 & 0x3FU);
            if (cp >= 0x800U && !(cp >= 0xD800U && cp <= 0xDFFFU)) {
                *out_cp = cp;
                return 3U;
            }
        }
    } else if ((b0 & 0xF8U) == 0xF0U && off + 3U < len) {
        unsigned char b1 = (unsigned char)s[off + 1U];
        unsigned char b2 = (unsigned char)s[off + 2U];
        unsigned char b3 = (unsigned char)s[off + 3U];
        if ((b1 & 0xC0U) == 0x80U && (b2 & 0xC0U) == 0x80U && (b3 & 0xC0U) == 0x80U) {
            uint32_t cp = ((uint32_t)(b0 & 0x07U) << 18U) | ((uint32_t)(b1 & 0x3FU) << 12U) |
                          ((uint32_t)(b2 & 0x3FU) << 6U) | (uint32_t)(b3 & 0x3FU);
            if (cp >= 0x10000U && cp <= 0x10FFFFU) {
                *out_cp = cp;
                return 4U;
            }
        }
    }
    return 0U;
}

static size_t j_utf8_encode(uint32_t cp, char u[4]) {
    if (cp <= 0x7FU) {
        u[0] = (char)cp;
        return 1U;
    }
    if (cp <= 0x7FFU) {
        u[0] = (char)(0xC0U | (cp >> 6U));
        u[1] = (char)(0x80U | (cp & 0x3FU));
        return 2U;
    }
    if (cp <= 0xFFFFU) {
        u[0] = (char)(0xE0U | (cp >> 12U));
        u[1] = (char)(0x80U | ((cp >> 6U) & 0x3FU));
        u[2] = (char)(0x80U | (cp & 0x3FU));
        return 3U;
    }
    if (cp <= 0x10FFFFU) {
        u[0] = (char)(0xF0U | (cp >> 18U));
        u[1] = (char)(0x80U | ((cp >> 12U) & 0x3FU));
        u[2] = (char)(0x80U | ((cp >> 6U) & 0x3FU));
        u[3] = (char)(0x80U | (cp & 0x3FU));
        return 4U;
    }
    return 0U;
}

/* ---- Python-identical Unicode case semantics (data: oai_jinja_casemap.c) ---- */

typedef enum { JCASE_LOWER, JCASE_UPPER, JCASE_TITLE } j_case_map;

/* Decode the code point that ends at `end` (> lo). Returns its start; invalid bytes decode as
 * U+FFFD, which has no case properties. */
static size_t j_utf8_prev(const char *s, size_t lo, size_t end, uint32_t *cp) {
    size_t i = end - 1U;
    while (i > lo && end - i < 4U && ((unsigned char)s[i] & 0xC0U) == 0x80U) i--;
    uint32_t c = 0U;
    if (j_utf8_decode(s, end, i, &c) != end - i) {
        *cp = 0xFFFDU;
        return end - 1U;
    }
    *cp = c;
    return i;
}

/* CPython `handle_capital_sigma`: the sigma at s[off, off + cplen) lowers to the final form when
 * a cased letter precedes it (skipping case-ignorables) and none follows, within s[lo, hi). */
static bool j_final_sigma(const char *s, size_t lo, size_t hi, size_t off, size_t cplen) {
    bool cased_before = false;
    for (size_t i = off; i > lo;) {
        uint32_t c = 0U;
        i = j_utf8_prev(s, lo, i, &c);
        uint8_t f = oai_uc_flags(c);
        if ((f & OAI_UC_CASE_IGNORABLE) != 0U) continue;
        cased_before = (f & OAI_UC_CASED) != 0U;
        break;
    }
    if (!cased_before) return false;
    for (size_t j = off + cplen; j < hi;) {
        uint32_t c = 0U;
        size_t st = j_utf8_decode(s, hi, j, &c);
        if (st == 0U) return true;
        uint8_t f = oai_uc_flags(c);
        if ((f & OAI_UC_CASE_IGNORABLE) == 0U) return (f & OAI_UC_CASED) == 0U;
        j += st;
    }
    return true;
}

/* Append the full case mapping of the code point `cp` (UTF-8 at s[off, off + step)) with the
 * trust of its first byte. Lowercasing sees final-sigma context within s[lo, hi). */
static bool j_case_cp(oai_tbuf *t, jv_str s, size_t lo, size_t hi, size_t off, size_t step,
                      uint32_t cp, j_case_map map) {
    uint32_t m[3];
    size_t n = 1U;
    if (cp < 0x80U) {
        /* ASCII: lowercase maps A-Z, uppercase and titlecase map a-z. */
        const bool lower_map = (map == JCASE_LOWER);
        const bool hit = lower_map ? (cp >= 'A' && cp <= 'Z') : (cp >= 'a' && cp <= 'z');
        m[0] = hit ? (lower_map ? cp + 0x20U : cp - 0x20U) : cp;
    } else if (map == JCASE_LOWER && cp == 0x3A3U) {
        m[0] = j_final_sigma(s.ptr, lo, hi, off, step) ? 0x3C2U : 0x3C3U;
    } else if (map == JCASE_LOWER) {
        n = oai_uc_map_lower(cp, m);
    } else if (map == JCASE_UPPER) {
        n = oai_uc_map_upper(cp, m);
    } else {
        n = oai_uc_map_title(cp, m);
    }
    bool tr = jv_str_byte_trusted(s, off);
    for (size_t k = 0U; k < n; ++k) {
        char u8[4];
        size_t un = j_utf8_encode(m[k], u8);
        if (un == 0U || !oai_tbuf_append(t, u8, un, tr)) return false;
    }
    return true;
}

/* `str.islower` (want_lower) / `str.isupper`: no code point of the opposite case or titlecase,
 * and at least one of the wanted case. Bytes that are not valid UTF-8 are ignored. */
static bool j_str_is_case(jv_str s, bool want_lower) {
    const unsigned reject = want_lower ? (OAI_UC_UPPER | OAI_UC_TITLE) : (OAI_UC_LOWER | OAI_UC_TITLE);
    const unsigned want = want_lower ? OAI_UC_LOWER : OAI_UC_UPPER;
    bool seen = false;
    for (size_t off = 0U; off < s.len;) {
        uint32_t cp = 0U;
        size_t step = j_utf8_decode(s.ptr, s.len, off, &cp);
        if (step == 0U) {
            off++;
            continue;
        }
        uint8_t f = oai_uc_flags(cp);
        if ((f & reject) != 0U) return false;
        if ((f & want) != 0U) seen = true;
        off += step;
    }
    return seen;
}

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static bool append_utf8_cp(oai_buf *b, uint32_t cp) {
    char u[4];
    size_t n = 0U;
    if (cp <= 0x7FU) {
        u[0] = (char)cp;
        n = 1U;
    } else if (cp <= 0x7FFU) {
        u[0] = (char)(0xC0U | (cp >> 6U));
        u[1] = (char)(0x80U | (cp & 0x3FU));
        n = 2U;
    } else if (cp <= 0xFFFFU) {
        u[0] = (char)(0xE0U | (cp >> 12U));
        u[1] = (char)(0x80U | ((cp >> 6U) & 0x3FU));
        u[2] = (char)(0x80U | (cp & 0x3FU));
        n = 3U;
    } else if (cp <= 0x10FFFFU) {
        u[0] = (char)(0xF0U | (cp >> 18U));
        u[1] = (char)(0x80U | ((cp >> 12U) & 0x3FU));
        u[2] = (char)(0x80U | ((cp >> 6U) & 0x3FU));
        u[3] = (char)(0x80U | (cp & 0x3FU));
        n = 4U;
    } else {
        return false;
    }
    return oai_buf_append(b, u, n);
}

static jv jv_fail(j_vm *vm) {
    vm->failed = true;
    return jv_none();
}

/* Advance a comma-delimited list `(`, `[`, `{` allowing optional trailing comma:
 * returns 1 if another element follows, 0 if closed, -1 on syntax error. */
static int ex_list_next(j_expr *e, const char *close_op, bool *first) {
    ex_ws(e);
    if (*first) {
        *first = false;
        return ex_match_op(e, close_op) ? 0 : 1;
    }
    if (ex_match_op(e, ",")) {
        ex_ws(e);
        return ex_match_op(e, close_op) ? 0 : 1;
    }
    if (ex_match_op(e, close_op)) return 0;
    e->vm->failed = true;
    return -1;
}

static jv parse_string_lit(j_expr *e) {
    char q = e->src[e->pos++];
    oai_buf tmp;
    oai_buf_init(&tmp);
    while (e->pos < e->len && e->src[e->pos] != q) {
        char c = e->src[e->pos++];
        if (c == '\\' && e->pos < e->len) {
            char esc = e->src[e->pos++];
            if (esc == 'x' && e->pos + 2U <= e->len) {
                int h0 = hex_val(e->src[e->pos]), h1 = hex_val(e->src[e->pos + 1U]);
                if (h0 >= 0 && h1 >= 0) {
                    c = (char)((h0 << 4) | h1);
                    e->pos += 2U;
                    if (!oai_buf_append(&tmp, &c, 1U)) { oai_buf_free(&tmp); return jv_fail(e->vm); }
                    continue;
                }
            }
            if (esc == 'u' && e->pos + 4U <= e->len) {
                int h0 = hex_val(e->src[e->pos]), h1 = hex_val(e->src[e->pos + 1U]);
                int h2 = hex_val(e->src[e->pos + 2U]), h3 = hex_val(e->src[e->pos + 3U]);
                if (h0 >= 0 && h1 >= 0 && h2 >= 0 && h3 >= 0) {
                    uint32_t cp = (uint32_t)((h0 << 12) | (h1 << 8) | (h2 << 4) | h3);
                    e->pos += 4U;
                    if (!append_utf8_cp(&tmp, cp)) { oai_buf_free(&tmp); return jv_fail(e->vm); }
                    continue;
                }
            }
            switch (esc) {
            case 'n':  c = '\n'; break;
            case 'r':  c = '\r'; break;
            case 't':  c = '\t'; break;
            case '\\': c = '\\'; break;
            case '\'': c = '\''; break;
            case '"':  c = '"'; break;
            default:   c = esc; break;
            }
        }
        if (!oai_buf_append(&tmp, &c, 1U)) {
            oai_buf_free(&tmp);
            return jv_fail(e->vm);
        }
    }
    if (e->pos >= e->len || e->src[e->pos] != q) {
        oai_buf_free(&tmp);
        return jv_fail(e->vm);
    }
    e->pos++;
    jv res = jv_str_copy_t(&e->vm->arena, tmp.data ? tmp.data : "", tmp.len, true);
    oai_buf_free(&tmp);
    return res;
}

typedef struct {
    jv pos_args[16];
    size_t n_pos;
    const char *kw_names[16];
    size_t kw_lens[16];
    jv kw_vals[16];
    size_t n_kw;
} j_call_args;

static bool parse_call_args(j_expr *e, j_call_args *args) {
    memset(args, 0, sizeof(*args));
    if (!ex_match_op(e, "(")) return false;
    bool first = true;
    int st = 0;
    while ((st = ex_list_next(e, ")", &first)) > 0) {
        if (e->pos >= e->len) {
            e->vm->failed = true;
            return false;
        }
        /* Check for keyword argument `ident = expr` (not `==`). */
        size_t save = e->pos;
        const char *k = nullptr;
        size_t kl = 0U;
        bool is_kw = false;
        if (ex_read_ident(e, &k, &kl)) {
            ex_ws(e);
            if (e->pos < e->len && e->src[e->pos] == '=' &&
                (e->pos + 1U >= e->len || e->src[e->pos + 1U] != '=')) {
                e->pos++;
                is_kw = true;
            }
        }
        if (!is_kw) e->pos = save;
        jv v = parse_expr(e);
        if (e->vm->failed) return false;
        if (is_kw) {
            if (args->n_kw < 16U) {
                args->kw_names[args->n_kw] = k;
                args->kw_lens[args->n_kw] = kl;
                args->kw_vals[args->n_kw] = v;
                args->n_kw++;
            }
        } else if (args->n_pos < 16U) {
            args->pos_args[args->n_pos++] = v;
        }
    }
    return st == 0;
}

static bool call_args_get_kw(const j_call_args *args, const char *name, jv *out) {
    size_t nl = strlen(name);
    for (size_t i = 0U; i < args->n_kw; ++i) {
        if (args->kw_lens[i] == nl && memcmp(args->kw_names[i], name, nl) == 0) {
            *out = args->kw_vals[i];
            return true;
        }
    }
    return false;
}

static jv jv_get_attr_path(jv obj, const char *path, size_t plen) {
    jv cur = obj;
    size_t pos = 0U;
    while (pos < plen) {
        size_t dot = pos;
        while (dot < plen && path[dot] != '.') dot++;
        size_t slen = dot - pos;
        if (cur.kind == JV_DICT && cur.u.dict) {
            jv next;
            if (!jv_dict_get(cur.u.dict, path + pos, slen, &next)) return jv_undef();
            cur = next;
        } else if (cur.kind == JV_LIST && cur.u.list && slen > 0U && path[pos] >= '0' &&
                   path[pos] <= '9') {
            char tmp[32];
            size_t cl = slen < 31U ? slen : 31U;
            memcpy(tmp, path + pos, cl);
            tmp[cl] = '\0';
            long long idx = strtoll(tmp, nullptr, 10);
            if (idx < 0 || (size_t)idx >= cur.u.list->len) return jv_undef();
            cur = cur.u.list->items[idx];
        } else {
            return jv_undef();
        }
        pos = (dot < plen) ? (dot + 1U) : plen;
    }
    return cur;
}

static jv eval_macro_call(j_vm *vm, const jv_macro *m, const j_call_args *args,
                          jv_macro *caller_or_null) {
    if (!m || vm->macro_depth >= OAI_JINJA_MAX_MACRO_DEPTH) {
        vm_set_err(vm, "chat template macro recursion depth limit exceeded");
        return jv_fail(vm);
    }
    if (!vm_stack_ok(vm)) return jv_none();
    if (!vm_push_scope(vm)) return jv_none();

    bool bound[16] = {false};
    for (size_t i = 0U; i < args->n_pos && i < m->n_params; ++i) {
        vm_set_var(vm, m->param_names[i], m->param_lens[i], args->pos_args[i]);
        bound[i] = true;
    }
    for (size_t k = 0U; k < args->n_kw; ++k) {
        for (size_t i = 0U; i < m->n_params; ++i) {
            if (m->param_lens[i] == args->kw_lens[k] &&
                memcmp(m->param_names[i], args->kw_names[k], m->param_lens[i]) == 0) {
                vm_set_var(vm, m->param_names[i], m->param_lens[i], args->kw_vals[k]);
                bound[i] = true;
                break;
            }
        }
    }
    for (size_t i = 0U; i < m->n_params; ++i) {
        if (!bound[i]) {
            jv dv = m->has_default[i]
                        ? eval_expr_str(vm, m->param_defaults[i], m->param_def_lens[i])
                        : jv_undef();
            if (vm->failed) {
                vm_pop_scope(vm);
                return jv_none();
            }
            vm_set_var(vm, m->param_names[i], m->param_lens[i], dv);
        }
    }
    if (caller_or_null) {
        vm_set_var(vm, "caller", 6U, (jv){.kind = JV_MACRO, .u.macro = caller_or_null});
    }

    oai_tbuf cap;
    oai_tbuf_init(&cap);
    oai_tbuf *saved_out = vm->out;
    j_flow_kind saved_flow = vm->flow;
    uint32_t saved_depth = vm->depth;
    uint32_t saved_block_depth = vm->block_depth;
    vm->out = &cap;
    vm->flow = JFLOW_NONE;
    vm->depth = 0U;
    vm->block_depth = 0U;
    vm->macro_depth++;
    bool ok = exec_range(vm, m->toks, m->body_start, m->body_end);
    vm->macro_depth--;
    vm->depth = saved_depth;
    vm->block_depth = saved_block_depth;
    vm->out = saved_out;
    vm->flow = saved_flow;
    vm_pop_scope(vm);
    if (!ok || vm->failed) {
        oai_tbuf_free(&cap);
        return jv_none();
    }
    return jv_str_from_tbuf_consume(&vm->arena, &cap);
}

static bool eval_test(j_vm *vm, jv lhs, const char *test, size_t tl, const j_call_args *args) {
    if (eq_s(test, tl, "defined")) return lhs.kind != JV_UNDEF;
    if (eq_s(test, tl, "undefined")) return lhs.kind == JV_UNDEF;
    if (eq_s(test, tl, "none") || eq_s(test, tl, "None")) return lhs.kind == JV_NONE;
    if (eq_s(test, tl, "string")) return lhs.kind == JV_STR;
    if (eq_s(test, tl, "mapping")) return lhs.kind == JV_DICT;
    if (eq_s(test, tl, "iterable")) {
        return lhs.kind == JV_LIST || lhs.kind == JV_STR || lhs.kind == JV_DICT;
    }
    if (eq_s(test, tl, "sequence")) return lhs.kind == JV_LIST || lhs.kind == JV_STR;
    if (eq_s(test, tl, "number")) {
        return lhs.kind == JV_INT || lhs.kind == JV_FLOAT || lhs.kind == JV_BOOL;
    }
    if (eq_s(test, tl, "integer")) return lhs.kind == JV_INT;
    if (eq_s(test, tl, "float")) return lhs.kind == JV_FLOAT;
    if (eq_s(test, tl, "boolean")) return lhs.kind == JV_BOOL;
    if (eq_s(test, tl, "true") || eq_s(test, tl, "True")) return lhs.kind == JV_BOOL && lhs.u.b;
    if (eq_s(test, tl, "false") || eq_s(test, tl, "False")) return lhs.kind == JV_BOOL && !lhs.u.b;
    if (eq_s(test, tl, "odd")) return lhs.kind == JV_INT && (lhs.u.i & 1) != 0;
    if (eq_s(test, tl, "even")) return lhs.kind == JV_INT && (lhs.u.i & 1) == 0;
    if (eq_s(test, tl, "callable")) return lhs.kind == JV_MACRO;
    if (eq_s(test, tl, "lower")) return j_str_is_case(jv_to_str(&vm->arena, lhs).u.s, true);
    if (eq_s(test, tl, "upper")) return j_str_is_case(jv_to_str(&vm->arena, lhs).u.s, false);
    if ((eq_s(test, tl, "equalto") || eq_s(test, tl, "eq") || eq_s(test, tl, "sameas")) &&
        args && args->n_pos >= 1U) {
        return vm_equal(vm, lhs, args->pos_args[0]);
    }
    if (eq_s(test, tl, "ne") && args && args->n_pos >= 1U) {
        return !vm_equal(vm, lhs, args->pos_args[0]);
    }
    if ((eq_s(test, tl, "lt") || eq_s(test, tl, "lessthan")) && args && args->n_pos >= 1U) {
        bool ok = false;
        int c = jv_cmp_vals(vm, lhs, args->pos_args[0], true, &ok);
        return ok && c < 0;
    }
    if (eq_s(test, tl, "le") && args && args->n_pos >= 1U) {
        bool ok = false;
        int c = jv_cmp_vals(vm, lhs, args->pos_args[0], true, &ok);
        return ok && c <= 0;
    }
    if ((eq_s(test, tl, "gt") || eq_s(test, tl, "greaterthan")) && args && args->n_pos >= 1U) {
        bool ok = false;
        int c = jv_cmp_vals(vm, lhs, args->pos_args[0], true, &ok);
        return ok && c > 0;
    }
    if (eq_s(test, tl, "ge") && args && args->n_pos >= 1U) {
        bool ok = false;
        int c = jv_cmp_vals(vm, lhs, args->pos_args[0], true, &ok);
        return ok && c >= 0;
    }
    if (eq_s(test, tl, "in") && args && args->n_pos >= 1U) {
        return eval_in(vm, lhs, args->pos_args[0]);
    }
    if (eq_s(test, tl, "divisibleby") && args && args->n_pos >= 1U && lhs.kind == JV_INT &&
        args->pos_args[0].kind == JV_INT && args->pos_args[0].u.i != 0) {
        return (lhs.u.i % args->pos_args[0].u.i) == 0;
    }
    return false;
}

static jv str_strip_impl(j_arena *a, jv s, const char *chars, size_t clen, bool do_l, bool do_r) {
    if (s.kind != JV_STR) s = jv_to_str(a, s);
    size_t st = 0U, en = s.u.s.len;
    while (do_l && st < en) {
        char c = s.u.s.ptr[st];
        bool hit = chars ? (memchr(chars, (unsigned char)c, clen) != nullptr) : is_jspace(c);
        if (!hit) break;
        st++;
    }
    while (do_r && en > st) {
        char c = s.u.s.ptr[en - 1U];
        bool hit = chars ? (memchr(chars, (unsigned char)c, clen) != nullptr) : is_jspace(c);
        if (!hit) break;
        en--;
    }
    return jv_str_slice_t(a, s.u.s, st, en - st);
}

typedef enum {
    JCASE_OP_LOWER,
    JCASE_OP_UPPER,
    JCASE_OP_CAPITALIZE,
    JCASE_OP_SWAPCASE,
    JCASE_OP_STR_TITLE,   /* Python `str.title()` */
    JCASE_OP_FILTER_TITLE /* Jinja2 `|title` (`do_title`) */
} j_case_op;

/* Map s[from, hi) code point by code point; final-sigma context spans s[ctx_lo, hi). Bytes that
 * are not valid UTF-8 are copied verbatim. */
static bool j_case_range(oai_tbuf *t, jv_str s, size_t ctx_lo, size_t from, size_t hi,
                         j_case_map map) {
    for (size_t off = from; off < hi;) {
        uint32_t cp = 0U;
        size_t step = j_utf8_decode(s.ptr, hi, off, &cp);
        if (step == 0U) {
            if (!oai_tbuf_append(t, s.ptr + off, 1U, jv_str_byte_trusted(s, off))) return false;
            off++;
            continue;
        }
        if (!j_case_cp(t, s, ctx_lo, hi, off, step, cp, map)) return false;
        off += step;
    }
    return true;
}

/* Characters Jinja2's `title` filter splits words on: the regex `[-\s({\[<]`. */
static bool j_is_title_delim(uint32_t cp) {
    return cp == '-' || cp == '(' || cp == '{' || cp == '[' || cp == '<' ||
           (oai_uc_flags(cp) & OAI_UC_SPACE) != 0U;
}

static bool j_case_title_filter(oai_tbuf *t, jv_str s) {
    for (size_t off = 0U; off < s.len;) {
        uint32_t cp = 0U;
        size_t step = j_utf8_decode(s.ptr, s.len, off, &cp);
        if (step != 0U && j_is_title_delim(cp)) {
            if (!oai_tbuf_append(t, s.ptr + off, step, jv_str_byte_trusted(s, off))) return false;
            off += step;
            continue;
        }
        /* One word: first code point uppercased, the rest lowercased as its own string. */
        size_t first_end = off + (step != 0U ? step : 1U);
        size_t end = first_end;
        while (end < s.len) {
            uint32_t c = 0U;
            size_t st = j_utf8_decode(s.ptr, s.len, end, &c);
            if (st != 0U && j_is_title_delim(c)) break;
            end += (st != 0U ? st : 1U);
        }
        if (step == 0U) {
            if (!oai_tbuf_append(t, s.ptr + off, 1U, jv_str_byte_trusted(s, off))) return false;
        } else if (!j_case_cp(t, s, off, end, off, step, cp, JCASE_UPPER)) {
            return false;
        }
        if (!j_case_range(t, s, first_end, first_end, end, JCASE_LOWER)) return false;
        off = end;
    }
    return true;
}

static jv str_case_impl(j_arena *a, jv s, j_case_op op) {
    if (s.kind != JV_STR) s = jv_to_str(a, s);
    if (s.u.s.len == 0U) return s;
    const jv_str str = s.u.s;
    oai_tbuf tmp;
    oai_tbuf_init(&tmp);
    bool ok = true;
    switch (op) {
    case JCASE_OP_LOWER:
        ok = j_case_range(&tmp, str, 0U, 0U, str.len, JCASE_LOWER);
        break;
    case JCASE_OP_UPPER:
        ok = j_case_range(&tmp, str, 0U, 0U, str.len, JCASE_UPPER);
        break;
    case JCASE_OP_CAPITALIZE: {
        uint32_t cp = 0U;
        size_t step = j_utf8_decode(str.ptr, str.len, 0U, &cp);
        if (step == 0U) {
            step = 1U;
            ok = oai_tbuf_append(&tmp, str.ptr, 1U, jv_str_byte_trusted(str, 0U));
        } else {
            ok = j_case_cp(&tmp, str, 0U, str.len, 0U, step, cp, JCASE_TITLE);
        }
        ok = ok && j_case_range(&tmp, str, 0U, step, str.len, JCASE_LOWER);
        break;
    }
    case JCASE_OP_SWAPCASE:
    case JCASE_OP_STR_TITLE: {
        bool prev_cased = false;
        for (size_t off = 0U; ok && off < str.len;) {
            uint32_t cp = 0U;
            size_t step = j_utf8_decode(str.ptr, str.len, off, &cp);
            const bool valid = (step != 0U);
            const uint8_t f = valid ? oai_uc_flags(cp) : 0U;
            if (!valid) step = 1U;
            if (op == JCASE_OP_SWAPCASE) {
                if ((f & OAI_UC_UPPER) != 0U) {
                    ok = j_case_cp(&tmp, str, 0U, str.len, off, step, cp, JCASE_LOWER);
                } else if ((f & OAI_UC_LOWER) != 0U) {
                    ok = j_case_cp(&tmp, str, 0U, str.len, off, step, cp, JCASE_UPPER);
                } else {
                    ok = oai_tbuf_append(&tmp, str.ptr + off, step, jv_str_byte_trusted(str, off));
                }
            } else if (!valid) {
                ok = oai_tbuf_append(&tmp, str.ptr + off, 1U, jv_str_byte_trusted(str, off));
                prev_cased = false;
            } else {
                ok = j_case_cp(&tmp, str, 0U, str.len, off, step, cp,
                               prev_cased ? JCASE_LOWER : JCASE_TITLE);
                prev_cased = (f & OAI_UC_CASED) != 0U;
            }
            off += step;
        }
        break;
    }
    case JCASE_OP_FILTER_TITLE:
        ok = j_case_title_filter(&tmp, str);
        break;
    }
    if (!ok) {
        oai_tbuf_free(&tmp);
        return jv_none();
    }
    return jv_str_from_tbuf_consume(a, &tmp);
}

static jv str_replace_impl(j_arena *a, jv s, jv old_s, jv new_s, int64_t max_count) {
    if (s.kind != JV_STR) s = jv_to_str(a, s);
    if (old_s.kind != JV_STR) old_s = jv_to_str(a, old_s);
    if (new_s.kind != JV_STR) new_s = jv_to_str(a, new_s);
    if (old_s.u.s.len == 0U || max_count == 0) return s;
    oai_tbuf tmp;
    oai_tbuf_init(&tmp);
    size_t pos = 0U;
    size_t run_start = 0U;
    int64_t replaced = 0;
    while (pos < s.u.s.len) {
        if ((max_count < 0 || replaced < max_count) && pos + old_s.u.s.len <= s.u.s.len &&
            memcmp(s.u.s.ptr + pos, old_s.u.s.ptr, old_s.u.s.len) == 0) {
            if (pos > run_start) {
                jv seg = jv_str_slice_t(a, s.u.s, run_start, pos - run_start);
                if (!oai_tbuf_append_spans(&tmp, seg.u.s.ptr, seg.u.s.len, seg.u.s.spans,
                                           seg.u.s.num_spans, seg.u.s.trusted)) {
                    break;
                }
            }
            if (!oai_tbuf_append_spans(&tmp, new_s.u.s.ptr, new_s.u.s.len, new_s.u.s.spans,
                                       new_s.u.s.num_spans, new_s.u.s.trusted)) {
                break;
            }
            pos += old_s.u.s.len;
            run_start = pos;
            replaced++;
        } else {
            pos++;
        }
    }
    if (pos > run_start) {
        jv seg = jv_str_slice_t(a, s.u.s, run_start, pos - run_start);
        (void)oai_tbuf_append_spans(&tmp, seg.u.s.ptr, seg.u.s.len, seg.u.s.spans,
                                    seg.u.s.num_spans, seg.u.s.trusted);
    }
    return jv_str_from_tbuf_consume(a, &tmp);
}

static bool eval_str_common_op(j_arena *a, jv val, const char *op, size_t ol,
                               const j_call_args *args, bool is_filter, jv *out) {
    const bool has_cs = (args->n_pos > 0U && args->pos_args[0].kind == JV_STR);
    const char *cs = has_cs ? args->pos_args[0].u.s.ptr : nullptr;
    size_t cl = has_cs ? args->pos_args[0].u.s.len : 0U;
    if (eq_s(op, ol, "strip") || (is_filter && eq_s(op, ol, "trim"))) {
        *out = str_strip_impl(a, val, cs, cl, true, true);
        return true;
    }
    if (eq_s(op, ol, "lstrip")) { *out = str_strip_impl(a, val, cs, cl, true, false); return true; }
    if (eq_s(op, ol, "rstrip")) { *out = str_strip_impl(a, val, cs, cl, false, true); return true; }
    if (eq_s(op, ol, "lower"))  { *out = str_case_impl(a, val, JCASE_OP_LOWER); return true; }
    if (eq_s(op, ol, "upper"))  { *out = str_case_impl(a, val, JCASE_OP_UPPER); return true; }
    if (eq_s(op, ol, "capitalize")) { *out = str_case_impl(a, val, JCASE_OP_CAPITALIZE); return true; }
    if (eq_s(op, ol, "title")) {
        *out = str_case_impl(a, val, is_filter ? JCASE_OP_FILTER_TITLE : JCASE_OP_STR_TITLE);
        return true;
    }
    if (!is_filter && eq_s(op, ol, "swapcase")) {
        *out = str_case_impl(a, val, JCASE_OP_SWAPCASE);
        return true;
    }
    if (eq_s(op, ol, "replace") && args->n_pos >= 2U) {
        int64_t cnt = -1;
        if (args->n_pos >= 3U && args->pos_args[2].kind == JV_INT) cnt = args->pos_args[2].u.i;
        *out = str_replace_impl(a, val, args->pos_args[0], args->pos_args[1], cnt);
        return true;
    }
    return false;
}

static bool str_match_affix_one(jv_str obj, jv pat, bool is_end, j_arena *a) {
    jv p = jv_to_str(a, pat);
    if (obj.len < p.u.s.len) return false;
    size_t off = is_end ? (obj.len - p.u.s.len) : 0U;
    return memcmp(obj.ptr + off, p.u.s.ptr, p.u.s.len) == 0;
}

static jv eval_method(j_vm *vm, jv obj, const char *m, size_t ml, const j_call_args *args) {
    if (obj.kind == JV_STR) {
        jv common;
        if (eval_str_common_op(&vm->arena, obj, m, ml, args, false, &common)) return common;
        if ((eq_s(m, ml, "startswith") || eq_s(m, ml, "endswith")) && args->n_pos >= 1U) {
            bool is_end = (m[0] == 'e');
            jv arg0 = args->pos_args[0];
            if (arg0.kind == JV_LIST && arg0.u.list) {
                for (size_t i = 0U; i < arg0.u.list->len; ++i) {
                    if (str_match_affix_one(obj.u.s, arg0.u.list->items[i], is_end, &vm->arena)) {
                        return jv_bool(true);
                    }
                }
                return jv_bool(false);
            }
            return jv_bool(str_match_affix_one(obj.u.s, arg0, is_end, &vm->arena));
        }
        if (eq_s(m, ml, "split") || eq_s(m, ml, "rsplit")) {
            bool is_r = (m[0] == 'r');
            int64_t maxsplit = -1;
            if (args->n_pos >= 2U && args->pos_args[1].kind == JV_INT) maxsplit = args->pos_args[1].u.i;
            jv_list *res = jv_list_new(&vm->arena, 4U);
            if (!res) return jv_fail(vm);
            if (args->n_pos == 0U || args->pos_args[0].kind == JV_NONE) {
                int64_t splits = 0;
                for (size_t p = 0U; p < obj.u.s.len;) {
                    while (p < obj.u.s.len && is_jspace(obj.u.s.ptr[p])) p++;
                    if (p >= obj.u.s.len) break;
                    if (maxsplit >= 0 && splits >= maxsplit) {
                        size_t en = obj.u.s.len;
                        while (en > p && is_jspace(obj.u.s.ptr[en - 1U])) en--;
                        jv_list_push(&vm->arena, res, jv_str_slice_t(&vm->arena, obj.u.s, p, en - p));
                        break;
                    }
                    size_t st = p;
                    while (p < obj.u.s.len && !is_jspace(obj.u.s.ptr[p])) p++;
                    jv_list_push(&vm->arena, res, jv_str_slice_t(&vm->arena, obj.u.s, st, p - st));
                    splits++;
                }
            } else {
                jv sep = jv_to_str(&vm->arena, args->pos_args[0]);
                if (sep.u.s.len == 0U) {
                    jv_list_push(&vm->arena, res, obj);
                } else if (!is_r) {
                    size_t p = 0U, st = 0U;
                    int64_t splits = 0;
                    while (p + sep.u.s.len <= obj.u.s.len && (maxsplit < 0 || splits < maxsplit)) {
                        if (memcmp(obj.u.s.ptr + p, sep.u.s.ptr, sep.u.s.len) == 0) {
                            jv_list_push(&vm->arena, res,
                                         jv_str_slice_t(&vm->arena, obj.u.s, st, p - st));
                            p += sep.u.s.len;
                            st = p;
                            splits++;
                        } else {
                            p++;
                        }
                    }
                    jv_list_push(&vm->arena, res,
                                 jv_str_slice_t(&vm->arena, obj.u.s, st, obj.u.s.len - st));
                } else {
                    /* rsplit: find up to maxsplit separators from right, then emit left-to-right. */
                    jv_list *rev = jv_list_new(&vm->arena, 4U);
                    size_t en = obj.u.s.len;
                    int64_t splits = 0;
                    while (en >= sep.u.s.len && (maxsplit < 0 || splits < maxsplit)) {
                        size_t pos_search = en - sep.u.s.len;
                        bool found = false;
                        for (;;) {
                            if (memcmp(obj.u.s.ptr + pos_search, sep.u.s.ptr, sep.u.s.len) == 0) {
                                found = true;
                                break;
                            }
                            if (pos_search == 0U) break;
                            pos_search--;
                        }
                        if (!found) break;
                        size_t piece_st = pos_search + sep.u.s.len;
                        jv_list_push(&vm->arena, rev,
                                     jv_str_slice_t(&vm->arena, obj.u.s, piece_st, en - piece_st));
                        en = pos_search;
                        splits++;
                    }
                    jv_list_push(&vm->arena, rev, jv_str_slice_t(&vm->arena, obj.u.s, 0U, en));
                    for (size_t i = rev->len; i > 0U; --i) {
                        jv_list_push(&vm->arena, res, rev->items[i - 1U]);
                    }
                }
            }
            return (jv){.kind = JV_LIST, .untrusted = obj.untrusted, .u.list = res};
        }
        if (eq_s(m, ml, "splitlines")) {
            jv_list *res = jv_list_new(&vm->arena, 4U);
            if (!res) return jv_fail(vm);
            bool keepends = (args->n_pos >= 1U && jv_truthy(args->pos_args[0]));
            size_t p = 0U;
            while (p < obj.u.s.len) {
                size_t st = p;
                while (p < obj.u.s.len && obj.u.s.ptr[p] != '\n' && obj.u.s.ptr[p] != '\r') p++;
                size_t line_end = p;
                if (p < obj.u.s.len) {
                    if (obj.u.s.ptr[p] == '\r' && p + 1U < obj.u.s.len && obj.u.s.ptr[p + 1U] == '\n') {
                        p += 2U;
                    } else {
                        p += 1U;
                    }
                }
                size_t en = keepends ? p : line_end;
                jv_list_push(&vm->arena, res, jv_str_slice_t(&vm->arena, obj.u.s, st, en - st));
            }
            return (jv){.kind = JV_LIST, .untrusted = obj.untrusted, .u.list = res};
        }
        return jv_fail(vm);
    }
    if (obj.kind == JV_LIST && obj.u.list) {
        if (obj.u.list->is_tuple) {
            vm_set_err(vm, "tuple object does not support mutating method");
            return jv_fail(vm);
        }
        if (eq_s(m, ml, "append") && args->n_pos >= 1U) {
            if (!jv_list_push(&vm->arena, obj.u.list, args->pos_args[0])) return jv_fail(vm);
            return jv_none();
        }
        if (eq_s(m, ml, "extend") && args->n_pos >= 1U && args->pos_args[0].kind == JV_LIST &&
            args->pos_args[0].u.list) {
            for (size_t i = 0U; i < args->pos_args[0].u.list->len; ++i) {
                if (!jv_list_push(&vm->arena, obj.u.list, args->pos_args[0].u.list->items[i])) {
                    return jv_fail(vm);
                }
            }
            return jv_none();
        }
        if (eq_s(m, ml, "pop")) {
            if (obj.u.list->len == 0U) return jv_fail(vm);
            int64_t idx = (args->n_pos >= 1U && args->pos_args[0].kind == JV_INT)
                              ? args->pos_args[0].u.i
                              : ((int64_t)obj.u.list->len - 1);
            if (idx < 0) idx += (int64_t)obj.u.list->len;
            if (idx < 0 || (size_t)idx >= obj.u.list->len) return jv_fail(vm);
            jv popped = obj.u.list->items[idx];
            for (size_t i = (size_t)idx; i + 1U < obj.u.list->len; ++i) {
                obj.u.list->items[i] = obj.u.list->items[i + 1U];
            }
            obj.u.list->len--;
            return popped;
        }
        return jv_fail(vm);
    }
    if (obj.kind == JV_DICT) {
        if (eq_s(m, ml, "get") && args->n_pos >= 1U) {
            jv key = jv_to_str(&vm->arena, args->pos_args[0]);
            jv val;
            if (jv_dict_get(obj.u.dict, key.u.s.ptr, key.u.s.len, &val)) return val;
            return (args->n_pos >= 2U) ? args->pos_args[1] : jv_none();
        }
        if (eq_s(m, ml, "cycle") && args->n_pos >= 1U) {
            jv idx_v;
            if (jv_dict_get(obj.u.dict, "index0", 6U, &idx_v) && idx_v.kind == JV_INT) {
                size_t ci = (size_t)(idx_v.u.i >= 0 ? idx_v.u.i : 0) % args->n_pos;
                return args->pos_args[ci];
            }
            return args->pos_args[0];
        }
        if (eq_s(m, ml, "update") && args->n_pos >= 1U && args->pos_args[0].kind == JV_DICT &&
            args->pos_args[0].u.dict) {
            for (size_t i = 0U; i < args->pos_args[0].u.dict->len; ++i) {
                const jv_kv *e = &args->pos_args[0].u.dict->entries[i];
                if (!jv_dict_set_t(&vm->arena, obj.u.dict, e->key, e->key_len, e->key_trusted,
                                   e->val)) {
                    return jv_fail(vm);
                }
            }
            return jv_none();
        }
        if (eq_s(m, ml, "pop") && args->n_pos >= 1U && obj.u.dict) {
            jv key = jv_to_str(&vm->arena, args->pos_args[0]);
            for (size_t i = 0U; i < obj.u.dict->len; ++i) {
                if (obj.u.dict->entries[i].key_len == key.u.s.len &&
                    memcmp(obj.u.dict->entries[i].key, key.u.s.ptr, key.u.s.len) == 0) {
                    jv popped = obj.u.dict->entries[i].val;
                    for (size_t j = i; j + 1U < obj.u.dict->len; ++j) {
                        obj.u.dict->entries[j] = obj.u.dict->entries[j + 1U];
                    }
                    obj.u.dict->len--;
                    return popped;
                }
            }
            return (args->n_pos >= 2U) ? args->pos_args[1] : jv_none();
        }
        int dmode = eq_s(m, ml, "keys") ? 0 : (eq_s(m, ml, "values") ? 1 : (eq_s(m, ml, "items") ? 2 : -1));
        if (dmode >= 0) {
            jv_list *res = jv_list_new(&vm->arena, obj.u.dict ? obj.u.dict->len : 0U);
            for (size_t i = 0U; res && obj.u.dict && i < obj.u.dict->len; ++i) {
                jv kv_k = jv_str_view_t(obj.u.dict->entries[i].key, obj.u.dict->entries[i].key_len,
                                        obj.u.dict->entries[i].key_trusted);
                jv kv_v = obj.u.dict->entries[i].val;
                if (dmode == 0) jv_list_push(&vm->arena, res, kv_k);
                else if (dmode == 1) jv_list_push(&vm->arena, res, kv_v);
                else {
                    jv_list *pair = jv_list_new(&vm->arena, 2U);
                    if (pair) pair->is_tuple = true;
                    jv_list_push(&vm->arena, pair, kv_k);
                    jv_list_push(&vm->arena, pair, kv_v);
                    jv_list_push(&vm->arena, res, (jv){.kind = JV_LIST, .untrusted = obj.untrusted, .u.list = pair});
                }
            }
            return (jv){.kind = JV_LIST, .untrusted = obj.untrusted, .u.list = res};
        }
    }
    return jv_fail(vm);
}

static jv_list *jv_to_iter_list(j_vm *vm, jv val) {
    if (val.kind == JV_LIST && val.u.list) return val.u.list;
    if (val.kind == JV_STR) {
        size_t n_cp = j_utf8_cp_count(val.u.s.ptr, val.u.s.len);
        jv_list *l = jv_list_new(&vm->arena, n_cp);
        for (size_t off = 0U; l && off < val.u.s.len;) {
            size_t step = j_utf8_step(val.u.s.ptr, val.u.s.len, off);
            jv_list_push(&vm->arena, l, jv_str_slice_t(&vm->arena, val.u.s, off, step));
            off += step;
        }
        return l;
    }
    if (val.kind == JV_DICT && val.u.dict) {
        jv_list *l = jv_list_new(&vm->arena, val.u.dict->len);
        for (size_t i = 0U; l && i < val.u.dict->len; ++i) {
            jv_list_push(&vm->arena, l,
                         jv_str_view_t(val.u.dict->entries[i].key, val.u.dict->entries[i].key_len,
                                       val.u.dict->entries[i].key_trusted));
        }
        return l;
    }
    return jv_list_new(&vm->arena, 1U);
}

/* ---- round() with CPython semantics ---- */

/* Number of fractional decimal digits in the exact expansion of the finite, non-zero `ax` > 0. */
static int py_frac_digits(double ax) {
    int e = 0;
    double fr = frexp(ax, &e); /* ax = fr * 2^e, fr in [0.5, 1) */
    uint64_t m = (uint64_t)ldexp(fr, 53); /* ax = m * 2^(e - 53), m != 0 */
    int tz = 0;
    while ((m & 1U) == 0U) {
        m >>= 1U;
        tz++;
    }
    int low = e - 53 + tz; /* ax = odd * 2^low */
    return low < 0 ? -low : 0;
}

/* `float.__round__(x, p)`: round the exact binary value to p decimal places, ties to even, then
 * convert the decimal string back to the nearest double. Returns an error message or nullptr. */
static const char *py_float_round(double x, int64_t p, double *out) {
    if (!isfinite(x) || p > 323 || x == 0.0) {
        *out = x;
        return nullptr;
    }
    if (p < -308) {
        *out = copysign(0.0, x);
        return nullptr;
    }
    const double ax = fabs(x);
    const int fd = py_frac_digits(ax);
    if (p >= fd) { /* nothing below the requested place */
        *out = x;
        return nullptr;
    }
    char text[1500];
    int tn = snprintf(text, sizeof(text), "%.*f", fd, ax);
    const char *dot = memchr(text, '.', (size_t)tn);
    const size_t intlen = dot ? (size_t)(dot - text) : (size_t)tn;
    /* digs = leading '0' (absorbs a carry) + integer digits + fractional digits. */
    char digs[1500];
    size_t total = 0U;
    digs[total++] = '0';
    memcpy(digs + total, text, intlen);
    total += intlen;
    if (dot) {
        memcpy(digs + total, dot + 1, (size_t)tn - intlen - 1U);
        total += (size_t)tn - intlen - 1U;
    }
    const int64_t kept = (int64_t)intlen + 1 + p; /* digits that survive rounding */
    if (kept <= 0) { /* below a tenth of the rounding unit */
        *out = copysign(0.0, x);
        return nullptr;
    }
    const size_t k = (size_t)kept;
    bool rest_nonzero = false;
    for (size_t i = k + 1U; i < total; ++i) {
        if (digs[i] != '0') {
            rest_nonzero = true;
            break;
        }
    }
    const bool up = digs[k] > '5' || (digs[k] == '5' && (rest_nonzero || ((digs[k - 1U] - '0') & 1) != 0));
    if (up) {
        size_t i = k;
        while (i > 0U) {
            --i;
            if (digs[i] == '9') {
                digs[i] = '0';
            } else {
                digs[i]++;
                break;
            }
        }
    }
    snprintf(digs + k, sizeof(digs) - k, "e%lld", (long long)(-p));
    double r = strtod(digs, nullptr);
    if (!isfinite(r)) return "rounded value too large to represent";
    *out = copysign(r, x);
    return nullptr;
}

/* Jinja2 `round(value, p, 'ceil'|'floor')`: `func(value * 10**p) / 10**p` evaluated with
 * CPython's int/float rules. Returns an error message or nullptr. */
static const char *py_round_ceil_floor(jv val, int64_t p, bool want_ceil, double *out) {
    static const double exact_pow10[] = {1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,
                                         1e8,  1e9,  1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
                                         1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22};
    const bool is_int = (val.kind == JV_INT || val.kind == JV_BOOL);
    if (is_int && p >= 0) { /* exact integer arithmetic: the quotient is the value itself */
        *out = (double)((val.kind == JV_BOOL) ? (int64_t)val.u.b : val.u.i);
        return nullptr;
    }
    const double x = jv_as_double(val);
    double scale = 0.0;
    if (p < 0) {
        scale = pow(10.0, (double)p);
        if (scale == 0.0) return "division by zero";
    } else if (p <= 22) {
        scale = exact_pow10[p];
    } else if (p <= 308) {
        char ebuf[16];
        snprintf(ebuf, sizeof(ebuf), "1e%d", (int)p);
        scale = strtod(ebuf, nullptr);
    } else {
        return "int too large to convert to float";
    }
    const double prod = x * scale;
    if (!isfinite(prod)) return "cannot convert float infinity or NaN to integer";
    const double n = want_ceil ? ceil(prod) : floor(prod); /* integral, exact */
    if (p < 0) { /* int / float: float division (zero is +0.0, as int 0 converts) */
        *out = (n == 0.0) ? 0.0 : n / scale;
        return nullptr;
    }
    if (n == 0.0) {
        *out = 0.0;
        return nullptr;
    }
    /* int / 10**p is correctly rounded: n * 10^-p as an exact decimal string. */
    char text[400];
    int tn = snprintf(text, sizeof(text), "%.0f", fabs(n));
    snprintf(text + tn, sizeof(text) - (size_t)tn, "e%lld", (long long)(-p));
    *out = copysign(strtod(text, nullptr), n);
    return nullptr;
}

/* ---- int()/float() on strings, as CPython (ASCII digits and whitespace) ---- */

typedef enum { PY_PARSE_BAD, PY_PARSE_OK, PY_PARSE_OVERFLOW } py_parse_status;

static bool py_is_space(char c) {
    const unsigned char u = (unsigned char)c;
    return u == ' ' || (u >= '\t' && u <= '\r') || (u >= 0x1CU && u <= 0x1FU);
}

static void py_strip(const char **s, size_t *n) {
    while (*n > 0U && py_is_space((*s)[0])) {
        (*s)++;
        (*n)--;
    }
    while (*n > 0U && py_is_space((*s)[*n - 1U])) (*n)--;
}

static int py_digit_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'z') return c - 'a' + 10;
    if (c >= 'A' && c <= 'Z') return c - 'A' + 10;
    return 99;
}

/* The `base` argument of the int filter: anything but an int is invalid (-1), as is an int outside
 * 0, 2..36; Python's int(value, base) raises then and the filter retries through float(). */
static int jv_int_base(jv v) {
    if (v.kind != JV_INT || (v.u.i != 0 && (v.u.i < 2 || v.u.i > 36))) return -1;
    return (int)v.u.i;
}

/* Python int(text, base): optional sign, base prefixes (0x/0o/0b), single underscores between
 * digits, surrounding whitespace. Values beyond int64 report PY_PARSE_OVERFLOW. */
static py_parse_status py_parse_int(const char *s, size_t n, int base, int64_t *out) {
    if (base < 0) return PY_PARSE_BAD;
    py_strip(&s, &n);
    bool neg = false;
    if (n > 0U && (s[0] == '+' || s[0] == '-')) {
        neg = (s[0] == '-');
        s++;
        n--;
    }
    int b = base;
    size_t i = 0U;
    bool prefixed = false;
    if (n >= 2U && s[0] == '0') {
        const char pc = (char)(s[1] | 0x20);
        const int pb = (pc == 'x') ? 16 : (pc == 'o') ? 8 : (pc == 'b') ? 2 : 0;
        if (pb != 0 && (base == 0 || base == pb)) {
            b = pb;
            i = 2U;
            prefixed = true;
        }
    }
    bool zero_only = false;
    if (b == 0) {
        b = 10;
        zero_only = (n > 1U && s[0] == '0'); /* "00" is 0, "012" is invalid with base 0 */
    }
    uint64_t mag = 0U;
    bool ovf = false;
    bool prev_digit = false;
    for (; i < n; ++i) {
        if (s[i] == '_') {
            if (!prev_digit && !(prefixed && i == 2U)) return PY_PARSE_BAD;
            prev_digit = false;
            continue;
        }
        const int v = py_digit_val(s[i]);
        if (v >= b) return PY_PARSE_BAD;
        prev_digit = true;
        if (mag > (UINT64_MAX - (uint64_t)v) / (uint64_t)b) ovf = true;
        else mag = mag * (uint64_t)b + (uint64_t)v;
    }
    if (!prev_digit) return PY_PARSE_BAD;
    if (zero_only && (ovf || mag != 0U)) return PY_PARSE_BAD;
    if (ovf || (!neg && mag > (uint64_t)INT64_MAX) || (neg && mag > (uint64_t)INT64_MAX + 1U)) {
        return PY_PARSE_OVERFLOW;
    }
    *out = neg ? (int64_t)(~mag + 1U) : (int64_t)mag;
    return PY_PARSE_OK;
}

/* Copies a digit run into buf, dropping underscores that sit between two digits. */
static size_t py_scan_digits(const char *s, size_t n, size_t *i, char *buf, size_t *o) {
    size_t count = 0U;
    while (*i < n) {
        if (s[*i] >= '0' && s[*i] <= '9') {
            buf[(*o)++] = s[(*i)++];
            count++;
        } else if (s[*i] == '_' && count > 0U && *i + 1U < n && s[*i + 1U] >= '0' && s[*i + 1U] <= '9') {
            (*i)++;
        } else {
            break;
        }
    }
    return count;
}

static bool py_ci_eq(const char *s, size_t n, const char *lit) {
    size_t k = 0U;
    for (; k < n && lit[k] != '\0'; ++k) {
        if ((char)(s[k] | 0x20) != lit[k]) return false;
    }
    return k == n && lit[k] == '\0';
}

/* Python float(text): decimal or inf/infinity/nan, underscores between digits, surrounding
 * whitespace; no hexadecimal. */
static bool py_parse_float(const char *s, size_t n, double *out) {
    py_strip(&s, &n);
    char stack_buf[128];
    char *buf = (n < sizeof(stack_buf)) ? stack_buf : (char *)malloc(n + 1U);
    if (!buf) return false;
    size_t o = 0U;
    size_t i = 0U;
    bool ok = false;
    if (i < n && (s[i] == '+' || s[i] == '-')) buf[o++] = s[i++];
    if (py_ci_eq(s + i, n - i, "inf") || py_ci_eq(s + i, n - i, "infinity") ||
        py_ci_eq(s + i, n - i, "nan")) {
        memcpy(buf + o, s + i, n - i);
        o += n - i;
        ok = true;
    } else {
        size_t digits = py_scan_digits(s, n, &i, buf, &o);
        if (i < n && s[i] == '.') {
            buf[o++] = s[i++];
            digits += py_scan_digits(s, n, &i, buf, &o);
        }
        ok = digits > 0U;
        if (ok && i < n && (s[i] == 'e' || s[i] == 'E')) {
            buf[o++] = s[i++];
            if (i < n && (s[i] == '+' || s[i] == '-')) buf[o++] = s[i++];
            ok = py_scan_digits(s, n, &i, buf, &o) > 0U;
        }
        ok = ok && i == n;
    }
    if (ok) {
        buf[o] = '\0';
        *out = strtod(buf, nullptr);
    }
    if (buf != stack_buf) free(buf);
    return ok;
}

/* int(float) as the int filter sees it: NaN yields the default, beyond int64 is an error. */
static jv py_float_to_int(j_vm *vm, double d, jv def) {
    if (isnan(d)) return def;
    if (!(d >= -9223372036854775808.0 && d < 9223372036854775808.0)) {
        vm_set_err(vm, "integer overflow");
        return jv_fail(vm);
    }
    return jv_int((int64_t)d);
}

static jv eval_filter(j_vm *vm, jv val, const char *f, size_t fl, const j_call_args *args) {
    jv common;
    if (eval_str_common_op(&vm->arena, val, f, fl, args, true, &common)) return common;
    if (eq_s(f, fl, "safe")) return val;
    if (eq_s(f, fl, "string")) return jv_to_str(&vm->arena, val);
    if (eq_s(f, fl, "bool")) return jv_bool(jv_truthy(val));
    if (eq_s(f, fl, "int")) {
        jv def = jv_int(0);
        int base = 10;
        jv kw;
        if (args->n_pos >= 1U) def = args->pos_args[0];
        if (args->n_pos >= 2U) base = jv_int_base(args->pos_args[1]);
        if (call_args_get_kw(args, "default", &kw)) def = kw;
        if (call_args_get_kw(args, "base", &kw)) base = jv_int_base(kw);
        switch (val.kind) {
        case JV_UNDEF:
            vm_set_err(vm, "int filter applied to an undefined value");
            return jv_fail(vm);
        case JV_INT: return val;
        case JV_BOOL: return jv_int(val.u.b ? 1 : 0);
        case JV_FLOAT:
            if (isinf(val.u.f)) {
                vm_set_err(vm, "cannot convert float infinity to integer");
                return jv_fail(vm);
            }
            return py_float_to_int(vm, val.u.f, def);
        case JV_STR: {
            int64_t r = 0;
            const py_parse_status st = py_parse_int(val.u.s.ptr, val.u.s.len, base, &r);
            if (st == PY_PARSE_OVERFLOW) {
                vm_set_err(vm, "integer overflow");
                return jv_fail(vm);
            }
            if (st == PY_PARSE_OK) return jv_int(r);
            double d = 0.0; /* "42.23"|int: int(float(value)); inf/nan fall back to the default */
            if (!py_parse_float(val.u.s.ptr, val.u.s.len, &d) || !isfinite(d)) return def;
            return py_float_to_int(vm, d, def);
        }
        default: return def;
        }
    }
    if (eq_s(f, fl, "float")) {
        jv def = jv_float(0.0);
        jv kw;
        if (args->n_pos >= 1U) def = args->pos_args[0];
        if (call_args_get_kw(args, "default", &kw)) def = kw;
        switch (val.kind) {
        case JV_UNDEF:
            vm_set_err(vm, "float filter applied to an undefined value");
            return jv_fail(vm);
        case JV_FLOAT: return val;
        case JV_INT: return jv_float((double)val.u.i);
        case JV_BOOL: return jv_float(val.u.b ? 1.0 : 0.0);
        case JV_STR: {
            double d = 0.0;
            return py_parse_float(val.u.s.ptr, val.u.s.len, &d) ? jv_float(d) : def;
        }
        default: return def;
        }
    }
    if (eq_s(f, fl, "length") || eq_s(f, fl, "count")) return jv_int((int64_t)jv_len(val));
    if (eq_s(f, fl, "default") || eq_s(f, fl, "d")) {
        bool bool_mode = (args->n_pos >= 2U && jv_truthy(args->pos_args[1]));
        jv kw_bm;
        if (call_args_get_kw(args, "boolean", &kw_bm)) bool_mode = jv_truthy(kw_bm);
        if (val.kind == JV_UNDEF || (bool_mode && !jv_truthy(val))) {
            return (args->n_pos >= 1U) ? args->pos_args[0] : jv_str_view("", 0U);
        }
        return val;
    }
    if (eq_s(f, fl, "first") || eq_s(f, fl, "last")) {
        bool is_last = (f[0] == 'l');
        if (val.kind == JV_LIST && val.u.list && val.u.list->len > 0U) {
            return val.u.list->items[is_last ? (val.u.list->len - 1U) : 0U];
        }
        if (val.kind == JV_STR && val.u.s.len > 0U) {
            if (!is_last) {
                size_t step = j_utf8_step(val.u.s.ptr, val.u.s.len, 0U);
                return jv_str_slice_t(&vm->arena, val.u.s, 0U, step);
            }
            size_t last_off = 0U;
            size_t last_step = 0U;
            for (size_t off = 0U; off < val.u.s.len;) {
                size_t step = j_utf8_step(val.u.s.ptr, val.u.s.len, off);
                last_off = off;
                last_step = step;
                off += step;
            }
            return jv_str_slice_t(&vm->arena, val.u.s, last_off, last_step);
        }
        return jv_undef();
    }
    if (eq_s(f, fl, "reverse")) {
        if (val.kind == JV_LIST && val.u.list) {
            jv_list *rev = jv_list_new(&vm->arena, val.u.list->len);
            for (size_t i = val.u.list->len; rev && i > 0U; --i) {
                jv_list_push(&vm->arena, rev, val.u.list->items[i - 1U]);
            }
            return (jv){.kind = JV_LIST, .untrusted = val.untrusted, .u.list = rev};
        }
        if (val.kind == JV_STR) {
            size_t n_cp = j_utf8_cp_count(val.u.s.ptr, val.u.s.len);
            size_t *offs = (size_t *)j_alloc(&vm->arena, (n_cp + 1U) * sizeof(size_t));
            if (!offs) return jv_fail(vm);
            size_t k = 0U;
            for (size_t off = 0U; off < val.u.s.len;) {
                offs[k++] = off;
                off += j_utf8_step(val.u.s.ptr, val.u.s.len, off);
            }
            offs[k] = val.u.s.len;
            oai_tbuf tmp;
            oai_tbuf_init(&tmp);
            for (size_t i = k; i > 0U; --i) {
                size_t bo = offs[i - 1U];
                size_t bl = offs[i] - bo;
                for (size_t b = 0U; b < bl; ++b) {
                    oai_tbuf_append(&tmp, val.u.s.ptr + bo + b, 1U,
                                    jv_str_byte_trusted(val.u.s, bo + b));
                }
            }
            return jv_str_from_tbuf_consume(&vm->arena, &tmp);
        }
        return val;
    }
    if (eq_s(f, fl, "list")) {
        jv_list *src = jv_to_iter_list(vm, val);
        jv_list *cp = jv_list_new(&vm->arena, src ? src->len : 0U);
        for (size_t i = 0U; cp && src && i < src->len; ++i) {
            jv_list_push(&vm->arena, cp, src->items[i]);
        }
        return (jv){.kind = JV_LIST, .untrusted = val.untrusted, .u.list = cp};
    }
    if (eq_s(f, fl, "items")) {
        if (val.kind != JV_DICT || !val.u.dict) {
            jv_list *empty = jv_list_new(&vm->arena, 1U);
            return (jv){.kind = JV_LIST, .untrusted = val.untrusted, .u.list = empty};
        }
        j_call_args empty_args;
        memset(&empty_args, 0, sizeof(empty_args));
        return eval_method(vm, val, "items", 5U, &empty_args);
    }
    if (eq_s(f, fl, "join")) {
        jv_list *src = jv_to_iter_list(vm, val);
        jv sep = (args->n_pos >= 1U) ? jv_to_str(&vm->arena, args->pos_args[0]) : jv_str_view("", 0U);
        jv kw_attr;
        bool has_attr = call_args_get_kw(args, "attribute", &kw_attr) && kw_attr.kind == JV_STR;
        oai_tbuf tmp;
        oai_tbuf_init(&tmp);
        for (size_t i = 0U; src && i < src->len; ++i) {
            if (i > 0U && sep.u.s.len > 0U) {
                oai_tbuf_append_spans(&tmp, sep.u.s.ptr, sep.u.s.len, sep.u.s.spans,
                                      sep.u.s.num_spans, sep.u.s.trusted);
            }
            jv elem = has_attr ? jv_get_attr_path(src->items[i], kw_attr.u.s.ptr, kw_attr.u.s.len)
                               : src->items[i];
            jv s = jv_to_str(&vm->arena, elem);
            oai_tbuf_append_spans(&tmp, s.u.s.ptr, s.u.s.len, s.u.s.spans, s.u.s.num_spans,
                                  s.u.s.trusted);
        }
        return jv_str_from_tbuf_consume(&vm->arena, &tmp);
    }
    if (eq_s(f, fl, "indent")) {
        jv s = (val.kind == JV_STR) ? val : jv_to_str(&vm->arena, val);
        jv ind_str = jv_str_view("    ", 4U);
        if (args->n_pos >= 1U) {
            if (args->pos_args[0].kind == JV_INT && args->pos_args[0].u.i >= 0) {
                size_t w = (size_t)args->pos_args[0].u.i;
                if (w > 4096U) w = 4096U;
                char *sp = (char *)j_alloc(&vm->arena, w + 1U);
                if (!sp) return jv_fail(vm);
                memset(sp, ' ', w);
                sp[w] = '\0';
                ind_str = jv_str_view_t(sp, w, !args->pos_args[0].untrusted);
            } else if (args->pos_args[0].kind == JV_STR) {
                ind_str = args->pos_args[0];
            }
        }
        jv kw_w, kw_f, kw_b;
        if (call_args_get_kw(args, "width", &kw_w)) {
            if (kw_w.kind == JV_INT && kw_w.u.i >= 0) {
                size_t w = (size_t)kw_w.u.i;
                if (w > 4096U) w = 4096U;
                char *sp = (char *)j_alloc(&vm->arena, w + 1U);
                if (!sp) return jv_fail(vm);
                memset(sp, ' ', w);
                sp[w] = '\0';
                ind_str = jv_str_view_t(sp, w, !kw_w.untrusted);
            } else if (kw_w.kind == JV_STR) {
                ind_str = kw_w;
            }
        }
        bool first_line = (args->n_pos >= 2U && jv_truthy(args->pos_args[1]));
        bool blank_lines = (args->n_pos >= 3U && jv_truthy(args->pos_args[2]));
        if (call_args_get_kw(args, "first", &kw_f)) first_line = jv_truthy(kw_f);
        if (call_args_get_kw(args, "blank", &kw_b)) blank_lines = jv_truthy(kw_b);

        oai_tbuf tmp;
        oai_tbuf_init(&tmp);
        size_t p = 0U;
        size_t line_idx = 0U;
        while (p < s.u.s.len) {
            size_t st = p;
            while (p < s.u.s.len && s.u.s.ptr[p] != '\n') p++;
            size_t content_end = p;
            if (content_end > st && s.u.s.ptr[content_end - 1U] == '\r') content_end--;
            if (p < s.u.s.len && s.u.s.ptr[p] == '\n') p++;
            bool is_blank = (content_end == st);
            bool do_ind = (line_idx == 0U ? first_line : true) && (!is_blank || blank_lines);
            if (do_ind && ind_str.u.s.len > 0U) {
                oai_tbuf_append_spans(&tmp, ind_str.u.s.ptr, ind_str.u.s.len, ind_str.u.s.spans,
                                      ind_str.u.s.num_spans, ind_str.u.s.trusted);
            }
            jv seg = jv_str_slice_t(&vm->arena, s.u.s, st, p - st);
            oai_tbuf_append_spans(&tmp, seg.u.s.ptr, seg.u.s.len, seg.u.s.spans, seg.u.s.num_spans,
                                  seg.u.s.trusted);
            line_idx++;
        }
        return jv_str_from_tbuf_consume(&vm->arena, &tmp);
    }
    if (eq_s(f, fl, "map")) {
        jv_list *src = jv_to_iter_list(vm, val);
        jv_list *res = jv_list_new(&vm->arena, src ? src->len : 0U);
        if (!res) return jv_fail(vm);
        jv kw_attr, kw_def;
        bool has_attr = call_args_get_kw(args, "attribute", &kw_attr) && kw_attr.kind == JV_STR;
        bool has_def = call_args_get_kw(args, "default", &kw_def);
        if (has_attr) {
            for (size_t i = 0U; src && i < src->len; ++i) {
                jv v = jv_get_attr_path(src->items[i], kw_attr.u.s.ptr, kw_attr.u.s.len);
                if (v.kind == JV_UNDEF && has_def) v = kw_def;
                jv_list_push(&vm->arena, res, v);
            }
            return (jv){.kind = JV_LIST, .untrusted = val.untrusted, .u.list = res};
        }
        if (args->n_pos >= 1U && args->pos_args[0].kind == JV_STR) {
            jv fname = args->pos_args[0];
            j_call_args fargs;
            memset(&fargs, 0, sizeof(fargs));
            for (size_t k = 1U; k < args->n_pos && fargs.n_pos < 16U; ++k) {
                fargs.pos_args[fargs.n_pos++] = args->pos_args[k];
            }
            for (size_t k = 0U; k < args->n_kw && fargs.n_kw < 16U; ++k) {
                fargs.kw_names[fargs.n_kw] = args->kw_names[k];
                fargs.kw_lens[fargs.n_kw] = args->kw_lens[k];
                fargs.kw_vals[fargs.n_kw] = args->kw_vals[k];
                fargs.n_kw++;
            }
            for (size_t i = 0U; src && i < src->len; ++i) {
                if (!vm_tick(vm)) return jv_none();
                jv mapped = eval_filter(vm, src->items[i], fname.u.s.ptr, fname.u.s.len, &fargs);
                if (vm->failed) return jv_none();
                jv_list_push(&vm->arena, res, mapped);
            }
            return (jv){.kind = JV_LIST, .untrusted = val.untrusted, .u.list = res};
        }
        return jv_fail(vm);
    }
    if (eq_s(f, fl, "select") || eq_s(f, fl, "reject")) {
        bool is_rej = (f[0] == 'r');
        jv_list *src = jv_to_iter_list(vm, val);
        jv_list *res = jv_list_new(&vm->arena, src ? src->len : 0U);
        if (!res) return jv_fail(vm);
        j_call_args targs;
        memset(&targs, 0, sizeof(targs));
        for (size_t k = 1U; k < args->n_pos && targs.n_pos < 16U; ++k) {
            targs.pos_args[targs.n_pos++] = args->pos_args[k];
        }
        for (size_t i = 0U; src && i < src->len; ++i) {
            bool matched = false;
            if (args->n_pos == 0U) {
                matched = jv_truthy(src->items[i]);
            } else if (args->pos_args[0].kind == JV_STR) {
                matched = eval_test(vm, src->items[i], args->pos_args[0].u.s.ptr,
                                    args->pos_args[0].u.s.len, &targs);
            }
            if (is_rej ? !matched : matched) {
                jv_list_push(&vm->arena, res, src->items[i]);
            }
        }
        return (jv){.kind = JV_LIST, .untrusted = val.untrusted, .u.list = res};
    }
    if (eq_s(f, fl, "selectattr") || eq_s(f, fl, "rejectattr")) {
        if (args->n_pos < 1U || args->pos_args[0].kind != JV_STR) return jv_fail(vm);
        bool is_rej = (f[0] == 'r');
        jv attr = args->pos_args[0];
        jv_list *src = jv_to_iter_list(vm, val);
        jv_list *res = jv_list_new(&vm->arena, src ? src->len : 0U);
        if (!res) return jv_fail(vm);
        j_call_args targs;
        memset(&targs, 0, sizeof(targs));
        for (size_t k = 2U; k < args->n_pos && targs.n_pos < 16U; ++k) {
            targs.pos_args[targs.n_pos++] = args->pos_args[k];
        }
        for (size_t i = 0U; src && i < src->len; ++i) {
            jv av = jv_get_attr_path(src->items[i], attr.u.s.ptr, attr.u.s.len);
            bool matched = false;
            if (args->n_pos == 1U) {
                matched = jv_truthy(av);
            } else if (args->pos_args[1].kind == JV_STR) {
                matched = eval_test(vm, av, args->pos_args[1].u.s.ptr, args->pos_args[1].u.s.len,
                                    &targs);
            }
            if (is_rej ? !matched : matched) {
                jv_list_push(&vm->arena, res, src->items[i]);
            }
        }
        return (jv){.kind = JV_LIST, .untrusted = val.untrusted, .u.list = res};
    }
    if (eq_s(f, fl, "unique")) {
        bool case_sens = false;
        jv kw_cs, kw_attr;
        if (args->n_pos >= 1U) case_sens = jv_truthy(args->pos_args[0]);
        if (call_args_get_kw(args, "case_sensitive", &kw_cs)) case_sens = jv_truthy(kw_cs);
        bool has_attr = (args->n_pos >= 2U && args->pos_args[1].kind == JV_STR);
        if (has_attr) kw_attr = args->pos_args[1];
        if (call_args_get_kw(args, "attribute", &kw_attr) && kw_attr.kind == JV_STR) has_attr = true;
        jv_list *src = jv_to_iter_list(vm, val);
        jv_list *res = jv_list_new(&vm->arena, src ? src->len : 0U);
        jv_list *seen = jv_list_new(&vm->arena, src ? src->len : 0U);
        for (size_t i = 0U; res && seen && src && i < src->len; ++i) {
            jv key = has_attr ? jv_get_attr_path(src->items[i], kw_attr.u.s.ptr, kw_attr.u.s.len)
                              : src->items[i];
            bool dup = false;
            for (size_t j = 0U; j < seen->len; ++j) {
                if (key.kind == JV_STR && seen->items[j].kind == JV_STR && !case_sens) {
                    bool ok = false;
                    if (jv_cmp_vals(vm, key, seen->items[j], false, &ok) == 0 && ok) { dup = true; break; }
                } else if (vm_equal(vm, key, seen->items[j])) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                jv_list_push(&vm->arena, seen, key);
                jv_list_push(&vm->arena, res, src->items[i]);
            }
        }
        return (jv){.kind = JV_LIST, .untrusted = val.untrusted, .u.list = res};
    }
    if (eq_s(f, fl, "sort")) {
        bool rev = (args->n_pos >= 1U && jv_truthy(args->pos_args[0]));
        bool case_sens = (args->n_pos >= 2U && jv_truthy(args->pos_args[1]));
        jv kw_r, kw_cs, kw_attr;
        if (call_args_get_kw(args, "reverse", &kw_r)) rev = jv_truthy(kw_r);
        if (call_args_get_kw(args, "case_sensitive", &kw_cs)) case_sens = jv_truthy(kw_cs);
        bool has_attr = (args->n_pos >= 3U && args->pos_args[2].kind == JV_STR);
        if (has_attr) kw_attr = args->pos_args[2];
        if (call_args_get_kw(args, "attribute", &kw_attr) && kw_attr.kind == JV_STR) has_attr = true;
        jv_list *src = jv_to_iter_list(vm, val);
        jv_list *res = jv_list_new(&vm->arena, src ? src->len : 0U);
        for (size_t i = 0U; res && src && i < src->len; ++i) {
            jv_list_push(&vm->arena, res, src->items[i]);
        }
        /* Stable insertion sort preserving original order for equal keys. */
        for (size_t i = 1U; res && i < res->len; ++i) {
            jv cur = res->items[i];
            jv cur_k = has_attr ? jv_get_attr_path(cur, kw_attr.u.s.ptr, kw_attr.u.s.len) : cur;
            size_t j = i;
            while (j > 0U) {
                jv prev_k = has_attr ? jv_get_attr_path(res->items[j - 1U], kw_attr.u.s.ptr,
                                                        kw_attr.u.s.len)
                                     : res->items[j - 1U];
                bool ok = false;
                int c = jv_cmp_vals(vm, prev_k, cur_k, case_sens, &ok);
                if (vm->failed) return jv_none();
                bool swap = ok && (rev ? (c < 0) : (c > 0));
                if (!swap) break;
                res->items[j] = res->items[j - 1U];
                j--;
            }
            res->items[j] = cur;
        }
        return (jv){.kind = JV_LIST, .untrusted = val.untrusted, .u.list = res};
    }
    if (eq_s(f, fl, "dictsort")) {
        bool case_sens = (args->n_pos >= 1U && jv_truthy(args->pos_args[0]));
        bool by_val = false;
        bool rev = (args->n_pos >= 3U && jv_truthy(args->pos_args[2]));
        if (args->n_pos >= 2U && args->pos_args[1].kind == JV_STR) {
            by_val = eq_s(args->pos_args[1].u.s.ptr, args->pos_args[1].u.s.len, "value");
        }
        jv kw;
        if (call_args_get_kw(args, "case_sensitive", &kw)) case_sens = jv_truthy(kw);
        if (call_args_get_kw(args, "by", &kw) && kw.kind == JV_STR) {
            by_val = eq_s(kw.u.s.ptr, kw.u.s.len, "value");
        }
        if (call_args_get_kw(args, "reverse", &kw)) rev = jv_truthy(kw);
        jv_list *res = jv_list_new(&vm->arena, (val.kind == JV_DICT && val.u.dict) ? val.u.dict->len : 0U);
        if (val.kind == JV_DICT && val.u.dict) {
            for (size_t i = 0U; res && i < val.u.dict->len; ++i) {
                jv_list *pair = jv_list_new(&vm->arena, 2U);
                if (pair) pair->is_tuple = true;
                jv_list_push(&vm->arena, pair,
                             jv_str_view_t(val.u.dict->entries[i].key, val.u.dict->entries[i].key_len,
                                           val.u.dict->entries[i].key_trusted));
                jv_list_push(&vm->arena, pair, val.u.dict->entries[i].val);
                jv_list_push(&vm->arena, res, (jv){.kind = JV_LIST, .untrusted = val.untrusted, .u.list = pair});
            }
            size_t slot = by_val ? 1U : 0U;
            for (size_t i = 1U; res && i < res->len; ++i) {
                jv cur = res->items[i];
                size_t j = i;
                while (j > 0U) {
                    bool ok = false;
                    int c = jv_cmp_vals(vm, res->items[j - 1U].u.list->items[slot],
                                        cur.u.list->items[slot], case_sens, &ok);
                    if (vm->failed) return jv_none();
                    bool swap = ok && (rev ? (c < 0) : (c > 0));
                    if (!swap) break;
                    res->items[j] = res->items[j - 1U];
                    j--;
                }
                res->items[j] = cur;
            }
        }
        return (jv){.kind = JV_LIST, .untrusted = val.untrusted, .u.list = res};
    }
    if (eq_s(f, fl, "format")) {
        if (args->n_pos > 0U && args->n_kw > 0U) {
            vm_set_err(vm, "can't handle positional and keyword arguments at the same time");
            return jv_fail(vm);
        }
        jv sv = (val.kind == JV_STR) ? val : jv_to_str(&vm->arena, val);
        if (args->n_kw > 0U) {
            jv_dict *kd = jv_dict_new(&vm->arena, args->n_kw);
            if (!kd) return jv_fail(vm);
            for (size_t i = 0U; i < args->n_kw; ++i) {
                if (!jv_dict_set(&vm->arena, kd, args->kw_names[i], args->kw_lens[i],
                                 args->kw_vals[i])) {
                    return jv_fail(vm);
                }
            }
            return py_str_percent_fmt(vm, sv.u.s, (jv){.kind = JV_DICT, .u.dict = kd});
        }
        jv_list *tup = jv_list_new(&vm->arena, args->n_pos > 0U ? args->n_pos : 1U);
        if (!tup) return jv_fail(vm);
        tup->is_tuple = true;
        for (size_t i = 0U; i < args->n_pos; ++i) {
            if (!jv_list_push(&vm->arena, tup, args->pos_args[i])) return jv_fail(vm);
        }
        return py_str_percent_fmt(vm, sv.u.s, (jv){.kind = JV_LIST, .u.list = tup});
    }
    if (eq_s(f, fl, "abs")) {
        if (val.kind == JV_INT) {
            if (val.u.i == INT64_MIN) {
                vm_set_err(vm, "integer overflow");
                return jv_fail(vm);
            }
            return jv_int(val.u.i < 0 ? -val.u.i : val.u.i);
        }
        if (val.kind == JV_FLOAT) return jv_float(fabs(val.u.f));
        if (val.kind == JV_BOOL) return jv_int(val.u.b ? 1 : 0);
        vm_set_err(vm, "abs filter requires a numeric value");
        return jv_fail(vm);
    }
    if (eq_s(f, fl, "round")) {
        if (!jv_is_num(val)) {
            vm_set_err(vm, "round filter requires a numeric value");
            return jv_fail(vm);
        }
        int64_t prec = 0;
        jv pv = jv_none();
        bool has_p = false;
        if (args->n_pos >= 1U) { pv = args->pos_args[0]; has_p = true; }
        jv kw;
        if (call_args_get_kw(args, "precision", &kw)) { pv = kw; has_p = true; }
        if (has_p) {
            if (pv.kind == JV_INT) {
                prec = pv.u.i;
            } else if (pv.kind == JV_BOOL) {
                prec = pv.u.b ? 1 : 0;
            } else {
                vm_set_err(vm, "round precision must be an integer");
                return jv_fail(vm);
            }
        }
        int rmode = 0; /* 0=common, 1=ceil, 2=floor */
        jv mval = jv_none();
        bool has_m = false;
        if (args->n_pos >= 2U) { mval = args->pos_args[1]; has_m = true; }
        if (call_args_get_kw(args, "method", &kw)) { mval = kw; has_m = true; }
        if (has_m) {
            if (mval.kind == JV_STR && eq_s(mval.u.s.ptr, mval.u.s.len, "common")) rmode = 0;
            else if (mval.kind == JV_STR && eq_s(mval.u.s.ptr, mval.u.s.len, "ceil")) rmode = 1;
            else if (mval.kind == JV_STR && eq_s(mval.u.s.ptr, mval.u.s.len, "floor")) rmode = 2;
            else {
                vm_set_err(vm, "round method must be 'common', 'ceil', or 'floor'");
                return jv_fail(vm);
            }
        }
        if (rmode == 0 && (val.kind == JV_INT || val.kind == JV_BOOL)) {
            int64_t iv = (val.kind == JV_BOOL) ? (int64_t)val.u.b : val.u.i;
            if (prec >= 0) return jv_int(iv);
            if (prec < -18) {
                /* |iv| < 10^19: rounds to 0, except beyond 5*10^18 at -19 where the result
                 * (+-10^19) does not fit an int64. */
                if (prec == -19 && (iv > INT64_C(5000000000000000000) ||
                                    iv < -INT64_C(5000000000000000000))) {
                    vm_set_err(vm, "integer overflow");
                    return jv_fail(vm);
                }
                return jv_int(0);
            }
            int64_t scale = 1;
            for (int64_t k = 0; k < -prec; ++k) scale *= 10;
            int64_t q = iv / scale;
            int64_t r = iv % scale;
            int64_t ar = (r < 0) ? -r : r;
            int64_t half = scale / 2;
            if (ar > half || (ar == half && (q & 1) != 0)) {
                q += (r > 0) ? 1 : -1;
            }
            int64_t res = 0;
            if (!i64_mul_checked(q, scale, &res)) {
                vm_set_err(vm, "integer overflow");
                return jv_fail(vm);
            }
            return jv_int(res);
        }
        double res = 0.0;
        const char *rerr = (rmode == 0) ? py_float_round(jv_as_double(val), prec, &res)
                                        : py_round_ceil_floor(val, prec, rmode == 1, &res);
        if (rerr) {
            vm_set_err(vm, rerr);
            return jv_fail(vm);
        }
        return jv_float(res);
    }
    if (eq_s(f, fl, "tojson")) {
        /* HF signature: tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False)
         * Also accepts single positional integer `tojson(indent)` for Jinja2 compatibility. */
        jv_json_opts opts = {
            .indent = -1,
            .ensure_ascii = false,
            .sort_keys = false,
            .item_sep = nullptr,
            .item_sep_len = 0U,
            .key_sep = nullptr,
            .key_sep_len = 0U,
        };
        if (args->n_pos >= 1U) {
            if (args->pos_args[0].kind == JV_BOOL) {
                opts.ensure_ascii = args->pos_args[0].u.b;
                if (args->n_pos >= 2U && args->pos_args[1].kind == JV_INT &&
                    args->pos_args[1].u.i >= 0) {
                    opts.indent = (int)(args->pos_args[1].u.i > 16 ? 16 : args->pos_args[1].u.i);
                }
                if (args->n_pos >= 3U && args->pos_args[2].kind == JV_LIST &&
                    args->pos_args[2].u.list && args->pos_args[2].u.list->len == 2U &&
                    args->pos_args[2].u.list->items[0].kind == JV_STR &&
                    args->pos_args[2].u.list->items[1].kind == JV_STR) {
                    opts.item_sep = args->pos_args[2].u.list->items[0].u.s.ptr;
                    opts.item_sep_len = args->pos_args[2].u.list->items[0].u.s.len;
                    opts.key_sep = args->pos_args[2].u.list->items[1].u.s.ptr;
                    opts.key_sep_len = args->pos_args[2].u.list->items[1].u.s.len;
                }
                if (args->n_pos >= 4U) {
                    opts.sort_keys = jv_truthy(args->pos_args[3]);
                }
            } else if (args->pos_args[0].kind == JV_INT && args->pos_args[0].u.i >= 0) {
                opts.indent = (int)(args->pos_args[0].u.i > 16 ? 16 : args->pos_args[0].u.i);
            }
        }
        jv kw;
        if (call_args_get_kw(args, "ensure_ascii", &kw)) {
            opts.ensure_ascii = jv_truthy(kw);
        }
        if (call_args_get_kw(args, "indent", &kw)) {
            if (kw.kind == JV_INT && kw.u.i >= 0) {
                opts.indent = (int)(kw.u.i > 16 ? 16 : kw.u.i);
            } else if (kw.kind == JV_NONE) {
                opts.indent = -1;
            }
        }
        if (call_args_get_kw(args, "separators", &kw) && kw.kind != JV_NONE) {
            if (kw.kind == JV_LIST && kw.u.list && kw.u.list->len == 2U &&
                kw.u.list->items[0].kind == JV_STR && kw.u.list->items[1].kind == JV_STR) {
                opts.item_sep = kw.u.list->items[0].u.s.ptr;
                opts.item_sep_len = kw.u.list->items[0].u.s.len;
                opts.key_sep = kw.u.list->items[1].u.s.ptr;
                opts.key_sep_len = kw.u.list->items[1].u.s.len;
            } else {
                vm_set_err(vm, "tojson separators must be a 2-tuple of strings or None");
                return jv_fail(vm);
            }
        }
        if (call_args_get_kw(args, "sort_keys", &kw)) {
            opts.sort_keys = jv_truthy(kw);
        }
        if (!opts.item_sep) {
            opts.item_sep = (opts.indent >= 0) ? "," : ", ";
            opts.item_sep_len = (opts.indent >= 0) ? 1U : 2U;
            opts.key_sep = ": ";
            opts.key_sep_len = 2U;
        }
        oai_tbuf tmp;
        oai_tbuf_init(&tmp);
        bool hit_undef = false;
        bool ok = jv_to_json(val, &tmp, 0U, &opts, &hit_undef);
        if (!ok) {
            oai_tbuf_free(&tmp);
            if (hit_undef) {
                vm_set_err(vm, "Object of type Undefined is not JSON serializable");
            } else {
                vm_set_err(vm, "chat template JSON serialization depth or memory limit exceeded");
            }
            return jv_fail(vm);
        }
        return jv_str_from_tbuf_consume(&vm->arena, &tmp);
    }
    vm_set_err(vm, "unsupported filter in chat template");
    return jv_fail(vm);
}

/* `name(...)` in primary position: builtins, then user macros and `caller`. Kept out of
 * parse_primary so the large argument array is not part of every nested-expression frame. */
[[gnu::noinline]] static jv parse_named_call(j_expr *e, const char *id, size_t il) {
    j_call_args args;
    if (!parse_call_args(e, &args)) return jv_none();
    if (e->skip) return jv_none();
    if (eq_s(id, il, "namespace")) {
        jv_dict *ns = jv_dict_new(&e->vm->arena, args.n_kw > 0U ? args.n_kw : 4U);
        if (!ns) return jv_fail(e->vm);
        for (size_t i = 0U; i < args.n_kw; ++i) {
            if (!jv_dict_set(&e->vm->arena, ns, args.kw_names[i], args.kw_lens[i],
                             args.kw_vals[i])) {
                return jv_fail(e->vm);
            }
        }
        return (jv){.kind = JV_DICT, .u.dict = ns};
    }
    if (eq_s(id, il, "range")) {
        int64_t r_start = 0, r_stop = 0, r_step = 1;
        if (args.n_pos == 1U && args.pos_args[0].kind == JV_INT) {
            r_stop = args.pos_args[0].u.i;
        } else if (args.n_pos >= 2U && args.pos_args[0].kind == JV_INT &&
                   args.pos_args[1].kind == JV_INT) {
            r_start = args.pos_args[0].u.i;
            r_stop = args.pos_args[1].u.i;
            if (args.n_pos >= 3U && args.pos_args[2].kind == JV_INT) r_step = args.pos_args[2].u.i;
        }
        if (r_step == 0) {
            vm_set_err(e->vm, "range() arg 3 must not be zero");
            return jv_fail(e->vm);
        }
        jv_list *l = jv_list_new(&e->vm->arena, 8U);
        if (!l) {
            vm_set_err(e->vm, "chat template arena limit exceeded in range()");
            return jv_fail(e->vm);
        }
        int64_t x = r_start;
        while (r_step > 0 ? x < r_stop : x > r_stop) {
            if (!vm_tick(e->vm)) return jv_none();
            if (!jv_list_push(&e->vm->arena, l, jv_int(x))) {
                vm_set_err(e->vm, "chat template arena limit exceeded in range()");
                return jv_fail(e->vm);
            }
            int64_t next_x = 0;
            if (!i64_add_checked(x, r_step, &next_x)) break;
            x = next_x;
        }
        return (jv){.kind = JV_LIST, .u.list = l};
    }
    if (eq_s(id, il, "len") && args.n_pos >= 1U) return jv_int((int64_t)jv_len(args.pos_args[0]));
    if (eq_s(id, il, "strftime_now")) {
        jv fmt_v = (args.n_pos >= 1U) ? jv_to_str(&e->vm->arena, args.pos_args[0])
                                      : jv_str_view("%Y-%m-%d", 8U);
        bool fmt_trusted = !fmt_v.untrusted && fmt_v.u.s.trusted;
        if (fmt_trusted && fmt_v.u.s.spans) {
            for (size_t si = 0U; si < fmt_v.u.s.num_spans; ++si) {
                if (fmt_v.u.s.spans[si].len > 0U && !fmt_v.u.s.spans[si].trusted) {
                    fmt_trusted = false;
                    break;
                }
            }
        }
        char *fmt_z = j_strdup_n(&e->vm->arena, fmt_v.u.s.ptr, fmt_v.u.s.len);
        if (!fmt_z) return jv_fail(e->vm);
        time_t tt = (e->vm->now_unix_sec != 0) ? (time_t)e->vm->now_unix_sec : time(nullptr);
        struct tm tmv;
        memset(&tmv, 0, sizeof(tmv));
#if defined(_WIN32)
        (void)gmtime_s(&tmv, &tt);
#else
        (void)gmtime_r(&tt, &tmv);
#endif
        char tbuf[256];
        size_t tlen = strftime(tbuf, sizeof(tbuf), fmt_z, &tmv);
        return jv_str_copy_t(&e->vm->arena, tbuf, tlen, fmt_trusted);
    }
    if (eq_s(id, il, "raise_exception")) {
        if (args.n_pos >= 1U) {
            jv ms = jv_to_str(&e->vm->arena, args.pos_args[0]);
            if (ms.u.s.len > 0U) {
                snprintf(e->vm->err_msg, sizeof(e->vm->err_msg), "%.*s", (int)ms.u.s.len,
                         ms.u.s.ptr);
            }
        }
        if (e->vm->err_msg[0] == '\0') {
            vm_set_err(e->vm, "chat template raised an exception");
        }
        return jv_fail(e->vm);
    }
    /* User-defined macro or `caller(...)` call! */
    jv mv = vm_get_var(e->vm, id, il);
    if (mv.kind == JV_MACRO && mv.u.macro) {
        jv_macro *caller = e->vm->pending_caller;
        e->vm->pending_caller = nullptr;
        return eval_macro_call(e->vm, mv.u.macro, &args, caller);
    }
    /* Unknown callable aborts template cleanly. */
    vm_set_err(e->vm, "unknown callable in chat template");
    return jv_fail(e->vm);
}

static jv parse_primary(j_expr *e) {
    if (!vm_tick(e->vm)) return jv_none();
    ex_ws(e);
    if (e->pos >= e->len) return jv_fail(e->vm);
    char c = e->src[e->pos];
    if (c == '\'' || c == '"') return parse_string_lit(e);
    if (c >= '0' && c <= '9') {
        const bool neg_ctx = e->neg_lit;
        e->neg_lit = false;
        size_t start = e->pos;
        while (e->pos < e->len && e->src[e->pos] >= '0' && e->src[e->pos] <= '9') e->pos++;
        bool is_float = false;
        if (e->pos + 1U < e->len && e->src[e->pos] == '.' &&
            e->src[e->pos + 1U] >= '0' && e->src[e->pos + 1U] <= '9') {
            is_float = true;
            e->pos++;
            while (e->pos < e->len && e->src[e->pos] >= '0' && e->src[e->pos] <= '9') e->pos++;
        }
        if (e->pos < e->len && (e->src[e->pos] == 'e' || e->src[e->pos] == 'E')) {
            size_t ep = e->pos + 1U;
            if (ep < e->len && (e->src[ep] == '+' || e->src[ep] == '-')) ep++;
            if (ep < e->len && e->src[ep] >= '0' && e->src[ep] <= '9') {
                is_float = true;
                e->pos = ep;
                while (e->pos < e->len && e->src[e->pos] >= '0' && e->src[e->pos] <= '9') e->pos++;
            }
        }
        char nbuf[64];
        size_t nl = e->pos - start;
        if (!is_float) {
            size_t sig = start;
            while (sig + 1U < e->pos && e->src[sig] == '0') sig++;
            size_t sig_len = e->pos - sig;
            if (sig_len > 19U) {
                vm_set_err(e->vm, "integer overflow");
                return jv_fail(e->vm);
            }
            memcpy(nbuf, e->src + sig, sig_len);
            nbuf[sig_len] = '\0';
            errno = 0;
            char *endp = nullptr;
            long long parsed = strtoll(nbuf, &endp, 10);
            if (errno == ERANGE && neg_ctx && strcmp(nbuf, "9223372036854775808") == 0) {
                e->min_lit = true;
                return jv_int(INT64_MIN);
            }
            if (errno == ERANGE || !endp || *endp != '\0') {
                vm_set_err(e->vm, "integer overflow");
                return jv_fail(e->vm);
            }
            return jv_int((int64_t)parsed);
        }
        if (nl >= sizeof(nbuf)) nl = sizeof(nbuf) - 1U;
        memcpy(nbuf, e->src + start, nl);
        nbuf[nl] = '\0';
        return jv_float(strtod(nbuf, nullptr));
    }
    if (c == '(') {
        e->pos++;
        ex_ws(e);
        if (ex_match_op(e, ")")) {
            jv_list *l = jv_list_new(&e->vm->arena, 1U);
            if (!l) return jv_fail(e->vm);
            l->is_tuple = true;
            return (jv){.kind = JV_LIST, .u.list = l};
        }
        jv v = parse_expr(e);
        if (e->vm->failed) return jv_none();
        if (ex_match_op(e, ",")) {
            jv_list *l = jv_list_new(&e->vm->arena, 4U);
            if (!l || !jv_list_push(&e->vm->arena, l, v)) return jv_fail(e->vm);
            l->is_tuple = true;
            bool first = true;
            int st = 0;
            while ((st = ex_list_next(e, ")", &first)) > 0) {
                jv item = parse_expr(e);
                if (e->vm->failed || !jv_list_push(&e->vm->arena, l, item)) return jv_fail(e->vm);
            }
            return (st == 0) ? (jv){.kind = JV_LIST, .u.list = l} : jv_none();
        }
        if (!ex_match_op(e, ")")) e->vm->failed = true;
        return v;
    }
    if (c == '[') {
        e->pos++;
        jv_list *l = jv_list_new(&e->vm->arena, 4U);
        if (!l) return jv_fail(e->vm);
        bool first = true;
        int st = 0;
        while ((st = ex_list_next(e, "]", &first)) > 0) {
            jv item = parse_expr(e);
            if (e->vm->failed || !jv_list_push(&e->vm->arena, l, item)) return jv_fail(e->vm);
        }
        return (st == 0) ? (jv){.kind = JV_LIST, .u.list = l} : jv_none();
    }
    if (c == '{') {
        e->pos++;
        jv_dict *d = jv_dict_new(&e->vm->arena, 4U);
        if (!d) return jv_fail(e->vm);
        bool first = true;
        int st = 0;
        while ((st = ex_list_next(e, "}", &first)) > 0) {
            jv kv_k = parse_expr(e);
            if (e->vm->failed || !ex_match_op(e, ":")) return jv_fail(e->vm);
            jv kv_v = parse_expr(e);
            if (e->vm->failed) return jv_none();
            jv ks = jv_to_str(&e->vm->arena, kv_k);
            if (!jv_dict_set_t(&e->vm->arena, d, ks.u.s.ptr, ks.u.s.len, !ks.untrusted, kv_v)) {
                return jv_fail(e->vm);
            }
        }
        return (st == 0) ? (jv){.kind = JV_DICT, .u.dict = d} : jv_none();
    }

    const char *id = nullptr;
    size_t il = 0U;
    if (!ex_read_ident(e, &id, &il)) return jv_fail(e->vm);
    if (eq_s(id, il, "true") || eq_s(id, il, "True")) return jv_bool(true);
    if (eq_s(id, il, "false") || eq_s(id, il, "False")) return jv_bool(false);
    if (eq_s(id, il, "none") || eq_s(id, il, "None")) return jv_none();

    ex_ws(e);
    if (e->pos < e->len && e->src[e->pos] == '(') return parse_named_call(e, id, il);
    return vm_get_var(e->vm, id, il);
}

static jv eval_slice(j_vm *vm, jv obj, bool has_st, int64_t st, bool has_en, int64_t en,
                     bool has_sp, int64_t sp) {
    if (obj.kind == JV_UNDEF) {
        vm_set_err(vm, "cannot slice undefined value");
        return jv_fail(vm);
    }
    if (has_sp && sp == 0) {
        vm_set_err(vm, "slice step cannot be zero");
        vm->failed = true;
        return jv_none();
    }
    int64_t step = has_sp ? sp : 1;
    int64_t n = 0;
    if (obj.kind == JV_LIST) n = obj.u.list ? (int64_t)obj.u.list->len : 0;
    else if (obj.kind == JV_STR) n = (int64_t)j_utf8_cp_count(obj.u.s.ptr, obj.u.s.len);
    else return jv_none();

    int64_t a = has_st ? st : (step > 0 ? 0 : n - 1);
    int64_t b = has_en ? en : (step > 0 ? n : -1);
    if (has_st && a < 0) a += n;
    if (has_en && b < 0) b += n;
    if (step > 0) {
        if (a < 0) a = 0;
        if (b > n) b = n;
    } else {
        if (a >= n) a = n - 1;
        if (b < -1) b = -1;
    }

    if (obj.kind == JV_LIST) {
        jv_list *out = jv_list_new(&vm->arena, 4U);
        if (!out) {
            vm->failed = true;
            return jv_none();
        }
        out->is_tuple = (obj.u.list && obj.u.list->is_tuple);
        for (int64_t i = a; (step > 0 ? i < b : i > b); i += step) {
            if (!vm_tick(vm)) return jv_none();
            if (i >= 0 && i < n) jv_list_push(&vm->arena, out, obj.u.list->items[i]);
        }
        return (jv){.kind = JV_LIST, .u.list = out};
    }
    if (step == 1 && a <= b) {
        size_t byte_start = 0U;
        size_t off = 0U;
        for (int64_t ci = 0; ci < a && off < obj.u.s.len; ++ci) {
            off += j_utf8_step(obj.u.s.ptr, obj.u.s.len, off);
        }
        byte_start = off;
        for (int64_t ci = a; ci < b && off < obj.u.s.len; ++ci) {
            off += j_utf8_step(obj.u.s.ptr, obj.u.s.len, off);
        }
        return jv_str_slice_t(&vm->arena, obj.u.s, byte_start, off - byte_start);
    }
    size_t *offs = (size_t *)j_alloc(&vm->arena, ((size_t)n + 1U) * sizeof(size_t));
    if (!offs) return jv_fail(vm);
    size_t k = 0U;
    for (size_t off = 0U; off < obj.u.s.len;) {
        offs[k++] = off;
        off += j_utf8_step(obj.u.s.ptr, obj.u.s.len, off);
    }
    offs[k] = obj.u.s.len;
    oai_tbuf tmp;
    oai_tbuf_init(&tmp);
    for (int64_t i = a; (step > 0 ? i < b : i > b); i += step) {
        if (!vm_tick(vm)) {
            oai_tbuf_free(&tmp);
            return jv_none();
        }
        if (i >= 0 && i < (int64_t)k) {
            size_t bo = offs[i];
            size_t bl = offs[i + 1] - bo;
            for (size_t bi = 0U; bi < bl; ++bi) {
                oai_tbuf_append(&tmp, obj.u.s.ptr + bo + bi, 1U,
                                jv_str_byte_trusted(obj.u.s, bo + bi));
            }
        }
    }
    return jv_str_from_tbuf_consume(&vm->arena, &tmp);
}

/* The suffix forms that take an argument list live in their own frames: the argument array is
 * large and must not be part of every nested-expression frame. */
[[gnu::noinline]] static jv postfix_method_call(j_expr *e, jv v, const char *attr, size_t al) {
    j_call_args args;
    if (!parse_call_args(e, &args)) return jv_none();
    if (!e->skip && v.kind == JV_UNDEF) {
        vm_set_err(e->vm, "attribute access on undefined value");
        return jv_fail(e->vm);
    }
    return e->skip ? jv_none() : eval_method(e->vm, v, attr, al, &args);
}

[[gnu::noinline]] static jv postfix_filter(j_expr *e, jv v, const char *fn, size_t fl) {
    j_call_args args;
    memset(&args, 0, sizeof(args));
    ex_ws(e);
    if (e->pos < e->len && e->src[e->pos] == '(' && !parse_call_args(e, &args)) return jv_none();
    return e->skip ? jv_none() : eval_filter(e->vm, v, fn, fl, &args);
}

[[gnu::noinline]] static jv postfix_call(j_expr *e, jv v) {
    j_call_args args;
    if (!parse_call_args(e, &args)) return jv_none();
    if (e->skip) return jv_none();
    if (v.kind == JV_MACRO && v.u.macro) {
        jv_macro *caller = e->vm->pending_caller;
        e->vm->pending_caller = nullptr;
        return eval_macro_call(e->vm, v.u.macro, &args, caller);
    }
    vm_set_err(e->vm, "attempted to call non-callable value");
    return jv_fail(e->vm);
}

/* Attribute, subscript, call and (when `with_filter`) filter suffixes applied to `v`. Jinja2
 * applies filters to a whole signed operand, but not to the operand of the sign itself. */
static jv parse_postfix_from(j_expr *e, jv v, bool with_filter) {
    while (!e->vm->failed) {
        ex_ws(e);
        if (ex_match_op(e, ".")) {
            const char *attr = nullptr;
            size_t al = 0U;
            if (!ex_read_ident(e, &attr, &al)) {
                e->vm->failed = true;
                return jv_none();
            }
            ex_ws(e);
            if (e->pos < e->len && e->src[e->pos] == '(') {
                v = postfix_method_call(e, v, attr, al);
            } else if (!e->skip && v.kind == JV_UNDEF) {
                vm_set_err(e->vm, "attribute access on undefined value");
                return jv_fail(e->vm);
            } else if (v.kind == JV_DICT) {
                jv out;
                v = jv_dict_get(v.u.dict, attr, al, &out) ? out : jv_undef();
            } else {
                v = jv_undef();
            }
        } else if (ex_match_op(e, "[")) {
            ex_ws(e);
            bool is_slice = false;
            bool has_st = false, has_en = false, has_sp = false;
            int64_t st_i = 0, en_i = 0, sp_i = 1;
            jv key_v = jv_none();
            if (e->pos < e->len && e->src[e->pos] == ':') {
                is_slice = true;
            } else {
                key_v = parse_expr(e);
                if (e->vm->failed) return jv_none();
                ex_ws(e);
                if (e->pos < e->len && e->src[e->pos] == ':') {
                    is_slice = true;
                    has_st = (key_v.kind == JV_INT);
                    st_i = key_v.u.i;
                }
            }
            if (is_slice) {
                e->pos++; /* consume first ':' */
                ex_ws(e);
                if (e->pos < e->len && e->src[e->pos] != ':' && e->src[e->pos] != ']') {
                    jv ev = parse_expr(e);
                    if (e->vm->failed) return jv_none();
                    if (ev.kind == JV_INT) {
                        has_en = true;
                        en_i = ev.u.i;
                    }
                }
                if (ex_match_op(e, ":")) {
                    ex_ws(e);
                    if (e->pos < e->len && e->src[e->pos] != ']') {
                        jv sv = parse_expr(e);
                        if (e->vm->failed) return jv_none();
                        if (sv.kind == JV_INT) {
                            has_sp = true;
                            sp_i = sv.u.i;
                        }
                    }
                }
                if (!ex_match_op(e, "]")) {
                    e->vm->failed = true;
                    return jv_none();
                }
                v = e->skip ? jv_none()
                            : eval_slice(e->vm, v, has_st, st_i, has_en, en_i, has_sp, sp_i);
            } else {
                if (!ex_match_op(e, "]")) {
                    e->vm->failed = true;
                    return jv_none();
                }
                if (!e->skip && v.kind == JV_UNDEF) {
                    vm_set_err(e->vm, "item access on undefined value");
                    return jv_fail(e->vm);
                }
                if (e->skip) {
                    v = jv_none();
                } else if (v.kind == JV_DICT) {
                    jv ks = jv_to_str(&e->vm->arena, key_v);
                    jv out;
                    v = jv_dict_get(v.u.dict, ks.u.s.ptr, ks.u.s.len, &out) ? out : jv_undef();
                } else if (v.kind == JV_LIST && key_v.kind == JV_INT && v.u.list) {
                    int64_t idx = key_v.u.i;
                    if (idx < 0) idx += (int64_t)v.u.list->len;
                    v = (idx >= 0 && (size_t)idx < v.u.list->len) ? v.u.list->items[idx]
                                                                  : jv_undef();
                } else if (v.kind == JV_STR && key_v.kind == JV_INT) {
                    int64_t ncp = (int64_t)j_utf8_cp_count(v.u.s.ptr, v.u.s.len);
                    int64_t idx = key_v.u.i;
                    if (idx < 0) idx += ncp;
                    if (idx >= 0 && idx < ncp) {
                        size_t off = 0U;
                        for (int64_t ci = 0; ci < idx && off < v.u.s.len; ++ci) {
                            off += j_utf8_step(v.u.s.ptr, v.u.s.len, off);
                        }
                        size_t step = j_utf8_step(v.u.s.ptr, v.u.s.len, off);
                        v = jv_str_slice_t(&e->vm->arena, v.u.s, off, step);
                    } else {
                        v = jv_undef();
                    }
                } else {
                    v = jv_undef();
                }
            }
        } else if (with_filter && ex_match_op(e, "|")) {
            const char *fn = nullptr;
            size_t fl = 0U;
            if (!ex_read_ident(e, &fn, &fl)) {
                e->vm->failed = true;
                return jv_none();
            }
            v = postfix_filter(e, v, fn, fl);
        } else if (e->pos < e->len && e->src[e->pos] == '(') {
            v = postfix_call(e, v);
        } else {
            break;
        }
    }
    return v;
}

/* One level of expression nesting (parentheses, brackets, `not`, a unary sign): bounded by the
 * expression depth limit and by the native stack budget. Pair with `ex_leave`. */
static bool ex_enter(j_expr *e) {
    if (e->vm->depth >= OAI_JINJA_MAX_EXPR_DEPTH) {
        vm_set_err(e->vm, "chat template expression nesting depth limit exceeded");
        e->vm->failed = true;
        return false;
    }
    if (!vm_stack_ok(e->vm)) return false;
    e->vm->depth++;
    return true;
}

static void ex_leave(j_expr *e) {
    e->vm->depth--;
}

static jv parse_unary(j_expr *e, bool with_filter);

static jv eval_pow(j_vm *vm, jv lhs, jv rhs) {
    if (lhs.kind == JV_UNDEF || rhs.kind == JV_UNDEF) {
        vm_set_err(vm, "unsupported operand type Undefined for **");
        return jv_fail(vm);
    }
    if (!jv_is_num(lhs) || !jv_is_num(rhs)) {
        vm_set_err(vm, "unsupported operand type(s) for **");
        return jv_fail(vm);
    }
    if (jv_as_double(lhs) == 0.0 && jv_as_double(rhs) < 0.0) {
        vm_set_err(vm, "zero to a negative power");
        return jv_fail(vm);
    }
    if (lhs.kind != JV_FLOAT && rhs.kind != JV_FLOAT) {
        int64_t base = (lhs.kind == JV_BOOL) ? (int64_t)lhs.u.b : lhs.u.i;
        int64_t exp = (rhs.kind == JV_BOOL) ? (int64_t)rhs.u.b : rhs.u.i;
        if (exp >= 0) {
            if (exp == 0) return jv_int(1);
            if (base == 0) return jv_int(0);
            if (base == 1) return jv_int(1);
            if (base == -1) return jv_int((exp & 1) ? -1 : 1);
            int64_t acc = 1;
            while (exp > 0) {
                if (exp & 1) {
                    int64_t next_acc = 0;
                    if (!i64_mul_checked(acc, base, &next_acc)) {
                        vm_set_err(vm, "integer overflow");
                        return jv_fail(vm);
                    }
                    acc = next_acc;
                }
                exp >>= 1;
                if (exp > 0) {
                    int64_t next_base = 0;
                    if (!i64_mul_checked(base, base, &next_base)) {
                        vm_set_err(vm, "integer overflow");
                        return jv_fail(vm);
                    }
                    base = next_base;
                }
            }
            return jv_int(acc);
        }
    }
    const double base_f = jv_as_double(lhs);
    const double exp_f = jv_as_double(rhs);
    if (base_f < 0.0 && isfinite(exp_f) && exp_f != floor(exp_f)) {
        vm_set_err(vm, "complex result of ** is not supported");
        return jv_fail(vm);
    }
    const double r = pow(base_f, exp_f);
    if (isinf(r) && isfinite(base_f) && isfinite(exp_f)) {
        vm_set_err(vm, "numerical result out of range");
        return jv_fail(vm);
    }
    return jv_float(r);
}

/* `**` is left-associative and binds looser than a unary sign (jinja2 parse_pow). */
static jv parse_pow(j_expr *e) {
    jv lhs = parse_unary(e, true);
    while (!e->vm->failed && ex_match_op(e, "**")) {
        jv rhs = parse_unary(e, true);
        if (e->vm->failed) return jv_none();
        lhs = e->skip ? jv_int(0) : eval_pow(e->vm, lhs, rhs);
    }
    return lhs;
}

static jv parse_unary(j_expr *e, bool with_filter) {
    jv v;
    if (!vm_stack_ok(e->vm)) return jv_none();
    if (ex_match_op(e, "-")) {
        ex_ws(e);
        e->neg_lit = e->pos < e->len && e->src[e->pos] >= '0' && e->src[e->pos] <= '9';
        if (!ex_enter(e)) return jv_none();
        v = parse_unary(e, false);
        ex_leave(e);
        if (e->min_lit) { /* `-9223372036854775808`: the literal already carries its sign */
            e->min_lit = false;
        } else if (!e->vm->failed && !e->skip) {
            if (v.kind == JV_UNDEF) {
                vm_set_err(e->vm, "unsupported unary '-' on Undefined");
                return jv_fail(e->vm);
            }
            if (v.kind == JV_FLOAT) {
                v = jv_float(-v.u.f);
            } else if (v.kind == JV_INT) {
                if (v.u.i == INT64_MIN) {
                    vm_set_err(e->vm, "integer overflow");
                    return jv_fail(e->vm);
                }
                v = jv_int(-v.u.i);
            } else if (v.kind == JV_BOOL) {
                v = jv_int(v.u.b ? -1 : 0);
            } else {
                vm_set_err(e->vm, "bad operand type for unary -");
                return jv_fail(e->vm);
            }
        }
    } else if (ex_match_op(e, "+")) {
        if (!ex_enter(e)) return jv_none();
        v = parse_unary(e, false);
        ex_leave(e);
        if (!e->vm->failed && !e->skip) {
            if (v.kind == JV_UNDEF) {
                vm_set_err(e->vm, "unsupported unary '+' on Undefined");
                return jv_fail(e->vm);
            }
            if (v.kind == JV_BOOL) {
                v = jv_int(v.u.b ? 1 : 0);
            } else if (v.kind != JV_INT && v.kind != JV_FLOAT) {
                vm_set_err(e->vm, "bad operand type for unary +");
                return jv_fail(e->vm);
            }
        }
    } else {
        v = parse_primary(e);
    }
    return parse_postfix_from(e, v, with_filter);
}

static int64_t py_floordiv_i64(int64_t a, int64_t b) {
    int64_t q = a / b;
    int64_t r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) q--;
    return q;
}

static int64_t py_mod_i64(int64_t a, int64_t b) {
    int64_t r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) r += b;
    return r;
}

static jv str_repeat(j_vm *vm, jv_str s, int64_t count) {
    if (count <= 0 || s.len == 0U) return jv_str_view_t("", 0U, s.trusted);
    if ((size_t)count > OAI_JINJA_MAX_OUTPUT / s.len) {
        vm_set_err(vm, "chat template output size limit exceeded");
        return jv_fail(vm);
    }
    oai_tbuf tmp;
    oai_tbuf_init(&tmp);
    for (int64_t i = 0; i < count; ++i) {
        if (!oai_tbuf_append_spans(&tmp, s.ptr, s.len, s.spans, s.num_spans, s.trusted)) {
            oai_tbuf_free(&tmp);
            vm_set_err(vm, "chat template output allocation failed");
            return jv_fail(vm);
        }
    }
    return jv_str_from_tbuf_consume(&vm->arena, &tmp);
}

static bool j_tbuf_fill(oai_tbuf *out, char ch, size_t count, bool trusted) {
    for (size_t k = 0U; k < count; ++k) {
        if (!oai_tbuf_append(out, &ch, 1U, trusted)) return false;
    }
    return true;
}

static jv py_str_percent_fmt(j_vm *vm, jv_str fmt, jv rhs) {
    oai_tbuf out;
    oai_tbuf_init(&out);
    size_t arg_idx = 0U;
    bool used_pos = false;
    bool is_seq = (rhs.kind == JV_LIST && rhs.u.list != nullptr && rhs.u.list->is_tuple);

    for (size_t p = 0U; p < fmt.len;) {
        bool ftr = jv_str_byte_trusted(fmt, p);
        if (fmt.ptr[p] != '%') {
            if (!oai_tbuf_append(&out, fmt.ptr + p, 1U, ftr)) goto oom;
            p++;
            continue;
        }
        if (p + 1U < fmt.len && fmt.ptr[p + 1U] == '%') {
            if (!oai_tbuf_append(&out, "%", 1U, ftr)) goto oom;
            p += 2U;
            continue;
        }
        p++; /* skip '%' */

        jv arg = jv_none();
        if (p < fmt.len && fmt.ptr[p] == '(') {
            p++;
            size_t ks = p;
            while (p < fmt.len && fmt.ptr[p] != ')') p++;
            if (p >= fmt.len) {
                vm_set_err(vm, "incomplete format key in string % formatting");
                oai_tbuf_free(&out);
                return jv_fail(vm);
            }
            if (rhs.kind != JV_DICT || !rhs.u.dict) {
                vm_set_err(vm, "format requires a mapping");
                oai_tbuf_free(&out);
                return jv_fail(vm);
            }
            if (!jv_dict_get(rhs.u.dict, fmt.ptr + ks, p - ks, &arg)) {
                vm_set_err(vm, "missing key in string % formatting");
                oai_tbuf_free(&out);
                return jv_fail(vm);
            }
            p++; /* skip ')' */
        } else {
            used_pos = true;
            if (is_seq) {
                if (arg_idx >= rhs.u.list->len) {
                    vm_set_err(vm, "not enough arguments for format string");
                    oai_tbuf_free(&out);
                    return jv_fail(vm);
                }
                arg = rhs.u.list->items[arg_idx++];
            } else {
                if (arg_idx > 0U) {
                    vm_set_err(vm, "not enough arguments for format string");
                    oai_tbuf_free(&out);
                    return jv_fail(vm);
                }
                arg = rhs;
                arg_idx = 1U;
            }
        }

        /* Parse optional flags, width, and precision. */
        char cspec[32];
        bool f_alt = false;
        bool f_zero = false;
        bool f_space = false;
        bool f_plus = false;
        size_t cl = 0U;
        cspec[cl++] = '%';
        bool left_align = false;
        while (p < fmt.len && (fmt.ptr[p] == '#' || fmt.ptr[p] == '0' || fmt.ptr[p] == '-' ||
                               fmt.ptr[p] == ' ' || fmt.ptr[p] == '+')) {
            switch (fmt.ptr[p]) {
            case '-': left_align = true; break;
            case '#': f_alt = true; break;
            case '0': f_zero = true; break;
            case ' ': f_space = true; break;
            default: f_plus = true; break;
            }
            if (cl + 6U < sizeof(cspec)) cspec[cl++] = fmt.ptr[p];
            p++;
        }
        int width = 0;
        while (p < fmt.len && fmt.ptr[p] >= '0' && fmt.ptr[p] <= '9') {
            if (width < 1000) width = width * 10 + (fmt.ptr[p] - '0');
            if (cl + 6U < sizeof(cspec)) cspec[cl++] = fmt.ptr[p];
            p++;
        }
        bool has_prec = false;
        int prec = 0;
        if (p < fmt.len && fmt.ptr[p] == '.') {
            has_prec = true;
            if (cl + 6U < sizeof(cspec)) cspec[cl++] = '.';
            p++;
            while (p < fmt.len && fmt.ptr[p] >= '0' && fmt.ptr[p] <= '9') {
                if (prec < 1000) prec = prec * 10 + (fmt.ptr[p] - '0');
                if (cl + 6U < sizeof(cspec)) cspec[cl++] = fmt.ptr[p];
                p++;
            }
        }
        if (p >= fmt.len) {
            vm_set_err(vm, "incomplete format specifier in string % formatting");
            oai_tbuf_free(&out);
            return jv_fail(vm);
        }
        char conv = fmt.ptr[p++];
        bool atr = !arg.untrusted;

        if (conv == 's' || conv == 'r') {
            jv sv = (conv == 'r') ? jv_to_repr(&vm->arena, arg) : jv_to_str(&vm->arena, arg);
            if (has_prec) {
                /* Truncate to `prec` Unicode code points. */
                size_t boff = 0U;
                for (int ci = 0; ci < prec && boff < sv.u.s.len; ++ci) {
                    boff += j_utf8_step(sv.u.s.ptr, sv.u.s.len, boff);
                }
                sv = jv_str_slice_t(&vm->arena, sv.u.s, 0U, boff);
            }
            size_t slen_cp = j_utf8_cp_count(sv.u.s.ptr, sv.u.s.len);
            size_t pad = (width > 0 && (size_t)width > slen_cp) ? ((size_t)width - slen_cp) : 0U;
            if (!left_align) {
                for (size_t k = 0U; k < pad; ++k) {
                    if (!oai_tbuf_append(&out, " ", 1U, ftr)) goto oom;
                }
            }
            if (!oai_tbuf_append_spans(&out, sv.u.s.ptr, sv.u.s.len, sv.u.s.spans,
                                       sv.u.s.num_spans, sv.u.s.trusted)) {
                goto oom;
            }
            if (left_align) {
                for (size_t k = 0U; k < pad; ++k) {
                    if (!oai_tbuf_append(&out, " ", 1U, ftr)) goto oom;
                }
            }
        } else if (conv == 'd' || conv == 'i' || conv == 'u' || conv == 'o' || conv == 'x' ||
                   conv == 'X') {
            const bool radix = (conv == 'o' || conv == 'x' || conv == 'X');
            if (!jv_is_num(arg)) {
                vm_set_err(vm, "integer argument required for string % formatting");
                oai_tbuf_free(&out);
                return jv_fail(vm);
            }
            int64_t iv = 0;
            if (arg.kind == JV_FLOAT) {
                if (radix) {
                    vm_set_err(vm, "'%o', '%x' and '%X' formats require an integer, not float");
                    oai_tbuf_free(&out);
                    return jv_fail(vm);
                }
                if (isnan(arg.u.f)) {
                    vm_set_err(vm, "cannot convert float NaN to integer");
                    oai_tbuf_free(&out);
                    return jv_fail(vm);
                }
                if (!(arg.u.f >= -9223372036854775808.0 && arg.u.f < 9223372036854775808.0)) {
                    vm_set_err(vm, "integer overflow");
                    oai_tbuf_free(&out);
                    return jv_fail(vm);
                }
                iv = (int64_t)arg.u.f;
            } else {
                iv = (arg.kind == JV_BOOL) ? (int64_t)arg.u.b : arg.u.i;
            }
            /* Python's rules: digits of |iv| in the radix (at least one), zero-padded to the
             * precision; '0' pads between sign/prefix and digits, also with a precision. */
            uint64_t mag = (iv < 0) ? (uint64_t)0 - (uint64_t)iv : (uint64_t)iv;
            const unsigned radix_base = (conv == 'o') ? 8U : radix ? 16U : 10U;
            const char *digit_set = (conv == 'X') ? "0123456789ABCDEF" : "0123456789abcdef";
            char dig[24];
            size_t nd = 0U;
            do {
                dig[nd++] = digit_set[mag % radix_base];
                mag /= radix_base;
            } while (mag != 0U);
            const char sign = (iv < 0) ? '-' : f_plus ? '+' : f_space ? ' ' : '\0';
            const char *pfx = (!f_alt || !radix) ? "" : (conv == 'o') ? "0o" : (conv == 'x') ? "0x" : "0X";
            const size_t pfx_len = strlen(pfx);
            size_t zeros = (has_prec && (size_t)prec > nd) ? ((size_t)prec - nd) : 0U;
            const size_t body = (sign != '\0' ? 1U : 0U) + pfx_len + zeros + nd;
            const size_t pad = (width > 0 && (size_t)width > body) ? ((size_t)width - body) : 0U;
            if (!left_align && !f_zero && !j_tbuf_fill(&out, ' ', pad, atr)) goto oom;
            if (sign != '\0' && !oai_tbuf_append(&out, &sign, 1U, atr)) goto oom;
            if (!oai_tbuf_append(&out, pfx, pfx_len, atr)) goto oom;
            if (!left_align && f_zero) zeros += pad;
            if (!j_tbuf_fill(&out, '0', zeros, atr)) goto oom;
            for (size_t k = nd; k > 0U; --k) {
                if (!oai_tbuf_append(&out, &dig[k - 1U], 1U, atr)) goto oom;
            }
            if (left_align && !j_tbuf_fill(&out, ' ', pad, atr)) goto oom;
        } else if (conv == 'f' || conv == 'F' || conv == 'e' || conv == 'E' || conv == 'g' ||
                   conv == 'G') {
            if (!jv_is_num(arg)) {
                vm_set_err(vm, "numeric argument required for string % formatting");
                oai_tbuf_free(&out);
                return jv_fail(vm);
            }
            cspec[cl++] = conv;
            cspec[cl] = '\0';
            char nbuf[128];
            int n = snprintf(nbuf, sizeof(nbuf), cspec, jv_as_double(arg));
            if (n < 0 || (size_t)n >= sizeof(nbuf)) goto oom;
            if (!oai_tbuf_append(&out, nbuf, (size_t)n, atr)) goto oom;
        } else if (conv == 'c') {
            if (arg.kind == JV_STR && j_utf8_cp_count(arg.u.s.ptr, arg.u.s.len) == 1U) {
                if (!oai_tbuf_append_spans(&out, arg.u.s.ptr, arg.u.s.len, arg.u.s.spans,
                                           arg.u.s.num_spans, arg.u.s.trusted)) {
                    goto oom;
                }
            } else if (arg.kind == JV_INT && arg.u.i >= 0 && arg.u.i <= 0x10FFFF) {
                oai_buf u;
                oai_buf_init(&u);
                bool uok = append_utf8_cp(&u, (uint32_t)arg.u.i) &&
                           oai_tbuf_append(&out, u.data, u.len, atr);
                oai_buf_free(&u);
                if (!uok) goto oom;
            } else {
                vm_set_err(vm, "%c requires int or char");
                oai_tbuf_free(&out);
                return jv_fail(vm);
            }
        } else {
            vm_set_err(vm, "unsupported format character in string % formatting");
            oai_tbuf_free(&out);
            return jv_fail(vm);
        }
    }
    if (used_pos && is_seq && arg_idx < rhs.u.list->len) {
        vm_set_err(vm, "not all arguments converted during string formatting");
        oai_tbuf_free(&out);
        return jv_fail(vm);
    }
    return jv_str_from_tbuf_consume(&vm->arena, &out);

oom:
    oai_tbuf_free(&out);
    vm_set_err(vm, "out of memory during string % formatting");
    return jv_fail(vm);
}

static jv parse_mul(j_expr *e) {
    jv lhs = parse_pow(e);
    while (!e->vm->failed) {
        if (ex_match_op(e, "//")) {
            jv rhs = parse_pow(e);
            if (!e->skip && (lhs.kind == JV_UNDEF || rhs.kind == JV_UNDEF)) {
                vm_set_err(e->vm, "unsupported operand type Undefined for //");
                return jv_fail(e->vm);
            }
            if (!e->skip && jv_is_num(lhs) && jv_is_num(rhs)) {
                if (lhs.kind == JV_FLOAT || rhs.kind == JV_FLOAT) {
                    double d = jv_as_double(rhs);
                    if (d == 0.0) { vm_set_err(e->vm, "division by zero"); return jv_fail(e->vm); }
                    lhs = jv_float(floor(jv_as_double(lhs) / d));
                } else {
                    int64_t ai = (lhs.kind == JV_BOOL) ? (int64_t)lhs.u.b : lhs.u.i;
                    int64_t bi = (rhs.kind == JV_BOOL) ? (int64_t)rhs.u.b : rhs.u.i;
                    if (bi == 0) { vm_set_err(e->vm, "division by zero"); return jv_fail(e->vm); }
                    if (ai == INT64_MIN && bi == -1) {
                        vm_set_err(e->vm, "integer overflow");
                        return jv_fail(e->vm);
                    }
                    lhs = jv_int(py_floordiv_i64(ai, bi));
                }
            } else {
                lhs = jv_int(0);
            }
        } else if (ex_match_op(e, "/")) {
            jv rhs = parse_pow(e);
            if (!e->skip && (lhs.kind == JV_UNDEF || rhs.kind == JV_UNDEF)) {
                vm_set_err(e->vm, "unsupported operand type Undefined for /");
                return jv_fail(e->vm);
            }
            if (!e->skip && jv_is_num(lhs) && jv_is_num(rhs)) {
                double d = jv_as_double(rhs);
                if (d == 0.0) { vm_set_err(e->vm, "division by zero"); return jv_fail(e->vm); }
                lhs = jv_float(jv_as_double(lhs) / d);
            } else {
                lhs = jv_float(0.0);
            }
        } else if (ex_match_op(e, "*")) {
            jv rhs = parse_pow(e);
            if (!e->skip && (lhs.kind == JV_UNDEF || rhs.kind == JV_UNDEF)) {
                vm_set_err(e->vm, "unsupported operand type Undefined for *");
                return jv_fail(e->vm);
            }
            if (!e->skip && lhs.kind == JV_STR && rhs.kind == JV_INT) {
                lhs = str_repeat(e->vm, lhs.u.s, rhs.u.i);
            } else if (!e->skip && lhs.kind == JV_INT && rhs.kind == JV_STR) {
                lhs = str_repeat(e->vm, rhs.u.s, lhs.u.i);
            } else if (!e->skip && jv_is_num(lhs) && jv_is_num(rhs)) {
                if (lhs.kind == JV_FLOAT || rhs.kind == JV_FLOAT) {
                    lhs = jv_float(jv_as_double(lhs) * jv_as_double(rhs));
                } else {
                    int64_t ai = (lhs.kind == JV_BOOL) ? (int64_t)lhs.u.b : lhs.u.i;
                    int64_t bi = (rhs.kind == JV_BOOL) ? (int64_t)rhs.u.b : rhs.u.i;
                    int64_t prod = 0;
                    if (!i64_mul_checked(ai, bi, &prod)) {
                        vm_set_err(e->vm, "integer overflow");
                        return jv_fail(e->vm);
                    }
                    lhs = jv_int(prod);
                }
            } else {
                lhs = jv_int(0);
            }
        } else if (ex_match_op(e, "%")) {
            jv rhs = parse_pow(e);
            if (!e->skip && (lhs.kind == JV_UNDEF || (rhs.kind == JV_UNDEF && lhs.kind != JV_STR))) {
                vm_set_err(e->vm, "unsupported operand type Undefined for %");
                return jv_fail(e->vm);
            }
            if (!e->skip && lhs.kind == JV_STR) {
                lhs = py_str_percent_fmt(e->vm, lhs.u.s, rhs);
            } else if (!e->skip && jv_is_num(lhs) && jv_is_num(rhs)) {
                if (lhs.kind == JV_FLOAT || rhs.kind == JV_FLOAT) {
                    double d = jv_as_double(rhs);
                    if (d == 0.0) { vm_set_err(e->vm, "modulo by zero"); return jv_fail(e->vm); }
                    double a = jv_as_double(lhs);
                    double r = fmod(a, d);
                    if (r != 0.0 && ((r < 0.0) != (d < 0.0))) r += d;
                    lhs = jv_float(r);
                } else {
                    int64_t ai = (lhs.kind == JV_BOOL) ? (int64_t)lhs.u.b : lhs.u.i;
                    int64_t bi = (rhs.kind == JV_BOOL) ? (int64_t)rhs.u.b : rhs.u.i;
                    if (bi == 0) { vm_set_err(e->vm, "modulo by zero"); return jv_fail(e->vm); }
                    if (ai == INT64_MIN && bi == -1) {
                        lhs = jv_int(0);
                    } else {
                        lhs = jv_int(py_mod_i64(ai, bi));
                    }
                }
            } else {
                lhs = jv_int(0);
            }
        } else {
            break;
        }
    }
    return lhs;
}

static jv concat_strings(j_arena *a, jv lhs, jv rhs) {
    jv ls = jv_to_str(a, lhs);
    jv rs = jv_to_str(a, rhs);
    if (ls.u.s.len == 0U) return rs;
    if (rs.u.s.len == 0U) return ls;
    if (!ls.u.s.spans && !rs.u.s.spans && ls.u.s.trusted == rs.u.s.trusted) {
        char *buf = (char *)j_alloc(a, ls.u.s.len + rs.u.s.len + 1U);
        if (!buf) return jv_none();
        memcpy(buf, ls.u.s.ptr, ls.u.s.len);
        memcpy(buf + ls.u.s.len, rs.u.s.ptr, rs.u.s.len);
        buf[ls.u.s.len + rs.u.s.len] = '\0';
        return jv_str_view_t(buf, ls.u.s.len + rs.u.s.len, ls.u.s.trusted);
    }
    oai_tbuf tmp;
    oai_tbuf_init(&tmp);
    oai_tbuf_append_spans(&tmp, ls.u.s.ptr, ls.u.s.len, ls.u.s.spans, ls.u.s.num_spans,
                          ls.u.s.trusted);
    oai_tbuf_append_spans(&tmp, rs.u.s.ptr, rs.u.s.len, rs.u.s.spans, rs.u.s.num_spans,
                          rs.u.s.trusted);
    return jv_str_from_tbuf_consume(a, &tmp);
}

static jv parse_add(j_expr *e) {
    jv lhs = parse_mul(e);
    while (!e->vm->failed) {
        if (ex_match_op(e, "~")) {
            jv rhs = parse_mul(e);
            lhs = concat_strings(&e->vm->arena, lhs, rhs);
        } else if (ex_match_op(e, "+")) {
            jv rhs = parse_mul(e);
            if (!e->skip && (lhs.kind == JV_UNDEF || rhs.kind == JV_UNDEF)) {
                vm_set_err(e->vm, "unsupported operand type Undefined for +");
                return jv_fail(e->vm);
            }
            if (!e->skip && jv_is_num(lhs) && jv_is_num(rhs)) {
                if (lhs.kind == JV_FLOAT || rhs.kind == JV_FLOAT) {
                    lhs = jv_float(jv_as_double(lhs) + jv_as_double(rhs));
                } else {
                    int64_t ai = (lhs.kind == JV_BOOL) ? (int64_t)lhs.u.b : lhs.u.i;
                    int64_t bi = (rhs.kind == JV_BOOL) ? (int64_t)rhs.u.b : rhs.u.i;
                    int64_t sum = 0;
                    if (!i64_add_checked(ai, bi, &sum)) {
                        vm_set_err(e->vm, "integer overflow");
                        return jv_fail(e->vm);
                    }
                    lhs = jv_int(sum);
                }
            } else if (!e->skip && lhs.kind == JV_LIST && rhs.kind == JV_LIST) {
                bool lt = (lhs.u.list && lhs.u.list->is_tuple);
                bool rt = (rhs.u.list && rhs.u.list->is_tuple);
                if (lt != rt) {
                    vm_set_err(e->vm, "can only concatenate list to list or tuple to tuple");
                    return jv_fail(e->vm);
                }
                jv_list *nl = jv_list_new(&e->vm->arena,
                                          (lhs.u.list ? lhs.u.list->len : 0U) +
                                              (rhs.u.list ? rhs.u.list->len : 0U));
                if (!nl) return jv_fail(e->vm);
                nl->is_tuple = lt;
                for (size_t i = 0U; lhs.u.list && i < lhs.u.list->len; ++i) {
                    jv_list_push(&e->vm->arena, nl, lhs.u.list->items[i]);
                }
                for (size_t i = 0U; rhs.u.list && i < rhs.u.list->len; ++i) {
                    jv_list_push(&e->vm->arena, nl, rhs.u.list->items[i]);
                }
                lhs = (jv){.kind = JV_LIST, .untrusted = lhs.untrusted || rhs.untrusted, .u.list = nl};
            } else if (lhs.kind == JV_STR && rhs.kind == JV_STR) {
                lhs = concat_strings(&e->vm->arena, lhs, rhs);
            } else if (!e->skip && (lhs.kind == JV_DICT || rhs.kind == JV_DICT ||
                                    lhs.kind == JV_NONE || rhs.kind == JV_NONE ||
                                    lhs.kind == JV_LIST || rhs.kind == JV_LIST)) {
                vm_set_err(e->vm, "unsupported operand types for +");
                return jv_fail(e->vm);
            } else {
                lhs = concat_strings(&e->vm->arena, lhs, rhs);
            }
        } else if (ex_match_op(e, "-")) {
            jv rhs = parse_mul(e);
            if (!e->skip && (lhs.kind == JV_UNDEF || rhs.kind == JV_UNDEF)) {
                vm_set_err(e->vm, "unsupported operand type Undefined for -");
                return jv_fail(e->vm);
            }
            if (!e->skip && jv_is_num(lhs) && jv_is_num(rhs)) {
                if (lhs.kind == JV_FLOAT || rhs.kind == JV_FLOAT) {
                    lhs = jv_float(jv_as_double(lhs) - jv_as_double(rhs));
                } else {
                    int64_t ai = (lhs.kind == JV_BOOL) ? (int64_t)lhs.u.b : lhs.u.i;
                    int64_t bi = (rhs.kind == JV_BOOL) ? (int64_t)rhs.u.b : rhs.u.i;
                    int64_t diff = 0;
                    if (!i64_sub_checked(ai, bi, &diff)) {
                        vm_set_err(e->vm, "integer overflow");
                        return jv_fail(e->vm);
                    }
                    lhs = jv_int(diff);
                }
            } else {
                lhs = jv_int(0);
            }
        } else {
            break;
        }
    }
    return lhs;
}

static bool eval_in(j_vm *vm, jv needle, jv hay) {
    if (hay.kind == JV_STR) {
        if (needle.kind != JV_STR) return false;
        if (needle.u.s.len == 0U) return true;
        if (needle.u.s.len > hay.u.s.len) return false;
        for (size_t i = 0U; i + needle.u.s.len <= hay.u.s.len; ++i) {
            if (memcmp(hay.u.s.ptr + i, needle.u.s.ptr, needle.u.s.len) == 0) return true;
        }
        return false;
    }
    if (hay.kind == JV_LIST && hay.u.list) {
        for (size_t i = 0U; i < hay.u.list->len; ++i) {
            if (vm_equal(vm, needle, hay.u.list->items[i])) return true;
        }
        return false;
    }
    if (hay.kind == JV_DICT && hay.u.dict && needle.kind == JV_STR) {
        jv dummy;
        return jv_dict_get(hay.u.dict, needle.u.s.ptr, needle.u.s.len, &dummy);
    }
    return false;
}

/* `lhs is [not] test[(args)]`; the argument array stays out of parse_cmp's frame. */
[[gnu::noinline]] static jv cmp_is_test(j_expr *e, jv lhs) {
    bool neg = ex_match_kw(e, "not");
    const char *test = nullptr;
    size_t tl = 0U;
    if (!ex_read_ident(e, &test, &tl)) {
        e->vm->failed = true;
        return jv_none();
    }
    j_call_args targs;
    memset(&targs, 0, sizeof(targs));
    ex_ws(e);
    if (e->pos < e->len && e->src[e->pos] == '(') {
        if (!parse_call_args(e, &targs)) return jv_none();
    } else if (eq_s(test, tl, "equalto") || eq_s(test, tl, "eq") || eq_s(test, tl, "ne") ||
               eq_s(test, tl, "lt") || eq_s(test, tl, "lessthan") || eq_s(test, tl, "le") ||
               eq_s(test, tl, "gt") || eq_s(test, tl, "greaterthan") || eq_s(test, tl, "ge") ||
               eq_s(test, tl, "in") || eq_s(test, tl, "divisibleby") || eq_s(test, tl, "sameas")) {
        targs.pos_args[0] = parse_add(e);
        targs.n_pos = 1U;
    }
    bool res = e->skip ? false : eval_test(e->vm, lhs, test, tl, &targs);
    return jv_bool(neg ? !res : res);
}

static jv parse_cmp(j_expr *e) {
    jv lhs = parse_add(e);
    if (e->vm->failed) return lhs;
    for (;;) {
        if (ex_match_op(e, "==")) {
            jv rhs = parse_add(e);
            lhs = jv_bool(vm_equal(e->vm, lhs, rhs));
        } else if (ex_match_op(e, "!=")) {
            jv rhs = parse_add(e);
            lhs = jv_bool(!vm_equal(e->vm, lhs, rhs));
        } else if (ex_match_op(e, "<=")) {
            jv rhs = parse_add(e);
            if (e->skip) { lhs = jv_bool(false); continue; }
            bool ok = false;
            int c = jv_cmp_vals(e->vm, lhs, rhs, true, &ok);
            if (!ok) {
                vm_set_err(e->vm, "'<=' not supported between incompatible types");
                return jv_fail(e->vm);
            }
            lhs = jv_bool(c <= 0);
        } else if (ex_match_op(e, ">=")) {
            jv rhs = parse_add(e);
            if (e->skip) { lhs = jv_bool(false); continue; }
            bool ok = false;
            int c = jv_cmp_vals(e->vm, lhs, rhs, true, &ok);
            if (!ok) {
                vm_set_err(e->vm, "'>=' not supported between incompatible types");
                return jv_fail(e->vm);
            }
            lhs = jv_bool(c >= 0);
        } else if (ex_match_op(e, "<")) {
            jv rhs = parse_add(e);
            if (e->skip) { lhs = jv_bool(false); continue; }
            bool ok = false;
            int c = jv_cmp_vals(e->vm, lhs, rhs, true, &ok);
            if (!ok) {
                vm_set_err(e->vm, "'<' not supported between incompatible types");
                return jv_fail(e->vm);
            }
            lhs = jv_bool(c < 0);
        } else if (ex_match_op(e, ">")) {
            jv rhs = parse_add(e);
            if (e->skip) { lhs = jv_bool(false); continue; }
            bool ok = false;
            int c = jv_cmp_vals(e->vm, lhs, rhs, true, &ok);
            if (!ok) {
                vm_set_err(e->vm, "'>' not supported between incompatible types");
                return jv_fail(e->vm);
            }
            lhs = jv_bool(c > 0);
        } else if (ex_match_kw(e, "in")) {
            jv rhs = parse_add(e);
            if (!e->skip && rhs.kind != JV_STR && rhs.kind != JV_LIST && rhs.kind != JV_DICT &&
                rhs.kind != JV_UNDEF) {
                vm_set_err(e->vm, "argument of 'in' is not iterable");
                return jv_fail(e->vm);
            }
            lhs = jv_bool(e->skip ? false : eval_in(e->vm, lhs, rhs));
        } else if (ex_match_kw(e, "is")) {
            lhs = cmp_is_test(e, lhs);
            if (e->vm->failed) return jv_none();
        } else {
            size_t save = e->pos;
            if (ex_match_kw(e, "not") && ex_match_kw(e, "in")) {
                jv rhs = parse_add(e);
                if (!e->skip && rhs.kind != JV_STR && rhs.kind != JV_LIST && rhs.kind != JV_DICT &&
                    rhs.kind != JV_UNDEF) {
                    vm_set_err(e->vm, "argument of 'not in' is not iterable");
                    return jv_fail(e->vm);
                }
                lhs = jv_bool(e->skip ? false : !eval_in(e->vm, lhs, rhs));
            } else {
                e->pos = save;
                break;
            }
        }
    }
    return lhs;
}

static jv parse_not(j_expr *e) {
    if (ex_match_kw(e, "not")) {
        if (!ex_enter(e)) return jv_none();
        const jv inner = parse_not(e);
        ex_leave(e);
        return jv_bool(!jv_truthy(inner));
    }
    return parse_cmp(e);
}

static jv parse_and(j_expr *e) {
    jv lhs = parse_not(e);
    while (!e->vm->failed && ex_match_kw(e, "and")) {
        bool saved = e->skip;
        if (!jv_truthy(lhs)) e->skip = true;
        jv rhs = parse_not(e);
        e->skip = saved;
        if (!saved) lhs = jv_truthy(lhs) ? rhs : lhs;
    }
    return lhs;
}

static jv parse_or(j_expr *e) {
    jv lhs = parse_and(e);
    while (!e->vm->failed && ex_match_kw(e, "or")) {
        bool saved = e->skip;
        if (jv_truthy(lhs)) e->skip = true;
        jv rhs = parse_and(e);
        e->skip = saved;
        if (!saved) lhs = jv_truthy(lhs) ? lhs : rhs;
    }
    return lhs;
}

/*
 * True when the expression starting at `e->pos` contains a top-level inline-if keyword before
 * it ends (unmatched closer, top-level `,` or `:`). A conservative scan: it may only be wrong
 * in the "yes" direction, which merely costs one extra skip-mode pass.
 */
static bool expr_has_inline_if(const j_expr *e) {
    int depth = 0;
    char in_q = '\0';
    for (size_t i = e->pos; i < e->len; ++i) {
        char c = e->src[i];
        if (in_q != '\0') {
            if (c == '\\' && i + 1U < e->len) {
                i++;
            } else if (c == in_q) {
                in_q = '\0';
            }
            continue;
        }
        if (c == '\'' || c == '"') {
            in_q = c;
        } else if (c == '(' || c == '[' || c == '{') {
            depth++;
        } else if (c == ')' || c == ']' || c == '}') {
            if (depth == 0) return false;
            depth--;
        } else if (depth == 0 && (c == ',' || c == ':')) {
            return false;
        } else if (depth == 0 && c == 'i' && i + 1U < e->len && e->src[i + 1U] == 'f' &&
                   (i == e->pos || !is_id_cont(e->src[i - 1U])) &&
                   (i + 2U == e->len || !is_id_cont(e->src[i + 2U]))) {
            return true;
        }
    }
    return false;
}

/*
 * `X if C else Y`: only the taken branch is evaluated. `X` precedes `C` in the source, so when an
 * inline-if follows it is first parsed in skip mode (no evaluation, no semantic errors) and
 * re-parsed live afterwards if `C` selects it. A missing `else` yields Undefined, as in Jinja2.
 */
static jv parse_expr(j_expr *e) {
    if (!ex_enter(e)) return jv_none();
    const bool outer_skip = e->skip;
    const size_t start = e->pos;
    const bool maybe_cond = !outer_skip && expr_has_inline_if(e);
    if (maybe_cond) e->skip = true;
    jv val = parse_or(e);
    e->skip = outer_skip;
    if (!e->vm->failed && ex_match_kw(e, "if")) {
        jv cond = parse_or(e);
        const bool take_val = jv_truthy(cond);
        jv alt = jv_undef();
        size_t end_pos = e->pos;
        if (!e->vm->failed && ex_match_kw(e, "else")) {
            e->skip = outer_skip || take_val;
            alt = parse_expr(e);
            e->skip = outer_skip;
            end_pos = e->pos;
        }
        if (maybe_cond && take_val && !e->vm->failed) {
            e->pos = start;
            val = parse_or(e);
            e->pos = end_pos;
        }
        val = take_val ? val : alt;
    } else if (maybe_cond && !e->vm->failed) {
        e->pos = start;
        val = parse_or(e);
    }
    ex_leave(e);
    return val;
}

static jv eval_expr_str(j_vm *vm, const char *s, size_t len) {
    j_expr e = {.vm = vm, .src = s, .len = len, .pos = 0U};
    jv v = parse_expr(&e);
    ex_ws(&e);
    if (e.pos != e.len) {
        vm->failed = true;
    }
    return v;
}

/* ---- Statement Block Execution ---- */

static bool stmt_kw_is(const j_tpl_tok *t, const char *kw) {
    if (t->kind != JTOK_STMT) return false;
    size_t kl = strlen(kw);
    if (t->len < kl || memcmp(t->ptr, kw, kl) != 0) return false;
    return t->len == kl || is_jspace(t->ptr[kl]) || t->ptr[kl] == '(';
}

static bool skip_matching_block(const j_tpl_tok *toks, size_t n, size_t *io_i,
                                const char *open_kw, const char *close_kw) {
    uint32_t nest = 1U;
    size_t i = *io_i + 1U;
    while (i < n) {
        if (stmt_kw_is(&toks[i], open_kw)) {
            nest++;
        } else if (stmt_kw_is(&toks[i], close_kw)) {
            nest--;
            if (nest == 0U) {
                *io_i = i;
                return true;
            }
        }
        i++;
    }
    return false;
}

static bool exec_range(j_vm *vm, const j_tpl_tok *toks, size_t start, size_t end);

static bool exec_if(j_vm *vm, const j_tpl_tok *toks, size_t n, size_t *io_i) {
    size_t cur = *io_i;
    bool taken = false;
    size_t i = cur;
    for (;;) {
        const j_tpl_tok *hdr = &toks[i];
        bool is_else = stmt_kw_is(hdr, "else");
        bool cond_ok = false;
        if (!taken) {
            if (is_else) {
                cond_ok = true;
            } else {
                size_t kw_len = stmt_kw_is(hdr, "if") ? 2U : 4U;
                jv cv = eval_expr_str(vm, hdr->ptr + kw_len, hdr->len - kw_len);
                if (vm->failed) return false;
                cond_ok = jv_truthy(cv);
            }
        }
        /* Find matching elif / else / endif at nesting depth 0, ignoring inner for...else blocks. */
        size_t body_start = i + 1U;
        size_t j = body_start;
        uint32_t nest = 0U;
        uint32_t for_nest = 0U;
        while (j < n) {
            if (stmt_kw_is(&toks[j], "if")) {
                nest++;
            } else if (stmt_kw_is(&toks[j], "endif")) {
                if (nest == 0U && for_nest == 0U) break;
                if (nest > 0U) nest--;
            } else if (stmt_kw_is(&toks[j], "for")) {
                for_nest++;
            } else if (stmt_kw_is(&toks[j], "endfor")) {
                if (for_nest > 0U) for_nest--;
            } else if (nest == 0U && for_nest == 0U &&
                       (stmt_kw_is(&toks[j], "elif") || stmt_kw_is(&toks[j], "else"))) {
                break;
            }
            j++;
        }
        if (j >= n) {
            vm->failed = true;
            return false;
        }
        if (cond_ok) {
            taken = true;
            if (!exec_range(vm, toks, body_start, j)) return false;
        }
        if (stmt_kw_is(&toks[j], "endif")) {
            *io_i = j;
            return true;
        }
        i = j;
    }
}

static bool stmt_has_top_level_kw(const char *s, size_t len, const char *kw) {
    size_t kl = strlen(kw);
    int depth = 0;
    char in_q = '\0';
    for (size_t i = 0U; i < len; ++i) {
        char c = s[i];
        if (in_q) {
            if (c == '\\' && i + 1U < len) { i++; continue; }
            if (c == in_q) in_q = '\0';
            continue;
        }
        if (c == '\'' || c == '"') { in_q = c; continue; }
        if (c == '(' || c == '[' || c == '{') { depth++; continue; }
        if (c == ')' || c == ']' || c == '}') { if (depth > 0) depth--; continue; }
        if (depth == 0 && i + kl <= len && memcmp(s + i, kw, kl) == 0) {
            bool ok_l = (i == 0U || !is_id_cont(s[i - 1U]));
            bool ok_r = (i + kl == len || !is_id_cont(s[i + kl]));
            if (ok_l && ok_r) return true;
        }
    }
    return false;
}

static bool is_block_set_stmt(const j_tpl_tok *t) {
    if (!stmt_kw_is(t, "set")) return false;
    int depth = 0;
    char in_q = '\0';
    for (size_t i = 3U; i < t->len; ++i) {
        char c = t->ptr[i];
        if (in_q) {
            if (c == '\\' && i + 1U < t->len) { i++; continue; }
            if (c == in_q) in_q = '\0';
            continue;
        }
        if (c == '\'' || c == '"') { in_q = c; continue; }
        if (c == '(' || c == '[' || c == '{') { depth++; continue; }
        if (c == ')' || c == ']' || c == '}') { if (depth > 0) depth--; continue; }
        if (depth == 0 && c == '=') return false;
    }
    return true;
}

static bool skip_matching_block_set(const j_tpl_tok *toks, size_t n, size_t *io_i) {
    uint32_t nest = 1U;
    size_t i = *io_i + 1U;
    while (i < n) {
        if (is_block_set_stmt(&toks[i])) {
            nest++;
        } else if (stmt_kw_is(&toks[i], "endset")) {
            nest--;
            if (nest == 0U) {
                *io_i = i;
                return true;
            }
        }
        i++;
    }
    return false;
}

static bool parse_macro_params(j_expr *e, jv_macro *m) {
    m->n_params = 0U;
    if (!ex_match_op(e, "(")) return false;
    ex_ws(e);
    if (ex_match_op(e, ")")) return true;
    for (;;) {
        const char *pn = nullptr;
        size_t pl = 0U;
        if (!ex_read_ident(e, &pn, &pl)) return false;
        if (m->n_params >= 16U) return false;
        size_t idx = m->n_params++;
        m->param_names[idx] = pn;
        m->param_lens[idx] = pl;
        m->has_default[idx] = false;
        ex_ws(e);
        if (ex_match_op(e, "=")) {
            ex_ws(e);
            size_t dstart = e->pos;
            int depth = 0;
            char in_q = '\0';
            while (e->pos < e->len) {
                char ch = e->src[e->pos];
                if (in_q) {
                    if (ch == '\\' && e->pos + 1U < e->len) { e->pos += 2U; continue; }
                    if (ch == in_q) in_q = '\0';
                    e->pos++;
                    continue;
                }
                if (ch == '\'' || ch == '"') { in_q = ch; e->pos++; continue; }
                if (ch == '(' || ch == '[' || ch == '{') { depth++; e->pos++; continue; }
                if (ch == ')' || ch == ']' || ch == '}') {
                    if (depth == 0) break;
                    depth--;
                    e->pos++;
                    continue;
                }
                if (depth == 0 && ch == ',') break;
                e->pos++;
            }
            m->param_defaults[idx] = e->src + dstart;
            m->param_def_lens[idx] = e->pos - dstart;
            m->has_default[idx] = true;
        }
        ex_ws(e);
        if (ex_match_op(e, ",")) {
            ex_ws(e);
            if (ex_match_op(e, ")")) return true;
            continue;
        }
        return ex_match_op(e, ")");
    }
}

static bool exec_macro_def(j_vm *vm, const j_tpl_tok *toks, size_t n, size_t *io_i) {
    const j_tpl_tok *hdr = &toks[*io_i];
    j_expr e = {.vm = vm, .src = hdr->ptr + 5U, .len = hdr->len - 5U, .pos = 0U};
    const char *mname = nullptr;
    size_t ml = 0U;
    if (!ex_read_ident(&e, &mname, &ml)) { vm->failed = true; return false; }
    jv_macro *m = (jv_macro *)j_alloc(&vm->arena, sizeof(*m));
    if (!m) { vm->failed = true; return false; }
    memset(m, 0, sizeof(*m));
    if (!parse_macro_params(&e, m)) { vm->failed = true; return false; }
    size_t end_idx = *io_i;
    if (!skip_matching_block(toks, n, &end_idx, "macro", "endmacro")) {
        vm->failed = true;
        return false;
    }
    m->toks = toks;
    m->body_start = *io_i + 1U;
    m->body_end = end_idx;
    if (!vm_set_var(vm, mname, ml, (jv){.kind = JV_MACRO, .u.macro = m})) {
        vm->failed = true;
        return false;
    }
    *io_i = end_idx;
    return true;
}

static bool exec_call_stmt(j_vm *vm, const j_tpl_tok *toks, size_t n, size_t *io_i) {
    const j_tpl_tok *hdr = &toks[*io_i];
    j_expr e = {.vm = vm, .src = hdr->ptr + 4U, .len = hdr->len - 4U, .pos = 0U};
    jv_macro *caller = (jv_macro *)j_alloc(&vm->arena, sizeof(*caller));
    if (!caller) { vm->failed = true; return false; }
    memset(caller, 0, sizeof(*caller));
    ex_ws(&e);
    if (e.pos < e.len && e.src[e.pos] == '(') {
        if (!parse_macro_params(&e, caller)) { vm->failed = true; return false; }
    }
    size_t end_idx = *io_i;
    if (!skip_matching_block(toks, n, &end_idx, "call", "endcall")) {
        vm->failed = true;
        return false;
    }
    caller->toks = toks;
    caller->body_start = *io_i + 1U;
    caller->body_end = end_idx;

    jv_macro *saved_caller = vm->pending_caller;
    vm->pending_caller = caller;
    jv res = parse_expr(&e);
    vm->pending_caller = saved_caller;
    if (vm->failed) return false;
    jv s = jv_to_str(&vm->arena, res);
    if (!vm_emit_jv_str(vm, s.u.s)) return false;
    *io_i = end_idx;
    return true;
}

static bool exec_filter_stmt(j_vm *vm, const j_tpl_tok *toks, size_t n, size_t *io_i) {
    const j_tpl_tok *hdr = &toks[*io_i];
    size_t end_idx = *io_i;
    if (!skip_matching_block(toks, n, &end_idx, "filter", "endfilter")) {
        vm->failed = true;
        return false;
    }
    oai_tbuf cap;
    oai_tbuf_init(&cap);
    oai_tbuf *saved = vm->out;
    vm->out = &cap;
    bool ok = exec_range(vm, toks, *io_i + 1U, end_idx);
    vm->out = saved;
    if (!ok || vm->failed) { oai_tbuf_free(&cap); return false; }
    jv v = jv_str_from_tbuf_consume(&vm->arena, &cap);

    j_expr e = {.vm = vm, .src = hdr->ptr + 6U, .len = hdr->len - 6U, .pos = 0U};
    for (;;) {
        const char *fn = nullptr;
        size_t fl = 0U;
        if (!ex_read_ident(&e, &fn, &fl)) { vm->failed = true; return false; }
        j_call_args args;
        memset(&args, 0, sizeof(args));
        ex_ws(&e);
        if (e.pos < e.len && e.src[e.pos] == '(') {
            if (!parse_call_args(&e, &args)) return false;
        }
        v = eval_filter(vm, v, fn, fl, &args);
        if (vm->failed) return false;
        if (!ex_match_op(&e, "|")) break;
    }
    jv s = jv_to_str(&vm->arena, v);
    if (!vm_emit_jv_str(vm, s.u.s)) return false;
    *io_i = end_idx;
    return true;
}

static bool exec_for(j_vm *vm, const j_tpl_tok *toks, size_t n, size_t *io_i) {
    const j_tpl_tok *hdr = &toks[*io_i];
    j_expr e = {.vm = vm, .src = hdr->ptr + 3U, .len = hdr->len - 3U, .pos = 0U};
    bool has_paren = ex_match_op(&e, "(");
    const char *v1 = nullptr, *v2 = nullptr;
    size_t v1l = 0U, v2l = 0U;
    if (!ex_read_ident(&e, &v1, &v1l)) {
        vm->failed = true;
        return false;
    }
    if (ex_match_op(&e, ",")) {
        if (!ex_read_ident(&e, &v2, &v2l)) {
            vm->failed = true;
            return false;
        }
    }
    if (has_paren && !ex_match_op(&e, ")")) {
        vm->failed = true;
        return false;
    }
    if (!ex_match_kw(&e, "in")) {
        vm->failed = true;
        return false;
    }
    /* Parse iterable without swallowing a trailing loop filter `if cond` (which has no `else`). */
    jv iter_val = parse_or(&e);
    if (vm->failed) return false;
    const char *filter_src = nullptr;
    size_t filter_len = 0U;
    ex_ws(&e);
    while (!vm->failed && e.pos < e.len) {
        size_t save_if = e.pos;
        if (ex_match_kw(&e, "if")) {
            if (stmt_has_top_level_kw(e.src + e.pos, e.len - e.pos, "else")) {
                /* Ternary `iter_a if cond else iter_b`! */
                jv tcond = parse_or(&e);
                if (!ex_match_kw(&e, "else")) { vm->failed = true; return false; }
                bool saved_skip = e.skip;
                if (jv_truthy(tcond)) e.skip = true;
                jv talt = parse_or(&e);
                e.skip = saved_skip;
                if (vm->failed) return false;
                iter_val = jv_truthy(tcond) ? iter_val : talt;
                continue;
            }
            /* Loop filter `for x in xs if cond`! */
            filter_src = e.src + e.pos;
            filter_len = e.len - e.pos;
            e.pos = e.len;
            break;
        }
        e.pos = save_if;
        break;
    }
    ex_ws(&e);
    if (e.pos != e.len) { vm->failed = true; return false; }

    /* Find matching endfor (and optional top-level else, ignoring inner if/else). */
    size_t body_start = *io_i + 1U;
    size_t else_idx = n;
    size_t end_idx = n;
    uint32_t nest = 0U;
    uint32_t if_nest = 0U;
    for (size_t j = body_start; j < n; ++j) {
        if (stmt_kw_is(&toks[j], "for")) {
            nest++;
        } else if (stmt_kw_is(&toks[j], "endfor")) {
            if (nest == 0U) {
                end_idx = j;
                break;
            }
            nest--;
        } else if (nest == 0U) {
            if (stmt_kw_is(&toks[j], "if")) {
                if_nest++;
            } else if (stmt_kw_is(&toks[j], "endif") && if_nest > 0U) {
                if_nest--;
            } else if (if_nest == 0U && stmt_kw_is(&toks[j], "else") && else_idx == n) {
                else_idx = j;
            }
        }
    }
    if (end_idx >= n) {
        vm->failed = true;
        return false;
    }
    size_t body_end = (else_idx < end_idx) ? else_idx : end_idx;

    /* Materialize iteration list and apply optional `if cond` loop filter BEFORE computing
     * loop.length / loop.first / loop.last / loop.previtem / loop.nextitem! */
    jv_list *raw_items = jv_to_iter_list(vm, iter_val);
    jv_list *items = raw_items;
    if (filter_src && raw_items && raw_items->len > 0U) {
        items = jv_list_new(&vm->arena, raw_items->len);
        if (!items || !vm_push_scope(vm)) return false;
        for (size_t idx = 0U; idx < raw_items->len; ++idx) {
            if (!vm_tick(vm)) { vm_pop_scope(vm); return false; }
            jv item = raw_items->items[idx];
            if (v2) {
                bool is_pair = (item.kind == JV_LIST && item.u.list && item.u.list->len >= 2U);
                vm_set_var(vm, v1, v1l, is_pair ? item.u.list->items[0] : item);
                vm_set_var(vm, v2, v2l, is_pair ? item.u.list->items[1] : jv_none());
            } else {
                vm_set_var(vm, v1, v1l, item);
            }
            jv fv = eval_expr_str(vm, filter_src, filter_len);
            if (vm->failed) { vm_pop_scope(vm); return false; }
            if (jv_truthy(fv)) jv_list_push(&vm->arena, items, item);
        }
        vm_pop_scope(vm);
    }

    size_t count = items ? items->len : 0U;
    if (count == 0U) {
        if (else_idx < end_idx && !exec_range(vm, toks, else_idx + 1U, end_idx)) return false;
        *io_i = end_idx;
        return true;
    }

    if (!vm_push_scope(vm)) return false;
    jv_dict *loop_d = jv_dict_new(&vm->arena, 12U);
    if (!loop_d) {
        vm->failed = true;
        vm_pop_scope(vm);
        return false;
    }
    vm_set_var(vm, "loop", 4U, (jv){.kind = JV_DICT, .u.dict = loop_d});
    bool ok = true;
    for (size_t idx = 0U; idx < count; ++idx) {
        if (!vm_tick(vm)) { ok = false; break; }
        jv item = items->items[idx];
        if (v2) {
            bool is_pair = (item.kind == JV_LIST && item.u.list && item.u.list->len >= 2U);
            vm_set_var(vm, v1, v1l, is_pair ? item.u.list->items[0] : item);
            vm_set_var(vm, v2, v2l, is_pair ? item.u.list->items[1] : jv_none());
        } else {
            vm_set_var(vm, v1, v1l, item);
        }

        jv_dict_set(&vm->arena, loop_d, "index0", 6U, jv_int((int64_t)idx));
        jv_dict_set(&vm->arena, loop_d, "index", 5U, jv_int((int64_t)idx + 1));
        jv_dict_set(&vm->arena, loop_d, "first", 5U, jv_bool(idx == 0U));
        jv_dict_set(&vm->arena, loop_d, "last", 4U, jv_bool(idx + 1U == count));
        jv_dict_set(&vm->arena, loop_d, "length", 6U, jv_int((int64_t)count));
        jv_dict_set(&vm->arena, loop_d, "revindex0", 9U, jv_int((int64_t)(count - 1U - idx)));
        jv_dict_set(&vm->arena, loop_d, "revindex", 8U, jv_int((int64_t)(count - idx)));
        jv_dict_set(&vm->arena, loop_d, "previtem", 8U,
                    (idx > 0U) ? items->items[idx - 1U] : jv_undef());
        jv_dict_set(&vm->arena, loop_d, "nextitem", 8U,
                    (idx + 1U < count) ? items->items[idx + 1U] : jv_undef());

        if (!exec_range(vm, toks, body_start, body_end)) { ok = false; break; }
        if (vm->flow == JFLOW_BREAK) {
            vm->flow = JFLOW_NONE;
            break;
        }
        if (vm->flow == JFLOW_CONTINUE) {
            vm->flow = JFLOW_NONE;
            continue;
        }
    }
    vm_pop_scope(vm);
    if (ok) *io_i = end_idx;
    return ok;
}

static bool exec_set(j_vm *vm, const j_tpl_tok *toks, size_t n, size_t *io_i) {
    const j_tpl_tok *hdr = &toks[*io_i];
    j_expr e = {.vm = vm, .src = hdr->ptr + 3U, .len = hdr->len - 3U, .pos = 0U};
    const char *base = nullptr, *field = nullptr, *v2 = nullptr;
    size_t bl = 0U, fl = 0U, v2l = 0U;
    if (!ex_read_ident(&e, &base, &bl)) { vm->failed = true; return false; }

    /* Block set: `{% set x %}...{% endset %}` or `{% set x | filter %}...{% endset %}`. */
    if (is_block_set_stmt(hdr)) {
        size_t end_idx = *io_i;
        if (!skip_matching_block_set(toks, n, &end_idx)) { vm->failed = true; return false; }
        oai_tbuf cap;
        oai_tbuf_init(&cap);
        oai_tbuf *saved = vm->out;
        vm->out = &cap;
        bool ok = exec_range(vm, toks, *io_i + 1U, end_idx);
        vm->out = saved;
        if (!ok || vm->failed) { oai_tbuf_free(&cap); return false; }
        jv val = jv_str_from_tbuf_consume(&vm->arena, &cap);
        while (ex_match_op(&e, "|")) {
            const char *fn = nullptr;
            size_t fnl = 0U;
            if (!ex_read_ident(&e, &fn, &fnl)) { vm->failed = true; return false; }
            j_call_args fargs;
            memset(&fargs, 0, sizeof(fargs));
            ex_ws(&e);
            if (e.pos < e.len && e.src[e.pos] == '(') {
                if (!parse_call_args(&e, &fargs)) return false;
            }
            val = eval_filter(vm, val, fn, fnl, &fargs);
            if (vm->failed) return false;
        }
        *io_i = end_idx;
        return vm_set_var(vm, base, bl, val);
    }

    bool is_attr = ex_match_op(&e, ".");
    if (is_attr && !ex_read_ident(&e, &field, &fl)) { vm->failed = true; return false; }
    bool is_pair = (!is_attr && ex_match_op(&e, ","));
    if (is_pair && !ex_read_ident(&e, &v2, &v2l)) { vm->failed = true; return false; }
    if (!ex_match_op(&e, "=")) { vm->failed = true; return false; }
    jv val = parse_expr(&e);
    if (vm->failed) return false;
    if (is_attr) {
        jv target = vm_get_var(vm, base, bl);
        if (target.kind != JV_DICT || !target.u.dict) { vm->failed = true; return false; }
        return jv_dict_set(&vm->arena, target.u.dict, field, fl, val);
    }
    if (is_pair) {
        bool has_two = (val.kind == JV_LIST && val.u.list && val.u.list->len >= 2U);
        return vm_set_var(vm, base, bl, has_two ? val.u.list->items[0] : val) &&
               vm_set_var(vm, v2, v2l, has_two ? val.u.list->items[1] : jv_none());
    }
    return vm_set_var(vm, base, bl, val);
}

static bool exec_range(j_vm *vm, const j_tpl_tok *toks, size_t start, size_t end) {
    if (vm->block_depth >= OAI_JINJA_MAX_BLOCK_DEPTH) {
        vm_set_err(vm, "chat template block nesting depth limit exceeded");
        vm->failed = true;
        return false;
    }
    if (!vm_stack_ok(vm)) return false;
    vm->block_depth++;
    bool ok = true;
    for (size_t i = start; ok && i < end && vm->flow == JFLOW_NONE; ++i) {
        if (!vm_tick(vm)) { ok = false; break; }
        const j_tpl_tok *t = &toks[i];
        if (t->kind == JTOK_TEXT) {
            ok = vm_emit_trusted(vm, t->ptr, t->len);
        } else if (t->kind == JTOK_EXPR) {
            jv v = eval_expr_str(vm, t->ptr, t->len);
            if (vm->failed) { ok = false; break; }
            jv s = jv_to_str(&vm->arena, v);
            ok = vm_emit_jv_str(vm, s.u.s);
        } else if (stmt_kw_is(t, "if")) {
            ok = exec_if(vm, toks, end, &i);
        } else if (stmt_kw_is(t, "for")) {
            ok = exec_for(vm, toks, end, &i);
        } else if (stmt_kw_is(t, "set")) {
            ok = exec_set(vm, toks, end, &i);
        } else if (stmt_kw_is(t, "macro")) {
            ok = exec_macro_def(vm, toks, end, &i);
        } else if (stmt_kw_is(t, "call")) {
            ok = exec_call_stmt(vm, toks, end, &i);
        } else if (stmt_kw_is(t, "filter")) {
            ok = exec_filter_stmt(vm, toks, end, &i);
        } else if (stmt_kw_is(t, "do")) {
            (void)eval_expr_str(vm, t->ptr + 2U, t->len - 2U);
            ok = !vm->failed;
        } else if (stmt_kw_is(t, "break")) {
            vm->flow = JFLOW_BREAK;
        } else if (stmt_kw_is(t, "continue")) {
            vm->flow = JFLOW_CONTINUE;
        } else if (stmt_kw_is(t, "generation") || stmt_kw_is(t, "endgeneration")) {
            continue;
        } else {
            vm_set_err(vm, "unsupported statement in chat template");
            vm->failed = true;
            ok = false;
        }
    }
    vm->block_depth--;
    return ok;
}

struct oai_jinja_prog {
    j_arena arena;
    j_tpl_tok *toks;
    size_t n_toks;
};

oai_jinja_prog *oai_jinja_compile(const char *tpl, size_t tpl_len) {
    if (!tpl || tpl_len == 0U) return nullptr;
    oai_jinja_prog *prog = (oai_jinja_prog *)calloc(1U, sizeof(*prog));
    if (!prog) return nullptr;
    char *copy = j_strdup_n(&prog->arena, tpl, tpl_len);
    if (!copy || !tokenize_template(&prog->arena, copy, tpl_len, &prog->toks, &prog->n_toks) ||
        prog->arena.oom) {
        oai_jinja_free(prog);
        return nullptr;
    }
    return prog;
}

void oai_jinja_free(oai_jinja_prog *prog) {
    if (!prog) return;
    j_arena_free(&prog->arena);
    free(prog);
}

static jv jv_from_json_reader(j_arena *a, velri_json_reader *r, bool untrusted, uint32_t depth,
                               bool *out_ok) {
    if (depth > JV_MAX_WALK_DEPTH || a->oom) {
        *out_ok = false;
        return jv_none();
    }
    velri_json_type t = velri_json_peek(r);
    if (t == VELRI_JSON_NULL) {
        if (velri_json_read_null(r) != VELRI_RC_OK) { *out_ok = false; return jv_none(); }
        jv v = jv_none();
        v.untrusted = untrusted;
        return v;
    }
    if (t == VELRI_JSON_BOOL) {
        bool bv = false;
        if (velri_json_read_bool(r, &bv) != VELRI_RC_OK) { *out_ok = false; return jv_none(); }
        jv v = jv_bool(bv);
        v.untrusted = untrusted;
        return v;
    }
    if (t == VELRI_JSON_NUMBER) {
        size_t p0 = r->pos;
        bool is_float = false;
        for (size_t p = p0; p < r->len; ++p) {
            char c = r->data[p];
            if (c == '.' || c == 'e' || c == 'E') { is_float = true; break; }
            if (!((c >= '0' && c <= '9') || c == '-' || c == '+')) break;
        }
        if (!is_float) {
            int64_t iv = 0;
            size_t saved = r->pos;
            if (velri_json_read_i64(r, &iv) == VELRI_RC_OK) {
                jv v = jv_int(iv);
                v.untrusted = untrusted;
                return v;
            }
            r->pos = saved;
            r->err_msg[0] = '\0';
        }
        double dv = 0.0;
        if (velri_json_read_f64(r, &dv) != VELRI_RC_OK) { *out_ok = false; return jv_none(); }
        jv v = jv_float(dv);
        v.untrusted = untrusted;
        return v;
    }
    if (t == VELRI_JSON_STRING) {
        velri_json_str js;
        if (velri_json_read_string(r, &js) != VELRI_RC_OK) { *out_ok = false; return jv_none(); }
        char *buf = (char *)j_alloc(a, js.len + 1U);
        if (!buf) { *out_ok = false; return jv_none(); }
        size_t dlen = 0U;
        if (velri_json_str_decode(js, buf, js.len + 1U, &dlen) != VELRI_RC_OK) {
            *out_ok = false;
            return jv_none();
        }
        buf[dlen] = '\0';
        return jv_str_view_t(buf, dlen, !untrusted);
    }
    if (t == VELRI_JSON_ARRAY) {
        velri_json_iter it;
        if (velri_json_begin_array(r, &it) != VELRI_RC_OK) { *out_ok = false; return jv_none(); }
        jv_list *l = jv_list_new(a, 4U);
        if (!l) { *out_ok = false; return jv_none(); }
        bool more = false;
        velri_rc rc = VELRI_RC_OK;
        while ((rc = velri_json_next_elem(r, &it, &more)) == VELRI_RC_OK && more) {
            jv elem = jv_from_json_reader(a, r, untrusted, depth + 1U, out_ok);
            if (!*out_ok || !jv_list_push(a, l, elem)) { *out_ok = false; return jv_none(); }
        }
        if (rc != VELRI_RC_OK) { *out_ok = false; return jv_none(); }
        return (jv){.kind = JV_LIST, .untrusted = untrusted, .u.list = l};
    }
    if (t == VELRI_JSON_OBJECT) {
        velri_json_iter it;
        if (velri_json_begin_object(r, &it) != VELRI_RC_OK) { *out_ok = false; return jv_none(); }
        jv_dict *d = jv_dict_new(a, 4U);
        if (!d) { *out_ok = false; return jv_none(); }
        velri_json_str k;
        bool more = false;
        velri_rc rc = VELRI_RC_OK;
        while ((rc = velri_json_next_member(r, &it, &k, &more)) == VELRI_RC_OK && more) {
            char *kb = (char *)j_alloc(a, k.len + 1U);
            if (!kb) { *out_ok = false; return jv_none(); }
            size_t kl = 0U;
            if (velri_json_str_decode(k, kb, k.len + 1U, &kl) != VELRI_RC_OK) {
                *out_ok = false;
                return jv_none();
            }
            jv val = jv_from_json_reader(a, r, untrusted, depth + 1U, out_ok);
            if (!*out_ok || !jv_dict_set_t(a, d, kb, kl, !untrusted, val)) {
                *out_ok = false;
                return jv_none();
            }
        }
        if (rc != VELRI_RC_OK) { *out_ok = false; return jv_none(); }
        return (jv){.kind = JV_DICT, .untrusted = untrusted, .u.dict = d};
    }
    *out_ok = false;
    return jv_none();
}

static jv jv_from_json(j_arena *a, const char *json, size_t len, bool untrusted, bool *out_ok) {
    *out_ok = true;
    velri_json_reader r;
    velri_json_init(&r, json, len);
    jv v = jv_from_json_reader(a, &r, untrusted, 0U, out_ok);
    if (*out_ok && velri_json_finish(&r) != VELRI_RC_OK) {
        *out_ok = false;
    }
    return v;
}

bool oai_jinja_eval(const oai_jinja_prog *prog, const oai_jinja_inputs *inputs, oai_tbuf *out,
                    char *err_msg, size_t err_cap) {
    if (err_msg && err_cap > 0U) err_msg[0] = '\0';
    if (!prog || !inputs || !out) {
        if (err_msg && err_cap > 0U) snprintf(err_msg, err_cap, "invalid chat template arguments");
        return false;
    }
    oai_tbuf_clear(out);

    j_vm vm;
    memset(&vm, 0, sizeof(vm));
    vm.out = out;
    vm.stack_base = (uintptr_t)__builtin_frame_address(0);
    vm.stack_budget = vm_stack_budget();
    vm.now_unix_sec = inputs->now_unix_sec;

    if (!vm_push_scope(&vm)) {
        j_arena_free(&vm.arena);
        oai_tbuf_clear(out);
        if (err_msg && err_cap > 0U) snprintf(err_msg, err_cap, "out of memory");
        return false;
    }

    const oai_chat_message *msgs = inputs->messages;
    size_t num_msgs = inputs->num_messages;
    jv_list *msg_list = jv_list_new(&vm.arena, num_msgs > 0U ? num_msgs : 1U);
    for (size_t i = 0U; msg_list && i < num_msgs; ++i) {
        jv_dict *md = jv_dict_new(&vm.arena, 6U);
        if (!md) {
            vm.failed = true;
            break;
        }
        /* Validated message roles come from the closed allowlist and are trusted so templates
         * like Phi-4-mini (`'<|' + message['role'] + '|>'`) emit real special tokens. Every
         * other request field and all `chat_template_kwargs` values stay untrusted. */
        jv_dict_set_t(&vm.arena, md, "role", 4U, true,
                      jv_str_view_t(msgs[i].role, strlen(msgs[i].role), true));
        if (msgs[i].content != nullptr || msgs[i].has_content) {
            jv_dict_set_t(&vm.arena, md, "content", 7U, false,
                          jv_str_view_t(msgs[i].content ? msgs[i].content : "", msgs[i].content_len,
                                        false));
        } else if (msgs[i].content_is_null) {
            jv nv = jv_none();
            nv.untrusted = true;
            jv_dict_set_t(&vm.arena, md, "content", 7U, false, nv);
        }
        if (msgs[i].name != nullptr) {
            jv_dict_set_t(&vm.arena, md, "name", 4U, false,
                          jv_str_view_t(msgs[i].name, msgs[i].name_len, false));
        }
        if (msgs[i].tool_call_id != nullptr) {
            jv_dict_set_t(&vm.arena, md, "tool_call_id", 12U, false,
                          jv_str_view_t(msgs[i].tool_call_id, msgs[i].tool_call_id_len, false));
        }
        if (msgs[i].reasoning_content != nullptr) {
            jv_dict_set_t(&vm.arena, md, "reasoning_content", 17U, false,
                          jv_str_view_t(msgs[i].reasoning_content, msgs[i].reasoning_content_len,
                                        false));
        }
        if (msgs[i].tool_calls_json && msgs[i].tool_calls_json_len > 0U) {
            bool jok = false;
            jv tc_val = jv_from_json(&vm.arena, msgs[i].tool_calls_json,
                                     msgs[i].tool_calls_json_len, true, &jok);
            if (!jok) {
                vm_set_err(&vm, "invalid message.tool_calls JSON");
                vm.failed = true;
                break;
            }
            jv_dict_set_t(&vm.arena, md, "tool_calls", 10U, false, tc_val);
        }
        jv_list_push(&vm.arena, msg_list, (jv){.kind = JV_DICT, .untrusted = true, .u.dict = md});
    }
    vm_set_var(&vm, "messages", 8U, (jv){.kind = JV_LIST, .untrusted = true, .u.list = msg_list});
    if (inputs->tools_json && inputs->tools_json_len > 0U) {
        bool jok = false;
        jv tv = jv_from_json(&vm.arena, inputs->tools_json, inputs->tools_json_len, true, &jok);
        if (!jok) {
            vm_set_err(&vm, "invalid tools JSON");
            vm.failed = true;
        } else {
            vm_set_var(&vm, "tools", 5U, tv);
        }
    } else {
        vm_set_var(&vm, "tools", 5U, jv_none());
    }
    if (inputs->tool_choice_json && inputs->tool_choice_json_len > 0U) {
        bool jok = false;
        jv tcv = jv_from_json(&vm.arena, inputs->tool_choice_json, inputs->tool_choice_json_len,
                              true, &jok);
        if (!jok) {
            vm_set_err(&vm, "invalid tool_choice JSON");
            vm.failed = true;
        } else {
            vm_set_var(&vm, "tool_choice", 11U, tcv);
        }
    }
    vm_set_var(&vm, "add_generation_prompt", 21U, jv_bool(inputs->add_generation_prompt));
    vm_set_var(&vm, "enable_thinking", 15U, jv_bool(inputs->enable_thinking));
    if (inputs->reasoning_effort && inputs->reasoning_effort[0]) {
        vm_set_var(&vm, "reasoning_effort", 16U,
                   jv_str_view_t(inputs->reasoning_effort, strlen(inputs->reasoning_effort), false));
    }
    vm_set_var(&vm, "bos_token", 9U,
               jv_str_view_t(inputs->bos_token ? inputs->bos_token : "",
                             inputs->bos_token ? strlen(inputs->bos_token) : 0U, true));
    vm_set_var(&vm, "eos_token", 9U,
               jv_str_view_t(inputs->eos_token ? inputs->eos_token : "",
                             inputs->eos_token ? strlen(inputs->eos_token) : 0U, true));
    /* Expose built-in callables as defined symbols (e.g. `{% if strftime_now is defined %}`). */
    jv builtin_fn = (jv){.kind = JV_MACRO, .u.macro = nullptr};
    vm_set_var(&vm, "strftime_now", 12U, builtin_fn);
    vm_set_var(&vm, "raise_exception", 15U, builtin_fn);
    vm_set_var(&vm, "namespace", 9U, builtin_fn);
    vm_set_var(&vm, "range", 5U, builtin_fn);
    vm_set_var(&vm, "len", 3U, builtin_fn);

    /* Per-request `chat_template_kwargs` overrides defaults (e.g. `enable_thinking`),
     * with all values coming from the request marked untrusted. */
    if (!vm.failed && inputs->kwargs_json && inputs->kwargs_json_len > 0U) {
        bool jok = false;
        jv kwv = jv_from_json(&vm.arena, inputs->kwargs_json, inputs->kwargs_json_len, true, &jok);
        if (!jok || kwv.kind != JV_DICT || !kwv.u.dict) {
            vm_set_err(&vm, "invalid chat_template_kwargs JSON");
            vm.failed = true;
        } else {
            for (size_t i = 0U; i < kwv.u.dict->len; ++i) {
                const jv_kv *e = &kwv.u.dict->entries[i];
                vm_set_var(&vm, e->key, e->key_len, e->val);
            }
        }
    }

    bool ok =
        !vm.failed && exec_range(&vm, prog->toks, 0U, prog->n_toks) && !vm.failed && !vm.arena.oom &&
        !vm.arena.too_deep;
    if (!ok && err_msg && err_cap > 0U) {
        /* Arena exhaustion is the root cause of any later failure (allocators return null and
         * callers degrade), so it wins over whatever message a downstream check recorded. */
        snprintf(err_msg, err_cap, "%s",
                 vm.arena.oom && !strstr(vm.err_msg, "arena limit") ? "chat template arena limit exceeded"
                 : vm.err_msg[0]                                    ? vm.err_msg
                 : vm.arena.too_deep ? "chat template value nesting too deep to convert to string"
                                     : "chat template evaluation failed");
    }
    j_arena_free(&vm.arena);
    if (!ok) {
        oai_tbuf_clear(out);
        return false;
    }
    return true;
}
