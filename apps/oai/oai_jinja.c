#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#elif !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "oai_jinja.h"

#include <velri/json.h>

#include <ctype.h>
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
    JV_DICT = 7
} jv_kind;

typedef struct jv jv;
typedef struct jv_kv jv_kv;

typedef struct {
    jv *items;
    size_t len;
    size_t cap;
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

static size_t jv_len(jv v) {
    if (v.kind == JV_STR) return v.u.s.len;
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

static bool jv_equal(jv a, jv b) {
    if (a.kind == JV_UNDEF) a.kind = JV_NONE;
    if (b.kind == JV_UNDEF) b.kind = JV_NONE;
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
        if (!a.u.list || !b.u.list || a.u.list->len != b.u.list->len) return false;
        for (size_t i = 0U; i < a.u.list->len; ++i) {
            if (!jv_equal(a.u.list->items[i], b.u.list->items[i])) return false;
        }
        return true;
    case JV_DICT: {
        if (a.u.dict == b.u.dict) return true;
        if (!a.u.dict || !b.u.dict || a.u.dict->len != b.u.dict->len) return false;
        for (size_t i = 0U; i < a.u.dict->len; ++i) {
            jv bv;
            if (!jv_dict_get(b.u.dict, a.u.dict->entries[i].key, a.u.dict->entries[i].key_len,
                             &bv) ||
                !jv_equal(a.u.dict->entries[i].val, bv)) {
                return false;
            }
        }
        return true;
    }
    case JV_UNDEF: return true;
    }
    return false;
}

static size_t format_py_float(double f, char *buf, size_t cap) {
    int n = snprintf(buf, cap, "%.15g", f);
    if (n <= 0 || (size_t)n >= cap) return 0U;
    size_t len = (size_t)n;
    if (isfinite(f) && !memchr(buf, '.', len) && !memchr(buf, 'e', len) && !memchr(buf, 'E', len) &&
        len + 2U < cap) {
        buf[len++] = '.';
        buf[len++] = '0';
        buf[len] = '\0';
    }
    return len;
}

static jv jv_to_str(j_arena *a, jv v) {
    char tmp[64];
    bool tr = !v.untrusted;
    switch (v.kind) {
    case JV_NONE:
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
    case JV_DICT: return jv_str_view_t("", 0U, tr);
    }
    return jv_str_view_t("", 0U, tr);
}

static bool jv_str_append_json(jv_str s, oai_tbuf *out) {
    if (!s.spans || s.num_spans == 0U) {
        return oai_tbuf_append_json_str(out, s.ptr, s.len, s.trusted);
    }
    /* Mixed-trust string: encode each span's JSON-escaped body preserving its trust bit. */
    if (!oai_tbuf_append(out, "\"", 1U, false)) return false;
    size_t off = 0U;
    oai_buf seg;
    oai_buf_init(&seg);
    for (size_t i = 0U; i < s.num_spans && off < s.len; ++i) {
        size_t take = s.spans[i].len;
        if (take > s.len - off) take = s.len - off;
        oai_buf_clear(&seg);
        if (!oai_buf_append_json_str(&seg, s.ptr + off, take) || seg.len < 2U) {
            oai_buf_free(&seg);
            return false;
        }
        /* Strip surrounding quotes added by oai_buf_append_json_str. */
        if (!oai_tbuf_append(out, seg.data + 1U, seg.len - 2U, s.spans[i].trusted)) {
            oai_buf_free(&seg);
            return false;
        }
        off += take;
    }
    oai_buf_free(&seg);
    return oai_tbuf_append(out, "\"", 1U, false);
}

static bool jv_to_json(jv v, oai_tbuf *out, uint32_t depth) {
    if (depth > 16U) return false;
    bool tr = !v.untrusted;
    char nbuf[64];
    switch (v.kind) {
    case JV_NONE:
    case JV_UNDEF: return oai_tbuf_append_cstr(out, "null", tr);
    case JV_BOOL:  return oai_tbuf_append_cstr(out, v.u.b ? "true" : "false", tr);
    case JV_INT: {
        int n = snprintf(nbuf, sizeof(nbuf), "%lld", (long long)v.u.i);
        return n > 0 && oai_tbuf_append(out, nbuf, (size_t)n, tr);
    }
    case JV_FLOAT: {
        size_t n = format_py_float(v.u.f, nbuf, sizeof(nbuf));
        return n > 0U && oai_tbuf_append(out, nbuf, n, tr);
    }
    case JV_STR: return jv_str_append_json(v.u.s, out);
    case JV_LIST:
        if (!oai_tbuf_append_cstr(out, "[", tr)) return false;
        for (size_t i = 0U; v.u.list && i < v.u.list->len; ++i) {
            if (i > 0U && !oai_tbuf_append_cstr(out, ", ", tr)) return false;
            if (!jv_to_json(v.u.list->items[i], out, depth + 1U)) return false;
        }
        return oai_tbuf_append_cstr(out, "]", tr);
    case JV_DICT:
        if (!oai_tbuf_append_cstr(out, "{", tr)) return false;
        for (size_t i = 0U; v.u.dict && i < v.u.dict->len; ++i) {
            if (i > 0U && !oai_tbuf_append_cstr(out, ", ", tr)) return false;
            if (!oai_tbuf_append_json_str(out, v.u.dict->entries[i].key,
                                          v.u.dict->entries[i].key_len,
                                          v.u.dict->entries[i].key_trusted) ||
                !oai_tbuf_append_cstr(out, ": ", tr) ||
                !jv_to_json(v.u.dict->entries[i].val, out, depth + 1U)) {
                return false;
            }
        }
        return oai_tbuf_append_cstr(out, "}", tr);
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
    size_t cap = 64U, n = 0U;
    j_tpl_tok *toks = (j_tpl_tok *)j_alloc(a, cap * sizeof(*toks));
    if (!toks) return false;

    size_t pos = 0U;
    bool trim_next_text = false;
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

        /* Emit preceding text slice. */
        size_t t_start = pos, t_end = tag;
        if (trim_next_text) {
            while (t_start < t_end && is_jspace(tpl[t_start])) t_start++;
            trim_next_text = false;
        }
        bool ltrim = (kind_ch != '\0' && tag + 2U < len && tpl[tag + 2U] == '-');
        if (ltrim) {
            while (t_end > t_start && is_jspace(tpl[t_end - 1U])) t_end--;
        }
        if (t_end > t_start) {
            void *tp = (void *)toks;
            if (!j_grow_array(a, &tp, n, &cap, sizeof(*toks))) return false;
            toks = (j_tpl_tok *)tp;
            toks[n++] = (j_tpl_tok){.kind = JTOK_TEXT, .ptr = tpl + t_start, .len = t_end - t_start};
        }
        if (kind_ch == '\0') break;

        /* Find matching closing delimiter while skipping quoted strings inside {{ }} / {% %}. */
        char close_ch = (kind_ch == '{') ? '}' : kind_ch;
        size_t body_start = tag + 2U + (ltrim ? 1U : 0U);
        size_t p = body_start;
        char in_q = '\0';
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
            }
            if (tpl[p] == close_ch && tpl[p + 1U] == '}') {
                found = true;
                break;
            }
            p++;
        }
        if (!found) return false;

        size_t body_end = p;
        bool rtrim = (body_end > body_start && tpl[body_end - 1U] == '-');
        if (rtrim) body_end--;
        trim_next_text = rtrim;
        pos = p + 2U;

        if (kind_ch == '#') continue;

        while (body_start < body_end && is_jspace(tpl[body_start])) body_start++;
        while (body_end > body_start && is_jspace(tpl[body_end - 1U])) body_end--;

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

typedef struct {
    j_arena arena;
    jv_dict *scopes[OAI_JINJA_MAX_DEPTH + 4U];
    uint32_t num_scopes;
    uint32_t steps;
    uint32_t depth;
    bool failed;
    char err_msg[512];
    int64_t now_unix_sec;
    oai_tbuf *out;
} j_vm;

static void vm_set_err(j_vm *vm, const char *msg) {
    if (vm->err_msg[0] == '\0' && msg && msg[0]) {
        snprintf(vm->err_msg, sizeof(vm->err_msg), "%s", msg);
    }
}

static bool vm_tick(j_vm *vm) {
    if (vm->failed || vm->arena.oom) {
        if (vm->arena.oom) vm_set_err(vm, "chat template arena limit exceeded");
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
    if (vm->num_scopes >= OAI_JINJA_MAX_DEPTH + 2U) {
        vm->failed = true;
        return false;
    }
    jv_dict *d = jv_dict_new(&vm->arena, 8U);
    if (!d) {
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
        vm->failed = true;
        return false;
    }
    if (!oai_tbuf_append(vm->out, s, len, true)) {
        vm->failed = true;
        return false;
    }
    return true;
}

static bool vm_emit_jv_str(j_vm *vm, jv_str s) {
    if (s.len == 0U) return true;
    if (vm->out->text.len + s.len > OAI_JINJA_MAX_OUTPUT) {
        vm->failed = true;
        return false;
    }
    if (!oai_tbuf_append_spans(vm->out, s.ptr, s.len, s.spans, s.num_spans, s.trusted)) {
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

static jv str_case_impl(j_arena *a, jv s, int mode) {
    /* mode: 0=lower, 1=upper, 2=title */
    if (s.kind != JV_STR) s = jv_to_str(a, s);
    char *dst = j_strdup_n(a, s.u.s.ptr, s.u.s.len);
    if (!dst) return jv_none();
    bool word_start = true;
    for (size_t i = 0U; i < s.u.s.len; ++i) {
        unsigned char c = (unsigned char)dst[i];
        if (mode == 0) {
            dst[i] = (char)tolower(c);
        } else if (mode == 1) {
            dst[i] = (char)toupper(c);
        } else {
            if (isalpha(c)) {
                dst[i] = (char)(word_start ? toupper(c) : tolower(c));
                word_start = false;
            } else {
                word_start = true;
            }
        }
    }
    jv res = s;
    res.u.s.ptr = dst;
    return res;
}

static jv str_replace_impl(j_arena *a, jv s, jv old_s, jv new_s) {
    if (s.kind != JV_STR) s = jv_to_str(a, s);
    if (old_s.kind != JV_STR) old_s = jv_to_str(a, old_s);
    if (new_s.kind != JV_STR) new_s = jv_to_str(a, new_s);
    if (old_s.u.s.len == 0U) return s;
    oai_tbuf tmp;
    oai_tbuf_init(&tmp);
    size_t pos = 0U;
    size_t run_start = 0U;
    while (pos < s.u.s.len) {
        if (pos + old_s.u.s.len <= s.u.s.len &&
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
                               const j_call_args *args, bool allow_trim_alias, jv *out) {
    const bool has_cs = (args->n_pos > 0U && args->pos_args[0].kind == JV_STR);
    const char *cs = has_cs ? args->pos_args[0].u.s.ptr : nullptr;
    size_t cl = has_cs ? args->pos_args[0].u.s.len : 0U;
    if (eq_s(op, ol, "strip") || (allow_trim_alias && eq_s(op, ol, "trim"))) {
        *out = str_strip_impl(a, val, cs, cl, true, true);
        return true;
    }
    if (eq_s(op, ol, "lstrip")) { *out = str_strip_impl(a, val, cs, cl, true, false); return true; }
    if (eq_s(op, ol, "rstrip")) { *out = str_strip_impl(a, val, cs, cl, false, true); return true; }
    if (eq_s(op, ol, "lower"))  { *out = str_case_impl(a, val, 0); return true; }
    if (eq_s(op, ol, "upper"))  { *out = str_case_impl(a, val, 1); return true; }
    if (eq_s(op, ol, "title"))  { *out = str_case_impl(a, val, 2); return true; }
    if (eq_s(op, ol, "replace") && args->n_pos >= 2U) {
        *out = str_replace_impl(a, val, args->pos_args[0], args->pos_args[1]);
        return true;
    }
    return false;
}

static jv eval_method(j_vm *vm, jv obj, const char *m, size_t ml, const j_call_args *args) {
    if (obj.kind == JV_STR) {
        jv common;
        if (eval_str_common_op(&vm->arena, obj, m, ml, args, false, &common)) return common;
        if ((eq_s(m, ml, "startswith") || eq_s(m, ml, "endswith")) && args->n_pos >= 1U) {
            jv p = jv_to_str(&vm->arena, args->pos_args[0]);
            size_t off = (m[0] == 'e' && obj.u.s.len >= p.u.s.len) ? (obj.u.s.len - p.u.s.len) : 0U;
            return jv_bool(obj.u.s.len >= p.u.s.len &&
                           memcmp(obj.u.s.ptr + off, p.u.s.ptr, p.u.s.len) == 0);
        }
        if (eq_s(m, ml, "split")) {
            jv_list *res = jv_list_new(&vm->arena, 4U);
            if (!res) return jv_fail(vm);
            if (args->n_pos == 0U || args->pos_args[0].kind == JV_NONE) {
                for (size_t p = 0U; p < obj.u.s.len;) {
                    while (p < obj.u.s.len && is_jspace(obj.u.s.ptr[p])) p++;
                    size_t st = p;
                    while (p < obj.u.s.len && !is_jspace(obj.u.s.ptr[p])) p++;
                    if (p > st) {
                        jv_list_push(&vm->arena, res, jv_str_slice_t(&vm->arena, obj.u.s, st, p - st));
                    }
                }
            } else {
                jv sep = jv_to_str(&vm->arena, args->pos_args[0]);
                if (sep.u.s.len == 0U) {
                    jv_list_push(&vm->arena, res, obj);
                } else {
                    size_t p = 0U, st = 0U;
                    while (p + sep.u.s.len <= obj.u.s.len) {
                        if (memcmp(obj.u.s.ptr + p, sep.u.s.ptr, sep.u.s.len) == 0) {
                            jv_list_push(&vm->arena, res,
                                         jv_str_slice_t(&vm->arena, obj.u.s, st, p - st));
                            p += sep.u.s.len;
                            st = p;
                        } else {
                            p++;
                        }
                    }
                    jv_list_push(&vm->arena, res,
                                 jv_str_slice_t(&vm->arena, obj.u.s, st, obj.u.s.len - st));
                }
            }
            return (jv){.kind = JV_LIST, .u.list = res};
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
                    jv_list_push(&vm->arena, pair, kv_k);
                    jv_list_push(&vm->arena, pair, kv_v);
                    jv_list_push(&vm->arena, res, (jv){.kind = JV_LIST, .u.list = pair});
                }
            }
            return (jv){.kind = JV_LIST, .u.list = res};
        }
    }
    return jv_fail(vm);
}

static jv eval_filter(j_vm *vm, jv val, const char *f, size_t fl, const j_call_args *args) {
    jv common;
    if (eval_str_common_op(&vm->arena, val, f, fl, args, true, &common)) return common;
    if (eq_s(f, fl, "string")) return jv_to_str(&vm->arena, val);
    if (eq_s(f, fl, "bool")) return jv_bool(jv_truthy(val));
    if (eq_s(f, fl, "int")) {
        if (val.kind == JV_INT) return val;
        if (val.kind == JV_BOOL) return jv_int(val.u.b ? 1 : 0);
        if (val.kind == JV_STR) return jv_int((int64_t)strtoll(val.u.s.ptr, nullptr, 10));
        return jv_int(0);
    }
    if (eq_s(f, fl, "length")) return jv_int((int64_t)jv_len(val));
    if (eq_s(f, fl, "default") || eq_s(f, fl, "d")) {
        bool bool_mode = (args->n_pos >= 2U && jv_truthy(args->pos_args[1]));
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
            return jv_str_slice_t(&vm->arena, val.u.s, is_last ? (val.u.s.len - 1U) : 0U, 1U);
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
            oai_tbuf tmp;
            oai_tbuf_init(&tmp);
            for (size_t i = val.u.s.len; i > 0U; --i) {
                oai_tbuf_append(&tmp, val.u.s.ptr + i - 1U, 1U,
                                jv_str_byte_trusted(val.u.s, i - 1U));
            }
            return jv_str_from_tbuf_consume(&vm->arena, &tmp);
        }
        return val;
    }
    if (eq_s(f, fl, "join") && val.kind == JV_LIST) {
        jv sep = (args->n_pos >= 1U) ? jv_to_str(&vm->arena, args->pos_args[0]) : jv_str_view("", 0U);
        oai_tbuf tmp;
        oai_tbuf_init(&tmp);
        for (size_t i = 0U; val.u.list && i < val.u.list->len; ++i) {
            if (i > 0U && sep.u.s.len > 0U) {
                oai_tbuf_append_spans(&tmp, sep.u.s.ptr, sep.u.s.len, sep.u.s.spans,
                                      sep.u.s.num_spans, sep.u.s.trusted);
            }
            jv s = jv_to_str(&vm->arena, val.u.list->items[i]);
            oai_tbuf_append_spans(&tmp, s.u.s.ptr, s.u.s.len, s.u.s.spans, s.u.s.num_spans,
                                  s.u.s.trusted);
        }
        return jv_str_from_tbuf_consume(&vm->arena, &tmp);
    }
    if (eq_s(f, fl, "tojson")) {
        oai_tbuf tmp;
        oai_tbuf_init(&tmp);
        bool ok = jv_to_json(val, &tmp, 0U);
        jv res = ok ? jv_str_from_tbuf_consume(&vm->arena, &tmp) : (oai_tbuf_free(&tmp), jv_fail(vm));
        return res;
    }
    return jv_fail(vm);
}

static jv parse_primary(j_expr *e) {
    if (!vm_tick(e->vm)) return jv_none();
    ex_ws(e);
    if (e->pos >= e->len) return jv_fail(e->vm);
    char c = e->src[e->pos];
    if (c == '\'' || c == '"') return parse_string_lit(e);
    if (c >= '0' && c <= '9') {
        int64_t val = 0;
        while (e->pos < e->len && e->src[e->pos] >= '0' && e->src[e->pos] <= '9') {
            val = val * 10 + (int64_t)(e->src[e->pos++] - '0');
        }
        return jv_int(val);
    }
    if (c == '(') {
        e->pos++;
        jv v = parse_expr(e);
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
    if (e->pos < e->len && e->src[e->pos] == '(') {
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
            if (r_step == 0) return jv_fail(e->vm);
            jv_list *l = jv_list_new(&e->vm->arena, 8U);
            for (int64_t x = r_start; (r_step > 0 ? x < r_stop : x > r_stop); x += r_step) {
                if (!vm_tick(e->vm) || !jv_list_push(&e->vm->arena, l, jv_int(x))) return jv_none();
            }
            return (jv){.kind = JV_LIST, .u.list = l};
        }
        if (eq_s(id, il, "len") && args.n_pos >= 1U) return jv_int((int64_t)jv_len(args.pos_args[0]));
        if (eq_s(id, il, "strftime_now")) {
            jv fmt_v = (args.n_pos >= 1U) ? jv_to_str(&e->vm->arena, args.pos_args[0])
                                          : jv_str_view("%Y-%m-%d", 8U);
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
            return jv_str_copy_t(&e->vm->arena, tbuf, tlen, true);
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
        /* Unknown callable aborts template cleanly. */
        vm_set_err(e->vm, "unknown callable in chat template");
        return jv_fail(e->vm);
    }
    return vm_get_var(e->vm, id, il);
}

static jv eval_slice(j_vm *vm, jv obj, bool has_st, int64_t st, bool has_en, int64_t en,
                     bool has_sp, int64_t sp) {
    if (has_sp && sp == 0) {
        vm->failed = true;
        return jv_none();
    }
    int64_t step = has_sp ? sp : 1;
    int64_t n = 0;
    if (obj.kind == JV_LIST) n = obj.u.list ? (int64_t)obj.u.list->len : 0;
    else if (obj.kind == JV_STR) n = (int64_t)obj.u.s.len;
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
        for (int64_t i = a; (step > 0 ? i < b : i > b); i += step) {
            if (!vm_tick(vm)) return jv_none();
            if (i >= 0 && i < n) jv_list_push(&vm->arena, out, obj.u.list->items[i]);
        }
        return (jv){.kind = JV_LIST, .u.list = out};
    }
    if (step == 1 && a <= b) {
        return jv_str_slice_t(&vm->arena, obj.u.s, (size_t)a, (size_t)(b - a));
    }
    oai_tbuf tmp;
    oai_tbuf_init(&tmp);
    for (int64_t i = a; (step > 0 ? i < b : i > b); i += step) {
        if (!vm_tick(vm)) {
            oai_tbuf_free(&tmp);
            return jv_none();
        }
        if (i >= 0 && i < n) {
            oai_tbuf_append(&tmp, obj.u.s.ptr + i, 1U, jv_str_byte_trusted(obj.u.s, (size_t)i));
        }
    }
    return jv_str_from_tbuf_consume(&vm->arena, &tmp);
}

static jv parse_postfix(j_expr *e) {
    jv v = parse_primary(e);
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
                j_call_args args;
                if (!parse_call_args(e, &args)) return jv_none();
                v = e->skip ? jv_none() : eval_method(e->vm, v, attr, al, &args);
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
                v = eval_slice(e->vm, v, has_st, st_i, has_en, en_i, has_sp, sp_i);
            } else {
                if (!ex_match_op(e, "]")) {
                    e->vm->failed = true;
                    return jv_none();
                }
                if (v.kind == JV_DICT) {
                    jv ks = jv_to_str(&e->vm->arena, key_v);
                    jv out;
                    v = jv_dict_get(v.u.dict, ks.u.s.ptr, ks.u.s.len, &out) ? out : jv_undef();
                } else if (v.kind == JV_LIST && key_v.kind == JV_INT && v.u.list) {
                    int64_t idx = key_v.u.i;
                    if (idx < 0) idx += (int64_t)v.u.list->len;
                    v = (idx >= 0 && (size_t)idx < v.u.list->len) ? v.u.list->items[idx]
                                                                  : jv_undef();
                } else if (v.kind == JV_STR && key_v.kind == JV_INT) {
                    int64_t idx = key_v.u.i;
                    if (idx < 0) idx += (int64_t)v.u.s.len;
                    v = (idx >= 0 && (size_t)idx < v.u.s.len)
                            ? jv_str_slice_t(&e->vm->arena, v.u.s, (size_t)idx, 1U)
                            : jv_undef();
                } else {
                    v = jv_undef();
                }
            }
        } else if (ex_match_op(e, "|")) {
            const char *fn = nullptr;
            size_t fl = 0U;
            if (!ex_read_ident(e, &fn, &fl)) {
                e->vm->failed = true;
                return jv_none();
            }
            j_call_args args;
            memset(&args, 0, sizeof(args));
            ex_ws(e);
            if (e->pos < e->len && e->src[e->pos] == '(') {
                if (!parse_call_args(e, &args)) return jv_none();
            }
            v = e->skip ? jv_none() : eval_filter(e->vm, v, fn, fl, &args);
        } else {
            break;
        }
    }
    return v;
}

static jv parse_unary(j_expr *e) {
    if (ex_match_op(e, "-")) {
        jv v = parse_unary(e);
        return (v.kind == JV_INT) ? jv_int(-v.u.i) : jv_int(0);
    }
    if (ex_match_op(e, "+")) return parse_unary(e);
    return parse_postfix(e);
}

static jv parse_mul(j_expr *e) {
    jv lhs = parse_unary(e);
    while (!e->vm->failed) {
        if (ex_match_op(e, "//")) {
            jv rhs = parse_unary(e);
            if (lhs.kind == JV_INT && rhs.kind == JV_INT && rhs.u.i != 0) {
                lhs = jv_int(lhs.u.i / rhs.u.i);
            } else {
                lhs = jv_int(0);
            }
        } else if (ex_match_op(e, "*")) {
            jv rhs = parse_unary(e);
            if (lhs.kind == JV_INT && rhs.kind == JV_INT) lhs = jv_int(lhs.u.i * rhs.u.i);
            else lhs = jv_int(0);
        } else if (ex_match_op(e, "%")) {
            jv rhs = parse_unary(e);
            if (lhs.kind == JV_INT && rhs.kind == JV_INT && rhs.u.i != 0) {
                lhs = jv_int(lhs.u.i % rhs.u.i);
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
            if (lhs.kind == JV_INT && rhs.kind == JV_INT) {
                lhs = jv_int(lhs.u.i + rhs.u.i);
            } else if (lhs.kind == JV_LIST && rhs.kind == JV_LIST) {
                jv_list *nl = jv_list_new(&e->vm->arena,
                                          (lhs.u.list ? lhs.u.list->len : 0U) +
                                              (rhs.u.list ? rhs.u.list->len : 0U));
                for (size_t i = 0U; nl && lhs.u.list && i < lhs.u.list->len; ++i) {
                    jv_list_push(&e->vm->arena, nl, lhs.u.list->items[i]);
                }
                for (size_t i = 0U; nl && rhs.u.list && i < rhs.u.list->len; ++i) {
                    jv_list_push(&e->vm->arena, nl, rhs.u.list->items[i]);
                }
                lhs = (jv){.kind = JV_LIST, .u.list = nl};
            } else {
                lhs = concat_strings(&e->vm->arena, lhs, rhs);
            }
        } else if (ex_match_op(e, "-")) {
            jv rhs = parse_mul(e);
            lhs = (lhs.kind == JV_INT && rhs.kind == JV_INT) ? jv_int(lhs.u.i - rhs.u.i) : jv_int(0);
        } else {
            break;
        }
    }
    return lhs;
}

static bool eval_in(jv needle, jv hay) {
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
            if (jv_equal(needle, hay.u.list->items[i])) return true;
        }
        return false;
    }
    if (hay.kind == JV_DICT && hay.u.dict && needle.kind == JV_STR) {
        jv dummy;
        return jv_dict_get(hay.u.dict, needle.u.s.ptr, needle.u.s.len, &dummy);
    }
    return false;
}

static jv parse_cmp(j_expr *e) {
    jv lhs = parse_add(e);
    if (e->vm->failed) return lhs;
    for (;;) {
        if (ex_match_op(e, "==")) {
            jv rhs = parse_add(e);
            lhs = jv_bool(jv_equal(lhs, rhs));
        } else if (ex_match_op(e, "!=")) {
            jv rhs = parse_add(e);
            lhs = jv_bool(!jv_equal(lhs, rhs));
        } else if (ex_match_op(e, "<=")) {
            jv rhs = parse_add(e);
            lhs = jv_bool(lhs.kind == JV_INT && rhs.kind == JV_INT && lhs.u.i <= rhs.u.i);
        } else if (ex_match_op(e, ">=")) {
            jv rhs = parse_add(e);
            lhs = jv_bool(lhs.kind == JV_INT && rhs.kind == JV_INT && lhs.u.i >= rhs.u.i);
        } else if (ex_match_op(e, "<")) {
            jv rhs = parse_add(e);
            lhs = jv_bool(lhs.kind == JV_INT && rhs.kind == JV_INT && lhs.u.i < rhs.u.i);
        } else if (ex_match_op(e, ">")) {
            jv rhs = parse_add(e);
            lhs = jv_bool(lhs.kind == JV_INT && rhs.kind == JV_INT && lhs.u.i > rhs.u.i);
        } else if (ex_match_kw(e, "in")) {
            jv rhs = parse_add(e);
            lhs = jv_bool(eval_in(lhs, rhs));
        } else if (ex_match_kw(e, "is")) {
            bool neg = ex_match_kw(e, "not");
            const char *test = nullptr;
            size_t tl = 0U;
            if (!ex_read_ident(e, &test, &tl)) {
                e->vm->failed = true;
                return jv_none();
            }
            bool res = false;
            if (eq_s(test, tl, "defined")) res = (lhs.kind != JV_UNDEF);
            else if (eq_s(test, tl, "undefined")) res = (lhs.kind == JV_UNDEF);
            else if (eq_s(test, tl, "none") || eq_s(test, tl, "None")) {
                res = (lhs.kind == JV_NONE || lhs.kind == JV_UNDEF);
            } else if (eq_s(test, tl, "string")) res = (lhs.kind == JV_STR);
            else if (eq_s(test, tl, "mapping")) res = (lhs.kind == JV_DICT);
            else if (eq_s(test, tl, "iterable")) {
                res = (lhs.kind == JV_LIST || lhs.kind == JV_STR || lhs.kind == JV_DICT);
            } else if (eq_s(test, tl, "true") || eq_s(test, tl, "True")) {
                res = (lhs.kind == JV_BOOL && lhs.u.b);
            } else if (eq_s(test, tl, "false") || eq_s(test, tl, "False")) {
                res = (lhs.kind == JV_BOOL && !lhs.u.b);
            } else if (eq_s(test, tl, "odd")) res = (lhs.kind == JV_INT && (lhs.u.i & 1) != 0);
            else if (eq_s(test, tl, "even")) res = (lhs.kind == JV_INT && (lhs.u.i & 1) == 0);
            lhs = jv_bool(neg ? !res : res);
        } else {
            size_t save = e->pos;
            if (ex_match_kw(e, "not") && ex_match_kw(e, "in")) {
                jv rhs = parse_add(e);
                lhs = jv_bool(!eval_in(lhs, rhs));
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
        return jv_bool(!jv_truthy(parse_not(e)));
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

static jv parse_expr(j_expr *e) {
    if (e->vm->depth >= OAI_JINJA_MAX_DEPTH) {
        e->vm->failed = true;
        return jv_none();
    }
    e->vm->depth++;
    jv val = parse_or(e);
    if (!e->vm->failed && ex_match_kw(e, "if")) {
        jv cond = parse_or(e);
        jv alt = jv_str_view("", 0U);
        if (ex_match_kw(e, "else")) {
            bool saved = e->skip;
            if (jv_truthy(cond)) e->skip = true;
            alt = parse_expr(e);
            e->skip = saved;
        }
        val = jv_truthy(cond) ? val : alt;
    }
    e->vm->depth--;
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
        /* Find matching elif / else / endif at nesting depth 0. */
        size_t body_start = i + 1U;
        size_t j = body_start;
        uint32_t nest = 0U;
        while (j < n) {
            if (stmt_kw_is(&toks[j], "if")) {
                nest++;
            } else if (stmt_kw_is(&toks[j], "endif")) {
                if (nest == 0U) break;
                nest--;
            } else if (nest == 0U && (stmt_kw_is(&toks[j], "elif") || stmt_kw_is(&toks[j], "else"))) {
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

static bool exec_for(j_vm *vm, const j_tpl_tok *toks, size_t n, size_t *io_i) {
    const j_tpl_tok *hdr = &toks[*io_i];
    j_expr e = {.vm = vm, .src = hdr->ptr + 3U, .len = hdr->len - 3U, .pos = 0U};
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
    if (!ex_match_kw(&e, "in")) {
        vm->failed = true;
        return false;
    }
    jv iter_val = parse_expr(&e);
    if (vm->failed) return false;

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

    size_t count = jv_len(iter_val);
    if (count == 0U) {
        if (else_idx < end_idx && !exec_range(vm, toks, else_idx + 1U, end_idx)) return false;
        *io_i = end_idx;
        return true;
    }

    if (!vm_push_scope(vm)) return false;
    jv_dict *loop_d = jv_dict_new(&vm->arena, 8U);
    if (!loop_d) {
        vm->failed = true;
        vm_pop_scope(vm);
        return false;
    }
    vm_set_var(vm, "loop", 4U, (jv){.kind = JV_DICT, .u.dict = loop_d});
    bool ok = true;
    for (size_t idx = 0U; idx < count; ++idx) {
        if (!vm_tick(vm)) { ok = false; break; }
        jv item = jv_none();
        if (iter_val.kind == JV_LIST) item = iter_val.u.list->items[idx];
        else if (iter_val.kind == JV_DICT) {
            item = jv_str_view_t(iter_val.u.dict->entries[idx].key,
                                 iter_val.u.dict->entries[idx].key_len,
                                 iter_val.u.dict->entries[idx].key_trusted);
        } else if (iter_val.kind == JV_STR) {
            item = jv_str_slice_t(&vm->arena, iter_val.u.s, idx, 1U);
        }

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

        if (!exec_range(vm, toks, body_start, body_end)) { ok = false; break; }
    }
    vm_pop_scope(vm);
    if (ok) *io_i = end_idx;
    return ok;
}

static bool exec_set(j_vm *vm, const j_tpl_tok *hdr) {
    j_expr e = {.vm = vm, .src = hdr->ptr + 3U, .len = hdr->len - 3U, .pos = 0U};
    const char *base = nullptr, *field = nullptr;
    size_t bl = 0U, fl = 0U;
    if (!ex_read_ident(&e, &base, &bl)) { vm->failed = true; return false; }
    bool is_attr = ex_match_op(&e, ".");
    if (is_attr && !ex_read_ident(&e, &field, &fl)) { vm->failed = true; return false; }
    if (!ex_match_op(&e, "=")) { vm->failed = true; return false; }
    jv val = parse_expr(&e);
    if (vm->failed) return false;
    if (is_attr) {
        jv target = vm_get_var(vm, base, bl);
        if (target.kind != JV_DICT || !target.u.dict) { vm->failed = true; return false; }
        return jv_dict_set(&vm->arena, target.u.dict, field, fl, val);
    }
    return vm_set_var(vm, base, bl, val);
}

static bool exec_range(j_vm *vm, const j_tpl_tok *toks, size_t start, size_t end) {
    if (vm->depth >= OAI_JINJA_MAX_DEPTH) {
        vm->failed = true;
        return false;
    }
    vm->depth++;
    bool ok = true;
    for (size_t i = start; ok && i < end; ++i) {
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
            ok = exec_set(vm, t);
        } else if (stmt_kw_is(t, "macro")) {
            ok = skip_matching_block(toks, end, &i, "macro", "endmacro");
            if (!ok) vm->failed = true;
        } else if (stmt_kw_is(t, "generation") || stmt_kw_is(t, "endgeneration")) {
            continue;
        } else {
            vm->failed = true;
            ok = false;
        }
    }
    vm->depth--;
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
    if (depth > 32U || a->oom) {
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
        /* Every value originating from the request is marked untrusted. */
        jv_dict_set_t(&vm.arena, md, "role", 4U, false,
                      jv_str_view_t(msgs[i].role, strlen(msgs[i].role), false));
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
    vm_set_var(&vm, "bos_token", 9U,
               jv_str_view_t(inputs->bos_token ? inputs->bos_token : "",
                             inputs->bos_token ? strlen(inputs->bos_token) : 0U, true));
    vm_set_var(&vm, "eos_token", 9U,
               jv_str_view_t(inputs->eos_token ? inputs->eos_token : "",
                             inputs->eos_token ? strlen(inputs->eos_token) : 0U, true));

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
        !vm.failed && exec_range(&vm, prog->toks, 0U, prog->n_toks) && !vm.failed && !vm.arena.oom;
    if (!ok && err_msg && err_cap > 0U) {
        snprintf(err_msg, err_cap, "%s",
                 vm.err_msg[0] ? vm.err_msg : "chat template evaluation failed");
    }
    j_arena_free(&vm.arena);
    if (!ok) {
        oai_tbuf_clear(out);
        return false;
    }
    return true;
}
