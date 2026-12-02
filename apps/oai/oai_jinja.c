#include "oai_jinja.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    JV_STR = 4,
    JV_LIST = 5,
    JV_DICT = 6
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

struct jv {
    jv_kind kind;
    union {
        bool b;
        int64_t i;
        struct {
            const char *ptr;
            size_t len;
        } s;
        jv_list *list;
        jv_dict *dict;
    } u;
};

struct jv_kv {
    const char *key;
    size_t key_len;
    jv val;
};

static jv jv_none(void) { return (jv){.kind = JV_NONE}; }
static jv jv_undef(void) { return (jv){.kind = JV_UNDEF}; }
static jv jv_bool(bool b) { return (jv){.kind = JV_BOOL, .u.b = b}; }
static jv jv_int(int64_t i) { return (jv){.kind = JV_INT, .u.i = i}; }
static jv jv_str_view(const char *p, size_t n) {
    return (jv){.kind = JV_STR, .u.s = {.ptr = p ? p : "", .len = n}};
}

static jv jv_str_copy(j_arena *a, const char *p, size_t n) {
    char *c = j_strdup_n(a, p ? p : "", n);
    if (!c) return jv_none();
    return jv_str_view(c, n);
}

static jv_list *jv_list_new(j_arena *a, size_t cap) {
    jv_list *l = (jv_list *)j_alloc(a, sizeof(*l));
    if (!l) return nullptr;
    l->len = 0U;
    l->cap = cap > 0U ? cap : 4U;
    l->items = (jv *)j_alloc(a, l->cap * sizeof(jv));
    if (!l->items) return nullptr;
    return l;
}

static bool jv_list_push(j_arena *a, jv_list *l, jv v) {
    if (!l) return false;
    if (l->len == l->cap) {
        size_t nc = l->cap ? l->cap * 2U : 4U;
        jv *ni = (jv *)j_alloc(a, nc * sizeof(jv));
        if (!ni) return false;
        if (l->len > 0U) memcpy(ni, l->items, l->len * sizeof(jv));
        l->items = ni;
        l->cap = nc;
    }
    l->items[l->len++] = v;
    return true;
}

static jv_dict *jv_dict_new(j_arena *a, size_t cap) {
    jv_dict *d = (jv_dict *)j_alloc(a, sizeof(*d));
    if (!d) return nullptr;
    d->len = 0U;
    d->cap = cap > 0U ? cap : 4U;
    d->entries = (jv_kv *)j_alloc(a, d->cap * sizeof(jv_kv));
    if (!d->entries) return nullptr;
    return d;
}

static bool jv_dict_set(j_arena *a, jv_dict *d, const char *k, size_t klen, jv v) {
    if (!d) return false;
    for (size_t i = 0U; i < d->len; ++i) {
        if (d->entries[i].key_len == klen && memcmp(d->entries[i].key, k, klen) == 0) {
            d->entries[i].val = v;
            return true;
        }
    }
    if (d->len == d->cap) {
        size_t nc = d->cap ? d->cap * 2U : 4U;
        jv_kv *ne = (jv_kv *)j_alloc(a, nc * sizeof(jv_kv));
        if (!ne) return false;
        if (d->len > 0U) memcpy(ne, d->entries, d->len * sizeof(jv_kv));
        d->entries = ne;
        d->cap = nc;
    }
    char *kc = j_strdup_n(a, k, klen);
    if (!kc) return false;
    d->entries[d->len++] = (jv_kv){.key = kc, .key_len = klen, .val = v};
    return true;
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
    case JV_STR:   return v.u.s.len > 0U;
    case JV_LIST:  return v.u.list && v.u.list->len > 0U;
    case JV_DICT:  return v.u.dict && v.u.dict->len > 0U;
    }
    return false;
}

static bool jv_equal(jv a, jv b) {
    if (a.kind == JV_UNDEF) a.kind = JV_NONE;
    if (b.kind == JV_UNDEF) b.kind = JV_NONE;
    if (a.kind == JV_BOOL && b.kind == JV_INT) return (int64_t)a.u.b == b.u.i;
    if (a.kind == JV_INT && b.kind == JV_BOOL) return a.u.i == (int64_t)b.u.b;
    if (a.kind != b.kind) return false;
    switch (a.kind) {
    case JV_NONE:  return true;
    case JV_BOOL:  return a.u.b == b.u.b;
    case JV_INT:   return a.u.i == b.u.i;
    case JV_STR:
        return a.u.s.len == b.u.s.len &&
               (a.u.s.len == 0U || memcmp(a.u.s.ptr, b.u.s.ptr, a.u.s.len) == 0);
    case JV_LIST:
        if (!a.u.list || !b.u.list || a.u.list->len != b.u.list->len) return false;
        for (size_t i = 0U; i < a.u.list->len; ++i) {
            if (!jv_equal(a.u.list->items[i], b.u.list->items[i])) return false;
        }
        return true;
    case JV_DICT: return a.u.dict == b.u.dict;
    case JV_UNDEF: return true;
    }
    return false;
}

static jv jv_to_str(j_arena *a, jv v) {
    char tmp[64];
    switch (v.kind) {
    case JV_NONE:
    case JV_UNDEF: return jv_str_view("", 0U);
    case JV_BOOL:  return v.u.b ? jv_str_view("True", 4U) : jv_str_view("False", 5U);
    case JV_INT: {
        int n = snprintf(tmp, sizeof(tmp), "%lld", (long long)v.u.i);
        return jv_str_copy(a, tmp, n > 0 ? (size_t)n : 0U);
    }
    case JV_STR: return v;
    case JV_LIST:
    case JV_DICT: return jv_str_view("", 0U);
    }
    return jv_str_view("", 0U);
}

static bool jv_to_json(jv v, oai_buf *out, uint32_t depth) {
    if (depth > 16U) return false;
    switch (v.kind) {
    case JV_NONE:
    case JV_UNDEF: return oai_buf_append_cstr(out, "null");
    case JV_BOOL:  return oai_buf_append_cstr(out, v.u.b ? "true" : "false");
    case JV_INT:   return oai_buf_appendf(out, "%lld", (long long)v.u.i);
    case JV_STR:   return oai_buf_append_json_str(out, v.u.s.ptr, v.u.s.len);
    case JV_LIST:
        if (!oai_buf_append_cstr(out, "[")) return false;
        for (size_t i = 0U; v.u.list && i < v.u.list->len; ++i) {
            if (i > 0U && !oai_buf_append_cstr(out, ", ")) return false;
            if (!jv_to_json(v.u.list->items[i], out, depth + 1U)) return false;
        }
        return oai_buf_append_cstr(out, "]");
    case JV_DICT:
        if (!oai_buf_append_cstr(out, "{")) return false;
        for (size_t i = 0U; v.u.dict && i < v.u.dict->len; ++i) {
            if (i > 0U && !oai_buf_append_cstr(out, ", ")) return false;
            if (!oai_buf_append_json_str(out, v.u.dict->entries[i].key,
                                         v.u.dict->entries[i].key_len) ||
                !oai_buf_append_cstr(out, ": ") ||
                !jv_to_json(v.u.dict->entries[i].val, out, depth + 1U)) {
                return false;
            }
        }
        return oai_buf_append_cstr(out, "}");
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
            if (n == cap) {
                size_t nc = cap * 2U;
                j_tpl_tok *nt = (j_tpl_tok *)j_alloc(a, nc * sizeof(*nt));
                if (!nt) return false;
                memcpy(nt, toks, n * sizeof(*nt));
                toks = nt;
                cap = nc;
            }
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

        if (n == cap) {
            size_t nc = cap * 2U;
            j_tpl_tok *nt = (j_tpl_tok *)j_alloc(a, nc * sizeof(*nt));
            if (!nt) return false;
            memcpy(nt, toks, n * sizeof(*nt));
            toks = nt;
            cap = nc;
        }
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
    oai_buf *out;
} j_vm;

static bool vm_tick(j_vm *vm) {
    if (vm->failed || vm->arena.oom) {
        vm->failed = true;
        return false;
    }
    if (++vm->steps > OAI_JINJA_MAX_STEPS) {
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

static bool vm_emit(j_vm *vm, const char *s, size_t len) {
    if (len == 0U) return true;
    if (vm->out->len + len > OAI_JINJA_MAX_OUTPUT) {
        vm->failed = true;
        return false;
    }
    if (!oai_buf_append(vm->out, s, len)) {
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
            e->vm->failed = true;
            return jv_none();
        }
    }
    if (e->pos >= e->len || e->src[e->pos] != q) {
        oai_buf_free(&tmp);
        e->vm->failed = true;
        return jv_none();
    }
    e->pos++;
    jv res = jv_str_copy(&e->vm->arena, tmp.data ? tmp.data : "", tmp.len);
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
    ex_ws(e);
    if (ex_match_op(e, ")")) return true;
    for (;;) {
        ex_ws(e);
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
        if (is_kw) {
            jv v = parse_expr(e);
            if (e->vm->failed) return false;
            if (args->n_kw < 16U) {
                args->kw_names[args->n_kw] = k;
                args->kw_lens[args->n_kw] = kl;
                args->kw_vals[args->n_kw] = v;
                args->n_kw++;
            }
        } else {
            e->pos = save;
            jv v = parse_expr(e);
            if (e->vm->failed) return false;
            if (args->n_pos < 16U) {
                args->pos_args[args->n_pos++] = v;
            }
        }
        ex_ws(e);
        if (ex_match_op(e, ",")) {
            ex_ws(e);
            if (ex_match_op(e, ")")) return true;
            continue;
        }
        if (ex_match_op(e, ")")) return true;
        e->vm->failed = true;
        return false;
    }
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
    return jv_str_view(s.u.s.ptr + st, en - st);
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
    return jv_str_view(dst, s.u.s.len);
}

static jv str_replace_impl(j_arena *a, jv s, jv old_s, jv new_s) {
    if (s.kind != JV_STR) s = jv_to_str(a, s);
    if (old_s.kind != JV_STR) old_s = jv_to_str(a, old_s);
    if (new_s.kind != JV_STR) new_s = jv_to_str(a, new_s);
    if (old_s.u.s.len == 0U) return s;
    oai_buf tmp;
    oai_buf_init(&tmp);
    size_t pos = 0U;
    while (pos < s.u.s.len) {
        if (pos + old_s.u.s.len <= s.u.s.len &&
            memcmp(s.u.s.ptr + pos, old_s.u.s.ptr, old_s.u.s.len) == 0) {
            if (!oai_buf_append(&tmp, new_s.u.s.ptr, new_s.u.s.len)) break;
            pos += old_s.u.s.len;
        } else {
            if (!oai_buf_append(&tmp, s.u.s.ptr + pos, 1U)) break;
            pos++;
        }
    }
    jv res = jv_str_copy(a, tmp.data ? tmp.data : "", tmp.len);
    oai_buf_free(&tmp);
    return res;
}

static jv eval_method(j_vm *vm, jv obj, const char *m, size_t ml, const j_call_args *args) {
    if (obj.kind == JV_STR) {
        const char *cs = (args->n_pos > 0U && args->pos_args[0].kind == JV_STR)
                             ? args->pos_args[0].u.s.ptr
                             : nullptr;
        size_t cl = (args->n_pos > 0U && args->pos_args[0].kind == JV_STR)
                        ? args->pos_args[0].u.s.len
                        : 0U;
        if (eq_s(m, ml, "strip")) return str_strip_impl(&vm->arena, obj, cs, cl, true, true);
        if (eq_s(m, ml, "lstrip")) return str_strip_impl(&vm->arena, obj, cs, cl, true, false);
        if (eq_s(m, ml, "rstrip")) return str_strip_impl(&vm->arena, obj, cs, cl, false, true);
        if (eq_s(m, ml, "lower")) return str_case_impl(&vm->arena, obj, 0);
        if (eq_s(m, ml, "upper")) return str_case_impl(&vm->arena, obj, 1);
        if (eq_s(m, ml, "title")) return str_case_impl(&vm->arena, obj, 2);
        if (eq_s(m, ml, "startswith") && args->n_pos >= 1U) {
            jv p = jv_to_str(&vm->arena, args->pos_args[0]);
            return jv_bool(obj.u.s.len >= p.u.s.len &&
                           memcmp(obj.u.s.ptr, p.u.s.ptr, p.u.s.len) == 0);
        }
        if (eq_s(m, ml, "endswith") && args->n_pos >= 1U) {
            jv p = jv_to_str(&vm->arena, args->pos_args[0]);
            return jv_bool(obj.u.s.len >= p.u.s.len &&
                           memcmp(obj.u.s.ptr + (obj.u.s.len - p.u.s.len), p.u.s.ptr, p.u.s.len) ==
                               0);
        }
        if (eq_s(m, ml, "replace") && args->n_pos >= 2U) {
            return str_replace_impl(&vm->arena, obj, args->pos_args[0], args->pos_args[1]);
        }
        if (eq_s(m, ml, "split")) {
            jv_list *res = jv_list_new(&vm->arena, 4U);
            if (!res) {
                vm->failed = true;
                return jv_none();
            }
            if (args->n_pos == 0U || args->pos_args[0].kind == JV_NONE) {
                size_t p = 0U;
                while (p < obj.u.s.len) {
                    while (p < obj.u.s.len && is_jspace(obj.u.s.ptr[p])) p++;
                    size_t st = p;
                    while (p < obj.u.s.len && !is_jspace(obj.u.s.ptr[p])) p++;
                    if (p > st) jv_list_push(&vm->arena, res, jv_str_view(obj.u.s.ptr + st, p - st));
                }
            } else {
                jv sep = jv_to_str(&vm->arena, args->pos_args[0]);
                if (sep.u.s.len == 0U) {
                    jv_list_push(&vm->arena, res, obj);
                } else {
                    size_t p = 0U, st = 0U;
                    while (p + sep.u.s.len <= obj.u.s.len) {
                        if (memcmp(obj.u.s.ptr + p, sep.u.s.ptr, sep.u.s.len) == 0) {
                            jv_list_push(&vm->arena, res, jv_str_view(obj.u.s.ptr + st, p - st));
                            p += sep.u.s.len;
                            st = p;
                        } else {
                            p++;
                        }
                    }
                    jv_list_push(&vm->arena, res, jv_str_view(obj.u.s.ptr + st, obj.u.s.len - st));
                }
            }
            return (jv){.kind = JV_LIST, .u.list = res};
        }
        vm->failed = true;
        return jv_none();
    }
    if (obj.kind == JV_DICT) {
        if (eq_s(m, ml, "get") && args->n_pos >= 1U) {
            jv key = jv_to_str(&vm->arena, args->pos_args[0]);
            jv val;
            if (jv_dict_get(obj.u.dict, key.u.s.ptr, key.u.s.len, &val)) return val;
            return (args->n_pos >= 2U) ? args->pos_args[1] : jv_none();
        }
        if (eq_s(m, ml, "items")) {
            jv_list *res = jv_list_new(&vm->arena, obj.u.dict ? obj.u.dict->len : 0U);
            for (size_t i = 0U; res && obj.u.dict && i < obj.u.dict->len; ++i) {
                jv_list *pair = jv_list_new(&vm->arena, 2U);
                jv_list_push(&vm->arena, pair,
                             jv_str_view(obj.u.dict->entries[i].key, obj.u.dict->entries[i].key_len));
                jv_list_push(&vm->arena, pair, obj.u.dict->entries[i].val);
                jv_list_push(&vm->arena, res, (jv){.kind = JV_LIST, .u.list = pair});
            }
            return (jv){.kind = JV_LIST, .u.list = res};
        }
        if (eq_s(m, ml, "keys")) {
            jv_list *res = jv_list_new(&vm->arena, obj.u.dict ? obj.u.dict->len : 0U);
            for (size_t i = 0U; res && obj.u.dict && i < obj.u.dict->len; ++i) {
                jv_list_push(&vm->arena, res,
                             jv_str_view(obj.u.dict->entries[i].key, obj.u.dict->entries[i].key_len));
            }
            return (jv){.kind = JV_LIST, .u.list = res};
        }
        if (eq_s(m, ml, "values")) {
            jv_list *res = jv_list_new(&vm->arena, obj.u.dict ? obj.u.dict->len : 0U);
            for (size_t i = 0U; res && obj.u.dict && i < obj.u.dict->len; ++i) {
                jv_list_push(&vm->arena, res, obj.u.dict->entries[i].val);
            }
            return (jv){.kind = JV_LIST, .u.list = res};
        }
    }
    vm->failed = true;
    return jv_none();
}

static jv eval_filter(j_vm *vm, jv val, const char *f, size_t fl, const j_call_args *args) {
    if (eq_s(f, fl, "trim") || eq_s(f, fl, "strip")) {
        const char *cs = (args->n_pos > 0U && args->pos_args[0].kind == JV_STR)
                             ? args->pos_args[0].u.s.ptr
                             : nullptr;
        size_t cl = (args->n_pos > 0U && args->pos_args[0].kind == JV_STR)
                        ? args->pos_args[0].u.s.len
                        : 0U;
        return str_strip_impl(&vm->arena, val, cs, cl, true, true);
    }
    if (eq_s(f, fl, "lower")) return str_case_impl(&vm->arena, val, 0);
    if (eq_s(f, fl, "upper")) return str_case_impl(&vm->arena, val, 1);
    if (eq_s(f, fl, "title")) return str_case_impl(&vm->arena, val, 2);
    if (eq_s(f, fl, "string")) return jv_to_str(&vm->arena, val);
    if (eq_s(f, fl, "bool")) return jv_bool(jv_truthy(val));
    if (eq_s(f, fl, "int")) {
        if (val.kind == JV_INT) return val;
        if (val.kind == JV_BOOL) return jv_int(val.u.b ? 1 : 0);
        if (val.kind == JV_STR) return jv_int((int64_t)strtoll(val.u.s.ptr, nullptr, 10));
        return jv_int(0);
    }
    if (eq_s(f, fl, "length")) {
        if (val.kind == JV_STR) return jv_int((int64_t)val.u.s.len);
        if (val.kind == JV_LIST) return jv_int(val.u.list ? (int64_t)val.u.list->len : 0);
        if (val.kind == JV_DICT) return jv_int(val.u.dict ? (int64_t)val.u.dict->len : 0);
        return jv_int(0);
    }
    if (eq_s(f, fl, "default") || eq_s(f, fl, "d")) {
        bool bool_mode = (args->n_pos >= 2U && jv_truthy(args->pos_args[1]));
        if (val.kind == JV_UNDEF || (bool_mode && !jv_truthy(val))) {
            return (args->n_pos >= 1U) ? args->pos_args[0] : jv_str_view("", 0U);
        }
        return val;
    }
    if (eq_s(f, fl, "first")) {
        if (val.kind == JV_LIST && val.u.list && val.u.list->len > 0U) return val.u.list->items[0];
        if (val.kind == JV_STR && val.u.s.len > 0U) return jv_str_view(val.u.s.ptr, 1U);
        return jv_undef();
    }
    if (eq_s(f, fl, "last")) {
        if (val.kind == JV_LIST && val.u.list && val.u.list->len > 0U) {
            return val.u.list->items[val.u.list->len - 1U];
        }
        if (val.kind == JV_STR && val.u.s.len > 0U) {
            return jv_str_view(val.u.s.ptr + val.u.s.len - 1U, 1U);
        }
        return jv_undef();
    }
    if (eq_s(f, fl, "reverse")) {
        if (val.kind == JV_LIST && val.u.list) {
            jv_list *rev = jv_list_new(&vm->arena, val.u.list->len);
            for (size_t i = val.u.list->len; rev && i > 0U; --i) {
                jv_list_push(&vm->arena, rev, val.u.list->items[i - 1U]);
            }
            return (jv){.kind = JV_LIST, .u.list = rev};
        }
        return val;
    }
    if (eq_s(f, fl, "join") && val.kind == JV_LIST) {
        jv sep = (args->n_pos >= 1U) ? jv_to_str(&vm->arena, args->pos_args[0]) : jv_str_view("", 0U);
        oai_buf tmp;
        oai_buf_init(&tmp);
        for (size_t i = 0U; val.u.list && i < val.u.list->len; ++i) {
            if (i > 0U && sep.u.s.len > 0U) oai_buf_append(&tmp, sep.u.s.ptr, sep.u.s.len);
            jv s = jv_to_str(&vm->arena, val.u.list->items[i]);
            oai_buf_append(&tmp, s.u.s.ptr, s.u.s.len);
        }
        jv res = jv_str_copy(&vm->arena, tmp.data ? tmp.data : "", tmp.len);
        oai_buf_free(&tmp);
        return res;
    }
    if (eq_s(f, fl, "replace") && args->n_pos >= 2U) {
        return str_replace_impl(&vm->arena, val, args->pos_args[0], args->pos_args[1]);
    }
    if (eq_s(f, fl, "tojson")) {
        oai_buf tmp;
        oai_buf_init(&tmp);
        bool ok = jv_to_json(val, &tmp, 0U);
        jv res = ok ? jv_str_copy(&vm->arena, tmp.data ? tmp.data : "", tmp.len) : jv_none();
        oai_buf_free(&tmp);
        if (!ok) vm->failed = true;
        return res;
    }
    vm->failed = true;
    return jv_none();
}

static jv parse_primary(j_expr *e) {
    if (!vm_tick(e->vm)) return jv_none();
    ex_ws(e);
    if (e->pos >= e->len) {
        e->vm->failed = true;
        return jv_none();
    }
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
        if (!l) {
            e->vm->failed = true;
            return jv_none();
        }
        ex_ws(e);
        if (!ex_match_op(e, "]")) {
            for (;;) {
                jv item = parse_expr(e);
                if (e->vm->failed) return jv_none();
                if (!jv_list_push(&e->vm->arena, l, item)) {
                    e->vm->failed = true;
                    return jv_none();
                }
                if (ex_match_op(e, ",")) {
                    ex_ws(e);
                    if (ex_match_op(e, "]")) break;
                    continue;
                }
                if (ex_match_op(e, "]")) break;
                e->vm->failed = true;
                return jv_none();
            }
        }
        return (jv){.kind = JV_LIST, .u.list = l};
    }
    if (c == '{') {
        e->pos++;
        jv_dict *d = jv_dict_new(&e->vm->arena, 4U);
        if (!d) {
            e->vm->failed = true;
            return jv_none();
        }
        ex_ws(e);
        if (!ex_match_op(e, "}")) {
            for (;;) {
                jv kv_k = parse_expr(e);
                if (e->vm->failed || !ex_match_op(e, ":")) {
                    e->vm->failed = true;
                    return jv_none();
                }
                jv kv_v = parse_expr(e);
                if (e->vm->failed) return jv_none();
                jv ks = jv_to_str(&e->vm->arena, kv_k);
                if (!jv_dict_set(&e->vm->arena, d, ks.u.s.ptr, ks.u.s.len, kv_v)) {
                    e->vm->failed = true;
                    return jv_none();
                }
                if (ex_match_op(e, ",")) {
                    ex_ws(e);
                    if (ex_match_op(e, "}")) break;
                    continue;
                }
                if (ex_match_op(e, "}")) break;
                e->vm->failed = true;
                return jv_none();
            }
        }
        return (jv){.kind = JV_DICT, .u.dict = d};
    }

    const char *id = nullptr;
    size_t il = 0U;
    if (!ex_read_ident(e, &id, &il)) {
        e->vm->failed = true;
        return jv_none();
    }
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
            if (!ns) {
                e->vm->failed = true;
                return jv_none();
            }
            for (size_t i = 0U; i < args.n_kw; ++i) {
                if (!jv_dict_set(&e->vm->arena, ns, args.kw_names[i], args.kw_lens[i],
                                 args.kw_vals[i])) {
                    e->vm->failed = true;
                    return jv_none();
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
                if (args.n_pos >= 3U && args.pos_args[2].kind == JV_INT) {
                    r_step = args.pos_args[2].u.i;
                }
            }
            if (r_step == 0) {
                e->vm->failed = true;
                return jv_none();
            }
            jv_list *l = jv_list_new(&e->vm->arena, 8U);
            for (int64_t x = r_start; (r_step > 0 ? x < r_stop : x > r_stop); x += r_step) {
                if (!vm_tick(e->vm) || !jv_list_push(&e->vm->arena, l, jv_int(x))) return jv_none();
            }
            return (jv){.kind = JV_LIST, .u.list = l};
        }
        if (eq_s(id, il, "len") && args.n_pos >= 1U) {
            j_call_args empty = {0};
            return eval_filter(e->vm, args.pos_args[0], "length", 6U, &empty);
        }
        /* `raise_exception(...)` or unknown callable aborts template cleanly. */
        e->vm->failed = true;
        return jv_none();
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
    oai_buf tmp;
    oai_buf_init(&tmp);
    for (int64_t i = a; (step > 0 ? i < b : i > b); i += step) {
        if (!vm_tick(vm)) {
            oai_buf_free(&tmp);
            return jv_none();
        }
        if (i >= 0 && i < n) oai_buf_append(&tmp, obj.u.s.ptr + i, 1U);
    }
    jv res = jv_str_copy(&vm->arena, tmp.data ? tmp.data : "", tmp.len);
    oai_buf_free(&tmp);
    return res;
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
                            ? jv_str_view(v.u.s.ptr + idx, 1U)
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
    char *buf = (char *)j_alloc(a, ls.u.s.len + rs.u.s.len + 1U);
    if (!buf) return jv_none();
    if (ls.u.s.len > 0U) memcpy(buf, ls.u.s.ptr, ls.u.s.len);
    if (rs.u.s.len > 0U) memcpy(buf + ls.u.s.len, rs.u.s.ptr, rs.u.s.len);
    buf[ls.u.s.len + rs.u.s.len] = '\0';
    return jv_str_view(buf, ls.u.s.len + rs.u.s.len);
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

    size_t count = 0U;
    if (iter_val.kind == JV_LIST && iter_val.u.list) count = iter_val.u.list->len;
    else if (iter_val.kind == JV_DICT && iter_val.u.dict) count = iter_val.u.dict->len;
    else if (iter_val.kind == JV_STR) count = iter_val.u.s.len;

    if (count == 0U) {
        if (else_idx < end_idx && !exec_range(vm, toks, else_idx + 1U, end_idx)) return false;
        *io_i = end_idx;
        return true;
    }

    if (!vm_push_scope(vm)) return false;
    for (size_t idx = 0U; idx < count; ++idx) {
        if (!vm_tick(vm)) {
            vm_pop_scope(vm);
            return false;
        }
        jv item = jv_none();
        if (iter_val.kind == JV_LIST) item = iter_val.u.list->items[idx];
        else if (iter_val.kind == JV_DICT) {
            item = jv_str_view(iter_val.u.dict->entries[idx].key,
                               iter_val.u.dict->entries[idx].key_len);
        } else if (iter_val.kind == JV_STR) {
            item = jv_str_view(iter_val.u.s.ptr + idx, 1U);
        }

        if (v2) {
            if (item.kind == JV_LIST && item.u.list && item.u.list->len >= 2U) {
                vm_set_var(vm, v1, v1l, item.u.list->items[0]);
                vm_set_var(vm, v2, v2l, item.u.list->items[1]);
            } else {
                vm_set_var(vm, v1, v1l, item);
                vm_set_var(vm, v2, v2l, jv_none());
            }
        } else {
            vm_set_var(vm, v1, v1l, item);
        }

        jv_dict *loop_d = jv_dict_new(&vm->arena, 8U);
        if (!loop_d) {
            vm->failed = true;
            vm_pop_scope(vm);
            return false;
        }
        jv_dict_set(&vm->arena, loop_d, "index0", 6U, jv_int((int64_t)idx));
        jv_dict_set(&vm->arena, loop_d, "index", 5U, jv_int((int64_t)idx + 1));
        jv_dict_set(&vm->arena, loop_d, "first", 5U, jv_bool(idx == 0U));
        jv_dict_set(&vm->arena, loop_d, "last", 4U, jv_bool(idx + 1U == count));
        jv_dict_set(&vm->arena, loop_d, "length", 6U, jv_int((int64_t)count));
        jv_dict_set(&vm->arena, loop_d, "revindex0", 9U, jv_int((int64_t)(count - 1U - idx)));
        jv_dict_set(&vm->arena, loop_d, "revindex", 8U, jv_int((int64_t)(count - idx)));
        vm_set_var(vm, "loop", 4U, (jv){.kind = JV_DICT, .u.dict = loop_d});

        if (!exec_range(vm, toks, body_start, body_end)) {
            vm_pop_scope(vm);
            return false;
        }
    }
    vm_pop_scope(vm);
    *io_i = end_idx;
    return true;
}

static bool exec_set(j_vm *vm, const j_tpl_tok *hdr) {
    j_expr e = {.vm = vm, .src = hdr->ptr + 3U, .len = hdr->len - 3U, .pos = 0U};
    const char *base = nullptr;
    size_t bl = 0U;
    if (!ex_read_ident(&e, &base, &bl)) {
        vm->failed = true;
        return false;
    }
    if (ex_match_op(&e, ".")) {
        const char *field = nullptr;
        size_t fl = 0U;
        if (!ex_read_ident(&e, &field, &fl) || !ex_match_op(&e, "=")) {
            vm->failed = true;
            return false;
        }
        jv val = parse_expr(&e);
        if (vm->failed) return false;
        jv target = vm_get_var(vm, base, bl);
        if (target.kind != JV_DICT || !target.u.dict) {
            vm->failed = true;
            return false;
        }
        return jv_dict_set(&vm->arena, target.u.dict, field, fl, val);
    }
    if (!ex_match_op(&e, "=")) {
        vm->failed = true;
        return false;
    }
    jv val = parse_expr(&e);
    if (vm->failed) return false;
    return vm_set_var(vm, base, bl, val);
}

static bool exec_range(j_vm *vm, const j_tpl_tok *toks, size_t start, size_t end) {
    if (vm->depth >= OAI_JINJA_MAX_DEPTH) {
        vm->failed = true;
        return false;
    }
    vm->depth++;
    for (size_t i = start; i < end; ++i) {
        if (!vm_tick(vm)) {
            vm->depth--;
            return false;
        }
        const j_tpl_tok *t = &toks[i];
        if (t->kind == JTOK_TEXT) {
            if (!vm_emit(vm, t->ptr, t->len)) {
                vm->depth--;
                return false;
            }
        } else if (t->kind == JTOK_EXPR) {
            jv v = eval_expr_str(vm, t->ptr, t->len);
            if (vm->failed) {
                vm->depth--;
                return false;
            }
            jv s = jv_to_str(&vm->arena, v);
            if (!vm_emit(vm, s.u.s.ptr, s.u.s.len)) {
                vm->depth--;
                return false;
            }
        } else if (stmt_kw_is(t, "if")) {
            if (!exec_if(vm, toks, end, &i)) {
                vm->depth--;
                return false;
            }
        } else if (stmt_kw_is(t, "for")) {
            if (!exec_for(vm, toks, end, &i)) {
                vm->depth--;
                return false;
            }
        } else if (stmt_kw_is(t, "set")) {
            if (!exec_set(vm, t)) {
                vm->depth--;
                return false;
            }
        } else if (stmt_kw_is(t, "macro")) {
            if (!skip_matching_block(toks, end, &i, "macro", "endmacro")) {
                vm->failed = true;
                vm->depth--;
                return false;
            }
        } else if (stmt_kw_is(t, "generation") || stmt_kw_is(t, "endgeneration")) {
            /* HuggingFace `{% generation %}` training-loss marker is a no-op at inference time. */
            continue;
        } else {
            vm->failed = true;
            vm->depth--;
            return false;
        }
    }
    vm->depth--;
    return true;
}

bool oai_jinja_render(const char *tpl, size_t tpl_len, const oai_chat_message *msgs,
                      size_t num_msgs, bool add_generation_prompt, const char *bos_token,
                      const char *eos_token, oai_buf *out) {
    if (!tpl || tpl_len == 0U || !out) return false;
    oai_buf_clear(out);

    j_vm vm;
    memset(&vm, 0, sizeof(vm));
    vm.out = out;

    j_tpl_tok *toks = nullptr;
    size_t n_toks = 0U;
    if (!tokenize_template(&vm.arena, tpl, tpl_len, &toks, &n_toks)) {
        j_arena_free(&vm.arena);
        oai_buf_clear(out);
        return false;
    }

    if (!vm_push_scope(&vm)) {
        j_arena_free(&vm.arena);
        oai_buf_clear(out);
        return false;
    }

    jv_list *msg_list = jv_list_new(&vm.arena, num_msgs > 0U ? num_msgs : 1U);
    for (size_t i = 0U; msg_list && i < num_msgs; ++i) {
        jv_dict *md = jv_dict_new(&vm.arena, 2U);
        if (!md) {
            vm.failed = true;
            break;
        }
        jv_dict_set(&vm.arena, md, "role", 4U, jv_str_view(msgs[i].role, strlen(msgs[i].role)));
        jv_dict_set(&vm.arena, md, "content", 7U,
                    jv_str_view(msgs[i].content ? msgs[i].content : "", msgs[i].content_len));
        jv_list_push(&vm.arena, msg_list, (jv){.kind = JV_DICT, .u.dict = md});
    }
    vm_set_var(&vm, "messages", 8U, (jv){.kind = JV_LIST, .u.list = msg_list});
    vm_set_var(&vm, "add_generation_prompt", 21U, jv_bool(add_generation_prompt));
    vm_set_var(&vm, "enable_thinking", 15U, jv_bool(true));
    vm_set_var(&vm, "bos_token", 9U,
               jv_str_view(bos_token ? bos_token : "", bos_token ? strlen(bos_token) : 0U));
    vm_set_var(&vm, "eos_token", 9U,
               jv_str_view(eos_token ? eos_token : "", eos_token ? strlen(eos_token) : 0U));

    bool ok = !vm.failed && exec_range(&vm, toks, 0U, n_toks) && !vm.failed && !vm.arena.oom;
    j_arena_free(&vm.arena);
    if (!ok) {
        oai_buf_clear(out);
        return false;
    }
    return true;
}
