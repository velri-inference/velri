#include "formats/format.h"
#include "json/json.h"
#include "tokenizer/tokenizer_internal.h"

#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void set_tok_errf(char *err_msg, size_t err_cap, const char *fmt, ...) {
    if (!err_msg || err_cap == 0U || err_msg[0] != '\0') {
        return;
    }
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err_msg, err_cap, fmt, ap);
    va_end(ap);
    err_msg[err_cap - 1U] = '\0';
}

static uint64_t fnv1a_64_bytes(const char *s, size_t len) {
    uint64_t h = UINT64_C(14695981039346656037);
    for (size_t i = 0U; i < len; ++i) {
        h = (h ^ (uint8_t)s[i]) * UINT64_C(1099511628211);
    }
    return h;
}

static uint64_t hash_pair_u64(uint64_t pair) {
    pair ^= pair >> 33U;
    pair *= UINT64_C(0xff51afd7ed558ccd);
    pair ^= pair >> 33U;
    pair *= UINT64_C(0xc4ceb9fe1a85ec53);
    pair ^= pair >> 33U;
    return pair;
}

static velri_rc arena_append(struct velri_tokenizer *t, const char *s, size_t len, uint32_t *out_off) {
    if (len > UINT32_MAX - 1U || t->arena_len > (size_t)UINT32_MAX - len - 1U) {
        return VELRI_RC_ERR_OVERFLOW;
    }
    size_t need = t->arena_len + len + 1U;
    if (need > t->arena_cap) {
        size_t nc = t->arena_cap ? t->arena_cap * 2U : 4096U;
        while (nc < need) {
            if (nc > SIZE_MAX / 2U) return VELRI_RC_ERR_OVERFLOW;
            nc *= 2U;
        }
        char *na = (char *)realloc(t->arena, nc);
        if (!na) return VELRI_RC_ERR_NOMEM;
        t->arena = na;
        t->arena_cap = nc;
    }
    uint32_t off = (uint32_t)t->arena_len;
    if (len > 0U) memcpy(t->arena + off, s, len);
    t->arena[off + len] = '\0';
    t->arena_len = need;
    *out_off = off;
    return VELRI_RC_OK;
}

static velri_rc ensure_vocab_cap(struct velri_tokenizer *t, uint32_t id) {
    if (id < t->vocab_cap) return VELRI_RC_OK;
    if (id >= (uint32_t)INT32_MAX) return VELRI_RC_ERR_OVERFLOW;
    uint32_t nc = t->vocab_cap ? t->vocab_cap * 2U : 1024U;
    while (nc <= id) {
        if (nc > UINT32_MAX / 2U) {
            nc = id + 1U;
            break;
        }
        nc *= 2U;
    }
    velri_tok_piece *np =
        (velri_tok_piece *)realloc(t->pieces, (size_t)nc * sizeof(*t->pieces));
    if (!np) return VELRI_RC_ERR_NOMEM;
    memset(np + t->vocab_cap, 0, (size_t)(nc - t->vocab_cap) * sizeof(*t->pieces));
    t->pieces = np;
    t->vocab_cap = nc;
    return VELRI_RC_OK;
}

static velri_rc add_piece(struct velri_tokenizer *t, int32_t id, const char *s, size_t len,
                          bool is_added, bool is_special) {
    if (id < 0) return VELRI_RC_ERR_INVALID;
    uint32_t uid = (uint32_t)id;
    velri_rc rc = ensure_vocab_cap(t, uid);
    if (rc != VELRI_RC_OK) return rc;
    if (uid + 1U > t->vocab_size) t->vocab_size = uid + 1U;
    if (t->pieces[uid].valid) {
        if (is_added) {
            uint32_t off = 0U;
            rc = arena_append(t, s, len, &off);
            if (rc != VELRI_RC_OK) return rc;
            t->pieces[uid].offset = off;
            t->pieces[uid].len = (uint32_t)len;
            t->pieces[uid].is_added = true;
        }
        t->pieces[uid].is_special |= is_special;
        return VELRI_RC_OK;
    }
    uint32_t off = 0U;
    rc = arena_append(t, s, len, &off);
    if (rc != VELRI_RC_OK) return rc;
    t->pieces[uid] = (velri_tok_piece){
        .offset = off,
        .len = (uint32_t)len,
        .valid = true,
        .is_special = is_special,
        .is_added = is_added,
    };
    t->vocab_count++;
    return VELRI_RC_OK;
}

static int32_t vocab_lookup(const struct velri_tokenizer *t, const char *s, size_t len) {
    if (!t->vocab_buckets || t->vocab_hash_cap == 0U) return -1;
    uint32_t mask = t->vocab_hash_cap - 1U;
    uint32_t slot = (uint32_t)(fnv1a_64_bytes(s, len) & mask);
    while (t->vocab_buckets[slot] != 0U) {
        uint32_t id = t->vocab_buckets[slot] - 1U;
        const velri_tok_piece *p = &t->pieces[id];
        if (p->valid && p->len == len && (len == 0U || memcmp(t->arena + p->offset, s, len) == 0)) {
            return (int32_t)id;
        }
        slot = (slot + 1U) & mask;
    }
    return -1;
}

static velri_rc build_vocab_hash(struct velri_tokenizer *t) {
    free(t->vocab_buckets);
    t->vocab_buckets = nullptr;
    t->vocab_hash_cap = 0U;
    uint32_t cap = 64U;
    uint32_t need = t->vocab_count ? t->vocab_count : 1U;
    while (cap < need * 2U) {
        if (cap > UINT32_MAX / 2U) return VELRI_RC_ERR_OVERFLOW;
        cap *= 2U;
    }
    uint32_t *b = (uint32_t *)calloc((size_t)cap, sizeof(uint32_t));
    if (!b) return VELRI_RC_ERR_NOMEM;
    uint32_t mask = cap - 1U;
    for (uint32_t id = 0U; id < t->vocab_cap; ++id) {
        const velri_tok_piece *p = &t->pieces[id];
        if (!p->valid) continue;
        const char *ps = t->arena + p->offset;
        uint32_t slot = (uint32_t)(fnv1a_64_bytes(ps, p->len) & mask);
        bool dup = false;
        while (b[slot] != 0U) {
            uint32_t eid = b[slot] - 1U;
            const velri_tok_piece *ep = &t->pieces[eid];
            if (ep->len == p->len && (p->len == 0U || memcmp(t->arena + ep->offset, ps, p->len) == 0)) {
                dup = true;
                break;
            }
            slot = (slot + 1U) & mask;
        }
        if (!dup) b[slot] = id + 1U;
    }
    t->vocab_buckets = b;
    t->vocab_hash_cap = cap;
    return VELRI_RC_OK;
}

static bool merge_lookup(const struct velri_tokenizer *t, int32_t left, int32_t right,
                         uint32_t *out_rank) {
    if (!t->merges || t->merges_cap == 0U || left < 0 || right < 0) return false;
    uint64_t pair = ((uint64_t)(uint32_t)left << 32U) | (uint32_t)right;
    uint32_t mask = t->merges_cap - 1U;
    uint32_t slot = (uint32_t)(hash_pair_u64(pair) & mask);
    while (t->merges[slot].used) {
        if (t->merges[slot].pair == pair) {
            *out_rank = t->merges[slot].rank;
            return true;
        }
        slot = (slot + 1U) & mask;
    }
    return false;
}

static void merge_insert(struct velri_tokenizer *t, int32_t left, int32_t right, uint32_t rank) {
    if (!t->merges || t->merges_cap == 0U || left < 0 || right < 0) return;
    uint64_t pair = ((uint64_t)(uint32_t)left << 32U) | (uint32_t)right;
    uint32_t mask = t->merges_cap - 1U;
    uint32_t slot = (uint32_t)(hash_pair_u64(pair) & mask);
    while (t->merges[slot].used) {
        if (t->merges[slot].pair == pair) return;
        slot = (slot + 1U) & mask;
    }
    t->merges[slot] = (velri_tok_merge_slot){.pair = pair, .rank = rank, .used = true};
}

static velri_rc decode_json_alloc(velri_json_str s, char **out_buf, size_t *out_len) {
    size_t cap = s.len + 1U;
    char *buf = (char *)malloc(cap);
    if (!buf) return VELRI_RC_ERR_NOMEM;
    size_t dec = 0U;
    if (velri_json_str_decode(s, buf, cap, &dec) != VELRI_OK) {
        free(buf);
        return VELRI_RC_ERR_INVALID;
    }
    *out_buf = buf;
    *out_len = dec;
    return VELRI_RC_OK;
}

static void add_eos_id(struct velri_tokenizer *t, int32_t id) {
    if (id < 0) return;
    for (uint32_t i = 0U; i < t->num_eos_ids; ++i) {
        if (t->eos_ids[i] == id) return;
    }
    if (t->num_eos_ids < (uint32_t)(sizeof(t->eos_ids) / sizeof(t->eos_ids[0]))) {
        t->eos_ids[t->num_eos_ids++] = id;
    }
}

typedef struct {
    char *a;
    size_t alen;
    char *b;
    size_t blen;
} raw_merge_pair;

static velri_rc parse_tokenizer_model(velri_json_reader *r, struct velri_tokenizer *t,
                                      raw_merge_pair **out_merges, size_t *out_n_merges,
                                      char *err_msg, size_t err_cap) {
    velri_json_iter it;
    if (velri_json_begin_object(r, &it) != VELRI_OK) {
        set_tok_errf(err_msg, err_cap, "tokenizer.model: %s", r->err_msg);
        return VELRI_RC_ERR_INVALID;
    }
    raw_merge_pair *pairs = nullptr;
    size_t n_pairs = 0U, cap_pairs = 0U;
    velri_rc fail_rc = VELRI_RC_ERR_INVALID;

    bool more = false;
    velri_json_str k;
    velri_status st;
    while ((st = velri_json_next_member(r, &it, &k, &more)) == VELRI_OK && more) {
        if (velri_json_str_eq(k, "type")) {
            if (velri_json_peek(r) == VELRI_JSON_STRING) {
                char typ[32];
                size_t tlen = 0U;
                if (velri_json_read_string_buf(r, typ, sizeof(typ), &tlen) != VELRI_OK ||
                    strcmp(typ, "BPE") != 0) {
                    set_tok_errf(err_msg, err_cap, "tokenizer: only BPE models supported");
                    fail_rc = VELRI_RC_ERR_UNSUPPORTED;
                    goto fail;
                }
            } else if (velri_json_skip(r) != VELRI_OK) {
                fail_rc = VELRI_RC_ERR_INVALID;
                goto fail;
            }
        } else if (velri_json_str_eq(k, "byte_fallback")) {
            if (velri_json_peek(r) == VELRI_JSON_BOOL) {
                (void)velri_json_read_bool(r, &t->byte_fallback);
            } else if (velri_json_skip(r) != VELRI_OK) {
                fail_rc = VELRI_RC_ERR_INVALID;
                goto fail;
            }
        } else if (velri_json_str_eq(k, "vocab")) {
            velri_json_iter vit;
            if (velri_json_begin_object(r, &vit) != VELRI_OK) {
                set_tok_errf(err_msg, err_cap, "tokenizer.model.vocab: %s", r->err_msg);
                fail_rc = VELRI_RC_ERR_INVALID;
                goto fail;
            }
            bool vmore = false;
            velri_json_str vk;
            while ((st = velri_json_next_member(r, &vit, &vk, &vmore)) == VELRI_OK && vmore) {
                int64_t vid = -1;
                if (velri_json_read_i64(r, &vid) != VELRI_OK || vid < 0 || vid > INT32_MAX) {
                    fail_rc = VELRI_RC_ERR_INVALID;
                    goto fail;
                }
                char *pbuf = nullptr;
                size_t plen = 0U;
                velri_rc rc = decode_json_alloc(vk, &pbuf, &plen);
                if (rc != VELRI_RC_OK) {
                    fail_rc = rc;
                    goto fail;
                }
                rc = add_piece(t, (int32_t)vid, pbuf, plen, false, false);
                free(pbuf);
                if (rc != VELRI_RC_OK) {
                    fail_rc = rc;
                    goto fail;
                }
            }
            if (st != VELRI_OK) {
                fail_rc = VELRI_RC_ERR_INVALID;
                goto fail;
            }
        } else if (velri_json_str_eq(k, "merges")) {
            velri_json_iter mit;
            if (velri_json_begin_array(r, &mit) != VELRI_OK) {
                set_tok_errf(err_msg, err_cap, "tokenizer.model.merges: %s", r->err_msg);
                fail_rc = VELRI_RC_ERR_INVALID;
                goto fail;
            }
            bool mmore = false;
            while ((st = velri_json_next_elem(r, &mit, &mmore)) == VELRI_OK && mmore) {
                char *abuf = nullptr, *bbuf = nullptr;
                size_t alen = 0U, blen = 0U;
                velri_json_type mt = velri_json_peek(r);
                if (mt == VELRI_JSON_STRING) {
                    velri_json_str ms;
                    if (velri_json_read_string(r, &ms) != VELRI_OK) {
                        fail_rc = VELRI_RC_ERR_INVALID;
                        goto fail;
                    }
                    char *full = nullptr;
                    size_t flen = 0U;
                    velri_rc rc = decode_json_alloc(ms, &full, &flen);
                    if (rc != VELRI_RC_OK) {
                        fail_rc = rc;
                        goto fail;
                    }
                    const char *sp = (const char *)memchr(full, ' ', flen);
                    if (!sp) {
                        free(full);
                        continue;
                    }
                    alen = (size_t)(sp - full);
                    blen = flen - alen - 1U;
                    abuf = (char *)malloc(alen + 1U);
                    bbuf = (char *)malloc(blen + 1U);
                    if (!abuf || !bbuf) {
                        free(abuf);
                        free(bbuf);
                        free(full);
                        fail_rc = VELRI_RC_ERR_NOMEM;
                        goto fail;
                    }
                    if (alen > 0U) memcpy(abuf, full, alen);
                    abuf[alen] = '\0';
                    if (blen > 0U) memcpy(bbuf, sp + 1U, blen);
                    bbuf[blen] = '\0';
                    free(full);
                } else if (mt == VELRI_JSON_ARRAY) {
                    velri_json_iter pit;
                    if (velri_json_begin_array(r, &pit) != VELRI_OK) {
                        fail_rc = VELRI_RC_ERR_INVALID;
                        goto fail;
                    }
                    bool pmore = false;
                    velri_json_str sa = {0}, sb = {0};
                    if (velri_json_next_elem(r, &pit, &pmore) != VELRI_OK || !pmore ||
                        velri_json_read_string(r, &sa) != VELRI_OK ||
                        velri_json_next_elem(r, &pit, &pmore) != VELRI_OK || !pmore ||
                        velri_json_read_string(r, &sb) != VELRI_OK ||
                        velri_json_next_elem(r, &pit, &pmore) != VELRI_OK || pmore) {
                        fail_rc = VELRI_RC_ERR_INVALID;
                        goto fail;
                    }
                    if (decode_json_alloc(sa, &abuf, &alen) != VELRI_RC_OK ||
                        decode_json_alloc(sb, &bbuf, &blen) != VELRI_RC_OK) {
                        free(abuf);
                        free(bbuf);
                        fail_rc = VELRI_RC_ERR_NOMEM;
                        goto fail;
                    }
                } else {
                    fail_rc = VELRI_RC_ERR_INVALID;
                    goto fail;
                }

                if (n_pairs == cap_pairs) {
                    size_t nc = cap_pairs ? cap_pairs * 2U : 4096U;
                    raw_merge_pair *np = (raw_merge_pair *)realloc(pairs, nc * sizeof(*pairs));
                    if (!np) {
                        free(abuf);
                        free(bbuf);
                        fail_rc = VELRI_RC_ERR_NOMEM;
                        goto fail;
                    }
                    pairs = np;
                    cap_pairs = nc;
                }
                pairs[n_pairs++] = (raw_merge_pair){.a = abuf, .alen = alen, .b = bbuf, .blen = blen};
            }
            if (st != VELRI_OK) {
                fail_rc = VELRI_RC_ERR_INVALID;
                goto fail;
            }
        } else if (velri_json_skip(r) != VELRI_OK) {
            fail_rc = VELRI_RC_ERR_INVALID;
            goto fail;
        }
    }
    if (st != VELRI_OK) {
        fail_rc = VELRI_RC_ERR_INVALID;
        goto fail;
    }
    *out_merges = pairs;
    *out_n_merges = n_pairs;
    return VELRI_RC_OK;

fail:
    for (size_t i = 0U; i < n_pairs; ++i) {
        free(pairs[i].a);
        free(pairs[i].b);
    }
    free(pairs);
    return fail_rc;
}

static velri_rc parse_added_tokens(velri_json_reader *r, struct velri_tokenizer *t) {
    velri_json_iter it;
    if (velri_json_begin_array(r, &it) != VELRI_OK) return VELRI_RC_ERR_INVALID;
    bool more = false;
    velri_status st;
    while ((st = velri_json_next_elem(r, &it, &more)) == VELRI_OK && more) {
        velri_json_iter oit;
        if (velri_json_begin_object(r, &oit) != VELRI_OK) return VELRI_RC_ERR_INVALID;
        int32_t id = -1;
        char *content = nullptr;
        size_t clen = 0U;
        bool special = false, lstrip = false, rstrip = false;
        bool omore = false;
        velri_json_str k;
        while ((st = velri_json_next_member(r, &oit, &k, &omore)) == VELRI_OK && omore) {
            if (velri_json_str_eq(k, "id")) {
                int64_t v = -1;
                if (velri_json_read_i64(r, &v) != VELRI_OK || v < 0 || v > INT32_MAX) {
                    free(content);
                    return VELRI_RC_ERR_INVALID;
                }
                id = (int32_t)v;
            } else if (velri_json_str_eq(k, "content")) {
                velri_json_str cs;
                if (velri_json_read_string(r, &cs) != VELRI_OK) {
                    free(content);
                    return VELRI_RC_ERR_INVALID;
                }
                free(content);
                content = nullptr;
                if (decode_json_alloc(cs, &content, &clen) != VELRI_RC_OK) {
                    return VELRI_RC_ERR_NOMEM;
                }
            } else if (velri_json_str_eq(k, "special")) {
                if (velri_json_read_bool(r, &special) != VELRI_OK) { free(content); return VELRI_RC_ERR_INVALID; }
            } else if (velri_json_str_eq(k, "lstrip")) {
                if (velri_json_read_bool(r, &lstrip) != VELRI_OK) { free(content); return VELRI_RC_ERR_INVALID; }
            } else if (velri_json_str_eq(k, "rstrip")) {
                if (velri_json_read_bool(r, &rstrip) != VELRI_OK) { free(content); return VELRI_RC_ERR_INVALID; }
            } else if (velri_json_skip(r) != VELRI_OK) {
                free(content);
                return VELRI_RC_ERR_INVALID;
            }
        }
        if (st != VELRI_OK || id < 0 || !content || clen == 0U) {
            free(content);
            return VELRI_RC_ERR_INVALID;
        }
        velri_rc rc = add_piece(t, id, content, clen, true, special);
        if (rc != VELRI_RC_OK) {
            free(content);
            return rc;
        }
        if (t->num_added == t->cap_added) {
            uint32_t nc = t->cap_added ? t->cap_added * 2U : 32U;
            velri_tok_added *na =
                (velri_tok_added *)realloc(t->added, (size_t)nc * sizeof(*t->added));
            if (!na) {
                free(content);
                return VELRI_RC_ERR_NOMEM;
            }
            t->added = na;
            t->cap_added = nc;
        }
        t->added[t->num_added++] = (velri_tok_added){
            .id = id,
            .content = content,
            .len = clen,
            .special = special,
            .lstrip = lstrip,
            .rstrip = rstrip,
        };
        if (special && strstr(content, "endoftext") != nullptr) {
            if (t->bos_id < 0) t->bos_id = id;
            add_eos_id(t, id);
        }
        if (special && strstr(content, "begin_of_text") != nullptr && t->bos_id < 0) {
            t->bos_id = id;
        }
        if (special && (strstr(content, "end_of_text") != nullptr ||
                        strstr(content, "eot_id") != nullptr ||
                        strstr(content, "im_end") != nullptr)) {
            add_eos_id(t, id);
        }
    }
    return (st == VELRI_OK) ? VELRI_RC_OK : VELRI_RC_ERR_INVALID;
}

static void inspect_pretok_hint(struct velri_tokenizer *t, const char *raw_slice, size_t len) {
    /* Bounded scan on the pre_tokenizer JSON fragment (only a few hundred bytes). */
    char buf[2048];
    size_t n = len < sizeof(buf) - 1U ? len : sizeof(buf) - 1U;
    memcpy(buf, raw_slice, n);
    buf[n] = '\0';
    if (strstr(buf, "\"ByteLevel\"") != nullptr) {
        t->dec_mode = VELRI_DEC_BYTELEVEL;
        if (strstr(buf, "\\p{N}{1,3}") != nullptr || strstr(buf, "\\\\p{N}{1,3}") != nullptr ||
            strstr(buf, "(?i:") != nullptr) {
            t->pretok_mode = VELRI_PRETOK_LLAMA3;
        } else {
            t->pretok_mode = VELRI_PRETOK_GPT2;
        }
        t->add_prefix_space = (strstr(buf, "\"add_prefix_space\":true") != nullptr ||
                               strstr(buf, "\"add_prefix_space\": true") != nullptr);
    } else if (strstr(buf, "\"Metaspace\"") != nullptr) {
        t->pretok_mode = VELRI_PRETOK_METASPACE;
        t->dec_mode = VELRI_DEC_METASPACE;
        /* HuggingFace Metaspace defaults to prepending `▁` unless explicitly disabled. */
        bool disabled = (strstr(buf, "\"add_prefix_space\":false") != nullptr ||
                         strstr(buf, "\"add_prefix_space\": false") != nullptr ||
                         strstr(buf, "\"prepend_scheme\":\"never\"") != nullptr ||
                         strstr(buf, "\"prepend_scheme\": \"never\"") != nullptr);
        t->add_prefix_space = !disabled;
    }
}

static void inspect_decoder_hint(struct velri_tokenizer *t, const char *raw_slice, size_t len) {
    char buf[1024];
    size_t n = len < sizeof(buf) - 1U ? len : sizeof(buf) - 1U;
    memcpy(buf, raw_slice, n);
    buf[n] = '\0';
    if (strstr(buf, "\"ByteLevel\"") != nullptr) {
        t->dec_mode = VELRI_DEC_BYTELEVEL;
        if (t->pretok_mode == VELRI_PRETOK_NONE) t->pretok_mode = VELRI_PRETOK_GPT2;
    } else if (strstr(buf, "\"Metaspace\"") != nullptr) {
        t->dec_mode = VELRI_DEC_METASPACE;
        if (t->pretok_mode == VELRI_PRETOK_NONE) t->pretok_mode = VELRI_PRETOK_METASPACE;
    }
    if (strstr(buf, "\"ByteFallback\"") != nullptr) {
        t->byte_fallback = true;
    }
}

static int cmp_added_desc(const void *pa, const void *pb) {
    const velri_tok_added *a = (const velri_tok_added *)pa;
    const velri_tok_added *b = (const velri_tok_added *)pb;
    if (b->len > a->len) return 1;
    if (b->len < a->len) return -1;
    return 0;
}

static void free_raw_merges(raw_merge_pair *pairs, size_t n) {
    if (!pairs) return;
    for (size_t i = 0U; i < n; ++i) {
        free(pairs[i].a);
        free(pairs[i].b);
    }
    free(pairs);
}

velri_rc velri_tokenizer_load_from_json(const char *json, size_t json_len,
                                        velri_tokenizer **out_tok, char *err_msg, size_t err_cap) {
    if (err_msg && err_cap > 0U) err_msg[0] = '\0';
    if (!out_tok || !json || json_len == 0U) {
        return VELRI_RC_ERR_INVALID;
    }
    *out_tok = nullptr;

    struct velri_tokenizer *t = (struct velri_tokenizer *)calloc(1U, sizeof(*t));
    if (!t) return VELRI_RC_ERR_NOMEM;
    t->bos_id = -1;
    t->unk_id = -1;
    t->pretok_mode = VELRI_PRETOK_GPT2;
    t->dec_mode = VELRI_DEC_BYTELEVEL;

    velri_json_reader r;
    velri_json_init(&r, json, json_len);
    velri_json_iter it;
    if (velri_json_begin_object(&r, &it) != VELRI_OK) {
        set_tok_errf(err_msg, err_cap, "tokenizer: %s", r.err_msg);
        velri_tokenizer_destroy(t);
        return VELRI_RC_ERR_INVALID;
    }

    raw_merge_pair *raw_merges = nullptr;
    size_t n_raw_merges = 0U;
    bool seen_model = false;

    bool more = false;
    velri_json_str k;
    velri_status st;
    velri_rc rc = VELRI_RC_OK;
    while ((st = velri_json_next_member(&r, &it, &k, &more)) == VELRI_OK && more) {
        if (velri_json_str_eq(k, "model")) {
            if (seen_model) {
                set_tok_errf(err_msg, err_cap, "tokenizer: duplicate 'model' object");
                rc = VELRI_RC_ERR_INVALID;
            } else {
                seen_model = true;
                rc = parse_tokenizer_model(&r, t, &raw_merges, &n_raw_merges, err_msg, err_cap);
            }
        } else if (velri_json_str_eq(k, "added_tokens")) {
            if (velri_json_peek(&r) == VELRI_JSON_ARRAY) {
                rc = parse_added_tokens(&r, t);
            } else if (velri_json_skip(&r) != VELRI_OK) {
                rc = VELRI_RC_ERR_INVALID;
            }
        } else if (velri_json_str_eq(k, "pre_tokenizer")) {
            size_t s0 = r.pos;
            if (velri_json_skip(&r) != VELRI_OK) {
                rc = VELRI_RC_ERR_INVALID;
            } else {
                inspect_pretok_hint(t, r.data + s0, r.pos - s0);
            }
        } else if (velri_json_str_eq(k, "decoder")) {
            size_t s0 = r.pos;
            if (velri_json_skip(&r) != VELRI_OK) {
                rc = VELRI_RC_ERR_INVALID;
            } else {
                inspect_decoder_hint(t, r.data + s0, r.pos - s0);
            }
        } else if (velri_json_skip(&r) != VELRI_OK) {
            rc = VELRI_RC_ERR_INVALID;
        }
        if (rc != VELRI_RC_OK) {
            free_raw_merges(raw_merges, n_raw_merges);
            velri_tokenizer_destroy(t);
            return rc;
        }
    }
    if (st != VELRI_OK || velri_json_finish(&r) != VELRI_OK || !seen_model || t->vocab_count == 0U) {
        set_tok_errf(err_msg, err_cap, "tokenizer: invalid or missing BPE model/vocab");
        free_raw_merges(raw_merges, n_raw_merges);
        velri_tokenizer_destroy(t);
        return VELRI_RC_ERR_INVALID;
    }

    rc = build_vocab_hash(t);
    if (rc != VELRI_RC_OK) {
        free_raw_merges(raw_merges, n_raw_merges);
        velri_tokenizer_destroy(t);
        return rc;
    }

    if (n_raw_merges > 0U) {
        uint32_t mcap = 64U;
        while ((size_t)mcap < n_raw_merges * 2U) {
            if (mcap > UINT32_MAX / 2U) {
                free_raw_merges(raw_merges, n_raw_merges);
                velri_tokenizer_destroy(t);
                return VELRI_RC_ERR_OVERFLOW;
            }
            mcap *= 2U;
        }
        t->merges = (velri_tok_merge_slot *)calloc((size_t)mcap, sizeof(*t->merges));
        if (!t->merges) {
            free_raw_merges(raw_merges, n_raw_merges);
            velri_tokenizer_destroy(t);
            return VELRI_RC_ERR_NOMEM;
        }
        t->merges_cap = mcap;
        for (size_t i = 0U; i < n_raw_merges; ++i) {
            int32_t id_a = vocab_lookup(t, raw_merges[i].a, raw_merges[i].alen);
            int32_t id_b = vocab_lookup(t, raw_merges[i].b, raw_merges[i].blen);
            if (id_a >= 0 && id_b >= 0) {
                merge_insert(t, id_a, id_b, (uint32_t)i);
            }
        }
    }
    free_raw_merges(raw_merges, n_raw_merges);

    if (t->num_added > 1U) {
        qsort(t->added, t->num_added, sizeof(*t->added), cmp_added_desc);
    }

    *out_tok = t;
    return VELRI_RC_OK;
}

static void apply_bos_eos_json(struct velri_tokenizer *t, const char *json, size_t len) {
    if (!json || len == 0U) return;
    velri_json_reader r;
    velri_json_init(&r, json, len);
    velri_json_iter it;
    if (velri_json_begin_object(&r, &it) != VELRI_OK) return;
    bool more = false;
    velri_json_str k;
    while (velri_json_next_member(&r, &it, &k, &more) == VELRI_OK && more) {
        if (velri_json_str_eq(k, "bos_token_id")) {
            velri_json_type bt = velri_json_peek(&r);
            if (bt == VELRI_JSON_NUMBER) {
                int64_t v = -1;
                if (velri_json_read_i64(&r, &v) == VELRI_OK && v >= 0 && v <= INT32_MAX) {
                    t->bos_id = (int32_t)v;
                }
            } else if (bt == VELRI_JSON_NULL) {
                if (velri_json_read_null(&r) == VELRI_OK) {
                    t->bos_id = -1;
                }
            } else {
                (void)velri_json_skip(&r);
            }
        } else if (velri_json_str_eq(k, "eos_token_id")) {
            velri_json_type et = velri_json_peek(&r);
            if (et == VELRI_JSON_NUMBER) {
                int64_t v = -1;
                if (velri_json_read_i64(&r, &v) == VELRI_OK && v >= 0 && v <= INT32_MAX) {
                    add_eos_id(t, (int32_t)v);
                }
            } else if (et == VELRI_JSON_ARRAY) {
                velri_json_iter ait;
                if (velri_json_begin_array(&r, &ait) == VELRI_OK) {
                    bool amore = false;
                    while (velri_json_next_elem(&r, &ait, &amore) == VELRI_OK && amore) {
                        int64_t v = -1;
                        if (velri_json_read_i64(&r, &v) == VELRI_OK && v >= 0 && v <= INT32_MAX) {
                            add_eos_id(t, (int32_t)v);
                        }
                    }
                }
            } else {
                (void)velri_json_skip(&r);
            }
        } else if (velri_json_str_eq(k, "chat_template") && !t->chat_template &&
                   velri_json_peek(&r) == VELRI_JSON_STRING) {
            velri_json_str cts;
            if (velri_json_read_string(&r, &cts) == VELRI_OK) {
                size_t dummy = 0U;
                (void)decode_json_alloc(cts, &t->chat_template, &dummy);
            }
        } else {
            (void)velri_json_skip(&r);
        }
    }
}

velri_rc velri_tokenizer_load_from_metadata(const velri_format_metadata *meta,
                                            velri_tokenizer **out_tok, char *err_msg,
                                            size_t err_cap) {
    if (!meta || !out_tok) return VELRI_RC_ERR_INVALID;
    *out_tok = nullptr;
    if (!meta->tokenizer_json || meta->tokenizer_len == 0U) {
        set_tok_errf(err_msg, err_cap, "vtq: container does not embed 'tokenizer' JSON");
        return VELRI_RC_ERR_NOT_FOUND;
    }
    struct velri_tokenizer *t = nullptr;
    velri_rc rc = velri_tokenizer_load_from_json(meta->tokenizer_json, meta->tokenizer_len, &t,
                                                 err_msg, err_cap);
    if (rc != VELRI_RC_OK) return rc;

    if (meta->chat_template && meta->chat_template_len > 0U) {
        t->chat_template = (char *)malloc(meta->chat_template_len + 1U);
        if (t->chat_template) {
            memcpy(t->chat_template, meta->chat_template, meta->chat_template_len);
            t->chat_template[meta->chat_template_len] = '\0';
        }
    }
    apply_bos_eos_json(t, meta->config_json, meta->config_len);
    apply_bos_eos_json(t, meta->generation_config_json, meta->generation_config_len);
    apply_bos_eos_json(t, meta->tokenizer_config_json, meta->tokenizer_config_len);

    *out_tok = t;
    return VELRI_RC_OK;
}

velri_rc velri_tokenizer_load_from_vtq(const char *vtq_path, velri_tokenizer **out_tok,
                                       char *err_msg, size_t err_cap) {
    if (err_msg && err_cap > 0U) err_msg[0] = '\0';
    if (!vtq_path || vtq_path[0] == '\0' || !out_tok) return VELRI_RC_ERR_INVALID;
    *out_tok = nullptr;

    velri_formats_register_builtin();
    const velri_format_vtable *vt = velri_format_find("vtq");
    if (!vt || !vt->read_metadata) return VELRI_RC_ERR_UNSUPPORTED;

    velri_format_reader *rd = nullptr;
    velri_rc rc = vt->open(vtq_path, &rd, err_msg, err_cap);
    if (rc != VELRI_RC_OK) return rc;

    velri_format_metadata meta;
    memset(&meta, 0, sizeof(meta));
    rc = vt->read_metadata(rd, &meta);
    if (rc == VELRI_RC_OK) {
        rc = velri_tokenizer_load_from_metadata(&meta, out_tok, err_msg, err_cap);
    }
    vt->close(rd);
    return rc;
}

void velri_tokenizer_destroy(velri_tokenizer *tok) {
    if (!tok) return;
    free(tok->pieces);
    free(tok->arena);
    free(tok->vocab_buckets);
    free(tok->merges);
    for (uint32_t i = 0U; i < tok->num_added; ++i) {
        free(tok->added[i].content);
    }
    free(tok->added);
    free(tok->chat_template);
    free(tok);
}

uint32_t velri_tokenizer_vocab_size(const velri_tokenizer *tok) {
    return tok ? tok->vocab_size : 0U;
}

int32_t velri_tokenizer_bos_id(const velri_tokenizer *tok) {
    return tok ? tok->bos_id : -1;
}

int32_t velri_tokenizer_eos_id(const velri_tokenizer *tok) {
    return (tok && tok->num_eos_ids > 0U) ? tok->eos_ids[0] : -1;
}

bool velri_tokenizer_is_eos(const velri_tokenizer *tok, int32_t token_id) {
    if (!tok || token_id < 0) return false;
    for (uint32_t i = 0U; i < tok->num_eos_ids; ++i) {
        if (tok->eos_ids[i] == token_id) return true;
    }
    return false;
}

const char *velri_tokenizer_chat_template(const velri_tokenizer *tok) {
    return tok ? tok->chat_template : nullptr;
}

/* ---- BPE Encode & Decode ---- */

typedef struct {
    int32_t id;
    int32_t prev;
    int32_t next;
    bool alive;
} bpe_node;

typedef struct {
    const struct velri_tokenizer *tok;
    int32_t *out_ids;
    size_t out_cap;
    size_t count;
    bool prepend_prefix;

    char *work_buf;
    size_t work_cap;
    bpe_node *nodes;
    size_t nodes_cap;
} encode_ctx;

static velri_rc emit_tok(encode_ctx *ec, int32_t id) {
    if (ec->out_ids && ec->count < ec->out_cap) {
        ec->out_ids[ec->count] = id;
    }
    ec->count++;
    return VELRI_RC_OK;
}

static velri_rc bpe_encode_piece(const char *piece, size_t piece_len, void *user) {
    encode_ctx *ec = (encode_ctx *)user;
    const struct velri_tokenizer *t = ec->tok;
    if (piece_len == 0U) return VELRI_RC_OK;

    /* Transform raw bytes into ByteLevel or Metaspace representation in ec->work_buf. */
    size_t worst = (piece_len + 1U) * 3U + 4U;
    if (worst > ec->work_cap) {
        char *nw = (char *)realloc(ec->work_buf, worst);
        if (!nw) return VELRI_RC_ERR_NOMEM;
        ec->work_buf = nw;
        ec->work_cap = worst;
    }

    size_t wlen = 0U;
    if (t->dec_mode == VELRI_DEC_BYTELEVEL) {
        if (ec->prepend_prefix) {
            ec->prepend_prefix = false;
            if (piece[0] != ' ') {
                char tmp[2];
                size_t tl = 0U;
                velri_tok_byte_to_utf8((uint8_t)' ', tmp, &tl);
                memcpy(ec->work_buf + wlen, tmp, tl);
                wlen += tl;
            }
        }
        for (size_t i = 0U; i < piece_len; ++i) {
            char tmp[2];
            size_t tl = 0U;
            velri_tok_byte_to_utf8((uint8_t)piece[i], tmp, &tl);
            memcpy(ec->work_buf + wlen, tmp, tl);
            wlen += tl;
        }
    } else if (t->dec_mode == VELRI_DEC_METASPACE) {
        if (ec->prepend_prefix) {
            ec->prepend_prefix = false;
            bool starts_meta = (piece[0] == ' ') ||
                               (piece_len >= 3U && (uint8_t)piece[0] == 0xE2U &&
                                (uint8_t)piece[1] == 0x96U && (uint8_t)piece[2] == 0x81U);
            if (!starts_meta) {
                ec->work_buf[wlen++] = '\xE2';
                ec->work_buf[wlen++] = '\x96';
                ec->work_buf[wlen++] = '\x81';
            }
        }
        for (size_t i = 0U; i < piece_len; ++i) {
            if (piece[i] == ' ') {
                ec->work_buf[wlen++] = '\xE2';
                ec->work_buf[wlen++] = '\x96';
                ec->work_buf[wlen++] = '\x81';
            } else {
                ec->work_buf[wlen++] = piece[i];
            }
        }
    } else {
        ec->prepend_prefix = false;
        memcpy(ec->work_buf, piece, piece_len);
        wlen = piece_len;
    }

    /* Fast path: whole transformed piece is already a single vocab entry! */
    int32_t whole = vocab_lookup(t, ec->work_buf, wlen);
    if (whole >= 0) {
        return emit_tok(ec, whole);
    }

    if (wlen > ec->nodes_cap) {
        bpe_node *nn = (bpe_node *)realloc(ec->nodes, wlen * sizeof(*ec->nodes));
        if (!nn) return VELRI_RC_ERR_NOMEM;
        ec->nodes = nn;
        ec->nodes_cap = wlen;
    }

    /* Split into initial UTF-8 symbols. */
    size_t n_syms = 0U;
    for (size_t pos = 0U; pos < wlen;) {
        size_t slen = velri_tok_utf8_char_len((uint8_t)ec->work_buf[pos]);
        if (pos + slen > wlen) slen = 1U;
        int32_t sid = vocab_lookup(t, ec->work_buf + pos, slen);
        if (sid < 0 && t->byte_fallback) {
            for (size_t b = 0U; b < slen; ++b) {
                char hex[8];
                snprintf(hex, sizeof(hex), "<0x%02X>", (unsigned)(uint8_t)ec->work_buf[pos + b]);
                int32_t bid = vocab_lookup(t, hex, 6U);
                if (bid < 0) bid = t->unk_id;
                if (bid >= 0) {
                    ec->nodes[n_syms] = (bpe_node){
                        .id = bid,
                        .prev = (int32_t)n_syms - 1,
                        .next = (int32_t)n_syms + 1,
                        .alive = true,
                    };
                    n_syms++;
                }
            }
        } else {
            if (sid < 0) sid = t->unk_id;
            if (sid >= 0) {
                ec->nodes[n_syms] = (bpe_node){
                    .id = sid,
                    .prev = (int32_t)n_syms - 1,
                    .next = (int32_t)n_syms + 1,
                    .alive = true,
                };
                n_syms++;
            }
        }
        pos += slen;
    }
    if (n_syms == 0U) return VELRI_RC_OK;
    ec->nodes[n_syms - 1U].next = -1;

    /* Run greedy lowest-rank BPE merges across active symbols. */
    while (true) {
        uint32_t best_rank = UINT32_MAX;
        int32_t best_i = -1;
        for (int32_t i = 0; i >= 0; i = ec->nodes[i].next) {
            int32_t j = ec->nodes[i].next;
            if (j < 0) break;
            uint32_t rank = 0U;
            if (merge_lookup(t, ec->nodes[i].id, ec->nodes[j].id, &rank) && rank < best_rank) {
                best_rank = rank;
                best_i = i;
            }
        }
        if (best_i < 0) break;

        int32_t j = ec->nodes[best_i].next;
        const velri_tok_piece *pa = &t->pieces[ec->nodes[best_i].id];
        const velri_tok_piece *pb = &t->pieces[ec->nodes[j].id];
        size_t mlen = (size_t)pa->len + (size_t)pb->len;
        if (mlen > ec->work_cap) {
            char *nw = (char *)realloc(ec->work_buf, mlen);
            if (!nw) return VELRI_RC_ERR_NOMEM;
            ec->work_buf = nw;
            ec->work_cap = mlen;
        }
        memcpy(ec->work_buf, t->arena + pa->offset, pa->len);
        memcpy(ec->work_buf + pa->len, t->arena + pb->offset, pb->len);
        int32_t merged_id = vocab_lookup(t, ec->work_buf, mlen);
        if (merged_id < 0) {
            /* Should not happen in a valid BPE table, avoid infinite loop. */
            break;
        }
        ec->nodes[best_i].id = merged_id;
        ec->nodes[best_i].next = ec->nodes[j].next;
        if (ec->nodes[j].next >= 0) {
            ec->nodes[ec->nodes[j].next].prev = best_i;
        }
        ec->nodes[j].alive = false;
    }

    for (int32_t i = 0; i >= 0; i = ec->nodes[i].next) {
        if (ec->nodes[i].alive) {
            emit_tok(ec, ec->nodes[i].id);
        }
    }
    return VELRI_RC_OK;
}

velri_rc velri_tokenizer_encode(const velri_tokenizer *tok, const char *text, size_t text_len,
                                bool add_bos, int32_t *out_ids, size_t out_cap, size_t *out_len) {
    if (!tok || !out_len || (text_len > 0U && !text)) {
        return VELRI_RC_ERR_INVALID;
    }
    *out_len = 0U;

    encode_ctx ec = {
        .tok = tok,
        .out_ids = out_ids,
        .out_cap = out_cap,
        .count = 0U,
        .prepend_prefix = tok->add_prefix_space,
    };

    if (add_bos && tok->bos_id >= 0) {
        emit_tok(&ec, tok->bos_id);
    }

    /* Split around added/special tokens (longest match first), pre-tokenizing normal segments. */
    size_t pos = 0U;
    velri_rc rc = VELRI_RC_OK;
    while (pos < text_len && rc == VELRI_RC_OK) {
        size_t next_hit = text_len;
        const velri_tok_added *hit_tok = nullptr;

        if (tok->num_added > 0U) {
            for (size_t p = pos; p < text_len; ++p) {
                for (uint32_t a = 0U; a < tok->num_added; ++a) {
                    const velri_tok_added *at = &tok->added[a];
                    if (p + at->len <= text_len &&
                        memcmp(text + p, at->content, at->len) == 0) {
                        next_hit = p;
                        hit_tok = at;
                        break;
                    }
                }
                if (hit_tok) break;
            }
        }

        size_t span_end = next_hit;
        if (hit_tok && hit_tok->lstrip) {
            while (span_end > pos && (text[span_end - 1U] == ' ' || text[span_end - 1U] == '\t' ||
                                      text[span_end - 1U] == '\n' || text[span_end - 1U] == '\r')) {
                span_end--;
            }
        }
        if (span_end > pos) {
            rc = velri_pretok_split(tok->pretok_mode, text + pos, span_end - pos,
                                    bpe_encode_piece, &ec);
        }
        if (rc == VELRI_RC_OK && hit_tok) {
            emit_tok(&ec, hit_tok->id);
            pos = next_hit + hit_tok->len;
            if (hit_tok->rstrip) {
                while (pos < text_len && (text[pos] == ' ' || text[pos] == '\t' ||
                                          text[pos] == '\n' || text[pos] == '\r')) {
                    pos++;
                }
            }
        } else {
            pos = text_len;
        }
    }

    free(ec.work_buf);
    free(ec.nodes);
    if (rc != VELRI_RC_OK) return rc;

    *out_len = ec.count;
    if (out_ids && ec.count > out_cap) {
        return VELRI_RC_ERR_OVERFLOW;
    }
    return VELRI_RC_OK;
}

static uint8_t parse_hex_byte(const char *p) {
    uint8_t hi = (uint8_t)((p[0] >= 'a') ? (p[0] - 'a' + 10)
                         : (p[0] >= 'A') ? (p[0] - 'A' + 10)
                                         : (p[0] - '0'));
    uint8_t lo = (uint8_t)((p[1] >= 'a') ? (p[1] - 'a' + 10)
                         : (p[1] >= 'A') ? (p[1] - 'A' + 10)
                                         : (p[1] - '0'));
    return (uint8_t)((hi << 4U) | lo);
}

static bool is_hex_digit(char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

velri_rc velri_tokenizer_decode(const velri_tokenizer *tok, const int32_t *ids, size_t num_ids,
                                bool skip_special, char *out_text, size_t out_cap,
                                size_t *out_len) {
    if (!tok || !out_len || (num_ids > 0U && !ids)) {
        return VELRI_RC_ERR_INVALID;
    }
    size_t needed = 0U;

    for (size_t i = 0U; i < num_ids; ++i) {
        int32_t tid = ids[i];
        if (tid < 0 || (uint32_t)tid >= tok->vocab_cap || !tok->pieces[tid].valid) {
            return VELRI_RC_ERR_INVALID;
        }
        const velri_tok_piece *p = &tok->pieces[tid];
        if (skip_special && p->is_special) continue;
        const char *s = tok->arena + p->offset;
        size_t slen = p->len;

        if (p->is_added || tok->dec_mode == VELRI_DEC_RAW) {
            if (out_text && needed < out_cap) {
                size_t avail = out_cap - needed;
                size_t cp = slen < avail ? slen : avail;
                if (cp > 0U) memcpy(out_text + needed, s, cp);
            }
            needed += slen;
            continue;
        }

        if (tok->dec_mode == VELRI_DEC_BYTELEVEL) {
            for (size_t pos = 0U; pos < slen;) {
                size_t step = 0U;
                uint8_t b = 0U;
                if (velri_tok_utf8_to_byte(s + pos, slen - pos, &step, &b)) {
                    if (out_text && needed < out_cap) {
                        out_text[needed] = (char)b;
                    }
                    needed++;
                    pos += step;
                } else {
                    if (out_text && needed < out_cap) {
                        out_text[needed] = s[pos];
                    }
                    needed++;
                    pos++;
                }
            }
        } else if (tok->dec_mode == VELRI_DEC_METASPACE) {
            if (slen == 6U && memcmp(s, "<0x", 3U) == 0 && s[5] == '>' &&
                is_hex_digit(s[3]) && is_hex_digit(s[4])) {
                uint8_t b = parse_hex_byte(s + 3U);
                if (out_text && needed < out_cap) out_text[needed] = (char)b;
                needed++;
            } else {
                for (size_t pos = 0U; pos < slen;) {
                    if (pos + 3U <= slen && (uint8_t)s[pos] == 0xE2U &&
                        (uint8_t)s[pos + 1U] == 0x96U && (uint8_t)s[pos + 2U] == 0x81U) {
                        if (out_text && needed < out_cap) out_text[needed] = ' ';
                        needed++;
                        pos += 3U;
                    } else {
                        if (out_text && needed < out_cap) out_text[needed] = s[pos];
                        needed++;
                        pos++;
                    }
                }
            }
        }
    }

    *out_len = needed;
    if (out_text) {
        if (needed >= out_cap) {
            if (out_cap > 0U) out_text[out_cap - 1U] = '\0';
            return VELRI_RC_ERR_OVERFLOW;
        }
        out_text[needed] = '\0';
    }
    return VELRI_RC_OK;
}
