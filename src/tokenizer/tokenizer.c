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
                         uint32_t *out_rank, int32_t *out_merged_id) {
    if (!t->merges || t->merges_cap == 0U || left < 0 || right < 0) return false;
    uint64_t pair = ((uint64_t)(uint32_t)left << 32U) | (uint32_t)right;
    uint32_t mask = t->merges_cap - 1U;
    uint32_t slot = (uint32_t)(hash_pair_u64(pair) & mask);
    while (t->merges[slot].merged_id_plus1 != 0U) {
        if (t->merges[slot].pair == pair) {
            *out_rank = t->merges[slot].rank;
            *out_merged_id = (int32_t)(t->merges[slot].merged_id_plus1 - 1U);
            return true;
        }
        slot = (slot + 1U) & mask;
    }
    return false;
}

static void merge_insert(struct velri_tokenizer *t, int32_t left, int32_t right, uint32_t rank,
                         int32_t merged_id) {
    if (!t->merges || t->merges_cap == 0U || left < 0 || right < 0 || merged_id < 0) return;
    uint64_t pair = ((uint64_t)(uint32_t)left << 32U) | (uint32_t)right;
    uint32_t mask = t->merges_cap - 1U;
    uint32_t slot = (uint32_t)(hash_pair_u64(pair) & mask);
    while (t->merges[slot].merged_id_plus1 != 0U) {
        if (t->merges[slot].pair == pair) return;
        slot = (slot + 1U) & mask;
    }
    t->merges[slot] = (velri_tok_merge_slot){
        .pair = pair,
        .rank = rank,
        .merged_id_plus1 = (uint32_t)merged_id + 1U,
    };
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

static velri_rc decode_json_reuse(velri_json_str s, char **buf, size_t *cap, size_t *out_len) {
    size_t need = s.len + 1U;
    if (need > *cap) {
        size_t nc = *cap ? *cap * 2U : 256U;
        while (nc < need) {
            if (nc > SIZE_MAX / 2U) return VELRI_RC_ERR_OVERFLOW;
            nc *= 2U;
        }
        char *nb = (char *)realloc(*buf, nc);
        if (!nb) return VELRI_RC_ERR_NOMEM;
        *buf = nb;
        *cap = nc;
    }
    size_t dec = 0U;
    if (velri_json_str_decode(s, *buf, *cap, &dec) != VELRI_OK) {
        return VELRI_RC_ERR_INVALID;
    }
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
    uint32_t a_off;
    uint32_t a_len;
    uint32_t b_off;
    uint32_t b_len;
} raw_merge_pair;

typedef struct {
    raw_merge_pair *pairs;
    size_t n_pairs;
    size_t cap_pairs;
    char *arena;
    size_t arena_len;
    size_t arena_cap;
    char *unk_token;
    size_t unk_len;
} raw_merge_store;

static void raw_merge_store_free(raw_merge_store *ms) {
    if (!ms) return;
    free(ms->pairs);
    free(ms->arena);
    free(ms->unk_token);
    memset(ms, 0, sizeof(*ms));
}

static velri_rc raw_merge_arena_append(raw_merge_store *ms, const char *s, size_t len,
                                       uint32_t *out_off) {
    if (len > UINT32_MAX || ms->arena_len > (size_t)UINT32_MAX - len) {
        return VELRI_RC_ERR_OVERFLOW;
    }
    size_t need = ms->arena_len + len;
    if (need > ms->arena_cap) {
        size_t nc = ms->arena_cap ? ms->arena_cap * 2U : 16384U;
        while (nc < need) {
            if (nc > SIZE_MAX / 2U) return VELRI_RC_ERR_OVERFLOW;
            nc *= 2U;
        }
        char *na = (char *)realloc(ms->arena, nc);
        if (!na) return VELRI_RC_ERR_NOMEM;
        ms->arena = na;
        ms->arena_cap = nc;
    }
    uint32_t off = (uint32_t)ms->arena_len;
    if (len > 0U) memcpy(ms->arena + off, s, len);
    ms->arena_len = need;
    *out_off = off;
    return VELRI_RC_OK;
}

static velri_rc parse_tokenizer_model(velri_json_reader *r, struct velri_tokenizer *t,
                                      raw_merge_store *ms, char *err_msg, size_t err_cap) {
    velri_json_iter it;
    if (velri_json_begin_object(r, &it) != VELRI_OK) {
        set_tok_errf(err_msg, err_cap, "tokenizer.model: %s", r->err_msg);
        return VELRI_RC_ERR_INVALID;
    }
    char *scratch = nullptr;
    size_t scratch_cap = 0U;
    char *scratch_b = nullptr;
    size_t scratch_b_cap = 0U;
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
        } else if (velri_json_str_eq(k, "unk_token")) {
            velri_json_type ut = velri_json_peek(r);
            if (ut == VELRI_JSON_STRING) {
                velri_json_str us;
                if (velri_json_read_string(r, &us) != VELRI_OK) {
                    fail_rc = VELRI_RC_ERR_INVALID;
                    goto fail;
                }
                free(ms->unk_token);
                ms->unk_token = nullptr;
                ms->unk_len = 0U;
                velri_rc rc = decode_json_alloc(us, &ms->unk_token, &ms->unk_len);
                if (rc != VELRI_RC_OK) {
                    fail_rc = rc;
                    goto fail;
                }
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
                size_t plen = 0U;
                velri_rc rc = decode_json_reuse(vk, &scratch, &scratch_cap, &plen);
                if (rc != VELRI_RC_OK) {
                    fail_rc = rc;
                    goto fail;
                }
                rc = add_piece(t, (int32_t)vid, scratch, plen, false, false);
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
                const char *aptr = nullptr;
                const char *bptr = nullptr;
                size_t alen = 0U, blen = 0U;
                velri_json_type mt = velri_json_peek(r);
                if (mt == VELRI_JSON_STRING) {
                    velri_json_str mstr;
                    if (velri_json_read_string(r, &mstr) != VELRI_OK) {
                        fail_rc = VELRI_RC_ERR_INVALID;
                        goto fail;
                    }
                    size_t flen = 0U;
                    velri_rc rc = decode_json_reuse(mstr, &scratch, &scratch_cap, &flen);
                    if (rc != VELRI_RC_OK) {
                        fail_rc = rc;
                        goto fail;
                    }
                    const char *sp = (const char *)memchr(scratch, ' ', flen);
                    if (!sp) {
                        continue;
                    }
                    aptr = scratch;
                    alen = (size_t)(sp - scratch);
                    bptr = sp + 1U;
                    blen = flen - alen - 1U;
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
                    velri_rc rc = decode_json_reuse(sa, &scratch, &scratch_cap, &alen);
                    if (rc == VELRI_RC_OK) {
                        rc = decode_json_reuse(sb, &scratch_b, &scratch_b_cap, &blen);
                    }
                    if (rc != VELRI_RC_OK) {
                        fail_rc = rc;
                        goto fail;
                    }
                    aptr = scratch;
                    bptr = scratch_b;
                } else {
                    fail_rc = VELRI_RC_ERR_INVALID;
                    goto fail;
                }

                uint32_t a_off = 0U, b_off = 0U;
                velri_rc arc = raw_merge_arena_append(ms, aptr, alen, &a_off);
                if (arc == VELRI_RC_OK) {
                    arc = raw_merge_arena_append(ms, bptr, blen, &b_off);
                }
                if (arc != VELRI_RC_OK) {
                    fail_rc = arc;
                    goto fail;
                }
                if (ms->n_pairs == ms->cap_pairs) {
                    size_t nc = ms->cap_pairs ? ms->cap_pairs * 2U : 4096U;
                    raw_merge_pair *np =
                        (raw_merge_pair *)realloc(ms->pairs, nc * sizeof(*ms->pairs));
                    if (!np) {
                        fail_rc = VELRI_RC_ERR_NOMEM;
                        goto fail;
                    }
                    ms->pairs = np;
                    ms->cap_pairs = nc;
                }
                ms->pairs[ms->n_pairs++] = (raw_merge_pair){
                    .a_off = a_off,
                    .a_len = (uint32_t)alen,
                    .b_off = b_off,
                    .b_len = (uint32_t)blen,
                };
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
    free(scratch);
    free(scratch_b);
    return VELRI_RC_OK;

fail:
    free(scratch);
    free(scratch_b);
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

static void set_metaspace_repl(struct velri_tokenizer *t, const char *s, size_t len) {
    if (!t || !s || len == 0U || len >= sizeof(t->metaspace_repl)) {
        return;
    }
    memcpy(t->metaspace_repl, s, len);
    t->metaspace_repl[len] = '\0';
    t->metaspace_repl_len = len;
}

static void add_explicit_eos_id(struct velri_tokenizer *t, int32_t id) {
    if (!t || id < 0) return;
    if (!t->eos_from_explicit) {
        t->num_eos_ids = 0U;
        t->eos_from_explicit = true;
    }
    add_eos_id(t, id);
}

typedef struct {
    bool saw_replace_space;
    bool saw_prepend;
    char repl[16];
    size_t repl_len;
} norm_parse_info;

static velri_rc parse_normalizer_node(velri_json_reader *r, norm_parse_info *info, uint32_t depth) {
    if (depth > 8U || velri_json_peek(r) != VELRI_JSON_OBJECT) {
        return (velri_json_skip(r) == VELRI_OK) ? VELRI_RC_OK : VELRI_RC_ERR_INVALID;
    }
    velri_json_iter it;
    if (velri_json_begin_object(r, &it) != VELRI_OK) return VELRI_RC_ERR_INVALID;
    char typ[64] = {0};
    char pat_str[16] = {0};
    size_t pat_len = 0U;
    char content[16] = {0};
    size_t content_len = 0U;
    char prepend[16] = {0};
    size_t prepend_len = 0U;
    bool more = false;
    velri_json_str k;
    velri_status st;
    while ((st = velri_json_next_member(r, &it, &k, &more)) == VELRI_OK && more) {
        if (velri_json_str_eq(k, "type") && velri_json_peek(r) == VELRI_JSON_STRING) {
            size_t tlen = 0U;
            if (velri_json_read_string_buf(r, typ, sizeof(typ), &tlen) != VELRI_OK) {
                return VELRI_RC_ERR_INVALID;
            }
        } else if (velri_json_str_eq(k, "pattern") && velri_json_peek(r) == VELRI_JSON_OBJECT) {
            velri_json_iter pit;
            if (velri_json_begin_object(r, &pit) != VELRI_OK) return VELRI_RC_ERR_INVALID;
            bool pmore = false;
            velri_json_str pk;
            while ((st = velri_json_next_member(r, &pit, &pk, &pmore)) == VELRI_OK && pmore) {
                if (velri_json_str_eq(pk, "String") && velri_json_peek(r) == VELRI_JSON_STRING) {
                    if (velri_json_read_string_buf(r, pat_str, sizeof(pat_str), &pat_len) !=
                        VELRI_OK) {
                        return VELRI_RC_ERR_INVALID;
                    }
                } else if (velri_json_skip(r) != VELRI_OK) {
                    return VELRI_RC_ERR_INVALID;
                }
            }
            if (st != VELRI_OK) return VELRI_RC_ERR_INVALID;
        } else if (velri_json_str_eq(k, "content") && velri_json_peek(r) == VELRI_JSON_STRING) {
            if (velri_json_read_string_buf(r, content, sizeof(content), &content_len) != VELRI_OK) {
                return VELRI_RC_ERR_INVALID;
            }
        } else if (velri_json_str_eq(k, "prepend") && velri_json_peek(r) == VELRI_JSON_STRING) {
            if (velri_json_read_string_buf(r, prepend, sizeof(prepend), &prepend_len) != VELRI_OK) {
                return VELRI_RC_ERR_INVALID;
            }
        } else if (velri_json_str_eq(k, "normalizers") && velri_json_peek(r) == VELRI_JSON_ARRAY) {
            velri_json_iter ait;
            if (velri_json_begin_array(r, &ait) != VELRI_OK) return VELRI_RC_ERR_INVALID;
            bool amore = false;
            while ((st = velri_json_next_elem(r, &ait, &amore)) == VELRI_OK && amore) {
                velri_rc rc = parse_normalizer_node(r, info, depth + 1U);
                if (rc != VELRI_RC_OK) return rc;
            }
            if (st != VELRI_OK) return VELRI_RC_ERR_INVALID;
        } else if (velri_json_skip(r) != VELRI_OK) {
            return VELRI_RC_ERR_INVALID;
        }
    }
    if (st != VELRI_OK) return VELRI_RC_ERR_INVALID;

    if (strcmp(typ, "Replace") == 0 && pat_len == 1U && pat_str[0] == ' ' && content_len > 0U &&
        content_len < sizeof(info->repl)) {
        info->saw_replace_space = true;
        memcpy(info->repl, content, content_len + 1U);
        info->repl_len = content_len;
    } else if (strcmp(typ, "Prepend") == 0 && prepend_len > 0U && prepend_len < sizeof(info->repl)) {
        info->saw_prepend = true;
        if (info->repl_len == 0U && !(prepend_len == 1U && prepend[0] == ' ')) {
            memcpy(info->repl, prepend, prepend_len + 1U);
            info->repl_len = prepend_len;
        }
    }
    return VELRI_RC_OK;
}

typedef struct {
    bool saw_null;
    bool saw_bytelevel;
    bool saw_metaspace;
    bool saw_individual_digits;
    velri_pretok_mode regex_mode;
    bool saw_add_prefix_space;
    bool add_prefix_space_val;
    bool saw_prepend_never;
    char repl[16];
    size_t repl_len;
} pretok_parse_info;

static velri_pretok_mode classify_pretok_regex(const char *pat) {
    if (!pat || !pat[0]) return VELRI_PRETOK_NONE;
    if (strstr(pat, "\\p{Lu}") != nullptr && strstr(pat, "\\p{Ll}") != nullptr) {
        return VELRI_PRETOK_O200K;
    }
    if (strstr(pat, "\\p{N}{1,3}") != nullptr) {
        return VELRI_PRETOK_LLAMA3;
    }
    if (strstr(pat, "(?i:") != nullptr) {
        /* Qwen2 / Qwen2.5 / Qwen3 uses (?i:'s|...) with single-digit \p{N} (no {1,3}). */
        if (strstr(pat, "\\p{N}+") == nullptr && strstr(pat, "\\p{N}") != nullptr) {
            return VELRI_PRETOK_QWEN2;
        }
        return VELRI_PRETOK_LLAMA3;
    }
    if (strstr(pat, "\\p{N}+") == nullptr && strstr(pat, "\\p{N}") != nullptr) {
        return VELRI_PRETOK_DEEPSEEK;
    }
    return VELRI_PRETOK_GPT2;
}

static velri_rc parse_pretok_node(velri_json_reader *r, pretok_parse_info *info, uint32_t depth) {
    if (depth > 8U) {
        return (velri_json_skip(r) == VELRI_OK) ? VELRI_RC_OK : VELRI_RC_ERR_INVALID;
    }
    velri_json_type root_t = velri_json_peek(r);
    if (root_t == VELRI_JSON_NULL) {
        if (depth == 0U) info->saw_null = true;
        return (velri_json_read_null(r) == VELRI_OK) ? VELRI_RC_OK : VELRI_RC_ERR_INVALID;
    }
    if (root_t != VELRI_JSON_OBJECT) {
        return (velri_json_skip(r) == VELRI_OK) ? VELRI_RC_OK : VELRI_RC_ERR_INVALID;
    }
    velri_json_iter it;
    if (velri_json_begin_object(r, &it) != VELRI_OK) return VELRI_RC_ERR_INVALID;
    char typ[64] = {0};
    char repl_buf[16] = {0};
    size_t repl_len = 0U;
    bool local_aps_set = false, local_aps_val = false;
    bool local_prepend_never = false;
    bool local_indiv_digits = false;
    bool more = false;
    velri_json_str k;
    velri_status st;
    while ((st = velri_json_next_member(r, &it, &k, &more)) == VELRI_OK && more) {
        if (velri_json_str_eq(k, "type") && velri_json_peek(r) == VELRI_JSON_STRING) {
            size_t tlen = 0U;
            if (velri_json_read_string_buf(r, typ, sizeof(typ), &tlen) != VELRI_OK) {
                return VELRI_RC_ERR_INVALID;
            }
        } else if (velri_json_str_eq(k, "add_prefix_space") &&
                   velri_json_peek(r) == VELRI_JSON_BOOL) {
            if (velri_json_read_bool(r, &local_aps_val) != VELRI_OK) return VELRI_RC_ERR_INVALID;
            local_aps_set = true;
        } else if (velri_json_str_eq(k, "individual_digits") &&
                   velri_json_peek(r) == VELRI_JSON_BOOL) {
            if (velri_json_read_bool(r, &local_indiv_digits) != VELRI_OK) {
                return VELRI_RC_ERR_INVALID;
            }
        } else if (velri_json_str_eq(k, "replacement") &&
                   velri_json_peek(r) == VELRI_JSON_STRING) {
            if (velri_json_read_string_buf(r, repl_buf, sizeof(repl_buf), &repl_len) != VELRI_OK) {
                return VELRI_RC_ERR_INVALID;
            }
        } else if (velri_json_str_eq(k, "prepend_scheme") &&
                   velri_json_peek(r) == VELRI_JSON_STRING) {
            char ps[32] = {0};
            size_t pslen = 0U;
            if (velri_json_read_string_buf(r, ps, sizeof(ps), &pslen) != VELRI_OK) {
                return VELRI_RC_ERR_INVALID;
            }
            if (strcmp(ps, "never") == 0) {
                local_prepend_never = true;
            }
        } else if (velri_json_str_eq(k, "pattern") && velri_json_peek(r) == VELRI_JSON_OBJECT) {
            velri_json_iter pit;
            if (velri_json_begin_object(r, &pit) != VELRI_OK) return VELRI_RC_ERR_INVALID;
            bool pmore = false;
            velri_json_str pk;
            while ((st = velri_json_next_member(r, &pit, &pk, &pmore)) == VELRI_OK && pmore) {
                if (velri_json_str_eq(pk, "Regex") && velri_json_peek(r) == VELRI_JSON_STRING) {
                    velri_json_str rs;
                    if (velri_json_read_string(r, &rs) != VELRI_OK) return VELRI_RC_ERR_INVALID;
                    char *rbuf = nullptr;
                    size_t rlen = 0U;
                    velri_rc rc = decode_json_alloc(rs, &rbuf, &rlen);
                    if (rc != VELRI_RC_OK) return rc;
                    velri_pretok_mode rm = classify_pretok_regex(rbuf);
                    if (rm != VELRI_PRETOK_NONE &&
                        (info->regex_mode == VELRI_PRETOK_NONE ||
                         info->regex_mode == VELRI_PRETOK_GPT2)) {
                        info->regex_mode = rm;
                    }
                    free(rbuf);
                } else if (velri_json_skip(r) != VELRI_OK) {
                    return VELRI_RC_ERR_INVALID;
                }
            }
            if (st != VELRI_OK) return VELRI_RC_ERR_INVALID;
        } else if (velri_json_str_eq(k, "pretokenizers") &&
                   velri_json_peek(r) == VELRI_JSON_ARRAY) {
            velri_json_iter ait;
            if (velri_json_begin_array(r, &ait) != VELRI_OK) return VELRI_RC_ERR_INVALID;
            bool amore = false;
            while ((st = velri_json_next_elem(r, &ait, &amore)) == VELRI_OK && amore) {
                velri_rc rc = parse_pretok_node(r, info, depth + 1U);
                if (rc != VELRI_RC_OK) return rc;
            }
            if (st != VELRI_OK) return VELRI_RC_ERR_INVALID;
        } else if (velri_json_skip(r) != VELRI_OK) {
            return VELRI_RC_ERR_INVALID;
        }
    }
    if (st != VELRI_OK) return VELRI_RC_ERR_INVALID;

    if (strcmp(typ, "ByteLevel") == 0) {
        info->saw_bytelevel = true;
        if (local_aps_set) {
            info->saw_add_prefix_space = true;
            info->add_prefix_space_val = local_aps_val;
        }
    } else if (strcmp(typ, "Metaspace") == 0) {
        info->saw_metaspace = true;
        if (repl_len > 0U && repl_len < sizeof(info->repl)) {
            memcpy(info->repl, repl_buf, repl_len + 1U);
            info->repl_len = repl_len;
        }
        if (local_aps_set) {
            info->saw_add_prefix_space = true;
            info->add_prefix_space_val = local_aps_val;
        }
        if (local_prepend_never) {
            info->saw_prepend_never = true;
        }
    } else if (strcmp(typ, "Digits") == 0 && local_indiv_digits) {
        info->saw_individual_digits = true;
    }
    return VELRI_RC_OK;
}

typedef struct {
    bool saw_bytelevel;
    bool saw_metaspace;
    bool saw_replace_to_space;
    bool saw_byte_fallback;
    bool saw_strip_leading_space;
    bool saw_meta_no_strip;
    char repl[16];
    size_t repl_len;
} dec_parse_info;

static velri_rc parse_decoder_node(velri_json_reader *r, dec_parse_info *info, uint32_t depth) {
    if (depth > 8U) {
        return (velri_json_skip(r) == VELRI_OK) ? VELRI_RC_OK : VELRI_RC_ERR_INVALID;
    }
    if (velri_json_peek(r) != VELRI_JSON_OBJECT) {
        return (velri_json_skip(r) == VELRI_OK) ? VELRI_RC_OK : VELRI_RC_ERR_INVALID;
    }
    velri_json_iter it;
    if (velri_json_begin_object(r, &it) != VELRI_OK) return VELRI_RC_ERR_INVALID;
    char typ[64] = {0};
    char strip_content[16] = {0};
    size_t content_len = 0U;
    char pat_str[16] = {0};
    size_t pat_len = 0U;
    char repl_buf[16] = {0};
    size_t repl_len = 0U;
    int64_t strip_start = 0;
    bool local_aps_set = false, local_aps_val = true;
    bool local_prepend_never = false;
    bool more = false;
    velri_json_str k;
    velri_status st;
    while ((st = velri_json_next_member(r, &it, &k, &more)) == VELRI_OK && more) {
        if (velri_json_str_eq(k, "type") && velri_json_peek(r) == VELRI_JSON_STRING) {
            size_t tlen = 0U;
            if (velri_json_read_string_buf(r, typ, sizeof(typ), &tlen) != VELRI_OK) {
                return VELRI_RC_ERR_INVALID;
            }
        } else if (velri_json_str_eq(k, "add_prefix_space") &&
                   velri_json_peek(r) == VELRI_JSON_BOOL) {
            if (velri_json_read_bool(r, &local_aps_val) != VELRI_OK) return VELRI_RC_ERR_INVALID;
            local_aps_set = true;
        } else if (velri_json_str_eq(k, "replacement") &&
                   velri_json_peek(r) == VELRI_JSON_STRING) {
            if (velri_json_read_string_buf(r, repl_buf, sizeof(repl_buf), &repl_len) != VELRI_OK) {
                return VELRI_RC_ERR_INVALID;
            }
        } else if (velri_json_str_eq(k, "pattern") && velri_json_peek(r) == VELRI_JSON_OBJECT) {
            velri_json_iter pit;
            if (velri_json_begin_object(r, &pit) != VELRI_OK) return VELRI_RC_ERR_INVALID;
            bool pmore = false;
            velri_json_str pk;
            while ((st = velri_json_next_member(r, &pit, &pk, &pmore)) == VELRI_OK && pmore) {
                if (velri_json_str_eq(pk, "String") && velri_json_peek(r) == VELRI_JSON_STRING) {
                    if (velri_json_read_string_buf(r, pat_str, sizeof(pat_str), &pat_len) !=
                        VELRI_OK) {
                        return VELRI_RC_ERR_INVALID;
                    }
                } else if (velri_json_skip(r) != VELRI_OK) {
                    return VELRI_RC_ERR_INVALID;
                }
            }
            if (st != VELRI_OK) return VELRI_RC_ERR_INVALID;
        } else if (velri_json_str_eq(k, "prepend_scheme") &&
                   velri_json_peek(r) == VELRI_JSON_STRING) {
            char ps[32] = {0};
            size_t pslen = 0U;
            if (velri_json_read_string_buf(r, ps, sizeof(ps), &pslen) != VELRI_OK) {
                return VELRI_RC_ERR_INVALID;
            }
            if (strcmp(ps, "never") == 0) local_prepend_never = true;
        } else if (velri_json_str_eq(k, "content") && velri_json_peek(r) == VELRI_JSON_STRING) {
            if (velri_json_read_string_buf(r, strip_content, sizeof(strip_content), &content_len) !=
                VELRI_OK) {
                return VELRI_RC_ERR_INVALID;
            }
        } else if (velri_json_str_eq(k, "start") && velri_json_peek(r) == VELRI_JSON_NUMBER) {
            if (velri_json_read_i64(r, &strip_start) != VELRI_OK) return VELRI_RC_ERR_INVALID;
        } else if (velri_json_str_eq(k, "decoders") && velri_json_peek(r) == VELRI_JSON_ARRAY) {
            velri_json_iter ait;
            if (velri_json_begin_array(r, &ait) != VELRI_OK) return VELRI_RC_ERR_INVALID;
            bool amore = false;
            while ((st = velri_json_next_elem(r, &ait, &amore)) == VELRI_OK && amore) {
                velri_rc rc = parse_decoder_node(r, info, depth + 1U);
                if (rc != VELRI_RC_OK) return rc;
            }
            if (st != VELRI_OK) return VELRI_RC_ERR_INVALID;
        } else if (velri_json_skip(r) != VELRI_OK) {
            return VELRI_RC_ERR_INVALID;
        }
    }
    if (st != VELRI_OK) return VELRI_RC_ERR_INVALID;

    if (strcmp(typ, "ByteLevel") == 0) {
        info->saw_bytelevel = true;
    } else if (strcmp(typ, "Metaspace") == 0) {
        info->saw_metaspace = true;
        if (repl_len > 0U && repl_len < sizeof(info->repl)) {
            memcpy(info->repl, repl_buf, repl_len + 1U);
            info->repl_len = repl_len;
        }
        if (local_prepend_never || (local_aps_set && !local_aps_val)) {
            info->saw_meta_no_strip = true;
        }
    } else if (strcmp(typ, "Replace") == 0 && pat_len > 0U && content_len == 1U &&
               strip_content[0] == ' ' && pat_len < sizeof(info->repl)) {
        info->saw_replace_to_space = true;
        memcpy(info->repl, pat_str, pat_len + 1U);
        info->repl_len = pat_len;
    } else if (strcmp(typ, "ByteFallback") == 0) {
        info->saw_byte_fallback = true;
    } else if (strcmp(typ, "Strip") == 0 && strcmp(strip_content, " ") == 0 && strip_start > 0) {
        info->saw_strip_leading_space = true;
    }
    return VELRI_RC_OK;
}

static void reconcile_tok_modes(struct velri_tokenizer *t, const norm_parse_info *norm,
                                const pretok_parse_info *pretok, const dec_parse_info *dec) {
    /* 1. Apply custom metaspace replacement character when explicitly declared. */
    if (pretok->repl_len > 0U) {
        set_metaspace_repl(t, pretok->repl, pretok->repl_len);
    } else if (norm->repl_len > 0U) {
        set_metaspace_repl(t, norm->repl, norm->repl_len);
    } else if (dec->repl_len > 0U) {
        set_metaspace_repl(t, dec->repl, dec->repl_len);
    }
    if (dec->saw_byte_fallback) {
        t->byte_fallback = true;
    }
    if (pretok->saw_individual_digits) {
        t->split_digits_individual = true;
    }

    /* 2. Reconcile pre_tokenizer + normalizer + decoder cleanly (no premature GPT2 default!). */
    if (pretok->saw_bytelevel || dec->saw_bytelevel) {
        t->dec_mode = VELRI_DEC_BYTELEVEL;
        t->pretok_mode = (pretok->regex_mode != VELRI_PRETOK_NONE) ? pretok->regex_mode
                                                                   : VELRI_PRETOK_GPT2;
        t->add_prefix_space =
            pretok->saw_add_prefix_space ? pretok->add_prefix_space_val : false;
        t->dec_strip_prefix = false;
    } else if (pretok->saw_metaspace || norm->saw_replace_space || dec->saw_metaspace ||
               dec->saw_replace_to_space) {
        t->pretok_mode = (pretok->regex_mode != VELRI_PRETOK_NONE) ? pretok->regex_mode
                                                                   : VELRI_PRETOK_METASPACE;
        t->dec_mode = VELRI_DEC_METASPACE;
        if (pretok->saw_metaspace) {
            bool disabled = pretok->saw_prepend_never ||
                            (pretok->saw_add_prefix_space && !pretok->add_prefix_space_val);
            t->add_prefix_space = !disabled;
            t->dec_strip_prefix = !disabled;
        } else {
            /* SentencePiece style (pre_tokenizer: null + normalizer Replace/Prepend + decoder). */
            t->add_prefix_space = norm->saw_prepend;
            t->dec_strip_prefix = dec->saw_strip_leading_space || norm->saw_prepend;
        }
        if (dec->saw_meta_no_strip) {
            t->dec_strip_prefix = false;
        } else if (dec->saw_strip_leading_space) {
            t->dec_strip_prefix = true;
        }
    } else if (pretok->regex_mode != VELRI_PRETOK_NONE) {
        t->pretok_mode = pretok->regex_mode;
        t->dec_mode = VELRI_DEC_RAW;
    } else if (!pretok->saw_null) {
        /* Backward-compatible fallback for minimal GPT-2 JSONs that omit pre_tokenizer & decoder. */
        t->pretok_mode = VELRI_PRETOK_GPT2;
        t->dec_mode = VELRI_DEC_BYTELEVEL;
    }
}

static int cmp_added_desc(const void *pa, const void *pb) {
    const velri_tok_added *a = (const velri_tok_added *)pa;
    const velri_tok_added *b = (const velri_tok_added *)pb;
    if (b->len > a->len) return 1;
    if (b->len < a->len) return -1;
    return 0;
}

static velri_rc build_added_index(struct velri_tokenizer *t) {
    for (uint32_t b = 0U; b < 256U; ++b) {
        t->added_head[b] = UINT32_MAX;
    }
    free(t->added_next);
    t->added_next = nullptr;
    if (t->num_added == 0U) return VELRI_RC_OK;
    if (t->num_added > 1U) {
        qsort(t->added, t->num_added, sizeof(*t->added), cmp_added_desc);
    }
    t->added_next = (uint32_t *)malloc((size_t)t->num_added * sizeof(uint32_t));
    if (!t->added_next) return VELRI_RC_ERR_NOMEM;
    /* Insert back-to-front so each bucket preserves descending-length order. */
    for (uint32_t i = t->num_added; i > 0U; --i) {
        uint32_t idx = i - 1U;
        if (t->added[idx].len == 0U) {
            t->added_next[idx] = UINT32_MAX;
            continue;
        }
        uint8_t lead = (uint8_t)t->added[idx].content[0];
        t->added_next[idx] = t->added_head[lead];
        t->added_head[lead] = idx;
    }
    return VELRI_RC_OK;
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
    t->pretok_mode = VELRI_PRETOK_NONE;
    t->dec_mode = VELRI_DEC_RAW;
    memcpy(t->metaspace_repl, "\xE2\x96\x81", 4U);
    t->metaspace_repl_len = 3U;
    for (uint32_t b = 0U; b < 256U; ++b) t->added_head[b] = UINT32_MAX;

    velri_json_reader r;
    velri_json_init(&r, json, json_len);
    velri_json_iter it;
    if (velri_json_begin_object(&r, &it) != VELRI_OK) {
        set_tok_errf(err_msg, err_cap, "tokenizer: %s", r.err_msg);
        velri_tokenizer_destroy(t);
        return VELRI_RC_ERR_INVALID;
    }

    raw_merge_store ms;
    memset(&ms, 0, sizeof(ms));
    norm_parse_info norm_info;
    memset(&norm_info, 0, sizeof(norm_info));
    pretok_parse_info pretok_info;
    memset(&pretok_info, 0, sizeof(pretok_info));
    dec_parse_info dec_info;
    memset(&dec_info, 0, sizeof(dec_info));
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
                rc = parse_tokenizer_model(&r, t, &ms, err_msg, err_cap);
            }
        } else if (velri_json_str_eq(k, "added_tokens")) {
            if (velri_json_peek(&r) == VELRI_JSON_ARRAY) {
                rc = parse_added_tokens(&r, t);
            } else if (velri_json_skip(&r) != VELRI_OK) {
                rc = VELRI_RC_ERR_INVALID;
            }
        } else if (velri_json_str_eq(k, "normalizer")) {
            rc = parse_normalizer_node(&r, &norm_info, 0U);
        } else if (velri_json_str_eq(k, "pre_tokenizer")) {
            rc = parse_pretok_node(&r, &pretok_info, 0U);
        } else if (velri_json_str_eq(k, "decoder")) {
            rc = parse_decoder_node(&r, &dec_info, 0U);
        } else if (velri_json_skip(&r) != VELRI_OK) {
            rc = VELRI_RC_ERR_INVALID;
        }
        if (rc != VELRI_RC_OK) {
            raw_merge_store_free(&ms);
            velri_tokenizer_destroy(t);
            return rc;
        }
    }
    if (st != VELRI_OK || velri_json_finish(&r) != VELRI_OK || !seen_model || t->vocab_count == 0U) {
        set_tok_errf(err_msg, err_cap, "tokenizer: invalid or missing BPE model/vocab");
        raw_merge_store_free(&ms);
        velri_tokenizer_destroy(t);
        return VELRI_RC_ERR_INVALID;
    }
    reconcile_tok_modes(t, &norm_info, &pretok_info, &dec_info);

    rc = build_vocab_hash(t);
    if (rc != VELRI_RC_OK) {
        raw_merge_store_free(&ms);
        velri_tokenizer_destroy(t);
        return rc;
    }

    if (ms.unk_token && ms.unk_len > 0U) {
        int32_t uid = vocab_lookup(t, ms.unk_token, ms.unk_len);
        if (uid >= 0) {
            t->unk_id = uid;
        }
    }

    if (ms.n_pairs > 0U) {
        uint32_t mcap = 64U;
        while ((size_t)mcap < ms.n_pairs * 2U) {
            if (mcap > UINT32_MAX / 2U) {
                raw_merge_store_free(&ms);
                velri_tokenizer_destroy(t);
                return VELRI_RC_ERR_OVERFLOW;
            }
            mcap *= 2U;
        }
        t->merges = (velri_tok_merge_slot *)calloc((size_t)mcap, sizeof(*t->merges));
        if (!t->merges) {
            raw_merge_store_free(&ms);
            velri_tokenizer_destroy(t);
            return VELRI_RC_ERR_NOMEM;
        }
        t->merges_cap = mcap;

        char *concat_buf = nullptr;
        size_t concat_cap = 0U;
        for (size_t i = 0U; i < ms.n_pairs; ++i) {
            const raw_merge_pair *mp = &ms.pairs[i];
            const char *sa = ms.arena + mp->a_off;
            const char *sb = ms.arena + mp->b_off;
            int32_t id_a = vocab_lookup(t, sa, mp->a_len);
            int32_t id_b = vocab_lookup(t, sb, mp->b_len);
            if (id_a < 0 || id_b < 0) continue;
            size_t mlen = (size_t)mp->a_len + (size_t)mp->b_len;
            if (mlen > concat_cap) {
                size_t nc = concat_cap ? concat_cap * 2U : 256U;
                while (nc < mlen) nc *= 2U;
                char *nb = (char *)realloc(concat_buf, nc);
                if (!nb) {
                    free(concat_buf);
                    raw_merge_store_free(&ms);
                    velri_tokenizer_destroy(t);
                    return VELRI_RC_ERR_NOMEM;
                }
                concat_buf = nb;
                concat_cap = nc;
            }
            if (mp->a_len > 0U) memcpy(concat_buf, sa, mp->a_len);
            if (mp->b_len > 0U) memcpy(concat_buf + mp->a_len, sb, mp->b_len);
            int32_t mid = vocab_lookup(t, concat_buf, mlen);
            if (mid >= 0) {
                merge_insert(t, id_a, id_b, (uint32_t)i, mid);
            }
        }
        free(concat_buf);
    }
    raw_merge_store_free(&ms);

    rc = build_added_index(t);
    if (rc != VELRI_RC_OK) {
        velri_tokenizer_destroy(t);
        return rc;
    }

    *out_tok = t;
    return VELRI_RC_OK;
}

static bool read_hf_token_string(velri_json_reader *r, char *out, size_t out_cap, size_t *out_len) {
    velri_json_type vt = velri_json_peek(r);
    if (vt == VELRI_JSON_STRING) {
        return velri_json_read_string_buf(r, out, out_cap, out_len) == VELRI_OK;
    }
    if (vt == VELRI_JSON_OBJECT) {
        velri_json_iter oit;
        if (velri_json_begin_object(r, &oit) != VELRI_OK) return false;
        bool got = false;
        bool more = false;
        velri_json_str k;
        while (velri_json_next_member(r, &oit, &k, &more) == VELRI_OK && more) {
            if (velri_json_str_eq(k, "content") && velri_json_peek(r) == VELRI_JSON_STRING) {
                if (velri_json_read_string_buf(r, out, out_cap, out_len) == VELRI_OK) got = true;
            } else {
                (void)velri_json_skip(r);
            }
        }
        return got;
    }
    (void)velri_json_skip(r);
    return false;
}

static void apply_bos_eos_obj(struct velri_tokenizer *t, velri_json_reader *r, uint32_t depth) {
    if (depth > 4U) {
        (void)velri_json_skip(r);
        return;
    }
    velri_json_iter it;
    if (velri_json_begin_object(r, &it) != VELRI_OK) return;
    bool more = false;
    velri_json_str k;
    while (velri_json_next_member(r, &it, &k, &more) == VELRI_OK && more) {
        if (velri_json_str_eq(k, "text_config") && velri_json_peek(r) == VELRI_JSON_OBJECT) {
            apply_bos_eos_obj(t, r, depth + 1U);
        } else if (velri_json_str_eq(k, "bos_token_id")) {
            velri_json_type bt = velri_json_peek(r);
            if (bt == VELRI_JSON_NUMBER) {
                int64_t v = -1;
                if (velri_json_read_i64(r, &v) == VELRI_OK && v >= 0 && v <= INT32_MAX) {
                    t->bos_id = (int32_t)v;
                    t->bos_explicit_null = false;
                }
            } else if (bt == VELRI_JSON_NULL) {
                if (velri_json_read_null(r) == VELRI_OK) {
                    t->bos_id = -1;
                    t->bos_explicit_null = true;
                }
            } else {
                (void)velri_json_skip(r);
            }
        } else if (velri_json_str_eq(k, "add_bos_token") && velri_json_peek(r) == VELRI_JSON_BOOL) {
            bool ab = true;
            if (velri_json_read_bool(r, &ab) == VELRI_OK) {
                t->has_add_bos_token = true;
                t->add_bos_token = ab;
                if (!ab) {
                    t->bos_id = -1;
                }
            }
        } else if (velri_json_str_eq(k, "bos_token")) {
            char tok_s[128] = {0};
            size_t tok_l = 0U;
            if (velri_json_peek(r) == VELRI_JSON_NULL) {
                (void)velri_json_read_null(r);
                t->bos_id = -1;
                t->bos_explicit_null = true;
            } else if (read_hf_token_string(r, tok_s, sizeof(tok_s), &tok_l) && tok_l > 0U &&
                       t->bos_id < 0 && !t->bos_explicit_null &&
                       !(t->has_add_bos_token && !t->add_bos_token)) {
                int32_t bid = vocab_lookup(t, tok_s, tok_l);
                if (bid >= 0) t->bos_id = bid;
            }
        } else if (velri_json_str_eq(k, "eos_token_id")) {
            velri_json_type et = velri_json_peek(r);
            if (et == VELRI_JSON_NUMBER) {
                int64_t v = -1;
                if (velri_json_read_i64(r, &v) == VELRI_OK && v >= 0 && v <= INT32_MAX) {
                    add_explicit_eos_id(t, (int32_t)v);
                }
            } else if (et == VELRI_JSON_ARRAY) {
                velri_json_iter ait;
                if (velri_json_begin_array(r, &ait) == VELRI_OK) {
                    bool amore = false;
                    while (velri_json_next_elem(r, &ait, &amore) == VELRI_OK && amore) {
                        int64_t v = -1;
                        if (velri_json_read_i64(r, &v) == VELRI_OK && v >= 0 && v <= INT32_MAX) {
                            add_explicit_eos_id(t, (int32_t)v);
                        }
                    }
                }
            } else {
                (void)velri_json_skip(r);
            }
        } else if (velri_json_str_eq(k, "eos_token")) {
            char tok_s[128] = {0};
            size_t tok_l = 0U;
            if (read_hf_token_string(r, tok_s, sizeof(tok_s), &tok_l) && tok_l > 0U) {
                int32_t eid = vocab_lookup(t, tok_s, tok_l);
                if (eid >= 0) add_explicit_eos_id(t, eid);
            }
        } else if (velri_json_str_eq(k, "chat_template") && !t->chat_template &&
                   velri_json_peek(r) == VELRI_JSON_STRING) {
            velri_json_str cts;
            if (velri_json_read_string(r, &cts) == VELRI_OK) {
                size_t dummy = 0U;
                (void)decode_json_alloc(cts, &t->chat_template, &dummy);
            }
        } else {
            (void)velri_json_skip(r);
        }
    }
}

static void apply_bos_eos_json(struct velri_tokenizer *t, const char *json, size_t len) {
    if (!json || len == 0U) return;
    velri_json_reader r;
    velri_json_init(&r, json, len);
    apply_bos_eos_obj(t, &r, 0U);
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
    free(tok->added_next);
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

/* ---- BPE Encode (O(N log N) Min-Heap) & Decode ---- */

typedef struct {
    int32_t id;
    int32_t prev;
    int32_t next;
    uint32_t ver;
    bool alive;
} bpe_node;

typedef struct {
    uint32_t rank;
    uint32_t left;
    uint32_t left_ver;
    uint32_t right_ver;
    int32_t merged_id;
} bpe_heap_item;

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
    bpe_heap_item *heap;
    size_t heap_len;
    size_t heap_cap;
} encode_ctx;

static inline bool heap_item_better(bpe_heap_item a, bpe_heap_item b) {
    if (a.rank != b.rank) return a.rank < b.rank;
    return a.left < b.left;
}

static velri_rc bpe_heap_push(encode_ctx *ec, bpe_heap_item item) {
    if (ec->heap_len == ec->heap_cap) {
        size_t nc = ec->heap_cap ? ec->heap_cap * 2U : 256U;
        if (nc > SIZE_MAX / sizeof(*ec->heap)) return VELRI_RC_ERR_OVERFLOW;
        bpe_heap_item *nh = (bpe_heap_item *)realloc(ec->heap, nc * sizeof(*ec->heap));
        if (!nh) return VELRI_RC_ERR_NOMEM;
        ec->heap = nh;
        ec->heap_cap = nc;
    }
    size_t idx = ec->heap_len++;
    while (idx > 0U) {
        size_t parent = (idx - 1U) / 2U;
        if (!heap_item_better(item, ec->heap[parent])) break;
        ec->heap[idx] = ec->heap[parent];
        idx = parent;
    }
    ec->heap[idx] = item;
    return VELRI_RC_OK;
}

static bpe_heap_item bpe_heap_pop(encode_ctx *ec) {
    bpe_heap_item top = ec->heap[0];
    ec->heap_len--;
    if (ec->heap_len > 0U) {
        bpe_heap_item last = ec->heap[ec->heap_len];
        size_t idx = 0U;
        for (;;) {
            size_t left = idx * 2U + 1U;
            if (left >= ec->heap_len) break;
            size_t best = left;
            if (left + 1U < ec->heap_len && heap_item_better(ec->heap[left + 1U], ec->heap[left])) {
                best = left + 1U;
            }
            if (!heap_item_better(ec->heap[best], last)) break;
            ec->heap[idx] = ec->heap[best];
            idx = best;
        }
        ec->heap[idx] = last;
    }
    return top;
}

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
    size_t repl_len = t->metaspace_repl_len > 0U ? t->metaspace_repl_len : 3U;
    size_t mult = repl_len > 3U ? repl_len : 3U;
    size_t worst = (piece_len + 1U) * mult + 4U;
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
        const char *repl = t->metaspace_repl_len > 0U ? t->metaspace_repl : "\xE2\x96\x81";
        if (ec->prepend_prefix) {
            ec->prepend_prefix = false;
            bool starts_meta =
                (piece[0] == ' ') ||
                (piece_len >= repl_len && memcmp(piece, repl, repl_len) == 0);
            if (!starts_meta) {
                memcpy(ec->work_buf + wlen, repl, repl_len);
                wlen += repl_len;
            }
        }
        for (size_t i = 0U; i < piece_len; ++i) {
            if (piece[i] == ' ') {
                memcpy(ec->work_buf + wlen, repl, repl_len);
                wlen += repl_len;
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
                        .ver = 0U,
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
                    .ver = 0U,
                    .alive = true,
                };
                n_syms++;
            }
        }
        pos += slen;
    }
    if (n_syms == 0U) return VELRI_RC_OK;
    ec->nodes[n_syms - 1U].next = -1;

    /* Seed min-heap with all initially mergeable adjacent pairs: O(N log N) total BPE merges. */
    ec->heap_len = 0U;
    for (size_t i = 0U; i + 1U < n_syms; ++i) {
        uint32_t rank = 0U;
        int32_t mid = -1;
        if (merge_lookup(t, ec->nodes[i].id, ec->nodes[i + 1U].id, &rank, &mid)) {
            velri_rc hrc = bpe_heap_push(ec, (bpe_heap_item){
                                                 .rank = rank,
                                                 .left = (uint32_t)i,
                                                 .left_ver = 0U,
                                                 .right_ver = 0U,
                                                 .merged_id = mid,
                                             });
            if (hrc != VELRI_RC_OK) return hrc;
        }
    }

    while (ec->heap_len > 0U) {
        bpe_heap_item cur = bpe_heap_pop(ec);
        bpe_node *ln = &ec->nodes[cur.left];
        if (!ln->alive || ln->ver != cur.left_ver || ln->next < 0) continue;
        int32_t right = ln->next;
        bpe_node *rn = &ec->nodes[right];
        if (!rn->alive || rn->ver != cur.right_ver) continue;

        ln->id = cur.merged_id;
        ln->ver++;
        rn->alive = false;
        int32_t next = rn->next;
        ln->next = next;
        if (next >= 0) {
            ec->nodes[next].prev = (int32_t)cur.left;
        }

        if (ln->prev >= 0) {
            int32_t prev = ln->prev;
            uint32_t rank = 0U;
            int32_t mid = -1;
            if (merge_lookup(t, ec->nodes[prev].id, ln->id, &rank, &mid)) {
                velri_rc hrc = bpe_heap_push(ec, (bpe_heap_item){
                                                     .rank = rank,
                                                     .left = (uint32_t)prev,
                                                     .left_ver = ec->nodes[prev].ver,
                                                     .right_ver = ln->ver,
                                                     .merged_id = mid,
                                                 });
                if (hrc != VELRI_RC_OK) return hrc;
            }
        }
        if (next >= 0) {
            uint32_t rank = 0U;
            int32_t mid = -1;
            if (merge_lookup(t, ln->id, ec->nodes[next].id, &rank, &mid)) {
                velri_rc hrc = bpe_heap_push(ec, (bpe_heap_item){
                                                     .rank = rank,
                                                     .left = cur.left,
                                                     .left_ver = ln->ver,
                                                     .right_ver = ec->nodes[next].ver,
                                                     .merged_id = mid,
                                                 });
                if (hrc != VELRI_RC_OK) return hrc;
            }
        }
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

    /* Split around added/special tokens via 256-bucket first-byte index (longest match first). */
    size_t pos = 0U;
    velri_rc rc = VELRI_RC_OK;
    while (pos < text_len && rc == VELRI_RC_OK) {
        size_t next_hit = text_len;
        const velri_tok_added *hit_tok = nullptr;

        if (tok->num_added > 0U) {
            for (size_t p = pos; p < text_len; ++p) {
                uint32_t idx = tok->added_head[(uint8_t)text[p]];
                while (idx != UINT32_MAX) {
                    const velri_tok_added *at = &tok->added[idx];
                    if (p + at->len <= text_len &&
                        (at->len <= 1U ||
                         memcmp(text + p + 1U, at->content + 1U, at->len - 1U) == 0)) {
                        next_hit = p;
                        hit_tok = at;
                        break;
                    }
                    idx = tok->added_next[idx];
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
            rc = velri_pretok_split(tok->pretok_mode, tok->split_digits_individual, text + pos,
                                    span_end - pos, bpe_encode_piece, &ec);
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
    free(ec.heap);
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

static velri_rc decode_ids_internal(const velri_tokenizer *tok, const int32_t *ids, size_t num_ids,
                                    bool skip_special, bool strip_prefix_space, char *out_text,
                                    size_t out_cap, size_t *out_len) {
    if (!tok || !out_len || (num_ids > 0U && !ids)) {
        return VELRI_RC_ERR_INVALID;
    }
    size_t needed = 0U;
    bool strip_next_space = strip_prefix_space && tok->dec_mode == VELRI_DEC_METASPACE;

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
            strip_next_space = false;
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
                strip_next_space = false;
                uint8_t b = parse_hex_byte(s + 3U);
                if (out_text && needed < out_cap) out_text[needed] = (char)b;
                needed++;
            } else {
                const char *repl = tok->metaspace_repl_len > 0U ? tok->metaspace_repl : "\xE2\x96\x81";
                size_t repl_len = tok->metaspace_repl_len > 0U ? tok->metaspace_repl_len : 3U;
                for (size_t pos = 0U; pos < slen;) {
                    if (pos + repl_len <= slen && memcmp(s + pos, repl, repl_len) == 0) {
                        pos += repl_len;
                        if (strip_next_space) {
                            strip_next_space = false;
                            continue;
                        }
                        if (out_text && needed < out_cap) out_text[needed] = ' ';
                        needed++;
                    } else {
                        strip_next_space = false;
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

velri_rc velri_tokenizer_decode(const velri_tokenizer *tok, const int32_t *ids, size_t num_ids,
                                bool skip_special, char *out_text, size_t out_cap,
                                size_t *out_len) {
    return decode_ids_internal(tok, ids, num_ids, skip_special,
                               tok ? tok->dec_strip_prefix : false, out_text, out_cap, out_len);
}

velri_rc velri_tokenizer_decode_piece(const velri_tokenizer *tok, int32_t id, bool skip_special,
                                      bool is_first, char *out_text, size_t out_cap,
                                      size_t *out_len) {
    return decode_ids_internal(tok, &id, 1U, skip_special,
                               is_first && tok ? tok->dec_strip_prefix : false, out_text, out_cap,
                               out_len);
}
