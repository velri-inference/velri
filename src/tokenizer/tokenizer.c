#include "formats/format.h"
#include <velri/json.h>
#include "tokenizer/tokenizer_internal.h"
#include "tokenizer/unicode_tables.h"
#include "util/errf.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

static velri_rc str_arena_append(char **arena, size_t *len, size_t *cap, size_t init_cap,
                                 bool nul_term, const char *s, size_t slen, uint32_t *out_off) {
    size_t extra = nul_term ? 1U : 0U;
    if (slen > UINT32_MAX - extra || *len > (size_t)UINT32_MAX - slen - extra) {
        return VELRI_RC_ERR_OVERFLOW;
    }
    size_t need = *len + slen + extra;
    if (need > *cap) {
        size_t nc = *cap ? *cap * 2U : init_cap;
        while (nc < need) {
            if (nc > SIZE_MAX / 2U) return VELRI_RC_ERR_OVERFLOW;
            nc *= 2U;
        }
        char *na = (char *)realloc(*arena, nc);
        if (!na) return VELRI_RC_ERR_NOMEM;
        *arena = na;
        *cap = nc;
    }
    uint32_t off = (uint32_t)*len;
    if (slen > 0U) memcpy(*arena + off, s, slen);
    if (nul_term) (*arena)[off + slen] = '\0';
    *len = need;
    *out_off = off;
    return VELRI_RC_OK;
}

static velri_rc arena_append(struct velri_tokenizer *t, const char *s, size_t len, uint32_t *out_off) {
    return str_arena_append(&t->arena, &t->arena_len, &t->arena_cap, 4096U, true, s, len, out_off);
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
    if (id < 0 || (len > 0U && !s)) return VELRI_RC_ERR_INVALID;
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
        if (t->merges[slot].pair == pair) {
            if (rank < t->merges[slot].rank) {
                t->merges[slot].rank = rank;
                t->merges[slot].merged_id_plus1 = (uint32_t)merged_id + 1U;
            }
            return;
        }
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
    if (velri_json_str_decode(s, buf, cap, &dec) != VELRI_RC_OK) {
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
    if (velri_json_str_decode(s, *buf, *cap, &dec) != VELRI_RC_OK) {
        return VELRI_RC_ERR_INVALID;
    }
    *out_len = dec;
    return VELRI_RC_OK;
}

static void eos_list_add(int32_t *eos_ids, uint32_t *num_eos_ids, int32_t id) {
    if (id < 0) return;
    for (uint32_t i = 0U; i < *num_eos_ids; ++i) {
        if (eos_ids[i] == id) return;
    }
    if (*num_eos_ids < VELRI_TOK_MAX_EOS_IDS) {
        eos_ids[(*num_eos_ids)++] = id;
    }
}

/* ---- HuggingFace JSON Producer -> Typed `velri_tokenizer_source` ---- */

typedef struct {
    int32_t id;
    uint32_t text_off;
    uint32_t text_len;
    uint32_t flags;
} hf_raw_vocab;

typedef struct {
    uint32_t a_off;
    uint32_t a_len;
    uint32_t b_off;
    uint32_t b_len;
} hf_raw_merge;

typedef struct {
    hf_raw_vocab *raw_vocab;
    size_t n_vocab;
    size_t cap_vocab;

    hf_raw_merge *raw_merges;
    size_t n_merges;
    size_t cap_merges;

    char *arena;
    size_t arena_len;
    size_t arena_cap;

    char *unk_token;
    size_t unk_len;
    char *chat_template;
    size_t chat_template_len;

    velri_pretok_mode pretok_mode;
    velri_dec_mode dec_mode;
    bool split_digits_individual;
    velri_split_behavior split_behavior;
    bool split_invert;
    char metaspace_repl[16];
    size_t metaspace_repl_len;
    bool normalize_nfc;
    velri_prefix_scheme prefix_scheme;
    bool dec_strip_prefix;
    bool byte_fallback;

    int32_t unk_id;
    int32_t bos_id;
    int32_t eos_ids[VELRI_TOK_MAX_EOS_IDS];
    uint32_t num_eos_ids;
    bool eos_from_explicit;
    bool bos_explicit_null;
    bool has_add_bos_token;
    bool add_bos_token;

    /* Finalized borrowed views into `arena` / arrays for `velri_tokenizer_build_from_source`. */
    velri_tok_vocab_entry *vocab_out;
    velri_tok_merge_entry *merges_out;
    uint32_t *lookup_buckets; /* vocab_out index + 1, 0 == empty */
    uint32_t lookup_cap;
    velri_tokenizer_source src;
} hf_tok_source_buf;

static void hf_tok_source_free(hf_tok_source_buf *b) {
    if (!b) return;
    free(b->raw_vocab);
    free(b->raw_merges);
    free(b->arena);
    free(b->unk_token);
    free(b->chat_template);
    free(b->vocab_out);
    free(b->merges_out);
    free(b->lookup_buckets);
    memset(b, 0, sizeof(*b));
}

static velri_rc hf_arena_append(hf_tok_source_buf *b, const char *s, size_t len, uint32_t *out_off) {
    return str_arena_append(&b->arena, &b->arena_len, &b->arena_cap, 16384U, false, s, len, out_off);
}

static velri_rc hf_push_vocab(hf_tok_source_buf *b, int32_t id, const char *s, size_t len,
                              uint32_t flags) {
    if (id < 0) return VELRI_RC_ERR_INVALID;
    uint32_t off = 0U;
    velri_rc rc = hf_arena_append(b, s, len, &off);
    if (rc != VELRI_RC_OK) return rc;
    if (b->n_vocab == b->cap_vocab) {
        size_t nc = b->cap_vocab ? b->cap_vocab * 2U : 1024U;
        if (nc > SIZE_MAX / sizeof(*b->raw_vocab)) return VELRI_RC_ERR_OVERFLOW;
        hf_raw_vocab *nv = (hf_raw_vocab *)realloc(b->raw_vocab, nc * sizeof(*b->raw_vocab));
        if (!nv) return VELRI_RC_ERR_NOMEM;
        b->raw_vocab = nv;
        b->cap_vocab = nc;
    }
    b->raw_vocab[b->n_vocab++] = (hf_raw_vocab){
        .id = id,
        .text_off = off,
        .text_len = (uint32_t)len,
        .flags = flags,
    };
    return VELRI_RC_OK;
}

static velri_rc hf_push_merge(hf_tok_source_buf *b, const char *sa, size_t alen, const char *sb,
                              size_t blen) {
    uint32_t a_off = 0U, b_off = 0U;
    velri_rc rc = hf_arena_append(b, sa, alen, &a_off);
    if (rc == VELRI_RC_OK) rc = hf_arena_append(b, sb, blen, &b_off);
    if (rc != VELRI_RC_OK) return rc;
    if (b->n_merges == b->cap_merges) {
        size_t nc = b->cap_merges ? b->cap_merges * 2U : 4096U;
        if (nc > SIZE_MAX / sizeof(*b->raw_merges)) return VELRI_RC_ERR_OVERFLOW;
        hf_raw_merge *nm = (hf_raw_merge *)realloc(b->raw_merges, nc * sizeof(*b->raw_merges));
        if (!nm) return VELRI_RC_ERR_NOMEM;
        b->raw_merges = nm;
        b->cap_merges = nc;
    }
    b->raw_merges[b->n_merges++] = (hf_raw_merge){
        .a_off = a_off,
        .a_len = (uint32_t)alen,
        .b_off = b_off,
        .b_len = (uint32_t)blen,
    };
    return VELRI_RC_OK;
}

static velri_rc parse_tokenizer_model(velri_json_reader *r, hf_tok_source_buf *b, char *err_msg,
                                      size_t err_cap) {
    velri_json_iter it;
    if (velri_json_begin_object(r, &it) != VELRI_RC_OK) {
        velri_set_errf(err_msg, err_cap, "tokenizer.model: %s", r->err_msg);
        return VELRI_RC_ERR_INVALID;
    }
    char *scratch = nullptr;
    size_t scratch_cap = 0U;
    char *scratch_b = nullptr;
    size_t scratch_b_cap = 0U;
    velri_rc fail_rc = VELRI_RC_ERR_INVALID;

    bool more = false;
    velri_json_str k;
    velri_rc st;
    while ((st = velri_json_next_member(r, &it, &k, &more)) == VELRI_RC_OK && more) {
        if (velri_json_str_eq(k, "type")) {
            if (velri_json_peek(r) == VELRI_JSON_STRING) {
                char typ[32];
                size_t tlen = 0U;
                if (velri_json_read_string_buf(r, typ, sizeof(typ), &tlen) != VELRI_RC_OK ||
                    strcmp(typ, "BPE") != 0) {
                    velri_set_errf(err_msg, err_cap, "tokenizer: only BPE models supported");
                    fail_rc = VELRI_RC_ERR_UNSUPPORTED;
                    goto fail;
                }
            } else if (velri_json_skip(r) != VELRI_RC_OK) {
                fail_rc = VELRI_RC_ERR_INVALID;
                goto fail;
            }
        } else if (velri_json_str_eq(k, "byte_fallback")) {
            if (velri_json_peek(r) == VELRI_JSON_BOOL) {
                (void)velri_json_read_bool(r, &b->byte_fallback);
            } else if (velri_json_skip(r) != VELRI_RC_OK) {
                fail_rc = VELRI_RC_ERR_INVALID;
                goto fail;
            }
        } else if (velri_json_str_eq(k, "unk_token")) {
            velri_json_type ut = velri_json_peek(r);
            if (ut == VELRI_JSON_STRING) {
                velri_json_str us;
                if (velri_json_read_string(r, &us) != VELRI_RC_OK) {
                    fail_rc = VELRI_RC_ERR_INVALID;
                    goto fail;
                }
                free(b->unk_token);
                b->unk_token = nullptr;
                b->unk_len = 0U;
                velri_rc rc = decode_json_alloc(us, &b->unk_token, &b->unk_len);
                if (rc != VELRI_RC_OK) {
                    fail_rc = rc;
                    goto fail;
                }
            } else if (velri_json_skip(r) != VELRI_RC_OK) {
                fail_rc = VELRI_RC_ERR_INVALID;
                goto fail;
            }
        } else if (velri_json_str_eq(k, "vocab")) {
            velri_json_iter vit;
            if (velri_json_begin_object(r, &vit) != VELRI_RC_OK) {
                velri_set_errf(err_msg, err_cap, "tokenizer.model.vocab: %s", r->err_msg);
                fail_rc = VELRI_RC_ERR_INVALID;
                goto fail;
            }
            bool vmore = false;
            velri_json_str vk;
            while ((st = velri_json_next_member(r, &vit, &vk, &vmore)) == VELRI_RC_OK && vmore) {
                int64_t vid = -1;
                if (velri_json_read_i64(r, &vid) != VELRI_RC_OK || vid < 0 || vid > INT32_MAX) {
                    fail_rc = VELRI_RC_ERR_INVALID;
                    goto fail;
                }
                size_t plen = 0U;
                velri_rc rc = decode_json_reuse(vk, &scratch, &scratch_cap, &plen);
                if (rc != VELRI_RC_OK) {
                    fail_rc = rc;
                    goto fail;
                }
                rc = hf_push_vocab(b, (int32_t)vid, scratch, plen, 0U);
                if (rc != VELRI_RC_OK) {
                    fail_rc = rc;
                    goto fail;
                }
            }
            if (st != VELRI_RC_OK) {
                fail_rc = VELRI_RC_ERR_INVALID;
                goto fail;
            }
        } else if (velri_json_str_eq(k, "merges")) {
            velri_json_iter mit;
            if (velri_json_begin_array(r, &mit) != VELRI_RC_OK) {
                velri_set_errf(err_msg, err_cap, "tokenizer.model.merges: %s", r->err_msg);
                fail_rc = VELRI_RC_ERR_INVALID;
                goto fail;
            }
            bool mmore = false;
            while ((st = velri_json_next_elem(r, &mit, &mmore)) == VELRI_RC_OK && mmore) {
                const char *aptr = nullptr;
                const char *bptr = nullptr;
                size_t alen = 0U, blen = 0U;
                velri_json_type mt = velri_json_peek(r);
                if (mt == VELRI_JSON_STRING) {
                    velri_json_str mstr;
                    if (velri_json_read_string(r, &mstr) != VELRI_RC_OK) {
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
                    if (velri_json_begin_array(r, &pit) != VELRI_RC_OK) {
                        fail_rc = VELRI_RC_ERR_INVALID;
                        goto fail;
                    }
                    bool pmore = false;
                    velri_json_str sa = {0}, sb = {0};
                    if (velri_json_next_elem(r, &pit, &pmore) != VELRI_RC_OK || !pmore ||
                        velri_json_read_string(r, &sa) != VELRI_RC_OK ||
                        velri_json_next_elem(r, &pit, &pmore) != VELRI_RC_OK || !pmore ||
                        velri_json_read_string(r, &sb) != VELRI_RC_OK ||
                        velri_json_next_elem(r, &pit, &pmore) != VELRI_RC_OK || pmore) {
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

                velri_rc mrc = hf_push_merge(b, aptr, alen, bptr, blen);
                if (mrc != VELRI_RC_OK) {
                    fail_rc = mrc;
                    goto fail;
                }
            }
            if (st != VELRI_RC_OK) {
                fail_rc = VELRI_RC_ERR_INVALID;
                goto fail;
            }
        } else if (velri_json_skip(r) != VELRI_RC_OK) {
            fail_rc = VELRI_RC_ERR_INVALID;
            goto fail;
        }
    }
    if (st != VELRI_RC_OK) {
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

static velri_rc parse_added_tokens(velri_json_reader *r, hf_tok_source_buf *b) {
    velri_json_iter it;
    if (velri_json_begin_array(r, &it) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
    bool more = false;
    velri_rc st;
    while ((st = velri_json_next_elem(r, &it, &more)) == VELRI_RC_OK && more) {
        velri_json_iter oit;
        if (velri_json_begin_object(r, &oit) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
        int32_t id = -1;
        char *content = nullptr;
        size_t clen = 0U;
        bool special = false, lstrip = false, rstrip = false;
        bool omore = false;
        velri_json_str k;
        velri_rc rc = VELRI_RC_OK;
        while ((st = velri_json_next_member(r, &oit, &k, &omore)) == VELRI_RC_OK && omore) {
            if (velri_json_str_eq(k, "id")) {
                int64_t v = -1;
                if (velri_json_read_i64(r, &v) != VELRI_RC_OK || v < 0 || v > INT32_MAX) {
                    rc = VELRI_RC_ERR_INVALID;
                    break;
                }
                id = (int32_t)v;
            } else if (velri_json_str_eq(k, "content")) {
                velri_json_str cs;
                if (velri_json_read_string(r, &cs) != VELRI_RC_OK) {
                    rc = VELRI_RC_ERR_INVALID;
                    break;
                }
                free(content);
                content = nullptr;
                if (decode_json_alloc(cs, &content, &clen) != VELRI_RC_OK) {
                    rc = VELRI_RC_ERR_NOMEM;
                    break;
                }
            } else if (velri_json_str_eq(k, "special")) {
                if (velri_json_read_bool(r, &special) != VELRI_RC_OK) { rc = VELRI_RC_ERR_INVALID; break; }
            } else if (velri_json_str_eq(k, "lstrip")) {
                if (velri_json_read_bool(r, &lstrip) != VELRI_RC_OK) { rc = VELRI_RC_ERR_INVALID; break; }
            } else if (velri_json_str_eq(k, "rstrip")) {
                if (velri_json_read_bool(r, &rstrip) != VELRI_RC_OK) { rc = VELRI_RC_ERR_INVALID; break; }
            } else if (velri_json_skip(r) != VELRI_RC_OK) {
                rc = VELRI_RC_ERR_INVALID;
                break;
            }
        }
        if (rc == VELRI_RC_OK && (st != VELRI_RC_OK || id < 0 || !content || clen == 0U)) {
            rc = VELRI_RC_ERR_INVALID;
        }
        uint32_t flags = VELRI_TOK_FLAG_ADDED | (special ? VELRI_TOK_FLAG_SPECIAL : 0U) |
                         (lstrip ? VELRI_TOK_FLAG_LSTRIP : 0U) |
                         (rstrip ? VELRI_TOK_FLAG_RSTRIP : 0U);
        if (rc == VELRI_RC_OK) {
            rc = hf_push_vocab(b, id, content, clen, flags);
        }
        if (rc == VELRI_RC_OK && special) {
            if (strstr(content, "endoftext") != nullptr) {
                if (b->bos_id < 0) b->bos_id = id;
                eos_list_add(b->eos_ids, &b->num_eos_ids, id);
            }
            if (strstr(content, "begin_of_text") != nullptr && b->bos_id < 0) {
                b->bos_id = id;
            }
            if (strstr(content, "end_of_text") != nullptr ||
                strstr(content, "eot_id") != nullptr ||
                strstr(content, "im_end") != nullptr) {
                eos_list_add(b->eos_ids, &b->num_eos_ids, id);
            }
        }
        free(content);
        if (rc != VELRI_RC_OK) return rc;
    }
    return (st == VELRI_RC_OK) ? VELRI_RC_OK : VELRI_RC_ERR_INVALID;
}

static void hf_set_metaspace_repl(hf_tok_source_buf *b, const char *s, size_t len) {
    if (!b || !s || len == 0U || len >= sizeof(b->metaspace_repl)) {
        return;
    }
    memcpy(b->metaspace_repl, s, len);
    b->metaspace_repl[len] = '\0';
    b->metaspace_repl_len = len;
}

static void hf_add_explicit_eos_id(hf_tok_source_buf *b, int32_t id) {
    if (!b || id < 0) return;
    if (!b->eos_from_explicit) {
        b->num_eos_ids = 0U;
        b->eos_from_explicit = true;
    }
    eos_list_add(b->eos_ids, &b->num_eos_ids, id);
}

typedef struct {
    bool saw_replace_space;
    bool saw_prepend;
    bool saw_nfc;
    char repl[16];
    size_t repl_len;
} norm_parse_info;

typedef struct {
    bool saw_null;
    bool saw_bytelevel;
    bool saw_metaspace;
    bool saw_individual_digits;
    velri_pretok_mode regex_mode;
    bool saw_split;
    velri_split_behavior split_behavior;
    bool split_invert;
    bool split_conflict;
    bool split_bad_behavior;
    bool saw_add_prefix_space;
    bool add_prefix_space_val;
    bool saw_prepend_never;
    bool saw_prepend_first;
    bool saw_prepend_always;
    char repl[16];
    size_t repl_len;
} pretok_parse_info;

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

static velri_pretok_mode classify_pretok_regex(const char *pat) {
    if (!pat || !pat[0]) return VELRI_PRETOK_NONE;
    if (strstr(pat, "\\p{Lu}") != nullptr && strstr(pat, "\\p{Ll}") != nullptr) {
        return VELRI_PRETOK_O200K;
    }
    if (strcmp(pat, "\\p{N}{1,3}") == 0 || strstr(pat, "\\p{P}\\p{S}") != nullptr) {
        return VELRI_PRETOK_DEEPSEEK;
    }
    if (strstr(pat, "\\p{N}{1,3}") != nullptr) return VELRI_PRETOK_LLAMA3;
    if (strstr(pat, "(?i:") != nullptr) {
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

typedef struct {
    char typ[64];
    char pat_str[16];
    size_t pat_len;
    char content[16];
    size_t content_len;
    char prepend[16];
    size_t prepend_len;
    char repl[16];
    size_t repl_len;
    int64_t strip_start;
    bool aps_set;
    bool aps_val;
    bool prepend_never;
    bool prepend_first;
    bool prepend_always;
    bool indiv_digits;
    velri_pretok_mode regex_mode;
    velri_split_behavior behavior;
    bool behavior_bad;
    bool invert;
} tok_pipe_fields;

typedef void (*tok_pipe_visit_fn)(const tok_pipe_fields *f, void *user);

static velri_rc parse_tok_pipe_tree(velri_json_reader *r, const char *child_array_key,
                                    bool *out_root_null, tok_pipe_visit_fn visit, void *user,
                                    uint32_t depth) {
    if (depth > 8U) return (velri_json_skip(r) == VELRI_RC_OK) ? VELRI_RC_OK : VELRI_RC_ERR_INVALID;
    velri_json_type rt = velri_json_peek(r);
    if (rt == VELRI_JSON_NULL) {
        if (depth == 0U && out_root_null) *out_root_null = true;
        return (velri_json_read_null(r) == VELRI_RC_OK) ? VELRI_RC_OK : VELRI_RC_ERR_INVALID;
    }
    if (rt != VELRI_JSON_OBJECT) {
        return (velri_json_skip(r) == VELRI_RC_OK) ? VELRI_RC_OK : VELRI_RC_ERR_INVALID;
    }
    velri_json_iter it;
    if (velri_json_begin_object(r, &it) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
    tok_pipe_fields f;
    memset(&f, 0, sizeof(f));
    bool more = false;
    velri_json_str k;
    velri_rc st;
    while ((st = velri_json_next_member(r, &it, &k, &more)) == VELRI_RC_OK && more) {
        velri_json_type vt = velri_json_peek(r);
        if (velri_json_str_eq(k, "type") && vt == VELRI_JSON_STRING) {
            size_t tlen = 0U;
            if (velri_json_read_string_buf(r, f.typ, sizeof(f.typ), &tlen) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
        } else if (velri_json_str_eq(k, "content") && vt == VELRI_JSON_STRING) {
            if (velri_json_read_string_buf(r, f.content, sizeof(f.content), &f.content_len) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
        } else if (velri_json_str_eq(k, "prepend") && vt == VELRI_JSON_STRING) {
            if (velri_json_read_string_buf(r, f.prepend, sizeof(f.prepend), &f.prepend_len) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
        } else if (velri_json_str_eq(k, "replacement") && vt == VELRI_JSON_STRING) {
            if (velri_json_read_string_buf(r, f.repl, sizeof(f.repl), &f.repl_len) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
        } else if (velri_json_str_eq(k, "prepend_scheme") && vt == VELRI_JSON_STRING) {
            char ps[32] = {0};
            size_t pslen = 0U;
            if (velri_json_read_string_buf(r, ps, sizeof(ps), &pslen) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
            if (strcmp(ps, "never") == 0) f.prepend_never = true;
            else if (strcmp(ps, "first") == 0) f.prepend_first = true;
            else if (strcmp(ps, "always") == 0) f.prepend_always = true;
        } else if (velri_json_str_eq(k, "add_prefix_space") && vt == VELRI_JSON_BOOL) {
            if (velri_json_read_bool(r, &f.aps_val) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
            f.aps_set = true;
        } else if (velri_json_str_eq(k, "behavior") && vt == VELRI_JSON_STRING) {
            char bh[32] = {0};
            size_t bhlen = 0U;
            if (velri_json_read_string_buf(r, bh, sizeof(bh), &bhlen) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
            if (strcmp(bh, "Isolated") == 0) f.behavior = VELRI_SPLIT_ISOLATED;
            else if (strcmp(bh, "Removed") == 0) f.behavior = VELRI_SPLIT_REMOVED;
            else if (strcmp(bh, "MergedWithPrevious") == 0) f.behavior = VELRI_SPLIT_MERGED_WITH_PREVIOUS;
            else if (strcmp(bh, "MergedWithNext") == 0) f.behavior = VELRI_SPLIT_MERGED_WITH_NEXT;
            else if (strcmp(bh, "Contiguous") == 0) f.behavior = VELRI_SPLIT_CONTIGUOUS;
            else f.behavior_bad = true;
        } else if (velri_json_str_eq(k, "invert") && vt == VELRI_JSON_BOOL) {
            if (velri_json_read_bool(r, &f.invert) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
        } else if (velri_json_str_eq(k, "individual_digits") && vt == VELRI_JSON_BOOL) {
            if (velri_json_read_bool(r, &f.indiv_digits) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
        } else if (velri_json_str_eq(k, "start") && vt == VELRI_JSON_NUMBER) {
            if (velri_json_read_i64(r, &f.strip_start) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
        } else if (velri_json_str_eq(k, "pattern") && vt == VELRI_JSON_OBJECT) {
            velri_json_iter pit;
            if (velri_json_begin_object(r, &pit) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
            bool pmore = false;
            velri_json_str pk;
            while ((st = velri_json_next_member(r, &pit, &pk, &pmore)) == VELRI_RC_OK && pmore) {
                if (velri_json_str_eq(pk, "String") && velri_json_peek(r) == VELRI_JSON_STRING) {
                    if (velri_json_read_string_buf(r, f.pat_str, sizeof(f.pat_str), &f.pat_len) != VELRI_RC_OK) {
                        return VELRI_RC_ERR_INVALID;
                    }
                } else if (velri_json_str_eq(pk, "Regex") && velri_json_peek(r) == VELRI_JSON_STRING) {
                    velri_json_str rs;
                    if (velri_json_read_string(r, &rs) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
                    char *rbuf = nullptr;
                    size_t rlen = 0U;
                    velri_rc rc = decode_json_alloc(rs, &rbuf, &rlen);
                    if (rc != VELRI_RC_OK) return rc;
                    f.regex_mode = classify_pretok_regex(rbuf);
                    free(rbuf);
                } else if (velri_json_skip(r) != VELRI_RC_OK) {
                    return VELRI_RC_ERR_INVALID;
                }
            }
            if (st != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
        } else if (velri_json_str_eq(k, child_array_key) && vt == VELRI_JSON_ARRAY) {
            velri_json_iter ait;
            if (velri_json_begin_array(r, &ait) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
            bool amore = false;
            while ((st = velri_json_next_elem(r, &ait, &amore)) == VELRI_RC_OK && amore) {
                velri_rc rc =
                    parse_tok_pipe_tree(r, child_array_key, nullptr, visit, user, depth + 1U);
                if (rc != VELRI_RC_OK) return rc;
            }
            if (st != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
        } else if (velri_json_skip(r) != VELRI_RC_OK) {
            return VELRI_RC_ERR_INVALID;
        }
    }
    if (st != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
    visit(&f, user);
    return VELRI_RC_OK;
}

static void visit_norm_node(const tok_pipe_fields *f, void *user) {
    norm_parse_info *info = (norm_parse_info *)user;
    if (strcmp(f->typ, "Replace") == 0 && f->pat_len == 1U && f->pat_str[0] == ' ' &&
        f->content_len > 0U && f->content_len < sizeof(info->repl)) {
        info->saw_replace_space = true;
        memcpy(info->repl, f->content, f->content_len + 1U);
        info->repl_len = f->content_len;
    } else if (strcmp(f->typ, "NFC") == 0) {
        info->saw_nfc = true;
    } else if (strcmp(f->typ, "Prepend") == 0 && f->prepend_len > 0U &&
               f->prepend_len < sizeof(info->repl)) {
        info->saw_prepend = true;
        if (info->repl_len == 0U && !(f->prepend_len == 1U && f->prepend[0] == ' ')) {
            memcpy(info->repl, f->prepend, f->prepend_len + 1U);
            info->repl_len = f->prepend_len;
        }
    }
}

static void visit_pretok_node(const tok_pipe_fields *f, void *user) {
    pretok_parse_info *info = (pretok_parse_info *)user;
    if (f->regex_mode != VELRI_PRETOK_NONE) {
        /* Regex Split steps share one behavior in the typed source (a mixed pipeline is rejected). */
        if (f->behavior_bad) {
            info->split_bad_behavior = true;
        } else if (!info->saw_split) {
            info->saw_split = true;
            info->split_behavior = f->behavior;
            info->split_invert = f->invert;
        } else if (info->split_behavior != f->behavior || info->split_invert != f->invert) {
            info->split_conflict = true;
        }
    }
    if (f->regex_mode != VELRI_PRETOK_NONE &&
        (info->regex_mode == VELRI_PRETOK_NONE || info->regex_mode == VELRI_PRETOK_GPT2)) {
        info->regex_mode = f->regex_mode;
    }
    if (strcmp(f->typ, "ByteLevel") == 0) {
        info->saw_bytelevel = true;
        if (f->aps_set) {
            info->saw_add_prefix_space = true;
            info->add_prefix_space_val = f->aps_val;
        }
    } else if (strcmp(f->typ, "Metaspace") == 0) {
        info->saw_metaspace = true;
        if (f->repl_len > 0U && f->repl_len < sizeof(info->repl)) {
            memcpy(info->repl, f->repl, f->repl_len + 1U);
            info->repl_len = f->repl_len;
        }
        if (f->aps_set) {
            info->saw_add_prefix_space = true;
            info->add_prefix_space_val = f->aps_val;
        }
        if (f->prepend_never) info->saw_prepend_never = true;
        if (f->prepend_first) info->saw_prepend_first = true;
        if (f->prepend_always) info->saw_prepend_always = true;
    } else if (strcmp(f->typ, "Digits") == 0 && f->indiv_digits) {
        info->saw_individual_digits = true;
    }
}

static void visit_decoder_node(const tok_pipe_fields *f, void *user) {
    dec_parse_info *info = (dec_parse_info *)user;
    if (strcmp(f->typ, "ByteLevel") == 0) {
        info->saw_bytelevel = true;
    } else if (strcmp(f->typ, "Metaspace") == 0) {
        info->saw_metaspace = true;
        if (f->repl_len > 0U && f->repl_len < sizeof(info->repl)) {
            memcpy(info->repl, f->repl, f->repl_len + 1U);
            info->repl_len = f->repl_len;
        }
        if (f->prepend_never || (f->aps_set && !f->aps_val)) info->saw_meta_no_strip = true;
    } else if (strcmp(f->typ, "Replace") == 0 && f->pat_len > 0U && f->content_len == 1U &&
               f->content[0] == ' ' && f->pat_len < sizeof(info->repl)) {
        info->saw_replace_to_space = true;
        memcpy(info->repl, f->pat_str, f->pat_len + 1U);
        info->repl_len = f->pat_len;
    } else if (strcmp(f->typ, "ByteFallback") == 0) {
        info->saw_byte_fallback = true;
    } else if (strcmp(f->typ, "Strip") == 0 && strcmp(f->content, " ") == 0 && f->strip_start > 0) {
        info->saw_strip_leading_space = true;
    }
}

static void reconcile_tok_modes(hf_tok_source_buf *b, const norm_parse_info *norm,
                                const pretok_parse_info *pretok, const dec_parse_info *dec) {
    /* 1. Apply custom metaspace replacement character when explicitly declared. */
    if (pretok->repl_len > 0U) {
        hf_set_metaspace_repl(b, pretok->repl, pretok->repl_len);
    } else if (norm->repl_len > 0U) {
        hf_set_metaspace_repl(b, norm->repl, norm->repl_len);
    } else if (dec->repl_len > 0U) {
        hf_set_metaspace_repl(b, dec->repl, dec->repl_len);
    }
    if (dec->saw_byte_fallback) {
        b->byte_fallback = true;
    }
    if (pretok->saw_individual_digits) {
        b->split_digits_individual = true;
    }
    b->normalize_nfc = norm->saw_nfc;
    b->split_behavior = pretok->split_behavior;
    b->split_invert = pretok->split_invert;

    /* 2. Reconcile pre_tokenizer + normalizer + decoder cleanly (no premature GPT2 default!). */
    if (pretok->saw_bytelevel || dec->saw_bytelevel) {
        b->dec_mode = VELRI_DEC_BYTELEVEL;
        b->pretok_mode = (pretok->regex_mode != VELRI_PRETOK_NONE) ? pretok->regex_mode
                                                                   : VELRI_PRETOK_GPT2;
        b->prefix_scheme = (pretok->saw_add_prefix_space && pretok->add_prefix_space_val)
                               ? VELRI_PREFIX_ALWAYS
                               : VELRI_PREFIX_NONE;
        b->dec_strip_prefix = false;
    } else if (pretok->saw_metaspace || norm->saw_replace_space || dec->saw_metaspace ||
               dec->saw_replace_to_space) {
        b->pretok_mode = (pretok->regex_mode != VELRI_PRETOK_NONE) ? pretok->regex_mode
                                                                   : VELRI_PRETOK_METASPACE;
        b->dec_mode = VELRI_DEC_METASPACE;
        if (pretok->saw_metaspace) {
            bool disabled = pretok->saw_prepend_never ||
                            (pretok->saw_add_prefix_space && !pretok->add_prefix_space_val);
            b->prefix_scheme = disabled ? VELRI_PREFIX_NONE
                               : (pretok->saw_prepend_first && !pretok->saw_prepend_always)
                                   ? VELRI_PREFIX_FIRST
                                   : VELRI_PREFIX_ALWAYS;
            b->dec_strip_prefix = !disabled;
        } else {
            /* SentencePiece style (pre_tokenizer: null + normalizer Replace/Prepend + decoder). */
            b->prefix_scheme = norm->saw_prepend ? VELRI_PREFIX_PREPEND : VELRI_PREFIX_NONE;
            b->dec_strip_prefix = dec->saw_strip_leading_space || norm->saw_prepend;
        }
        if (dec->saw_meta_no_strip) {
            b->dec_strip_prefix = false;
        } else if (dec->saw_strip_leading_space) {
            b->dec_strip_prefix = true;
        }
    } else if (pretok->regex_mode != VELRI_PRETOK_NONE) {
        b->pretok_mode = pretok->regex_mode;
        b->dec_mode = VELRI_DEC_RAW;
    } else if (!pretok->saw_null) {
        /* Backward-compatible fallback for minimal GPT-2 JSONs that omit pre_tokenizer & decoder. */
        b->pretok_mode = VELRI_PRETOK_GPT2;
        b->dec_mode = VELRI_DEC_BYTELEVEL;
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

static void tok_set_metaspace_repl(struct velri_tokenizer *t, const char *s, size_t len) {
    if (!t || !s || len == 0U || len >= sizeof(t->metaspace_repl)) {
        return;
    }
    memcpy(t->metaspace_repl, s, len);
    t->metaspace_repl[len] = '\0';
    t->metaspace_repl_len = len;
}

velri_rc velri_tokenizer_build_from_source(const velri_tokenizer_source *src,
                                           velri_tokenizer **out_tok, char *err_msg,
                                           size_t err_cap) {
    if (err_msg && err_cap > 0U) err_msg[0] = '\0';
    if (!src || !out_tok) return VELRI_RC_ERR_INVALID;
    *out_tok = nullptr;

    if (!src->vocab || src->num_vocab == 0U || (src->num_merges > 0U && !src->merges) ||
        src->num_eos_ids > VELRI_TOK_MAX_EOS_IDS || (src->num_eos_ids > 0U && !src->eos_ids) ||
        (unsigned)src->pretok_mode > (unsigned)VELRI_PRETOK_METASPACE ||
        (unsigned)src->dec_mode > (unsigned)VELRI_DEC_METASPACE ||
        (unsigned)src->split_behavior > (unsigned)VELRI_SPLIT_CONTIGUOUS ||
        (unsigned)src->prefix_scheme > (unsigned)VELRI_PREFIX_PREPEND) {
        velri_set_errf(err_msg, err_cap, "tokenizer: invalid typed tokenizer source");
        return VELRI_RC_ERR_INVALID;
    }

    struct velri_tokenizer *t = (struct velri_tokenizer *)calloc(1U, sizeof(*t));
    if (!t) return VELRI_RC_ERR_NOMEM;
    t->bos_id = src->bos_id;
    t->unk_id = src->unk_id;
    t->pretok_mode = src->pretok_mode;
    t->dec_mode = src->dec_mode;
    t->split_digits_individual = src->split_digits_individual;
    t->split_behavior = src->split_behavior;
    t->split_invert = src->split_invert;
    t->normalize_nfc = src->normalize_nfc;
    t->prefix_scheme = src->prefix_scheme;
    t->dec_strip_prefix = src->dec_strip_prefix;
    t->byte_fallback = src->byte_fallback;
    memcpy(t->metaspace_repl, "\xE2\x96\x81", 4U);
    t->metaspace_repl_len = 3U;
    if (src->metaspace_repl && src->metaspace_repl_len > 0U) {
        if (src->metaspace_repl_len >= sizeof(t->metaspace_repl)) {
            velri_set_errf(err_msg, err_cap, "tokenizer: metaspace replacement too long");
            velri_tokenizer_destroy(t);
            return VELRI_RC_ERR_INVALID;
        }
        tok_set_metaspace_repl(t, src->metaspace_repl, src->metaspace_repl_len);
    }
    for (uint32_t b = 0U; b < 256U; ++b) t->added_head[b] = UINT32_MAX;

    velri_rc rc = VELRI_RC_OK;
    char *concat_buf = nullptr;
    size_t concat_cap = 0U;

    for (size_t i = 0U; i < src->num_vocab; ++i) {
        const velri_tok_vocab_entry *e = &src->vocab[i];
        if (e->id < 0 || (e->len > 0U && !e->text)) {
            velri_set_errf(err_msg, err_cap, "tokenizer: invalid vocab entry %zu", i);
            rc = VELRI_RC_ERR_INVALID;
            goto fail;
        }
        bool is_special = (e->flags & VELRI_TOK_FLAG_SPECIAL) != 0U;
        bool is_added = (e->flags & VELRI_TOK_FLAG_ADDED) != 0U;
        rc = add_piece(t, e->id, e->text, e->len, is_added, is_special);
        if (rc != VELRI_RC_OK) goto fail;

        if (is_added && e->len > 0U) {
            if (t->num_added == t->cap_added) {
                uint32_t nc = t->cap_added ? t->cap_added * 2U : 32U;
                velri_tok_added *na =
                    (velri_tok_added *)realloc(t->added, (size_t)nc * sizeof(*t->added));
                if (!na) {
                    rc = VELRI_RC_ERR_NOMEM;
                    goto fail;
                }
                t->added = na;
                t->cap_added = nc;
            }
            char *copy = (char *)malloc(e->len + 1U);
            if (!copy) {
                rc = VELRI_RC_ERR_NOMEM;
                goto fail;
            }
            memcpy(copy, e->text, e->len);
            copy[e->len] = '\0';
            t->added[t->num_added++] = (velri_tok_added){
                .id = e->id,
                .content = copy,
                .len = e->len,
                .special = is_special,
                .lstrip = (e->flags & VELRI_TOK_FLAG_LSTRIP) != 0U,
                .rstrip = (e->flags & VELRI_TOK_FLAG_RSTRIP) != 0U,
            };
        }
    }
    if (t->vocab_count == 0U) {
        velri_set_errf(err_msg, err_cap, "tokenizer: empty vocabulary");
        rc = VELRI_RC_ERR_INVALID;
        goto fail;
    }

    for (uint32_t i = 0U; i < src->num_eos_ids; ++i) {
        eos_list_add(t->eos_ids, &t->num_eos_ids, src->eos_ids[i]);
    }
    if (src->chat_template && src->chat_template_len > 0U) {
        t->chat_template = (char *)malloc(src->chat_template_len + 1U);
        if (!t->chat_template) {
            rc = VELRI_RC_ERR_NOMEM;
            goto fail;
        }
        memcpy(t->chat_template, src->chat_template, src->chat_template_len);
        t->chat_template[src->chat_template_len] = '\0';
    }

    rc = build_vocab_hash(t);
    if (rc != VELRI_RC_OK) goto fail;

    if (src->num_merges > 0U) {
        uint32_t mcap = 64U;
        while ((size_t)mcap < src->num_merges * 2U) {
            if (mcap > UINT32_MAX / 2U) {
                rc = VELRI_RC_ERR_OVERFLOW;
                goto fail;
            }
            mcap *= 2U;
        }
        t->merges = (velri_tok_merge_slot *)calloc((size_t)mcap, sizeof(*t->merges));
        if (!t->merges) {
            rc = VELRI_RC_ERR_NOMEM;
            goto fail;
        }
        t->merges_cap = mcap;

        for (size_t i = 0U; i < src->num_merges; ++i) {
            const velri_tok_merge_entry *mp = &src->merges[i];
            if ((mp->left_len > 0U && !mp->left) || (mp->right_len > 0U && !mp->right)) {
                velri_set_errf(err_msg, err_cap, "tokenizer: invalid merge entry %zu", i);
                rc = VELRI_RC_ERR_INVALID;
                goto fail;
            }
            int32_t id_a = vocab_lookup(t, mp->left, mp->left_len);
            int32_t id_b = vocab_lookup(t, mp->right, mp->right_len);
            if (id_a < 0 || id_b < 0) continue;
            if (mp->left_len > SIZE_MAX - mp->right_len) {
                rc = VELRI_RC_ERR_OVERFLOW;
                goto fail;
            }
            size_t mlen = mp->left_len + mp->right_len;
            if (mlen > concat_cap) {
                size_t nc = concat_cap ? concat_cap * 2U : 256U;
                while (nc < mlen) {
                    if (nc > SIZE_MAX / 2U) {
                        rc = VELRI_RC_ERR_OVERFLOW;
                        goto fail;
                    }
                    nc *= 2U;
                }
                char *nb = (char *)realloc(concat_buf, nc);
                if (!nb) {
                    rc = VELRI_RC_ERR_NOMEM;
                    goto fail;
                }
                concat_buf = nb;
                concat_cap = nc;
            }
            if (mp->left_len > 0U) memcpy(concat_buf, mp->left, mp->left_len);
            if (mp->right_len > 0U) memcpy(concat_buf + mp->left_len, mp->right, mp->right_len);
            int32_t mid = vocab_lookup(t, concat_buf, mlen);
            uint32_t rank = src->has_explicit_merge_ranks ? mp->rank : (uint32_t)i;
            if (mid >= 0) merge_insert(t, id_a, id_b, rank, mid);
        }
    }
    free(concat_buf);
    concat_buf = nullptr;

    rc = build_added_index(t);
    if (rc != VELRI_RC_OK) goto fail;

    *out_tok = t;
    return VELRI_RC_OK;

fail:
    free(concat_buf);
    velri_tokenizer_destroy(t);
    return rc;
}

static velri_rc hf_build_vocab_lookup(hf_tok_source_buf *b) {
    uint32_t max_id = 0U;
    for (size_t i = 0U; i < b->n_vocab; ++i) {
        if ((uint32_t)b->vocab_out[i].id > max_id) {
            max_id = (uint32_t)b->vocab_out[i].id;
        }
    }
    if (max_id >= (uint32_t)INT32_MAX) return VELRI_RC_ERR_OVERFLOW;
    size_t id_slots = (size_t)max_id + 1U;
    uint32_t *by_id = (uint32_t *)calloc(id_slots, sizeof(uint32_t));
    if (!by_id) return VELRI_RC_ERR_NOMEM;

    uint32_t distinct = 0U;
    for (size_t i = 0U; i < b->n_vocab; ++i) {
        uint32_t uid = (uint32_t)b->vocab_out[i].id;
        bool is_added = (b->vocab_out[i].flags & VELRI_TOK_FLAG_ADDED) != 0U;
        if (by_id[uid] == 0U) {
            by_id[uid] = (uint32_t)(i + 1U);
            distinct++;
        } else if (is_added) {
            by_id[uid] = (uint32_t)(i + 1U);
        }
    }

    uint32_t cap = 64U;
    uint32_t need = distinct ? distinct : 1U;
    while (cap < need * 2U) {
        if (cap > UINT32_MAX / 2U) {
            free(by_id);
            return VELRI_RC_ERR_OVERFLOW;
        }
        cap *= 2U;
    }
    uint32_t *buckets = (uint32_t *)calloc((size_t)cap, sizeof(uint32_t));
    if (!buckets) {
        free(by_id);
        return VELRI_RC_ERR_NOMEM;
    }
    uint32_t mask = cap - 1U;
    for (size_t uid = 0U; uid < id_slots; ++uid) {
        if (by_id[uid] == 0U) continue;
        uint32_t vidx = by_id[uid] - 1U;
        const velri_tok_vocab_entry *e = &b->vocab_out[vidx];
        uint32_t slot = (uint32_t)(fnv1a_64_bytes(e->text, e->len) & mask);
        bool dup = false;
        while (buckets[slot] != 0U) {
            const velri_tok_vocab_entry *ex = &b->vocab_out[buckets[slot] - 1U];
            if (ex->len == e->len && (e->len == 0U || memcmp(ex->text, e->text, e->len) == 0)) {
                dup = true;
                break;
            }
            slot = (slot + 1U) & mask;
        }
        if (!dup) buckets[slot] = vidx + 1U;
    }
    free(by_id);
    b->lookup_buckets = buckets;
    b->lookup_cap = cap;
    return VELRI_RC_OK;
}

static int32_t hf_vocab_lookup(const hf_tok_source_buf *b, const char *s, size_t len) {
    if (!b->lookup_buckets || b->lookup_cap == 0U) return -1;
    uint32_t mask = b->lookup_cap - 1U;
    uint32_t slot = (uint32_t)(fnv1a_64_bytes(s, len) & mask);
    while (b->lookup_buckets[slot] != 0U) {
        const velri_tok_vocab_entry *e = &b->vocab_out[b->lookup_buckets[slot] - 1U];
        if (e->len == len && (len == 0U || memcmp(e->text, s, len) == 0)) {
            return e->id;
        }
        slot = (slot + 1U) & mask;
    }
    return -1;
}

static bool read_hf_token_string(velri_json_reader *r, char *out, size_t out_cap, size_t *out_len) {
    velri_json_type vt = velri_json_peek(r);
    if (vt == VELRI_JSON_STRING) {
        return velri_json_read_string_buf(r, out, out_cap, out_len) == VELRI_RC_OK;
    }
    if (vt == VELRI_JSON_OBJECT) {
        velri_json_iter oit;
        if (velri_json_begin_object(r, &oit) != VELRI_RC_OK) return false;
        bool got = false;
        bool more = false;
        velri_json_str k;
        while (velri_json_next_member(r, &oit, &k, &more) == VELRI_RC_OK && more) {
            if (velri_json_str_eq(k, "content") && velri_json_peek(r) == VELRI_JSON_STRING) {
                if (velri_json_read_string_buf(r, out, out_cap, out_len) == VELRI_RC_OK) got = true;
            } else {
                (void)velri_json_skip(r);
            }
        }
        return got;
    }
    (void)velri_json_skip(r);
    return false;
}

static void apply_bos_eos_obj(hf_tok_source_buf *b, velri_json_reader *r, uint32_t depth) {
    if (depth > 4U) {
        (void)velri_json_skip(r);
        return;
    }
    velri_json_iter it;
    if (velri_json_begin_object(r, &it) != VELRI_RC_OK) return;
    bool more = false;
    velri_json_str k;
    while (velri_json_next_member(r, &it, &k, &more) == VELRI_RC_OK && more) {
        if (velri_json_str_eq(k, "text_config") && velri_json_peek(r) == VELRI_JSON_OBJECT) {
            apply_bos_eos_obj(b, r, depth + 1U);
        } else if (velri_json_str_eq(k, "bos_token_id")) {
            velri_json_type bt = velri_json_peek(r);
            if (bt == VELRI_JSON_NUMBER) {
                int64_t v = -1;
                if (velri_json_read_i64(r, &v) == VELRI_RC_OK && v >= 0 && v <= INT32_MAX) {
                    b->bos_id = (int32_t)v;
                    b->bos_explicit_null = false;
                }
            } else if (bt == VELRI_JSON_NULL) {
                if (velri_json_read_null(r) == VELRI_RC_OK) {
                    b->bos_id = -1;
                    b->bos_explicit_null = true;
                }
            } else {
                (void)velri_json_skip(r);
            }
        } else if (velri_json_str_eq(k, "add_bos_token") && velri_json_peek(r) == VELRI_JSON_BOOL) {
            bool ab = true;
            if (velri_json_read_bool(r, &ab) == VELRI_RC_OK) {
                b->has_add_bos_token = true;
                b->add_bos_token = ab;
                if (!ab) {
                    b->bos_id = -1;
                }
            }
        } else if (velri_json_str_eq(k, "bos_token")) {
            char tok_s[128] = {0};
            size_t tok_l = 0U;
            if (velri_json_peek(r) == VELRI_JSON_NULL) {
                (void)velri_json_read_null(r);
                b->bos_id = -1;
                b->bos_explicit_null = true;
            } else if (read_hf_token_string(r, tok_s, sizeof(tok_s), &tok_l) && tok_l > 0U &&
                       b->bos_id < 0 && !b->bos_explicit_null &&
                       !(b->has_add_bos_token && !b->add_bos_token)) {
                int32_t bid = hf_vocab_lookup(b, tok_s, tok_l);
                if (bid >= 0) b->bos_id = bid;
            }
        } else if (velri_json_str_eq(k, "eos_token_id")) {
            velri_json_type et = velri_json_peek(r);
            if (et == VELRI_JSON_NUMBER) {
                int64_t v = -1;
                if (velri_json_read_i64(r, &v) == VELRI_RC_OK && v >= 0 && v <= INT32_MAX) {
                    hf_add_explicit_eos_id(b, (int32_t)v);
                }
            } else if (et == VELRI_JSON_ARRAY) {
                velri_json_iter ait;
                if (velri_json_begin_array(r, &ait) == VELRI_RC_OK) {
                    bool amore = false;
                    while (velri_json_next_elem(r, &ait, &amore) == VELRI_RC_OK && amore) {
                        int64_t v = -1;
                        if (velri_json_read_i64(r, &v) == VELRI_RC_OK && v >= 0 && v <= INT32_MAX) {
                            hf_add_explicit_eos_id(b, (int32_t)v);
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
                int32_t eid = hf_vocab_lookup(b, tok_s, tok_l);
                if (eid >= 0) hf_add_explicit_eos_id(b, eid);
            }
        } else if (velri_json_str_eq(k, "chat_template") && !b->chat_template &&
                   velri_json_peek(r) == VELRI_JSON_STRING) {
            velri_json_str cts;
            if (velri_json_read_string(r, &cts) == VELRI_RC_OK) {
                (void)decode_json_alloc(cts, &b->chat_template, &b->chat_template_len);
            }
        } else {
            (void)velri_json_skip(r);
        }
    }
}

static void apply_bos_eos_json(hf_tok_source_buf *b, const char *json, size_t len) {
    if (!json || len == 0U) return;
    velri_json_reader r;
    velri_json_init(&r, json, len);
    apply_bos_eos_obj(b, &r, 0U);
}

static velri_rc hf_parse_tokenizer_source(const velri_format_metadata *meta, hf_tok_source_buf *b,
                                          char *err_msg, size_t err_cap) {
    memset(b, 0, sizeof(*b));
    b->bos_id = -1;
    b->unk_id = -1;
    b->pretok_mode = VELRI_PRETOK_NONE;
    b->dec_mode = VELRI_DEC_RAW;
    memcpy(b->metaspace_repl, "\xE2\x96\x81", 4U);
    b->metaspace_repl_len = 3U;

    velri_json_reader r;
    velri_json_init(&r, meta->tokenizer_json, meta->tokenizer_len);
    velri_json_iter it;
    if (velri_json_begin_object(&r, &it) != VELRI_RC_OK) {
        velri_set_errf(err_msg, err_cap, "tokenizer: %s", r.err_msg);
        return VELRI_RC_ERR_INVALID;
    }

    norm_parse_info norm_info;
    memset(&norm_info, 0, sizeof(norm_info));
    pretok_parse_info pretok_info;
    memset(&pretok_info, 0, sizeof(pretok_info));
    dec_parse_info dec_info;
    memset(&dec_info, 0, sizeof(dec_info));
    bool seen_model = false;

    bool more = false;
    velri_json_str k;
    velri_rc st;
    velri_rc rc = VELRI_RC_OK;
    while ((st = velri_json_next_member(&r, &it, &k, &more)) == VELRI_RC_OK && more) {
        if (velri_json_str_eq(k, "model")) {
            if (seen_model) {
                velri_set_errf(err_msg, err_cap, "tokenizer: duplicate 'model' object");
                rc = VELRI_RC_ERR_INVALID;
            } else {
                seen_model = true;
                rc = parse_tokenizer_model(&r, b, err_msg, err_cap);
            }
        } else if (velri_json_str_eq(k, "added_tokens")) {
            if (velri_json_peek(&r) == VELRI_JSON_ARRAY) {
                rc = parse_added_tokens(&r, b);
            } else if (velri_json_skip(&r) != VELRI_RC_OK) {
                rc = VELRI_RC_ERR_INVALID;
            }
        } else if (velri_json_str_eq(k, "normalizer")) {
            rc = parse_tok_pipe_tree(&r, "normalizers", nullptr, visit_norm_node, &norm_info, 0U);
        } else if (velri_json_str_eq(k, "pre_tokenizer")) {
            rc = parse_tok_pipe_tree(&r, "pretokenizers", &pretok_info.saw_null, visit_pretok_node,
                                     &pretok_info, 0U);
        } else if (velri_json_str_eq(k, "decoder")) {
            rc = parse_tok_pipe_tree(&r, "decoders", nullptr, visit_decoder_node, &dec_info, 0U);
        } else if (velri_json_skip(&r) != VELRI_RC_OK) {
            rc = VELRI_RC_ERR_INVALID;
        }
        if (rc != VELRI_RC_OK) return rc;
    }
    if (st != VELRI_RC_OK || velri_json_finish(&r) != VELRI_RC_OK || !seen_model ||
        b->n_vocab == 0U) {
        velri_set_errf(err_msg, err_cap, "tokenizer: invalid or missing BPE model/vocab");
        return VELRI_RC_ERR_INVALID;
    }
    if (pretok_info.split_bad_behavior || pretok_info.split_conflict) {
        velri_set_errf(err_msg, err_cap,
                       "tokenizer: unsupported pre_tokenizer (unknown Split behavior, or regex "
                       "Split steps with different behavior/invert)");
        return VELRI_RC_ERR_INVALID;
    }
    reconcile_tok_modes(b, &norm_info, &pretok_info, &dec_info);

    b->vocab_out = (velri_tok_vocab_entry *)calloc(b->n_vocab, sizeof(*b->vocab_out));
    if (!b->vocab_out) return VELRI_RC_ERR_NOMEM;
    for (size_t i = 0U; i < b->n_vocab; ++i) {
        const hf_raw_vocab *rv = &b->raw_vocab[i];
        b->vocab_out[i] = (velri_tok_vocab_entry){
            .id = rv->id,
            .text = (rv->text_len > 0U) ? (b->arena + rv->text_off) : "",
            .len = rv->text_len,
            .flags = rv->flags,
        };
    }
    if (b->n_merges > 0U) {
        b->merges_out = (velri_tok_merge_entry *)calloc(b->n_merges, sizeof(*b->merges_out));
        if (!b->merges_out) return VELRI_RC_ERR_NOMEM;
        for (size_t i = 0U; i < b->n_merges; ++i) {
            const hf_raw_merge *rm = &b->raw_merges[i];
            b->merges_out[i] = (velri_tok_merge_entry){
                .left = (rm->a_len > 0U) ? (b->arena + rm->a_off) : "",
                .left_len = rm->a_len,
                .right = (rm->b_len > 0U) ? (b->arena + rm->b_off) : "",
                .right_len = rm->b_len,
                .rank = (uint32_t)i,
            };
        }
    }

    rc = hf_build_vocab_lookup(b);
    if (rc != VELRI_RC_OK) return rc;

    if (b->unk_token && b->unk_len > 0U) {
        int32_t uid = hf_vocab_lookup(b, b->unk_token, b->unk_len);
        if (uid >= 0) b->unk_id = uid;
    }
    if (meta->chat_template && meta->chat_template_len > 0U) {
        b->chat_template = (char *)malloc(meta->chat_template_len + 1U);
        if (!b->chat_template) return VELRI_RC_ERR_NOMEM;
        memcpy(b->chat_template, meta->chat_template, meta->chat_template_len);
        b->chat_template[meta->chat_template_len] = '\0';
        b->chat_template_len = meta->chat_template_len;
    }
    apply_bos_eos_json(b, meta->config_json, meta->config_len);
    apply_bos_eos_json(b, meta->generation_config_json, meta->generation_config_len);
    apply_bos_eos_json(b, meta->tokenizer_config_json, meta->tokenizer_config_len);

    b->src = (velri_tokenizer_source){
        .vocab = b->vocab_out,
        .num_vocab = b->n_vocab,
        .merges = b->merges_out,
        .num_merges = b->n_merges,
        .has_explicit_merge_ranks = false,
        .pretok_mode = b->pretok_mode,
        .dec_mode = b->dec_mode,
        .split_digits_individual = b->split_digits_individual,
        .split_behavior = b->split_behavior,
        .split_invert = b->split_invert,
        .metaspace_repl = b->metaspace_repl,
        .metaspace_repl_len = b->metaspace_repl_len,
        .normalize_nfc = b->normalize_nfc,
        .prefix_scheme = b->prefix_scheme,
        .dec_strip_prefix = b->dec_strip_prefix,
        .byte_fallback = b->byte_fallback,
        .bos_id = b->bos_id,
        .unk_id = b->unk_id,
        .eos_ids = b->num_eos_ids > 0U ? b->eos_ids : nullptr,
        .num_eos_ids = b->num_eos_ids,
        .chat_template = b->chat_template,
        .chat_template_len = b->chat_template_len,
    };
    return VELRI_RC_OK;
}

velri_rc velri_tokenizer_load_from_json(const char *json, size_t json_len,
                                        velri_tokenizer **out_tok, char *err_msg, size_t err_cap) {
    if (err_msg && err_cap > 0U) err_msg[0] = '\0';
    if (!out_tok || !json || json_len == 0U) {
        return VELRI_RC_ERR_INVALID;
    }
    *out_tok = nullptr;

    velri_format_metadata meta;
    memset(&meta, 0, sizeof(meta));
    meta.tokenizer_json = json;
    meta.tokenizer_len = json_len;

    hf_tok_source_buf buf;
    velri_rc rc = hf_parse_tokenizer_source(&meta, &buf, err_msg, err_cap);
    if (rc == VELRI_RC_OK) {
        rc = velri_tokenizer_build_from_source(&buf.src, out_tok, err_msg, err_cap);
    }
    hf_tok_source_free(&buf);
    return rc;
}

velri_rc velri_tokenizer_load_from_metadata(const velri_format_metadata *meta,
                                            velri_tokenizer **out_tok, char *err_msg,
                                            size_t err_cap) {
    if (err_msg && err_cap > 0U) err_msg[0] = '\0';
    if (!meta || !out_tok) return VELRI_RC_ERR_INVALID;
    *out_tok = nullptr;

    if (meta->tokenizer_source != nullptr) {
        velri_tokenizer_source src = *meta->tokenizer_source;
        if ((!src.chat_template || src.chat_template_len == 0U) &&
            meta->chat_template && meta->chat_template_len > 0U) {
            src.chat_template = meta->chat_template;
            src.chat_template_len = meta->chat_template_len;
        }
        return velri_tokenizer_build_from_source(&src, out_tok, err_msg, err_cap);
    }
    if (!meta->tokenizer_json || meta->tokenizer_len == 0U) {
        velri_set_errf(err_msg, err_cap,
                       "container provides neither typed tokenizer source nor 'tokenizer' JSON");
        return VELRI_RC_ERR_NOT_FOUND;
    }

    hf_tok_source_buf buf;
    velri_rc rc = hf_parse_tokenizer_source(meta, &buf, err_msg, err_cap);
    if (rc == VELRI_RC_OK) {
        rc = velri_tokenizer_build_from_source(&buf.src, out_tok, err_msg, err_cap);
    }
    hf_tok_source_free(&buf);
    return rc;
}

velri_rc velri_tokenizer_load_from_file(const char *path, velri_tokenizer **out_tok,
                                        char *err_msg, size_t err_cap) {
    if (err_msg && err_cap > 0U) err_msg[0] = '\0';
    if (!path || path[0] == '\0' || !out_tok) return VELRI_RC_ERR_INVALID;
    *out_tok = nullptr;

    const velri_format_vtable *vt = nullptr;
    velri_rc rc = velri_format_probe_file(path, &vt, err_msg, err_cap);
    if (rc != VELRI_RC_OK) return rc;
    if (!vt->read_metadata) return VELRI_RC_ERR_UNSUPPORTED;

    velri_format_reader *rd = nullptr;
    rc = vt->open(path, &rd, err_msg, err_cap);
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
    const char *text_base;
    const velri_byte_range *untrusted;
    size_t num_untrusted;
    bool untrusted_sorted;
    int32_t *out_ids;
    size_t out_cap;
    size_t count;
    bool prefix_pending; /* the next piece starts a segment that gets the implicit prefix */
    bool parse_special;
    bool cur_piece_allow_special;
    /* The current segment was NFC-normalized into `nfc.out`, so piece addresses no longer map to
     * input offsets: trust is decided once per segment. */
    bool seg_normalized;
    bool seg_untrusted;
    velri_tok_nfc_scratch nfc;

    char *work_buf;
    size_t work_cap;
    bpe_node *nodes;
    size_t nodes_cap;
    bpe_heap_item *heap;
    size_t heap_len;
    size_t heap_cap;
} encode_ctx;

/* Byte length of the Unicode White_Space character (Rust `char::is_whitespace`, which HF
 * `lstrip`/`rstrip` use) at the start of `s`, 0 if there is none. All White_Space code points
 * are at most three UTF-8 bytes. */
static size_t white_space_at(const char *s, size_t rem) {
    uint8_t b0 = (uint8_t)s[0];
    if (b0 < 0x80U) {
        return velri_unicode_is_space(b0) ? 1U : 0U;
    }
    if ((b0 & 0xE0U) == 0xC0U && rem >= 2U && ((uint8_t)s[1] & 0xC0U) == 0x80U) {
        uint32_t cp = ((uint32_t)(b0 & 0x1FU) << 6) | ((uint8_t)s[1] & 0x3FU);
        return (cp >= 0x80U && velri_unicode_is_space(cp)) ? 2U : 0U;
    }
    if ((b0 & 0xF0U) == 0xE0U && rem >= 3U && ((uint8_t)s[1] & 0xC0U) == 0x80U &&
        ((uint8_t)s[2] & 0xC0U) == 0x80U) {
        uint32_t cp = ((uint32_t)(b0 & 0x0FU) << 12) | ((uint32_t)((uint8_t)s[1] & 0x3FU) << 6) |
                      ((uint8_t)s[2] & 0x3FU);
        return (cp >= 0x800U && velri_unicode_is_space(cp)) ? 3U : 0U;
    }
    return 0U;
}

/* Length of the White_Space character that ends the `len` bytes at `s`, 0 if none. */
static size_t white_space_before(const char *s, size_t len) {
    for (size_t n = 1U; n <= 3U && n <= len; ++n) {
        if (white_space_at(s + len - n, n) == n) {
            return n;
        }
    }
    return 0U;
}

static bool span_overlaps_untrusted(size_t start, size_t end, const velri_byte_range *ranges,
                                    size_t num_ranges, bool sorted) {
    if (num_ranges == 0U || start >= end) return false;
    if (sorted) {
        size_t lo = 0U;
        size_t hi = num_ranges;
        while (lo < hi) {
            size_t mid = lo + (hi - lo) / 2U;
            if (ranges[mid].end <= start) {
                lo = mid + 1U;
            } else {
                hi = mid;
            }
        }
        return (lo < num_ranges && ranges[lo].start < end);
    }
    for (size_t i = 0U; i < num_ranges; ++i) {
        if (ranges[i].start < ranges[i].end && ranges[i].start < end && ranges[i].end > start) {
            return true;
        }
    }
    return false;
}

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

static velri_rc bpe_try_push_pair(encode_ctx *ec, uint32_t left, int32_t right) {
    if (right < 0) return VELRI_RC_OK;
    uint32_t rank = 0U;
    int32_t mid = -1;
    if (!merge_lookup(ec->tok, ec->nodes[left].id, ec->nodes[right].id, &rank, &mid)) {
        return VELRI_RC_OK;
    }
    if (!ec->cur_piece_allow_special && mid >= 0 && (uint32_t)mid < ec->tok->vocab_cap &&
        ec->tok->pieces[mid].is_special) {
        return VELRI_RC_OK;
    }
    return bpe_heap_push(ec, (bpe_heap_item){
                                 .rank = rank,
                                 .left = left,
                                 .left_ver = ec->nodes[left].ver,
                                 .right_ver = ec->nodes[right].ver,
                                 .merged_id = mid,
                             });
}

static velri_rc bpe_encode_piece(const char *piece, size_t piece_len, void *user) {
    encode_ctx *ec = (encode_ctx *)user;
    const struct velri_tokenizer *t = ec->tok;
    if (piece_len == 0U) return VELRI_RC_OK;

    if (ec->seg_normalized) {
        ec->cur_piece_allow_special = ec->parse_special && !ec->seg_untrusted;
    } else {
        size_t piece_start = ec->text_base ? (size_t)(piece - ec->text_base) : 0U;
        ec->cur_piece_allow_special =
            ec->parse_special &&
            !span_overlaps_untrusted(piece_start, piece_start + piece_len, ec->untrusted,
                                     ec->num_untrusted, ec->untrusted_sorted);
    }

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
        if (ec->prefix_pending) {
            ec->prefix_pending = false;
            if (t->prefix_scheme == VELRI_PREFIX_PREPEND || piece[0] != ' ') {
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
        if (ec->prefix_pending) {
            ec->prefix_pending = false;
            bool starts_meta =
                (piece[0] == ' ') ||
                (piece_len >= repl_len && memcmp(piece, repl, repl_len) == 0);
            if (t->prefix_scheme == VELRI_PREFIX_PREPEND || !starts_meta) {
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
        ec->prefix_pending = false;
        memcpy(ec->work_buf, piece, piece_len);
        wlen = piece_len;
    }

    /* Fast path: whole transformed piece is already a single vocab entry!
     * When `cur_piece_allow_special` is false, never emit a special token via fast path,
     * while allowing non-special added pieces (e.g. Gemma 3 indentation/newline tokens). */
    int32_t whole = vocab_lookup(t, ec->work_buf, wlen);
    if (whole >= 0 && (ec->cur_piece_allow_special || !t->pieces[whole].is_special)) {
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
        if (sid >= 0 && !ec->cur_piece_allow_special && t->pieces[sid].is_special) {
            sid = -1;
        }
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
        velri_rc hrc = bpe_try_push_pair(ec, (uint32_t)i, (int32_t)(i + 1U));
        if (hrc != VELRI_RC_OK) return hrc;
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
        if (next >= 0) ec->nodes[next].prev = (int32_t)cur.left;

        if (ln->prev >= 0) {
            velri_rc hrc = bpe_try_push_pair(ec, (uint32_t)ln->prev, (int32_t)cur.left);
            if (hrc != VELRI_RC_OK) return hrc;
        }
        velri_rc hrc = bpe_try_push_pair(ec, cur.left, next);
        if (hrc != VELRI_RC_OK) return hrc;
    }

    for (int32_t i = 0; i >= 0; i = ec->nodes[i].next) {
        if (ec->nodes[i].alive) {
            emit_tok(ec, ec->nodes[i].id);
        }
    }
    return VELRI_RC_OK;
}

velri_rc velri_tokenize(const velri_tokenizer *tok, const char *text, size_t text_len,
                        uint32_t flags, const velri_byte_range *untrusted_ranges,
                        size_t num_untrusted, int32_t *out_ids, size_t out_cap, size_t *out_len) {
    const uint32_t valid_flags = VELRI_TOKENIZE_ADD_BOS | VELRI_TOKENIZE_PARSE_SPECIAL;
    if (!tok || !out_len || (text_len > 0U && !text) || (num_untrusted > 0U && !untrusted_ranges) ||
        (flags & ~valid_flags) != 0U) {
        return VELRI_RC_ERR_INVALID;
    }
    bool untrusted_sorted = true;
    size_t prev_end = 0U;
    for (size_t i = 0U; i < num_untrusted; ++i) {
        size_t s = untrusted_ranges[i].start;
        size_t e = untrusted_ranges[i].end;
        if (s > e || e > text_len) {
            return VELRI_RC_ERR_INVALID;
        }
        if (s == e || (i > 0U && s < prev_end)) {
            untrusted_sorted = false;
        }
        prev_end = e;
    }
    *out_len = 0U;

    const bool add_bos = (flags & VELRI_TOKENIZE_ADD_BOS) != 0U;
    const bool parse_special = (flags & VELRI_TOKENIZE_PARSE_SPECIAL) != 0U;

    encode_ctx ec = {
        .tok = tok,
        .text_base = text,
        .untrusted = untrusted_ranges,
        .num_untrusted = num_untrusted,
        .untrusted_sorted = untrusted_sorted,
        .out_ids = out_ids,
        .out_cap = out_cap,
        .count = 0U,
        .parse_special = parse_special,
        .cur_piece_allow_special = parse_special && num_untrusted == 0U,
    };

    if (add_bos && tok->bos_id >= 0) {
        emit_tok(&ec, tok->bos_id);
    }

    /* Split around added/special tokens via 256-bucket first-byte index (longest match first):
     * non-special added tokens match everywhere; special tokens match only when
     * `VELRI_TOKENIZE_PARSE_SPECIAL` is set and the whole match lies outside `untrusted_ranges`. */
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
                        bool allowed = !at->special ||
                                       (parse_special &&
                                        !span_overlaps_untrusted(p, p + at->len, untrusted_ranges,
                                                                 num_untrusted, untrusted_sorted));
                        if (allowed) {
                            next_hit = p;
                            hit_tok = at;
                            break;
                        }
                    }
                    idx = tok->added_next[idx];
                }
                if (hit_tok) break;
            }
        }

        size_t span_end = next_hit;
        if (hit_tok && hit_tok->lstrip) {
            size_t ws;
            while (span_end > pos && (ws = white_space_before(text + pos, span_end - pos)) != 0U) {
                span_end -= ws;
            }
        }
        if (span_end > pos) {
            ec.prefix_pending = tok->prefix_scheme == VELRI_PREFIX_ALWAYS ||
                                tok->prefix_scheme == VELRI_PREFIX_PREPEND ||
                                (tok->prefix_scheme == VELRI_PREFIX_FIRST && pos == 0U);
            const char *seg = text + pos;
            size_t seg_len = span_end - pos;
            ec.seg_normalized = false;
            if (tok->normalize_nfc && velri_tok_nfc_needed(seg, seg_len)) {
                rc = velri_tok_nfc(&ec.nfc, seg, seg_len, &seg_len);
                seg = ec.nfc.out;
                ec.seg_normalized = true;
                ec.seg_untrusted =
                    span_overlaps_untrusted(pos, span_end, untrusted_ranges, num_untrusted,
                                            untrusted_sorted);
            }
            if (rc == VELRI_RC_OK) {
                const velri_pretok_config pcfg = {
                    .mode = tok->pretok_mode,
                    .split_behavior = tok->split_behavior,
                    .split_invert = tok->split_invert,
                    .individual_digits = tok->split_digits_individual,
                };
                rc = velri_pretok_split(&pcfg, seg, seg_len, bpe_encode_piece, &ec);
            }
        }
        if (rc == VELRI_RC_OK && hit_tok) {
            emit_tok(&ec, hit_tok->id);
            pos = next_hit + hit_tok->len;
            if (hit_tok->rstrip) {
                size_t ws;
                while (pos < text_len && (ws = white_space_at(text + pos, text_len - pos)) != 0U) {
                    pos += ws;
                }
            }
        } else {
            pos = text_len;
        }
    }

    free(ec.work_buf);
    free(ec.nodes);
    free(ec.heap);
    velri_tok_nfc_free(&ec.nfc);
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
