#include "tokenizer/tok_pipe.h"
#include "tokenizer/tokenizer_internal.h"
#include "util/errf.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Token ID Vector Primitives
 * ============================================================================ */

void velri_tok_ids_init(velri_tok_ids *ids) {
    ids->data = nullptr;
    ids->len = 0U;
    ids->cap = 0U;
}

void velri_tok_ids_free(velri_tok_ids *ids) {
    if (!ids) return;
    free(ids->data);
    ids->data = nullptr;
    ids->len = 0U;
    ids->cap = 0U;
}

velri_rc velri_tok_ids_reserve(velri_tok_ids *ids, size_t extra) {
    if (extra > SIZE_MAX - ids->len) return VELRI_RC_ERR_OVERFLOW;
    size_t need = ids->len + extra;
    if (need <= ids->cap) return VELRI_RC_OK;
    size_t nc = ids->cap ? ids->cap * 2U : 64U;
    while (nc < need) {
        if (nc > SIZE_MAX / 2U) return VELRI_RC_ERR_OVERFLOW;
        nc *= 2U;
    }
    if (nc > SIZE_MAX / sizeof(int32_t)) return VELRI_RC_ERR_NOMEM;
    int32_t *nd = (int32_t *)realloc(ids->data, nc * sizeof(int32_t));
    if (!nd) return VELRI_RC_ERR_NOMEM;
    ids->data = nd;
    ids->cap = nc;
    return VELRI_RC_OK;
}

velri_rc velri_tok_ids_push(velri_tok_ids *ids, int32_t id) {
    velri_rc rc = velri_tok_ids_reserve(ids, 1U);
    if (rc != VELRI_RC_OK) return rc;
    ids->data[ids->len++] = id;
    return VELRI_RC_OK;
}

velri_rc velri_tok_ids_append(velri_tok_ids *ids, const int32_t *src, size_t count) {
    if (count == 0U) return VELRI_RC_OK;
    velri_rc rc = velri_tok_ids_reserve(ids, count);
    if (rc != VELRI_RC_OK) return rc;
    memcpy(ids->data + ids->len, src, count * sizeof(int32_t));
    ids->len += count;
    return VELRI_RC_OK;
}

/* ============================================================================
 * Vocabulary Storage & Hash Tables
 * ============================================================================ */

uint64_t velri_tok_fnv1a_64(const char *s, size_t len) {
    uint64_t h = UINT64_C(14695981039346656037);
    for (size_t i = 0U; i < len; ++i) {
        h = (h ^ (uint8_t)s[i]) * UINT64_C(1099511628211);
    }
    return h;
}

void velri_tok_eos_add(int32_t *eos_ids, uint32_t *num_eos_ids, int32_t id) {
    if (!eos_ids || !num_eos_ids || id < 0) return;
    for (uint32_t i = 0U; i < *num_eos_ids; ++i) {
        if (eos_ids[i] == id) return;
    }
    if (*num_eos_ids < VELRI_TOK_MAX_EOS_IDS) {
        eos_ids[(*num_eos_ids)++] = id;
    }
}

void velri_tok_vocab_init(velri_tok_vocab *v) {
    if (!v) return;
    memset(v, 0, sizeof(*v));
}

void velri_tok_vocab_free(velri_tok_vocab *v) {
    if (!v) return;
    free(v->pieces);
    free(v->arena);
    free(v->model_buckets);
    free(v->all_buckets);
    memset(v, 0, sizeof(*v));
}

static velri_rc vocab_arena_append(velri_tok_vocab *v, const char *s, size_t len,
                                   uint32_t *out_off) {
    if (len > UINT32_MAX - 1U || v->arena_len > (size_t)UINT32_MAX - len - 1U) {
        return VELRI_RC_ERR_OVERFLOW;
    }
    size_t need = v->arena_len + len + 1U;
    if (need > v->arena_cap) {
        size_t nc = v->arena_cap ? v->arena_cap * 2U : 4096U;
        while (nc < need) {
            if (nc > SIZE_MAX / 2U) return VELRI_RC_ERR_OVERFLOW;
            nc *= 2U;
        }
        char *na = (char *)realloc(v->arena, nc);
        if (!na) return VELRI_RC_ERR_NOMEM;
        v->arena = na;
        v->arena_cap = nc;
    }
    uint32_t off = (uint32_t)v->arena_len;
    if (len > 0U && s) memcpy(v->arena + off, s, len);
    v->arena[off + len] = '\0';
    v->arena_len = need;
    *out_off = off;
    return VELRI_RC_OK;
}

static velri_rc vocab_ensure_cap(velri_tok_vocab *v, uint32_t id) {
    if (id < v->cap) return VELRI_RC_OK;
    if (id >= (uint32_t)INT32_MAX) return VELRI_RC_ERR_OVERFLOW;
    uint32_t nc = v->cap ? v->cap * 2U : 1024U;
    while (nc <= id) {
        if (nc > UINT32_MAX / 2U) {
            nc = id + 1U;
            break;
        }
        nc *= 2U;
    }
    velri_tok_piece *np = (velri_tok_piece *)realloc(v->pieces, (size_t)nc * sizeof(*np));
    if (!np) return VELRI_RC_ERR_NOMEM;
    memset(np + v->cap, 0, (size_t)(nc - v->cap) * sizeof(*np));
    v->pieces = np;
    v->cap = nc;
    return VELRI_RC_OK;
}

velri_rc velri_tok_vocab_add(velri_tok_vocab *v, int32_t id, const char *s, size_t len,
                             bool in_model, bool is_added, bool is_special) {
    if (!v || id < 0 || (len > 0U && !s)) return VELRI_RC_ERR_INVALID;
    uint32_t uid = (uint32_t)id;
    velri_rc rc = vocab_ensure_cap(v, uid);
    if (rc != VELRI_RC_OK) return rc;
    if (uid + 1U > v->size) v->size = uid + 1U;

    if (v->pieces[uid].valid) {
        if (is_added) {
            uint32_t off = 0U;
            rc = vocab_arena_append(v, s, len, &off);
            if (rc != VELRI_RC_OK) return rc;
            v->pieces[uid].offset = off;
            v->pieces[uid].len = (uint32_t)len;
            v->pieces[uid].is_added = true;
        }
        v->pieces[uid].in_model |= in_model;
        v->pieces[uid].is_special |= is_special;
        return VELRI_RC_OK;
    }

    uint32_t off = 0U;
    rc = vocab_arena_append(v, s, len, &off);
    if (rc != VELRI_RC_OK) return rc;
    v->pieces[uid] = (velri_tok_piece){
        .offset = off,
        .len = (uint32_t)len,
        .valid = true,
        .in_model = in_model,
        .is_special = is_special,
        .is_added = is_added,
    };
    v->count++;
    return VELRI_RC_OK;
}

static velri_rc build_hash_table(const velri_tok_vocab *v, bool model_only, uint32_t **out_buckets,
                                 uint32_t *out_cap) {
    free(*out_buckets);
    *out_buckets = nullptr;
    *out_cap = 0U;

    uint32_t need = 0U;
    for (uint32_t id = 0U; id < v->cap; ++id) {
        const velri_tok_piece *p = &v->pieces[id];
        if (!p->valid) continue;
        if (model_only && !p->in_model) continue;
        need++;
    }
    if (need == 0U) need = 1U;

    uint32_t cap = 64U;
    while (cap < need * 2U) {
        if (cap > UINT32_MAX / 2U) return VELRI_RC_ERR_OVERFLOW;
        cap *= 2U;
    }
    uint32_t *b = (uint32_t *)calloc((size_t)cap, sizeof(uint32_t));
    if (!b) return VELRI_RC_ERR_NOMEM;
    uint32_t mask = cap - 1U;

    /* For `all_buckets`, index special added tokens first, then non-special added, then model. */
    const int num_passes = model_only ? 1 : 3;
    for (int pass = 0; pass < num_passes; ++pass) {
        for (uint32_t id = 0U; id < v->cap; ++id) {
            const velri_tok_piece *p = &v->pieces[id];
            if (!p->valid) continue;
            if (model_only) {
                if (!p->in_model) continue;
            } else {
                if (pass == 0 && !(p->is_added && p->is_special)) continue;
                if (pass == 1 && !(p->is_added && !p->is_special)) continue;
                if (pass == 2 && p->is_added) continue;
            }
            const char *ps = v->arena + p->offset;
            uint32_t slot = (uint32_t)(velri_tok_fnv1a_64(ps, p->len) & mask);
            bool dup = false;
            while (b[slot] != 0U) {
                uint32_t eid = b[slot] - 1U;
                const velri_tok_piece *ep = &v->pieces[eid];
                if (ep->len == p->len &&
                    (p->len == 0U || memcmp(v->arena + ep->offset, ps, p->len) == 0)) {
                    dup = true;
                    break;
                }
                slot = (slot + 1U) & mask;
            }
            if (!dup) b[slot] = id + 1U;
        }
    }

    *out_buckets = b;
    *out_cap = cap;
    return VELRI_RC_OK;
}

static int32_t lookup_in_table(const velri_tok_vocab *v, const uint32_t *buckets, uint32_t cap,
                               const char *s, size_t len);

velri_rc velri_tok_vocab_build_hashes(velri_tok_vocab *v) {
    if (!v) return VELRI_RC_ERR_INVALID;
    velri_rc rc = build_hash_table(v, true, &v->model_buckets, &v->model_hash_cap);
    if (rc != VELRI_RC_OK) return rc;
    rc = build_hash_table(v, false, &v->all_buckets, &v->all_hash_cap);
    if (rc != VELRI_RC_OK) return rc;

    /* Match HF `AddedVocabulary::is_special_token(token_str)`: any vocab ID sharing the exact
     * content string of a special token is also marked special (e.g. CamemBERT duplicate <unk>). */
    for (uint32_t id = 0U; id < v->cap; ++id) {
        velri_tok_piece *p = &v->pieces[id];
        if (!p->valid || p->is_special) continue;
        int32_t sid = lookup_in_table(v, v->all_buckets, v->all_hash_cap,
                                      v->arena + p->offset, p->len);
        if (sid >= 0 && v->pieces[sid].is_special) {
            p->is_special = true;
        }
    }
    return VELRI_RC_OK;
}

static int32_t lookup_in_table(const velri_tok_vocab *v, const uint32_t *buckets, uint32_t cap,
                               const char *s, size_t len) {
    if (!v || !buckets || cap == 0U) return -1;
    uint32_t mask = cap - 1U;
    uint32_t slot = (uint32_t)(velri_tok_fnv1a_64(s, len) & mask);
    while (buckets[slot] != 0U) {
        uint32_t id = buckets[slot] - 1U;
        const velri_tok_piece *p = &v->pieces[id];
        if (p->valid && p->len == len &&
            (len == 0U || memcmp(v->arena + p->offset, s, len) == 0)) {
            return (int32_t)id;
        }
        slot = (slot + 1U) & mask;
    }
    return -1;
}

int32_t velri_tok_vocab_lookup_model(const velri_tok_vocab *v, const char *s, size_t len) {
    if (!v) return -1;
    return lookup_in_table(v, v->model_buckets, v->model_hash_cap, s, len);
}

int32_t velri_tok_vocab_lookup_any(const velri_tok_vocab *v, const char *s, size_t len) {
    if (!v) return -1;
    return lookup_in_table(v, v->all_buckets, v->all_hash_cap, s, len);
}

const char *velri_tok_vocab_piece(const velri_tok_vocab *v, int32_t id, size_t *out_len) {
    if (!v || id < 0 || (uint32_t)id >= v->cap || !v->pieces[id].valid) {
        if (out_len) *out_len = 0U;
        return nullptr;
    }
    if (out_len) *out_len = v->pieces[id].len;
    return v->arena + v->pieces[id].offset;
}

/* ============================================================================
 * Typed Source Builder (`velri_tokenizer_source` -> Generic Pipeline IR)
 * ============================================================================ */

static const char k_src_llama3_pat[] =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}|"
    " ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

static const char k_src_qwen2_pat[] =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}|"
    " ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

static const char k_src_o200k_pat[] =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*"
    "[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+"
    "[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    "\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

static velri_rc build_pretok_from_source(const velri_tokenizer_source *src,
                                         velri_tok_pretok **out_pt, char *err_msg,
                                         size_t err_cap) {
    *out_pt = nullptr;
    if (src->pretok_mode == VELRI_PRETOK_NONE && !src->split_digits_individual) {
        return VELRI_RC_OK;
    }

    velri_tok_pretok *stages[4] = {nullptr, nullptr, nullptr, nullptr};
    size_t n_stages = 0U;
    velri_rc rc = VELRI_RC_OK;

    if (src->split_digits_individual) {
        velri_tok_pretok *dig = (velri_tok_pretok *)calloc(1U, sizeof(*dig));
        if (!dig) return VELRI_RC_ERR_NOMEM;
        dig->kind = VELRI_PT_DIGITS;
        dig->u.digits.individual_digits = true;
        stages[n_stages++] = dig;
    }

    switch (src->pretok_mode) {
    case VELRI_PRETOK_NONE:
        break;
    case VELRI_PRETOK_GPT2:
    case VELRI_PRETOK_DEEPSEEK: {
        velri_tok_pretok *bl = (velri_tok_pretok *)calloc(1U, sizeof(*bl));
        if (!bl) { rc = VELRI_RC_ERR_NOMEM; goto fail; }
        rc = velri_tok_pretok_init_byte_level(bl, src->add_prefix_space, true, true, err_msg,
                                              err_cap);
        if (rc != VELRI_RC_OK) { velri_tok_pretok_free(bl); goto fail; }
        stages[n_stages++] = bl;
        break;
    }
    case VELRI_PRETOK_LLAMA3:
    case VELRI_PRETOK_QWEN2:
    case VELRI_PRETOK_O200K: {
        const char *pat = (src->pretok_mode == VELRI_PRETOK_LLAMA3)  ? k_src_llama3_pat
                          : (src->pretok_mode == VELRI_PRETOK_QWEN2) ? k_src_qwen2_pat
                                                                     : k_src_o200k_pat;
        velri_tok_pretok *sp = (velri_tok_pretok *)calloc(1U, sizeof(*sp));
        velri_tok_pretok *bl = (velri_tok_pretok *)calloc(1U, sizeof(*bl));
        if (!sp || !bl) {
            free(sp);
            free(bl);
            rc = VELRI_RC_ERR_NOMEM;
            goto fail;
        }
        rc = velri_tok_pretok_init_split_regex(sp, pat, strlen(pat), VELRI_SPLIT_ISOLATED, false,
                                               err_msg, err_cap);
        if (rc == VELRI_RC_OK) {
            rc = velri_tok_pretok_init_byte_level(bl, src->add_prefix_space, false, false, err_msg,
                                                  err_cap);
        }
        if (rc != VELRI_RC_OK) {
            velri_tok_pretok_free(sp);
            velri_tok_pretok_free(bl);
            goto fail;
        }
        stages[n_stages++] = sp;
        stages[n_stages++] = bl;
        break;
    }
    case VELRI_PRETOK_METASPACE: {
        const char *repl = (src->metaspace_repl && src->metaspace_repl_len > 0U)
                               ? src->metaspace_repl
                               : "\xE2\x96\x81";
        size_t rlen =
            (src->metaspace_repl && src->metaspace_repl_len > 0U) ? src->metaspace_repl_len : 3U;
        if (rlen >= 16U) {
            velri_set_errf(err_msg, err_cap, "tokenizer: metaspace replacement too long");
            rc = VELRI_RC_ERR_INVALID;
            goto fail;
        }
        velri_tok_pretok *ms = (velri_tok_pretok *)calloc(1U, sizeof(*ms));
        if (!ms) { rc = VELRI_RC_ERR_NOMEM; goto fail; }
        ms->kind = VELRI_PT_METASPACE;
        memcpy(ms->u.metaspace.repl, repl, rlen);
        ms->u.metaspace.repl[rlen] = '\0';
        ms->u.metaspace.repl_len = rlen;
        ms->u.metaspace.prepend_scheme =
            src->add_prefix_space ? VELRI_PREPEND_FIRST : VELRI_PREPEND_NEVER;
        ms->u.metaspace.split = true;
        stages[n_stages++] = ms;
        break;
    }
    }

    if (n_stages == 0U) return VELRI_RC_OK;
    if (n_stages == 1U) {
        *out_pt = stages[0];
        return VELRI_RC_OK;
    }
    velri_tok_pretok *seq = (velri_tok_pretok *)calloc(1U, sizeof(*seq));
    if (!seq) { rc = VELRI_RC_ERR_NOMEM; goto fail; }
    seq->kind = VELRI_PT_SEQUENCE;
    seq->u.seq.items = (velri_tok_pretok **)calloc(n_stages, sizeof(*seq->u.seq.items));
    if (!seq->u.seq.items) {
        free(seq);
        rc = VELRI_RC_ERR_NOMEM;
        goto fail;
    }
    for (size_t i = 0U; i < n_stages; ++i) seq->u.seq.items[i] = stages[i];
    seq->u.seq.count = n_stages;
    *out_pt = seq;
    return VELRI_RC_OK;

fail:
    for (size_t i = 0U; i < n_stages; ++i) velri_tok_pretok_free(stages[i]);
    return rc;
}

static velri_rc build_decoder_from_source(const velri_tokenizer_source *src,
                                          velri_tok_decoder **out_dec) {
    *out_dec = nullptr;
    if (src->dec_mode == VELRI_DEC_RAW) {
        velri_tok_decoder *fuse = (velri_tok_decoder *)calloc(1U, sizeof(*fuse));
        if (!fuse) return VELRI_RC_ERR_NOMEM;
        fuse->kind = VELRI_DEC_IR_FUSE;
        *out_dec = fuse;
        return VELRI_RC_OK;
    }
    if (src->dec_mode == VELRI_DEC_BYTELEVEL) {
        velri_tok_decoder *bl = (velri_tok_decoder *)calloc(1U, sizeof(*bl));
        if (!bl) return VELRI_RC_ERR_NOMEM;
        bl->kind = VELRI_DEC_IR_BYTE_LEVEL;
        bl->u.byte_level.add_prefix_space = src->add_prefix_space;
        bl->u.byte_level.trim_offsets = true;
        bl->u.byte_level.use_regex = true;
        *out_dec = bl;
        return VELRI_RC_OK;
    }
    if (src->dec_mode == VELRI_DEC_METASPACE) {
        const char *repl = (src->metaspace_repl && src->metaspace_repl_len > 0U)
                               ? src->metaspace_repl
                               : "\xE2\x96\x81";
        size_t rlen =
            (src->metaspace_repl && src->metaspace_repl_len > 0U) ? src->metaspace_repl_len : 3U;
        if (rlen >= 16U) return VELRI_RC_ERR_INVALID;

        velri_tok_decoder *seq = (velri_tok_decoder *)calloc(1U, sizeof(*seq));
        velri_tok_decoder *bf = (velri_tok_decoder *)calloc(1U, sizeof(*bf));
        velri_tok_decoder *ms = (velri_tok_decoder *)calloc(1U, sizeof(*ms));
        if (!seq || !bf || !ms) {
            free(seq);
            free(bf);
            free(ms);
            return VELRI_RC_ERR_NOMEM;
        }
        seq->kind = VELRI_DEC_IR_SEQUENCE;
        seq->u.seq.items = (velri_tok_decoder **)calloc(2U, sizeof(*seq->u.seq.items));
        if (!seq->u.seq.items) {
            free(seq);
            free(bf);
            free(ms);
            return VELRI_RC_ERR_NOMEM;
        }
        bf->kind = VELRI_DEC_IR_BYTE_FALLBACK;
        ms->kind = VELRI_DEC_IR_METASPACE;
        memcpy(ms->u.metaspace.repl, repl, rlen);
        ms->u.metaspace.repl[rlen] = '\0';
        ms->u.metaspace.repl_len = rlen;
        ms->u.metaspace.prepend_scheme =
            src->dec_strip_prefix ? VELRI_PREPEND_ALWAYS : VELRI_PREPEND_NEVER;
        seq->u.seq.items[0] = bf;
        seq->u.seq.items[1] = ms;
        seq->u.seq.count = 2U;
        *out_dec = seq;
        return VELRI_RC_OK;
    }
    return VELRI_RC_ERR_INVALID;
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
        (unsigned)src->dec_mode > (unsigned)VELRI_DEC_METASPACE) {
        velri_set_errf(err_msg, err_cap, "tokenizer: invalid typed tokenizer source");
        return VELRI_RC_ERR_INVALID;
    }
    if (src->metaspace_repl && src->metaspace_repl_len >= 16U) {
        velri_set_errf(err_msg, err_cap, "tokenizer: metaspace replacement too long");
        return VELRI_RC_ERR_INVALID;
    }

    struct velri_tokenizer *t = (struct velri_tokenizer *)calloc(1U, sizeof(*t));
    if (!t) return VELRI_RC_ERR_NOMEM;
    velri_tok_vocab_init(&t->vocab);
    velri_tok_added_init(&t->added);
    t->bos_id = src->bos_id;
    t->unk_id = src->unk_id;
    t->pad_id = -1;
    t->model.kind = VELRI_MODEL_BPE;
    t->model.u.bpe.unk_id = src->unk_id;
    t->model.u.bpe.byte_fallback = src->byte_fallback;

    velri_rc rc = VELRI_RC_OK;
    velri_tok_buf concat;
    velri_tok_buf_init(&concat);

    for (size_t i = 0U; i < src->num_vocab; ++i) {
        const velri_tok_vocab_entry *e = &src->vocab[i];
        if (e->id < 0 || (e->len > 0U && !e->text)) {
            velri_set_errf(err_msg, err_cap, "tokenizer: invalid vocab entry %zu", i);
            rc = VELRI_RC_ERR_INVALID;
            goto fail;
        }
        bool is_special = (e->flags & VELRI_TOK_FLAG_SPECIAL) != 0U;
        bool is_added = (e->flags & VELRI_TOK_FLAG_ADDED) != 0U;
        rc = velri_tok_vocab_add(&t->vocab, e->id, e->text, e->len, !is_added, is_added,
                                 is_special);
        if (rc != VELRI_RC_OK) goto fail;

        if (is_added && e->len > 0U) {
            bool lstrip = (e->flags & VELRI_TOK_FLAG_LSTRIP) != 0U;
            bool rstrip = (e->flags & VELRI_TOK_FLAG_RSTRIP) != 0U;
            rc = velri_tok_added_add(&t->added, e->id, e->text, e->len, is_special, false, lstrip,
                                     rstrip, false);
            if (rc != VELRI_RC_OK) goto fail;
        }
    }
    if (t->vocab.count == 0U) {
        velri_set_errf(err_msg, err_cap, "tokenizer: empty vocabulary");
        rc = VELRI_RC_ERR_INVALID;
        goto fail;
    }

    for (uint32_t i = 0U; i < src->num_eos_ids; ++i) {
        velri_tok_eos_add(t->eos_ids, &t->num_eos_ids, src->eos_ids[i]);
    }
    if (src->chat_template && src->chat_template_len > 0U) {
        t->chat_template = (char *)malloc(src->chat_template_len + 1U);
        if (!t->chat_template) { rc = VELRI_RC_ERR_NOMEM; goto fail; }
        memcpy(t->chat_template, src->chat_template, src->chat_template_len);
        t->chat_template[src->chat_template_len] = '\0';
    }

    rc = velri_tok_vocab_build_hashes(&t->vocab);
    if (rc != VELRI_RC_OK) goto fail;

    velri_tok_bpe_populate_byte_tokens(&t->model, &t->vocab);

    if (src->num_merges > 0U) {
        rc = velri_tok_bpe_alloc_merges(&t->model, src->num_merges);
        if (rc != VELRI_RC_OK) goto fail;

        for (size_t i = 0U; i < src->num_merges; ++i) {
            const velri_tok_merge_entry *mp = &src->merges[i];
            if ((mp->left_len > 0U && !mp->left) || (mp->right_len > 0U && !mp->right)) {
                velri_set_errf(err_msg, err_cap, "tokenizer: invalid merge entry %zu", i);
                rc = VELRI_RC_ERR_INVALID;
                goto fail;
            }
            int32_t id_a = velri_tok_vocab_lookup_model(&t->vocab, mp->left, mp->left_len);
            int32_t id_b = velri_tok_vocab_lookup_model(&t->vocab, mp->right, mp->right_len);
            if (id_a < 0 || id_b < 0) continue;
            velri_tok_buf_clear(&concat);
            rc = velri_tok_buf_append(&concat, mp->left, mp->left_len);
            if (rc == VELRI_RC_OK) rc = velri_tok_buf_append(&concat, mp->right, mp->right_len);
            if (rc != VELRI_RC_OK) goto fail;
            int32_t mid = velri_tok_vocab_lookup_model(&t->vocab, concat.data, concat.len);
            uint32_t rank = src->has_explicit_merge_ranks ? mp->rank : (uint32_t)i;
            if (mid >= 0) velri_tok_bpe_insert_merge(&t->model, id_a, id_b, rank, mid);
        }
    }

    rc = build_pretok_from_source(src, &t->pre_tokenizer, err_msg, err_cap);
    if (rc != VELRI_RC_OK) goto fail;

    rc = build_decoder_from_source(src, &t->decoder);
    if (rc != VELRI_RC_OK) goto fail;

    rc = velri_tok_added_build(&t->added, t->normalizer);
    if (rc != VELRI_RC_OK) goto fail;

    velri_tok_buf_free(&concat);
    *out_tok = t;
    return VELRI_RC_OK;

fail:
    velri_tok_buf_free(&concat);
    velri_tokenizer_destroy(t);
    return rc;
}

/* ============================================================================
 * Public Loaders & Lifecycle
 * ============================================================================ */

velri_rc velri_tokenizer_load_from_json(const char *json, size_t json_len,
                                        velri_tokenizer **out_tok, char *err_msg, size_t err_cap) {
    return velri_tok_load_hf_json(json, json_len, nullptr, 0U, nullptr, 0U, nullptr, 0U, nullptr,
                                  0U, out_tok, err_msg, err_cap);
}

velri_rc velri_tokenizer_load_from_hf_buffers(const velri_tok_hf_buffers *bufs,
                                              velri_tokenizer **out_tok, char *err_msg,
                                              size_t err_cap) {
    if (err_msg && err_cap > 0U) err_msg[0] = '\0';
    if (!bufs || !out_tok) return VELRI_RC_ERR_INVALID;
    *out_tok = nullptr;

    if (!bufs->tokenizer_json || bufs->tokenizer_len == 0U) {
        velri_set_errf(err_msg, err_cap, "tokenizer: missing HuggingFace tokenizer JSON buffer");
        return VELRI_RC_ERR_INVALID;
    }

    return velri_tok_load_hf_json(
        bufs->tokenizer_json, bufs->tokenizer_len, bufs->config_json, bufs->config_len,
        bufs->tokenizer_config_json, bufs->tokenizer_config_len, bufs->generation_config_json,
        bufs->generation_config_len, bufs->chat_template, bufs->chat_template_len, out_tok,
        err_msg, err_cap);
}

static bool read_file_alloc(const char *path, char **out_buf, size_t *out_len) {
    *out_buf = nullptr;
    *out_len = 0U;
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return false;
    }
    long sz = ftell(f);
    if (sz < 0 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return false;
    }
    size_t n = (size_t)sz;
    char *buf = (char *)malloc(n + 1U);
    if (!buf) {
        fclose(f);
        return false;
    }
    if (n > 0U && fread(buf, 1U, n, f) != n) {
        free(buf);
        fclose(f);
        return false;
    }
    buf[n] = '\0';
    fclose(f);
    *out_buf = buf;
    *out_len = n;
    return true;
}

static void read_sibling_file(const char *dir, size_t dir_len, const char *name, char **out_buf,
                              size_t *out_len) {
    *out_buf = nullptr;
    *out_len = 0U;
    size_t nlen = strlen(name);
    size_t need = dir_len + 1U + nlen + 1U;
    char *p = (char *)malloc(need);
    if (!p) return;
    if (dir_len > 0U) {
        memcpy(p, dir, dir_len);
        p[dir_len] = '/';
        memcpy(p + dir_len + 1U, name, nlen + 1U);
    } else {
        memcpy(p, name, nlen + 1U);
    }
    (void)read_file_alloc(p, out_buf, out_len);
    free(p);
}

static bool looks_like_json_file(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    int ch = 0;
    while ((ch = fgetc(f)) != EOF) {
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') continue;
        break;
    }
    fclose(f);
    return ch == '{';
}

velri_rc velri_tokenizer_load_from_hf_path(const char *path, velri_tokenizer **out_tok,
                                           char *err_msg, size_t err_cap) {
    if (err_msg && err_cap > 0U) err_msg[0] = '\0';
    if (!path || path[0] == '\0' || !out_tok) return VELRI_RC_ERR_INVALID;
    *out_tok = nullptr;

    /* 1. If `path` is a directory containing HuggingFace `tokenizer.json`, load it directly. */
    {
        size_t dlen = strlen(path);
        while (dlen > 1U && (path[dlen - 1U] == '/' || path[dlen - 1U] == '\\')) dlen--;

        char *tj = nullptr;
        size_t tjl = 0U;
        read_sibling_file(path, dlen, "tokenizer.json", &tj, &tjl);
        if (tj && tjl > 0U) {
            char *cj = nullptr, *tcj = nullptr, *gcj = nullptr, *ct = nullptr;
            size_t cjl = 0U, tcjl = 0U, gcjl = 0U, ctl = 0U;
            read_sibling_file(path, dlen, "config.json", &cj, &cjl);
            read_sibling_file(path, dlen, "tokenizer_config.json", &tcj, &tcjl);
            read_sibling_file(path, dlen, "generation_config.json", &gcj, &gcjl);
            read_sibling_file(path, dlen, "chat_template.jinja", &ct, &ctl);

            velri_rc rc = velri_tok_load_hf_json(tj, tjl, cj, cjl, tcj, tcjl, gcj, gcjl, ct, ctl,
                                                 out_tok, err_msg, err_cap);
            free(tj);
            free(cj);
            free(tcj);
            free(gcj);
            free(ct);
            return rc;
        }
        free(tj);
    }

    /* 2. Direct HuggingFace `tokenizer.json` file (+ optional sibling config JSONs). */
    if (looks_like_json_file(path)) {
        char *tj = nullptr, *cj = nullptr, *tcj = nullptr, *gcj = nullptr, *ct = nullptr;
        size_t tjl = 0U, cjl = 0U, tcjl = 0U, gcjl = 0U, ctl = 0U;
        if (!read_file_alloc(path, &tj, &tjl)) {
            velri_set_errf(err_msg, err_cap, "tokenizer: failed to read '%s'", path);
            return VELRI_RC_ERR_IO;
        }
        const char *slash = strrchr(path, '/');
        const char *bslash = strrchr(path, '\\');
        if (bslash && (!slash || bslash > slash)) slash = bslash;
        size_t dlen = slash ? (size_t)(slash - path) : 0U;
        read_sibling_file(path, dlen, "config.json", &cj, &cjl);
        read_sibling_file(path, dlen, "tokenizer_config.json", &tcj, &tcjl);
        read_sibling_file(path, dlen, "generation_config.json", &gcj, &gcjl);
        read_sibling_file(path, dlen, "chat_template.jinja", &ct, &ctl);

        velri_rc rc = velri_tok_load_hf_json(tj, tjl, cj, cjl, tcj, tcjl, gcj, gcjl, ct, ctl,
                                             out_tok, err_msg, err_cap);
        free(tj);
        free(cj);
        free(tcj);
        free(gcj);
        free(ct);
        return rc;
    }

    velri_set_errf(err_msg, err_cap,
                   "tokenizer: '%s' is not a HuggingFace tokenizer directory or JSON file", path);
    return VELRI_RC_ERR_NOT_FOUND;
}

void velri_tokenizer_destroy(velri_tokenizer *tok) {
    if (!tok) return;
    velri_tok_vocab_free(&tok->vocab);
    velri_tok_added_free(&tok->added);
    velri_tok_norm_free(tok->normalizer);
    velri_tok_pretok_free(tok->pre_tokenizer);
    velri_tok_model_free(&tok->model);
    velri_tok_postproc_free(tok->post_processor);
    velri_tok_decoder_free(tok->decoder);
    free(tok->chat_template);
    free(tok);
}

/* ============================================================================
 * Metadata Accessors
 * ============================================================================ */

uint32_t velri_tokenizer_vocab_size(const velri_tokenizer *tok) {
    return tok ? tok->vocab.size : 0U;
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

/* ============================================================================
 * Encoding & Decoding Public Entry Points
 * ============================================================================ */

static velri_rc encode_core(const velri_tokenizer *tok, const char *text, size_t text_len,
                            bool apply_postproc, bool prepend_bos, bool parse_special,
                            const velri_byte_range *untrusted_ranges, size_t num_untrusted,
                            int32_t *out_ids, size_t out_cap, size_t *out_len) {
    if (!tok || !out_len || (text_len > 0U && !text) ||
        (num_untrusted > 0U && !untrusted_ranges)) {
        return VELRI_RC_ERR_INVALID;
    }
    for (size_t i = 0U; i < num_untrusted; ++i) {
        if (untrusted_ranges[i].start > untrusted_ranges[i].end ||
            untrusted_ranges[i].end > text_len) {
            return VELRI_RC_ERR_INVALID;
        }
    }

    velri_tok_spans spans;
    velri_tok_spans_init(&spans);
    velri_tok_ids ids;
    velri_tok_ids_init(&ids);
    velri_rc rc = VELRI_RC_OK;

    if (prepend_bos && tok->bos_id >= 0) {
        rc = velri_tok_ids_push(&ids, tok->bos_id);
        if (rc != VELRI_RC_OK) goto done;
    }

    if (text_len > 0U) {
        rc = velri_tok_added_split_and_normalize_ex(&tok->added, tok->normalizer, text, text_len,
                                                    parse_special, untrusted_ranges, num_untrusted,
                                                    &spans);
        if (rc != VELRI_RC_OK) goto done;

        if (tok->pre_tokenizer) {
            rc = velri_tok_pretok_apply(tok->pre_tokenizer, &spans);
            if (rc != VELRI_RC_OK) goto done;
        }

        for (size_t i = 0U; i < spans.len; ++i) {
            const velri_tok_span *sp = &spans.items[i];
            if (sp->is_matched) {
                rc = velri_tok_ids_push(&ids, sp->token_id);
            } else if (sp->len > 0U) {
                rc = velri_tok_model_encode_piece_ex(&tok->model, &tok->vocab,
                                                     spans.buf.data + sp->off, sp->len,
                                                     !sp->disallow_special, &ids);
            }
            if (rc != VELRI_RC_OK) goto done;
        }
    }

    if (apply_postproc && tok->post_processor) {
        rc = velri_tok_postproc_apply_single(tok->post_processor, &ids);
        if (rc != VELRI_RC_OK) goto done;
    }

    *out_len = ids.len;
    if (out_ids) {
        if (ids.len > out_cap) {
            if (out_cap > 0U) memcpy(out_ids, ids.data, out_cap * sizeof(int32_t));
            rc = VELRI_RC_ERR_OVERFLOW;
        } else if (ids.len > 0U) {
            memcpy(out_ids, ids.data, ids.len * sizeof(int32_t));
        }
    }

done:
    velri_tok_ids_free(&ids);
    velri_tok_spans_free(&spans);
    return rc;
}

velri_rc velri_tokenize(const velri_tokenizer *tok, const char *text, size_t text_len,
                        uint32_t flags, const velri_byte_range *untrusted_ranges,
                        size_t num_untrusted, int32_t *out_ids, size_t out_cap, size_t *out_len) {
    const uint32_t valid_flags = VELRI_TOKENIZE_ADD_BOS | VELRI_TOKENIZE_PARSE_SPECIAL;
    if ((flags & ~valid_flags) != 0U) {
        return VELRI_RC_ERR_INVALID;
    }
    bool add_bos = (flags & VELRI_TOKENIZE_ADD_BOS) != 0U;
    bool parse_special = (flags & VELRI_TOKENIZE_PARSE_SPECIAL) != 0U;
    return encode_core(tok, text, text_len, false, add_bos, parse_special, untrusted_ranges,
                       num_untrusted, out_ids, out_cap, out_len);
}

velri_rc velri_tokenizer_encode(const velri_tokenizer *tok, const char *text, size_t text_len,
                                bool add_bos, int32_t *out_ids, size_t out_cap, size_t *out_len) {
    uint32_t flags = VELRI_TOKENIZE_PARSE_SPECIAL | (add_bos ? VELRI_TOKENIZE_ADD_BOS : 0U);
    return velri_tokenize(tok, text, text_len, flags, nullptr, 0U, out_ids, out_cap, out_len);
}

velri_rc velri_tokenizer_encode_ex(const velri_tokenizer *tok, const char *text, size_t text_len,
                                   bool add_special_tokens, int32_t *out_ids, size_t out_cap,
                                   size_t *out_len) {
    return encode_core(tok, text, text_len, add_special_tokens, false, true, nullptr, 0U, out_ids,
                       out_cap, out_len);
}

static velri_rc decode_copy(const velri_tokenizer *tok, const int32_t *ids, size_t num_ids,
                            bool skip_special, bool is_first, bool raw_bytes, char *out_text,
                            size_t out_cap, size_t *out_len) {
    if (!tok || !out_len || (num_ids > 0U && !ids)) {
        return VELRI_RC_ERR_INVALID;
    }

    velri_tok_buf buf;
    velri_tok_buf_init(&buf);
    velri_rc rc = velri_tok_decoder_decode_ex(tok->decoder, &tok->vocab, ids, num_ids, skip_special,
                                              is_first, raw_bytes, &buf);
    if (rc != VELRI_RC_OK) {
        velri_tok_buf_free(&buf);
        return rc;
    }

    *out_len = buf.len;
    if (out_text) {
        if (buf.len >= out_cap) {
            if (out_cap > 0U) {
                size_t cp = out_cap - 1U;
                if (cp > 0U && buf.data) memcpy(out_text, buf.data, cp);
                out_text[out_cap - 1U] = '\0';
            }
            velri_tok_buf_free(&buf);
            return VELRI_RC_ERR_OVERFLOW;
        }
        if (buf.len > 0U && buf.data) memcpy(out_text, buf.data, buf.len);
        out_text[buf.len] = '\0';
    }
    velri_tok_buf_free(&buf);
    return VELRI_RC_OK;
}

velri_rc velri_tokenizer_decode(const velri_tokenizer *tok, const int32_t *ids, size_t num_ids,
                                bool skip_special, char *out_text, size_t out_cap,
                                size_t *out_len) {
    return decode_copy(tok, ids, num_ids, skip_special, true, false, out_text, out_cap, out_len);
}

velri_rc velri_tokenizer_decode_piece(const velri_tokenizer *tok, int32_t id, bool skip_special,
                                      bool is_first, char *out_text, size_t out_cap,
                                      size_t *out_len) {
    return decode_copy(tok, &id, 1U, skip_special, is_first, true, out_text, out_cap, out_len);
}
