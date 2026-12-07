#include "tokenizer/formats/formats_common.h"
#include "util/errf.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Shared Generic Pipeline IR Builders
 * ============================================================================ */

static char *dup_bytes(const char *s, size_t len) {
    char *p = (char *)malloc(len + 1U);
    if (!p) return nullptr;
    if (len > 0U && s) memcpy(p, s, len);
    p[len] = '\0';
    return p;
}

bool velri_tok_fmt_valid_special_id(int32_t id, size_t vocab_size) {
    if (id == -1) return true;
    if (id < -1) return false;
    return (size_t)id < vocab_size;
}

velri_tok_norm *velri_tok_fmt_norm_prepend(const char *s, size_t len) {
    velri_tok_norm *n = (velri_tok_norm *)calloc(1U, sizeof(*n));
    if (!n) return nullptr;
    n->kind = VELRI_NORM_PREPEND;
    n->u.prepend.prepend = dup_bytes(s, len);
    if (!n->u.prepend.prepend) {
        free(n);
        return nullptr;
    }
    n->u.prepend.prepend_len = len;
    return n;
}

velri_tok_norm *velri_tok_fmt_norm_replace_lit(const char *pat, size_t pat_len, const char *rep,
                                               size_t rep_len) {
    velri_tok_norm *n = (velri_tok_norm *)calloc(1U, sizeof(*n));
    if (!n) return nullptr;
    n->kind = VELRI_NORM_REPLACE;
    n->u.replace.is_regex = false;
    n->u.replace.pattern = dup_bytes(pat, pat_len);
    n->u.replace.content = dup_bytes(rep, rep_len);
    if (!n->u.replace.pattern || !n->u.replace.content) {
        velri_tok_norm_free(n);
        return nullptr;
    }
    n->u.replace.pattern_len = pat_len;
    n->u.replace.content_len = rep_len;
    return n;
}

velri_tok_norm *velri_tok_fmt_norm_replace_regex(const char *pat, size_t pat_len, const char *rep,
                                                 size_t rep_len, char *err_msg, size_t err_cap) {
    velri_tok_norm *n = (velri_tok_norm *)calloc(1U, sizeof(*n));
    if (!n) return nullptr;
    n->kind = VELRI_NORM_REPLACE;
    n->u.replace.is_regex = true;
    n->u.replace.pattern = dup_bytes(pat, pat_len);
    n->u.replace.content = dup_bytes(rep, rep_len);
    if (!n->u.replace.pattern || !n->u.replace.content) {
        velri_tok_norm_free(n);
        return nullptr;
    }
    n->u.replace.pattern_len = pat_len;
    n->u.replace.content_len = rep_len;
    if (velri_tok_onig_compile(pat, pat_len, &n->u.replace.regex, err_msg, err_cap) !=
        VELRI_RC_OK) {
        velri_tok_norm_free(n);
        return nullptr;
    }
    return n;
}

velri_tok_norm *velri_tok_fmt_norm_strip(bool left, bool right) {
    velri_tok_norm *n = (velri_tok_norm *)calloc(1U, sizeof(*n));
    if (!n) return nullptr;
    n->kind = VELRI_NORM_STRIP;
    n->u.strip.strip_left = left;
    n->u.strip.strip_right = right;
    return n;
}

velri_tok_norm *velri_tok_fmt_norm_seq_wrap(velri_tok_norm **items, size_t count) {
    if (count == 0U) return nullptr;
    if (count == 1U) return items[0];
    velri_tok_norm *seq = (velri_tok_norm *)calloc(1U, sizeof(*seq));
    if (!seq) {
        for (size_t i = 0U; i < count; ++i) velri_tok_norm_free(items[i]);
        return nullptr;
    }
    seq->kind = VELRI_NORM_SEQUENCE;
    seq->u.seq.items = (velri_tok_norm **)calloc(count, sizeof(*seq->u.seq.items));
    if (!seq->u.seq.items) {
        free(seq);
        for (size_t i = 0U; i < count; ++i) velri_tok_norm_free(items[i]);
        return nullptr;
    }
    for (size_t i = 0U; i < count; ++i) seq->u.seq.items[i] = items[i];
    seq->u.seq.count = count;
    return seq;
}

velri_tok_pretok *velri_tok_fmt_pt_metaspace(velri_tok_prepend_scheme scheme, bool split) {
    velri_tok_pretok *pt = (velri_tok_pretok *)calloc(1U, sizeof(*pt));
    if (!pt) return nullptr;
    pt->kind = VELRI_PT_METASPACE;
    memcpy(pt->u.metaspace.repl, "\xE2\x96\x81", 4U);
    pt->u.metaspace.repl_len = 3U;
    pt->u.metaspace.prepend_scheme = scheme;
    pt->u.metaspace.split = split;
    return pt;
}

velri_tok_pretok *velri_tok_fmt_pt_whitespace_split(void) {
    velri_tok_pretok *pt = (velri_tok_pretok *)calloc(1U, sizeof(*pt));
    if (!pt) return nullptr;
    pt->kind = VELRI_PT_WHITESPACE_SPLIT;
    return pt;
}

velri_tok_pretok *velri_tok_fmt_pt_digits(bool individual) {
    velri_tok_pretok *pt = (velri_tok_pretok *)calloc(1U, sizeof(*pt));
    if (!pt) return nullptr;
    pt->kind = VELRI_PT_DIGITS;
    pt->u.digits.individual_digits = individual;
    return pt;
}

velri_tok_pretok *velri_tok_fmt_pt_seq_wrap(velri_tok_pretok **items, size_t count) {
    if (count == 0U) return nullptr;
    if (count == 1U) return items[0];
    velri_tok_pretok *seq = (velri_tok_pretok *)calloc(1U, sizeof(*seq));
    if (!seq) {
        for (size_t i = 0U; i < count; ++i) velri_tok_pretok_free(items[i]);
        return nullptr;
    }
    seq->kind = VELRI_PT_SEQUENCE;
    seq->u.seq.items = (velri_tok_pretok **)calloc(count, sizeof(*seq->u.seq.items));
    if (!seq->u.seq.items) {
        free(seq);
        for (size_t i = 0U; i < count; ++i) velri_tok_pretok_free(items[i]);
        return nullptr;
    }
    for (size_t i = 0U; i < count; ++i) seq->u.seq.items[i] = items[i];
    seq->u.seq.count = count;
    return seq;
}

velri_tok_decoder *velri_tok_fmt_dec_byte_level(void) {
    velri_tok_decoder *d = (velri_tok_decoder *)calloc(1U, sizeof(*d));
    if (!d) return nullptr;
    d->kind = VELRI_DEC_IR_BYTE_LEVEL;
    d->u.byte_level.add_prefix_space = false;
    d->u.byte_level.trim_offsets = false;
    d->u.byte_level.use_regex = false;
    return d;
}

velri_tok_decoder *velri_tok_fmt_dec_metaspace(velri_tok_prepend_scheme scheme) {
    velri_tok_decoder *d = (velri_tok_decoder *)calloc(1U, sizeof(*d));
    if (!d) return nullptr;
    d->kind = VELRI_DEC_IR_METASPACE;
    memcpy(d->u.metaspace.repl, "\xE2\x96\x81", 4U);
    d->u.metaspace.repl_len = 3U;
    d->u.metaspace.prepend_scheme = scheme;
    return d;
}

velri_tok_decoder *velri_tok_fmt_dec_replace_lit(const char *pat, size_t pat_len, const char *rep,
                                                 size_t rep_len) {
    velri_tok_decoder *d = (velri_tok_decoder *)calloc(1U, sizeof(*d));
    if (!d) return nullptr;
    d->kind = VELRI_DEC_IR_REPLACE;
    d->u.replace.is_regex = false;
    d->u.replace.pattern = dup_bytes(pat, pat_len);
    d->u.replace.content = dup_bytes(rep, rep_len);
    if (!d->u.replace.pattern || !d->u.replace.content) {
        velri_tok_decoder_free(d);
        return nullptr;
    }
    d->u.replace.pattern_len = pat_len;
    d->u.replace.content_len = rep_len;
    return d;
}

velri_tok_decoder *velri_tok_fmt_dec_byte_fallback(void) {
    velri_tok_decoder *d = (velri_tok_decoder *)calloc(1U, sizeof(*d));
    if (!d) return nullptr;
    d->kind = VELRI_DEC_IR_BYTE_FALLBACK;
    return d;
}

velri_tok_decoder *velri_tok_fmt_dec_fuse(void) {
    velri_tok_decoder *d = (velri_tok_decoder *)calloc(1U, sizeof(*d));
    if (!d) return nullptr;
    d->kind = VELRI_DEC_IR_FUSE;
    return d;
}

velri_tok_decoder *velri_tok_fmt_dec_strip(const char *content, size_t len, size_t start,
                                           size_t stop) {
    if (len >= 16U) return nullptr;
    velri_tok_decoder *d = (velri_tok_decoder *)calloc(1U, sizeof(*d));
    if (!d) return nullptr;
    d->kind = VELRI_DEC_IR_STRIP;
    if (len > 0U) memcpy(d->u.strip.content, content, len);
    d->u.strip.content[len] = '\0';
    d->u.strip.content_len = len;
    d->u.strip.start = start;
    d->u.strip.stop = stop;
    return d;
}

velri_tok_decoder *velri_tok_fmt_dec_seq_wrap(velri_tok_decoder **items, size_t count) {
    if (count == 0U) return nullptr;
    if (count == 1U) return items[0];
    velri_tok_decoder *seq = (velri_tok_decoder *)calloc(1U, sizeof(*seq));
    if (!seq) {
        for (size_t i = 0U; i < count; ++i) velri_tok_decoder_free(items[i]);
        return nullptr;
    }
    seq->kind = VELRI_DEC_IR_SEQUENCE;
    seq->u.seq.items = (velri_tok_decoder **)calloc(count, sizeof(*seq->u.seq.items));
    if (!seq->u.seq.items) {
        free(seq);
        for (size_t i = 0U; i < count; ++i) velri_tok_decoder_free(items[i]);
        return nullptr;
    }
    for (size_t i = 0U; i < count; ++i) seq->u.seq.items[i] = items[i];
    seq->u.seq.count = count;
    return seq;
}

velri_rc velri_tok_fmt_build_regex_bytelevel_pt(const char *pattern, size_t pattern_len,
                                                velri_tok_pretok **out_pt, char *err_msg,
                                                size_t err_cap) {
    *out_pt = nullptr;
    if (!pattern && pattern_len > 0U) {
        velri_set_errf(err_msg, err_cap, "tokenizer: null regex pattern with non-zero length");
        return VELRI_RC_ERR_INVALID;
    }
    if (!pattern || pattern_len == 0U) {
        velri_tok_pretok *bl = (velri_tok_pretok *)calloc(1U, sizeof(*bl));
        if (!bl) return VELRI_RC_ERR_NOMEM;
        velri_rc rc = velri_tok_pretok_init_byte_level(bl, false, false, true, err_msg, err_cap);
        if (rc != VELRI_RC_OK) {
            velri_tok_pretok_free(bl);
            return rc;
        }
        *out_pt = bl;
        return VELRI_RC_OK;
    }

    velri_tok_pretok *sp = (velri_tok_pretok *)calloc(1U, sizeof(*sp));
    velri_tok_pretok *bl = (velri_tok_pretok *)calloc(1U, sizeof(*bl));
    if (!sp || !bl) {
        free(sp);
        free(bl);
        return VELRI_RC_ERR_NOMEM;
    }
    velri_rc rc = velri_tok_pretok_init_split_regex(sp, pattern, pattern_len, VELRI_SPLIT_ISOLATED,
                                                    false, err_msg, err_cap);
    if (rc == VELRI_RC_OK) {
        rc = velri_tok_pretok_init_byte_level(bl, false, false, false, err_msg, err_cap);
    }
    if (rc != VELRI_RC_OK) {
        velri_tok_pretok_free(sp);
        velri_tok_pretok_free(bl);
        return rc;
    }
    velri_tok_pretok *items[2] = {sp, bl};
    velri_tok_pretok *seq = velri_tok_fmt_pt_seq_wrap(items, 2U);
    if (!seq) return VELRI_RC_ERR_NOMEM;
    *out_pt = seq;
    return VELRI_RC_OK;
}

/* ============================================================================
 * SentencePiece BPE Score -> Exact BPE Merge Table Builder
 * ============================================================================ */

typedef struct {
    int32_t id;
    double score;
} spm_bpe_rank_entry;

static int cmp_spm_bpe_desc(const void *pa, const void *pb) {
    const spm_bpe_rank_entry *a = (const spm_bpe_rank_entry *)pa;
    const spm_bpe_rank_entry *b = (const spm_bpe_rank_entry *)pb;
    if (a->score > b->score) return -1;
    if (a->score < b->score) return 1;
    if (a->id < b->id) return -1;
    if (a->id > b->id) return 1;
    return 0;
}

velri_rc velri_tok_fmt_build_spm_bpe_merges(velri_tok_model *m, const velri_tok_vocab *vocab,
                                            const double *scores, const uint8_t *types,
                                            uint32_t num_pieces) {
    if (!m || !vocab || !scores || num_pieces == 0U) return VELRI_RC_OK;

    for (uint32_t i = 0U; i < num_pieces; ++i) {
        if (!isfinite(scores[i])) return VELRI_RC_ERR_INVALID;
    }

    spm_bpe_rank_entry *entries =
        (spm_bpe_rank_entry *)malloc((size_t)num_pieces * sizeof(spm_bpe_rank_entry));
    if (!entries) return VELRI_RC_ERR_NOMEM;

    size_t n_ent = 0U;
    for (uint32_t i = 0U; i < num_pieces; ++i) {
        if (types && types[i] != 1U) continue; /* only NORMAL pieces are merge targets */
        size_t plen = 0U;
        const char *p = velri_tok_vocab_piece(vocab, (int32_t)i, &plen);
        if (!p || plen < 2U) continue;
        /* Only multi-codepoint pieces can be split into two non-empty subpieces. */
        uint32_t cp = 0U;
        size_t step = 0U;
        if (!velri_tok_utf8_decode_cp(p, plen, &cp, &step) || step == 0U) step = 1U;
        if (step >= plen) continue;
        entries[n_ent++] = (spm_bpe_rank_entry){.id = (int32_t)i, .score = scores[i]};
    }

    if (n_ent == 0U) {
        free(entries);
        return VELRI_RC_OK;
    }

    qsort(entries, n_ent, sizeof(*entries), cmp_spm_bpe_desc);

    /* Pass 1: count valid (left, right) splits so merge hash table is sized exactly once. */
    size_t n_splits = 0U;
    for (size_t e = 0U; e < n_ent; ++e) {
        size_t plen = 0U;
        const char *p = velri_tok_vocab_piece(vocab, entries[e].id, &plen);
        if (!p || plen < 2U) continue;
        size_t pos = 0U;
        while (pos < plen) {
            uint32_t cp = 0U;
            size_t step = 0U;
            if (!velri_tok_utf8_decode_cp(p + pos, plen - pos, &cp, &step) || step == 0U) {
                step = 1U;
            }
            pos += step;
            if (pos >= plen) break;
            if (velri_tok_vocab_lookup_model(vocab, p, pos) >= 0 &&
                velri_tok_vocab_lookup_model(vocab, p + pos, plen - pos) >= 0) {
                n_splits++;
            }
        }
    }

    velri_rc rc = velri_tok_bpe_alloc_merges(m, n_splits);
    if (rc != VELRI_RC_OK) {
        free(entries);
        return rc;
    }

    /* Pass 2: insert all valid splits for piece `e` with rank `e` (matches SentencePiece BPE). */
    for (size_t e = 0U; e < n_ent; ++e) {
        size_t plen = 0U;
        const char *p = velri_tok_vocab_piece(vocab, entries[e].id, &plen);
        if (!p || plen < 2U) continue;
        size_t pos = 0U;
        while (pos < plen) {
            uint32_t cp = 0U;
            size_t step = 0U;
            if (!velri_tok_utf8_decode_cp(p + pos, plen - pos, &cp, &step) || step == 0U) {
                step = 1U;
            }
            pos += step;
            if (pos >= plen) break;
            int32_t lid = velri_tok_vocab_lookup_model(vocab, p, pos);
            int32_t rid = velri_tok_vocab_lookup_model(vocab, p + pos, plen - pos);
            if (lid >= 0 && rid >= 0) {
                velri_tok_bpe_insert_merge(m, lid, rid, (uint32_t)e, entries[e].id);
            }
        }
    }

    free(entries);
    return VELRI_RC_OK;
}
