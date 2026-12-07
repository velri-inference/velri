#include "tokenizer/tok_pipe.h"
#include "tokenizer/tokenizer_internal.h"
#include "util/errf.h"

#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Shared Generic Pipeline IR Builders
 * ============================================================================ */

static char *conv_dup_bytes(const char *s, size_t len) {
    char *p = (char *)malloc(len + 1U);
    if (!p) return nullptr;
    if (len > 0U && s) memcpy(p, s, len);
    p[len] = '\0';
    return p;
}

static velri_tok_norm *conv_norm_prepend(const char *s, size_t len) {
    velri_tok_norm *n = (velri_tok_norm *)calloc(1U, sizeof(*n));
    if (!n) return nullptr;
    n->kind = VELRI_NORM_PREPEND;
    n->u.prepend.prepend = conv_dup_bytes(s, len);
    if (!n->u.prepend.prepend) {
        free(n);
        return nullptr;
    }
    n->u.prepend.prepend_len = len;
    return n;
}

static velri_tok_norm *conv_norm_replace_lit(const char *pat, size_t pat_len, const char *rep,
                                             size_t rep_len) {
    velri_tok_norm *n = (velri_tok_norm *)calloc(1U, sizeof(*n));
    if (!n) return nullptr;
    n->kind = VELRI_NORM_REPLACE;
    n->u.replace.is_regex = false;
    n->u.replace.pattern = conv_dup_bytes(pat, pat_len);
    n->u.replace.content = conv_dup_bytes(rep, rep_len);
    if (!n->u.replace.pattern || !n->u.replace.content) {
        velri_tok_norm_free(n);
        return nullptr;
    }
    n->u.replace.pattern_len = pat_len;
    n->u.replace.content_len = rep_len;
    return n;
}

static velri_tok_norm *conv_norm_replace_regex(const char *pat, size_t pat_len, const char *rep,
                                               size_t rep_len, char *err_msg, size_t err_cap) {
    velri_tok_norm *n = (velri_tok_norm *)calloc(1U, sizeof(*n));
    if (!n) return nullptr;
    n->kind = VELRI_NORM_REPLACE;
    n->u.replace.is_regex = true;
    n->u.replace.pattern = conv_dup_bytes(pat, pat_len);
    n->u.replace.content = conv_dup_bytes(rep, rep_len);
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

static velri_tok_norm *conv_norm_strip(bool left, bool right) {
    velri_tok_norm *n = (velri_tok_norm *)calloc(1U, sizeof(*n));
    if (!n) return nullptr;
    n->kind = VELRI_NORM_STRIP;
    n->u.strip.strip_left = left;
    n->u.strip.strip_right = right;
    return n;
}

static velri_tok_norm *conv_norm_seq_wrap(velri_tok_norm **items, size_t count) {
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

static velri_tok_pretok *conv_pt_metaspace(velri_tok_prepend_scheme scheme, bool split) {
    velri_tok_pretok *pt = (velri_tok_pretok *)calloc(1U, sizeof(*pt));
    if (!pt) return nullptr;
    pt->kind = VELRI_PT_METASPACE;
    memcpy(pt->u.metaspace.repl, "\xE2\x96\x81", 4U);
    pt->u.metaspace.repl_len = 3U;
    pt->u.metaspace.prepend_scheme = scheme;
    pt->u.metaspace.split = split;
    return pt;
}

static velri_tok_pretok *conv_pt_whitespace_split(void) {
    velri_tok_pretok *pt = (velri_tok_pretok *)calloc(1U, sizeof(*pt));
    if (!pt) return nullptr;
    pt->kind = VELRI_PT_WHITESPACE_SPLIT;
    return pt;
}

static velri_tok_pretok *conv_pt_digits(bool individual) {
    velri_tok_pretok *pt = (velri_tok_pretok *)calloc(1U, sizeof(*pt));
    if (!pt) return nullptr;
    pt->kind = VELRI_PT_DIGITS;
    pt->u.digits.individual_digits = individual;
    return pt;
}

static velri_tok_pretok *conv_pt_seq_wrap(velri_tok_pretok **items, size_t count) {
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

static velri_tok_decoder *conv_dec_byte_level(void) {
    velri_tok_decoder *d = (velri_tok_decoder *)calloc(1U, sizeof(*d));
    if (!d) return nullptr;
    d->kind = VELRI_DEC_IR_BYTE_LEVEL;
    d->u.byte_level.add_prefix_space = false;
    d->u.byte_level.trim_offsets = false;
    d->u.byte_level.use_regex = false;
    return d;
}

static velri_tok_decoder *conv_dec_metaspace(velri_tok_prepend_scheme scheme) {
    velri_tok_decoder *d = (velri_tok_decoder *)calloc(1U, sizeof(*d));
    if (!d) return nullptr;
    d->kind = VELRI_DEC_IR_METASPACE;
    memcpy(d->u.metaspace.repl, "\xE2\x96\x81", 4U);
    d->u.metaspace.repl_len = 3U;
    d->u.metaspace.prepend_scheme = scheme;
    return d;
}

static velri_tok_decoder *conv_dec_replace_lit(const char *pat, size_t pat_len, const char *rep,
                                               size_t rep_len) {
    velri_tok_decoder *d = (velri_tok_decoder *)calloc(1U, sizeof(*d));
    if (!d) return nullptr;
    d->kind = VELRI_DEC_IR_REPLACE;
    d->u.replace.is_regex = false;
    d->u.replace.pattern = conv_dup_bytes(pat, pat_len);
    d->u.replace.content = conv_dup_bytes(rep, rep_len);
    if (!d->u.replace.pattern || !d->u.replace.content) {
        velri_tok_decoder_free(d);
        return nullptr;
    }
    d->u.replace.pattern_len = pat_len;
    d->u.replace.content_len = rep_len;
    return d;
}

static velri_tok_decoder *conv_dec_byte_fallback(void) {
    velri_tok_decoder *d = (velri_tok_decoder *)calloc(1U, sizeof(*d));
    if (!d) return nullptr;
    d->kind = VELRI_DEC_IR_BYTE_FALLBACK;
    return d;
}

static velri_tok_decoder *conv_dec_fuse(void) {
    velri_tok_decoder *d = (velri_tok_decoder *)calloc(1U, sizeof(*d));
    if (!d) return nullptr;
    d->kind = VELRI_DEC_IR_FUSE;
    return d;
}

static velri_tok_decoder *conv_dec_strip(const char *content, size_t len, size_t start,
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

static velri_tok_decoder *conv_dec_seq_wrap(velri_tok_decoder **items, size_t count) {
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

static velri_rc conv_build_template_postproc(int32_t bos_id, bool add_bos, int32_t eos_id,
                                             bool add_eos, velri_tok_postproc **out_pp) {
    *out_pp = nullptr;
    bool use_bos = (add_bos && bos_id >= 0);
    bool use_eos = (add_eos && eos_id >= 0);
    if (!use_bos && !use_eos) return VELRI_RC_OK;

    size_t n = 1U + (use_bos ? 1U : 0U) + (use_eos ? 1U : 0U);
    velri_tok_postproc *pp = (velri_tok_postproc *)calloc(1U, sizeof(*pp));
    if (!pp) return VELRI_RC_ERR_NOMEM;
    pp->kind = VELRI_PP_TEMPLATE;
    pp->u.tmpl.single = (velri_tok_pp_piece *)calloc(n, sizeof(*pp->u.tmpl.single));
    if (!pp->u.tmpl.single) {
        free(pp);
        return VELRI_RC_ERR_NOMEM;
    }
    pp->u.tmpl.single_count = n;

    size_t idx = 0U;
    if (use_bos) {
        int32_t *ids = (int32_t *)malloc(sizeof(int32_t));
        if (!ids) {
            velri_tok_postproc_free(pp);
            return VELRI_RC_ERR_NOMEM;
        }
        ids[0] = bos_id;
        pp->u.tmpl.single[idx++] = (velri_tok_pp_piece){
            .is_special = true, .seq_id = 0U, .type_id = 0U, .special_ids = ids, .num_special_ids = 1U};
    }
    pp->u.tmpl.single[idx++] =
        (velri_tok_pp_piece){.is_special = false, .seq_id = 0U, .type_id = 0U};
    if (use_eos) {
        int32_t *ids = (int32_t *)malloc(sizeof(int32_t));
        if (!ids) {
            velri_tok_postproc_free(pp);
            return VELRI_RC_ERR_NOMEM;
        }
        ids[0] = eos_id;
        pp->u.tmpl.single[idx++] = (velri_tok_pp_piece){
            .is_special = true, .seq_id = 0U, .type_id = 0U, .special_ids = ids, .num_special_ids = 1U};
    }
    *out_pp = pp;
    return VELRI_RC_OK;
}

static velri_rc conv_build_regex_bytelevel_pt(const char *pattern, size_t pattern_len,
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
    velri_tok_pretok *seq = conv_pt_seq_wrap(items, 2U);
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

static velri_rc conv_build_spm_bpe_merges(velri_tok_model *m, const velri_tok_vocab *vocab,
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

/* ============================================================================
 * 1. SentencePiece `.model` Protobuf Wire Decoder -> Generic Pipeline IR
 * ============================================================================ */

static bool pb_read_varint(const uint8_t *buf, size_t len, size_t *pos, uint64_t *out) {
    uint64_t val = 0U;
    unsigned shift = 0U;
    for (unsigned i = 0U; i < 10U; ++i) {
        if (*pos >= len) return false;
        uint8_t b = buf[(*pos)++];
        if (i == 9U && (b & 0xFEU) != 0U) return false;
        val |= (uint64_t)(b & 0x7FU) << shift;
        if ((b & 0x80U) == 0U) {
            *out = val;
            return true;
        }
        shift += 7U;
    }
    return false;
}

static bool pb_read_fixed32(const uint8_t *buf, size_t len, size_t *pos, uint32_t *out) {
    if (len - *pos < 4U) return false;
    const uint8_t *p = buf + *pos;
    *out = (uint32_t)p[0] | ((uint32_t)p[1] << 8U) | ((uint32_t)p[2] << 16U) |
           ((uint32_t)p[3] << 24U);
    *pos += 4U;
    return true;
}

static bool pb_read_bytes(const uint8_t *buf, size_t len, size_t *pos, const uint8_t **out_ptr,
                          size_t *out_len) {
    uint64_t n = 0U;
    if (!pb_read_varint(buf, len, pos, &n)) return false;
    if (n > (uint64_t)(len - *pos)) return false;
    *out_ptr = buf + *pos;
    *out_len = (size_t)n;
    *pos += (size_t)n;
    return true;
}

static bool pb_skip_field(const uint8_t *buf, size_t len, size_t *pos, uint32_t wire_type) {
    uint64_t dummy = 0U;
    const uint8_t *dp = nullptr;
    size_t dl = 0U;
    switch (wire_type) {
    case 0U: /* varint */
        return pb_read_varint(buf, len, pos, &dummy);
    case 1U: /* 64-bit */
        if (len - *pos < 8U) return false;
        *pos += 8U;
        return true;
    case 2U: /* length-delimited */
        return pb_read_bytes(buf, len, pos, &dp, &dl);
    case 5U: /* 32-bit */
        if (len - *pos < 4U) return false;
        *pos += 4U;
        return true;
    default:
        return false;
    }
}

static bool pb_read_tag(const uint8_t *buf, size_t len, size_t *pos, uint32_t *out_fn,
                        uint32_t *out_wt) {
    uint64_t tag = 0U;
    if (!pb_read_varint(buf, len, pos, &tag)) return false;
    uint64_t fn64 = tag >> 3U;
    if (fn64 == 0U || fn64 > 0x1FFFFFFFU) return false;
    *out_fn = (uint32_t)fn64;
    *out_wt = (uint32_t)(tag & 7U);
    return true;
}

static bool pb_varint_to_i32(uint64_t v, int32_t *out) {
    if (v <= (uint64_t)INT32_MAX) {
        *out = (int32_t)v;
        return true;
    }
    if (v >= 0xFFFFFFFF80000000ULL) {
        uint32_t u = (uint32_t)v;
        int32_t s = 0;
        memcpy(&s, &u, sizeof(s));
        *out = s;
        return true;
    }
    return false;
}

static bool conv_valid_special_id(int32_t id, size_t vocab_size) {
    if (id == -1) return true;
    if (id < -1) return false;
    return (size_t)id < vocab_size;
}

typedef struct {
    const char *piece;
    size_t len;
    double score;
    uint8_t type; /* 1=NORMAL, 2=UNKNOWN, 3=CONTROL, 4=USER_DEFINED, 5=UNUSED, 6=BYTE */
} spm_piece_rec;

typedef struct {
    uint32_t model_type; /* 1=UNIGRAM, 2=BPE, 3=WORD, 4=CHAR */
    bool byte_fallback;
    bool split_digits;
    int32_t unk_id;
    int32_t bos_id;
    int32_t eos_id;
    int32_t pad_id;
    bool has_unk_id;
    bool has_bos_id;
    bool has_eos_id;
    bool has_pad_id;

    const uint8_t *precompiled;
    size_t precompiled_len;
    bool add_dummy_prefix;
    bool remove_extra_whitespaces;
    bool escape_whitespaces;
} spm_spec;

static bool spm_parse_piece(const uint8_t *buf, size_t len, spm_piece_rec *out) {
    *out = (spm_piece_rec){.piece = "", .len = 0U, .score = 0.0, .type = 1U};
    size_t pos = 0U;
    while (pos < len) {
        uint32_t fn = 0U;
        uint32_t wt = 0U;
        if (!pb_read_tag(buf, len, &pos, &fn, &wt)) return false;
        if (fn == 1U && wt == 2U) {
            const uint8_t *p = nullptr;
            size_t plen = 0U;
            if (!pb_read_bytes(buf, len, &pos, &p, &plen)) return false;
            out->piece = (const char *)p;
            out->len = plen;
        } else if (fn == 2U && wt == 5U) {
            uint32_t u32 = 0U;
            if (!pb_read_fixed32(buf, len, &pos, &u32)) return false;
            float f = 0.0f;
            memcpy(&f, &u32, sizeof(f));
            out->score = (double)f;
        } else if (fn == 3U && wt == 0U) {
            uint64_t v = 0U;
            if (!pb_read_varint(buf, len, &pos, &v)) return false;
            if (v > 255U) return false;
            out->type = (uint8_t)v;
        } else {
            if (!pb_skip_field(buf, len, &pos, wt)) return false;
        }
    }
    return true;
}

static bool spm_parse_trainer_spec(const uint8_t *buf, size_t len, spm_spec *sp) {
    size_t pos = 0U;
    while (pos < len) {
        uint32_t fn = 0U;
        uint32_t wt = 0U;
        if (!pb_read_tag(buf, len, &pos, &fn, &wt)) return false;
        if (wt == 0U) {
            uint64_t v = 0U;
            if (!pb_read_varint(buf, len, &pos, &v)) return false;
            switch (fn) {
            case 3U:
                if (v > UINT32_MAX) return false;
                sp->model_type = (uint32_t)v;
                break;
            case 25U: sp->split_digits = (v != 0U); break;
            case 35U: sp->byte_fallback = (v != 0U); break;
            case 40U:
                if (!pb_varint_to_i32(v, &sp->unk_id)) return false;
                sp->has_unk_id = true;
                break;
            case 41U:
                if (!pb_varint_to_i32(v, &sp->bos_id)) return false;
                sp->has_bos_id = true;
                break;
            case 42U:
                if (!pb_varint_to_i32(v, &sp->eos_id)) return false;
                sp->has_eos_id = true;
                break;
            case 43U:
                if (!pb_varint_to_i32(v, &sp->pad_id)) return false;
                sp->has_pad_id = true;
                break;
            default: break;
            }
        } else {
            if (!pb_skip_field(buf, len, &pos, wt)) return false;
        }
    }
    return true;
}

static bool spm_parse_normalizer_spec(const uint8_t *buf, size_t len, spm_spec *sp) {
    size_t pos = 0U;
    while (pos < len) {
        uint32_t fn = 0U;
        uint32_t wt = 0U;
        if (!pb_read_tag(buf, len, &pos, &fn, &wt)) return false;
        if (fn == 2U && wt == 2U) {
            if (!pb_read_bytes(buf, len, &pos, &sp->precompiled, &sp->precompiled_len)) {
                return false;
            }
        } else if (wt == 0U) {
            uint64_t v = 0U;
            if (!pb_read_varint(buf, len, &pos, &v)) return false;
            switch (fn) {
            case 3U: sp->add_dummy_prefix = (v != 0U); break;
            case 4U: sp->remove_extra_whitespaces = (v != 0U); break;
            case 5U: sp->escape_whitespaces = (v != 0U); break;
            default: break;
            }
        } else {
            if (!pb_skip_field(buf, len, &pos, wt)) return false;
        }
    }
    return true;
}

velri_rc velri_tokenizer_load_from_sentencepiece(const uint8_t *model_bytes, size_t model_len,
                                                 velri_tokenizer **out_tok, char *err_msg,
                                                 size_t err_cap) {
    if (err_msg && err_cap > 0U) err_msg[0] = '\0';
    if (!model_bytes || model_len == 0U || !out_tok) return VELRI_RC_ERR_INVALID;
    *out_tok = nullptr;

    spm_spec sp = {
        .model_type = 1U, /* UNIGRAM default */
        .byte_fallback = false,
        .split_digits = false,
        .unk_id = 0,
        .bos_id = 1,
        .eos_id = 2,
        .pad_id = -1,
        .has_unk_id = false,
        .precompiled = nullptr,
        .precompiled_len = 0U,
        .add_dummy_prefix = true,
        .remove_extra_whitespaces = true,
        .escape_whitespaces = true,
    };

    spm_piece_rec *pieces = nullptr;
    size_t n_pieces = 0U;
    size_t cap_pieces = 0U;

    size_t pos = 0U;
    while (pos < model_len) {
        uint64_t tag = 0U;
        if (!pb_read_varint(model_bytes, model_len, &pos, &tag)) {
            free(pieces);
            velri_set_errf(err_msg, err_cap, "sentencepiece: truncated protobuf tag");
            return VELRI_RC_ERR_INVALID;
        }
        uint64_t fn64 = tag >> 3U;
        if (fn64 == 0U || fn64 > 0x1FFFFFFFU) {
            free(pieces);
            velri_set_errf(err_msg, err_cap, "sentencepiece: invalid protobuf field number");
            return VELRI_RC_ERR_INVALID;
        }
        uint32_t fn = (uint32_t)fn64;
        uint32_t wt = (uint32_t)(tag & 7U);

        if (fn == 1U && wt == 2U) {
            const uint8_t *sub = nullptr;
            size_t sub_len = 0U;
            if (!pb_read_bytes(model_bytes, model_len, &pos, &sub, &sub_len)) {
                free(pieces);
                velri_set_errf(err_msg, err_cap, "sentencepiece: truncated piece entry");
                return VELRI_RC_ERR_INVALID;
            }
            spm_piece_rec rec;
            if (!spm_parse_piece(sub, sub_len, &rec)) {
                free(pieces);
                velri_set_errf(err_msg, err_cap, "sentencepiece: malformed piece entry");
                return VELRI_RC_ERR_INVALID;
            }
            if (n_pieces == cap_pieces) {
                size_t nc = cap_pieces ? cap_pieces * 2U : 1024U;
                if (nc > (size_t)INT32_MAX || nc > SIZE_MAX / sizeof(spm_piece_rec)) {
                    free(pieces);
                    return VELRI_RC_ERR_OVERFLOW;
                }
                spm_piece_rec *np = (spm_piece_rec *)realloc(pieces, nc * sizeof(spm_piece_rec));
                if (!np) {
                    free(pieces);
                    return VELRI_RC_ERR_NOMEM;
                }
                pieces = np;
                cap_pieces = nc;
            }
            pieces[n_pieces++] = rec;
        } else if (fn == 2U && wt == 2U) {
            const uint8_t *sub = nullptr;
            size_t sub_len = 0U;
            if (!pb_read_bytes(model_bytes, model_len, &pos, &sub, &sub_len) ||
                !spm_parse_trainer_spec(sub, sub_len, &sp)) {
                free(pieces);
                velri_set_errf(err_msg, err_cap, "sentencepiece: malformed trainer_spec");
                return VELRI_RC_ERR_INVALID;
            }
        } else if (fn == 3U && wt == 2U) {
            const uint8_t *sub = nullptr;
            size_t sub_len = 0U;
            if (!pb_read_bytes(model_bytes, model_len, &pos, &sub, &sub_len) ||
                !spm_parse_normalizer_spec(sub, sub_len, &sp)) {
                free(pieces);
                velri_set_errf(err_msg, err_cap, "sentencepiece: malformed normalizer_spec");
                return VELRI_RC_ERR_INVALID;
            }
        } else {
            if (!pb_skip_field(model_bytes, model_len, &pos, wt)) {
                free(pieces);
                velri_set_errf(err_msg, err_cap, "sentencepiece: invalid/truncated protobuf field");
                return VELRI_RC_ERR_INVALID;
            }
        }
    }

    if (n_pieces == 0U || n_pieces > (size_t)INT32_MAX) {
        free(pieces);
        velri_set_errf(err_msg, err_cap, "sentencepiece: empty or oversized vocabulary");
        return VELRI_RC_ERR_INVALID;
    }
    if (sp.model_type < 1U || sp.model_type > 4U) {
        free(pieces);
        velri_set_errf(err_msg, err_cap, "sentencepiece: unsupported model_type %u", sp.model_type);
        return VELRI_RC_ERR_UNSUPPORTED;
    }

    /* If unk_id was not explicit in trainer_spec, locate UNKNOWN piece type == 2. */
    if (!sp.has_unk_id) {
        for (size_t i = 0U; i < n_pieces; ++i) {
            if (pieces[i].type == 2U) {
                sp.unk_id = (int32_t)i;
                break;
            }
        }
    }
    /* Normalize unset defaults only if vocabulary is smaller than default IDs (1/2). */
    if (!sp.has_bos_id && sp.bos_id >= 0 && (size_t)sp.bos_id >= n_pieces) sp.bos_id = -1;
    if (!sp.has_eos_id && sp.eos_id >= 0 && (size_t)sp.eos_id >= n_pieces) sp.eos_id = -1;
    if (!conv_valid_special_id(sp.unk_id, n_pieces) ||
        !conv_valid_special_id(sp.bos_id, n_pieces) ||
        !conv_valid_special_id(sp.eos_id, n_pieces) ||
        !conv_valid_special_id(sp.pad_id, n_pieces)) {
        free(pieces);
        velri_set_errf(err_msg, err_cap,
                       "sentencepiece: special token ID out of range (unk=%d bos=%d eos=%d pad=%d, n_pieces=%zu)",
                       sp.unk_id, sp.bos_id, sp.eos_id, sp.pad_id, n_pieces);
        return VELRI_RC_ERR_INVALID;
    }

    struct velri_tokenizer *tok = (struct velri_tokenizer *)calloc(1U, sizeof(*tok));
    if (!tok) {
        free(pieces);
        return VELRI_RC_ERR_NOMEM;
    }
    velri_tok_vocab_init(&tok->vocab);
    velri_tok_added_init(&tok->added);
    tok->unk_id = sp.unk_id;
    tok->bos_id = sp.bos_id;
    tok->pad_id = sp.pad_id;
    if (sp.eos_id >= 0) velri_tok_eos_add(tok->eos_ids, &tok->num_eos_ids, sp.eos_id);

    double *scores = (double *)malloc(n_pieces * sizeof(double));
    uint8_t *types = (uint8_t *)malloc(n_pieces * sizeof(uint8_t));
    if (!scores || !types) {
        free(scores);
        free(types);
        free(pieces);
        velri_tokenizer_destroy(tok);
        return VELRI_RC_ERR_NOMEM;
    }

    velri_rc rc = VELRI_RC_OK;
    for (size_t i = 0U; i < n_pieces; ++i) {
        if (!isfinite(pieces[i].score)) {
            velri_set_errf(err_msg, err_cap, "sentencepiece: non-finite piece score");
            rc = VELRI_RC_ERR_INVALID;
            goto fail;
        }
        scores[i] = pieces[i].score;
        types[i] = pieces[i].type;

        bool is_control = (pieces[i].type == 3U);
        bool is_user_def = (pieces[i].type == 4U);
        bool is_added = (is_control || is_user_def);
        bool in_model = (pieces[i].type == 1U || pieces[i].type == 2U || pieces[i].type == 6U);

        rc = velri_tok_vocab_add(&tok->vocab, (int32_t)i, pieces[i].piece, pieces[i].len, in_model,
                                 is_added, is_control);
        if (rc != VELRI_RC_OK) goto fail;

        if (is_added && pieces[i].len > 0U) {
            rc = velri_tok_added_add(&tok->added, (int32_t)i, pieces[i].piece, pieces[i].len,
                                     is_control, false, false, false, false);
            if (rc != VELRI_RC_OK) goto fail;
        }
    }

    rc = velri_tok_vocab_build_hashes(&tok->vocab);
    if (rc != VELRI_RC_OK) goto fail;

    /* Normalizer pipeline. */
    velri_tok_norm *norms[5];
    size_t n_norms = 0U;
    if (sp.precompiled && sp.precompiled_len > 0U) {
        velri_tok_norm *pc = (velri_tok_norm *)calloc(1U, sizeof(*pc));
        if (!pc) {
            rc = VELRI_RC_ERR_NOMEM;
            goto fail;
        }
        rc = velri_tok_norm_decode_precompiled_raw(sp.precompiled, sp.precompiled_len, pc, err_msg,
                                                   err_cap);
        if (rc != VELRI_RC_OK) {
            velri_tok_norm_free(pc);
            goto fail;
        }
        norms[n_norms++] = pc;
    }

    if (sp.model_type == 2U && sp.escape_whitespaces) {
        if (sp.remove_extra_whitespaces && sp.precompiled_len == 0U) {
            velri_tok_norm *rws =
                conv_norm_replace_regex("[ \\t\\r\\n]+", 10U, " ", 1U, err_msg, err_cap);
            velri_tok_norm *st = conv_norm_strip(true, true);
            if (!rws || !st) {
                velri_tok_norm_free(rws);
                velri_tok_norm_free(st);
                for (size_t i = 0U; i < n_norms; ++i) velri_tok_norm_free(norms[i]);
                rc = VELRI_RC_ERR_NOMEM;
                goto fail;
            }
            norms[n_norms++] = rws;
            norms[n_norms++] = st;
        }
        if (sp.add_dummy_prefix) {
            velri_tok_norm *pr = conv_norm_prepend("\xE2\x96\x81", 3U);
            if (!pr) {
                for (size_t i = 0U; i < n_norms; ++i) velri_tok_norm_free(norms[i]);
                rc = VELRI_RC_ERR_NOMEM;
                goto fail;
            }
            norms[n_norms++] = pr;
        }
        velri_tok_norm *rp = conv_norm_replace_lit(" ", 1U, "\xE2\x96\x81", 3U);
        if (!rp) {
            for (size_t i = 0U; i < n_norms; ++i) velri_tok_norm_free(norms[i]);
            rc = VELRI_RC_ERR_NOMEM;
            goto fail;
        }
        norms[n_norms++] = rp;
    }

    if (n_norms > 0U) {
        tok->normalizer = conv_norm_seq_wrap(norms, n_norms);
        if (!tok->normalizer) {
            rc = VELRI_RC_ERR_NOMEM;
            goto fail;
        }
    }

    /* Pre-tokenizer pipeline. */
    velri_tok_pretok *pts[3];
    size_t n_pts = 0U;
    velri_tok_prepend_scheme scheme =
        sp.add_dummy_prefix ? VELRI_PREPEND_ALWAYS : VELRI_PREPEND_NEVER;

    if (sp.model_type != 2U) {
        if (sp.remove_extra_whitespaces) {
            velri_tok_pretok *ws = conv_pt_whitespace_split();
            if (!ws) {
                rc = VELRI_RC_ERR_NOMEM;
                goto fail;
            }
            pts[n_pts++] = ws;
        }
        if (sp.escape_whitespaces) {
            velri_tok_pretok *ms = conv_pt_metaspace(scheme, sp.remove_extra_whitespaces);
            if (!ms) {
                for (size_t i = 0U; i < n_pts; ++i) velri_tok_pretok_free(pts[i]);
                rc = VELRI_RC_ERR_NOMEM;
                goto fail;
            }
            pts[n_pts++] = ms;
        }
    }
    if (sp.split_digits) {
        velri_tok_pretok *dg = conv_pt_digits(true);
        if (!dg) {
            for (size_t i = 0U; i < n_pts; ++i) velri_tok_pretok_free(pts[i]);
            rc = VELRI_RC_ERR_NOMEM;
            goto fail;
        }
        pts[n_pts++] = dg;
    }
    if (n_pts > 0U) {
        tok->pre_tokenizer = conv_pt_seq_wrap(pts, n_pts);
        if (!tok->pre_tokenizer) {
            rc = VELRI_RC_ERR_NOMEM;
            goto fail;
        }
    }

    /* Model. */
    if (sp.model_type == 1U) {
        rc = velri_tok_unigram_build(&tok->model, &tok->vocab, scores, (uint32_t)n_pieces,
                                     sp.unk_id, sp.byte_fallback);
        if (rc != VELRI_RC_OK) goto fail;
    } else if (sp.model_type == 2U) {
        tok->model.kind = VELRI_MODEL_BPE;
        tok->model.u.bpe.unk_id = sp.unk_id;
        tok->model.u.bpe.byte_fallback = sp.byte_fallback;
        velri_tok_bpe_populate_byte_tokens(&tok->model, &tok->vocab);
        rc = conv_build_spm_bpe_merges(&tok->model, &tok->vocab, scores, types, (uint32_t)n_pieces);
        if (rc != VELRI_RC_OK) goto fail;
    } else if (sp.model_type == 3U) {
        tok->model.kind = VELRI_MODEL_WORDLEVEL;
        tok->model.u.wordlevel.unk_id = sp.unk_id;
    } else {
        tok->model.kind = VELRI_MODEL_BPE;
        tok->model.u.bpe.unk_id = sp.unk_id;
        tok->model.u.bpe.byte_fallback = sp.byte_fallback;
        velri_tok_bpe_populate_byte_tokens(&tok->model, &tok->vocab);
    }

    /* Decoder pipeline. */
    if (sp.byte_fallback && sp.escape_whitespaces) {
        velri_tok_decoder *decs[4];
        size_t n_decs = 0U;
        decs[n_decs++] = conv_dec_replace_lit("\xE2\x96\x81", 3U, " ", 1U);
        decs[n_decs++] = conv_dec_byte_fallback();
        decs[n_decs++] = conv_dec_fuse();
        if (sp.add_dummy_prefix) {
            decs[n_decs++] = conv_dec_strip(" ", 1U, 1U, 0U);
        }
        bool ok = true;
        for (size_t i = 0U; i < n_decs; ++i) {
            if (!decs[i]) ok = false;
        }
        if (!ok) {
            for (size_t i = 0U; i < n_decs; ++i) velri_tok_decoder_free(decs[i]);
            rc = VELRI_RC_ERR_NOMEM;
            goto fail;
        }
        tok->decoder = conv_dec_seq_wrap(decs, n_decs);
        if (!tok->decoder) {
            rc = VELRI_RC_ERR_NOMEM;
            goto fail;
        }
    } else if (sp.escape_whitespaces) {
        tok->decoder = conv_dec_metaspace(scheme);
        if (!tok->decoder) {
            rc = VELRI_RC_ERR_NOMEM;
            goto fail;
        }
    } else if (sp.byte_fallback) {
        velri_tok_decoder *decs[2] = {conv_dec_byte_fallback(), conv_dec_fuse()};
        if (!decs[0] || !decs[1]) {
            velri_tok_decoder_free(decs[0]);
            velri_tok_decoder_free(decs[1]);
            rc = VELRI_RC_ERR_NOMEM;
            goto fail;
        }
        tok->decoder = conv_dec_seq_wrap(decs, 2U);
        if (!tok->decoder) {
            rc = VELRI_RC_ERR_NOMEM;
            goto fail;
        }
    }

    rc = velri_tok_added_build(&tok->added, tok->normalizer);
    if (rc != VELRI_RC_OK) goto fail;

    free(scores);
    free(types);
    free(pieces);
    *out_tok = tok;
    return VELRI_RC_OK;

fail:
    free(scores);
    free(types);
    free(pieces);
    velri_tokenizer_destroy(tok);
    return rc;
}

/* ============================================================================
 * 2. OpenAI `.tiktoken` Converter -> Generic ByteLevel + BPE Pipeline IR
 * ============================================================================ */

static int tt_b64_val(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return (int)(c - 'A');
    if (c >= 'a' && c <= 'z') return (int)(c - 'a') + 26;
    if (c >= '0' && c <= '9') return (int)(c - '0') + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

static velri_rc tt_b64_decode(const char *s, size_t len, uint8_t **out, size_t *out_len) {
    *out = nullptr;
    *out_len = 0U;
    if (len == 0U || (len % 4U) != 0U) return VELRI_RC_ERR_INVALID;

    size_t max_out = (len / 4U) * 3U;
    uint8_t *buf = (uint8_t *)malloc(max_out ? max_out : 1U);
    if (!buf) return VELRI_RC_ERR_NOMEM;

    size_t n = 0U;
    size_t pad = 0U;
    uint32_t acc = 0U;
    int bits = 0;

    for (size_t i = 0U; i < len; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (c == '=') {
            pad++;
            if (pad > 2U) {
                free(buf);
                return VELRI_RC_ERR_INVALID;
            }
            continue;
        }
        if (pad > 0U) {
            free(buf);
            return VELRI_RC_ERR_INVALID;
        }
        int v = tt_b64_val(c);
        if (v < 0) {
            free(buf);
            return VELRI_RC_ERR_INVALID;
        }
        acc = (acc << 6U) | (uint32_t)v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            buf[n++] = (uint8_t)((acc >> (unsigned)bits) & 0xFFU);
        }
    }
    *out = buf;
    *out_len = n;
    return VELRI_RC_OK;
}

typedef struct {
    uint8_t *raw;
    size_t raw_len;
    int32_t rank;
} tt_entry;

static int cmp_tt_rank(const void *pa, const void *pb) {
    const tt_entry *a = (const tt_entry *)pa;
    const tt_entry *b = (const tt_entry *)pb;
    if (a->rank < b->rank) return -1;
    if (a->rank > b->rank) return 1;
    return 0;
}

static velri_rc tt_bytes_to_bl_utf8(const uint8_t *raw, size_t len, velri_tok_buf *out) {
    velri_tok_buf_clear(out);
    for (size_t i = 0U; i < len; ++i) {
        char u[2];
        size_t ul = 0U;
        velri_tok_byte_to_utf8(raw[i], u, &ul);
        velri_rc rc = velri_tok_buf_append(out, u, ul);
        if (rc != VELRI_RC_OK) return rc;
    }
    return VELRI_RC_OK;
}

velri_rc velri_tokenizer_load_from_tiktoken(const char *tiktoken_data, size_t tiktoken_len,
                                            const char *pattern, size_t pattern_len,
                                            const velri_tiktoken_special *special_tokens,
                                            size_t num_special_tokens, velri_tokenizer **out_tok,
                                            char *err_msg, size_t err_cap) {
    if (err_msg && err_cap > 0U) err_msg[0] = '\0';
    if (!tiktoken_data || tiktoken_len == 0U || !out_tok) return VELRI_RC_ERR_INVALID;
    *out_tok = nullptr;
    if (pattern_len > 0U && !pattern) {
        velri_set_errf(err_msg, err_cap, "tiktoken: null pattern with non-zero pattern_len");
        return VELRI_RC_ERR_INVALID;
    }
    if (num_special_tokens > 0U && !special_tokens) {
        velri_set_errf(err_msg, err_cap,
                       "tiktoken: null special_tokens with non-zero num_special_tokens");
        return VELRI_RC_ERR_INVALID;
    }
    for (size_t i = 0U; i < num_special_tokens; ++i) {
        const velri_tiktoken_special *st = &special_tokens[i];
        if (!st->text || st->text_len == 0U || st->id < 0) {
            velri_set_errf(err_msg, err_cap, "tiktoken: invalid special token at index %zu", i);
            return VELRI_RC_ERR_INVALID;
        }
    }

    tt_entry *entries = nullptr;
    size_t n_entries = 0U;
    size_t cap_entries = 0U;
    velri_rc rc = VELRI_RC_OK;

    /* 1. Strictly parse `<base64_bytes> <non_negative_int_rank>` lines. */
    size_t pos = 0U;
    while (pos < tiktoken_len) {
        size_t line_start = pos;
        while (pos < tiktoken_len && tiktoken_data[pos] != '\n') pos++;
        size_t line_end = pos;
        if (pos < tiktoken_len && tiktoken_data[pos] == '\n') pos++;
        if (line_end > line_start && tiktoken_data[line_end - 1U] == '\r') line_end--;
        if (line_end == line_start) continue;

        const char *line = tiktoken_data + line_start;
        size_t line_len = line_end - line_start;
        const char *sp = (const char *)memchr(line, ' ', line_len);
        if (!sp || sp == line || sp + 1 >= line + line_len) {
            velri_set_errf(err_msg, err_cap, "tiktoken: malformed line");
            rc = VELRI_RC_ERR_INVALID;
            goto fail_entries;
        }
        size_t b64_len = (size_t)(sp - line);
        const char *rstr = sp + 1;
        size_t rlen = line_len - b64_len - 1U;
        if (rlen == 0U) {
            velri_set_errf(err_msg, err_cap, "tiktoken: missing rank");
            rc = VELRI_RC_ERR_INVALID;
            goto fail_entries;
        }
        int64_t rank = 0;
        for (size_t k = 0U; k < rlen; ++k) {
            if (rstr[k] < '0' || rstr[k] > '9') {
                velri_set_errf(err_msg, err_cap, "tiktoken: invalid non-digit rank");
                rc = VELRI_RC_ERR_INVALID;
                goto fail_entries;
            }
            rank = rank * 10 + (int64_t)(rstr[k] - '0');
            if (rank > INT32_MAX) {
                velri_set_errf(err_msg, err_cap, "tiktoken: rank overflow");
                rc = VELRI_RC_ERR_OVERFLOW;
                goto fail_entries;
            }
        }

        uint8_t *raw = nullptr;
        size_t raw_len = 0U;
        rc = tt_b64_decode(line, b64_len, &raw, &raw_len);
        if (rc != VELRI_RC_OK || raw_len == 0U) {
            free(raw);
            velri_set_errf(err_msg, err_cap, "tiktoken: invalid base64 token");
            rc = (rc == VELRI_RC_ERR_NOMEM) ? rc : VELRI_RC_ERR_INVALID;
            goto fail_entries;
        }

        if (n_entries == cap_entries) {
            size_t nc = cap_entries ? cap_entries * 2U : 1024U;
            if (nc > SIZE_MAX / sizeof(tt_entry)) {
                free(raw);
                rc = VELRI_RC_ERR_OVERFLOW;
                goto fail_entries;
            }
            tt_entry *ne = (tt_entry *)realloc(entries, nc * sizeof(tt_entry));
            if (!ne) {
                free(raw);
                rc = VELRI_RC_ERR_NOMEM;
                goto fail_entries;
            }
            entries = ne;
            cap_entries = nc;
        }
        entries[n_entries++] = (tt_entry){.raw = raw, .raw_len = raw_len, .rank = (int32_t)rank};
    }

    if (n_entries == 0U) {
        velri_set_errf(err_msg, err_cap, "tiktoken: empty rank table");
        rc = VELRI_RC_ERR_INVALID;
        goto fail_entries;
    }

    qsort(entries, n_entries, sizeof(*entries), cmp_tt_rank);
    for (size_t i = 1U; i < n_entries; ++i) {
        if (entries[i].rank == entries[i - 1U].rank) {
            velri_set_errf(err_msg, err_cap, "tiktoken: duplicate rank %d", entries[i].rank);
            rc = VELRI_RC_ERR_INVALID;
            goto fail_entries;
        }
    }

    struct velri_tokenizer *tok = (struct velri_tokenizer *)calloc(1U, sizeof(*tok));
    if (!tok) {
        rc = VELRI_RC_ERR_NOMEM;
        goto fail_entries;
    }
    velri_tok_vocab_init(&tok->vocab);
    velri_tok_added_init(&tok->added);
    tok->unk_id = -1;
    tok->bos_id = -1;
    tok->pad_id = -1;

    velri_tok_buf bl_buf;
    velri_tok_buf_init(&bl_buf);

    /* 2. Populate ByteLevel vocabulary from raw byte sequences. */
    size_t n_multi = 0U;
    for (size_t i = 0U; i < n_entries; ++i) {
        rc = tt_bytes_to_bl_utf8(entries[i].raw, entries[i].raw_len, &bl_buf);
        if (rc != VELRI_RC_OK) goto fail_tok;
        rc = velri_tok_vocab_add(&tok->vocab, entries[i].rank, bl_buf.data, bl_buf.len, true, false,
                                 false);
        if (rc != VELRI_RC_OK) goto fail_tok;
        if (entries[i].raw_len >= 2U) n_multi++;
    }

    /* Register optional special tokens. */
    for (size_t i = 0U; i < num_special_tokens; ++i) {
        const velri_tiktoken_special *st = &special_tokens[i];
        if (!st->text || st->text_len == 0U || st->id < 0) {
            rc = VELRI_RC_ERR_INVALID;
            goto fail_tok;
        }
        rc = velri_tok_vocab_add(&tok->vocab, st->id, st->text, st->text_len, false, true, true);
        if (rc == VELRI_RC_OK) {
            rc = velri_tok_added_add(&tok->added, st->id, st->text, st->text_len, true, false,
                                     false, false, false);
        }
        if (rc != VELRI_RC_OK) goto fail_tok;
    }

    rc = velri_tok_vocab_build_hashes(&tok->vocab);
    if (rc != VELRI_RC_OK) goto fail_tok;

    /* 3. Reconstruct exact BPE merges in ascending rank order. */
    tok->model.kind = VELRI_MODEL_BPE;
    tok->model.u.bpe.unk_id = -1;
    rc = velri_tok_bpe_alloc_merges(&tok->model, n_multi);
    if (rc != VELRI_RC_OK) goto fail_tok;

    int32_t *parts = nullptr;
    size_t parts_cap = 0U;
    velri_tok_buf pair_buf;
    velri_tok_buf_init(&pair_buf);
    uint32_t merge_rank = 0U;

    for (size_t i = 0U; i < n_entries; ++i) {
        const tt_entry *e = &entries[i];
        if (e->raw_len < 2U) continue;
        if (e->raw_len > parts_cap) {
            if (e->raw_len > SIZE_MAX / sizeof(int32_t)) {
                free(parts);
                velri_tok_buf_free(&pair_buf);
                rc = VELRI_RC_ERR_OVERFLOW;
                goto fail_tok;
            }
            int32_t *np = (int32_t *)realloc(parts, e->raw_len * sizeof(int32_t));
            if (!np) {
                free(parts);
                velri_tok_buf_free(&pair_buf);
                rc = VELRI_RC_ERR_NOMEM;
                goto fail_tok;
            }
            parts = np;
            parts_cap = e->raw_len;
        }
        size_t n_parts = 0U;
        bool all_found = true;
        for (size_t b = 0U; b < e->raw_len; ++b) {
            char u[2];
            size_t ul = 0U;
            velri_tok_byte_to_utf8(e->raw[b], u, &ul);
            int32_t bid = velri_tok_vocab_lookup_model(&tok->vocab, u, ul);
            if (bid < 0) {
                all_found = false;
                break;
            }
            parts[n_parts++] = bid;
        }
        if (!all_found) continue;

        /* Simulate tiktoken BPE restricted to ranks < e->rank until 2 parts remain. */
        while (n_parts > 2U) {
            int32_t best_id = INT32_MAX;
            size_t best_pos = SIZE_MAX;
            for (size_t k = 0U; k + 1U < n_parts; ++k) {
                size_t l1 = 0U, l2 = 0U;
                const char *p1 = velri_tok_vocab_piece(&tok->vocab, parts[k], &l1);
                const char *p2 = velri_tok_vocab_piece(&tok->vocab, parts[k + 1U], &l2);
                if (!p1 || !p2) continue;
                velri_tok_buf_clear(&pair_buf);
                rc = velri_tok_buf_append(&pair_buf, p1, l1);
                if (rc == VELRI_RC_OK) rc = velri_tok_buf_append(&pair_buf, p2, l2);
                if (rc != VELRI_RC_OK) {
                    free(parts);
                    velri_tok_buf_free(&pair_buf);
                    goto fail_tok;
                }
                int32_t cid = velri_tok_vocab_lookup_model(&tok->vocab, pair_buf.data, pair_buf.len);
                if (cid >= 0 && cid < e->rank && cid < best_id) {
                    best_id = cid;
                    best_pos = k;
                }
            }
            if (best_pos == SIZE_MAX) break;
            parts[best_pos] = best_id;
            if (best_pos + 2U < n_parts) {
                memmove(&parts[best_pos + 1U], &parts[best_pos + 2U],
                        (n_parts - best_pos - 2U) * sizeof(int32_t));
            }
            n_parts--;
        }

        if (n_parts == 2U) {
            velri_tok_bpe_insert_merge(&tok->model, parts[0], parts[1], merge_rank++, e->rank);
        }
    }

    free(parts);
    velri_tok_buf_free(&pair_buf);
    velri_tok_buf_free(&bl_buf);

    /* 4. Wire generic PreTokenizer + Decoder + AddedVocabulary. */
    rc = conv_build_regex_bytelevel_pt(pattern, pattern_len, &tok->pre_tokenizer, err_msg, err_cap);
    if (rc != VELRI_RC_OK) goto fail_tok_nobuf;

    tok->decoder = conv_dec_byte_level();
    if (!tok->decoder) {
        rc = VELRI_RC_ERR_NOMEM;
        goto fail_tok_nobuf;
    }

    rc = velri_tok_added_build(&tok->added, tok->normalizer);
    if (rc != VELRI_RC_OK) goto fail_tok_nobuf;

    for (size_t i = 0U; i < n_entries; ++i) free(entries[i].raw);
    free(entries);
    *out_tok = tok;
    return VELRI_RC_OK;

fail_tok:
    velri_tok_buf_free(&bl_buf);
fail_tok_nobuf:
    velri_tokenizer_destroy(tok);
fail_entries:
    for (size_t i = 0U; i < n_entries; ++i) free(entries[i].raw);
    free(entries);
    return rc;
}

/* ============================================================================
 * 3. Typed GGUF Tokenizer Metadata Converter -> Generic Pipeline IR
 * ============================================================================ */

static bool gguf_canonical_pre_regex(const char *pre_type, const char **out_regex) {
    *out_regex = nullptr;
    if (!pre_type || pre_type[0] == '\0' || strcmp(pre_type, "default") == 0 ||
        strcmp(pre_type, "gpt-2") == 0) {
        return true; /* ByteLevel default GPT-2 pattern */
    }
    if (strcmp(pre_type, "llama3") == 0 || strcmp(pre_type, "llama-bpe") == 0 ||
        strcmp(pre_type, "smaug-bpe") == 0) {
        *out_regex = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| "
                     "?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
        return true;
    }
    if (strcmp(pre_type, "qwen2") == 0) {
        *out_regex = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| "
                     "?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
        return true;
    }
    if (strcmp(pre_type, "o200k") == 0) {
        *out_regex =
            "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}"
            "\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}"
            "\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
            "\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
        return true;
    }
    return false;
}

velri_rc velri_tokenizer_load_from_gguf(const velri_gguf_tokenizer_meta *meta,
                                        velri_tokenizer **out_tok, char *err_msg, size_t err_cap) {
    if (err_msg && err_cap > 0U) err_msg[0] = '\0';
    if (!meta || !meta->model_type || !meta->tokens || meta->num_tokens == 0U || !out_tok) {
        return VELRI_RC_ERR_INVALID;
    }
    *out_tok = nullptr;

    if (meta->num_tokens > (uint32_t)INT32_MAX) {
        velri_set_errf(err_msg, err_cap, "gguf tokenizer: num_tokens %u exceeds INT32_MAX",
                       meta->num_tokens);
        return VELRI_RC_ERR_INVALID;
    }
    if (meta->num_merges > 0U && !meta->merges) {
        velri_set_errf(err_msg, err_cap,
                       "gguf tokenizer: null merges pointer with non-zero num_merges (%u)",
                       meta->num_merges);
        return VELRI_RC_ERR_INVALID;
    }
    if (!conv_valid_special_id(meta->unk_id, (size_t)meta->num_tokens) ||
        !conv_valid_special_id(meta->bos_id, (size_t)meta->num_tokens) ||
        !conv_valid_special_id(meta->eos_id, (size_t)meta->num_tokens) ||
        !conv_valid_special_id(meta->pad_id, (size_t)meta->num_tokens)) {
        velri_set_errf(err_msg, err_cap,
                       "gguf tokenizer: special token ID out of range (unk=%d bos=%d eos=%d pad=%d, num_tokens=%u)",
                       meta->unk_id, meta->bos_id, meta->eos_id, meta->pad_id, meta->num_tokens);
        return VELRI_RC_ERR_INVALID;
    }

    bool is_gpt2 = (strcmp(meta->model_type, "gpt2") == 0);
    bool is_llama = (strcmp(meta->model_type, "llama") == 0);
    bool is_t5 = (strcmp(meta->model_type, "t5") == 0);
    bool is_bert = (strcmp(meta->model_type, "bert") == 0);
    if (!is_gpt2 && !is_llama && !is_t5 && !is_bert) {
        velri_set_errf(err_msg, err_cap, "gguf tokenizer: unsupported model_type '%s'",
                       meta->model_type);
        return VELRI_RC_ERR_UNSUPPORTED;
    }

    struct velri_tokenizer *tok = (struct velri_tokenizer *)calloc(1U, sizeof(*tok));
    if (!tok) return VELRI_RC_ERR_NOMEM;
    velri_tok_vocab_init(&tok->vocab);
    velri_tok_added_init(&tok->added);
    tok->unk_id = meta->unk_id;
    tok->bos_id = meta->add_bos_token ? meta->bos_id : -1;
    tok->pad_id = meta->pad_id;
    if (meta->eos_id >= 0) velri_tok_eos_add(tok->eos_ids, &tok->num_eos_ids, meta->eos_id);

    double *scores = nullptr;
    uint8_t *types = nullptr;
    bool has_byte_tokens = false;
    velri_rc rc = VELRI_RC_OK;

    if (meta->scores) {
        scores = (double *)malloc((size_t)meta->num_tokens * sizeof(double));
        if (!scores) {
            rc = VELRI_RC_ERR_NOMEM;
            goto fail;
        }
        for (uint32_t i = 0U; i < meta->num_tokens; ++i) {
            scores[i] = (double)meta->scores[i];
            if (!isfinite(scores[i])) {
                velri_set_errf(err_msg, err_cap, "gguf tokenizer: non-finite token score");
                rc = VELRI_RC_ERR_INVALID;
                goto fail;
            }
        }
    }
    if (meta->token_types) {
        types = (uint8_t *)malloc((size_t)meta->num_tokens * sizeof(uint8_t));
        if (!types) {
            rc = VELRI_RC_ERR_NOMEM;
            goto fail;
        }
        for (uint32_t i = 0U; i < meta->num_tokens; ++i) {
            int32_t t = meta->token_types[i];
            types[i] = (t >= 0 && t <= 255) ? (uint8_t)t : 1U;
        }
    }

    for (uint32_t i = 0U; i < meta->num_tokens; ++i) {
        if (!meta->tokens[i] && meta->token_lens && meta->token_lens[i] > 0U) {
            velri_set_errf(err_msg, err_cap,
                           "gguf tokenizer: null token string with non-zero length at index %u", i);
            rc = VELRI_RC_ERR_INVALID;
            goto fail;
        }
        const char *s = meta->tokens[i] ? meta->tokens[i] : "";
        size_t slen = meta->token_lens ? meta->token_lens[i] : strlen(s);
        int32_t t = meta->token_types ? meta->token_types[i] : 1;
        bool is_control = (t == 3);
        bool is_user_def = (t == 4);
        bool is_added = (is_control || is_user_def);
        bool in_model = (t == 1 || t == 2 || t == 6);
        if (t == 6 || (slen == 6U && s[0] == '<' && s[1] == '0' && s[2] == 'x' && s[5] == '>')) {
            has_byte_tokens = true;
        }

        rc = velri_tok_vocab_add(&tok->vocab, (int32_t)i, s, slen, in_model, is_added, is_control);
        if (rc != VELRI_RC_OK) goto fail;
        if (is_added && slen > 0U) {
            rc = velri_tok_added_add(&tok->added, (int32_t)i, s, slen, is_control, false, false,
                                     false, false);
            if (rc != VELRI_RC_OK) goto fail;
        }
    }

    rc = velri_tok_vocab_build_hashes(&tok->vocab);
    if (rc != VELRI_RC_OK) goto fail;

    if (is_gpt2) {
        const char *pat = nullptr;
        if (meta->pre_regex) {
            pat = meta->pre_regex;
        } else if (!gguf_canonical_pre_regex(meta->pre_type, &pat)) {
            velri_set_errf(err_msg, err_cap, "gguf tokenizer: unsupported pre_type '%s'",
                           meta->pre_type);
            rc = VELRI_RC_ERR_UNSUPPORTED;
            goto fail;
        }
        size_t pat_len = pat ? strlen(pat) : 0U;
        rc = conv_build_regex_bytelevel_pt(pat, pat_len, &tok->pre_tokenizer, err_msg, err_cap);
        if (rc != VELRI_RC_OK) goto fail;

        tok->model.kind = VELRI_MODEL_BPE;
        tok->model.u.bpe.unk_id = meta->unk_id;
        if (meta->merges && meta->num_merges > 0U) {
            rc = velri_tok_bpe_alloc_merges(&tok->model, meta->num_merges);
            if (rc != VELRI_RC_OK) goto fail;
            velri_tok_buf concat;
            velri_tok_buf_init(&concat);
            for (uint32_t i = 0U; i < meta->num_merges; ++i) {
                const char *ms = meta->merges[i];
                if (!ms) continue;
                size_t mlen = strlen(ms);
                const char *sp = (const char *)memchr(ms, ' ', mlen);
                if (!sp || sp == ms || sp + 1 >= ms + mlen) continue;
                size_t alen = (size_t)(sp - ms);
                size_t blen = mlen - alen - 1U;
                int32_t ida = velri_tok_vocab_lookup_model(&tok->vocab, ms, alen);
                int32_t idb = velri_tok_vocab_lookup_model(&tok->vocab, sp + 1, blen);
                if (ida < 0 || idb < 0) continue;
                velri_tok_buf_clear(&concat);
                rc = velri_tok_buf_append(&concat, ms, alen);
                if (rc == VELRI_RC_OK) rc = velri_tok_buf_append(&concat, sp + 1, blen);
                if (rc != VELRI_RC_OK) {
                    velri_tok_buf_free(&concat);
                    goto fail;
                }
                int32_t mid = velri_tok_vocab_lookup_model(&tok->vocab, concat.data, concat.len);
                if (mid >= 0) velri_tok_bpe_insert_merge(&tok->model, ida, idb, i, mid);
            }
            velri_tok_buf_free(&concat);
        }
        tok->decoder = conv_dec_byte_level();
        if (!tok->decoder) {
            rc = VELRI_RC_ERR_NOMEM;
            goto fail;
        }
    } else if (is_llama) {
        velri_tok_norm *norms[2];
        size_t n_norms = 0U;
        if (meta->add_space_prefix) {
            norms[n_norms++] = conv_norm_prepend("\xE2\x96\x81", 3U);
        }
        norms[n_norms++] = conv_norm_replace_lit(" ", 1U, "\xE2\x96\x81", 3U);
        for (size_t i = 0U; i < n_norms; ++i) {
            if (!norms[i]) {
                for (size_t j = 0U; j < n_norms; ++j) velri_tok_norm_free(norms[j]);
                rc = VELRI_RC_ERR_NOMEM;
                goto fail;
            }
        }
        tok->normalizer = conv_norm_seq_wrap(norms, n_norms);
        if (!tok->normalizer) {
            rc = VELRI_RC_ERR_NOMEM;
            goto fail;
        }

        tok->model.kind = VELRI_MODEL_BPE;
        tok->model.u.bpe.unk_id = meta->unk_id;
        tok->model.u.bpe.byte_fallback = has_byte_tokens;
        velri_tok_bpe_populate_byte_tokens(&tok->model, &tok->vocab);

        if (meta->merges && meta->num_merges > 0U) {
            rc = velri_tok_bpe_alloc_merges(&tok->model, meta->num_merges);
            if (rc != VELRI_RC_OK) goto fail;
            velri_tok_buf concat;
            velri_tok_buf_init(&concat);
            for (uint32_t i = 0U; i < meta->num_merges; ++i) {
                const char *ms = meta->merges[i];
                if (!ms) continue;
                size_t mlen = strlen(ms);
                const char *sp = (const char *)memchr(ms, ' ', mlen);
                if (!sp || sp == ms || sp + 1 >= ms + mlen) continue;
                size_t alen = (size_t)(sp - ms);
                size_t blen = mlen - alen - 1U;
                int32_t ida = velri_tok_vocab_lookup_model(&tok->vocab, ms, alen);
                int32_t idb = velri_tok_vocab_lookup_model(&tok->vocab, sp + 1, blen);
                if (ida < 0 || idb < 0) continue;
                velri_tok_buf_clear(&concat);
                rc = velri_tok_buf_append(&concat, ms, alen);
                if (rc == VELRI_RC_OK) rc = velri_tok_buf_append(&concat, sp + 1, blen);
                if (rc != VELRI_RC_OK) {
                    velri_tok_buf_free(&concat);
                    goto fail;
                }
                int32_t mid = velri_tok_vocab_lookup_model(&tok->vocab, concat.data, concat.len);
                if (mid >= 0) velri_tok_bpe_insert_merge(&tok->model, ida, idb, i, mid);
            }
            velri_tok_buf_free(&concat);
        } else if (scores) {
            rc = conv_build_spm_bpe_merges(&tok->model, &tok->vocab, scores, types,
                                           meta->num_tokens);
            if (rc != VELRI_RC_OK) goto fail;
        }

        velri_tok_decoder *decs[4];
        size_t n_decs = 0U;
        decs[n_decs++] = conv_dec_replace_lit("\xE2\x96\x81", 3U, " ", 1U);
        if (has_byte_tokens) decs[n_decs++] = conv_dec_byte_fallback();
        decs[n_decs++] = conv_dec_fuse();
        if (meta->add_space_prefix) decs[n_decs++] = conv_dec_strip(" ", 1U, 1U, 0U);
        bool ok = true;
        for (size_t i = 0U; i < n_decs; ++i) {
            if (!decs[i]) ok = false;
        }
        if (!ok) {
            for (size_t i = 0U; i < n_decs; ++i) velri_tok_decoder_free(decs[i]);
            rc = VELRI_RC_ERR_NOMEM;
            goto fail;
        }
        tok->decoder = conv_dec_seq_wrap(decs, n_decs);
        if (!tok->decoder) {
            rc = VELRI_RC_ERR_NOMEM;
            goto fail;
        }
    } else if (is_t5) {
        if (!scores) {
            velri_set_errf(err_msg, err_cap, "gguf tokenizer: 't5' model requires scores");
            rc = VELRI_RC_ERR_INVALID;
            goto fail;
        }
        velri_tok_prepend_scheme scheme =
            meta->add_space_prefix ? VELRI_PREPEND_ALWAYS : VELRI_PREPEND_NEVER;
        velri_tok_pretok *pts[2];
        size_t n_pts = 0U;
        if (meta->remove_extra_whitespaces) {
            pts[n_pts++] = conv_pt_whitespace_split();
        }
        pts[n_pts++] = conv_pt_metaspace(scheme, meta->remove_extra_whitespaces);
        bool ok = true;
        for (size_t i = 0U; i < n_pts; ++i) {
            if (!pts[i]) ok = false;
        }
        if (!ok) {
            for (size_t i = 0U; i < n_pts; ++i) velri_tok_pretok_free(pts[i]);
            rc = VELRI_RC_ERR_NOMEM;
            goto fail;
        }
        tok->pre_tokenizer = conv_pt_seq_wrap(pts, n_pts);
        if (!tok->pre_tokenizer) {
            rc = VELRI_RC_ERR_NOMEM;
            goto fail;
        }

        rc = velri_tok_unigram_build(&tok->model, &tok->vocab, scores, meta->num_tokens,
                                     meta->unk_id, has_byte_tokens);
        if (rc != VELRI_RC_OK) goto fail;

        if (has_byte_tokens) {
            velri_tok_decoder *decs[4];
            size_t n_decs = 0U;
            decs[n_decs++] = conv_dec_replace_lit("\xE2\x96\x81", 3U, " ", 1U);
            decs[n_decs++] = conv_dec_byte_fallback();
            decs[n_decs++] = conv_dec_fuse();
            if (meta->add_space_prefix) decs[n_decs++] = conv_dec_strip(" ", 1U, 1U, 0U);
            ok = true;
            for (size_t i = 0U; i < n_decs; ++i) {
                if (!decs[i]) ok = false;
            }
            if (!ok) {
                for (size_t i = 0U; i < n_decs; ++i) velri_tok_decoder_free(decs[i]);
                rc = VELRI_RC_ERR_NOMEM;
                goto fail;
            }
            tok->decoder = conv_dec_seq_wrap(decs, n_decs);
        } else {
            tok->decoder = conv_dec_metaspace(scheme);
        }
        if (!tok->decoder) {
            rc = VELRI_RC_ERR_NOMEM;
            goto fail;
        }
    } else {
        /* is_bert: generic CleanText + NFD + StripAccents(Mn) + Lowercase + WordPiece. */
        velri_tok_norm *n_clean = (velri_tok_norm *)calloc(1U, sizeof(*n_clean));
        velri_tok_norm *n_nfd = (velri_tok_norm *)calloc(1U, sizeof(*n_nfd));
        velri_tok_norm *n_sa = (velri_tok_norm *)calloc(1U, sizeof(*n_sa));
        velri_tok_norm *n_lc = (velri_tok_norm *)calloc(1U, sizeof(*n_lc));
        if (!n_clean || !n_nfd || !n_sa || !n_lc) {
            free(n_clean);
            free(n_nfd);
            free(n_sa);
            free(n_lc);
            rc = VELRI_RC_ERR_NOMEM;
            goto fail;
        }
        n_clean->kind = VELRI_NORM_CLEAN_TEXT;
        n_clean->u.clean_text.clean_text = true;
        n_clean->u.clean_text.handle_chinese_chars = true;
        n_nfd->kind = VELRI_NORM_NFD;
        n_sa->kind = VELRI_NORM_STRIP_ACCENTS;
        n_sa->u.strip_accents.nonspacing_only = true;
        n_lc->kind = VELRI_NORM_LOWERCASE;
        velri_tok_norm *norms[4] = {n_clean, n_nfd, n_sa, n_lc};
        tok->normalizer = conv_norm_seq_wrap(norms, 4U);
        if (!tok->normalizer) {
            rc = VELRI_RC_ERR_NOMEM;
            goto fail;
        }

        velri_tok_pretok *ws = conv_pt_whitespace_split();
        velri_tok_pretok *pu = (velri_tok_pretok *)calloc(1U, sizeof(*pu));
        if (!ws || !pu) {
            velri_tok_pretok_free(ws);
            free(pu);
            rc = VELRI_RC_ERR_NOMEM;
            goto fail;
        }
        pu->kind = VELRI_PT_PUNCTUATION;
        pu->u.punctuation.behavior = VELRI_SPLIT_ISOLATED;
        velri_tok_pretok *pts[2] = {ws, pu};
        tok->pre_tokenizer = conv_pt_seq_wrap(pts, 2U);
        if (!tok->pre_tokenizer) {
            rc = VELRI_RC_ERR_NOMEM;
            goto fail;
        }

        tok->model.kind = VELRI_MODEL_WORDPIECE;
        tok->model.u.wordpiece.unk_id = meta->unk_id;
        tok->model.u.wordpiece.max_input_chars_per_word = 100U;
        tok->model.u.wordpiece.continuing_subword_prefix = conv_dup_bytes("##", 2U);
        tok->model.u.wordpiece.prefix_len = 2U;
        if (!tok->model.u.wordpiece.continuing_subword_prefix) {
            rc = VELRI_RC_ERR_NOMEM;
            goto fail;
        }

        velri_tok_decoder *wd = (velri_tok_decoder *)calloc(1U, sizeof(*wd));
        if (!wd) {
            rc = VELRI_RC_ERR_NOMEM;
            goto fail;
        }
        wd->kind = VELRI_DEC_IR_WORDPIECE;
        wd->u.wordpiece.prefix = conv_dup_bytes("##", 2U);
        wd->u.wordpiece.prefix_len = 2U;
        wd->u.wordpiece.cleanup = true;
        if (!wd->u.wordpiece.prefix) {
            velri_tok_decoder_free(wd);
            rc = VELRI_RC_ERR_NOMEM;
            goto fail;
        }
        tok->decoder = wd;
    }

    rc = conv_build_template_postproc(meta->bos_id, meta->add_bos_token, meta->eos_id,
                                      meta->add_eos_token, &tok->post_processor);
    if (rc != VELRI_RC_OK) goto fail;

    rc = velri_tok_added_build(&tok->added, tok->normalizer);
    if (rc != VELRI_RC_OK) goto fail;

    if (meta->chat_template && meta->chat_template[0] != '\0') {
        tok->chat_template = conv_dup_bytes(meta->chat_template, strlen(meta->chat_template));
        if (!tok->chat_template) {
            rc = VELRI_RC_ERR_NOMEM;
            goto fail;
        }
    }

    free(scores);
    free(types);
    *out_tok = tok;
    return VELRI_RC_OK;

fail:
    free(scores);
    free(types);
    velri_tokenizer_destroy(tok);
    return rc;
}
