#include "tokenizer/formats/formats_common.h"
#include "tokenizer/tok_pipe.h"
#include "tokenizer/tokenizer_internal.h"
#include "util/errf.h"

#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * SentencePiece `.model` Protobuf Wire Decoder -> Generic Pipeline IR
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
    if (!velri_tok_fmt_valid_special_id(sp.unk_id, n_pieces) ||
        !velri_tok_fmt_valid_special_id(sp.bos_id, n_pieces) ||
        !velri_tok_fmt_valid_special_id(sp.eos_id, n_pieces) ||
        !velri_tok_fmt_valid_special_id(sp.pad_id, n_pieces)) {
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
                velri_tok_fmt_norm_replace_regex("[ \\t\\r\\n]+", 10U, " ", 1U, err_msg, err_cap);
            velri_tok_norm *st = velri_tok_fmt_norm_strip(true, true);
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
            velri_tok_norm *pr = velri_tok_fmt_norm_prepend("\xE2\x96\x81", 3U);
            if (!pr) {
                for (size_t i = 0U; i < n_norms; ++i) velri_tok_norm_free(norms[i]);
                rc = VELRI_RC_ERR_NOMEM;
                goto fail;
            }
            norms[n_norms++] = pr;
        }
        velri_tok_norm *rp = velri_tok_fmt_norm_replace_lit(" ", 1U, "\xE2\x96\x81", 3U);
        if (!rp) {
            for (size_t i = 0U; i < n_norms; ++i) velri_tok_norm_free(norms[i]);
            rc = VELRI_RC_ERR_NOMEM;
            goto fail;
        }
        norms[n_norms++] = rp;
    }

    if (n_norms > 0U) {
        tok->normalizer = velri_tok_fmt_norm_seq_wrap(norms, n_norms);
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
            velri_tok_pretok *ws = velri_tok_fmt_pt_whitespace_split();
            if (!ws) {
                rc = VELRI_RC_ERR_NOMEM;
                goto fail;
            }
            pts[n_pts++] = ws;
        }
        if (sp.escape_whitespaces) {
            velri_tok_pretok *ms = velri_tok_fmt_pt_metaspace(scheme, sp.remove_extra_whitespaces);
            if (!ms) {
                for (size_t i = 0U; i < n_pts; ++i) velri_tok_pretok_free(pts[i]);
                rc = VELRI_RC_ERR_NOMEM;
                goto fail;
            }
            pts[n_pts++] = ms;
        }
    }
    if (sp.split_digits) {
        velri_tok_pretok *dg = velri_tok_fmt_pt_digits(true);
        if (!dg) {
            for (size_t i = 0U; i < n_pts; ++i) velri_tok_pretok_free(pts[i]);
            rc = VELRI_RC_ERR_NOMEM;
            goto fail;
        }
        pts[n_pts++] = dg;
    }
    if (n_pts > 0U) {
        tok->pre_tokenizer = velri_tok_fmt_pt_seq_wrap(pts, n_pts);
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
        rc = velri_tok_fmt_build_spm_bpe_merges(&tok->model, &tok->vocab, scores, types,
                                                (uint32_t)n_pieces);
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
        decs[n_decs++] = velri_tok_fmt_dec_replace_lit("\xE2\x96\x81", 3U, " ", 1U);
        decs[n_decs++] = velri_tok_fmt_dec_byte_fallback();
        decs[n_decs++] = velri_tok_fmt_dec_fuse();
        if (sp.add_dummy_prefix) {
            decs[n_decs++] = velri_tok_fmt_dec_strip(" ", 1U, 1U, 0U);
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
        tok->decoder = velri_tok_fmt_dec_seq_wrap(decs, n_decs);
        if (!tok->decoder) {
            rc = VELRI_RC_ERR_NOMEM;
            goto fail;
        }
    } else if (sp.escape_whitespaces) {
        tok->decoder = velri_tok_fmt_dec_metaspace(scheme);
        if (!tok->decoder) {
            rc = VELRI_RC_ERR_NOMEM;
            goto fail;
        }
    } else if (sp.byte_fallback) {
        velri_tok_decoder *decs[2] = {velri_tok_fmt_dec_byte_fallback(), velri_tok_fmt_dec_fuse()};
        if (!decs[0] || !decs[1]) {
            velri_tok_decoder_free(decs[0]);
            velri_tok_decoder_free(decs[1]);
            rc = VELRI_RC_ERR_NOMEM;
            goto fail;
        }
        tok->decoder = velri_tok_fmt_dec_seq_wrap(decs, 2U);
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
