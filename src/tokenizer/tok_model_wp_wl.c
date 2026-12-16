#include "tokenizer/tok_pipe.h"

#include <stdlib.h>
#include <string.h>

velri_rc velri_tok_wordpiece_encode_piece(const velri_tok_model *m, const velri_tok_vocab *vocab,
                                          const char *piece, size_t len, bool allow_special,
                                          velri_tok_ids *out) {
    if (!m || !vocab || !out) return VELRI_RC_ERR_INVALID;
    if (len == 0U) return VELRI_RC_OK;

    const size_t max_chars = m->u.wordpiece.max_input_chars_per_word;
    const char *pfx = m->u.wordpiece.continuing_subword_prefix;
    const size_t pfx_len = m->u.wordpiece.prefix_len;

    /* Count Unicode scalar values and record byte offsets of every char boundary. */
    enum { STACK_CHARS = 256 };
    size_t stack_offs[STACK_CHARS + 1];
    int32_t stack_ids[STACK_CHARS];

    size_t *offs = stack_offs;
    size_t offs_cap = STACK_CHARS + 1U;
    bool heap_offs = false;

    size_t n_chars = 0U;
    size_t pos = 0U;
    offs[0] = 0U;
    while (pos < len) {
        uint32_t cp = 0U;
        size_t step = 0U;
        if (!velri_tok_utf8_decode_cp(piece + pos, len - pos, &cp, &step) || step == 0U) {
            step = 1U;
        }
        pos += step;
        n_chars++;
        if (n_chars > max_chars) {
            if (heap_offs) free(offs);
            if (m->u.wordpiece.unk_id < 0) return VELRI_RC_ERR_INVALID;
            return velri_tok_ids_push(out, m->u.wordpiece.unk_id);
        }
        if (n_chars >= offs_cap) {
            size_t nc = offs_cap * 2U;
            if (nc > SIZE_MAX / sizeof(size_t)) {
                if (heap_offs) free(offs);
                return VELRI_RC_ERR_NOMEM;
            }
            size_t *no = (size_t *)malloc(nc * sizeof(size_t));
            if (!no) {
                if (heap_offs) free(offs);
                return VELRI_RC_ERR_NOMEM;
            }
            memcpy(no, offs, n_chars * sizeof(size_t));
            if (heap_offs) free(offs);
            offs = no;
            offs_cap = nc;
            heap_offs = true;
        }
        offs[n_chars] = pos;
    }

    int32_t *sub_ids = stack_ids;
    bool heap_ids = (n_chars > STACK_CHARS);
    if (heap_ids) {
        if (n_chars > SIZE_MAX / sizeof(int32_t)) {
            if (heap_offs) free(offs);
            return VELRI_RC_ERR_OVERFLOW;
        }
        sub_ids = (int32_t *)malloc(n_chars * sizeof(int32_t));
        if (!sub_ids) {
            if (heap_offs) free(offs);
            return VELRI_RC_ERR_NOMEM;
        }
    }

    velri_tok_buf key_buf;
    velri_tok_buf_init(&key_buf);

    size_t n_sub = 0U;
    size_t start_c = 0U;
    bool is_bad = false;
    velri_rc rc = VELRI_RC_OK;

    while (start_c < n_chars) {
        size_t end_c = n_chars;
        int32_t found_id = -1;
        while (start_c < end_c) {
            const char *sub = piece + offs[start_c];
            size_t sub_len = offs[end_c] - offs[start_c];
            if (start_c > 0U && pfx_len > 0U) {
                char stack_k[128];
                if (pfx_len + sub_len <= sizeof(stack_k)) {
                    memcpy(stack_k, pfx, pfx_len);
                    memcpy(stack_k + pfx_len, sub, sub_len);
                    found_id = velri_tok_vocab_lookup_model(vocab, stack_k, pfx_len + sub_len);
                } else {
                    velri_tok_buf_clear(&key_buf);
                    rc = velri_tok_buf_reserve(&key_buf, pfx_len + sub_len);
                    if (rc != VELRI_RC_OK) goto done;
                    (void)velri_tok_buf_append(&key_buf, pfx, pfx_len);
                    (void)velri_tok_buf_append(&key_buf, sub, sub_len);
                    found_id = velri_tok_vocab_lookup_model(vocab, key_buf.data, key_buf.len);
                }
            } else {
                found_id = velri_tok_vocab_lookup_model(vocab, sub, sub_len);
            }
            if (found_id >= 0 && (allow_special || !vocab->pieces[found_id].is_special)) break;
            found_id = -1;
            end_c--;
        }
        if (found_id < 0) {
            is_bad = true;
            break;
        }
        sub_ids[n_sub++] = found_id;
        start_c = end_c;
    }

    if (is_bad) {
        if (m->u.wordpiece.unk_id < 0) {
            rc = VELRI_RC_ERR_INVALID;
        } else {
            rc = velri_tok_ids_push(out, m->u.wordpiece.unk_id);
        }
    } else {
        rc = velri_tok_ids_append(out, sub_ids, n_sub);
    }

done:
    velri_tok_buf_free(&key_buf);
    if (heap_ids) free(sub_ids);
    if (heap_offs) free(offs);
    return rc;
}

velri_rc velri_tok_wordlevel_encode_piece(const velri_tok_model *m, const velri_tok_vocab *vocab,
                                          const char *piece, size_t len, bool allow_special,
                                          velri_tok_ids *out) {
    if (!m || !vocab || !out) return VELRI_RC_ERR_INVALID;
    if (len == 0U) return VELRI_RC_OK;

    int32_t tid = velri_tok_vocab_lookup_model(vocab, piece, len);
    if (tid >= 0 && (allow_special || !vocab->pieces[tid].is_special)) {
        return velri_tok_ids_push(out, tid);
    }
    if (m->u.wordlevel.unk_id < 0) {
        return VELRI_RC_ERR_INVALID;
    }
    return velri_tok_ids_push(out, m->u.wordlevel.unk_id);
}

void velri_tok_model_free(velri_tok_model *m) {
    if (!m) return;
    switch (m->kind) {
    case VELRI_MODEL_BPE:
        free(m->u.bpe.merges);
        free(m->u.bpe.continuing_subword_prefix);
        free(m->u.bpe.end_of_word_suffix);
        break;
    case VELRI_MODEL_UNIGRAM:
        free(m->u.unigram.scores);
        free(m->u.unigram.nodes);
        free(m->u.unigram.edges);
        break;
    case VELRI_MODEL_WORDPIECE:
        free(m->u.wordpiece.continuing_subword_prefix);
        break;
    case VELRI_MODEL_WORDLEVEL:
        break;
    }
    memset(m, 0, sizeof(*m));
}

velri_rc velri_tok_model_encode_piece_ex(const velri_tok_model *m, const velri_tok_vocab *vocab,
                                         const char *piece, size_t len, bool allow_special,
                                         velri_tok_ids *out) {
    if (!m) return VELRI_RC_ERR_INVALID;
    switch (m->kind) {
    case VELRI_MODEL_BPE:
        return velri_tok_bpe_encode_piece(m, vocab, piece, len, allow_special, out);
    case VELRI_MODEL_UNIGRAM:
        return velri_tok_unigram_encode_piece_ex(m, vocab, piece, len, allow_special, out);
    case VELRI_MODEL_WORDPIECE:
        return velri_tok_wordpiece_encode_piece(m, vocab, piece, len, allow_special, out);
    case VELRI_MODEL_WORDLEVEL:
        return velri_tok_wordlevel_encode_piece(m, vocab, piece, len, allow_special, out);
    }
    return VELRI_RC_ERR_UNSUPPORTED;
}

velri_rc velri_tok_model_encode_piece(const velri_tok_model *m, const velri_tok_vocab *vocab,
                                      const char *piece, size_t len, velri_tok_ids *out) {
    return velri_tok_model_encode_piece_ex(m, vocab, piece, len, true, out);
}
