#include "tokenizer/formats/formats_common.h"
#include "tokenizer/tok_pipe.h"
#include "tokenizer/tokenizer_internal.h"
#include "util/errf.h"

#include <limits.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * OpenAI `.tiktoken` Converter -> Generic ByteLevel + BPE Pipeline IR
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
    rc = velri_tok_fmt_build_regex_bytelevel_pt(pattern, pattern_len, &tok->pre_tokenizer, err_msg,
                                                err_cap);
    if (rc != VELRI_RC_OK) goto fail_tok_nobuf;

    tok->decoder = velri_tok_fmt_dec_byte_level();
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
