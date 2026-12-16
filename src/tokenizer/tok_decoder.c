#include "tokenizer/tok_pipe.h"

#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Owned String Vector (`Vec<String>`) for HF `decode_chain`
 * ============================================================================ */

typedef struct {
    char **items;
    size_t *lens;
    size_t len;
    size_t cap;
} tok_str_list;

static void str_list_init(tok_str_list *l) {
    l->items = nullptr;
    l->lens = nullptr;
    l->len = 0U;
    l->cap = 0U;
}

static void str_list_free(tok_str_list *l) {
    if (!l) return;
    for (size_t i = 0U; i < l->len; ++i) {
        free(l->items[i]);
    }
    free(l->items);
    free(l->lens);
    l->items = nullptr;
    l->lens = nullptr;
    l->len = 0U;
    l->cap = 0U;
}

static void str_list_swap(tok_str_list *a, tok_str_list *b) {
    tok_str_list tmp = *a;
    *a = *b;
    *b = tmp;
}

static velri_rc str_list_push(tok_str_list *l, const char *s, size_t len) {
    if (l->len == l->cap) {
        size_t nc = l->cap ? l->cap * 2U : 16U;
        if (nc > SIZE_MAX / sizeof(char *)) return VELRI_RC_ERR_NOMEM;
        char **ni = (char **)realloc(l->items, nc * sizeof(char *));
        if (!ni) return VELRI_RC_ERR_NOMEM;
        l->items = ni;
        size_t *nl = (size_t *)realloc(l->lens, nc * sizeof(size_t));
        if (!nl) return VELRI_RC_ERR_NOMEM;
        l->lens = nl;
        l->cap = nc;
    }
    char *copy = (char *)malloc(len + 1U);
    if (!copy) return VELRI_RC_ERR_NOMEM;
    if (len > 0U && s) memcpy(copy, s, len);
    copy[len] = '\0';
    l->items[l->len] = copy;
    l->lens[l->len] = len;
    l->len++;
    return VELRI_RC_OK;
}

/* ============================================================================
 * Exact Rust `String::from_utf8_lossy` (Unicode Standard Table 3-7)
 * ============================================================================ */

velri_rc velri_tok_append_utf8_lossy(velri_tok_buf *out, const uint8_t *bytes, size_t len) {
    static const char k_fffd[3] = {'\xEF', '\xBF', '\xBD'};
    size_t pos = 0U;
    while (pos < len) {
        uint8_t b0 = bytes[pos];
        if (b0 < 0x80U) {
            velri_rc rc = velri_tok_buf_append_byte(out, b0);
            if (rc != VELRI_RC_OK) return rc;
            pos += 1U;
            continue;
        }
        if (b0 >= 0xC2U && b0 <= 0xDFU) {
            if (pos + 1U < len && (bytes[pos + 1U] & 0xC0U) == 0x80U) {
                velri_rc rc = velri_tok_buf_append(out, (const char *)(bytes + pos), 2U);
                if (rc != VELRI_RC_OK) return rc;
                pos += 2U;
                continue;
            }
            velri_rc rc = velri_tok_buf_append(out, k_fffd, 3U);
            if (rc != VELRI_RC_OK) return rc;
            pos += 1U;
            continue;
        }
        if (b0 >= 0xE0U && b0 <= 0xEFU) {
            uint8_t lo = (b0 == 0xE0U) ? 0xA0U : 0x80U;
            uint8_t hi = (b0 == 0xEDU) ? 0x9FU : 0xBFU;
            if (pos + 1U < len && bytes[pos + 1U] >= lo && bytes[pos + 1U] <= hi) {
                if (pos + 2U < len && (bytes[pos + 2U] & 0xC0U) == 0x80U) {
                    velri_rc rc = velri_tok_buf_append(out, (const char *)(bytes + pos), 3U);
                    if (rc != VELRI_RC_OK) return rc;
                    pos += 3U;
                    continue;
                }
                velri_rc rc = velri_tok_buf_append(out, k_fffd, 3U);
                if (rc != VELRI_RC_OK) return rc;
                pos += 2U;
                continue;
            }
            velri_rc rc = velri_tok_buf_append(out, k_fffd, 3U);
            if (rc != VELRI_RC_OK) return rc;
            pos += 1U;
            continue;
        }
        if (b0 >= 0xF0U && b0 <= 0xF4U) {
            uint8_t lo = (b0 == 0xF0U) ? 0x90U : 0x80U;
            uint8_t hi = (b0 == 0xF4U) ? 0x8FU : 0xBFU;
            if (pos + 1U < len && bytes[pos + 1U] >= lo && bytes[pos + 1U] <= hi) {
                if (pos + 2U < len && (bytes[pos + 2U] & 0xC0U) == 0x80U) {
                    if (pos + 3U < len && (bytes[pos + 3U] & 0xC0U) == 0x80U) {
                        velri_rc rc = velri_tok_buf_append(out, (const char *)(bytes + pos), 4U);
                        if (rc != VELRI_RC_OK) return rc;
                        pos += 4U;
                        continue;
                    }
                    velri_rc rc = velri_tok_buf_append(out, k_fffd, 3U);
                    if (rc != VELRI_RC_OK) return rc;
                    pos += 3U;
                    continue;
                }
                velri_rc rc = velri_tok_buf_append(out, k_fffd, 3U);
                if (rc != VELRI_RC_OK) return rc;
                pos += 2U;
                continue;
            }
            velri_rc rc = velri_tok_buf_append(out, k_fffd, 3U);
            if (rc != VELRI_RC_OK) return rc;
            pos += 1U;
            continue;
        }
        velri_rc rc = velri_tok_buf_append(out, k_fffd, 3U);
        if (rc != VELRI_RC_OK) return rc;
        pos += 1U;
    }
    return VELRI_RC_OK;
}

/* ============================================================================
 * Decoder Lifecycle
 * ============================================================================ */

void velri_tok_decoder_free(velri_tok_decoder *dec) {
    if (!dec) return;
    switch (dec->kind) {
    case VELRI_DEC_IR_SEQUENCE:
        for (size_t i = 0U; i < dec->u.seq.count; ++i) {
            velri_tok_decoder_free(dec->u.seq.items[i]);
        }
        free(dec->u.seq.items);
        break;
    case VELRI_DEC_IR_REPLACE:
        free(dec->u.replace.pattern);
        if (dec->u.replace.regex) onig_free(dec->u.replace.regex);
        free(dec->u.replace.content);
        break;
    case VELRI_DEC_IR_WORDPIECE:
        free(dec->u.wordpiece.prefix);
        break;
    case VELRI_DEC_IR_BPE:
        free(dec->u.bpe.suffix);
        break;
    case VELRI_DEC_IR_CTC:
        free(dec->u.ctc.pad_token);
        free(dec->u.ctc.word_delimiter_token);
        break;
    case VELRI_DEC_IR_BYTE_LEVEL:
    case VELRI_DEC_IR_BYTE_FALLBACK:
    case VELRI_DEC_IR_FUSE:
    case VELRI_DEC_IR_METASPACE:
    case VELRI_DEC_IR_STRIP:
        break;
    }
    free(dec);
}

/* ============================================================================
 * Per-Decoder Stage Helpers
 * ============================================================================ */

static velri_rc literal_replace(const char *s, size_t len, const char *pat, size_t pat_len,
                                const char *rep, size_t rep_len, velri_tok_buf *out) {
    velri_tok_buf_clear(out);
    if (pat_len == 0U) {
        return velri_tok_buf_append(out, s, len);
    }
    size_t pos = 0U;
    while (pos < len) {
        if (pos + pat_len <= len && memcmp(s + pos, pat, pat_len) == 0) {
            velri_rc rc = velri_tok_buf_append(out, rep, rep_len);
            if (rc != VELRI_RC_OK) return rc;
            pos += pat_len;
        } else {
            velri_rc rc = velri_tok_buf_append_byte(out, (uint8_t)s[pos]);
            if (rc != VELRI_RC_OK) return rc;
            pos += 1U;
        }
    }
    return VELRI_RC_OK;
}

static velri_rc regex_replace(OnigRegex reg, const char *s, size_t len, const char *rep,
                              size_t rep_len, velri_tok_buf *out) {
    velri_tok_buf_clear(out);
    if (!reg) return velri_tok_buf_append(out, s, len);
    OnigRegion *region = onig_region_new();
    if (!region) return VELRI_RC_ERR_NOMEM;

    const OnigUChar *str = (const OnigUChar *)s;
    const OnigUChar *end = str + len;
    size_t pos = 0U;
    velri_rc rc = VELRI_RC_OK;

    while (pos <= len) {
        onig_region_clear(region);
        int r = onig_search(reg, str, end, str + pos, end, region, ONIG_OPTION_NONE);
        if (r == ONIG_MISMATCH) {
            rc = velri_tok_buf_append(out, s + pos, len - pos);
            break;
        }
        if (r < 0) {
            rc = VELRI_RC_ERR_INVALID;
            break;
        }
        size_t m_start = (size_t)region->beg[0];
        size_t m_end = (size_t)region->end[0];
        if (m_start > pos) {
            rc = velri_tok_buf_append(out, s + pos, m_start - pos);
            if (rc != VELRI_RC_OK) break;
        }
        rc = velri_tok_buf_append(out, rep, rep_len);
        if (rc != VELRI_RC_OK) break;

        if (m_end == m_start) {
            if (m_end >= len) break;
            uint32_t cp = 0U;
            size_t step = 0U;
            if (!velri_tok_utf8_decode_cp(s + m_end, len - m_end, &cp, &step) || step == 0U) {
                step = 1U;
            }
            rc = velri_tok_buf_append(out, s + m_end, step);
            if (rc != VELRI_RC_OK) break;
            pos = m_end + step;
        } else {
            pos = m_end;
        }
    }

    onig_region_free(region, 1);
    return rc;
}

static velri_rc wordpiece_cleanup(const char *s, size_t len, velri_tok_buf *out) {
    /* Exact 11 sequential replacements from HF `tokenizers::decoders::wordpiece::cleanup`. */
    static const struct {
        const char *from;
        size_t from_len;
        const char *to;
        size_t to_len;
    } k_rules[] = {
        {" .", 2U, ".", 1U},        {" ?", 2U, "?", 1U},       {" !", 2U, "!", 1U},
        {" ,", 2U, ",", 1U},        {" ' ", 3U, "'", 1U},      {" n't", 4U, "n't", 3U},
        {" 'm", 3U, "'m", 2U},      {" do not", 7U, " don't", 6U},
        {" 's", 3U, "'s", 2U},      {" 've", 4U, "'ve", 3U},   {" 're", 4U, "'re", 3U},
    };
    velri_tok_buf a, b;
    velri_tok_buf_init(&a);
    velri_tok_buf_init(&b);
    velri_rc rc = velri_tok_buf_append(&a, s, len);
    for (size_t r = 0U; rc == VELRI_RC_OK && r < sizeof(k_rules) / sizeof(k_rules[0]); ++r) {
        rc = literal_replace(a.data ? a.data : "", a.len, k_rules[r].from, k_rules[r].from_len,
                             k_rules[r].to, k_rules[r].to_len, &b);
        velri_tok_buf tmp = a;
        a = b;
        b = tmp;
    }
    velri_tok_buf_clear(out);
    if (rc == VELRI_RC_OK) {
        rc = velri_tok_buf_append(out, a.data ? a.data : "", a.len);
    }
    velri_tok_buf_free(&a);
    velri_tok_buf_free(&b);
    return rc;
}

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return (int)(c - '0');
    if (c >= 'a' && c <= 'f') return (int)(c - 'a' + 10);
    if (c >= 'A' && c <= 'F') return (int)(c - 'A' + 10);
    return -1;
}

static bool parse_byte_fallback_token(const char *s, size_t len, uint8_t *out_byte) {
    if (len != 6U || s[0] != '<' || s[1] != '0' || s[2] != 'x' || s[5] != '>') return false;
    int hi = hex_val(s[3]);
    int lo = hex_val(s[4]);
    if (hi < 0 || lo < 0) return false;
    *out_byte = (uint8_t)((hi << 4) | lo);
    return true;
}

static velri_rc decode_chain(const velri_tok_decoder *dec, tok_str_list *tokens, bool is_first,
                             bool raw_bytes) {
    if (!dec) return VELRI_RC_OK;

    switch (dec->kind) {
    case VELRI_DEC_IR_SEQUENCE:
        for (size_t i = 0U; i < dec->u.seq.count; ++i) {
            velri_rc rc = decode_chain(dec->u.seq.items[i], tokens, is_first, raw_bytes);
            if (rc != VELRI_RC_OK) return rc;
        }
        return VELRI_RC_OK;

    case VELRI_DEC_IR_BYTE_LEVEL: {
        velri_tok_buf sub_bytes, lossy;
        velri_tok_buf_init(&sub_bytes);
        velri_tok_buf_init(&lossy);
        tok_str_list out;
        str_list_init(&out);
        velri_rc rc = VELRI_RC_OK;

        for (size_t i = 0U; i < tokens->len && rc == VELRI_RC_OK; ++i) {
            const char *s = tokens->items[i];
            size_t slen = tokens->lens[i];
            size_t pos = 0U;
            while (pos < slen && rc == VELRI_RC_OK) {
                size_t consumed = 0U;
                uint8_t b = 0U;
                if (velri_tok_utf8_to_byte(s + pos, slen - pos, &consumed, &b)) {
                    rc = velri_tok_buf_append_byte(&sub_bytes, b);
                    pos += consumed;
                } else {
                    if (sub_bytes.len > 0U) {
                        if (raw_bytes) {
                            rc = str_list_push(&out, sub_bytes.data ? sub_bytes.data : "",
                                               sub_bytes.len);
                        } else {
                            velri_tok_buf_clear(&lossy);
                            rc = velri_tok_append_utf8_lossy(
                                &lossy, (const uint8_t *)sub_bytes.data, sub_bytes.len);
                            if (rc == VELRI_RC_OK) {
                                rc = str_list_push(&out, lossy.data ? lossy.data : "", lossy.len);
                            }
                        }
                        velri_tok_buf_clear(&sub_bytes);
                    }
                    if (rc != VELRI_RC_OK) break;
                    uint32_t cp = 0U;
                    size_t step = 0U;
                    if (!velri_tok_utf8_decode_cp(s + pos, slen - pos, &cp, &step) || step == 0U) {
                        step = 1U;
                    }
                    rc = str_list_push(&out, s + pos, step);
                    pos += step;
                }
            }
        }
        if (rc == VELRI_RC_OK && sub_bytes.len > 0U) {
            if (raw_bytes) {
                rc = str_list_push(&out, sub_bytes.data ? sub_bytes.data : "", sub_bytes.len);
            } else {
                velri_tok_buf_clear(&lossy);
                rc = velri_tok_append_utf8_lossy(&lossy, (const uint8_t *)sub_bytes.data,
                                                 sub_bytes.len);
                if (rc == VELRI_RC_OK) {
                    rc = str_list_push(&out, lossy.data ? lossy.data : "", lossy.len);
                }
            }
        }

        velri_tok_buf_free(&sub_bytes);
        velri_tok_buf_free(&lossy);
        if (rc == VELRI_RC_OK) str_list_swap(tokens, &out);
        str_list_free(&out);
        return rc;
    }

    case VELRI_DEC_IR_BYTE_FALLBACK: {
        velri_tok_buf byte_buf, lossy;
        velri_tok_buf_init(&byte_buf);
        velri_tok_buf_init(&lossy);
        tok_str_list out;
        str_list_init(&out);
        velri_rc rc = VELRI_RC_OK;

        for (size_t i = 0U; i < tokens->len && rc == VELRI_RC_OK; ++i) {
            uint8_t b = 0U;
            if (parse_byte_fallback_token(tokens->items[i], tokens->lens[i], &b)) {
                rc = velri_tok_buf_append_byte(&byte_buf, b);
            } else {
                if (byte_buf.len > 0U) {
                    if (raw_bytes) {
                        rc = str_list_push(&out, byte_buf.data ? byte_buf.data : "", byte_buf.len);
                    } else {
                        velri_tok_buf_clear(&lossy);
                        rc = velri_tok_append_utf8_lossy(&lossy, (const uint8_t *)byte_buf.data,
                                                         byte_buf.len);
                        if (rc == VELRI_RC_OK) {
                            rc = str_list_push(&out, lossy.data ? lossy.data : "", lossy.len);
                        }
                    }
                    velri_tok_buf_clear(&byte_buf);
                }
                if (rc == VELRI_RC_OK) {
                    rc = str_list_push(&out, tokens->items[i], tokens->lens[i]);
                }
            }
        }
        if (rc == VELRI_RC_OK && byte_buf.len > 0U) {
            if (raw_bytes) {
                rc = str_list_push(&out, byte_buf.data ? byte_buf.data : "", byte_buf.len);
            } else {
                velri_tok_buf_clear(&lossy);
                rc = velri_tok_append_utf8_lossy(&lossy, (const uint8_t *)byte_buf.data,
                                                 byte_buf.len);
                if (rc == VELRI_RC_OK) {
                    rc = str_list_push(&out, lossy.data ? lossy.data : "", lossy.len);
                }
            }
        }

        velri_tok_buf_free(&byte_buf);
        velri_tok_buf_free(&lossy);
        if (rc == VELRI_RC_OK) str_list_swap(tokens, &out);
        str_list_free(&out);
        return rc;
    }

    case VELRI_DEC_IR_FUSE: {
        if (tokens->len <= 1U) return VELRI_RC_OK;
        velri_tok_buf joined;
        velri_tok_buf_init(&joined);
        velri_rc rc = VELRI_RC_OK;
        for (size_t i = 0U; i < tokens->len && rc == VELRI_RC_OK; ++i) {
            rc = velri_tok_buf_append(&joined, tokens->items[i], tokens->lens[i]);
        }
        tok_str_list out;
        str_list_init(&out);
        if (rc == VELRI_RC_OK) {
            rc = str_list_push(&out, joined.data ? joined.data : "", joined.len);
        }
        velri_tok_buf_free(&joined);
        if (rc == VELRI_RC_OK) str_list_swap(tokens, &out);
        str_list_free(&out);
        return rc;
    }

    case VELRI_DEC_IR_METASPACE: {
        const char *repl = dec->u.metaspace.repl_len > 0U ? dec->u.metaspace.repl : "\xE2\x96\x81";
        size_t repl_len = dec->u.metaspace.repl_len > 0U ? dec->u.metaspace.repl_len : 3U;
        bool strip_first = (dec->u.metaspace.prepend_scheme == VELRI_PREPEND_ALWAYS ||
                            dec->u.metaspace.prepend_scheme == VELRI_PREPEND_FIRST);
        velri_tok_buf tmp;
        velri_tok_buf_init(&tmp);
        tok_str_list out;
        str_list_init(&out);
        velri_rc rc = VELRI_RC_OK;

        for (size_t i = 0U; i < tokens->len && rc == VELRI_RC_OK; ++i) {
            const char *rep_str = (i == 0U && is_first && strip_first) ? "" : " ";
            size_t rep_len = (i == 0U && is_first && strip_first) ? 0U : 1U;
            rc = literal_replace(tokens->items[i], tokens->lens[i], repl, repl_len, rep_str,
                                 rep_len, &tmp);
            if (rc == VELRI_RC_OK) {
                rc = str_list_push(&out, tmp.data ? tmp.data : "", tmp.len);
            }
        }
        velri_tok_buf_free(&tmp);
        if (rc == VELRI_RC_OK) str_list_swap(tokens, &out);
        str_list_free(&out);
        return rc;
    }

    case VELRI_DEC_IR_REPLACE: {
        velri_tok_buf tmp;
        velri_tok_buf_init(&tmp);
        tok_str_list out;
        str_list_init(&out);
        velri_rc rc = VELRI_RC_OK;

        for (size_t i = 0U; i < tokens->len && rc == VELRI_RC_OK; ++i) {
            if (dec->u.replace.is_regex) {
                rc = regex_replace(dec->u.replace.regex, tokens->items[i], tokens->lens[i],
                                   dec->u.replace.content ? dec->u.replace.content : "",
                                   dec->u.replace.content_len, &tmp);
            } else {
                rc = literal_replace(tokens->items[i], tokens->lens[i],
                                     dec->u.replace.pattern ? dec->u.replace.pattern : "",
                                     dec->u.replace.pattern_len,
                                     dec->u.replace.content ? dec->u.replace.content : "",
                                     dec->u.replace.content_len, &tmp);
            }
            if (rc == VELRI_RC_OK) {
                rc = str_list_push(&out, tmp.data ? tmp.data : "", tmp.len);
            }
        }
        velri_tok_buf_free(&tmp);
        if (rc == VELRI_RC_OK) str_list_swap(tokens, &out);
        str_list_free(&out);
        return rc;
    }

    case VELRI_DEC_IR_STRIP: {
        const char *c = dec->u.strip.content;
        size_t clen = dec->u.strip.content_len;
        if (clen == 0U) return VELRI_RC_OK;
        tok_str_list out;
        str_list_init(&out);
        velri_rc rc = VELRI_RC_OK;

        for (size_t i = 0U; i < tokens->len && rc == VELRI_RC_OK; ++i) {
            const char *s = tokens->items[i];
            size_t slen = tokens->lens[i];
            size_t beg = 0U;
            size_t end = slen;
            if (is_first) {
                for (size_t k = 0U; k < dec->u.strip.start && beg + clen <= end; ++k) {
                    if (memcmp(s + beg, c, clen) != 0) break;
                    beg += clen;
                }
            }
            for (size_t k = 0U; k < dec->u.strip.stop && end - beg >= clen; ++k) {
                if (memcmp(s + end - clen, c, clen) != 0) break;
                end -= clen;
            }
            rc = str_list_push(&out, s + beg, end - beg);
        }
        if (rc == VELRI_RC_OK) str_list_swap(tokens, &out);
        str_list_free(&out);
        return rc;
    }

    case VELRI_DEC_IR_WORDPIECE: {
        const char *pfx = dec->u.wordpiece.prefix ? dec->u.wordpiece.prefix : "##";
        size_t pfx_len = dec->u.wordpiece.prefix ? dec->u.wordpiece.prefix_len : 2U;
        velri_tok_buf cur, clean;
        velri_tok_buf_init(&cur);
        velri_tok_buf_init(&clean);
        tok_str_list out;
        str_list_init(&out);
        velri_rc rc = VELRI_RC_OK;

        for (size_t i = 0U; i < tokens->len && rc == VELRI_RC_OK; ++i) {
            const char *s = tokens->items[i];
            size_t slen = tokens->lens[i];
            velri_tok_buf_clear(&cur);

            if (i != 0U || !is_first) {
                if (pfx_len > 0U && slen >= pfx_len && memcmp(s, pfx, pfx_len) == 0) {
                    rc = velri_tok_buf_append(&cur, s + pfx_len, slen - pfx_len);
                } else {
                    rc = velri_tok_buf_append_byte(&cur, (uint8_t)' ');
                    if (rc == VELRI_RC_OK) rc = velri_tok_buf_append(&cur, s, slen);
                }
            } else {
                rc = velri_tok_buf_append(&cur, s, slen);
            }
            if (rc != VELRI_RC_OK) break;

            if (dec->u.wordpiece.cleanup) {
                rc = wordpiece_cleanup(cur.data ? cur.data : "", cur.len, &clean);
                if (rc == VELRI_RC_OK) {
                    rc = str_list_push(&out, clean.data ? clean.data : "", clean.len);
                }
            } else {
                rc = str_list_push(&out, cur.data ? cur.data : "", cur.len);
            }
        }
        velri_tok_buf_free(&cur);
        velri_tok_buf_free(&clean);
        if (rc == VELRI_RC_OK) str_list_swap(tokens, &out);
        str_list_free(&out);
        return rc;
    }

    case VELRI_DEC_IR_BPE: {
        const char *sfx = dec->u.bpe.suffix ? dec->u.bpe.suffix : "</w>";
        size_t sfx_len = dec->u.bpe.suffix ? dec->u.bpe.suffix_len : 4U;
        velri_tok_buf tmp;
        velri_tok_buf_init(&tmp);
        tok_str_list out;
        str_list_init(&out);
        velri_rc rc = VELRI_RC_OK;

        for (size_t i = 0U; i < tokens->len && rc == VELRI_RC_OK; ++i) {
            bool is_last = (i + 1U == tokens->len);
            rc = literal_replace(tokens->items[i], tokens->lens[i], sfx, sfx_len,
                                 is_last ? "" : " ", is_last ? 0U : 1U, &tmp);
            if (rc == VELRI_RC_OK) {
                rc = str_list_push(&out, tmp.data ? tmp.data : "", tmp.len);
            }
        }
        velri_tok_buf_free(&tmp);
        if (rc == VELRI_RC_OK) str_list_swap(tokens, &out);
        str_list_free(&out);
        return rc;
    }

    case VELRI_DEC_IR_CTC: {
        const char *pad = dec->u.ctc.pad_token ? dec->u.ctc.pad_token : "<pad>";
        size_t pad_len = dec->u.ctc.pad_token ? dec->u.ctc.pad_len : 5U;
        const char *delim = dec->u.ctc.word_delimiter_token ? dec->u.ctc.word_delimiter_token : "|";
        size_t delim_len = dec->u.ctc.word_delimiter_token ? dec->u.ctc.delim_len : 1U;
        velri_tok_buf clean, rep;
        velri_tok_buf_init(&clean);
        velri_tok_buf_init(&rep);
        tok_str_list out;
        str_list_init(&out);
        velri_rc rc = VELRI_RC_OK;

        for (size_t i = 0U; i < tokens->len && rc == VELRI_RC_OK; ++i) {
            /* 1. Deduplicate consecutive identical tokens. */
            if (i > 0U && tokens->lens[i] == tokens->lens[i - 1U] &&
                (tokens->lens[i] == 0U ||
                 memcmp(tokens->items[i], tokens->items[i - 1U], tokens->lens[i]) == 0)) {
                continue;
            }
            /* 2. Drop pad_token. */
            if (tokens->lens[i] == pad_len &&
                (pad_len == 0U || memcmp(tokens->items[i], pad, pad_len) == 0)) {
                continue;
            }
            if (dec->u.ctc.cleanup) {
                /* HF CTC cleanup order: wordpiece_cleanup FIRST, then word_delimiter_token -> " ". */
                rc = wordpiece_cleanup(tokens->items[i], tokens->lens[i], &clean);
                if (rc == VELRI_RC_OK) {
                    rc = literal_replace(clean.data ? clean.data : "", clean.len, delim, delim_len,
                                         " ", 1U, &rep);
                }
                if (rc == VELRI_RC_OK) {
                    rc = str_list_push(&out, rep.data ? rep.data : "", rep.len);
                }
            } else {
                rc = str_list_push(&out, tokens->items[i], tokens->lens[i]);
            }
        }
        velri_tok_buf_free(&clean);
        velri_tok_buf_free(&rep);
        if (rc == VELRI_RC_OK) str_list_swap(tokens, &out);
        str_list_free(&out);
        return rc;
    }
    }
    return VELRI_RC_ERR_UNSUPPORTED;
}

velri_rc velri_tok_decoder_decode_ex(const velri_tok_decoder *dec, const velri_tok_vocab *vocab,
                                     const int32_t *ids, size_t num_ids, bool skip_special,
                                     bool is_first, bool raw_bytes, velri_tok_buf *out) {
    if (!vocab || !out || (num_ids > 0U && !ids)) return VELRI_RC_ERR_INVALID;
    velri_tok_buf_clear(out);
    if (num_ids == 0U) return VELRI_RC_OK;

    tok_str_list tokens;
    str_list_init(&tokens);
    velri_rc rc = VELRI_RC_OK;

    for (size_t i = 0U; i < num_ids; ++i) {
        int32_t tid = ids[i];
        if (tid < 0 || (uint32_t)tid >= vocab->cap || !vocab->pieces[tid].valid) {
            rc = VELRI_RC_ERR_INVALID;
            goto done;
        }
        const velri_tok_piece *p = &vocab->pieces[tid];
        if (skip_special && p->is_special) continue;
        rc = str_list_push(&tokens, vocab->arena + p->offset, p->len);
        if (rc != VELRI_RC_OK) goto done;
    }

    if (tokens.len == 0U) goto done;

    if (dec) {
        rc = decode_chain(dec, &tokens, is_first, raw_bytes);
        if (rc != VELRI_RC_OK) goto done;
        for (size_t i = 0U; i < tokens.len; ++i) {
            rc = velri_tok_buf_append(out, tokens.items[i], tokens.lens[i]);
            if (rc != VELRI_RC_OK) goto done;
        }
    } else {
        /* Exact HF behavior when `decoder == null`: join tokens with single ASCII space. */
        for (size_t i = 0U; i < tokens.len; ++i) {
            if (i > 0U) {
                rc = velri_tok_buf_append_byte(out, (uint8_t)' ');
                if (rc != VELRI_RC_OK) goto done;
            }
            rc = velri_tok_buf_append(out, tokens.items[i], tokens.lens[i]);
            if (rc != VELRI_RC_OK) goto done;
        }
    }

done:
    str_list_free(&tokens);
    return rc;
}

velri_rc velri_tok_decoder_decode(const velri_tok_decoder *dec, const velri_tok_vocab *vocab,
                                  const int32_t *ids, size_t num_ids, bool skip_special,
                                  bool is_first, velri_tok_buf *out) {
    return velri_tok_decoder_decode_ex(dec, vocab, ids, num_ids, skip_special, is_first, false,
                                       out);
}
