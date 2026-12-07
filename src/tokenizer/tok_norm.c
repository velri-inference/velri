#include "tokenizer/tok_pipe.h"

#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <utf8proc.h>

/* ============================================================================
 * Thread-Safe One-Time Oniguruma Initialization & Compilation
 * ============================================================================ */

static atomic_int g_onig_init_state = 0; /* 0 = uninit, 1 = initializing, 2 = ready */
static int g_onig_init_rc = ONIG_NORMAL;

static void set_err(char *err_msg, size_t err_cap, const char *msg) {
    if (!err_msg || err_cap == 0U || !msg) return;
    snprintf(err_msg, err_cap, "%s", msg);
}

velri_rc velri_tok_onig_ensure_init(void) {
    if (atomic_load_explicit(&g_onig_init_state, memory_order_acquire) == 2) {
        return (g_onig_init_rc == ONIG_NORMAL) ? VELRI_RC_OK : VELRI_RC_ERR_EXEC;
    }
    int expected = 0;
    if (atomic_compare_exchange_strong_explicit(&g_onig_init_state, &expected, 1,
                                                memory_order_acq_rel, memory_order_acquire)) {
        OnigEncoding encs[2] = {ONIG_ENCODING_UTF8, ONIG_ENCODING_ASCII};
        g_onig_init_rc = onig_initialize(encs, 2);
        atomic_store_explicit(&g_onig_init_state, 2, memory_order_release);
    } else {
        while (atomic_load_explicit(&g_onig_init_state, memory_order_acquire) != 2) {
            /* spin until one-time init completes */
        }
    }
    return (g_onig_init_rc == ONIG_NORMAL) ? VELRI_RC_OK : VELRI_RC_ERR_EXEC;
}

velri_rc velri_tok_onig_compile(const char *pattern, size_t pattern_len, OnigRegex *out_reg,
                                char *err_msg, size_t err_cap) {
    if (!out_reg || (pattern_len > 0U && !pattern)) {
        set_err(err_msg, err_cap, "invalid regex compile arguments");
        return VELRI_RC_ERR_INVALID;
    }
    *out_reg = nullptr;
    velri_rc rc = velri_tok_onig_ensure_init();
    if (rc != VELRI_RC_OK) {
        set_err(err_msg, err_cap, "failed to initialize Oniguruma");
        return rc;
    }
    const OnigUChar *p = (const OnigUChar *)(pattern ? pattern : "");
    OnigErrorInfo einfo;
    memset(&einfo, 0, sizeof(einfo));
    int r = onig_new(out_reg, p, p + pattern_len, ONIG_OPTION_NONE, ONIG_ENCODING_UTF8,
                     ONIG_SYNTAX_ONIGURUMA, &einfo);
    if (r != ONIG_NORMAL) {
        *out_reg = nullptr;
        if (err_msg && err_cap > 0U) {
            OnigUChar onig_buf[ONIG_MAX_ERROR_MESSAGE_LEN];
            onig_error_code_to_str(onig_buf, r, &einfo);
            snprintf(err_msg, err_cap, "regex compile error: %s", (const char *)onig_buf);
        }
        return VELRI_RC_ERR_INVALID;
    }
    return VELRI_RC_OK;
}

/* ============================================================================
 * Normalizer Teardown
 * ============================================================================ */

void velri_tok_norm_free(velri_tok_norm *norm) {
    if (!norm) return;
    switch (norm->kind) {
    case VELRI_NORM_SEQUENCE:
        for (size_t i = 0U; i < norm->u.seq.count; ++i) {
            velri_tok_norm_free(norm->u.seq.items[i]);
        }
        free(norm->u.seq.items);
        break;
    case VELRI_NORM_REPLACE:
        if (norm->u.replace.regex) {
            onig_free(norm->u.replace.regex);
        }
        free(norm->u.replace.pattern);
        free(norm->u.replace.content);
        break;
    case VELRI_NORM_PREPEND:
        free(norm->u.prepend.prepend);
        break;
    case VELRI_NORM_PRECOMPILED:
        free(norm->u.precompiled.trie);
        free(norm->u.precompiled.normalized);
        break;
    case VELRI_NORM_NFC:
    case VELRI_NORM_NFD:
    case VELRI_NORM_NFKC:
    case VELRI_NORM_NFKD:
    case VELRI_NORM_LOWERCASE:
    case VELRI_NORM_STRIP:
    case VELRI_NORM_STRIP_ACCENTS:
    case VELRI_NORM_BYTE_LEVEL:
    case VELRI_NORM_CLEAN_TEXT:
        break;
    }
    free(norm);
}

/* ============================================================================
 * SentencePiece Precompiled (Base64 + Darts Double-Array Trie)
 * ============================================================================ */

static int b64_val(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return (int)(c - 'A');
    if (c >= 'a' && c <= 'z') return (int)(c - 'a') + 26;
    if (c >= '0' && c <= '9') return (int)(c - '0') + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

static velri_rc base64_decode(const char *src, size_t len, uint8_t **out_data, size_t *out_len) {
    *out_data = nullptr;
    *out_len = 0U;
    if (len == 0U) {
        return VELRI_RC_OK;
    }
    size_t max_out = (len / 4U + 1U) * 3U;
    uint8_t *buf = (uint8_t *)malloc(max_out ? max_out : 1U);
    if (!buf) {
        return VELRI_RC_ERR_NOMEM;
    }
    size_t out_n = 0U;
    size_t data_chars = 0U;
    size_t pad_chars = 0U;
    uint32_t acc = 0U;
    int bits = 0;

    for (size_t i = 0U; i < len; ++i) {
        unsigned char c = (unsigned char)src[i];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            continue;
        }
        if (c == '=') {
            pad_chars++;
            if (pad_chars > 2U) {
                free(buf);
                return VELRI_RC_ERR_INVALID;
            }
            continue;
        }
        if (pad_chars > 0U) {
            free(buf);
            return VELRI_RC_ERR_INVALID;
        }
        int v = b64_val(c);
        if (v < 0) {
            free(buf);
            return VELRI_RC_ERR_INVALID;
        }
        data_chars++;
        acc = (acc << 6U) | (uint32_t)v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            buf[out_n++] = (uint8_t)((acc >> (unsigned)bits) & 0xFFU);
        }
    }
    size_t rem = data_chars % 4U;
    if (rem == 1U) {
        free(buf);
        return VELRI_RC_ERR_INVALID;
    }
    if (pad_chars > 0U) {
        if (rem == 0U || rem + pad_chars != 4U) {
            free(buf);
            return VELRI_RC_ERR_INVALID;
        }
    }
    *out_data = buf;
    *out_len = out_n;
    return VELRI_RC_OK;
}

velri_rc velri_tok_norm_decode_precompiled_raw(const uint8_t *raw, size_t raw_len,
                                               velri_tok_norm *norm, char *err_msg,
                                               size_t err_cap) {
    if (!norm || (raw_len > 0U && !raw)) {
        set_err(err_msg, err_cap, "invalid precompiled normalizer arguments");
        return VELRI_RC_ERR_INVALID;
    }
    norm->kind = VELRI_NORM_PRECOMPILED;
    norm->u.precompiled.trie = nullptr;
    norm->u.precompiled.trie_len = 0U;
    norm->u.precompiled.normalized = nullptr;
    norm->u.precompiled.normalized_len = 0U;

    if (raw_len == 0U) {
        return VELRI_RC_OK;
    }
    if (raw_len < 4U) {
        set_err(err_msg, err_cap, "truncated precompiled_charsmap header");
        return VELRI_RC_ERR_INVALID;
    }

    uint32_t trie_bytes = (uint32_t)raw[0] | ((uint32_t)raw[1] << 8U) | ((uint32_t)raw[2] << 16U) |
                          ((uint32_t)raw[3] << 24U);
    if ((trie_bytes % 4U) != 0U || (size_t)trie_bytes > raw_len - 4U) {
        set_err(err_msg, err_cap, "invalid trie byte length in precompiled_charsmap");
        return VELRI_RC_ERR_INVALID;
    }

    size_t trie_len = (size_t)trie_bytes / 4U;
    size_t norm_len = raw_len - 4U - (size_t)trie_bytes;

    uint32_t *trie = nullptr;
    if (trie_len > 0U) {
        trie = (uint32_t *)malloc(trie_len * sizeof(uint32_t));
        if (!trie) {
            return VELRI_RC_ERR_NOMEM;
        }
        const uint8_t *tp = raw + 4U;
        for (size_t i = 0U; i < trie_len; ++i) {
            const uint8_t *u = tp + i * 4U;
            trie[i] = (uint32_t)u[0] | ((uint32_t)u[1] << 8U) | ((uint32_t)u[2] << 16U) |
                      ((uint32_t)u[3] << 24U);
        }
    }

    char *pool = (char *)malloc(norm_len + 1U);
    if (!pool) {
        free(trie);
        return VELRI_RC_ERR_NOMEM;
    }
    if (norm_len > 0U) {
        memcpy(pool, raw + 4U + (size_t)trie_bytes, norm_len);
    }
    pool[norm_len] = '\0';

    norm->u.precompiled.trie = trie;
    norm->u.precompiled.trie_len = trie_len;
    norm->u.precompiled.normalized = pool;
    norm->u.precompiled.normalized_len = norm_len;
    return VELRI_RC_OK;
}

velri_rc velri_tok_norm_decode_precompiled_b64(const char *b64, size_t b64_len,
                                               velri_tok_norm *norm, char *err_msg,
                                               size_t err_cap) {
    if (!norm || (b64_len > 0U && !b64)) {
        set_err(err_msg, err_cap, "invalid precompiled normalizer arguments");
        return VELRI_RC_ERR_INVALID;
    }
    if (b64_len == 0U) {
        return velri_tok_norm_decode_precompiled_raw(nullptr, 0U, norm, err_msg, err_cap);
    }

    uint8_t *raw = nullptr;
    size_t raw_len = 0U;
    velri_rc rc = base64_decode(b64, b64_len, &raw, &raw_len);
    if (rc != VELRI_RC_OK) {
        set_err(err_msg, err_cap, "invalid base64 in precompiled_charsmap");
        return rc;
    }
    rc = velri_tok_norm_decode_precompiled_raw(raw, raw_len, norm, err_msg, err_cap);
    free(raw);
    return rc;
}

static inline uint32_t darts_offset(uint32_t unit) {
    return (unit >> 10U) << ((unit & (1U << 9U)) >> 6U);
}

static inline uint32_t darts_label(uint32_t unit) {
    return unit & ((1U << 31U) | 0xFFU);
}

static inline bool darts_has_leaf(uint32_t unit) {
    return ((unit >> 8U) & 1U) != 0U;
}

/* Matches HF spm_precompiled::Precompiled::transform(chunk): returns the first
 * common_prefix_search result's NUL-terminated UTF-8 replacement in `normalized`. */
static bool precompiled_transform_chunk(const uint32_t *trie, size_t trie_len,
                                        const char *normalized, size_t normalized_len,
                                        const char *chunk, size_t chunk_len, const char **out_rep,
                                        size_t *out_rep_len) {
    if (!trie || trie_len == 0U || !normalized || chunk_len == 0U) {
        return false;
    }
    size_t node_pos = 0U;
    uint32_t unit = trie[0];
    node_pos ^= (size_t)darts_offset(unit);

    for (size_t i = 0U; i < chunk_len; ++i) {
        uint8_t c = (uint8_t)chunk[i];
        if (c == 0U) {
            break;
        }
        node_pos ^= (size_t)c;
        if (node_pos >= trie_len) {
            break;
        }
        unit = trie[node_pos];
        if (darts_label(unit) != (uint32_t)c) {
            break;
        }
        node_pos ^= (size_t)darts_offset(unit);
        if (darts_has_leaf(unit)) {
            if (node_pos >= trie_len) {
                break;
            }
            uint32_t val = trie[node_pos] & 0x7FFFFFFFU;
            if ((size_t)val >= normalized_len) {
                return false;
            }
            const char *rep = normalized + val;
            size_t max_rem = normalized_len - (size_t)val;
            const char *nul = (const char *)memchr(rep, '\0', max_rem);
            *out_rep = rep;
            *out_rep_len = nul ? (size_t)(nul - rep) : max_rem;
            return true;
        }
    }
    return false;
}

static velri_rc apply_precompiled(const velri_tok_norm *norm, const char *in, size_t len,
                                  velri_tok_buf *out) {
    if (len == 0U) return VELRI_RC_OK;
    if (!norm->u.precompiled.trie || norm->u.precompiled.trie_len == 0U) {
        return velri_tok_buf_append(out, in, len);
    }
    const uint32_t *trie = norm->u.precompiled.trie;
    size_t trie_len = norm->u.precompiled.trie_len;
    const char *pool = norm->u.precompiled.normalized;
    size_t pool_len = norm->u.precompiled.normalized_len;

    /* Iterate UAX#29 extended grapheme clusters (matching HF Precompiled::normalize):
     * - If grapheme byte length < 6 and transform(grapheme) hits, replace entire grapheme.
     * - Otherwise transform each UTF-8 codepoint individually. */
    size_t pos = 0U;
    while (pos < len) {
        size_t g_start = pos;
        uint32_t prev_cp = 0U;
        size_t step = 0U;
        bool valid = velri_tok_utf8_decode_cp(in + pos, len - pos, &prev_cp, &step);
        pos += step;

        if (valid) {
            utf8proc_int32_t gb_state = 0;
            while (pos < len) {
                uint32_t next_cp = 0U;
                size_t next_step = 0U;
                if (!velri_tok_utf8_decode_cp(in + pos, len - pos, &next_cp, &next_step)) {
                    break;
                }
                if (utf8proc_grapheme_break_stateful((utf8proc_int32_t)prev_cp,
                                                     (utf8proc_int32_t)next_cp, &gb_state)) {
                    break;
                }
                prev_cp = next_cp;
                pos += next_step;
            }
        }

        size_t g_len = pos - g_start;
        if (g_len < 6U) {
            const char *rep = nullptr;
            size_t rep_len = 0U;
            if (precompiled_transform_chunk(trie, trie_len, pool, pool_len, in + g_start, g_len,
                                            &rep, &rep_len)) {
                velri_rc rc = velri_tok_buf_append(out, rep, rep_len);
                if (rc != VELRI_RC_OK) return rc;
                continue;
            }
        }

        size_t cpos = g_start;
        while (cpos < pos) {
            uint32_t cp = 0U;
            size_t cstep = 0U;
            (void)velri_tok_utf8_decode_cp(in + cpos, pos - cpos, &cp, &cstep);
            const char *rep = nullptr;
            size_t rep_len = 0U;
            velri_rc rc = VELRI_RC_OK;
            if (precompiled_transform_chunk(trie, trie_len, pool, pool_len, in + cpos, cstep, &rep,
                                            &rep_len)) {
                rc = velri_tok_buf_append(out, rep, rep_len);
            } else {
                rc = velri_tok_buf_append(out, in + cpos, cstep);
            }
            if (rc != VELRI_RC_OK) return rc;
            cpos += cstep;
        }
    }
    return VELRI_RC_OK;
}

/* ============================================================================
 * Replace Normalizer (Regex via Oniguruma + Literal String)
 * ============================================================================ */

static velri_rc apply_replace_regex(const velri_tok_norm *norm, const char *in, size_t len,
                                    velri_tok_buf *out) {
    if (!norm->u.replace.regex) {
        return velri_tok_buf_append(out, in, len);
    }
    OnigRegion *region = onig_region_new();
    if (!region) {
        return VELRI_RC_ERR_NOMEM;
    }

    const OnigUChar *u = (const OnigUChar *)(in ? in : "");
    const OnigUChar *u_end = u + len;
    size_t pos = 0U;
    size_t copy_from = 0U;
    velri_rc rc = VELRI_RC_OK;

    for (;;) {
        onig_region_clear(region);
        int r = onig_search(norm->u.replace.regex, u, u_end, u + pos, u_end, region,
                            ONIG_OPTION_NONE);
        if (r == ONIG_MISMATCH) {
            break;
        }
        if (r < 0) {
            rc = VELRI_RC_ERR_EXEC;
            break;
        }
        size_t m_start = (size_t)region->beg[0];
        size_t m_end = (size_t)region->end[0];

        if (m_start > copy_from) {
            rc = velri_tok_buf_append(out, in + copy_from, m_start - copy_from);
            if (rc != VELRI_RC_OK) break;
        }
        rc = velri_tok_buf_append(out, norm->u.replace.content, norm->u.replace.content_len);
        if (rc != VELRI_RC_OK) break;

        copy_from = m_end;
        if (m_end > m_start) {
            pos = m_end;
        } else {
            if (m_end >= len) {
                break;
            }
            uint32_t cp = 0U;
            size_t step = 0U;
            (void)velri_tok_utf8_decode_cp(in + m_end, len - m_end, &cp, &step);
            pos = m_end + step;
        }
    }

    onig_region_free(region, 1);
    if (rc != VELRI_RC_OK) return rc;
    if (copy_from < len) {
        return velri_tok_buf_append(out, in + copy_from, len - copy_from);
    }
    return VELRI_RC_OK;
}

static velri_rc apply_replace_literal(const velri_tok_norm *norm, const char *in, size_t len,
                                      velri_tok_buf *out) {
    const char *pat = norm->u.replace.pattern;
    size_t pat_len = norm->u.replace.pattern_len;
    const char *rep = norm->u.replace.content;
    size_t rep_len = norm->u.replace.content_len;

    if (pat_len == 0U) {
        /* Empty pattern matches at every UTF-8 char boundary including start and end. */
        velri_rc rc = velri_tok_buf_append(out, rep, rep_len);
        if (rc != VELRI_RC_OK) return rc;
        size_t pos = 0U;
        while (pos < len) {
            uint32_t cp = 0U;
            size_t step = 0U;
            (void)velri_tok_utf8_decode_cp(in + pos, len - pos, &cp, &step);
            rc = velri_tok_buf_append(out, in + pos, step);
            if (rc != VELRI_RC_OK) return rc;
            rc = velri_tok_buf_append(out, rep, rep_len);
            if (rc != VELRI_RC_OK) return rc;
            pos += step;
        }
        return VELRI_RC_OK;
    }

    size_t pos = 0U;
    while (pos < len) {
        if (len - pos < pat_len) {
            return velri_tok_buf_append(out, in + pos, len - pos);
        }
        const char *hit = nullptr;
        size_t scan = pos;
        size_t limit = len - pat_len;
        while (scan <= limit) {
            const char *cand = (const char *)memchr(in + scan, (unsigned char)pat[0],
                                                    limit - scan + 1U);
            if (!cand) break;
            if (pat_len == 1U || memcmp(cand, pat, pat_len) == 0) {
                hit = cand;
                break;
            }
            scan = (size_t)(cand - in) + 1U;
        }
        if (!hit) {
            return velri_tok_buf_append(out, in + pos, len - pos);
        }
        size_t match_off = (size_t)(hit - in);
        if (match_off > pos) {
            velri_rc rc = velri_tok_buf_append(out, in + pos, match_off - pos);
            if (rc != VELRI_RC_OK) return rc;
        }
        velri_rc rc = velri_tok_buf_append(out, rep, rep_len);
        if (rc != VELRI_RC_OK) return rc;
        pos = match_off + pat_len;
    }
    return VELRI_RC_OK;
}

/* ============================================================================
 * Normalizer Execution Dispatch (All 13 Generic Primitives)
 * ============================================================================ */

velri_rc velri_tok_norm_apply(const velri_tok_norm *norm, const char *in, size_t len,
                              velri_tok_buf *out) {
    if (!out || (len > 0U && !in)) {
        return VELRI_RC_ERR_INVALID;
    }
    velri_tok_buf_clear(out);
    if (!norm) {
        return velri_tok_buf_append(out, in, len);
    }

    switch (norm->kind) {
    case VELRI_NORM_SEQUENCE: {
        if (norm->u.seq.count == 0U) {
            return velri_tok_buf_append(out, in, len);
        }
        if (norm->u.seq.count == 1U) {
            return velri_tok_norm_apply(norm->u.seq.items[0], in, len, out);
        }
        velri_tok_buf tmp;
        velri_tok_buf_init(&tmp);
        const char *cur_ptr = in;
        size_t cur_len = len;
        velri_tok_buf *dst = (norm->u.seq.count % 2U == 1U) ? out : &tmp;
        velri_tok_buf *alt = (dst == out) ? &tmp : out;

        velri_rc rc = VELRI_RC_OK;
        for (size_t i = 0U; i < norm->u.seq.count; ++i) {
            rc = velri_tok_norm_apply(norm->u.seq.items[i], cur_ptr, cur_len, dst);
            if (rc != VELRI_RC_OK) break;
            cur_ptr = dst->data;
            cur_len = dst->len;
            velri_tok_buf *swap = dst;
            dst = alt;
            alt = swap;
        }
        velri_tok_buf_free(&tmp);
        return rc;
    }

    case VELRI_NORM_NFC:
    case VELRI_NORM_NFD:
    case VELRI_NORM_NFKC:
    case VELRI_NORM_NFKD:
        return velri_tok_utf8_normalize(norm->kind, in, len, out);

    case VELRI_NORM_LOWERCASE: {
        velri_rc rc = velri_tok_buf_reserve(out, len);
        if (rc != VELRI_RC_OK) return rc;
        size_t pos = 0U;
        while (pos < len) {
            uint32_t cp = 0U;
            size_t step = 0U;
            if (velri_tok_utf8_decode_cp(in + pos, len - pos, &cp, &step)) {
                char tmp[8];
                size_t tl = 0U;
                velri_tok_cp_tolower_utf8(cp, tmp, &tl);
                rc = velri_tok_buf_append(out, tmp, tl);
            } else {
                rc = velri_tok_buf_append_byte(out, (uint8_t)in[pos]);
            }
            if (rc != VELRI_RC_OK) return rc;
            pos += step;
        }
        return VELRI_RC_OK;
    }

    case VELRI_NORM_STRIP: {
        size_t start = 0U;
        if (norm->u.strip.strip_left) {
            while (start < len) {
                uint32_t cp = 0U;
                size_t step = 0U;
                if (!velri_tok_utf8_decode_cp(in + start, len - start, &cp, &step)) {
                    break;
                }
                if (!velri_tok_cp_is_whitespace(cp)) {
                    break;
                }
                start += step;
            }
        }
        size_t end = len;
        if (norm->u.strip.strip_right && start < len) {
            size_t pos = start;
            size_t last_non_ws_end = start;
            while (pos < len) {
                uint32_t cp = 0U;
                size_t step = 0U;
                bool ok = velri_tok_utf8_decode_cp(in + pos, len - pos, &cp, &step);
                pos += step;
                if (!ok || !velri_tok_cp_is_whitespace(cp)) {
                    last_non_ws_end = pos;
                }
            }
            end = last_non_ws_end;
        }
        return velri_tok_buf_append(out, in + start, end - start);
    }

    case VELRI_NORM_STRIP_ACCENTS: {
        velri_rc rc = velri_tok_buf_reserve(out, len);
        if (rc != VELRI_RC_OK) return rc;
        bool mn_only = norm->u.strip_accents.nonspacing_only;
        size_t pos = 0U;
        while (pos < len) {
            uint32_t cp = 0U;
            size_t step = 0U;
            bool ok = velri_tok_utf8_decode_cp(in + pos, len - pos, &cp, &step);
            bool drop = ok && (mn_only ? velri_tok_cp_is_mark_nonspacing(cp)
                                       : velri_tok_cp_is_mark(cp));
            if (!drop) {
                rc = velri_tok_buf_append(out, in + pos, step);
                if (rc != VELRI_RC_OK) return rc;
            }
            pos += step;
        }
        return VELRI_RC_OK;
    }

    case VELRI_NORM_REPLACE:
        if (norm->u.replace.is_regex) {
            return apply_replace_regex(norm, in, len, out);
        }
        return apply_replace_literal(norm, in, len, out);

    case VELRI_NORM_PREPEND: {
        /* Matches HF Prepend: empty input remains empty. */
        if (len == 0U) {
            return VELRI_RC_OK;
        }
        velri_rc rc = velri_tok_buf_reserve(out, norm->u.prepend.prepend_len + len);
        if (rc != VELRI_RC_OK) return rc;
        rc = velri_tok_buf_append(out, norm->u.prepend.prepend, norm->u.prepend.prepend_len);
        if (rc != VELRI_RC_OK) return rc;
        return velri_tok_buf_append(out, in, len);
    }

    case VELRI_NORM_BYTE_LEVEL: {
        velri_rc rc = velri_tok_buf_reserve(out, len * 2U);
        if (rc != VELRI_RC_OK) return rc;
        for (size_t i = 0U; i < len; ++i) {
            char tmp[2];
            size_t tl = 0U;
            velri_tok_byte_to_utf8((uint8_t)in[i], tmp, &tl);
            rc = velri_tok_buf_append(out, tmp, tl);
            if (rc != VELRI_RC_OK) return rc;
        }
        return VELRI_RC_OK;
    }

    case VELRI_NORM_PRECOMPILED:
        return apply_precompiled(norm, in, len, out);

    case VELRI_NORM_CLEAN_TEXT: {
        velri_rc rc = velri_tok_buf_reserve(out, len);
        if (rc != VELRI_RC_OK) return rc;
        bool clean = norm->u.clean_text.clean_text;
        bool cjk = norm->u.clean_text.handle_chinese_chars;
        size_t pos = 0U;
        while (pos < len) {
            uint32_t cp = 0U;
            size_t step = 0U;
            bool ok = velri_tok_utf8_decode_cp(in + pos, len - pos, &cp, &step);
            if (ok && clean) {
                if (velri_tok_cp_is_control(cp)) {
                    pos += step;
                    continue;
                }
                if (velri_tok_cp_is_clean_whitespace(cp)) {
                    rc = velri_tok_buf_append_byte(out, (uint8_t)' ');
                    if (rc != VELRI_RC_OK) return rc;
                    pos += step;
                    continue;
                }
            }
            if (ok && cjk && velri_tok_cp_is_cjk(cp)) {
                rc = velri_tok_buf_append_byte(out, (uint8_t)' ');
                if (rc != VELRI_RC_OK) return rc;
                rc = velri_tok_buf_append(out, in + pos, step);
                if (rc != VELRI_RC_OK) return rc;
                rc = velri_tok_buf_append_byte(out, (uint8_t)' ');
                if (rc != VELRI_RC_OK) return rc;
            } else {
                rc = velri_tok_buf_append(out, in + pos, step);
                if (rc != VELRI_RC_OK) return rc;
            }
            pos += step;
        }
        return VELRI_RC_OK;
    }
    }

    return VELRI_RC_ERR_INVALID;
}
