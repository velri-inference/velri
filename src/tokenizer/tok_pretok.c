#include "tokenizer/tok_pipe.h"

#include <stdlib.h>
#include <string.h>

const char *const velri_tok_gpt2_pattern =
    "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+";

/* Match Rust regex `\w+|[^\w\s]+` (Rust `\w` includes Unicode Join_Control U+200C/U+200D). */
const char *const velri_tok_whitespace_pattern =
    "[\\w\xE2\x80\x8C\xE2\x80\x8D]+|[^\\w\\s\xE2\x80\x8C\xE2\x80\x8D]+";

/* ============================================================================
 * Lifecycle & Initialization Helpers
 * ============================================================================ */

void velri_tok_pretok_free(velri_tok_pretok *pt) {
    if (!pt) return;
    switch (pt->kind) {
    case VELRI_PT_SEQUENCE:
        for (size_t i = 0U; i < pt->u.seq.count; ++i) {
            velri_tok_pretok_free(pt->u.seq.items[i]);
        }
        free(pt->u.seq.items);
        break;
    case VELRI_PT_SPLIT:
        if (pt->u.split.regex) {
            onig_free(pt->u.split.regex);
        }
        free(pt->u.split.pattern);
        break;
    case VELRI_PT_BYTE_LEVEL:
        if (pt->u.byte_level.regex) {
            onig_free(pt->u.byte_level.regex);
        }
        break;
    case VELRI_PT_WHITESPACE:
        if (pt->u.whitespace.regex) {
            onig_free(pt->u.whitespace.regex);
        }
        break;
    case VELRI_PT_METASPACE:
    case VELRI_PT_DIGITS:
    case VELRI_PT_WHITESPACE_SPLIT:
    case VELRI_PT_PUNCTUATION:
    case VELRI_PT_UNICODE_SCRIPTS:
    case VELRI_PT_CHAR_DELIM_SPLIT:
    case VELRI_PT_FIXED_LENGTH:
        break;
    }
    free(pt);
}

velri_rc velri_tok_pretok_init_byte_level(velri_tok_pretok *pt, bool add_prefix_space,
                                          bool trim_offsets, bool use_regex, char *err_msg,
                                          size_t err_cap) {
    if (!pt) return VELRI_RC_ERR_INVALID;
    memset(pt, 0, sizeof(*pt));
    pt->kind = VELRI_PT_BYTE_LEVEL;
    pt->u.byte_level.add_prefix_space = add_prefix_space;
    pt->u.byte_level.trim_offsets = trim_offsets;
    pt->u.byte_level.use_regex = use_regex;
    if (use_regex) {
        size_t plen = strlen(velri_tok_gpt2_pattern);
        pt->u.byte_level.fastpath = velri_tok_fastpath_lookup(velri_tok_gpt2_pattern, plen);
        velri_rc rc = velri_tok_onig_compile(velri_tok_gpt2_pattern, plen, &pt->u.byte_level.regex,
                                             err_msg, err_cap);
        if (rc != VELRI_RC_OK) return rc;
    }
    return VELRI_RC_OK;
}

velri_rc velri_tok_pretok_init_whitespace(velri_tok_pretok *pt, char *err_msg, size_t err_cap) {
    if (!pt) return VELRI_RC_ERR_INVALID;
    memset(pt, 0, sizeof(*pt));
    pt->kind = VELRI_PT_WHITESPACE;
    size_t plen = strlen(velri_tok_whitespace_pattern);
    return velri_tok_onig_compile(velri_tok_whitespace_pattern, plen, &pt->u.whitespace.regex,
                                  err_msg, err_cap);
}

velri_rc velri_tok_pretok_init_split_regex(velri_tok_pretok *pt, const char *pattern,
                                           size_t pattern_len, velri_tok_split_behavior behavior,
                                           bool invert, char *err_msg, size_t err_cap) {
    if (!pt || (pattern_len > 0U && !pattern)) {
        return VELRI_RC_ERR_INVALID;
    }
    memset(pt, 0, sizeof(*pt));
    pt->kind = VELRI_PT_SPLIT;
    pt->u.split.is_regex = true;
    pt->u.split.behavior = behavior;
    pt->u.split.invert = invert;

    char *copy = (char *)malloc(pattern_len + 1U);
    if (!copy) return VELRI_RC_ERR_NOMEM;
    if (pattern_len > 0U) {
        memcpy(copy, pattern, pattern_len);
    }
    copy[pattern_len] = '\0';
    pt->u.split.pattern = copy;
    pt->u.split.pattern_len = pattern_len;
    pt->u.split.fastpath = velri_tok_fastpath_lookup(pattern, pattern_len);

    velri_rc rc = velri_tok_onig_compile(pattern, pattern_len, &pt->u.split.regex, err_msg,
                                         err_cap);
    if (rc != VELRI_RC_OK) {
        free(pt->u.split.pattern);
        pt->u.split.pattern = nullptr;
        pt->u.split.pattern_len = 0U;
        return rc;
    }
    return VELRI_RC_OK;
}

velri_rc velri_tok_pretok_init_split_literal(velri_tok_pretok *pt, const char *pattern,
                                             size_t pattern_len, velri_tok_split_behavior behavior,
                                             bool invert) {
    if (!pt || (pattern_len > 0U && !pattern)) {
        return VELRI_RC_ERR_INVALID;
    }
    memset(pt, 0, sizeof(*pt));
    pt->kind = VELRI_PT_SPLIT;
    pt->u.split.is_regex = false;
    pt->u.split.behavior = behavior;
    pt->u.split.invert = invert;

    char *copy = (char *)malloc(pattern_len + 1U);
    if (!copy) return VELRI_RC_ERR_NOMEM;
    if (pattern_len > 0U) {
        memcpy(copy, pattern, pattern_len);
    }
    copy[pattern_len] = '\0';
    pt->u.split.pattern = copy;
    pt->u.split.pattern_len = pattern_len;
    return VELRI_RC_OK;
}

/* ============================================================================
 * Match Finding & Generic 5-Behavior Split Engine
 * ============================================================================ */

static velri_rc find_regex_matches(OnigRegex regex, velri_tok_fastpath_id fastpath,
                                   const char *text, size_t len, velri_tok_matches *out) {
    out->len = 0U;
    if (len == 0U) {
        return VELRI_RC_OK;
    }
    velri_rc fp_rc = VELRI_RC_OK;
    if (velri_tok_fastpath_find_matches(fastpath, text, len, out, &fp_rc)) {
        return fp_rc;
    }
    if (!regex) {
        return VELRI_RC_ERR_INVALID;
    }

    OnigRegion *region = onig_region_new();
    if (!region) {
        return VELRI_RC_ERR_NOMEM;
    }

    const OnigUChar *u = (const OnigUChar *)text;
    const OnigUChar *u_end = u + len;
    size_t pos = 0U;
    velri_rc rc = VELRI_RC_OK;

    for (;;) {
        onig_region_clear(region);
        int r = onig_search(regex, u, u_end, u + pos, u_end, region, ONIG_OPTION_NONE);
        if (r == ONIG_MISMATCH) {
            break;
        }
        if (r < 0) {
            rc = VELRI_RC_ERR_EXEC;
            break;
        }
        size_t m_start = (size_t)region->beg[0];
        size_t m_end = (size_t)region->end[0];
        rc = velri_tok_matches_push(out, m_start, m_end);
        if (rc != VELRI_RC_OK) break;

        if (m_end > m_start) {
            pos = m_end;
        } else {
            if (m_end >= len) {
                break;
            }
            uint32_t cp = 0U;
            size_t step = 0U;
            (void)velri_tok_utf8_decode_cp(text + m_end, len - m_end, &cp, &step);
            pos = m_end + step;
        }
    }

    onig_region_free(region, 1);
    return rc;
}

static velri_rc find_literal_matches(const char *pat, size_t pat_len, const char *text, size_t len,
                                     velri_tok_matches *out) {
    out->len = 0U;
    if (len == 0U) return VELRI_RC_OK;
    if (pat_len == 0U) {
        /* Empty literal pattern matches zero-width at every UTF-8 char boundary. */
        size_t pos = 0U;
        while (pos < len) {
            velri_rc rc = velri_tok_matches_push(out, pos, pos);
            if (rc != VELRI_RC_OK) return rc;
            uint32_t cp = 0U;
            size_t step = 0U;
            (void)velri_tok_utf8_decode_cp(text + pos, len - pos, &cp, &step);
            pos += step;
        }
        return velri_tok_matches_push(out, len, len);
    }
    if (pat_len > len) {
        return VELRI_RC_OK;
    }

    size_t pos = 0U;
    size_t limit = len - pat_len;
    while (pos <= limit) {
        const char *cand = (const char *)memchr(text + pos, (unsigned char)pat[0],
                                                limit - pos + 1U);
        if (!cand) break;
        size_t off = (size_t)(cand - text);
        if (pat_len == 1U || memcmp(cand, pat, pat_len) == 0) {
            velri_rc rc = velri_tok_matches_push(out, off, off + pat_len);
            if (rc != VELRI_RC_OK) return rc;
            pos = off + pat_len;
        } else {
            pos = off + 1U;
        }
    }
    return VELRI_RC_OK;
}

typedef struct {
    size_t start;
    size_t end;
    bool is_match;
} split_seg;

static velri_rc push_span_with_start(velri_tok_spans *out, const char *s, size_t len,
                                     size_t start_off) {
    velri_rc rc = velri_tok_spans_push(out, s, len, false, -1, false);
    if (rc == VELRI_RC_OK && start_off > 0U && out->len > 0U) {
        out->items[out->len - 1U].not_at_start = true;
    }
    return rc;
}

static velri_rc emit_split_from_matches(const char *text, size_t len,
                                        const velri_tok_matches *matches,
                                        velri_tok_split_behavior behavior, bool invert,
                                        velri_tok_spans *out) {
    if (len == 0U) return VELRI_RC_OK;

    if (matches->len > (SIZE_MAX / sizeof(split_seg) - 1U) / 2U) {
        return VELRI_RC_ERR_NOMEM;
    }
    size_t max_segs = matches->len * 2U + 1U;
    split_seg *segs = (split_seg *)malloc(max_segs * sizeof(split_seg));
    if (!segs) {
        return VELRI_RC_ERR_NOMEM;
    }
    size_t n_segs = 0U;
    size_t prev = 0U;

    for (size_t i = 0U; i < matches->len; ++i) {
        size_t ms = matches->items[i].start;
        size_t me = matches->items[i].end;
        if (ms > prev) {
            segs[n_segs++] = (split_seg){.start = prev, .end = ms, .is_match = false};
        }
        segs[n_segs++] = (split_seg){.start = ms, .end = me, .is_match = true};
        prev = me;
    }
    if (prev < len) {
        segs[n_segs++] = (split_seg){.start = prev, .end = len, .is_match = false};
    }

    if (invert) {
        for (size_t i = 0U; i < n_segs; ++i) {
            segs[i].is_match = !segs[i].is_match;
        }
    }

    velri_rc rc = VELRI_RC_OK;
    switch (behavior) {
    case VELRI_SPLIT_REMOVED:
        for (size_t i = 0U; i < n_segs; ++i) {
            if (!segs[i].is_match && segs[i].end > segs[i].start) {
                rc = push_span_with_start(out, text + segs[i].start, segs[i].end - segs[i].start,
                                          segs[i].start);
                if (rc != VELRI_RC_OK) break;
            }
        }
        break;

    case VELRI_SPLIT_ISOLATED:
        for (size_t i = 0U; i < n_segs; ++i) {
            if (segs[i].end > segs[i].start) {
                rc = push_span_with_start(out, text + segs[i].start, segs[i].end - segs[i].start,
                                          segs[i].start);
                if (rc != VELRI_RC_OK) break;
            }
        }
        break;

    case VELRI_SPLIT_MERGED_PREV: {
        bool has_prev = false;
        size_t p_start = 0U;
        size_t p_end = 0U;
        bool p_is_match = false;
        for (size_t i = 0U; i < n_segs; ++i) {
            if (segs[i].is_match && has_prev && !p_is_match) {
                p_end = segs[i].end;
                p_is_match = true;
            } else {
                if (has_prev && p_end > p_start) {
                    rc = push_span_with_start(out, text + p_start, p_end - p_start, p_start);
                    if (rc != VELRI_RC_OK) break;
                }
                has_prev = true;
                p_start = segs[i].start;
                p_end = segs[i].end;
                p_is_match = segs[i].is_match;
            }
        }
        if (rc == VELRI_RC_OK && has_prev && p_end > p_start) {
            rc = push_span_with_start(out, text + p_start, p_end - p_start, p_start);
        }
        break;
    }

    case VELRI_SPLIT_MERGED_NEXT:
        for (size_t i = 0U; i < n_segs;) {
            size_t s0 = segs[i].start;
            size_t e0 = segs[i].end;
            if (segs[i].is_match && (i + 1U) < n_segs && !segs[i + 1U].is_match) {
                e0 = segs[i + 1U].end;
                i += 2U;
            } else {
                i += 1U;
            }
            if (e0 > s0) {
                rc = push_span_with_start(out, text + s0, e0 - s0, s0);
                if (rc != VELRI_RC_OK) break;
            }
        }
        break;

    case VELRI_SPLIT_CONTIGUOUS:
        for (size_t i = 0U; i < n_segs;) {
            size_t s0 = segs[i].start;
            size_t e0 = segs[i].end;
            bool flag = segs[i].is_match;
            while (i + 1U < n_segs && segs[i + 1U].is_match == flag) {
                i++;
                e0 = segs[i].end;
            }
            i++;
            if (e0 > s0) {
                rc = push_span_with_start(out, text + s0, e0 - s0, s0);
                if (rc != VELRI_RC_OK) break;
            }
        }
        break;
    }

    free(segs);
    return rc;
}

/* ============================================================================
 * Individual Pre-Tokenizer Implementations
 * ============================================================================ */

static velri_rc push_byte_level_encoded(const char *piece, size_t len, velri_tok_buf *scratch,
                                        velri_tok_spans *out) {
    if (len == 0U) return VELRI_RC_OK;
    velri_tok_buf_clear(scratch);
    velri_rc rc = velri_tok_buf_reserve(scratch, len * 2U);
    if (rc != VELRI_RC_OK) return rc;
    for (size_t i = 0U; i < len; ++i) {
        char tmp[2];
        size_t tl = 0U;
        velri_tok_byte_to_utf8((uint8_t)piece[i], tmp, &tl);
        rc = velri_tok_buf_append(scratch, tmp, tl);
        if (rc != VELRI_RC_OK) return rc;
    }
    return velri_tok_spans_push(out, scratch->data, scratch->len, false, -1, false);
}

static velri_rc apply_byte_level_span(const velri_tok_pretok *pt, const char *s, size_t len,
                                      velri_tok_buf *prefixed, velri_tok_buf *encoded,
                                      velri_tok_matches *matches, velri_tok_spans *out) {
    if (len == 0U) return VELRI_RC_OK;
    const char *src = s;
    size_t src_len = len;
    if (pt->u.byte_level.add_prefix_space && s[0] != ' ') {
        velri_tok_buf_clear(prefixed);
        velri_rc rc = velri_tok_buf_reserve(prefixed, len + 1U);
        if (rc != VELRI_RC_OK) return rc;
        rc = velri_tok_buf_append_byte(prefixed, (uint8_t)' ');
        if (rc != VELRI_RC_OK) return rc;
        rc = velri_tok_buf_append(prefixed, s, len);
        if (rc != VELRI_RC_OK) return rc;
        src = prefixed->data;
        src_len = prefixed->len;
    }

    if (!pt->u.byte_level.use_regex) {
        return push_byte_level_encoded(src, src_len, encoded, out);
    }

    velri_rc rc = find_regex_matches(pt->u.byte_level.regex, pt->u.byte_level.fastpath, src,
                                     src_len, matches);
    if (rc != VELRI_RC_OK) return rc;
    for (size_t i = 0U; i < matches->len; ++i) {
        size_t ms = matches->items[i].start;
        size_t me = matches->items[i].end;
        if (me > ms) {
            rc = push_byte_level_encoded(src + ms, me - ms, encoded, out);
            if (rc != VELRI_RC_OK) return rc;
        }
    }
    return VELRI_RC_OK;
}

static velri_rc apply_metaspace_span(const velri_tok_pretok *pt, size_t span_idx,
                                     bool not_at_start, const char *s, size_t len,
                                     velri_tok_buf *tmp, velri_tok_matches *matches,
                                     velri_tok_spans *out) {
    if (len == 0U) return VELRI_RC_OK;
    const char *repl = pt->u.metaspace.repl;
    size_t repl_len = pt->u.metaspace.repl_len;

    bool should_prepend = false;
    switch (pt->u.metaspace.prepend_scheme) {
    case VELRI_PREPEND_ALWAYS:
        should_prepend = true;
        break;
    case VELRI_PREPEND_FIRST:
        should_prepend = (span_idx == 0U && !not_at_start);
        break;
    case VELRI_PREPEND_NEVER:
        should_prepend = false;
        break;
    }

    velri_tok_buf_clear(tmp);
    velri_rc rc = velri_tok_buf_reserve(tmp, len + repl_len * 2U);
    if (rc != VELRI_RC_OK) return rc;

    bool starts_with_space = (s[0] == ' ');
    bool starts_with_repl = (repl_len > 0U && len >= repl_len && memcmp(s, repl, repl_len) == 0);
    if (should_prepend && !starts_with_space && !starts_with_repl && repl_len > 0U) {
        rc = velri_tok_buf_append(tmp, repl, repl_len);
        if (rc != VELRI_RC_OK) return rc;
    }

    for (size_t i = 0U; i < len; ++i) {
        if (s[i] == ' ') {
            rc = velri_tok_buf_append(tmp, repl, repl_len);
        } else {
            rc = velri_tok_buf_append_byte(tmp, (uint8_t)s[i]);
        }
        if (rc != VELRI_RC_OK) return rc;
    }

    if (!pt->u.metaspace.split || repl_len == 0U) {
        if (tmp->len == 0U) return VELRI_RC_OK;
        return velri_tok_spans_push(out, tmp->data, tmp->len, false, -1, false);
    }

    rc = find_literal_matches(repl, repl_len, tmp->data, tmp->len, matches);
    if (rc != VELRI_RC_OK) return rc;
    return emit_split_from_matches(tmp->data, tmp->len, matches, VELRI_SPLIT_MERGED_NEXT, false,
                                   out);
}

static velri_rc apply_digits_span(bool individual_digits, const char *s, size_t len,
                                  velri_tok_spans *out) {
    if (len == 0U) return VELRI_RC_OK;
    size_t pos = 0U;
    size_t run_start = 0U;
    bool in_digits = false;
    bool started = false;

    while (pos < len) {
        uint32_t cp = 0U;
        size_t step = 0U;
        bool ok = velri_tok_utf8_decode_cp(s + pos, len - pos, &cp, &step);
        bool is_num = ok && velri_tok_cp_is_numeric(cp);

        if (individual_digits) {
            if (is_num) {
                if (pos > run_start) {
                    velri_rc rc = velri_tok_spans_push(out, s + run_start, pos - run_start, false,
                                                       -1, false);
                    if (rc != VELRI_RC_OK) return rc;
                }
                velri_rc rc = velri_tok_spans_push(out, s + pos, step, false, -1, false);
                if (rc != VELRI_RC_OK) return rc;
                pos += step;
                run_start = pos;
            } else {
                pos += step;
            }
        } else {
            if (!started) {
                started = true;
                in_digits = is_num;
                run_start = pos;
            } else if (is_num != in_digits) {
                velri_rc rc = velri_tok_spans_push(out, s + run_start, pos - run_start, false, -1,
                                                   false);
                if (rc != VELRI_RC_OK) return rc;
                run_start = pos;
                in_digits = is_num;
            }
            pos += step;
        }
    }

    if (len > run_start) {
        return velri_tok_spans_push(out, s + run_start, len - run_start, false, -1, false);
    }
    return VELRI_RC_OK;
}

static velri_rc apply_whitespace_split_span(const char *s, size_t len, velri_tok_spans *out) {
    size_t pos = 0U;
    size_t tok_start = 0U;
    bool in_tok = false;

    while (pos < len) {
        uint32_t cp = 0U;
        size_t step = 0U;
        bool ok = velri_tok_utf8_decode_cp(s + pos, len - pos, &cp, &step);
        bool is_ws = ok && velri_tok_cp_is_whitespace(cp);
        if (is_ws) {
            if (in_tok) {
                velri_rc rc = push_span_with_start(out, s + tok_start, pos - tok_start, tok_start);
                if (rc != VELRI_RC_OK) return rc;
                in_tok = false;
            }
        } else if (!in_tok) {
            tok_start = pos;
            in_tok = true;
        }
        pos += step;
    }

    if (in_tok && len > tok_start) {
        return push_span_with_start(out, s + tok_start, len - tok_start, tok_start);
    }
    return VELRI_RC_OK;
}

static velri_rc apply_punctuation_span(velri_tok_split_behavior behavior, const char *s, size_t len,
                                       velri_tok_matches *matches, velri_tok_spans *out) {
    matches->len = 0U;
    size_t pos = 0U;
    while (pos < len) {
        uint32_t cp = 0U;
        size_t step = 0U;
        bool ok = velri_tok_utf8_decode_cp(s + pos, len - pos, &cp, &step);
        if (ok && velri_tok_cp_is_punctuation(cp)) {
            velri_rc rc = velri_tok_matches_push(matches, pos, pos + step);
            if (rc != VELRI_RC_OK) return rc;
        }
        pos += step;
    }
    return emit_split_from_matches(s, len, matches, behavior, false, out);
}

static velri_rc apply_unicode_scripts_span(const char *s, size_t len, velri_tok_spans *out) {
    int last_script = -1; /* -1 = None */
    size_t offset = 0U;
    size_t pos = 0U;

    while (pos < len) {
        uint32_t cp = 0U;
        size_t step = 0U;
        bool ok = velri_tok_utf8_decode_cp(s + pos, len - pos, &cp, &step);
        int script = ok ? velri_tok_cp_script(cp) : VELRI_SCRIPT_ANY;

        if (script != VELRI_SCRIPT_ANY && last_script != VELRI_SCRIPT_ANY &&
            last_script != script) {
            if (last_script >= 0 && pos > offset) {
                velri_rc rc = push_span_with_start(out, s + offset, pos - offset, offset);
                if (rc != VELRI_RC_OK) return rc;
            }
            offset = pos;
        }
        if (script != VELRI_SCRIPT_ANY) {
            last_script = script;
        }
        pos += step;
    }

    if (last_script >= 0 && len > offset) {
        return push_span_with_start(out, s + offset, len - offset, offset);
    }
    return VELRI_RC_OK;
}

static velri_rc apply_fixed_length_span(size_t chunk_chars, const char *s, size_t len,
                                        velri_tok_spans *out) {
    if (len == 0U || chunk_chars == 0U) {
        return VELRI_RC_OK;
    }
    size_t pos = 0U;
    while (pos < len) {
        size_t start = pos;
        size_t count = 0U;
        while (pos < len && count < chunk_chars) {
            uint32_t cp = 0U;
            size_t step = 0U;
            (void)velri_tok_utf8_decode_cp(s + pos, len - pos, &cp, &step);
            pos += step;
            count++;
        }
        velri_rc rc = velri_tok_spans_push(out, s + start, pos - start, false, -1, false);
        if (rc != VELRI_RC_OK) return rc;
    }
    return VELRI_RC_OK;
}

/* ============================================================================
 * Public Pre-Tokenizer Dispatch
 * ============================================================================ */

velri_rc velri_tok_pretok_apply(const velri_tok_pretok *pt, velri_tok_spans *spans) {
    if (!spans) return VELRI_RC_ERR_INVALID;
    if (!pt || spans->len == 0U) {
        return VELRI_RC_OK;
    }

    if (pt->kind == VELRI_PT_SEQUENCE) {
        for (size_t i = 0U; i < pt->u.seq.count; ++i) {
            velri_rc rc = velri_tok_pretok_apply(pt->u.seq.items[i], spans);
            if (rc != VELRI_RC_OK) return rc;
        }
        return VELRI_RC_OK;
    }

    velri_tok_spans out;
    velri_tok_spans_init(&out);
    velri_tok_matches matches;
    velri_tok_matches_init(&matches);
    velri_tok_buf scratch_a;
    velri_tok_buf scratch_b;
    velri_tok_buf_init(&scratch_a);
    velri_tok_buf_init(&scratch_b);

    velri_rc rc = VELRI_RC_OK;
    for (size_t i = 0U; i < spans->len; ++i) {
        const velri_tok_span *sp = &spans->items[i];
        const char *text = sp->len ? (spans->buf.data + sp->off) : "";
        size_t len = sp->len;

        /* Spans already matched by AddedVocabulary bypass pre-tokenization untouched. */
        if (sp->is_matched) {
            rc = velri_tok_spans_push(&out, text, len, true, sp->token_id, sp->is_special);
            if (rc != VELRI_RC_OK) break;
            out.items[out.len - 1U].not_at_start = sp->not_at_start || (i > 0U);
            continue;
        }

        size_t out_before = out.len;
        switch (pt->kind) {
        case VELRI_PT_SPLIT:
            if (pt->u.split.is_regex) {
                rc = find_regex_matches(pt->u.split.regex, pt->u.split.fastpath, text, len,
                                        &matches);
            } else {
                rc = find_literal_matches(pt->u.split.pattern, pt->u.split.pattern_len, text, len,
                                          &matches);
            }
            if (rc == VELRI_RC_OK) {
                rc = emit_split_from_matches(text, len, &matches, pt->u.split.behavior,
                                             pt->u.split.invert, &out);
            }
            break;

        case VELRI_PT_BYTE_LEVEL:
            rc = apply_byte_level_span(pt, text, len, &scratch_a, &scratch_b, &matches, &out);
            break;

        case VELRI_PT_METASPACE:
            rc = apply_metaspace_span(pt, i, sp->not_at_start, text, len, &scratch_a, &matches,
                                      &out);
            break;

        case VELRI_PT_DIGITS:
            rc = apply_digits_span(pt->u.digits.individual_digits, text, len, &out);
            break;

        case VELRI_PT_WHITESPACE:
            rc = find_regex_matches(pt->u.whitespace.regex, VELRI_FASTPATH_NONE, text, len,
                                    &matches);
            if (rc == VELRI_RC_OK) {
                rc = emit_split_from_matches(text, len, &matches, VELRI_SPLIT_REMOVED, true, &out);
            }
            break;

        case VELRI_PT_WHITESPACE_SPLIT:
            rc = apply_whitespace_split_span(text, len, &out);
            break;

        case VELRI_PT_PUNCTUATION:
            rc = apply_punctuation_span(pt->u.punctuation.behavior, text, len, &matches, &out);
            break;

        case VELRI_PT_UNICODE_SCRIPTS:
            rc = apply_unicode_scripts_span(text, len, &out);
            break;

        case VELRI_PT_CHAR_DELIM_SPLIT:
            rc = find_literal_matches(pt->u.char_delim.delimiter_utf8,
                                      pt->u.char_delim.delimiter_len, text, len, &matches);
            if (rc == VELRI_RC_OK) {
                rc = emit_split_from_matches(text, len, &matches, VELRI_SPLIT_REMOVED, false, &out);
            }
            break;

        case VELRI_PT_FIXED_LENGTH:
            rc = apply_fixed_length_span(pt->u.fixed_length.length, text, len, &out);
            break;

        case VELRI_PT_SEQUENCE:
        default:
            rc = VELRI_RC_ERR_INVALID;
            break;
        }
        if (rc != VELRI_RC_OK) break;
        if (sp->not_at_start || i > 0U) {
            for (size_t k = out_before; k < out.len; ++k) {
                out.items[k].not_at_start = true;
            }
        } else if (out.len > out_before + 1U) {
            for (size_t k = out_before + 1U; k < out.len; ++k) {
                out.items[k].not_at_start = true;
            }
        }
        if (sp->disallow_special) {
            for (size_t k = out_before; k < out.len; ++k) {
                out.items[k].disallow_special = true;
            }
        }
    }

    velri_tok_buf_free(&scratch_b);
    velri_tok_buf_free(&scratch_a);
    velri_tok_matches_free(&matches);
    if (rc == VELRI_RC_OK) {
        velri_tok_spans_swap(spans, &out);
    }
    velri_tok_spans_free(&out);
    return rc;
}
