#include "tokenizer/tok_pipe.h"

#include <string.h>

/* Test/fuzzer switch: when true, always bypass fastpaths and use Oniguruma. */
bool velri_tok_force_onig_regex = false;

static const char k_pat_gpt2[] =
    "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+";

static const char k_pat_llama3[] =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}|"
    " ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

static const char k_pat_qwen2[] =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}|"
    " ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

static const char k_pat_o200k[] =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*"
    "[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+"
    "[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    "\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

velri_tok_fastpath_id velri_tok_fastpath_lookup(const char *pattern, size_t pattern_len) {
    if (!pattern) return VELRI_FASTPATH_NONE;
    if (pattern_len == sizeof(k_pat_gpt2) - 1U && memcmp(pattern, k_pat_gpt2, pattern_len) == 0) {
        return VELRI_FASTPATH_GPT2;
    }
    if (pattern_len == sizeof(k_pat_llama3) - 1U &&
        memcmp(pattern, k_pat_llama3, pattern_len) == 0) {
        return VELRI_FASTPATH_LLAMA3;
    }
    if (pattern_len == sizeof(k_pat_qwen2) - 1U && memcmp(pattern, k_pat_qwen2, pattern_len) == 0) {
        return VELRI_FASTPATH_QWEN2;
    }
    if (pattern_len == sizeof(k_pat_o200k) - 1U && memcmp(pattern, k_pat_o200k, pattern_len) == 0) {
        return VELRI_FASTPATH_O200K;
    }
    return VELRI_FASTPATH_NONE;
}

static inline bool is_ascii_only(const char *s, size_t len) {
    for (size_t i = 0U; i < len; ++i) {
        if (((uint8_t)s[i] & 0x80U) != 0U) {
            return false;
        }
    }
    return true;
}

static inline bool is_ascii_space(uint8_t b) {
    return b == ' ' || (b >= '\t' && b <= '\r');
}

static inline bool is_ascii_upper(uint8_t b) {
    return b >= 'A' && b <= 'Z';
}

static inline bool is_ascii_lower(uint8_t b) {
    return b >= 'a' && b <= 'z';
}

static inline bool is_ascii_letter(uint8_t b) {
    return is_ascii_upper(b) || is_ascii_lower(b);
}

static inline bool is_ascii_digit(uint8_t b) {
    return b >= '0' && b <= '9';
}

static inline bool is_ascii_symbol(uint8_t b) {
    return !is_ascii_space(b) && !is_ascii_letter(b) && !is_ascii_digit(b);
}

static size_t match_ascii_contraction(const char *s, size_t rem, bool case_insensitive) {
    if (rem < 2U || s[0] != '\'') return 0U;
    uint8_t c1 = (uint8_t)s[1];
    uint8_t lc1 = (case_insensitive && is_ascii_upper(c1)) ? (uint8_t)(c1 + 32U) : c1;
    if (rem >= 3U) {
        uint8_t c2 = (uint8_t)s[2];
        uint8_t lc2 = (case_insensitive && is_ascii_upper(c2)) ? (uint8_t)(c2 + 32U) : c2;
        if ((lc1 == 'r' && lc2 == 'e') || (lc1 == 'v' && lc2 == 'e') ||
            (lc1 == 'l' && lc2 == 'l')) {
            return 3U;
        }
    }
    if (lc1 == 's' || lc1 == 't' || lc1 == 'm' || lc1 == 'd') {
        return 2U;
    }
    return 0U;
}

static size_t scan_ascii_ws(const char *p, size_t rem, bool split_newlines) {
    size_t ws_end = 1U;
    size_t last_nl = (split_newlines && (p[0] == '\r' || p[0] == '\n')) ? 1U : 0U;
    size_t prev_ws = 0U;
    while (ws_end < rem && is_ascii_space((uint8_t)p[ws_end])) {
        prev_ws = ws_end;
        ws_end++;
        if (split_newlines && (p[ws_end - 1U] == '\r' || p[ws_end - 1U] == '\n')) {
            last_nl = ws_end;
        }
    }
    if (last_nl > 0U) return last_nl;
    return (ws_end < rem && prev_ws > 0U) ? prev_ws : ws_end;
}

static velri_rc fastpath_gpt2_ascii(const char *text, size_t len, velri_tok_matches *out) {
    size_t pos = 0U;
    while (pos < len) {
        size_t rem = len - pos;
        const char *p = text + pos;
        size_t mlen = match_ascii_contraction(p, rem, false);
        if (mlen == 0U) {
            uint8_t b0 = (uint8_t)p[0];
            size_t off = 0U;
            uint8_t b = b0;
            if (b0 == ' ' && rem > 1U && !is_ascii_space((uint8_t)p[1])) {
                off = 1U;
                b = (uint8_t)p[1];
            }
            if (is_ascii_letter(b)) {
                size_t end = off + 1U;
                while (end < rem && is_ascii_letter((uint8_t)p[end])) end++;
                mlen = end;
            } else if (is_ascii_digit(b)) {
                size_t end = off + 1U;
                while (end < rem && is_ascii_digit((uint8_t)p[end])) end++;
                mlen = end;
            } else if (!is_ascii_space(b)) {
                size_t end = off + 1U;
                while (end < rem && is_ascii_symbol((uint8_t)p[end])) end++;
                mlen = end;
            } else {
                mlen = scan_ascii_ws(p, rem, false);
            }
        }
        velri_rc rc = velri_tok_matches_push(out, pos, pos + mlen);
        if (rc != VELRI_RC_OK) return rc;
        pos += mlen;
    }
    return VELRI_RC_OK;
}

static size_t match_o200k_word_ascii(const char *p, size_t rem, size_t start_off) {
    size_t pos = start_off;
    size_t n_upper = 0U;
    while (pos < rem && is_ascii_upper((uint8_t)p[pos])) {
        pos++;
        n_upper++;
    }
    size_t n_lower = 0U;
    while (pos < rem && is_ascii_lower((uint8_t)p[pos])) {
        pos++;
        n_lower++;
    }
    if (n_upper == 0U && n_lower == 0U) return 0U;
    return pos + match_ascii_contraction(p + pos, rem - pos, true);
}

static velri_rc fastpath_modern_ascii(const char *text, size_t len, int max_digits,
                                      bool case_aware_words, bool sym_trailing_slash,
                                      velri_tok_matches *out) {
    size_t pos = 0U;
    while (pos < len) {
        size_t rem = len - pos;
        const char *p = text + pos;
        size_t mlen = case_aware_words ? 0U : match_ascii_contraction(p, rem, true);

        if (mlen == 0U) {
            uint8_t b0 = (uint8_t)p[0];
            if (is_ascii_letter(b0)) {
                if (case_aware_words) {
                    mlen = match_o200k_word_ascii(p, rem, 0U);
                } else {
                    size_t end = 1U;
                    while (end < rem && is_ascii_letter((uint8_t)p[end])) end++;
                    mlen = end;
                }
            } else if (b0 != '\r' && b0 != '\n' && !is_ascii_digit(b0) && rem > 1U &&
                       is_ascii_letter((uint8_t)p[1])) {
                if (case_aware_words) {
                    mlen = match_o200k_word_ascii(p, rem, 1U);
                } else {
                    size_t end = 2U;
                    while (end < rem && is_ascii_letter((uint8_t)p[end])) end++;
                    mlen = end;
                }
            }

            if (mlen == 0U && is_ascii_digit(b0)) {
                size_t end = 1U;
                int count = 1;
                while (end < rem && count < max_digits && is_ascii_digit((uint8_t)p[end])) {
                    end++;
                    count++;
                }
                mlen = end;
            }

            if (mlen == 0U && (!is_ascii_space(b0) || (b0 == ' ' && rem > 1U))) {
                size_t start_sym = (b0 == ' ') ? 1U : 0U;
                uint8_t sym_b = (uint8_t)p[start_sym];
                if (is_ascii_symbol(sym_b)) {
                    size_t end = start_sym + 1U;
                    while (end < rem && is_ascii_symbol((uint8_t)p[end])) end++;
                    while (end < rem && (p[end] == '\r' || p[end] == '\n' ||
                                         (sym_trailing_slash && p[end] == '/'))) {
                        end++;
                    }
                    mlen = end;
                }
            }

            if (mlen == 0U) {
                mlen = scan_ascii_ws(p, rem, true);
            }
        }

        velri_rc rc = velri_tok_matches_push(out, pos, pos + mlen);
        if (rc != VELRI_RC_OK) return rc;
        pos += mlen;
    }
    return VELRI_RC_OK;
}

bool velri_tok_fastpath_find_matches(velri_tok_fastpath_id id, const char *text, size_t len,
                                     velri_tok_matches *out, velri_rc *out_rc) {
    if (velri_tok_force_onig_regex || id == VELRI_FASTPATH_NONE || !out || !out_rc) {
        return false;
    }
    if (len == 0U) {
        *out_rc = VELRI_RC_OK;
        return true;
    }
    /* Restrict fastpath strictly to pure-ASCII spans so non-ASCII Unicode properties
     * and Unicode case-folding (e.g. U+017F long-s under (?i:...)) always delegate
     * to Oniguruma for guaranteed 0-mismatch equivalence. */
    if (!is_ascii_only(text, len)) {
        return false;
    }

    switch (id) {
    case VELRI_FASTPATH_GPT2:
        *out_rc = fastpath_gpt2_ascii(text, len, out);
        return true;
    case VELRI_FASTPATH_LLAMA3:
        *out_rc = fastpath_modern_ascii(text, len, 3, false, false, out);
        return true;
    case VELRI_FASTPATH_QWEN2:
        *out_rc = fastpath_modern_ascii(text, len, 1, false, false, out);
        return true;
    case VELRI_FASTPATH_O200K:
        *out_rc = fastpath_modern_ascii(text, len, 3, true, true, out);
        return true;
    case VELRI_FASTPATH_NONE:
    default:
        return false;
    }
}
