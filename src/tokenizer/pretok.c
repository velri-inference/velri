#include "tokenizer/tokenizer_internal.h"
#include "tokenizer/unicode_tables.h"

#include <string.h>

size_t velri_tok_utf8_char_len(uint8_t b) {
    if ((b & 0x80U) == 0U) return 1U;
    if ((b & 0xE0U) == 0xC0U) return 2U;
    if ((b & 0xF0U) == 0xE0U) return 3U;
    if ((b & 0xF8U) == 0xF0U) return 4U;
    return 1U;
}

bool velri_tok_utf8_decode_cp(const char *s, size_t len, uint32_t *out_cp, size_t *out_step) {
    if (!s || len == 0U) {
        return false;
    }
    const unsigned char *u = (const unsigned char *)s;
    uint8_t b0 = u[0];
    if (b0 < 0x80U) {
        *out_cp = b0;
        *out_step = 1U;
        return true;
    }
    if ((b0 & 0xE0U) == 0xC0U && len >= 2U && (u[1] & 0xC0U) == 0x80U) {
        uint32_t cp = ((uint32_t)(b0 & 0x1FU) << 6U) | (uint32_t)(u[1] & 0x3FU);
        if (cp >= 0x80U) {
            *out_cp = cp;
            *out_step = 2U;
            return true;
        }
    } else if ((b0 & 0xF0U) == 0xE0U && len >= 3U && (u[1] & 0xC0U) == 0x80U &&
               (u[2] & 0xC0U) == 0x80U) {
        uint32_t cp = ((uint32_t)(b0 & 0x0FU) << 12U) | ((uint32_t)(u[1] & 0x3FU) << 6U) |
                      (uint32_t)(u[2] & 0x3FU);
        if (cp >= 0x800U && (cp < 0xD800U || cp > 0xDFFFU)) {
            *out_cp = cp;
            *out_step = 3U;
            return true;
        }
    } else if ((b0 & 0xF8U) == 0xF0U && len >= 4U && (u[1] & 0xC0U) == 0x80U &&
               (u[2] & 0xC0U) == 0x80U && (u[3] & 0xC0U) == 0x80U) {
        uint32_t cp = ((uint32_t)(b0 & 0x07U) << 18U) | ((uint32_t)(u[1] & 0x3FU) << 12U) |
                      ((uint32_t)(u[2] & 0x3FU) << 6U) | (uint32_t)(u[3] & 0x3FU);
        if (cp >= 0x10000U && cp <= 0x10FFFFU) {
            *out_cp = cp;
            *out_step = 4U;
            return true;
        }
    }
    *out_cp = 0xFFFD0000U | (uint32_t)b0; /* Raw invalid byte sentinel */
    *out_step = 1U;
    return false;
}

/* OpenAI GPT-2 `bytes_to_unicode()` injective mapping for all 256 byte values. */
static uint32_t byte_to_unicode_cp(uint8_t b) {
    if ((b >= 33U && b <= 126U) || (b >= 161U && b <= 172U) || b >= 174U) {
        return (uint32_t)b;
    }
    if (b <= 32U) {
        return 256U + (uint32_t)b;
    }
    if (b <= 160U) {
        return 289U + (uint32_t)(b - 127U);
    }
    return 323U; /* b == 173 */
}

void velri_tok_byte_to_utf8(uint8_t b, char out[2], size_t *out_len) {
    uint32_t cp = byte_to_unicode_cp(b);
    if (cp <= 0x7FU) {
        out[0] = (char)cp;
        *out_len = 1U;
    } else {
        out[0] = (char)(0xC0U | (cp >> 6U));
        out[1] = (char)(0x80U | (cp & 0x3FU));
        *out_len = 2U;
    }
}

bool velri_tok_utf8_to_byte(const char *s, size_t len, size_t *consumed, uint8_t *out_byte) {
    uint32_t cp = 0U;
    size_t step = 0U;
    if (!velri_tok_utf8_decode_cp(s, len, &cp, &step)) {
        return false;
    }
    *consumed = step;
    if (cp <= 255U) {
        if ((cp >= 33U && cp <= 126U) || (cp >= 161U && cp <= 172U) || cp >= 174U) {
            *out_byte = (uint8_t)cp;
            return true;
        }
        return false;
    }
    if (cp <= 288U) {
        *out_byte = (uint8_t)(cp - 256U);
        return true;
    }
    if (cp <= 322U) {
        *out_byte = (uint8_t)(127U + (cp - 289U));
        return true;
    }
    if (cp == 323U) {
        *out_byte = 173U;
        return true;
    }
    return false;
}

/* Exact Unicode classes (generated tables, see tools/gen_unicode_tables.py). */
static inline uint32_t cp_category_bit(uint32_t cp) { return 1U << velri_unicode_category(cp); }

static bool is_cp_space(uint32_t cp) { return velri_unicode_is_space(cp); }

static bool is_cp_digit(uint32_t cp) { return (cp_category_bit(cp) & VELRI_UCM_N) != 0U; }

static bool is_cp_letter(uint32_t cp) { return (cp_category_bit(cp) & VELRI_UCM_L) != 0U; }

static size_t match_contraction(const char *s, size_t rem, bool case_insensitive) {
    if (rem < 2U || s[0] != '\'') return 0U;
    char c1 = s[1];
    char lc1 = (case_insensitive && c1 >= 'A' && c1 <= 'Z') ? (char)(c1 + 32) : c1;
    if (rem >= 3U) {
        char c2 = s[2];
        char lc2 = (case_insensitive && c2 >= 'A' && c2 <= 'Z') ? (char)(c2 + 32) : c2;
        if ((lc1 == 'r' && lc2 == 'e') || (lc1 == 'v' && lc2 == 'e') ||
            (lc1 == 'l' && lc2 == 'l')) {
            return 3U;
        }
    }
    if (lc1 == 's' || lc1 == 't' || lc1 == 'm' || lc1 == 'd') {
        return 2U;
    }
    /* `(?i:'s)` also matches U+017F LATIN SMALL LETTER LONG S, which case-folds to `s`. */
    if (case_insensitive && rem >= 3U && (uint8_t)c1 == 0xC5U && (uint8_t)s[2] == 0xBFU) {
        return 3U;
    }
    return 0U;
}

static void peek_cp(const char *s, size_t rem, uint32_t *out_cp, size_t *out_step) {
    if (rem == 0U) {
        *out_cp = 0U;
        *out_step = 0U;
        return;
    }
    (void)velri_tok_utf8_decode_cp(s, rem, out_cp, out_step);
}

/* [^\s\p{L}\p{N}] */
static bool is_cp_symbol(uint32_t cp) {
    return !is_cp_space(cp) && !is_cp_letter(cp) && !is_cp_digit(cp);
}

static size_t scan_cp_run(const char *p, size_t rem, size_t end, bool (*pred)(uint32_t),
                          int max_extra) {
    int count = 0;
    while (end < rem && (max_extra == 0 || count < max_extra)) {
        uint32_t c = 0U;
        size_t st = 0U;
        peek_cp(p + end, rem - end, &c, &st);
        if (!pred(c)) break;
        end += st;
        count++;
    }
    return end;
}

static size_t scan_ws_run(const char *p, size_t rem, uint32_t cp0, size_t step0,
                          bool split_newlines) {
    size_t ws_end = step0;
    size_t last_nl = (split_newlines && (cp0 == '\r' || cp0 == '\n')) ? step0 : 0U;
    size_t prev_ws = 0U;
    while (ws_end < rem) {
        uint32_t c = 0U;
        size_t st = 0U;
        peek_cp(p + ws_end, rem - ws_end, &c, &st);
        if (!is_cp_space(c)) break;
        prev_ws = ws_end;
        ws_end += st;
        if (split_newlines && (c == '\r' || c == '\n')) last_nl = ws_end;
    }
    if (last_nl > 0U) return last_nl;
    return (ws_end < rem && prev_ws > 0U) ? prev_ws : ws_end;
}

/* A regex Split step is a matcher: the length of the match starting exactly at `p`, 0 if none. */
typedef size_t (*pretok_match_fn)(const char *p, size_t rem);

static size_t match_gpt2(const char *p, size_t rem) {
    /* 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+ */
    size_t emit_len = match_contraction(p, rem, false);
    if (emit_len != 0U) {
        return emit_len;
    }
    uint32_t cp0 = 0U;
    size_t step0 = 0U;
    peek_cp(p, rem, &cp0, &step0);

    size_t off = 0U;
    uint32_t cp = cp0;
    size_t step = step0;
    if (cp0 == ' ' && rem > 1U) {
        uint32_t cp1 = 0U;
        size_t step1 = 0U;
        peek_cp(p + 1U, rem - 1U, &cp1, &step1);
        if (!is_cp_space(cp1)) {
            off = 1U;
            cp = cp1;
            step = step1;
        }
    }
    if (is_cp_letter(cp)) {
        return scan_cp_run(p, rem, off + step, is_cp_letter, 0);
    }
    if (is_cp_digit(cp)) {
        return scan_cp_run(p, rem, off + step, is_cp_digit, 0);
    }
    if (!is_cp_space(cp)) {
        return scan_cp_run(p, rem, off + step, is_cp_symbol, 0);
    }
    return scan_ws_run(p, rem, cp0, step0, false);
}

/* o200k word classes: the "upper" part is [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}], the "lower" part is
 * [\p{Ll}\p{Lm}\p{Lo}\p{M}]. Lm, Lo and M belong to both. */
enum {
    O200K_UPPER = (1U << VELRI_UC_Lu) | (1U << VELRI_UC_Lt) | (1U << VELRI_UC_Lm) |
                  (1U << VELRI_UC_Lo) | VELRI_UCM_M,
    O200K_LOWER = (1U << VELRI_UC_Ll) | (1U << VELRI_UC_Lm) | (1U << VELRI_UC_Lo) | VELRI_UCM_M
};

static bool is_cp_o200k_upper(uint32_t cp) { return (cp_category_bit(cp) & O200K_UPPER) != 0U; }

static bool is_cp_o200k_lower(uint32_t cp) { return (cp_category_bit(cp) & O200K_LOWER) != 0U; }

/* Matches `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|...)?` (lower_first)
 * or `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|...)?` at `off`, with the
 * backtracking semantics of the regex. Returns the end offset or 0 when there is no match. */
static size_t match_o200k_alt(const char *p, size_t rem, size_t off, bool lower_first) {
    size_t pos = off;
    size_t last_lowerable = SIZE_MAX; /* start of the last upper-run char that is also lower */
    while (pos < rem) {
        uint32_t c = 0U;
        size_t st = 0U;
        peek_cp(p + pos, rem - pos, &c, &st);
        if (!is_cp_o200k_upper(c)) break;
        if (is_cp_o200k_lower(c)) last_lowerable = pos;
        pos += st;
    }
    size_t end = 0U;
    if (lower_first) {
        /* Greedy upper run, then backtrack until a lower char follows it. */
        size_t k = SIZE_MAX;
        uint32_t c = 0U;
        size_t st = 0U;
        if (pos < rem) {
            peek_cp(p + pos, rem - pos, &c, &st);
            if (is_cp_o200k_lower(c)) k = pos;
        }
        if (k == SIZE_MAX) k = last_lowerable;
        if (k == SIZE_MAX) return 0U;
        end = scan_cp_run(p, rem, k, is_cp_o200k_lower, 0);
    } else {
        if (pos == off) return 0U;
        end = scan_cp_run(p, rem, pos, is_cp_o200k_lower, 0);
    }
    return end + match_contraction(p + end, rem - end, true);
}

/* `[^\r\n\p{L}\p{N}]?` + one of the two word alternatives; returns match length or 0. */
static size_t match_o200k_word(const char *p, size_t rem, uint32_t cp0, size_t step0) {
    bool prefix_ok = cp0 != '\r' && cp0 != '\n' && !is_cp_letter(cp0) && !is_cp_digit(cp0);
    for (int alt = 0; alt < 2; ++alt) {
        if (prefix_ok && rem > step0) {
            size_t end = match_o200k_alt(p, rem, step0, alt == 0);
            if (end > 0U) return end;
        }
        size_t end = match_o200k_alt(p, rem, 0U, alt == 0);
        if (end > 0U) return end;
    }
    return 0U;
}

static size_t match_modern(const char *p, size_t rem, int max_digits, bool case_aware_words) {
    /* Unified matcher for Llama3 (max_digits=3), Qwen2 (max_digits=1) and o200k
     * (max_digits=3, case_aware_words=true). */
    size_t emit_len = case_aware_words ? 0U : match_contraction(p, rem, true);

    if (emit_len == 0U) {
        uint32_t cp0 = 0U;
        size_t step0 = 0U;
        peek_cp(p, rem, &cp0, &step0);

        /* [^\r\n\p{L}\p{N}]?<letter-run> */
        if (case_aware_words) {
            emit_len = match_o200k_word(p, rem, cp0, step0);
        } else if (is_cp_letter(cp0)) {
            emit_len = scan_cp_run(p, rem, step0, is_cp_letter, 0);
        } else if (cp0 != '\r' && cp0 != '\n' && !is_cp_digit(cp0) && rem > step0) {
            uint32_t cp1 = 0U;
            size_t step1 = 0U;
            peek_cp(p + step0, rem - step0, &cp1, &step1);
            if (is_cp_letter(cp1)) {
                emit_len = scan_cp_run(p, rem, step0 + step1, is_cp_letter, 0);
            }
        }

        /* \p{N}{1,max_digits} */
        if (emit_len == 0U && is_cp_digit(cp0)) {
            emit_len = (max_digits > 1)
                           ? scan_cp_run(p, rem, step0, is_cp_digit, max_digits - 1)
                           : step0;
        }

        /*  ?[^\s\p{L}\p{N}]+[\r\n]* */
        if (emit_len == 0U && (!is_cp_space(cp0) || (cp0 == ' ' && rem > 1U))) {
            size_t start_sym = 0U;
            uint32_t sym_cp = cp0;
            size_t sym_step = step0;
            if (cp0 == ' ') {
                start_sym = 1U;
                peek_cp(p + 1U, rem - 1U, &sym_cp, &sym_step);
            }
            if (is_cp_symbol(sym_cp)) {
                size_t end = scan_cp_run(p, rem, start_sym + sym_step, is_cp_symbol, 0);
                /* o200k uses `[\r\n/]*`; cl100k/Llama3/Qwen2 use `[\r\n]*`. */
                while (end < rem &&
                       (p[end] == '\r' || p[end] == '\n' ||
                        (case_aware_words && p[end] == '/'))) {
                    end++;
                }
                emit_len = end;
            }
        }

        /* \s*[\r\n]+|\s+(?!\S)|\s+ */
        if (emit_len == 0U) {
            emit_len = scan_ws_run(p, rem, cp0, step0, true);
        }
    }
    return emit_len;
}

static size_t match_llama3(const char *p, size_t rem) { return match_modern(p, rem, 3, false); }
static size_t match_qwen2(const char *p, size_t rem) { return match_modern(p, rem, 1, false); }
static size_t match_o200k(const char *p, size_t rem) { return match_modern(p, rem, 3, true); }

static bool is_cp_ds_cjk(uint32_t cp) {
    return (cp >= 0x4E00U && cp <= 0x9FA5U) || (cp >= 0x3040U && cp <= 0x309FU) ||
           (cp >= 0x30A0U && cp <= 0x30FFU);
}

static bool is_cp_ascii_punct(uint32_t cp) {
    return (cp >= 0x21U && cp <= 0x2FU) || (cp >= 0x3AU && cp <= 0x40U) ||
           (cp >= 0x5BU && cp <= 0x60U) || (cp >= 0x7BU && cp <= 0x7EU);
}

static bool is_cp_ascii_letter(uint32_t cp) {
    return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
}

/* [\p{L}\p{M}] */
static bool is_cp_letter_or_mark(uint32_t cp) {
    return (cp_category_bit(cp) & (VELRI_UCM_L | VELRI_UCM_M)) != 0U;
}

/* [\p{P}\p{S}] */
static bool is_cp_punct_or_symbol(uint32_t cp) {
    return (cp_category_bit(cp) & (VELRI_UCM_P | VELRI_UCM_S)) != 0U;
}

/* [^\r\n\p{L}\p{P}\p{S}] */
static bool is_cp_ds_word_prefix(uint32_t cp) {
    return cp != '\r' && cp != '\n' &&
           (cp_category_bit(cp) & (VELRI_UCM_L | VELRI_UCM_P | VELRI_UCM_S)) == 0U;
}

/* Length of the DeepSeek stage-3 match at `p`, or 0 when no alternative matches there. */
static size_t match_deepseek_main(const char *p, size_t rem) {
    uint32_t cp0 = 0U;
    size_t step0 = 0U;
    peek_cp(p, rem, &cp0, &step0);

    /* Alt 1: [ASCII punct][A-Za-z]+ */
    if (is_cp_ascii_punct(cp0) && rem > step0) {
        uint32_t cp1 = 0U;
        size_t step1 = 0U;
        peek_cp(p + step0, rem - step0, &cp1, &step1);
        if (is_cp_ascii_letter(cp1)) {
            return scan_cp_run(p, rem, step0 + step1, is_cp_ascii_letter, 0);
        }
    }

    /* Alt 2: [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+ */
    if (is_cp_ds_word_prefix(cp0) && rem > step0) {
        uint32_t cp1 = 0U;
        size_t step1 = 0U;
        peek_cp(p + step0, rem - step0, &cp1, &step1);
        if (is_cp_letter_or_mark(cp1)) {
            return scan_cp_run(p, rem, step0 + step1, is_cp_letter_or_mark, 0);
        }
    }
    if (is_cp_letter_or_mark(cp0)) {
        return scan_cp_run(p, rem, step0, is_cp_letter_or_mark, 0);
    }

    /* Alt 3:  ?[\p{P}\p{S}]+[\r\n]* */
    {
        size_t start_sym = 0U;
        uint32_t sym_cp = cp0;
        size_t sym_step = step0;
        if (cp0 == ' ' && rem > 1U) {
            start_sym = 1U;
            peek_cp(p + 1U, rem - 1U, &sym_cp, &sym_step);
        }
        if (is_cp_punct_or_symbol(sym_cp)) {
            size_t end = scan_cp_run(p, rem, start_sym + sym_step, is_cp_punct_or_symbol, 0);
            while (end < rem && (p[end] == '\r' || p[end] == '\n')) end++;
            return end;
        }
    }

    /* Alt 4-6: \s*[\r\n]+|\s+(?!\S)|\s+ */
    if (is_cp_space(cp0)) {
        return scan_ws_run(p, rem, cp0, step0, true);
    }
    return 0U;
}

/* DeepSeek stage 1: Split(Regex="\p{N}{1,3}"). */
static size_t match_deepseek_digits(const char *p, size_t rem) {
    uint32_t cp = 0U;
    size_t step = 0U;
    peek_cp(p, rem, &cp, &step);
    return is_cp_digit(cp) ? scan_cp_run(p, rem, step, is_cp_digit, 2) : 0U;
}

/* DeepSeek stage 2: Split(Regex="[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+"). */
static size_t match_deepseek_cjk(const char *p, size_t rem) {
    uint32_t cp = 0U;
    size_t step = 0U;
    peek_cp(p, rem, &cp, &step);
    return is_cp_ds_cjk(cp) ? scan_cp_run(p, rem, step, is_cp_ds_cjk, 0) : 0U;
}

/* HF `Split` semantics. The matcher partitions the text into matches and the gaps between
 * them; `invert` swaps the two roles; the behavior then decides which pieces survive and how
 * neighbours merge (tokenizers: NormalizedString::split). */
typedef struct {
    const pretok_match_fn *steps;
    size_t num_steps;
    size_t step;
    velri_split_behavior behavior;
    bool invert;
    velri_pretok_emit_fn emit;
    void *user;
} pretok_chain;

typedef struct {
    const char *text;
    const pretok_chain *chain;
    bool has_open;
    bool open_flag;
    bool prev_flag;
    size_t open_start;
    size_t open_end;
} split_state;

static velri_rc split_flush(split_state *st) {
    if (!st->has_open) {
        return VELRI_RC_OK;
    }
    st->has_open = false;
    return st->chain->emit(st->text + st->open_start, st->open_end - st->open_start,
                           st->chain->user);
}

static void split_open(split_state *st, size_t start, size_t end, bool flag) {
    st->has_open = true;
    st->open_flag = flag;
    st->open_start = start;
    st->open_end = end;
}

/* `flag` is true for a segment HF treats as a match (after inversion). */
static velri_rc split_feed(split_state *st, size_t start, size_t end, bool is_match) {
    const pretok_chain *c = st->chain;
    bool flag = is_match != c->invert;
    velri_rc rc = VELRI_RC_OK;
    switch (c->behavior) {
    case VELRI_SPLIT_REMOVED:
        if (!flag) {
            rc = c->emit(st->text + start, end - start, c->user);
        }
        break;
    case VELRI_SPLIT_CONTIGUOUS:
        if (st->has_open && st->open_flag == flag) {
            st->open_end = end;
        } else {
            rc = split_flush(st);
            split_open(st, start, end, flag);
        }
        break;
    case VELRI_SPLIT_MERGED_WITH_PREVIOUS:
        if (flag && !st->prev_flag && st->has_open) {
            st->open_end = end;
        } else {
            rc = split_flush(st);
            split_open(st, start, end, flag);
        }
        break;
    case VELRI_SPLIT_MERGED_WITH_NEXT:
        if (st->has_open && st->open_flag && !flag) {
            st->open_end = end;
            rc = split_flush(st);
        } else {
            rc = split_flush(st);
            if (rc == VELRI_RC_OK) {
                if (flag) {
                    split_open(st, start, end, true);
                } else {
                    rc = c->emit(st->text + start, end - start, c->user);
                }
            }
        }
        break;
    case VELRI_SPLIT_ISOLATED:
    default:
        rc = c->emit(st->text + start, end - start, c->user);
        break;
    }
    st->prev_flag = flag;
    return rc;
}

static velri_rc chain_run(const pretok_chain *c, const char *text, size_t len);

static velri_rc chain_piece(const char *piece, size_t piece_len, void *user) {
    return chain_run((const pretok_chain *)user, piece, piece_len);
}

static velri_rc chain_run(const pretok_chain *c, const char *text, size_t len) {
    if (c->step == c->num_steps) {
        return c->emit(text, len, c->user);
    }
    pretok_chain inner = *c;
    inner.step = c->step + 1U;
    pretok_chain step = *c;
    step.emit = chain_piece;
    step.user = &inner;
    split_state st = {.text = text, .chain = &step};
    pretok_match_fn match = c->steps[c->step];
    size_t pos = 0U;
    size_t gap_start = 0U;
    while (pos < len) {
        size_t m = match(text + pos, len - pos);
        if (m == 0U) {
            uint32_t cp = 0U;
            size_t cp_step = 0U;
            peek_cp(text + pos, len - pos, &cp, &cp_step);
            pos += cp_step;
            continue;
        }
        velri_rc rc = VELRI_RC_OK;
        if (pos > gap_start) {
            rc = split_feed(&st, gap_start, pos, false);
        }
        if (rc == VELRI_RC_OK) {
            rc = split_feed(&st, pos, pos + m, true);
        }
        if (rc != VELRI_RC_OK) {
            return rc;
        }
        pos += m;
        gap_start = pos;
    }
    if (len > gap_start) {
        velri_rc rc = split_feed(&st, gap_start, len, false);
        if (rc != VELRI_RC_OK) {
            return rc;
        }
    }
    return split_flush(&st);
}

typedef struct {
    velri_pretok_emit_fn emit;
    void *user;
} digit_split_ctx;

static velri_rc emit_split_digits(const char *piece, size_t piece_len, void *user) {
    digit_split_ctx *dc = (digit_split_ctx *)user;
    size_t pos = 0U;
    size_t run_start = 0U;
    while (pos < piece_len) {
        uint32_t cp = 0U;
        size_t step = 0U;
        peek_cp(piece + pos, piece_len - pos, &cp, &step);
        if (is_cp_digit(cp)) {
            if (pos > run_start) {
                velri_rc rc = dc->emit(piece + run_start, pos - run_start, dc->user);
                if (rc != VELRI_RC_OK) return rc;
            }
            velri_rc rc = dc->emit(piece + pos, step, dc->user);
            if (rc != VELRI_RC_OK) return rc;
            pos += step;
            run_start = pos;
        } else {
            pos += step;
        }
    }
    if (piece_len > run_start) {
        return dc->emit(piece + run_start, piece_len - run_start, dc->user);
    }
    return VELRI_RC_OK;
}

velri_rc velri_pretok_split(const velri_pretok_config *cfg, const char *text, size_t len,
                            velri_pretok_emit_fn emit, void *user) {
    if (!cfg || !emit || (len > 0U && !text)) {
        return VELRI_RC_ERR_INVALID;
    }
    if (len == 0U) {
        return VELRI_RC_OK;
    }
    digit_split_ctx dctx = {.emit = emit, .user = user};
    velri_pretok_emit_fn eff_emit = cfg->individual_digits ? emit_split_digits : emit;
    void *eff_user = cfg->individual_digits ? (void *)&dctx : user;

    static const pretok_match_fn k_gpt2[] = {match_gpt2};
    static const pretok_match_fn k_llama3[] = {match_llama3};
    static const pretok_match_fn k_qwen2[] = {match_qwen2};
    static const pretok_match_fn k_o200k[] = {match_o200k};
    static const pretok_match_fn k_deepseek[] = {match_deepseek_digits, match_deepseek_cjk,
                                                 match_deepseek_main};
    pretok_chain chain = {
        .behavior = cfg->split_behavior,
        .invert = cfg->split_invert,
        .emit = eff_emit,
        .user = eff_user,
    };
    switch (cfg->mode) {
    case VELRI_PRETOK_GPT2:
        chain.steps = k_gpt2;
        chain.num_steps = sizeof(k_gpt2) / sizeof(k_gpt2[0]);
        break;
    case VELRI_PRETOK_LLAMA3:
        chain.steps = k_llama3;
        chain.num_steps = sizeof(k_llama3) / sizeof(k_llama3[0]);
        break;
    case VELRI_PRETOK_QWEN2:
        chain.steps = k_qwen2;
        chain.num_steps = sizeof(k_qwen2) / sizeof(k_qwen2[0]);
        break;
    case VELRI_PRETOK_O200K:
        chain.steps = k_o200k;
        chain.num_steps = sizeof(k_o200k) / sizeof(k_o200k[0]);
        break;
    case VELRI_PRETOK_DEEPSEEK:
        chain.steps = k_deepseek;
        chain.num_steps = sizeof(k_deepseek) / sizeof(k_deepseek[0]);
        break;
    case VELRI_PRETOK_METASPACE:
    case VELRI_PRETOK_NONE:
    default:
        return eff_emit(text, len, eff_user);
    }
    return chain_run(&chain, text, len);
}
