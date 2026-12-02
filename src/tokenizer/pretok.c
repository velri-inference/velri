#include "tokenizer/tokenizer_internal.h"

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

size_t velri_tok_utf8_encode_cp(uint32_t cp, char out[4]) {
    if (cp <= 0x7FU) {
        out[0] = (char)cp;
        return 1U;
    }
    if (cp <= 0x7FFU) {
        out[0] = (char)(0xC0U | (cp >> 6U));
        out[1] = (char)(0x80U | (cp & 0x3FU));
        return 2U;
    }
    if (cp <= 0xFFFFU) {
        out[0] = (char)(0xE0U | (cp >> 12U));
        out[1] = (char)(0x80U | ((cp >> 6U) & 0x3FU));
        out[2] = (char)(0x80U | (cp & 0x3FU));
        return 3U;
    }
    out[0] = (char)(0xF0U | (cp >> 18U));
    out[1] = (char)(0x80U | ((cp >> 12U) & 0x3FU));
    out[2] = (char)(0x80U | ((cp >> 6U) & 0x3FU));
    out[3] = (char)(0x80U | (cp & 0x3FU));
    return 4U;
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

static bool is_cp_space(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f' ||
           cp == 0x00A0U || cp == 0x1680U || (cp >= 0x2000U && cp <= 0x200AU) ||
           cp == 0x2028U || cp == 0x2029U || cp == 0x202FU || cp == 0x205FU || cp == 0x3000U;
}

static bool is_cp_digit(uint32_t cp) {
    if (cp >= '0' && cp <= '9') return true;
    if (cp < 0x0660U) return false;
    return (cp >= 0x0660U && cp <= 0x0669U) || /* Arabic-Indic */
           (cp >= 0x06F0U && cp <= 0x06F9U) || /* Extended Arabic-Indic */
           (cp >= 0x0966U && cp <= 0x096FU) || /* Devanagari */
           (cp >= 0x09E6U && cp <= 0x09EFU) || /* Bengali */
           (cp >= 0x0A66U && cp <= 0x0A6FU) || /* Gurmukhi */
           (cp >= 0x0AE6U && cp <= 0x0AEFU) || /* Gujarati */
           (cp >= 0x0B66U && cp <= 0x0B6FU) || /* Oriya */
           (cp >= 0x0BE6U && cp <= 0x0BEFU) || /* Tamil */
           (cp >= 0x0C66U && cp <= 0x0C6FU) || /* Telugu */
           (cp >= 0x0CE6U && cp <= 0x0CEFU) || /* Kannada */
           (cp >= 0x0D66U && cp <= 0x0D6FU) || /* Malayalam */
           (cp >= 0x0E50U && cp <= 0x0E59U) || /* Thai */
           (cp >= 0x0ED0U && cp <= 0x0ED9U) || /* Lao */
           (cp >= 0x0F20U && cp <= 0x0F29U) || /* Tibetan */
           (cp >= 0x1040U && cp <= 0x1049U) || /* Myanmar */
           (cp >= 0xFF10U && cp <= 0xFF19U);   /* Fullwidth digits */
}

static bool is_cp_letter(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if (cp < 0x80U || is_cp_digit(cp)) return false;
    if (cp >= 0x00C0U && cp <= 0x02FFU) return cp != 0x00D7U && cp != 0x00F7U; /* Latin + Ext */
    if (cp >= 0x0370U && cp <= 0x052FU) return true; /* Greek, Cyrillic, Armenian */
    if (cp >= 0x0531U && cp <= 0x0587U) return true; /* Armenian letters */
    if (cp >= 0x0590U && cp <= 0x06FFU) return cp != 0x060CU && cp != 0x061BU && cp != 0x061FU;
    if (cp >= 0x0900U && cp <= 0x137FU) {
        /* Exclude common Indic/Thai/Tibetan punctuation (danda, currency, section marks). */
        if (cp == 0x0964U || cp == 0x0965U || cp == 0x0E3FU || cp == 0x0E4FU ||
            cp == 0x0E5AU || cp == 0x0E5BU || (cp >= 0x0F04U && cp <= 0x0F12U)) {
            return false;
        }
        return true;
    }
    if (cp >= 0x1E00U && cp <= 0x1FFFU) return true; /* Latin Ext Additional / Greek Ext */
    if (cp >= 0x2C60U && cp <= 0x2C7FU) return true; /* Latin Ext-C */
    if (cp >= 0x2DE0U && cp <= 0x2DFFU) return true; /* Cyrillic Ext-A */
    if (cp >= 0x3040U && cp <= 0x30FFU) return cp != 0x30FBU; /* Hiragana & Katakana */
    if (cp >= 0x3400U && cp <= 0x9FFFU) return true; /* CJK Unified Ideographs */
    if (cp >= 0xA640U && cp <= 0xA69FU) return true; /* Cyrillic Ext-B */
    if (cp >= 0xA720U && cp <= 0xA7FFU) return true; /* Latin Ext-D */
    if (cp >= 0xAC00U && cp <= 0xD7AFU) return true; /* Hangul Syllables */
    if (cp >= 0xF900U && cp <= 0xFAFFU) return true; /* CJK Compatibility Ideographs */
    if ((cp >= 0xFF21U && cp <= 0xFF3AU) || (cp >= 0xFF41U && cp <= 0xFF5AU)) return true; /* Fullwidth Latin */
    if (cp >= 0xFF66U && cp <= 0xFF9FU) return true; /* Halfwidth Katakana */
    if (cp >= 0x20000U && cp <= 0x2FA1FU) return true; /* CJK Ext-B..F + Compat Supp */
    return false;
}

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

static velri_rc split_gpt2_regex(const char *text, size_t len, velri_pretok_emit_fn emit,
                                 void *user) {
    /* 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+ */
    size_t pos = 0U;
    while (pos < len) {
        size_t rem = len - pos;
        const char *p = text + pos;

        size_t clen = match_contraction(p, rem, false);
        if (clen > 0U) {
            velri_rc rc = emit(p, clen, user);
            if (rc != VELRI_RC_OK) return rc;
            pos += clen;
            continue;
        }

        uint32_t cp0 = 0U;
        size_t step0 = 0U;
        peek_cp(p, rem, &cp0, &step0);

        /* Optional leading space followed by \p{L}+, \p{N}+, or [^\s\p{L}\p{N}]+ */
        if (cp0 == ' ' && rem > 1U) {
            uint32_t cp1 = 0U;
            size_t step1 = 0U;
            peek_cp(p + 1U, rem - 1U, &cp1, &step1);
            if (is_cp_letter(cp1)) {
                size_t end = 1U + step1;
                while (end < rem) {
                    uint32_t c = 0U;
                    size_t st = 0U;
                    peek_cp(p + end, rem - end, &c, &st);
                    if (!is_cp_letter(c)) break;
                    end += st;
                }
                velri_rc rc = emit(p, end, user);
                if (rc != VELRI_RC_OK) return rc;
                pos += end;
                continue;
            }
            if (is_cp_digit(cp1)) {
                size_t end = 1U + step1;
                while (end < rem) {
                    uint32_t c = 0U;
                    size_t st = 0U;
                    peek_cp(p + end, rem - end, &c, &st);
                    if (!is_cp_digit(c)) break;
                    end += st;
                }
                velri_rc rc = emit(p, end, user);
                if (rc != VELRI_RC_OK) return rc;
                pos += end;
                continue;
            }
            if (!is_cp_space(cp1)) {
                size_t end = 1U + step1;
                while (end < rem) {
                    uint32_t c = 0U;
                    size_t st = 0U;
                    peek_cp(p + end, rem - end, &c, &st);
                    if (is_cp_space(c) || is_cp_letter(c) || is_cp_digit(c)) break;
                    end += st;
                }
                velri_rc rc = emit(p, end, user);
                if (rc != VELRI_RC_OK) return rc;
                pos += end;
                continue;
            }
        }

        if (is_cp_letter(cp0)) {
            size_t end = step0;
            while (end < rem) {
                uint32_t c = 0U;
                size_t st = 0U;
                peek_cp(p + end, rem - end, &c, &st);
                if (!is_cp_letter(c)) break;
                end += st;
            }
            velri_rc rc = emit(p, end, user);
            if (rc != VELRI_RC_OK) return rc;
            pos += end;
            continue;
        }

        if (is_cp_digit(cp0)) {
            size_t end = step0;
            while (end < rem) {
                uint32_t c = 0U;
                size_t st = 0U;
                peek_cp(p + end, rem - end, &c, &st);
                if (!is_cp_digit(c)) break;
                end += st;
            }
            velri_rc rc = emit(p, end, user);
            if (rc != VELRI_RC_OK) return rc;
            pos += end;
            continue;
        }

        if (!is_cp_space(cp0)) {
            size_t end = step0;
            while (end < rem) {
                uint32_t c = 0U;
                size_t st = 0U;
                peek_cp(p + end, rem - end, &c, &st);
                if (is_cp_space(c) || is_cp_letter(c) || is_cp_digit(c)) break;
                end += st;
            }
            velri_rc rc = emit(p, end, user);
            if (rc != VELRI_RC_OK) return rc;
            pos += end;
            continue;
        }

        /* Whitespace: \s+(?!\S)|\s+ — consume run, stopping 1 ws char before non-ws if len >= 2 */
        size_t ws_end = step0;
        size_t prev_ws_end = 0U;
        while (ws_end < rem) {
            uint32_t c = 0U;
            size_t st = 0U;
            peek_cp(p + ws_end, rem - ws_end, &c, &st);
            if (!is_cp_space(c)) break;
            prev_ws_end = ws_end;
            ws_end += st;
        }
        size_t emit_len = (ws_end < rem && prev_ws_end > 0U) ? prev_ws_end : ws_end;
        velri_rc rc = emit(p, emit_len, user);
        if (rc != VELRI_RC_OK) return rc;
        pos += emit_len;
    }
    return VELRI_RC_OK;
}

static bool is_cp_upper(uint32_t cp) {
    if (cp >= 'A' && cp <= 'Z') return true;
    if (cp >= 0x00C0U && cp <= 0x00DEU && cp != 0x00D7U) return true;
    if (cp >= 0x0391U && cp <= 0x03ABU && cp != 0x03A2U) return true;
    if (cp >= 0x0400U && cp <= 0x042FU) return true;
    return false;
}

static bool is_cp_lower(uint32_t cp) {
    if (cp >= 'a' && cp <= 'z') return true;
    if (cp >= 0x00DFU && cp <= 0x00FFU && cp != 0x00F7U) return true;
    if (cp >= 0x03B1U && cp <= 0x03CBU) return true;
    if (cp >= 0x0430U && cp <= 0x045FU) return true;
    return false;
}

static velri_rc split_llama3_like_regex(const char *text, size_t len, int max_digits,
                                        velri_pretok_emit_fn emit, void *user) {
    /* Llama3: max_digits=3 (\p{N}{1,3}); Qwen2/Qwen3/DeepSeek: max_digits=1 (\p{N}). */
    size_t pos = 0U;
    while (pos < len) {
        size_t rem = len - pos;
        const char *p = text + pos;

        size_t clen = match_contraction(p, rem, true);
        if (clen > 0U) {
            velri_rc rc = emit(p, clen, user);
            if (rc != VELRI_RC_OK) return rc;
            pos += clen;
            continue;
        }

        uint32_t cp0 = 0U;
        size_t step0 = 0U;
        peek_cp(p, rem, &cp0, &step0);

        /* [^\r\n\p{L}\p{N}]?\p{L}+ */
        if (is_cp_letter(cp0)) {
            size_t end = step0;
            while (end < rem) {
                uint32_t c = 0U;
                size_t st = 0U;
                peek_cp(p + end, rem - end, &c, &st);
                if (!is_cp_letter(c)) break;
                end += st;
            }
            velri_rc rc = emit(p, end, user);
            if (rc != VELRI_RC_OK) return rc;
            pos += end;
            continue;
        }
        if (cp0 != '\r' && cp0 != '\n' && !is_cp_digit(cp0) && rem > step0) {
            uint32_t cp1 = 0U;
            size_t step1 = 0U;
            peek_cp(p + step0, rem - step0, &cp1, &step1);
            if (is_cp_letter(cp1)) {
                size_t end = step0 + step1;
                while (end < rem) {
                    uint32_t c = 0U;
                    size_t st = 0U;
                    peek_cp(p + end, rem - end, &c, &st);
                    if (!is_cp_letter(c)) break;
                    end += st;
                }
                velri_rc rc = emit(p, end, user);
                if (rc != VELRI_RC_OK) return rc;
                pos += end;
                continue;
            }
        }

        /* \p{N}{1,max_digits} */
        if (is_cp_digit(cp0)) {
            size_t end = step0;
            for (int k = 1; k < max_digits && end < rem; ++k) {
                uint32_t c = 0U;
                size_t st = 0U;
                peek_cp(p + end, rem - end, &c, &st);
                if (!is_cp_digit(c)) break;
                end += st;
            }
            velri_rc rc = emit(p, end, user);
            if (rc != VELRI_RC_OK) return rc;
            pos += end;
            continue;
        }

        /*  ?[^\s\p{L}\p{N}]+[\r\n]* */
        if (!is_cp_space(cp0) || (cp0 == ' ' && rem > 1U)) {
            size_t start_sym = 0U;
            uint32_t sym_cp = cp0;
            size_t sym_step = step0;
            if (cp0 == ' ') {
                start_sym = 1U;
                peek_cp(p + 1U, rem - 1U, &sym_cp, &sym_step);
            }
            if (!is_cp_space(sym_cp) && !is_cp_letter(sym_cp) && !is_cp_digit(sym_cp)) {
                size_t end = start_sym + sym_step;
                while (end < rem) {
                    uint32_t c = 0U;
                    size_t st = 0U;
                    peek_cp(p + end, rem - end, &c, &st);
                    if (is_cp_space(c) || is_cp_letter(c) || is_cp_digit(c)) break;
                    end += st;
                }
                while (end < rem && (p[end] == '\r' || p[end] == '\n')) {
                    end++;
                }
                velri_rc rc = emit(p, end, user);
                if (rc != VELRI_RC_OK) return rc;
                pos += end;
                continue;
            }
        }

        /* \s*[\r\n]+|\s+(?!\S)|\s+ */
        size_t ws_end = step0;
        size_t last_newline_end = (cp0 == '\r' || cp0 == '\n') ? step0 : 0U;
        size_t prev_ws_end = 0U;
        while (ws_end < rem) {
            uint32_t c = 0U;
            size_t st = 0U;
            peek_cp(p + ws_end, rem - ws_end, &c, &st);
            if (!is_cp_space(c)) break;
            prev_ws_end = ws_end;
            ws_end += st;
            if (c == '\r' || c == '\n') {
                last_newline_end = ws_end;
            }
        }
        size_t emit_len = 0U;
        if (last_newline_end > 0U) {
            emit_len = last_newline_end;
        } else if (ws_end < rem && prev_ws_end > 0U) {
            emit_len = prev_ws_end;
        } else {
            emit_len = ws_end;
        }
        velri_rc rc = emit(p, emit_len, user);
        if (rc != VELRI_RC_OK) return rc;
        pos += emit_len;
    }
    return VELRI_RC_OK;
}

static size_t match_o200k_word(const char *p, size_t rem, size_t start_off) {
    /* Match o200k case-aware letter runs:
     *   alt1: [upper/other]*[lower/other]+(?i:'s|...)?
     *   alt2: [upper/other]+[lower/other]*(?i:'s|...)? */
    size_t pos = start_off;
    size_t n_upper = 0U;
    while (pos < rem) {
        uint32_t c = 0U;
        size_t st = 0U;
        peek_cp(p + pos, rem - pos, &c, &st);
        if (!is_cp_letter(c) || is_cp_lower(c)) break;
        pos += st;
        n_upper++;
    }
    size_t n_lower = 0U;
    while (pos < rem) {
        uint32_t c = 0U;
        size_t st = 0U;
        peek_cp(p + pos, rem - pos, &c, &st);
        if (!is_cp_letter(c) || is_cp_upper(c)) break;
        pos += st;
        n_lower++;
    }
    if (n_upper == 0U && n_lower == 0U) {
        return 0U;
    }
    size_t clen = match_contraction(p + pos, rem - pos, true);
    pos += clen;
    return pos;
}

static velri_rc split_o200k_regex(const char *text, size_t len, velri_pretok_emit_fn emit,
                                  void *user) {
    size_t pos = 0U;
    while (pos < len) {
        size_t rem = len - pos;
        const char *p = text + pos;

        uint32_t cp0 = 0U;
        size_t step0 = 0U;
        peek_cp(p, rem, &cp0, &step0);

        if (is_cp_letter(cp0)) {
            size_t end = match_o200k_word(p, rem, 0U);
            if (end > 0U) {
                velri_rc rc = emit(p, end, user);
                if (rc != VELRI_RC_OK) return rc;
                pos += end;
                continue;
            }
        }
        if (cp0 != '\r' && cp0 != '\n' && !is_cp_digit(cp0) && rem > step0) {
            uint32_t cp1 = 0U;
            size_t step1 = 0U;
            peek_cp(p + step0, rem - step0, &cp1, &step1);
            if (is_cp_letter(cp1)) {
                size_t end = match_o200k_word(p, rem, step0);
                if (end > step0) {
                    velri_rc rc = emit(p, end, user);
                    if (rc != VELRI_RC_OK) return rc;
                    pos += end;
                    continue;
                }
            }
        }

        if (is_cp_digit(cp0)) {
            size_t end = step0;
            for (int k = 1; k < 3 && end < rem; ++k) {
                uint32_t c = 0U;
                size_t st = 0U;
                peek_cp(p + end, rem - end, &c, &st);
                if (!is_cp_digit(c)) break;
                end += st;
            }
            velri_rc rc = emit(p, end, user);
            if (rc != VELRI_RC_OK) return rc;
            pos += end;
            continue;
        }

        if (!is_cp_space(cp0) || (cp0 == ' ' && rem > 1U)) {
            size_t start_sym = 0U;
            uint32_t sym_cp = cp0;
            size_t sym_step = step0;
            if (cp0 == ' ') {
                start_sym = 1U;
                peek_cp(p + 1U, rem - 1U, &sym_cp, &sym_step);
            }
            if (!is_cp_space(sym_cp) && !is_cp_letter(sym_cp) && !is_cp_digit(sym_cp)) {
                size_t end = start_sym + sym_step;
                while (end < rem) {
                    uint32_t c = 0U;
                    size_t st = 0U;
                    peek_cp(p + end, rem - end, &c, &st);
                    if (is_cp_space(c) || is_cp_letter(c) || is_cp_digit(c)) break;
                    end += st;
                }
                while (end < rem && (p[end] == '\r' || p[end] == '\n')) {
                    end++;
                }
                velri_rc rc = emit(p, end, user);
                if (rc != VELRI_RC_OK) return rc;
                pos += end;
                continue;
            }
        }

        size_t ws_end = step0;
        size_t last_newline_end = (cp0 == '\r' || cp0 == '\n') ? step0 : 0U;
        size_t prev_ws_end = 0U;
        while (ws_end < rem) {
            uint32_t c = 0U;
            size_t st = 0U;
            peek_cp(p + ws_end, rem - ws_end, &c, &st);
            if (!is_cp_space(c)) break;
            prev_ws_end = ws_end;
            ws_end += st;
            if (c == '\r' || c == '\n') last_newline_end = ws_end;
        }
        size_t emit_len = (last_newline_end > 0U)
                              ? last_newline_end
                              : ((ws_end < rem && prev_ws_end > 0U) ? prev_ws_end : ws_end);
        velri_rc rc = emit(p, emit_len, user);
        if (rc != VELRI_RC_OK) return rc;
        pos += emit_len;
    }
    return VELRI_RC_OK;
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

velri_rc velri_pretok_split(velri_pretok_mode mode, bool individual_digits, const char *text,
                            size_t len, velri_pretok_emit_fn emit, void *user) {
    if (!emit || (len > 0U && !text)) {
        return VELRI_RC_ERR_INVALID;
    }
    if (len == 0U) {
        return VELRI_RC_OK;
    }
    digit_split_ctx dctx = {.emit = emit, .user = user};
    velri_pretok_emit_fn eff_emit = individual_digits ? emit_split_digits : emit;
    void *eff_user = individual_digits ? (void *)&dctx : user;
    switch (mode) {
    case VELRI_PRETOK_GPT2:
        return split_gpt2_regex(text, len, eff_emit, eff_user);
    case VELRI_PRETOK_LLAMA3:
        return split_llama3_like_regex(text, len, 3, eff_emit, eff_user);
    case VELRI_PRETOK_QWEN2:
    case VELRI_PRETOK_DEEPSEEK:
        return split_llama3_like_regex(text, len, 1, eff_emit, eff_user);
    case VELRI_PRETOK_O200K:
        return split_o200k_regex(text, len, eff_emit, eff_user);
    case VELRI_PRETOK_METASPACE:
    case VELRI_PRETOK_NONE:
    default:
        return eff_emit(text, len, eff_user);
    }
}
