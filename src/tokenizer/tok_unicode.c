#include "tokenizer/tok_pipe.h"

#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <utf8proc.h>

/* ============================================================================
 * Growable Byte Buffer / Spans / Matches Helpers
 * ============================================================================ */

void velri_tok_buf_init(velri_tok_buf *b) {
    if (!b) return;
    b->data = nullptr;
    b->len = 0U;
    b->cap = 0U;
}

void velri_tok_buf_free(velri_tok_buf *b) {
    if (!b) return;
    free(b->data);
    b->data = nullptr;
    b->len = 0U;
    b->cap = 0U;
}

void velri_tok_buf_clear(velri_tok_buf *b) {
    if (!b) return;
    b->len = 0U;
}

velri_rc velri_tok_buf_reserve(velri_tok_buf *b, size_t extra) {
    if (!b) return VELRI_RC_ERR_INVALID;
    if (extra > SIZE_MAX - b->len - 1U) {
        return VELRI_RC_ERR_NOMEM;
    }
    size_t need = b->len + extra + 1U;
    if (need <= b->cap) {
        return VELRI_RC_OK;
    }
    size_t ncap = b->cap ? b->cap : 64U;
    while (ncap < need) {
        if (ncap > SIZE_MAX / 2U) {
            ncap = need;
            break;
        }
        ncap *= 2U;
    }
    char *p = (char *)realloc(b->data, ncap);
    if (!p) {
        return VELRI_RC_ERR_NOMEM;
    }
    b->data = p;
    b->cap = ncap;
    return VELRI_RC_OK;
}

velri_rc velri_tok_buf_append(velri_tok_buf *b, const char *src, size_t len) {
    if (!b || (len > 0U && !src)) {
        return VELRI_RC_ERR_INVALID;
    }
    if (len == 0U) {
        return VELRI_RC_OK;
    }
    velri_rc rc = velri_tok_buf_reserve(b, len);
    if (rc != VELRI_RC_OK) return rc;
    memcpy(b->data + b->len, src, len);
    b->len += len;
    b->data[b->len] = '\0';
    return VELRI_RC_OK;
}

velri_rc velri_tok_buf_append_byte(velri_tok_buf *b, uint8_t byte) {
    velri_rc rc = velri_tok_buf_reserve(b, 1U);
    if (rc != VELRI_RC_OK) return rc;
    b->data[b->len++] = (char)byte;
    b->data[b->len] = '\0';
    return VELRI_RC_OK;
}

velri_rc velri_tok_buf_append_cp(velri_tok_buf *b, uint32_t cp) {
    char tmp[4];
    size_t n = velri_tok_utf8_encode_cp(cp, tmp);
    return velri_tok_buf_append(b, tmp, n);
}

void velri_tok_spans_init(velri_tok_spans *sp) {
    if (!sp) return;
    velri_tok_buf_init(&sp->buf);
    sp->items = nullptr;
    sp->len = 0U;
    sp->cap = 0U;
}

void velri_tok_spans_free(velri_tok_spans *sp) {
    if (!sp) return;
    velri_tok_buf_free(&sp->buf);
    free(sp->items);
    sp->items = nullptr;
    sp->len = 0U;
    sp->cap = 0U;
}

void velri_tok_spans_clear(velri_tok_spans *sp) {
    if (!sp) return;
    velri_tok_buf_clear(&sp->buf);
    sp->len = 0U;
}

void velri_tok_spans_swap(velri_tok_spans *a, velri_tok_spans *b) {
    if (!a || !b) return;
    velri_tok_spans tmp = *a;
    *a = *b;
    *b = tmp;
}

velri_rc velri_tok_spans_push(velri_tok_spans *sp, const char *text, size_t len, bool is_matched,
                              int32_t token_id, bool is_special) {
    if (!sp || (len > 0U && !text)) {
        return VELRI_RC_ERR_INVALID;
    }
    if (sp->len == sp->cap) {
        size_t ncap = sp->cap ? sp->cap * 2U : 16U;
        if (ncap < sp->cap || ncap > SIZE_MAX / sizeof(velri_tok_span)) {
            return VELRI_RC_ERR_NOMEM;
        }
        velri_tok_span *ni = (velri_tok_span *)realloc(sp->items, ncap * sizeof(velri_tok_span));
        if (!ni) {
            return VELRI_RC_ERR_NOMEM;
        }
        sp->items = ni;
        sp->cap = ncap;
    }
    size_t off = sp->buf.len;
    if (len > 0U) {
        velri_rc rc = velri_tok_buf_append(&sp->buf, text, len);
        if (rc != VELRI_RC_OK) return rc;
    }
    sp->items[sp->len++] = (velri_tok_span){
        .off = off,
        .len = len,
        .token_id = is_matched ? token_id : -1,
        .is_matched = is_matched,
        .is_special = is_matched && is_special,
    };
    return VELRI_RC_OK;
}

void velri_tok_matches_init(velri_tok_matches *m) {
    if (!m) return;
    m->items = nullptr;
    m->len = 0U;
    m->cap = 0U;
}

void velri_tok_matches_free(velri_tok_matches *m) {
    if (!m) return;
    free(m->items);
    m->items = nullptr;
    m->len = 0U;
    m->cap = 0U;
}

velri_rc velri_tok_matches_push(velri_tok_matches *m, size_t start, size_t end) {
    if (!m) return VELRI_RC_ERR_INVALID;
    if (m->len == m->cap) {
        size_t ncap = m->cap ? m->cap * 2U : 32U;
        if (ncap < m->cap || ncap > SIZE_MAX / sizeof(velri_tok_match)) {
            return VELRI_RC_ERR_NOMEM;
        }
        velri_tok_match *ni = (velri_tok_match *)realloc(m->items, ncap * sizeof(velri_tok_match));
        if (!ni) {
            return VELRI_RC_ERR_NOMEM;
        }
        m->items = ni;
        m->cap = ncap;
    }
    m->items[m->len++] = (velri_tok_match){.start = start, .end = end};
    return VELRI_RC_OK;
}

/* ============================================================================
 * UTF-8 Codec & ByteLevel Byte <-> Unicode Mapping
 * ============================================================================ */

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
    if (cp <= 0x10FFFFU) {
        out[0] = (char)(0xF0U | (cp >> 18U));
        out[1] = (char)(0x80U | ((cp >> 12U) & 0x3FU));
        out[2] = (char)(0x80U | ((cp >> 6U) & 0x3FU));
        out[3] = (char)(0x80U | (cp & 0x3FU));
        return 4U;
    }
    /* Replacement character U+FFFD */
    out[0] = (char)0xEFU;
    out[1] = (char)0xBFU;
    out[2] = (char)0xBDU;
    return 3U;
}

/* Standard injective ByteLevel bytes_to_unicode() mapping for all 256 byte values. */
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

/* ============================================================================
 * utf8proc Unicode Normalization & Properties
 * ============================================================================ */

static velri_rc normalize_valid_chunk(utf8proc_option_t opts, const char *in, size_t len,
                                      velri_tok_buf *out) {
    if (len == 0U) return VELRI_RC_OK;
    utf8proc_uint8_t *mapped = nullptr;
    utf8proc_ssize_t res = utf8proc_map((const utf8proc_uint8_t *)in, (utf8proc_ssize_t)len,
                                        &mapped, opts);
    if (res < 0) {
        free(mapped);
        return (res == UTF8PROC_ERROR_NOMEM) ? VELRI_RC_ERR_NOMEM : VELRI_RC_ERR_EXEC;
    }
    velri_rc rc = velri_tok_buf_append(out, (const char *)mapped, (size_t)res);
    free(mapped);
    return rc;
}

velri_rc velri_tok_utf8_normalize(velri_tok_norm_kind form, const char *in, size_t len,
                                  velri_tok_buf *out) {
    if (!out || (len > 0U && !in)) {
        return VELRI_RC_ERR_INVALID;
    }
    velri_tok_buf_clear(out);
    if (len == 0U) {
        return VELRI_RC_OK;
    }
    utf8proc_option_t opts = UTF8PROC_STABLE;
    switch (form) {
    case VELRI_NORM_NFC:
        opts = (utf8proc_option_t)(UTF8PROC_STABLE | UTF8PROC_COMPOSE);
        break;
    case VELRI_NORM_NFD:
        opts = (utf8proc_option_t)(UTF8PROC_STABLE | UTF8PROC_DECOMPOSE);
        break;
    case VELRI_NORM_NFKC:
        opts = (utf8proc_option_t)(UTF8PROC_STABLE | UTF8PROC_COMPOSE | UTF8PROC_COMPAT);
        break;
    case VELRI_NORM_NFKD:
        opts = (utf8proc_option_t)(UTF8PROC_STABLE | UTF8PROC_DECOMPOSE | UTF8PROC_COMPAT);
        break;
    default:
        return VELRI_RC_ERR_INVALID;
    }

    utf8proc_uint8_t *mapped = nullptr;
    utf8proc_ssize_t res = utf8proc_map((const utf8proc_uint8_t *)in, (utf8proc_ssize_t)len,
                                        &mapped, opts);
    if (res >= 0) {
        velri_rc rc = velri_tok_buf_append(out, (const char *)mapped, (size_t)res);
        free(mapped);
        return rc;
    }
    free(mapped);
    if (res == UTF8PROC_ERROR_NOMEM) {
        return VELRI_RC_ERR_NOMEM;
    }

    /* Fallback for inputs containing invalid UTF-8 bytes: normalize valid slices
     * and pass invalid raw bytes through unchanged. */
    size_t pos = 0U;
    size_t valid_start = 0U;
    while (pos < len) {
        uint32_t cp = 0U;
        size_t step = 0U;
        if (velri_tok_utf8_decode_cp(in + pos, len - pos, &cp, &step)) {
            pos += step;
        } else {
            if (pos > valid_start) {
                velri_rc rc = normalize_valid_chunk(opts, in + valid_start, pos - valid_start, out);
                if (rc != VELRI_RC_OK) return rc;
            }
            velri_rc rc = velri_tok_buf_append_byte(out, (uint8_t)in[pos]);
            if (rc != VELRI_RC_OK) return rc;
            pos += 1U;
            valid_start = pos;
        }
    }
    if (pos > valid_start) {
        return normalize_valid_chunk(opts, in + valid_start, pos - valid_start, out);
    }
    return VELRI_RC_OK;
}

bool velri_tok_cp_is_whitespace(uint32_t cp) {
    /* Exact Unicode White_Space property (matches Rust char::is_whitespace). */
    if (cp <= 0x20U) {
        return cp == 0x20U || (cp >= 0x09U && cp <= 0x0DU);
    }
    if (cp < 0x85U) return false;
    if (cp == 0x85U || cp == 0xA0U || cp == 0x1680U) return true;
    if (cp >= 0x2000U && cp <= 0x200AU) return true;
    return cp == 0x2028U || cp == 0x2029U || cp == 0x202FU || cp == 0x205FU || cp == 0x3000U;
}

bool velri_tok_cp_is_clean_whitespace(uint32_t cp) {
    /* Matches HF clean_text whitespace normalization: ' ', '\t', '\n', '\r',
     * and Unicode separator categories Zs, Zl, Zp (note: \v and \f are Cc). */
    if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r') {
        return true;
    }
    if (cp < 0x80U || cp > 0x10FFFFU) {
        return false;
    }
    utf8proc_category_t cat = utf8proc_category((utf8proc_int32_t)cp);
    return cat == UTF8PROC_CATEGORY_ZS || cat == UTF8PROC_CATEGORY_ZL ||
           cat == UTF8PROC_CATEGORY_ZP;
}

bool velri_tok_cp_is_punctuation(uint32_t cp) {
    if (cp < 0x80U) {
        return (cp >= 33U && cp <= 47U) || (cp >= 58U && cp <= 64U) || (cp >= 91U && cp <= 96U) ||
               (cp >= 123U && cp <= 126U);
    }
    if (cp > 0x10FFFFU) return false;
    utf8proc_category_t cat = utf8proc_category((utf8proc_int32_t)cp);
    return cat == UTF8PROC_CATEGORY_PC || cat == UTF8PROC_CATEGORY_PD ||
           cat == UTF8PROC_CATEGORY_PS || cat == UTF8PROC_CATEGORY_PE ||
           cat == UTF8PROC_CATEGORY_PI || cat == UTF8PROC_CATEGORY_PF ||
           cat == UTF8PROC_CATEGORY_PO;
}

bool velri_tok_cp_is_control(uint32_t cp) {
    /* Matches HF clean_text control removal: tabs/newlines are whitespace,
     * U+0000 and U+FFFD plus categories Cc, Cf, Cs, Co are removed. */
    if (cp == '\t' || cp == '\n' || cp == '\r') {
        return false;
    }
    if (cp == 0U || cp == 0xFFFDU) {
        return true;
    }
    if (cp > 0x10FFFFU) return false;
    utf8proc_category_t cat = utf8proc_category((utf8proc_int32_t)cp);
    return cat == UTF8PROC_CATEGORY_CC || cat == UTF8PROC_CATEGORY_CF ||
           cat == UTF8PROC_CATEGORY_CS || cat == UTF8PROC_CATEGORY_CO;
}

bool velri_tok_cp_is_cjk(uint32_t cp) {
    /* Exact CJK ideograph ranges used by generic CleanText Chinese-char spacing. */
    if (cp < 0x3400U) return false;
    return (cp >= 0x4E00U && cp <= 0x9FFFU) || (cp >= 0x3400U && cp <= 0x4DBFU) ||
           (cp >= 0xF900U && cp <= 0xFAFFU) || (cp >= 0x20000U && cp <= 0x2A6DFU) ||
           (cp >= 0x2A700U && cp <= 0x2B81FU) || (cp >= 0x2B920U && cp <= 0x2CEAFU) ||
           (cp >= 0x2F800U && cp <= 0x2FA1FU);
}

bool velri_tok_cp_is_word(uint32_t cp) {
    /* Matches Unicode regex word character \w: L | M | N | Pc (including '_'). */
    if (cp < 0x80U) {
        return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z') || (cp >= '0' && cp <= '9') ||
               cp == '_';
    }
    if (cp > 0x10FFFFU) return false;
    utf8proc_category_t cat = utf8proc_category((utf8proc_int32_t)cp);
    return (cat >= UTF8PROC_CATEGORY_LU && cat <= UTF8PROC_CATEGORY_NO) ||
           cat == UTF8PROC_CATEGORY_PC;
}

bool velri_tok_cp_is_numeric(uint32_t cp) {
    if (cp >= '0' && cp <= '9') return true;
    if (cp < 0x80U || cp > 0x10FFFFU) return false;
    utf8proc_category_t cat = utf8proc_category((utf8proc_int32_t)cp);
    return cat == UTF8PROC_CATEGORY_ND || cat == UTF8PROC_CATEGORY_NL ||
           cat == UTF8PROC_CATEGORY_NO;
}

bool velri_tok_cp_is_mark(uint32_t cp) {
    if (cp < 0x80U || cp > 0x10FFFFU) return false;
    utf8proc_category_t cat = utf8proc_category((utf8proc_int32_t)cp);
    return cat == UTF8PROC_CATEGORY_MN || cat == UTF8PROC_CATEGORY_MC ||
           cat == UTF8PROC_CATEGORY_ME;
}

bool velri_tok_cp_is_mark_nonspacing(uint32_t cp) {
    if (cp < 0x80U || cp > 0x10FFFFU) return false;
    return utf8proc_category((utf8proc_int32_t)cp) == UTF8PROC_CATEGORY_MN;
}

void velri_tok_cp_tolower_utf8(uint32_t cp, char out[8], size_t *out_len) {
    /* Rust char::to_lowercase() has exactly one multi-codepoint expansion across
     * all of Unicode: U+0130 (LATIN CAPITAL LETTER I WITH DOT ABOVE) -> 'i' + U+0307. */
    if (cp == 0x0130U) {
        out[0] = 'i';
        out[1] = (char)0xCCU;
        out[2] = (char)0x87U;
        *out_len = 3U;
        return;
    }
    if (cp < 0x80U) {
        out[0] = (cp >= 'A' && cp <= 'Z') ? (char)(cp + 32U) : (char)cp;
        *out_len = 1U;
        return;
    }
    if (cp > 0x10FFFFU) {
        *out_len = velri_tok_utf8_encode_cp(cp, out);
        return;
    }
    uint32_t lc = (uint32_t)utf8proc_tolower((utf8proc_int32_t)cp);
    *out_len = velri_tok_utf8_encode_cp(lc, out);
}

/* ============================================================================
 * Unicode Script Table (Built Once from Oniguruma's Embedded Script Data)
 * ============================================================================ */

typedef struct {
    uint32_t from;
    uint32_t to;
    uint16_t script_id;
} velri_script_range;

#define VELRI_SCRIPT_MAX_RANGES 1536U

static atomic_int g_script_init_state = 0; /* 0 = uninit, 1 = initializing, 2 = ready */
static velri_script_range g_script_ranges[VELRI_SCRIPT_MAX_RANGES];
static size_t g_script_range_count = 0U;
static int g_script_id_han = 1;

static const char *const k_unicode_script_names[] = {
    "Adlam",
    "Ahom",
    "Anatolian_Hieroglyphs",
    "Arabic",
    "Armenian",
    "Avestan",
    "Balinese",
    "Bamum",
    "Bassa_Vah",
    "Batak",
    "Bengali",
    "Bhaiksuki",
    "Bopomofo",
    "Brahmi",
    "Braille",
    "Buginese",
    "Buhid",
    "Canadian_Aboriginal",
    "Carian",
    "Caucasian_Albanian",
    "Chakma",
    "Cham",
    "Cherokee",
    "Chorasmian",
    "Common",
    "Coptic",
    "Cuneiform",
    "Cypriot",
    "Cypro_Minoan",
    "Cyrillic",
    "Deseret",
    "Devanagari",
    "Dives_Akuru",
    "Dogra",
    "Duployan",
    "Egyptian_Hieroglyphs",
    "Elbasan",
    "Elymaic",
    "Ethiopic",
    "Garay",
    "Georgian",
    "Glagolitic",
    "Gothic",
    "Grantha",
    "Greek",
    "Gujarati",
    "Gunjala_Gondi",
    "Gurmukhi",
    "Gurung_Khema",
    "Han",
    "Hangul",
    "Hanifi_Rohingya",
    "Hanunoo",
    "Hatran",
    "Hebrew",
    "Hiragana",
    "Imperial_Aramaic",
    "Inherited",
    "Inscriptional_Pahlavi",
    "Inscriptional_Parthian",
    "Javanese",
    "Kaithi",
    "Kannada",
    "Katakana",
    "Kawi",
    "Kayah_Li",
    "Kharoshthi",
    "Khitan_Small_Script",
    "Khmer",
    "Khojki",
    "Khudawadi",
    "Kirat_Rai",
    "Lao",
    "Latin",
    "Lepcha",
    "Limbu",
    "Linear_A",
    "Linear_B",
    "Lisu",
    "Lycian",
    "Lydian",
    "Mahajani",
    "Makasar",
    "Malayalam",
    "Mandaic",
    "Manichaean",
    "Marchen",
    "Masaram_Gondi",
    "Medefaidrin",
    "Meetei_Mayek",
    "Mende_Kikakui",
    "Meroitic_Cursive",
    "Meroitic_Hieroglyphs",
    "Miao",
    "Modi",
    "Mongolian",
    "Mro",
    "Multani",
    "Myanmar",
    "Nabataean",
    "Nag_Mundari",
    "Nandinagari",
    "New_Tai_Lue",
    "Newa",
    "Nko",
    "Nushu",
    "Nyiakeng_Puachue_Hmong",
    "Ogham",
    "Ol_Chiki",
    "Ol_Onal",
    "Old_Hungarian",
    "Old_Italic",
    "Old_North_Arabian",
    "Old_Permic",
    "Old_Persian",
    "Old_Sogdian",
    "Old_South_Arabian",
    "Old_Turkic",
    "Old_Uyghur",
    "Oriya",
    "Osage",
    "Osmanya",
    "Pahawh_Hmong",
    "Palmyrene",
    "Pau_Cin_Hau",
    "Phags_Pa",
    "Phoenician",
    "Psalter_Pahlavi",
    "Rejang",
    "Runic",
    "Samaritan",
    "Saurashtra",
    "Sharada",
    "Shavian",
    "Siddham",
    "SignWriting",
    "Sinhala",
    "Sogdian",
    "Sora_Sompeng",
    "Soyombo",
    "Sundanese",
    "Sunuwar",
    "Syloti_Nagri",
    "Syriac",
    "Tagalog",
    "Tagbanwa",
    "Tai_Le",
    "Tai_Tham",
    "Tai_Viet",
    "Takri",
    "Tamil",
    "Tangsa",
    "Tangut",
    "Telugu",
    "Thaana",
    "Thai",
    "Tibetan",
    "Tifinagh",
    "Tirhuta",
    "Todhri",
    "Toto",
    "Tulu_Tigalari",
    "Ugaritic",
    "Vai",
    "Vithkuqi",
    "Wancho",
    "Warang_Citi",
    "Yezidi",
    "Yi",
    "Zanabazar_Square",
};

static int cmp_script_range(const void *a, const void *b) {
    const velri_script_range *ra = (const velri_script_range *)a;
    const velri_script_range *rb = (const velri_script_range *)b;
    if (ra->from < rb->from) return -1;
    if (ra->from > rb->from) return 1;
    return 0;
}

static void ensure_script_table(void) {
    if (atomic_load_explicit(&g_script_init_state, memory_order_acquire) == 2) {
        return;
    }
    int expected = 0;
    if (atomic_compare_exchange_strong_explicit(&g_script_init_state, &expected, 1,
                                                memory_order_acq_rel, memory_order_acquire)) {
        (void)velri_tok_onig_ensure_init();
        size_t n_names = sizeof(k_unicode_script_names) / sizeof(k_unicode_script_names[0]);
        int han_id = 1;
        for (size_t i = 0U; i < n_names; ++i) {
            if (strcmp(k_unicode_script_names[i], "Han") == 0) {
                han_id = (int)(i + 1U);
                break;
            }
        }
        g_script_id_han = han_id;

        size_t count = 0U;
        for (size_t i = 0U; i < n_names; ++i) {
            const char *name = k_unicode_script_names[i];
            size_t nlen = strlen(name);
            OnigUChar name_buf[64];
            if (nlen >= sizeof(name_buf)) continue;
            memcpy(name_buf, name, nlen);
            int ctype = ONIGENC_PROPERTY_NAME_TO_CTYPE(ONIG_ENCODING_UTF8, name_buf,
                                                       name_buf + nlen);
            if (ctype < 0) continue;

            OnigCodePoint sb_out = 0U;
            const OnigCodePoint *ranges = nullptr;
            if (ONIGENC_GET_CTYPE_CODE_RANGE(ONIG_ENCODING_UTF8, (OnigCtype)ctype, &sb_out,
                                             &ranges) != 0 ||
                !ranges) {
                continue;
            }
            /* HF fixed_script folds Hiragana and Katakana into Han. */
            uint16_t sid = (uint16_t)(i + 1U);
            if (strcmp(name, "Hiragana") == 0 || strcmp(name, "Katakana") == 0) {
                sid = (uint16_t)han_id;
            }
            int num = ONIGENC_CODE_RANGE_NUM(ranges);
            for (int r = 0; r < num && count < VELRI_SCRIPT_MAX_RANGES; ++r) {
                g_script_ranges[count++] = (velri_script_range){
                    .from = (uint32_t)ONIGENC_CODE_RANGE_FROM(ranges, r),
                    .to = (uint32_t)ONIGENC_CODE_RANGE_TO(ranges, r),
                    .script_id = sid,
                };
            }
        }
        qsort(g_script_ranges, count, sizeof(g_script_ranges[0]), cmp_script_range);
        g_script_range_count = count;
        atomic_store_explicit(&g_script_init_state, 2, memory_order_release);
    } else {
        while (atomic_load_explicit(&g_script_init_state, memory_order_acquire) != 2) {
            /* spin until one-time init finishes */
        }
    }
}

int velri_tok_cp_script(uint32_t cp) {
    ensure_script_table();
    /* HF fixed_script rules:
     * - U+0020 (ASCII space) -> Any
     * - U+30FC (Katakana-Hiragana Prolonged Sound Mark) -> Han
     * - Hiragana / Katakana -> Han (folded at table build)
     * - Unknown -> Any */
    if (cp == 0x20U) return VELRI_SCRIPT_ANY;
    if (cp == 0x30FCU) return g_script_id_han;
    if (cp > 0x10FFFFU) return VELRI_SCRIPT_ANY;

    size_t lo = 0U;
    size_t hi = g_script_range_count;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2U;
        if (cp < g_script_ranges[mid].from) {
            hi = mid;
        } else if (cp > g_script_ranges[mid].to) {
            lo = mid + 1U;
        } else {
            return (int)g_script_ranges[mid].script_id;
        }
    }
    return VELRI_SCRIPT_ANY; /* Unknown script -> Any */
}
