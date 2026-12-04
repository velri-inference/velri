#include "tokenizer/tokenizer_internal.h"
#include "tokenizer/unicode_tables.h"

#include <stdlib.h>
#include <string.h>

/* Unicode NFC (canonical decomposition, canonical ordering, canonical composition) over UTF-8.
 * Bytes that are not valid UTF-8 pass through unchanged. */

enum {
    HANGUL_SBASE = 0xAC00,
    HANGUL_LBASE = 0x1100,
    HANGUL_VBASE = 0x1161,
    HANGUL_TBASE = 0x11A7,
    HANGUL_LCOUNT = 19,
    HANGUL_VCOUNT = 21,
    HANGUL_TCOUNT = 28,
    HANGUL_NCOUNT = HANGUL_VCOUNT * HANGUL_TCOUNT,
    HANGUL_SCOUNT = HANGUL_LCOUNT * HANGUL_NCOUNT
};

static bool is_hangul_syllable(uint32_t cp) {
    return cp >= HANGUL_SBASE && cp < (uint32_t)(HANGUL_SBASE + HANGUL_SCOUNT);
}

/* Appends the full canonical decomposition of `cp` (or `cp` itself); with `out == nullptr`
 * only counts. */
static size_t decompose_cp(uint32_t cp, uint32_t *out) {
    if (is_hangul_syllable(cp)) {
        uint32_t s = cp - HANGUL_SBASE;
        uint32_t t = s % HANGUL_TCOUNT;
        if (out) {
            out[0] = HANGUL_LBASE + s / HANGUL_NCOUNT;
            out[1] = HANGUL_VBASE + (s % HANGUL_NCOUNT) / HANGUL_TCOUNT;
            if (t != 0U) out[2] = HANGUL_TBASE + t;
        }
        return t != 0U ? 3U : 2U;
    }
    size_t n = 0U;
    const uint32_t *d = velri_unicode_decomposition(cp, &n);
    if (!d) {
        if (out) out[0] = cp;
        return 1U;
    }
    if (out) {
        for (size_t i = 0U; i < n; ++i) out[i] = d[i];
    }
    return n;
}

static uint32_t compose_pair(uint32_t first, uint32_t second) {
    if (first >= HANGUL_LBASE && first < HANGUL_LBASE + HANGUL_LCOUNT &&
        second >= HANGUL_VBASE && second < HANGUL_VBASE + HANGUL_VCOUNT) {
        return HANGUL_SBASE + ((first - HANGUL_LBASE) * HANGUL_VCOUNT + (second - HANGUL_VBASE)) *
                                  HANGUL_TCOUNT;
    }
    if (is_hangul_syllable(first) && (first - HANGUL_SBASE) % HANGUL_TCOUNT == 0U &&
        second > HANGUL_TBASE && second < HANGUL_TBASE + HANGUL_TCOUNT) {
        return first + (second - HANGUL_TBASE);
    }
    return velri_unicode_compose_pair(first, second);
}

static size_t encode_cp(uint32_t cp, char *out) {
    if ((cp & 0xFFFF0000U) == 0xFFFD0000U) { /* raw invalid byte sentinel from the decoder */
        out[0] = (char)(cp & 0xFFU);
        return 1U;
    }
    if (cp < 0x80U) {
        out[0] = (char)cp;
        return 1U;
    }
    if (cp < 0x800U) {
        out[0] = (char)(0xC0U | (cp >> 6U));
        out[1] = (char)(0x80U | (cp & 0x3FU));
        return 2U;
    }
    if (cp < 0x10000U) {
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

bool velri_tok_nfc_needed(const char *text, size_t len) {
    /* Every code point below U+0300 is NFC-stable and not a combining mark, so a run of them
     * (lead bytes <= 0xCB, ASCII included) is unchanged by NFC. */
    for (size_t i = 0U; i < len; ++i) {
        if ((uint8_t)text[i] >= 0xCCU) return true;
    }
    return false;
}

void velri_tok_nfc_free(velri_tok_nfc_scratch *s) {
    free(s->cps);
    free(s->tmp);
    free(s->out);
    *s = (velri_tok_nfc_scratch){0};
}

/* Runs up to this length are ordered by insertion sort; longer ones by a counting sort, which
 * keeps hostile input (thousands of combining marks in descending class order) linear. */
#define NFC_INSERTION_SORT_MAX 32U

/* Stable sort of `n` non-starters by combining class. */
static velri_rc order_run(velri_tok_nfc_scratch *s, uint32_t *run, size_t n) {
    if (n <= NFC_INSERTION_SORT_MAX) {
        for (size_t i = 1U; i < n; ++i) {
            uint32_t cp = run[i];
            uint8_t cls = velri_unicode_ccc(cp);
            size_t j = i;
            while (j > 0U && velri_unicode_ccc(run[j - 1U]) > cls) {
                run[j] = run[j - 1U];
                --j;
            }
            run[j] = cp;
        }
        return VELRI_RC_OK;
    }
    if (n > s->tmp_cap) {
        uint32_t *nt = (uint32_t *)realloc(s->tmp, n * sizeof(uint32_t));
        if (!nt) return VELRI_RC_ERR_NOMEM;
        s->tmp = nt;
        s->tmp_cap = n;
    }
    size_t start[257] = {0};
    for (size_t i = 0U; i < n; ++i) ++start[(size_t)velri_unicode_ccc(run[i]) + 1U];
    for (size_t c = 0U; c < 256U; ++c) start[c + 1U] += start[c];
    for (size_t i = 0U; i < n; ++i) s->tmp[start[velri_unicode_ccc(run[i])]++] = run[i];
    memcpy(run, s->tmp, n * sizeof(uint32_t));
    return VELRI_RC_OK;
}

velri_rc velri_tok_nfc(velri_tok_nfc_scratch *s, const char *text, size_t len, size_t *out_len) {
    /* Pass 1: size the decomposed code point sequence. */
    size_t n = 0U;
    for (size_t pos = 0U; pos < len;) {
        uint32_t cp = 0U;
        size_t step = 0U;
        (void)velri_tok_utf8_decode_cp(text + pos, len - pos, &cp, &step);
        n += decompose_cp(cp, nullptr);
        pos += step;
    }
    if (n > s->cps_cap) {
        if (n > SIZE_MAX / sizeof(uint32_t)) return VELRI_RC_ERR_OVERFLOW;
        uint32_t *nc = (uint32_t *)realloc(s->cps, n * sizeof(uint32_t));
        if (!nc) return VELRI_RC_ERR_NOMEM;
        s->cps = nc;
        s->cps_cap = n;
    }
    uint32_t *cps = s->cps;

    /* Pass 2: decompose. */
    size_t m = 0U;
    for (size_t pos = 0U; pos < len;) {
        uint32_t cp = 0U;
        size_t step = 0U;
        (void)velri_tok_utf8_decode_cp(text + pos, len - pos, &cp, &step);
        m += decompose_cp(cp, cps + m);
        pos += step;
    }

    /* Canonical ordering: stable sort of each run of non-starters by combining class. */
    for (size_t i = 0U; i < m;) {
        if (velri_unicode_ccc(cps[i]) == 0U) {
            ++i;
            continue;
        }
        size_t end = i + 1U;
        while (end < m && velri_unicode_ccc(cps[end]) != 0U) ++end;
        velri_rc rc = order_run(s, cps + i, end - i);
        if (rc != VELRI_RC_OK) return rc;
        i = end;
    }

    /* Canonical composition (UAX #15 reference algorithm), in place. */
    size_t out = 0U;
    if (m > 0U) {
        size_t starter_pos = 0U;
        uint32_t starter = cps[0];
        unsigned last_class = velri_unicode_ccc(starter);
        if (last_class != 0U) last_class = 256U;
        out = 1U;
        for (size_t i = 1U; i < m; ++i) {
            uint32_t ch = cps[i];
            unsigned ch_class = velri_unicode_ccc(ch);
            uint32_t composite = compose_pair(starter, ch);
            if (composite != 0U && (last_class < ch_class || last_class == 0U)) {
                cps[starter_pos] = composite;
                starter = composite;
            } else {
                if (ch_class == 0U) {
                    starter_pos = out;
                    starter = ch;
                }
                last_class = ch_class;
                cps[out++] = ch;
            }
        }
    }

    if (out > (SIZE_MAX - 1U) / 4U) return VELRI_RC_ERR_OVERFLOW;
    size_t need = out * 4U + 1U;
    if (need > s->out_cap) {
        char *no = (char *)realloc(s->out, need);
        if (!no) return VELRI_RC_ERR_NOMEM;
        s->out = no;
        s->out_cap = need;
    }
    size_t olen = 0U;
    for (size_t i = 0U; i < out; ++i) olen += encode_cp(cps[i], s->out + olen);
    *out_len = olen;
    return VELRI_RC_OK;
}
