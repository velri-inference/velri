#include "tokenizer/formats/formats_common.h"
#include "tokenizer/tok_pipe.h"
#include "util/errf.h"

#include <velri/json.h>

#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

enum {
    HF_MAX_PIPE_DEPTH = 32
};

/* ============================================================================
 * JSON String & Utility Helpers
 * ============================================================================ */

static velri_rc decode_json_alloc(velri_json_str s, char **out_buf, size_t *out_len) {
    size_t cap = s.len + 1U;
    char *buf = (char *)malloc(cap);
    if (!buf) return VELRI_RC_ERR_NOMEM;
    size_t dec = 0U;
    if (velri_json_str_decode(s, buf, cap, &dec) != VELRI_RC_OK) {
        free(buf);
        return VELRI_RC_ERR_INVALID;
    }
    *out_buf = buf;
    *out_len = dec;
    return VELRI_RC_OK;
}

static velri_rc decode_json_reuse(velri_json_str s, char **buf, size_t *cap, size_t *out_len) {
    size_t need = s.len + 1U;
    if (need > *cap) {
        size_t nc = *cap ? *cap * 2U : 256U;
        while (nc < need) {
            if (nc > SIZE_MAX / 2U) return VELRI_RC_ERR_OVERFLOW;
            nc *= 2U;
        }
        char *nb = (char *)realloc(*buf, nc);
        if (!nb) return VELRI_RC_ERR_NOMEM;
        *buf = nb;
        *cap = nc;
    }
    size_t dec = 0U;
    if (velri_json_str_decode(s, *buf, *cap, &dec) != VELRI_RC_OK) {
        return VELRI_RC_ERR_INVALID;
    }
    *out_len = dec;
    return VELRI_RC_OK;
}

static char *dup_bytes(const char *s, size_t len) {
    char *p = (char *)malloc(len + 1U);
    if (!p) return nullptr;
    if (len > 0U && s) memcpy(p, s, len);
    p[len] = '\0';
    return p;
}

static velri_rc format_key_str(velri_json_str k, char out[64]) {
    size_t n = 0U;
    if (velri_json_str_decode(k, out, 64U, &n) != VELRI_RC_OK) {
        size_t cp = k.len < 63U ? k.len : 63U;
        if (cp > 0U) memcpy(out, k.ptr, cp);
        out[cp] = '\0';
    }
    return VELRI_RC_OK;
}

/* Non-destructive lookahead for the `"type"` string member of a JSON object. */
static velri_rc peek_object_type(const velri_json_reader *r, char *out_type, size_t out_cap,
                                 bool *out_found) {
    *out_found = false;
    out_type[0] = '\0';
    velri_json_reader tmp = *r;
    velri_json_iter it;
    if (velri_json_begin_object(&tmp, &it) != VELRI_RC_OK) {
        return VELRI_RC_ERR_INVALID;
    }
    bool more = false;
    velri_json_str k;
    velri_rc st;
    while ((st = velri_json_next_member(&tmp, &it, &k, &more)) == VELRI_RC_OK && more) {
        if (velri_json_str_eq(k, "type")) {
            if (*out_found) {
                return VELRI_RC_ERR_INVALID;
            }
            if (velri_json_peek(&tmp) != VELRI_JSON_STRING) {
                return VELRI_RC_ERR_INVALID;
            }
            size_t tlen = 0U;
            if (velri_json_read_string_buf(&tmp, out_type, out_cap, &tlen) != VELRI_RC_OK) {
                return VELRI_RC_ERR_INVALID;
            }
            *out_found = true;
            continue;
        }
        if (velri_json_skip(&tmp) != VELRI_RC_OK) {
            return VELRI_RC_ERR_INVALID;
        }
    }
    return (st == VELRI_RC_OK) ? VELRI_RC_OK : VELRI_RC_ERR_INVALID;
}

static velri_rc parse_split_behavior(const char *s, velri_tok_split_behavior *out, char *err_msg,
                                     size_t err_cap) {
    if (strcmp(s, "Removed") == 0) {
        *out = VELRI_SPLIT_REMOVED;
    } else if (strcmp(s, "Isolated") == 0) {
        *out = VELRI_SPLIT_ISOLATED;
    } else if (strcmp(s, "MergedWithPrevious") == 0) {
        *out = VELRI_SPLIT_MERGED_PREV;
    } else if (strcmp(s, "MergedWithNext") == 0) {
        *out = VELRI_SPLIT_MERGED_NEXT;
    } else if (strcmp(s, "Contiguous") == 0) {
        *out = VELRI_SPLIT_CONTIGUOUS;
    } else {
        velri_set_errf(err_msg, err_cap, "tokenizer: unsupported split behavior '%s'", s);
        return VELRI_RC_ERR_UNSUPPORTED;
    }
    return VELRI_RC_OK;
}

static velri_rc parse_prepend_scheme(const char *s, velri_tok_prepend_scheme *out, char *err_msg,
                                     size_t err_cap) {
    if (strcmp(s, "always") == 0) {
        *out = VELRI_PREPEND_ALWAYS;
    } else if (strcmp(s, "first") == 0) {
        *out = VELRI_PREPEND_FIRST;
    } else if (strcmp(s, "never") == 0) {
        *out = VELRI_PREPEND_NEVER;
    } else {
        velri_set_errf(err_msg, err_cap, "tokenizer: unsupported prepend_scheme '%s'", s);
        return VELRI_RC_ERR_UNSUPPORTED;
    }
    return VELRI_RC_OK;
}

/* Parse HF `Pattern`: either `{"String": "..."}` or `{"Regex": "..."}` (strictly 1 key). */
static velri_rc parse_pattern_obj(velri_json_reader *r, bool *out_is_regex, char **out_pat,
                                  size_t *out_len, char *err_msg, size_t err_cap) {
    *out_is_regex = false;
    *out_pat = nullptr;
    *out_len = 0U;

    velri_json_iter it;
    if (velri_json_begin_object(r, &it) != VELRI_RC_OK) {
        velri_set_errf(err_msg, err_cap, "tokenizer: invalid pattern object");
        return VELRI_RC_ERR_INVALID;
    }
    bool seen = false;
    bool more = false;
    velri_json_str k;
    velri_rc st;
    while ((st = velri_json_next_member(r, &it, &k, &more)) == VELRI_RC_OK && more) {
        if (seen) {
            free(*out_pat);
            *out_pat = nullptr;
            velri_set_errf(err_msg, err_cap, "tokenizer: pattern object must have exactly 1 key");
            return VELRI_RC_ERR_INVALID;
        }
        if (velri_json_str_eq(k, "String")) {
            *out_is_regex = false;
        } else if (velri_json_str_eq(k, "Regex")) {
            *out_is_regex = true;
        } else {
            char kb[64];
            format_key_str(k, kb);
            velri_set_errf(err_msg, err_cap, "tokenizer: unsupported pattern key '%s'", kb);
            return VELRI_RC_ERR_UNSUPPORTED;
        }
        velri_json_str ps;
        if (velri_json_read_string(r, &ps) != VELRI_RC_OK) {
            velri_set_errf(err_msg, err_cap, "tokenizer: pattern value must be string");
            return VELRI_RC_ERR_INVALID;
        }
        velri_rc rc = decode_json_alloc(ps, out_pat, out_len);
        if (rc != VELRI_RC_OK) return rc;
        seen = true;
    }
    if (st != VELRI_RC_OK || !seen) {
        free(*out_pat);
        *out_pat = nullptr;
        velri_set_errf(err_msg, err_cap, "tokenizer: malformed or empty pattern object");
        return VELRI_RC_ERR_INVALID;
    }
    return VELRI_RC_OK;
}

/* ============================================================================
 * Normalizer Parser (13 Generic Primitives + Desugared BertNormalizer)
 * ============================================================================ */

static velri_rc parse_normalizer(velri_json_reader *r, uint32_t depth, velri_tok_norm **out_norm,
                                 char *err_msg, size_t err_cap) {
    *out_norm = nullptr;
    if (depth > HF_MAX_PIPE_DEPTH) {
        velri_set_errf(err_msg, err_cap, "tokenizer: normalizer nesting too deep");
        return VELRI_RC_ERR_INVALID;
    }
    velri_json_type vt = velri_json_peek(r);
    if (vt == VELRI_JSON_NULL) {
        return velri_json_read_null(r);
    }
    if (vt != VELRI_JSON_OBJECT) {
        velri_set_errf(err_msg, err_cap, "tokenizer: normalizer must be object or null");
        return VELRI_RC_ERR_INVALID;
    }

    char typ[64];
    bool has_type = false;
    velri_rc rc = peek_object_type(r, typ, sizeof(typ), &has_type);
    if (rc != VELRI_RC_OK || !has_type) {
        velri_set_errf(err_msg, err_cap, "tokenizer: normalizer missing 'type'");
        return VELRI_RC_ERR_INVALID;
    }

    velri_json_iter it;
    if (velri_json_begin_object(r, &it) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;

    bool more = false;
    velri_json_str k;
    velri_rc st;

    /* Simple zero-option normalizers: NFC, NFD, NFKC, NFKD, Lowercase, StripAccents, ByteLevel. */
    if (strcmp(typ, "NFC") == 0 || strcmp(typ, "NFD") == 0 || strcmp(typ, "NFKC") == 0 ||
        strcmp(typ, "NFKD") == 0 || strcmp(typ, "Lowercase") == 0 ||
        strcmp(typ, "StripAccents") == 0 || strcmp(typ, "ByteLevel") == 0) {
        while ((st = velri_json_next_member(r, &it, &k, &more)) == VELRI_RC_OK && more) {
            if (velri_json_str_eq(k, "type")) {
                if (velri_json_skip(r) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
            } else {
                char kb[64];
                format_key_str(k, kb);
                velri_set_errf(err_msg, err_cap, "tokenizer: unknown key '%s' on normalizer '%s'",
                               kb, typ);
                return VELRI_RC_ERR_UNSUPPORTED;
            }
        }
        if (st != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
        velri_tok_norm *n = (velri_tok_norm *)calloc(1U, sizeof(*n));
        if (!n) return VELRI_RC_ERR_NOMEM;
        if (strcmp(typ, "NFC") == 0) n->kind = VELRI_NORM_NFC;
        else if (strcmp(typ, "NFD") == 0) n->kind = VELRI_NORM_NFD;
        else if (strcmp(typ, "NFKC") == 0) n->kind = VELRI_NORM_NFKC;
        else if (strcmp(typ, "NFKD") == 0) n->kind = VELRI_NORM_NFKD;
        else if (strcmp(typ, "Lowercase") == 0) n->kind = VELRI_NORM_LOWERCASE;
        else if (strcmp(typ, "StripAccents") == 0) {
            n->kind = VELRI_NORM_STRIP_ACCENTS;
            n->u.strip_accents.nonspacing_only = false;
        } else {
            n->kind = VELRI_NORM_BYTE_LEVEL;
        }
        *out_norm = n;
        return VELRI_RC_OK;
    }

    if (strcmp(typ, "Sequence") == 0) {
        velri_tok_norm *n = (velri_tok_norm *)calloc(1U, sizeof(*n));
        if (!n) return VELRI_RC_ERR_NOMEM;
        n->kind = VELRI_NORM_SEQUENCE;
        size_t cap = 0U;
        while ((st = velri_json_next_member(r, &it, &k, &more)) == VELRI_RC_OK && more) {
            if (velri_json_str_eq(k, "type")) {
                if (velri_json_skip(r) != VELRI_RC_OK) { rc = VELRI_RC_ERR_INVALID; goto seq_fail; }
            } else if (velri_json_str_eq(k, "normalizers")) {
                velri_json_iter ait;
                if (velri_json_begin_array(r, &ait) != VELRI_RC_OK) {
                    rc = VELRI_RC_ERR_INVALID;
                    goto seq_fail;
                }
                bool amore = false;
                while ((st = velri_json_next_elem(r, &ait, &amore)) == VELRI_RC_OK && amore) {
                    velri_tok_norm *child = nullptr;
                    rc = parse_normalizer(r, depth + 1U, &child, err_msg, err_cap);
                    if (rc != VELRI_RC_OK) goto seq_fail;
                    if (!child) continue;
                    if (n->u.seq.count == cap) {
                        size_t nc = cap ? cap * 2U : 4U;
                        velri_tok_norm **ni =
                            (velri_tok_norm **)realloc(n->u.seq.items, nc * sizeof(*ni));
                        if (!ni) {
                            velri_tok_norm_free(child);
                            rc = VELRI_RC_ERR_NOMEM;
                            goto seq_fail;
                        }
                        n->u.seq.items = ni;
                        cap = nc;
                    }
                    n->u.seq.items[n->u.seq.count++] = child;
                }
                if (st != VELRI_RC_OK) { rc = VELRI_RC_ERR_INVALID; goto seq_fail; }
            } else {
                char kb[64];
                format_key_str(k, kb);
                velri_set_errf(err_msg, err_cap, "tokenizer: unknown key '%s' on Sequence normalizer",
                               kb);
                rc = VELRI_RC_ERR_UNSUPPORTED;
                goto seq_fail;
            }
        }
        if (st != VELRI_RC_OK) { rc = VELRI_RC_ERR_INVALID; goto seq_fail; }
        *out_norm = n;
        return VELRI_RC_OK;
    seq_fail:
        velri_tok_norm_free(n);
        return rc;
    }

    if (strcmp(typ, "Strip") == 0) {
        bool sl = true, sr = true;
        while ((st = velri_json_next_member(r, &it, &k, &more)) == VELRI_RC_OK && more) {
            if (velri_json_str_eq(k, "type")) {
                if (velri_json_skip(r) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
            } else if (velri_json_str_eq(k, "strip_left")) {
                if (velri_json_read_bool(r, &sl) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
            } else if (velri_json_str_eq(k, "strip_right")) {
                if (velri_json_read_bool(r, &sr) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
            } else {
                char kb[64];
                format_key_str(k, kb);
                velri_set_errf(err_msg, err_cap, "tokenizer: unknown key '%s' on Strip normalizer",
                               kb);
                return VELRI_RC_ERR_UNSUPPORTED;
            }
        }
        if (st != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
        velri_tok_norm *n = (velri_tok_norm *)calloc(1U, sizeof(*n));
        if (!n) return VELRI_RC_ERR_NOMEM;
        n->kind = VELRI_NORM_STRIP;
        n->u.strip.strip_left = sl;
        n->u.strip.strip_right = sr;
        *out_norm = n;
        return VELRI_RC_OK;
    }

    if (strcmp(typ, "Replace") == 0) {
        bool is_regex = false;
        bool has_pat = false;
        char *pat = nullptr;
        size_t pat_len = 0U;
        char *content = nullptr;
        size_t content_len = 0U;
        while ((st = velri_json_next_member(r, &it, &k, &more)) == VELRI_RC_OK && more) {
            if (velri_json_str_eq(k, "type")) {
                if (velri_json_skip(r) != VELRI_RC_OK) { rc = VELRI_RC_ERR_INVALID; goto rep_fail; }
            } else if (velri_json_str_eq(k, "pattern")) {
                free(pat);
                pat = nullptr;
                rc = parse_pattern_obj(r, &is_regex, &pat, &pat_len, err_msg, err_cap);
                if (rc != VELRI_RC_OK) goto rep_fail;
                has_pat = true;
            } else if (velri_json_str_eq(k, "content")) {
                velri_json_str cs;
                if (velri_json_read_string(r, &cs) != VELRI_RC_OK) {
                    rc = VELRI_RC_ERR_INVALID;
                    goto rep_fail;
                }
                free(content);
                content = nullptr;
                rc = decode_json_alloc(cs, &content, &content_len);
                if (rc != VELRI_RC_OK) goto rep_fail;
            } else {
                char kb[64];
                format_key_str(k, kb);
                velri_set_errf(err_msg, err_cap,
                               "tokenizer: unknown key '%s' on Replace normalizer", kb);
                rc = VELRI_RC_ERR_UNSUPPORTED;
                goto rep_fail;
            }
        }
        if (st != VELRI_RC_OK || !has_pat) { rc = VELRI_RC_ERR_INVALID; goto rep_fail; }
        velri_tok_norm *n = (velri_tok_norm *)calloc(1U, sizeof(*n));
        if (!n) { rc = VELRI_RC_ERR_NOMEM; goto rep_fail; }
        n->kind = VELRI_NORM_REPLACE;
        n->u.replace.is_regex = is_regex;
        n->u.replace.pattern = pat;
        n->u.replace.pattern_len = pat_len;
        n->u.replace.content = content ? content : dup_bytes("", 0U);
        n->u.replace.content_len = content ? content_len : 0U;
        if (!n->u.replace.content) {
            velri_tok_norm_free(n);
            return VELRI_RC_ERR_NOMEM;
        }
        if (is_regex) {
            rc = velri_tok_onig_compile(pat, pat_len, &n->u.replace.regex, err_msg, err_cap);
            if (rc != VELRI_RC_OK) {
                velri_tok_norm_free(n);
                return rc;
            }
        }
        *out_norm = n;
        return VELRI_RC_OK;
    rep_fail:
        free(pat);
        free(content);
        return rc;
    }

    if (strcmp(typ, "Prepend") == 0) {
        char *prep = nullptr;
        size_t prep_len = 0U;
        while ((st = velri_json_next_member(r, &it, &k, &more)) == VELRI_RC_OK && more) {
            if (velri_json_str_eq(k, "type")) {
                if (velri_json_skip(r) != VELRI_RC_OK) { free(prep); return VELRI_RC_ERR_INVALID; }
            } else if (velri_json_str_eq(k, "prepend")) {
                velri_json_str ps;
                if (velri_json_read_string(r, &ps) != VELRI_RC_OK) {
                    free(prep);
                    return VELRI_RC_ERR_INVALID;
                }
                free(prep);
                prep = nullptr;
                rc = decode_json_alloc(ps, &prep, &prep_len);
                if (rc != VELRI_RC_OK) return rc;
            } else {
                char kb[64];
                format_key_str(k, kb);
                free(prep);
                velri_set_errf(err_msg, err_cap,
                               "tokenizer: unknown key '%s' on Prepend normalizer", kb);
                return VELRI_RC_ERR_UNSUPPORTED;
            }
        }
        if (st != VELRI_RC_OK) { free(prep); return VELRI_RC_ERR_INVALID; }
        velri_tok_norm *n = (velri_tok_norm *)calloc(1U, sizeof(*n));
        if (!n) { free(prep); return VELRI_RC_ERR_NOMEM; }
        n->kind = VELRI_NORM_PREPEND;
        n->u.prepend.prepend = prep ? prep : dup_bytes("", 0U);
        n->u.prepend.prepend_len = prep ? prep_len : 0U;
        if (!n->u.prepend.prepend) {
            velri_tok_norm_free(n);
            return VELRI_RC_ERR_NOMEM;
        }
        *out_norm = n;
        return VELRI_RC_OK;
    }

    if (strcmp(typ, "Precompiled") == 0) {
        char *b64 = nullptr;
        size_t b64_len = 0U;
        while ((st = velri_json_next_member(r, &it, &k, &more)) == VELRI_RC_OK && more) {
            if (velri_json_str_eq(k, "type")) {
                if (velri_json_skip(r) != VELRI_RC_OK) { free(b64); return VELRI_RC_ERR_INVALID; }
            } else if (velri_json_str_eq(k, "precompiled_charsmap")) {
                velri_json_type pt = velri_json_peek(r);
                if (pt == VELRI_JSON_NULL) {
                    if (velri_json_read_null(r) != VELRI_RC_OK) {
                        free(b64);
                        return VELRI_RC_ERR_INVALID;
                    }
                } else if (pt == VELRI_JSON_STRING) {
                    velri_json_str bs;
                    if (velri_json_read_string(r, &bs) != VELRI_RC_OK) {
                        free(b64);
                        return VELRI_RC_ERR_INVALID;
                    }
                    free(b64);
                    b64 = nullptr;
                    rc = decode_json_alloc(bs, &b64, &b64_len);
                    if (rc != VELRI_RC_OK) return rc;
                } else {
                    free(b64);
                    return VELRI_RC_ERR_INVALID;
                }
            } else {
                char kb[64];
                format_key_str(k, kb);
                free(b64);
                velri_set_errf(err_msg, err_cap,
                               "tokenizer: unknown key '%s' on Precompiled normalizer", kb);
                return VELRI_RC_ERR_UNSUPPORTED;
            }
        }
        if (st != VELRI_RC_OK) { free(b64); return VELRI_RC_ERR_INVALID; }
        velri_tok_norm *n = (velri_tok_norm *)calloc(1U, sizeof(*n));
        if (!n) { free(b64); return VELRI_RC_ERR_NOMEM; }
        rc = velri_tok_norm_decode_precompiled_b64(b64 ? b64 : "", b64_len, n, err_msg, err_cap);
        free(b64);
        if (rc != VELRI_RC_OK) {
            velri_tok_norm_free(n);
            return rc;
        }
        *out_norm = n;
        return VELRI_RC_OK;
    }

    /* Desugar legacy HuggingFace `BertNormalizer` strictly into generic primitives. */
    if (strcmp(typ, "BertNormalizer") == 0) {
        bool clean_text = true;
        bool handle_chinese_chars = true;
        bool has_strip_accents = false;
        bool strip_accents = false;
        bool lowercase = true;

        while ((st = velri_json_next_member(r, &it, &k, &more)) == VELRI_RC_OK && more) {
            if (velri_json_str_eq(k, "type")) {
                if (velri_json_skip(r) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
            } else if (velri_json_str_eq(k, "clean_text")) {
                if (velri_json_read_bool(r, &clean_text) != VELRI_RC_OK) {
                    return VELRI_RC_ERR_INVALID;
                }
            } else if (velri_json_str_eq(k, "handle_chinese_chars")) {
                if (velri_json_read_bool(r, &handle_chinese_chars) != VELRI_RC_OK) {
                    return VELRI_RC_ERR_INVALID;
                }
            } else if (velri_json_str_eq(k, "strip_accents")) {
                velri_json_type sat = velri_json_peek(r);
                if (sat == VELRI_JSON_NULL) {
                    if (velri_json_read_null(r) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
                    has_strip_accents = false;
                } else if (sat == VELRI_JSON_BOOL) {
                    if (velri_json_read_bool(r, &strip_accents) != VELRI_RC_OK) {
                        return VELRI_RC_ERR_INVALID;
                    }
                    has_strip_accents = true;
                } else {
                    return VELRI_RC_ERR_INVALID;
                }
            } else if (velri_json_str_eq(k, "lowercase")) {
                if (velri_json_read_bool(r, &lowercase) != VELRI_RC_OK) {
                    return VELRI_RC_ERR_INVALID;
                }
            } else {
                char kb[64];
                format_key_str(k, kb);
                velri_set_errf(err_msg, err_cap,
                               "tokenizer: unknown key '%s' on BertNormalizer", kb);
                return VELRI_RC_ERR_UNSUPPORTED;
            }
        }
        if (st != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;

        bool eff_strip = has_strip_accents ? strip_accents : lowercase;
        velri_tok_norm *seq = (velri_tok_norm *)calloc(1U, sizeof(*seq));
        if (!seq) return VELRI_RC_ERR_NOMEM;
        seq->kind = VELRI_NORM_SEQUENCE;
        seq->u.seq.items = (velri_tok_norm **)calloc(4U, sizeof(*seq->u.seq.items));
        if (!seq->u.seq.items) {
            free(seq);
            return VELRI_RC_ERR_NOMEM;
        }
        if (clean_text || handle_chinese_chars) {
            velri_tok_norm *c = (velri_tok_norm *)calloc(1U, sizeof(*c));
            if (!c) { velri_tok_norm_free(seq); return VELRI_RC_ERR_NOMEM; }
            c->kind = VELRI_NORM_CLEAN_TEXT;
            c->u.clean_text.clean_text = clean_text;
            c->u.clean_text.handle_chinese_chars = handle_chinese_chars;
            seq->u.seq.items[seq->u.seq.count++] = c;
        }
        if (eff_strip) {
            velri_tok_norm *nfd = (velri_tok_norm *)calloc(1U, sizeof(*nfd));
            velri_tok_norm *sa = (velri_tok_norm *)calloc(1U, sizeof(*sa));
            if (!nfd || !sa) {
                free(nfd);
                free(sa);
                velri_tok_norm_free(seq);
                return VELRI_RC_ERR_NOMEM;
            }
            nfd->kind = VELRI_NORM_NFD;
            sa->kind = VELRI_NORM_STRIP_ACCENTS;
            sa->u.strip_accents.nonspacing_only = true;
            seq->u.seq.items[seq->u.seq.count++] = nfd;
            seq->u.seq.items[seq->u.seq.count++] = sa;
        }
        if (lowercase) {
            velri_tok_norm *lc = (velri_tok_norm *)calloc(1U, sizeof(*lc));
            if (!lc) { velri_tok_norm_free(seq); return VELRI_RC_ERR_NOMEM; }
            lc->kind = VELRI_NORM_LOWERCASE;
            seq->u.seq.items[seq->u.seq.count++] = lc;
        }
        *out_norm = seq;
        return VELRI_RC_OK;
    }

    velri_set_errf(err_msg, err_cap, "tokenizer: unsupported normalizer type '%s'", typ);
    return VELRI_RC_ERR_UNSUPPORTED;
}

/* ============================================================================
 * Pre-Tokenizer Parser (11 Generic Primitives + Desugared BertPreTokenizer)
 * ============================================================================ */

static velri_rc parse_pretokenizer(velri_json_reader *r, uint32_t depth, velri_tok_pretok **out_pt,
                                   char *err_msg, size_t err_cap) {
    *out_pt = nullptr;
    if (depth > HF_MAX_PIPE_DEPTH) {
        velri_set_errf(err_msg, err_cap, "tokenizer: pre_tokenizer nesting too deep");
        return VELRI_RC_ERR_INVALID;
    }
    velri_json_type vt = velri_json_peek(r);
    if (vt == VELRI_JSON_NULL) {
        return velri_json_read_null(r);
    }
    if (vt != VELRI_JSON_OBJECT) {
        velri_set_errf(err_msg, err_cap, "tokenizer: pre_tokenizer must be object or null");
        return VELRI_RC_ERR_INVALID;
    }

    char typ[64];
    bool has_type = false;
    velri_rc rc = peek_object_type(r, typ, sizeof(typ), &has_type);
    if (rc != VELRI_RC_OK || !has_type) {
        velri_set_errf(err_msg, err_cap, "tokenizer: pre_tokenizer missing 'type'");
        return VELRI_RC_ERR_INVALID;
    }

    velri_json_iter it;
    if (velri_json_begin_object(r, &it) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
    bool more = false;
    velri_json_str k;
    velri_rc st;

    if (strcmp(typ, "Sequence") == 0) {
        velri_tok_pretok *pt = (velri_tok_pretok *)calloc(1U, sizeof(*pt));
        if (!pt) return VELRI_RC_ERR_NOMEM;
        pt->kind = VELRI_PT_SEQUENCE;
        size_t cap = 0U;
        while ((st = velri_json_next_member(r, &it, &k, &more)) == VELRI_RC_OK && more) {
            if (velri_json_str_eq(k, "type")) {
                if (velri_json_skip(r) != VELRI_RC_OK) { rc = VELRI_RC_ERR_INVALID; goto pt_seq_f; }
            } else if (velri_json_str_eq(k, "pretokenizers")) {
                velri_json_iter ait;
                if (velri_json_begin_array(r, &ait) != VELRI_RC_OK) {
                    rc = VELRI_RC_ERR_INVALID;
                    goto pt_seq_f;
                }
                bool amore = false;
                while ((st = velri_json_next_elem(r, &ait, &amore)) == VELRI_RC_OK && amore) {
                    velri_tok_pretok *child = nullptr;
                    rc = parse_pretokenizer(r, depth + 1U, &child, err_msg, err_cap);
                    if (rc != VELRI_RC_OK) goto pt_seq_f;
                    if (!child) continue;
                    if (pt->u.seq.count == cap) {
                        size_t nc = cap ? cap * 2U : 4U;
                        velri_tok_pretok **ni =
                            (velri_tok_pretok **)realloc(pt->u.seq.items, nc * sizeof(*ni));
                        if (!ni) {
                            velri_tok_pretok_free(child);
                            rc = VELRI_RC_ERR_NOMEM;
                            goto pt_seq_f;
                        }
                        pt->u.seq.items = ni;
                        cap = nc;
                    }
                    pt->u.seq.items[pt->u.seq.count++] = child;
                }
                if (st != VELRI_RC_OK) { rc = VELRI_RC_ERR_INVALID; goto pt_seq_f; }
            } else {
                char kb[64];
                format_key_str(k, kb);
                velri_set_errf(err_msg, err_cap,
                               "tokenizer: unknown key '%s' on Sequence pre_tokenizer", kb);
                rc = VELRI_RC_ERR_UNSUPPORTED;
                goto pt_seq_f;
            }
        }
        if (st != VELRI_RC_OK) { rc = VELRI_RC_ERR_INVALID; goto pt_seq_f; }
        *out_pt = pt;
        return VELRI_RC_OK;
    pt_seq_f:
        velri_tok_pretok_free(pt);
        return rc;
    }

    if (strcmp(typ, "Split") == 0) {
        bool is_regex = false;
        bool has_pat = false;
        char *pat = nullptr;
        size_t pat_len = 0U;
        velri_tok_split_behavior behavior = VELRI_SPLIT_ISOLATED;
        bool invert = false;

        while ((st = velri_json_next_member(r, &it, &k, &more)) == VELRI_RC_OK && more) {
            if (velri_json_str_eq(k, "type")) {
                if (velri_json_skip(r) != VELRI_RC_OK) { rc = VELRI_RC_ERR_INVALID; goto sp_f; }
            } else if (velri_json_str_eq(k, "pattern")) {
                free(pat);
                pat = nullptr;
                rc = parse_pattern_obj(r, &is_regex, &pat, &pat_len, err_msg, err_cap);
                if (rc != VELRI_RC_OK) goto sp_f;
                has_pat = true;
            } else if (velri_json_str_eq(k, "behavior")) {
                char bstr[32];
                size_t blen = 0U;
                if (velri_json_read_string_buf(r, bstr, sizeof(bstr), &blen) != VELRI_RC_OK) {
                    rc = VELRI_RC_ERR_INVALID;
                    goto sp_f;
                }
                rc = parse_split_behavior(bstr, &behavior, err_msg, err_cap);
                if (rc != VELRI_RC_OK) goto sp_f;
            } else if (velri_json_str_eq(k, "invert")) {
                if (velri_json_read_bool(r, &invert) != VELRI_RC_OK) {
                    rc = VELRI_RC_ERR_INVALID;
                    goto sp_f;
                }
            } else {
                char kb[64];
                format_key_str(k, kb);
                velri_set_errf(err_msg, err_cap, "tokenizer: unknown key '%s' on Split pre_tokenizer",
                               kb);
                rc = VELRI_RC_ERR_UNSUPPORTED;
                goto sp_f;
            }
        }
        if (st != VELRI_RC_OK || !has_pat) { rc = VELRI_RC_ERR_INVALID; goto sp_f; }

        velri_tok_pretok *pt = (velri_tok_pretok *)calloc(1U, sizeof(*pt));
        if (!pt) { rc = VELRI_RC_ERR_NOMEM; goto sp_f; }
        if (is_regex) {
            rc = velri_tok_pretok_init_split_regex(pt, pat, pat_len, behavior, invert, err_msg,
                                                   err_cap);
        } else {
            rc = velri_tok_pretok_init_split_literal(pt, pat, pat_len, behavior, invert);
        }
        free(pat);
        if (rc != VELRI_RC_OK) {
            velri_tok_pretok_free(pt);
            return rc;
        }
        *out_pt = pt;
        return VELRI_RC_OK;
    sp_f:
        free(pat);
        return rc;
    }

    if (strcmp(typ, "ByteLevel") == 0) {
        bool add_prefix_space = false;
        bool trim_offsets = true;
        bool use_regex = true;
        while ((st = velri_json_next_member(r, &it, &k, &more)) == VELRI_RC_OK && more) {
            if (velri_json_str_eq(k, "type")) {
                if (velri_json_skip(r) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
            } else if (velri_json_str_eq(k, "add_prefix_space")) {
                if (velri_json_read_bool(r, &add_prefix_space) != VELRI_RC_OK) {
                    return VELRI_RC_ERR_INVALID;
                }
            } else if (velri_json_str_eq(k, "trim_offsets")) {
                if (velri_json_read_bool(r, &trim_offsets) != VELRI_RC_OK) {
                    return VELRI_RC_ERR_INVALID;
                }
            } else if (velri_json_str_eq(k, "use_regex")) {
                if (velri_json_read_bool(r, &use_regex) != VELRI_RC_OK) {
                    return VELRI_RC_ERR_INVALID;
                }
            } else {
                char kb[64];
                format_key_str(k, kb);
                velri_set_errf(err_msg, err_cap,
                               "tokenizer: unknown key '%s' on ByteLevel pre_tokenizer", kb);
                return VELRI_RC_ERR_UNSUPPORTED;
            }
        }
        if (st != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
        velri_tok_pretok *pt = (velri_tok_pretok *)calloc(1U, sizeof(*pt));
        if (!pt) return VELRI_RC_ERR_NOMEM;
        rc = velri_tok_pretok_init_byte_level(pt, add_prefix_space, trim_offsets, use_regex,
                                              err_msg, err_cap);
        if (rc != VELRI_RC_OK) {
            velri_tok_pretok_free(pt);
            return rc;
        }
        *out_pt = pt;
        return VELRI_RC_OK;
    }

    if (strcmp(typ, "Metaspace") == 0) {
        char repl[16] = "\xE2\x96\x81";
        size_t repl_len = 3U;
        bool has_scheme = false;
        velri_tok_prepend_scheme scheme = VELRI_PREPEND_ALWAYS;
        bool has_aps = false;
        bool aps = true;
        bool split = true;

        while ((st = velri_json_next_member(r, &it, &k, &more)) == VELRI_RC_OK && more) {
            if (velri_json_str_eq(k, "type")) {
                if (velri_json_skip(r) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
            } else if (velri_json_str_eq(k, "replacement")) {
                if (velri_json_read_string_buf(r, repl, sizeof(repl), &repl_len) != VELRI_RC_OK) {
                    return VELRI_RC_ERR_INVALID;
                }
            } else if (velri_json_str_eq(k, "str_rep")) {
                /* Legacy HF serialized duplicate of `replacement`; validate string type. */
                char tmp_rep[16];
                size_t tmp_len = 0U;
                if (velri_json_read_string_buf(r, tmp_rep, sizeof(tmp_rep), &tmp_len) !=
                    VELRI_RC_OK) {
                    return VELRI_RC_ERR_INVALID;
                }
            } else if (velri_json_str_eq(k, "prepend_scheme")) {
                char sbuf[32];
                size_t slen = 0U;
                if (velri_json_read_string_buf(r, sbuf, sizeof(sbuf), &slen) != VELRI_RC_OK) {
                    return VELRI_RC_ERR_INVALID;
                }
                rc = parse_prepend_scheme(sbuf, &scheme, err_msg, err_cap);
                if (rc != VELRI_RC_OK) return rc;
                has_scheme = true;
            } else if (velri_json_str_eq(k, "add_prefix_space")) {
                if (velri_json_read_bool(r, &aps) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
                has_aps = true;
            } else if (velri_json_str_eq(k, "split")) {
                if (velri_json_read_bool(r, &split) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
            } else {
                char kb[64];
                format_key_str(k, kb);
                velri_set_errf(err_msg, err_cap,
                               "tokenizer: unknown key '%s' on Metaspace pre_tokenizer", kb);
                return VELRI_RC_ERR_UNSUPPORTED;
            }
        }
        if (st != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
        if (!has_scheme && has_aps) {
            scheme = aps ? VELRI_PREPEND_ALWAYS : VELRI_PREPEND_NEVER;
        }
        velri_tok_pretok *pt = (velri_tok_pretok *)calloc(1U, sizeof(*pt));
        if (!pt) return VELRI_RC_ERR_NOMEM;
        pt->kind = VELRI_PT_METASPACE;
        memcpy(pt->u.metaspace.repl, repl, repl_len);
        pt->u.metaspace.repl[repl_len] = '\0';
        pt->u.metaspace.repl_len = repl_len;
        pt->u.metaspace.prepend_scheme = scheme;
        pt->u.metaspace.split = split;
        *out_pt = pt;
        return VELRI_RC_OK;
    }

    if (strcmp(typ, "Digits") == 0) {
        bool indiv = false;
        while ((st = velri_json_next_member(r, &it, &k, &more)) == VELRI_RC_OK && more) {
            if (velri_json_str_eq(k, "type")) {
                if (velri_json_skip(r) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
            } else if (velri_json_str_eq(k, "individual_digits")) {
                if (velri_json_read_bool(r, &indiv) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
            } else {
                char kb[64];
                format_key_str(k, kb);
                velri_set_errf(err_msg, err_cap,
                               "tokenizer: unknown key '%s' on Digits pre_tokenizer", kb);
                return VELRI_RC_ERR_UNSUPPORTED;
            }
        }
        if (st != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
        velri_tok_pretok *pt = (velri_tok_pretok *)calloc(1U, sizeof(*pt));
        if (!pt) return VELRI_RC_ERR_NOMEM;
        pt->kind = VELRI_PT_DIGITS;
        pt->u.digits.individual_digits = indiv;
        *out_pt = pt;
        return VELRI_RC_OK;
    }

    if (strcmp(typ, "Whitespace") == 0 || strcmp(typ, "WhitespaceSplit") == 0 ||
        strcmp(typ, "UnicodeScripts") == 0 || strcmp(typ, "BertPreTokenizer") == 0) {
        while ((st = velri_json_next_member(r, &it, &k, &more)) == VELRI_RC_OK && more) {
            if (velri_json_str_eq(k, "type")) {
                if (velri_json_skip(r) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
            } else {
                char kb[64];
                format_key_str(k, kb);
                velri_set_errf(err_msg, err_cap, "tokenizer: unknown key '%s' on %s pre_tokenizer",
                               kb, typ);
                return VELRI_RC_ERR_UNSUPPORTED;
            }
        }
        if (st != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;

        if (strcmp(typ, "BertPreTokenizer") == 0) {
            /* Desugar BertPreTokenizer -> Sequence([WhitespaceSplit, Punctuation(Isolated)]). */
            velri_tok_pretok *seq = (velri_tok_pretok *)calloc(1U, sizeof(*seq));
            velri_tok_pretok *ws = (velri_tok_pretok *)calloc(1U, sizeof(*ws));
            velri_tok_pretok *pu = (velri_tok_pretok *)calloc(1U, sizeof(*pu));
            if (!seq || !ws || !pu) {
                free(seq);
                free(ws);
                free(pu);
                return VELRI_RC_ERR_NOMEM;
            }
            seq->kind = VELRI_PT_SEQUENCE;
            seq->u.seq.items = (velri_tok_pretok **)calloc(2U, sizeof(*seq->u.seq.items));
            if (!seq->u.seq.items) {
                free(seq);
                free(ws);
                free(pu);
                return VELRI_RC_ERR_NOMEM;
            }
            ws->kind = VELRI_PT_WHITESPACE_SPLIT;
            pu->kind = VELRI_PT_PUNCTUATION;
            pu->u.punctuation.behavior = VELRI_SPLIT_ISOLATED;
            seq->u.seq.items[0] = ws;
            seq->u.seq.items[1] = pu;
            seq->u.seq.count = 2U;
            *out_pt = seq;
            return VELRI_RC_OK;
        }

        velri_tok_pretok *pt = (velri_tok_pretok *)calloc(1U, sizeof(*pt));
        if (!pt) return VELRI_RC_ERR_NOMEM;
        if (strcmp(typ, "Whitespace") == 0) {
            rc = velri_tok_pretok_init_whitespace(pt, err_msg, err_cap);
            if (rc != VELRI_RC_OK) {
                velri_tok_pretok_free(pt);
                return rc;
            }
        } else if (strcmp(typ, "WhitespaceSplit") == 0) {
            pt->kind = VELRI_PT_WHITESPACE_SPLIT;
        } else {
            pt->kind = VELRI_PT_UNICODE_SCRIPTS;
        }
        *out_pt = pt;
        return VELRI_RC_OK;
    }

    if (strcmp(typ, "Punctuation") == 0) {
        velri_tok_split_behavior behavior = VELRI_SPLIT_ISOLATED;
        while ((st = velri_json_next_member(r, &it, &k, &more)) == VELRI_RC_OK && more) {
            if (velri_json_str_eq(k, "type")) {
                if (velri_json_skip(r) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
            } else if (velri_json_str_eq(k, "behavior")) {
                char bstr[32];
                size_t blen = 0U;
                if (velri_json_read_string_buf(r, bstr, sizeof(bstr), &blen) != VELRI_RC_OK) {
                    return VELRI_RC_ERR_INVALID;
                }
                rc = parse_split_behavior(bstr, &behavior, err_msg, err_cap);
                if (rc != VELRI_RC_OK) return rc;
            } else {
                char kb[64];
                format_key_str(k, kb);
                velri_set_errf(err_msg, err_cap,
                               "tokenizer: unknown key '%s' on Punctuation pre_tokenizer", kb);
                return VELRI_RC_ERR_UNSUPPORTED;
            }
        }
        if (st != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
        velri_tok_pretok *pt = (velri_tok_pretok *)calloc(1U, sizeof(*pt));
        if (!pt) return VELRI_RC_ERR_NOMEM;
        pt->kind = VELRI_PT_PUNCTUATION;
        pt->u.punctuation.behavior = behavior;
        *out_pt = pt;
        return VELRI_RC_OK;
    }

    if (strcmp(typ, "CharDelimiterSplit") == 0) {
        char delim[8] = {0};
        size_t dlen = 0U;
        bool has_delim = false;
        while ((st = velri_json_next_member(r, &it, &k, &more)) == VELRI_RC_OK && more) {
            if (velri_json_str_eq(k, "type")) {
                if (velri_json_skip(r) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
            } else if (velri_json_str_eq(k, "delimiter")) {
                if (velri_json_read_string_buf(r, delim, sizeof(delim), &dlen) != VELRI_RC_OK) {
                    return VELRI_RC_ERR_INVALID;
                }
                has_delim = true;
            } else {
                char kb[64];
                format_key_str(k, kb);
                velri_set_errf(err_msg, err_cap,
                               "tokenizer: unknown key '%s' on CharDelimiterSplit", kb);
                return VELRI_RC_ERR_UNSUPPORTED;
            }
        }
        if (st != VELRI_RC_OK || !has_delim || dlen == 0U || dlen > 4U) {
            return VELRI_RC_ERR_INVALID;
        }
        uint32_t cp = 0U;
        size_t step = 0U;
        if (!velri_tok_utf8_decode_cp(delim, dlen, &cp, &step) || step != dlen) {
            return VELRI_RC_ERR_INVALID;
        }
        velri_tok_pretok *pt = (velri_tok_pretok *)calloc(1U, sizeof(*pt));
        if (!pt) return VELRI_RC_ERR_NOMEM;
        pt->kind = VELRI_PT_CHAR_DELIM_SPLIT;
        pt->u.char_delim.delimiter_cp = cp;
        memcpy(pt->u.char_delim.delimiter_utf8, delim, dlen);
        pt->u.char_delim.delimiter_len = dlen;
        *out_pt = pt;
        return VELRI_RC_OK;
    }

    if (strcmp(typ, "FixedLength") == 0) {
        int64_t flen = 0;
        bool has_len = false;
        while ((st = velri_json_next_member(r, &it, &k, &more)) == VELRI_RC_OK && more) {
            if (velri_json_str_eq(k, "type")) {
                if (velri_json_skip(r) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
            } else if (velri_json_str_eq(k, "length")) {
                if (velri_json_read_i64(r, &flen) != VELRI_RC_OK || flen <= 0) {
                    return VELRI_RC_ERR_INVALID;
                }
                has_len = true;
            } else {
                char kb[64];
                format_key_str(k, kb);
                velri_set_errf(err_msg, err_cap, "tokenizer: unknown key '%s' on FixedLength", kb);
                return VELRI_RC_ERR_UNSUPPORTED;
            }
        }
        if (st != VELRI_RC_OK || !has_len) return VELRI_RC_ERR_INVALID;
        velri_tok_pretok *pt = (velri_tok_pretok *)calloc(1U, sizeof(*pt));
        if (!pt) return VELRI_RC_ERR_NOMEM;
        pt->kind = VELRI_PT_FIXED_LENGTH;
        pt->u.fixed_length.length = (size_t)flen;
        *out_pt = pt;
        return VELRI_RC_OK;
    }

    velri_set_errf(err_msg, err_cap, "tokenizer: unsupported pre_tokenizer type '%s'", typ);
    return VELRI_RC_ERR_UNSUPPORTED;
}

/* ============================================================================
 * Post-Processor Parser (Sequence, TemplateProcessing, ByteLevel + Desugared Bert/Roberta)
 * ============================================================================ */

typedef struct {
    char *key;
    int32_t *ids;
    size_t num_ids;
} pp_special_entry;

typedef struct {
    bool is_special;
    uint8_t seq_id;
    uint32_t type_id;
    char *special_name;
} pp_raw_piece;

static void free_pp_raw(pp_raw_piece *arr, size_t n) {
    if (!arr) return;
    for (size_t i = 0U; i < n; ++i) free(arr[i].special_name);
    free(arr);
}

static velri_rc parse_template_piece_array(velri_json_reader *r, pp_raw_piece **out_arr,
                                           size_t *out_n, char *err_msg, size_t err_cap) {
    *out_arr = nullptr;
    *out_n = 0U;
    velri_json_iter ait;
    if (velri_json_begin_array(r, &ait) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
    pp_raw_piece *arr = nullptr;
    size_t n = 0U, cap = 0U;
    bool amore = false;
    velri_rc st;
    while ((st = velri_json_next_elem(r, &ait, &amore)) == VELRI_RC_OK && amore) {
        velri_json_iter oit;
        if (velri_json_begin_object(r, &oit) != VELRI_RC_OK) {
            free_pp_raw(arr, n);
            return VELRI_RC_ERR_INVALID;
        }
        bool omore = false;
        velri_json_str ok;
        bool got_one = false;
        pp_raw_piece piece = {0};
        while ((st = velri_json_next_member(r, &oit, &ok, &omore)) == VELRI_RC_OK && omore) {
            if (got_one) {
                free(piece.special_name);
                free_pp_raw(arr, n);
                return VELRI_RC_ERR_INVALID;
            }
            bool is_sp = false;
            if (velri_json_str_eq(ok, "SpecialToken")) {
                is_sp = true;
            } else if (velri_json_str_eq(ok, "Sequence")) {
                is_sp = false;
            } else {
                char kb[64];
                format_key_str(ok, kb);
                free_pp_raw(arr, n);
                velri_set_errf(err_msg, err_cap,
                               "tokenizer: unsupported TemplateProcessing piece '%s'", kb);
                return VELRI_RC_ERR_UNSUPPORTED;
            }
            velri_json_iter iit;
            if (velri_json_begin_object(r, &iit) != VELRI_RC_OK) {
                free_pp_raw(arr, n);
                return VELRI_RC_ERR_INVALID;
            }
            piece.is_special = is_sp;
            bool imore = false;
            velri_json_str ik;
            bool has_id = false;
            while ((st = velri_json_next_member(r, &iit, &ik, &imore)) == VELRI_RC_OK && imore) {
                if (velri_json_str_eq(ik, "id")) {
                    velri_json_str ids;
                    if (velri_json_read_string(r, &ids) != VELRI_RC_OK) {
                        free(piece.special_name);
                        free_pp_raw(arr, n);
                        return VELRI_RC_ERR_INVALID;
                    }
                    if (is_sp) {
                        size_t slen = 0U;
                        free(piece.special_name);
                        piece.special_name = nullptr;
                        velri_rc rc = decode_json_alloc(ids, &piece.special_name, &slen);
                        if (rc != VELRI_RC_OK) {
                            free_pp_raw(arr, n);
                            return rc;
                        }
                    } else {
                        if (velri_json_str_eq(ids, "A")) {
                            piece.seq_id = 0U;
                        } else if (velri_json_str_eq(ids, "B")) {
                            piece.seq_id = 1U;
                        } else {
                            free_pp_raw(arr, n);
                            return VELRI_RC_ERR_INVALID;
                        }
                    }
                    has_id = true;
                } else if (velri_json_str_eq(ik, "type_id")) {
                    int64_t tid = 0;
                    if (velri_json_read_i64(r, &tid) != VELRI_RC_OK || tid < 0 ||
                        tid > UINT32_MAX) {
                        free(piece.special_name);
                        free_pp_raw(arr, n);
                        return VELRI_RC_ERR_INVALID;
                    }
                    piece.type_id = (uint32_t)tid;
                } else {
                    char kb[64];
                    format_key_str(ik, kb);
                    free(piece.special_name);
                    free_pp_raw(arr, n);
                    velri_set_errf(err_msg, err_cap,
                                   "tokenizer: unknown key '%s' in TemplateProcessing item", kb);
                    return VELRI_RC_ERR_UNSUPPORTED;
                }
            }
            if (st != VELRI_RC_OK || !has_id) {
                free(piece.special_name);
                free_pp_raw(arr, n);
                return VELRI_RC_ERR_INVALID;
            }
            got_one = true;
        }
        if (st != VELRI_RC_OK || !got_one) {
            free(piece.special_name);
            free_pp_raw(arr, n);
            return VELRI_RC_ERR_INVALID;
        }
        if (n == cap) {
            size_t nc = cap ? cap * 2U : 8U;
            pp_raw_piece *na = (pp_raw_piece *)realloc(arr, nc * sizeof(*na));
            if (!na) {
                free(piece.special_name);
                free_pp_raw(arr, n);
                return VELRI_RC_ERR_NOMEM;
            }
            arr = na;
            cap = nc;
        }
        arr[n++] = piece;
    }
    if (st != VELRI_RC_OK) {
        free_pp_raw(arr, n);
        return VELRI_RC_ERR_INVALID;
    }
    *out_arr = arr;
    *out_n = n;
    return VELRI_RC_OK;
}

static velri_rc resolve_pp_pieces(const pp_raw_piece *raw, size_t n,
                                  const pp_special_entry *specs, size_t n_specs,
                                  velri_tok_pp_piece **out_pieces, char *err_msg, size_t err_cap) {
    *out_pieces = nullptr;
    if (n == 0U) return VELRI_RC_OK;
    velri_tok_pp_piece *res = (velri_tok_pp_piece *)calloc(n, sizeof(*res));
    if (!res) return VELRI_RC_ERR_NOMEM;
    for (size_t i = 0U; i < n; ++i) {
        res[i].is_special = raw[i].is_special;
        res[i].seq_id = raw[i].seq_id;
        res[i].type_id = raw[i].type_id;
        if (raw[i].is_special) {
            const pp_special_entry *found = nullptr;
            for (size_t s = 0U; s < n_specs; ++s) {
                if (strcmp(specs[s].key, raw[i].special_name) == 0) {
                    found = &specs[s];
                    break;
                }
            }
            if (!found) {
                velri_set_errf(err_msg, err_cap,
                               "tokenizer: TemplateProcessing references unknown special token '%s'",
                               raw[i].special_name);
                for (size_t j = 0U; j < i; ++j) free(res[j].special_ids);
                free(res);
                return VELRI_RC_ERR_INVALID;
            }
            if (found->num_ids > 0U) {
                res[i].special_ids = (int32_t *)malloc(found->num_ids * sizeof(int32_t));
                if (!res[i].special_ids) {
                    for (size_t j = 0U; j < i; ++j) free(res[j].special_ids);
                    free(res);
                    return VELRI_RC_ERR_NOMEM;
                }
                memcpy(res[i].special_ids, found->ids, found->num_ids * sizeof(int32_t));
                res[i].num_special_ids = found->num_ids;
            }
        }
    }
    *out_pieces = res;
    return VELRI_RC_OK;
}

static velri_rc parse_cls_sep_tuple(velri_json_reader *r, int32_t *out_id) {
    velri_json_iter ait;
    if (velri_json_begin_array(r, &ait) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
    bool more = false;
    /* Element 0: token string */
    if (velri_json_next_elem(r, &ait, &more) != VELRI_RC_OK || !more) return VELRI_RC_ERR_INVALID;
    if (velri_json_peek(r) != VELRI_JSON_STRING || velri_json_skip(r) != VELRI_RC_OK) {
        return VELRI_RC_ERR_INVALID;
    }
    /* Element 1: token ID */
    if (velri_json_next_elem(r, &ait, &more) != VELRI_RC_OK || !more) return VELRI_RC_ERR_INVALID;
    int64_t vid = -1;
    if (velri_json_read_i64(r, &vid) != VELRI_RC_OK || vid < 0 || vid > INT32_MAX) {
        return VELRI_RC_ERR_INVALID;
    }
    /* End of 2-tuple */
    if (velri_json_next_elem(r, &ait, &more) != VELRI_RC_OK || more) return VELRI_RC_ERR_INVALID;
    *out_id = (int32_t)vid;
    return VELRI_RC_OK;
}

static velri_rc make_pp_special_piece(velri_tok_pp_piece *dst, int32_t id, uint32_t type_id) {
    dst->is_special = true;
    dst->seq_id = 0U;
    dst->type_id = type_id;
    dst->special_ids = (int32_t *)malloc(sizeof(int32_t));
    if (!dst->special_ids) return VELRI_RC_ERR_NOMEM;
    dst->special_ids[0] = id;
    dst->num_special_ids = 1U;
    return VELRI_RC_OK;
}

static velri_rc parse_postproc(velri_json_reader *r, uint32_t depth, velri_tok_postproc **out_pp,
                               char *err_msg, size_t err_cap) {
    *out_pp = nullptr;
    if (depth > HF_MAX_PIPE_DEPTH) {
        velri_set_errf(err_msg, err_cap, "tokenizer: post_processor nesting too deep");
        return VELRI_RC_ERR_INVALID;
    }
    velri_json_type vt = velri_json_peek(r);
    if (vt == VELRI_JSON_NULL) return velri_json_read_null(r);
    if (vt != VELRI_JSON_OBJECT) {
        velri_set_errf(err_msg, err_cap, "tokenizer: post_processor must be object or null");
        return VELRI_RC_ERR_INVALID;
    }

    char typ[64];
    bool has_type = false;
    velri_rc rc = peek_object_type(r, typ, sizeof(typ), &has_type);
    if (rc != VELRI_RC_OK || !has_type) {
        velri_set_errf(err_msg, err_cap, "tokenizer: post_processor missing 'type'");
        return VELRI_RC_ERR_INVALID;
    }

    velri_json_iter it;
    if (velri_json_begin_object(r, &it) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
    bool more = false;
    velri_json_str k;
    velri_rc st;

    if (strcmp(typ, "Sequence") == 0) {
        velri_tok_postproc *pp = (velri_tok_postproc *)calloc(1U, sizeof(*pp));
        if (!pp) return VELRI_RC_ERR_NOMEM;
        pp->kind = VELRI_PP_SEQUENCE;
        size_t cap = 0U;
        while ((st = velri_json_next_member(r, &it, &k, &more)) == VELRI_RC_OK && more) {
            if (velri_json_str_eq(k, "type")) {
                if (velri_json_skip(r) != VELRI_RC_OK) { rc = VELRI_RC_ERR_INVALID; goto pp_seq_f; }
            } else if (velri_json_str_eq(k, "processors")) {
                velri_json_iter ait;
                if (velri_json_begin_array(r, &ait) != VELRI_RC_OK) {
                    rc = VELRI_RC_ERR_INVALID;
                    goto pp_seq_f;
                }
                bool amore = false;
                while ((st = velri_json_next_elem(r, &ait, &amore)) == VELRI_RC_OK && amore) {
                    velri_tok_postproc *child = nullptr;
                    rc = parse_postproc(r, depth + 1U, &child, err_msg, err_cap);
                    if (rc != VELRI_RC_OK) goto pp_seq_f;
                    if (!child) continue;
                    if (pp->u.seq.count == cap) {
                        size_t nc = cap ? cap * 2U : 4U;
                        velri_tok_postproc **ni =
                            (velri_tok_postproc **)realloc(pp->u.seq.items, nc * sizeof(*ni));
                        if (!ni) {
                            velri_tok_postproc_free(child);
                            rc = VELRI_RC_ERR_NOMEM;
                            goto pp_seq_f;
                        }
                        pp->u.seq.items = ni;
                        cap = nc;
                    }
                    pp->u.seq.items[pp->u.seq.count++] = child;
                }
                if (st != VELRI_RC_OK) { rc = VELRI_RC_ERR_INVALID; goto pp_seq_f; }
            } else {
                char kb[64];
                format_key_str(k, kb);
                velri_set_errf(err_msg, err_cap,
                               "tokenizer: unknown key '%s' on Sequence post_processor", kb);
                rc = VELRI_RC_ERR_UNSUPPORTED;
                goto pp_seq_f;
            }
        }
        if (st != VELRI_RC_OK) { rc = VELRI_RC_ERR_INVALID; goto pp_seq_f; }
        *out_pp = pp;
        return VELRI_RC_OK;
    pp_seq_f:
        velri_tok_postproc_free(pp);
        return rc;
    }

    if (strcmp(typ, "ByteLevel") == 0) {
        bool aps = true, trim = true, use_re = true;
        while ((st = velri_json_next_member(r, &it, &k, &more)) == VELRI_RC_OK && more) {
            if (velri_json_str_eq(k, "type")) {
                if (velri_json_skip(r) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
            } else if (velri_json_str_eq(k, "add_prefix_space")) {
                if (velri_json_read_bool(r, &aps) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
            } else if (velri_json_str_eq(k, "trim_offsets")) {
                if (velri_json_read_bool(r, &trim) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
            } else if (velri_json_str_eq(k, "use_regex")) {
                if (velri_json_read_bool(r, &use_re) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
            } else {
                char kb[64];
                format_key_str(k, kb);
                velri_set_errf(err_msg, err_cap,
                               "tokenizer: unknown key '%s' on ByteLevel post_processor", kb);
                return VELRI_RC_ERR_UNSUPPORTED;
            }
        }
        if (st != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
        velri_tok_postproc *pp = (velri_tok_postproc *)calloc(1U, sizeof(*pp));
        if (!pp) return VELRI_RC_ERR_NOMEM;
        pp->kind = VELRI_PP_BYTE_LEVEL;
        pp->u.byte_level.add_prefix_space = aps;
        pp->u.byte_level.trim_offsets = trim;
        pp->u.byte_level.use_regex = use_re;
        *out_pp = pp;
        return VELRI_RC_OK;
    }

    if (strcmp(typ, "TemplateProcessing") == 0) {
        pp_raw_piece *raw_single = nullptr;
        size_t n_single = 0U;
        pp_raw_piece *raw_pair = nullptr;
        size_t n_pair = 0U;
        pp_special_entry *specs = nullptr;
        size_t n_specs = 0U, cap_specs = 0U;

        while ((st = velri_json_next_member(r, &it, &k, &more)) == VELRI_RC_OK && more) {
            if (velri_json_str_eq(k, "type")) {
                if (velri_json_skip(r) != VELRI_RC_OK) { rc = VELRI_RC_ERR_INVALID; goto tp_f; }
            } else if (velri_json_str_eq(k, "single")) {
                free_pp_raw(raw_single, n_single);
                raw_single = nullptr;
                n_single = 0U;
                rc = parse_template_piece_array(r, &raw_single, &n_single, err_msg, err_cap);
                if (rc != VELRI_RC_OK) goto tp_f;
            } else if (velri_json_str_eq(k, "pair")) {
                free_pp_raw(raw_pair, n_pair);
                raw_pair = nullptr;
                n_pair = 0U;
                if (velri_json_peek(r) == VELRI_JSON_NULL) {
                    if (velri_json_read_null(r) != VELRI_RC_OK) {
                        rc = VELRI_RC_ERR_INVALID;
                        goto tp_f;
                    }
                } else {
                    rc = parse_template_piece_array(r, &raw_pair, &n_pair, err_msg, err_cap);
                    if (rc != VELRI_RC_OK) goto tp_f;
                }
            } else if (velri_json_str_eq(k, "special_tokens")) {
                velri_json_iter sit;
                if (velri_json_begin_object(r, &sit) != VELRI_RC_OK) {
                    rc = VELRI_RC_ERR_INVALID;
                    goto tp_f;
                }
                bool smore = false;
                velri_json_str sk;
                while ((st = velri_json_next_member(r, &sit, &sk, &smore)) == VELRI_RC_OK &&
                       smore) {
                    char *skey = nullptr;
                    size_t skey_len = 0U;
                    rc = decode_json_alloc(sk, &skey, &skey_len);
                    if (rc != VELRI_RC_OK) goto tp_f;

                    velri_json_iter eit;
                    if (velri_json_begin_object(r, &eit) != VELRI_RC_OK) {
                        free(skey);
                        rc = VELRI_RC_ERR_INVALID;
                        goto tp_f;
                    }
                    int32_t *sids = nullptr;
                    size_t nsids = 0U, csids = 0U;
                    bool emore = false;
                    velri_json_str ek;
                    while ((st = velri_json_next_member(r, &eit, &ek, &emore)) == VELRI_RC_OK &&
                           emore) {
                        if (velri_json_str_eq(ek, "id") || velri_json_str_eq(ek, "tokens")) {
                            if (velri_json_skip(r) != VELRI_RC_OK) {
                                free(skey);
                                free(sids);
                                rc = VELRI_RC_ERR_INVALID;
                                goto tp_f;
                            }
                        } else if (velri_json_str_eq(ek, "ids")) {
                            velri_json_iter idit;
                            if (velri_json_begin_array(r, &idit) != VELRI_RC_OK) {
                                free(skey);
                                free(sids);
                                rc = VELRI_RC_ERR_INVALID;
                                goto tp_f;
                            }
                            bool idmore = false;
                            while ((st = velri_json_next_elem(r, &idit, &idmore)) == VELRI_RC_OK &&
                                   idmore) {
                                int64_t vid = -1;
                                if (velri_json_read_i64(r, &vid) != VELRI_RC_OK || vid < 0 ||
                                    vid > INT32_MAX) {
                                    free(skey);
                                    free(sids);
                                    rc = VELRI_RC_ERR_INVALID;
                                    goto tp_f;
                                }
                                if (nsids == csids) {
                                    size_t nc = csids ? csids * 2U : 4U;
                                    int32_t *ni = (int32_t *)realloc(sids, nc * sizeof(int32_t));
                                    if (!ni) {
                                        free(skey);
                                        free(sids);
                                        rc = VELRI_RC_ERR_NOMEM;
                                        goto tp_f;
                                    }
                                    sids = ni;
                                    csids = nc;
                                }
                                sids[nsids++] = (int32_t)vid;
                            }
                            if (st != VELRI_RC_OK) {
                                free(skey);
                                free(sids);
                                rc = VELRI_RC_ERR_INVALID;
                                goto tp_f;
                            }
                        } else {
                            char kb[64];
                            format_key_str(ek, kb);
                            free(skey);
                            free(sids);
                            velri_set_errf(err_msg, err_cap,
                                           "tokenizer: unknown key '%s' in special_tokens entry",
                                           kb);
                            rc = VELRI_RC_ERR_UNSUPPORTED;
                            goto tp_f;
                        }
                    }
                    if (st != VELRI_RC_OK) {
                        free(skey);
                        free(sids);
                        rc = VELRI_RC_ERR_INVALID;
                        goto tp_f;
                    }
                    if (n_specs == cap_specs) {
                        size_t nc = cap_specs ? cap_specs * 2U : 8U;
                        pp_special_entry *ns =
                            (pp_special_entry *)realloc(specs, nc * sizeof(*ns));
                        if (!ns) {
                            free(skey);
                            free(sids);
                            rc = VELRI_RC_ERR_NOMEM;
                            goto tp_f;
                        }
                        specs = ns;
                        cap_specs = nc;
                    }
                    specs[n_specs++] = (pp_special_entry){
                        .key = skey,
                        .ids = sids,
                        .num_ids = nsids,
                    };
                }
                if (st != VELRI_RC_OK) { rc = VELRI_RC_ERR_INVALID; goto tp_f; }
            } else {
                char kb[64];
                format_key_str(k, kb);
                velri_set_errf(err_msg, err_cap,
                               "tokenizer: unknown key '%s' on TemplateProcessing", kb);
                rc = VELRI_RC_ERR_UNSUPPORTED;
                goto tp_f;
            }
        }
        if (st != VELRI_RC_OK) { rc = VELRI_RC_ERR_INVALID; goto tp_f; }

        velri_tok_postproc *pp = (velri_tok_postproc *)calloc(1U, sizeof(*pp));
        if (!pp) { rc = VELRI_RC_ERR_NOMEM; goto tp_f; }
        pp->kind = VELRI_PP_TEMPLATE;
        pp->u.tmpl.single_count = n_single;
        pp->u.tmpl.pair_count = n_pair;
        rc = resolve_pp_pieces(raw_single, n_single, specs, n_specs, &pp->u.tmpl.single, err_msg,
                               err_cap);
        if (rc == VELRI_RC_OK) {
            rc = resolve_pp_pieces(raw_pair, n_pair, specs, n_specs, &pp->u.tmpl.pair, err_msg,
                                   err_cap);
        }
        if (rc != VELRI_RC_OK) {
            velri_tok_postproc_free(pp);
            goto tp_f;
        }
        *out_pp = pp;
    tp_f:
        free_pp_raw(raw_single, n_single);
        free_pp_raw(raw_pair, n_pair);
        for (size_t i = 0U; i < n_specs; ++i) {
            free(specs[i].key);
            free(specs[i].ids);
        }
        free(specs);
        return rc;
    }

    /* Desugar legacy `BertProcessing` and `RobertaProcessing` strictly into `TemplateProcessing`. */
    if (strcmp(typ, "BertProcessing") == 0 || strcmp(typ, "RobertaProcessing") == 0) {
        bool is_roberta = (strcmp(typ, "RobertaProcessing") == 0);
        int32_t cls_id = -1, sep_id = -1;
        bool has_cls = false, has_sep = false;
        bool trim_offsets = true, add_prefix_space = true;

        while ((st = velri_json_next_member(r, &it, &k, &more)) == VELRI_RC_OK && more) {
            if (velri_json_str_eq(k, "type")) {
                if (velri_json_skip(r) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
            } else if (velri_json_str_eq(k, "cls")) {
                if (parse_cls_sep_tuple(r, &cls_id) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
                has_cls = true;
            } else if (velri_json_str_eq(k, "sep")) {
                if (parse_cls_sep_tuple(r, &sep_id) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
                has_sep = true;
            } else if (is_roberta && velri_json_str_eq(k, "trim_offsets")) {
                if (velri_json_read_bool(r, &trim_offsets) != VELRI_RC_OK) {
                    return VELRI_RC_ERR_INVALID;
                }
            } else if (is_roberta && velri_json_str_eq(k, "add_prefix_space")) {
                if (velri_json_read_bool(r, &add_prefix_space) != VELRI_RC_OK) {
                    return VELRI_RC_ERR_INVALID;
                }
            } else {
                char kb[64];
                format_key_str(k, kb);
                velri_set_errf(err_msg, err_cap, "tokenizer: unknown key '%s' on %s", kb, typ);
                return VELRI_RC_ERR_UNSUPPORTED;
            }
        }
        if (st != VELRI_RC_OK || !has_cls || !has_sep) return VELRI_RC_ERR_INVALID;
        (void)trim_offsets;
        (void)add_prefix_space;

        velri_tok_postproc *pp = (velri_tok_postproc *)calloc(1U, sizeof(*pp));
        if (!pp) return VELRI_RC_ERR_NOMEM;
        pp->kind = VELRI_PP_TEMPLATE;
        pp->u.tmpl.single_count = 3U;
        pp->u.tmpl.single = (velri_tok_pp_piece *)calloc(3U, sizeof(velri_tok_pp_piece));
        size_t pair_n = is_roberta ? 6U : 5U;
        pp->u.tmpl.pair_count = pair_n;
        pp->u.tmpl.pair = (velri_tok_pp_piece *)calloc(pair_n, sizeof(velri_tok_pp_piece));
        if (!pp->u.tmpl.single || !pp->u.tmpl.pair) {
            velri_tok_postproc_free(pp);
            return VELRI_RC_ERR_NOMEM;
        }
        /* single: [cls, $A, sep] */
        rc = make_pp_special_piece(&pp->u.tmpl.single[0], cls_id, 0U);
        pp->u.tmpl.single[1] = (velri_tok_pp_piece){.is_special = false, .seq_id = 0U, .type_id = 0U};
        if (rc == VELRI_RC_OK) rc = make_pp_special_piece(&pp->u.tmpl.single[2], sep_id, 0U);
        /* pair: Bert=[cls, $A, sep, $B, sep], Roberta=[cls, $A, sep, sep, $B, sep] */
        if (rc == VELRI_RC_OK) rc = make_pp_special_piece(&pp->u.tmpl.pair[0], cls_id, 0U);
        pp->u.tmpl.pair[1] = (velri_tok_pp_piece){.is_special = false, .seq_id = 0U, .type_id = 0U};
        if (rc == VELRI_RC_OK) rc = make_pp_special_piece(&pp->u.tmpl.pair[2], sep_id, 0U);
        if (is_roberta) {
            if (rc == VELRI_RC_OK) rc = make_pp_special_piece(&pp->u.tmpl.pair[3], sep_id, 0U);
            pp->u.tmpl.pair[4] =
                (velri_tok_pp_piece){.is_special = false, .seq_id = 1U, .type_id = 0U};
            if (rc == VELRI_RC_OK) rc = make_pp_special_piece(&pp->u.tmpl.pair[5], sep_id, 0U);
        } else {
            pp->u.tmpl.pair[3] =
                (velri_tok_pp_piece){.is_special = false, .seq_id = 1U, .type_id = 1U};
            if (rc == VELRI_RC_OK) rc = make_pp_special_piece(&pp->u.tmpl.pair[4], sep_id, 1U);
        }
        if (rc != VELRI_RC_OK) {
            velri_tok_postproc_free(pp);
            return rc;
        }
        *out_pp = pp;
        return VELRI_RC_OK;
    }

    velri_set_errf(err_msg, err_cap, "tokenizer: unsupported post_processor type '%s'", typ);
    return VELRI_RC_ERR_UNSUPPORTED;
}

/* ============================================================================
 * Decoder Parser (All 10 Generic Decoders)
 * ============================================================================ */

static velri_rc parse_decoder(velri_json_reader *r, uint32_t depth, velri_tok_decoder **out_dec,
                              char *err_msg, size_t err_cap) {
    *out_dec = nullptr;
    if (depth > HF_MAX_PIPE_DEPTH) {
        velri_set_errf(err_msg, err_cap, "tokenizer: decoder nesting too deep");
        return VELRI_RC_ERR_INVALID;
    }
    velri_json_type vt = velri_json_peek(r);
    if (vt == VELRI_JSON_NULL) return velri_json_read_null(r);
    if (vt != VELRI_JSON_OBJECT) {
        velri_set_errf(err_msg, err_cap, "tokenizer: decoder must be object or null");
        return VELRI_RC_ERR_INVALID;
    }

    char typ[64];
    bool has_type = false;
    velri_rc rc = peek_object_type(r, typ, sizeof(typ), &has_type);
    if (rc != VELRI_RC_OK || !has_type) {
        velri_set_errf(err_msg, err_cap, "tokenizer: decoder missing 'type'");
        return VELRI_RC_ERR_INVALID;
    }

    velri_json_iter it;
    if (velri_json_begin_object(r, &it) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
    bool more = false;
    velri_json_str k;
    velri_rc st;

    if (strcmp(typ, "Sequence") == 0) {
        velri_tok_decoder *dec = (velri_tok_decoder *)calloc(1U, sizeof(*dec));
        if (!dec) return VELRI_RC_ERR_NOMEM;
        dec->kind = VELRI_DEC_IR_SEQUENCE;
        size_t cap = 0U;
        while ((st = velri_json_next_member(r, &it, &k, &more)) == VELRI_RC_OK && more) {
            if (velri_json_str_eq(k, "type")) {
                if (velri_json_skip(r) != VELRI_RC_OK) { rc = VELRI_RC_ERR_INVALID; goto dec_sf; }
            } else if (velri_json_str_eq(k, "decoders")) {
                velri_json_iter ait;
                if (velri_json_begin_array(r, &ait) != VELRI_RC_OK) {
                    rc = VELRI_RC_ERR_INVALID;
                    goto dec_sf;
                }
                bool amore = false;
                while ((st = velri_json_next_elem(r, &ait, &amore)) == VELRI_RC_OK && amore) {
                    velri_tok_decoder *child = nullptr;
                    rc = parse_decoder(r, depth + 1U, &child, err_msg, err_cap);
                    if (rc != VELRI_RC_OK) goto dec_sf;
                    if (!child) continue;
                    if (dec->u.seq.count == cap) {
                        size_t nc = cap ? cap * 2U : 4U;
                        velri_tok_decoder **ni =
                            (velri_tok_decoder **)realloc(dec->u.seq.items, nc * sizeof(*ni));
                        if (!ni) {
                            velri_tok_decoder_free(child);
                            rc = VELRI_RC_ERR_NOMEM;
                            goto dec_sf;
                        }
                        dec->u.seq.items = ni;
                        cap = nc;
                    }
                    dec->u.seq.items[dec->u.seq.count++] = child;
                }
                if (st != VELRI_RC_OK) { rc = VELRI_RC_ERR_INVALID; goto dec_sf; }
            } else {
                char kb[64];
                format_key_str(k, kb);
                velri_set_errf(err_msg, err_cap, "tokenizer: unknown key '%s' on Sequence decoder",
                               kb);
                rc = VELRI_RC_ERR_UNSUPPORTED;
                goto dec_sf;
            }
        }
        if (st != VELRI_RC_OK) { rc = VELRI_RC_ERR_INVALID; goto dec_sf; }
        *out_dec = dec;
        return VELRI_RC_OK;
    dec_sf:
        velri_tok_decoder_free(dec);
        return rc;
    }

    if (strcmp(typ, "ByteFallback") == 0 || strcmp(typ, "Fuse") == 0) {
        while ((st = velri_json_next_member(r, &it, &k, &more)) == VELRI_RC_OK && more) {
            if (velri_json_str_eq(k, "type")) {
                if (velri_json_skip(r) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
            } else {
                char kb[64];
                format_key_str(k, kb);
                velri_set_errf(err_msg, err_cap, "tokenizer: unknown key '%s' on %s decoder", kb,
                               typ);
                return VELRI_RC_ERR_UNSUPPORTED;
            }
        }
        if (st != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
        velri_tok_decoder *dec = (velri_tok_decoder *)calloc(1U, sizeof(*dec));
        if (!dec) return VELRI_RC_ERR_NOMEM;
        dec->kind = (strcmp(typ, "ByteFallback") == 0) ? VELRI_DEC_IR_BYTE_FALLBACK
                                                       : VELRI_DEC_IR_FUSE;
        *out_dec = dec;
        return VELRI_RC_OK;
    }

    if (strcmp(typ, "ByteLevel") == 0) {
        bool aps = true, trim = true, use_re = true;
        while ((st = velri_json_next_member(r, &it, &k, &more)) == VELRI_RC_OK && more) {
            if (velri_json_str_eq(k, "type")) {
                if (velri_json_skip(r) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
            } else if (velri_json_str_eq(k, "add_prefix_space")) {
                if (velri_json_read_bool(r, &aps) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
            } else if (velri_json_str_eq(k, "trim_offsets")) {
                if (velri_json_read_bool(r, &trim) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
            } else if (velri_json_str_eq(k, "use_regex")) {
                if (velri_json_read_bool(r, &use_re) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
            } else {
                char kb[64];
                format_key_str(k, kb);
                velri_set_errf(err_msg, err_cap, "tokenizer: unknown key '%s' on ByteLevel decoder",
                               kb);
                return VELRI_RC_ERR_UNSUPPORTED;
            }
        }
        if (st != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
        velri_tok_decoder *dec = (velri_tok_decoder *)calloc(1U, sizeof(*dec));
        if (!dec) return VELRI_RC_ERR_NOMEM;
        dec->kind = VELRI_DEC_IR_BYTE_LEVEL;
        dec->u.byte_level.add_prefix_space = aps;
        dec->u.byte_level.trim_offsets = trim;
        dec->u.byte_level.use_regex = use_re;
        *out_dec = dec;
        return VELRI_RC_OK;
    }

    if (strcmp(typ, "Metaspace") == 0) {
        char repl[16] = "\xE2\x96\x81";
        size_t repl_len = 3U;
        bool has_scheme = false;
        velri_tok_prepend_scheme scheme = VELRI_PREPEND_ALWAYS;
        bool has_aps = false;
        bool aps = true;

        while ((st = velri_json_next_member(r, &it, &k, &more)) == VELRI_RC_OK && more) {
            if (velri_json_str_eq(k, "type")) {
                if (velri_json_skip(r) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
            } else if (velri_json_str_eq(k, "replacement")) {
                if (velri_json_read_string_buf(r, repl, sizeof(repl), &repl_len) != VELRI_RC_OK) {
                    return VELRI_RC_ERR_INVALID;
                }
            } else if (velri_json_str_eq(k, "str_rep")) {
                char tmp_rep[16];
                size_t tmp_len = 0U;
                if (velri_json_read_string_buf(r, tmp_rep, sizeof(tmp_rep), &tmp_len) !=
                    VELRI_RC_OK) {
                    return VELRI_RC_ERR_INVALID;
                }
            } else if (velri_json_str_eq(k, "prepend_scheme")) {
                char sbuf[32];
                size_t slen = 0U;
                if (velri_json_read_string_buf(r, sbuf, sizeof(sbuf), &slen) != VELRI_RC_OK) {
                    return VELRI_RC_ERR_INVALID;
                }
                rc = parse_prepend_scheme(sbuf, &scheme, err_msg, err_cap);
                if (rc != VELRI_RC_OK) return rc;
                has_scheme = true;
            } else if (velri_json_str_eq(k, "add_prefix_space")) {
                if (velri_json_read_bool(r, &aps) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
                has_aps = true;
            } else if (velri_json_str_eq(k, "split")) {
                bool dummy_split = true;
                if (velri_json_read_bool(r, &dummy_split) != VELRI_RC_OK) {
                    return VELRI_RC_ERR_INVALID;
                }
            } else {
                char kb[64];
                format_key_str(k, kb);
                velri_set_errf(err_msg, err_cap, "tokenizer: unknown key '%s' on Metaspace decoder",
                               kb);
                return VELRI_RC_ERR_UNSUPPORTED;
            }
        }
        if (st != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
        if (!has_scheme && has_aps) {
            scheme = aps ? VELRI_PREPEND_ALWAYS : VELRI_PREPEND_NEVER;
        }
        velri_tok_decoder *dec = (velri_tok_decoder *)calloc(1U, sizeof(*dec));
        if (!dec) return VELRI_RC_ERR_NOMEM;
        dec->kind = VELRI_DEC_IR_METASPACE;
        memcpy(dec->u.metaspace.repl, repl, repl_len);
        dec->u.metaspace.repl[repl_len] = '\0';
        dec->u.metaspace.repl_len = repl_len;
        dec->u.metaspace.prepend_scheme = scheme;
        *out_dec = dec;
        return VELRI_RC_OK;
    }

    if (strcmp(typ, "Replace") == 0) {
        bool is_regex = false;
        bool has_pat = false;
        char *pat = nullptr;
        size_t pat_len = 0U;
        char *content = nullptr;
        size_t content_len = 0U;
        while ((st = velri_json_next_member(r, &it, &k, &more)) == VELRI_RC_OK && more) {
            if (velri_json_str_eq(k, "type")) {
                if (velri_json_skip(r) != VELRI_RC_OK) { rc = VELRI_RC_ERR_INVALID; goto drep_f; }
            } else if (velri_json_str_eq(k, "pattern")) {
                free(pat);
                pat = nullptr;
                rc = parse_pattern_obj(r, &is_regex, &pat, &pat_len, err_msg, err_cap);
                if (rc != VELRI_RC_OK) goto drep_f;
                has_pat = true;
            } else if (velri_json_str_eq(k, "content")) {
                velri_json_str cs;
                if (velri_json_read_string(r, &cs) != VELRI_RC_OK) {
                    rc = VELRI_RC_ERR_INVALID;
                    goto drep_f;
                }
                free(content);
                content = nullptr;
                rc = decode_json_alloc(cs, &content, &content_len);
                if (rc != VELRI_RC_OK) goto drep_f;
            } else {
                char kb[64];
                format_key_str(k, kb);
                velri_set_errf(err_msg, err_cap, "tokenizer: unknown key '%s' on Replace decoder",
                               kb);
                rc = VELRI_RC_ERR_UNSUPPORTED;
                goto drep_f;
            }
        }
        if (st != VELRI_RC_OK || !has_pat) { rc = VELRI_RC_ERR_INVALID; goto drep_f; }
        velri_tok_decoder *dec = (velri_tok_decoder *)calloc(1U, sizeof(*dec));
        if (!dec) { rc = VELRI_RC_ERR_NOMEM; goto drep_f; }
        dec->kind = VELRI_DEC_IR_REPLACE;
        dec->u.replace.is_regex = is_regex;
        dec->u.replace.pattern = pat;
        dec->u.replace.pattern_len = pat_len;
        dec->u.replace.content = content ? content : dup_bytes("", 0U);
        dec->u.replace.content_len = content ? content_len : 0U;
        if (!dec->u.replace.content) {
            velri_tok_decoder_free(dec);
            return VELRI_RC_ERR_NOMEM;
        }
        if (is_regex) {
            rc = velri_tok_onig_compile(pat, pat_len, &dec->u.replace.regex, err_msg, err_cap);
            if (rc != VELRI_RC_OK) {
                velri_tok_decoder_free(dec);
                return rc;
            }
        }
        *out_dec = dec;
        return VELRI_RC_OK;
    drep_f:
        free(pat);
        free(content);
        return rc;
    }

    if (strcmp(typ, "Strip") == 0) {
        char content[16] = " ";
        size_t clen = 1U;
        int64_t start = 0, stop = 0;
        while ((st = velri_json_next_member(r, &it, &k, &more)) == VELRI_RC_OK && more) {
            if (velri_json_str_eq(k, "type")) {
                if (velri_json_skip(r) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
            } else if (velri_json_str_eq(k, "content")) {
                if (velri_json_read_string_buf(r, content, sizeof(content), &clen) != VELRI_RC_OK) {
                    return VELRI_RC_ERR_INVALID;
                }
            } else if (velri_json_str_eq(k, "start")) {
                if (velri_json_read_i64(r, &start) != VELRI_RC_OK || start < 0) {
                    return VELRI_RC_ERR_INVALID;
                }
            } else if (velri_json_str_eq(k, "stop")) {
                if (velri_json_read_i64(r, &stop) != VELRI_RC_OK || stop < 0) {
                    return VELRI_RC_ERR_INVALID;
                }
            } else {
                char kb[64];
                format_key_str(k, kb);
                velri_set_errf(err_msg, err_cap, "tokenizer: unknown key '%s' on Strip decoder", kb);
                return VELRI_RC_ERR_UNSUPPORTED;
            }
        }
        if (st != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
        velri_tok_decoder *dec = (velri_tok_decoder *)calloc(1U, sizeof(*dec));
        if (!dec) return VELRI_RC_ERR_NOMEM;
        dec->kind = VELRI_DEC_IR_STRIP;
        memcpy(dec->u.strip.content, content, clen);
        dec->u.strip.content[clen] = '\0';
        dec->u.strip.content_len = clen;
        dec->u.strip.start = (size_t)start;
        dec->u.strip.stop = (size_t)stop;
        *out_dec = dec;
        return VELRI_RC_OK;
    }

    if (strcmp(typ, "WordPiece") == 0) {
        char *prefix = nullptr;
        size_t prefix_len = 0U;
        bool cleanup = true;
        while ((st = velri_json_next_member(r, &it, &k, &more)) == VELRI_RC_OK && more) {
            if (velri_json_str_eq(k, "type")) {
                if (velri_json_skip(r) != VELRI_RC_OK) { free(prefix); return VELRI_RC_ERR_INVALID; }
            } else if (velri_json_str_eq(k, "prefix")) {
                velri_json_str ps;
                if (velri_json_read_string(r, &ps) != VELRI_RC_OK) {
                    free(prefix);
                    return VELRI_RC_ERR_INVALID;
                }
                free(prefix);
                prefix = nullptr;
                rc = decode_json_alloc(ps, &prefix, &prefix_len);
                if (rc != VELRI_RC_OK) return rc;
            } else if (velri_json_str_eq(k, "cleanup")) {
                if (velri_json_read_bool(r, &cleanup) != VELRI_RC_OK) {
                    free(prefix);
                    return VELRI_RC_ERR_INVALID;
                }
            } else {
                char kb[64];
                format_key_str(k, kb);
                free(prefix);
                velri_set_errf(err_msg, err_cap, "tokenizer: unknown key '%s' on WordPiece decoder",
                               kb);
                return VELRI_RC_ERR_UNSUPPORTED;
            }
        }
        if (st != VELRI_RC_OK) { free(prefix); return VELRI_RC_ERR_INVALID; }
        velri_tok_decoder *dec = (velri_tok_decoder *)calloc(1U, sizeof(*dec));
        if (!dec) { free(prefix); return VELRI_RC_ERR_NOMEM; }
        dec->kind = VELRI_DEC_IR_WORDPIECE;
        dec->u.wordpiece.prefix = prefix ? prefix : dup_bytes("##", 2U);
        dec->u.wordpiece.prefix_len = prefix ? prefix_len : 2U;
        if (!dec->u.wordpiece.prefix) {
            velri_tok_decoder_free(dec);
            return VELRI_RC_ERR_NOMEM;
        }
        dec->u.wordpiece.cleanup = cleanup;
        *out_dec = dec;
        return VELRI_RC_OK;
    }

    if (strcmp(typ, "BPEDecoder") == 0) {
        char *suffix = nullptr;
        size_t suffix_len = 0U;
        while ((st = velri_json_next_member(r, &it, &k, &more)) == VELRI_RC_OK && more) {
            if (velri_json_str_eq(k, "type")) {
                if (velri_json_skip(r) != VELRI_RC_OK) { free(suffix); return VELRI_RC_ERR_INVALID; }
            } else if (velri_json_str_eq(k, "suffix")) {
                velri_json_str ss;
                if (velri_json_read_string(r, &ss) != VELRI_RC_OK) {
                    free(suffix);
                    return VELRI_RC_ERR_INVALID;
                }
                free(suffix);
                suffix = nullptr;
                rc = decode_json_alloc(ss, &suffix, &suffix_len);
                if (rc != VELRI_RC_OK) return rc;
            } else {
                char kb[64];
                format_key_str(k, kb);
                free(suffix);
                velri_set_errf(err_msg, err_cap, "tokenizer: unknown key '%s' on BPEDecoder", kb);
                return VELRI_RC_ERR_UNSUPPORTED;
            }
        }
        if (st != VELRI_RC_OK) { free(suffix); return VELRI_RC_ERR_INVALID; }
        velri_tok_decoder *dec = (velri_tok_decoder *)calloc(1U, sizeof(*dec));
        if (!dec) { free(suffix); return VELRI_RC_ERR_NOMEM; }
        dec->kind = VELRI_DEC_IR_BPE;
        dec->u.bpe.suffix = suffix ? suffix : dup_bytes("</w>", 4U);
        dec->u.bpe.suffix_len = suffix ? suffix_len : 4U;
        if (!dec->u.bpe.suffix) {
            velri_tok_decoder_free(dec);
            return VELRI_RC_ERR_NOMEM;
        }
        *out_dec = dec;
        return VELRI_RC_OK;
    }

    if (strcmp(typ, "CTC") == 0) {
        char *pad = nullptr, *delim = nullptr;
        size_t pad_len = 0U, delim_len = 0U;
        bool cleanup = true;
        while ((st = velri_json_next_member(r, &it, &k, &more)) == VELRI_RC_OK && more) {
            if (velri_json_str_eq(k, "type")) {
                if (velri_json_skip(r) != VELRI_RC_OK) { rc = VELRI_RC_ERR_INVALID; goto ctc_f; }
            } else if (velri_json_str_eq(k, "pad_token")) {
                velri_json_str ps;
                if (velri_json_read_string(r, &ps) != VELRI_RC_OK) {
                    rc = VELRI_RC_ERR_INVALID;
                    goto ctc_f;
                }
                free(pad);
                pad = nullptr;
                rc = decode_json_alloc(ps, &pad, &pad_len);
                if (rc != VELRI_RC_OK) goto ctc_f;
            } else if (velri_json_str_eq(k, "word_delimiter_token")) {
                velri_json_str ds;
                if (velri_json_read_string(r, &ds) != VELRI_RC_OK) {
                    rc = VELRI_RC_ERR_INVALID;
                    goto ctc_f;
                }
                free(delim);
                delim = nullptr;
                rc = decode_json_alloc(ds, &delim, &delim_len);
                if (rc != VELRI_RC_OK) goto ctc_f;
            } else if (velri_json_str_eq(k, "cleanup")) {
                if (velri_json_read_bool(r, &cleanup) != VELRI_RC_OK) {
                    rc = VELRI_RC_ERR_INVALID;
                    goto ctc_f;
                }
            } else {
                char kb[64];
                format_key_str(k, kb);
                velri_set_errf(err_msg, err_cap, "tokenizer: unknown key '%s' on CTC decoder", kb);
                rc = VELRI_RC_ERR_UNSUPPORTED;
                goto ctc_f;
            }
        }
        if (st != VELRI_RC_OK) { rc = VELRI_RC_ERR_INVALID; goto ctc_f; }
        velri_tok_decoder *dec = (velri_tok_decoder *)calloc(1U, sizeof(*dec));
        if (!dec) { rc = VELRI_RC_ERR_NOMEM; goto ctc_f; }
        dec->kind = VELRI_DEC_IR_CTC;
        dec->u.ctc.pad_token = pad ? pad : dup_bytes("<pad>", 5U);
        dec->u.ctc.pad_len = pad ? pad_len : 5U;
        dec->u.ctc.word_delimiter_token = delim ? delim : dup_bytes("|", 1U);
        dec->u.ctc.delim_len = delim ? delim_len : 1U;
        if (!dec->u.ctc.pad_token || !dec->u.ctc.word_delimiter_token) {
            velri_tok_decoder_free(dec);
            return VELRI_RC_ERR_NOMEM;
        }
        dec->u.ctc.cleanup = cleanup;
        *out_dec = dec;
        return VELRI_RC_OK;
    ctc_f:
        free(pad);
        free(delim);
        return rc;
    }

    velri_set_errf(err_msg, err_cap, "tokenizer: unsupported decoder type '%s'", typ);
    return VELRI_RC_ERR_UNSUPPORTED;
}

/* ============================================================================
 * Model Parser (Tagged + Legacy Serde-Untagged BPE, Unigram, WordPiece, WordLevel)
 * ============================================================================ */

typedef struct {
    uint32_t a_off;
    uint32_t a_len;
    uint32_t b_off;
    uint32_t b_len;
} raw_merge_pair;

typedef struct {
    raw_merge_pair *merges;
    size_t n_merges;
    size_t cap_merges;
    char *merge_arena;
    size_t arena_len;
    size_t arena_cap;

    double *uni_scores;
    uint32_t uni_count;
    uint32_t uni_cap;
    int32_t uni_unk_id;
    bool uni_byte_fallback;

    char *unk_token;
    size_t unk_len;
} model_parse_tmp;

static void model_parse_tmp_free(model_parse_tmp *t) {
    if (!t) return;
    free(t->merges);
    free(t->merge_arena);
    free(t->uni_scores);
    free(t->unk_token);
    memset(t, 0, sizeof(*t));
}

static velri_rc mtmp_arena_push(model_parse_tmp *t, const char *s, size_t len, uint32_t *out_off) {
    if (len > UINT32_MAX || t->arena_len > (size_t)UINT32_MAX - len) {
        return VELRI_RC_ERR_OVERFLOW;
    }
    size_t need = t->arena_len + len;
    if (need > t->arena_cap) {
        size_t nc = t->arena_cap ? t->arena_cap * 2U : 16384U;
        while (nc < need) {
            if (nc > SIZE_MAX / 2U) return VELRI_RC_ERR_OVERFLOW;
            nc *= 2U;
        }
        char *na = (char *)realloc(t->merge_arena, nc);
        if (!na) return VELRI_RC_ERR_NOMEM;
        t->merge_arena = na;
        t->arena_cap = nc;
    }
    uint32_t off = (uint32_t)t->arena_len;
    if (len > 0U && s) memcpy(t->merge_arena + off, s, len);
    t->arena_len = need;
    *out_off = off;
    return VELRI_RC_OK;
}

static velri_rc mtmp_push_merge(model_parse_tmp *t, const char *a, size_t alen, const char *b,
                                size_t blen) {
    uint32_t ao = 0U, bo = 0U;
    velri_rc rc = mtmp_arena_push(t, a, alen, &ao);
    if (rc == VELRI_RC_OK) rc = mtmp_arena_push(t, b, blen, &bo);
    if (rc != VELRI_RC_OK) return rc;
    if (t->n_merges == t->cap_merges) {
        size_t nc = t->cap_merges ? t->cap_merges * 2U : 4096U;
        if (nc > SIZE_MAX / sizeof(raw_merge_pair)) return VELRI_RC_ERR_OVERFLOW;
        raw_merge_pair *nm = (raw_merge_pair *)realloc(t->merges, nc * sizeof(raw_merge_pair));
        if (!nm) return VELRI_RC_ERR_NOMEM;
        t->merges = nm;
        t->cap_merges = nc;
    }
    t->merges[t->n_merges++] = (raw_merge_pair){
        .a_off = ao,
        .a_len = (uint32_t)alen,
        .b_off = bo,
        .b_len = (uint32_t)blen,
    };
    return VELRI_RC_OK;
}

static velri_rc detect_model_kind(const velri_json_reader *r, velri_tok_model_kind *out_kind,
                                  char *err_msg, size_t err_cap) {
    velri_json_reader scan = *r;
    velri_json_iter it;
    if (velri_json_begin_object(&scan, &it) != VELRI_RC_OK) {
        velri_set_errf(err_msg, err_cap, "tokenizer.model: %s", scan.err_msg);
        return VELRI_RC_ERR_INVALID;
    }
    bool has_type = false;
    char typ[64] = {0};
    velri_json_type vocab_type = VELRI_JSON_INVALID;
    bool has_merges = false;
    bool has_wp_hint = false;

    bool more = false;
    velri_json_str k;
    velri_rc st;
    while ((st = velri_json_next_member(&scan, &it, &k, &more)) == VELRI_RC_OK && more) {
        if (velri_json_str_eq(k, "type")) {
            if (has_type) {
                velri_set_errf(err_msg, err_cap, "tokenizer.model: duplicate 'type' key");
                return VELRI_RC_ERR_INVALID;
            }
            if (velri_json_peek(&scan) != VELRI_JSON_STRING) {
                velri_set_errf(err_msg, err_cap, "tokenizer.model.type must be string");
                return VELRI_RC_ERR_INVALID;
            }
            size_t tlen = 0U;
            if (velri_json_read_string_buf(&scan, typ, sizeof(typ), &tlen) != VELRI_RC_OK) {
                return VELRI_RC_ERR_INVALID;
            }
            has_type = true;
        } else {
            if (velri_json_str_eq(k, "vocab")) vocab_type = velri_json_peek(&scan);
            else if (velri_json_str_eq(k, "merges")) has_merges = true;
            else if (velri_json_str_eq(k, "max_input_chars_per_word") ||
                     velri_json_str_eq(k, "continuing_subword_prefix")) {
                has_wp_hint = true;
            }
            if (velri_json_skip(&scan) != VELRI_RC_OK) {
                velri_set_errf(err_msg, err_cap, "tokenizer.model: %s", scan.err_msg);
                return VELRI_RC_ERR_INVALID;
            }
        }
    }
    if (st != VELRI_RC_OK) {
        velri_set_errf(err_msg, err_cap, "tokenizer.model: %s", scan.err_msg);
        return VELRI_RC_ERR_INVALID;
    }

    if (has_type) {
        if (strcmp(typ, "BPE") == 0) *out_kind = VELRI_MODEL_BPE;
        else if (strcmp(typ, "Unigram") == 0) *out_kind = VELRI_MODEL_UNIGRAM;
        else if (strcmp(typ, "WordPiece") == 0) *out_kind = VELRI_MODEL_WORDPIECE;
        else if (strcmp(typ, "WordLevel") == 0) *out_kind = VELRI_MODEL_WORDLEVEL;
        else {
            velri_set_errf(err_msg, err_cap, "tokenizer: unsupported model type '%s'", typ);
            return VELRI_RC_ERR_UNSUPPORTED;
        }
        return VELRI_RC_OK;
    }

    /* Legacy serde-untagged HF model object: infer strictly from schema structure. */
    if (vocab_type == VELRI_JSON_ARRAY) {
        *out_kind = VELRI_MODEL_UNIGRAM;
    } else if (has_merges) {
        *out_kind = VELRI_MODEL_BPE;
    } else if (has_wp_hint) {
        *out_kind = VELRI_MODEL_WORDPIECE;
    } else if (vocab_type == VELRI_JSON_OBJECT) {
        *out_kind = VELRI_MODEL_WORDLEVEL;
    } else {
        velri_set_errf(err_msg, err_cap, "tokenizer.model: cannot determine model type");
        return VELRI_RC_ERR_INVALID;
    }
    return VELRI_RC_OK;
}

static velri_rc parse_vocab_object(velri_json_reader *r, velri_tok_vocab *vocab, char **scratch,
                                   size_t *scratch_cap, char *err_msg, size_t err_cap) {
    velri_json_iter vit;
    if (velri_json_begin_object(r, &vit) != VELRI_RC_OK) {
        velri_set_errf(err_msg, err_cap, "tokenizer.model.vocab: %s", r->err_msg);
        return VELRI_RC_ERR_INVALID;
    }
    bool vmore = false;
    velri_json_str vk;
    velri_rc st;
    while ((st = velri_json_next_member(r, &vit, &vk, &vmore)) == VELRI_RC_OK && vmore) {
        int64_t vid = -1;
        if (velri_json_read_i64(r, &vid) != VELRI_RC_OK || vid < 0 || vid > INT32_MAX) {
            return VELRI_RC_ERR_INVALID;
        }
        size_t plen = 0U;
        velri_rc rc = decode_json_reuse(vk, scratch, scratch_cap, &plen);
        if (rc != VELRI_RC_OK) return rc;
        rc = velri_tok_vocab_add(vocab, (int32_t)vid, *scratch, plen, true, false, false);
        if (rc != VELRI_RC_OK) return rc;
    }
    return (st == VELRI_RC_OK) ? VELRI_RC_OK : VELRI_RC_ERR_INVALID;
}

static velri_rc parse_model_strict(velri_json_reader *r, struct velri_tokenizer *tok,
                                   model_parse_tmp *tmp, char *err_msg, size_t err_cap) {
    velri_tok_model_kind kind = VELRI_MODEL_BPE;
    velri_rc rc = detect_model_kind(r, &kind, err_msg, err_cap);
    if (rc != VELRI_RC_OK) return rc;

    tok->model.kind = kind;
    if (kind == VELRI_MODEL_BPE) {
        tok->model.u.bpe.unk_id = -1;
    } else if (kind == VELRI_MODEL_UNIGRAM) {
        tmp->uni_unk_id = -1;
        tmp->uni_byte_fallback = false;
    } else if (kind == VELRI_MODEL_WORDPIECE) {
        tok->model.u.wordpiece.unk_id = -1;
        tok->model.u.wordpiece.max_input_chars_per_word = 100U;
    } else if (kind == VELRI_MODEL_WORDLEVEL) {
        tok->model.u.wordlevel.unk_id = -1;
    }

    velri_json_iter it;
    if (velri_json_begin_object(r, &it) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;

    char *scratch = nullptr;
    size_t scratch_cap = 0U;
    char *scratch_b = nullptr;
    size_t scratch_b_cap = 0U;
    bool has_vocab = false;
    bool more = false;
    velri_json_str k;
    velri_rc st;

    while ((st = velri_json_next_member(r, &it, &k, &more)) == VELRI_RC_OK && more) {
        if (velri_json_str_eq(k, "type")) {
            if (velri_json_skip(r) != VELRI_RC_OK) { rc = VELRI_RC_ERR_INVALID; goto done; }
            continue;
        }

        if (kind == VELRI_MODEL_BPE) {
            if (velri_json_str_eq(k, "vocab")) {
                rc = parse_vocab_object(r, &tok->vocab, &scratch, &scratch_cap, err_msg, err_cap);
                if (rc != VELRI_RC_OK) goto done;
                has_vocab = true;
            } else if (velri_json_str_eq(k, "merges")) {
                velri_json_iter mit;
                if (velri_json_begin_array(r, &mit) != VELRI_RC_OK) {
                    rc = VELRI_RC_ERR_INVALID;
                    goto done;
                }
                bool mmore = false;
                while ((st = velri_json_next_elem(r, &mit, &mmore)) == VELRI_RC_OK && mmore) {
                    velri_json_type mt = velri_json_peek(r);
                    if (mt == VELRI_JSON_STRING) {
                        velri_json_str ms;
                        if (velri_json_read_string(r, &ms) != VELRI_RC_OK) {
                            rc = VELRI_RC_ERR_INVALID;
                            goto done;
                        }
                        size_t mlen = 0U;
                        rc = decode_json_reuse(ms, &scratch, &scratch_cap, &mlen);
                        if (rc != VELRI_RC_OK) goto done;
                        const char *sp = (const char *)memchr(scratch, ' ', mlen);
                        if (!sp || sp == scratch || sp + 1 >= scratch + mlen) {
                            rc = VELRI_RC_ERR_INVALID;
                            goto done;
                        }
                        size_t alen = (size_t)(sp - scratch);
                        size_t blen = mlen - alen - 1U;
                        rc = mtmp_push_merge(tmp, scratch, alen, sp + 1, blen);
                        if (rc != VELRI_RC_OK) goto done;
                    } else if (mt == VELRI_JSON_ARRAY) {
                        velri_json_iter pit;
                        if (velri_json_begin_array(r, &pit) != VELRI_RC_OK) {
                            rc = VELRI_RC_ERR_INVALID;
                            goto done;
                        }
                        bool pm = false;
                        velri_json_str sa, sb;
                        if (velri_json_next_elem(r, &pit, &pm) != VELRI_RC_OK || !pm ||
                            velri_json_read_string(r, &sa) != VELRI_RC_OK ||
                            velri_json_next_elem(r, &pit, &pm) != VELRI_RC_OK || !pm ||
                            velri_json_read_string(r, &sb) != VELRI_RC_OK ||
                            velri_json_next_elem(r, &pit, &pm) != VELRI_RC_OK || pm) {
                            rc = VELRI_RC_ERR_INVALID;
                            goto done;
                        }
                        size_t alen = 0U, blen = 0U;
                        rc = decode_json_reuse(sa, &scratch, &scratch_cap, &alen);
                        if (rc == VELRI_RC_OK) {
                            rc = decode_json_reuse(sb, &scratch_b, &scratch_b_cap, &blen);
                        }
                        if (rc != VELRI_RC_OK) goto done;
                        rc = mtmp_push_merge(tmp, scratch, alen, scratch_b, blen);
                        if (rc != VELRI_RC_OK) goto done;
                    } else {
                        rc = VELRI_RC_ERR_INVALID;
                        goto done;
                    }
                }
                if (st != VELRI_RC_OK) { rc = VELRI_RC_ERR_INVALID; goto done; }
            } else if (velri_json_str_eq(k, "dropout")) {
                velri_json_type dt = velri_json_peek(r);
                if (dt == VELRI_JSON_NULL) {
                    if (velri_json_read_null(r) != VELRI_RC_OK) {
                        rc = VELRI_RC_ERR_INVALID;
                        goto done;
                    }
                } else if (dt == VELRI_JSON_NUMBER) {
                    double dv = 0.0;
                    if (velri_json_read_f64(r, &dv) != VELRI_RC_OK) {
                        rc = VELRI_RC_ERR_INVALID;
                        goto done;
                    }
                    if (!isfinite(dv) || dv < 0.0) {
                        velri_set_errf(err_msg, err_cap, "tokenizer: invalid negative BPE dropout");
                        rc = VELRI_RC_ERR_INVALID;
                        goto done;
                    }
                    if (dv > 0.0) {
                        velri_set_errf(err_msg, err_cap,
                                       "tokenizer: non-zero BPE dropout is unsupported");
                        rc = VELRI_RC_ERR_UNSUPPORTED;
                        goto done;
                    }
                } else {
                    rc = VELRI_RC_ERR_INVALID;
                    goto done;
                }
            } else if (velri_json_str_eq(k, "unk_token")) {
                velri_json_type ut = velri_json_peek(r);
                if (ut == VELRI_JSON_NULL) {
                    if (velri_json_read_null(r) != VELRI_RC_OK) {
                        rc = VELRI_RC_ERR_INVALID;
                        goto done;
                    }
                } else if (ut == VELRI_JSON_STRING) {
                    velri_json_str us;
                    if (velri_json_read_string(r, &us) != VELRI_RC_OK) {
                        rc = VELRI_RC_ERR_INVALID;
                        goto done;
                    }
                    free(tmp->unk_token);
                    tmp->unk_token = nullptr;
                    rc = decode_json_alloc(us, &tmp->unk_token, &tmp->unk_len);
                    if (rc != VELRI_RC_OK) goto done;
                } else {
                    rc = VELRI_RC_ERR_INVALID;
                    goto done;
                }
            } else if (velri_json_str_eq(k, "continuing_subword_prefix")) {
                velri_json_type pt = velri_json_peek(r);
                if (pt == VELRI_JSON_NULL) {
                    if (velri_json_read_null(r) != VELRI_RC_OK) {
                        rc = VELRI_RC_ERR_INVALID;
                        goto done;
                    }
                } else if (pt == VELRI_JSON_STRING) {
                    velri_json_str ps;
                    if (velri_json_read_string(r, &ps) != VELRI_RC_OK) {
                        rc = VELRI_RC_ERR_INVALID;
                        goto done;
                    }
                    free(tok->model.u.bpe.continuing_subword_prefix);
                    tok->model.u.bpe.continuing_subword_prefix = nullptr;
                    rc = decode_json_alloc(ps, &tok->model.u.bpe.continuing_subword_prefix,
                                           &tok->model.u.bpe.prefix_len);
                    if (rc != VELRI_RC_OK) goto done;
                } else {
                    rc = VELRI_RC_ERR_INVALID;
                    goto done;
                }
            } else if (velri_json_str_eq(k, "end_of_word_suffix")) {
                velri_json_type stp = velri_json_peek(r);
                if (stp == VELRI_JSON_NULL) {
                    if (velri_json_read_null(r) != VELRI_RC_OK) {
                        rc = VELRI_RC_ERR_INVALID;
                        goto done;
                    }
                } else if (stp == VELRI_JSON_STRING) {
                    velri_json_str ss;
                    if (velri_json_read_string(r, &ss) != VELRI_RC_OK) {
                        rc = VELRI_RC_ERR_INVALID;
                        goto done;
                    }
                    free(tok->model.u.bpe.end_of_word_suffix);
                    tok->model.u.bpe.end_of_word_suffix = nullptr;
                    rc = decode_json_alloc(ss, &tok->model.u.bpe.end_of_word_suffix,
                                           &tok->model.u.bpe.suffix_len);
                    if (rc != VELRI_RC_OK) goto done;
                } else {
                    rc = VELRI_RC_ERR_INVALID;
                    goto done;
                }
            } else if (velri_json_str_eq(k, "fuse_unk")) {
                velri_json_type ft = velri_json_peek(r);
                if (ft == VELRI_JSON_NULL) {
                    if (velri_json_read_null(r) != VELRI_RC_OK) {
                        rc = VELRI_RC_ERR_INVALID;
                        goto done;
                    }
                } else if (velri_json_read_bool(r, &tok->model.u.bpe.fuse_unk) != VELRI_RC_OK) {
                    rc = VELRI_RC_ERR_INVALID;
                    goto done;
                }
            } else if (velri_json_str_eq(k, "byte_fallback")) {
                velri_json_type bt = velri_json_peek(r);
                if (bt == VELRI_JSON_NULL) {
                    if (velri_json_read_null(r) != VELRI_RC_OK) {
                        rc = VELRI_RC_ERR_INVALID;
                        goto done;
                    }
                } else if (velri_json_read_bool(r, &tok->model.u.bpe.byte_fallback) !=
                           VELRI_RC_OK) {
                    rc = VELRI_RC_ERR_INVALID;
                    goto done;
                }
            } else if (velri_json_str_eq(k, "ignore_merges")) {
                velri_json_type it2 = velri_json_peek(r);
                if (it2 == VELRI_JSON_NULL) {
                    if (velri_json_read_null(r) != VELRI_RC_OK) {
                        rc = VELRI_RC_ERR_INVALID;
                        goto done;
                    }
                } else if (velri_json_read_bool(r, &tok->model.u.bpe.ignore_merges) !=
                           VELRI_RC_OK) {
                    rc = VELRI_RC_ERR_INVALID;
                    goto done;
                }
            } else {
                char kb[64];
                format_key_str(k, kb);
                velri_set_errf(err_msg, err_cap, "tokenizer: unknown key '%s' on BPE model", kb);
                rc = VELRI_RC_ERR_UNSUPPORTED;
                goto done;
            }
        } else if (kind == VELRI_MODEL_UNIGRAM) {
            if (velri_json_str_eq(k, "vocab")) {
                velri_json_iter vit;
                if (velri_json_begin_array(r, &vit) != VELRI_RC_OK) {
                    rc = VELRI_RC_ERR_INVALID;
                    goto done;
                }
                bool vmore = false;
                while ((st = velri_json_next_elem(r, &vit, &vmore)) == VELRI_RC_OK && vmore) {
                    velri_json_iter pit;
                    if (velri_json_begin_array(r, &pit) != VELRI_RC_OK) {
                        rc = VELRI_RC_ERR_INVALID;
                        goto done;
                    }
                    bool pm = false;
                    velri_json_str ps;
                    double sc = 0.0;
                    if (velri_json_next_elem(r, &pit, &pm) != VELRI_RC_OK || !pm ||
                        velri_json_read_string(r, &ps) != VELRI_RC_OK ||
                        velri_json_next_elem(r, &pit, &pm) != VELRI_RC_OK || !pm ||
                        velri_json_read_f64(r, &sc) != VELRI_RC_OK ||
                        velri_json_next_elem(r, &pit, &pm) != VELRI_RC_OK || pm) {
                        rc = VELRI_RC_ERR_INVALID;
                        goto done;
                    }
                    size_t plen = 0U;
                    rc = decode_json_reuse(ps, &scratch, &scratch_cap, &plen);
                    if (rc != VELRI_RC_OK) goto done;
                    if (tmp->uni_count >= (uint32_t)INT32_MAX) {
                        rc = VELRI_RC_ERR_OVERFLOW;
                        goto done;
                    }
                    if (tmp->uni_count == tmp->uni_cap) {
                        uint32_t nc = tmp->uni_cap ? tmp->uni_cap * 2U : 4096U;
                        double *ns = (double *)realloc(tmp->uni_scores, (size_t)nc * sizeof(double));
                        if (!ns) {
                            rc = VELRI_RC_ERR_NOMEM;
                            goto done;
                        }
                        tmp->uni_scores = ns;
                        tmp->uni_cap = nc;
                    }
                    int32_t uid = (int32_t)tmp->uni_count;
                    tmp->uni_scores[tmp->uni_count++] = sc;
                    rc = velri_tok_vocab_add(&tok->vocab, uid, scratch, plen, true, false, false);
                    if (rc != VELRI_RC_OK) goto done;
                }
                if (st != VELRI_RC_OK) { rc = VELRI_RC_ERR_INVALID; goto done; }
                has_vocab = true;
            } else if (velri_json_str_eq(k, "unk_id")) {
                velri_json_type ut = velri_json_peek(r);
                if (ut == VELRI_JSON_NULL) {
                    if (velri_json_read_null(r) != VELRI_RC_OK) {
                        rc = VELRI_RC_ERR_INVALID;
                        goto done;
                    }
                    tmp->uni_unk_id = -1;
                } else {
                    int64_t uid = -1;
                    if (velri_json_read_i64(r, &uid) != VELRI_RC_OK || uid < 0 ||
                        uid > INT32_MAX) {
                        rc = VELRI_RC_ERR_INVALID;
                        goto done;
                    }
                    tmp->uni_unk_id = (int32_t)uid;
                }
            } else if (velri_json_str_eq(k, "byte_fallback")) {
                velri_json_type bt = velri_json_peek(r);
                if (bt == VELRI_JSON_NULL) {
                    if (velri_json_read_null(r) != VELRI_RC_OK) {
                        rc = VELRI_RC_ERR_INVALID;
                        goto done;
                    }
                } else if (velri_json_read_bool(r, &tmp->uni_byte_fallback) != VELRI_RC_OK) {
                    rc = VELRI_RC_ERR_INVALID;
                    goto done;
                }
            } else {
                char kb[64];
                format_key_str(k, kb);
                velri_set_errf(err_msg, err_cap, "tokenizer: unknown key '%s' on Unigram model",
                               kb);
                rc = VELRI_RC_ERR_UNSUPPORTED;
                goto done;
            }
        } else if (kind == VELRI_MODEL_WORDPIECE) {
            if (velri_json_str_eq(k, "vocab")) {
                rc = parse_vocab_object(r, &tok->vocab, &scratch, &scratch_cap, err_msg, err_cap);
                if (rc != VELRI_RC_OK) goto done;
                has_vocab = true;
            } else if (velri_json_str_eq(k, "unk_token")) {
                velri_json_str us;
                if (velri_json_read_string(r, &us) != VELRI_RC_OK) {
                    rc = VELRI_RC_ERR_INVALID;
                    goto done;
                }
                free(tmp->unk_token);
                tmp->unk_token = nullptr;
                rc = decode_json_alloc(us, &tmp->unk_token, &tmp->unk_len);
                if (rc != VELRI_RC_OK) goto done;
            } else if (velri_json_str_eq(k, "continuing_subword_prefix")) {
                velri_json_str ps;
                if (velri_json_read_string(r, &ps) != VELRI_RC_OK) {
                    rc = VELRI_RC_ERR_INVALID;
                    goto done;
                }
                free(tok->model.u.wordpiece.continuing_subword_prefix);
                tok->model.u.wordpiece.continuing_subword_prefix = nullptr;
                rc = decode_json_alloc(ps, &tok->model.u.wordpiece.continuing_subword_prefix,
                                       &tok->model.u.wordpiece.prefix_len);
                if (rc != VELRI_RC_OK) goto done;
            } else if (velri_json_str_eq(k, "max_input_chars_per_word")) {
                int64_t mc = 100;
                if (velri_json_read_i64(r, &mc) != VELRI_RC_OK || mc <= 0) {
                    rc = VELRI_RC_ERR_INVALID;
                    goto done;
                }
                tok->model.u.wordpiece.max_input_chars_per_word = (size_t)mc;
            } else {
                char kb[64];
                format_key_str(k, kb);
                velri_set_errf(err_msg, err_cap, "tokenizer: unknown key '%s' on WordPiece model",
                               kb);
                rc = VELRI_RC_ERR_UNSUPPORTED;
                goto done;
            }
        } else { /* VELRI_MODEL_WORDLEVEL */
            if (velri_json_str_eq(k, "vocab")) {
                rc = parse_vocab_object(r, &tok->vocab, &scratch, &scratch_cap, err_msg, err_cap);
                if (rc != VELRI_RC_OK) goto done;
                has_vocab = true;
            } else if (velri_json_str_eq(k, "unk_token")) {
                velri_json_type ut = velri_json_peek(r);
                if (ut == VELRI_JSON_NULL) {
                    if (velri_json_read_null(r) != VELRI_RC_OK) {
                        rc = VELRI_RC_ERR_INVALID;
                        goto done;
                    }
                } else if (ut == VELRI_JSON_STRING) {
                    velri_json_str us;
                    if (velri_json_read_string(r, &us) != VELRI_RC_OK) {
                        rc = VELRI_RC_ERR_INVALID;
                        goto done;
                    }
                    free(tmp->unk_token);
                    tmp->unk_token = nullptr;
                    rc = decode_json_alloc(us, &tmp->unk_token, &tmp->unk_len);
                    if (rc != VELRI_RC_OK) goto done;
                } else {
                    rc = VELRI_RC_ERR_INVALID;
                    goto done;
                }
            } else {
                char kb[64];
                format_key_str(k, kb);
                velri_set_errf(err_msg, err_cap, "tokenizer: unknown key '%s' on WordLevel model",
                               kb);
                rc = VELRI_RC_ERR_UNSUPPORTED;
                goto done;
            }
        }
    }
    if (st != VELRI_RC_OK || !has_vocab) {
        velri_set_errf(err_msg, err_cap, "tokenizer.model: invalid or missing vocab");
        rc = VELRI_RC_ERR_INVALID;
    }

done:
    free(scratch);
    free(scratch_b);
    return rc;
}

/* ============================================================================
 * Added Tokens Parser (Strict Keys)
 * ============================================================================ */

static velri_rc parse_added_tokens_strict(velri_json_reader *r, struct velri_tokenizer *tok,
                                          char *err_msg, size_t err_cap) {
    velri_json_type vt = velri_json_peek(r);
    if (vt == VELRI_JSON_NULL) return velri_json_read_null(r);
    velri_json_iter it;
    if (velri_json_begin_array(r, &it) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;

    bool more = false;
    velri_rc st;
    while ((st = velri_json_next_elem(r, &it, &more)) == VELRI_RC_OK && more) {
        velri_json_iter oit;
        if (velri_json_begin_object(r, &oit) != VELRI_RC_OK) return VELRI_RC_ERR_INVALID;
        int32_t id = -1;
        char *content = nullptr;
        size_t clen = 0U;
        bool special = false, single_word = false, lstrip = false, rstrip = false;
        bool has_normalized = false, normalized = false;
        bool omore = false;
        velri_json_str k;
        velri_rc rc = VELRI_RC_OK;

        while ((st = velri_json_next_member(r, &oit, &k, &omore)) == VELRI_RC_OK && omore) {
            if (velri_json_str_eq(k, "id")) {
                int64_t v = -1;
                if (velri_json_read_i64(r, &v) != VELRI_RC_OK || v < 0 || v > INT32_MAX) {
                    rc = VELRI_RC_ERR_INVALID;
                    break;
                }
                id = (int32_t)v;
            } else if (velri_json_str_eq(k, "content")) {
                velri_json_str cs;
                if (velri_json_read_string(r, &cs) != VELRI_RC_OK) {
                    rc = VELRI_RC_ERR_INVALID;
                    break;
                }
                free(content);
                content = nullptr;
                rc = decode_json_alloc(cs, &content, &clen);
                if (rc != VELRI_RC_OK) break;
            } else if (velri_json_str_eq(k, "special")) {
                if (velri_json_read_bool(r, &special) != VELRI_RC_OK) {
                    rc = VELRI_RC_ERR_INVALID;
                    break;
                }
            } else if (velri_json_str_eq(k, "single_word")) {
                if (velri_json_read_bool(r, &single_word) != VELRI_RC_OK) {
                    rc = VELRI_RC_ERR_INVALID;
                    break;
                }
            } else if (velri_json_str_eq(k, "lstrip")) {
                if (velri_json_read_bool(r, &lstrip) != VELRI_RC_OK) {
                    rc = VELRI_RC_ERR_INVALID;
                    break;
                }
            } else if (velri_json_str_eq(k, "rstrip")) {
                if (velri_json_read_bool(r, &rstrip) != VELRI_RC_OK) {
                    rc = VELRI_RC_ERR_INVALID;
                    break;
                }
            } else if (velri_json_str_eq(k, "normalized")) {
                if (velri_json_read_bool(r, &normalized) != VELRI_RC_OK) {
                    rc = VELRI_RC_ERR_INVALID;
                    break;
                }
                has_normalized = true;
            } else {
                char kb[64];
                format_key_str(k, kb);
                velri_set_errf(err_msg, err_cap, "tokenizer: unknown key '%s' in added_tokens", kb);
                rc = VELRI_RC_ERR_UNSUPPORTED;
                break;
            }
        }
        if (rc == VELRI_RC_OK && (st != VELRI_RC_OK || id < 0 || !content)) {
            rc = VELRI_RC_ERR_INVALID;
        }
        if (rc == VELRI_RC_OK) {
            bool eff_norm = has_normalized ? normalized : !special;
            rc = velri_tok_vocab_add(&tok->vocab, id, content, clen, false, true, special);
            if (rc == VELRI_RC_OK && clen > 0U) {
                rc = velri_tok_added_add(&tok->added, id, content, clen, special, single_word,
                                         lstrip, rstrip, eff_norm);
            }
        }
        free(content);
        if (rc != VELRI_RC_OK) return rc;
    }
    return (st == VELRI_RC_OK) ? VELRI_RC_OK : VELRI_RC_ERR_INVALID;
}

/* ============================================================================
 * Config / Special-Token Role Resolution (NO Name Guessing!)
 * ============================================================================ */

typedef struct {
    int32_t cfg_bos_id;
    bool cfg_bos_null;
    int32_t gen_bos_id;
    bool gen_bos_null;
    int32_t tc_bos_id;
    bool tc_bos_null;
    bool has_add_bos_token;
    bool add_bos_token;

    int32_t tc_unk_id;
    int32_t tc_pad_id;
    int32_t gen_pad_id;

    int32_t eos_ids[16];
    uint32_t num_eos_ids;
    char *chat_template;
} role_info;

static bool read_hf_token_string(velri_json_reader *r, char *out, size_t out_cap,
                                 size_t *out_len) {
    velri_json_type vt = velri_json_peek(r);
    if (vt == VELRI_JSON_STRING) {
        return velri_json_read_string_buf(r, out, out_cap, out_len) == VELRI_RC_OK;
    }
    if (vt == VELRI_JSON_OBJECT) {
        velri_json_iter oit;
        if (velri_json_begin_object(r, &oit) != VELRI_RC_OK) return false;
        bool got = false;
        bool more = false;
        velri_json_str k;
        while (velri_json_next_member(r, &oit, &k, &more) == VELRI_RC_OK && more) {
            if (velri_json_str_eq(k, "content") && velri_json_peek(r) == VELRI_JSON_STRING) {
                if (velri_json_read_string_buf(r, out, out_cap, out_len) == VELRI_RC_OK) got = true;
            } else {
                (void)velri_json_skip(r);
            }
        }
        return got;
    }
    (void)velri_json_skip(r);
    return false;
}

static void read_chat_template_value(velri_json_reader *r, char **out_tpl) {
    if (*out_tpl) {
        (void)velri_json_skip(r);
        return;
    }
    velri_json_type vt = velri_json_peek(r);
    if (vt == VELRI_JSON_STRING) {
        velri_json_str s;
        size_t len = 0U;
        if (velri_json_read_string(r, &s) == VELRI_RC_OK) {
            (void)decode_json_alloc(s, out_tpl, &len);
        }
        return;
    }
    if (vt == VELRI_JSON_ARRAY) {
        /* HF named chat templates array: pick "default" entry (or first entry). */
        velri_json_iter ait;
        if (velri_json_begin_array(r, &ait) != VELRI_RC_OK) return;
        char *first_tpl = nullptr;
        char *default_tpl = nullptr;
        bool amore = false;
        while (velri_json_next_elem(r, &ait, &amore) == VELRI_RC_OK && amore) {
            if (velri_json_peek(r) != VELRI_JSON_OBJECT) {
                (void)velri_json_skip(r);
                continue;
            }
            velri_json_iter oit;
            if (velri_json_begin_object(r, &oit) != VELRI_RC_OK) break;
            char name_buf[32] = {0};
            size_t nlen = 0U;
            char *tpl_buf = nullptr;
            size_t tlen = 0U;
            bool omore = false;
            velri_json_str k;
            while (velri_json_next_member(r, &oit, &k, &omore) == VELRI_RC_OK && omore) {
                if (velri_json_str_eq(k, "name") && velri_json_peek(r) == VELRI_JSON_STRING) {
                    (void)velri_json_read_string_buf(r, name_buf, sizeof(name_buf), &nlen);
                } else if (velri_json_str_eq(k, "template") &&
                           velri_json_peek(r) == VELRI_JSON_STRING) {
                    velri_json_str ts;
                    if (velri_json_read_string(r, &ts) == VELRI_RC_OK) {
                        free(tpl_buf);
                        tpl_buf = nullptr;
                        (void)decode_json_alloc(ts, &tpl_buf, &tlen);
                    }
                } else {
                    (void)velri_json_skip(r);
                }
            }
            if (tpl_buf) {
                if (!default_tpl && strcmp(name_buf, "default") == 0) {
                    default_tpl = tpl_buf;
                    tpl_buf = nullptr;
                } else if (!first_tpl) {
                    first_tpl = tpl_buf;
                    tpl_buf = nullptr;
                }
                free(tpl_buf);
            }
        }
        if (default_tpl) {
            *out_tpl = default_tpl;
            free(first_tpl);
        } else {
            *out_tpl = first_tpl;
        }
        return;
    }
    (void)velri_json_skip(r);
}

typedef enum {
    ROLE_SRC_CONFIG = 0,
    ROLE_SRC_GEN_CONFIG,
    ROLE_SRC_TOK_CONFIG,
} role_src_kind;

static void scan_role_obj(const velri_tok_vocab *vocab, role_info *ri, role_src_kind src,
                          velri_json_reader *r, uint32_t depth) {
    if (depth > 4U) {
        (void)velri_json_skip(r);
        return;
    }
    velri_json_iter it;
    if (velri_json_begin_object(r, &it) != VELRI_RC_OK) return;
    bool more = false;
    velri_json_str k;
    while (velri_json_next_member(r, &it, &k, &more) == VELRI_RC_OK && more) {
        if (velri_json_str_eq(k, "text_config") && velri_json_peek(r) == VELRI_JSON_OBJECT) {
            scan_role_obj(vocab, ri, src, r, depth + 1U);
        } else if (velri_json_str_eq(k, "bos_token_id")) {
            velri_json_type bt = velri_json_peek(r);
            int32_t *dst_id = (src == ROLE_SRC_GEN_CONFIG) ? &ri->gen_bos_id
                            : (src == ROLE_SRC_TOK_CONFIG) ? &ri->tc_bos_id
                                                           : &ri->cfg_bos_id;
            bool *dst_null = (src == ROLE_SRC_GEN_CONFIG) ? &ri->gen_bos_null
                           : (src == ROLE_SRC_TOK_CONFIG) ? &ri->tc_bos_null
                                                          : &ri->cfg_bos_null;
            if (bt == VELRI_JSON_NUMBER) {
                int64_t v = -1;
                if (velri_json_read_i64(r, &v) == VELRI_RC_OK && v >= 0 && v <= INT32_MAX) {
                    *dst_id = (int32_t)v;
                    *dst_null = false;
                }
            } else if (bt == VELRI_JSON_NULL) {
                if (velri_json_read_null(r) == VELRI_RC_OK) {
                    *dst_id = -1;
                    *dst_null = true;
                }
            } else {
                (void)velri_json_skip(r);
            }
        } else if (velri_json_str_eq(k, "add_bos_token") && velri_json_peek(r) == VELRI_JSON_BOOL) {
            bool ab = true;
            if (velri_json_read_bool(r, &ab) == VELRI_RC_OK) {
                ri->has_add_bos_token = true;
                ri->add_bos_token = ab;
            }
        } else if (velri_json_str_eq(k, "bos_token")) {
            char ts[256] = {0};
            size_t tl = 0U;
            if (velri_json_peek(r) == VELRI_JSON_NULL) {
                (void)velri_json_read_null(r);
                ri->tc_bos_id = -1;
                ri->tc_bos_null = true;
            } else if (read_hf_token_string(r, ts, sizeof(ts), &tl) && tl > 0U) {
                int32_t bid = velri_tok_vocab_lookup_any(vocab, ts, tl);
                if (bid >= 0) {
                    ri->tc_bos_id = bid;
                    ri->tc_bos_null = false;
                }
            }
        } else if (velri_json_str_eq(k, "eos_token_id")) {
            velri_json_type et = velri_json_peek(r);
            if (et == VELRI_JSON_NUMBER) {
                int64_t v = -1;
                if (velri_json_read_i64(r, &v) == VELRI_RC_OK && v >= 0 && v <= INT32_MAX) {
                    velri_tok_eos_add(ri->eos_ids, &ri->num_eos_ids, (int32_t)v);
                }
            } else if (et == VELRI_JSON_ARRAY) {
                velri_json_iter ait;
                if (velri_json_begin_array(r, &ait) == VELRI_RC_OK) {
                    bool amore = false;
                    while (velri_json_next_elem(r, &ait, &amore) == VELRI_RC_OK && amore) {
                        int64_t v = -1;
                        if (velri_json_read_i64(r, &v) == VELRI_RC_OK && v >= 0 && v <= INT32_MAX) {
                            velri_tok_eos_add(ri->eos_ids, &ri->num_eos_ids, (int32_t)v);
                        }
                    }
                }
            } else {
                (void)velri_json_skip(r);
            }
        } else if (velri_json_str_eq(k, "eos_token")) {
            char ts[256] = {0};
            size_t tl = 0U;
            if (read_hf_token_string(r, ts, sizeof(ts), &tl) && tl > 0U) {
                int32_t eid = velri_tok_vocab_lookup_any(vocab, ts, tl);
                if (eid >= 0) velri_tok_eos_add(ri->eos_ids, &ri->num_eos_ids, eid);
            }
        } else if (velri_json_str_eq(k, "unk_token")) {
            char ts[256] = {0};
            size_t tl = 0U;
            if (read_hf_token_string(r, ts, sizeof(ts), &tl) && tl > 0U) {
                int32_t uid = velri_tok_vocab_lookup_any(vocab, ts, tl);
                if (uid >= 0) ri->tc_unk_id = uid;
            }
        } else if (velri_json_str_eq(k, "pad_token")) {
            char ts[256] = {0};
            size_t tl = 0U;
            if (read_hf_token_string(r, ts, sizeof(ts), &tl) && tl > 0U) {
                int32_t pid = velri_tok_vocab_lookup_any(vocab, ts, tl);
                if (pid >= 0) ri->tc_pad_id = pid;
            }
        } else if (velri_json_str_eq(k, "pad_token_id")) {
            if (velri_json_peek(r) == VELRI_JSON_NUMBER) {
                int64_t v = -1;
                if (velri_json_read_i64(r, &v) == VELRI_RC_OK && v >= 0 && v <= INT32_MAX) {
                    ri->gen_pad_id = (int32_t)v;
                }
            } else {
                (void)velri_json_skip(r);
            }
        } else if (velri_json_str_eq(k, "chat_template")) {
            read_chat_template_value(r, &ri->chat_template);
        } else {
            (void)velri_json_skip(r);
        }
    }
}

static void scan_role_json(const velri_tok_vocab *vocab, role_info *ri, role_src_kind src,
                           const char *json, size_t len) {
    if (!json || len == 0U) return;
    velri_json_reader r;
    velri_json_init(&r, json, len);
    scan_role_obj(vocab, ri, src, &r, 0U);
}

velri_rc velri_tok_apply_hf_roles(struct velri_tokenizer *tok, const char *config_json,
                                  size_t config_len, const char *tokenizer_config_json,
                                  size_t tokenizer_config_len, const char *generation_config_json,
                                  size_t generation_config_len, const char *chat_template,
                                  size_t chat_template_len) {
    if (!tok) return VELRI_RC_ERR_INVALID;
    role_info ri;
    memset(&ri, 0, sizeof(ri));
    ri.cfg_bos_id = -1;
    ri.gen_bos_id = -1;
    ri.tc_bos_id = -1;
    ri.tc_unk_id = -1;
    ri.tc_pad_id = -1;
    ri.gen_pad_id = -1;

    scan_role_json(&tok->vocab, &ri, ROLE_SRC_CONFIG, config_json, config_len);
    scan_role_json(&tok->vocab, &ri, ROLE_SRC_GEN_CONFIG, generation_config_json,
                   generation_config_len);
    scan_role_json(&tok->vocab, &ri, ROLE_SRC_TOK_CONFIG, tokenizer_config_json,
                   tokenizer_config_len);

    if (ri.has_add_bos_token && !ri.add_bos_token) {
        tok->bos_id = -1;
    } else if (ri.gen_bos_null || ri.tc_bos_null) {
        tok->bos_id = -1;
    } else if (ri.tc_bos_id >= 0) {
        tok->bos_id = ri.tc_bos_id;
    } else if (ri.gen_bos_id >= 0) {
        tok->bos_id = ri.gen_bos_id;
    } else if (ri.cfg_bos_null) {
        tok->bos_id = -1;
    } else if (ri.cfg_bos_id >= 0) {
        tok->bos_id = ri.cfg_bos_id;
    } else {
        tok->bos_id = velri_tok_postproc_first_special_id(tok->post_processor);
    }

    for (uint32_t i = 0U; i < ri.num_eos_ids; ++i) {
        velri_tok_eos_add(tok->eos_ids, &tok->num_eos_ids, ri.eos_ids[i]);
    }
    if (tok->unk_id < 0 && ri.tc_unk_id >= 0) tok->unk_id = ri.tc_unk_id;
    tok->pad_id = (ri.tc_pad_id >= 0) ? ri.tc_pad_id : ri.gen_pad_id;

    if (chat_template && chat_template_len > 0U) {
        free(ri.chat_template);
        free(tok->chat_template);
        tok->chat_template = dup_bytes(chat_template, chat_template_len);
        if (!tok->chat_template) {
            return VELRI_RC_ERR_NOMEM;
        }
    } else if (ri.chat_template) {
        free(tok->chat_template);
        tok->chat_template = ri.chat_template;
    }
    return VELRI_RC_OK;
}

/* ============================================================================
 * Public Entry Point for Strict HF Loader
 * ============================================================================ */

velri_rc velri_tok_load_hf_json(const char *tokenizer_json, size_t tokenizer_len,
                                const char *config_json, size_t config_len,
                                const char *tokenizer_config_json, size_t tokenizer_config_len,
                                const char *generation_config_json, size_t generation_config_len,
                                const char *chat_template, size_t chat_template_len,
                                velri_tokenizer **out_tok, char *err_msg, size_t err_cap) {
    if (err_msg && err_cap > 0U) err_msg[0] = '\0';
    if (!tokenizer_json || tokenizer_len == 0U || !out_tok) return VELRI_RC_ERR_INVALID;
    *out_tok = nullptr;

    struct velri_tokenizer *tok = (struct velri_tokenizer *)calloc(1U, sizeof(*tok));
    if (!tok) return VELRI_RC_ERR_NOMEM;
    velri_tok_vocab_init(&tok->vocab);
    velri_tok_added_init(&tok->added);
    tok->unk_id = -1;
    tok->bos_id = -1;
    tok->pad_id = -1;

    model_parse_tmp mtmp;
    memset(&mtmp, 0, sizeof(mtmp));
    mtmp.uni_unk_id = -1;

    velri_json_reader r;
    velri_json_init(&r, tokenizer_json, tokenizer_len);
    velri_json_iter it;
    if (velri_json_begin_object(&r, &it) != VELRI_RC_OK) {
        velri_set_errf(err_msg, err_cap, "tokenizer: %s", r.err_msg);
        velri_tokenizer_destroy(tok);
        return VELRI_RC_ERR_INVALID;
    }

    bool seen_model = false;
    bool more = false;
    velri_json_str k;
    velri_rc st;
    velri_rc rc = VELRI_RC_OK;

    while ((st = velri_json_next_member(&r, &it, &k, &more)) == VELRI_RC_OK && more) {
        if (velri_json_str_eq(k, "version")) {
            velri_json_type vt = velri_json_peek(&r);
            if (vt != VELRI_JSON_STRING && vt != VELRI_JSON_NULL) {
                rc = VELRI_RC_ERR_INVALID;
                goto fail;
            }
            if (velri_json_skip(&r) != VELRI_RC_OK) { rc = VELRI_RC_ERR_INVALID; goto fail; }
        } else if (velri_json_str_eq(k, "truncation") || velri_json_str_eq(k, "padding")) {
            velri_json_type vt = velri_json_peek(&r);
            if (vt != VELRI_JSON_OBJECT && vt != VELRI_JSON_NULL) {
                rc = VELRI_RC_ERR_INVALID;
                goto fail;
            }
            if (velri_json_skip(&r) != VELRI_RC_OK) { rc = VELRI_RC_ERR_INVALID; goto fail; }
        } else if (velri_json_str_eq(k, "added_tokens")) {
            rc = parse_added_tokens_strict(&r, tok, err_msg, err_cap);
            if (rc != VELRI_RC_OK) goto fail;
        } else if (velri_json_str_eq(k, "normalizer")) {
            velri_tok_norm_free(tok->normalizer);
            tok->normalizer = nullptr;
            rc = parse_normalizer(&r, 0U, &tok->normalizer, err_msg, err_cap);
            if (rc != VELRI_RC_OK) goto fail;
        } else if (velri_json_str_eq(k, "pre_tokenizer")) {
            velri_tok_pretok_free(tok->pre_tokenizer);
            tok->pre_tokenizer = nullptr;
            rc = parse_pretokenizer(&r, 0U, &tok->pre_tokenizer, err_msg, err_cap);
            if (rc != VELRI_RC_OK) goto fail;
        } else if (velri_json_str_eq(k, "post_processor")) {
            velri_tok_postproc_free(tok->post_processor);
            tok->post_processor = nullptr;
            rc = parse_postproc(&r, 0U, &tok->post_processor, err_msg, err_cap);
            if (rc != VELRI_RC_OK) goto fail;
        } else if (velri_json_str_eq(k, "decoder")) {
            velri_tok_decoder_free(tok->decoder);
            tok->decoder = nullptr;
            rc = parse_decoder(&r, 0U, &tok->decoder, err_msg, err_cap);
            if (rc != VELRI_RC_OK) goto fail;
        } else if (velri_json_str_eq(k, "model")) {
            if (seen_model) {
                velri_set_errf(err_msg, err_cap, "tokenizer: duplicate 'model' object");
                rc = VELRI_RC_ERR_INVALID;
                goto fail;
            }
            seen_model = true;
            rc = parse_model_strict(&r, tok, &mtmp, err_msg, err_cap);
            if (rc != VELRI_RC_OK) goto fail;
        } else {
            char kb[64];
            format_key_str(k, kb);
            velri_set_errf(err_msg, err_cap, "tokenizer: unsupported top-level key '%s'", kb);
            rc = VELRI_RC_ERR_UNSUPPORTED;
            goto fail;
        }
    }

    if (st != VELRI_RC_OK || velri_json_finish(&r) != VELRI_RC_OK || !seen_model ||
        tok->vocab.count == 0U) {
        velri_set_errf(err_msg, err_cap, "tokenizer: invalid JSON or missing model/vocab");
        rc = VELRI_RC_ERR_INVALID;
        goto fail;
    }

    /* Build vocabulary lookup hash tables. */
    rc = velri_tok_vocab_build_hashes(&tok->vocab);
    if (rc != VELRI_RC_OK) goto fail;

    /* Finalize model structures (BPE merges / Unigram trie / WordPiece / WordLevel). */
    if (tok->model.kind == VELRI_MODEL_BPE) {
        if (mtmp.unk_token && mtmp.unk_len > 0U) {
            tok->model.u.bpe.unk_id =
                velri_tok_vocab_lookup_model(&tok->vocab, mtmp.unk_token, mtmp.unk_len);
            if (tok->model.u.bpe.unk_id < 0) {
                tok->model.u.bpe.unk_id =
                    velri_tok_vocab_lookup_any(&tok->vocab, mtmp.unk_token, mtmp.unk_len);
            }
        }
        tok->unk_id = tok->model.u.bpe.unk_id;
        velri_tok_bpe_populate_byte_tokens(&tok->model, &tok->vocab);

        if (mtmp.n_merges > 0U) {
            rc = velri_tok_bpe_alloc_merges(&tok->model, mtmp.n_merges);
            if (rc != VELRI_RC_OK) goto fail;

            velri_tok_buf concat;
            velri_tok_buf_init(&concat);
            const char *pfx = tok->model.u.bpe.continuing_subword_prefix;
            size_t pfx_len = tok->model.u.bpe.prefix_len;

            for (size_t i = 0U; i < mtmp.n_merges; ++i) {
                const raw_merge_pair *mp = &mtmp.merges[i];
                const char *sa = mp->a_len ? (mtmp.merge_arena + mp->a_off) : "";
                const char *sb = mp->b_len ? (mtmp.merge_arena + mp->b_off) : "";
                int32_t id_a = velri_tok_vocab_lookup_model(&tok->vocab, sa, mp->a_len);
                int32_t id_b = velri_tok_vocab_lookup_model(&tok->vocab, sb, mp->b_len);
                if (id_a < 0 || id_b < 0) continue;

                const char *rb = sb;
                size_t rb_len = mp->b_len;
                if (pfx && pfx_len > 0U && rb_len >= pfx_len && memcmp(rb, pfx, pfx_len) == 0) {
                    rb += pfx_len;
                    rb_len -= pfx_len;
                }
                velri_tok_buf_clear(&concat);
                rc = velri_tok_buf_append(&concat, sa, mp->a_len);
                if (rc == VELRI_RC_OK) rc = velri_tok_buf_append(&concat, rb, rb_len);
                if (rc != VELRI_RC_OK) {
                    velri_tok_buf_free(&concat);
                    goto fail;
                }
                int32_t mid = velri_tok_vocab_lookup_model(&tok->vocab, concat.data, concat.len);
                if (mid >= 0) {
                    velri_tok_bpe_insert_merge(&tok->model, id_a, id_b, (uint32_t)i, mid);
                }
            }
            velri_tok_buf_free(&concat);
        }
    } else if (tok->model.kind == VELRI_MODEL_UNIGRAM) {
        rc = velri_tok_unigram_build(&tok->model, &tok->vocab, mtmp.uni_scores, mtmp.uni_count,
                                     mtmp.uni_unk_id, mtmp.uni_byte_fallback);
        if (rc != VELRI_RC_OK) goto fail;
        tok->unk_id = mtmp.uni_unk_id;
    } else if (tok->model.kind == VELRI_MODEL_WORDPIECE) {
        if (!tok->model.u.wordpiece.continuing_subword_prefix) {
            tok->model.u.wordpiece.continuing_subword_prefix = dup_bytes("##", 2U);
            tok->model.u.wordpiece.prefix_len = 2U;
            if (!tok->model.u.wordpiece.continuing_subword_prefix) {
                rc = VELRI_RC_ERR_NOMEM;
                goto fail;
            }
        }
        const char *uk = mtmp.unk_token ? mtmp.unk_token : "[UNK]";
        size_t ul = mtmp.unk_token ? mtmp.unk_len : 5U;
        tok->model.u.wordpiece.unk_id = velri_tok_vocab_lookup_model(&tok->vocab, uk, ul);
        if (tok->model.u.wordpiece.unk_id < 0) {
            tok->model.u.wordpiece.unk_id = velri_tok_vocab_lookup_any(&tok->vocab, uk, ul);
        }
        tok->unk_id = tok->model.u.wordpiece.unk_id;
    } else if (tok->model.kind == VELRI_MODEL_WORDLEVEL) {
        if (mtmp.unk_token && mtmp.unk_len > 0U) {
            tok->model.u.wordlevel.unk_id =
                velri_tok_vocab_lookup_model(&tok->vocab, mtmp.unk_token, mtmp.unk_len);
            if (tok->model.u.wordlevel.unk_id < 0) {
                tok->model.u.wordlevel.unk_id =
                    velri_tok_vocab_lookup_any(&tok->vocab, mtmp.unk_token, mtmp.unk_len);
            }
        }
        tok->unk_id = tok->model.u.wordlevel.unk_id;
    }

    /* Build AddedVocabulary Aho-Corasick matchers using the finalized normalizer. */
    rc = velri_tok_added_build(&tok->added, tok->normalizer);
    if (rc != VELRI_RC_OK) goto fail;

    /* Resolve special-token roles strictly from config JSONs + post_processor (NO name guessing). */
    rc = velri_tok_apply_hf_roles(tok, config_json, config_len, tokenizer_config_json,
                                  tokenizer_config_len, generation_config_json,
                                  generation_config_len, chat_template, chat_template_len);
    if (rc != VELRI_RC_OK) goto fail;

    model_parse_tmp_free(&mtmp);
    *out_tok = tok;
    return VELRI_RC_OK;

fail:
    model_parse_tmp_free(&mtmp);
    velri_tokenizer_destroy(tok);
    return rc;
}
