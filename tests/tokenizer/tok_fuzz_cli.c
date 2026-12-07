#include "tokenizer/tok_pipe.h"
#include "velri/velri.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return (int)(c - '0');
    if (c >= 'a' && c <= 'f') return (int)(c - 'a' + 10);
    if (c >= 'A' && c <= 'F') return (int)(c - 'A' + 10);
    return -1;
}

static bool decode_hex(const char *s, size_t len, uint8_t **out_buf, size_t *out_cap,
                       size_t *out_len) {
    if ((len & 1U) != 0U) return false;
    size_t n = len / 2U;
    if (n + 1U > *out_cap) {
        size_t nc = n + 1U;
        uint8_t *nb = (uint8_t *)realloc(*out_buf, nc);
        if (!nb) return false;
        *out_buf = nb;
        *out_cap = nc;
    }
    for (size_t i = 0U; i < n; ++i) {
        int hi = hex_val(s[i * 2U]);
        int lo = hex_val(s[i * 2U + 1U]);
        if (hi < 0 || lo < 0) return false;
        (*out_buf)[i] = (uint8_t)((hi << 4) | lo);
    }
    if (*out_buf) (*out_buf)[n] = 0U;
    *out_len = n;
    return true;
}

static bool parse_ids(const char *s, size_t len, int32_t **out_ids, size_t *out_cap,
                      size_t *out_len) {
    *out_len = 0U;
    size_t i = 0U;
    while (i < len) {
        while (i < len && (s[i] == ',' || s[i] == ' ')) i++;
        if (i >= len) break;
        bool neg = false;
        if (s[i] == '-') {
            neg = true;
            i++;
        }
        if (i >= len || s[i] < '0' || s[i] > '9') return false;
        int64_t val = 0;
        while (i < len && s[i] >= '0' && s[i] <= '9') {
            val = val * 10 + (int64_t)(s[i] - '0');
            if (val > INT32_MAX) return false;
            i++;
        }
        if (neg) val = -val;
        if (*out_len == *out_cap) {
            size_t nc = *out_cap ? *out_cap * 2U : 256U;
            int32_t *ni = (int32_t *)realloc(*out_ids, nc * sizeof(int32_t));
            if (!ni) return false;
            *out_ids = ni;
            *out_cap = nc;
        }
        (*out_ids)[(*out_len)++] = (int32_t)val;
    }
    return true;
}

static bool read_line_dyn(FILE *f, char **buf, size_t *cap, size_t *out_len) {
    size_t len = 0U;
    int ch = 0;
    while ((ch = fgetc(f)) != EOF) {
        if (ch == '\n') break;
        if (len + 2U > *cap) {
            size_t nc = *cap ? *cap * 2U : 4096U;
            char *nb = (char *)realloc(*buf, nc);
            if (!nb) return false;
            *buf = nb;
            *cap = nc;
        }
        (*buf)[len++] = (char)ch;
    }
    if (ch == EOF && len == 0U) return false;
    if (len > 0U && (*buf)[len - 1U] == '\r') len--;
    if (*buf) (*buf)[len] = '\0';
    *out_len = len;
    return true;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <tokenizer.json> [--no-fastpath]\n", argv[0]);
        return 2;
    }
    const char *path = argv[1];
    for (int i = 2; i < argc; ++i) {
        if (strcmp(argv[i], "--no-fastpath") == 0) {
            velri_tok_force_onig_regex = true;
        } else {
            fprintf(stderr, "unknown option: %s\n", argv[i]);
            return 2;
        }
    }

    char err[512] = {0};
    velri_tokenizer *tok = nullptr;
    velri_rc rc = velri_tokenizer_load_from_file(path, &tok, err, sizeof(err));
    if (rc != VELRI_RC_OK) {
        fprintf(stderr, "LOAD_ERR rc=%d msg=%s\n", (int)rc, err);
        return 1;
    }

    char *line = nullptr;
    size_t line_cap = 0U;
    size_t line_len = 0U;

    uint8_t *in_bytes = nullptr;
    size_t in_cap = 0U;

    int32_t *ids = nullptr;
    size_t ids_cap = 0U;

    char *out_text = nullptr;
    size_t out_text_cap = 0U;

    static const char k_hex[] = "0123456789abcdef";

    while (read_line_dyn(stdin, &line, &line_cap, &line_len)) {
        if (line_len == 0U) continue;
        if (line[0] == 'Q') break;
        if (line_len < 2U) {
            printf("ERR bad_cmd\n");
            continue;
        }
        char op = line[0];
        char flag = line[1];
        const char *arg = (line_len > 2U && line[2] == ' ') ? (line + 3U) : (line + 2U);
        size_t arg_len = (size_t)((line + line_len) - arg);

        if (op == 'E' && (flag == '0' || flag == '1')) {
            size_t blen = 0U;
            if (!decode_hex(arg, arg_len, &in_bytes, &in_cap, &blen)) {
                printf("ERR bad_hex\n");
                continue;
            }
            size_t needed = 0U;
            rc = velri_tokenizer_encode_ex(tok, (const char *)(in_bytes ? in_bytes : (const uint8_t *)""),
                                           blen, flag == '1', nullptr, 0U, &needed);
            if (rc != VELRI_RC_OK) {
                printf("ERR %d\n", (int)rc);
                continue;
            }
            if (needed > ids_cap) {
                size_t nc = needed + 64U;
                int32_t *ni = (int32_t *)realloc(ids, nc * sizeof(int32_t));
                if (!ni) {
                    printf("ERR nomem\n");
                    continue;
                }
                ids = ni;
                ids_cap = nc;
            }
            size_t got = 0U;
            rc = velri_tokenizer_encode_ex(tok, (const char *)(in_bytes ? in_bytes : (const uint8_t *)""),
                                           blen, flag == '1', ids, ids_cap, &got);
            if (rc != VELRI_RC_OK) {
                printf("ERR %d\n", (int)rc);
                continue;
            }
            fputs("OK ", stdout);
            for (size_t i = 0U; i < got; ++i) {
                if (i > 0U) fputc(',', stdout);
                printf("%d", ids[i]);
            }
            fputc('\n', stdout);
        } else if (op == 'D' && (flag == '0' || flag == '1')) {
            size_t n_ids = 0U;
            if (!parse_ids(arg, arg_len, &ids, &ids_cap, &n_ids)) {
                printf("ERR bad_ids\n");
                continue;
            }
            size_t needed = 0U;
            rc = velri_tokenizer_decode(tok, ids, n_ids, flag == '1', nullptr, 0U, &needed);
            if (rc != VELRI_RC_OK) {
                printf("ERR %d\n", (int)rc);
                continue;
            }
            if (needed + 1U > out_text_cap) {
                size_t nc = needed + 64U;
                char *nt = (char *)realloc(out_text, nc);
                if (!nt) {
                    printf("ERR nomem\n");
                    continue;
                }
                out_text = nt;
                out_text_cap = nc;
            }
            size_t got = 0U;
            rc = velri_tokenizer_decode(tok, ids, n_ids, flag == '1', out_text, out_text_cap, &got);
            if (rc != VELRI_RC_OK) {
                printf("ERR %d\n", (int)rc);
                continue;
            }
            fputs("OK ", stdout);
            for (size_t i = 0U; i < got; ++i) {
                uint8_t b = (uint8_t)out_text[i];
                fputc(k_hex[b >> 4U], stdout);
                fputc(k_hex[b & 0x0FU], stdout);
            }
            fputc('\n', stdout);
        } else {
            printf("ERR bad_cmd\n");
        }
    }

    free(line);
    free(in_bytes);
    free(ids);
    free(out_text);
    velri_tokenizer_destroy(tok);
    return 0;
}
