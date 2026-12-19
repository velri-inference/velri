#include <velri/json.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                      \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)

#define CHECK_RC(rc, msg)                                                                          \
    do {                                                                                           \
        velri_rc _rc = (rc);                                                                       \
        if (_rc != VELRI_RC_OK) {                                                                  \
            fprintf(stderr, "FAIL [%s:%d]: %s (rc=%d)\n", __FILE__, __LINE__, (msg), (int)_rc);    \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)

int main(void) {
    /* Valid escapes, UTF-16 surrogate pair, numbers, booleans, null, non-NUL-terminated buffer. */
    const char raw[] =
        "{\"s\":\"hi\\n\\t\\u0041\\uD83D\\uDE00\",\"i\":-42,\"u\":18446744073709551615,"
        "\"f\":3.5e-2,\"t\":true,\"n\":null,\"skip\":{\"a\":[1,2,{\"b\":[true,false,null]}]},"
        "\"arr\":[10,20]}";
    size_t raw_len = sizeof(raw) - 1U;
    /* Allocate exact length with NO trailing NUL to catch OOB reads under ASan. */
    char *exact = (char *)malloc(raw_len);
    CHECK(exact != nullptr, "malloc exact");
    memcpy(exact, raw, raw_len);

    velri_json_reader r;
    velri_json_init(&r, exact, raw_len);
    velri_json_iter it;
    CHECK_RC(velri_json_begin_object(&r, &it), "begin root");

    bool more = false;
    velri_json_str key;
    int seen = 0;
    while (velri_json_next_member(&r, &it, &key, &more) == VELRI_RC_OK && more) {
        if (velri_json_str_eq(key, "s")) {
            char buf[64];
            size_t len = 0U;
            CHECK_RC(velri_json_read_string_buf(&r, buf, sizeof(buf), &len), "read str");
            /* "hi\n\tA" + U+1F600 (F0 9F 98 80) = 9 bytes */
            CHECK(len == 9U, "decoded string length");
            CHECK(memcmp(buf, "hi\n\tA\xF0\x9F\x98\x80", 9U) == 0, "UTF-8 surrogate decode");
            seen |= 1;
        } else if (velri_json_str_eq(key, "i")) {
            int64_t v = 0;
            CHECK_RC(velri_json_read_i64(&r, &v), "read i64");
            CHECK(v == -42, "i64 value");
            seen |= 2;
        } else if (velri_json_str_eq(key, "u")) {
            uint64_t v = 0U;
            CHECK_RC(velri_json_read_u64(&r, &v), "read u64");
            CHECK(v == UINT64_MAX, "u64 max");
            seen |= 4;
        } else if (velri_json_str_eq(key, "f")) {
            double v = 0.0;
            CHECK_RC(velri_json_read_f64(&r, &v), "read f64");
            CHECK(fabs(v - 0.035) < 1e-12, "f64 value");
            seen |= 8;
        } else if (velri_json_str_eq(key, "t")) {
            bool b = false;
            CHECK_RC(velri_json_read_bool(&r, &b), "read bool");
            CHECK(b == true, "bool true");
            seen |= 16;
        } else if (velri_json_str_eq(key, "n")) {
            CHECK_RC(velri_json_read_null(&r), "read null");
            seen |= 32;
        } else if (velri_json_str_eq(key, "skip")) {
            CHECK_RC(velri_json_skip(&r), "skip nested object");
            seen |= 64;
        } else if (velri_json_str_eq(key, "arr")) {
            velri_json_iter ait;
            CHECK_RC(velri_json_begin_array(&r, &ait), "begin arr");
            bool amore = false;
            int64_t sum = 0;
            while (velri_json_next_elem(&r, &ait, &amore) == VELRI_RC_OK && amore) {
                int64_t e = 0;
                CHECK_RC(velri_json_read_i64(&r, &e), "arr elem");
                sum += e;
            }
            CHECK(sum == 30, "arr sum");
            seen |= 128;
        } else {
            CHECK(false, "unexpected key");
        }
    }
    CHECK(seen == 255, "all fields parsed");
    CHECK_RC(velri_json_finish(&r), "json finish");
    free(exact);

    /* Negative syntax tests */
    const char *bad_cases[] = {
        "{\"a\": 1,}",            /* trailing comma */
        "[1, 2,]",                /* array trailing comma */
        "{\"a\": 01}",            /* leading zero */
        "{\"a\": 1.}",            /* dangling dot */
        "{\"a\": \"\\uD800\"}",   /* lone high surrogate */
        "{\"a\": \"\\uDC00\"}",   /* lone low surrogate */
        "{\"a\": \"raw\nline\"}", /* unescaped control char */
        "{} extra",               /* trailing garbage */
    };
    for (size_t i = 0U; i < sizeof(bad_cases) / sizeof(bad_cases[0]); ++i) {
        velri_json_reader br;
        velri_json_init(&br, bad_cases[i], strlen(bad_cases[i]));
        velri_rc st = velri_json_skip(&br);
        if (st == VELRI_RC_OK) {
            st = velri_json_finish(&br);
        }
        CHECK(st != VELRI_RC_OK, "invalid JSON must be rejected");
    }

    /* Depth overflow test (VELRI_JSON_MAX_DEPTH + 2 nested arrays) */
    char deep[VELRI_JSON_MAX_DEPTH * 2 + 16];
    size_t dpos = 0U;
    for (int i = 0; i < VELRI_JSON_MAX_DEPTH + 2; ++i) deep[dpos++] = '[';
    for (int i = 0; i < VELRI_JSON_MAX_DEPTH + 2; ++i) deep[dpos++] = ']';
    velri_json_reader dr;
    velri_json_init(&dr, deep, dpos);
    CHECK(velri_json_skip(&dr) == VELRI_RC_ERR_OVERFLOW, "excessive nesting must return OVERFLOW");

    /* IEEE-754 subnormals, underflow-to-zero, overflow, -0, and invalid raw UTF-8. */
    {
        velri_json_reader nr;
        double dv = -1.0;
        velri_json_init(&nr, "1e-310", 6U);
        CHECK_RC(velri_json_read_f64(&nr, &dv), "subnormal 1e-310 must succeed");
        CHECK(dv > 0.0 && dv < 1e-308, "subnormal 1e-310 positive");

        velri_json_init(&nr, "5e-324", 6U);
        CHECK_RC(velri_json_read_f64(&nr, &dv), "DBL_TRUE_MIN 5e-324 must succeed");
        CHECK(dv > 0.0, "DBL_TRUE_MIN nonzero");

        velri_json_init(&nr, "1e-400", 6U);
        CHECK_RC(velri_json_read_f64(&nr, &dv), "underflow 1e-400 rounds to 0.0");
        CHECK(dv == 0.0, "1e-400 == 0.0");

        velri_json_init(&nr, "1e309", 5U);
        CHECK(velri_json_read_f64(&nr, &dv) == VELRI_RC_ERR_OVERFLOW, "1e309 overflows double");

        int64_t iv = 99;
        uint64_t uv = 99U;
        velri_json_init(&nr, "-0", 2U);
        CHECK_RC(velri_json_read_i64(&nr, &iv), "-0 valid i64");
        CHECK(iv == 0, "-0 == 0");
        velri_json_init(&nr, "-0", 2U);
        CHECK(velri_json_read_u64(&nr, &uv) == VELRI_RC_ERR_INVALID, "-0 rejected for u64");

        /* Invalid raw UTF-8 (0xFF, overlong 0xC0 0x80, raw UTF-8 surrogate ED A0 80). */
        const char bad_utf8_1[] = "\"\xFF\"";
        const char bad_utf8_2[] = "\"\xC0\x80\"";
        const char bad_utf8_3[] = "\"\xED\xA0\x80\"";
        velri_json_init(&nr, bad_utf8_1, sizeof(bad_utf8_1) - 1U);
        CHECK(velri_json_read_string(&nr, nullptr) == VELRI_RC_ERR_INVALID, "0xFF UTF-8 rejected");
        velri_json_init(&nr, bad_utf8_2, sizeof(bad_utf8_2) - 1U);
        CHECK(velri_json_read_string(&nr, nullptr) == VELRI_RC_ERR_INVALID, "overlong UTF-8 rejected");
        velri_json_init(&nr, bad_utf8_3, sizeof(bad_utf8_3) - 1U);
        CHECK(velri_json_read_string(&nr, nullptr) == VELRI_RC_ERR_INVALID, "raw surrogate rejected");

        /* Streaming escaped string eq > 256 bytes (no fixed buffer cap). */
        char long_lit[300];
        char long_json[320];
        memset(long_lit, 'a', 290U);
        long_lit[290] = '\0';
        long_json[0] = '"';
        memcpy(long_json + 1, "\\u0061", 6U);
        memset(long_json + 7, 'a', 289U);
        long_json[296] = '"';
        velri_json_init(&nr, long_json, 297U);
        velri_json_str ls;
        CHECK_RC(velri_json_read_string(&nr, &ls), "read long escaped str");
        CHECK(ls.has_escapes && velri_json_str_eq(ls, long_lit),
              "velri_json_str_eq handles >256-byte escaped strings");
    }

    printf("  [PASS] streaming C23 JSON scanner (escapes, surrogates, subnormals, UTF-8, skip)\n");
    return 0;
}
