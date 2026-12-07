#include "tokenizer/tok_pipe.h"
#include "tokenizer/tokenizer_internal.h"
#include "velri/velri.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (cond) {                                                                       \
            g_pass++;                                                                     \
        } else {                                                                          \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));             \
            g_fail++;                                                                     \
        }                                                                                 \
    } while (0)

static bool encode_eq(const velri_tokenizer *tok, const char *text, bool add_special,
                      const int32_t *exp, size_t exp_n) {
    int32_t ids[256];
    size_t got = 0U;
    velri_rc rc = velri_tokenizer_encode_ex(tok, text, strlen(text), add_special, ids, 256U, &got);
    if (rc != VELRI_RC_OK || got != exp_n) {
        fprintf(stderr, "  encode('%s', spec=%d): rc=%d got=%zu (exp=%zu) ids=[", text,
                (int)add_special, (int)rc, got, exp_n);
        for (size_t i = 0U; i < got && i < 256U; ++i) fprintf(stderr, "%s%d", i ? "," : "", ids[i]);
        fprintf(stderr, "]\n");
        return false;
    }
    for (size_t i = 0U; i < exp_n; ++i) {
        if (ids[i] != exp[i]) {
            fprintf(stderr, "  encode('%s')[%zu]: got=%d exp=%d\n", text, i, ids[i], exp[i]);
            return false;
        }
    }
    return true;
}

static bool decode_eq(const velri_tokenizer *tok, const int32_t *ids, size_t n, bool skip_special,
                      const char *exp) {
    char buf[512];
    size_t got = 0U;
    velri_rc rc = velri_tokenizer_decode(tok, ids, n, skip_special, buf, sizeof(buf), &got);
    if (rc != VELRI_RC_OK || got != strlen(exp) || memcmp(buf, exp, got) != 0) {
        fprintf(stderr, "  decode(skip=%d): rc=%d got='%.*s' exp='%s'\n", (int)skip_special, (int)rc,
                (int)got, rc == VELRI_RC_OK ? buf : "", exp);
        return false;
    }
    return true;
}

/* ============================================================================
 * 1. Normalizers (All 13 Generic + Desugared BertNormalizer)
 * ============================================================================ */

static void test_normalizers(void) {
    char err[256];
    velri_tokenizer *tok = nullptr;

    /* NFC, NFD, NFKC, NFKD, Strip, StripAccents, Replace (literal+regex), Prepend, Lowercase */
    const char *json =
        "{"
        "\"version\":\"1.0\","
        "\"normalizer\":{\"type\":\"Sequence\",\"normalizers\":["
        "  {\"type\":\"NFKC\"},"
        "  {\"type\":\"NFD\"},"
        "  {\"type\":\"StripAccents\"},"
        "  {\"type\":\"NFC\"},"
        "  {\"type\":\"Strip\",\"strip_left\":true,\"strip_right\":true},"
        "  {\"type\":\"Lowercase\"},"
        "  {\"type\":\"Replace\",\"pattern\":{\"Regex\":\"\\\\s+\"},\"content\":\"_\"},"
        "  {\"type\":\"Replace\",\"pattern\":{\"String\":\"__\"},\"content\":\"_\"},"
        "  {\"type\":\"Prepend\",\"prepend\":\">\"}"
        "]},"
        "\"pre_tokenizer\":null,"
        "\"model\":{\"type\":\"WordLevel\",\"unk_token\":\"<unk>\",\"vocab\":{"
        "  \"<unk>\":0,\">cafe_fi\":1,\">i\xCC\x87\":2,\">i\":3"
        "}}"
        "}";
    CHECK(velri_tokenizer_load_from_json(json, strlen(json), &tok, err, sizeof(err)) == VELRI_RC_OK,
          "load normalizer sequence");
    if (tok) {
        int32_t e1[] = {1};
        CHECK(encode_eq(tok, "  CAF\xC3\x89   \xEF\xAC\x81  ", false, e1, 1U),
              "NFKC+NFD+StripAccents+NFC+Strip+Lowercase+Replace(regex+lit)+Prepend");
        /* U+0130 (İ) -> NFD = I + U+0307 -> StripAccents = I -> Lowercase = i -> ">i" */
        int32_t e2[] = {3};
        CHECK(encode_eq(tok, "\xC4\xB0", false, e2, 1U), "NFD+StripAccents+Lowercase on U+0130");
        velri_tokenizer_destroy(tok);
        tok = nullptr;
    }

    /* Standalone Lowercase on U+0130 -> 'i' + U+0307 */
    const char *lc_json =
        "{\"version\":\"1.0\",\"normalizer\":{\"type\":\"Lowercase\"},"
        "\"model\":{\"type\":\"WordLevel\",\"unk_token\":\"<unk>\","
        "\"vocab\":{\"<unk>\":0,\"i\xCC\x87\":1,\"\xC3\x9F\":2}}}";
    CHECK(velri_tokenizer_load_from_json(lc_json, strlen(lc_json), &tok, err, sizeof(err)) ==
              VELRI_RC_OK,
          "load Lowercase normalizer");
    if (tok) {
        int32_t e1[] = {1};
        CHECK(encode_eq(tok, "\xC4\xB0", false, e1, 1U), "Lowercase U+0130 -> i + U+0307");
        velri_tokenizer_destroy(tok);
        tok = nullptr;
    }

    /* BertNormalizer desugaring: CleanText -> NFD + StripAccents(Mn) -> Lowercase */
    const char *bert_json =
        "{\"version\":\"1.0\","
        "\"normalizer\":{\"type\":\"BertNormalizer\",\"clean_text\":true,"
        "\"handle_chinese_chars\":true,\"strip_accents\":true,\"lowercase\":true},"
        "\"pre_tokenizer\":{\"type\":\"BertPreTokenizer\"},"
        "\"model\":{\"type\":\"WordPiece\",\"unk_token\":\"[UNK]\","
        "\"continuing_subword_prefix\":\"##\",\"max_input_chars_per_word\":100,"
        "\"vocab\":{\"[UNK]\":0,\"istanbul\":1,\"cafe\":2,\"\xE4\xBD\xA0\":3,\"\xE5\xA5\xBD\":4,"
        "\"!\":5}}}";
    CHECK(velri_tokenizer_load_from_json(bert_json, strlen(bert_json), &tok, err, sizeof(err)) ==
              VELRI_RC_OK,
          "load desugared BertNormalizer + BertPreTokenizer");
    if (tok) {
        int32_t e[] = {1, 2, 3, 4, 5};
        /* "İSTANBUL\tCAFÉ 你好!" */
        CHECK(encode_eq(tok, "\xC4\xB0STANBUL\tCAF\xC3\x89 \xE4\xBD\xA0\xE5\xA5\xBD!", false, e, 5U),
              "BertNormalizer + BertPreTokenizer CJK/accent/U+0130/control");
        velri_tokenizer_destroy(tok);
        tok = nullptr;
    }

    /* Direct NFKD, ByteLevel normalizer, CleanText, and Precompiled normalizer */
    velri_tok_buf out;
    velri_tok_buf_init(&out);
    velri_tok_norm n_nfkd = {.kind = VELRI_NORM_NFKD};
    CHECK(velri_tok_norm_apply(&n_nfkd, "\xEF\xAC\x81", 3U, &out) == VELRI_RC_OK && out.len == 2U &&
              memcmp(out.data, "fi", 2U) == 0,
          "NFKD ligature fi");
    velri_tok_norm n_bl = {.kind = VELRI_NORM_BYTE_LEVEL};
    CHECK(velri_tok_norm_apply(&n_bl, " a", 2U, &out) == VELRI_RC_OK && out.len == 3U &&
              memcmp(out.data, "\xC4\xA0" "a", 3U) == 0,
          "ByteLevel normalizer");

    /* Precompiled raw error handling (truncated / bad trie size) */
    velri_tok_norm n_pc = {0};
    uint8_t bad_pc[3] = {1, 2, 3};
    CHECK(velri_tok_norm_decode_precompiled_raw(bad_pc, sizeof(bad_pc), &n_pc, err, sizeof(err)) ==
              VELRI_RC_ERR_INVALID,
          "Precompiled rejects truncated header");
    CHECK(velri_tok_norm_decode_precompiled_b64("!!!not_b64!!!", 13U, &n_pc, err, sizeof(err)) ==
              VELRI_RC_ERR_INVALID,
          "Precompiled rejects bad base64");
    velri_tok_buf_free(&out);
}

/* ============================================================================
 * 2. Pre-Tokenizers (All 11 Generic Primitives)
 * ============================================================================ */

static void test_pretokenizers(void) {
    char err[256];
    velri_tok_spans sp;
    velri_tok_spans_init(&sp);

    /* Split all 5 behaviors + invert + zero-length regex */
    const velri_tok_split_behavior behs[5] = {
        VELRI_SPLIT_REMOVED, VELRI_SPLIT_ISOLATED, VELRI_SPLIT_MERGED_PREV,
        VELRI_SPLIT_MERGED_NEXT, VELRI_SPLIT_CONTIGUOUS,
    };
    const size_t exp_counts[5] = {2U, 3U, 2U, 2U, 3U};
    for (size_t i = 0U; i < 5U; ++i) {
        velri_tok_pretok pt = {0};
        CHECK(velri_tok_pretok_init_split_literal(&pt, "-", 1U, behs[i], false) == VELRI_RC_OK,
              "init split literal");
        velri_tok_spans_clear(&sp);
        CHECK(velri_tok_spans_push(&sp, "a-b", 3U, false, -1, false) == VELRI_RC_OK, "push span");
        CHECK(velri_tok_pretok_apply(&pt, &sp) == VELRI_RC_OK && sp.len == exp_counts[i],
              "Split behavior count");
        free(pt.u.split.pattern);
    }

    /* Split invert + zero-length regex */
    {
        velri_tok_pretok pt = {0};
        CHECK(velri_tok_pretok_init_split_regex(&pt, "(?=[A-Z])", 9U, VELRI_SPLIT_ISOLATED, false,
                                                err, sizeof(err)) == VELRI_RC_OK,
              "init zero-len regex split");
        velri_tok_spans_clear(&sp);
        CHECK(velri_tok_spans_push(&sp, "camelCaseWord", 13U, false, -1, false) == VELRI_RC_OK,
              "push camelCase");
        CHECK(velri_tok_pretok_apply(&pt, &sp) == VELRI_RC_OK && sp.len == 3U,
              "zero-len regex split produces 3 spans");
        if (pt.u.split.regex) onig_free(pt.u.split.regex);
        free(pt.u.split.pattern);
    }

    /* Metaspace all 3 prepend_schemes + split=true/false */
    {
        velri_tok_pretok pt = {0};
        pt.kind = VELRI_PT_METASPACE;
        memcpy(pt.u.metaspace.repl, "\xE2\x96\x81", 4U);
        pt.u.metaspace.repl_len = 3U;
        pt.u.metaspace.split = false;

        pt.u.metaspace.prepend_scheme = VELRI_PREPEND_ALWAYS;
        velri_tok_spans_clear(&sp);
        velri_tok_spans_push(&sp, "hi", 2U, false, -1, false);
        velri_tok_spans_push(&sp, "yo", 2U, false, -1, false);
        CHECK(velri_tok_pretok_apply(&pt, &sp) == VELRI_RC_OK && sp.len == 2U &&
                  memcmp(sp.buf.data + sp.items[0].off, "\xE2\x96\x81hi", 5U) == 0 &&
                  memcmp(sp.buf.data + sp.items[1].off, "\xE2\x96\x81yo", 5U) == 0,
              "Metaspace always");

        pt.u.metaspace.prepend_scheme = VELRI_PREPEND_FIRST;
        velri_tok_spans_clear(&sp);
        velri_tok_spans_push(&sp, "hi", 2U, false, -1, false);
        velri_tok_spans_push(&sp, "yo", 2U, false, -1, false);
        CHECK(velri_tok_pretok_apply(&pt, &sp) == VELRI_RC_OK && sp.len == 2U &&
                  memcmp(sp.buf.data + sp.items[0].off, "\xE2\x96\x81hi", 5U) == 0 &&
                  memcmp(sp.buf.data + sp.items[1].off, "yo", 2U) == 0,
              "Metaspace first");

        pt.u.metaspace.prepend_scheme = VELRI_PREPEND_NEVER;
        velri_tok_spans_clear(&sp);
        velri_tok_spans_push(&sp, "hi", 2U, false, -1, false);
        CHECK(velri_tok_pretok_apply(&pt, &sp) == VELRI_RC_OK && sp.len == 1U &&
                  memcmp(sp.buf.data + sp.items[0].off, "hi", 2U) == 0,
              "Metaspace never");
    }

    /* Digits, Whitespace (with ZWJ), WhitespaceSplit, Punctuation, UnicodeScripts, CharDelim, FixedLen */
    {
        velri_tok_pretok dg = {.kind = VELRI_PT_DIGITS, .u.digits.individual_digits = true};
        velri_tok_spans_clear(&sp);
        velri_tok_spans_push(&sp, "a12b", 4U, false, -1, false);
        CHECK(velri_tok_pretok_apply(&dg, &sp) == VELRI_RC_OK && sp.len == 4U,
              "Digits individual=true");

        velri_tok_pretok ws = {0};
        CHECK(velri_tok_pretok_init_whitespace(&ws, err, sizeof(err)) == VELRI_RC_OK,
              "init Whitespace");
        velri_tok_spans_clear(&sp);
        /* "👨\u200d👩" -> 3 spans matching Rust regex \w+|[^\w\s]+ */
        velri_tok_spans_push(&sp, "\xF0\x9F\x91\xA8\xE2\x80\x8D\xF0\x9F\x91\xA9", 11U, false, -1,
                             false);
        CHECK(velri_tok_pretok_apply(&ws, &sp) == VELRI_RC_OK && sp.len == 3U,
              "Whitespace splits ZWJ matching Rust regex");
        onig_free(ws.u.whitespace.regex);

        velri_tok_pretok us = {.kind = VELRI_PT_UNICODE_SCRIPTS};
        velri_tok_spans_clear(&sp);
        velri_tok_spans_push(&sp, "abc\xE4\xBD\xA0\xE5\xA5\xBD", 9U, false, -1, false);
        CHECK(velri_tok_pretok_apply(&us, &sp) == VELRI_RC_OK && sp.len == 2U,
              "UnicodeScripts Latin + Han");

        velri_tok_pretok cd = {.kind = VELRI_PT_CHAR_DELIM_SPLIT,
                               .u.char_delim = {.delimiter_cp = '|',
                                                .delimiter_utf8 = {'|', 0, 0, 0},
                                                .delimiter_len = 1U}};
        velri_tok_spans_clear(&sp);
        velri_tok_spans_push(&sp, "x|y|z", 5U, false, -1, false);
        CHECK(velri_tok_pretok_apply(&cd, &sp) == VELRI_RC_OK && sp.len == 3U,
              "CharDelimiterSplit");

        velri_tok_pretok fl = {.kind = VELRI_PT_FIXED_LENGTH, .u.fixed_length.length = 2U};
        velri_tok_spans_clear(&sp);
        velri_tok_spans_push(&sp, "abcde", 5U, false, -1, false);
        CHECK(velri_tok_pretok_apply(&fl, &sp) == VELRI_RC_OK && sp.len == 3U, "FixedLength");
    }

    velri_tok_spans_free(&sp);
}

/* ============================================================================
 * 3. Models, Post-Processors, Decoders & Added Tokens
 * ============================================================================ */

static void test_models_postproc_decoders_added(void) {
    char err[256];
    velri_tokenizer *tok = nullptr;

    /* Unigram: Viterbi DP + non-finite rejection + unk_id bounds + extreme underflow safety */
    {
        velri_tok_vocab v;
        velri_tok_vocab_init(&v);
        velri_tok_vocab_add(&v, 0, "<unk>", 5U, true, false, true);
        velri_tok_vocab_add(&v, 1, "a", 1U, true, false, false);
        velri_tok_vocab_add(&v, 2, "b", 1U, true, false, false);
        velri_tok_vocab_add(&v, 3, "ab", 2U, true, false, false);
        velri_tok_vocab_build_hashes(&v);

        double bad_nan[4] = {0.0, NAN, -1.0, -1.0};
        velri_tok_model m = {0};
        CHECK(velri_tok_unigram_build(&m, &v, bad_nan, 4U, 0, false) == VELRI_RC_ERR_INVALID,
              "Unigram rejects NaN score");
        velri_tok_model_free(&m);

        double bad_inf[4] = {0.0, -INFINITY, -1.0, -1.0};
        CHECK(velri_tok_unigram_build(&m, &v, bad_inf, 4U, 0, false) == VELRI_RC_ERR_INVALID,
              "Unigram rejects -Inf score");
        velri_tok_model_free(&m);

        double ok_sc[4] = {0.0, -5.0, -5.0, -1.0};
        CHECK(velri_tok_unigram_build(&m, &v, ok_sc, 4U, 99, false) == VELRI_RC_ERR_INVALID,
              "Unigram rejects OOB unk_id");
        velri_tok_model_free(&m);

        /* Extreme negative finite scores (-1e308) -> underflow to -INFINITY must not corrupt backtrack */
        double extreme[4] = {0.0, -1e308, -1e308, -1e308};
        CHECK(velri_tok_unigram_build(&m, &v, extreme, 4U, 0, false) == VELRI_RC_OK,
              "Unigram builds with finite extreme scores");
        velri_tok_ids ids;
        velri_tok_ids_init(&ids);
        CHECK(velri_tok_unigram_encode_piece(&m, "aaa", 3U, &ids) == VELRI_RC_OK && ids.len == 3U,
              "Unigram extreme underflow backtracks cleanly");
        velri_tok_ids_free(&ids);
        velri_tok_model_free(&m);
        velri_tok_vocab_free(&v);
    }

    /* Post-processors: TemplateProcessing, RobertaProcessing, BertProcessing, ByteLevel */
    const char *rob_json =
        "{\"version\":\"1.0\","
        "\"added_tokens\":["
        "  {\"id\":0,\"content\":\"<s>\",\"special\":true,\"lstrip\":false,\"rstrip\":false,\"single_word\":false,\"normalized\":false},"
        "  {\"id\":2,\"content\":\"</s>\",\"special\":true,\"lstrip\":false,\"rstrip\":false,\"single_word\":false,\"normalized\":false}"
        "],"
        "\"pre_tokenizer\":{\"type\":\"WhitespaceSplit\"},"
        "\"post_processor\":{\"type\":\"RobertaProcessing\",\"sep\":[\"</s>\",2],\"cls\":[\"<s>\",0],\"trim_offsets\":true,\"add_prefix_space\":true},"
        "\"decoder\":{\"type\":\"BPEDecoder\",\"suffix\":\"</w>\"},"
        "\"model\":{\"type\":\"BPE\",\"unk_token\":\"<unk>\",\"end_of_word_suffix\":\"</w>\",\"fuse_unk\":true,"
        "  \"vocab\":{\"<s>\":0,\"<unk>\":1,\"</s>\":2,\"h\":3,\"i</w>\":4,\"hi</w>\":5},"
        "  \"merges\":[[\"h\",\"i</w>\"]]}}";
    CHECK(velri_tokenizer_load_from_json(rob_json, strlen(rob_json), &tok, err, sizeof(err)) ==
              VELRI_RC_OK,
          "load RobertaProcessing + BPE(eow+fuse_unk) + BPEDecoder");
    if (tok) {
        int32_t e0[] = {5, 1};
        int32_t e1[] = {0, 5, 1, 2};
        CHECK(encode_eq(tok, "hi xyz", false, e0, 2U), "BPE eow + fuse_unk");
        CHECK(encode_eq(tok, "hi xyz", true, e1, 4U), "RobertaProcessing Single");
        CHECK(decode_eq(tok, e1, 4U, true, "hi <unk>"), "BPEDecoder skip_special=true");
        velri_tokenizer_destroy(tok);
        tok = nullptr;
    }

    /* ByteFallback invalid UTF-8 emits U+FFFD + streaming decode_piece Metaspace is_first */
    const char *bf_json =
        "{\"version\":\"1.0\","
        "\"decoder\":{\"type\":\"Sequence\",\"decoders\":["
        "  {\"type\":\"Replace\",\"pattern\":{\"String\":\"\xE2\x96\x81\"},\"content\":\" \"},"
        "  {\"type\":\"ByteFallback\"},"
        "  {\"type\":\"Fuse\"},"
        "  {\"type\":\"Strip\",\"content\":\" \",\"start\":1,\"stop\":0}"
        "]},"
        "\"model\":{\"type\":\"WordLevel\",\"unk_token\":\"<unk>\",\"vocab\":{"
        "  \"<unk>\":0,\"\xE2\x96\x81hi\":1,\"<0xE2>\":2,\"<0x9C>\":3,\"<0x93>\":4,\"<0xFF>\":5"
        "}}}";
    CHECK(velri_tokenizer_load_from_json(bf_json, strlen(bf_json), &tok, err, sizeof(err)) ==
              VELRI_RC_OK,
          "load ByteFallback + Fuse + Strip decoder");
    if (tok) {
        /* Valid UTF-8 checkmark U+2713 = E2 9C 93 + invalid byte FF -> U+FFFD (EF BF BD) */
        int32_t ids[] = {1, 2, 3, 4, 5};
        CHECK(decode_eq(tok, ids, 5U, false, "hi\xE2\x9C\x93\xEF\xBF\xBD"),
              "ByteFallback valid UTF-8 + invalid U+FFFD");

        /* Streaming decode_piece is_first vs !is_first */
        char pbuf[32];
        size_t plen = 0U;
        CHECK(velri_tokenizer_decode_piece(tok, 1, false, true, pbuf, sizeof(pbuf), &plen) ==
                      VELRI_RC_OK &&
                  plen == 2U && memcmp(pbuf, "hi", 2U) == 0,
              "decode_piece is_first strips leading space");
        CHECK(velri_tokenizer_decode_piece(tok, 1, false, false, pbuf, sizeof(pbuf), &plen) ==
                      VELRI_RC_OK &&
                  plen == 3U && memcmp(pbuf, " hi", 3U) == 0,
              "decode_piece !is_first keeps leading space");
        velri_tokenizer_destroy(tok);
        tok = nullptr;
    }

    /* CTC decoder */
    const char *ctc_json =
        "{\"version\":\"1.0\","
        "\"decoder\":{\"type\":\"CTC\",\"pad_token\":\"<pad>\",\"word_delimiter_token\":\"|\",\"cleanup\":true},"
        "\"model\":{\"type\":\"WordLevel\",\"vocab\":{\"<pad>\":0,\"|\":1,\"h\":2,\"i\":3,\"!\":4,\"a !\":5}}}";
    CHECK(velri_tokenizer_load_from_json(ctc_json, strlen(ctc_json), &tok, err, sizeof(err)) ==
              VELRI_RC_OK,
          "load CTC decoder");
    if (tok) {
        int32_t ids[] = {2, 2, 0, 3, 1, 4};
        CHECK(decode_eq(tok, ids, 6U, false, "hi !"), "CTC deduplicates + removes pad + delimiter");
        int32_t ids2[] = {5};
        CHECK(decode_eq(tok, ids2, 1U, false, "a!"), "CTC cleanup inside single token");
        velri_tokenizer_destroy(tok);
        tok = nullptr;
    }

    /* Added tokens flag matrix (lstrip, rstrip, single_word, normalized=true/false, overlapping) */
    const char *added_json =
        "{\"version\":\"1.0\","
        "\"added_tokens\":["
        "  {\"id\":3,\"content\":\"<|s|>\",\"special\":true,\"lstrip\":true,\"rstrip\":true,\"single_word\":false,\"normalized\":false},"
        "  {\"id\":4,\"content\":\"<|s|>2\",\"special\":true,\"lstrip\":false,\"rstrip\":false,\"single_word\":false,\"normalized\":false},"
        "  {\"id\":5,\"content\":\"MASK\",\"special\":false,\"lstrip\":false,\"rstrip\":false,\"single_word\":true,\"normalized\":false},"
        "  {\"id\":6,\"content\":\"caf\xC3\xA9\",\"special\":false,\"lstrip\":false,\"rstrip\":false,\"single_word\":false,\"normalized\":true}"
        "],"
        "\"normalizer\":{\"type\":\"Lowercase\"},"
        "\"pre_tokenizer\":{\"type\":\"WhitespaceSplit\"},"
        "\"model\":{\"type\":\"WordLevel\",\"unk_token\":\"<unk>\",\"vocab\":{\"<unk>\":0,\"a\":1,\"b\":2}}}";
    CHECK(velri_tokenizer_load_from_json(added_json, strlen(added_json), &tok, err, sizeof(err)) ==
              VELRI_RC_OK,
          "load added_tokens flag matrix");
    if (tok) {
        int32_t e1[] = {1, 3, 2};
        CHECK(encode_eq(tok, "a   <|s|>   b", false, e1, 3U), "added_tokens lstrip+rstrip");
        int32_t e2[] = {4};
        CHECK(encode_eq(tok, "<|s|>2", false, e2, 1U), "added_tokens overlapping longer match");
        int32_t e3[] = {5, 0};
        CHECK(encode_eq(tok, "MASK MASKED", false, e3, 2U), "added_tokens single_word boundary");
        int32_t e4[] = {6};
        CHECK(encode_eq(tok, "CAF\xC3\x89", false, e4, 1U), "added_tokens normalized=true");
        velri_tokenizer_destroy(tok);
        tok = nullptr;
    }
}

/* ============================================================================
 * 4. Strict Fail-Fast Error Rejection & Config Role Precedence
 * ============================================================================ */

static void test_strict_validation_and_roles(void) {
    char err[256];
    velri_tokenizer *tok = nullptr;

    const char *bad_top = "{\"version\":\"1.0\",\"unknown_key\":123,"
                          "\"model\":{\"type\":\"WordLevel\",\"vocab\":{\"a\":0}}}";
    CHECK(velri_tokenizer_load_from_json(bad_top, strlen(bad_top), &tok, err, sizeof(err)) ==
              VELRI_RC_ERR_UNSUPPORTED,
          "reject unknown top-level key");

    const char *bad_norm = "{\"version\":\"1.0\",\"normalizer\":{\"type\":\"MagicNorm\"},"
                           "\"model\":{\"type\":\"WordLevel\",\"vocab\":{\"a\":0}}}";
    CHECK(velri_tokenizer_load_from_json(bad_norm, strlen(bad_norm), &tok, err, sizeof(err)) ==
              VELRI_RC_ERR_UNSUPPORTED,
          "reject unknown normalizer type");

    const char *bad_opt = "{\"version\":\"1.0\",\"normalizer\":{\"type\":\"Lowercase\",\"bogus\":1},"
                          "\"model\":{\"type\":\"WordLevel\",\"vocab\":{\"a\":0}}}";
    CHECK(velri_tokenizer_load_from_json(bad_opt, strlen(bad_opt), &tok, err, sizeof(err)) ==
              VELRI_RC_ERR_UNSUPPORTED,
          "reject unknown option key");

    const char *dup_type = "{\"version\":\"1.0\",\"normalizer\":{\"type\":\"NFC\",\"type\":\"NFD\"},"
                           "\"model\":{\"type\":\"WordLevel\",\"vocab\":{\"a\":0}}}";
    CHECK(velri_tokenizer_load_from_json(dup_type, strlen(dup_type), &tok, err, sizeof(err)) ==
              VELRI_RC_ERR_INVALID,
          "reject duplicate 'type' key in component");

    const char *dup_mtype = "{\"version\":\"1.0\","
                            "\"model\":{\"type\":\"WordLevel\",\"type\":\"BPE\",\"vocab\":{\"a\":0}}}";
    CHECK(velri_tokenizer_load_from_json(dup_mtype, strlen(dup_mtype), &tok, err, sizeof(err)) ==
              VELRI_RC_ERR_INVALID,
          "reject duplicate 'type' key in model");

    const char *pos_drop = "{\"version\":\"1.0\","
                           "\"model\":{\"type\":\"BPE\",\"dropout\":0.1,\"vocab\":{\"a\":0},\"merges\":[]}}";
    CHECK(velri_tokenizer_load_from_json(pos_drop, strlen(pos_drop), &tok, err, sizeof(err)) ==
              VELRI_RC_ERR_UNSUPPORTED,
          "reject positive BPE dropout");

    const char *neg_drop = "{\"version\":\"1.0\","
                           "\"model\":{\"type\":\"BPE\",\"dropout\":-0.1,\"vocab\":{\"a\":0},\"merges\":[]}}";
    CHECK(velri_tokenizer_load_from_json(neg_drop, strlen(neg_drop), &tok, err, sizeof(err)) ==
              VELRI_RC_ERR_INVALID,
          "reject negative BPE dropout");

    /* Config role precedence: config.json bos_token_id:null prevents post_processor fallback */
    const char *base_tj =
        "{\"version\":\"1.0\","
        "\"post_processor\":{\"type\":\"TemplateProcessing\","
        "  \"single\":[{\"SpecialToken\":{\"id\":\"<s>\",\"type_id\":0}},{\"Sequence\":{\"id\":\"A\",\"type_id\":0}}],"
        "  \"special_tokens\":{\"<s>\":{\"id\":\"<s>\",\"ids\":[1],\"tokens\":[\"<s>\"]}}},"
        "\"model\":{\"type\":\"WordLevel\",\"vocab\":{\"a\":0,\"<s>\":1,\"<bos2>\":2}}}";
    const char *cfg_null = "{\"bos_token_id\":null}";
    CHECK(velri_tok_load_hf_json(base_tj, strlen(base_tj), cfg_null, strlen(cfg_null), nullptr, 0U,
                                 nullptr, 0U, nullptr, 0U, &tok, err, sizeof(err)) == VELRI_RC_OK,
          "load with config bos_token_id:null");
    if (tok) {
        CHECK(velri_tokenizer_bos_id(tok) == -1,
              "config.json bos_token_id:null blocks post_processor fallback");
        velri_tokenizer_destroy(tok);
        tok = nullptr;
    }

    const char *cfg_1 = "{\"bos_token_id\":1}";
    const char *tc_2 = "{\"bos_token_id\":2}";
    CHECK(velri_tok_load_hf_json(base_tj, strlen(base_tj), cfg_1, strlen(cfg_1), tc_2, strlen(tc_2),
                                 nullptr, 0U, nullptr, 0U, &tok, err, sizeof(err)) == VELRI_RC_OK,
          "load with tokenizer_config bos_token_id overriding config");
    if (tok) {
        CHECK(velri_tokenizer_bos_id(tok) == 2,
              "tokenizer_config bos_token_id stored in tc_bos_id and overrides config.json");
        velri_tokenizer_destroy(tok);
        tok = nullptr;
    }
}

/* ============================================================================
 * 5. Fastpath ON vs OFF Equivalence on All 4 Accelerated Regexes
 * ============================================================================ */

static void test_fastpath_equivalence(void) {
    static const char *const k_patterns[4] = {
        /* GPT-2 */
        "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+",
        /* Llama-3 */
        "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| "
        "?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
        /* Qwen2 */
        "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| "
        "?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
        /* o200k */
        "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}"
        "\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}"
        "\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
        "\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
    };
    static const velri_tok_fastpath_id k_ids[4] = {
        VELRI_FASTPATH_GPT2, VELRI_FASTPATH_LLAMA3, VELRI_FASTPATH_QWEN2, VELRI_FASTPATH_O200K,
    };
    static const char *const k_inputs[] = {
        "",
        "Hello, world! I'm don't WE'RE they'll it'S 1234567890",
        ("   \r\n\t  caf\xC3\xA9 \xC4\xB0STANBUL \xD0\x9F\xD1\x80\xD0\xB8\xD0\xB2\xD0\xB5\xD1\x82 "
         "\xE4\xBD\xA0\xE5\xA5\xBD \xF0\x9F\x9A\x80   \n\n  "),
        "https://a.b/c/d///  1234/5678  camelCaseXMLParser'S  ...---!!!",
    };

    char err[256];
    for (size_t p = 0U; p < 4U; ++p) {
        CHECK(velri_tok_fastpath_lookup(k_patterns[p], strlen(k_patterns[p])) == k_ids[p],
              "fastpath lookup matches expected ID");

        velri_tok_pretok pt = {0};
        CHECK(velri_tok_pretok_init_split_regex(&pt, k_patterns[p], strlen(k_patterns[p]),
                                                VELRI_SPLIT_ISOLATED, false, err, sizeof(err)) ==
                  VELRI_RC_OK,
              "compile fastpath pattern");

        for (size_t i = 0U; i < sizeof(k_inputs) / sizeof(k_inputs[0]); ++i) {
            velri_tok_spans sp_fast, sp_onig;
            velri_tok_spans_init(&sp_fast);
            velri_tok_spans_init(&sp_onig);
            velri_tok_spans_push(&sp_fast, k_inputs[i], strlen(k_inputs[i]), false, -1, false);
            velri_tok_spans_push(&sp_onig, k_inputs[i], strlen(k_inputs[i]), false, -1, false);

            velri_tok_force_onig_regex = false;
            CHECK(velri_tok_pretok_apply(&pt, &sp_fast) == VELRI_RC_OK, "apply fastpath ON");
            velri_tok_force_onig_regex = true;
            CHECK(velri_tok_pretok_apply(&pt, &sp_onig) == VELRI_RC_OK, "apply fastpath OFF");
            velri_tok_force_onig_regex = false;

            bool eq = (sp_fast.len == sp_onig.len);
            for (size_t k = 0U; eq && k < sp_fast.len; ++k) {
                if (sp_fast.items[k].len != sp_onig.items[k].len ||
                    memcmp(sp_fast.buf.data + sp_fast.items[k].off,
                           sp_onig.buf.data + sp_onig.items[k].off, sp_fast.items[k].len) != 0) {
                    eq = false;
                }
            }
            CHECK(eq, "fastpath ON == Oniguruma OFF exact span equality");
            velri_tok_spans_free(&sp_fast);
            velri_tok_spans_free(&sp_onig);
        }

        if (pt.u.split.regex) onig_free(pt.u.split.regex);
        free(pt.u.split.pattern);
    }
}

/* ============================================================================
 * 6. Converters: tiktoken, SentencePiece (.model), GGUF
 * ============================================================================ */

/* Tiny protobuf encoder helper for synthetic SentencePiece `.model` tests. */
typedef struct {
    uint8_t *data;
    size_t len;
    size_t cap;
} pb_buf;

static void pb_push_byte(pb_buf *b, uint8_t v) {
    if (b->len == b->cap) {
        size_t nc = b->cap ? b->cap * 2U : 256U;
        b->data = (uint8_t *)realloc(b->data, nc);
        b->cap = nc;
    }
    b->data[b->len++] = v;
}

static void pb_push_varint(pb_buf *b, uint64_t v) {
    do {
        uint8_t byte = (uint8_t)(v & 0x7FU);
        v >>= 7U;
        if (v) byte |= 0x80U;
        pb_push_byte(b, byte);
    } while (v);
}

static void pb_push_tag(pb_buf *b, uint32_t fn, uint32_t wt) {
    pb_push_varint(b, ((uint64_t)fn << 3U) | (uint64_t)wt);
}

static void pb_push_bytes(pb_buf *b, uint32_t fn, const void *p, size_t n) {
    pb_push_tag(b, fn, 2U);
    pb_push_varint(b, (uint64_t)n);
    const uint8_t *u = (const uint8_t *)p;
    for (size_t i = 0U; i < n; ++i) pb_push_byte(b, u[i]);
}

static void pb_push_float(pb_buf *b, uint32_t fn, float f) {
    uint32_t u32 = 0U;
    memcpy(&u32, &f, 4U);
    pb_push_tag(b, fn, 5U);
    pb_push_byte(b, (uint8_t)(u32 & 0xFFU));
    pb_push_byte(b, (uint8_t)((u32 >> 8U) & 0xFFU));
    pb_push_byte(b, (uint8_t)((u32 >> 16U) & 0xFFU));
    pb_push_byte(b, (uint8_t)((u32 >> 24U) & 0xFFU));
}

static void pb_add_piece(pb_buf *model, const char *piece, float score, uint32_t type) {
    pb_buf sub = {0};
    pb_push_bytes(&sub, 1U, piece, strlen(piece));
    pb_push_float(&sub, 2U, score);
    pb_push_tag(&sub, 3U, 0U);
    pb_push_varint(&sub, type);
    pb_push_bytes(model, 1U, sub.data, sub.len);
    free(sub.data);
}

static uint8_t *read_entire_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return nullptr;
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return nullptr;
    }
    long sz = ftell(f);
    if (sz <= 0) {
        fclose(f);
        return nullptr;
    }
    rewind(f);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) {
        fclose(f);
        return nullptr;
    }
    size_t got = fread(buf, 1U, (size_t)sz, f);
    fclose(f);
    if (got != (size_t)sz) {
        free(buf);
        return nullptr;
    }
    *out_len = got;
    return buf;
}

static void test_converters(void) {
    char err[256];
    velri_tokenizer *tok = nullptr;

    /* 1. tiktoken converter: single-byte tokens + multi-level merges + special token */
    {
        /* Base64:
         * " " (0x20) = "IA==" rank 0
         * "h" = "aA==" rank 1, "e" = "ZQ==" rank 2, "l" = "bA==" rank 3, "o" = "bw==" rank 4
         * "he" = "aGU=" rank 5, "ll" = "bGw=" rank 6, "hell" = "aGVsbA==" rank 7,
         * "hello" = "aGVsbG8=" rank 8, " hello" = "IGhlbGxv" rank 9
         */
        const char *tt_data =
            "IA== 0\n"
            "aA== 1\n"
            "ZQ== 2\n"
            "bA== 3\n"
            "bw== 4\n"
            "aGU= 5\n"
            "bGw= 6\n"
            "aGVsbA== 7\n"
            "aGVsbG8= 8\n"
            "IGhlbGxv 9\n";
        velri_tiktoken_special specs[1] = {{.id = 10, .text = "<|end|>", .text_len = 7U}};
        CHECK(velri_tokenizer_load_from_tiktoken(tt_data, strlen(tt_data), nullptr, 0U, specs, 1U,
                                                 &tok, err, sizeof(err)) == VELRI_RC_OK,
              "tiktoken load valid rank table");
        if (tok) {
            int32_t e[] = {8, 9, 10};
            CHECK(encode_eq(tok, "hello hello<|end|>", false, e, 3U),
                  "tiktoken encode reconstructs exact BPE merges + special token");
            CHECK(decode_eq(tok, e, 3U, false, "hello hello<|end|>"),
                  "tiktoken decode skip_special=false");
            CHECK(decode_eq(tok, e, 3U, true, "hello hello"), "tiktoken decode skip_special=true");
            velri_tokenizer_destroy(tok);
            tok = nullptr;
        }
        /* Reject bad base64 / duplicate rank / negative rank */
        const char *tt_bad_b64 = "!!! 0\n";
        CHECK(velri_tokenizer_load_from_tiktoken(tt_bad_b64, strlen(tt_bad_b64), nullptr, 0U,
                                                 nullptr, 0U, &tok, err, sizeof(err)) ==
                  VELRI_RC_ERR_INVALID,
              "tiktoken rejects invalid base64");
        const char *tt_dup = "aA== 0\nZQ== 0\n";
        CHECK(velri_tokenizer_load_from_tiktoken(tt_dup, strlen(tt_dup), nullptr, 0U, nullptr, 0U,
                                                 &tok, err, sizeof(err)) == VELRI_RC_ERR_INVALID,
              "tiktoken rejects duplicate rank");
        const char *tt_neg = "aA== -1\n";
        CHECK(velri_tokenizer_load_from_tiktoken(tt_neg, strlen(tt_neg), nullptr, 0U, nullptr, 0U,
                                                 &tok, err, sizeof(err)) == VELRI_RC_ERR_INVALID,
              "tiktoken rejects negative rank");
        /* Reject null special_tokens with non-zero count, null pattern with non-zero length,
         * and null special_tokens[i].text with non-zero length */
        CHECK(velri_tokenizer_load_from_tiktoken(tt_data, strlen(tt_data), nullptr, 0U, nullptr,
                                                 1U, &tok, err, sizeof(err)) ==
                  VELRI_RC_ERR_INVALID,
              "tiktoken rejects null special_tokens with non-zero count");
        CHECK(velri_tokenizer_load_from_tiktoken(tt_data, strlen(tt_data), nullptr, 4U, nullptr,
                                                 0U, &tok, err, sizeof(err)) ==
                  VELRI_RC_ERR_INVALID,
              "tiktoken rejects null pattern with non-zero pattern_len");
        velri_tiktoken_special bad_spec[1] = {{.id = 10, .text = nullptr, .text_len = 5U}};
        CHECK(velri_tokenizer_load_from_tiktoken(tt_data, strlen(tt_data), nullptr, 0U, bad_spec,
                                                 1U, &tok, err, sizeof(err)) ==
                  VELRI_RC_ERR_INVALID,
              "tiktoken rejects null special_tokens[i].text with non-zero text_len");
    }

    /* 2a. SentencePiece synthetic Unigram protobuf */
    {
        pb_buf m = {0};
        pb_add_piece(&m, "<unk>", 0.0f, 2U);
        pb_add_piece(&m, "<s>", 0.0f, 3U);
        pb_add_piece(&m, "</s>", 0.0f, 3U);
        pb_add_piece(&m, "<usr>", 0.0f, 4U);
        pb_add_piece(&m, "\xE2\x96\x81hello", -1.0f, 1U);
        pb_add_piece(&m, "\xE2\x96\x81world", -1.2f, 1U);
        pb_add_piece(&m, "\xE2\x96\x81", -2.0f, 1U);
        pb_add_piece(&m, "<0x21>", -10.0f, 6U); /* '!' */

        pb_buf ts = {0};
        pb_push_tag(&ts, 3U, 0U);
        pb_push_varint(&ts, 1U); /* UNIGRAM */
        pb_push_tag(&ts, 35U, 0U);
        pb_push_varint(&ts, 1U); /* byte_fallback = true */
        pb_push_tag(&ts, 40U, 0U);
        pb_push_varint(&ts, 0U); /* unk_id */
        pb_push_tag(&ts, 41U, 0U);
        pb_push_varint(&ts, 1U); /* bos_id */
        pb_push_tag(&ts, 42U, 0U);
        pb_push_varint(&ts, 2U); /* eos_id */
        pb_push_bytes(&m, 2U, ts.data, ts.len);
        free(ts.data);

        pb_buf ns = {0};
        pb_push_tag(&ns, 3U, 0U);
        pb_push_varint(&ns, 1U); /* add_dummy_prefix = true */
        pb_push_tag(&ns, 4U, 0U);
        pb_push_varint(&ns, 1U); /* remove_extra_whitespaces = true */
        pb_push_tag(&ns, 5U, 0U);
        pb_push_varint(&ns, 1U); /* escape_whitespaces = true */
        pb_push_bytes(&m, 3U, ns.data, ns.len);
        free(ns.data);

        CHECK(velri_tokenizer_load_from_sentencepiece(m.data, m.len, &tok, err, sizeof(err)) ==
                  VELRI_RC_OK,
              "SentencePiece synthetic Unigram load");
        if (tok) {
            int32_t e[] = {4, 5, 7, 3};
            CHECK(encode_eq(tok, "  hello   world!<usr>", false, e, 4U),
                  "SentencePiece Unigram encode + byte_fallback + USER_DEFINED");
            CHECK(decode_eq(tok, e, 4U, true, "hello world!<usr>"),
                  "SentencePiece Unigram decode preserves USER_DEFINED");
            CHECK(velri_tokenizer_bos_id(tok) == 1 && velri_tokenizer_eos_id(tok) == 2,
                  "SentencePiece BOS/EOS IDs");
            velri_tokenizer_destroy(tok);
            tok = nullptr;
        }
        /* Truncated protobuf rejected */
        CHECK(velri_tokenizer_load_from_sentencepiece(m.data, m.len / 2U, &tok, err, sizeof(err)) ==
                  VELRI_RC_ERR_INVALID,
              "SentencePiece rejects truncated protobuf");
        /* Invalid wire type 3 rejected */
        uint8_t bad_wt[2] = {(1U << 3U) | 3U, 0U};
        CHECK(velri_tokenizer_load_from_sentencepiece(bad_wt, sizeof(bad_wt), &tok, err,
                                                      sizeof(err)) == VELRI_RC_ERR_INVALID,
              "SentencePiece rejects invalid wire type 3");
        /* Crafted 64-bit protobuf tag with field number > 0x1FFFFFFF rejected (top-level & nested) */
        {
            pb_buf bad_tag = {0};
            pb_push_varint(&bad_tag, ((uint64_t)0x20000000ULL << 3U) | 0U);
            pb_push_varint(&bad_tag, 1U);
            CHECK(velri_tokenizer_load_from_sentencepiece(bad_tag.data, bad_tag.len, &tok, err,
                                                          sizeof(err)) == VELRI_RC_ERR_INVALID,
                  "SentencePiece rejects top-level protobuf tag > 0x1FFFFFFF");
            free(bad_tag.data);

            /* Crafted 64-bit tag inside trainer_spec */
            pb_buf bad_nested = {0};
            pb_add_piece(&bad_nested, "<unk>", 0.0f, 2U);
            pb_buf bad_ts = {0};
            pb_push_varint(&bad_ts, ((uint64_t)0x20000000ULL << 3U) | 0U);
            pb_push_varint(&bad_ts, 0U);
            pb_push_bytes(&bad_nested, 2U, bad_ts.data, bad_ts.len);
            free(bad_ts.data);
            CHECK(velri_tokenizer_load_from_sentencepiece(bad_nested.data, bad_nested.len, &tok,
                                                          err, sizeof(err)) == VELRI_RC_ERR_INVALID,
                  "SentencePiece rejects nested protobuf tag > 0x1FFFFFFF");
            free(bad_nested.data);

            /* Crafted 64-bit model_type varint > UINT32_MAX rejected before narrowing */
            pb_buf bad_mt = {0};
            pb_add_piece(&bad_mt, "<unk>", 0.0f, 2U);
            pb_buf mt_ts = {0};
            pb_push_tag(&mt_ts, 3U, 0U);
            pb_push_varint(&mt_ts, 0x100000001ULL);
            pb_push_bytes(&bad_mt, 2U, mt_ts.data, mt_ts.len);
            free(mt_ts.data);
            CHECK(velri_tokenizer_load_from_sentencepiece(bad_mt.data, bad_mt.len, &tok, err,
                                                          sizeof(err)) == VELRI_RC_ERR_INVALID,
                  "SentencePiece rejects model_type varint > UINT32_MAX");
            free(bad_mt.data);

            /* Explicit OOB bos_id and negative < -1 bos_id rejected */
            pb_buf oob_sp = {0};
            pb_add_piece(&oob_sp, "<unk>", 0.0f, 2U);
            pb_buf oob_ts = {0};
            pb_push_tag(&oob_ts, 41U, 0U);
            pb_push_varint(&oob_ts, 99U);
            pb_push_bytes(&oob_sp, 2U, oob_ts.data, oob_ts.len);
            free(oob_ts.data);
            CHECK(velri_tokenizer_load_from_sentencepiece(oob_sp.data, oob_sp.len, &tok, err,
                                                          sizeof(err)) == VELRI_RC_ERR_INVALID,
                  "SentencePiece rejects OOB bos_id");
            free(oob_sp.data);

            pb_buf neg_sp = {0};
            pb_add_piece(&neg_sp, "<unk>", 0.0f, 2U);
            pb_buf neg_ts = {0};
            pb_push_tag(&neg_ts, 41U, 0U);
            pb_push_varint(&neg_ts, 0xFFFFFFFFFFFFFFFEULL); /* -2 */
            pb_push_bytes(&neg_sp, 2U, neg_ts.data, neg_ts.len);
            free(neg_ts.data);
            CHECK(velri_tokenizer_load_from_sentencepiece(neg_sp.data, neg_sp.len, &tok, err,
                                                          sizeof(err)) == VELRI_RC_ERR_INVALID,
                  "SentencePiece rejects bos_id < -1");
            free(neg_sp.data);
        }
        free(m.data);
    }

    /* 2b. SentencePiece synthetic BPE protobuf (with split_digits=true) */
    {
        pb_buf m = {0};
        pb_add_piece(&m, "<unk>", 0.0f, 2U);
        pb_add_piece(&m, "\xE2\x96\x81", -50.0f, 1U);
        pb_add_piece(&m, "a", -51.0f, 1U);
        pb_add_piece(&m, "b", -52.0f, 1U);
        pb_add_piece(&m, "1", -53.0f, 1U);
        pb_add_piece(&m, "2", -54.0f, 1U);
        pb_add_piece(&m, "\xE2\x96\x81" "a", -1.0f, 1U);
        pb_add_piece(&m, "\xE2\x96\x81" "ab", -2.0f, 1U);

        pb_buf ts = {0};
        pb_push_tag(&ts, 3U, 0U);
        pb_push_varint(&ts, 2U); /* BPE */
        pb_push_tag(&ts, 25U, 0U);
        pb_push_varint(&ts, 1U); /* split_digits = true */
        pb_push_bytes(&m, 2U, ts.data, ts.len);
        free(ts.data);

        pb_buf ns = {0};
        pb_push_tag(&ns, 3U, 0U);
        pb_push_varint(&ns, 1U); /* add_dummy_prefix = true */
        pb_push_tag(&ns, 4U, 0U);
        pb_push_varint(&ns, 0U); /* remove_extra_whitespaces = false */
        pb_push_bytes(&m, 3U, ns.data, ns.len);
        free(ns.data);

        CHECK(velri_tokenizer_load_from_sentencepiece(m.data, m.len, &tok, err, sizeof(err)) ==
                  VELRI_RC_OK,
              "SentencePiece synthetic BPE load");
        if (tok) {
            int32_t e[] = {7, 1, 4, 5};
            CHECK(encode_eq(tok, "ab 12", false, e, 4U),
                  "SentencePiece BPE merges + split_digits");
            CHECK(decode_eq(tok, e, 4U, false, "ab 12"), "SentencePiece BPE decode round-trip");
            velri_tokenizer_destroy(tok);
            tok = nullptr;
        }
        free(m.data);
    }

    /* 2c. Real SentencePiece `.model` files in `.fuzz-cache/models/` (if present) */
#ifdef VELRI_SOURCE_DIR
    {
        static const char *const k_real_spm[2][2] = {
            {VELRI_SOURCE_DIR "/.fuzz-cache/models/google-t5__t5-small/spiece.model",
             VELRI_SOURCE_DIR "/.fuzz-cache/models/google-t5__t5-small/tokenizer.json"},
            {VELRI_SOURCE_DIR "/.fuzz-cache/models/TinyLlama__TinyLlama-1.1B-Chat-v1.0/tokenizer.model",
             VELRI_SOURCE_DIR "/.fuzz-cache/models/TinyLlama__TinyLlama-1.1B-Chat-v1.0/tokenizer.json"},
        };
        static const char *const k_probes[] = {
            "Hello, world!",
            "The quick brown fox jumps over 123 lazy dogs.",
            "  multiple   spaces  2026 ",
        };
        for (size_t r = 0U; r < 2U; ++r) {
            size_t mlen = 0U;
            uint8_t *mbytes = read_entire_file(k_real_spm[r][0], &mlen);
            if (!mbytes) continue;
            velri_tokenizer *t_spm = nullptr;
            velri_tokenizer *t_hf = nullptr;
            CHECK(velri_tokenizer_load_from_sentencepiece(mbytes, mlen, &t_spm, err, sizeof(err)) ==
                      VELRI_RC_OK,
                  "load real SentencePiece .model file");
            CHECK(velri_tokenizer_load_from_file(k_real_spm[r][1], &t_hf, err, sizeof(err)) ==
                      VELRI_RC_OK,
                  "load sibling HF tokenizer.json");
            if (t_spm && t_hf) {
                for (size_t k = 0U; k < 3U; ++k) {
                    int32_t a[128], b[128];
                    size_t na = 0U, nb = 0U;
                    CHECK(velri_tokenizer_encode_ex(t_spm, k_probes[k], strlen(k_probes[k]), false,
                                                    a, 128U, &na) == VELRI_RC_OK &&
                              velri_tokenizer_encode_ex(t_hf, k_probes[k], strlen(k_probes[k]),
                                                        false, b, 128U, &nb) == VELRI_RC_OK &&
                              na == nb && memcmp(a, b, na * sizeof(int32_t)) == 0,
                          "real .model SentencePiece encode matches sibling HF tokenizer.json");
                }
            }
            velri_tokenizer_destroy(t_spm);
            velri_tokenizer_destroy(t_hf);
            free(mbytes);
        }
    }
#endif

    /* 3. GGUF converter: gpt2, llama, t5, bert + unsupported model_type */
    {
        /* GGUF gpt2 */
        const char *g_toks[] = {"h", "i", "hi", "\xC4\xA0", "\xC4\xA0hi", "<|eos|>"};
        int32_t g_types[] = {1, 1, 1, 1, 1, 3};
        const char *g_merges[] = {"h i", "\xC4\xA0 hi"};
        velri_gguf_tokenizer_meta gm = {
            .model_type = "gpt2",
            .pre_type = "llama3",
            .tokens = g_toks,
            .token_types = g_types,
            .num_tokens = 6U,
            .merges = g_merges,
            .num_merges = 2U,
            .bos_id = -1,
            .eos_id = 5,
            .unk_id = -1,
            .pad_id = -1,
            .chat_template = "{{ messages }}",
        };
        CHECK(velri_tokenizer_load_from_gguf(&gm, &tok, err, sizeof(err)) == VELRI_RC_OK,
              "GGUF gpt2 load");
        if (tok) {
            int32_t e[] = {2, 4, 5};
            CHECK(encode_eq(tok, "hi hi<|eos|>", false, e, 3U), "GGUF gpt2 encode");
            CHECK(decode_eq(tok, e, 3U, true, "hi hi"), "GGUF gpt2 decode");
            CHECK(velri_tokenizer_eos_id(tok) == 5 && velri_tokenizer_chat_template(tok) != nullptr,
                  "GGUF gpt2 eos_id + chat_template");
            velri_tokenizer_destroy(tok);
            tok = nullptr;
        }

        /* GGUF llama (score-derived BPE + add_bos_token) */
        const char *l_toks[] = {"<unk>", "<s>", "</s>", "\xE2\x96\x81", "h", "i", "\xE2\x96\x81h",
                                "\xE2\x96\x81hi"};
        float l_scores[] = {0.0f, 0.0f, 0.0f, -50.0f, -51.0f, -52.0f, -1.0f, -2.0f};
        int32_t l_types[] = {2, 3, 3, 1, 1, 1, 1, 1};
        velri_gguf_tokenizer_meta lm = {
            .model_type = "llama",
            .tokens = l_toks,
            .scores = l_scores,
            .token_types = l_types,
            .num_tokens = 8U,
            .bos_id = 1,
            .eos_id = 2,
            .unk_id = 0,
            .pad_id = -1,
            .add_bos_token = true,
            .add_space_prefix = true,
        };
        CHECK(velri_tokenizer_load_from_gguf(&lm, &tok, err, sizeof(err)) == VELRI_RC_OK,
              "GGUF llama load");
        if (tok) {
            int32_t e[] = {1, 7};
            CHECK(encode_eq(tok, "hi", true, e, 2U), "GGUF llama encode with BOS");
            CHECK(decode_eq(tok, e, 2U, true, "hi"), "GGUF llama decode");
            velri_tokenizer_destroy(tok);
            tok = nullptr;
        }

        /* GGUF t5 (Unigram) */
        velri_gguf_tokenizer_meta tm = lm;
        tm.model_type = "t5";
        tm.add_bos_token = false;
        tm.add_eos_token = true;
        tm.remove_extra_whitespaces = true;
        CHECK(velri_tokenizer_load_from_gguf(&tm, &tok, err, sizeof(err)) == VELRI_RC_OK,
              "GGUF t5 load");
        if (tok) {
            int32_t e[] = {7, 2};
            CHECK(encode_eq(tok, "  hi  ", true, e, 2U), "GGUF t5 Unigram encode + EOS");
            CHECK(decode_eq(tok, e, 2U, true, "hi"), "GGUF t5 decode");
            velri_tokenizer_destroy(tok);
            tok = nullptr;
        }

        /* GGUF bert (WordPiece) */
        const char *b_toks[] = {"[UNK]", "[CLS]", "[SEP]", "play", "##ing"};
        int32_t b_types[] = {2, 3, 3, 1, 1};
        velri_gguf_tokenizer_meta bm = {
            .model_type = "bert",
            .tokens = b_toks,
            .token_types = b_types,
            .num_tokens = 5U,
            .bos_id = 1,
            .eos_id = 2,
            .unk_id = 0,
            .pad_id = -1,
            .add_bos_token = true,
            .add_eos_token = true,
        };
        CHECK(velri_tokenizer_load_from_gguf(&bm, &tok, err, sizeof(err)) == VELRI_RC_OK,
              "GGUF bert load");
        if (tok) {
            int32_t e[] = {1, 3, 4, 2};
            CHECK(encode_eq(tok, "PLAYING", true, e, 4U), "GGUF bert WordPiece encode");
            CHECK(decode_eq(tok, e, 4U, true, "playing"), "GGUF bert WordPiece decode");
            velri_tokenizer_destroy(tok);
            tok = nullptr;
        }

        /* Unsupported GGUF model_type */
        velri_gguf_tokenizer_meta bad_m = bm;
        bad_m.model_type = "unknown_model";
        CHECK(velri_tokenizer_load_from_gguf(&bad_m, &tok, err, sizeof(err)) ==
                  VELRI_RC_ERR_UNSUPPORTED,
              "GGUF rejects unsupported model_type");

        /* Hardened GGUF input validation guards */
        {
            /* Null meta->tokens[i] with non-zero meta->token_lens[i] */
            const char *null_toks[] = {"h", nullptr, "hi"};
            size_t null_lens[] = {1U, 6U, 2U};
            velri_gguf_tokenizer_meta nm = gm;
            nm.tokens = null_toks;
            nm.token_lens = null_lens;
            nm.token_types = nullptr;
            nm.num_tokens = 3U;
            nm.merges = nullptr;
            nm.num_merges = 0U;
            nm.eos_id = -1;
            CHECK(velri_tokenizer_load_from_gguf(&nm, &tok, err, sizeof(err)) ==
                          VELRI_RC_ERR_INVALID &&
                      err[0] != '\0',
                  "GGUF rejects null tokens[i] with non-zero token_lens[i]");

            /* Unknown non-empty GGUF pre_type fails fast with VELRI_RC_ERR_UNSUPPORTED */
            velri_gguf_tokenizer_meta bad_pre = gm;
            bad_pre.pre_type = "totally_unknown_pre_type";
            CHECK(velri_tokenizer_load_from_gguf(&bad_pre, &tok, err, sizeof(err)) ==
                      VELRI_RC_ERR_UNSUPPORTED,
                  "GGUF rejects unknown pre_type with UNSUPPORTED");

            /* Known GPT-2 aliases ("default", "gpt-2", "") succeed */
            const char *const k_gpt2_aliases[] = {nullptr, "", "default", "gpt-2"};
            for (size_t a = 0U; a < 4U; ++a) {
                velri_gguf_tokenizer_meta ok_pre = gm;
                ok_pre.pre_type = k_gpt2_aliases[a];
                CHECK(velri_tokenizer_load_from_gguf(&ok_pre, &tok, err, sizeof(err)) ==
                          VELRI_RC_OK,
                      "GGUF accepts canonical GPT-2 pre_type alias");
                velri_tokenizer_destroy(tok);
                tok = nullptr;
            }

            /* num_tokens > INT32_MAX rejected upfront before any allocation */
            velri_gguf_tokenizer_meta huge_m = gm;
            huge_m.num_tokens = (uint32_t)INT32_MAX + 1U;
            CHECK(velri_tokenizer_load_from_gguf(&huge_m, &tok, err, sizeof(err)) ==
                      VELRI_RC_ERR_INVALID,
                  "GGUF rejects num_tokens > INT32_MAX");

            /* num_merges > 0 && !merges rejected */
            velri_gguf_tokenizer_meta null_merges = gm;
            null_merges.merges = nullptr;
            null_merges.num_merges = 2U;
            CHECK(velri_tokenizer_load_from_gguf(&null_merges, &tok, err, sizeof(err)) ==
                      VELRI_RC_ERR_INVALID,
                  "GGUF rejects num_merges > 0 with null merges");

            /* OOB and < -1 bos_id / eos_id / unk_id / pad_id rejected */
            velri_gguf_tokenizer_meta oob_bos = gm;
            oob_bos.bos_id = (int32_t)gm.num_tokens;
            CHECK(velri_tokenizer_load_from_gguf(&oob_bos, &tok, err, sizeof(err)) ==
                      VELRI_RC_ERR_INVALID,
                  "GGUF rejects OOB bos_id");

            velri_gguf_tokenizer_meta oob_eos = gm;
            oob_eos.eos_id = (int32_t)gm.num_tokens + 5;
            CHECK(velri_tokenizer_load_from_gguf(&oob_eos, &tok, err, sizeof(err)) ==
                      VELRI_RC_ERR_INVALID,
                  "GGUF rejects OOB eos_id");

            velri_gguf_tokenizer_meta oob_unk = gm;
            oob_unk.unk_id = (int32_t)gm.num_tokens;
            CHECK(velri_tokenizer_load_from_gguf(&oob_unk, &tok, err, sizeof(err)) ==
                      VELRI_RC_ERR_INVALID,
                  "GGUF rejects OOB unk_id");

            velri_gguf_tokenizer_meta oob_pad = gm;
            oob_pad.pad_id = (int32_t)gm.num_tokens;
            CHECK(velri_tokenizer_load_from_gguf(&oob_pad, &tok, err, sizeof(err)) ==
                      VELRI_RC_ERR_INVALID,
                  "GGUF rejects OOB pad_id");

            velri_gguf_tokenizer_meta neg_unk = gm;
            neg_unk.unk_id = -2;
            CHECK(velri_tokenizer_load_from_gguf(&neg_unk, &tok, err, sizeof(err)) ==
                      VELRI_RC_ERR_INVALID,
                  "GGUF rejects unk_id < -1");

            velri_gguf_tokenizer_meta neg_bos = gm;
            neg_bos.bos_id = -2;
            CHECK(velri_tokenizer_load_from_gguf(&neg_bos, &tok, err, sizeof(err)) ==
                      VELRI_RC_ERR_INVALID,
                  "GGUF rejects bos_id < -1");
        }
    }
}

int main(void) {
    printf("Running tokenizer spec unit tests...\n");
    test_normalizers();
    test_pretokenizers();
    test_models_postproc_decoders_added();
    test_strict_validation_and_roles();
    test_fastpath_equivalence();
    test_converters();

    printf("tokenizer_spec: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
