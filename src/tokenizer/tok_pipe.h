#ifndef VELRI_TOK_PIPE_H
#define VELRI_TOK_PIPE_H

#include "velri/velri.h"

#include <oniguruma.h>
#include <stddef.h>
#include <stdint.h>

/* ============================================================================
 * Buffer & Owned-Span Primitives
 * ============================================================================
 * Spans store (off, len) offsets into their owning `velri_tok_buf` so buffer
 * reallocations never invalidate span references.
 */

typedef struct {
    char *data;
    size_t len;
    size_t cap;
} velri_tok_buf;

typedef struct {
    size_t off;            /* byte offset into owning velri_tok_spans.buf */
    size_t len;            /* byte length */
    int32_t token_id;      /* >= 0 when is_matched, otherwise -1 */
    bool is_matched;       /* true when matched by AddedVocabulary (bypasses norm/pretok/model) */
    bool is_special;       /* true when matched added token is marked special */
    bool not_at_start;     /* true when original start offset > 0 (leading bytes dropped) */
    bool disallow_special; /* true when span must not emit special token IDs via model lookup */
    size_t orig_start;     /* original byte start in input text (used between pass1 and pass2) */
    size_t orig_end;       /* original byte end in input text (used between pass1 and pass2) */
} velri_tok_span;

typedef struct {
    velri_tok_buf buf;
    velri_tok_span *items;
    size_t len;
    size_t cap;
} velri_tok_spans;

typedef struct {
    size_t start;
    size_t end;
} velri_tok_match;

typedef struct {
    velri_tok_match *items;
    size_t len;
    size_t cap;
} velri_tok_matches;

void velri_tok_buf_init(velri_tok_buf *b);
void velri_tok_buf_free(velri_tok_buf *b);
void velri_tok_buf_clear(velri_tok_buf *b);
velri_rc velri_tok_buf_reserve(velri_tok_buf *b, size_t extra);
velri_rc velri_tok_buf_append(velri_tok_buf *b, const char *src, size_t len);
velri_rc velri_tok_buf_append_byte(velri_tok_buf *b, uint8_t byte);
velri_rc velri_tok_buf_append_cp(velri_tok_buf *b, uint32_t cp);

void velri_tok_spans_init(velri_tok_spans *sp);
void velri_tok_spans_free(velri_tok_spans *sp);
void velri_tok_spans_clear(velri_tok_spans *sp);
void velri_tok_spans_swap(velri_tok_spans *a, velri_tok_spans *b);
velri_rc velri_tok_spans_push(velri_tok_spans *sp, const char *text, size_t len, bool is_matched,
                              int32_t token_id, bool is_special);

void velri_tok_matches_init(velri_tok_matches *m);
void velri_tok_matches_free(velri_tok_matches *m);
velri_rc velri_tok_matches_push(velri_tok_matches *m, size_t start, size_t end);

/* ============================================================================
 * Generic Normalizer IR (13 Primitives)
 * ============================================================================ */

typedef enum {
    VELRI_NORM_SEQUENCE = 0,
    VELRI_NORM_NFC,
    VELRI_NORM_NFD,
    VELRI_NORM_NFKC,
    VELRI_NORM_NFKD,
    VELRI_NORM_LOWERCASE,
    VELRI_NORM_STRIP,
    VELRI_NORM_STRIP_ACCENTS,
    VELRI_NORM_REPLACE,
    VELRI_NORM_PREPEND,
    VELRI_NORM_BYTE_LEVEL,
    VELRI_NORM_PRECOMPILED,
    VELRI_NORM_CLEAN_TEXT,
} velri_tok_norm_kind;

typedef struct velri_tok_norm velri_tok_norm;

struct velri_tok_norm {
    velri_tok_norm_kind kind;
    union {
        struct {
            velri_tok_norm **items;
            size_t count;
        } seq;
        struct {
            bool strip_left;
            bool strip_right;
        } strip;
        struct {
            /* false = strip all Unicode Mark categories (Mn|Mc|Me);
             * true  = strip nonspacing marks only (Mn). */
            bool nonspacing_only;
        } strip_accents;
        struct {
            bool is_regex;
            char *pattern;
            size_t pattern_len;
            OnigRegex regex;
            char *content;
            size_t content_len;
        } replace;
        struct {
            char *prepend;
            size_t prepend_len;
        } prepend;
        struct {
            uint32_t *trie;
            size_t trie_len;
            char *normalized;
            size_t normalized_len;
        } precompiled;
        struct {
            bool clean_text;
            bool handle_chinese_chars;
        } clean_text;
    } u;
};

/* ============================================================================
 * Generic Pre-Tokenizer IR (11 Primitives)
 * ============================================================================ */

typedef enum {
    VELRI_SPLIT_REMOVED = 0,
    VELRI_SPLIT_ISOLATED,
    VELRI_SPLIT_MERGED_PREV,
    VELRI_SPLIT_MERGED_NEXT,
    VELRI_SPLIT_CONTIGUOUS,
} velri_tok_split_behavior;

typedef enum {
    VELRI_PREPEND_ALWAYS = 0,
    VELRI_PREPEND_FIRST,
    VELRI_PREPEND_NEVER,
} velri_tok_prepend_scheme;

typedef enum {
    VELRI_FASTPATH_NONE = 0,
    VELRI_FASTPATH_GPT2,
    VELRI_FASTPATH_LLAMA3,
    VELRI_FASTPATH_QWEN2,
    VELRI_FASTPATH_O200K,
} velri_tok_fastpath_id;

typedef enum {
    VELRI_PT_SEQUENCE = 0,
    VELRI_PT_SPLIT,
    VELRI_PT_BYTE_LEVEL,
    VELRI_PT_METASPACE,
    VELRI_PT_DIGITS,
    VELRI_PT_WHITESPACE,
    VELRI_PT_WHITESPACE_SPLIT,
    VELRI_PT_PUNCTUATION,
    VELRI_PT_UNICODE_SCRIPTS,
    VELRI_PT_CHAR_DELIM_SPLIT,
    VELRI_PT_FIXED_LENGTH,
} velri_tok_pretok_kind;

typedef struct velri_tok_pretok velri_tok_pretok;

struct velri_tok_pretok {
    velri_tok_pretok_kind kind;
    union {
        struct {
            velri_tok_pretok **items;
            size_t count;
        } seq;
        struct {
            bool is_regex;
            char *pattern;
            size_t pattern_len;
            OnigRegex regex;
            velri_tok_fastpath_id fastpath;
            velri_tok_split_behavior behavior;
            bool invert;
        } split;
        struct {
            bool add_prefix_space;
            bool trim_offsets;
            bool use_regex;
            OnigRegex regex;
            velri_tok_fastpath_id fastpath;
        } byte_level;
        struct {
            char repl[16];
            size_t repl_len;
            velri_tok_prepend_scheme prepend_scheme;
            bool split;
        } metaspace;
        struct {
            bool individual_digits;
        } digits;
        struct {
            OnigRegex regex; /* compiled \w+|[^\w\s]+ */
        } whitespace;
        struct {
            velri_tok_split_behavior behavior;
        } punctuation;
        struct {
            uint32_t delimiter_cp;
            char delimiter_utf8[4];
            size_t delimiter_len;
        } char_delim;
        struct {
            size_t length;
        } fixed_length;
    } u;
};

/* ============================================================================
 * Added Tokens IR
 * ============================================================================ */

typedef struct {
    int32_t id;
    char *content;
    size_t len;
    bool special;
    bool single_word;
    bool lstrip;
    bool rstrip;
    bool normalized;
} velri_tok_added_entry;

typedef struct velri_tok_ac velri_tok_ac;

typedef struct {
    velri_tok_added_entry *entries;
    size_t count;
    size_t cap;
    velri_tok_ac *raw_matcher;  /* entries with normalized == false */
    velri_tok_ac *norm_matcher; /* entries with normalized == true */
} velri_tok_added_vocab;

/* ============================================================================
 * Token ID Vector & Vocabulary IR
 * ============================================================================ */

typedef struct {
    int32_t *data;
    size_t len;
    size_t cap;
} velri_tok_ids;

void velri_tok_ids_init(velri_tok_ids *ids);
void velri_tok_ids_free(velri_tok_ids *ids);
velri_rc velri_tok_ids_reserve(velri_tok_ids *ids, size_t extra);
velri_rc velri_tok_ids_push(velri_tok_ids *ids, int32_t id);
velri_rc velri_tok_ids_append(velri_tok_ids *ids, const int32_t *src, size_t count);

typedef struct {
    uint32_t offset;
    uint32_t len;
    bool valid;
    bool in_model;
    bool is_special;
    bool is_added;
} velri_tok_piece;

typedef struct {
    velri_tok_piece *pieces;
    uint32_t cap;
    uint32_t size;  /* max_id + 1 */
    uint32_t count; /* distinct valid IDs */

    char *arena;
    size_t arena_len;
    size_t arena_cap;

    uint32_t *model_buckets; /* id + 1, 0 == empty (strictly model vocab entries) */
    uint32_t model_hash_cap;

    uint32_t *all_buckets; /* id + 1, 0 == empty (model vocab + added tokens) */
    uint32_t all_hash_cap;
} velri_tok_vocab;

uint64_t velri_tok_fnv1a_64(const char *s, size_t len);
void velri_tok_vocab_init(velri_tok_vocab *v);
void velri_tok_vocab_free(velri_tok_vocab *v);
velri_rc velri_tok_vocab_add(velri_tok_vocab *v, int32_t id, const char *s, size_t len,
                             bool in_model, bool is_added, bool is_special);
velri_rc velri_tok_vocab_build_hashes(velri_tok_vocab *v);
int32_t velri_tok_vocab_lookup_model(const velri_tok_vocab *v, const char *s, size_t len);
int32_t velri_tok_vocab_lookup_any(const velri_tok_vocab *v, const char *s, size_t len);
const char *velri_tok_vocab_piece(const velri_tok_vocab *v, int32_t id, size_t *out_len);

/* ============================================================================
 * Generic Model IR (BPE, Unigram, WordPiece, WordLevel)
 * ============================================================================ */

typedef enum {
    VELRI_MODEL_BPE = 0,
    VELRI_MODEL_UNIGRAM,
    VELRI_MODEL_WORDPIECE,
    VELRI_MODEL_WORDLEVEL,
} velri_tok_model_kind;

typedef struct {
    uint64_t pair;            /* ((uint64_t)(uint32_t)left << 32) | (uint32_t)right */
    uint32_t rank;
    uint32_t merged_id_plus1; /* 0 == empty slot; otherwise merged token ID + 1 */
} velri_tok_merge_slot;

typedef struct {
    int32_t token_id;   /* >= 0 if terminal piece, else -1 */
    int32_t first_edge; /* index into edges[], or -1 */
} velri_tok_uni_node;

typedef struct {
    uint8_t byte;
    int32_t child;
    int32_t next;
} velri_tok_uni_edge;

typedef struct velri_tok_model {
    velri_tok_model_kind kind;
    union {
        struct {
            velri_tok_merge_slot *merges;
            uint32_t merges_cap;
            int32_t unk_id;
            char *continuing_subword_prefix;
            size_t prefix_len;
            char *end_of_word_suffix;
            size_t suffix_len;
            bool fuse_unk;
            bool byte_fallback;
            bool ignore_merges;
            int32_t byte_token_ids[256];
        } bpe;
        struct {
            double *scores;
            uint32_t scores_cap;
            int32_t unk_id;
            bool byte_fallback;
            double min_score;
            double unk_score;
            int32_t byte_token_ids[256];
            int32_t root_child[256]; /* O(1) first-byte trie dispatch, -1 == none */
            velri_tok_uni_node *nodes;
            size_t num_nodes;
            size_t cap_nodes;
            velri_tok_uni_edge *edges;
            size_t num_edges;
            size_t cap_edges;
        } unigram;
        struct {
            int32_t unk_id;
            char *continuing_subword_prefix;
            size_t prefix_len;
            size_t max_input_chars_per_word;
        } wordpiece;
        struct {
            int32_t unk_id;
        } wordlevel;
    } u;
} velri_tok_model;

/* ============================================================================
 * Generic Post-Processor IR (Sequence, TemplateProcessing, ByteLevel)
 * ============================================================================ */

typedef enum {
    VELRI_PP_SEQUENCE = 0,
    VELRI_PP_TEMPLATE,
    VELRI_PP_BYTE_LEVEL,
} velri_tok_postproc_kind;

typedef struct {
    bool is_special;
    uint8_t seq_id; /* 0 = 'A', 1 = 'B' (when !is_special) */
    uint32_t type_id;
    int32_t *special_ids;
    size_t num_special_ids;
} velri_tok_pp_piece;

typedef struct velri_tok_postproc velri_tok_postproc;

struct velri_tok_postproc {
    velri_tok_postproc_kind kind;
    union {
        struct {
            velri_tok_postproc **items;
            size_t count;
        } seq;
        struct {
            velri_tok_pp_piece *single;
            size_t single_count;
            velri_tok_pp_piece *pair;
            size_t pair_count;
        } tmpl;
        struct {
            bool add_prefix_space;
            bool trim_offsets;
            bool use_regex;
        } byte_level;
    } u;
};

/* ============================================================================
 * Generic Decoder IR (10 Primitives)
 * ============================================================================ */

typedef enum {
    VELRI_DEC_IR_SEQUENCE = 0,
    VELRI_DEC_IR_BYTE_LEVEL,
    VELRI_DEC_IR_BYTE_FALLBACK,
    VELRI_DEC_IR_FUSE,
    VELRI_DEC_IR_METASPACE,
    VELRI_DEC_IR_REPLACE,
    VELRI_DEC_IR_STRIP,
    VELRI_DEC_IR_WORDPIECE,
    VELRI_DEC_IR_BPE,
    VELRI_DEC_IR_CTC,
} velri_tok_decoder_kind;

typedef struct velri_tok_decoder velri_tok_decoder;

struct velri_tok_decoder {
    velri_tok_decoder_kind kind;
    union {
        struct {
            velri_tok_decoder **items;
            size_t count;
        } seq;
        struct {
            bool add_prefix_space;
            bool trim_offsets;
            bool use_regex;
        } byte_level;
        struct {
            char repl[16];
            size_t repl_len;
            velri_tok_prepend_scheme prepend_scheme;
        } metaspace;
        struct {
            bool is_regex;
            char *pattern;
            size_t pattern_len;
            OnigRegex regex;
            char *content;
            size_t content_len;
        } replace;
        struct {
            char content[16];
            size_t content_len;
            size_t start;
            size_t stop;
        } strip;
        struct {
            char *prefix;
            size_t prefix_len;
            bool cleanup;
        } wordpiece;
        struct {
            char *suffix;
            size_t suffix_len;
        } bpe;
        struct {
            char *pad_token;
            size_t pad_len;
            char *word_delimiter_token;
            size_t delim_len;
            bool cleanup;
        } ctc;
    } u;
};

/* ============================================================================
 * Full Generic Tokenizer Runtime Struct
 * ============================================================================ */

struct velri_tokenizer {
    velri_tok_vocab vocab;
    velri_tok_added_vocab added;
    velri_tok_norm *normalizer;
    velri_tok_pretok *pre_tokenizer;
    velri_tok_model model;
    velri_tok_postproc *post_processor;
    velri_tok_decoder *decoder;

    int32_t unk_id;
    int32_t bos_id;
    int32_t pad_id;
    int32_t eos_ids[16];
    uint32_t num_eos_ids;
    char *chat_template;
};

/* ============================================================================
 * Unicode & UTF-8 Helpers (tok_unicode.c)
 * ============================================================================ */

#define VELRI_SCRIPT_ANY 0

size_t velri_tok_utf8_char_len(uint8_t first_byte);
bool velri_tok_utf8_decode_cp(const char *s, size_t len, uint32_t *out_cp, size_t *out_step);
size_t velri_tok_utf8_encode_cp(uint32_t cp, char out[4]);
void velri_tok_byte_to_utf8(uint8_t b, char out[2], size_t *out_len);
bool velri_tok_utf8_to_byte(const char *s, size_t len, size_t *consumed, uint8_t *out_byte);

velri_rc velri_tok_utf8_normalize(velri_tok_norm_kind form, const char *in, size_t len,
                                  velri_tok_buf *out);
bool velri_tok_cp_is_whitespace(uint32_t cp);
bool velri_tok_cp_is_clean_whitespace(uint32_t cp);
bool velri_tok_cp_is_punctuation(uint32_t cp);
bool velri_tok_cp_is_control(uint32_t cp);
bool velri_tok_cp_is_cjk(uint32_t cp);
bool velri_tok_cp_is_word(uint32_t cp);
bool velri_tok_cp_is_numeric(uint32_t cp);
bool velri_tok_cp_is_mark(uint32_t cp);
bool velri_tok_cp_is_mark_nonspacing(uint32_t cp);
void velri_tok_cp_tolower_utf8(uint32_t cp, char out[8], size_t *out_len);
int velri_tok_cp_script(uint32_t cp);

/* ============================================================================
 * Oniguruma & Normalizer API (tok_norm.c)
 * ============================================================================ */

velri_rc velri_tok_onig_ensure_init(void);
velri_rc velri_tok_onig_compile(const char *pattern, size_t pattern_len, OnigRegex *out_reg,
                                char *err_msg, size_t err_cap);

void velri_tok_norm_free(velri_tok_norm *norm);
velri_rc velri_tok_norm_decode_precompiled_raw(const uint8_t *raw, size_t raw_len,
                                               velri_tok_norm *norm, char *err_msg, size_t err_cap);
velri_rc velri_tok_norm_decode_precompiled_b64(const char *b64, size_t b64_len,
                                               velri_tok_norm *norm, char *err_msg, size_t err_cap);
velri_rc velri_tok_norm_apply(const velri_tok_norm *norm, const char *in, size_t len,
                              velri_tok_buf *out);

/* ============================================================================
 * Fastpath Regex Accelerators (tok_fastpath.c)
 * ============================================================================ */

/* Test/fuzzer toggle: when true, bypasses all fastpaths and uses Oniguruma directly. */
extern bool velri_tok_force_onig_regex;

velri_tok_fastpath_id velri_tok_fastpath_lookup(const char *pattern, size_t pattern_len);
bool velri_tok_fastpath_find_matches(velri_tok_fastpath_id id, const char *text, size_t len,
                                     velri_tok_matches *out, velri_rc *out_rc);

/* ============================================================================
 * Pre-Tokenizer API (tok_pretok.c)
 * ============================================================================ */

extern const char *const velri_tok_gpt2_pattern;
extern const char *const velri_tok_whitespace_pattern;

void velri_tok_pretok_free(velri_tok_pretok *pt);
velri_rc velri_tok_pretok_init_byte_level(velri_tok_pretok *pt, bool add_prefix_space,
                                          bool trim_offsets, bool use_regex, char *err_msg,
                                          size_t err_cap);
velri_rc velri_tok_pretok_init_whitespace(velri_tok_pretok *pt, char *err_msg, size_t err_cap);
velri_rc velri_tok_pretok_init_split_regex(velri_tok_pretok *pt, const char *pattern,
                                           size_t pattern_len, velri_tok_split_behavior behavior,
                                           bool invert, char *err_msg, size_t err_cap);
velri_rc velri_tok_pretok_init_split_literal(velri_tok_pretok *pt, const char *pattern,
                                             size_t pattern_len, velri_tok_split_behavior behavior,
                                             bool invert);
velri_rc velri_tok_pretok_apply(const velri_tok_pretok *pt, velri_tok_spans *spans);

/* ============================================================================
 * Added Tokens API (tok_added.c)
 * ============================================================================ */

void velri_tok_added_init(velri_tok_added_vocab *av);
void velri_tok_added_free(velri_tok_added_vocab *av);
velri_rc velri_tok_added_add(velri_tok_added_vocab *av, int32_t id, const char *content, size_t len,
                             bool special, bool single_word, bool lstrip, bool rstrip,
                             bool normalized);
velri_rc velri_tok_added_build(velri_tok_added_vocab *av, const velri_tok_norm *norm);
velri_rc velri_tok_added_split_and_normalize(const velri_tok_added_vocab *av,
                                             const velri_tok_norm *norm, const char *text,
                                             size_t len, velri_tok_spans *out);
velri_rc velri_tok_added_split_and_normalize_ex(const velri_tok_added_vocab *av,
                                                const velri_tok_norm *norm, const char *text,
                                                size_t len, bool parse_special,
                                                const velri_byte_range *untrusted_ranges,
                                                size_t num_untrusted, velri_tok_spans *out);

/* ============================================================================
 * Model APIs (tok_model_bpe.c, tok_model_unigram.c, tok_model_wp_wl.c)
 * ============================================================================ */

void velri_tok_model_free(velri_tok_model *m);
velri_rc velri_tok_model_encode_piece(const velri_tok_model *m, const velri_tok_vocab *vocab,
                                      const char *piece, size_t len, velri_tok_ids *out);
velri_rc velri_tok_model_encode_piece_ex(const velri_tok_model *m, const velri_tok_vocab *vocab,
                                         const char *piece, size_t len, bool allow_special,
                                         velri_tok_ids *out);

/* BPE helpers */
velri_rc velri_tok_bpe_alloc_merges(velri_tok_model *m, size_t num_merges);
void velri_tok_bpe_insert_merge(velri_tok_model *m, int32_t left, int32_t right, uint32_t rank,
                                int32_t merged_id);
void velri_tok_bpe_populate_byte_tokens(velri_tok_model *m, const velri_tok_vocab *vocab);
velri_rc velri_tok_bpe_encode_piece(const velri_tok_model *m, const velri_tok_vocab *vocab,
                                    const char *piece, size_t len, bool allow_special,
                                    velri_tok_ids *out);

/* Unigram helpers */
velri_rc velri_tok_unigram_build(velri_tok_model *m, const velri_tok_vocab *vocab,
                                 const double *scores, uint32_t num_scores, int32_t unk_id,
                                 bool byte_fallback);
velri_rc velri_tok_unigram_encode_piece(const velri_tok_model *m, const char *piece, size_t len,
                                        velri_tok_ids *out);
velri_rc velri_tok_unigram_encode_piece_ex(const velri_tok_model *m, const velri_tok_vocab *vocab,
                                           const char *piece, size_t len, bool allow_special,
                                           velri_tok_ids *out);

/* WordPiece & WordLevel helpers */
velri_rc velri_tok_wordpiece_encode_piece(const velri_tok_model *m, const velri_tok_vocab *vocab,
                                          const char *piece, size_t len, bool allow_special,
                                          velri_tok_ids *out);
velri_rc velri_tok_wordlevel_encode_piece(const velri_tok_model *m, const velri_tok_vocab *vocab,
                                          const char *piece, size_t len, bool allow_special,
                                          velri_tok_ids *out);

/* ============================================================================
 * Post-Processor API (tok_postproc.c)
 * ============================================================================ */

void velri_tok_postproc_free(velri_tok_postproc *pp);
velri_rc velri_tok_postproc_apply_single(const velri_tok_postproc *pp, velri_tok_ids *ids);
int32_t velri_tok_postproc_first_special_id(const velri_tok_postproc *pp);

/* ============================================================================
 * Decoder API (tok_decoder.c)
 * ============================================================================ */

void velri_tok_decoder_free(velri_tok_decoder *dec);
velri_rc velri_tok_append_utf8_lossy(velri_tok_buf *out, const uint8_t *bytes, size_t len);
velri_rc velri_tok_decoder_decode(const velri_tok_decoder *dec, const velri_tok_vocab *vocab,
                                  const int32_t *ids, size_t num_ids, bool skip_special,
                                  bool is_first, velri_tok_buf *out);
velri_rc velri_tok_decoder_decode_ex(const velri_tok_decoder *dec, const velri_tok_vocab *vocab,
                                     const int32_t *ids, size_t num_ids, bool skip_special,
                                     bool is_first, bool raw_bytes, velri_tok_buf *out);

/* ============================================================================
 * Strict HuggingFace JSON Loader API (tokenizer/formats/hf.c)
 * ============================================================================ */

velri_rc velri_tok_load_hf_json(const char *tokenizer_json, size_t tokenizer_len,
                                const char *config_json, size_t config_len,
                                const char *tokenizer_config_json, size_t tokenizer_config_len,
                                const char *generation_config_json, size_t generation_config_len,
                                const char *chat_template, size_t chat_template_len,
                                velri_tokenizer **out_tok, char *err_msg, size_t err_cap);

/* Shared helper to append EOS IDs without duplicates. */
void velri_tok_eos_add(int32_t *eos_ids, uint32_t *num_eos_ids, int32_t id);

#endif /* VELRI_TOK_PIPE_H */
