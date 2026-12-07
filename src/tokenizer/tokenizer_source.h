#ifndef VELRI_TOKENIZER_SOURCE_H
#define VELRI_TOKENIZER_SOURCE_H

#include <stddef.h>
#include <stdint.h>

/* ---- Typed Tokenizer Source (Format-Agnostic, Zero JSON Required) ----
 *
 * The built-in BPE tokenizer requires explicit merge pairs (`merges` / `num_merges`).
 * Token-level scores/ranks (Unigram / score-inferred merging) are not supported. */

typedef enum {
    VELRI_PRETOK_NONE = 0,
    VELRI_PRETOK_GPT2 = 1,
    VELRI_PRETOK_LLAMA3 = 2,
    VELRI_PRETOK_QWEN2 = 3,
    VELRI_PRETOK_DEEPSEEK = 4,
    VELRI_PRETOK_O200K = 5,
    VELRI_PRETOK_METASPACE = 6
} velri_pretok_mode;

typedef enum {
    VELRI_DEC_RAW = 0,
    VELRI_DEC_BYTELEVEL = 1,
    VELRI_DEC_METASPACE = 2
} velri_dec_mode;

enum {
    VELRI_TOK_FLAG_ADDED = 1U << 0,   /* Match literally before pre-tokenization */
    VELRI_TOK_FLAG_SPECIAL = 1U << 1, /* Omitted by decode(..., skip_special=true) */
    VELRI_TOK_FLAG_LSTRIP = 1U << 2,  /* Strip preceding ASCII whitespace on match */
    VELRI_TOK_FLAG_RSTRIP = 1U << 3,  /* Strip following ASCII whitespace on match */
    VELRI_TOK_MAX_EOS_IDS = 16U
};

typedef struct {
    int32_t id;       /* Non-negative token ID */
    const char *text; /* Borrowed UTF-8 token bytes (need not be NUL-terminated) */
    size_t len;       /* Byte length of `text` */
    uint32_t flags;   /* Bitmask of VELRI_TOK_FLAG_* */
} velri_tok_vocab_entry;

typedef struct {
    const char *left; /* Borrowed UTF-8 left piece */
    size_t left_len;
    const char *right; /* Borrowed UTF-8 right piece */
    size_t right_len;
    uint32_t rank; /* Explicit merge priority when `has_explicit_merge_ranks == true` (smaller first) */
} velri_tok_merge_entry;

typedef struct {
    const velri_tok_vocab_entry *vocab;
    size_t num_vocab;
    const velri_tok_merge_entry *merges;
    size_t num_merges;
    bool has_explicit_merge_ranks; /* False => merge priority is array index 0..num_merges-1 */

    velri_pretok_mode pretok_mode;
    velri_dec_mode dec_mode;
    bool split_digits_individual;
    const char *metaspace_repl; /* Optional; nullptr/0 => UTF-8 U+2581 */
    size_t metaspace_repl_len;
    bool add_prefix_space;
    bool dec_strip_prefix;
    bool byte_fallback;

    int32_t bos_id; /* -1 => none / disabled */
    int32_t unk_id; /* -1 => none */
    const int32_t *eos_ids;
    uint32_t num_eos_ids;

    const char *chat_template; /* Optional borrowed UTF-8 chat template string */
    size_t chat_template_len;
} velri_tokenizer_source;

#endif /* VELRI_TOKENIZER_SOURCE_H */
