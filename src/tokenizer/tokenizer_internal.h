#ifndef VELRI_TOKENIZER_INTERNAL_H
#define VELRI_TOKENIZER_INTERNAL_H

#include "formats/format.h"
#include "velri/velri.h"

#include <stddef.h>
#include <stdint.h>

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

typedef struct {
    uint32_t offset;
    uint32_t len;
    bool valid;
    bool is_special;
    bool is_added;
} velri_tok_piece;

typedef struct {
    int32_t id;
    char *content;
    size_t len;
    bool special;
    bool lstrip;
    bool rstrip;
} velri_tok_added;

typedef struct {
    uint64_t pair;            /* ((uint64_t)(uint32_t)left << 32) | (uint32_t)right */
    uint32_t rank;
    uint32_t merged_id_plus1; /* 0 == empty slot; otherwise merged token ID + 1 */
} velri_tok_merge_slot;

struct velri_tokenizer {
    velri_tok_piece *pieces;
    uint32_t vocab_cap;
    uint32_t vocab_size; /* max_id + 1 */
    uint32_t vocab_count;

    char *arena;
    size_t arena_len;
    size_t arena_cap;

    uint32_t *vocab_buckets; /* id + 1, 0 == empty */
    uint32_t vocab_hash_cap;

    velri_tok_merge_slot *merges;
    uint32_t merges_cap;

    velri_tok_added *added;
    uint32_t num_added;
    uint32_t cap_added;
    uint32_t added_head[256]; /* first index into added[] per leading byte, or UINT32_MAX */
    uint32_t *added_next;     /* next added[] index sharing the same leading byte */

    velri_pretok_mode pretok_mode;
    velri_dec_mode dec_mode;
    bool split_digits_individual;
    char metaspace_repl[16];
    size_t metaspace_repl_len;
    bool add_prefix_space;
    bool dec_strip_prefix;
    bool byte_fallback;
    bool eos_from_explicit;
    bool bos_explicit_null;
    bool has_add_bos_token;
    bool add_bos_token;

    int32_t unk_id;
    int32_t bos_id;
    int32_t eos_ids[16];
    uint32_t num_eos_ids;
    char *chat_template;
};

/* Pre-tokenizer callback receives one raw UTF-8 span to run BPE over. */
typedef velri_rc (*velri_pretok_emit_fn)(const char *piece, size_t piece_len, void *user);

velri_rc velri_pretok_split(velri_pretok_mode mode, bool individual_digits, const char *text,
                            size_t len, velri_pretok_emit_fn emit, void *user);

/* GPT-2 / Llama-3 ByteLevel byte <-> UTF-8 mapping & UTF-8 codepoint helpers. */
size_t velri_tok_utf8_char_len(uint8_t first_byte);
bool velri_tok_utf8_decode_cp(const char *s, size_t len, uint32_t *out_cp, size_t *out_step);
size_t velri_tok_utf8_encode_cp(uint32_t cp, char out[4]);
void velri_tok_byte_to_utf8(uint8_t b, char out[2], size_t *out_len);
bool velri_tok_utf8_to_byte(const char *s, size_t len, size_t *consumed, uint8_t *out_byte);

velri_rc velri_tokenizer_load_from_metadata(const velri_format_metadata *meta,
                                            velri_tokenizer **out_tok, char *err_msg,
                                            size_t err_cap);

#endif /* VELRI_TOKENIZER_INTERNAL_H */
