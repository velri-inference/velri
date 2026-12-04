#ifndef VELRI_TOKENIZER_INTERNAL_H
#define VELRI_TOKENIZER_INTERNAL_H

#include "formats/format.h"
#include "velri/velri.h"

#include <stddef.h>
#include <stdint.h>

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
    velri_split_behavior split_behavior;
    bool split_invert;
    char metaspace_repl[16];
    size_t metaspace_repl_len;
    bool normalize_nfc;
    velri_prefix_scheme prefix_scheme;
    bool dec_strip_prefix;
    bool byte_fallback;

    int32_t unk_id;
    int32_t bos_id;
    int32_t eos_ids[VELRI_TOK_MAX_EOS_IDS];
    uint32_t num_eos_ids;
    char *chat_template;
};

/* Pre-tokenizer callback receives one raw UTF-8 span to run BPE over. */
typedef velri_rc (*velri_pretok_emit_fn)(const char *piece, size_t piece_len, void *user);

typedef struct {
    velri_pretok_mode mode;
    velri_split_behavior split_behavior;
    bool split_invert;
    bool individual_digits;
} velri_pretok_config;

velri_rc velri_pretok_split(const velri_pretok_config *cfg, const char *text, size_t len,
                            velri_pretok_emit_fn emit, void *user);

/* Unicode NFC over UTF-8 (invalid bytes pass through). `velri_tok_nfc_needed` is a cheap
 * pre-check: false means NFC leaves `text` unchanged. The normalized bytes are left in
 * `scratch->out` (not NUL-terminated); the scratch buffers are reused between calls. */
typedef struct {
    uint32_t *cps;
    size_t cps_cap;
    uint32_t *tmp; /* counting-sort scratch for long non-starter runs */
    size_t tmp_cap;
    char *out;
    size_t out_cap;
} velri_tok_nfc_scratch;

bool velri_tok_nfc_needed(const char *text, size_t len);
velri_rc velri_tok_nfc(velri_tok_nfc_scratch *scratch, const char *text, size_t len,
                       size_t *out_len);
void velri_tok_nfc_free(velri_tok_nfc_scratch *scratch);

/* GPT-2 / Llama-3 ByteLevel byte <-> UTF-8 mapping & UTF-8 codepoint helpers. */
size_t velri_tok_utf8_char_len(uint8_t first_byte);
bool velri_tok_utf8_decode_cp(const char *s, size_t len, uint32_t *out_cp, size_t *out_step);
void velri_tok_byte_to_utf8(uint8_t b, char out[2], size_t *out_len);
bool velri_tok_utf8_to_byte(const char *s, size_t len, size_t *consumed, uint8_t *out_byte);

velri_rc velri_tokenizer_build_from_source(const velri_tokenizer_source *src,
                                           velri_tokenizer **out_tok, char *err_msg,
                                           size_t err_cap);
velri_rc velri_tokenizer_load_from_metadata(const velri_format_metadata *meta,
                                            velri_tokenizer **out_tok, char *err_msg,
                                            size_t err_cap);

#endif /* VELRI_TOKENIZER_INTERNAL_H */
