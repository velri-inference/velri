#ifndef VELRI_TESTS_FORMATS_TOY_FORMAT_H
#define VELRI_TESTS_FORMATS_TOY_FORMAT_H

#include "formats/format.h"

#include <stddef.h>
#include <stdint.h>

/*
 * Minimal Test-Only Binary Container Format (`TOY\x01`) Proving the Format Plug-In Contract.
 *
 *   - 100% binary typed metadata & typed tokenizer (zero JSON anywhere).
 *   - Foreign native tensor names (`blk.N.attn_q`, `token_embd`, `blk.N.attn_qkv_w`, ...)
 *     mapped inside the format to canonical HuggingFace names.
 *   - One quantized weight type (`TOY_DTYPE_Q8_ROW`: per-row symmetric int8 with F32 scale)
 *     exposed via `VELRI_OP_CUSTOM` (`toy.q8_row_linear` / `toy.q8_row_gather`) with ZERO
 *     backend providers so execution MUST run through the F4 pure-MatOp fallback.
 */

#define VELRI_TOY_MAGIC_0 'T'
#define VELRI_TOY_MAGIC_1 'O'
#define VELRI_TOY_MAGIC_2 'Y'
#define VELRI_TOY_MAGIC_3 '\x01'
#define VELRI_TOY_VERSION 1U

#define VELRI_TOY_LINEAR_EXT_OP_NAME "toy.q8_row_linear"
#define VELRI_TOY_GATHER_EXT_OP_NAME "toy.q8_row_gather"

typedef enum {
    TOY_DTYPE_F32 = 0U,
    TOY_DTYPE_Q8_ROW = 1U /* [M, K]: M rows of (float32_le scale + int8_t q[K]) */
} toy_tensor_dtype;

/* Little-endian fixed binary file header (128 bytes). */
typedef struct {
    uint8_t magic[4];
    uint32_t version;
    char arch_name[16]; /* e.g. "llama" or "gpt2" */
    uint32_t vocab_size;
    uint32_t max_position_embeddings;
    uint32_t hidden_size;
    uint32_t num_hidden_layers;
    uint32_t num_attention_heads;
    uint32_t num_key_value_heads;
    uint32_t head_dim;
    uint32_t intermediate_size;
    float norm_eps;
    float rope_theta;
    uint32_t hidden_act;          /* velri_activation */
    uint32_t flags;               /* Bitmask of TOY_HDR_FLAG_* */
    uint64_t tok_offset;          /* 0 if no tokenizer section */
    uint64_t tok_bytes;
    uint64_t tensor_table_offset;
    uint32_t num_tensors;
    uint32_t reserved0;
    uint64_t data_offset;
    uint64_t reserved1[2];
} toy_file_header;

static_assert(sizeof(toy_file_header) == 128U, "toy_file_header size must be 128 bytes");

enum {
    TOY_HDR_FLAG_TIE_EMBEDDINGS = 1U << 0,
    TOY_HDR_FLAG_QKV_BIAS = 1U << 1,
    TOY_HDR_FLAG_O_BIAS = 1U << 2,
    TOY_HDR_FLAG_MLP_BIAS = 1U << 3,
    TOY_HDR_FLAG_FUSED_QKV = 1U << 4
};

/* Binary tokenizer section header followed by chat_template, vocab entries, and merge entries. */
typedef struct {
    uint32_t num_vocab;
    uint32_t num_merges;
    uint32_t pretok_mode;
    uint32_t dec_mode;
    uint32_t flags; /* bit0: explicit_ranks, bit1: split_digits, bit2: add_prefix, bit3: strip_prefix, bit4: byte_fb */
    int32_t bos_id;
    int32_t unk_id;
    int32_t pad_id;
    uint32_t num_eos_ids;
    int32_t eos_ids[VELRI_TOK_MAX_EOS_IDS];
    uint32_t metaspace_repl_len;
    char metaspace_repl[16];
    uint32_t chat_template_len;
    uint32_t reserved;
} toy_tok_section_header;

enum {
    TOY_TOK_FLAG_EXPLICIT_RANKS = 1U << 0,
    TOY_TOK_FLAG_SPLIT_DIGITS = 1U << 1,
    TOY_TOK_FLAG_ADD_PREFIX_SPACE = 1U << 2,
    TOY_TOK_FLAG_DEC_STRIP_PREFIX = 1U << 3,
    TOY_TOK_FLAG_BYTE_FALLBACK = 1U << 4
};

static inline size_t toy_q8_row_stride(size_t k) { return sizeof(float) + k; }

static inline size_t toy_q8_row_bytes(size_t m, size_t k) { return m * toy_q8_row_stride(k); }

const velri_format_vtable *velri_format_toy_vtable(void);

#endif /* VELRI_TESTS_FORMATS_TOY_FORMAT_H */
