#ifndef VELRI_TOKENIZER_INTERNAL_H
#define VELRI_TOKENIZER_INTERNAL_H

#include "formats/format.h"
#include "velri/velri.h"

#include <stddef.h>
#include <stdint.h>

velri_rc velri_tokenizer_build_from_source(const velri_tokenizer_source *src,
                                           velri_tokenizer **out_tok, char *err_msg,
                                           size_t err_cap);
velri_rc velri_tokenizer_load_from_metadata(const velri_format_metadata *meta,
                                            velri_tokenizer **out_tok, char *err_msg,
                                            size_t err_cap);

/* ---- External Format Converters into the Generic Tokenizer Pipeline (tok_convert.c) ---- */

typedef struct {
    int32_t id;
    const char *text;
    size_t text_len;
} velri_tiktoken_special;

/* Load an OpenAI `.tiktoken` rank table + explicit regex pattern + optional special tokens. */
velri_rc velri_tokenizer_load_from_tiktoken(const char *tiktoken_data, size_t tiktoken_len,
                                            const char *pattern, size_t pattern_len,
                                            const velri_tiktoken_special *special_tokens,
                                            size_t num_special_tokens, velri_tokenizer **out_tok,
                                            char *err_msg, size_t err_cap);

/* Load a SentencePiece `.model` protobuf binary (Unigram or BPE, with Precompiled charsmap). */
velri_rc velri_tokenizer_load_from_sentencepiece(const uint8_t *model_bytes, size_t model_len,
                                                 velri_tokenizer **out_tok, char *err_msg,
                                                 size_t err_cap);

typedef struct {
    const char *model_type;     /* "gpt2", "llama", "bert", "t5" */
    const char *pre_type;       /* optional canonical GGUF "tokenizer.ggml.pre" name */
    const char *pre_regex;      /* optional explicit regex string (overrides pre_type) */
    const char *const *tokens;  /* vocab strings [num_tokens] */
    const size_t *token_lens;   /* optional lengths [num_tokens] (nullptr => strlen) */
    const float *scores;        /* optional scores [num_tokens] */
    const int32_t *token_types; /* optional types [num_tokens]: 1=normal..6=byte */
    uint32_t num_tokens;
    const char *const *merges;  /* optional BPE merges "a b" [num_merges] */
    uint32_t num_merges;
    int32_t bos_id;
    int32_t eos_id;
    int32_t unk_id;
    int32_t pad_id;
    bool add_bos_token;
    bool add_eos_token;
    bool add_space_prefix;
    bool remove_extra_whitespaces;
    const char *chat_template;
} velri_gguf_tokenizer_meta;

/* Load a tokenizer from typed GGUF tokenizer metadata into the generic pipeline IR. */
velri_rc velri_tokenizer_load_from_gguf(const velri_gguf_tokenizer_meta *meta,
                                        velri_tokenizer **out_tok, char *err_msg, size_t err_cap);

#endif /* VELRI_TOKENIZER_INTERNAL_H */
