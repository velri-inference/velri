#ifndef VELRI_TOKENIZER_INTERNAL_H
#define VELRI_TOKENIZER_INTERNAL_H

#include "tokenizer/tokenizer_source.h"
#include "velri/velri.h"

#include <stddef.h>
#include <stdint.h>

typedef struct {
    const char *tokenizer_json;
    size_t tokenizer_len;
    const char *config_json;
    size_t config_len;
    const char *tokenizer_config_json;
    size_t tokenizer_config_len;
    const char *generation_config_json;
    size_t generation_config_len;
    const char *chat_template;
    size_t chat_template_len;
} velri_tok_hf_buffers;

velri_rc velri_tokenizer_build_from_source(const velri_tokenizer_source *src,
                                           velri_tokenizer **out_tok, char *err_msg,
                                           size_t err_cap);

velri_rc velri_tokenizer_load_from_hf_buffers(const velri_tok_hf_buffers *bufs,
                                              velri_tokenizer **out_tok, char *err_msg,
                                              size_t err_cap);

/* Load a standalone HuggingFace tokenizer directory (containing `tokenizer.json`) or JSON file
 * (plus optional sibling `config.json`, `tokenizer_config.json`, `generation_config.json`).
 * Returns `VELRI_RC_ERR_NOT_FOUND` when `path` is neither a directory with `tokenizer.json` nor a
 * JSON file. */
velri_rc velri_tokenizer_load_from_hf_path(const char *path, velri_tokenizer **out_tok,
                                           char *err_msg, size_t err_cap);

/* ---- External Tokenizer Format Converters (tokenizer/formats/{tiktoken,sentencepiece}.c) ---- */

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

/* Load a `.tiktoken` rank table paired with HuggingFace `tokenizer_config` (extracting
 * `pretokenize_regex`, `added_tokens_decoder`, special-token roles, and `chat_template`). */
velri_rc velri_tokenizer_load_from_tiktoken_hf(const char *tiktoken_data, size_t tiktoken_len,
                                               const velri_tok_hf_buffers *bufs,
                                               velri_tokenizer **out_tok, char *err_msg,
                                               size_t err_cap);

/* Load a SentencePiece `.model` protobuf binary (Unigram or BPE, with Precompiled charsmap). */
velri_rc velri_tokenizer_load_from_sentencepiece(const uint8_t *model_bytes, size_t model_len,
                                                 velri_tokenizer **out_tok, char *err_msg,
                                                 size_t err_cap);

#endif /* VELRI_TOKENIZER_INTERNAL_H */
