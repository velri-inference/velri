#ifndef VELRI_TOK_FORMATS_COMMON_H
#define VELRI_TOK_FORMATS_COMMON_H

#include "tokenizer/tok_pipe.h"

#include <stddef.h>
#include <stdint.h>

/* ============================================================================
 * Shared Generic Pipeline IR Builders for External Tokenizer Formats
 * ============================================================================ */

bool velri_tok_fmt_valid_special_id(int32_t id, size_t vocab_size);

/* Normalizer IR builders. */
velri_tok_norm *velri_tok_fmt_norm_prepend(const char *s, size_t len);
velri_tok_norm *velri_tok_fmt_norm_replace_lit(const char *pat, size_t pat_len, const char *rep,
                                               size_t rep_len);
velri_tok_norm *velri_tok_fmt_norm_replace_regex(const char *pat, size_t pat_len, const char *rep,
                                                 size_t rep_len, char *err_msg, size_t err_cap);
velri_tok_norm *velri_tok_fmt_norm_strip(bool left, bool right);
velri_tok_norm *velri_tok_fmt_norm_seq_wrap(velri_tok_norm **items, size_t count);

/* Pre-tokenizer IR builders. */
velri_tok_pretok *velri_tok_fmt_pt_metaspace(velri_tok_prepend_scheme scheme, bool split);
velri_tok_pretok *velri_tok_fmt_pt_whitespace_split(void);
velri_tok_pretok *velri_tok_fmt_pt_digits(bool individual);
velri_tok_pretok *velri_tok_fmt_pt_seq_wrap(velri_tok_pretok **items, size_t count);
velri_rc velri_tok_fmt_build_regex_bytelevel_pt(const char *pattern, size_t pattern_len,
                                                velri_tok_pretok **out_pt, char *err_msg,
                                                size_t err_cap);

/* Decoder IR builders. */
velri_tok_decoder *velri_tok_fmt_dec_byte_level(void);
velri_tok_decoder *velri_tok_fmt_dec_metaspace(velri_tok_prepend_scheme scheme);
velri_tok_decoder *velri_tok_fmt_dec_replace_lit(const char *pat, size_t pat_len, const char *rep,
                                                 size_t rep_len);
velri_tok_decoder *velri_tok_fmt_dec_byte_fallback(void);
velri_tok_decoder *velri_tok_fmt_dec_fuse(void);
velri_tok_decoder *velri_tok_fmt_dec_strip(const char *content, size_t len, size_t start,
                                           size_t stop);
velri_tok_decoder *velri_tok_fmt_dec_seq_wrap(velri_tok_decoder **items, size_t count);

/* SentencePiece BPE score -> exact BPE merge table builder. */
velri_rc velri_tok_fmt_build_spm_bpe_merges(velri_tok_model *m, const velri_tok_vocab *vocab,
                                            const double *scores, const uint8_t *types,
                                            uint32_t num_pieces);

/* Resolve special-token roles (BOS/EOS/PAD/UNK) and chat template from HF JSON configs. */
velri_rc velri_tok_apply_hf_roles(struct velri_tokenizer *tok, const char *config_json,
                                  size_t config_len, const char *tokenizer_config_json,
                                  size_t tokenizer_config_len, const char *generation_config_json,
                                  size_t generation_config_len, const char *chat_template,
                                  size_t chat_template_len);

#endif /* VELRI_TOK_FORMATS_COMMON_H */
