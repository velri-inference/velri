#ifndef VELRI_OAI_JINJA_H
#define VELRI_OAI_JINJA_H

#include "oai_internal.h"

#include <stddef.h>

enum {
    OAI_JINJA_MAX_DEPTH = 32U,
    OAI_JINJA_MAX_STEPS = 200000U,
    OAI_JINJA_MAX_OUTPUT = 4U * 1024U * 1024U,
    OAI_JINJA_MAX_ARENA = 8U * 1024U * 1024U
};

/*
 * Compile a HuggingFace Jinja2 chat template once into an immutable, thread-safe program
 * (`oai_jinja_prog`), and evaluate it per request against `msgs[0..num_msgs-1]`.
 *
 * Exposes standard HF variables: `messages`, `add_generation_prompt`, `bos_token`, `eos_token`,
 * `enable_thinking`. Hard-bounded by depth, step count, output size, and arena size.
 */
oai_jinja_prog *oai_jinja_compile(const char *tpl, size_t tpl_len);
void oai_jinja_free(oai_jinja_prog *prog);

bool oai_jinja_eval(const oai_jinja_prog *prog, const oai_chat_message *msgs, size_t num_msgs,
                    bool add_generation_prompt, bool enable_thinking, const char *bos_token,
                    const char *eos_token, oai_buf *out);

bool oai_jinja_render(const char *tpl, size_t tpl_len, const oai_chat_message *msgs,
                      size_t num_msgs, bool add_generation_prompt, bool enable_thinking,
                      const char *bos_token, const char *eos_token, oai_buf *out);

#endif /* VELRI_OAI_JINJA_H */
