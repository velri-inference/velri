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
 * Evaluate a HuggingFace Jinja2 chat template against `msgs[0..num_msgs-1]`.
 *
 * Exposes standard HF variables: `messages`, `add_generation_prompt`, `bos_token`, `eos_token`,
 * `enable_thinking` (true). Hard-bounded by depth, step count, output size, and arena size.
 * Returns true on success with rendered UTF-8 text in `out`; on unsupported syntax or limit
 * exhaustion returns false with `out` cleared (caller may fall back to static family presets).
 */
bool oai_jinja_render(const char *tpl, size_t tpl_len, const oai_chat_message *msgs,
                      size_t num_msgs, bool add_generation_prompt, const char *bos_token,
                      const char *eos_token, oai_buf *out);

#endif /* VELRI_OAI_JINJA_H */
