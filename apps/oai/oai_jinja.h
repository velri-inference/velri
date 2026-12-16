#ifndef VELRI_OAI_JINJA_H
#define VELRI_OAI_JINJA_H

#include "oai_internal.h"

#include <stddef.h>

enum {
    OAI_JINJA_MAX_EXPR_DEPTH = 32U,
    OAI_JINJA_MAX_BLOCK_DEPTH = 64U,
    OAI_JINJA_MAX_MACRO_DEPTH = 64U,
    OAI_JINJA_MAX_SCOPES = 256U,
    OAI_JINJA_MAX_STEPS = 200000U,
    /* Native stack one evaluation may use, measured from `oai_jinja_eval`'s frame: the stack the
     * calling thread has left (`oai_thread_stack_remaining`) minus headroom for the leaf work
     * (filters, formatting, JSON) below the deepest budget check, where the headroom is
     * min(OAI_JINJA_STACK_HEADROOM_BYTES, half of what is left), capped at
     * OAI_JINJA_MAX_STACK_BYTES (6 MiB on an `oai_thread_spawn` thread). When the platform cannot
     * report the stack, OAI_JINJA_FALLBACK_STACK_BYTES (safe on 512 KiB macOS threads). */
    OAI_JINJA_STACK_HEADROOM_BYTES = 2U * 1024U * 1024U,
    OAI_JINJA_MAX_STACK_BYTES = OAI_THREAD_STACK_BYTES - OAI_JINJA_STACK_HEADROOM_BYTES,
    OAI_JINJA_FALLBACK_STACK_BYTES = 256U * 1024U,
    OAI_JINJA_MAX_OUTPUT = 4U * 1024U * 1024U,
    OAI_JINJA_MAX_ARENA = 8U * 1024U * 1024U
};

/*
 * Compile a HuggingFace Jinja2 chat template once into an immutable, thread-safe program
 * (`oai_jinja_prog`), and evaluate it per request against `inputs`.
 *
 * Exposes standard HF variables & helpers: `messages` (all fields), `tools`, `tool_choice`,
 * `add_generation_prompt`, `bos_token`, `eos_token`, `enable_thinking`, `strftime_now`,
 * `raise_exception`, plus per-request `chat_template_kwargs`.
 * Hard-bounded by depth, step count, output size, and arena size.
 */
oai_jinja_prog *oai_jinja_compile(const char *tpl, size_t tpl_len);
void oai_jinja_free(oai_jinja_prog *prog);

bool oai_jinja_eval(const oai_jinja_prog *prog, const oai_jinja_inputs *inputs, oai_tbuf *out,
                    char *err_msg, size_t err_cap);

#endif /* VELRI_OAI_JINJA_H */
