#include "oai_internal.h"
#include "oai_jinja.h"

#include <stdio.h>
#include <string.h>

static void append_extra_stop(char stops[OAI_MAX_STOPS][OAI_MAX_STOP_LEN], uint32_t *io_num,
                              const char *s) {
    if (!s || !s[0] || !io_num || *io_num >= OAI_MAX_STOPS) {
        return;
    }
    for (uint32_t i = 0U; i < *io_num; ++i) {
        if (strcmp(stops[i], s) == 0) {
            return;
        }
    }
    size_t len = strlen(s);
    if (len >= OAI_MAX_STOP_LEN) {
        len = OAI_MAX_STOP_LEN - 1U;
    }
    memcpy(stops[*io_num], s, len);
    stops[*io_num][len] = '\0';
    (*io_num)++;
}

typedef enum {
    CHAT_FAM_RAW = 0,
    CHAT_FAM_CHATML = 1,
    CHAT_FAM_LLAMA3 = 2,
    CHAT_FAM_LLAMA2 = 3,
    CHAT_FAM_MISTRAL = 4,
    CHAT_FAM_GEMMA = 5,
    CHAT_FAM_PHI3 = 6,
    CHAT_FAM_DEEPSEEK = 7,
    CHAT_FAM_ZEPHYR = 8
} oai_chat_family;

typedef struct {
    const char *name;
    oai_chat_family family;
} oai_chat_name_entry;

static const oai_chat_name_entry k_chat_families[] = {
    {"chatml",   CHAT_FAM_CHATML},
    {"llama3",   CHAT_FAM_LLAMA3},
    {"llama2",   CHAT_FAM_LLAMA2},
    {"mistral",  CHAT_FAM_MISTRAL},
    {"gemma",    CHAT_FAM_GEMMA},
    {"phi3",     CHAT_FAM_PHI3},
    {"deepseek", CHAT_FAM_DEEPSEEK},
    {"zephyr",   CHAT_FAM_ZEPHYR},
    {"raw",      CHAT_FAM_RAW},
};

bool oai_chat_template_valid(const char *name) {
    if (!name || !name[0] || strcmp(name, "auto") == 0) {
        return true;
    }
    for (size_t i = 0U; i < sizeof(k_chat_families) / sizeof(k_chat_families[0]); ++i) {
        if (strcmp(name, k_chat_families[i].name) == 0) {
            return true;
        }
    }
    return false;
}

static oai_chat_family resolve_override_family(const char *override) {
    if (override && override[0] && strcmp(override, "auto") != 0) {
        for (size_t i = 0U; i < sizeof(k_chat_families) / sizeof(k_chat_families[0]); ++i) {
            if (strcmp(override, k_chat_families[i].name) == 0) {
                return k_chat_families[i].family;
            }
        }
    }
    return CHAT_FAM_RAW;
}

static void append_family_stops_from_tpl(const char *tpl, const char *eos_str,
                                         char extra_stops[OAI_MAX_STOPS][OAI_MAX_STOP_LEN],
                                         uint32_t *io_num_stops) {
    if (eos_str && eos_str[0]) append_extra_stop(extra_stops, io_num_stops, eos_str);
    if (!tpl) return;
    if (strstr(tpl, "<|im_end|>") != nullptr) append_extra_stop(extra_stops, io_num_stops, "<|im_end|>");
    if (strstr(tpl, "<|eot_id|>") != nullptr) append_extra_stop(extra_stops, io_num_stops, "<|eot_id|>");
    if (strstr(tpl, "<end_of_turn>") != nullptr) {
        append_extra_stop(extra_stops, io_num_stops, "<end_of_turn>");
    }
    if (strstr(tpl, "<|end|>") != nullptr) append_extra_stop(extra_stops, io_num_stops, "<|end|>");
    if (strstr(tpl, "</s>") != nullptr) append_extra_stop(extra_stops, io_num_stops, "</s>");
}

bool oai_format_chat_prompt(const velri_tokenizer *tok, const char *template_override,
                            const oai_jinja_prog *compiled_tpl, const oai_jinja_inputs *inputs,
                            oai_tbuf *out_prompt,
                            char extra_stops[OAI_MAX_STOPS][OAI_MAX_STOP_LEN],
                            uint32_t *io_num_stops, bool *out_add_bos, char *err_msg,
                            size_t err_cap) {
    if (err_msg && err_cap > 0U) err_msg[0] = '\0';
    oai_tbuf_clear(out_prompt);
    if (!inputs) {
        if (err_msg && err_cap > 0U) snprintf(err_msg, err_cap, "missing chat inputs");
        return false;
    }
    const oai_chat_message *msgs = inputs->messages;
    size_t num_msgs = inputs->num_messages;

    int32_t bos = tok ? velri_tokenizer_bos_id(tok) : -1;
    int32_t eos = tok ? velri_tokenizer_eos_id(tok) : -1;
    if (out_add_bos) {
        *out_add_bos = (bos >= 0 && !velri_tokenizer_is_eos(tok, bos));
    }

    const bool is_auto =
        (!template_override || !template_override[0] || strcmp(template_override, "auto") == 0);
    const char *tpl = tok ? velri_tokenizer_chat_template(tok) : nullptr;
    if (is_auto && tpl && tpl[0]) {
        if (!compiled_tpl) {
            if (err_msg && err_cap > 0U) {
                snprintf(err_msg, err_cap, "chat template failed to compile");
            }
            return false;
        }
        char bos_str[128] = {0};
        char eos_str[128] = {0};
        size_t blen = 0U, elen = 0U;
        if (bos >= 0 && velri_tokenizer_decode_piece(tok, bos, false, false, bos_str,
                                                     sizeof(bos_str), &blen) != VELRI_RC_OK) {
            bos_str[0] = '\0';
            blen = 0U;
        }
        if (eos >= 0 && velri_tokenizer_decode_piece(tok, eos, false, false, eos_str,
                                                     sizeof(eos_str), &elen) != VELRI_RC_OK) {
            eos_str[0] = '\0';
            elen = 0U;
        }
        oai_jinja_inputs eval_in = *inputs;
        eval_in.bos_token = bos_str;
        eval_in.eos_token = eos_str;
        bool ok = oai_jinja_eval(compiled_tpl, &eval_in, out_prompt, err_msg, err_cap);
        if (!ok || out_prompt->text.len == 0U) {
            oai_tbuf_clear(out_prompt);
            if (err_msg && err_cap > 0U && err_msg[0] == '\0') {
                snprintf(err_msg, err_cap, "chat template rendered empty output");
            }
            return false;
        }
        if (out_add_bos && *out_add_bos && blen > 0U && out_prompt->text.len >= blen &&
            memcmp(out_prompt->text.data, bos_str, blen) == 0) {
            *out_add_bos = false;
        }
        append_family_stops_from_tpl(tpl, eos_str, extra_stops, io_num_stops);
        return true;
    }

    typedef struct {
        oai_chat_family fam;
        const char *role_pre;
        const char *role_post;
        const char *turn_end;
        const char *gen_prompt;
        const char *asst_alias;
        const char *stops[2];
        bool clear_bos;
        bool merge_sys_into_user;
    } role_turn_spec;

    static const role_turn_spec k_role_specs[] = {
        {CHAT_FAM_CHATML, "<|im_start|>", "\n", "<|im_end|>\n", "<|im_start|>assistant\n",
         nullptr, {"<|im_end|>", nullptr}, true, false},
        {CHAT_FAM_LLAMA3, "<|start_header_id|>", "<|end_header_id|>\n\n", "<|eot_id|>",
         "<|start_header_id|>assistant<|end_header_id|>\n\n", nullptr, {"<|eot_id|>", nullptr},
         false, false},
        {CHAT_FAM_GEMMA, "<start_of_turn>", "\n", "<end_of_turn>\n", "<start_of_turn>model\n",
         "model", {"<end_of_turn>", nullptr}, false, true},
        {CHAT_FAM_PHI3, "<|", "|>\n", "<|end|>\n", "<|assistant|>\n", nullptr,
         {"<|end|>", "<|endoftext|>"}, false, false},
        {CHAT_FAM_ZEPHYR, "<|", "|>\n", "</s>\n", "<|assistant|>\n", nullptr,
         {"</s>", "<|user|>"}, false, false},
    };

    oai_chat_family fam = resolve_override_family(template_override);
    for (size_t si = 0U; si < sizeof(k_role_specs) / sizeof(k_role_specs[0]); ++si) {
        const role_turn_spec *sp = &k_role_specs[si];
        if (sp->fam != fam) continue;
        if (sp->clear_bos && out_add_bos) *out_add_bos = false;
        const oai_chat_message *sys = nullptr;
        size_t start = 0U;
        if (sp->merge_sys_into_user && num_msgs > 0U && strcmp(msgs[0].role, "system") == 0) {
            sys = &msgs[0];
            start = 1U;
        }
        bool sys_emitted = false;
        for (size_t i = start; i < num_msgs; ++i) {
            const char *role = (sp->asst_alias && strcmp(msgs[i].role, "assistant") == 0)
                                   ? sp->asst_alias
                                   : msgs[i].role;
            bool role_trusted = (fam == CHAT_FAM_PHI3 || fam == CHAT_FAM_ZEPHYR) &&
                                (strcmp(role, "system") == 0 || strcmp(role, "developer") == 0 ||
                                 strcmp(role, "user") == 0 || strcmp(role, "assistant") == 0 ||
                                 strcmp(role, "tool") == 0);
            if (!oai_tbuf_append_cstr(out_prompt, sp->role_pre, true) ||
                !oai_tbuf_append_cstr(out_prompt, role, role_trusted) ||
                !oai_tbuf_append_cstr(out_prompt, sp->role_post, true)) {
                return false;
            }
            if (sys && !sys_emitted && strcmp(role, "user") == 0) {
                if (!oai_tbuf_append(out_prompt, sys->content, sys->content_len, false) ||
                    !oai_tbuf_append_cstr(out_prompt, "\n\n", true)) {
                    return false;
                }
                sys_emitted = true;
            }
            if (!oai_tbuf_append(out_prompt, msgs[i].content, msgs[i].content_len, false) ||
                !oai_tbuf_append_cstr(out_prompt, sp->turn_end, true)) {
                return false;
            }
        }
        if (!oai_tbuf_append_cstr(out_prompt, sp->gen_prompt, true)) return false;
        for (size_t k = 0U; k < 2U; ++k) {
            if (sp->stops[k]) append_extra_stop(extra_stops, io_num_stops, sp->stops[k]);
        }
        return true;
    }

    if (fam == CHAT_FAM_LLAMA2 || fam == CHAT_FAM_MISTRAL) {
        const bool is_l2 = (fam == CHAT_FAM_LLAMA2);
        const oai_chat_message *sys = nullptr;
        size_t start = 0U;
        if (num_msgs > 0U && strcmp(msgs[0].role, "system") == 0) {
            sys = &msgs[0];
            start = 1U;
        }
        bool sys_emitted = false;
        for (size_t i = start; i < num_msgs; ++i) {
            if (strcmp(msgs[i].role, "assistant") == 0) {
                if ((is_l2 && !oai_tbuf_append_cstr(out_prompt, " ", true)) ||
                    !oai_tbuf_append(out_prompt, msgs[i].content, msgs[i].content_len, false) ||
                    !oai_tbuf_append_cstr(out_prompt, is_l2 ? " </s><s>" : "</s>", true)) {
                    return false;
                }
            } else {
                if (!oai_tbuf_append_cstr(out_prompt, "[INST] ", true)) return false;
                if (sys && !sys_emitted) {
                    if ((is_l2 && !oai_tbuf_append_cstr(out_prompt, "<<SYS>>\n", true)) ||
                        !oai_tbuf_append(out_prompt, sys->content, sys->content_len, false) ||
                        !oai_tbuf_append_cstr(out_prompt, is_l2 ? "\n<</SYS>>\n\n" : "\n\n", true)) {
                        return false;
                    }
                    sys_emitted = true;
                }
                if (!oai_tbuf_append(out_prompt, msgs[i].content, msgs[i].content_len, false) ||
                    !oai_tbuf_append_cstr(out_prompt, " [/INST]", true)) {
                    return false;
                }
            }
        }
        if (is_l2 && sys && !sys_emitted) {
            if (!oai_tbuf_append_cstr(out_prompt, "[INST] <<SYS>>\n", true) ||
                !oai_tbuf_append(out_prompt, sys->content, sys->content_len, false) ||
                !oai_tbuf_append_cstr(out_prompt, "\n<</SYS>>\n\n [/INST]", true)) {
                return false;
            }
        }
        append_extra_stop(extra_stops, io_num_stops, "</s>");
        return true;
    }

    if (fam == CHAT_FAM_DEEPSEEK) {
        static const char k_ds_user[] = "<\xEF\xBD\x9C" "User\xEF\xBD\x9C>";
        static const char k_ds_asst[] = "<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>";
        static const char k_ds_eos[] =
            "<\xEF\xBD\x9C" "end\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>";
        for (size_t i = 0U; i < num_msgs; ++i) {
            if (strcmp(msgs[i].role, "system") == 0) {
                if (!oai_tbuf_append(out_prompt, msgs[i].content, msgs[i].content_len, false)) {
                    return false;
                }
            } else if (strcmp(msgs[i].role, "assistant") == 0) {
                if (!oai_tbuf_append_cstr(out_prompt, k_ds_asst, true) ||
                    !oai_tbuf_append(out_prompt, msgs[i].content, msgs[i].content_len, false) ||
                    !oai_tbuf_append_cstr(out_prompt, k_ds_eos, true)) {
                    return false;
                }
            } else {
                if (!oai_tbuf_append_cstr(out_prompt, k_ds_user, true) ||
                    !oai_tbuf_append(out_prompt, msgs[i].content, msgs[i].content_len, false)) {
                    return false;
                }
            }
        }
        if (!oai_tbuf_append_cstr(out_prompt, k_ds_asst, true)) return false;
        append_extra_stop(extra_stops, io_num_stops, k_ds_eos);
        return true;
    }

    /* Base / template-less models (e.g. GPT-2): single user message passes cleanly as text;
     * multi-turn conversations use clean `Role: ...` turns. */
    if (num_msgs == 1U && strcmp(msgs[0].role, "user") == 0) {
        return oai_tbuf_append(out_prompt, msgs[0].content, msgs[0].content_len, false);
    }
    for (size_t i = 0U; i < num_msgs; ++i) {
        const char *label = "User";
        if (strcmp(msgs[i].role, "system") == 0) label = "System";
        else if (strcmp(msgs[i].role, "assistant") == 0) label = "Assistant";
        if (!oai_tbuf_append_cstr(out_prompt, label, true) ||
            !oai_tbuf_append_cstr(out_prompt, ": ", true) ||
            !oai_tbuf_append(out_prompt, msgs[i].content, msgs[i].content_len, false) ||
            !oai_tbuf_append_cstr(out_prompt, "\n", true)) {
            return false;
        }
    }
    if (!oai_tbuf_append_cstr(out_prompt, "Assistant:", true)) {
        return false;
    }
    append_extra_stop(extra_stops, io_num_stops, "\nUser:");
    return true;
}

velri_rc oai_encode_trusted_prompt(const velri_tokenizer *tok, const oai_tbuf *prompt, bool add_bos,
                                   int32_t *out_ids, size_t out_cap, size_t *out_len) {
    if (!tok || !prompt || !out_len) return VELRI_RC_ERR_INVALID;
    *out_len = 0U;

    size_t total = 0U;
    bool overflowed = false;
    bool saw_normal_text = false;

    if (add_bos && velri_tokenizer_bos_id(tok) >= 0) {
        if (out_ids && total < out_cap) {
            out_ids[total] = velri_tokenizer_bos_id(tok);
        } else if (out_ids) {
            overflowed = true;
        }
        total++;
    }

    const char *base = prompt->text.data ? prompt->text.data : "";
    size_t off = 0U;
    for (size_t i = 0U; i < prompt->num_spans; ++i) {
        size_t slen = prompt->spans[i].len;
        if (off + slen > prompt->text.len) slen = prompt->text.len - off;
        if (slen == 0U) continue;

        uint32_t flags = prompt->spans[i].trusted ? VELRI_TOKENIZE_PARSE_SPECIAL : VELRI_TOKENIZE_NONE;
        if (saw_normal_text) flags |= VELRI_TOKENIZE_NO_PREFIX_SPACE;

        int32_t *dst = (out_ids && !overflowed && total < out_cap) ? (out_ids + total) : nullptr;
        size_t rem = (out_ids && !overflowed && total < out_cap) ? (out_cap - total) : 0U;
        size_t span_n = 0U;
        velri_rc rc = velri_tokenize(tok, base + off, slen, flags, dst, rem, &span_n);
        if (rc == VELRI_RC_ERR_OVERFLOW) {
            overflowed = true;
        } else if (rc != VELRI_RC_OK) {
            return rc;
        }

        if (!saw_normal_text) {
            if (!prompt->spans[i].trusted) {
                saw_normal_text = true;
            } else if (dst && !overflowed && span_n > 0U) {
                /* Check if any emitted token in this trusted span decoded to non-special text. */
                char tmp[16];
                for (size_t k = 0U; k < span_n; ++k) {
                    size_t dl = 0U;
                    velri_rc drc = velri_tokenizer_decode_piece(tok, dst[k], true, false, tmp,
                                                                sizeof(tmp), &dl);
                    if ((drc == VELRI_RC_OK || drc == VELRI_RC_ERR_OVERFLOW) && dl > 0U) {
                        saw_normal_text = true;
                        break;
                    }
                }
            } else if (!dst && span_n > 0U) {
                /* Sizing pass without output buffer: check with a tiny stack encode if small. */
                int32_t probe[16];
                size_t pn = 0U;
                velri_rc prc = velri_tokenize(tok, base + off, slen, flags, probe, 16U, &pn);
                size_t check_n = (pn < 16U) ? pn : 16U;
                if (prc == VELRI_RC_OK || prc == VELRI_RC_ERR_OVERFLOW) {
                    char tmp[16];
                    for (size_t k = 0U; k < check_n; ++k) {
                        size_t dl = 0U;
                        velri_rc drc = velri_tokenizer_decode_piece(tok, probe[k], true, false, tmp,
                                                                    sizeof(tmp), &dl);
                        if ((drc == VELRI_RC_OK || drc == VELRI_RC_ERR_OVERFLOW) && dl > 0U) {
                            saw_normal_text = true;
                            break;
                        }
                    }
                }
            }
        }

        total += span_n;
        off += slen;
    }

    *out_len = total;
    if (out_ids && (overflowed || total > out_cap)) {
        return VELRI_RC_ERR_OVERFLOW;
    }
    return VELRI_RC_OK;
}

size_t oai_utf8_complete_prefix(const char *s, size_t len) {
    if (!s || len == 0U) {
        return 0U;
    }
    /* Scan back at most 3 bytes to check if the tail starts an incomplete valid multi-byte
     * sequence; invalid lead bytes or overlong/surrogate prefixes are returned immediately so
     * JSON emission replaces them with U+FFFD rather than stalling output. */
    size_t back = (len < 4U) ? len : 4U;
    for (size_t k = 1U; k <= back; ++k) {
        unsigned char b = (unsigned char)s[len - k];
        if ((b & 0x80U) == 0U) {
            return len; /* ASCII terminates cleanly */
        }
        if ((b & 0xC0U) != 0x80U) {
            size_t expected = 0U;
            if (b >= 0xC2U && b <= 0xDFU) {
                expected = 2U;
            } else if (b >= 0xE0U && b <= 0xEFU) {
                expected = 3U;
                if (k >= 2U) {
                    unsigned char b1 = (unsigned char)s[len - k + 1U];
                    if ((b == 0xE0U && b1 < 0xA0U) || (b == 0xEDU && b1 >= 0xA0U)) {
                        return len; /* Overlong or surrogate: let JSON encoder emit U+FFFD */
                    }
                }
            } else if (b >= 0xF0U && b <= 0xF4U) {
                expected = 4U;
                if (k >= 2U) {
                    unsigned char b1 = (unsigned char)s[len - k + 1U];
                    if ((b == 0xF0U && b1 < 0x90U) || (b == 0xF4U && b1 > 0x8FU)) {
                        return len; /* Overlong or > U+10FFFF: let JSON encoder emit U+FFFD */
                    }
                }
            } else {
                return len; /* Invalid lead byte: let JSON encoder emit U+FFFD */
            }
            return (k < expected) ? (len - k) : len;
        }
    }
    return len;
}

bool oai_match_stop(const char *s, size_t len, const char stops[][OAI_MAX_STOP_LEN],
                    uint32_t num_stops, size_t *out_pos, size_t *out_hold) {
    if (out_pos) *out_pos = len;
    if (out_hold) *out_hold = 0U;
    if (!s || len == 0U || num_stops == 0U) {
        return false;
    }

    bool found = false;
    size_t best_pos = len;
    size_t max_hold = 0U;

    for (uint32_t i = 0U; i < num_stops; ++i) {
        size_t slen = strlen(stops[i]);
        if (slen == 0U) continue;
        /* Full substring search */
        if (len >= slen) {
            for (size_t p = 0U; p <= len - slen; ++p) {
                if (memcmp(s + p, stops[i], slen) == 0) {
                    if (!found || p < best_pos) {
                        found = true;
                        best_pos = p;
                    }
                    break;
                }
            }
        }
        /* Check if a suffix of `s` matches a proper prefix of `stops[i]`. */
        size_t max_k = (slen - 1U < len) ? (slen - 1U) : len;
        for (size_t k = max_k; k > max_hold; --k) {
            if (memcmp(s + len - k, stops[i], k) == 0) {
                max_hold = k;
                break;
            }
        }
    }

    if (out_pos) *out_pos = best_pos;
    if (out_hold) *out_hold = found ? 0U : max_hold;
    return found;
}
