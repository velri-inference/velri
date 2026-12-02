#include "oai_internal.h"
#include "oai_jinja.h"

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

static oai_chat_family resolve_chat_family(const velri_tokenizer *tok, const char *override) {
    if (override && override[0] && strcmp(override, "auto") != 0) {
        for (size_t i = 0U; i < sizeof(k_chat_families) / sizeof(k_chat_families[0]); ++i) {
            if (strcmp(override, k_chat_families[i].name) == 0) {
                return k_chat_families[i].family;
            }
        }
        return CHAT_FAM_RAW;
    }
    const char *tpl = tok ? velri_tokenizer_chat_template(tok) : nullptr;
    if (!tpl || !tpl[0]) {
        return CHAT_FAM_RAW;
    }
    if (strstr(tpl, "<|im_start|>") != nullptr) return CHAT_FAM_CHATML;
    if (strstr(tpl, "<|start_header_id|>") != nullptr) return CHAT_FAM_LLAMA3;
    if (strstr(tpl, "<start_of_turn>") != nullptr) return CHAT_FAM_GEMMA;
    if (strstr(tpl, "<|end|>") != nullptr && strstr(tpl, "<|user|>") != nullptr) return CHAT_FAM_PHI3;
    if (strstr(tpl, "<\xEF\xBD\x9C" "User\xEF\xBD\x9C>") != nullptr ||
        strstr(tpl, "<\xEF\xBD\x9C" "end\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>") != nullptr) {
        return CHAT_FAM_DEEPSEEK;
    }
    if (strstr(tpl, "<<SYS>>") != nullptr) return CHAT_FAM_LLAMA2;
    if (strstr(tpl, "[INST]") != nullptr) return CHAT_FAM_MISTRAL;
    if (strstr(tpl, "<|user|>") != nullptr && strstr(tpl, "<|assistant|>") != nullptr) {
        return CHAT_FAM_ZEPHYR;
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
                            const oai_chat_message *msgs, size_t num_msgs, oai_buf *out_prompt,
                            char extra_stops[OAI_MAX_STOPS][OAI_MAX_STOP_LEN],
                            uint32_t *io_num_stops, bool *out_add_bos) {
    oai_buf_clear(out_prompt);
    int32_t bos = tok ? velri_tokenizer_bos_id(tok) : -1;
    int32_t eos = tok ? velri_tokenizer_eos_id(tok) : -1;
    if (out_add_bos) {
        *out_add_bos = (bos >= 0 && !velri_tokenizer_is_eos(tok, bos));
    }

    const bool is_auto =
        (!template_override || !template_override[0] || strcmp(template_override, "auto") == 0);
    const char *tpl = tok ? velri_tokenizer_chat_template(tok) : nullptr;
    if (is_auto && tpl && tpl[0]) {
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
        if (oai_jinja_render(tpl, strlen(tpl), msgs, num_msgs, true, bos_str, eos_str,
                             out_prompt) &&
            out_prompt->len > 0U) {
            if (out_add_bos && *out_add_bos && blen > 0U && out_prompt->len >= blen &&
                memcmp(out_prompt->data, bos_str, blen) == 0) {
                *out_add_bos = false;
            }
            append_family_stops_from_tpl(tpl, eos_str, extra_stops, io_num_stops);
            return true;
        }
        oai_buf_clear(out_prompt);
    }

    oai_chat_family fam = resolve_chat_family(tok, template_override);
    switch (fam) {
    case CHAT_FAM_CHATML:
        if (out_add_bos) *out_add_bos = false;
        for (size_t i = 0U; i < num_msgs; ++i) {
            if (!oai_buf_append_cstr(out_prompt, "<|im_start|>") ||
                !oai_buf_append_cstr(out_prompt, msgs[i].role) ||
                !oai_buf_append_cstr(out_prompt, "\n") ||
                !oai_buf_append(out_prompt, msgs[i].content, msgs[i].content_len) ||
                !oai_buf_append_cstr(out_prompt, "<|im_end|>\n")) {
                return false;
            }
        }
        if (!oai_buf_append_cstr(out_prompt, "<|im_start|>assistant\n")) return false;
        append_extra_stop(extra_stops, io_num_stops, "<|im_end|>");
        return true;

    case CHAT_FAM_LLAMA3:
        for (size_t i = 0U; i < num_msgs; ++i) {
            if (!oai_buf_append_cstr(out_prompt, "<|start_header_id|>") ||
                !oai_buf_append_cstr(out_prompt, msgs[i].role) ||
                !oai_buf_append_cstr(out_prompt, "<|end_header_id|>\n\n") ||
                !oai_buf_append(out_prompt, msgs[i].content, msgs[i].content_len) ||
                !oai_buf_append_cstr(out_prompt, "<|eot_id|>")) {
                return false;
            }
        }
        if (!oai_buf_append_cstr(out_prompt, "<|start_header_id|>assistant<|end_header_id|>\n\n")) {
            return false;
        }
        append_extra_stop(extra_stops, io_num_stops, "<|eot_id|>");
        return true;

    case CHAT_FAM_LLAMA2: {
        const oai_chat_message *sys = nullptr;
        size_t start = 0U;
        if (num_msgs > 0U && strcmp(msgs[0].role, "system") == 0) {
            sys = &msgs[0];
            start = 1U;
        }
        bool sys_emitted = false;
        for (size_t i = start; i < num_msgs; ++i) {
            if (strcmp(msgs[i].role, "assistant") == 0) {
                if (!oai_buf_append_cstr(out_prompt, " ") ||
                    !oai_buf_append(out_prompt, msgs[i].content, msgs[i].content_len) ||
                    !oai_buf_append_cstr(out_prompt, " </s><s>")) {
                    return false;
                }
            } else {
                if (!oai_buf_append_cstr(out_prompt, "[INST] ")) return false;
                if (sys && !sys_emitted) {
                    if (!oai_buf_append_cstr(out_prompt, "<<SYS>>\n") ||
                        !oai_buf_append(out_prompt, sys->content, sys->content_len) ||
                        !oai_buf_append_cstr(out_prompt, "\n<</SYS>>\n\n")) {
                        return false;
                    }
                    sys_emitted = true;
                }
                if (!oai_buf_append(out_prompt, msgs[i].content, msgs[i].content_len) ||
                    !oai_buf_append_cstr(out_prompt, " [/INST]")) {
                    return false;
                }
            }
        }
        if (sys && !sys_emitted) {
            if (!oai_buf_append_cstr(out_prompt, "[INST] <<SYS>>\n") ||
                !oai_buf_append(out_prompt, sys->content, sys->content_len) ||
                !oai_buf_append_cstr(out_prompt, "\n<</SYS>>\n\n [/INST]")) {
                return false;
            }
        }
        append_extra_stop(extra_stops, io_num_stops, "</s>");
        return true;
    }

    case CHAT_FAM_MISTRAL: {
        const oai_chat_message *sys = nullptr;
        size_t start = 0U;
        if (num_msgs > 0U && strcmp(msgs[0].role, "system") == 0) {
            sys = &msgs[0];
            start = 1U;
        }
        bool sys_emitted = false;
        for (size_t i = start; i < num_msgs; ++i) {
            if (strcmp(msgs[i].role, "assistant") == 0) {
                if (!oai_buf_append(out_prompt, msgs[i].content, msgs[i].content_len) ||
                    !oai_buf_append_cstr(out_prompt, "</s>")) {
                    return false;
                }
            } else {
                if (!oai_buf_append_cstr(out_prompt, "[INST] ")) return false;
                if (sys && !sys_emitted) {
                    if (!oai_buf_append(out_prompt, sys->content, sys->content_len) ||
                        !oai_buf_append_cstr(out_prompt, "\n\n")) {
                        return false;
                    }
                    sys_emitted = true;
                }
                if (!oai_buf_append(out_prompt, msgs[i].content, msgs[i].content_len) ||
                    !oai_buf_append_cstr(out_prompt, " [/INST]")) {
                    return false;
                }
            }
        }
        append_extra_stop(extra_stops, io_num_stops, "</s>");
        return true;
    }

    case CHAT_FAM_GEMMA: {
        const oai_chat_message *sys = nullptr;
        size_t start = 0U;
        if (num_msgs > 0U && strcmp(msgs[0].role, "system") == 0) {
            sys = &msgs[0];
            start = 1U;
        }
        bool sys_emitted = false;
        for (size_t i = start; i < num_msgs; ++i) {
            const char *grole =
                (strcmp(msgs[i].role, "assistant") == 0) ? "model" : msgs[i].role;
            if (!oai_buf_append_cstr(out_prompt, "<start_of_turn>") ||
                !oai_buf_append_cstr(out_prompt, grole) ||
                !oai_buf_append_cstr(out_prompt, "\n")) {
                return false;
            }
            if (sys && !sys_emitted && strcmp(grole, "user") == 0) {
                if (!oai_buf_append(out_prompt, sys->content, sys->content_len) ||
                    !oai_buf_append_cstr(out_prompt, "\n\n")) {
                    return false;
                }
                sys_emitted = true;
            }
            if (!oai_buf_append(out_prompt, msgs[i].content, msgs[i].content_len) ||
                !oai_buf_append_cstr(out_prompt, "<end_of_turn>\n")) {
                return false;
            }
        }
        if (!oai_buf_append_cstr(out_prompt, "<start_of_turn>model\n")) return false;
        append_extra_stop(extra_stops, io_num_stops, "<end_of_turn>");
        return true;
    }

    case CHAT_FAM_PHI3:
        for (size_t i = 0U; i < num_msgs; ++i) {
            if (!oai_buf_append_cstr(out_prompt, "<|") ||
                !oai_buf_append_cstr(out_prompt, msgs[i].role) ||
                !oai_buf_append_cstr(out_prompt, "|>\n") ||
                !oai_buf_append(out_prompt, msgs[i].content, msgs[i].content_len) ||
                !oai_buf_append_cstr(out_prompt, "<|end|>\n")) {
                return false;
            }
        }
        if (!oai_buf_append_cstr(out_prompt, "<|assistant|>\n")) return false;
        append_extra_stop(extra_stops, io_num_stops, "<|end|>");
        append_extra_stop(extra_stops, io_num_stops, "<|endoftext|>");
        return true;

    case CHAT_FAM_DEEPSEEK: {
        static const char k_ds_user[] = "<\xEF\xBD\x9C" "User\xEF\xBD\x9C>";
        static const char k_ds_asst[] = "<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>";
        static const char k_ds_eos[] =
            "<\xEF\xBD\x9C" "end\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>";
        for (size_t i = 0U; i < num_msgs; ++i) {
            if (strcmp(msgs[i].role, "system") == 0) {
                if (!oai_buf_append(out_prompt, msgs[i].content, msgs[i].content_len)) return false;
            } else if (strcmp(msgs[i].role, "assistant") == 0) {
                if (!oai_buf_append_cstr(out_prompt, k_ds_asst) ||
                    !oai_buf_append(out_prompt, msgs[i].content, msgs[i].content_len) ||
                    !oai_buf_append_cstr(out_prompt, k_ds_eos)) {
                    return false;
                }
            } else {
                if (!oai_buf_append_cstr(out_prompt, k_ds_user) ||
                    !oai_buf_append(out_prompt, msgs[i].content, msgs[i].content_len)) {
                    return false;
                }
            }
        }
        if (!oai_buf_append_cstr(out_prompt, k_ds_asst)) return false;
        append_extra_stop(extra_stops, io_num_stops, k_ds_eos);
        return true;
    }

    case CHAT_FAM_ZEPHYR:
        for (size_t i = 0U; i < num_msgs; ++i) {
            if (!oai_buf_append_cstr(out_prompt, "<|") ||
                !oai_buf_append_cstr(out_prompt, msgs[i].role) ||
                !oai_buf_append_cstr(out_prompt, "|>\n") ||
                !oai_buf_append(out_prompt, msgs[i].content, msgs[i].content_len) ||
                !oai_buf_append_cstr(out_prompt, "</s>\n")) {
                return false;
            }
        }
        if (!oai_buf_append_cstr(out_prompt, "<|assistant|>\n")) return false;
        append_extra_stop(extra_stops, io_num_stops, "</s>");
        append_extra_stop(extra_stops, io_num_stops, "<|user|>");
        return true;

    case CHAT_FAM_RAW:
    default:
        break;
    }

    /* Base / template-less models (e.g. GPT-2): single user message passes cleanly as text;
     * multi-turn conversations use clean `Role: ...` turns. */
    if (num_msgs == 1U && strcmp(msgs[0].role, "user") == 0) {
        return oai_buf_append(out_prompt, msgs[0].content, msgs[0].content_len);
    }
    for (size_t i = 0U; i < num_msgs; ++i) {
        const char *label = "User";
        if (strcmp(msgs[i].role, "system") == 0) label = "System";
        else if (strcmp(msgs[i].role, "assistant") == 0) label = "Assistant";
        if (!oai_buf_append_cstr(out_prompt, label) ||
            !oai_buf_append_cstr(out_prompt, ": ") ||
            !oai_buf_append(out_prompt, msgs[i].content, msgs[i].content_len) ||
            !oai_buf_append_cstr(out_prompt, "\n")) {
            return false;
        }
    }
    if (!oai_buf_append_cstr(out_prompt, "Assistant:")) {
        return false;
    }
    append_extra_stop(extra_stops, io_num_stops, "\nUser:");
    return true;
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
