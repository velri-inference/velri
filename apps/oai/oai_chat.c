#include "oai_internal.h"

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

bool oai_format_chat_prompt(const velri_tokenizer *tok, const oai_chat_message *msgs,
                            size_t num_msgs, oai_buf *out_prompt,
                            char extra_stops[OAI_MAX_STOPS][OAI_MAX_STOP_LEN],
                            uint32_t *io_num_stops, bool *out_add_bos) {
    oai_buf_clear(out_prompt);
    if (out_add_bos) {
        int32_t bos = tok ? velri_tokenizer_bos_id(tok) : -1;
        int32_t eos = tok ? velri_tokenizer_eos_id(tok) : -1;
        *out_add_bos = (bos >= 0 && bos != eos);
    }
    const char *tpl = tok ? velri_tokenizer_chat_template(tok) : nullptr;

    /* 1. ChatML (Qwen2 / Qwen3 / Hermes / OpenChat-style) */
    if (tpl && strstr(tpl, "<|im_start|>") != nullptr) {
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
        if (!oai_buf_append_cstr(out_prompt, "<|im_start|>assistant\n")) {
            return false;
        }
        append_extra_stop(extra_stops, io_num_stops, "<|im_end|>");
        return true;
    }

    /* 2. Llama-3 Instruct (`<|start_header_id|>`) */
    if (tpl && strstr(tpl, "<|start_header_id|>") != nullptr) {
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
    }

    /* 3. Zephyr / TinyLlama-Chat (`<|user|>` / `<|assistant|>`) */
    if (tpl && strstr(tpl, "<|user|>") != nullptr && strstr(tpl, "<|assistant|>") != nullptr) {
        for (size_t i = 0U; i < num_msgs; ++i) {
            if (!oai_buf_append_cstr(out_prompt, "<|") ||
                !oai_buf_append_cstr(out_prompt, msgs[i].role) ||
                !oai_buf_append_cstr(out_prompt, "|>\n") ||
                !oai_buf_append(out_prompt, msgs[i].content, msgs[i].content_len) ||
                !oai_buf_append_cstr(out_prompt, "</s>\n")) {
                return false;
            }
        }
        if (!oai_buf_append_cstr(out_prompt, "<|assistant|>\n")) {
            return false;
        }
        append_extra_stop(extra_stops, io_num_stops, "</s>");
        append_extra_stop(extra_stops, io_num_stops, "<|user|>");
        return true;
    }

    /* 4. Base / template-less models (e.g. GPT-2): single user message passes cleanly as text;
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
    /* Scan back at most 3 bytes to check if the tail starts an incomplete multi-byte sequence. */
    size_t back = (len < 4U) ? len : 4U;
    for (size_t k = 1U; k <= back; ++k) {
        unsigned char b = (unsigned char)s[len - k];
        if ((b & 0x80U) == 0U) {
            return len; /* ASCII terminates cleanly */
        }
        if ((b & 0xC0U) != 0x80U) {
            /* Found leading byte of a multi-byte sequence at `len - k`. */
            size_t expected = 1U;
            if ((b & 0xE0U) == 0xC0U) expected = 2U;
            else if ((b & 0xF0U) == 0xE0U) expected = 3U;
            else if ((b & 0xF8U) == 0xF0U) expected = 4U;
            else return len; /* Invalid lead byte: emit as-is */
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
