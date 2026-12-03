#include "toy_format.h"

#include "models/arch_registry.h"
#include "platform/os.h"
#include "util/bytes.h"
#include "util/errf.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Test-only `toy` container format plugin (`TOY\x01`).
 *
 * Proves all four pillars of the Velri format plug-in contract without touching any
 * file outside `tests/formats/toy/`:
 *   1. Auto-discovered from `tests/formats/toy/` in test builds.
 *   2. Maps foreign native names (`blk.N.attn_q`, `token_embd`, ...) to canonical HF names.
 *   3. Provides 100% typed metadata (`read_desc`) and typed tokenizer (`velri_tokenizer_source`)
 *      with zero JSON.
 *   4. Exposes `TOY_DTYPE_Q8_ROW` through `VELRI_OP_CUSTOM` (`toy.q8_row_linear` /
 *      `toy.q8_row_gather`) WITHOUT any backend provider, executing via the F4 pure-MatOp
 *      fallback (`LINEAR` / `GATHER` + `materialize_weight`) on every built backend.
 */

typedef struct {
    char native_name[VELRI_FORMAT_TENSOR_NAME_MAX];
    char canonical_name[VELRI_FORMAT_TENSOR_NAME_MAX];
    velri_format_tensor_desc exposed_desc; /* Exposed via tensor_at() */
    toy_tensor_dtype toy_dtype;
    uint32_t orig_rank;
    size_t orig_dims[VELRI_FORMAT_MAX_RANK];
    uint64_t file_offset;
    size_t raw_bytes;
} toy_tensor_entry;

struct velri_format_reader {
    velri_sys_mmap *map;
    const uint8_t *base;
    size_t file_size;

    toy_file_header hdr;
    velri_arch arch;
    bool has_quantized;

    toy_tensor_entry *tensors;
    uint32_t num_tensors;

    bool has_tokenizer;
    velri_tok_vocab_entry *tok_vocab;
    velri_tok_merge_entry *tok_merges;
    int32_t tok_eos_ids[VELRI_TOK_MAX_EOS_IDS];
    velri_tokenizer_source tok_src;
};

static bool toy_has_suffix(const char *s, const char *suffix) {
    size_t sl = strlen(s);
    size_t fl = strlen(suffix);
    return sl >= fl && memcmp(s + sl - fl, suffix, fl) == 0;
}

static bool toy_parse_u32_prefix(const char *s, uint32_t *out_val, const char **out_rest) {
    if (!s || s[0] < '0' || s[0] > '9') return false;
    uint64_t v = 0U;
    const char *p = s;
    while (*p >= '0' && *p <= '9') {
        v = v * 10ULL + (uint64_t)(*p - '0');
        if (v > UINT32_MAX) return false;
        p++;
    }
    *out_val = (uint32_t)v;
    *out_rest = p;
    return true;
}

static velri_rc toy_write_str(char *dst, size_t cap, const char *src) {
    size_t n = strlen(src);
    if (n >= cap) return VELRI_RC_ERR_OVERFLOW;
    memcpy(dst, src, n + 1U);
    return VELRI_RC_OK;
}

/* Map foreign container names (`blk.N.attn_q`, `token_embd`, `blk.N.attn_qkv_w`, ...)
 * to canonical HuggingFace names expected by Velri model architectures. */
static velri_rc toy_map_name_for_arch(velri_arch arch, const char *native_name,
                                      char *out_canonical, size_t out_cap) {
    if (!native_name || native_name[0] == '\0' || !out_canonical || out_cap == 0U) {
        return VELRI_RC_ERR_INVALID;
    }

    if (arch == VELRI_ARCH_GPT2) {
        static const struct {
            const char *native;
            const char *canon;
        } k_gpt2_top[] = {
            {"tok_emb", "transformer.wte.weight"},
            {"pos_emb", "transformer.wpe.weight"},
            {"ln_final_w", "transformer.ln_f.weight"},
            {"ln_final_b", "transformer.ln_f.bias"},
            {"output", "lm_head.weight"},
        };
        for (size_t i = 0U; i < sizeof(k_gpt2_top) / sizeof(k_gpt2_top[0]); ++i) {
            if (strcmp(native_name, k_gpt2_top[i].native) == 0) {
                return toy_write_str(out_canonical, out_cap, k_gpt2_top[i].canon);
            }
        }
        if (strncmp(native_name, "blk.", 4U) == 0) {
            uint32_t layer = 0U;
            const char *rest = nullptr;
            if (!toy_parse_u32_prefix(native_name + 4U, &layer, &rest) || rest[0] != '.') {
                return VELRI_RC_ERR_NOT_FOUND;
            }
            rest++;
            static const struct {
                const char *suffix;
                const char *hf_suffix;
            } k_gpt2_blk[] = {
                {"ln1_w", "ln_1.weight"},
                {"ln1_b", "ln_1.bias"},
                {"attn_qkv_w", "attn.c_attn.weight"},
                {"attn_qkv_b", "attn.c_attn.bias"},
                {"attn_out_w", "attn.c_proj.weight"},
                {"attn_out_b", "attn.c_proj.bias"},
                {"ln2_w", "ln_2.weight"},
                {"ln2_b", "ln_2.bias"},
                {"mlp_fc_w", "mlp.c_fc.weight"},
                {"mlp_fc_b", "mlp.c_fc.bias"},
                {"mlp_out_w", "mlp.c_proj.weight"},
                {"mlp_out_b", "mlp.c_proj.bias"},
            };
            for (size_t i = 0U; i < sizeof(k_gpt2_blk) / sizeof(k_gpt2_blk[0]); ++i) {
                if (strcmp(rest, k_gpt2_blk[i].suffix) == 0) {
                    int n = snprintf(out_canonical, out_cap, "transformer.h.%u.%s", layer,
                                     k_gpt2_blk[i].hf_suffix);
                    return (n > 0 && (size_t)n < out_cap) ? VELRI_RC_OK : VELRI_RC_ERR_OVERFLOW;
                }
            }
        }
        return VELRI_RC_ERR_NOT_FOUND;
    }

    /* Llama / RMS-pre-norm foreign naming (GGUF-like `blk.N.*`). */
    static const struct {
        const char *native;
        const char *canon;
    } k_llama_top[] = {
        {"token_embd", "model.embed_tokens.weight"},
        {"output_norm", "model.norm.weight"},
        {"output", "lm_head.weight"},
    };
    for (size_t i = 0U; i < sizeof(k_llama_top) / sizeof(k_llama_top[0]); ++i) {
        if (strcmp(native_name, k_llama_top[i].native) == 0) {
            return toy_write_str(out_canonical, out_cap, k_llama_top[i].canon);
        }
    }
    if (strncmp(native_name, "blk.", 4U) == 0) {
        uint32_t layer = 0U;
        const char *rest = nullptr;
        if (!toy_parse_u32_prefix(native_name + 4U, &layer, &rest) || rest[0] != '.') {
            return VELRI_RC_ERR_NOT_FOUND;
        }
        rest++;
        static const struct {
            const char *suffix;
            const char *hf_suffix;
        } k_llama_blk[] = {
            {"attn_norm", "input_layernorm.weight"},
            {"ffn_norm", "post_attention_layernorm.weight"},
            {"attn_q", "self_attn.q_proj.weight"},
            {"attn_q_bias", "self_attn.q_proj.bias"},
            {"attn_k", "self_attn.k_proj.weight"},
            {"attn_k_bias", "self_attn.k_proj.bias"},
            {"attn_v", "self_attn.v_proj.weight"},
            {"attn_v_bias", "self_attn.v_proj.bias"},
            {"attn_output", "self_attn.o_proj.weight"},
            {"attn_q_norm", "self_attn.q_norm.weight"},
            {"attn_k_norm", "self_attn.k_norm.weight"},
            {"ffn_gate", "mlp.gate_proj.weight"},
            {"ffn_up", "mlp.up_proj.weight"},
            {"ffn_down", "mlp.down_proj.weight"},
        };
        for (size_t i = 0U; i < sizeof(k_llama_blk) / sizeof(k_llama_blk[0]); ++i) {
            if (strcmp(rest, k_llama_blk[i].suffix) == 0) {
                int n = snprintf(out_canonical, out_cap, "model.layers.%u.%s", layer,
                                 k_llama_blk[i].hf_suffix);
                return (n > 0 && (size_t)n < out_cap) ? VELRI_RC_OK : VELRI_RC_ERR_OVERFLOW;
            }
        }
    }
    return VELRI_RC_ERR_NOT_FOUND;
}

static velri_rc toy_canonical_name(const velri_format_reader *reader, const char *native_name,
                                   char *out_canonical, size_t out_cap) {
    velri_arch arch = reader ? reader->arch : VELRI_ARCH_LLAMA;
    return toy_map_name_for_arch(arch, native_name, out_canonical, out_cap);
}

static bool toy_probe(const uint8_t *magic, size_t magic_len) {
    return magic && magic_len >= 4U && magic[0] == VELRI_TOY_MAGIC_0 &&
           magic[1] == VELRI_TOY_MAGIC_1 && magic[2] == VELRI_TOY_MAGIC_2 &&
           magic[3] == VELRI_TOY_MAGIC_3;
}

static void toy_close(velri_format_reader *reader) {
    if (!reader) return;
    velri_sys_mmap_close(reader->map);
    free(reader->tensors);
    free(reader->tok_vocab);
    free(reader->tok_merges);
    free(reader);
}

static bool read_bytes_checked(const uint8_t *base, size_t limit, size_t *pos, void *dst,
                               size_t n) {
    if (*pos > limit || n > limit - *pos) return false;
    if (n > 0U && dst) memcpy(dst, base + *pos, n);
    *pos += n;
    return true;
}

static velri_rc toy_parse_tokenizer(struct velri_format_reader *rd, char *err_msg, size_t err_cap) {
    if (rd->hdr.tok_offset == 0U || rd->hdr.tok_bytes == 0U) {
        return VELRI_RC_OK;
    }
    if (rd->hdr.tok_offset > (uint64_t)rd->file_size ||
        rd->hdr.tok_bytes > (uint64_t)rd->file_size - rd->hdr.tok_offset ||
        rd->hdr.tok_bytes < sizeof(toy_tok_section_header)) {
        velri_set_errf(err_msg, err_cap, "toy: invalid tokenizer section bounds");
        return VELRI_RC_ERR_INVALID;
    }
    const uint8_t *sec = rd->base + rd->hdr.tok_offset;
    const size_t lim = (size_t)rd->hdr.tok_bytes;
    size_t pos = 0U;

    toy_tok_section_header th;
    if (!read_bytes_checked(sec, lim, &pos, &th, sizeof(th)) ||
        th.num_eos_ids > VELRI_TOK_MAX_EOS_IDS || th.metaspace_repl_len > sizeof(th.metaspace_repl)) {
        velri_set_errf(err_msg, err_cap, "toy: malformed tokenizer header");
        return VELRI_RC_ERR_INVALID;
    }
    const char *chat_tmpl = nullptr;
    if (th.chat_template_len > 0U) {
        if (th.chat_template_len > lim - pos) {
            velri_set_errf(err_msg, err_cap, "toy: truncated chat_template");
            return VELRI_RC_ERR_INVALID;
        }
        chat_tmpl = (const char *)(sec + pos);
        pos += th.chat_template_len;
    }

    if (th.num_vocab == 0U) {
        velri_set_errf(err_msg, err_cap, "toy: empty tokenizer vocab");
        return VELRI_RC_ERR_INVALID;
    }
    rd->tok_vocab = (velri_tok_vocab_entry *)calloc(th.num_vocab, sizeof(*rd->tok_vocab));
    if (!rd->tok_vocab) return VELRI_RC_ERR_NOMEM;
    for (uint32_t i = 0U; i < th.num_vocab; ++i) {
        int32_t id = 0;
        uint32_t flags = 0U, tlen = 0U;
        if (!read_bytes_checked(sec, lim, &pos, &id, sizeof(id)) ||
            !read_bytes_checked(sec, lim, &pos, &flags, sizeof(flags)) ||
            !read_bytes_checked(sec, lim, &pos, &tlen, sizeof(tlen)) || tlen > lim - pos) {
            velri_set_errf(err_msg, err_cap, "toy: truncated tokenizer vocab entry %u", i);
            return VELRI_RC_ERR_INVALID;
        }
        rd->tok_vocab[i] = (velri_tok_vocab_entry){
            .id = id,
            .text = tlen > 0U ? (const char *)(sec + pos) : "",
            .len = tlen,
            .flags = flags,
        };
        pos += tlen;
    }

    if (th.num_merges > 0U) {
        rd->tok_merges = (velri_tok_merge_entry *)calloc(th.num_merges, sizeof(*rd->tok_merges));
        if (!rd->tok_merges) return VELRI_RC_ERR_NOMEM;
        for (uint32_t i = 0U; i < th.num_merges; ++i) {
            uint32_t rank = 0U, llen = 0U, rlen = 0U;
            if (!read_bytes_checked(sec, lim, &pos, &rank, sizeof(rank)) ||
                !read_bytes_checked(sec, lim, &pos, &llen, sizeof(llen)) || llen > lim - pos) {
                velri_set_errf(err_msg, err_cap, "toy: truncated tokenizer merge left %u", i);
                return VELRI_RC_ERR_INVALID;
            }
            const char *lptr = llen > 0U ? (const char *)(sec + pos) : "";
            pos += llen;
            if (!read_bytes_checked(sec, lim, &pos, &rlen, sizeof(rlen)) || rlen > lim - pos) {
                velri_set_errf(err_msg, err_cap, "toy: truncated tokenizer merge right %u", i);
                return VELRI_RC_ERR_INVALID;
            }
            const char *rptr = rlen > 0U ? (const char *)(sec + pos) : "";
            pos += rlen;
            rd->tok_merges[i] = (velri_tok_merge_entry){
                .left = lptr,
                .left_len = llen,
                .right = rptr,
                .right_len = rlen,
                .rank = rank,
            };
        }
    }

    memcpy(rd->tok_eos_ids, th.eos_ids, sizeof(rd->tok_eos_ids));
    rd->tok_src = (velri_tokenizer_source){
        .vocab = rd->tok_vocab,
        .num_vocab = th.num_vocab,
        .merges = rd->tok_merges,
        .num_merges = th.num_merges,
        .has_explicit_merge_ranks = (th.flags & TOY_TOK_FLAG_EXPLICIT_RANKS) != 0U,
        .pretok_mode = (velri_pretok_mode)th.pretok_mode,
        .dec_mode = (velri_dec_mode)th.dec_mode,
        .split_digits_individual = (th.flags & TOY_TOK_FLAG_SPLIT_DIGITS) != 0U,
        .metaspace_repl = th.metaspace_repl_len > 0U ? (const char *)(sec + offsetof(toy_tok_section_header, metaspace_repl)) : nullptr,
        .metaspace_repl_len = th.metaspace_repl_len,
        .add_prefix_space = (th.flags & TOY_TOK_FLAG_ADD_PREFIX_SPACE) != 0U,
        .dec_strip_prefix = (th.flags & TOY_TOK_FLAG_DEC_STRIP_PREFIX) != 0U,
        .byte_fallback = (th.flags & TOY_TOK_FLAG_BYTE_FALLBACK) != 0U,
        .bos_id = th.bos_id,
        .unk_id = th.unk_id,
        .eos_ids = th.num_eos_ids > 0U ? rd->tok_eos_ids : nullptr,
        .num_eos_ids = th.num_eos_ids,
        .chat_template = chat_tmpl,
        .chat_template_len = th.chat_template_len,
    };
    rd->has_tokenizer = true;
    return VELRI_RC_OK;
}

static bool toy_format_aux_name(const char *canonical_weight_name, const char *suffix,
                                char out_name[VELRI_FORMAT_TENSOR_NAME_MAX]) {
    size_t wlen = strlen(canonical_weight_name);
    size_t base_len = toy_has_suffix(canonical_weight_name, ".weight") ? (wlen - 7U) : wlen;
    if (base_len == 0U || base_len > (size_t)INT_MAX) return false;
    int n = snprintf(out_name, VELRI_FORMAT_TENSOR_NAME_MAX, "%.*s%s", (int)base_len,
                     canonical_weight_name, suffix);
    return n > 0 && (size_t)n < (size_t)VELRI_FORMAT_TENSOR_NAME_MAX;
}

static velri_rc toy_open(const char *path, velri_format_reader **out_reader, char *err_msg,
                         size_t err_cap) {
    if (err_msg && err_cap > 0U) err_msg[0] = '\0';
    if (!path || path[0] == '\0' || !out_reader) return VELRI_RC_ERR_INVALID;
    *out_reader = nullptr;
    if (!velri_is_little_endian()) {
        velri_set_errf(err_msg, err_cap, "toy: little-endian host required");
        return VELRI_RC_ERR_UNSUPPORTED;
    }

    char map_err[256] = {0};
    velri_sys_mmap *map = nullptr;
    velri_sys_mmap_status mst = velri_sys_mmap_open_ro(path, &map, map_err, sizeof(map_err));
    if (mst != VELRI_SYS_MMAP_OK) {
        velri_set_errf(err_msg, err_cap, "toy: %s", map_err[0] ? map_err : "mmap failed");
        return (mst == VELRI_SYS_MMAP_ERR_NOMEM) ? VELRI_RC_ERR_NOMEM : VELRI_RC_ERR_IO;
    }

    const uint8_t *base = velri_sys_mmap_data(map);
    size_t file_size = velri_sys_mmap_size(map);
    if (file_size < sizeof(toy_file_header)) {
        velri_sys_mmap_close(map);
        velri_set_errf(err_msg, err_cap, "toy: truncated header");
        return VELRI_RC_ERR_INVALID;
    }

    struct velri_format_reader *rd = (struct velri_format_reader *)calloc(1U, sizeof(*rd));
    if (!rd) {
        velri_sys_mmap_close(map);
        return VELRI_RC_ERR_NOMEM;
    }
    rd->map = map;
    rd->base = base;
    rd->file_size = file_size;
    memcpy(&rd->hdr, base, sizeof(rd->hdr));

    if (!toy_probe(rd->hdr.magic, 4U) || rd->hdr.version != VELRI_TOY_VERSION) {
        velri_set_errf(err_msg, err_cap, "toy: invalid magic or unsupported version %u",
                       rd->hdr.version);
        toy_close(rd);
        return VELRI_RC_ERR_UNSUPPORTED;
    }
    char arch_name[sizeof(rd->hdr.arch_name) + 1U];
    memcpy(arch_name, rd->hdr.arch_name, sizeof(rd->hdr.arch_name));
    arch_name[sizeof(rd->hdr.arch_name)] = '\0';
    if (velri_arch_from_name(arch_name, &rd->arch) != VELRI_RC_OK) {
        velri_set_errf(err_msg, err_cap, "toy: unknown architecture '%s'", arch_name);
        toy_close(rd);
        return VELRI_RC_ERR_UNSUPPORTED;
    }

    velri_rc rc = toy_parse_tokenizer(rd, err_msg, err_cap);
    if (rc != VELRI_RC_OK) {
        toy_close(rd);
        return rc;
    }

    if (rd->hdr.tensor_table_offset > (uint64_t)file_size ||
        rd->hdr.data_offset > (uint64_t)file_size || rd->hdr.num_tensors == 0U) {
        velri_set_errf(err_msg, err_cap, "toy: invalid tensor table offset or count");
        toy_close(rd);
        return VELRI_RC_ERR_INVALID;
    }
    rd->tensors = (toy_tensor_entry *)calloc(rd->hdr.num_tensors, sizeof(*rd->tensors));
    if (!rd->tensors) {
        toy_close(rd);
        return VELRI_RC_ERR_NOMEM;
    }
    rd->num_tensors = rd->hdr.num_tensors;

    size_t pos = (size_t)rd->hdr.tensor_table_offset;
    for (uint32_t i = 0U; i < rd->num_tensors; ++i) {
        toy_tensor_entry *e = &rd->tensors[i];
        uint32_t nlen = 0U, dt = 0U, rank = 0U;
        uint64_t dims64[4] = {0}, rel_off = 0U, bsz = 0U;
        if (!read_bytes_checked(base, file_size, &pos, &nlen, sizeof(nlen)) || nlen == 0U ||
            nlen >= sizeof(e->native_name) ||
            !read_bytes_checked(base, file_size, &pos, e->native_name, nlen) ||
            !read_bytes_checked(base, file_size, &pos, &dt, sizeof(dt)) ||
            !read_bytes_checked(base, file_size, &pos, &rank, sizeof(rank)) ||
            !read_bytes_checked(base, file_size, &pos, dims64, sizeof(dims64)) ||
            !read_bytes_checked(base, file_size, &pos, &rel_off, sizeof(rel_off)) ||
            !read_bytes_checked(base, file_size, &pos, &bsz, sizeof(bsz))) {
            velri_set_errf(err_msg, err_cap, "toy: truncated tensor table entry %u", i);
            toy_close(rd);
            return VELRI_RC_ERR_INVALID;
        }
        e->native_name[nlen] = '\0';
        if (rank == 0U || rank > VELRI_FORMAT_MAX_RANK ||
            rel_off > (uint64_t)file_size - rd->hdr.data_offset ||
            bsz > (uint64_t)file_size - rd->hdr.data_offset - rel_off) {
            velri_set_errf(err_msg, err_cap, "toy: invalid bounds on tensor '%s'", e->native_name);
            toy_close(rd);
            return VELRI_RC_ERR_INVALID;
        }
        rc = toy_map_name_for_arch(rd->arch, e->native_name, e->canonical_name,
                                   sizeof(e->canonical_name));
        if (rc != VELRI_RC_OK) {
            velri_set_errf(err_msg, err_cap, "toy: unmapped foreign tensor name '%s'",
                           e->native_name);
            toy_close(rd);
            return rc;
        }
        e->toy_dtype = (toy_tensor_dtype)dt;
        e->orig_rank = rank;
        for (uint32_t d = 0U; d < rank; ++d) {
            if (dims64[d] == 0U || dims64[d] > (uint64_t)SIZE_MAX) {
                velri_set_errf(err_msg, err_cap, "toy: zero or overflowing dim on '%s'",
                               e->native_name);
                toy_close(rd);
                return VELRI_RC_ERR_INVALID;
            }
            e->orig_dims[d] = (size_t)dims64[d];
        }
        if (bsz > (uint64_t)SIZE_MAX) {
            velri_set_errf(err_msg, err_cap, "toy: byte size overflow on '%s'", e->native_name);
            toy_close(rd);
            return VELRI_RC_ERR_INVALID;
        }
        e->file_offset = rd->hdr.data_offset + rel_off;
        e->raw_bytes = (size_t)bsz;

        velri_format_tensor_desc *td = &e->exposed_desc;
        memset(td, 0, sizeof(*td));
        td->shard_index = 0U;
        td->byte_offset = e->file_offset;
        td->byte_size = e->raw_bytes;

        if (e->toy_dtype == TOY_DTYPE_F32) {
            if ((e->file_offset & (alignof(float) - 1U)) != 0U) {
                velri_set_errf(err_msg, err_cap, "toy: unaligned F32 offset on '%s'",
                               e->native_name);
                toy_close(rd);
                return VELRI_RC_ERR_INVALID;
            }
            size_t elems = 1U;
            for (uint32_t d = 0U; d < rank; ++d) {
                if (elems > SIZE_MAX / e->orig_dims[d]) {
                    velri_set_errf(err_msg, err_cap, "toy: F32 element count overflow on '%s'",
                                   e->native_name);
                    toy_close(rd);
                    return VELRI_RC_ERR_INVALID;
                }
                elems *= e->orig_dims[d];
            }
            if (elems > SIZE_MAX / sizeof(float) || e->raw_bytes != elems * sizeof(float)) {
                velri_set_errf(err_msg, err_cap, "toy: F32 byte size mismatch on '%s'",
                               e->native_name);
                toy_close(rd);
                return VELRI_RC_ERR_INVALID;
            }
            snprintf(td->name, sizeof(td->name), "%s", e->canonical_name);
            td->type = VELRI_TYPE_F32;
            td->raw_dtype = VELRI_FMT_DTYPE_F32;
            td->rank = rank;
            for (uint32_t d = 0U; d < rank; ++d) td->dims[d] = e->orig_dims[d];
        } else if (e->toy_dtype == TOY_DTYPE_Q8_ROW) {
            if (rank != 2U || e->orig_dims[1] > SIZE_MAX - sizeof(float) ||
                e->orig_dims[0] > SIZE_MAX / (sizeof(float) + e->orig_dims[1]) ||
                e->raw_bytes != toy_q8_row_bytes(e->orig_dims[0], e->orig_dims[1])) {
                velri_set_errf(err_msg, err_cap, "toy: Q8_ROW shape/size mismatch on '%s'",
                               e->native_name);
                toy_close(rd);
                return VELRI_RC_ERR_INVALID;
            }
            if (!toy_format_aux_name(e->canonical_name, ".toy_q8", td->name)) {
                toy_close(rd);
                return VELRI_RC_ERR_OVERFLOW;
            }
            td->type = VELRI_TYPE_W8A8;
            td->raw_dtype = VELRI_FMT_DTYPE_U8;
            td->rank = 1U;
            td->dims[0] = e->raw_bytes;
            rd->has_quantized = true;
        } else {
            velri_set_errf(err_msg, err_cap, "toy: unsupported tensor dtype %u on '%s'", dt,
                           e->native_name);
            toy_close(rd);
            return VELRI_RC_ERR_UNSUPPORTED;
        }
    }

    *out_reader = rd;
    return VELRI_RC_OK;
}

static const toy_tensor_entry *toy_find_entry_by_canonical(const velri_format_reader *rd,
                                                           const char *canonical_name) {
    if (!rd || !canonical_name) return nullptr;
    for (uint32_t i = 0U; i < rd->num_tensors; ++i) {
        if (strcmp(rd->tensors[i].canonical_name, canonical_name) == 0) {
            return &rd->tensors[i];
        }
    }
    return nullptr;
}

static velri_rc toy_find_tensor(const velri_format_reader *reader, const char *name,
                                velri_format_tensor_desc *out_desc, const void **out_data) {
    if (!reader || !name || name[0] == '\0') return VELRI_RC_ERR_INVALID;
    const toy_tensor_entry *e = toy_find_entry_by_canonical(reader, name);
    if (!e) {
        /* Also allow looking up exposed format-private `.toy_q8` payload names. */
        for (uint32_t i = 0U; i < reader->num_tensors; ++i) {
            if (strcmp(reader->tensors[i].exposed_desc.name, name) == 0) {
                e = &reader->tensors[i];
                break;
            }
        }
    }
    if (!e) return VELRI_RC_ERR_NOT_FOUND;
    if (out_desc) *out_desc = e->exposed_desc;
    if (out_data) *out_data = reader->base + e->file_offset;
    return VELRI_RC_OK;
}

static uint32_t toy_tensor_count(const velri_format_reader *reader) {
    return reader ? reader->num_tensors : 0U;
}

static velri_rc toy_tensor_at(const velri_format_reader *reader, uint32_t index,
                              velri_format_tensor_desc *out_desc, const void **out_data) {
    if (!reader || index >= reader->num_tensors) return VELRI_RC_ERR_NOT_FOUND;
    if (out_desc) *out_desc = reader->tensors[index].exposed_desc;
    if (out_data) *out_data = reader->base + reader->tensors[index].file_offset;
    return VELRI_RC_OK;
}

static velri_rc toy_read_desc(const velri_format_reader *reader, velri_model_desc *out_desc,
                              char *err_msg, size_t err_cap) {
    if (!reader || !out_desc) return VELRI_RC_ERR_INVALID;
    const toy_file_header *h = &reader->hdr;
    velri_model_desc d;
    memset(&d, 0, sizeof(d));
    d.arch = reader->arch;
    d.vocab_size = h->vocab_size;
    d.max_position_embeddings = h->max_position_embeddings;
    d.hidden_size = h->hidden_size;
    d.num_hidden_layers = h->num_hidden_layers;
    d.num_attention_heads = h->num_attention_heads;
    d.num_key_value_heads = h->num_key_value_heads ? h->num_key_value_heads : h->num_attention_heads;
    d.head_dim = h->head_dim ? h->head_dim
                             : (h->num_attention_heads ? h->hidden_size / h->num_attention_heads : 0U);
    d.intermediate_size = h->intermediate_size;
    d.norm_eps = h->norm_eps;
    d.hidden_act = (velri_activation)h->hidden_act;
    d.tie_word_embeddings = (h->flags & TOY_HDR_FLAG_TIE_EMBEDDINGS) != 0U;
    d.weight_type = VELRI_TYPE_F32;
    d.is_quantized = reader->has_quantized;
    d.qkv_bias = (h->flags & TOY_HDR_FLAG_QKV_BIAS) != 0U;
    d.o_bias = (h->flags & TOY_HDR_FLAG_O_BIAS) != 0U;
    d.mlp_bias = (h->flags & TOY_HDR_FLAG_MLP_BIAS) != 0U;
    d.fused_qkv = (h->flags & TOY_HDR_FLAG_FUSED_QKV) != 0U;

    const velri_arch_ops *arch = velri_arch_find(d.arch);
    if (!arch || !arch->policy) {
        velri_set_errf(err_msg, err_cap, "toy: missing architecture ops");
        return VELRI_RC_ERR_UNSUPPORTED;
    }
    if (arch->policy->has_auto_rope) {
        d.rope_theta = h->rope_theta > 0.0f ? h->rope_theta : 10000.0f;
        d.rotary_dim = d.head_dim;
        d.rope_mode = VELRI_ROTARY_HALF;
    }
    /* Exercise canonical-name `detect_from_tensors` (e.g. detects qk_norm from `blk.0.attn_q_norm`). */
    if (arch->policy->detect_from_tensors) {
        const velri_format_tensor_probe probe = {
            .vt = velri_format_toy_vtable(),
            .reader = reader,
        };
        arch->policy->detect_from_tensors(nullptr, velri_format_has_tensor_cb, &probe, &d);
    }
    *out_desc = d;
    return VELRI_RC_OK;
}

static velri_rc toy_read_metadata(const velri_format_reader *reader,
                                  velri_format_metadata *out_meta) {
    if (!reader || !out_meta) return VELRI_RC_ERR_INVALID;
    memset(out_meta, 0, sizeof(*out_meta));
    if (reader->has_tokenizer) {
        out_meta->tokenizer_source = &reader->tok_src;
        out_meta->chat_template = reader->tok_src.chat_template;
        out_meta->chat_template_len = reader->tok_src.chat_template_len;
    }
    return VELRI_RC_OK;
}

/* ---- Provider-less CUSTOM Op (`toy.q8_row_linear` / `toy.q8_row_gather`) + Pure-MatOp Fallback ---- */

typedef struct {
    uint32_t out_dim;
    uint32_t in_dim;
} toy_q8_op_params;

static_assert(sizeof(toy_q8_op_params) <= VELRI_EXT_OP_PARAMS_MAX, "toy_q8_op_params fits");

static velri_status toy_q8_linear_validate(const velri_resolved_op *op, void *user_data) {
    (void)user_data;
    if (!op || op->raw.attr.custom.params_size != sizeof(toy_q8_op_params) ||
        op->num_inputs != 3U || op->num_outputs != 1U || !op->input_present[0] ||
        !op->input_present[1]) {
        return VELRI_ERR_INVALID;
    }
    toy_q8_op_params p;
    memcpy(&p, op->raw.attr.custom.params, sizeof(p));
    const velri_tensor_view *x = &op->inputs[0];
    const velri_tensor_view *w = &op->inputs[1];
    const velri_tensor_view *y = &op->outputs[0];
    if (x->rank != 2U || x->dtype != VELRI_DTYPE_F32 || x->dims[1] != p.in_dim ||
        w->rank != 1U || w->dtype != VELRI_DTYPE_U8 ||
        w->dims[0] != toy_q8_row_bytes(p.out_dim, p.in_dim) || y->rank != 2U ||
        y->dtype != VELRI_DTYPE_F32 || y->dims[0] != x->dims[0] || y->dims[1] != p.out_dim) {
        return VELRI_ERR_INVALID;
    }
    return VELRI_OK;
}

static velri_status toy_q8_gather_validate(const velri_resolved_op *op, void *user_data) {
    (void)user_data;
    if (!op || op->raw.attr.custom.params_size != sizeof(toy_q8_op_params) ||
        op->num_inputs != 2U || op->num_outputs != 1U || !op->input_present[0] ||
        !op->input_present[1]) {
        return VELRI_ERR_INVALID;
    }
    toy_q8_op_params p;
    memcpy(&p, op->raw.attr.custom.params, sizeof(p));
    const velri_tensor_view *ids = &op->inputs[0];
    const velri_tensor_view *w = &op->inputs[1];
    const velri_tensor_view *y = &op->outputs[0];
    if (ids->rank != 1U || ids->dtype != VELRI_DTYPE_I32 || w->rank != 1U ||
        w->dtype != VELRI_DTYPE_U8 || w->dims[0] != toy_q8_row_bytes(p.out_dim, p.in_dim) ||
        y->rank != 2U || y->dtype != VELRI_DTYPE_F32 || y->dims[0] != ids->dims[0] ||
        y->dims[1] != p.in_dim) {
        return VELRI_ERR_INVALID;
    }
    return VELRI_OK;
}

static const velri_ext_op_desc k_toy_q8_linear_ext_op = {
    .name = VELRI_TOY_LINEAR_EXT_OP_NAME,
    .flags = VELRI_EXT_OP_FLAG_DYNAMIC_SEQ,
    .weight_storage_mask = (1U << 1U),
    .validate_op = toy_q8_linear_validate,
};

static const velri_ext_op_desc k_toy_q8_gather_ext_op = {
    .name = VELRI_TOY_GATHER_EXT_OP_NAME,
    .flags = VELRI_EXT_OP_FLAG_DYNAMIC_SEQ,
    .weight_storage_mask = (1U << 1U),
    .validate_op = toy_q8_gather_validate,
};

typedef struct {
    const velri_format_reader *reader;
    velri_ext_op_id linear_op_id;
    velri_ext_op_id gather_op_id;
    uint64_t linear_provider_mask;
    uint64_t gather_provider_mask;
} toy_builder_state;

static_assert(sizeof(toy_builder_state) <= sizeof(velri_format_builder_ctx),
              "toy_builder_state fits in velri_format_builder_ctx");

static velri_status toy_add_probe_view(velri_graph *g, velri_device_id dev,
                                       velri_storage_kind kind, velri_dtype dt, uint32_t rank,
                                       const size_t *dims, velri_view_id *out_vid) {
    size_t bytes = velri_dtype_bytes(dt);
    for (uint32_t d = 0U; d < rank; ++d) bytes *= dims[d];
    velri_storage_desc sd = {
        .kind = kind, .dtype = dt, .byte_size = bytes, .align = 64U, .device_id = dev,
    };
    velri_storage_id sid = VELRI_INVALID_ID;
    velri_status st = velri_graph_add_storage(g, &sd, &sid);
    if (st != VELRI_OK) return st;
    velri_tensor_view tv;
    st = velri_tensor_view_contiguous(sid, dt, rank, dims, 0U, &tv);
    if (st != VELRI_OK) return st;
    return velri_graph_add_view(g, &tv, out_vid);
}

static velri_status toy_probe_linear_provider(velri_context *vl_ctx, velri_ext_op_id op_id,
                                              velri_device_id dev) {
    velri_graph *g = nullptr;
    velri_status st = velri_graph_create(&g);
    if (st != VELRI_OK) return st;
    const size_t dx[2] = {1U, 16U};
    const size_t dw[1] = {toy_q8_row_bytes(16U, 16U)};
    const size_t dy[2] = {1U, 16U};
    velri_view_id vx, vw, vy;
    st = toy_add_probe_view(g, dev, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, 2U, dx, &vx);
    if (st == VELRI_OK) st = toy_add_probe_view(g, dev, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_U8, 1U, dw, &vw);
    if (st == VELRI_OK) st = toy_add_probe_view(g, dev, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, 2U, dy, &vy);
    if (st == VELRI_OK) {
        velri_op_desc op;
        memset(&op, 0, sizeof(op));
        op.kind = VELRI_OP_CUSTOM;
        op.dynamic_seq = true;
        op.num_inputs = 3U;
        op.num_outputs = 1U;
        for (uint32_t i = 0U; i < VELRI_OP_MAX_INPUTS; ++i) op.inputs[i] = VELRI_INVALID_ID;
        op.inputs[0] = vx;
        op.inputs[1] = vw;
        op.outputs[0] = vy;
        const toy_q8_op_params p = {.out_dim = 16U, .in_dim = 16U};
        op.attr.custom.ext_op_id = op_id;
        op.attr.custom.params_size = (uint32_t)sizeof(p);
        memcpy(op.attr.custom.params, &p, sizeof(p));
        st = velri_graph_add_op(g, &op, dev, nullptr);
        if (st == VELRI_OK) st = velri_format_device_supports_graph(vl_ctx, g);
    }
    velri_graph_destroy(g);
    return st;
}

static velri_status toy_probe_gather_provider(velri_context *vl_ctx, velri_ext_op_id op_id,
                                              velri_device_id dev) {
    velri_graph *g = nullptr;
    velri_status st = velri_graph_create(&g);
    if (st != VELRI_OK) return st;
    const size_t dids[1] = {1U};
    const size_t dw[1] = {toy_q8_row_bytes(16U, 16U)};
    const size_t dy[2] = {1U, 16U};
    velri_view_id vids, vw, vy;
    st = toy_add_probe_view(g, dev, VELRI_STORAGE_INPUT, VELRI_DTYPE_I32, 1U, dids, &vids);
    if (st == VELRI_OK) st = toy_add_probe_view(g, dev, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_U8, 1U, dw, &vw);
    if (st == VELRI_OK) st = toy_add_probe_view(g, dev, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, 2U, dy, &vy);
    if (st == VELRI_OK) {
        velri_op_desc op;
        memset(&op, 0, sizeof(op));
        op.kind = VELRI_OP_CUSTOM;
        op.dynamic_seq = true;
        op.num_inputs = 2U;
        op.num_outputs = 1U;
        for (uint32_t i = 0U; i < VELRI_OP_MAX_INPUTS; ++i) op.inputs[i] = VELRI_INVALID_ID;
        op.inputs[0] = vids;
        op.inputs[1] = vw;
        op.outputs[0] = vy;
        const toy_q8_op_params p = {.out_dim = 16U, .in_dim = 16U};
        op.attr.custom.ext_op_id = op_id;
        op.attr.custom.params_size = (uint32_t)sizeof(p);
        memcpy(op.attr.custom.params, &p, sizeof(p));
        st = velri_graph_add_op(g, &op, dev, nullptr);
        if (st == VELRI_OK) st = velri_format_device_supports_graph(vl_ctx, g);
    }
    velri_graph_destroy(g);
    return st;
}

static velri_tensor toy_weight_or_shared(velri_builder *b, const char *name, velri_dtype dtype,
                                         uint32_t rank, const size_t *dims, bool allow_shared) {
    return (velri_b_has_manifest(b) && allow_shared)
               ? velri_b_weight_shared(b, name, dtype, rank, dims)
               : velri_b_weight(b, name, dtype, rank, dims);
}

static bool toy_custom_linear_cb(velri_builder *b, const char *logical_weight_name,
                                 const char *bias_name_or_null, velri_tensor x_f32,
                                 velri_tensor out_or_none, size_t out_dim, bool is_tied,
                                 void *user, velri_tensor *out_result) {
    if (!user || !logical_weight_name || !out_result) return false;
    toy_builder_state st;
    memcpy(&st, user, sizeof(st));
    const toy_tensor_entry *ent = toy_find_entry_by_canonical(st.reader, logical_weight_name);
    if (!ent || ent->toy_dtype != TOY_DTYPE_Q8_ROW) return false;

    if (!x_f32.valid || x_f32.rank != 2U || x_f32.dtype != VELRI_DTYPE_F32 ||
        ent->orig_dims[0] != out_dim || ent->orig_dims[1] != x_f32.dims[1]) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return true;
    }

    velri_device_id compute_dev = 0U;
    if (velri_b_resolve_devices(b, nullptr, &compute_dev) != VELRI_OK) return true;
    bool use_provider = (compute_dev < 64U) &&
                        ((st.linear_provider_mask & (UINT64_C(1) << compute_dev)) != 0U);

    velri_tensor w_bias = VELRI_TENSOR_NONE;
    if (bias_name_or_null) {
        const size_t bdims[1] = {out_dim};
        w_bias = velri_b_weight(b, bias_name_or_null, VELRI_DTYPE_F32, 1U, bdims);
        if (velri_b_status(b) != VELRI_OK) return true;
    }

    if (!use_provider) {
        /* F4 pure-MatOp fallback: declare dequantized F32 weight + standard VELRI_OP_LINEAR. */
        char deq_name[VELRI_FORMAT_TENSOR_NAME_MAX];
        if (!toy_format_aux_name(logical_weight_name, ".toy_deq", deq_name)) {
            velri_b_set_error(b, VELRI_ERR_OVERFLOW);
            return true;
        }
        const size_t dims[2] = {out_dim, x_f32.dims[1]};
        velri_tensor w_deq =
            toy_weight_or_shared(b, deq_name, VELRI_DTYPE_F32, 2U, dims, is_tied);
        if (velri_b_status(b) != VELRI_OK) return true;
        *out_result = out_or_none.valid ? velri_b_linear_into(b, x_f32, w_deq, w_bias, out_or_none)
                                        : velri_b_linear(b, x_f32, w_deq, w_bias);
        return true;
    }

    /* Native CUSTOM op path (unreachable without a registered provider; kept for contract symmetry). */
    const size_t qdims[1] = {ent->raw_bytes};
    velri_tensor w_q =
        toy_weight_or_shared(b, ent->exposed_desc.name, VELRI_DTYPE_U8, 1U, qdims, is_tied);
    velri_tensor out = out_or_none;
    if (!out.valid) {
        const size_t odims[2] = {x_f32.dims[0], out_dim};
        out = velri_b_scratch(b, VELRI_DTYPE_F32, 2U, odims);
    }
    if (velri_b_status(b) != VELRI_OK || !out.valid) return true;
    velri_tensor inputs[3] = {x_f32, w_q, w_bias};
    const toy_q8_op_params p = {.out_dim = (uint32_t)out_dim, .in_dim = (uint32_t)x_f32.dims[1]};
    *out_result = velri_b_custom_op(b, st.linear_op_id, inputs, 3U, out, &p, (uint32_t)sizeof(p),
                                    x_f32.is_seq_dynamic);
    return true;
}

static bool toy_custom_gather_cb(velri_builder *b, const char *logical_weight_name,
                                 velri_tensor ids, size_t max_seq_len, size_t vocab_size,
                                 size_t dim, void *user, velri_tensor *out_result) {
    if (!user || !logical_weight_name || !out_result || !ids.valid) return false;
    toy_builder_state st;
    memcpy(&st, user, sizeof(st));
    const toy_tensor_entry *ent = toy_find_entry_by_canonical(st.reader, logical_weight_name);
    if (!ent || ent->toy_dtype != TOY_DTYPE_Q8_ROW) return false;

    if (ids.rank != 1U || ids.dtype != VELRI_DTYPE_I32 || ent->orig_dims[0] != vocab_size ||
        ent->orig_dims[1] != dim) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return true;
    }

    velri_device_id compute_dev = 0U;
    if (velri_b_resolve_devices(b, nullptr, &compute_dev) != VELRI_OK) return true;
    bool use_provider = (compute_dev < 64U) &&
                        ((st.gather_provider_mask & (UINT64_C(1) << compute_dev)) != 0U);

    if (!use_provider) {
        /* F4 pure-MatOp fallback: declare dequantized F32 table + standard VELRI_OP_GATHER. */
        char deq_name[VELRI_FORMAT_TENSOR_NAME_MAX];
        if (!toy_format_aux_name(logical_weight_name, ".toy_deq", deq_name)) {
            velri_b_set_error(b, VELRI_ERR_OVERFLOW);
            return true;
        }
        const size_t dims[2] = {vocab_size, dim};
        velri_tensor w_deq = toy_weight_or_shared(b, deq_name, VELRI_DTYPE_F32, 2U, dims, true);
        if (velri_b_status(b) != VELRI_OK) return true;
        *out_result = velri_b_embedding(b, w_deq, ids, 0U, max_seq_len);
        return true;
    }

    const size_t qdims[1] = {ent->raw_bytes};
    velri_tensor w_q =
        toy_weight_or_shared(b, ent->exposed_desc.name, VELRI_DTYPE_U8, 1U, qdims, true);
    const size_t odims[2] = {max_seq_len, dim};
    velri_tensor out = velri_b_scratch(b, VELRI_DTYPE_F32, 2U, odims);
    if (velri_b_status(b) != VELRI_OK || !out.valid) return true;
    velri_tensor inputs[2] = {ids, w_q};
    const toy_q8_op_params p = {.out_dim = (uint32_t)vocab_size, .in_dim = (uint32_t)dim};
    *out_result =
        velri_b_custom_op(b, st.gather_op_id, inputs, 2U, out, &p, (uint32_t)sizeof(p), true);
    return true;
}

static velri_rc toy_attach_builder(const velri_format_reader *reader, velri_context *vl_ctx,
                                   velri_builder *b, const velri_format_attach_opts *opts,
                                   velri_format_builder_ctx *bctx) {
    if (!reader || !vl_ctx || !b || !bctx) return VELRI_RC_ERR_INVALID;
    if (!reader->has_quantized) return VELRI_RC_OK;

    /* Register custom ops with ZERO execution providers so every backend uses the F4 fallback. */
    velri_ext_op_id lin_id = VELRI_EXT_OP_INVALID_ID;
    velri_ext_op_id gat_id = VELRI_EXT_OP_INVALID_ID;
    velri_status reg_st = velri_context_register_ext_op(vl_ctx, &k_toy_q8_linear_ext_op, &lin_id);
    if (reg_st == VELRI_OK) {
        reg_st = velri_context_register_ext_op(vl_ctx, &k_toy_q8_gather_ext_op, &gat_id);
    }
    if (reg_st != VELRI_OK) {
        return velri_format_rc_from_status(reg_st);
    }

    const uint64_t disabled_mask = opts ? opts->disabled_provider_mask : 0U;
    uint64_t lin_mask = 0U;
    uint64_t gat_mask = 0U;
    uint32_t ndev = velri_context_device_count(vl_ctx);
    if (ndev > 64U) ndev = 64U;
    for (uint32_t d = 0U; d < ndev; ++d) {
        if ((disabled_mask & (UINT64_C(1) << d)) != 0U) continue;
        velri_status pst = toy_probe_linear_provider(vl_ctx, lin_id, d);
        if (pst == VELRI_OK) {
            lin_mask |= (UINT64_C(1) << d);
        } else if (pst != VELRI_ERR_UNSUPPORTED) {
            return velri_format_rc_from_status(pst);
        }
        pst = toy_probe_gather_provider(vl_ctx, gat_id, d);
        if (pst == VELRI_OK) {
            gat_mask |= (UINT64_C(1) << d);
        } else if (pst != VELRI_ERR_UNSUPPORTED) {
            return velri_format_rc_from_status(pst);
        }
    }

    toy_builder_state st = {
        .reader = reader,
        .linear_op_id = lin_id,
        .gather_op_id = gat_id,
        .linear_provider_mask = lin_mask,
        .gather_provider_mask = gat_mask,
    };
    memcpy(bctx->storage, &st, sizeof(st));
    velri_b_set_custom_linear(b, toy_custom_linear_cb, bctx->storage);
    velri_b_set_custom_gather(b, toy_custom_gather_cb, bctx->storage);
    return VELRI_RC_OK;
}

static velri_rc toy_materialize_weight(const velri_format_reader *reader, const char *name,
                                       velri_dtype dst_dtype, uint32_t rank, const size_t *dims,
                                       void *dst, size_t dst_bytes) {
    if (!reader || !name || !dims || !dst) return VELRI_RC_ERR_INVALID;
    if (!toy_has_suffix(name, ".toy_deq")) return VELRI_RC_ERR_NOT_FOUND;

    size_t nlen = strlen(name);
    size_t base_len = nlen - 8U; /* strip ".toy_deq" */
    if (base_len == 0U || base_len > (size_t)INT_MAX) return VELRI_RC_ERR_NOT_FOUND;
    char canonical_name[VELRI_FORMAT_TENSOR_NAME_MAX];
    int n = snprintf(canonical_name, sizeof(canonical_name), "%.*s.weight", (int)base_len, name);
    if (n <= 0 || (size_t)n >= sizeof(canonical_name)) return VELRI_RC_ERR_OVERFLOW;

    const toy_tensor_entry *ent = toy_find_entry_by_canonical(reader, canonical_name);
    if (!ent || ent->toy_dtype != TOY_DTYPE_Q8_ROW) return VELRI_RC_ERR_NOT_FOUND;
    if (dst_dtype != VELRI_DTYPE_F32 || rank != 2U || dims[0] != ent->orig_dims[0] ||
        dims[1] != ent->orig_dims[1] ||
        dst_bytes != dims[0] * dims[1] * sizeof(float)) {
        return VELRI_RC_ERR_INVALID;
    }

    const size_t rows = dims[0];
    const size_t cols = dims[1];
    const size_t row_stride = toy_q8_row_stride(cols);
    const uint8_t *src = reader->base + ent->file_offset;
    float *out = (float *)dst;
    for (size_t r = 0U; r < rows; ++r) {
        const uint8_t *rp = src + r * row_stride;
        float scale = 0.0f;
        memcpy(&scale, rp, sizeof(scale));
        const int8_t *q = (const int8_t *)(rp + sizeof(scale));
        float *dst_row = out + r * cols;
        for (size_t c = 0U; c < cols; ++c) {
            dst_row[c] = scale * (float)q[c];
        }
    }
    return VELRI_RC_OK;
}

const velri_format_vtable *velri_format_toy_vtable(void) {
    static const velri_format_vtable k_toy = {
        .name = "toy",
        .probe = toy_probe,
        .open = toy_open,
        .read_desc = toy_read_desc,
        .find_tensor = toy_find_tensor,
        .close = toy_close,
        .canonical_name = toy_canonical_name,
        .tensor_count = toy_tensor_count,
        .tensor_at = toy_tensor_at,
        .read_metadata = toy_read_metadata,
        .attach_builder = toy_attach_builder,
        .materialize_weight = toy_materialize_weight,
    };
    return &k_toy;
}
