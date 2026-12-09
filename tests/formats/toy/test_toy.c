#if !defined(_WIN32)
#define _POSIX_C_SOURCE 200809L
#endif

#include "toy_format.h"
#include "velri/velri.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#include <direct.h>
#else
#include <sys/stat.h>
#include <unistd.h>
#endif

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                      \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)

#define CHECK_RC(rc, msg)                                                                          \
    do {                                                                                           \
        velri_rc _r = (rc);                                                                        \
        if (_r != VELRI_RC_OK) {                                                                   \
            fprintf(stderr, "FAIL [%s:%d]: %s (rc=%d: %s)\n", __FILE__, __LINE__, (msg), (int)_r,  \
                    velri_rc_str(_r));                                                             \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)

static void fill_det_f32(float *dst, size_t n, uint32_t seed, float scale) {
    uint32_t s = seed ? seed : 1U;
    for (size_t i = 0U; i < n; ++i) {
        s = s * 1664525U + 1013904223U;
        dst[i] = ((float)(int32_t)(s >> 16U) / 32768.0f - 1.0f) * scale;
    }
}

/* Quantize [rows, cols] F32 to TOY_DTYPE_Q8_ROW and optionally output dequantized F32. */
static uint8_t *quantize_q8_row(const float *src, size_t rows, size_t cols, float *out_deq) {
    const size_t stride = toy_q8_row_stride(cols);
    uint8_t *buf = (uint8_t *)malloc(rows * stride);
    CHECK(buf != nullptr, "malloc q8_row");
    for (size_t r = 0U; r < rows; ++r) {
        const float *sr = src + r * cols;
        float amax = 0.0f;
        for (size_t c = 0U; c < cols; ++c) {
            float a = fabsf(sr[c]);
            if (a > amax) amax = a;
        }
        float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
        float inv = 1.0f / scale;
        uint8_t *dst = buf + r * stride;
        memcpy(dst, &scale, sizeof(scale));
        int8_t *q = (int8_t *)(dst + sizeof(scale));
        for (size_t c = 0U; c < cols; ++c) {
            float scaled = sr[c] * inv;
            int32_t qi = (int32_t)lrintf(scaled);
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            q[c] = (int8_t)qi;
            if (out_deq) out_deq[r * cols + c] = scale * (float)q[c];
        }
    }
    return buf;
}

/* ---- Minimal HuggingFace Safetensors (EXL3) Reference Directory Writer ---- */

typedef struct {
    char name[128];
    const char *dtype_str;
    uint32_t rank;
    size_t dims[4];
    const void *data;
    size_t byte_size;
} ref_st_tensor;

static void write_u64_le(uint8_t *p, uint64_t v) {
    for (unsigned i = 0U; i < 8U; ++i) p[i] = (uint8_t)((v >> (i * 8U)) & 0xFFU);
}

static void write_small_text(const char *path, const char *txt) {
    FILE *f = fopen(path, "wb");
    CHECK(f != nullptr, "open ref text file");
    size_t len = strlen(txt);
    CHECK(fwrite(txt, 1U, len, f) == len, "write ref text file");
    CHECK(fclose(f) == 0, "close ref text file");
}

static void write_hf_ref_dir(const char *dir_path, const char *config_json, const char *tok_json,
                             const char *gen_cfg_json, const char *chat_tmpl,
                             const ref_st_tensor *ts, size_t n) {
#if defined(_WIN32)
    (void)_mkdir(dir_path);
#else
    (void)mkdir(dir_path, 0755);
#endif
    char p[640];
    snprintf(p, sizeof(p), "%s/config.json", dir_path);
    write_small_text(p, config_json);
    snprintf(p, sizeof(p), "%s/tokenizer.json", dir_path);
    write_small_text(p, tok_json);
    snprintf(p, sizeof(p), "%s/generation_config.json", dir_path);
    write_small_text(p, gen_cfg_json);
    snprintf(p, sizeof(p), "%s/chat_template.jinja", dir_path);
    write_small_text(p, chat_tmpl);

    size_t cap = 65536U;
    char *json = (char *)malloc(cap);
    CHECK(json != nullptr, "json");
    size_t pos = 0U;
    json[pos++] = '{';
    uint64_t rel = 0U;
    for (size_t i = 0U; i < n; ++i) {
        rel = (rel + 15ULL) & ~15ULL;
        uint64_t end = rel + (uint64_t)ts[i].byte_size;
        pos += (size_t)snprintf(json + pos, cap - pos, "%s\"%s\":{\"dtype\":\"%s\",\"shape\":[",
                                i ? "," : "", ts[i].name, ts[i].dtype_str);
        for (uint32_t d = 0U; d < ts[i].rank; ++d) {
            pos += (size_t)snprintf(json + pos, cap - pos, "%s%zu", d ? "," : "", ts[i].dims[d]);
        }
        pos += (size_t)snprintf(json + pos, cap - pos, "],\"data_offsets\":[%llu,%llu]}",
                                (unsigned long long)rel, (unsigned long long)end);
        rel = end;
    }
    json[pos++] = '}';
    while (((8U + pos) & 15U) != 0U) json[pos++] = ' ';
    CHECK(pos < cap, "st hdr fits");

    snprintf(p, sizeof(p), "%s/model.safetensors", dir_path);
    FILE *f = fopen(p, "wb");
    CHECK(f != nullptr, "open model.safetensors");
    uint8_t hlen[8];
    write_u64_le(hlen, (uint64_t)pos);
    CHECK(fwrite(hlen, 1U, 8U, f) == 8U && fwrite(json, 1U, pos, f) == pos, "write st hdr");
    uint64_t cur = 0U;
    uint8_t zeros[16] = {0};
    for (size_t i = 0U; i < n; ++i) {
        uint64_t al = (cur + 15ULL) & ~15ULL;
        if (al > cur) {
            CHECK(fwrite(zeros, 1U, (size_t)(al - cur), f) == (size_t)(al - cur), "pad");
            cur = al;
        }
        CHECK(fwrite(ts[i].data, 1U, ts[i].byte_size, f) == ts[i].byte_size, "payload");
        cur += (uint64_t)ts[i].byte_size;
    }
    CHECK(fclose(f) == 0, "close model.safetensors");
    free(json);
}

static void remove_hf_ref_dir(const char *dir_path) {
    char p[640];
    static const char *const k_files[] = {"config.json", "tokenizer.json", "generation_config.json",
                                          "chat_template.jinja", "model.safetensors"};
    for (size_t i = 0U; i < sizeof(k_files) / sizeof(k_files[0]); ++i) {
        snprintf(p, sizeof(p), "%s/%s", dir_path, k_files[i]);
        remove(p);
    }
#if defined(_WIN32)
    (void)_rmdir(dir_path);
#else
    (void)rmdir(dir_path);
#endif
}

/* ---- Minimal Binary `.toy` Writer (Zero JSON) ---- */

typedef struct {
    char native_name[128];
    toy_tensor_dtype dtype;
    uint32_t rank;
    size_t dims[4];
    const void *data;
    size_t byte_size;
} toy_write_tensor;

static void write_toy_file(const char *path, const toy_file_header *hdr_in,
                           const velri_tokenizer_source *tok_src, const toy_write_tensor *ts,
                           size_t n) {
    FILE *f = fopen(path, "wb");
    CHECK(f != nullptr, "open toy for write");
    toy_file_header hdr = *hdr_in;
    hdr.magic[0] = VELRI_TOY_MAGIC_0;
    hdr.magic[1] = VELRI_TOY_MAGIC_1;
    hdr.magic[2] = VELRI_TOY_MAGIC_2;
    hdr.magic[3] = VELRI_TOY_MAGIC_3;
    hdr.version = VELRI_TOY_VERSION;
    hdr.num_tensors = (uint32_t)n;
    CHECK(fwrite(&hdr, 1U, sizeof(hdr), f) == sizeof(hdr), "write hdr placeholder");

    /* 1. Binary typed tokenizer section (zero JSON). */
    if (tok_src) {
        hdr.tok_offset = (uint64_t)ftell(f);
        toy_tok_section_header th;
        memset(&th, 0, sizeof(th));
        th.num_vocab = (uint32_t)tok_src->num_vocab;
        th.num_merges = (uint32_t)tok_src->num_merges;
        th.pretok_mode = (uint32_t)tok_src->pretok_mode;
        th.dec_mode = (uint32_t)tok_src->dec_mode;
        th.flags = (tok_src->has_explicit_merge_ranks ? TOY_TOK_FLAG_EXPLICIT_RANKS : 0U) |
                   (tok_src->split_digits_individual ? TOY_TOK_FLAG_SPLIT_DIGITS : 0U) |
                   (tok_src->add_prefix_space ? TOY_TOK_FLAG_ADD_PREFIX_SPACE : 0U) |
                   (tok_src->dec_strip_prefix ? TOY_TOK_FLAG_DEC_STRIP_PREFIX : 0U) |
                   (tok_src->byte_fallback ? TOY_TOK_FLAG_BYTE_FALLBACK : 0U);
        th.bos_id = tok_src->bos_id;
        th.unk_id = tok_src->unk_id;
        th.num_eos_ids = tok_src->num_eos_ids;
        for (uint32_t i = 0U; i < tok_src->num_eos_ids; ++i) th.eos_ids[i] = tok_src->eos_ids[i];
        if (tok_src->metaspace_repl && tok_src->metaspace_repl_len > 0U) {
            th.metaspace_repl_len = (uint32_t)tok_src->metaspace_repl_len;
            memcpy(th.metaspace_repl, tok_src->metaspace_repl, tok_src->metaspace_repl_len);
        }
        th.chat_template_len = (uint32_t)tok_src->chat_template_len;
        CHECK(fwrite(&th, 1U, sizeof(th), f) == sizeof(th), "write tok hdr");
        if (th.chat_template_len > 0U) {
            CHECK(fwrite(tok_src->chat_template, 1U, th.chat_template_len, f) ==
                      th.chat_template_len,
                  "write chat_template");
        }
        for (size_t i = 0U; i < tok_src->num_vocab; ++i) {
            const velri_tok_vocab_entry *v = &tok_src->vocab[i];
            uint32_t tlen = (uint32_t)v->len;
            CHECK(fwrite(&v->id, 1U, sizeof(v->id), f) == sizeof(v->id) &&
                      fwrite(&v->flags, 1U, sizeof(v->flags), f) == sizeof(v->flags) &&
                      fwrite(&tlen, 1U, sizeof(tlen), f) == sizeof(tlen),
                  "write vocab entry");
            if (tlen > 0U) CHECK(fwrite(v->text, 1U, tlen, f) == tlen, "write vocab text");
        }
        for (size_t i = 0U; i < tok_src->num_merges; ++i) {
            const velri_tok_merge_entry *m = &tok_src->merges[i];
            uint32_t llen = (uint32_t)m->left_len;
            uint32_t rlen = (uint32_t)m->right_len;
            CHECK(fwrite(&m->rank, 1U, sizeof(m->rank), f) == sizeof(m->rank) &&
                      fwrite(&llen, 1U, sizeof(llen), f) == sizeof(llen),
                  "write merge left hdr");
            if (llen > 0U) CHECK(fwrite(m->left, 1U, llen, f) == llen, "write merge left");
            CHECK(fwrite(&rlen, 1U, sizeof(rlen), f) == sizeof(rlen), "write merge right hdr");
            if (rlen > 0U) CHECK(fwrite(m->right, 1U, rlen, f) == rlen, "write merge right");
        }
        hdr.tok_bytes = (uint64_t)ftell(f) - hdr.tok_offset;
    }

    /* 2. Tensor directory (pre-compute 64B-aligned relative data offsets). */
    uint64_t *rel_offs = (uint64_t *)calloc(n ? n : 1U, sizeof(uint64_t));
    CHECK(rel_offs != nullptr, "rel_offs");
    uint64_t rel = 0U;
    for (size_t i = 0U; i < n; ++i) {
        rel = (rel + 63ULL) & ~63ULL;
        rel_offs[i] = rel;
        rel += ts[i].byte_size;
    }

    hdr.tensor_table_offset = (uint64_t)ftell(f);
    for (size_t i = 0U; i < n; ++i) {
        uint32_t nlen = (uint32_t)strlen(ts[i].native_name);
        uint32_t dt = (uint32_t)ts[i].dtype;
        uint32_t rk = ts[i].rank;
        uint64_t dims64[4] = {0};
        for (uint32_t d = 0U; d < rk; ++d) dims64[d] = (uint64_t)ts[i].dims[d];
        uint64_t bsz = (uint64_t)ts[i].byte_size;
        CHECK(fwrite(&nlen, 1U, sizeof(nlen), f) == sizeof(nlen) &&
                  fwrite(ts[i].native_name, 1U, nlen, f) == nlen &&
                  fwrite(&dt, 1U, sizeof(dt), f) == sizeof(dt) &&
                  fwrite(&rk, 1U, sizeof(rk), f) == sizeof(rk) &&
                  fwrite(dims64, 1U, sizeof(dims64), f) == sizeof(dims64) &&
                  fwrite(&rel_offs[i], 1U, sizeof(rel_offs[i]), f) == sizeof(rel_offs[i]) &&
                  fwrite(&bsz, 1U, sizeof(bsz), f) == sizeof(bsz),
              "write tensor dir entry");
    }

    /* 3. 64-byte aligned tensor payload area. */
    uint8_t zeros[64] = {0};
    uint64_t cur = (uint64_t)ftell(f);
    uint64_t data_off = (cur + 63ULL) & ~63ULL;
    if (data_off > cur) {
        CHECK(fwrite(zeros, 1U, (size_t)(data_off - cur), f) == (size_t)(data_off - cur), "align");
    }
    hdr.data_offset = data_off;
    uint64_t written = 0U;
    for (size_t i = 0U; i < n; ++i) {
        if (rel_offs[i] > written) {
            size_t pad = (size_t)(rel_offs[i] - written);
            CHECK(fwrite(zeros, 1U, pad, f) == pad, "pad tensor");
            written += pad;
        }
        CHECK(fwrite(ts[i].data, 1U, ts[i].byte_size, f) == ts[i].byte_size, "write tensor data");
        written += ts[i].byte_size;
    }

    CHECK(fseek(f, 0, SEEK_SET) == 0, "seek 0");
    CHECK(fwrite(&hdr, 1U, sizeof(hdr), f) == sizeof(hdr), "write final toy hdr");
    CHECK(fclose(f) == 0, "close toy");
    free(rel_offs);
}

/* ---- Shared Mini Tokenizer Definition (Typed Source vs Equivalent HF JSON) ---- */

static const velri_tok_vocab_entry k_toy_vocab[] = {
    {0, "h", 1U, 0U},
    {1, "e", 1U, 0U},
    {2, "l", 1U, 0U},
    {3, "o", 1U, 0U},
    {4, "he", 2U, 0U},
    {5, "hel", 3U, 0U},
    {6, "hell", 4U, 0U},
    {7, "hello", 5U, 0U},
    {8, "\xC4\xA0", 2U, 0U},
    {9, "w", 1U, 0U},
    {10, "r", 1U, 0U},
    {11, "d", 1U, 0U},
    {12, "wo", 2U, 0U},
    {13, "wor", 3U, 0U},
    {14, "worl", 4U, 0U},
    {15, "world", 5U, 0U},
    {16, "\xC4\xA0world", 7U, 0U},
    {17, "!", 1U, 0U},
    {18, "<|begin_of_text|>", 17U, VELRI_TOK_FLAG_ADDED | VELRI_TOK_FLAG_SPECIAL},
    {19, "<|endoftext|>", 13U, VELRI_TOK_FLAG_ADDED | VELRI_TOK_FLAG_SPECIAL},
};

static const velri_tok_merge_entry k_toy_merges[] = {
    {"h", 1U, "e", 1U, 0U},         {"he", 2U, "l", 1U, 1U},      {"hel", 3U, "l", 1U, 2U},
    {"hell", 4U, "o", 1U, 3U},      {"w", 1U, "o", 1U, 4U},       {"wo", 2U, "r", 1U, 5U},
    {"wor", 3U, "l", 1U, 6U},       {"worl", 4U, "d", 1U, 7U},    {"\xC4\xA0", 2U, "world", 5U, 8U},
};

static const int32_t k_toy_eos[2] = {19, 17};
static const char k_toy_chat_tmpl[] = "<|user|>\n{{msg}}";

static const char k_ref_tok_json[] =
    "{"
    "\"model\":{\"type\":\"BPE\","
    "\"vocab\":{\"h\":0,\"e\":1,\"l\":2,\"o\":3,\"he\":4,\"hel\":5,\"hell\":6,\"hello\":7,"
    "\"\\u0120\":8,\"w\":9,\"r\":10,\"d\":11,\"wo\":12,\"wor\":13,\"worl\":14,\"world\":15,"
    "\"\\u0120world\":16,\"!\":17,\"<|begin_of_text|>\":18,\"<|endoftext|>\":19},"
    "\"merges\":[\"h e\",\"he l\",\"hel l\",\"hell o\",\"w o\",\"wo r\",\"wor l\",\"worl d\","
    "\"\\u0120 world\"]},"
    "\"added_tokens\":["
    "{\"id\":18,\"content\":\"<|begin_of_text|>\",\"special\":true},"
    "{\"id\":19,\"content\":\"<|endoftext|>\",\"special\":true}],"
    "\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":["
    "{\"type\":\"Split\",\"pattern\":{\"Regex\":\"\\\\p{N}{1,3}\"}},"
    "{\"type\":\"ByteLevel\",\"add_prefix_space\":false}]},"
    "\"decoder\":{\"type\":\"ByteLevel\"}}";
static const char k_ref_gen_cfg_json[] = "{\"bos_token_id\":18,\"eos_token_id\":[19,17]}";

static velri_tokenizer_source make_toy_tok_source(void) {
    return (velri_tokenizer_source){
        .vocab = k_toy_vocab,
        .num_vocab = sizeof(k_toy_vocab) / sizeof(k_toy_vocab[0]),
        .merges = k_toy_merges,
        .num_merges = sizeof(k_toy_merges) / sizeof(k_toy_merges[0]),
        .has_explicit_merge_ranks = true,
        .pretok_mode = VELRI_PRETOK_LLAMA3,
        .dec_mode = VELRI_DEC_BYTELEVEL,
        .bos_id = 18,
        .unk_id = -1,
        .eos_ids = k_toy_eos,
        .num_eos_ids = 2U,
        .chat_template = k_toy_chat_tmpl,
        .chat_template_len = sizeof(k_toy_chat_tmpl) - 1U,
    };
}

typedef struct {
    void **ptrs;
    size_t count;
} ptr_bag;

static void *bag_add(ptr_bag *bag, void *p) {
    CHECK(p != nullptr, "bag_add non-null");
    bag->ptrs = (void **)realloc(bag->ptrs, (bag->count + 1U) * sizeof(void *));
    CHECK(bag->ptrs != nullptr, "realloc ptr_bag");
    bag->ptrs[bag->count++] = p;
    return p;
}

static void bag_free(ptr_bag *bag) {
    for (size_t i = 0U; i < bag->count; ++i) free(bag->ptrs[i]);
    free(bag->ptrs);
    memset(bag, 0, sizeof(*bag));
}

static void compare_models_on_all_devices(velri_ctx *ctx, velri_model *toy_m, velri_model *vtq_m,
                                          const int32_t *prompt, uint32_t prompt_len,
                                          uint32_t vocab_size, const char *label) {
    uint32_t ndev = velri_ctx_device_count(ctx);
    CHECK(ndev >= 1U, "at least one backend device");
    const velri_sampling_params greedy = {.temperature = 0.0f};
    uint32_t vram_idx = 0U;

    for (uint32_t d = 0U; d < ndev; ++d) {
        velri_device_info di;
        CHECK_RC(velri_ctx_device_info(ctx, d, &di), "device info");
        char placement[256];
        if (di.is_host_memory) {
            snprintf(placement, sizeof(placement),
                     "{\"model\":{\"store\":\"ram:0\",\"compute\":\"%s:%u\"}}", di.backend_name,
                     di.local_index);
        } else {
            snprintf(placement, sizeof(placement),
                     "{\"model\":{\"store\":\"vram:%u\",\"compute\":\"%s:%u\"}}", vram_idx++,
                     di.backend_name, di.local_index);
        }
        velri_program_options popts = {
            .placement_json = placement,
            .placement_json_len = strlen(placement),
            .max_ctx = 24U,
            .prefill_chunk_size = 8U,
        };

        /* Verify dry-run succeeds on toy format before allocating device memory. */
        velri_program_options dry_opts = popts;
        dry_opts.dry_run = true;
        velri_program *dry_p = nullptr;
        CHECK_RC(velri_program_prepare(ctx, toy_m, &dry_opts, &dry_p), "toy dry-run prepare");
        CHECK_RC(velri_program_destroy(dry_p), "destroy toy dry-run");

        velri_program *tp = nullptr, *vp = nullptr;
        CHECK_RC(velri_program_prepare(ctx, toy_m, &popts, &tp), "prepare toy program");
        CHECK_RC(velri_program_prepare(ctx, vtq_m, &popts, &vp), "prepare vtq program");

        velri_session *ts = nullptr, *vs = nullptr;
        CHECK_RC(velri_session_create(tp, nullptr, &ts), "create toy session");
        CHECK_RC(velri_session_create(vp, nullptr, &vs), "create vtq session");

        velri_step_result tres = {0}, vres = {0};
        CHECK_RC(velri_session_step(ts, prompt, prompt_len, &greedy, nullptr, &tres), "toy prefill");
        CHECK_RC(velri_session_step(vs, prompt, prompt_len, &greedy, nullptr, &vres), "vtq prefill");
        CHECK(tres.last_step_allocs == 0U, "toy prefill 0 hot-path allocs");
        CHECK(tres.sampled_token == vres.sampled_token, "prefill greedy token matches VTQ");

        float max_err = 0.0f;
        for (uint32_t v = 0U; v < vocab_size; ++v) {
            CHECK(isfinite(tres.logits[v]), "toy prefill logits finite");
            float e = fabsf(tres.logits[v] - vres.logits[v]);
            if (e > max_err) max_err = e;
        }
        CHECK(max_err < 1e-4f, "toy prefill logits match VTQ within 1e-4");

        int32_t cur_tok = tres.sampled_token;
        for (int step = 0; step < 4; ++step) {
            CHECK_RC(velri_session_step(ts, &cur_tok, 1U, &greedy, nullptr, &tres), "toy decode");
            CHECK_RC(velri_session_step(vs, &cur_tok, 1U, &greedy, nullptr, &vres), "vtq decode");
            CHECK(tres.last_step_allocs == 0U, "toy decode 0 hot-path allocs");
            CHECK(tres.sampled_token == vres.sampled_token, "decode greedy token matches VTQ");
            for (uint32_t v = 0U; v < vocab_size; ++v) {
                float e = fabsf(tres.logits[v] - vres.logits[v]);
                if (e > max_err) max_err = e;
            }
            cur_tok = tres.sampled_token;
        }
        CHECK(max_err < 1e-4f, "toy decode logits match VTQ within 1e-4");
        printf("  [PASS] %s on %s:%u (%s): greedy trajectory exact, max_logit_err=%.3e\n", label,
               di.backend_name, di.local_index, di.device_name, max_err);

        CHECK_RC(velri_session_destroy(ts), "destroy toy sess");
        CHECK_RC(velri_session_destroy(vs), "destroy vtq sess");
        CHECK_RC(velri_program_destroy(tp), "destroy toy prog");
        CHECK_RC(velri_program_destroy(vp), "destroy vtq prog");
    }
}

static void verify_tokenizers_identical(const velri_model *toy_m, const velri_model *vtq_m,
                                        const char *toy_path, int32_t *out_prompt,
                                        uint32_t *out_prompt_len) {
    velri_tokenizer *tt = nullptr, *vt = nullptr, *tf = nullptr;
    char err[256] = {0};
    CHECK_RC(velri_tokenizer_load_from_model(toy_m, &tt), "load tokenizer from toy model");
    CHECK_RC(velri_tokenizer_load_from_model(vtq_m, &vt), "load tokenizer from vtq model");
    CHECK_RC(velri_tokenizer_load_from_file(toy_path, &tf, err, sizeof(err)),
             "load tokenizer from toy file");

    CHECK(velri_tokenizer_vocab_size(tt) == velri_tokenizer_vocab_size(vt), "vocab_size match");
    CHECK(velri_tokenizer_bos_id(tt) == velri_tokenizer_bos_id(vt) &&
              velri_tokenizer_bos_id(tt) == 18,
          "bos_id match");
    CHECK(velri_tokenizer_eos_id(tt) == velri_tokenizer_eos_id(vt) &&
              velri_tokenizer_is_eos(tt, 19) && velri_tokenizer_is_eos(tt, 17),
          "eos_ids match");
    CHECK(velri_tokenizer_chat_template(tt) && velri_tokenizer_chat_template(vt) &&
              strcmp(velri_tokenizer_chat_template(tt), velri_tokenizer_chat_template(vt)) == 0,
          "chat_template match");

    const char *text = "<|begin_of_text|>hello world!";
    int32_t tids[16], vids[16], fids[16];
    size_t tlen = 0U, vlen = 0U, flen = 0U;
    CHECK_RC(velri_tokenizer_encode(tt, text, strlen(text), false, tids, 16U, &tlen), "enc toy");
    CHECK_RC(velri_tokenizer_encode(vt, text, strlen(text), false, vids, 16U, &vlen), "enc vtq");
    CHECK_RC(velri_tokenizer_encode(tf, text, strlen(text), false, fids, 16U, &flen), "enc file");
    CHECK(tlen == 4U && tlen == vlen && tlen == flen &&
              memcmp(tids, vids, tlen * sizeof(int32_t)) == 0 &&
              memcmp(tids, fids, tlen * sizeof(int32_t)) == 0,
          "toy and vtq tokenizers produce bit-identical token IDs");

    /* Also verify an out-of-vocab piece ("hellow") exercising multi-step BPE merges. */
    const char *oov = "hellow";
    int32_t otids[8], ovids[8];
    size_t otlen = 0U, ovlen = 0U;
    CHECK_RC(velri_tokenizer_encode(tt, oov, strlen(oov), false, otids, 8U, &otlen), "enc oov toy");
    CHECK_RC(velri_tokenizer_encode(vt, oov, strlen(oov), false, ovids, 8U, &ovlen), "enc oov vtq");
    CHECK(otlen == 2U && otids[0] == 7 && otids[1] == 9 && ovlen == otlen &&
              memcmp(otids, ovids, otlen * sizeof(int32_t)) == 0,
          "toy and vtq BPE merges match on OOV piece 'hellow' -> [hello, w]");

    char tdec[64], vdec[64];
    size_t tdlen = 0U, vdlen = 0U;
    CHECK_RC(velri_tokenizer_decode(tt, tids, tlen, true, tdec, sizeof(tdec), &tdlen), "dec toy");
    CHECK_RC(velri_tokenizer_decode(vt, vids, vlen, true, vdec, sizeof(vdec), &vdlen), "dec vtq");
    CHECK(tdlen == vdlen && strcmp(tdec, vdec) == 0 && strcmp(tdec, "hello world!") == 0,
          "toy and vtq tokenizers decode identically");

    memcpy(out_prompt, tids, tlen * sizeof(int32_t));
    *out_prompt_len = (uint32_t)tlen;

    velri_tokenizer_destroy(tt);
    velri_tokenizer_destroy(vt);
    velri_tokenizer_destroy(tf);
}

static void test_toy_llama_end_to_end(velri_ctx *ctx, const char *dir) {
    /* Llama-shaped synthetic model: 2 layers, GQA, RoPE, QK-norm auto-detected from foreign
     * `blk.0.attn_q_norm`, tied quantized `token_embd` + quantized Q/K/V/O/gate/up/down projections. */
    enum {
        VOCAB = 20, MAX_POS = 32, HIDDEN = 32, LAYERS = 2, HEADS = 4, KV_HEADS = 2, HD = 8, FF = 64
    };
    ptr_bag bag = {0};
    toy_write_tensor toy_ts[64];
    ref_st_tensor ref_ts[64];
    size_t nt = 0U;

    struct {
        char toy_name[64];
        char hf_name[96];
        uint32_t rank;
        size_t d0;
        size_t d1;
        bool quant;
        bool norm;
        uint32_t seed;
    } specs[64];
    size_t ns = 0U;

    /* Tied quantized token embedding (`token_embd` -> `model.embed_tokens.weight`). */
    snprintf(specs[ns].toy_name, 64U, "token_embd");
    snprintf(specs[ns].hf_name, 96U, "model.embed_tokens.weight");
    specs[ns].rank = 2U; specs[ns].d0 = VOCAB; specs[ns].d1 = HIDDEN;
    specs[ns].quant = true; specs[ns].norm = false; specs[ns++].seed = 10U;

    for (uint32_t l = 0U; l < LAYERS; ++l) {
        uint32_t b = 100U + l * 30U;
        struct {
            const char *t;
            const char *h;
            uint32_t rk;
            size_t d0;
            size_t d1;
            bool q;
            bool nw;
        } items[] = {
            {"attn_norm", "input_layernorm.weight", 1U, HIDDEN, 1U, false, true},
            {"ffn_norm", "post_attention_layernorm.weight", 1U, HIDDEN, 1U, false, true},
            {"attn_q_norm", "self_attn.q_norm.weight", 1U, HD, 1U, false, true},
            {"attn_k_norm", "self_attn.k_norm.weight", 1U, HD, 1U, false, true},
            {"attn_q", "self_attn.q_proj.weight", 2U, HEADS * HD, HIDDEN, true, false},
            {"attn_k", "self_attn.k_proj.weight", 2U, KV_HEADS * HD, HIDDEN, true, false},
            {"attn_v", "self_attn.v_proj.weight", 2U, KV_HEADS * HD, HIDDEN, true, false},
            {"attn_output", "self_attn.o_proj.weight", 2U, HIDDEN, HEADS * HD, true, false},
            {"ffn_gate", "mlp.gate_proj.weight", 2U, FF, HIDDEN, true, false},
            {"ffn_up", "mlp.up_proj.weight", 2U, FF, HIDDEN, true, false},
            {"ffn_down", "mlp.down_proj.weight", 2U, HIDDEN, FF, true, false},
        };
        for (size_t k = 0U; k < sizeof(items) / sizeof(items[0]); ++k) {
            snprintf(specs[ns].toy_name, 64U, "blk.%u.%s", l, items[k].t);
            snprintf(specs[ns].hf_name, 96U, "model.layers.%u.%s", l, items[k].h);
            specs[ns].rank = items[k].rk;
            specs[ns].d0 = items[k].d0;
            specs[ns].d1 = items[k].d1;
            specs[ns].quant = items[k].q;
            specs[ns].norm = items[k].nw;
            specs[ns++].seed = b + (uint32_t)k;
        }
    }

    snprintf(specs[ns].toy_name, 64U, "output_norm");
    snprintf(specs[ns].hf_name, 96U, "model.norm.weight");
    specs[ns].rank = 1U; specs[ns].d0 = HIDDEN; specs[ns].d1 = 1U;
    specs[ns].quant = false; specs[ns].norm = true; specs[ns++].seed = 900U;

    for (size_t i = 0U; i < ns; ++i) {
        size_t elems = (specs[i].rank == 1U) ? specs[i].d0 : (specs[i].d0 * specs[i].d1);
        float *fp = (float *)bag_add(&bag, malloc(elems * sizeof(float)));
        fill_det_f32(fp, elems, specs[i].seed, specs[i].norm ? 0.15f : 0.12f);
        if (specs[i].norm) {
            for (size_t k = 0U; k < elems; ++k) fp[k] += 1.0f;
        }

        toy_write_tensor *tt = &toy_ts[nt];
        ref_st_tensor *vt = &ref_ts[nt];
        memset(tt, 0, sizeof(*tt));
        memset(vt, 0, sizeof(*vt));
        snprintf(tt->native_name, sizeof(tt->native_name), "%s", specs[i].toy_name);
        snprintf(vt->name, sizeof(vt->name), "%s", specs[i].hf_name);
        tt->rank = vt->rank = specs[i].rank;
        tt->dims[0] = vt->dims[0] = specs[i].d0;
        tt->dims[1] = vt->dims[1] = specs[i].d1;
        vt->dtype_str = "F32";
        vt->byte_size = elems * sizeof(float);

        if (specs[i].quant) {
            float *deq = (float *)bag_add(&bag, malloc(elems * sizeof(float)));
            uint8_t *qbuf =
                (uint8_t *)bag_add(&bag, quantize_q8_row(fp, specs[i].d0, specs[i].d1, deq));
            tt->dtype = TOY_DTYPE_Q8_ROW;
            tt->data = qbuf;
            tt->byte_size = toy_q8_row_bytes(specs[i].d0, specs[i].d1);
            vt->data = deq;
        } else {
            tt->dtype = TOY_DTYPE_F32;
            tt->data = fp;
            tt->byte_size = elems * sizeof(float);
            vt->data = fp;
        }
        nt++;
    }

    toy_file_header hdr;
    memset(&hdr, 0, sizeof(hdr));
    snprintf(hdr.arch_name, sizeof(hdr.arch_name), "llama");
    hdr.vocab_size = VOCAB;
    hdr.max_position_embeddings = MAX_POS;
    hdr.hidden_size = HIDDEN;
    hdr.num_hidden_layers = LAYERS;
    hdr.num_attention_heads = HEADS;
    hdr.num_key_value_heads = KV_HEADS;
    hdr.head_dim = HD;
    hdr.intermediate_size = FF;
    hdr.norm_eps = 1e-5f;
    hdr.rope_theta = 10000.0f;
    hdr.hidden_act = (uint32_t)VELRI_ACTIVATION_SILU;
    hdr.flags = TOY_HDR_FLAG_TIE_EMBEDDINGS;

    velri_tokenizer_source tok_src = make_toy_tok_source();
    char toy_path[512], ref_dir[512];
    snprintf(toy_path, sizeof(toy_path), "%s/llama_synth.toy", dir);
    snprintf(ref_dir, sizeof(ref_dir), "%s/llama_synth_hf", dir);
    write_toy_file(toy_path, &hdr, &tok_src, toy_ts, nt);

    char ref_cfg[2048];
    snprintf(ref_cfg, sizeof(ref_cfg),
             "{\"model_type\":\"llama\",\"vocab_size\":%d,"
             "\"max_position_embeddings\":%d,\"hidden_size\":%d,\"num_hidden_layers\":%d,"
             "\"num_attention_heads\":%d,\"num_key_value_heads\":%d,\"head_dim\":%d,"
             "\"intermediate_size\":%d,\"rms_norm_eps\":1e-5,\"hidden_act\":\"silu\","
             "\"rope_theta\":10000.0,\"tie_word_embeddings\":true,"
             "\"quantization_config\":{\"quant_method\":\"exl3\"}}",
             VOCAB, MAX_POS, HIDDEN, LAYERS, HEADS, KV_HEADS, HD, FF);
    write_hf_ref_dir(ref_dir, ref_cfg, k_ref_tok_json, k_ref_gen_cfg_json, k_toy_chat_tmpl, ref_ts,
                     nt);

    velri_model *toy_m = nullptr, *ref_m = nullptr;
    CHECK_RC(velri_model_load_file(ctx, toy_path, &toy_m), "load toy llama");
    CHECK_RC(velri_model_load_file(ctx, ref_dir, &ref_m), "load ref llama");

    /* Confirm zero-JSON metadata contract on the opened toy reader. */
    const velri_format_vtable *toy_vt = velri_format_find("toy");
    velri_format_reader *rd = nullptr;
    char rerr[128] = {0};
    CHECK_RC(toy_vt->open(toy_path, &rd, rerr, sizeof(rerr)), "open toy llama reader");
    velri_format_metadata tmeta;
    CHECK_RC(toy_vt->read_metadata(rd, &tmeta), "read toy metadata");
    CHECK(tmeta.config_json == nullptr && tmeta.tokenizer_json == nullptr &&
              tmeta.tokenizer_config_json == nullptr && tmeta.generation_config_json == nullptr &&
              tmeta.tokenizer_source != nullptr,
          "toy format emits 100% typed metadata & tokenizer with zero JSON");
    toy_vt->close(rd);

    velri_model_desc td, vd;
    CHECK_RC(velri_model_get_desc(toy_m, &td), "toy desc");
    CHECK_RC(velri_model_get_desc(ref_m, &vd), "ref desc");
    CHECK(td.arch == VELRI_ARCH_LLAMA && td.is_quantized && td.qk_norm && vd.qk_norm,
          "toy detects qk_norm via canonical detect_from_tensors and marks is_quantized");

    int32_t prompt[16];
    uint32_t prompt_len = 0U;
    verify_tokenizers_identical(toy_m, ref_m, toy_path, prompt, &prompt_len);
    compare_models_on_all_devices(ctx, toy_m, ref_m, prompt, prompt_len, VOCAB,
                                  "Llama (foreign names + typed meta/tok + Q8_ROW fallback)");

    CHECK_RC(velri_model_destroy(toy_m), "destroy toy llama");
    CHECK_RC(velri_model_destroy(ref_m), "destroy ref llama");
    remove(toy_path);
    remove_hf_ref_dir(ref_dir);
    bag_free(&bag);
}

static void test_toy_gpt2_end_to_end(velri_ctx *ctx, const char *dir) {
    /* GPT-2-shaped synthetic model: 2 layers, LayerNorm, biases, quantized QKV/out/MLP matrices. */
    enum { VOCAB = 20, MAX_POS = 32, HIDDEN = 16, LAYERS = 2, HEADS = 2, FF = 64 };
    ptr_bag bag = {0};
    toy_write_tensor toy_ts[64];
    ref_st_tensor ref_ts[64];
    size_t nt = 0U;

    struct {
        char toy_name[64];
        char hf_name[96];
        uint32_t rank;
        size_t d0;
        size_t d1;
        bool quant;
        bool norm;
        uint32_t seed;
    } specs[64];
    size_t ns = 0U;

    snprintf(specs[ns].toy_name, 64U, "tok_emb");
    snprintf(specs[ns].hf_name, 96U, "transformer.wte.weight");
    specs[ns].rank = 2U; specs[ns].d0 = VOCAB; specs[ns].d1 = HIDDEN;
    specs[ns].quant = true; specs[ns].norm = false; specs[ns++].seed = 21U;

    snprintf(specs[ns].toy_name, 64U, "pos_emb");
    snprintf(specs[ns].hf_name, 96U, "transformer.wpe.weight");
    specs[ns].rank = 2U; specs[ns].d0 = MAX_POS; specs[ns].d1 = HIDDEN;
    specs[ns].quant = false; specs[ns].norm = false; specs[ns++].seed = 22U;

    for (uint32_t l = 0U; l < LAYERS; ++l) {
        uint32_t b = 200U + l * 30U;
        struct {
            const char *t;
            const char *h;
            uint32_t rk;
            size_t d0;
            size_t d1;
            bool q;
            bool nw;
        } items[] = {
            {"ln1_w", "ln_1.weight", 1U, HIDDEN, 1U, false, true},
            {"ln1_b", "ln_1.bias", 1U, HIDDEN, 1U, false, false},
            {"attn_qkv_w", "attn.c_attn.weight", 2U, 3U * HIDDEN, HIDDEN, true, false},
            {"attn_qkv_b", "attn.c_attn.bias", 1U, 3U * HIDDEN, 1U, false, false},
            {"attn_out_w", "attn.c_proj.weight", 2U, HIDDEN, HIDDEN, true, false},
            {"attn_out_b", "attn.c_proj.bias", 1U, HIDDEN, 1U, false, false},
            {"ln2_w", "ln_2.weight", 1U, HIDDEN, 1U, false, true},
            {"ln2_b", "ln_2.bias", 1U, HIDDEN, 1U, false, false},
            {"mlp_fc_w", "mlp.c_fc.weight", 2U, FF, HIDDEN, true, false},
            {"mlp_fc_b", "mlp.c_fc.bias", 1U, FF, 1U, false, false},
            {"mlp_out_w", "mlp.c_proj.weight", 2U, HIDDEN, FF, true, false},
            {"mlp_out_b", "mlp.c_proj.bias", 1U, HIDDEN, 1U, false, false},
        };
        for (size_t k = 0U; k < sizeof(items) / sizeof(items[0]); ++k) {
            snprintf(specs[ns].toy_name, 64U, "blk.%u.%s", l, items[k].t);
            snprintf(specs[ns].hf_name, 96U, "transformer.h.%u.%s", l, items[k].h);
            specs[ns].rank = items[k].rk;
            specs[ns].d0 = items[k].d0;
            specs[ns].d1 = items[k].d1;
            specs[ns].quant = items[k].q;
            specs[ns].norm = items[k].nw;
            specs[ns++].seed = b + (uint32_t)k;
        }
    }

    snprintf(specs[ns].toy_name, 64U, "ln_final_w");
    snprintf(specs[ns].hf_name, 96U, "transformer.ln_f.weight");
    specs[ns].rank = 1U; specs[ns].d0 = HIDDEN; specs[ns].d1 = 1U;
    specs[ns].quant = false; specs[ns].norm = true; specs[ns++].seed = 950U;

    snprintf(specs[ns].toy_name, 64U, "ln_final_b");
    snprintf(specs[ns].hf_name, 96U, "transformer.ln_f.bias");
    specs[ns].rank = 1U; specs[ns].d0 = HIDDEN; specs[ns].d1 = 1U;
    specs[ns].quant = false; specs[ns].norm = false; specs[ns++].seed = 951U;

    for (size_t i = 0U; i < ns; ++i) {
        size_t elems = (specs[i].rank == 1U) ? specs[i].d0 : (specs[i].d0 * specs[i].d1);
        float *fp = (float *)bag_add(&bag, malloc(elems * sizeof(float)));
        fill_det_f32(fp, elems, specs[i].seed, specs[i].norm ? 0.1f : 0.08f);
        if (specs[i].norm) {
            for (size_t k = 0U; k < elems; ++k) fp[k] += 1.0f;
        }

        toy_write_tensor *tt = &toy_ts[nt];
        ref_st_tensor *vt = &ref_ts[nt];
        memset(tt, 0, sizeof(*tt));
        memset(vt, 0, sizeof(*vt));
        snprintf(tt->native_name, sizeof(tt->native_name), "%s", specs[i].toy_name);
        snprintf(vt->name, sizeof(vt->name), "%s", specs[i].hf_name);
        tt->rank = vt->rank = specs[i].rank;
        tt->dims[0] = vt->dims[0] = specs[i].d0;
        tt->dims[1] = vt->dims[1] = specs[i].d1;
        vt->dtype_str = "F32";
        vt->byte_size = elems * sizeof(float);

        if (specs[i].quant) {
            float *deq = (float *)bag_add(&bag, malloc(elems * sizeof(float)));
            uint8_t *qbuf =
                (uint8_t *)bag_add(&bag, quantize_q8_row(fp, specs[i].d0, specs[i].d1, deq));
            tt->dtype = TOY_DTYPE_Q8_ROW;
            tt->data = qbuf;
            tt->byte_size = toy_q8_row_bytes(specs[i].d0, specs[i].d1);
            vt->data = deq;
        } else {
            tt->dtype = TOY_DTYPE_F32;
            tt->data = fp;
            tt->byte_size = elems * sizeof(float);
            vt->data = fp;
        }
        nt++;
    }

    toy_file_header hdr;
    memset(&hdr, 0, sizeof(hdr));
    snprintf(hdr.arch_name, sizeof(hdr.arch_name), "gpt2");
    hdr.vocab_size = VOCAB;
    hdr.max_position_embeddings = MAX_POS;
    hdr.hidden_size = HIDDEN;
    hdr.num_hidden_layers = LAYERS;
    hdr.num_attention_heads = HEADS;
    hdr.num_key_value_heads = HEADS;
    hdr.head_dim = HIDDEN / HEADS;
    hdr.intermediate_size = FF;
    hdr.norm_eps = 1e-5f;
    hdr.hidden_act = (uint32_t)VELRI_ACTIVATION_GELU_TANH;
    hdr.flags = TOY_HDR_FLAG_TIE_EMBEDDINGS | TOY_HDR_FLAG_QKV_BIAS | TOY_HDR_FLAG_O_BIAS |
                TOY_HDR_FLAG_MLP_BIAS | TOY_HDR_FLAG_FUSED_QKV;

    velri_tokenizer_source tok_src = make_toy_tok_source();
    char toy_path[512], ref_dir[512];
    snprintf(toy_path, sizeof(toy_path), "%s/gpt2_synth.toy", dir);
    snprintf(ref_dir, sizeof(ref_dir), "%s/gpt2_synth_hf", dir);
    write_toy_file(toy_path, &hdr, &tok_src, toy_ts, nt);

    char ref_cfg[2048];
    snprintf(ref_cfg, sizeof(ref_cfg),
             "{\"model_type\":\"gpt2\",\"vocab_size\":%d,\"n_positions\":%d,"
             "\"n_embd\":%d,\"n_layer\":%d,\"n_head\":%d,\"n_inner\":%d,"
             "\"layer_norm_epsilon\":1e-5,"
             "\"quantization_config\":{\"quant_method\":\"exl3\"}}",
             VOCAB, MAX_POS, HIDDEN, LAYERS, HEADS, FF);
    write_hf_ref_dir(ref_dir, ref_cfg, k_ref_tok_json, k_ref_gen_cfg_json, k_toy_chat_tmpl, ref_ts,
                     nt);

    velri_model *toy_m = nullptr, *ref_m = nullptr;
    CHECK_RC(velri_model_load_file(ctx, toy_path, &toy_m), "load toy gpt2");
    CHECK_RC(velri_model_load_file(ctx, ref_dir, &ref_m), "load ref gpt2");

    const velri_format_vtable *toy_vt = velri_format_find("toy");
    velri_format_reader *rd = nullptr;
    char rerr[128] = {0};
    CHECK_RC(toy_vt->open(toy_path, &rd, rerr, sizeof(rerr)), "open toy gpt2 reader");
    char gcanon[VELRI_FORMAT_TENSOR_NAME_MAX];
    CHECK_RC(velri_format_canonical_name(toy_vt, rd, "blk.1.attn_qkv_w", gcanon, sizeof(gcanon)),
             "canonical_name maps GPT-2 foreign name");
    CHECK(strcmp(gcanon, "transformer.h.1.attn.c_attn.weight") == 0,
          "GPT-2 blk.1.attn_qkv_w maps to transformer.h.1.attn.c_attn.weight");
    toy_vt->close(rd);

    int32_t prompt[16];
    uint32_t prompt_len = 0U;
    verify_tokenizers_identical(toy_m, ref_m, toy_path, prompt, &prompt_len);
    compare_models_on_all_devices(ctx, toy_m, ref_m, prompt, prompt_len, VOCAB,
                                  "GPT-2 (foreign names + typed meta/tok + Q8_ROW fallback)");

    CHECK_RC(velri_model_destroy(toy_m), "destroy toy gpt2");
    CHECK_RC(velri_model_destroy(ref_m), "destroy ref gpt2");
    remove(toy_path);
    remove_hf_ref_dir(ref_dir);
    bag_free(&bag);
}

static void write_malformed_toy(const char *path, uint32_t dt, uint32_t rank,
                                const uint64_t dims64[4], uint64_t rel_off, uint64_t bsz,
                                size_t payload_bytes) {
    FILE *f = fopen(path, "wb");
    CHECK(f != nullptr, "open malformed toy");
    toy_file_header hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic[0] = VELRI_TOY_MAGIC_0;
    hdr.magic[1] = VELRI_TOY_MAGIC_1;
    hdr.magic[2] = VELRI_TOY_MAGIC_2;
    hdr.magic[3] = VELRI_TOY_MAGIC_3;
    hdr.version = VELRI_TOY_VERSION;
    snprintf(hdr.arch_name, sizeof(hdr.arch_name), "llama");
    hdr.num_tensors = 1U;
    hdr.tensor_table_offset = sizeof(hdr);
    const char *tname = "output_norm";
    uint32_t nlen = (uint32_t)strlen(tname);
    size_t dir_sz = sizeof(nlen) + nlen + sizeof(dt) + sizeof(rank) + 4U * sizeof(uint64_t) +
                    sizeof(rel_off) + sizeof(bsz);
    hdr.data_offset = (sizeof(hdr) + dir_sz + 63ULL) & ~63ULL;
    CHECK(fwrite(&hdr, 1U, sizeof(hdr), f) == sizeof(hdr), "write bad hdr");
    CHECK(fwrite(&nlen, 1U, sizeof(nlen), f) == sizeof(nlen) &&
              fwrite(tname, 1U, nlen, f) == nlen &&
              fwrite(&dt, 1U, sizeof(dt), f) == sizeof(dt) &&
              fwrite(&rank, 1U, sizeof(rank), f) == sizeof(rank) &&
              fwrite(dims64, 1U, 4U * sizeof(uint64_t), f) == 4U * sizeof(uint64_t) &&
              fwrite(&rel_off, 1U, sizeof(rel_off), f) == sizeof(rel_off) &&
              fwrite(&bsz, 1U, sizeof(bsz), f) == sizeof(bsz),
          "write bad dir");
    size_t cur = (size_t)ftell(f);
    uint8_t zero = 0U;
    while (cur < (size_t)hdr.data_offset + payload_bytes) {
        CHECK(fwrite(&zero, 1U, 1U, f) == 1U, "pad bad toy");
        cur++;
    }
    CHECK(fclose(f) == 0, "close bad toy");
}

static void test_toy_open_hardening(const char *dir) {
    const velri_format_vtable *toy_vt = velri_format_find("toy");
    CHECK(toy_vt != nullptr, "find toy vt");
    char bpath[512];
    snprintf(bpath, sizeof(bpath), "%s/malformed.toy", dir);
    velri_format_reader *rd = nullptr;
    char err[256] = {0};

    /* 1. Zero-dimension F32 tensor rejected */
    const uint64_t d_zero[4] = {0ULL, 4ULL, 0ULL, 0ULL};
    write_malformed_toy(bpath, TOY_DTYPE_F32, 2U, d_zero, 0ULL, 0ULL, 16U);
    CHECK(toy_vt->open(bpath, &rd, err, sizeof(err)) == VELRI_RC_ERR_INVALID && rd == nullptr,
          "toy_open rejects zero-dim F32 tensor");

    /* 2. Overflowing F32 dims ((1<<32) * (1<<30) * 4 wraps to 0 on 64-bit) rejected */
    const uint64_t d_ovf[4] = {UINT64_C(1) << 32, UINT64_C(1) << 30, 0ULL, 0ULL};
    write_malformed_toy(bpath, TOY_DTYPE_F32, 2U, d_ovf, 0ULL, 0ULL, 16U);
    CHECK(toy_vt->open(bpath, &rd, err, sizeof(err)) == VELRI_RC_ERR_INVALID && rd == nullptr,
          "toy_open rejects overflowing F32 dims");

    /* 3. Unaligned F32 tensor offset rejected */
    const uint64_t d_ok[4] = {4ULL, 0ULL, 0ULL, 0ULL};
    write_malformed_toy(bpath, TOY_DTYPE_F32, 1U, d_ok, 1ULL, 16ULL, 32U);
    CHECK(toy_vt->open(bpath, &rd, err, sizeof(err)) == VELRI_RC_ERR_INVALID && rd == nullptr,
          "toy_open rejects unaligned F32 offset");

    /* 4. Overflowing Q8_ROW dims rejected */
    const uint64_t d_qovf[4] = {UINT64_C(1) << 33, UINT64_C(1) << 31, 0ULL, 0ULL};
    write_malformed_toy(bpath, TOY_DTYPE_Q8_ROW, 2U, d_qovf, 0ULL, 0ULL, 16U);
    CHECK(toy_vt->open(bpath, &rd, err, sizeof(err)) == VELRI_RC_ERR_INVALID && rd == nullptr,
          "toy_open rejects overflowing Q8_ROW dims");

    remove(bpath);
    printf("  [PASS] toy_open parser hardening (zero-dim, F32/Q8 overflow, F32 alignment)\n");
}

int main(void) {
    /* 1. Verify zero-edit auto-discovery and magic probing of the test-only `toy` brick. */
    const velri_format_vtable *toy_vt = velri_format_find("toy");
    CHECK(toy_vt != nullptr && toy_vt->name != nullptr && strcmp(toy_vt->name, "toy") == 0,
          "toy format auto-discovered by CMake");
    const uint8_t magic[4] = {VELRI_TOY_MAGIC_0, VELRI_TOY_MAGIC_1, VELRI_TOY_MAGIC_2,
                              VELRI_TOY_MAGIC_3};
    CHECK(velri_format_probe(magic, sizeof(magic)) == toy_vt, "magic-byte probe selects toy");

    char canon[VELRI_FORMAT_TENSOR_NAME_MAX];
    CHECK_RC(velri_format_canonical_name(toy_vt, nullptr, "blk.3.attn_q", canon, sizeof(canon)),
             "canonical_name maps blk.3.attn_q");
    CHECK(strcmp(canon, "model.layers.3.self_attn.q_proj.weight") == 0,
          "foreign blk.3.attn_q maps to canonical HF name");

    char dir[256];
    snprintf(dir, sizeof(dir), "/tmp/velri_toy_fmt_%ld",
#if !defined(_WIN32)
             (long)getpid()
#else
             1L
#endif
    );
#if !defined(_WIN32)
    CHECK(mkdir(dir, 0700) == 0, "mkdir tmp");
#endif

    printf("Testing toy format plug-in contract (auto-discovery + foreign names + typed meta/tok + provider-less CUSTOM fallback):\n");
    test_toy_open_hardening(dir);
    velri_ctx *ctx = nullptr;
    CHECK_RC(velri_ctx_create(nullptr, &ctx), "create ctx");
    test_toy_llama_end_to_end(ctx, dir);
    test_toy_gpt2_end_to_end(ctx, dir);
    CHECK_RC(velri_ctx_destroy(ctx), "destroy ctx");

#if !defined(_WIN32)
    CHECK(rmdir(dir) == 0, "rmdir tmp");
#endif
    printf("ALL toy format plug-in contract tests PASSED!\n");
    return 0;
}
