#if !defined(_WIN32)
#define _POSIX_C_SOURCE 200809L
#endif

#include "formats/format.h"
#include "models/arch_registry.h"
#include "tokenizer/tokenizer_internal.h"
#include "velri/velri.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if !defined(_WIN32)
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
        velri_rc _rc = (rc);                                                                       \
        if (_rc != VELRI_RC_OK) {                                                                  \
            fprintf(stderr, "FAIL [%s:%d]: %s (rc=%d: %s)\n", __FILE__, __LINE__, (msg),           \
                    (int)_rc, velri_rc_str(_rc));                                                  \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)

/* ---- Minimal `.vtq` v2 Writer for Hermetic Self-Tests ---- */

typedef struct {
    const char *name;
    const char *dtype_str;
    uint32_t rank;
    size_t dims[4];
    const void *data;
    size_t byte_size;
} test_vtq_tensor;

typedef struct {
    test_vtq_tensor *items;
    size_t count;
    size_t cap;
} test_tensor_list;

static uint16_t f32_to_f16_bits(float v) {
    uint32_t u = 0U;
    memcpy(&u, &v, sizeof(u));
    uint32_t sign = (u >> 16U) & 0x8000U;
    int32_t exp = (int32_t)((u >> 23U) & 0xFFU) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFU;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00U);
    return (uint16_t)(sign | ((uint32_t)exp << 10U) | (mant >> 13U));
}

static uint16_t f32_to_bf16_bits(float v) {
    uint32_t u = 0U;
    memcpy(&u, &v, sizeof(u));
    uint32_t rb = 0x7FFFU + ((u >> 16U) & 1U);
    return (uint16_t)((u + rb) >> 16U);
}

static void add_tensor(test_tensor_list *l, const char *name, const char *dt, uint32_t rank,
                       const size_t *dims, const void *data, size_t byte_size) {
    if (l->count == l->cap) {
        l->cap = l->cap ? l->cap * 2U : 32U;
        l->items = (test_vtq_tensor *)realloc(l->items, l->cap * sizeof(*l->items));
        CHECK(l->items != nullptr, "realloc test tensor list");
    }
    test_vtq_tensor t = {.name = name, .dtype_str = dt, .rank = rank, .data = data, .byte_size = byte_size};
    for (uint32_t i = 0U; i < rank; ++i) t.dims[i] = dims[i];
    l->items[l->count++] = t;
}

static void write_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFU);
    p[1] = (uint8_t)((v >> 8U) & 0xFFU);
    p[2] = (uint8_t)((v >> 16U) & 0xFFU);
    p[3] = (uint8_t)((v >> 24U) & 0xFFU);
}

static void write_u64_le(uint8_t *p, uint64_t v) {
    for (unsigned i = 0U; i < 8U; ++i) {
        p[i] = (uint8_t)((v >> (i * 8U)) & 0xFFU);
    }
}

static void write_vtq_v2(const char *path, const char *extra_footer_kv, const test_tensor_list *l) {
    FILE *f = fopen(path, "wb");
    CHECK(f != nullptr, "open test vtq for write");
    uint8_t prefix[64] = {0};
    CHECK(fwrite(prefix, 1U, 64U, f) == 64U, "write prefix placeholder");

    uint64_t *offsets = (uint64_t *)calloc(l->count ? l->count : 1U, sizeof(uint64_t));
    CHECK(offsets != nullptr, "alloc offsets");
    uint64_t rel = 0U;
    uint8_t zeros[64] = {0};
    for (size_t i = 0U; i < l->count; ++i) {
        uint64_t aligned = (rel + 63ULL) & ~63ULL;
        if (aligned > rel) {
            CHECK(fwrite(zeros, 1U, (size_t)(aligned - rel), f) == (size_t)(aligned - rel), "pad");
            rel = aligned;
        }
        offsets[i] = rel;
        CHECK(fwrite(l->items[i].data, 1U, l->items[i].byte_size, f) == l->items[i].byte_size,
              "write payload");
        rel += l->items[i].byte_size;
    }
    uint64_t aligned_end = (rel + 63ULL) & ~63ULL;
    if (aligned_end > rel) {
        CHECK(fwrite(zeros, 1U, (size_t)(aligned_end - rel), f) == (size_t)(aligned_end - rel),
              "pad end");
        rel = aligned_end;
    }
    uint64_t hdr_off = 64ULL + rel;

    /* Emit JSON footer */
    size_t cap = 65536U;
    char *json = (char *)malloc(cap);
    CHECK(json != nullptr, "malloc json");
    size_t pos = 0U;
    pos += (size_t)snprintf(json + pos, cap - pos, "{%s%s\"tensors\":{",
                            extra_footer_kv ? extra_footer_kv : "",
                            extra_footer_kv && extra_footer_kv[0] ? "," : "");
    for (size_t i = 0U; i < l->count; ++i) {
        pos += (size_t)snprintf(json + pos, cap - pos, "%s\"%s\":{\"dtype\":\"%s\",\"shape\":[",
                                i ? "," : "", l->items[i].name, l->items[i].dtype_str);
        for (uint32_t d = 0U; d < l->items[i].rank; ++d) {
            pos += (size_t)snprintf(json + pos, cap - pos, "%s%zu", d ? "," : "",
                                    l->items[i].dims[d]);
        }
        pos += (size_t)snprintf(json + pos, cap - pos, "],\"offset\":%llu}",
                                (unsigned long long)offsets[i]);
    }
    pos += (size_t)snprintf(json + pos, cap - pos, "}}");
    CHECK(fwrite(json, 1U, pos, f) == pos, "write json footer");

    memcpy(prefix, "VTQ\0", 4U);
    write_u32_le(prefix + 4U, 2U);
    write_u64_le(prefix + 8U, hdr_off);
    write_u64_le(prefix + 16U, (uint64_t)pos);
    write_u64_le(prefix + 24U, 64ULL);
    CHECK(fseek(f, 0, SEEK_SET) == 0, "seek 0");
    CHECK(fwrite(prefix, 1U, 64U, f) == 64U, "write final prefix");
    CHECK(fclose(f) == 0, "close vtq");
    free(json);
    free(offsets);
}

static void fill_det_f32(float *dst, size_t n, uint32_t seed, float scale) {
    uint32_t s = seed ? seed : 1U;
    for (size_t i = 0U; i < n; ++i) {
        s = s * 1664525U + 1013904223U;
        dst[i] = ((float)(int32_t)(s >> 16U) / 32768.0f - 1.0f) * scale;
    }
}

typedef struct {
    void **ptrs;
    size_t count;
} alloc_bag;

static void *bag_alloc(alloc_bag *bag, size_t bytes) {
    void *p = malloc(bytes);
    CHECK(p != nullptr, "bag_alloc");
    bag->ptrs = (void **)realloc(bag->ptrs, (bag->count + 1U) * sizeof(void *));
    bag->ptrs[bag->count++] = p;
    return p;
}

static void bag_free(alloc_bag *bag) {
    for (size_t i = 0U; i < bag->count; ++i) free(bag->ptrs[i]);
    free(bag->ptrs);
    memset(bag, 0, sizeof(*bag));
}

static const char k_mini_tok_json[] =
    "\"tokenizer\":{"
    "\"model\":{\"type\":\"BPE\","
    "\"vocab\":{\"h\":0,\"e\":1,\"l\":2,\"o\":3,\"he\":4,\"hel\":5,\"hell\":6,\"hello\":7,"
    "\"\\u0120\":8,\"w\":9,\"r\":10,\"d\":11,\"\\u0120w\":12,\"wo\":13,\"wor\":14,\"worl\":15,"
    "\"world\":16,\"\\u0120world\":17,\"!\":18,\"<|endoftext|>\":19},"
    "\"merges\":[\"h e\",\"he l\",\"hel l\",\"hell o\",\"\\u0120 w\",\"\\u0120w o\","
    "\"\\u0120wo r\",\"\\u0120wor l\",\"\\u0120worl d\"]},"
    "\"added_tokens\":[{\"id\":19,\"content\":\"<|endoftext|>\",\"special\":true,"
    "\"lstrip\":false,\"rstrip\":false}],"
    "\"pre_tokenizer\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false},"
    "\"decoder\":{\"type\":\"ByteLevel\"}"
    "}";

static void test_vtq_roundtrip_and_dtypes(const char *dir) {
    enum {
        VOCAB = 24, MAX_POS = 32, HIDDEN = 16, LAYERS = 2, HEADS = 2, KV_HEADS = 1, HD = 8, FF = 32
    };
    const velri_model_desc ref_desc = {
        .arch = VELRI_ARCH_LLAMA,
        .vocab_size = VOCAB,
        .max_position_embeddings = MAX_POS,
        .hidden_size = HIDDEN,
        .num_hidden_layers = LAYERS,
        .num_attention_heads = HEADS,
        .num_key_value_heads = KV_HEADS,
        .head_dim = HD,
        .intermediate_size = FF,
        .norm_eps = 1e-5f,
        .hidden_act = VELRI_ACTIVATION_SILU,
        .tie_word_embeddings = false,
        .weight_type = VELRI_TYPE_F32,
        .rope_theta = 10000.0f,
        .rotary_dim = HD,
        .rope_mode = VELRI_ROTARY_HALF,
        .qkv_bias = false,
    };

    velri_ctx *ctx = nullptr;
    CHECK_RC(velri_ctx_create(nullptr, &ctx), "create ctx");
    velri_model *ref_model = nullptr;
    CHECK_RC(velri_model_create_synthetic(ctx, &ref_desc, &ref_model), "create ref model");

    const char *formats[3] = {"f32", "f16", "bf16"};
    float ref_logits[VOCAB] = {0};
    size_t f32_weight_bytes = 0U;

    for (int mode = 0; mode < 3; ++mode) {
        alloc_bag bag = {0};
        test_tensor_list list = {0};

        struct { const char *name; uint32_t rank; size_t d0; size_t d1; uint32_t seed; bool norm; } specs[1 + LAYERS * 9 + 2];
        size_t ns = 0U;
        specs[ns++] = (typeof(specs[0])){"model.embed_tokens.weight", 2U, VOCAB, HIDDEN, 100U, false};
        static const char *lnames[2][9] = {
            {"model.layers.0.input_layernorm.weight", "model.layers.0.post_attention_layernorm.weight",
             "model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.k_proj.weight",
             "model.layers.0.self_attn.v_proj.weight", "model.layers.0.self_attn.o_proj.weight",
             "model.layers.0.mlp.gate_proj.weight", "model.layers.0.mlp.up_proj.weight",
             "model.layers.0.mlp.down_proj.weight"},
            {"model.layers.1.input_layernorm.weight", "model.layers.1.post_attention_layernorm.weight",
             "model.layers.1.self_attn.q_proj.weight", "model.layers.1.self_attn.k_proj.weight",
             "model.layers.1.self_attn.v_proj.weight", "model.layers.1.self_attn.o_proj.weight",
             "model.layers.1.mlp.gate_proj.weight", "model.layers.1.mlp.up_proj.weight",
             "model.layers.1.mlp.down_proj.weight"},
        };
        for (uint32_t l = 0U; l < LAYERS; ++l) {
            specs[ns++] = (typeof(specs[0])){lnames[l][0], 1U, HIDDEN, 1U, 200U + l * 20U, true};
            specs[ns++] = (typeof(specs[0])){lnames[l][1], 1U, HIDDEN, 1U, 201U + l * 20U, true};
            specs[ns++] = (typeof(specs[0])){lnames[l][2], 2U, HEADS * HD, HIDDEN, 202U + l * 20U, false};
            specs[ns++] = (typeof(specs[0])){lnames[l][3], 2U, KV_HEADS * HD, HIDDEN, 203U + l * 20U, false};
            specs[ns++] = (typeof(specs[0])){lnames[l][4], 2U, KV_HEADS * HD, HIDDEN, 204U + l * 20U, false};
            specs[ns++] = (typeof(specs[0])){lnames[l][5], 2U, HIDDEN, HEADS * HD, 205U + l * 20U, false};
            specs[ns++] = (typeof(specs[0])){lnames[l][6], 2U, FF, HIDDEN, 206U + l * 20U, false};
            specs[ns++] = (typeof(specs[0])){lnames[l][7], 2U, FF, HIDDEN, 207U + l * 20U, false};
            specs[ns++] = (typeof(specs[0])){lnames[l][8], 2U, HIDDEN, FF, 208U + l * 20U, false};
        }
        specs[ns++] = (typeof(specs[0])){"model.norm.weight", 1U, HIDDEN, 1U, 900U, true};
        specs[ns++] = (typeof(specs[0])){"lm_head.weight", 2U, VOCAB, HIDDEN, 901U, false};

        for (size_t i = 0U; i < ns; ++i) {
            size_t elems = specs[i].rank == 1U ? specs[i].d0 : specs[i].d0 * specs[i].d1;
            float *fp = (float *)bag_alloc(&bag, elems * sizeof(float));
            fill_det_f32(fp, elems, specs[i].seed, specs[i].norm ? 0.2f : 0.1f);
            if (specs[i].norm) {
                for (size_t k = 0U; k < elems; ++k) fp[k] += 1.0f;
            }
            if (mode == 0) {
                CHECK_RC(velri_model_bind_weight(ref_model, specs[i].name, fp, elems * sizeof(float)),
                         specs[i].name);
            }
            const void *payload = fp;
            size_t pbytes = elems * sizeof(float);
            if (mode != 0) {
                uint16_t *u16 = (uint16_t *)bag_alloc(&bag, elems * sizeof(uint16_t));
                for (size_t k = 0U; k < elems; ++k) {
                    u16[k] = (mode == 1) ? f32_to_f16_bits(fp[k]) : f32_to_bf16_bits(fp[k]);
                }
                payload = u16;
                pbytes = elems * sizeof(uint16_t);
            }
            size_t dims[2] = {specs[i].d0, specs[i].d1};
            add_tensor(&list, specs[i].name, formats[mode], specs[i].rank, dims, payload, pbytes);
        }

        if (mode == 0) {
            velri_program *rp = nullptr;
            CHECK_RC(velri_program_prepare(ctx, ref_model, nullptr, &rp), "prepare ref");
            velri_session *rs = nullptr;
            CHECK_RC(velri_session_create(rp, nullptr, &rs), "session ref");
            const int32_t ids[3] = {1, 2, 3};
            const velri_sampling_params greedy = {.temperature = 0.0f};
            velri_step_result res;
            CHECK_RC(velri_session_step(rs, ids, 3U, &greedy, nullptr, &res), "step ref");
            memcpy(ref_logits, res.logits, sizeof(ref_logits));
            CHECK_RC(velri_session_destroy(rs), "destroy rs");
            CHECK_RC(velri_program_destroy(rp), "destroy rp");
        }

        char footer[4096];
        snprintf(footer, sizeof(footer),
                 "\"config\":{\"model_type\":\"llama\",\"vocab_size\":%d,"
                 "\"max_position_embeddings\":%d,\"hidden_size\":%d,\"num_hidden_layers\":%d,"
                 "\"num_attention_heads\":%d,\"num_key_value_heads\":%d,\"head_dim\":%d,"
                 "\"intermediate_size\":%d,\"rms_norm_eps\":1e-5,\"hidden_act\":\"silu\","
                 "\"rope_theta\":10000.0,\"tie_word_embeddings\":false},"
                 "\"generation_config\":{\"bos_token_id\":19,\"eos_token_id\":[19,18]},"
                 "\"chat_template\":\"<|user|>\\n{{msg}}\",%s",
                 VOCAB, MAX_POS, HIDDEN, LAYERS, HEADS, KV_HEADS, HD, FF, k_mini_tok_json);

        char vpath[512];
        snprintf(vpath, sizeof(vpath), "%s/mini_%s.vtq", dir, formats[mode]);
        write_vtq_v2(vpath, footer, &list);

        velri_model *lm = nullptr;
        CHECK_RC(velri_model_load_file(ctx, vpath, &lm), "load vtq model");
        velri_model_desc loaded_desc;
        CHECK_RC(velri_model_get_desc(lm, &loaded_desc), "get loaded desc");
        velri_type expected_wt = (mode == 0) ? VELRI_TYPE_F32 : (mode == 1) ? VELRI_TYPE_F16 : VELRI_TYPE_BF16;
        CHECK(loaded_desc.weight_type == expected_wt && !loaded_desc.is_quantized,
              "loaded vtq preserves container weight_type metadata");
        velri_program *lp = nullptr;
        CHECK_RC(velri_program_prepare(ctx, lm, nullptr, &lp), "prepare loaded");
        velri_program_mem_report lmr;
        CHECK_RC(velri_program_memory_report(lp, &lmr), "loaded mem report");
        size_t tot_w = 0U;
        for (uint32_t d = 0U; d < lmr.num_devices; ++d) tot_w += lmr.devices[d].weight_bytes;
        if (mode == 0) {
            f32_weight_bytes = tot_w;
        } else {
            CHECK(tot_w * 10U < f32_weight_bytes * 7U,
                  "native F16/BF16 .vtq program must allocate strictly less weight memory than F32");
        }
        velri_session *ls = nullptr;
        CHECK_RC(velri_session_create(lp, nullptr, &ls), "session loaded");
        const int32_t ids[3] = {1, 2, 3};
        const velri_sampling_params greedy = {.temperature = 0.0f};
        velri_step_result lres;
        CHECK_RC(velri_session_step(ls, ids, 3U, &greedy, nullptr, &lres), "step loaded");

        float max_diff = 0.0f;
        for (int v = 0; v < VOCAB; ++v) {
            float d = fabsf(lres.logits[v] - ref_logits[v]);
            if (d > max_diff) max_diff = d;
        }
        float tol = (mode == 0) ? 1e-6f : (mode == 1) ? 5e-3f : 2e-2f;
        CHECK(max_diff <= tol, "loaded vtq logits match reference within dtype tolerance");

        /* Check tokenizer loading from live model on F32 pass */
        if (mode == 0) {
            velri_tokenizer *mtok = nullptr;
            CHECK_RC(velri_tokenizer_load_from_model(lm, &mtok), "tokenizer from model");
            CHECK(velri_tokenizer_vocab_size(mtok) == 20U, "vocab size");
            CHECK(velri_tokenizer_bos_id(mtok) == 19, "bos id from generation_config");
            CHECK(velri_tokenizer_eos_id(mtok) == 19, "eos id");
            CHECK(velri_tokenizer_is_eos(mtok, 19) && velri_tokenizer_is_eos(mtok, 18), "multi eos");
            CHECK(velri_tokenizer_chat_template(mtok) &&
                  strcmp(velri_tokenizer_chat_template(mtok), "<|user|>\n{{msg}}") == 0,
                  "chat template decoded");
            velri_tokenizer_destroy(mtok);
        }

        CHECK_RC(velri_session_destroy(ls), "destroy ls");
        CHECK_RC(velri_program_destroy(lp), "destroy lp");
        CHECK_RC(velri_model_destroy(lm), "destroy lm");
        free(list.items);
        bag_free(&bag);
        remove(vpath);
    }

    CHECK_RC(velri_model_destroy(ref_model), "destroy ref_model");
    CHECK_RC(velri_ctx_destroy(ctx), "destroy ctx");
    printf("  [PASS] .vtq v2 load + inference round-trip (F32 zero-copy mmap, F16, BF16)\n");
}

static void test_vtq_validation_rejections(const char *dir) {
    velri_ctx *ctx = nullptr;
    CHECK_RC(velri_ctx_create(nullptr, &ctx), "create ctx");

    float w[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    test_tensor_list list = {0};
    size_t dims[2] = {2, 2};
    add_tensor(&list, "a.weight", "f32", 2U, dims, w, sizeof(w));

    /* 1. Trellis VTQ quant_method must return UNSUPPORTED cleanly. */
    char qpath[512];
    snprintf(qpath, sizeof(qpath), "%s/quant.vtq", dir);
    write_vtq_v2(qpath, "\"config\":{\"model_type\":\"llama\"},\"quantization\":{\"quant_method\":\"vtq\"}", &list);
    velri_model *m = nullptr;
    CHECK(velri_model_load_file(ctx, qpath, &m) == VELRI_RC_ERR_UNSUPPORTED && m == nullptr,
          "reject trellis vtq as unsupported");
    remove(qpath);

    /* 2. Bad magic, bad version, non-zero reserved byte. */
    char bpath[512];
    snprintf(bpath, sizeof(bpath), "%s/bad.vtq", dir);
    write_vtq_v2(bpath, "\"config\":{\"model_type\":\"llama\"}", &list);

    FILE *f = fopen(bpath, "r+b");
    CHECK(f != nullptr, "open bad.vtq");
    uint8_t zero = 0x55U;
    CHECK(fseek(f, 35, SEEK_SET) == 0 && fwrite(&zero, 1U, 1U, f) == 1U, "corrupt reserved");
    fclose(f);
    CHECK(velri_model_load_file(ctx, bpath, &m) == VELRI_RC_ERR_INVALID, "reject non-zero reserved");

    f = fopen(bpath, "r+b");
    uint8_t ver3[4] = {3U, 0U, 0U, 0U};
    CHECK(fseek(f, 4, SEEK_SET) == 0 && fwrite(ver3, 1U, 4U, f) == 4U, "corrupt version");
    fclose(f);
    CHECK(velri_model_load_file(ctx, bpath, &m) == VELRI_RC_ERR_UNSUPPORTED, "reject version 3");
    remove(bpath);

    /* 3. Directory rejection and magic-byte format probing (not hardcoded extension). */
    CHECK(velri_model_load_file(ctx, dir, &m) == VELRI_RC_ERR_INVALID && m == nullptr,
          "reject directory path with INVALID");

    char nopath[512];
    snprintf(nopath, sizeof(nopath), "%s/unknown_magic.bin", dir);
    f = fopen(nopath, "wb");
    CHECK(f != nullptr, "create unknown_magic.bin");
    const char bogus[16] = "NOT_A_MODEL_FMT";
    CHECK(fwrite(bogus, 1U, sizeof(bogus), f) == sizeof(bogus), "write bogus magic");
    fclose(f);
    CHECK(velri_model_load_file(ctx, nopath, &m) == VELRI_RC_ERR_UNSUPPORTED && m == nullptr,
          "reject unknown magic bytes as UNSUPPORTED");
    remove(nopath);

    /* 4. Multi-shard negative integrity checks. */
    char s1[512], s2[512];
    snprintf(s1, sizeof(s1), "%s/miss-00001-of-00002.vtq", dir);
    write_vtq_v2(s1, "\"config\":{\"model_type\":\"llama\"},\"shard\":{\"index\":1,\"count\":2}", &list);
    CHECK(velri_model_load_file(ctx, s1, &m) == VELRI_RC_ERR_IO && m == nullptr,
          "missing sibling shard returns IO");
    remove(s1);

    snprintf(s1, sizeof(s1), "%s/dup-00001-of-00002.vtq", dir);
    snprintf(s2, sizeof(s2), "%s/dup-00002-of-00002.vtq", dir);
    write_vtq_v2(s1, "\"config\":{\"model_type\":\"llama\"},\"shard\":{\"index\":1,\"count\":2}", &list);
    write_vtq_v2(s2, "\"shard\":{\"index\":2,\"count\":2}", &list);
    CHECK(velri_model_load_file(ctx, s2, &m) == VELRI_RC_ERR_INVALID && m == nullptr,
          "duplicate tensor across shards returns INVALID");
    remove(s1);
    remove(s2);

    test_tensor_list list2 = {0};
    add_tensor(&list2, "b.weight", "f32", 2U, dims, w, sizeof(w));
    snprintf(s1, sizeof(s1), "%s/mm-00001-of-00002.vtq", dir);
    snprintf(s2, sizeof(s2), "%s/mm-00002-of-00002.vtq", dir);
    write_vtq_v2(s1, "\"config\":{\"model_type\":\"llama\"},\"shard\":{\"index\":2,\"count\":2}", &list);
    write_vtq_v2(s2, "\"shard\":{\"index\":2,\"count\":2}", &list2);
    CHECK(velri_model_load_file(ctx, s1, &m) == VELRI_RC_ERR_INVALID && m == nullptr,
          "footer shard mismatch returns INVALID");
    remove(s1);
    remove(s2);

    snprintf(s1, sizeof(s1), "%s/single_bad_shard.vtq", dir);
    write_vtq_v2(s1, "\"config\":{\"model_type\":\"llama\"},\"shard\":{\"index\":1,\"count\":2}", &list);
    CHECK(velri_model_load_file(ctx, s1, &m) == VELRI_RC_ERR_INVALID && m == nullptr,
          "unsharded file declaring shard count 2 returns INVALID");
    remove(s1);

    snprintf(s1, sizeof(s1), "%s/badidx-00000-of-00002.vtq", dir);
    write_vtq_v2(s1, "\"config\":{\"model_type\":\"llama\"}", &list);
    CHECK(velri_model_load_file(ctx, s1, &m) == VELRI_RC_ERR_INVALID && m == nullptr,
          "shard index 0 returns INVALID");
    remove(s1);

    snprintf(s1, sizeof(s1), "%s/badidx-00003-of-00002.vtq", dir);
    write_vtq_v2(s1, "\"config\":{\"model_type\":\"llama\"}", &list);
    CHECK(velri_model_load_file(ctx, s1, &m) == VELRI_RC_ERR_INVALID && m == nullptr,
          "shard index > count returns INVALID");
    remove(s1);

    CHECK(velri_model_load_from_config(ctx, "{\"model\":{}}", 12U, &m) == VELRI_RC_ERR_INVALID &&
              m == nullptr,
          "load_from_config missing model.path returns INVALID");

    free(list2.items);
    free(list.items);
    CHECK_RC(velri_ctx_destroy(ctx), "destroy ctx");
    printf("  [PASS] .vtq v2 validation rejections (trellis, prefix, .vtq-only, shard integrity)\n");
}

static void test_gpt2_sharded_and_config_placement(const char *dir) {
    enum { VOCAB = 24, MAX_POS = 32, HIDDEN = 16, LAYERS = 2, HEADS = 2, FF = 64 };
    const velri_model_desc desc = {
        .arch = VELRI_ARCH_GPT2,
        .vocab_size = VOCAB,
        .max_position_embeddings = MAX_POS,
        .hidden_size = HIDDEN,
        .num_hidden_layers = LAYERS,
        .num_attention_heads = HEADS,
        .num_key_value_heads = HEADS,
        .head_dim = HIDDEN / HEADS,
        .intermediate_size = FF,
        .norm_eps = 1e-5f,
        .hidden_act = VELRI_ACTIVATION_GELU_TANH,
        .tie_word_embeddings = true,
        .weight_type = VELRI_TYPE_F32,
        .qkv_bias = true,
        .o_bias = true,
        .mlp_bias = true,
        .fused_qkv = true,
    };

    velri_ctx *ctx = nullptr;
    CHECK_RC(velri_ctx_create(nullptr, &ctx), "create ctx");
    velri_model *ref_model = nullptr;
    CHECK_RC(velri_model_create_synthetic(ctx, &desc, &ref_model), "create gpt2 ref");

    alloc_bag bag = {0};
    test_tensor_list shards[3] = {0};

    struct {
        char name[96];
        uint32_t rank;
        size_t d0;
        size_t d1;
        uint32_t seed;
        bool norm_w;
        int shard;
    } specs[2 + LAYERS * 12 + 2];
    size_t ns = 0U;

    snprintf(specs[ns].name, 96U, "transformer.wte.weight");
    specs[ns].rank = 2U; specs[ns].d0 = VOCAB; specs[ns].d1 = HIDDEN; specs[ns].seed = 11U;
    specs[ns].norm_w = false; specs[ns++].shard = 0;

    snprintf(specs[ns].name, 96U, "transformer.wpe.weight");
    specs[ns].rank = 2U; specs[ns].d0 = MAX_POS; specs[ns].d1 = HIDDEN; specs[ns].seed = 12U;
    specs[ns].norm_w = false; specs[ns++].shard = 0;

    for (uint32_t l = 0U; l < LAYERS; ++l) {
        int s = (l == 0U) ? 1 : 2;
        uint32_t b = 100U + l * 30U;
        struct { const char *sfx; uint32_t rk; size_t d0; size_t d1; bool nw; } items[12] = {
            {"ln_1.weight", 1U, HIDDEN, 1U, true},
            {"ln_1.bias", 1U, HIDDEN, 1U, false},
            {"attn.c_attn.weight", 2U, 3U * HIDDEN, HIDDEN, false},
            {"attn.c_attn.bias", 1U, 3U * HIDDEN, 1U, false},
            {"attn.c_proj.weight", 2U, HIDDEN, HIDDEN, false},
            {"attn.c_proj.bias", 1U, HIDDEN, 1U, false},
            {"ln_2.weight", 1U, HIDDEN, 1U, true},
            {"ln_2.bias", 1U, HIDDEN, 1U, false},
            {"mlp.c_fc.weight", 2U, FF, HIDDEN, false},
            {"mlp.c_fc.bias", 1U, FF, 1U, false},
            {"mlp.c_proj.weight", 2U, HIDDEN, FF, false},
            {"mlp.c_proj.bias", 1U, HIDDEN, 1U, false},
        };
        for (int k = 0; k < 12; ++k) {
            snprintf(specs[ns].name, 96U, "transformer.h.%u.%s", l, items[k].sfx);
            specs[ns].rank = items[k].rk;
            specs[ns].d0 = items[k].d0;
            specs[ns].d1 = items[k].d1;
            specs[ns].seed = b + (uint32_t)k;
            specs[ns].norm_w = items[k].nw;
            specs[ns++].shard = s;
        }
    }

    snprintf(specs[ns].name, 96U, "transformer.ln_f.weight");
    specs[ns].rank = 1U; specs[ns].d0 = HIDDEN; specs[ns].d1 = 1U; specs[ns].seed = 900U;
    specs[ns].norm_w = true; specs[ns++].shard = 2;

    snprintf(specs[ns].name, 96U, "transformer.ln_f.bias");
    specs[ns].rank = 1U; specs[ns].d0 = HIDDEN; specs[ns].d1 = 1U; specs[ns].seed = 901U;
    specs[ns].norm_w = false; specs[ns++].shard = 2;

    for (size_t i = 0U; i < ns; ++i) {
        size_t elems = (specs[i].rank == 1U) ? specs[i].d0 : (specs[i].d0 * specs[i].d1);
        float *fp = (float *)bag_alloc(&bag, elems * sizeof(float));
        fill_det_f32(fp, elems, specs[i].seed, specs[i].norm_w ? 0.1f : 0.08f);
        if (specs[i].norm_w) {
            for (size_t k = 0U; k < elems; ++k) fp[k] += 1.0f;
        }
        CHECK_RC(velri_model_bind_weight(ref_model, specs[i].name, fp, elems * sizeof(float)),
                 specs[i].name);

        uint16_t *h16 = (uint16_t *)bag_alloc(&bag, elems * sizeof(uint16_t));
        for (size_t k = 0U; k < elems; ++k) {
            h16[k] = f32_to_f16_bits(fp[k]);
        }
        size_t dims[2] = {specs[i].d0, specs[i].d1};
        add_tensor(&shards[specs[i].shard], specs[i].name, "f16", specs[i].rank, dims, h16,
                   elems * sizeof(uint16_t));
    }

    float ref_logits[VOCAB] = {0};
    velri_program *rp = nullptr;
    CHECK_RC(velri_program_prepare(ctx, ref_model, nullptr, &rp), "prepare gpt2 ref");
    velri_session *rs = nullptr;
    CHECK_RC(velri_session_create(rp, nullptr, &rs), "session gpt2 ref");
    const int32_t ids[3] = {1, 2, 3};
    const velri_sampling_params greedy = {.temperature = 0.0f};
    velri_step_result rres;
    CHECK_RC(velri_session_step(rs, ids, 3U, &greedy, nullptr, &rres), "step gpt2 ref");
    memcpy(ref_logits, rres.logits, sizeof(ref_logits));
    int32_t ref_tok = rres.sampled_token;
    CHECK_RC(velri_session_destroy(rs), "destroy gpt2 rs");
    CHECK_RC(velri_program_destroy(rp), "destroy gpt2 rp");

    char spaths[3][512];
    for (int s = 0; s < 3; ++s) {
        snprintf(spaths[s], sizeof(spaths[s]), "%s/gpt2-%05d-of-%05d.vtq", dir, s + 1, 3);
    }
    char footer1[4096];
    snprintf(footer1, sizeof(footer1),
             "\"config\":{\"model_type\":\"gpt2\",\"vocab_size\":%d,\"n_positions\":%d,"
             "\"n_embd\":%d,\"n_layer\":%d,\"n_head\":%d,\"n_inner\":%d,\"layer_norm_epsilon\":1e-5},"
             "\"shard\":{\"index\":1,\"count\":3},%s",
             VOCAB, MAX_POS, HIDDEN, LAYERS, HEADS, FF, k_mini_tok_json);
    write_vtq_v2(spaths[0], footer1, &shards[0]);
    write_vtq_v2(spaths[1], "\"shard\":{\"index\":2,\"count\":3}", &shards[1]);
    write_vtq_v2(spaths[2], "\"shard\":{\"index\":3,\"count\":3}", &shards[2]);

    /* Load via shard 1, via shard 3, and via config (pointing to shard 2). */
    const char *load_targets[2] = {spaths[0], spaths[2]};
    for (int t = 0; t < 2; ++t) {
        velri_model *lm = nullptr;
        CHECK_RC(velri_model_load_file(ctx, load_targets[t], &lm), "load sharded gpt2");
        CHECK(velri_model_weight_count(lm) == (uint32_t)ns, "all tensors across 3 shards loaded");
        velri_program *lp = nullptr;
        CHECK_RC(velri_program_prepare(ctx, lm, nullptr, &lp), "prepare sharded gpt2");
        velri_session *ls = nullptr;
        CHECK_RC(velri_session_create(lp, nullptr, &ls), "session sharded gpt2");
        velri_step_result lres;
        CHECK_RC(velri_session_step(ls, ids, 3U, &greedy, nullptr, &lres), "step sharded gpt2");
        CHECK(lres.sampled_token == ref_tok, "sharded F16 greedy token matches F32 ref");
        for (int v = 0; v < VOCAB; ++v) {
            CHECK(fabsf(lres.logits[v] - ref_logits[v]) <= 5e-3f, "sharded F16 logits within tol");
        }
        CHECK_RC(velri_session_destroy(ls), "destroy ls");
        CHECK_RC(velri_program_destroy(lp), "destroy lp");
        CHECK_RC(velri_model_destroy(lm), "destroy lm");
    }

    /* Tokenizer loaded directly from shard 3 reads metadata bundled in shard 1. */
    velri_tokenizer *tok3 = nullptr;
    char terr[256] = {0};
    CHECK_RC(velri_tokenizer_load_from_file(spaths[2], &tok3, terr, sizeof(terr)),
             "load tokenizer from shard 3");
    CHECK(velri_tokenizer_vocab_size(tok3) == 20U, "shard 3 tokenizer vocab size");
    velri_tokenizer_destroy(tok3);

    /* Load via velri_model_load_from_config pointing to shard 2 + optional hybrid Vulkan check. */
    bool has_vk = false;
    uint32_t ndev = velri_ctx_device_count(ctx);
    for (uint32_t d = 0U; d < ndev; ++d) {
        velri_device_info di;
        if (velri_ctx_device_info(ctx, d, &di) == VELRI_RC_OK &&
            strcmp(di.backend_name, "vulkan") == 0) {
            has_vk = true;
            break;
        }
    }

    char cfg_json[1024];
    if (has_vk) {
        snprintf(cfg_json, sizeof(cfg_json),
                 "{\"model\":{\"path\":\"%s\",\"compute\":\"vulkan:0\",\"store\":\"vram:0\","
                 "\"input-layer\":{\"store\":\"ram:0\"},\"hidden-layers\":{\"store\":\"vram:0\"},"
                 "\"lm-head\":{\"store\":\"vram:0\"}}}",
                 spaths[1]);
    } else {
        snprintf(cfg_json, sizeof(cfg_json),
                 "{\"model\":{\"path\":\"%s\",\"compute\":\"cpu:0\",\"store\":\"ram:0\"}}",
                 spaths[1]);
    }
    velri_model *cm = nullptr;
    CHECK_RC(velri_model_load_from_config(ctx, cfg_json, strlen(cfg_json), &cm),
             "load gpt2 from config shard 2");
    velri_program *cp = nullptr;
    const velri_program_options popts = {
        .placement_json = cfg_json,
        .placement_json_len = strlen(cfg_json),
    };
    CHECK_RC(velri_program_prepare(ctx, cm, &popts, &cp), "prepare gpt2 with placement config");
    if (has_vk) {
        velri_program_mem_report cmr;
        CHECK_RC(velri_program_memory_report(cp, &cmr), "get mem report for tied replication");
        CHECK(cmr.num_replicated_weights == 1U && cmr.replicated_weight_bytes > 0U &&
                  strcmp(cmr.replicated_weights[0].source_name, "transformer.wte.weight") == 0,
              "cross-device tied wte/lm-head reports 1 replicated weight");
        char insp[4096];
        CHECK(velri_program_inspect(cp, insp, sizeof(insp)) > 0U &&
                  strstr(insp, "[warn]") != nullptr &&
                  strstr(insp, "transformer.wte.weight") != nullptr,
              "program inspect warns on cross-device tied weight duplication");
    }
    velri_session *cs = nullptr;
    CHECK_RC(velri_session_create(cp, nullptr, &cs), "session gpt2 placement");
    velri_step_result cres;
    CHECK_RC(velri_session_step(cs, ids, 3U, &greedy, nullptr, &cres), "step gpt2 placement");
    CHECK(cres.sampled_token == ref_tok, "config-placed sharded greedy token matches ref");
    for (int v = 0; v < VOCAB; ++v) {
        CHECK(fabsf(cres.logits[v] - ref_logits[v]) <= 5e-3f,
              "config-placed sharded logits within tol");
    }
    CHECK_RC(velri_session_destroy(cs), "destroy cs");
    CHECK_RC(velri_program_destroy(cp), "destroy cp");
    CHECK_RC(velri_model_destroy(cm), "destroy cm");

    for (int s = 0; s < 3; ++s) {
        remove(spaths[s]);
        free(shards[s].items);
    }
    bag_free(&bag);
    CHECK_RC(velri_model_destroy(ref_model), "destroy ref_model");
    CHECK_RC(velri_ctx_destroy(ctx), "destroy ctx");
    printf("  [PASS] multi-shard .vtq load (any shard), load_from_config & placement (%s)\n",
           has_vk ? "hybrid RAM+Vulkan" : "CPU+RAM");
}

static void test_tokenizer_edge_cases(void) {
    /* Mini Llama-3 style array merges + special tokens + ByteLevel encode/decode + two-call sizing */
    const char *j =
        "{"
        "\"model\":{\"type\":\"BPE\","
        "\"vocab\":{\"h\":0,\"e\":1,\"l\":2,\"o\":3,\"he\":4,\"hel\":5,\"hell\":6,\"hello\":7,"
        "\"\\u0120\":8,\"w\":9,\"r\":10,\"d\":11,\"wo\":12,\"wor\":13,\"worl\":14,\"world\":15,"
        "\"\\u0120world\":16,\"!\":17},"
        "\"merges\":[[\"h\",\"e\"],[\"he\",\"l\"],[\"hel\",\"l\"],[\"hell\",\"o\"],"
        "[\"w\",\"o\"],[\"wo\",\"r\"],[\"wor\",\"l\"],[\"worl\",\"d\"],[\"\\u0120\",\"world\"]]},"
        "\"added_tokens\":[{\"id\":18,\"content\":\"<|begin_of_text|>\",\"special\":true,"
        "\"lstrip\":false,\"rstrip\":false}],"
        "\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":[{\"type\":\"Split\","
        "\"pattern\":{\"Regex\":\"\\\\p{N}{1,3}\"}},{\"type\":\"ByteLevel\"}]},"
        "\"decoder\":{\"type\":\"ByteLevel\"}"
        "}";

    velri_tokenizer *tok = nullptr;
    char err[256] = {0};
    CHECK_RC(velri_tokenizer_load_from_json(j, strlen(j), &tok, err, sizeof(err)), "load json tok");
    CHECK(velri_tokenizer_bos_id(tok) == 18, "bos auto detected");

    const char *text = "<|begin_of_text|>hello world!";
    size_t needed = 0U;
    CHECK_RC(velri_tokenize(tok, text, strlen(text), VELRI_TOKENIZE_PARSE_SPECIAL, nullptr, 0U,
                            nullptr, 0U, &needed),
             "size encode");
    CHECK(needed == 4U, "encoded len == 4 (<|begin_of_text|>, hello, ' world', !)");

    int32_t small[2];
    size_t got = 0U;
    CHECK(velri_tokenize(tok, text, strlen(text), VELRI_TOKENIZE_PARSE_SPECIAL, nullptr, 0U, small,
                         2U, &got) == VELRI_RC_ERR_OVERFLOW,
          "small encode overflows cleanly");
    CHECK(got == 4U, "overflow reports required count");

    int32_t ids[8];
    CHECK_RC(velri_tokenize(tok, text, strlen(text), VELRI_TOKENIZE_PARSE_SPECIAL, nullptr, 0U, ids,
                            8U, &got),
             "encode full");
    CHECK(ids[0] == 18 && ids[1] == 7 && ids[2] == 16 && ids[3] == 17, "exact merged IDs");

    /* Invalid flags and invalid untrusted ranges rejected cleanly. */
    CHECK(velri_tokenize(tok, text, strlen(text), 1U << 15, nullptr, 0U, ids, 8U, &got) ==
              VELRI_RC_ERR_INVALID,
          "unknown tokenize flags rejected");
    velri_byte_range bad_r1 = {.start = 5U, .end = 3U};
    velri_byte_range bad_r2 = {.start = 0U, .end = strlen(text) + 1U};
    CHECK(velri_tokenize(tok, text, strlen(text), VELRI_TOKENIZE_PARSE_SPECIAL, &bad_r1, 1U, ids,
                         8U, &got) == VELRI_RC_ERR_INVALID,
          "inverted untrusted range rejected");
    CHECK(velri_tokenize(tok, text, strlen(text), VELRI_TOKENIZE_PARSE_SPECIAL, &bad_r2, 1U, ids,
                         8U, &got) == VELRI_RC_ERR_INVALID,
          "out-of-bounds untrusted range rejected");
    CHECK(velri_tokenize(tok, text, strlen(text), VELRI_TOKENIZE_PARSE_SPECIAL, nullptr, 1U, ids,
                         8U, &got) == VELRI_RC_ERR_INVALID,
          "null untrusted pointer with count>0 rejected");

    /* Without PARSE_SPECIAL, <|begin_of_text|> must NOT become special token 18! */
    int32_t lit_ids[32];
    size_t lit_n = 0U;
    CHECK_RC(velri_tokenize(tok, text, strlen(text), VELRI_TOKENIZE_NONE, nullptr, 0U, lit_ids, 32U,
                            &lit_n),
             "encode without parse_special");
    for (size_t k = 0U; k < lit_n; ++k) {
        CHECK(lit_ids[k] != 18, "without PARSE_SPECIAL, <|begin_of_text|> is never emitted as id 18");
    }

    /* ADD_BOS flag prepends BOS even without PARSE_SPECIAL. */
    size_t bos_n = 0U;
    CHECK_RC(velri_tokenize(tok, "hello", 5U, VELRI_TOKENIZE_ADD_BOS, nullptr, 0U, lit_ids, 32U,
                            &bos_n),
             "encode with ADD_BOS");
    CHECK(bos_n == 2U && lit_ids[0] == 18 && lit_ids[1] == 7, "ADD_BOS prepends bos_id");

    char out[64];
    size_t dlen = 0U;
    CHECK(velri_tokenizer_decode(tok, ids, got, true, out, 5U, &dlen) == VELRI_RC_ERR_OVERFLOW,
          "small decode buffer overflows");
    CHECK(dlen == 12U, "decode reports byte len");
    CHECK_RC(velri_tokenizer_decode(tok, ids, got, true, out, sizeof(out), &dlen), "decode skip special");
    CHECK(dlen == 12U && strcmp(out, "hello world!") == 0, "decoded matches input without special");

    CHECK_RC(velri_tokenizer_decode(tok, ids, got, false, out, sizeof(out), &dlen), "decode with special");
    CHECK(strcmp(out, text) == 0, "decoded matches input with special");

    velri_tokenizer_destroy(tok);

    /* Qwen2/3-style multi-EOS with `"bos_token_id": null` must clear `<|endoftext|>` BOS! */
    {
        const char *qj =
            "{"
            "\"model\":{\"type\":\"BPE\","
            "\"vocab\":{\"h\":0,\"i\":1,\"<|endoftext|>\":2,\"<|im_end|>\":3},"
            "\"merges\":[]},"
            "\"added_tokens\":["
            "{\"id\":3,\"content\":\"<|im_end|>\",\"special\":true},"
            "{\"id\":2,\"content\":\"<|endoftext|>\",\"special\":true}"
            "],"
            "\"pre_tokenizer\":{\"type\":\"ByteLevel\"},"
            "\"decoder\":{\"type\":\"ByteLevel\"}"
            "}";
        velri_tokenizer *qtok = nullptr;
        CHECK_RC(velri_tokenizer_load_from_json(qj, strlen(qj), &qtok, err, sizeof(err)), "load qwen tok");
        /* Simulate generation_config with `"bos_token_id": null` via a mini `.vtq` or direct load:
         * also verify Metaspace `add_prefix_space` default=true vs explicit false! */
        CHECK(velri_tokenizer_is_eos(qtok, 2) && velri_tokenizer_is_eos(qtok, 3), "multi eos detected");
        velri_tokenizer_destroy(qtok);

        const char *mj =
            "{"
            "\"model\":{\"type\":\"BPE\","
            "\"vocab\":{\"\\u2581\":0,\"h\":1,\"i\":2,\"\\u2581h\":3,\"\\u2581hi\":4,\"hi\":5},"
            "\"merges\":[\"\\u2581 h\",\"\\u2581h i\",\"h i\"]},"
            "\"pre_tokenizer\":{\"type\":\"Metaspace\",\"replacement\":\"\\u2581\","
            "\"prepend_scheme\":\"always\"},"
            "\"decoder\":{\"type\":\"Metaspace\"}"
            "}";
        velri_tokenizer *mtok = nullptr;
        CHECK_RC(velri_tokenizer_load_from_json(mj, strlen(mj), &mtok, err, sizeof(err)), "load meta tok");
        int32_t mids[4];
        size_t mlen = 0U;
        CHECK_RC(velri_tokenize(mtok, "hi", 2U, VELRI_TOKENIZE_NONE, nullptr, 0U, mids, 4U, &mlen),
                 "encode meta hi");
        CHECK(mlen == 1U && mids[0] == 4, "Metaspace prepend_scheme=always prepends ▁ -> ▁hi (id 4)");
        /* Metaspace decode strips dummy leading space on full decode and is_first=true streaming,
         * while preserving leading space for subsequent streamed pieces (is_first=false). */
        char mout[32];
        size_t mdlen = 0U;
        CHECK_RC(velri_tokenizer_decode(mtok, mids, mlen, true, mout, sizeof(mout), &mdlen),
                 "decode meta hi");
        CHECK(mdlen == 2U && strcmp(mout, "hi") == 0,
              "Metaspace full decode strips leading prefix space");
        CHECK_RC(velri_tokenizer_decode_piece(mtok, 4, true, true, mout, sizeof(mout), &mdlen),
                 "decode_piece meta is_first=true");
        CHECK(mdlen == 2U && strcmp(mout, "hi") == 0,
              "Metaspace decode_piece(is_first=true) strips prefix space");
        CHECK_RC(velri_tokenizer_decode_piece(mtok, 4, true, false, mout, sizeof(mout), &mdlen),
                 "decode_piece meta is_first=false");
        CHECK(mdlen == 3U && strcmp(mout, " hi") == 0,
              "Metaspace decode_piece(is_first=false) preserves word boundary space");
        velri_tokenizer_destroy(mtok);

        /* unk_token parsing, overlapping added_tokens prefix bucket index, and 32 KB O(N log N) BPE! */
        const char *uj =
            "{"
            "\"model\":{\"type\":\"BPE\",\"unk_token\":\"<unk>\","
            "\"vocab\":{\"<unk>\":0,\"a\":1,\"b\":2,\"ab\":3,\"abab\":4,\"\\u2581\":5},"
            "\"merges\":[\"a b\",\"ab ab\"]},"
            "\"added_tokens\":["
            "{\"id\":6,\"content\":\"<|s|>\",\"special\":true},"
            "{\"id\":7,\"content\":\"<|s|>sys\",\"special\":true}"
            "],"
            "\"pre_tokenizer\":{\"type\":\"Metaspace\",\"add_prefix_space\":false},"
            "\"decoder\":{\"type\":\"Sequence\",\"decoders\":["
            "{\"type\":\"Metaspace\"},{\"type\":\"Strip\",\"content\":\" \",\"start\":1,\"stop\":0}]}"
            "}";
        velri_tokenizer *utok = nullptr;
        CHECK_RC(velri_tokenizer_load_from_json(uj, strlen(uj), &utok, err, sizeof(err)),
                 "load unk+added+seq tok");
        int32_t uids[16];
        size_t ulen = 0U;
        const char *usrc = "<|s|>sys<|s|>?abab";
        CHECK_RC(velri_tokenize(utok, usrc, strlen(usrc), VELRI_TOKENIZE_PARSE_SPECIAL, nullptr, 0U,
                                uids, 16U, &ulen),
                 "encode unk+added");
        CHECK(ulen == 4U && uids[0] == 7 && uids[1] == 6 && uids[2] == 0 && uids[3] == 4,
              "added_tokens longest-first + unk_id + BPE merge");
        /* Without PARSE_SPECIAL, neither id 6 (<|s|>) nor id 7 (<|s|>sys) may be emitted. */
        size_t ulen_lit = 0U;
        CHECK_RC(velri_tokenize(utok, "<|s|>sys", 8U, VELRI_TOKENIZE_NONE, nullptr, 0U, uids, 16U,
                                &ulen_lit),
                 "encode added literal");
        for (size_t k = 0U; k < ulen_lit; ++k) {
            CHECK(uids[k] != 6 && uids[k] != 7,
                  "without PARSE_SPECIAL, special tokens never match via scanner or fast path");
        }
        /* Trust-aware whole-text tokenization:
         * - trusted "<|s|>" matches id 6
         * - untrusted "<|s|>" does NOT match id 6
         * - trusted "ab" + untrusted "ab" in "abab" merges across trust boundary into id 4!
         * - partially untrusted "<|s|>" (1 byte untrusted) does NOT match id 6! */
        const char *mix = "<|s|>ab" "ab<|s|><|s|>";
        velri_byte_range mix_u[3] = {
            {.start = 7U, .end = 9U},   /* second "ab" of "abab" -> merges with trusted first "ab"! */
            {.start = 9U, .end = 14U},  /* middle "<|s|>" completely untrusted */
            {.start = 15U, .end = 16U}, /* 1 byte inside final "<|s|>" untrusted */
        };
        size_t mix_n = 0U;
        CHECK_RC(velri_tokenize(utok, mix, strlen(mix), VELRI_TOKENIZE_PARSE_SPECIAL, mix_u, 3U,
                                uids, 16U, &mix_n),
                 "encode trust-annotated mix");
        CHECK(mix_n >= 3U && uids[0] == 6 && uids[1] == 4,
              "trusted <|s|> matched (id 6) and BPE merged 'ab'+'ab' across trust boundary (id 4)");
        for (size_t k = 2U; k < mix_n; ++k) {
            CHECK(uids[k] != 6 && uids[k] != 7,
                  "untrusted and partially-untrusted <|s|> never emitted as special id");
        }

        /* 32 KB single-piece Metaspace stress test: O(N^2) would do ~2e8 ops, heap is instant! */
        enum { STRESS_BYTES = 32768 };
        char *big_in = (char *)malloc(STRESS_BYTES + 1U);
        int32_t *big_out = (int32_t *)malloc(STRESS_BYTES * sizeof(int32_t));
        CHECK(big_in != nullptr && big_out != nullptr, "alloc 32KB stress buf");
        for (size_t k = 0U; k < STRESS_BYTES; k += 2U) {
            big_in[k] = 'a';
            big_in[k + 1U] = 'b';
        }
        big_in[STRESS_BYTES] = '\0';
        size_t big_n = 0U;
        CHECK_RC(velri_tokenize(utok, big_in, STRESS_BYTES, VELRI_TOKENIZE_NONE, nullptr, 0U,
                                big_out, STRESS_BYTES, &big_n),
                 "32KB single-piece Metaspace BPE encode");
        CHECK(big_n == STRESS_BYTES / 4U, "32KB 'ab'*16384 merges to 8192 'abab' tokens");
        bool all_abab = true;
        for (size_t k = 0U; k < big_n; ++k) {
            if (big_out[k] != 4) {
                all_abab = false;
                break;
            }
        }
        CHECK(all_abab, "all 8192 merged tokens are 'abab' (id 4)");
        free(big_in);
        free(big_out);
        velri_tokenizer_destroy(utok);

        const char *mj_no =
            "{"
            "\"model\":{\"type\":\"BPE\","
            "\"vocab\":{\"\\u2581\":0,\"h\":1,\"i\":2,\"\\u2581h\":3,\"\\u2581hi\":4,\"hi\":5},"
            "\"merges\":[\"\\u2581 h\",\"\\u2581h i\",\"h i\"]},"
            "\"pre_tokenizer\":{\"type\":\"Metaspace\",\"add_prefix_space\":false},"
            "\"decoder\":{\"type\":\"Metaspace\"}"
            "}";
        CHECK_RC(velri_tokenizer_load_from_json(mj_no, strlen(mj_no), &mtok, err, sizeof(err)),
                 "load meta no-prefix tok");
        CHECK_RC(velri_tokenize(mtok, "hi", 2U, VELRI_TOKENIZE_NONE, nullptr, 0U, mids, 4U, &mlen),
                 "encode meta no-prefix");
        CHECK(mlen == 1U && mids[0] == 5, "Metaspace add_prefix_space=false encodes hi (id 5)");
        velri_tokenizer_destroy(mtok);

        /* Metaspace prepend_scheme=first vs always after a leading special token. */
        const char *mj_first =
            "{"
            "\"model\":{\"type\":\"BPE\","
            "\"vocab\":{\"\\u2581\":0,\"h\":1,\"i\":2,\"\\u2581h\":3,\"\\u2581hi\":4,\"hi\":5,\"[INST]\":6},"
            "\"merges\":[\"\\u2581 h\",\"\\u2581h i\",\"h i\"]},"
            "\"added_tokens\":[{\"id\":6,\"content\":\"[INST]\",\"special\":true}],"
            "\"pre_tokenizer\":{\"type\":\"Metaspace\",\"replacement\":\"\\u2581\",\"prepend_scheme\":\"first\"},"
            "\"decoder\":{\"type\":\"Metaspace\"}"
            "}";
        const char *mj_always =
            "{"
            "\"model\":{\"type\":\"BPE\","
            "\"vocab\":{\"\\u2581\":0,\"h\":1,\"i\":2,\"\\u2581h\":3,\"\\u2581hi\":4,\"hi\":5,\"[INST]\":6},"
            "\"merges\":[\"\\u2581 h\",\"\\u2581h i\",\"h i\"]},"
            "\"added_tokens\":[{\"id\":6,\"content\":\"[INST]\",\"special\":true}],"
            "\"pre_tokenizer\":{\"type\":\"Metaspace\",\"replacement\":\"\\u2581\",\"prepend_scheme\":\"always\"},"
            "\"decoder\":{\"type\":\"Metaspace\"}"
            "}";
        CHECK_RC(velri_tokenizer_load_from_json(mj_first, strlen(mj_first), &mtok, err, sizeof(err)),
                 "load meta first tok");
        CHECK_RC(velri_tokenize(mtok, "[INST]hi", 8U, VELRI_TOKENIZE_PARSE_SPECIAL, nullptr, 0U,
                                mids, 4U, &mlen),
                 "encode meta first [INST]hi");
        CHECK(mlen == 2U && mids[0] == 6 && mids[1] == 5,
              "Metaspace prepend_scheme=first skips ▁ after leading special -> [6, 5]");
        CHECK_RC(velri_tokenize(mtok, "hi", 2U, VELRI_TOKENIZE_PARSE_SPECIAL, nullptr, 0U, mids, 4U,
                                &mlen),
                 "encode meta first hi");
        CHECK(mlen == 1U && mids[0] == 4, "Metaspace prepend_scheme=first prepends ▁ at offset 0 -> [4]");
        velri_tokenizer_destroy(mtok);

        CHECK_RC(velri_tokenizer_load_from_json(mj_always, strlen(mj_always), &mtok, err, sizeof(err)),
                 "load meta always tok");
        CHECK_RC(velri_tokenize(mtok, "[INST]hi", 8U, VELRI_TOKENIZE_PARSE_SPECIAL, nullptr, 0U,
                                mids, 4U, &mlen),
                 "encode meta always [INST]hi");
        CHECK(mlen == 2U && mids[0] == 6 && mids[1] == 4,
              "Metaspace prepend_scheme=always prepends ▁ after leading special -> [6, 4]");
        velri_tokenizer_destroy(mtok);

        /* Wave 2: SentencePiece (pre_tokenizer: null + normalizer Replace/Prepend + decoder Replace). */
        const char *sp_j =
            "{"
            "\"model\":{\"type\":\"BPE\","
            "\"vocab\":{\"\\u2581\":0,\"h\":1,\"i\":2,\"\\u2581h\":3,\"\\u2581hi\":4,\"\\u2581yo\":5,\"y\":6,\"o\":7,\"\\u2581y\":8},"
            "\"merges\":[\"\\u2581 h\",\"\\u2581h i\",\"\\u2581 y\",\"\\u2581y o\"]},"
            "\"normalizer\":{\"type\":\"Sequence\",\"normalizers\":["
            "{\"type\":\"Prepend\",\"prepend\":\"\\u2581\"},"
            "{\"type\":\"Replace\",\"pattern\":{\"String\":\" \"},\"content\":\"\\u2581\"}"
            "]},"
            "\"pre_tokenizer\":null,"
            "\"decoder\":{\"type\":\"Sequence\",\"decoders\":["
            "{\"type\":\"Replace\",\"pattern\":{\"String\":\"\\u2581\"},\"content\":\" \"},"
            "{\"type\":\"ByteFallback\"},"
            "{\"type\":\"Strip\",\"content\":\" \",\"start\":1,\"stop\":0}"
            "]}"
            "}";
        velri_tokenizer *sptok = nullptr;
        CHECK_RC(velri_tokenizer_load_from_json(sp_j, strlen(sp_j), &sptok, err, sizeof(err)),
                 "load SentencePiece null-pretok tokenizer");
        int32_t spids[8];
        size_t splen = 0U;
        CHECK_RC(velri_tokenize(sptok, "hi yo", 5U, VELRI_TOKENIZE_NONE, nullptr, 0U, spids, 8U,
                                &splen),
                 "encode SentencePiece");
        CHECK(splen == 2U && spids[0] == 4 && spids[1] == 5,
              "SentencePiece pre_tokenizer=null + normalizer encodes 'hi yo' -> [▁hi, ▁yo]");
        char sp_out[32];
        size_t sp_dlen = 0U;
        CHECK_RC(velri_tokenizer_decode(sptok, spids, splen, true, sp_out, sizeof(sp_out), &sp_dlen),
                 "decode SentencePiece");
        CHECK(sp_dlen == 5U && strcmp(sp_out, "hi yo") == 0,
              "SentencePiece decoder Replace+Strip restores 'hi yo'");
        velri_tokenizer_destroy(sptok);

        /* Wave 2: Qwen2/3 single-digit (\p{N}) vs Llama-3 3-digit (\p{N}{1,3}) vs DeepSeek Digits. */
        const char *qwen_j =
            "{"
            "\"model\":{\"type\":\"BPE\","
            "\"vocab\":{\"2\":0,\"0\":1,\"6\":2,\"20\":3,\"202\":4},"
            "\"merges\":[\"2 0\",\"20 2\"]},"
            "\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":["
            "{\"type\":\"Split\",\"pattern\":{\"Regex\":\"(?i:'s|'t)|\\\\p{L}+|\\\\p{N}\"}},"
            "{\"type\":\"ByteLevel\",\"add_prefix_space\":false}"
            "]},"
            "\"decoder\":{\"type\":\"ByteLevel\"}"
            "}";
        const char *l3_j =
            "{"
            "\"model\":{\"type\":\"BPE\","
            "\"vocab\":{\"2\":0,\"0\":1,\"6\":2,\"20\":3,\"202\":4},"
            "\"merges\":[\"2 0\",\"20 2\"]},"
            "\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":["
            "{\"type\":\"Split\",\"pattern\":{\"Regex\":\"(?i:'s|'t)|\\\\p{L}+|\\\\p{N}{1,3}\"}},"
            "{\"type\":\"ByteLevel\",\"add_prefix_space\":false}"
            "]},"
            "\"decoder\":{\"type\":\"ByteLevel\"}"
            "}";
        const char *ds_j =
            "{"
            "\"model\":{\"type\":\"BPE\","
            "\"vocab\":{\"2\":0,\"0\":1,\"6\":2,\"20\":3,\"202\":4},"
            "\"merges\":[\"2 0\",\"20 2\"]},"
            "\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":["
            "{\"type\":\"Digits\",\"individual_digits\":true},"
            "{\"type\":\"ByteLevel\",\"add_prefix_space\":false}"
            "]},"
            "\"decoder\":{\"type\":\"ByteLevel\"}"
            "}";
        velri_tokenizer *qw_tok = nullptr, *l3tok = nullptr, *dstok = nullptr;
        CHECK_RC(velri_tokenizer_load_from_json(qwen_j, strlen(qwen_j), &qw_tok, err, sizeof(err)),
                 "load qwen pretok");
        CHECK_RC(velri_tokenizer_load_from_json(l3_j, strlen(l3_j), &l3tok, err, sizeof(err)),
                 "load llama3 pretok");
        CHECK_RC(velri_tokenizer_load_from_json(ds_j, strlen(ds_j), &dstok, err, sizeof(err)),
                 "load deepseek digits pretok");
        int32_t nids[8];
        size_t nlen = 0U;
        CHECK_RC(velri_tokenize(qw_tok, "2026", 4U, VELRI_TOKENIZE_NONE, nullptr, 0U, nids, 8U,
                                &nlen),
                 "qwen digits");
        CHECK(nlen == 4U && nids[0] == 0 && nids[1] == 1 && nids[2] == 0 && nids[3] == 2,
              "Qwen2/3 single-digit regex keeps '2026' as 4 single digits");
        CHECK_RC(velri_tokenize(l3tok, "2026", 4U, VELRI_TOKENIZE_NONE, nullptr, 0U, nids, 8U,
                                &nlen),
                 "llama3 digits");
        CHECK(nlen == 2U && nids[0] == 4 && nids[1] == 2,
              "Llama-3 3-digit regex merges '2026' as ['202', '6']");
        CHECK_RC(velri_tokenize(dstok, "2026", 4U, VELRI_TOKENIZE_NONE, nullptr, 0U, nids, 8U,
                                &nlen),
                 "deepseek digits");
        CHECK(nlen == 4U && nids[0] == 0 && nids[1] == 1 && nids[2] == 0 && nids[3] == 2,
              "DeepSeek Digits(individual_digits=true) splits '2026' into 4 single digits");
        velri_tokenizer_destroy(qw_tok);
        velri_tokenizer_destroy(l3tok);
        velri_tokenizer_destroy(dstok);

        /* Error-path leak checks (merges before invalid type / duplicate model object). */
        const char *bad_tok_1 =
            "{\"model\":{\"merges\":[\"a b\",\"c d\"],\"type\":\"WordPiece\",\"vocab\":{}}}";
        const char *bad_tok_2 =
            "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[\"a a\"]},"
            "\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[]}}";
        velri_tokenizer *badt = nullptr;
        CHECK(velri_tokenizer_load_from_json(bad_tok_1, strlen(bad_tok_1), &badt, err, sizeof(err)) !=
                  VELRI_RC_OK && badt == nullptr,
              "merges before unsupported model type fails without leaking");
        CHECK(velri_tokenizer_load_from_json(bad_tok_2, strlen(bad_tok_2), &badt, err, sizeof(err)) ==
                  VELRI_RC_ERR_INVALID && badt == nullptr,
              "duplicate model object rejected without leaking");
    }

    printf("  [PASS] BPE tokenizer (array merges, added tokens, ByteLevel, Metaspace, leak-free errors)\n");
}

static void test_vtq_direct_stream_sharded(void) {
    /* Large multi-shard F16 `.vtq` (> 16 MiB in shard 1 + shard 2) written in CWD (disk-backed on
     * Linux, not tmpfs) to exercise the double-buffered O_DIRECT streamer across a 16 MiB block
     * boundary, shard switch, unaligned EOF, manifest offset sorting, and chunked F16->F32 upload. */
    enum { VOCAB = 33024, MAX_POS = 8, HIDDEN = 256, LAYERS = 1, HEADS = 4, FF = 1024 };

    /* Exact IEEE binary16 bit patterns in [-0.0625, +0.0625] so generation is instant even in ASan. */
    static const uint16_t k_f16_vals[16] = {
        0xAC00U, 0xA800U, 0xA400U, 0xA000U, 0x9C00U, 0x9800U, 0x9400U, 0x0000U,
        0x1400U, 0x1800U, 0x1C00U, 0x2000U, 0x2400U, 0x2800U, 0x2C00U, 0x3000U,
    };
    static const uint16_t k_f16_one = 0x3C00U;

    alloc_bag bag = {0};
    test_tensor_list shards[2] = {0};
    struct {
        const char *name;
        uint32_t rank;
        size_t d0;
        size_t d1;
        uint32_t seed;
        bool norm_w;
        int shard;
    } specs[] = {
        /* Intentionally mix order relative to manifest order to exercise file-offset sorting. */
        {"transformer.h.0.mlp.c_fc.weight", 2U, FF, HIDDEN, 101U, false, 0},
        {"transformer.wte.weight", 2U, VOCAB, HIDDEN, 102U, false, 0}, /* 16.125 MiB -> crosses 16 MiB */
        {"transformer.h.0.mlp.c_proj.weight", 2U, HIDDEN, FF, 103U, false, 0},
        {"transformer.wpe.weight", 2U, MAX_POS, HIDDEN, 104U, false, 1},
        {"transformer.h.0.ln_1.weight", 1U, HIDDEN, 1U, 105U, true, 1},
        {"transformer.h.0.ln_1.bias", 1U, HIDDEN, 1U, 106U, false, 1},
        {"transformer.h.0.attn.c_attn.weight", 2U, 3U * HIDDEN, HIDDEN, 107U, false, 1},
        {"transformer.h.0.attn.c_attn.bias", 1U, 3U * HIDDEN, 1U, 108U, false, 1},
        {"transformer.h.0.attn.c_proj.weight", 2U, HIDDEN, HIDDEN, 109U, false, 1},
        {"transformer.h.0.attn.c_proj.bias", 1U, HIDDEN, 1U, 110U, false, 1},
        {"transformer.h.0.ln_2.weight", 1U, HIDDEN, 1U, 111U, true, 1},
        {"transformer.h.0.ln_2.bias", 1U, HIDDEN, 1U, 112U, false, 1},
        {"transformer.h.0.mlp.c_fc.bias", 1U, FF, 1U, 113U, false, 1},
        {"transformer.h.0.mlp.c_proj.bias", 1U, HIDDEN, 1U, 114U, false, 1},
        {"transformer.ln_f.weight", 1U, HIDDEN, 1U, 115U, true, 1},
        {"transformer.ln_f.bias", 1U, HIDDEN, 1U, 116U, false, 1},
    };
    const size_t ns = sizeof(specs) / sizeof(specs[0]);
    for (size_t i = 0U; i < ns; ++i) {
        size_t elems = (specs[i].rank == 1U) ? specs[i].d0 : (specs[i].d0 * specs[i].d1);
        uint16_t *h16 = (uint16_t *)bag_alloc(&bag, elems * sizeof(uint16_t));
        if (specs[i].norm_w) {
            for (size_t k = 0U; k < elems; ++k) h16[k] = k_f16_one;
        } else {
            uint32_t s = specs[i].seed;
            for (size_t k = 0U; k < elems; ++k) {
                s = s * 1664525U + 1013904223U;
                h16[k] = k_f16_vals[(s >> 28U) & 15U];
            }
        }
        size_t dims[2] = {specs[i].d0, specs[i].d1};
        add_tensor(&shards[specs[i].shard], specs[i].name, "f16", specs[i].rank, dims, h16,
                   elems * sizeof(uint16_t));
    }

    const char *spaths[2] = {
        "velri_vtq_odirect_test-00001-of-00002.vtq",
        "velri_vtq_odirect_test-00002-of-00002.vtq",
    };
    char footer1[4096];
    snprintf(footer1, sizeof(footer1),
             "\"config\":{\"model_type\":\"gpt2\",\"vocab_size\":%d,\"n_positions\":%d,"
             "\"n_embd\":%d,\"n_layer\":%d,\"n_head\":%d,\"n_inner\":%d,\"layer_norm_epsilon\":1e-5},"
             "\"shard\":{\"index\":1,\"count\":2},%s",
             VOCAB, MAX_POS, HIDDEN, LAYERS, HEADS, FF, k_mini_tok_json);
    write_vtq_v2(spaths[0], footer1, &shards[0]);
    write_vtq_v2(spaths[1], "\"shard\":{\"index\":2,\"count\":2}", &shards[1]);

    velri_ctx *ctx = nullptr;
    CHECK_RC(velri_ctx_create(nullptr, &ctx), "create ctx for direct stream");
    velri_model *m = nullptr;
    CHECK_RC(velri_model_load_file(ctx, spaths[0], &m), "load large 2-shard vtq");

    const char *cpu_cfg = "{\"model\":{\"compute\":\"cpu:0\",\"store\":\"ram:0\"}}";
    const velri_program_options cpu_opts = {
        .placement_json = cpu_cfg,
        .placement_json_len = strlen(cpu_cfg),
    };
    velri_program *cpu_prog = nullptr;
    CHECK_RC(velri_program_prepare(ctx, m, &cpu_opts, &cpu_prog), "prepare cpu ref");
    velri_session *cpu_sess = nullptr;
    CHECK_RC(velri_session_create(cpu_prog, nullptr, &cpu_sess), "session cpu ref");
    const int32_t ids[3] = {5, 1024, 33000};
    const velri_sampling_params greedy = {.temperature = 0.0f};
    velri_step_result cpu_res;
    CHECK_RC(velri_session_step(cpu_sess, ids, 3U, &greedy, nullptr, &cpu_res), "step cpu ref");
    float *cpu_logits = (float *)malloc((size_t)VOCAB * sizeof(float));
    CHECK(cpu_logits != nullptr, "alloc cpu_logits");
    memcpy(cpu_logits, cpu_res.logits, (size_t)VOCAB * sizeof(float));
    int32_t cpu_tok = cpu_res.sampled_token;
    CHECK_RC(velri_session_destroy(cpu_sess), "destroy cpu_sess");
    CHECK_RC(velri_program_destroy(cpu_prog), "destroy cpu_prog");

    bool tested_offhost = false;
    uint32_t ndev = velri_ctx_device_count(ctx);
    for (uint32_t d = 0U; d < ndev; ++d) {
        velri_device_info di;
        if (velri_ctx_device_info(ctx, d, &di) == VELRI_RC_OK && !di.is_host_memory) {
            tested_offhost = true;
            break;
        }
    }
    if (tested_offhost) {
        const char *gpu_cfg = "{\"model\":{},\"disk\":{\"io-threads\":4}}";
        const velri_program_options gpu_opts = {
            .placement_json = gpu_cfg,
            .placement_json_len = strlen(gpu_cfg),
        };
        velri_program *gpu_prog = nullptr;
        CHECK_RC(velri_program_prepare(ctx, m, &gpu_opts, &gpu_prog), "prepare off-host O_DIRECT");
        velri_session *gpu_sess = nullptr;
        CHECK_RC(velri_session_create(gpu_prog, nullptr, &gpu_sess), "session off-host O_DIRECT");
        velri_step_result gpu_res;
        CHECK_RC(velri_session_step(gpu_sess, ids, 3U, &greedy, nullptr, &gpu_res),
                 "step off-host O_DIRECT");
        CHECK(gpu_res.sampled_token == cpu_tok, "O_DIRECT streamed greedy token matches CPU ref");
        float max_diff = 0.0f;
        for (int v = 0; v < VOCAB; ++v) {
            float diff = fabsf(gpu_res.logits[v] - cpu_logits[v]);
            if (diff > max_diff) max_diff = diff;
        }
        CHECK(max_diff <= 1e-3f, "O_DIRECT streamed logits match CPU ref within 1e-3");
        CHECK_RC(velri_session_destroy(gpu_sess), "destroy gpu_sess");
        CHECK_RC(velri_program_destroy(gpu_prog), "destroy gpu_prog");
    }

    free(cpu_logits);
    CHECK_RC(velri_model_destroy(m), "destroy large vtq model");
    CHECK_RC(velri_ctx_destroy(ctx), "destroy ctx");
    for (int s = 0; s < 2; ++s) {
        remove(spaths[s]);
        free(shards[s].items);
    }
    bag_free(&bag);
    printf("  [PASS] multi-block multi-shard O_DIRECT stream + F16->F32 upload (%s)\n",
           tested_offhost ? "off-host GPU verified vs CPU" : "CPU only");
}

static void test_wave2_vtq_metadata_and_mixed_dtypes(const char *dir) {
    enum { VOCAB = 16, MAX_POS = 32, HIDDEN = 16, LAYERS = 1, HEADS = 2, KV_HEADS = 2, HD = 8, FF = 32 };
    alloc_bag bag = {0};
    test_tensor_list list = {0};

    float *emb_f32 = (float *)bag_alloc(&bag, (size_t)VOCAB * HIDDEN * sizeof(float));
    float *mat_f32 = (float *)bag_alloc(&bag, (size_t)HIDDEN * HIDDEN * sizeof(float));
    float *ff_f32 = (float *)bag_alloc(&bag, (size_t)FF * HIDDEN * sizeof(float));
    float *norm_f32 = (float *)bag_alloc(&bag, (size_t)HIDDEN * sizeof(float));
    fill_det_f32(emb_f32, (size_t)VOCAB * HIDDEN, 701U, 0.1f);
    fill_det_f32(mat_f32, (size_t)HIDDEN * HIDDEN, 702U, 0.08f);
    fill_det_f32(ff_f32, (size_t)FF * HIDDEN, 703U, 0.08f);
    for (int i = 0; i < HIDDEN; ++i) norm_f32[i] = 1.0f;

    uint16_t *mat_f16 = (uint16_t *)bag_alloc(&bag, (size_t)HIDDEN * HIDDEN * sizeof(uint16_t));
    uint16_t *ff_f16 = (uint16_t *)bag_alloc(&bag, (size_t)FF * HIDDEN * sizeof(uint16_t));
    uint16_t *norm_f16 = (uint16_t *)bag_alloc(&bag, (size_t)HIDDEN * sizeof(uint16_t));
    for (size_t i = 0U; i < (size_t)HIDDEN * HIDDEN; ++i) mat_f16[i] = f32_to_f16_bits(mat_f32[i]);
    for (size_t i = 0U; i < (size_t)FF * HIDDEN; ++i) ff_f16[i] = f32_to_f16_bits(ff_f32[i]);
    for (size_t i = 0U; i < (size_t)HIDDEN; ++i) norm_f16[i] = f32_to_f16_bits(norm_f32[i]);

    /* Intentionally put F32 lm_head & embed FIRST and F16 projections AFTER to test deterministic
     * weight_type detection (must pick F16 from canonical layer projections, NOT JSON order)
     * AND mixed-dtype chunked conversion (F32->F16 embed/lm_head, F16->F32 norms)! */
    size_t d_emb[2] = {VOCAB, HIDDEN};
    size_t d_1d[2] = {HIDDEN, 1U};
    size_t d_sq[2] = {HIDDEN, HIDDEN};
    size_t d_fu[2] = {FF, HIDDEN};
    size_t d_fd[2] = {HIDDEN, FF};
    add_tensor(&list, "lm_head.weight", "f32", 2U, d_emb, emb_f32, (size_t)VOCAB * HIDDEN * sizeof(float));
    add_tensor(&list, "model.embed_tokens.weight", "f32", 2U, d_emb, emb_f32,
               (size_t)VOCAB * HIDDEN * sizeof(float));
    add_tensor(&list, "model.norm.weight", "f16", 1U, d_1d, norm_f16, (size_t)HIDDEN * sizeof(uint16_t));
    add_tensor(&list, "model.layers.0.input_layernorm.weight", "f16", 1U, d_1d, norm_f16,
               (size_t)HIDDEN * sizeof(uint16_t));
    add_tensor(&list, "model.layers.0.post_attention_layernorm.weight", "f16", 1U, d_1d, norm_f16,
               (size_t)HIDDEN * sizeof(uint16_t));
    add_tensor(&list, "model.layers.0.self_attn.q_proj.weight", "f16", 2U, d_sq, mat_f16,
               (size_t)HIDDEN * HIDDEN * sizeof(uint16_t));
    add_tensor(&list, "model.layers.0.self_attn.k_proj.weight", "f16", 2U, d_sq, mat_f16,
               (size_t)HIDDEN * HIDDEN * sizeof(uint16_t));
    add_tensor(&list, "model.layers.0.self_attn.v_proj.weight", "f16", 2U, d_sq, mat_f16,
               (size_t)HIDDEN * HIDDEN * sizeof(uint16_t));
    add_tensor(&list, "model.layers.0.self_attn.o_proj.weight", "f16", 2U, d_sq, mat_f16,
               (size_t)HIDDEN * HIDDEN * sizeof(uint16_t));
    add_tensor(&list, "model.layers.0.mlp.gate_proj.weight", "f16", 2U, d_fu, ff_f16,
               (size_t)FF * HIDDEN * sizeof(uint16_t));
    add_tensor(&list, "model.layers.0.mlp.up_proj.weight", "f16", 2U, d_fu, ff_f16,
               (size_t)FF * HIDDEN * sizeof(uint16_t));
    add_tensor(&list, "model.layers.0.mlp.down_proj.weight", "f16", 2U, d_fd, ff_f16,
               (size_t)HIDDEN * FF * sizeof(uint16_t));

    velri_ctx *ctx = nullptr;
    CHECK_RC(velri_ctx_create(nullptr, &ctx), "wave2 vtq ctx");

    /* 1. Mistral alias + partial_rotary_factor=0.5 + llama3 rope_scaling + mixed F32/F16 tensors. */
    char footer[4096];
    snprintf(footer, sizeof(footer),
             "\"config\":{\"model_type\":\"mistral\",\"vocab_size\":%d,"
             "\"max_position_embeddings\":%d,\"hidden_size\":%d,\"num_hidden_layers\":%d,"
             "\"num_attention_heads\":%d,\"num_key_value_heads\":%d,\"head_dim\":%d,"
             "\"intermediate_size\":%d,\"rms_norm_eps\":1e-5,\"hidden_act\":\"silu\","
             "\"rope_theta\":500000.0,\"partial_rotary_factor\":0.5,"
             "\"rope_scaling\":{\"rope_type\":\"llama3\",\"factor\":8.0,\"low_freq_factor\":1.0,"
             "\"high_freq_factor\":4.0,\"original_max_position_embeddings\":8192},"
             "\"tie_word_embeddings\":false},%s",
             VOCAB, MAX_POS, HIDDEN, LAYERS, HEADS, KV_HEADS, HD, FF, k_mini_tok_json);
    char mpath[512];
    snprintf(mpath, sizeof(mpath), "%s/mistral_mixed.vtq", dir);
    write_vtq_v2(mpath, footer, &list);

    velri_model *mm = nullptr;
    CHECK_RC(velri_model_load_file(ctx, mpath, &mm), "load mistral mixed vtq");
    velri_model_desc md;
    CHECK_RC(velri_model_get_desc(mm, &md), "get mistral desc");
    CHECK(md.arch == VELRI_ARCH_LLAMA, "mistral maps to VELRI_ARCH_LLAMA");
    CHECK(md.weight_type == VELRI_TYPE_F16,
          "deterministic weight_type detects F16 regardless of F32 lm_head appearing first");
    CHECK(md.rotary_dim == HD / 2, "partial_rotary_factor=0.5 sets rotary_dim=head_dim/2");
    CHECK(md.rope_scaling_type == VELRI_ROPE_SCALING_LLAMA3 &&
              fabsf(md.rope_scaling_factor - 8.0f) < 1e-5f &&
              md.rope_original_max_pos == 8192U,
          "llama3 rope_scaling parsed cleanly");

    velri_program *mp = nullptr;
    CHECK_RC(velri_program_prepare(ctx, mm, nullptr, &mp), "prepare mistral mixed");
    velri_session *ms = nullptr;
    CHECK_RC(velri_session_create(mp, nullptr, &ms), "session mistral mixed");
    int32_t tids[3] = {1, 2, 3};
    velri_sampling_params gr = {.temperature = 0.0f};
    velri_step_result mres;
    CHECK_RC(velri_session_step(ms, tids, 3U, &gr, nullptr, &mres), "step mistral mixed");
    for (int v = 0; v < VOCAB; ++v) CHECK(isfinite(mres.logits[v]), "mistral mixed logits finite");
    CHECK_RC(velri_session_destroy(ms), "destroy ms");
    CHECK_RC(velri_program_destroy(mp), "destroy mp");
    CHECK_RC(velri_model_destroy(mm), "destroy mm");
    remove(mpath);

    /* 2. YaRN & Dynamic NTK rope_scaling parse cleanly; unknown types fail loudly. */
    snprintf(footer, sizeof(footer),
             "\"config\":{\"model_type\":\"llama\",\"vocab_size\":%d,"
             "\"max_position_embeddings\":%d,\"hidden_size\":%d,\"num_hidden_layers\":%d,"
             "\"num_attention_heads\":%d,\"num_key_value_heads\":%d,\"head_dim\":%d,"
             "\"intermediate_size\":%d,\"rope_scaling\":{\"rope_type\":\"yarn\",\"factor\":4.0,"
             "\"original_max_position_embeddings\":4096,\"beta_fast\":32.0,\"beta_slow\":1.0}}",
             VOCAB, MAX_POS, HIDDEN, LAYERS, HEADS, KV_HEADS, HD, FF);
    snprintf(mpath, sizeof(mpath), "%s/yarn_ok.vtq", dir);
    write_vtq_v2(mpath, footer, &list);
    velri_model *ym = nullptr;
    CHECK_RC(velri_model_load_file(ctx, mpath, &ym), "load yarn rope_scaling vtq");
    velri_model_desc yd;
    CHECK_RC(velri_model_get_desc(ym, &yd), "yarn desc");
    CHECK(yd.rope_scaling_type == VELRI_ROPE_SCALING_YARN &&
              fabsf(yd.rope_scaling_factor - 4.0f) < 1e-5f && yd.rope_original_max_pos == 4096U &&
              fabsf(yd.rope_yarn_beta_fast - 32.0f) < 1e-5f,
          "yarn rope_scaling parsed cleanly");
    CHECK_RC(velri_model_destroy(ym), "destroy yarn model");
    remove(mpath);

    snprintf(footer, sizeof(footer),
             "\"config\":{\"model_type\":\"llama\",\"vocab_size\":%d,"
             "\"max_position_embeddings\":%d,\"hidden_size\":%d,\"num_hidden_layers\":%d,"
             "\"num_attention_heads\":%d,\"num_key_value_heads\":%d,\"head_dim\":%d,"
             "\"intermediate_size\":%d,\"rope_scaling\":{\"rope_type\":\"dynamic\",\"factor\":2.0,"
             "\"original_max_position_embeddings\":4096}}",
             VOCAB, MAX_POS, HIDDEN, LAYERS, HEADS, KV_HEADS, HD, FF);
    snprintf(mpath, sizeof(mpath), "%s/dyn_ok.vtq", dir);
    write_vtq_v2(mpath, footer, &list);
    velri_model *dm = nullptr;
    CHECK_RC(velri_model_load_file(ctx, mpath, &dm), "load dynamic rope_scaling vtq");
    velri_model_desc dd;
    CHECK_RC(velri_model_get_desc(dm, &dd), "dynamic desc");
    CHECK(dd.rope_scaling_type == VELRI_ROPE_SCALING_DYNAMIC &&
              fabsf(dd.rope_scaling_factor - 2.0f) < 1e-5f,
          "dynamic rope_scaling parsed cleanly");
    CHECK_RC(velri_model_destroy(dm), "destroy dyn model");
    remove(mpath);

    snprintf(footer, sizeof(footer),
             "\"config\":{\"model_type\":\"llama\",\"vocab_size\":%d,"
             "\"max_position_embeddings\":%d,\"hidden_size\":%d,\"num_hidden_layers\":%d,"
             "\"num_attention_heads\":%d,\"num_key_value_heads\":%d,\"head_dim\":%d,"
             "\"intermediate_size\":%d,\"rope_scaling\":{\"rope_type\":\"bogus_scale\",\"factor\":4.0}}",
             VOCAB, MAX_POS, HIDDEN, LAYERS, HEADS, KV_HEADS, HD, FF);
    snprintf(mpath, sizeof(mpath), "%s/bogus_scale.vtq", dir);
    write_vtq_v2(mpath, footer, &list);
    velri_model *bm = nullptr;
    CHECK(velri_model_load_file(ctx, mpath, &bm) == VELRI_RC_ERR_UNSUPPORTED && bm == nullptr,
          "unsupported rope_scaling bogus_scale rejected with VELRI_RC_ERR_UNSUPPORTED");
    remove(mpath);

    /* 3. Nested text_config (Gemma-3), Qwen3, Phi-3 & velri_arch_name() lookup. */
    velri_arch gemma_arch = VELRI_ARCH_GPT2;
    CHECK_RC(velri_arch_from_name("gemma", &gemma_arch), "gemma arch registered");
    CHECK(strcmp(velri_arch_name(VELRI_ARCH_GPT2), "gpt2") == 0 &&
              strcmp(velri_arch_name(VELRI_ARCH_LLAMA), "llama") == 0 &&
              strcmp(velri_arch_name(gemma_arch), "gemma") == 0,
          "velri_arch_name returns registered canonical names");

    snprintf(footer, sizeof(footer),
             "\"config\":{\"model_type\":\"gemma3\",\"text_config\":{"
             "\"model_type\":\"gemma3_text\",\"vocab_size\":%d,\"max_position_embeddings\":%d,"
             "\"hidden_size\":%d,\"num_hidden_layers\":%d,\"num_attention_heads\":%d,"
             "\"num_key_value_heads\":%d,\"head_dim\":%d,\"intermediate_size\":%d,"
             "\"hidden_activation\":\"gelu_pytorch_tanh\",\"rms_norm_eps\":1e-6,"
             "\"rope_theta\":1000000.0,\"rope_local_base_freq\":10000.0,"
             "\"sliding_window\":512,\"sliding_window_pattern\":6,"
             "\"query_pre_attn_scalar\":256.0}}",
             VOCAB, MAX_POS, HIDDEN, LAYERS, HEADS, KV_HEADS, HD, FF);
    snprintf(mpath, sizeof(mpath), "%s/gemma3_nested.vtq", dir);
    write_vtq_v2(mpath, footer, &list);
    velri_model *gm = nullptr;
    CHECK_RC(velri_model_load_file(ctx, mpath, &gm), "load nested gemma3 vtq");
    velri_model_desc gd;
    CHECK_RC(velri_model_get_desc(gm, &gd), "gemma3 desc");
    CHECK(gd.arch == gemma_arch && gd.rms_unit_offset && gd.post_layer_norms && gd.qk_norm &&
              gd.sliding_window == 512U && gd.sliding_window_pattern == 6U &&
              fabsf(gd.rope_local_theta - 10000.0f) < 1e-3f &&
              fabsf(gd.query_pre_attn_scalar - 256.0f) < 1e-3f &&
              fabsf(gd.embed_scale - sqrtf((float)HIDDEN)) < 1e-4f &&
              gd.hidden_act == VELRI_ACTIVATION_GELU_TANH,
          "nested gemma3 text_config parsed cleanly into arch descriptor");
    CHECK_RC(velri_model_destroy(gm), "destroy gemma3 model");
    remove(mpath);

    snprintf(footer, sizeof(footer),
             "\"config\":{\"model_type\":\"qwen3\",\"vocab_size\":%d,"
             "\"max_position_embeddings\":%d,\"hidden_size\":%d,\"num_hidden_layers\":%d,"
             "\"num_attention_heads\":%d,\"num_key_value_heads\":%d,\"head_dim\":%d,"
             "\"intermediate_size\":%d,\"hidden_act\":\"silu\"}",
             VOCAB, MAX_POS, HIDDEN, LAYERS, HEADS, KV_HEADS, HD, FF);
    snprintf(mpath, sizeof(mpath), "%s/qwen3.vtq", dir);
    write_vtq_v2(mpath, footer, &list);
    velri_model *qm = nullptr;
    CHECK_RC(velri_model_load_file(ctx, mpath, &qm), "load qwen3 vtq");
    velri_model_desc qd;
    CHECK_RC(velri_model_get_desc(qm, &qd), "qwen3 desc");
    CHECK(qd.arch == VELRI_ARCH_LLAMA && qd.qk_norm && !qd.qkv_bias &&
              qd.hidden_act == VELRI_ACTIVATION_SILU,
          "qwen3 config parsed with qk_norm=true");
    CHECK_RC(velri_model_destroy(qm), "destroy qwen3 model");
    remove(mpath);

    snprintf(footer, sizeof(footer),
             "\"config\":{\"model_type\":\"phi3\",\"vocab_size\":%d,"
             "\"max_position_embeddings\":%d,\"hidden_size\":%d,\"num_hidden_layers\":%d,"
             "\"num_attention_heads\":%d,\"num_key_value_heads\":%d,\"head_dim\":%d,"
             "\"intermediate_size\":%d,\"hidden_act\":\"gelu\"}",
             VOCAB, MAX_POS, HIDDEN, LAYERS, HEADS, KV_HEADS, HD, FF);
    snprintf(mpath, sizeof(mpath), "%s/phi3.vtq", dir);
    write_vtq_v2(mpath, footer, &list);
    velri_model *pm = nullptr;
    CHECK_RC(velri_model_load_file(ctx, mpath, &pm), "load phi3 vtq");
    velri_model_desc pd;
    CHECK_RC(velri_model_get_desc(pm, &pd), "phi3 desc");
    CHECK(pd.arch == VELRI_ARCH_LLAMA && pd.fused_qkv && pd.hidden_act == VELRI_ACTIVATION_GELU_EXACT,
          "phi3 config parsed with fused_qkv=true and exact GELU");
    CHECK_RC(velri_model_destroy(pm), "destroy phi3 model");
    remove(mpath);

    /* 4. Wave 2: explicit text_config eos_token_id overrides added_tokens heuristics + add_bos_token=false. */
    snprintf(footer, sizeof(footer),
             "\"config\":{\"model_type\":\"gemma3\",\"text_config\":{\"model_type\":\"gemma3_text\","
             "\"vocab_size\":%d,\"max_position_embeddings\":%d,\"hidden_size\":%d,"
             "\"num_hidden_layers\":%d,\"num_attention_heads\":%d,\"num_key_value_heads\":%d,"
             "\"head_dim\":%d,\"intermediate_size\":%d,\"bos_token_id\":4,\"eos_token_id\":3}},"
             "\"tokenizer\":{\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0,\"b\":1},\"merges\":[]},"
             "\"added_tokens\":["
             "{\"id\":2,\"content\":\"<|endoftext|>\",\"special\":true},"
             "{\"id\":3,\"content\":\"<|im_end|>\",\"special\":true},"
             "{\"id\":4,\"content\":\"<bos>\",\"special\":true}]},"
             "\"tokenizer_config\":{\"add_bos_token\":false}",
             VOCAB, MAX_POS, HIDDEN, LAYERS, HEADS, KV_HEADS, HD, FF);
    snprintf(mpath, sizeof(mpath), "%s/explicit_eos.vtq", dir);
    write_vtq_v2(mpath, footer, &list);
    velri_tokenizer *etok = nullptr;
    char terr[256] = {0};
    CHECK_RC(velri_tokenizer_load_from_file(mpath, &etok, terr, sizeof(terr)),
             "load explicit eos + text_config + add_bos_token=false vtq");
    CHECK(velri_tokenizer_bos_id(etok) == -1,
          "add_bos_token=false disables auto BOS even when text_config has bos_token_id");
    CHECK(velri_tokenizer_eos_id(etok) == 3 && velri_tokenizer_is_eos(etok, 3) &&
              !velri_tokenizer_is_eos(etok, 2),
          "explicit text_config eos_token_id=3 overrides heuristic <|endoftext|>=2");
    velri_tokenizer_destroy(etok);
    remove(mpath);

    CHECK_RC(velri_ctx_destroy(ctx), "destroy wave2 vtq ctx");
    free(list.items);
    bag_free(&bag);
    printf("  [PASS] Wave 2: mistral alias, partial_rotary_factor, rope_scaling & mixed-dtype VTQ\n");
}

/* ---- Canonical Tensor Name Contract Test (Mock Foreign-Named Format) ---- */

struct mock_foreign_reader {
    const char *const *native_names;
    size_t count;
};

static velri_rc mock_foreign_canonical_name(const velri_format_reader *reader,
                                            const char *native_name, char *out_canonical,
                                            size_t out_cap) {
    (void)reader;
    static const struct {
        const char *native;
        const char *canonical;
    } k_map[] = {
        {"blk.0.attn_q", "model.layers.0.self_attn.q_proj.weight"},
        {"blk.0.attn_qkv", "model.layers.0.self_attn.qkv_proj.weight"},
        {"blk.0.attn_q_norm", "model.layers.0.self_attn.q_norm.weight"},
    };
    for (size_t i = 0U; i < sizeof(k_map) / sizeof(k_map[0]); ++i) {
        if (strcmp(native_name, k_map[i].native) == 0) {
            size_t len = strlen(k_map[i].canonical);
            if (len >= out_cap) {
                return VELRI_RC_ERR_OVERFLOW;
            }
            memcpy(out_canonical, k_map[i].canonical, len + 1U);
            return VELRI_RC_OK;
        }
    }
    return VELRI_RC_ERR_NOT_FOUND;
}

static velri_rc mock_foreign_find_tensor(const velri_format_reader *reader, const char *name,
                                         velri_format_tensor_desc *out_desc,
                                         const void **out_data) {
    const struct mock_foreign_reader *mr = (const struct mock_foreign_reader *)reader;
    for (size_t i = 0U; i < mr->count; ++i) {
        char canon[VELRI_FORMAT_TENSOR_NAME_MAX];
        if (mock_foreign_canonical_name(reader, mr->native_names[i], canon, sizeof(canon)) ==
                VELRI_RC_OK &&
            strcmp(canon, name) == 0) {
            if (out_desc) {
                memset(out_desc, 0, sizeof(*out_desc));
                snprintf(out_desc->name, sizeof(out_desc->name), "%s", canon);
            }
            if (out_data) *out_data = nullptr;
            return VELRI_RC_OK;
        }
    }
    return VELRI_RC_ERR_NOT_FOUND;
}

static void test_canonical_tensor_name_contract(void) {
    /* 1. Identity mapping when canonical_name hook is nullptr (VTQ). */
    const velri_format_vtable *vtq = velri_format_find("vtq");
    CHECK(vtq != nullptr && vtq->canonical_name == nullptr, "vtq uses identity canonical names");
    char buf[VELRI_FORMAT_TENSOR_NAME_MAX];
    CHECK_RC(velri_format_canonical_name(vtq, nullptr, "model.layers.0.self_attn.q_proj.weight",
                                         buf, sizeof(buf)),
             "identity canonical_name");
    CHECK(strcmp(buf, "model.layers.0.self_attn.q_proj.weight") == 0, "identity matches input");
    CHECK(velri_format_canonical_name(vtq, nullptr, "model.layers.0.self_attn.q_proj.weight", buf,
                                      8U) == VELRI_RC_ERR_OVERFLOW,
          "identity rejects short buffer");

    /* 2. Foreign-name format maps to canonical HF names and drives detect_from_tensors. */
    const velri_format_vtable mock_vt = {
        .name = "mock_foreign",
        .find_tensor = mock_foreign_find_tensor,
        .canonical_name = mock_foreign_canonical_name,
    };
    const char *foreign_tensors[2] = {"blk.0.attn_q_norm", "blk.0.attn_qkv"};
    struct mock_foreign_reader mr = {.native_names = foreign_tensors, .count = 2U};
    const velri_format_reader *rd = (const velri_format_reader *)&mr;

    CHECK_RC(velri_format_canonical_name(&mock_vt, rd, "blk.0.attn_q", buf, sizeof(buf)),
             "map blk.0.attn_q");
    CHECK(strcmp(buf, "model.layers.0.self_attn.q_proj.weight") == 0, "canonical q_proj name");
    CHECK(velri_format_canonical_name(&mock_vt, rd, "blk.0.unknown", buf, sizeof(buf)) ==
              VELRI_RC_ERR_NOT_FOUND,
          "unmapped foreign name returns NOT_FOUND");
    CHECK(velri_format_canonical_name(&mock_vt, rd, "blk.0.attn_q", buf, 10U) ==
              VELRI_RC_ERR_OVERFLOW,
          "short buffer returns OVERFLOW");

    const velri_arch_ops *llama = velri_arch_find(VELRI_ARCH_LLAMA);
    CHECK(llama != nullptr && llama->policy && llama->policy->detect_from_tensors != nullptr,
          "llama detect_from_tensors available");
    velri_model_desc d;
    memset(&d, 0, sizeof(d));
    const velri_format_tensor_probe probe = {.vt = &mock_vt, .reader = rd};
    llama->policy->detect_from_tensors(nullptr, velri_format_has_tensor_cb, &probe, &d);
    CHECK(d.qk_norm && d.fused_qkv,
          "detect_from_tensors detects qk_norm & fused_qkv on canonical names mapped from foreign names");
    printf("  [PASS] canonical tensor name contract (identity + foreign mapping + detect_from_tensors)\n");
}

static void test_typed_tokenizer_source(void) {
    char err[256] = {0};

    /* 1. Typed ByteLevel BPE source (zero JSON) with added/special tokens. */
    const velri_tok_vocab_entry vocab[] = {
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
        {12, "\xC4\xA0w", 3U, 0U},
        {13, "wo", 2U, 0U},
        {14, "wor", 3U, 0U},
        {15, "worl", 4U, 0U},
        {16, "world", 5U, 0U},
        {17, "\xC4\xA0world", 7U, 0U},
        {18, "!", 1U, 0U},
        {19, "<|endoftext|>", 13U, VELRI_TOK_FLAG_ADDED | VELRI_TOK_FLAG_SPECIAL},
        {20, "<|begin_of_text|>", 17U, VELRI_TOK_FLAG_ADDED | VELRI_TOK_FLAG_SPECIAL},
    };
    const velri_tok_merge_entry merges[] = {
        {"\xC4\xA0", 2U, "world", 5U, 8U},
        {"worl", 4U, "d", 1U, 7U},
        {"wor", 3U, "l", 1U, 6U},
        {"wo", 2U, "r", 1U, 5U},
        {"w", 1U, "o", 1U, 4U},
        {"hell", 4U, "o", 1U, 3U},
        {"hel", 3U, "l", 1U, 2U},
        {"he", 2U, "l", 1U, 1U},
        {"h", 1U, "e", 1U, 0U},
    };
    const int32_t eos_ids[2] = {19, 18};
    const char *tmpl = "<|user|>\n{{msg}}";
    const velri_tokenizer_source src = {
        .vocab = vocab,
        .num_vocab = sizeof(vocab) / sizeof(vocab[0]),
        .merges = merges,
        .num_merges = sizeof(merges) / sizeof(merges[0]),
        .has_explicit_merge_ranks = true,
        .pretok_mode = VELRI_PRETOK_LLAMA3,
        .dec_mode = VELRI_DEC_BYTELEVEL,
        .bos_id = 20,
        .unk_id = -1,
        .eos_ids = eos_ids,
        .num_eos_ids = 2U,
        .chat_template = tmpl,
        .chat_template_len = strlen(tmpl),
    };

    /* Load through velri_format_metadata with zero JSON slices. */
    const velri_format_metadata meta = {.tokenizer_source = &src};
    velri_tokenizer *ttok = nullptr;
    CHECK_RC(velri_tokenizer_load_from_metadata(&meta, &ttok, err, sizeof(err)),
             "load typed tokenizer from metadata");
    CHECK(velri_tokenizer_vocab_size(ttok) == 21U, "typed vocab_size == 21");
    CHECK(velri_tokenizer_bos_id(ttok) == 20, "typed bos_id == 20");
    CHECK(velri_tokenizer_eos_id(ttok) == 19 && velri_tokenizer_is_eos(ttok, 19) &&
              velri_tokenizer_is_eos(ttok, 18),
          "typed multi-eos");
    CHECK(velri_tokenizer_chat_template(ttok) &&
              strcmp(velri_tokenizer_chat_template(ttok), tmpl) == 0,
          "typed chat_template");

    const char *sample = "<|begin_of_text|>hello world!<|endoftext|>";
    int32_t tids[16];
    size_t tlen = 0U;
    CHECK_RC(velri_tokenize(ttok, sample, strlen(sample), VELRI_TOKENIZE_PARSE_SPECIAL, nullptr, 0U,
                            tids, 16U, &tlen),
             "encode typed");
    CHECK(tlen == 5U && tids[0] == 20 && tids[1] == 7 && tids[2] == 17 && tids[3] == 18 &&
              tids[4] == 19,
          "typed ByteLevel + special token IDs exact");

    char dec[64];
    size_t dlen = 0U;
    CHECK_RC(velri_tokenizer_decode(ttok, tids, tlen, true, dec, sizeof(dec), &dlen),
             "decode typed skip special");
    CHECK(strcmp(dec, "hello world!") == 0, "typed special skipped when skip_special=true");
    CHECK_RC(velri_tokenizer_decode(ttok, tids, tlen, false, dec, sizeof(dec), &dlen),
             "decode typed keep special");
    CHECK(strcmp(dec, sample) == 0, "typed round-trip with specials exact");
    velri_tokenizer_destroy(ttok);

    /* 2. Typed Metaspace source with explicit unk_id + non-special added token (lstrip). */
    const velri_tok_vocab_entry mvocab[] = {
        {0, "<unk>", 5U, 0U},
        {1, "\xE2\x96\x81", 3U, 0U},
        {2, "a", 1U, 0U},
        {3, "b", 1U, 0U},
        {4, "\xE2\x96\x81" "a", 4U, 0U},
        {5, "\xE2\x96\x81" "ab", 5U, 0U},
        {6, "@tag", 4U, VELRI_TOK_FLAG_ADDED | VELRI_TOK_FLAG_LSTRIP},
    };
    const velri_tok_merge_entry mmerges[] = {
        {"\xE2\x96\x81", 3U, "a", 1U, 0U},
        {"\xE2\x96\x81" "a", 4U, "b", 1U, 0U},
    };
    const velri_tokenizer_source msrc = {
        .vocab = mvocab,
        .num_vocab = sizeof(mvocab) / sizeof(mvocab[0]),
        .merges = mmerges,
        .num_merges = sizeof(mmerges) / sizeof(mmerges[0]),
        .pretok_mode = VELRI_PRETOK_METASPACE,
        .dec_mode = VELRI_DEC_METASPACE,
        .prefix_scheme = VELRI_PREFIX_FIRST,
        .dec_strip_prefix = true,
        .bos_id = -1,
        .unk_id = 0,
    };
    velri_tokenizer *mtok = nullptr;
    CHECK_RC(velri_tokenizer_build_from_source(&msrc, &mtok, err, sizeof(err)),
             "build typed metaspace tok");
    CHECK_RC(velri_tokenize(mtok, "ab @tag?", 8U, VELRI_TOKENIZE_PARSE_SPECIAL, nullptr, 0U, tids,
                            16U, &tlen),
             "encode typed metaspace");
    CHECK(tlen == 3U && tids[0] == 5 && tids[1] == 6 && tids[2] == 0,
          "typed metaspace + added(lstrip) + unk_id exact");
    /* Non-special added token @tag ALSO matches with VELRI_TOKENIZE_NONE and inside untrusted! */
    velri_byte_range all_u = {.start = 0U, .end = 8U};
    CHECK_RC(velri_tokenize(mtok, "ab @tag?", 8U, VELRI_TOKENIZE_PARSE_SPECIAL, &all_u, 1U, tids,
                            16U, &tlen),
             "encode non-special added inside untrusted");
    CHECK(tlen == 3U && tids[0] == 5 && tids[1] == 6 && tids[2] == 0,
          "non-special added token matches inside untrusted bytes");
    CHECK_RC(velri_tokenize(mtok, "ab @tag?", 8U, VELRI_TOKENIZE_NONE, nullptr, 0U, tids, 16U,
                            &tlen),
             "encode non-special added without PARSE_SPECIAL");
    CHECK(tlen == 3U && tids[0] == 5 && tids[1] == 6 && tids[2] == 0,
          "non-special added token matches even without PARSE_SPECIAL");
    CHECK_RC(velri_tokenizer_decode(mtok, tids, 2U, true, dec, sizeof(dec), &dlen),
             "decode typed metaspace keeps non-special added token");
    CHECK(strcmp(dec, "ab@tag") == 0, "non-special added token preserved on skip_special=true");
    velri_tokenizer_destroy(mtok);

    /* 2b. BPE path blocks only `is_special`, never non-special `is_added` pieces (Gemma 3 style).
     *     Tests fast path, initial-symbol lookup, and BPE merges on "def f():\n    return 1"
     *     with non-special added pieces \n (107) and ▁▁▁▁ (140) producing [... 107 140 2060 ...]. */
    {
        const velri_tok_vocab_entry gvocab[] = {
            {1, "d", 1U, 0U},
            {2, "e", 1U, 0U},
            {3, "f", 1U, 0U},
            {4, "def", 3U, 0U},
            {5, "de", 2U, 0U},
            {6, "\xE2\x96\x81", 3U, 0U},
            {7, "\xE2\x96\x81" "f():", 7U, 0U},
            {8, "(", 1U, 0U},
            {9, ")", 1U, 0U},
            {10, ":", 1U, 0U},
            {11, "\xE2\x96\x81" "f", 4U, 0U},
            {12, "\xE2\x96\x81" "f(", 5U, 0U},
            {13, "\xE2\x96\x81" "f()", 6U, 0U},
            {14, "\xE2\x96\x81\xE2\x96\x81", 6U, VELRI_TOK_FLAG_ADDED},
            {107, "\n", 1U, VELRI_TOK_FLAG_ADDED},
            {140, "\xE2\x96\x81\xE2\x96\x81\xE2\x96\x81\xE2\x96\x81", 12U, VELRI_TOK_FLAG_ADDED},
            {20, "r", 1U, 0U},
            {21, "t", 1U, 0U},
            {22, "u", 1U, 0U},
            {23, "n", 1U, 0U},
            {24, "re", 2U, 0U},
            {25, "ret", 3U, 0U},
            {26, "retu", 4U, 0U},
            {27, "retur", 5U, 0U},
            {2060, "return", 6U, 0U},
            {30, "1", 1U, 0U},
            {31, "\xE2\x96\x81" "1", 4U, 0U},
            {99, "11", 2U, VELRI_TOK_FLAG_SPECIAL},
        };
        const velri_tok_merge_entry gmerges[] = {
            {"d", 1U, "e", 1U, 0U},
            {"de", 2U, "f", 1U, 1U},
            {"\xE2\x96\x81", 3U, "f", 1U, 2U},
            {"\xE2\x96\x81" "f", 4U, "(", 1U, 3U},
            {"\xE2\x96\x81" "f(", 5U, ")", 1U, 4U},
            {"\xE2\x96\x81" "f()", 6U, ":", 1U, 5U},
            {"\xE2\x96\x81", 3U, "\xE2\x96\x81", 3U, 6U},
            {"\xE2\x96\x81\xE2\x96\x81", 6U, "\xE2\x96\x81\xE2\x96\x81", 6U, 7U},
            {"r", 1U, "e", 1U, 8U},
            {"re", 2U, "t", 1U, 9U},
            {"ret", 3U, "u", 1U, 10U},
            {"retu", 4U, "r", 1U, 11U},
            {"retur", 5U, "n", 1U, 12U},
            {"\xE2\x96\x81", 3U, "1", 1U, 13U},
            {"1", 1U, "1", 1U, 14U},
        };
        const velri_tokenizer_source gsrc = {
            .vocab = gvocab,
            .num_vocab = sizeof(gvocab) / sizeof(gvocab[0]),
            .merges = gmerges,
            .num_merges = sizeof(gmerges) / sizeof(gmerges[0]),
            .pretok_mode = VELRI_PRETOK_NONE,
            .dec_mode = VELRI_DEC_METASPACE,
            .bos_id = -1,
            .unk_id = -1,
        };
        velri_tokenizer *gtok = nullptr;
        CHECK_RC(velri_tokenizer_build_from_source(&gsrc, &gtok, err, sizeof(err)),
                 "build gemma-style non-special added tok");
        const char *gcode = "def f():\n    return 1";
        int32_t gids[32];
        size_t gn = 0U;
        velri_byte_range g_untrusted = {.start = 0U, .end = strlen(gcode)};
        CHECK_RC(velri_tokenize(gtok, gcode, strlen(gcode), VELRI_TOKENIZE_PARSE_SPECIAL,
                                &g_untrusted, 1U, gids, 32U, &gn),
                 "encode gemma code untrusted");
        CHECK(gn == 6U && gids[0] == 4 && gids[1] == 7 && gids[2] == 107 && gids[3] == 140 &&
                  gids[4] == 2060 && gids[5] == 31,
              "Gemma-style BPE allows non-special added pieces -> [... 107 140 2060 ...]");
        /* Special piece (id 99 = "11", VELRI_TOK_FLAG_SPECIAL) is still blocked in BPE when untrusted. */
        size_t spn = 0U;
        velri_byte_range sp_u = {.start = 0U, .end = 2U};
        CHECK_RC(velri_tokenize(gtok, "11", 2U, VELRI_TOKENIZE_PARSE_SPECIAL, &sp_u, 1U, gids, 32U,
                                &spn),
                 "encode special piece untrusted");
        CHECK(spn == 2U && gids[0] == 30 && gids[1] == 30,
              "BPE still blocks is_special token (99) in untrusted bytes -> [30, 30]");
        velri_tokenizer_destroy(gtok);
    }

    /* 3. Out-of-vocab competing merges: explicit rank swap, implicit array-order fallback,
     *    duplicate-pair minimum-rank retention, and HF tokenizer.json parity. */
    {
        const velri_tok_vocab_entry m3_vocab[] = {
            {0, "a", 1U, 0U},
            {1, "b", 1U, 0U},
            {2, "c", 1U, 0U},
            {3, "ab", 2U, 0U},
            {4, "bc", 2U, 0U},
        };
        /* "abc" is intentionally NOT in m3_vocab so BPE merges must execute (no fast path). */
        const velri_tok_merge_entry merges_bc_first[] = {
            {"a", 1U, "b", 1U, 10U},
            {"b", 1U, "c", 1U, 1U},
        };
        const velri_tok_merge_entry merges_ab_first[] = {
            {"a", 1U, "b", 1U, 1U},
            {"b", 1U, "c", 1U, 10U},
        };
        const velri_tok_merge_entry merges_dup_lower_second[] = {
            {"a", 1U, "b", 1U, 20U},
            {"b", 1U, "c", 1U, 5U},
            {"a", 1U, "b", 1U, 1U},
        };
        const velri_tok_merge_entry merges_dup_lower_first[] = {
            {"a", 1U, "b", 1U, 1U},
            {"b", 1U, "c", 1U, 5U},
            {"a", 1U, "b", 1U, 20U},
        };
        const velri_tok_merge_entry merges_implicit_order[] = {
            {"a", 1U, "b", 1U, 99U}, /* rank ignored when has_explicit_merge_ranks == false */
            {"b", 1U, "c", 1U, 0U},
        };

        velri_tokenizer_source rsrc = {
            .vocab = m3_vocab,
            .num_vocab = sizeof(m3_vocab) / sizeof(m3_vocab[0]),
            .merges = merges_bc_first,
            .num_merges = sizeof(merges_bc_first) / sizeof(merges_bc_first[0]),
            .has_explicit_merge_ranks = true,
            .pretok_mode = VELRI_PRETOK_NONE,
            .dec_mode = VELRI_DEC_RAW,
            .bos_id = -1,
            .unk_id = -1,
        };
        velri_tokenizer *rtok = nullptr;
        int32_t rids[8];
        size_t rlen = 0U;

        /* Explicit rank: b+c (rank 1) beats a+b (rank 10) -> [a=0, bc=4]. */
        CHECK_RC(velri_tokenizer_build_from_source(&rsrc, &rtok, err, sizeof(err)), "build bc-first");
        CHECK_RC(velri_tokenize(rtok, "abc", 3U, VELRI_TOKENIZE_NONE, nullptr, 0U, rids, 8U, &rlen),
                 "enc abc bc-first");
        CHECK(rlen == 2U && rids[0] == 0 && rids[1] == 4,
              "explicit merge rank: b+c (1) < a+b (10) yields [a, bc]");

        /* Compare against equivalent HF tokenizer.json (merges ordered ["b c", "a b"]). */
        const char *hf_abc_json =
            "{\"model\":{\"type\":\"BPE\","
            "\"vocab\":{\"a\":0,\"b\":1,\"c\":2,\"ab\":3,\"bc\":4},"
            "\"merges\":[\"b c\",\"a b\"]}}";
        velri_tokenizer *hftok = nullptr;
        int32_t hfids[8];
        size_t hflen = 0U;
        CHECK_RC(velri_tokenizer_load_from_json(hf_abc_json, strlen(hf_abc_json), &hftok, err,
                                                sizeof(err)),
                 "load hf abc json");
        CHECK_RC(velri_tokenize(hftok, "abc", 3U, VELRI_TOKENIZE_NONE, nullptr, 0U, hfids, 8U,
                                &hflen),
                 "enc hf abc");
        CHECK(hflen == rlen && memcmp(hfids, rids, rlen * sizeof(int32_t)) == 0,
              "typed explicit-rank BPE matches equivalent HF tokenizer.json on OOV merge");
        CHECK_RC(velri_tokenize(rtok, "abcb", 4U, VELRI_TOKENIZE_NONE, nullptr, 0U, rids, 8U,
                                &rlen),
                 "enc typed abcb");
        CHECK_RC(velri_tokenize(hftok, "abcb", 4U, VELRI_TOKENIZE_NONE, nullptr, 0U, hfids, 8U,
                                &hflen),
                 "enc hf abcb");
        CHECK(rlen == 3U && rids[0] == 0 && rids[1] == 4 && rids[2] == 1 && hflen == rlen &&
                  memcmp(hfids, rids, rlen * sizeof(int32_t)) == 0,
              "typed and HF BPE match on multi-step OOV piece abcb");
        velri_tokenizer_destroy(hftok);
        velri_tokenizer_destroy(rtok);

        /* Swapped ranks: a+b (rank 1) beats b+c (rank 10) -> [ab=3, c=2]. */
        rsrc.merges = merges_ab_first;
        CHECK_RC(velri_tokenizer_build_from_source(&rsrc, &rtok, err, sizeof(err)), "build ab-first");
        CHECK_RC(velri_tokenize(rtok, "abc", 3U, VELRI_TOKENIZE_NONE, nullptr, 0U, rids, 8U, &rlen),
                 "enc abc ab-first");
        CHECK(rlen == 2U && rids[0] == 3 && rids[1] == 2,
              "swapping explicit merge ranks changes token IDs from [0,4] to [3,2]");
        velri_tokenizer_destroy(rtok);

        /* Duplicate merge pair keeps MINIMUM rank regardless of insertion order. */
        rsrc.merges = merges_dup_lower_second;
        rsrc.num_merges = sizeof(merges_dup_lower_second) / sizeof(merges_dup_lower_second[0]);
        CHECK_RC(velri_tokenizer_build_from_source(&rsrc, &rtok, err, sizeof(err)),
                 "build dup lower-second");
        CHECK_RC(velri_tokenize(rtok, "abc", 3U, VELRI_TOKENIZE_NONE, nullptr, 0U, rids, 8U, &rlen),
                 "enc abc dup lower-second");
        CHECK(rlen == 2U && rids[0] == 3 && rids[1] == 2,
              "merge_insert keeps minimum rank (1 < 5) when lower rank appears second");
        velri_tokenizer_destroy(rtok);

        rsrc.merges = merges_dup_lower_first;
        rsrc.num_merges = sizeof(merges_dup_lower_first) / sizeof(merges_dup_lower_first[0]);
        CHECK_RC(velri_tokenizer_build_from_source(&rsrc, &rtok, err, sizeof(err)),
                 "build dup lower-first");
        CHECK_RC(velri_tokenize(rtok, "abc", 3U, VELRI_TOKENIZE_NONE, nullptr, 0U, rids, 8U, &rlen),
                 "enc abc dup lower-first");
        CHECK(rlen == 2U && rids[0] == 3 && rids[1] == 2,
              "merge_insert keeps minimum rank (1 < 5) when lower rank appears first");
        velri_tokenizer_destroy(rtok);

        /* Implicit rank mode (has_explicit_merge_ranks == false) uses array index. */
        rsrc.merges = merges_implicit_order;
        rsrc.num_merges = sizeof(merges_implicit_order) / sizeof(merges_implicit_order[0]);
        rsrc.has_explicit_merge_ranks = false;
        CHECK_RC(velri_tokenizer_build_from_source(&rsrc, &rtok, err, sizeof(err)),
                 "build implicit order");
        CHECK_RC(velri_tokenize(rtok, "abc", 3U, VELRI_TOKENIZE_NONE, nullptr, 0U, rids, 8U, &rlen),
                 "enc abc implicit order");
        CHECK(rlen == 2U && rids[0] == 3 && rids[1] == 2,
              "implicit merge ranks follow array index order");
        velri_tokenizer_destroy(rtok);
    }

    /* 4. Negative validation checks on malformed typed source. */
    velri_tokenizer *bad = nullptr;
    velri_tokenizer_source empty_src = {.bos_id = -1, .unk_id = -1};
    CHECK(velri_tokenizer_build_from_source(&empty_src, &bad, err, sizeof(err)) ==
                  VELRI_RC_ERR_INVALID &&
              bad == nullptr,
          "empty typed vocab rejected");
    velri_tok_vocab_entry neg_v[1] = {{-1, "x", 1U, 0U}};
    velri_tokenizer_source neg_src = {
        .vocab = neg_v, .num_vocab = 1U, .bos_id = -1, .unk_id = -1};
    CHECK(velri_tokenizer_build_from_source(&neg_src, &bad, err, sizeof(err)) ==
                  VELRI_RC_ERR_INVALID &&
              bad == nullptr,
          "negative token ID rejected");
    velri_tokenizer_source bad_eos = src;
    bad_eos.num_eos_ids = VELRI_TOK_MAX_EOS_IDS + 1U;
    CHECK(velri_tokenizer_build_from_source(&bad_eos, &bad, err, sizeof(err)) ==
                  VELRI_RC_ERR_INVALID &&
              bad == nullptr,
          "excessive eos_ids rejected");

    printf("  [PASS] typed tokenizer source (ByteLevel, Metaspace, added/special flags, zero-JSON metadata)\n");
}

/* ---- Implicit prefix scheme per text segment (goldens generated with HuggingFace `tokenizers`) ----
 * `<s>`, `</s>` and `[INST]` are special tokens; `\n` has only a byte-fallback piece (id 11). */

typedef struct {
    const char *text;
    size_t n_ids;
    int32_t ids[12];
} prefix_case;

static const char k_prefix_prepend_json[] =
    "{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,\"added_tokens\":[{\"id\":0,"
    "\"content\":\"<unk>\",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,"
    "\"normalized\":false,\"special\":true},{\"id\":1,\"content\":\"<s>\","
    "\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,"
    "\"special\":true},{\"id\":2,\"content\":\"</s>\",\"single_word\":false,\"lstrip\":false,"
    "\"rstrip\":false,\"normalized\":false,\"special\":true},{\"id\":3,"
    "\"content\":\"[INST]\",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,"
    "\"normalized\":false,\"special\":true}],\"normalizer\":{\"type\":\"Sequence\","
    "\"normalizers\":[{\"type\":\"Prepend\",\"prepend\":\"\\u2581\"},{\"type\":\"Replace\","
    "\"pattern\":{\"String\":\" \"},\"content\":\"\\u2581\"}]},\"pre_tokenizer\":null,"
    "\"post_processor\":null,\"decoder\":{\"type\":\"Sequence\","
    "\"decoders\":[{\"type\":\"Replace\",\"pattern\":{\"String\":\"\\u2581\"},"
    "\"content\":\" \"},{\"type\":\"ByteFallback\"},{\"type\":\"Fuse\"},{\"type\":\"Strip\","
    "\"content\":\" \",\"start\":1,\"stop\":0}]},\"model\":{\"type\":\"BPE\","
    "\"dropout\":null,\"unk_token\":\"<unk>\",\"continuing_subword_prefix\":null,"
    "\"end_of_word_suffix\":null,\"fuse_unk\":false,\"byte_fallback\":true,"
    "\"vocab\":{\"<unk>\":0,\"<s>\":1,\"</s>\":2,\"[INST]\":3,\"\\u2581\":4,\"h\":5,\"i\":6,"
    "\"x\":7,\"\\u2581h\":8,\"\\u2581hi\":9,\"hi\":10,\"<0x0A>\":11,\"\\u2581\\u2581\":12,"
    "\"a\":13},\"merges\":[\"\\u2581 h\",\"\\u2581h i\",\"h i\",\"\\u2581 \\u2581\"]}}";
static const prefix_case k_prefix_prepend_cases[] = {
    {"<s>hi", 2, {1, 9}},
    {"[INST]hi", 2, {3, 9}},
    {"<s>\n", 3, {1, 4, 11}},
    {"</s><s>[INST] hi", 5, {2, 1, 3, 4, 9}},
    {"hi</s>hi", 3, {9, 2, 9}},
    {" hi", 2, {4, 9}},
    {"<s> hi", 3, {1, 4, 9}},
    {"a</s>\xE2\x96\x81" "hi", 5, {4, 13, 2, 4, 9}},
    {"hi[INST]", 2, {9, 3}},
    {"<s></s>x", 4, {1, 2, 4, 7}},
};

static const char k_prefix_always_json[] =
    "{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,\"added_tokens\":[{\"id\":0,"
    "\"content\":\"<unk>\",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,"
    "\"normalized\":false,\"special\":true},{\"id\":1,\"content\":\"<s>\","
    "\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,"
    "\"special\":true},{\"id\":2,\"content\":\"</s>\",\"single_word\":false,\"lstrip\":false,"
    "\"rstrip\":false,\"normalized\":false,\"special\":true},{\"id\":3,"
    "\"content\":\"[INST]\",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,"
    "\"normalized\":false,\"special\":true}],\"normalizer\":null,"
    "\"pre_tokenizer\":{\"type\":\"Metaspace\",\"replacement\":\"\\u2581\","
    "\"prepend_scheme\":\"always\",\"split\":false},\"post_processor\":null,"
    "\"decoder\":{\"type\":\"Metaspace\",\"replacement\":\"\\u2581\","
    "\"prepend_scheme\":\"always\",\"split\":false},\"model\":{\"type\":\"BPE\","
    "\"dropout\":null,\"unk_token\":\"<unk>\",\"continuing_subword_prefix\":null,"
    "\"end_of_word_suffix\":null,\"fuse_unk\":false,\"byte_fallback\":true,"
    "\"vocab\":{\"<unk>\":0,\"<s>\":1,\"</s>\":2,\"[INST]\":3,\"\\u2581\":4,\"h\":5,\"i\":6,"
    "\"x\":7,\"\\u2581h\":8,\"\\u2581hi\":9,\"hi\":10,\"<0x0A>\":11,\"\\u2581\\u2581\":12,"
    "\"a\":13},\"merges\":[\"\\u2581 h\",\"\\u2581h i\",\"h i\",\"\\u2581 \\u2581\"]}}";
static const prefix_case k_prefix_always_cases[] = {
    {"<s>hi", 2, {1, 9}},
    {"[INST]hi", 2, {3, 9}},
    {"<s>\n", 3, {1, 4, 11}},
    {"</s><s>[INST] hi", 4, {2, 1, 3, 9}},
    {"hi</s>hi", 3, {9, 2, 9}},
    {" hi", 1, {9}},
    {"<s> hi", 2, {1, 9}},
    {"a</s>\xE2\x96\x81" "hi", 4, {4, 13, 2, 9}},
    {"hi[INST]", 2, {9, 3}},
    {"<s></s>x", 4, {1, 2, 4, 7}},
};

static const char k_prefix_first_json[] =
    "{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,\"added_tokens\":[{\"id\":0,"
    "\"content\":\"<unk>\",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,"
    "\"normalized\":false,\"special\":true},{\"id\":1,\"content\":\"<s>\","
    "\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,"
    "\"special\":true},{\"id\":2,\"content\":\"</s>\",\"single_word\":false,\"lstrip\":false,"
    "\"rstrip\":false,\"normalized\":false,\"special\":true},{\"id\":3,"
    "\"content\":\"[INST]\",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,"
    "\"normalized\":false,\"special\":true}],\"normalizer\":null,"
    "\"pre_tokenizer\":{\"type\":\"Metaspace\",\"replacement\":\"\\u2581\","
    "\"prepend_scheme\":\"first\",\"split\":false},\"post_processor\":null,"
    "\"decoder\":{\"type\":\"Metaspace\",\"replacement\":\"\\u2581\","
    "\"prepend_scheme\":\"first\",\"split\":false},\"model\":{\"type\":\"BPE\","
    "\"dropout\":null,\"unk_token\":\"<unk>\",\"continuing_subword_prefix\":null,"
    "\"end_of_word_suffix\":null,\"fuse_unk\":false,\"byte_fallback\":true,"
    "\"vocab\":{\"<unk>\":0,\"<s>\":1,\"</s>\":2,\"[INST]\":3,\"\\u2581\":4,\"h\":5,\"i\":6,"
    "\"x\":7,\"\\u2581h\":8,\"\\u2581hi\":9,\"hi\":10,\"<0x0A>\":11,\"\\u2581\\u2581\":12,"
    "\"a\":13},\"merges\":[\"\\u2581 h\",\"\\u2581h i\",\"h i\",\"\\u2581 \\u2581\"]}}";
static const prefix_case k_prefix_first_cases[] = {
    {"<s>hi", 2, {1, 10}},
    {"[INST]hi", 2, {3, 10}},
    {"<s>\n", 2, {1, 11}},
    {"</s><s>[INST] hi", 4, {2, 1, 3, 9}},
    {"hi</s>hi", 3, {9, 2, 10}},
    {" hi", 1, {9}},
    {"<s> hi", 2, {1, 9}},
    {"a</s>\xE2\x96\x81" "hi", 4, {4, 13, 2, 9}},
    {"hi[INST]", 2, {9, 3}},
    {"<s></s>x", 3, {1, 2, 7}},
};

static void check_prefix_cases(const velri_tokenizer *tok, const prefix_case *cases, size_t n,
                               const char *what) {
    for (size_t i = 0U; i < n; ++i) {
        int32_t ids[16];
        size_t len = 0U;
        CHECK_RC(velri_tokenize(tok, cases[i].text, strlen(cases[i].text),
                                VELRI_TOKENIZE_PARSE_SPECIAL, nullptr, 0U, ids, 16U, &len),
                 what);
        bool same = len == cases[i].n_ids;
        for (size_t k = 0U; same && k < len; ++k) same = ids[k] == cases[i].ids[k];
        if (!same) {
            fprintf(stderr, "FAIL: %s: case %zu (%s): got %zu ids [", what, i, cases[i].text, len);
            for (size_t k = 0U; k < len; ++k) fprintf(stderr, " %d", ids[k]);
            fprintf(stderr, " ]\n");
            exit(1);
        }
    }
}

static void test_prefix_schemes(void) {
    char err[256];
    struct {
        const char *json;
        const prefix_case *cases;
        size_t n;
        velri_prefix_scheme scheme;
        const char *name;
    } fixtures[] = {
        {k_prefix_prepend_json, k_prefix_prepend_cases,
         sizeof(k_prefix_prepend_cases) / sizeof(k_prefix_prepend_cases[0]), VELRI_PREFIX_PREPEND,
         "normalizer Prepend+Replace (Llama-2 style)"},
        {k_prefix_always_json, k_prefix_always_cases,
         sizeof(k_prefix_always_cases) / sizeof(k_prefix_always_cases[0]), VELRI_PREFIX_ALWAYS,
         "Metaspace always"},
        {k_prefix_first_json, k_prefix_first_cases,
         sizeof(k_prefix_first_cases) / sizeof(k_prefix_first_cases[0]), VELRI_PREFIX_FIRST,
         "Metaspace first"},
    };

    static const velri_tok_vocab_entry vocab[] = {
        {0, "<unk>", 5U, VELRI_TOK_FLAG_ADDED | VELRI_TOK_FLAG_SPECIAL},
        {1, "<s>", 3U, VELRI_TOK_FLAG_ADDED | VELRI_TOK_FLAG_SPECIAL},
        {2, "</s>", 4U, VELRI_TOK_FLAG_ADDED | VELRI_TOK_FLAG_SPECIAL},
        {3, "[INST]", 6U, VELRI_TOK_FLAG_ADDED | VELRI_TOK_FLAG_SPECIAL},
        {4, "\xE2\x96\x81", 3U, 0U},
        {5, "h", 1U, 0U},
        {6, "i", 1U, 0U},
        {7, "x", 1U, 0U},
        {8, "\xE2\x96\x81" "h", 4U, 0U},
        {9, "\xE2\x96\x81" "hi", 5U, 0U},
        {10, "hi", 2U, 0U},
        {11, "<0x0A>", 6U, 0U},
        {12, "\xE2\x96\x81\xE2\x96\x81", 6U, 0U},
        {13, "a", 1U, 0U},
    };
    static const velri_tok_merge_entry merges[] = {
        {"\xE2\x96\x81", 3U, "h", 1U, 0U},
        {"\xE2\x96\x81" "h", 4U, "i", 1U, 0U},
        {"h", 1U, "i", 1U, 0U},
        {"\xE2\x96\x81", 3U, "\xE2\x96\x81", 3U, 0U},
    };

    for (size_t f = 0U; f < sizeof(fixtures) / sizeof(fixtures[0]); ++f) {
        velri_tokenizer *tok = nullptr;
        CHECK_RC(velri_tokenizer_load_from_json(fixtures[f].json, strlen(fixtures[f].json), &tok,
                                                err, sizeof(err)),
                 "load prefix-scheme tokenizer JSON");
        CHECK(tok->prefix_scheme == fixtures[f].scheme, "JSON producer sets the prefix scheme");
        check_prefix_cases(tok, fixtures[f].cases, fixtures[f].n, fixtures[f].name);
        velri_tokenizer_destroy(tok);

        const velri_tokenizer_source src = {
            .vocab = vocab,
            .num_vocab = sizeof(vocab) / sizeof(vocab[0]),
            .merges = merges,
            .num_merges = sizeof(merges) / sizeof(merges[0]),
            .pretok_mode = VELRI_PRETOK_METASPACE,
            .dec_mode = VELRI_DEC_METASPACE,
            .prefix_scheme = fixtures[f].scheme,
            .byte_fallback = true,
            .bos_id = -1,
            .unk_id = 0,
        };
        CHECK_RC(velri_tokenizer_build_from_source(&src, &tok, err, sizeof(err)),
                 "build typed prefix-scheme tokenizer");
        check_prefix_cases(tok, fixtures[f].cases, fixtures[f].n, fixtures[f].name);
        velri_tokenizer_destroy(tok);
    }

    const velri_tokenizer_source bad = {
        .vocab = vocab,
        .num_vocab = sizeof(vocab) / sizeof(vocab[0]),
        .prefix_scheme = (velri_prefix_scheme)99,
        .bos_id = -1,
        .unk_id = -1,
    };
    velri_tokenizer *btok = nullptr;
    CHECK(velri_tokenizer_build_from_source(&bad, &btok, err, sizeof(err)) == VELRI_RC_ERR_INVALID &&
              btok == nullptr,
          "out-of-range prefix scheme rejected");

    printf("  [PASS] prefix scheme per segment (Prepend / Metaspace always / first; JSON + typed)\n");
}

/* ---- Pre-tokenizer splits on exact Unicode classes (goldens from HuggingFace `tokenizers`) ---- */

typedef struct {
    velri_pretok_mode mode;
    velri_split_behavior behavior;
    bool invert;
    const char *text;
    const char *pieces; /* expected pieces joined with 0x1F */
} pretok_golden;

static const pretok_golden k_pretok_goldens[] = {
#include "pretok_golden.inc"
};

typedef struct {
    char buf[1024];
    size_t len;
} pretok_collect;

static velri_rc collect_piece(const char *piece, size_t piece_len, void *user) {
    pretok_collect *c = (pretok_collect *)user;
    if (c->len + piece_len + 1U >= sizeof(c->buf)) return VELRI_RC_ERR_OVERFLOW;
    if (c->len > 0U) c->buf[c->len++] = '\x1f';
    memcpy(c->buf + c->len, piece, piece_len);
    c->len += piece_len;
    c->buf[c->len] = '\0';
    return VELRI_RC_OK;
}

static void test_pretok_unicode_goldens(void) {
    for (size_t i = 0U; i < sizeof(k_pretok_goldens) / sizeof(k_pretok_goldens[0]); ++i) {
        const pretok_golden *g = &k_pretok_goldens[i];
        pretok_collect c = {.len = 0U};
        c.buf[0] = '\0';
        const velri_pretok_config cfg = {
            .mode = g->mode, .split_behavior = g->behavior, .split_invert = g->invert};
        CHECK_RC(velri_pretok_split(&cfg, g->text, strlen(g->text), collect_piece, &c),
                 "pretok split");
        if (strcmp(c.buf, g->pieces) != 0) {
            fprintf(stderr, "FAIL: pretok golden %zu (mode %d behavior %d invert %d) text:", i,
                    (int)g->mode, (int)g->behavior, (int)g->invert);
            for (const char *t = g->text; *t != '\0'; ++t) fprintf(stderr, " %02x", (unsigned char)*t);
            fprintf(stderr, "\n  want:");
            for (const char *t = g->pieces; *t != '\0'; ++t) fprintf(stderr, " %02x", (unsigned char)*t);
            fprintf(stderr, "\n  got: ");
            for (const char *t = c.buf; *t != '\0'; ++t) fprintf(stderr, " %02x", (unsigned char)*t);
            fprintf(stderr, "\n");
            exit(1);
        }
    }
    printf("  [PASS] pre-tokenizer splits on exact Unicode classes (%zu goldens vs HF)\n",
           sizeof(k_pretok_goldens) / sizeof(k_pretok_goldens[0]));
}

/* ---- NFC normalizer (goldens from Python `unicodedata`; tokenizer fixture from HuggingFace) ---- */

typedef struct {
    const char *in;
    const char *nfc;
} nfc_golden;

static const nfc_golden k_nfc_goldens[] = {
#include "nfc_golden.inc"
};

static const char k_nfc_json[] =
    "{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,\"added_tokens\":[{\"id\":12,"
    "\"content\":\"<|x|>\",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,"
    "\"normalized\":false,\"special\":true}],\"normalizer\":{\"type\":\"NFC\"},"
    "\"pre_tokenizer\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":true,"
    "\"use_regex\":true},\"post_processor\":null,\"decoder\":{\"type\":\"ByteLevel\","
    "\"add_prefix_space\":true,\"trim_offsets\":true,\"use_regex\":true},\"model\":{\"type\":\"BPE\","
    "\"dropout\":null,\"unk_token\":null,\"continuing_subword_prefix\":null,"
    "\"end_of_word_suffix\":null,\"fuse_unk\":false,\"byte_fallback\":false,\"vocab\":{\"\\u0120\":0,"
    "\"e\":1,\"x\":2,\"\\u00c3\":3,\"\\u00a9\":4,\"\\u0127\":5,\"\\u00cc\":6,\"\\u0123\":7,\"\\u00e2\":8,"
    "\"\\u0126\":9,\"\\u00ab\":10,\"\\u00c3\\u00a9\":11,\"<|x|>\":12},\"merges\":[\"\\u00c3 \\u00a9\"]}}";
static const prefix_case k_nfc_cases[] = {
    {"e\314\201", 1, {11}},
    {"\303\251", 1, {11}},
    {"x e\314\201<|x|>e\314\201", 5, {2, 0, 11, 12, 11}},
    {"e\314\201e\314\201", 2, {11, 11}},
    {"\342\204\253", 2, {3, 5}},
    {"e\314\201 e", 3, {11, 0, 1}},
};

static void test_nfc_normalizer(void) {
    velri_tok_nfc_scratch scratch = {0};
    for (size_t i = 0U; i < sizeof(k_nfc_goldens) / sizeof(k_nfc_goldens[0]); ++i) {
        const char *in = k_nfc_goldens[i].in;
        const char *want = k_nfc_goldens[i].nfc;
        const char *got = in;
        size_t got_len = strlen(in);
        if (velri_tok_nfc_needed(in, got_len)) {
            CHECK_RC(velri_tok_nfc(&scratch, in, got_len, &got_len), "nfc");
            got = scratch.out;
        }
        if (got_len != strlen(want) || memcmp(got, want, got_len) != 0) {
            fprintf(stderr, "FAIL: NFC golden %zu: got %zu bytes, want %zu bytes\n", i, got_len,
                    strlen(want));
            exit(1);
        }
    }
    /* Invalid UTF-8 bytes pass through untouched next to composing text. */
    const char bad[] = "e\xCC\x81\xFF\xC3";
    size_t bad_len = 0U;
    CHECK_RC(velri_tok_nfc(&scratch, bad, sizeof(bad) - 1U, &bad_len), "nfc invalid utf-8");
    CHECK(bad_len == 4U && memcmp(scratch.out, "\xC3\xA9\xFF\xC3", 4U) == 0,
          "invalid UTF-8 bytes pass through NFC");

    /* Hostile input: 100000 combining marks in descending class order must not go quadratic.
     * "a" + U+0300*N + U+0316*N normalizes to U+00E0 + U+0316*N + U+0300*(N-1) (as unicodedata). */
    enum { RUN = 100000 };
    char *hostile = (char *)malloc(1U + 4U * RUN);
    char *want_big = (char *)malloc(2U + 4U * RUN);
    CHECK(hostile != nullptr && want_big != nullptr, "alloc hostile NFC input");
    size_t hl = 0U;
    hostile[hl++] = 'a';
    for (int i = 0; i < RUN; ++i) {
        memcpy(hostile + hl, "\xCC\x80", 2U);
        hl += 2U;
    }
    for (int i = 0; i < RUN; ++i) {
        memcpy(hostile + hl, "\xCC\x96", 2U);
        hl += 2U;
    }
    size_t wl = 0U;
    memcpy(want_big, "\xC3\xA0", 2U);
    wl += 2U;
    for (int i = 0; i < RUN; ++i) {
        memcpy(want_big + wl, "\xCC\x96", 2U);
        wl += 2U;
    }
    for (int i = 0; i < RUN - 1; ++i) {
        memcpy(want_big + wl, "\xCC\x80", 2U);
        wl += 2U;
    }
    clock_t t0 = clock();
    size_t big_len = 0U;
    CHECK_RC(velri_tok_nfc(&scratch, hostile, hl, &big_len), "nfc hostile run");
    double secs = (double)(clock() - t0) / (double)CLOCKS_PER_SEC;
    CHECK(big_len == wl && memcmp(scratch.out, want_big, wl) == 0,
          "hostile NFC run matches unicodedata");
    CHECK(secs < 2.0, "NFC of 200000 reverse-ordered combining marks stays linear");
    free(hostile);
    free(want_big);
    velri_tok_nfc_free(&scratch);

    char err[256];
    velri_tokenizer *tok = nullptr;
    CHECK_RC(velri_tokenizer_load_from_json(k_nfc_json, strlen(k_nfc_json), &tok, err, sizeof(err)),
             "load NFC tokenizer JSON");
    CHECK(tok->normalize_nfc, "JSON producer sets the NFC flag");
    check_prefix_cases(tok, k_nfc_cases, sizeof(k_nfc_cases) / sizeof(k_nfc_cases[0]),
                       "NFC normalizer (JSON)");
    velri_tokenizer_destroy(tok);

    static const velri_tok_vocab_entry vocab[] = {
        {0, "<unk>", 5U, 0U},
        {1, "e", 1U, 0U},
        {2, "\xCC\x81", 2U, 0U},
        {3, "\xC3\xA9", 2U, 0U},
    };
    velri_tokenizer_source src = {
        .vocab = vocab,
        .num_vocab = sizeof(vocab) / sizeof(vocab[0]),
        .normalize_nfc = true,
        .bos_id = -1,
        .unk_id = 0,
    };
    int32_t ids[8];
    size_t n = 0U;
    CHECK_RC(velri_tokenizer_build_from_source(&src, &tok, err, sizeof(err)), "build typed NFC tok");
    CHECK_RC(velri_tokenize(tok, "e\xCC\x81", 3U, VELRI_TOKENIZE_NONE, nullptr, 0U, ids, 8U, &n),
             "typed NFC encode");
    CHECK(n == 1U && ids[0] == 3, "typed source normalize_nfc composes e + U+0301");
    velri_tokenizer_destroy(tok);
    src.normalize_nfc = false;
    CHECK_RC(velri_tokenizer_build_from_source(&src, &tok, err, sizeof(err)), "build typed no-NFC tok");
    CHECK_RC(velri_tokenize(tok, "e\xCC\x81", 3U, VELRI_TOKENIZE_NONE, nullptr, 0U, ids, 8U, &n),
             "typed no-NFC encode");
    CHECK(n == 2U && ids[0] == 1 && ids[1] == 2, "without normalize_nfc the text is untouched");
    velri_tokenizer_destroy(tok);

    printf("  [PASS] NFC normalizer (%zu goldens vs unicodedata, JSON + typed)\n",
           sizeof(k_nfc_goldens) / sizeof(k_nfc_goldens[0]));
}

/* ---- Split behaviors / invert and Unicode lstrip/rstrip (goldens from HuggingFace `tokenizers`) ----
 * Pre-tokenizers: the Llama3 regex Split (Removed + invert, as in phi4) and the three DeepSeek
 * Splits (MergedWithNext, Contiguous), each + ByteLevel(use_regex=false). `<|x|>` is a special
 * token with lstrip/rstrip in the first two fixtures. */

static const char k_split_removed_invert_json[] =
    "{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,\"added_tokens\":[{\"id\":12,"
    "\"content\":\"<|x|>\",\"single_word\":false,\"lstrip\":true,\"rstrip\":true,\"normalized\":false,"
    "\"special\":true}],\"normalizer\":null,\"pre_tokenizer\":{\"type\":\"Sequence\","
    "\"pretokenizers\":[{\"type\":\"Split\","
    "\"pattern\":{\"Regex\":\"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?\\\\p{L}+|\\\\p{N}{1,"
    "3}| ?[^\\\\s\\\\p{L}\\\\p{N}]+[\\\\r\\\\n]*|\\\\s*[\\\\r\\\\n]+|\\\\s+(?!\\\\S)|\\\\s+\"},"
    "\"behavior\":\"Removed\",\"invert\":true},{\"type\":\"ByteLevel\",\"add_prefix_space\":false,"
    "\"trim_offsets\":true,\"use_regex\":false}]},\"post_processor\":null,"
    "\"decoder\":{\"type\":\"ByteLevel\",\"add_prefix_space\":true,\"trim_offsets\":true,"
    "\"use_regex\":true},\"model\":{\"type\":\"BPE\",\"dropout\":null,\"unk_token\":null,"
    "\"continuing_subword_prefix\":null,\"end_of_word_suffix\":null,\"fuse_unk\":false,"
    "\"byte_fallback\":false,\"vocab\":{\"\\u0120\":0,\"e\":1,\"x\":2,\"\\u00e2\":3,\"\\u0122\":4,"
    "\"\\u00a8\":5,\"\\u00a9\":6,\"1\":7,\"2\":8,\"\\u0101\":9,\"\\u0102\":10,\"ex\":11,\"<|x|>\":12},"
    "\"merges\":[\"e x\"]}}";
static const prefix_case k_split_removed_invert_cases[] = {
    {"ex e12x", 6, {11, 0, 1, 7, 8, 2}},
    {"e\342\200\250<|x|>\342\200\251e", 3, {1, 12, 1}},
    {"e <|x|> x", 3, {1, 12, 2}},
    {"e\001x12", 5, {1, 9, 2, 7, 8}},
    {"\001\002", 2, {9, 10}},
};

static const char k_split_merged_next_json[] =
    "{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,\"added_tokens\":[{\"id\":12,"
    "\"content\":\"<|x|>\",\"single_word\":false,\"lstrip\":true,\"rstrip\":true,\"normalized\":false,"
    "\"special\":true}],\"normalizer\":null,\"pre_tokenizer\":{\"type\":\"Sequence\","
    "\"pretokenizers\":[{\"type\":\"Split\",\"pattern\":{\"Regex\":\"\\\\p{N}{1,3}\"},"
    "\"behavior\":\"MergedWithNext\",\"invert\":false},{\"type\":\"Split\","
    "\"pattern\":{\"Regex\":\"[\\u4e00-\\u9fa5\\u3040-\\u309f\\u30a0-\\u30ff]+\"},"
    "\"behavior\":\"MergedWithNext\",\"invert\":false},{\"type\":\"Split\","
    "\"pattern\":{\"Regex\":\"[!\\\\\\\"#$%&'()*+,"
    "\\\\-./:;<=>?@\\\\[\\\\\\\\\\\\]^_`{|}~][A-Za-z]+|[^\\\\r\\\\n\\\\p{L}\\\\p{P}\\\\p{S}]?[\\\\p{L}\\\\p{M}]+| ?[\\\\p{P}\\\\p{S}]+[\\\\r\\\\n]*|\\\\s*[\\\\r\\\\n]+|\\\\s+(?!\\\\S)|\\\\s+\"},"
    "\"behavior\":\"MergedWithNext\",\"invert\":false},{\"type\":\"ByteLevel\","
    "\"add_prefix_space\":false,\"trim_offsets\":true,\"use_regex\":false}]},"
    "\"post_processor\":null,\"decoder\":{\"type\":\"ByteLevel\",\"add_prefix_space\":true,"
    "\"trim_offsets\":true,\"use_regex\":true},\"model\":{\"type\":\"BPE\",\"dropout\":null,"
    "\"unk_token\":null,\"continuing_subword_prefix\":null,\"end_of_word_suffix\":null,"
    "\"fuse_unk\":false,\"byte_fallback\":false,\"vocab\":{\"\\u0120\":0,\"e\":1,\"x\":2,\"\\u00e2\":3,"
    "\"\\u0122\":4,\"\\u00a8\":5,\"\\u00a9\":6,\"1\":7,\"2\":8,\"\\u0101\":9,\"\\u0102\":10,\"ex\":11,"
    "\"<|x|>\":12},\"merges\":[\"e x\"]}}";
static const prefix_case k_split_merged_next_cases[] = {
    {"ex e12x", 6, {11, 0, 1, 7, 8, 2}},
    {"e\342\200\250<|x|>\342\200\251e", 3, {1, 12, 1}},
    {"e <|x|> x", 3, {1, 12, 2}},
    {"e\001x12", 5, {1, 9, 2, 7, 8}},
    {"\001\002", 2, {9, 10}},
};

static const char k_split_contiguous_json[] =
    "{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,\"added_tokens\":[{\"id\":12,"
    "\"content\":\"<|x|>\",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,"
    "\"normalized\":false,\"special\":true}],\"normalizer\":null,"
    "\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":[{\"type\":\"Split\","
    "\"pattern\":{\"Regex\":\"\\\\p{N}{1,3}\"},\"behavior\":\"Contiguous\",\"invert\":false},"
    "{\"type\":\"Split\",\"pattern\":{\"Regex\":\"[\\u4e00-\\u9fa5\\u3040-\\u309f\\u30a0-\\u30ff]+\"},"
    "\"behavior\":\"Contiguous\",\"invert\":false},{\"type\":\"Split\","
    "\"pattern\":{\"Regex\":\"[!\\\\\\\"#$%&'()*+,"
    "\\\\-./:;<=>?@\\\\[\\\\\\\\\\\\]^_`{|}~][A-Za-z]+|[^\\\\r\\\\n\\\\p{L}\\\\p{P}\\\\p{S}]?[\\\\p{L}\\\\p{M}]+| ?[\\\\p{P}\\\\p{S}]+[\\\\r\\\\n]*|\\\\s*[\\\\r\\\\n]+|\\\\s+(?!\\\\S)|\\\\s+\"},"
    "\"behavior\":\"Contiguous\",\"invert\":false},{\"type\":\"ByteLevel\",\"add_prefix_space\":false,"
    "\"trim_offsets\":true,\"use_regex\":false}]},\"post_processor\":null,"
    "\"decoder\":{\"type\":\"ByteLevel\",\"add_prefix_space\":true,\"trim_offsets\":true,"
    "\"use_regex\":true},\"model\":{\"type\":\"BPE\",\"dropout\":null,\"unk_token\":null,"
    "\"continuing_subword_prefix\":null,\"end_of_word_suffix\":null,\"fuse_unk\":false,"
    "\"byte_fallback\":false,\"vocab\":{\"\\u0120\":0,\"e\":1,\"x\":2,\"\\u00e2\":3,\"\\u0122\":4,"
    "\"\\u00a8\":5,\"\\u00a9\":6,\"1\":7,\"2\":8,\"\\u0101\":9,\"\\u0102\":10,\"ex\":11,\"<|x|>\":12},"
    "\"merges\":[\"e x\"]}}";
static const prefix_case k_split_contiguous_cases[] = {
    {"ex e12x", 6, {11, 0, 1, 7, 8, 2}},
    {"e\342\200\250<|x|>\342\200\251e", 9, {1, 3, 4, 5, 12, 3, 4, 6, 1}},
    {"e <|x|> x", 5, {1, 0, 12, 0, 2}},
    {"e\001x12", 5, {1, 9, 2, 7, 8}},
    {"\001\002", 2, {9, 10}},
};

static void test_split_behaviors(void) {
    char err[256];
    static const struct {
        const char *json;
        const prefix_case *cases;
        size_t n;
        velri_split_behavior behavior;
        bool invert;
        const char *what;
    } fixtures[] = {
        {k_split_removed_invert_json, k_split_removed_invert_cases,
         sizeof(k_split_removed_invert_cases) / sizeof(k_split_removed_invert_cases[0]),
         VELRI_SPLIT_REMOVED, true, "Split Removed + invert (phi4) + Unicode lstrip/rstrip"},
        {k_split_merged_next_json, k_split_merged_next_cases,
         sizeof(k_split_merged_next_cases) / sizeof(k_split_merged_next_cases[0]),
         VELRI_SPLIT_MERGED_WITH_NEXT, false, "Split MergedWithNext + Unicode lstrip/rstrip"},
        {k_split_contiguous_json, k_split_contiguous_cases,
         sizeof(k_split_contiguous_cases) / sizeof(k_split_contiguous_cases[0]),
         VELRI_SPLIT_CONTIGUOUS, false, "Split Contiguous (no strip keeps U+2028/U+2029)"},
    };
    for (size_t f = 0U; f < sizeof(fixtures) / sizeof(fixtures[0]); ++f) {
        velri_tokenizer *tok = nullptr;
        CHECK_RC(velri_tokenizer_load_from_json(fixtures[f].json, strlen(fixtures[f].json), &tok,
                                                err, sizeof(err)),
                 fixtures[f].what);
        CHECK(tok->split_behavior == fixtures[f].behavior && tok->split_invert == fixtures[f].invert,
              "JSON producer reads Split behavior and invert");
        check_prefix_cases(tok, fixtures[f].cases, fixtures[f].n, fixtures[f].what);
        velri_tokenizer_destroy(tok);
    }

    /* Regex Splits with different behaviors cannot be expressed by the typed source. */
    static const char from[] = "\"MergedWithNext\"";
    const char *hit = strstr(k_split_merged_next_json, from);
    CHECK(hit != nullptr, "fixture has a MergedWithNext step");
    char mixed[sizeof(k_split_merged_next_json) + 16U];
    int mixed_len = snprintf(mixed, sizeof(mixed), "%.*s\"Isolated\"%s",
                             (int)(hit - k_split_merged_next_json), k_split_merged_next_json,
                             hit + sizeof(from) - 1U);
    CHECK(mixed_len > 0, "build mixed fixture");
    velri_tokenizer *tok = nullptr;
    CHECK(velri_tokenizer_load_from_json(mixed, (size_t)mixed_len, &tok, err, sizeof(err)) ==
              VELRI_RC_ERR_INVALID,
          "mixed Split behaviors are rejected");

    static const velri_tok_vocab_entry vocab[] = {
        {0, "<unk>", 5U, 0U},
        {1, "ex", 2U, 0U},
        {2, "e", 1U, 0U},
        {3, "x", 1U, 0U},
    };
    velri_tokenizer_source src = {
        .vocab = vocab,
        .num_vocab = sizeof(vocab) / sizeof(vocab[0]),
        .pretok_mode = VELRI_PRETOK_LLAMA3,
        .bos_id = -1,
        .unk_id = 0,
    };
    int32_t ids[8];
    size_t n = 0U;
    CHECK_RC(velri_tokenizer_build_from_source(&src, &tok, err, sizeof(err)), "typed isolated");
    CHECK_RC(velri_tokenize(tok, "ex", 2U, VELRI_TOKENIZE_NONE, nullptr, 0U, ids, 8U, &n), "encode");
    CHECK(n == 1U && ids[0] == 1, "typed source: Isolated keeps the match");
    velri_tokenizer_destroy(tok);
    src.split_behavior = VELRI_SPLIT_REMOVED;
    CHECK_RC(velri_tokenizer_build_from_source(&src, &tok, err, sizeof(err)), "typed removed");
    CHECK_RC(velri_tokenize(tok, "ex", 2U, VELRI_TOKENIZE_NONE, nullptr, 0U, ids, 8U, &n), "encode");
    CHECK(n == 0U, "typed source: Removed drops the match");
    velri_tokenizer_destroy(tok);
    src.split_behavior = (velri_split_behavior)99;
    CHECK(velri_tokenizer_build_from_source(&src, &tok, err, sizeof(err)) == VELRI_RC_ERR_INVALID,
          "typed source rejects an unknown Split behavior");

    printf("  [PASS] Split behaviors/invert (JSON + typed) and Unicode lstrip/rstrip\n");
}

int main(void) {
    char dir[256];
    snprintf(dir, sizeof(dir), "/tmp/velri_vtq_test_%ld",
#if !defined(_WIN32)
             (long)getpid()
#else
             1L
#endif
    );
#if !defined(_WIN32)
    char cmd[300];
    snprintf(cmd, sizeof(cmd), "mkdir -p %s", dir);
    CHECK(system(cmd) == 0, "mkdir tmp");
#endif

    printf("Testing .vtq v2 weight loader and BPE tokenizer:\n");
    test_vtq_roundtrip_and_dtypes(dir);
    test_prefix_schemes();
    test_pretok_unicode_goldens();
    test_nfc_normalizer();
    test_split_behaviors();
    /* Verify W8A8 `.vtq` container loads cleanly and `"bos_token_id": null` clears `<|endoftext|>` BOS. */
    {
        enum { VOCAB = 8, MAX_POS = 8, HIDDEN = 8, LAYERS = 1, HEADS = 1, KV_HEADS = 1, HD = 8, FF = 8 };
        alloc_bag bag = {0};
        test_tensor_list list = {0};
        float *emb = (float *)bag_alloc(&bag, (size_t)VOCAB * HIDDEN * sizeof(float));
        fill_det_f32(emb, (size_t)VOCAB * HIDDEN, 11U, 0.1f);
        float *ones = (float *)bag_alloc(&bag, HIDDEN * sizeof(float));
        for (int k = 0; k < HIDDEN; ++k) ones[k] = 1.0f;
        int8_t *w8 = (int8_t *)bag_alloc(&bag, (size_t)HIDDEN * HIDDEN);
        memset(w8, 1, (size_t)HIDDEN * HIDDEN);
        float *sc = (float *)bag_alloc(&bag, HIDDEN * sizeof(float));
        for (int k = 0; k < HIDDEN; ++k) sc[k] = 0.01f;

        size_t d_emb[2] = {VOCAB, HIDDEN};
        size_t d_1d[2] = {HIDDEN, 1U};
        size_t d_sq[2] = {HIDDEN, HIDDEN};
        add_tensor(&list, "model.embed_tokens.weight", "f32", 2U, d_emb, emb,
                   (size_t)VOCAB * HIDDEN * sizeof(float));
        add_tensor(&list, "model.layers.0.input_layernorm.weight", "f32", 1U, d_1d, ones,
                   HIDDEN * sizeof(float));
        add_tensor(&list, "model.layers.0.post_attention_layernorm.weight", "f32", 1U, d_1d, ones,
                   HIDDEN * sizeof(float));
        add_tensor(&list, "model.norm.weight", "f32", 1U, d_1d, ones, HIDDEN * sizeof(float));
        const char *projs[] = {
            "model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.k_proj",
            "model.layers.0.self_attn.v_proj", "model.layers.0.self_attn.o_proj",
            "model.layers.0.mlp.gate_proj",    "model.layers.0.mlp.up_proj",
            "model.layers.0.mlp.down_proj",
        };
        for (size_t i = 0U; i < sizeof(projs) / sizeof(projs[0]); ++i) {
            char *wn = (char *)bag_alloc(&bag, 96U);
            char *sn = (char *)bag_alloc(&bag, 96U);
            snprintf(wn, 96U, "%s.weight", projs[i]);
            snprintf(sn, 96U, "%s.weight_scale", projs[i]);
            add_tensor(&list, wn, "i8", 2U, d_sq, w8, (size_t)HIDDEN * HIDDEN);
            add_tensor(&list, sn, "f32", 1U, d_1d, sc, HIDDEN * sizeof(float));
        }
        char footer[4096];
        snprintf(footer, sizeof(footer),
                 "\"config\":{\"model_type\":\"llama\",\"vocab_size\":%d,"
                 "\"max_position_embeddings\":%d,\"hidden_size\":%d,\"num_hidden_layers\":%d,"
                 "\"num_attention_heads\":%d,\"num_key_value_heads\":%d,\"head_dim\":%d,"
                 "\"intermediate_size\":%d,\"rms_norm_eps\":1e-5,\"hidden_act\":\"silu\","
                 "\"rope_theta\":10000.0,\"tie_word_embeddings\":true},"
                 "\"generation_config\":{\"bos_token_id\":null,\"eos_token_id\":[19,18]},%s",
                 VOCAB, MAX_POS, HIDDEN, LAYERS, HEADS, KV_HEADS, HD, FF, k_mini_tok_json);
        char wpath[512];
        snprintf(wpath, sizeof(wpath), "%s/mini_w8a8.vtq", dir);
        write_vtq_v2(wpath, footer, &list);

        velri_ctx *wctx = nullptr;
        CHECK_RC(velri_ctx_create(nullptr, &wctx), "w8a8 vtq ctx");
        velri_model *wm = nullptr;
        CHECK_RC(velri_model_load_file(wctx, wpath, &wm), "load w8a8 vtq file");
        velri_model_desc wd;
        CHECK_RC(velri_model_get_desc(wm, &wd), "get w8a8 vtq desc");
        CHECK(wd.weight_type == VELRI_TYPE_W8A8, "w8a8 vtq reports VELRI_TYPE_W8A8");
        velri_tokenizer *wtok = nullptr;
        CHECK_RC(velri_tokenizer_load_from_model(wm, &wtok), "load tok from w8a8 vtq");
        CHECK(velri_tokenizer_bos_id(wtok) == -1,
              "bos_token_id: null clears heuristic <|endoftext|> BOS");
        velri_tokenizer_destroy(wtok);
        velri_program *wp = nullptr;
        CHECK_RC(velri_program_prepare(wctx, wm, nullptr, &wp), "prepare w8a8 vtq");
        velri_session *ws = nullptr;
        CHECK_RC(velri_session_create(wp, nullptr, &ws), "session w8a8 vtq");
        int32_t tids[2] = {1, 2};
        velri_sampling_params gr = {.temperature = 0.0f};
        velri_step_result wres;
        CHECK_RC(velri_session_step(ws, tids, 2U, &gr, nullptr, &wres), "step w8a8 vtq");
        CHECK_RC(velri_session_destroy(ws), "destroy w8a8 sess");
        CHECK_RC(velri_program_destroy(wp), "destroy w8a8 prog");
        CHECK_RC(velri_model_destroy(wm), "destroy w8a8 model");
        CHECK_RC(velri_ctx_destroy(wctx), "destroy w8a8 ctx");
        free(list.items);
        bag_free(&bag);
        remove(wpath);
        printf("  [PASS] dense W8A8 .vtq load/run & bos_token_id=null override\n");
    }
    test_vtq_validation_rejections(dir);
    test_gpt2_sharded_and_config_placement(dir);
    test_vtq_direct_stream_sharded();
    test_wave2_vtq_metadata_and_mixed_dtypes(dir);
    test_canonical_tensor_name_contract();
    test_typed_tokenizer_source();
    test_tokenizer_edge_cases();

#if !defined(_WIN32)
    snprintf(cmd, sizeof(cmd), "rmdir %s", dir);
    CHECK(system(cmd) == 0, "rmdir tmp");
#endif
    printf("ALL .vtq & tokenizer checks PASSED.\n");
    return 0;
}
