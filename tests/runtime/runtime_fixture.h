#ifndef VELRI_TEST_RUNTIME_FIXTURE_H
#define VELRI_TEST_RUNTIME_FIXTURE_H

#include "velri/velri.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                      \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)

#define CHECK_RC(expr, msg)                                                                        \
    do {                                                                                           \
        velri_rc _rc = (expr);                                                                     \
        if (_rc != VELRI_RC_OK) {                                                                  \
            fprintf(stderr, "FAIL [%s:%d]: %s (rc=%d: %s)\n", __FILE__, __LINE__, (msg), (int)_rc, \
                    velri_rc_str(_rc));                                                            \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)

/* ---- Deterministic Synthetic Weight Pool ---- */

typedef struct {
    void **ptrs;
    uint32_t count;
    uint32_t cap;
} weight_pool;

static inline void pool_destroy(weight_pool *p) {
    for (uint32_t i = 0U; i < p->count; ++i) {
        free(p->ptrs[i]);
    }
    free(p->ptrs);
    memset(p, 0, sizeof(*p));
}

static inline void pool_push(weight_pool *p, void *buf) {
    if (p->count == p->cap) {
        uint32_t nc = p->cap ? p->cap * 2U : 64U;
        void **np = (void **)realloc(p->ptrs, (size_t)nc * sizeof(void *));
        CHECK(np != nullptr, "pool realloc");
        p->ptrs = np;
        p->cap = nc;
    }
    p->ptrs[p->count++] = buf;
}

static inline uint16_t fixture_f32_to_f16(float f) {
    uint32_t u = 0U;
    memcpy(&u, &f, sizeof(u));
    uint32_t s = (u >> 16U) & 0x8000U;
    int32_t e = (int32_t)((u >> 23U) & 0xFFU) - 127 + 15;
    uint32_t m = u & 0x007FFFFFU;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7C00U);
    return (uint16_t)(s | ((uint32_t)e << 10U) | (m >> 13U));
}

static inline uint16_t fixture_f32_to_bf16(float f) {
    uint32_t u = 0U;
    memcpy(&u, &f, sizeof(u));
    return (uint16_t)(u >> 16U);
}

static inline float *pool_alloc_f32(weight_pool *p, size_t count, uint32_t seed, float scale, float bias) {
    float *buf = (float *)calloc(count, sizeof(float));
    CHECK(buf != nullptr, "pool calloc");
    uint32_t s = seed * 2654435761U + 17U;
    for (size_t i = 0U; i < count; ++i) {
        s = s * 1664525U + 1013904223U;
        float u = ((float)((s >> 8U) & 0xFFFFU) / 32767.5f) - 1.0f;
        buf[i] = u * scale + bias;
    }
    pool_push(p, buf);
    return buf;
}

static inline uint16_t *pool_alloc_16(weight_pool *p, size_t count, uint32_t seed, float scale,
                                      float bias, bool is_bf16) {
    uint16_t *buf = (uint16_t *)calloc(count, sizeof(uint16_t));
    CHECK(buf != nullptr, "pool calloc 16");
    uint32_t s = seed * 2654435761U + 17U;
    for (size_t i = 0U; i < count; ++i) {
        s = s * 1664525U + 1013904223U;
        float u = ((float)((s >> 8U) & 0xFFFFU) / 32767.5f) - 1.0f;
        float v = u * scale + bias;
        buf[i] = is_bf16 ? fixture_f32_to_bf16(v) : fixture_f32_to_f16(v);
    }
    pool_push(p, buf);
    return buf;
}

static inline int8_t *pool_alloc_i8(weight_pool *p, size_t count, uint32_t seed) {
    int8_t *buf = (int8_t *)calloc(count, sizeof(int8_t));
    CHECK(buf != nullptr, "pool calloc i8");
    uint32_t s = seed * 2654435761U + 17U;
    for (size_t i = 0U; i < count; ++i) {
        s = s * 1664525U + 1013904223U;
        int32_t q = (int32_t)((s >> 16U) % 127U) - 63;
        buf[i] = (int8_t)q;
    }
    pool_push(p, buf);
    return buf;
}

static inline void bind_w(velri_model *m, weight_pool *p, const char *name, size_t elems, uint32_t seed,
                   float scale, float bias) {
    float *w = pool_alloc_f32(p, elems, seed, scale, bias);
    CHECK_RC(velri_model_bind_weight(m, name, w, elems * sizeof(float)), name);
}

static inline void bind_wf(velri_model *m, weight_pool *p, uint32_t *seed, float scale, float bias,
                    size_t elems, const char *fmt, uint32_t layer) {
    char name[128];
    snprintf(name, sizeof(name), fmt, layer);
    bind_w(m, p, name, elems, (*seed)++, scale, bias);
}

static inline void bind_linear_w(velri_model *m, weight_pool *p, velri_type wt, const char *base,
                                 size_t out_dim, size_t in_dim, uint32_t seed, float scale) {
    size_t elems = out_dim * in_dim;
    char wname[144];
    snprintf(wname, sizeof(wname), "%s.weight", base);
    if (wt == VELRI_TYPE_F32) {
        bind_w(m, p, wname, elems, seed, scale, 0.0f);
    } else if (wt == VELRI_TYPE_F16 || wt == VELRI_TYPE_BF16) {
        uint16_t *w = pool_alloc_16(p, elems, seed, scale, 0.0f, wt == VELRI_TYPE_BF16);
        CHECK_RC(velri_model_bind_weight(m, wname, w, elems * sizeof(uint16_t)), wname);
    } else if (wt == VELRI_TYPE_W8A8) {
        int8_t *w = pool_alloc_i8(p, elems, seed);
        CHECK_RC(velri_model_bind_weight(m, wname, w, elems * sizeof(int8_t)), wname);
        char sname[144];
        snprintf(sname, sizeof(sname), "%s.weight_scale", base);
        float *sc = (float *)calloc(out_dim, sizeof(float));
        CHECK(sc != nullptr, "pool calloc scale");
        float sv = scale / 63.0f;
        for (size_t i = 0U; i < out_dim; ++i) sc[i] = sv;
        pool_push(p, sc);
        CHECK_RC(velri_model_bind_weight(m, sname, sc, out_dim * sizeof(float)), sname);
    } else {
        CHECK(false, "unsupported synthetic weight_type");
    }
}

static inline void bind_linear_wf(velri_model *m, weight_pool *p, velri_type wt, uint32_t *seed,
                                  float scale, size_t out_dim, size_t in_dim, const char *fmt,
                                  uint32_t layer) {
    char base[128];
    snprintf(base, sizeof(base), fmt, layer);
    bind_linear_w(m, p, wt, base, out_dim, in_dim, (*seed)++, scale);
}

static inline void populate_llama_weights(velri_model *m, const velri_model_desc *d, weight_pool *p) {
    uint32_t V = d->vocab_size, D = d->hidden_size, I = d->intermediate_size;
    uint32_t nh = d->num_attention_heads, nkvh = d->num_key_value_heads ? d->num_key_value_heads : nh;
    uint32_t hd = d->head_dim ? d->head_dim : (D / nh);
    uint32_t q_dim = nh * hd, kv_dim = nkvh * hd, seed = 500U;
    velri_type wt = d->weight_type;

    if (wt == VELRI_TYPE_F16 || wt == VELRI_TYPE_BF16) {
        uint16_t *emb = pool_alloc_16(p, (size_t)V * D, seed++, 0.12f, 0.0f, wt == VELRI_TYPE_BF16);
        CHECK_RC(velri_model_bind_weight(m, "model.embed_tokens.weight", emb,
                                         (size_t)V * D * sizeof(uint16_t)),
                 "model.embed_tokens.weight");
    } else {
        bind_w(m, p, "model.embed_tokens.weight", (size_t)V * D, seed++, 0.12f, 0.0f);
    }
    for (uint32_t l = 0U; l < d->num_hidden_layers; ++l) {
        bind_wf(m, p, &seed, 0.05f, 1.0f, D, "model.layers.%u.input_layernorm.weight", l);
        bind_linear_wf(m, p, wt, &seed, 0.08f, q_dim,  D, "model.layers.%u.self_attn.q_proj", l);
        bind_linear_wf(m, p, wt, &seed, 0.08f, kv_dim, D, "model.layers.%u.self_attn.k_proj", l);
        bind_linear_wf(m, p, wt, &seed, 0.08f, kv_dim, D, "model.layers.%u.self_attn.v_proj", l);
        if (d->qkv_bias) {
            bind_wf(m, p, &seed, 0.02f, 0.0f, q_dim,  "model.layers.%u.self_attn.q_proj.bias", l);
            bind_wf(m, p, &seed, 0.02f, 0.0f, kv_dim, "model.layers.%u.self_attn.k_proj.bias", l);
            bind_wf(m, p, &seed, 0.02f, 0.0f, kv_dim, "model.layers.%u.self_attn.v_proj.bias", l);
        }
        bind_linear_wf(m, p, wt, &seed, 0.08f, D, q_dim, "model.layers.%u.self_attn.o_proj", l);
        bind_wf(m, p, &seed, 0.05f, 1.0f, D, "model.layers.%u.post_attention_layernorm.weight", l);
        bind_linear_wf(m, p, wt, &seed, 0.08f, I, D, "model.layers.%u.mlp.gate_proj", l);
        bind_linear_wf(m, p, wt, &seed, 0.08f, I, D, "model.layers.%u.mlp.up_proj", l);
        bind_linear_wf(m, p, wt, &seed, 0.08f, D, I, "model.layers.%u.mlp.down_proj", l);
    }
    bind_w(m, p, "model.norm.weight", D, seed++, 0.05f, 1.0f);
    if (!d->tie_word_embeddings) {
        bind_linear_w(m, p, wt, "lm_head", V, D, seed++, 0.08f);
    }
}

#endif
