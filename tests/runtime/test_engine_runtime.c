#if !defined(_WIN32)
#define _POSIX_C_SOURCE 200809L
#endif

#include "velri/velri.h"

#include "runtime/sampler.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#include <windows.h>
#else
#include <pthread.h>
#include <time.h>
#endif

#include "runtime_fixture.h"

static void populate_gpt2_weights(velri_model *m, const velri_model_desc *d, weight_pool *p) {
    uint32_t V = d->vocab_size, P = d->max_position_embeddings;
    uint32_t D = d->hidden_size, I = d->intermediate_size, seed = 100U;

    bind_w(m, p, "transformer.wte.weight", (size_t)V * D, seed++, 0.12f, 0.0f);
    bind_w(m, p, "transformer.wpe.weight", (size_t)P * D, seed++, 0.04f, 0.0f);
    for (uint32_t l = 0U; l < d->num_hidden_layers; ++l) {
        bind_wf(m, p, &seed, 0.05f, 1.0f, D,                "transformer.h.%u.ln_1.weight", l);
        bind_wf(m, p, &seed, 0.02f, 0.0f, D,                "transformer.h.%u.ln_1.bias", l);
        bind_wf(m, p, &seed, 0.08f, 0.0f, (size_t)3U*D*D,   "transformer.h.%u.attn.c_attn.weight", l);
        bind_wf(m, p, &seed, 0.02f, 0.0f, 3U * D,           "transformer.h.%u.attn.c_attn.bias", l);
        bind_wf(m, p, &seed, 0.08f, 0.0f, (size_t)D * D,    "transformer.h.%u.attn.c_proj.weight", l);
        bind_wf(m, p, &seed, 0.02f, 0.0f, D,                "transformer.h.%u.attn.c_proj.bias", l);
        bind_wf(m, p, &seed, 0.05f, 1.0f, D,                "transformer.h.%u.ln_2.weight", l);
        bind_wf(m, p, &seed, 0.02f, 0.0f, D,                "transformer.h.%u.ln_2.bias", l);
        bind_wf(m, p, &seed, 0.08f, 0.0f, (size_t)I * D,    "transformer.h.%u.mlp.c_fc.weight", l);
        bind_wf(m, p, &seed, 0.02f, 0.0f, I,                "transformer.h.%u.mlp.c_fc.bias", l);
        bind_wf(m, p, &seed, 0.08f, 0.0f, (size_t)D * I,    "transformer.h.%u.mlp.c_proj.weight", l);
        bind_wf(m, p, &seed, 0.02f, 0.0f, D,                "transformer.h.%u.mlp.c_proj.bias", l);
    }
    bind_w(m, p, "transformer.ln_f.weight", D, seed++, 0.05f, 1.0f);
    bind_w(m, p, "transformer.ln_f.bias", D, seed++, 0.02f, 0.0f);
    if (!d->tie_word_embeddings) bind_w(m, p, "lm_head.weight", (size_t)V * D, seed++, 0.08f, 0.0f);
}

static float max_abs_diff(const float *a, const float *b, uint32_t n) {
    float mx = 0.0f;
    for (uint32_t i = 0U; i < n; ++i) {
        float d = fabsf(a[i] - b[i]);
        if (d > mx) {
            mx = d;
        }
    }
    return mx;
}

/* A zero residual branch leaves the last token's embedding at the final RMSNorm.
 * The two output modes have independent, closed-form logits. */
static void test_w8a8_model(bool tied) {
    const char *cpu_only[] = {"cpu"};
    const velri_backend_opt bopts[] = {{"cpu", "threads", "1"}};
    const velri_ctx_options opts = {
        .backends = cpu_only,
        .num_backends = 1U,
        .backend_options = bopts,
        .num_backend_options = 1U,
    };
    velri_ctx *ctx = nullptr;
    velri_model *model = nullptr;
    velri_program *prog = nullptr;
    velri_session *session = nullptr;
    const velri_model_desc desc = {
        .arch = VELRI_ARCH_LLAMA, .weight_type = VELRI_TYPE_W8A8,
        .vocab_size = 3U, .hidden_size = 4U, .intermediate_size = 4U,
        .max_position_embeddings = 8U, .num_hidden_layers = 1U,
        .num_attention_heads = 1U, .tie_word_embeddings = tied, .norm_eps = 1e-5f,
    };
    CHECK_RC(velri_ctx_create(&opts, &ctx), "W8 context");
    CHECK_RC(velri_model_create_synthetic(ctx, &desc, &model), "W8 model");
    const float embed[3][4] = {{1, 2, -5, 4}, {-2, 3, 7, 1}, {3, -1, 4, 5}};
    const float ones[4] = {1, 1, 1, 1};
    const int8_t zeros[4][4] = {{0}};
    CHECK_RC(velri_model_bind_weight(model, "model.embed_tokens.weight", embed, sizeof(embed)), "embed");
    const char *norms[] = {"model.layers.0.input_layernorm.weight",
                           "model.layers.0.post_attention_layernorm.weight", "model.norm.weight"};
    for (size_t i = 0; i < sizeof(norms) / sizeof(norms[0]); ++i)
        CHECK_RC(velri_model_bind_weight(model, norms[i], ones, sizeof(ones)), norms[i]);
    const char *projections[] = {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                                 "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"};
    for (size_t i = 0; i < sizeof(projections) / sizeof(projections[0]); ++i) {
        char name[128];
        snprintf(name, sizeof(name), "model.layers.0.%s.weight", projections[i]);
        CHECK_RC(velri_model_bind_weight(model, name, zeros, sizeof(zeros)), name);
        snprintf(name, sizeof(name), "model.layers.0.%s.weight_scale", projections[i]);
        CHECK_RC(velri_model_bind_weight(model, name, ones, sizeof(ones)), name);
    }

    const int8_t head[3][4] = {{-128, 1, 2, 3}, {7, 12, 20, 127}, {-2, 3, 4, -5}};
    const float scale[3] = {0.25f, 0.5f, 0.125f};
    if (!tied) {
        CHECK_RC(velri_model_bind_weight(model, "lm_head.weight", head, sizeof(head)), "I8 head");
        CHECK(velri_program_prepare(ctx, model, nullptr, &prog) == VELRI_RC_ERR_NOT_FOUND &&
              !prog && strstr(velri_ctx_last_error(ctx), "lm_head.weight_scale"), "missing W8 scale");
        CHECK_RC(velri_model_bind_weight(model, "lm_head.weight_scale", scale, sizeof(scale)), "F32 scales");
    }

    CHECK_RC(velri_program_prepare(ctx, model, nullptr, &prog), "W8 prepare");
    velri_program_mem_report report;
    CHECK_RC(velri_program_memory_report(prog, &report), "W8 memory report");
    const size_t norms_and_rope_row = 4U * sizeof(ones) + 2U * sizeof(float);
    const size_t proj_bytes = 7U * (sizeof(zeros) + sizeof(ones));
    const size_t vocab_bytes = tied ? sizeof(embed) : sizeof(embed[0]) + sizeof(head) + sizeof(scale);
    CHECK(report.decode_active_weight_bytes == norms_and_rope_row + proj_bytes + vocab_bytes,
          "mixed W8/F32 decode counts tied embedding once, otherwise one row plus full head");
    CHECK_RC(velri_session_create(prog, nullptr, &session), "W8 session");
    const int32_t tokens[] = {1, 0, 2};
    for (uint32_t start = 0U; start < 3U;) {
        uint32_t count = start == 0U ? 2U : 1U;
        velri_step_result result;
        CHECK_RC(velri_session_step(session, tokens + start, count, nullptr, nullptr, &result), "W8 step");
        start += count;
        CHECK(result.kv_len == start && result.last_step_allocs == 0U, "W8 decode KV and allocations");
        const float *v = embed[tokens[start - 1U]];
        float sum = 0.0f, maxabs = 0.0f;
        for (size_t j = 0; j < 4; ++j) {
            sum += v[j] * v[j];
            maxabs = fmaxf(maxabs, fabsf(v[j]));
        }
        float rms = sqrtf(sum / 4.0f + desc.norm_eps);
        for (size_t k = 0; k < 3; ++k) {
            float dot = 0.0f;
            for (size_t j = 0; j < 4; ++j) {
                dot += tied ? v[j] * embed[k][j] :
                              roundf(v[j] * 127.0f / maxabs) * (float)head[k][j];
            }
            float expected = tied ? dot / rms : dot * scale[k] * (maxabs / (127.0f * rms));
            CHECK(fabsf(expected - result.logits[k]) < 1e-4f, "W8 logits after prefill/decode");
        }
    }
    CHECK_RC(velri_session_destroy(session), "destroy W8 session");
    CHECK_RC(velri_program_destroy(prog), "destroy W8 program");
    CHECK_RC(velri_model_destroy(model), "destroy W8 model");
    CHECK_RC(velri_ctx_destroy(ctx), "destroy W8 context");
}

/* ---- Test 1: Zero-Alloc Deterministic Sampler ---- */

static void test_sampler_unit(void) {
    velri_sampler s1, s2;
    CHECK_RC(velri_sampler_init(&s1, 8U, 12345ULL), "sampler init 1");
    CHECK_RC(velri_sampler_init(&s2, 8U, 12345ULL), "sampler init 2");

    /* Greedy argmax with deterministic smallest-index tie-break. */
    const float tied[8] = {1.0f, 3.5f, 2.0f, 3.5f, -INFINITY, 0.0f, 3.5f, -2.0f};
    velri_sampling_params greedy = {.temperature = 0.0f};
    int32_t tok = -1;
    CHECK_RC(velri_sampler_sample(&s1, tied, &greedy, &tok), "greedy sample");
    CHECK(tok == 1, "greedy breaks ties to smallest index");

    velri_sampler large;
    float blocks[131];
    CHECK_RC(velri_sampler_init(&large, 131U, 12345ULL), "multi-block sampler");
    for (size_t i = 0; i < 131U; ++i) blocks[i] = -INFINITY;
    blocks[63] = -0.0f;
    blocks[64] = 0.0f;
    CHECK_RC(velri_sampler_sample(&large, blocks, &greedy, &tok), "signed-zero tie");
    CHECK(tok == 63, "first maximum across blocks");
    blocks[130] = NAN;
    CHECK(velri_sampler_sample(&large, blocks, &greedy, &tok) == VELRI_RC_ERR_EXEC,
          "invalid final logit after a maximum");
    blocks[130] = 1.0f;
    CHECK_RC(velri_sampler_sample(&large, blocks, &greedy, &tok), "partial final block");
    CHECK(tok == 130, "maximum in final block");
    velri_sampler_destroy(&large);

    /* Reject NaN, +Inf, and all--Inf logits, and verify `reseed` is NOT applied on error! */
    const float nan_logits[8] = {0.0f, NAN, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    CHECK(velri_sampler_sample(&s1, nan_logits, &greedy, &tok) == VELRI_RC_ERR_EXEC,
          "NaN logits fail");
    const float pos_inf_logits[8] = {1.0f, INFINITY, 2.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint64_t rng_before = s1.rng_state;
    velri_sampling_params reseed_p = {.temperature = 1.0f, .seed = 999999ULL, .reseed = true};
    CHECK(velri_sampler_sample(&s1, pos_inf_logits, &reseed_p, &tok) == VELRI_RC_ERR_EXEC,
          "+Inf logits rejected as EXEC error");
    CHECK(s1.rng_state == rng_before, "error does not mutate RNG state");
    const float inf_logits[8] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY,
                                 -INFINITY, -INFINITY, -INFINITY, -INFINITY};
    CHECK(velri_sampler_sample(&s1, inf_logits, &greedy, &tok) == VELRI_RC_ERR_EXEC,
          "all -Inf logits fail");

    /* Extreme underflow / zero-weight tail MUST NEVER be sampled! */
    const float extreme[8] = {0.0f, -1000.0f, -1000.0f, -1000.0f,
                              -1000.0f, -1000.0f, -1000.0f, -1000.0f};
    velri_sampling_params unit_t = {.temperature = 1.0f};
    for (int i = 0; i < 500; ++i) {
        CHECK_RC(velri_sampler_sample(&s1, extreme, &unit_t, &tok), "extreme underflow sample");
        CHECK(tok == 0, "zero-probability tail token never drawn");
    }

    /* Combined top_k + top_p (uses O(n log k) heap path) restricts strictly to top-2 nucleus. */
    const float combo[8] = {-5.0f, -4.0f, 2.0f, -3.0f, 2.5f, 1.5f, -1.0f, -6.0f};
    velri_sampling_params p_combo = {.temperature = 1.0f, .top_k = 3U, .top_p = 0.70f};
    for (int i = 0; i < 200; ++i) {
        CHECK_RC(velri_sampler_sample(&s1, combo, &p_combo, &tok), "top_k+top_p sample");
        CHECK(tok == 4 || tok == 2, "top_k=3 + top_p=0.70 selects strictly within top-2 nucleus");
    }

    /* Invalid sampling params rejected. */
    velri_sampling_params bad_t = {.temperature = -0.1f};
    velri_sampling_params bad_p = {.temperature = 1.0f, .top_p = 1.2f};
    velri_sampling_params bad_m = {.temperature = 1.0f, .min_p = -0.05f};
    CHECK(velri_sampler_validate_params(&bad_t) == VELRI_RC_ERR_INVALID, "neg temp rejected");
    CHECK(velri_sampler_validate_params(&bad_p) == VELRI_RC_ERR_INVALID, "top_p > 1 rejected");
    CHECK(velri_sampler_validate_params(&bad_m) == VELRI_RC_ERR_INVALID, "neg min_p rejected");

    /* top_k = 2 restricts draws strictly to indices {4, 2}. */
    const float logits[8] = {-5.0f, -4.0f, 2.0f, -3.0f, 3.0f, -2.0f, -1.0f, -6.0f};
    velri_sampling_params p_topk = {.temperature = 1.0f, .top_k = 2U};
    uint32_t seen_2 = 0U, seen_4 = 0U;
    for (int i = 0; i < 200; ++i) {
        CHECK_RC(velri_sampler_sample(&s1, logits, &p_topk, &tok), "top_k sample");
        CHECK(tok == 2 || tok == 4, "top_k=2 only emits indices 2 or 4");
        if (tok == 2) seen_2++;
        if (tok == 4) seen_4++;
    }
    CHECK(seen_2 > 10U && seen_4 > 10U, "top_k=2 samples both top candidates");

    /* top_p = 0.55 on probs ~ [0.665, 0.245, 0.090] keeps ONLY index 4! */
    const float sharp[8] = {0.0f, -20.0f, 1.0f, -20.0f, 2.0f, -20.0f, -20.0f, -20.0f};
    velri_sampling_params p_topp = {.temperature = 1.0f, .top_p = 0.55f};
    for (int i = 0; i < 64; ++i) {
        CHECK_RC(velri_sampler_sample(&s1, sharp, &p_topp, &tok), "top_p narrow");
        CHECK(tok == 4, "top_p=0.55 truncates to top-1 token covering 0.665");
    }

    /* min_p = 0.25 with exp(1-2)=0.368 >= 0.25 and exp(0-2)=0.135 < 0.25 keeps {4, 2} only! */
    velri_sampling_params p_minp = {.temperature = 1.0f, .min_p = 0.25f};
    for (int i = 0; i < 200; ++i) {
        CHECK_RC(velri_sampler_sample(&s1, sharp, &p_minp, &tok), "min_p sample");
        CHECK(tok == 4 || tok == 2, "min_p=0.25 filters index 0 (0.135 < 0.25)");
    }

    /* Exact cross-instance and reset determinism. */
    velri_sampler_reset(&s1);
    velri_sampler_reset(&s2);
    velri_sampling_params stoch = {.temperature = 0.9f, .top_k = 5U, .top_p = 0.95f, .min_p = 0.05f};
    int32_t seq[64];
    for (int i = 0; i < 64; ++i) {
        int32_t a = -1, b = -1;
        CHECK_RC(velri_sampler_sample(&s1, logits, &stoch, &a), "det s1");
        CHECK_RC(velri_sampler_sample(&s2, logits, &stoch, &b), "det s2");
        CHECK(a == b, "identical seeds produce identical streams");
        seq[i] = a;
    }
    velri_sampler_reset(&s1);
    for (int i = 0; i < 64; ++i) {
        int32_t a = -1;
        CHECK_RC(velri_sampler_sample(&s1, logits, &stoch, &a), "det reset");
        CHECK(a == seq[i], "reset reproduces exact stream");
    }

    /* Large-vocab (16384) min_p & top_p fast-path + uniform tail-fallback verification. */
    {
        enum { BIG_V = 16384 };
        velri_sampler big_s;
        CHECK_RC(velri_sampler_init(&big_s, BIG_V, 424242ULL), "big sampler init");
        float *big_l = (float *)malloc((size_t)BIG_V * sizeof(float));
        CHECK(big_l != nullptr, "alloc big logits");
        for (uint32_t i = 0U; i < BIG_V; ++i) big_l[i] = -30.0f;
        big_l[100] = 10.0f;
        big_l[5000] = 9.0f;   /* exp(-1 / 0.8) = 0.2865 >= 0.25 */
        big_l[12000] = 8.0f;  /* exp(-2 / 0.8) = 0.0821 < 0.25 */
        velri_sampling_params bp_minp = {.temperature = 0.8f, .min_p = 0.25f};
        for (int i = 0; i < 64; ++i) {
            CHECK_RC(velri_sampler_sample(&big_s, big_l, &bp_minp, &tok), "big min_p");
            CHECK(tok == 100 || tok == 5000, "big min_p keeps only {100, 5000}");
        }
        /* Peaked top_p (fast high-prob partition path). */
        velri_sampling_params bp_topp = {.temperature = 1.0f, .top_p = 0.80f};
        for (int i = 0; i < 64; ++i) {
            CHECK_RC(velri_sampler_sample(&big_s, big_l, &bp_topp, &tok), "big peaked top_p");
            CHECK(tok == 100 || tok == 5000, "big peaked top_p fast-path stays in nucleus");
        }
        /* Uniform logits with top_p=0.5 (all logits equal -> high_cnt == BIG_V -> exact sort). */
        for (uint32_t i = 0U; i < BIG_V; ++i) big_l[i] = 1.0f;
        velri_sampling_params bp_unif = {.temperature = 1.0f, .top_p = 0.5f};
        for (int i = 0; i < 32; ++i) {
            CHECK_RC(velri_sampler_sample(&big_s, big_l, &bp_unif, &tok), "big uniform top_p");
            CHECK(tok >= 0 && tok < (int32_t)(BIG_V / 2U + 1U),
                  "uniform top_p=0.5 draws from first half deterministically");
        }
        /* Extreme high temperature where scaled < -16 isn't hit, plus low-mass tail fallback. */
        for (uint32_t i = 0U; i < BIG_V; ++i) big_l[i] = -17.0f;
        big_l[7] = 0.0f;
        velri_sampling_params bp_tail = {.temperature = 1.0f, .top_p = 0.9999999f};
        CHECK_RC(velri_sampler_sample(&big_s, big_l, &bp_tail, &tok), "big tail fallback top_p");
        CHECK(tok >= 0 && tok < (int32_t)BIG_V, "big tail fallback succeeds");
        free(big_l);
        velri_sampler_destroy(&big_s);
    }

    velri_sampler_destroy(&s1);
    velri_sampler_destroy(&s2);

    /* Wave 1: 8-byte candidate struct, hoisted min_p & fast top_p parity on 152k vocab! */
    CHECK(sizeof(velri_sampler_cand) == 8U, "velri_sampler_cand shrunk to 8 bytes");
    {
        const uint32_t V = 151936U;
        float *big_logits = (float *)malloc((size_t)V * sizeof(float));
        CHECK(big_logits != nullptr, "alloc 152k logits");
        /* Peaked distribution: 3 high tokens + 151,933 deep tail tokens. */
        for (uint32_t i = 0U; i < V; ++i) {
            big_logits[i] = -30.0f - (float)(i & 15U);
        }
        big_logits[42] = 10.0f;
        big_logits[1337] = 9.0f;  /* exp(-1.0) = 0.3679 */
        big_logits[99999] = 7.0f; /* exp(-3.0) = 0.0498 */
        velri_sampler sb;
        CHECK_RC(velri_sampler_init(&sb, V, 777ULL), "init 152k sampler");
        velri_sampling_params p_mp = {.temperature = 1.0f, .min_p = 0.10f};
        for (int i = 0; i < 64; ++i) {
            CHECK_RC(velri_sampler_sample(&sb, big_logits, &p_mp, &tok), "152k min_p sample");
            CHECK(tok == 42 || tok == 1337, "152k min_p=0.10 keeps only {42, 1337}");
        }
        velri_sampling_params p_tp = {.temperature = 1.0f, .top_p = 0.70f};
        for (int i = 0; i < 64; ++i) {
            CHECK_RC(velri_sampler_sample(&sb, big_logits, &p_tp, &tok), "152k peaked top_p");
            CHECK(tok == 42, "152k peaked top_p=0.70 keeps top-1 (prob ~0.705)");
        }
        /* Completely flat distribution exercises the top_p exact tail fallback! */
        for (uint32_t i = 0U; i < 4096U; ++i) big_logits[i] = 1.0f;
        for (uint32_t i = 4096U; i < V; ++i) big_logits[i] = -100.0f;
        velri_sampling_params p_flat = {.temperature = 1.0f, .top_p = 0.50f};
        for (int i = 0; i < 32; ++i) {
            CHECK_RC(velri_sampler_sample(&sb, big_logits, &p_flat, &tok), "152k flat top_p");
            CHECK(tok >= 0 && tok < 2048, "152k flat top_p=0.50 draws from first 2048 tied tokens");
        }
        velri_sampler_destroy(&sb);
        free(big_logits);
    }
    printf("  [PASS] Zero-alloc deterministic sampler (greedy, top_k, top_p, min_p, 152k vocab, NaN/Inf, seed).\n");
}

/* ---- Test 2: Parent-Before-Child Lifecycle & Diagnostic Errors ---- */

static void test_cpu_pool_configuration(void) {
    const char fixed[] = "{\"model\":{},\"backends\":{\"cpu\":{\"threads\":2,\"variant\":\"base\",\"affinity\":\"none\"}}}";
    const char automatic[] = "{\"backends\":{\"cpu\":{\"threads\":0,\"reserve-cores\":4294967295}}}";
    const char req_oversub[] = "{\"backends\":{\"cpu\":{\"threads\":256,\"affinity\":\"required\"}}}";
    const char req_ok[] = "{\"backends\":{\"cpu\":{\"threads\":2,\"affinity\":\"required\"}}}";
    const char *cpu_only[] = {"cpu"};
    const velri_ctx_options cpu_only_opts = {.backends = cpu_only, .num_backends = 1U};
    char err[256];
    velri_ctx *ctx = nullptr;
    const velri_backend_opt three_opt[] = {{"cpu", "threads", "3"}};
    velri_ctx_options three = {
        .backends = cpu_only,
        .num_backends = 1U,
        .backend_options = three_opt,
        .num_backend_options = 1U,
    };
    CHECK(velri_ctx_create_from_json(&three, fixed, sizeof(fixed) - 1U, &ctx, err, sizeof(err)) ==
              VELRI_RC_ERR_INVALID && !ctx && strstr(err, "threads"),
          "reject conflicting CPU options during context creation");
    const char *bad_allowlist[] = {nullptr};
    velri_ctx_options bad_allow = {.backends = bad_allowlist, .num_backends = 1U};
    CHECK(velri_ctx_create(&bad_allow, &ctx) == VELRI_RC_ERR_INVALID && !ctx,
          "reject null backend name in allowlist");
    const char *empty_allowlist[] = {""};
    velri_ctx_options empty_allow = {.backends = empty_allowlist, .num_backends = 1U};
    CHECK(velri_ctx_create(&empty_allow, &ctx) == VELRI_RC_ERR_INVALID && !ctx,
          "reject empty backend name in allowlist");
    CHECK(velri_ctx_create_from_json(&cpu_only_opts, req_oversub, sizeof(req_oversub) - 1U, &ctx,
                                     err, sizeof(err)) == VELRI_RC_ERR_UNSUPPORTED && !ctx,
          "oversubscribed required affinity rejected cleanly");
    {
        velri_rc rrc = velri_ctx_create_from_json(&cpu_only_opts, req_ok, sizeof(req_ok) - 1U, &ctx,
                                                  err, sizeof(err));
        CHECK(rrc == VELRI_RC_OK || rrc == VELRI_RC_ERR_UNSUPPORTED,
              "required affinity either pins workers or reports UNSUPPORTED");
        if (rrc == VELRI_RC_OK) {
            CHECK_RC(velri_ctx_destroy(ctx), "destroy required-affinity context");
            ctx = nullptr;
        }
    }
    CHECK(velri_ctx_create_from_json(&cpu_only_opts, "{", 1U, &ctx, err, sizeof(err)) ==
              VELRI_RC_ERR_INVALID && !ctx && err[0],
          "return JSON diagnostic before context exists");
    const char unknown[] = "{\"backends\":{\"cpu\":{\"variant\":\"avx999\"}}}";
    CHECK(velri_ctx_create_from_json(&cpu_only_opts, unknown, sizeof(unknown) - 1U, &ctx, err, sizeof(err)) ==
              VELRI_RC_ERR_INVALID && !ctx && strstr(err, "variant"),
          "reject unknown ISA before pool creation");
    CHECK_RC(velri_ctx_create_from_json(&cpu_only_opts, automatic, sizeof(automatic) - 1U, &ctx,
                                        err, sizeof(err)), "auto context from backend-only object");
    velri_device_info info;
    CHECK_RC(velri_ctx_device_info(ctx, 0U, &info), "get actual automatic CPU pool");
    CHECK(info.worker_count == 1U, "reserving all cores leaves one worker");

    velri_model_desc md = {
        .arch = VELRI_ARCH_GPT2, .vocab_size = 16U, .max_position_embeddings = 8U,
        .hidden_size = 16U, .num_hidden_layers = 1U, .num_attention_heads = 2U,
        .intermediate_size = 32U, .hidden_act = VELRI_ACTIVATION_GELU_TANH,
        .tie_word_embeddings = true,
        .qkv_bias = true, .o_bias = true, .mlp_bias = true, .fused_qkv = true,
    };
    velri_model *model = nullptr;
    velri_program *prog = nullptr;
    CHECK_RC(velri_model_create_synthetic(ctx, &md, &model), "auto context model");
    const char reserve[] = "{\"model\":{},\"backends\":{\"cpu\":{\"reserve-cores\":0}}}";
    velri_program_options opts = {.placement_json = reserve, .placement_json_len = sizeof(reserve) - 1U};
    CHECK(velri_program_prepare(ctx, model, &opts, &prog) == VELRI_RC_ERR_INVALID &&
              strstr(velri_ctx_last_error(ctx), "reserve-cores"),
          "prepare rejects changes to an automatic context's reserve");
    opts = (velri_program_options){.placement_json = fixed, .placement_json_len = sizeof(fixed) - 1U};
    CHECK(velri_program_prepare(ctx, model, &opts, &prog) == VELRI_RC_ERR_INVALID &&
              strstr(velri_ctx_last_error(ctx), "cpu.threads"),
          "prepare rejects different CPU policy");
    CHECK_RC(velri_model_destroy(model), "destroy automatic context model");
    CHECK_RC(velri_ctx_destroy(ctx), "destroy automatic context");

    CHECK_RC(velri_ctx_create_from_json(&cpu_only_opts, fixed, sizeof(fixed) - 1U, &ctx, err, sizeof(err)),
             "open pool before preparing program");
    CHECK_RC(velri_ctx_device_info(ctx, 0U, &info), "fixed CPU device info");
    CHECK(info.worker_count == 2U, "JSON controls actual worker count");
    CHECK_RC(velri_model_create_synthetic(ctx, &md, &model), "fixed context model");
    weight_pool pool = {0};
    populate_gpt2_weights(model, &md, &pool);
    CHECK_RC(velri_program_prepare(ctx, model, &opts, &prog), "reuse context config at prepare");
    CHECK_RC(velri_program_destroy(prog), "destroy program with explicit CPU settings");
    CHECK_RC(velri_program_prepare(ctx, model, nullptr, &prog), "omitted CPU settings inherit pool");
    char report[4096];
    CHECK(velri_program_inspect(prog, report, sizeof(report)) > 0U &&
              strstr(report, "Worker pool (cpu:0): threads=2, variant=base"),
          "inspection reports actual context settings without program JSON");
    CHECK_RC(velri_program_destroy(prog), "destroy fixed program");
    /* Default-valued backend options and per-program prefill-chunk-size overrides must succeed. */
    const char chunk_json[] =
        "{\"model\":{},\"backends\":{\"cpu\":{\"threads\":2,\"variant\":\"base\","
        "\"affinity\":\"none\",\"prefill-chunk-size\":4},\"uncompiled\":{\"x\":1}}}";
    velri_program_options chunk_opts = {
        .placement_json = chunk_json,
        .placement_json_len = sizeof(chunk_json) - 1U,
    };
    CHECK_RC(velri_program_prepare(ctx, model, &chunk_opts, &prog),
             "allow per-program prefill-chunk-size and inactive backend options");
    velri_program_mem_report chunk_rep;
    CHECK_RC(velri_program_memory_report(prog, &chunk_rep), "chunk mem report");
    CHECK(chunk_rep.prefill_chunk_size == 4U, "per-program prefill-chunk-size applied");
    CHECK_RC(velri_program_destroy(prog), "destroy chunk program");
    CHECK_RC(velri_model_destroy(model), "destroy fixed model");
    CHECK_RC(velri_ctx_destroy(ctx), "destroy fixed context");
    pool_destroy(&pool);

    /* Default context accepts default-valued JSON options without conflict. */
    CHECK_RC(velri_ctx_create(&cpu_only_opts, &ctx), "default cpu ctx");
    CHECK_RC(velri_model_create_synthetic(ctx, &md, &model), "default ctx model");
    weight_pool def_pool = {0};
    populate_gpt2_weights(model, &md, &def_pool);
    const char def_json[] =
        "{\"model\":{},\"backends\":{\"cpu\":{\"threads\":0,\"reserve-cores\":1,"
        "\"use-physical-cores\":true,\"variant\":\"auto\",\"affinity\":\"auto\"}}}";
    velri_program_options def_opts = {
        .placement_json = def_json,
        .placement_json_len = sizeof(def_json) - 1U,
    };
    CHECK_RC(velri_program_prepare(ctx, model, &def_opts, &prog),
             "default context accepts default backend options");
    CHECK_RC(velri_program_destroy(prog), "destroy default prog");
    CHECK_RC(velri_model_destroy(model), "destroy default model");
    CHECK_RC(velri_ctx_destroy(ctx), "destroy default ctx");
    pool_destroy(&def_pool);

    /* Equivalent boolean spellings ("1"/"0" vs JSON true/false) must agree without false conflict. */
    const velri_backend_opt bool_one[] = {{"cpu", "use-physical-cores", "1"}};
    const velri_backend_opt bool_zero[] = {{"cpu", "use-physical-cores", "0"}};
    const char bool_true_json[] = "{\"model\":{},\"backends\":{\"cpu\":{\"use-physical-cores\":true}}}";
    velri_ctx_options bool_one_opts = {
        .backends = cpu_only, .num_backends = 1U,
        .backend_options = bool_one, .num_backend_options = 1U,
    };
    velri_ctx_options bool_zero_opts = {
        .backends = cpu_only, .num_backends = 1U,
        .backend_options = bool_zero, .num_backend_options = 1U,
    };
    CHECK(velri_ctx_create_from_json(&bool_zero_opts, bool_true_json, sizeof(bool_true_json) - 1U,
                                     &ctx, err, sizeof(err)) == VELRI_RC_ERR_INVALID &&
              !ctx,
          "conflicting bool '0' vs true still rejected");
    CHECK_RC(velri_ctx_create_from_json(&bool_one_opts, bool_true_json, sizeof(bool_true_json) - 1U,
                                        &ctx, err, sizeof(err)),
             "bool '1' matches JSON true during context creation");
    CHECK_RC(velri_model_create_synthetic(ctx, &md, &model), "bool norm model");
    weight_pool bool_pool = {0};
    populate_gpt2_weights(model, &md, &bool_pool);
    velri_program_options bool_popts = {
        .placement_json = bool_true_json,
        .placement_json_len = sizeof(bool_true_json) - 1U,
    };
    CHECK_RC(velri_program_prepare(ctx, model, &bool_popts, &prog),
             "bool '1' matches JSON true during program prepare");
    CHECK_RC(velri_program_destroy(prog), "destroy bool prog");
    CHECK_RC(velri_model_destroy(model), "destroy bool model");
    CHECK_RC(velri_ctx_destroy(ctx), "destroy bool ctx");
    pool_destroy(&bool_pool);
}

typedef struct {
    velri_ctx *ctx;
    velri_model *model;
} prepare_thread_args;

#if defined(_WIN32)
static DWORD WINAPI prepare_while_binding(void *arg) {
#else
static void *prepare_while_binding(void *arg) {
#endif
    prepare_thread_args *args = arg;
    for (unsigned i = 0; i < 40; ++i) {
        velri_program *prog = nullptr;
        velri_rc rc = velri_program_prepare(args->ctx, args->model, nullptr, &prog);
        CHECK(rc == VELRI_RC_OK || rc == VELRI_RC_ERR_BUSY, "prepare during binding");
        CHECK_RC(velri_program_destroy(prog), "release concurrent program");
    }
    return 0;
}

static void exercise_weight_registry(velri_ctx *ctx, velri_model *model) {
    static const float weight = 1.0f;
    uint32_t initial_count = velri_model_weight_count(model);
    prepare_thread_args args = {ctx, model};
#if defined(_WIN32)
    HANDLE thread = CreateThread(nullptr, 0, prepare_while_binding, &args, 0, nullptr);
    CHECK(thread != nullptr, "start concurrent prepare");
#else
    pthread_t thread;
    CHECK(pthread_create(&thread, nullptr, prepare_while_binding, &args) == 0, "start concurrent prepare");
#endif
    /* Grow through several rehashes while another thread reads the original model weights. */
    for (unsigned i = 0; i < 256; ++i) {
        char name[32];
        snprintf(name, sizeof(name), "unused.weight.%u", i);
        velri_rc rc;
        do {
            rc = velri_model_bind_weight(model, name, &weight, sizeof(weight));
        } while (rc == VELRI_RC_ERR_BUSY);
        CHECK_RC(rc, "register weight during concurrent preparation");
    }
#if defined(_WIN32)
    CHECK(WaitForSingleObject(thread, INFINITE) == WAIT_OBJECT_0, "join concurrent prepare");
    CloseHandle(thread);
#else
    CHECK(pthread_join(thread, nullptr) == 0, "join concurrent prepare");
#endif
    CHECK_RC(velri_model_bind_weight(model, "unused.weight.0", &weight, sizeof(weight)), "rebind");
    CHECK(velri_model_weight_count(model) == initial_count + 256U, "distinct weight names");
}

static void test_lifecycle_and_diagnostics(void) {
    velri_ctx *ctx = nullptr;
    const char *cpu_only[] = {"cpu"};
    const velri_backend_opt bopts[] = {{"cpu", "threads", "2"}};
    velri_ctx_options copts = {
        .backends = cpu_only, .num_backends = 1U,
        .backend_options = bopts, .num_backend_options = 1U,
    };
    CHECK_RC(velri_ctx_create(&copts, &ctx), "ctx create");
    CHECK(velri_ctx_device_count(ctx) >= 1U, "at least cpu:0 present");

    velri_device_info dinfo;
    CHECK_RC(velri_ctx_device_info(ctx, 0U, &dinfo), "device 0 info");
    CHECK(strcmp(dinfo.backend_name, "cpu") == 0 && dinfo.is_host_memory, "device 0 is cpu");
    CHECK(velri_ctx_device_info(ctx, 999U, &dinfo) == VELRI_RC_ERR_NOT_FOUND, "oob device");

    velri_model_desc md = {
        .arch = VELRI_ARCH_GPT2,
        .vocab_size = 32U,
        .max_position_embeddings = 16U,
        .hidden_size = 32U,
        .num_hidden_layers = 1U,
        .num_attention_heads = 2U,
        .intermediate_size = 64U,
        .norm_eps = 1e-5f,
        .hidden_act = VELRI_ACTIVATION_GELU_TANH,
        .tie_word_embeddings = true,
        .weight_type = VELRI_TYPE_F32,
        .qkv_bias = true,
        .o_bias = true,
        .mlp_bias = true,
        .fused_qkv = true,
    };
    velri_model *model = nullptr;
    CHECK_RC(velri_model_create_synthetic(ctx, &md, &model), "model create");
    /* Verify generic softcap and GPT-2 unsupported descriptor fields are rejected cleanly. */
    {
        velri_model *bad = nullptr;
        velri_model_desc bad_sc = md;
        bad_sc.attn_logit_softcap = 30.0f;
        CHECK(velri_model_create_synthetic(ctx, &bad_sc, &bad) == VELRI_RC_ERR_UNSUPPORTED && !bad,
              "gpt2 rejects attn_logit_softcap");
        velri_model_desc bad_qk = md;
        bad_qk.qk_norm = true;
        CHECK(velri_model_create_synthetic(ctx, &bad_qk, &bad) == VELRI_RC_ERR_UNSUPPORTED && !bad,
              "gpt2 rejects qk_norm");
        velri_model_desc bad_pn = md;
        bad_pn.post_layer_norms = true;
        CHECK(velri_model_create_synthetic(ctx, &bad_pn, &bad) == VELRI_RC_ERR_UNSUPPORTED && !bad,
              "gpt2 rejects post_layer_norms");
    }

    /* Missing weights must fail with NOT_FOUND + descriptive diagnostic naming the weight. */
    velri_program *prog = nullptr;
    CHECK(velri_program_prepare(ctx, model, nullptr, &prog) == VELRI_RC_ERR_NOT_FOUND,
          "missing weight fails prepare");
    CHECK(strstr(velri_ctx_last_error(ctx), "transformer.wte.weight") != nullptr,
          "diagnostic names missing weight");

    weight_pool pool = {0};
    populate_gpt2_weights(model, &md, &pool);
    exercise_weight_registry(ctx, model);

    velri_program_options popts = {.max_ctx = 16U, .prefill_chunk_size = 4U};
    CHECK_RC(velri_program_prepare(ctx, model, &popts, &prog), "prog prepare");

    velri_session *sess = nullptr;
    CHECK_RC(velri_session_create(prog, nullptr, &sess), "sess create");

    /* Parent-before-child destruction must return BUSY without destroying parents! */
    CHECK(velri_ctx_destroy(ctx) == VELRI_RC_ERR_BUSY, "ctx destroy busy with live model/prog");
    CHECK(velri_ctx_last_error(ctx)[0] != '\0', "ctx busy diagnostic set");
    CHECK(velri_model_destroy(model) == VELRI_RC_ERR_BUSY, "model destroy busy with live prog");
    CHECK(velri_program_destroy(prog) == VELRI_RC_ERR_BUSY, "prog destroy busy with live sess");

    /* Mutating model weights while a Program depends on it must fail with BUSY. */
    float dummy = 1.0f;
    CHECK(velri_model_bind_weight(model, "extra.w", &dummy, sizeof(dummy)) == VELRI_RC_ERR_BUSY,
          "model immutable while program alive");

    /* Clean child-before-parent destruction succeeds. */
    CHECK_RC(velri_session_destroy(sess), "sess destroy");
    CHECK_RC(velri_program_destroy(prog), "prog destroy");
    CHECK_RC(velri_model_destroy(model), "model destroy");
    CHECK_RC(velri_ctx_destroy(ctx), "ctx destroy");
    pool_destroy(&pool);
    printf("  [PASS] Strict lifecycle parent-before-child BUSY guards & error diagnostics.\n");
}

typedef struct {
    velri_ctx *old_ctx;
    velri_ctx *new_ctx;
    bool set_new_err;
} ctx_aba_args;

#if defined(_WIN32)
static DWORD WINAPI ctx_aba_worker_fn(LPVOID arg) {
#else
static void *ctx_aba_worker_fn(void *arg) {
#endif
    ctx_aba_args *a = (ctx_aba_args *)arg;
    const char *cpu_only[] = {"cpu"};
    const velri_backend_opt bopts[] = {{"cpu", "threads", "1"}};
    const velri_ctx_options copts = {
        .backends = cpu_only, .num_backends = 1U,
        .backend_options = bopts, .num_backend_options = 1U,
    };
    if (a->old_ctx) {
        CHECK_RC(velri_ctx_destroy(a->old_ctx), "aba worker destroy old ctx");
    }
    CHECK_RC(velri_ctx_create(&copts, &a->new_ctx), "aba worker create new ctx");
    if (a->set_new_err) {
        velri_device_info di;
        CHECK(velri_ctx_device_info(a->new_ctx, 777U, &di) == VELRI_RC_ERR_NOT_FOUND,
              "aba worker record error on new ctx");
    }
    return 0;
}

static void run_ctx_aba_worker(ctx_aba_args *a) {
#if defined(_WIN32)
    HANDLE th = CreateThread(nullptr, 0, ctx_aba_worker_fn, a, 0, nullptr);
    CHECK(th != nullptr, "aba CreateThread");
    CHECK(WaitForSingleObject(th, INFINITE) == WAIT_OBJECT_0, "aba join");
    CloseHandle(th);
#else
    pthread_t th;
    CHECK(pthread_create(&th, nullptr, ctx_aba_worker_fn, a) == 0, "aba pthread_create");
    CHECK(pthread_join(th, nullptr) == 0, "aba pthread_join");
#endif
}

static void test_ctx_last_error_no_cross_thread_aba(void) {
    /* Destroy+recreate on another thread can reuse the exact `velri_ctx` address; monotonic
     * context IDs must ensure the main thread never reads stale TLS errors from a dead ctx. */
    velri_ctx *cur = nullptr;
    for (unsigned round = 0U; round < 8U; ++round) {
        ctx_aba_args a = {.old_ctx = cur, .new_ctx = nullptr, .set_new_err = (round & 1U) != 0U};
        run_ctx_aba_worker(&a);
        cur = a.new_ctx;

        const char *err = velri_ctx_last_error(cur);
        if (a.set_new_err) {
            CHECK(strstr(err, "777") != nullptr && strstr(err, "999") == nullptr,
                  "cross-thread new ctx exposes its own error, not stale TLS error");
        } else {
            CHECK(err[0] == '\0',
                  "cross-thread fresh ctx exposes empty error, not stale TLS error");
        }

        /* Seed main thread's TLS slot with a distinct error on `cur` before next destroy+recreate. */
        velri_device_info di;
        CHECK(velri_ctx_device_info(cur, 999U, &di) == VELRI_RC_ERR_NOT_FOUND,
              "main thread seed TLS error");
        CHECK(strstr(velri_ctx_last_error(cur), "999") != nullptr, "main thread sees seeded error");
    }
    CHECK_RC(velri_ctx_destroy(cur), "aba destroy final ctx");
    printf("  [PASS] Context TLS last_error immune to cross-thread pointer-reuse ABA.\n");
}

/* ---- Test 3: End-to-End Synthetic GPT-2 (Chunked Prefill, Decode, Isolation, Validation) ---- */

static void test_gpt2_runtime_e2e(void) {
    velri_ctx *ctx = nullptr;
    const char *cpu_only[] = {"cpu"};
    const velri_backend_opt bopts[] = {{"cpu", "threads", "2"}};
    velri_ctx_options copts = {
        .backends = cpu_only, .num_backends = 1U,
        .backend_options = bopts, .num_backend_options = 1U,
    };
    CHECK_RC(velri_ctx_create(&copts, &ctx), "ctx create");

    velri_model_desc md = {
        .arch = VELRI_ARCH_GPT2,
        .vocab_size = 64U,
        .max_position_embeddings = 32U,
        .hidden_size = 32U,
        .num_hidden_layers = 2U,
        .num_attention_heads = 4U,
        .intermediate_size = 64U,
        .norm_eps = 1e-5f,
        .hidden_act = VELRI_ACTIVATION_GELU_TANH,
        .tie_word_embeddings = true,
        .weight_type = VELRI_TYPE_F32,
        .qkv_bias = true,
        .o_bias = true,
        .mlp_bias = true,
        .fused_qkv = true,
    };
    velri_model *model = nullptr;
    CHECK_RC(velri_model_create_synthetic(ctx, &md, &model), "gpt2 model");
    weight_pool pool = {0};
    populate_gpt2_weights(model, &md, &pool);

    velri_program_options popts = {.max_ctx = 24U, .prefill_chunk_size = 4U};
    velri_program *prog = nullptr;
    CHECK_RC(velri_program_prepare(ctx, model, &popts, &prog), "gpt2 prog");
    CHECK(!velri_program_has_distinct_prefill(prog), "default cpu plan is unified");

    velri_session *s_chunk = nullptr, *s_tok = nullptr, *s_alt = nullptr;
    CHECK_RC(velri_session_create(prog, nullptr, &s_chunk), "s_chunk");
    CHECK_RC(velri_session_create(prog, nullptr, &s_tok), "s_tok");
    CHECK_RC(velri_session_create(prog, nullptr, &s_alt), "s_alt");

    const int32_t prompt[10] = {3, 17, 42, 5, 61, 0, 29, 11, 8, 50};
    const int32_t alt_prompt[6] = {60, 55, 1, 2, 33, 44};
    velri_sampling_params greedy = {.temperature = 0.0f};

    /* Pre-accept validation errors leave session clean & kv_len == 0. */
    velri_step_result res;
    int32_t bad_id = 64;
    CHECK(velri_session_step(s_chunk, &bad_id, 1U, &greedy, nullptr, &res) == VELRI_RC_ERR_INVALID,
          "oob token rejected");
    CHECK(!velri_session_needs_reset(s_chunk) && velri_session_kv_len(s_chunk) == 0U,
          "oob token left session clean");
    int32_t neg_id = -1;
    CHECK(velri_session_step(s_chunk, &neg_id, 1U, &greedy, nullptr, &res) == VELRI_RC_ERR_INVALID,
          "negative token rejected");

    /* Session A: chunked prefill 10 tokens (4 + 4 + 2) in one call. */
    velri_step_result r_chunk;
    CHECK_RC(velri_session_step(s_chunk, prompt, 10U, &greedy, nullptr, &r_chunk), "chunk prefill");
    CHECK(r_chunk.stop_reason == VELRI_STEP_STOP_OK && r_chunk.tokens_processed == 10U &&
              r_chunk.kv_len == 10U && r_chunk.last_step_allocs == 0U,
          "chunk prefill metadata & 0 allocs");
    float logits_chunk[64];
    memcpy(logits_chunk, r_chunk.logits, sizeof(logits_chunk));

    /* Interleave Session C with completely different prompt to test multi-session isolation! */
    velri_step_result r_alt;
    CHECK_RC(velri_session_step(s_alt, alt_prompt, 6U, &greedy, nullptr, &r_alt), "alt prefill");
    CHECK(r_alt.kv_len == 6U && r_alt.last_step_allocs == 0U, "alt prefill ok");
    float logits_alt_first[64];
    memcpy(logits_alt_first, r_alt.logits, sizeof(logits_alt_first));

    /* Session B: token-by-token prefill of the same 10 tokens. */
    velri_step_result r_tok = {0};
    for (uint32_t i = 0U; i < 10U; ++i) {
        CHECK_RC(velri_session_step(s_tok, &prompt[i], 1U, &greedy, nullptr, &r_tok), "tok step");
        CHECK(r_tok.last_step_allocs == 0U, "tok step 0 allocs");
    }
    float diff_pre = max_abs_diff(logits_chunk, r_tok.logits, 64U);
    CHECK(diff_pre < 1e-4f, "GPT-2 chunked prefill matches token-by-token");
    CHECK(r_chunk.sampled_token == r_tok.sampled_token, "GPT-2 greedy token matches");

    /* 4 autoregressive decode steps: both sessions stay locked in sync despite Session C! */
    int32_t next_tok = r_chunk.sampled_token;
    float max_dec_diff = 0.0f;
    for (int step = 0; step < 4; ++step) {
        CHECK_RC(velri_session_step(s_chunk, &next_tok, 1U, &greedy, nullptr, &r_chunk), "dec A");
        CHECK_RC(velri_session_step(s_tok, &next_tok, 1U, &greedy, nullptr, &r_tok), "dec B");
        CHECK(r_chunk.last_step_allocs == 0U && r_tok.last_step_allocs == 0U, "decode 0 allocs");
        float d = max_abs_diff(r_chunk.logits, r_tok.logits, 64U);
        if (d > max_dec_diff) max_dec_diff = d;
        CHECK(d < 1e-4f && r_chunk.sampled_token == r_tok.sampled_token, "decode parity");
        next_tok = r_chunk.sampled_token;
    }

    /* Reset Session C and re-run `alt_prompt` -> bitwise identical logits! */
    CHECK_RC(velri_session_reset(s_alt), "reset alt");
    CHECK(velri_session_kv_len(s_alt) == 0U && !velri_session_needs_reset(s_alt), "alt reset state");
    CHECK_RC(velri_session_step(s_alt, alt_prompt, 6U, &greedy, nullptr, &r_alt), "alt rerun");
    CHECK(max_abs_diff(logits_alt_first, r_alt.logits, 64U) < 1e-6f, "reset exact reproducibility");

    /* Context overflow check (14 + 11 > 24 -> OVERFLOW, session stays clean). */
    int32_t many[11] = {0};
    CHECK(velri_session_step(s_chunk, many, 11U, &greedy, nullptr, &res) == VELRI_RC_ERR_OVERFLOW,
          "context overflow rejected");
    CHECK(!velri_session_needs_reset(s_chunk) && velri_session_kv_len(s_chunk) == 14U,
          "context overflow leaves session intact");

    CHECK_RC(velri_session_destroy(s_alt), "destroy s_alt");
    CHECK_RC(velri_session_destroy(s_tok), "destroy s_tok");
    CHECK_RC(velri_session_destroy(s_chunk), "destroy s_chunk");
    CHECK_RC(velri_program_destroy(prog), "destroy prog");
    CHECK_RC(velri_model_destroy(model), "destroy model");
    CHECK_RC(velri_ctx_destroy(ctx), "destroy ctx");
    pool_destroy(&pool);
    printf("  [PASS] GPT-2 E2E runtime (prefill_diff=%.2e, dec_diff=%.2e, 3 isolated sessions, 0 allocs).\n",
           diff_pre, max_dec_diff);
}

/* ---- Test 4: Llama/Qwen Auto-RoPE + Cancellation & Reset Semantics ---- */

typedef struct {
    velri_cancel *cancel;
    uint32_t delay_ms;
} cancel_delay_ctx;

#if defined(_WIN32)
static DWORD WINAPI cancel_thread_fn(LPVOID arg) {
    cancel_delay_ctx *c = (cancel_delay_ctx *)arg;
    Sleep(c->delay_ms);
    velri_cancel_trigger(c->cancel);
    return 0;
}
#else
static void *cancel_thread_fn(void *arg) {
    cancel_delay_ctx *c = (cancel_delay_ctx *)arg;
    struct timespec ts = {
        .tv_sec = (time_t)(c->delay_ms / 1000U),
        .tv_nsec = (long)((c->delay_ms % 1000U) * 1000000U),
    };
    nanosleep(&ts, nullptr);
    velri_cancel_trigger(c->cancel);
    return nullptr;
}
#endif

static void check_weight_progress(void *ctx, velri_prepare_stage stage, uint64_t done, uint64_t total,
                                  uint32_t tensors, uint32_t count) {
    uint64_t *last = ctx;
    if (stage == VELRI_PREPARE_STAGE_WEIGHTS && tensors == count) {
        CHECK(done == total && total > 0U, "exact manifest weight progress");
        *last = done;
    } else if (stage == VELRI_PREPARE_STAGE_DONE) {
        CHECK(done == *last && done == total, "no jump on DONE");
    }
}

static void test_llama_auto_rope_and_cancellation(void) {
    velri_ctx *ctx = nullptr;
    const char *cpu_only[] = {"cpu"};
    const velri_backend_opt bopts[] = {{"cpu", "threads", "2"}};
    velri_ctx_options copts = {
        .backends = cpu_only, .num_backends = 1U,
        .backend_options = bopts, .num_backend_options = 1U,
    };
    CHECK_RC(velri_ctx_create(&copts, &ctx), "ctx create");

    velri_model_desc md = {
        .vocab_size = 64U,
        .max_position_embeddings = 64U,
        .hidden_size = 64U,
        .num_hidden_layers = 2U,
        .num_attention_heads = 4U,
        .num_key_value_heads = 2U, /* GQA 2:1 */
        .head_dim = 16U,
        .intermediate_size = 128U,
        .norm_eps = 1e-6f,
        .hidden_act = VELRI_ACTIVATION_SILU,
        .tie_word_embeddings = false,
        .weight_type = VELRI_TYPE_F32,
        .rope_theta = 100000.0f,
        .rotary_dim = 16U,
        .rope_mode = VELRI_ROTARY_HALF,
        .qkv_bias = true, /* Qwen2-style QKV bias */
    };
    velri_model *model = nullptr;
    CHECK_RC(velri_arch_from_name("llama", &md.arch), "find llama architecture");
    CHECK(md.arch == VELRI_ARCH_LLAMA, "llama retains its public architecture ID");
    CHECK(velri_arch_from_name("unknown-architecture", &md.arch) == VELRI_RC_ERR_NOT_FOUND,
          "unknown architecture name");
    CHECK(velri_arch_from_name(nullptr, &md.arch) == VELRI_RC_ERR_INVALID, "null architecture name");
    CHECK(md.arch == VELRI_ARCH_LLAMA, "failed lookup leaves architecture ID intact");
    /* A one-layer model with exactly four attention and three MLP projections. */
    {
        enum { D = 128, V = 64 };
        velri_model_desc wide = md;
        wide.max_position_embeddings = 131072U;
        wide.hidden_size = wide.rotary_dim = wide.head_dim = wide.intermediate_size = D;
        wide.num_attention_heads = wide.num_key_value_heads = wide.num_hidden_layers = 1U;
        wide.vocab_size = V;
        wide.qkv_bias = false;
        velri_model *wm = nullptr;
        CHECK_RC(velri_model_create_synthetic(ctx, &wide, &wm), "wide RoPE");
        weight_pool weights = {0};
        populate_llama_weights(wm, &wide, &weights);
        uint64_t bytes = 0;
        velri_program_options opts = {.prefill_chunk_size = 4U, .progress_cb = check_weight_progress,
                                      .progress_ctx = &bytes};
        velri_program *wp = nullptr;
        CHECK_RC(velri_program_prepare(ctx, wm, &opts, &wp), "wide RoPE prepare");
        const size_t supplied = (2U * V * D + 7U * D * D + 3U * D) * sizeof(float);
        CHECK(bytes == supplied + 520U, "128K context adds only 520 bytes of RoPE weights");
        CHECK_RC(velri_program_destroy(wp), "wide program destroy");
        CHECK_RC(velri_model_destroy(wm), "wide model destroy");
        pool_destroy(&weights);
    }
    CHECK_RC(velri_model_create_synthetic(ctx, &md, &model), "llama model");
    weight_pool pool = {0};
    populate_llama_weights(model, &md, &pool); /* Intentionally omits model.rope.cos/sin -> auto! */

    const char *cfg_json =
        "{\n"
        "  \"context\": { \"size\": 64 },\n"
        "  \"model\": {\n"
        "    \"store\": \"ram:0\",\n"
        "    \"compute\": \"cpu:0\",\n"
        "    \"sampling\": { \"temperature\": 0.0, \"top-p\": 0, \"seed\": 777 }\n"
        "  }\n"
        "}\n";
    velri_program_options popts = {
        .prefill_chunk_size = 4U,
        .placement_json = cfg_json,
        .placement_json_len = strlen(cfg_json),
    };
    velri_program *prog = nullptr;

    /* Strict config & validation guards (M4). */
    {
        velri_program *bad_p = nullptr;
        velri_program_options empty_len_opts = {.placement_json = cfg_json, .placement_json_len = 0U};
        CHECK(velri_program_prepare(ctx, model, &empty_len_opts, &bad_p) == VELRI_RC_ERR_INVALID,
              "non-null placement_json with len=0 rejected");

        const char *kvq_json =
            "{\"model\": {\"store\": \"ram:0\", \"compute\": \"cpu:0\"},"
            " \"kv-quantization\": {\"k-bits\": 8, \"v-bits\": 8}}";
        velri_program_options kvq_opts = {.placement_json = kvq_json,
                                          .placement_json_len = strlen(kvq_json)};
        CHECK(velri_program_prepare(ctx, model, &kvq_opts, &bad_p) == VELRI_RC_ERR_UNSUPPORTED,
              "unsupported kv-quantization rejected explicitly");
        const char *cpu_f16_kv =
            "{\"model\":{\"compute\":\"cpu:0\"},\"kv-quantization\":{\"k-bits\":16,\"v-bits\":16}}";
        kvq_opts.placement_json = cpu_f16_kv;
        kvq_opts.placement_json_len = strlen(cpu_f16_kv);
        velri_program *cpu_f16_p = nullptr;
        CHECK_RC(velri_program_prepare(ctx, model, &kvq_opts, &cpu_f16_p),
                 "CPU attention supports native F16 KV cache");
        velri_program_mem_report cpu_f16_rep;
        CHECK_RC(velri_program_memory_report(cpu_f16_p, &cpu_f16_rep), "CPU F16 KV report");
        CHECK_RC(velri_program_destroy(cpu_f16_p), "destroy CPU F16 KV program");

        const char *cpu_f32_kv =
            "{\"model\":{\"compute\":\"cpu:0\"},\"kv-quantization\":{\"k-bits\":32,\"v-bits\":32}}";
        kvq_opts.placement_json = cpu_f32_kv;
        kvq_opts.placement_json_len = strlen(cpu_f32_kv);
        velri_program *cpu_f32_p = nullptr;
        CHECK_RC(velri_program_prepare(ctx, model, &kvq_opts, &cpu_f32_p),
                 "CPU attention supports explicit F32 KV cache");
        velri_program_mem_report cpu_f32_rep;
        CHECK_RC(velri_program_memory_report(cpu_f32_p, &cpu_f32_rep), "CPU F32 KV report");
        CHECK(cpu_f16_rep.devices[0].state_bytes * 2U == cpu_f32_rep.devices[0].state_bytes,
              "explicit F32 KV doubles state bytes vs F16 KV");
        CHECK_RC(velri_program_destroy(cpu_f32_p), "destroy CPU F32 KV program");

        const char *partial_kv = "{\"model\":{},\"kv-quantization\":{\"k-bits\":16}}";
        kvq_opts.placement_json = partial_kv;
        kvq_opts.placement_json_len = strlen(partial_kv);
        CHECK(velri_program_prepare(ctx, model, &kvq_opts, &bad_p) == VELRI_RC_ERR_UNSUPPORTED,
              "unsupported asymmetric K/V precision rejected");

        const char *aff_json =
            "{\"model\": {\"store\": \"ram:0\", \"compute\": \"cpu:0\"},"
            " \"backends\": {\"cpu\": {\"affinity\": \"required\"}}}";
        velri_program_options aff_opts = {.placement_json = aff_json,
                                          .placement_json_len = strlen(aff_json)};
        velri_rc aff_rc = velri_program_prepare(ctx, model, &aff_opts, &bad_p);
        CHECK((aff_rc == VELRI_RC_ERR_INVALID || aff_rc == VELRI_RC_ERR_UNSUPPORTED) && !bad_p,
              "mismatched cpu affinity='required' on default context rejected");

        /* Partial custom RoPE binding (only cos, missing sin) must fail with INVALID. */
        velri_model *partial_m = nullptr;
        CHECK_RC(velri_model_create_synthetic(ctx, &md, &partial_m), "partial rope model");
        weight_pool partial_pool = {0};
        populate_llama_weights(partial_m, &md, &partial_pool);
        bind_w(partial_m, &partial_pool, "model.rope.cos", (size_t)64U * 8U, 999U, 0.1f, 0.0f);
        CHECK(velri_program_prepare(ctx, partial_m, &popts, &bad_p) == VELRI_RC_ERR_INVALID,
              "partial custom RoPE (cos without sin) rejected");
        CHECK_RC(velri_model_destroy(partial_m), "destroy partial_m");
        pool_destroy(&partial_pool);
    }

    uint64_t last_weight = 0;
    popts.progress_cb = check_weight_progress;
    popts.progress_ctx = &last_weight;
    CHECK_RC(velri_program_prepare(ctx, model, &popts, &prog), "llama prog");
    CHECK(last_weight != 0U, "received final weight progress");

    /* Inspect output check. */
    char inspect_buf[4096];
    size_t in_len = velri_program_inspect(prog, inspect_buf, sizeof(inspect_buf));
    CHECK(in_len > 0U && strstr(inspect_buf, "Resolved Placement:") != nullptr &&
              strstr(inspect_buf, "Memory Plan:") != nullptr &&
              strstr(inspect_buf, "Program: arch=llama") != nullptr,
          "program inspect report formatted cleanly");

    velri_sampling_params def_samp;
    CHECK_RC(velri_program_default_sampling(prog, &def_samp), "default sampling");
    CHECK(def_samp.temperature == 0.0f && def_samp.top_p == 0.0f && def_samp.seed == 777ULL, "sampling inherited from JSON");

    velri_session *s1 = nullptr, *s2 = nullptr;
    CHECK_RC(velri_session_create(prog, nullptr, &s1), "llama s1");
    CHECK_RC(velri_session_create(prog, nullptr, &s2), "llama s2");

    const int32_t prompt[6] = {5, 19, 31, 47, 2, 60};
    velri_step_result r1, r2;
    CHECK_RC(velri_session_step(s1, prompt, 6U, &def_samp, nullptr, &r1), "llama prefill");
    CHECK(r1.last_step_allocs == 0U && r1.kv_len == 6U, "llama prefill 0 allocs");
    for (uint32_t i = 0U; i < 6U; ++i) {
        CHECK_RC(velri_session_step(s2, &prompt[i], 1U, &def_samp, nullptr, &r2), "llama tok");
    }
    float diff = max_abs_diff(r1.logits, r2.logits, 64U);
    CHECK(diff < 1e-4f && r1.sampled_token == r2.sampled_token,
          "Llama auto-RoPE GQA prefill matches token-by-token");

    /* Pre-accept cancellation: leaves session completely intact (`needs_reset == false`). */
    velri_cancel *cancel = nullptr;
    CHECK_RC(velri_cancel_create(&cancel), "cancel create");
    velri_cancel_trigger(cancel);
    int32_t next_t = r1.sampled_token;
    velri_step_result r_can;
    CHECK(velri_session_step(s1, &next_t, 1U, &def_samp, cancel, &r_can) == VELRI_RC_ERR_CANCELLED,
          "pre-accept cancel returns CANCELLED");
    CHECK(r_can.stop_reason == VELRI_STEP_STOP_CANCELLED && r_can.tokens_processed == 0U &&
              !velri_session_needs_reset(s1) && velri_session_kv_len(s1) == 6U,
          "pre-accept cancel leaves session clean");

    /* Reset cancel handle and continue cleanly! */
    velri_cancel_reset(cancel);
    CHECK_RC(velri_session_step(s1, &next_t, 1U, &def_samp, cancel, &r1), "continue after pre-cancel");
    CHECK_RC(velri_session_step(s2, &next_t, 1U, &def_samp, nullptr, &r2), "s2 decode");
    CHECK(max_abs_diff(r1.logits, r2.logits, 64U) < 1e-4f, "clean continuation parity");

    /* Mid-step cancellation over a multi-chunk step to trigger post-accept cancel -> reset. */
    velri_model_desc big_md = md;
    big_md.hidden_size = 192U;
    big_md.num_attention_heads = 6U;
    big_md.num_key_value_heads = 3U;
    big_md.head_dim = 32U;
    big_md.rotary_dim = 32U;
    big_md.intermediate_size = 512U;
    big_md.num_hidden_layers = 6U;
    big_md.max_position_embeddings = 128U;
    velri_model *big_m = nullptr;
    CHECK_RC(velri_model_create_synthetic(ctx, &big_md, &big_m), "big llama");
    weight_pool big_pool = {0};
    populate_llama_weights(big_m, &big_md, &big_pool);
    velri_program_options big_opts = {.max_ctx = 128U, .prefill_chunk_size = 2U};
    velri_program *big_p = nullptr;
    CHECK_RC(velri_program_prepare(ctx, big_m, &big_opts, &big_p), "big prog");
    velri_session *big_s = nullptr;
    CHECK_RC(velri_session_create(big_p, nullptr, &big_s), "big sess");

    int32_t long_prompt[128];
    for (uint32_t i = 0U; i < 128U; ++i) long_prompt[i] = (int32_t)(i % 64U);

    bool observed_dirty_cancel = false;
    for (uint32_t delay = 1U; delay <= 8U && !observed_dirty_cancel; ++delay) {
        CHECK_RC(velri_session_reset(big_s), "big reset");
        velri_cancel_reset(cancel);
        cancel_delay_ctx dctx = {.cancel = cancel, .delay_ms = delay};
#if defined(_WIN32)
        HANDLE th = CreateThread(nullptr, 0, cancel_thread_fn, &dctx, 0, nullptr);
        CHECK(th != nullptr, "CreateThread");
        velri_rc crc = velri_session_step(big_s, long_prompt, 128U, &def_samp, cancel, &r_can);
        WaitForSingleObject(th, INFINITE);
        CloseHandle(th);
#else
        pthread_t th;
        CHECK(pthread_create(&th, nullptr, cancel_thread_fn, &dctx) == 0, "pthread_create");
        velri_rc crc = velri_session_step(big_s, long_prompt, 128U, &def_samp, cancel, &r_can);
        pthread_join(th, nullptr);
#endif
        if (crc == VELRI_RC_ERR_CANCELLED && velri_session_needs_reset(big_s)) {
            observed_dirty_cancel = true;
            CHECK(r_can.stop_reason == VELRI_STEP_STOP_CANCELLED, "dirty cancel stop_reason");
            /* Next step MUST return BUSY until velri_session_reset() is called! */
            int32_t t0 = 1;
            CHECK(velri_session_step(big_s, &t0, 1U, &def_samp, nullptr, &r_can) == VELRI_RC_ERR_BUSY,
                  "dirty session rejects step with BUSY");
            CHECK_RC(velri_session_reset(big_s), "reset clears dirty session");
            CHECK(!velri_session_needs_reset(big_s) && velri_session_kv_len(big_s) == 0U,
                  "session clean after reset");
            CHECK_RC(velri_session_step(big_s, prompt, 4U, &def_samp, nullptr, &r_can),
                     "session runs cleanly after reset");
        }
    }

    velri_cancel_destroy(cancel);
    CHECK_RC(velri_session_destroy(big_s), "destroy big_s");
    CHECK_RC(velri_program_destroy(big_p), "destroy big_p");
    CHECK_RC(velri_model_destroy(big_m), "destroy big_m");
    pool_destroy(&big_pool);

    CHECK_RC(velri_session_destroy(s2), "destroy s2");
    CHECK_RC(velri_session_destroy(s1), "destroy s1");
    CHECK_RC(velri_program_destroy(prog), "destroy prog");
    CHECK_RC(velri_model_destroy(model), "destroy model");
    CHECK_RC(velri_ctx_destroy(ctx), "destroy ctx");
    pool_destroy(&pool);
    printf("  [PASS] Llama/Qwen auto-RoPE GQA + inspect + cancel/reset (diff=%.2e, dirty_cancel=%s).\n",
           diff, observed_dirty_cancel ? "verified" : "completed-fast");
}

/* ---- Test 5: Dual-Plan `prefill-compute != compute` (0 Duplication + Vulkan Graph Replay) ---- */

static void check_f16_kv(velri_ctx *ctx, velri_model *model, velri_program *default_f16,
                         uint32_t vk_dev_id, size_t default_state_bytes) {
    const char json_f16[] = "{\"model\":{\"store\":\"vram:0\",\"compute\":\"vulkan:0\"},"
                            "\"kv-quantization\":{\"k-bits\":16,\"v-bits\":16}}";
    const char json_f32[] = "{\"model\":{\"store\":\"vram:0\",\"compute\":\"vulkan:0\"},"
                            "\"kv-quantization\":{\"k-bits\":32,\"v-bits\":32}}";
    velri_program_options opt_f16 = {.max_ctx = 32U,
                                     .prefill_chunk_size = 4U,
                                     .placement_json = json_f16,
                                     .placement_json_len = sizeof(json_f16) - 1U};
    velri_program_options opt_f32 = {.max_ctx = 32U,
                                     .prefill_chunk_size = 4U,
                                     .placement_json = json_f32,
                                     .placement_json_len = sizeof(json_f32) - 1U};
    velri_program *compact = nullptr;
    velri_rc rc = velri_program_prepare(ctx, model, &opt_f16, &compact);
    if (rc == VELRI_RC_ERR_UNSUPPORTED) {
        puts("  [SKIP] F16 KV storage unavailable on this Vulkan device.");
        return;
    }
    CHECK_RC(rc, "F16 KV prepare");
    velri_program *f32_prog = nullptr;
    CHECK_RC(velri_program_prepare(ctx, model, &opt_f32, &f32_prog), "explicit F32 KV prepare");

    velri_program_mem_report mem_f16, mem_f32;
    CHECK_RC(velri_program_memory_report(compact, &mem_f16), "F16 KV report");
    CHECK_RC(velri_program_memory_report(f32_prog, &mem_f32), "F32 KV report");
    CHECK(mem_f16.devices[vk_dev_id].state_bytes == default_state_bytes,
          "default KV state size matches explicit F16");
    CHECK(mem_f16.devices[vk_dev_id].state_bytes * 2U == mem_f32.devices[vk_dev_id].state_bytes,
          "F16 KV state size is half of explicit F32");

    velri_session *a = nullptr, *b = nullptr, *c = nullptr;
    CHECK_RC(velri_session_create(f32_prog, nullptr, &a), "F32 KV reference");
    CHECK_RC(velri_session_create(compact, nullptr, &b), "explicit F16 KV session");
    CHECK_RC(velri_session_create(default_f16, nullptr, &c), "default F16 KV session");
    const int32_t prompt[] = {1, 9, 23, 41, 52, 7};
    const velri_sampling_params greedy = {.temperature = 0.0f};
    for (unsigned repeat = 0; repeat < 2; ++repeat) {
        int32_t next = 0;
        for (unsigned step = 0; step < 5; ++step) {
            const int32_t *tokens = step ? &next : prompt;
            uint32_t count = step ? 1U : 6U;
            velri_step_result ref, got, def_got;
            CHECK_RC(velri_session_step(a, tokens, count, &greedy, nullptr, &ref),
                     "F32 reference step");
            CHECK_RC(velri_session_step(b, tokens, count, &greedy, nullptr, &got), "F16 KV step");
            CHECK_RC(velri_session_step(c, tokens, count, &greedy, nullptr, &def_got),
                     "default F16 KV step");
            CHECK(got.kv_len == ref.kv_len && got.last_step_allocs == 0U &&
                      def_got.kv_len == ref.kv_len && def_got.last_step_allocs == 0U,
                  "F16 KV step contract");
            for (uint32_t i = 0; i < got.vocab_size; ++i) {
                CHECK(isfinite(got.logits[i]) && fabsf(got.logits[i] - ref.logits[i]) < 0.01f,
                      "F16 KV prefill/decode logits");
                CHECK(isfinite(def_got.logits[i]) &&
                          fabsf(def_got.logits[i] - got.logits[i]) < 1e-5f,
                      "default KV matches explicit F16 KV");
            }
            next = ref.sampled_token;
        }
        CHECK_RC(velri_session_reset(c), "default F16 KV reset");
        CHECK_RC(velri_session_reset(b), "F16 KV reset");
        CHECK_RC(velri_session_reset(a), "F32 reference reset");
    }
    CHECK_RC(velri_session_destroy(c), "destroy default F16 KV session");
    CHECK_RC(velri_session_destroy(b), "destroy F16 KV session");
    CHECK_RC(velri_session_destroy(a), "destroy F32 reference");
    CHECK_RC(velri_program_destroy(f32_prog), "destroy F32 KV program");
    CHECK_RC(velri_program_destroy(compact), "destroy F16 KV program");
}

static void check_vulkan_default_options(velri_ctx *ctx, velri_model *model) {
    /* Context with default Vulkan options must accept explicit Vulkan defaults in program JSON. */
    const char def_vk_json[] =
        "{\"model\":{\"store\":\"vram:0\",\"compute\":\"vulkan:0\"},"
        "\"backends\":{\"vulkan\":{\"prefill-matmul-bits\":16,\"prefill-attention-bits\":32,"
        "\"defer-secondary-devices\":true}}}";
    velri_program_options popts = {
        .max_ctx = 32U,
        .prefill_chunk_size = 4U,
        .placement_json = def_vk_json,
        .placement_json_len = sizeof(def_vk_json) - 1U,
    };
    velri_program *prog = nullptr;
    CHECK_RC(velri_program_prepare(ctx, model, &popts, &prog),
             "default Vulkan context accepts explicit Vulkan default options");
    CHECK_RC(velri_program_destroy(prog), "destroy default Vulkan opts prog");

    /* Equivalent boolean spellings ("1" vs JSON true) must agree for Vulkan options too. */
    const velri_backend_opt vk_one[] = {{"vulkan", "defer-secondary-devices", "1"}};
    const velri_ctx_options copts = {.backend_options = vk_one, .num_backend_options = 1U};
    const char vk_true_json[] = "{\"backends\":{\"vulkan\":{\"defer-secondary-devices\":true}}}";
    velri_ctx *vk_ctx = nullptr;
    char err[256] = {0};
    CHECK_RC(velri_ctx_create_from_json(&copts, vk_true_json, sizeof(vk_true_json) - 1U, &vk_ctx,
                                        err, sizeof(err)),
             "Vulkan bool '1' matches JSON true");
    CHECK_RC(velri_ctx_destroy(vk_ctx), "destroy bool-norm vk ctx");
}

static int8_t *alloc_i8_weights(void **list, uint32_t *count, size_t elems, uint32_t seed) {
    int8_t *buf = (int8_t *)calloc(elems, sizeof(int8_t));
    CHECK(buf != nullptr, "alloc i8 weights");
    uint32_t s = seed * 2654435761U + 29U;
    for (size_t i = 0U; i < elems; ++i) {
        s = s * 1664525U + 1013904223U;
        buf[i] = (int8_t)((int32_t)((s >> 16U) % 97U) - 48);
    }
    list[(*count)++] = buf;
    return buf;
}

static void check_dual_plan_w8a8(velri_ctx *ctx) {
    const velri_model_desc md = {
        .arch = VELRI_ARCH_LLAMA,
        .vocab_size = 64U,
        .max_position_embeddings = 32U,
        .hidden_size = 64U,
        .num_hidden_layers = 1U,
        .num_attention_heads = 4U,
        .num_key_value_heads = 2U,
        .head_dim = 16U,
        .intermediate_size = 128U,
        .norm_eps = 1e-5f,
        .hidden_act = VELRI_ACTIVATION_SILU,
        .tie_word_embeddings = false,
        .weight_type = VELRI_TYPE_W8A8,
        .rope_theta = 10000.0f,
        .rotary_dim = 16U,
        .rope_mode = VELRI_ROTARY_HALF,
        .qkv_bias = false,
    };
    velri_model *model = nullptr;
    CHECK_RC(velri_model_create_synthetic(ctx, &md, &model), "dual W8A8 model");

    weight_pool f32_pool = {0};
    void *i8_ptrs[16] = {nullptr};
    uint32_t n_i8 = 0U;
    uint32_t seed = 900U;
    const uint32_t V = md.vocab_size, D = md.hidden_size, I = md.intermediate_size;
    const uint32_t q_dim = md.num_attention_heads * md.head_dim;
    const uint32_t kv_dim = md.num_key_value_heads * md.head_dim;

    bind_w(model, &f32_pool, "model.embed_tokens.weight", (size_t)V * D, seed++, 0.12f, 0.0f);
    bind_w(model, &f32_pool, "model.layers.0.input_layernorm.weight", D, seed++, 0.05f, 1.0f);
    bind_w(model, &f32_pool, "model.layers.0.post_attention_layernorm.weight", D, seed++, 0.05f, 1.0f);
    bind_w(model, &f32_pool, "model.norm.weight", D, seed++, 0.05f, 1.0f);

    const struct {
        const char *name;
        uint32_t out_dim;
        uint32_t in_dim;
    } projs[] = {
        {"model.layers.0.self_attn.q_proj", q_dim, D},
        {"model.layers.0.self_attn.k_proj", kv_dim, D},
        {"model.layers.0.self_attn.v_proj", kv_dim, D},
        {"model.layers.0.self_attn.o_proj", D, q_dim},
        {"model.layers.0.mlp.gate_proj", I, D},
        {"model.layers.0.mlp.up_proj", I, D},
        {"model.layers.0.mlp.down_proj", D, I},
        {"lm_head", V, D},
    };
    for (size_t i = 0U; i < sizeof(projs) / sizeof(projs[0]); ++i) {
        char wname[128], sname[128];
        snprintf(wname, sizeof(wname), "%s.weight", projs[i].name);
        snprintf(sname, sizeof(sname), "%s.weight_scale", projs[i].name);
        size_t elems = (size_t)projs[i].out_dim * (size_t)projs[i].in_dim;
        int8_t *w = alloc_i8_weights(i8_ptrs, &n_i8, elems, seed++);
        CHECK_RC(velri_model_bind_weight(model, wname, w, elems), wname);
        bind_w(model, &f32_pool, sname, projs[i].out_dim, seed++, 0.0005f, 0.002f);
    }

    const char cpu_json[] = "{\"model\":{\"store\":\"ram:0\",\"compute\":\"cpu:0\"}}";
    const char dual_w8_json[] =
        "{\"model\":{\"store\":\"ram:0\",\"compute\":\"cpu:0\",\"prefill-compute\":\"vulkan:0\"}}";
    velri_program_options cpu_opts = {
        .max_ctx = 32U, .prefill_chunk_size = 4U,
        .placement_json = cpu_json, .placement_json_len = sizeof(cpu_json) - 1U,
    };
    velri_program_options dual_opts = {
        .max_ctx = 32U, .prefill_chunk_size = 4U,
        .placement_json = dual_w8_json, .placement_json_len = sizeof(dual_w8_json) - 1U,
    };

    velri_program *cpu_prog = nullptr, *dual_prog = nullptr;
    CHECK_RC(velri_program_prepare(ctx, model, &cpu_opts, &cpu_prog), "W8A8 cpu ref prepare");
    velri_rc rc = velri_program_prepare(ctx, model, &dual_opts, &dual_prog);
    CHECK(rc != VELRI_RC_ERR_INVALID,
          "dual-plan W8A8 (ram:0 store, cpu decode, vulkan prefill) must not fail packing check");
    if (rc == VELRI_RC_ERR_UNSUPPORTED) {
        puts("  [SKIP] W8A8 dual-plan parity skipped (W8A8 unavailable on this Vulkan device).");
    } else {
        CHECK_RC(rc, "W8A8 dual-plan prepare");
        CHECK(velri_program_has_distinct_prefill(dual_prog), "W8A8 dual-plan has distinct prefill");

        velri_session *s_cpu = nullptr, *s_dual = nullptr;
        CHECK_RC(velri_session_create(cpu_prog, nullptr, &s_cpu), "W8A8 cpu sess");
        CHECK_RC(velri_session_create(dual_prog, nullptr, &s_dual), "W8A8 dual sess");

        const int32_t prompt[6] = {2, 17, 31, 45, 8, 59};
        const velri_sampling_params greedy = {.temperature = 0.0f};
        velri_step_result r_cpu, r_dual;
        CHECK_RC(velri_session_step(s_cpu, prompt, 6U, &greedy, nullptr, &r_cpu), "W8A8 cpu prefill");
        CHECK_RC(velri_session_step(s_dual, prompt, 6U, &greedy, nullptr, &r_dual), "W8A8 dual prefill");
        CHECK(r_dual.kv_len == 6U && r_dual.last_step_allocs == 0U, "W8A8 dual prefill contract");
        CHECK(max_abs_diff(r_cpu.logits, r_dual.logits, V) < 2e-2f,
              "W8A8 dual prefill logits match CPU reference");

        int32_t tok = r_cpu.sampled_token;
        for (int step = 0; step < 3; ++step) {
            CHECK_RC(velri_session_step(s_cpu, &tok, 1U, &greedy, nullptr, &r_cpu), "W8A8 cpu decode");
            CHECK_RC(velri_session_step(s_dual, &tok, 1U, &greedy, nullptr, &r_dual), "W8A8 dual decode");
            CHECK(r_dual.last_step_allocs == 0U, "W8A8 dual decode 0 allocs");
            CHECK(max_abs_diff(r_cpu.logits, r_dual.logits, V) < 2e-2f,
                  "W8A8 dual decode logits match CPU reference");
            tok = r_cpu.sampled_token;
        }
        CHECK_RC(velri_session_destroy(s_dual), "destroy W8A8 dual sess");
        CHECK_RC(velri_session_destroy(s_cpu), "destroy W8A8 cpu sess");
        CHECK_RC(velri_program_destroy(dual_prog), "destroy W8A8 dual prog");
    }

    CHECK_RC(velri_program_destroy(cpu_prog), "destroy W8A8 cpu prog");
    CHECK_RC(velri_model_destroy(model), "destroy W8A8 dual model");
    for (uint32_t i = 0U; i < n_i8; ++i) free(i8_ptrs[i]);
    pool_destroy(&f32_pool);
}

static void test_dual_plan_prefill_compute_and_vulkan(void) {
    velri_ctx *ctx = nullptr;
    const velri_backend_opt bopts[] = {{"cpu", "threads", "2"}};
    velri_ctx_options copts = {.backend_options = bopts, .num_backend_options = 1U};
    CHECK_RC(velri_ctx_create(&copts, &ctx), "ctx vk");

    bool has_vk = false;
    uint32_t vk_dev_id = 0U;
    uint32_t n_dev = velri_ctx_device_count(ctx);
    for (uint32_t d = 0U; d < n_dev; ++d) {
        velri_device_info di;
        CHECK_RC(velri_ctx_device_info(ctx, d, &di), "dev info");
        if (strcmp(di.backend_name, "vulkan") == 0 && di.local_index == 0U) {
            has_vk = true;
            vk_dev_id = d;
            break;
        }
    }
    if (!has_vk) {
        CHECK_RC(velri_ctx_destroy(ctx), "ctx destroy no-vk");
        printf("  [SKIP] Dual-plan CPU/Vulkan test (Vulkan device unavailable in this build).\n");
        return;
    }

    velri_model_desc md = {
        .arch = VELRI_ARCH_LLAMA,
        .vocab_size = 64U,
        .max_position_embeddings = 32U,
        .hidden_size = 64U,
        .num_hidden_layers = 2U,
        .num_attention_heads = 4U,
        .num_key_value_heads = 2U,
        .head_dim = 16U,
        .intermediate_size = 128U,
        .norm_eps = 1e-6f,
        .hidden_act = VELRI_ACTIVATION_SILU,
        .tie_word_embeddings = false,
        .weight_type = VELRI_TYPE_F32,
        .rope_theta = 10000.0f,
        .rotary_dim = 16U,
        .rope_mode = VELRI_ROTARY_HALF,
        .qkv_bias = false,
    };
    velri_model *model = nullptr;
    CHECK_RC(velri_model_create_synthetic(ctx, &md, &model), "vk llama model");
    weight_pool pool = {0};
    populate_llama_weights(model, &md, &pool);

    /* Reference Program: unified Vulkan (prefill-compute omitted -> inherits vulkan:0). */
    const char *ref_json =
        "{\n"
        "  \"model\": {\n"
        "    \"store\": \"vram:0\",\n"
        "    \"compute\": \"vulkan:0\"\n"
        "  }\n"
        "}\n";
    velri_program_options ref_opts = {
        .max_ctx = 32U,
        .prefill_chunk_size = 4U,
        .placement_json = ref_json,
        .placement_json_len = strlen(ref_json),
    };
    velri_program *ref_prog = nullptr;
    CHECK_RC(velri_program_prepare(ctx, model, &ref_opts, &ref_prog), "ref vk prog");
    CHECK(!velri_program_has_distinct_prefill(ref_prog), "ref prog is unified");

    /* Dual-Plan Program: weights & KV stay in vram:0 (0 duplication!), prefill MLP runs on
     * vulkan:0, while decode MLP runs on cpu:0 (explicit `prefill-compute != compute`)! */
    const char *dual_json =
        "{\n"
        "  \"model\": {\n"
        "    \"store\": \"vram:0\",\n"
        "    \"compute\": \"vulkan:0\",\n"
        "    \"hidden-layers\": {\n"
        "      \"dense-mlp\": {\n"
        "        \"compute\": \"cpu:0\",\n"
        "        \"prefill-compute\": \"vulkan:0\"\n"
        "      }\n"
        "    }\n"
        "  }\n"
        "}\n";
    velri_program_options dual_opts = {
        .max_ctx = 32U,
        .prefill_chunk_size = 4U,
        .placement_json = dual_json,
        .placement_json_len = strlen(dual_json),
    };
    velri_program *dual_prog = nullptr;
    CHECK_RC(velri_program_prepare(ctx, model, &dual_opts, &dual_prog), "dual prog");
    CHECK(velri_program_has_distinct_prefill(dual_prog), "dual prog has distinct prefill plan");

    /* Spurious dual-plan guards: max_ctx==1 OR unused MoE prefill-compute must stay unified! */
    {
        velri_program *u1 = nullptr, *u2 = nullptr;
        velri_program_options ctx1_opts = dual_opts;
        ctx1_opts.max_ctx = 1U;
        ctx1_opts.prefill_chunk_size = 1U;
        CHECK_RC(velri_program_prepare(ctx, model, &ctx1_opts, &u1), "ctx1 prog");
        CHECK(!velri_program_has_distinct_prefill(u1), "max_ctx==1 avoids spurious dual plan");
        CHECK_RC(velri_program_destroy(u1), "destroy u1");

        const char *moe_only_json =
            "{\n"
            "  \"model\": {\n"
            "    \"store\": \"vram:0\",\n"
            "    \"compute\": \"vulkan:0\",\n"
            "    \"hidden-layers\": {\n"
            "      \"moe\": {\n"
            "        \"routed-experts\": { \"compute\": \"cpu:0\", \"prefill-compute\": \"vulkan:0\" }\n"
            "      }\n"
            "    }\n"
            "  }\n"
            "}\n";
        velri_program_options moe_opts = {
            .max_ctx = 32U,
            .prefill_chunk_size = 4U,
            .placement_json = moe_only_json,
            .placement_json_len = strlen(moe_only_json),
        };
        CHECK_RC(velri_program_prepare(ctx, model, &moe_opts, &u2),
                 "dense Llama accepts unused moe.routed-experts scope");
        CHECK(!velri_program_has_distinct_prefill(u2),
              "unused moe.routed-experts scope avoids spurious distinct prefill plan");
        CHECK_RC(velri_program_destroy(u2), "destroy u2");
        u2 = nullptr;

        const char *conv_only_json =
            "{\"model\":{\"store\":\"vram:0\",\"compute\":\"vulkan:0\","
            "\"hidden-layers\":{\"conv\":{\"store\":\"ram:0\"}}}}";
        velri_program_options conv_opts = {
            .max_ctx = 32U,
            .prefill_chunk_size = 4U,
            .placement_json = conv_only_json,
            .placement_json_len = strlen(conv_only_json),
        };
        CHECK(velri_program_prepare(ctx, model, &conv_opts, &u2) == VELRI_RC_ERR_UNSUPPORTED &&
                  u2 == nullptr,
              "dense Llama explicitly rejects unimplemented conv scope");

        /* Store-only scopes reject compute/prefill-compute explicitly at parse time. */
        {
            const char *bad_store_only[] = {
                "{\"model\":{\"compute\":\"cpu:0\",\"hidden-layers\":{\"attention\":{"
                "\"kv-cache\":{\"prefill-compute\":\"vulkan:0\"}}}}}",
                "{\"model\":{\"compute\":\"cpu:0\",\"input-layer\":{\"compute\":\"cpu:0\"}}}",
            };
            for (size_t i = 0; i < sizeof(bad_store_only) / sizeof(bad_store_only[0]); ++i) {
                velri_program_options opts = dual_opts;
                opts.placement_json = bad_store_only[i];
                opts.placement_json_len = strlen(bad_store_only[i]);
                velri_program *bad_p = nullptr;
                CHECK(velri_program_prepare(ctx, model, &opts, &bad_p) == VELRI_RC_ERR_INVALID &&
                          bad_p == nullptr,
                      "store-only scope rejects compute/prefill-compute");
            }
        }

        /* Fully overridden parent compute (with store-local input-layer) keeps one unified plan. */
        {
            const char *overridden_compute =
                "{\"model\":{\"store\":\"ram:0\",\"compute\":\"cpu:0\","
                "\"prefill-compute\":\"vulkan:0\","
                "\"lm-head\":{\"compute\":\"cpu:0\"},"
                "\"hidden-layers\":{\"attention\":{\"compute\":\"cpu:0\"},"
                "\"dense-mlp\":{\"compute\":\"cpu:0\"}}}}";
            velri_program_options opts = dual_opts;
            opts.placement_json = overridden_compute;
            opts.placement_json_len = strlen(overridden_compute);
            velri_program *unified = nullptr;
            CHECK_RC(velri_program_prepare(ctx, model, &opts, &unified), "inactive compute scope");
            CHECK(!velri_program_has_distinct_prefill(unified),
                  "fully overridden parent compute + store-local input-layer keeps one plan");
            CHECK_RC(velri_program_destroy(unified), "destroy unified program");
        }
    }

    /* Prove 0 weight duplication AND 0 KV-cache duplication in memory report! */
    velri_program_mem_report ref_rep, dual_rep;
    CHECK_RC(velri_program_memory_report(ref_prog, &ref_rep), "ref mem report");
    CHECK_RC(velri_program_memory_report(dual_prog, &dual_rep), "dual mem report");
    check_f16_kv(ctx, model, ref_prog, vk_dev_id, ref_rep.devices[vk_dev_id].state_bytes);
    check_vulkan_default_options(ctx, model);
    check_dual_plan_w8a8(ctx);
    CHECK(!ref_rep.has_distinct_prefill_plan && dual_rep.has_distinct_prefill_plan,
          "mem report flags dual plan");
    CHECK(dual_rep.devices[vk_dev_id].weight_bytes == ref_rep.devices[vk_dev_id].weight_bytes &&
              dual_rep.devices[vk_dev_id].weight_bytes > 0U,
          "dual plan has ZERO weight duplication on vulkan:0");
    CHECK(dual_rep.devices[vk_dev_id].state_bytes == ref_rep.devices[vk_dev_id].state_bytes &&
              dual_rep.devices[vk_dev_id].state_bytes > 0U,
          "dual plan has ZERO KV-cache state duplication on vulkan:0");

    char insp[4096];
    CHECK(velri_program_inspect(dual_prog, insp, sizeof(insp)) > 0U &&
              strstr(insp, "mode=dual-plan (shared weights+state)") != nullptr,
          "dual inspect reports shared weights+state");

    velri_session *s_ref = nullptr, *s_dual = nullptr;
    CHECK_RC(velri_session_create(ref_prog, nullptr, &s_ref), "ref sess");
    CHECK_RC(velri_session_create(dual_prog, nullptr, &s_dual), "dual sess");

    const int32_t prompt[6] = {1, 9, 23, 41, 52, 7};
    velri_sampling_params greedy = {.temperature = 0.0f};
    velri_step_result r_ref, r_dual;

    /* Prefill 6 tokens (chunks 4 + 2 on prefill_slot -> Vulkan MLP!). */
    CHECK_RC(velri_session_step(s_ref, prompt, 6U, &greedy, nullptr, &r_ref), "ref prefill");
    CHECK_RC(velri_session_step(s_dual, prompt, 6U, &greedy, nullptr, &r_dual), "dual prefill");
    CHECK(r_ref.last_step_allocs == 0U && r_dual.last_step_allocs == 0U, "prefill 0 allocs");
    float pre_diff = max_abs_diff(r_ref.logits, r_dual.logits, 64U);
    CHECK(pre_diff < 1e-4f && r_ref.sampled_token == r_dual.sampled_token,
          "dual prefill matches unified Vulkan reference");

    /* Decode 4 tokens (on decode_slot -> CPU MLP reading shared Vulkan KV cache!). */
    int32_t tok = r_ref.sampled_token;
    float max_dec_diff = 0.0f;
    uint64_t ref_replays = 0U, dual_replays = 0U;
    for (int step = 0; step < 4; ++step) {
        CHECK_RC(velri_session_step(s_ref, &tok, 1U, &greedy, nullptr, &r_ref), "ref decode");
        CHECK_RC(velri_session_step(s_dual, &tok, 1U, &greedy, nullptr, &r_dual), "dual decode");
        CHECK(r_ref.last_step_allocs == 0U && r_dual.last_step_allocs == 0U, "decode 0 allocs");
        ref_replays += r_ref.last_step_graph_replays;
        dual_replays += r_dual.last_step_graph_replays;
        float d = max_abs_diff(r_ref.logits, r_dual.logits, 64U);
        if (d > max_dec_diff) max_dec_diff = d;
        CHECK(d < 1e-4f && r_ref.sampled_token == r_dual.sampled_token,
              "dual decode matches unified Vulkan reference");
        tok = r_ref.sampled_token;
    }
    CHECK(ref_replays >= 4U, "unified Vulkan decode replays persistent captured graph");
    CHECK(dual_replays >= 4U, "dual-plan Vulkan sub-batches also replay persistent captured graphs");

    /* Reset dual session and verify clean rerun. */
    CHECK_RC(velri_session_reset(s_dual), "dual reset");
    CHECK_RC(velri_session_step(s_dual, prompt, 6U, &greedy, nullptr, &r_dual), "dual rerun");
    CHECK(r_dual.kv_len == 6U && r_dual.last_step_allocs == 0U, "dual rerun clean");

    CHECK_RC(velri_session_destroy(s_dual), "destroy s_dual");
    CHECK_RC(velri_session_destroy(s_ref), "destroy s_ref");
    CHECK_RC(velri_program_destroy(dual_prog), "destroy dual_prog");
    CHECK_RC(velri_program_destroy(ref_prog), "destroy ref_prog");
    CHECK_RC(velri_model_destroy(model), "destroy model");
    CHECK_RC(velri_ctx_destroy(ctx), "destroy ctx");
    pool_destroy(&pool);
    printf("  [PASS] Dual-plan prefill-compute!=compute (pre_diff=%.2e, dec_diff=%.2e, "
           "vk_w=%zu B [1x], vk_kv=%zu B [1x], replays ref=%llu dual=%llu, 0 allocs).\n",
           pre_diff, max_dec_diff, dual_rep.devices[vk_dev_id].weight_bytes,
           dual_rep.devices[vk_dev_id].state_bytes, (unsigned long long)ref_replays,
           (unsigned long long)dual_replays);
}

static uint16_t rt_f32_to_f16(float x) {
    uint32_t u = 0U;
    memcpy(&u, &x, sizeof(u));
    uint32_t sign = (u >> 16U) & 0x8000U;
    int exp = (int)((u >> 23U) & 0xFFU) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFU;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00U);
    return (uint16_t)(sign | ((uint32_t)exp << 10U) | (mant >> 13U));
}

static uint16_t rt_f32_to_bf16(float x) {
    uint32_t u = 0U;
    memcpy(&u, &x, sizeof(u));
    return (uint16_t)((u + 0x7FFFU + ((u >> 16U) & 1U)) >> 16U);
}

static void test_synthetic_f16_bf16_and_prefill_chunk_override(void) {
    const char *only_cpu[] = {"cpu"};
    velri_ctx_options copts = {.backends = only_cpu, .num_backends = 1U};
    velri_ctx *ctx = nullptr;
    CHECK_RC(velri_ctx_create(&copts, &ctx), "f16/bf16 synthetic ctx");

    enum { VOCAB = 8, MAX_POS = 8, HIDDEN = 8, LAYERS = 1, HEADS = 1, FF = 8 };
    const velri_model_desc base_md = {
        .arch = VELRI_ARCH_LLAMA,
        .vocab_size = VOCAB,
        .max_position_embeddings = MAX_POS,
        .hidden_size = HIDDEN,
        .num_hidden_layers = LAYERS,
        .num_attention_heads = HEADS,
        .num_key_value_heads = HEADS,
        .head_dim = HIDDEN,
        .intermediate_size = FF,
        .norm_eps = 1e-5f,
        .hidden_act = VELRI_ACTIVATION_SILU,
        .tie_word_embeddings = true,
        .weight_type = VELRI_TYPE_F32,
        .rope_theta = 10000.0f,
        .rotary_dim = HIDDEN,
        .rope_mode = VELRI_ROTARY_HALF,
    };

    float emb_f32[VOCAB * HIDDEN];
    float mat_f32[HIDDEN * HIDDEN];
    float norm_f32[HIDDEN];
    for (int i = 0; i < VOCAB * HIDDEN; ++i) emb_f32[i] = 0.05f * (float)((i % 7) - 3);
    for (int i = 0; i < HIDDEN * HIDDEN; ++i) mat_f32[i] = 0.04f * (float)((i % 5) - 2);
    for (int i = 0; i < HIDDEN; ++i) norm_f32[i] = 1.0f;

    float ref_logits[VOCAB] = {0};
    size_t f32_weight_bytes = 0U;
    const int32_t ids[2] = {1, 3};
    const velri_sampling_params greedy = {.temperature = 0.0f};
    const velri_type types[3] = {VELRI_TYPE_F32, VELRI_TYPE_F16, VELRI_TYPE_BF16};

    for (int ti = 0; ti < 3; ++ti) {
        velri_model_desc md = base_md;
        md.weight_type = types[ti];
        velri_model *m = nullptr;
        CHECK_RC(velri_model_create_synthetic(ctx, &md, &m), "create synthetic f32/f16/bf16");

        uint16_t emb_16[VOCAB * HIDDEN];
        uint16_t mat_16[HIDDEN * HIDDEN];
        for (int i = 0; i < VOCAB * HIDDEN; ++i) {
            emb_16[i] = (ti == 1) ? rt_f32_to_f16(emb_f32[i]) : rt_f32_to_bf16(emb_f32[i]);
        }
        for (int i = 0; i < HIDDEN * HIDDEN; ++i) {
            mat_16[i] = (ti == 1) ? rt_f32_to_f16(mat_f32[i]) : rt_f32_to_bf16(mat_f32[i]);
        }

        const void *ep = (ti == 0) ? (const void *)emb_f32 : (const void *)emb_16;
        size_t eb = (ti == 0) ? sizeof(emb_f32) : sizeof(emb_16);
        const void *mp = (ti == 0) ? (const void *)mat_f32 : (const void *)mat_16;
        size_t mb = (ti == 0) ? sizeof(mat_f32) : sizeof(mat_16);

        CHECK_RC(velri_model_bind_weight(m, "model.embed_tokens.weight", ep, eb), "embed");
        /* Deliberately bind 1D norms as F32 even on synthetic F16/BF16 models! */
        CHECK_RC(velri_model_bind_weight(m, "model.layers.0.input_layernorm.weight", norm_f32,
                                         sizeof(norm_f32)),
                 "ln1");
        CHECK_RC(velri_model_bind_weight(m, "model.layers.0.post_attention_layernorm.weight",
                                         norm_f32, sizeof(norm_f32)),
                 "ln2");
        CHECK_RC(velri_model_bind_weight(m, "model.norm.weight", norm_f32, sizeof(norm_f32)),
                 "ln_f");
        const char *mats[] = {
            "model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.k_proj.weight",
            "model.layers.0.self_attn.v_proj.weight", "model.layers.0.self_attn.o_proj.weight",
            "model.layers.0.mlp.gate_proj.weight",    "model.layers.0.mlp.up_proj.weight",
            "model.layers.0.mlp.down_proj.weight",
        };
        for (size_t k = 0U; k < sizeof(mats) / sizeof(mats[0]); ++k) {
            CHECK_RC(velri_model_bind_weight(m, mats[k], mp, mb), mats[k]);
        }

        velri_program *p = nullptr;
        CHECK_RC(velri_program_prepare(ctx, m, nullptr, &p), "prepare synthetic f32/f16/bf16");
        velri_program_mem_report mr;
        CHECK_RC(velri_program_memory_report(p, &mr), "synthetic mem report");
        if (ti == 0) {
            f32_weight_bytes = mr.devices[0].weight_bytes;
        } else {
            CHECK(mr.devices[0].weight_bytes < f32_weight_bytes,
                  "native F16/BF16 weights must allocate strictly less memory than F32");
        }
        velri_session *s = nullptr;
        CHECK_RC(velri_session_create(p, nullptr, &s), "session synthetic f32/f16/bf16");
        velri_step_result res;
        CHECK_RC(velri_session_step(s, ids, 2U, &greedy, nullptr, &res), "step synthetic");
        if (ti == 0) {
            memcpy(ref_logits, res.logits, sizeof(ref_logits));
        } else {
            float diff = max_abs_diff(ref_logits, res.logits, VOCAB);
            CHECK(diff < 5e-2f, "synthetic F16/BF16 logits match F32 reference");
        }
        CHECK_RC(velri_session_destroy(s), "destroy synthetic s");
        CHECK_RC(velri_program_destroy(p), "destroy synthetic p");
        CHECK_RC(velri_model_destroy(m), "destroy synthetic m");
    }
    CHECK_RC(velri_ctx_destroy(ctx), "destroy synthetic ctx");

    /* Verify native F16 & BF16 weights on Vulkan (2x smaller VRAM + matching logits) and RoPE scaling. */
    velri_ctx *probe_ctx = nullptr;
    CHECK_RC(velri_ctx_create(nullptr, &probe_ctx), "probe ctx");
    bool has_vk = false;
    uint32_t vk_dev_idx = 0U;
    for (uint32_t d = 0U; d < velri_ctx_device_count(probe_ctx); ++d) {
        velri_device_info di;
        if (velri_ctx_device_info(probe_ctx, d, &di) == VELRI_RC_OK &&
            strcmp(di.backend_name, "vulkan") == 0) {
            has_vk = true;
            vk_dev_idx = d;
            break;
        }
    }
    if (has_vk) {
        enum { BIG_V = 64, BIG_D = 64, BIG_FF = 128 };
        velri_model_desc bmd = base_md;
        bmd.vocab_size = BIG_V;
        bmd.max_position_embeddings = 32U;
        bmd.hidden_size = BIG_D;
        bmd.num_attention_heads = 4U;
        bmd.num_key_value_heads = 2U;
        bmd.head_dim = 16U;
        bmd.rotary_dim = 16U;
        bmd.intermediate_size = BIG_FF;
        bmd.tie_word_embeddings = false;
        bmd.rope_scaling_type = VELRI_ROPE_SCALING_LLAMA3;
        bmd.rope_scaling_factor = 8.0f;
        bmd.rope_low_freq_factor = 1.0f;
        bmd.rope_high_freq_factor = 4.0f;
        bmd.rope_original_max_pos = 8192U;

        float *b_emb = (float *)malloc(BIG_V * BIG_D * sizeof(float));
        float *b_qkvo = (float *)malloc(BIG_D * BIG_D * sizeof(float));
        float *b_kv = (float *)malloc((BIG_D / 2U) * BIG_D * sizeof(float));
        float *b_ff_u = (float *)malloc(BIG_FF * BIG_D * sizeof(float));
        float *b_ff_d = (float *)malloc(BIG_D * BIG_FF * sizeof(float));
        float b_norm[BIG_D];
        CHECK(b_emb && b_qkvo && b_kv && b_ff_u && b_ff_d, "alloc big synth");
        for (size_t i = 0; i < BIG_V * BIG_D; ++i) b_emb[i] = 0.04f * sinf((float)i * 0.23f);
        for (size_t i = 0; i < BIG_D * BIG_D; ++i) b_qkvo[i] = 0.03f * cosf((float)i * 0.17f);
        for (size_t i = 0; i < (BIG_D / 2U) * BIG_D; ++i) b_kv[i] = 0.03f * sinf((float)i * 0.19f);
        for (size_t i = 0; i < BIG_FF * BIG_D; ++i) {
            b_ff_u[i] = 0.02f * sinf((float)i * 0.11f);
            b_ff_d[i] = 0.02f * cosf((float)i * 0.13f);
        }
        for (size_t i = 0; i < BIG_D; ++i) b_norm[i] = 1.0f;

        uint16_t *b_emb16 = (uint16_t *)malloc(BIG_V * BIG_D * sizeof(uint16_t));
        uint16_t *b_qkvo16 = (uint16_t *)malloc(BIG_D * BIG_D * sizeof(uint16_t));
        uint16_t *b_kv16 = (uint16_t *)malloc((BIG_D / 2U) * BIG_D * sizeof(uint16_t));
        uint16_t *b_ff_u16 = (uint16_t *)malloc(BIG_FF * BIG_D * sizeof(uint16_t));
        uint16_t *b_ff_d16 = (uint16_t *)malloc(BIG_D * BIG_FF * sizeof(uint16_t));
        CHECK(b_emb16 && b_qkvo16 && b_kv16 && b_ff_u16 && b_ff_d16, "alloc big16");

        const char *vk_json = "{\"model\":{\"store\":\"vram:0\",\"compute\":\"vulkan:0\"}}";
        const char *cpu_json = "{\"model\":{\"store\":\"ram:0\",\"compute\":\"cpu:0\"}}";
        float vk_ref_logits[BIG_V] = {0};
        size_t vk_f32_wbytes = 0U;
        const int32_t b_ids[5] = {1, 5, 9, 13, 17};

        for (int ti = 0; ti < 3; ++ti) {
            velri_model_desc md = bmd;
            md.weight_type = types[ti];
            velri_model *m = nullptr;
            CHECK_RC(velri_model_create_synthetic(probe_ctx, &md, &m), "big synth");
            if (ti > 0) {
                for (size_t i = 0; i < BIG_V * BIG_D; ++i)
                    b_emb16[i] = (ti == 1) ? rt_f32_to_f16(b_emb[i]) : rt_f32_to_bf16(b_emb[i]);
                for (size_t i = 0; i < BIG_D * BIG_D; ++i)
                    b_qkvo16[i] = (ti == 1) ? rt_f32_to_f16(b_qkvo[i]) : rt_f32_to_bf16(b_qkvo[i]);
                for (size_t i = 0; i < (BIG_D / 2U) * BIG_D; ++i)
                    b_kv16[i] = (ti == 1) ? rt_f32_to_f16(b_kv[i]) : rt_f32_to_bf16(b_kv[i]);
                for (size_t i = 0; i < BIG_FF * BIG_D; ++i) {
                    b_ff_u16[i] = (ti == 1) ? rt_f32_to_f16(b_ff_u[i]) : rt_f32_to_bf16(b_ff_u[i]);
                    b_ff_d16[i] = (ti == 1) ? rt_f32_to_f16(b_ff_d[i]) : rt_f32_to_bf16(b_ff_d[i]);
                }
            }
            size_t esz = (ti == 0) ? sizeof(float) : sizeof(uint16_t);
            CHECK_RC(velri_model_bind_weight(m, "model.embed_tokens.weight",
                                             ti == 0 ? (const void *)b_emb : b_emb16,
                                             BIG_V * BIG_D * esz), "emb");
            CHECK_RC(velri_model_bind_weight(m, "lm_head.weight",
                                             ti == 0 ? (const void *)b_emb : b_emb16,
                                             BIG_V * BIG_D * esz), "lmh");
            CHECK_RC(velri_model_bind_weight(m, "model.layers.0.input_layernorm.weight",
                                             b_norm, sizeof(b_norm)), "ln1");
            CHECK_RC(velri_model_bind_weight(m, "model.layers.0.post_attention_layernorm.weight",
                                             b_norm, sizeof(b_norm)), "ln2");
            CHECK_RC(velri_model_bind_weight(m, "model.norm.weight", b_norm, sizeof(b_norm)), "lnf");
            CHECK_RC(velri_model_bind_weight(m, "model.layers.0.self_attn.q_proj.weight",
                                             ti == 0 ? (const void *)b_qkvo : b_qkvo16,
                                             BIG_D * BIG_D * esz), "q");
            CHECK_RC(velri_model_bind_weight(m, "model.layers.0.self_attn.k_proj.weight",
                                             ti == 0 ? (const void *)b_kv : b_kv16,
                                             (BIG_D / 2U) * BIG_D * esz), "k");
            CHECK_RC(velri_model_bind_weight(m, "model.layers.0.self_attn.v_proj.weight",
                                             ti == 0 ? (const void *)b_kv : b_kv16,
                                             (BIG_D / 2U) * BIG_D * esz), "v");
            CHECK_RC(velri_model_bind_weight(m, "model.layers.0.self_attn.o_proj.weight",
                                             ti == 0 ? (const void *)b_qkvo : b_qkvo16,
                                             BIG_D * BIG_D * esz), "o");
            CHECK_RC(velri_model_bind_weight(m, "model.layers.0.mlp.gate_proj.weight",
                                             ti == 0 ? (const void *)b_ff_u : b_ff_u16,
                                             BIG_FF * BIG_D * esz), "gate");
            CHECK_RC(velri_model_bind_weight(m, "model.layers.0.mlp.up_proj.weight",
                                             ti == 0 ? (const void *)b_ff_u : b_ff_u16,
                                             BIG_FF * BIG_D * esz), "up");
            CHECK_RC(velri_model_bind_weight(m, "model.layers.0.mlp.down_proj.weight",
                                             ti == 0 ? (const void *)b_ff_d : b_ff_d16,
                                             BIG_D * BIG_FF * esz), "down");

            velri_program_options vk_opts = {
                .placement_json = vk_json, .placement_json_len = strlen(vk_json),
                .max_ctx = 32U, .prefill_chunk_size = 8U,
            };
            velri_program *vp = nullptr;
            CHECK_RC(velri_program_prepare(probe_ctx, m, &vk_opts, &vp), "vk big synth prep");
            velri_program_mem_report vmr;
            CHECK_RC(velri_program_memory_report(vp, &vmr), "vk big synth mr");
            if (ti == 0) {
                vk_f32_wbytes = vmr.devices[vk_dev_idx].weight_bytes;
            } else {
                CHECK(vmr.devices[vk_dev_idx].weight_bytes * 10U < vk_f32_wbytes * 6U,
                      "Vulkan native F16/BF16 weights must use < 60% of F32 VRAM");
            }
            velri_session *vs = nullptr;
            CHECK_RC(velri_session_create(vp, nullptr, &vs), "vk big synth sess");
            velri_step_result vres;
            CHECK_RC(velri_session_step(vs, b_ids, 5U, &greedy, nullptr, &vres), "vk prefill");
            int32_t next_id = 3;
            CHECK_RC(velri_session_step(vs, &next_id, 1U, &greedy, nullptr, &vres), "vk decode");
            if (ti == 0) {
                memcpy(vk_ref_logits, vres.logits, sizeof(vk_ref_logits));
            } else {
                float vdiff = max_abs_diff(vk_ref_logits, vres.logits, BIG_V);
                CHECK(vdiff < 3e-2f, "Vulkan native F16/BF16 logits match F32 reference");
                /* Cross-check CPU vs Vulkan parity on native F16/BF16 + Llama-3 RoPE scaling! */
                velri_program_options cpu_opts = {
                    .placement_json = cpu_json, .placement_json_len = strlen(cpu_json),
                    .max_ctx = 32U, .prefill_chunk_size = 8U,
                };
                velri_program *cp = nullptr;
                velri_session *cs = nullptr;
                CHECK_RC(velri_program_prepare(probe_ctx, m, &cpu_opts, &cp), "cpu big synth prep");
                CHECK_RC(velri_session_create(cp, nullptr, &cs), "cpu big synth sess");
                velri_step_result cres;
                CHECK_RC(velri_session_step(cs, b_ids, 5U, &greedy, nullptr, &cres), "cpu prefill");
                CHECK_RC(velri_session_step(cs, &next_id, 1U, &greedy, nullptr, &cres), "cpu decode");
                CHECK(max_abs_diff(vres.logits, cres.logits, BIG_V) < 5e-3f,
                      "CPU and Vulkan native F16/BF16 + Llama3 RoPE match");
                CHECK_RC(velri_session_destroy(cs), "destroy cs");
                CHECK_RC(velri_program_destroy(cp), "destroy cp");
            }
            CHECK_RC(velri_session_destroy(vs), "destroy vs");
            CHECK_RC(velri_program_destroy(vp), "destroy vp");
            CHECK_RC(velri_model_destroy(m), "destroy big m");
        }
        free(b_emb); free(b_qkvo); free(b_kv); free(b_ff_u); free(b_ff_d);
        free(b_emb16); free(b_qkvo16); free(b_kv16); free(b_ff_u16); free(b_ff_d16);
    }
    CHECK_RC(velri_ctx_destroy(probe_ctx), "destroy probe ctx");

    /* Verify per-scope `prefill-compute` backend honors `backends.<name>.prefill-chunk-size`. */
    velri_ctx *all_ctx = nullptr;
    const char *chunk_cfg =
        "{"
        "  \"model\": {"
        "    \"store\": \"ram:0\","
        "    \"compute\": \"cpu:0\","
        "    \"hidden-layers\": {"
        "      \"dense-mlp\": { \"prefill-compute\": \"vulkan:0\" }"
        "    }"
        "  },"
        "  \"backends\": {"
        "    \"vulkan\": { \"prefill-chunk-size\": 5 }"
        "  }"
        "}";
    if (has_vk) {
        char cerr[256] = {0};
        CHECK_RC(velri_ctx_create_from_json(nullptr, chunk_cfg, strlen(chunk_cfg), &all_ctx, cerr,
                                            sizeof(cerr)),
                 "ctx from chunk_cfg");
        velri_model *m = nullptr;
        CHECK_RC(velri_model_create_synthetic(all_ctx, &base_md, &m), "chunk model");
        CHECK_RC(velri_model_bind_weight(m, "model.embed_tokens.weight", emb_f32, sizeof(emb_f32)),
                 "embed");
        CHECK_RC(velri_model_bind_weight(m, "model.layers.0.input_layernorm.weight", norm_f32,
                                         sizeof(norm_f32)),
                 "ln1");
        CHECK_RC(velri_model_bind_weight(m, "model.layers.0.post_attention_layernorm.weight",
                                         norm_f32, sizeof(norm_f32)),
                 "ln2");
        CHECK_RC(velri_model_bind_weight(m, "model.norm.weight", norm_f32, sizeof(norm_f32)),
                 "ln_f");
        const char *mats[] = {
            "model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.k_proj.weight",
            "model.layers.0.self_attn.v_proj.weight", "model.layers.0.self_attn.o_proj.weight",
            "model.layers.0.mlp.gate_proj.weight",    "model.layers.0.mlp.up_proj.weight",
            "model.layers.0.mlp.down_proj.weight",
        };
        for (size_t k = 0U; k < sizeof(mats) / sizeof(mats[0]); ++k) {
            CHECK_RC(velri_model_bind_weight(m, mats[k], mat_f32, sizeof(mat_f32)), mats[k]);
        }
        velri_program_options popts = {
            .placement_json = chunk_cfg,
            .placement_json_len = strlen(chunk_cfg),
        };
        velri_program *p = nullptr;
        CHECK_RC(velri_program_prepare(all_ctx, m, &popts, &p), "prepare chunk override");
        velri_program_mem_report mr;
        CHECK_RC(velri_program_memory_report(p, &mr), "chunk mem report");
        CHECK(mr.prefill_chunk_size == 5U,
              "per-scope prefill-compute backend honors backends.vulkan.prefill-chunk-size");
        CHECK_RC(velri_program_destroy(p), "destroy chunk prog");
        CHECK_RC(velri_model_destroy(m), "destroy chunk model");
        CHECK_RC(velri_ctx_destroy(all_ctx), "destroy chunk ctx");
    }
    printf("  [PASS] Synthetic F16/BF16 models & per-scope prefill-chunk-size override.\n");
}

static void test_wave1_prefill_dryrun_and_config_strictness(void) {
    /* 1) Config strictness: renamed context.max-seq-len -> context.prefill-chunk-size. */
    {
        char err[256] = {0};
        velri_config *bad_cfg = nullptr;
        const char *old_key = "{\"context\":{\"max-seq-len\":128}}";
        CHECK(velri_config_parse(old_key, strlen(old_key), &bad_cfg, err, sizeof(err)) ==
                      VELRI_RC_ERR_INVALID &&
                  bad_cfg == nullptr && strstr(err, "prefill-chunk-size") != nullptr,
              "context.max-seq-len rejected with rename hint");

        const char *good_cfg_json =
            "{\"model\":{\"path\":\"m.vtq\",\"store\":\"ram:0\",\"compute\":\"cpu:0\","
            "\"hidden-layers\":{\"32-47\":{\"dense-mlp\":{\"store\":\"ram:0\"}}}},"
            "\"context\":{\"size\":32,\"prefill-chunk-size\":2},"
            "\"server\":{\"host\":\"127.0.0.1\",\"port\":8123,\"max-concurrent-requests\":2}}";
        velri_config *vcfg = nullptr;
        err[0] = '\0';
        CHECK_RC(velri_config_parse(good_cfg_json, strlen(good_cfg_json), &vcfg, err, sizeof(err)),
                 "parse valid vcfg once");
        velri_server_config sc;
        CHECK_RC(velri_config_get_server(vcfg, &sc), "get server cfg from vcfg");
        CHECK(sc.port == 8123U && sc.max_concurrent_requests == 2U &&
                  strcmp(sc.model_path, "m.vtq") == 0,
              "single-parsed vcfg server fields match");

        const char *only_cpu[] = {"cpu"};
        velri_ctx_options copts = {.backends = only_cpu, .num_backends = 1U};
        velri_ctx *ctx = nullptr;
        CHECK_RC(velri_ctx_create_from_config(&copts, vcfg, &ctx, err, sizeof(err)),
                 "create ctx from vcfg");

        enum { V = 16, D = 16, H = 2, KV = 2, FF = 32 };
        velri_model_desc md = {
            .arch = VELRI_ARCH_LLAMA,
            .vocab_size = V,
            .max_position_embeddings = 32U,
            .hidden_size = D,
            .num_hidden_layers = 2U,
            .num_attention_heads = H,
            .num_key_value_heads = KV,
            .head_dim = D / H,
            .intermediate_size = FF,
            .norm_eps = 1e-5f,
            .hidden_act = VELRI_ACTIVATION_SILU,
            .tie_word_embeddings = true,
            .weight_type = VELRI_TYPE_F32,
            .rope_theta = 10000.0f,
        };
        velri_model *model = nullptr;
        CHECK_RC(velri_model_create_synthetic(ctx, &md, &model), "create wave1 model");
        float emb[V * D], norm[D], qkvo[D * D], fup[FF * D], fdn[D * FF];
        for (size_t i = 0; i < V * D; ++i) emb[i] = 0.05f * sinf((float)i * 0.31f);
        for (size_t i = 0; i < D; ++i) norm[i] = 1.0f;
        for (size_t i = 0; i < D * D; ++i) qkvo[i] = 0.03f * cosf((float)i * 0.17f);
        for (size_t i = 0; i < FF * D; ++i) {
            fup[i] = 0.02f * sinf((float)i * 0.13f);
            fdn[i] = 0.02f * cosf((float)i * 0.19f);
        }
        CHECK_RC(velri_model_bind_weight(model, "model.embed_tokens.weight", emb, sizeof(emb)), "emb");
        CHECK_RC(velri_model_bind_weight(model, "model.norm.weight", norm, sizeof(norm)), "norm");
        for (uint32_t l = 0; l < 2U; ++l) {
            char nm[128];
            snprintf(nm, sizeof(nm), "model.layers.%u.input_layernorm.weight", l);
            CHECK_RC(velri_model_bind_weight(model, nm, norm, sizeof(norm)), nm);
            snprintf(nm, sizeof(nm), "model.layers.%u.post_attention_layernorm.weight", l);
            CHECK_RC(velri_model_bind_weight(model, nm, norm, sizeof(norm)), nm);
            const char *sq[] = {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                                "self_attn.o_proj"};
            for (size_t k = 0; k < 4U; ++k) {
                snprintf(nm, sizeof(nm), "model.layers.%u.%s.weight", l, sq[k]);
                CHECK_RC(velri_model_bind_weight(model, nm, qkvo, sizeof(qkvo)), nm);
            }
            snprintf(nm, sizeof(nm), "model.layers.%u.mlp.gate_proj.weight", l);
            CHECK_RC(velri_model_bind_weight(model, nm, fup, sizeof(fup)), nm);
            snprintf(nm, sizeof(nm), "model.layers.%u.mlp.up_proj.weight", l);
            CHECK_RC(velri_model_bind_weight(model, nm, fup, sizeof(fup)), nm);
            snprintf(nm, sizeof(nm), "model.layers.%u.mlp.down_proj.weight", l);
            CHECK_RC(velri_model_bind_weight(model, nm, fdn, sizeof(fdn)), nm);
        }

        /* 2) Dry-run prepare: exact memory report + structured out_of_range_selectors + session guard. */
        velri_program_options dry_opts = {.dry_run = true, .config = vcfg};
        velri_program *dry_prog = nullptr;
        CHECK_RC(velri_program_prepare(ctx, model, &dry_opts, &dry_prog), "dry_run prepare");
        velri_program_mem_report dry_mr;
        CHECK_RC(velri_program_memory_report(dry_prog, &dry_mr), "dry_run mem report");
        CHECK(dry_mr.prefill_chunk_size == 2U && dry_mr.max_ctx == 32U,
              "dry_run honors context.prefill-chunk-size from vcfg");
        CHECK(dry_mr.num_out_of_range_selectors == 1U &&
                  strcmp(dry_mr.out_of_range_selectors[0].raw_key, "32-47") == 0 &&
                  dry_mr.out_of_range_selectors[0].max_layer == 47U,
              "dry_run populates structured out_of_range_selectors");
        velri_session *bad_sess = nullptr;
        CHECK(velri_session_create(dry_prog, nullptr, &bad_sess) == VELRI_RC_ERR_INVALID &&
                  bad_sess == nullptr,
              "dry_run program rejects velri_session_create");

        /* 3) Live prepare from the exact same vcfg matches dry-run memory report byte-for-byte. */
        velri_program_options live_opts = {.config = vcfg};
        velri_program *live_prog = nullptr;
        CHECK_RC(velri_program_prepare(ctx, model, &live_opts, &live_prog), "live prepare from vcfg");
        velri_program_mem_report live_mr;
        CHECK_RC(velri_program_memory_report(live_prog, &live_mr), "live mem report");
        CHECK(dry_mr.total_physical_bytes == live_mr.total_physical_bytes &&
                  dry_mr.decode_active_weight_bytes == live_mr.decode_active_weight_bytes &&
                  dry_mr.devices[0].weight_bytes == live_mr.devices[0].weight_bytes &&
                  dry_mr.devices[0].state_bytes == live_mr.devices[0].state_bytes &&
                  dry_mr.devices[0].scratch_packed_bytes == live_mr.devices[0].scratch_packed_bytes,
              "dry_run memory report matches live prepare byte-for-byte");

        /* 4) Multi-chunk prefill with skip_outputs is BIT-IDENTICAL to explicit per-chunk steps! */
        velri_session *s_bulk = nullptr, *s_step = nullptr;
        CHECK_RC(velri_session_create(live_prog, nullptr, &s_bulk), "s_bulk");
        CHECK_RC(velri_session_create(live_prog, nullptr, &s_step), "s_step");
        const int32_t prompt[7] = {1, 3, 5, 7, 2, 4, 6};
        velri_step_result r_bulk, r_step;
        /* Single call splits into chunks [2, 2, 2, 1] with skip_outputs={true, true, true, false}. */
        CHECK_RC(velri_session_step(s_bulk, prompt, 7U, nullptr, nullptr, &r_bulk), "bulk 7 tok");
        /* Explicit 2-token calls run chunks [2, 2, 2, 1] with skip_outputs=false on every chunk. */
        CHECK_RC(velri_session_step(s_step, prompt + 0, 2U, nullptr, nullptr, &r_step), "chunk 0");
        CHECK_RC(velri_session_step(s_step, prompt + 2, 2U, nullptr, nullptr, &r_step), "chunk 1");
        CHECK_RC(velri_session_step(s_step, prompt + 4, 2U, nullptr, nullptr, &r_step), "chunk 2");
        CHECK_RC(velri_session_step(s_step, prompt + 6, 1U, nullptr, nullptr, &r_step), "chunk 3");
        CHECK(r_bulk.kv_len == 7U && r_step.kv_len == 7U, "multi-chunk kv_len == 7");
        CHECK(memcmp(r_bulk.logits, r_step.logits, (size_t)V * sizeof(float)) == 0,
              "skip_outputs intermediate prefill produces BIT-IDENTICAL final logits");
        /* Follow-up decode token also matches bit-for-bit (proves KV state is identical). */
        const int32_t next_tok = 9;
        CHECK_RC(velri_session_step(s_bulk, &next_tok, 1U, nullptr, nullptr, &r_bulk), "bulk dec");
        CHECK_RC(velri_session_step(s_step, &next_tok, 1U, nullptr, nullptr, &r_step), "step dec");
        CHECK(memcmp(r_bulk.logits, r_step.logits, (size_t)V * sizeof(float)) == 0,
              "post-skip_outputs decode token is BIT-IDENTICAL");

        /* 5) Unsupported features, disallowed disk scopes & unimplemented scopes hard-fail. */
        const char *unsupported_cfgs[] = {
            "{\"model\":{\"store\":\"disk\",\"compute\":\"cpu:0\"}}",
            "{\"model\":{\"hidden-layers\":{\"attention\":{\"kv-cache\":{\"store\":\"disk\"}}}}}",
            "{\"model\":{\"hidden-layers\":{\"attention\":{\"indexer\":{\"keys\":{\"store\":\"disk\"}}}}}}",
            "{\"model\":{\"hidden-layers\":{\"gdn\":{\"store\":\"disk\"}}}}",
            "{\"model\":{\"hidden-layers\":{\"conv\":{\"store\":\"ram:0\"}}}}",
            "{\"model\":{\"hidden-layers\":{\"moe\":{\"routed-experts\":{\"store\":\"disk\"}}}}}",
            "{\"model\":{},\"kv-quantization\":{\"k-bits\":8,\"v-bits\":5}}",
        };
        for (size_t i = 0U; i < sizeof(unsupported_cfgs) / sizeof(unsupported_cfgs[0]); ++i) {
            velri_program_options uopts = {
                .placement_json = unsupported_cfgs[i],
                .placement_json_len = strlen(unsupported_cfgs[i]),
            };
            velri_program *up = nullptr;
            CHECK(velri_program_prepare(ctx, model, &uopts, &up) == VELRI_RC_ERR_UNSUPPORTED &&
                      up == nullptr,
                  "unimplemented config feature/scope rejected with VELRI_RC_ERR_UNSUPPORTED");
        }
        {
            const char *bad_attn = "{\"model\":{},\"attention-mechanism\":\"flash-attention\"}";
            velri_program_options bopts = {
                .placement_json = bad_attn,
                .placement_json_len = strlen(bad_attn),
            };
            velri_program *bp = nullptr;
            CHECK(velri_program_prepare(ctx, model, &bopts, &bp) == VELRI_RC_ERR_INVALID &&
                      bp == nullptr,
                  "removed attention-mechanism value 'flash-attention' rejected as invalid");
        }

        /* 6) chat-template config is accepted by prepare and exposed via velri_config_get_server. */
        {
            const char *ct_json =
                "{\"model\":{},\"chat-template\":{\"name\":\"chatml\","
                "\"kwargs\":{\"enable_thinking\":false}}}";
            velri_config *ct_cfg = nullptr;
            char cerr[256] = {0};
            CHECK_RC(velri_config_parse(ct_json, strlen(ct_json), &ct_cfg, cerr, sizeof(cerr)),
                     "parse chat-template cfg");
            velri_server_config csc;
            CHECK_RC(velri_config_get_server(ct_cfg, &csc), "get server cfg with chat-template");
            CHECK(strcmp(csc.chat_template, "chatml") == 0 && !csc.enable_thinking,
                  "chat-template name and enable_thinking exposed");
            velri_program_options cpopts = {.config = ct_cfg, .dry_run = true};
            velri_program *ct_prog = nullptr;
            CHECK_RC(velri_program_prepare(ctx, model, &cpopts, &ct_prog),
                     "program_prepare accepts chat-template config");
            velri_program_mem_report bmr;
            velri_batch_options bopts = {.max_batch_seqs = 4U, .kv_block_size = 4U};
            CHECK_RC(velri_program_batch_memory_report(ct_prog, &bopts, &bmr),
                     "dry-run batch memory report succeeds");
            CHECK(bmr.total_physical_bytes > 0U, "dry-run batch memory report non-zero");
            CHECK_RC(velri_program_destroy(ct_prog), "destroy ct_prog");
            velri_config_destroy(ct_cfg);
        }

        CHECK_RC(velri_session_destroy(s_bulk), "destroy s_bulk");
        CHECK_RC(velri_session_destroy(s_step), "destroy s_step");
        CHECK_RC(velri_program_destroy(live_prog), "destroy live_prog");
        CHECK_RC(velri_program_destroy(dry_prog), "destroy dry_prog");
        CHECK_RC(velri_model_destroy(model), "destroy wave1 model");
        CHECK_RC(velri_ctx_destroy(ctx), "destroy wave1 ctx");
        velri_config_destroy(vcfg);
    }
    printf("  [PASS] Wave 1: multi-chunk skip_outputs parity, dry-run inspect, single-parse config & strictness.\n");
}

static void test_wave7_prefix_rewind_and_paged_batching(void) {
    /* 1. Session prefix rewind & sliding-window wrap safety. */
    {
        const char *only_cpu[] = {"cpu"};
        velri_ctx_options copts = {.backends = only_cpu, .num_backends = 1U};
        velri_ctx *ctx = nullptr;
        CHECK_RC(velri_ctx_create(&copts, &ctx), "w7 cpu ctx");

        enum { V = 16, CTX = 256, D = 32, L = 1, H = 4, KVH = 2, HD = 8, FF = 64 };
        velri_model_desc md = {
            .arch = VELRI_ARCH_LLAMA,
            .vocab_size = V,
            .max_position_embeddings = CTX,
            .hidden_size = D,
            .num_hidden_layers = L,
            .num_attention_heads = H,
            .num_key_value_heads = KVH,
            .head_dim = HD,
            .intermediate_size = FF,
            .norm_eps = 1e-5f,
            .hidden_act = VELRI_ACTIVATION_SILU,
            .tie_word_embeddings = true,
            .weight_type = VELRI_TYPE_F32,
            .rope_theta = 10000.0f,
            .rotary_dim = HD,
            .rope_mode = VELRI_ROTARY_HALF,
        };
        velri_model *m_full = nullptr;
        CHECK_RC(velri_model_create_synthetic(ctx, &md, &m_full), "w7 llama full");
        md.sliding_window = 128U;
        velri_model *m_sw = nullptr;
        CHECK_RC(velri_model_create_synthetic(ctx, &md, &m_sw), "w7 llama sw");

        struct {
            const char *name;
            size_t n;
            float bias;
        } specs[] = {
            {"model.embed_tokens.weight", (size_t)V * D, 0.0f},
            {"model.layers.0.input_layernorm.weight", D, 1.0f},
            {"model.layers.0.self_attn.q_proj.weight", (size_t)H * HD * D, 0.0f},
            {"model.layers.0.self_attn.k_proj.weight", (size_t)KVH * HD * D, 0.0f},
            {"model.layers.0.self_attn.v_proj.weight", (size_t)KVH * HD * D, 0.0f},
            {"model.layers.0.self_attn.o_proj.weight", (size_t)D * H * HD, 0.0f},
            {"model.layers.0.post_attention_layernorm.weight", D, 1.0f},
            {"model.layers.0.mlp.gate_proj.weight", (size_t)FF * D, 0.0f},
            {"model.layers.0.mlp.up_proj.weight", (size_t)FF * D, 0.0f},
            {"model.layers.0.mlp.down_proj.weight", (size_t)D * FF, 0.0f},
            {"model.norm.weight", D, 1.0f},
        };
        float *wbufs[16] = {nullptr};
        for (size_t i = 0U; i < sizeof(specs) / sizeof(specs[0]); ++i) {
            wbufs[i] = (float *)malloc(specs[i].n * sizeof(float));
            CHECK(wbufs[i] != nullptr, "w7 alloc w");
            uint32_t s = 700U + (uint32_t)i * 31U;
            for (size_t k = 0U; k < specs[i].n; ++k) {
                s = s * 1664525U + 1013904223U;
                wbufs[i][k] =
                    specs[i].bias + ((float)((int32_t)(s >> 16U) - 32768) / 32768.0f) * 0.08f;
            }
            CHECK_RC(velri_model_bind_weight(m_full, specs[i].name, wbufs[i],
                                             specs[i].n * sizeof(float)),
                     specs[i].name);
            CHECK_RC(velri_model_bind_weight(m_sw, specs[i].name, wbufs[i],
                                             specs[i].n * sizeof(float)),
                     specs[i].name);
        }

        velri_program_options popts = {.max_ctx = CTX, .prefill_chunk_size = 64U};
        velri_program *p_full = nullptr, *p_sw = nullptr;
        CHECK_RC(velri_program_prepare(ctx, m_full, &popts, &p_full), "prep full");
        CHECK_RC(velri_program_prepare(ctx, m_sw, &popts, &p_sw), "prep sw");

        velri_session *s_ref = nullptr, *s_rw = nullptr, *s_sw = nullptr;
        CHECK_RC(velri_session_create(p_full, nullptr, &s_ref), "sess ref");
        CHECK_RC(velri_session_create(p_full, nullptr, &s_rw), "sess rw");
        CHECK_RC(velri_session_create(p_sw, nullptr, &s_sw), "sess sw");

        const int32_t p1[8] = {1, 2, 3, 4, 5, 6, 7, 8};
        const int32_t p2[9] = {1, 2, 3, 4, 5, 9, 10, 11, 12};
        velri_step_result r1, r2;
        CHECK_RC(velri_session_step(s_rw, p1, 8U, nullptr, nullptr, &r1), "rw turn1");
        CHECK(velri_session_common_prefix(s_rw, p2, 9U) == 5U, "common prefix == 5");
        CHECK_RC(velri_session_rewind_to(s_rw, 5U), "rewind to 5");
        CHECK(velri_session_kv_len(s_rw) == 5U, "kv_len == 5 after rewind");
        CHECK_RC(velri_session_step(s_rw, p2 + 5, 4U, nullptr, nullptr, &r1), "rw delta");
        CHECK_RC(velri_session_step(s_ref, p2, 9U, nullptr, nullptr, &r2), "ref full");
        for (uint32_t i = 0U; i < V; ++i) {
            CHECK(fabsf(r1.logits[i] - r2.logits[i]) < 1e-5f, "rewind logits match fresh prefill");
        }

        velri_session *fresh = nullptr;
        CHECK_RC(velri_session_create(p_sw, nullptr, &fresh), "fresh sliding session");
        int32_t tokens[194];
        for (uint32_t i = 0; i < 194U; ++i) tokens[i] = (int32_t)(i % V);
        const uint32_t lengths[] = {150U, 192U, 193U};
        for (size_t i = 0; i < 3U; ++i) {
            CHECK_RC(velri_session_reset(s_sw), "reset sliding");
            CHECK_RC(velri_session_reset(fresh), "reset reference");
            CHECK_RC(velri_session_step(s_sw, tokens, lengths[i], nullptr, nullptr, &r1), "fill ring");
            const uint32_t keep = lengths[i] <= 192U ? 140U : 0U;
            CHECK(velri_session_common_prefix(s_sw, tokens, 140U) == keep, "ring prefix");
            CHECK_RC(velri_session_rewind_to(s_sw, 140U), "ring rewind");
            CHECK(velri_session_kv_len(s_sw) == keep, "physical ring wrap");
            CHECK_RC(velri_session_step(s_sw, tokens + keep, 145U - keep, nullptr, nullptr, &r1), "resume");
            CHECK_RC(velri_session_step(fresh, tokens, 145U, nullptr, nullptr, &r2), "fresh prefix");
            for (uint32_t j = 0; j < V; ++j) {
                CHECK(fabsf(r1.logits[j] - r2.logits[j]) < 1e-5f, "ring logits match fresh");
            }
        }
        CHECK_RC(velri_session_destroy(fresh), "destroy fresh");

        CHECK_RC(velri_session_destroy(s_sw), "destroy s_sw");
        CHECK_RC(velri_session_destroy(s_rw), "destroy s_rw");
        CHECK_RC(velri_session_destroy(s_ref), "destroy s_ref");
        CHECK_RC(velri_program_destroy(p_sw), "destroy p_sw");
        CHECK_RC(velri_program_destroy(p_full), "destroy p_full");
        CHECK_RC(velri_model_destroy(m_sw), "destroy m_sw");
        CHECK_RC(velri_model_destroy(m_full), "destroy m_full");
        CHECK_RC(velri_ctx_destroy(ctx), "destroy w7 ctx");
        for (size_t i = 0U; i < sizeof(specs) / sizeof(specs[0]); ++i) free(wbufs[i]);
    }

    /* 2. Ragged Continuous Batching (`B > 1`) & Shared Paged KV Pool (LRU prefix cache) on CPU & Vulkan! */
    velri_ctx *probe_ctx = nullptr;
    CHECK_RC(velri_ctx_create(nullptr, &probe_ctx), "w7b probe ctx");
    uint32_t nd = velri_ctx_device_count(probe_ctx);
    bool has_vk = false;
    for (uint32_t d = 0U; d < nd; ++d) {
        velri_device_info di;
        if (velri_ctx_device_info(probe_ctx, d, &di) == VELRI_RC_OK && !di.is_host_memory) {
            has_vk = true;
        }
    }
    CHECK_RC(velri_ctx_destroy(probe_ctx), "destroy probe_ctx");

    /* Run 3 full matrix passes: CPU Llama F16-KV, CPU GPT-2 F32-KV, and (if GPU present) Vulkan Llama F16-KV! */
    for (int pass = 0; pass < (has_vk ? 3 : 2); ++pass) {
        bool use_vk = (pass == 2);
        bool use_gpt2 = (pass == 1);
        const char *cpu_only[] = {"cpu"};
        velri_ctx_options copts = use_vk ? (velri_ctx_options){0}
                                         : (velri_ctx_options){.backends = cpu_only, .num_backends = 1U};
        velri_ctx *ctx = nullptr;
        CHECK_RC(velri_ctx_create(&copts, &ctx), "w7b ctx");

        enum { V = 24, CTX = 64, D = 64, L = 1, H = 2, KVH = 2, HD = 32, FF = 128 };
        velri_model_desc md = {
            .arch = use_gpt2 ? VELRI_ARCH_GPT2 : VELRI_ARCH_LLAMA,
            .vocab_size = V,
            .max_position_embeddings = CTX,
            .hidden_size = D,
            .num_hidden_layers = L,
            .num_attention_heads = H,
            .num_key_value_heads = KVH,
            .head_dim = HD,
            .intermediate_size = FF,
            .norm_eps = 1e-5f,
            .hidden_act = use_gpt2 ? VELRI_ACTIVATION_GELU_TANH : VELRI_ACTIVATION_SILU,
            .tie_word_embeddings = true,
            .weight_type = VELRI_TYPE_F32,
            .rope_theta = use_gpt2 ? 0.0f : 10000.0f,
            .rotary_dim = use_gpt2 ? 0U : HD,
            .rope_mode = VELRI_ROTARY_HALF,
            .qkv_bias = use_gpt2,
            .o_bias = use_gpt2,
            .mlp_bias = use_gpt2,
            .fused_qkv = use_gpt2,
        };
        velri_model *model = nullptr;
        CHECK_RC(velri_model_create_synthetic(ctx, &md, &model), "w7b model");

        float *wbufs[16] = {nullptr};
        size_t nw = 0U;
        if (use_gpt2) {
            struct { const char *name; size_t n; float bias; } specs[] = {
                {"transformer.wte.weight", (size_t)V * D, 0.0f},
                {"transformer.wpe.weight", (size_t)CTX * D, 0.0f},
                {"transformer.h.0.ln_1.weight", D, 1.0f},
                {"transformer.h.0.ln_1.bias", D, 0.0f},
                {"transformer.h.0.attn.c_attn.weight", (size_t)3U * D * D, 0.0f},
                {"transformer.h.0.attn.c_attn.bias", (size_t)3U * D, 0.0f},
                {"transformer.h.0.attn.c_proj.weight", (size_t)D * D, 0.0f},
                {"transformer.h.0.attn.c_proj.bias", D, 0.0f},
                {"transformer.h.0.ln_2.weight", D, 1.0f},
                {"transformer.h.0.ln_2.bias", D, 0.0f},
                {"transformer.h.0.mlp.c_fc.weight", (size_t)FF * D, 0.0f},
                {"transformer.h.0.mlp.c_fc.bias", FF, 0.0f},
                {"transformer.h.0.mlp.c_proj.weight", (size_t)D * FF, 0.0f},
                {"transformer.h.0.mlp.c_proj.bias", D, 0.0f},
                {"transformer.ln_f.weight", D, 1.0f},
                {"transformer.ln_f.bias", D, 0.0f},
            };
            nw = sizeof(specs) / sizeof(specs[0]);
            for (size_t i = 0U; i < nw; ++i) {
                wbufs[i] = (float *)malloc(specs[i].n * sizeof(float));
                uint32_t s = 900U + (uint32_t)i * 17U;
                for (size_t k = 0U; k < specs[i].n; ++k) {
                    s = s * 1664525U + 1013904223U;
                    wbufs[i][k] =
                        specs[i].bias + ((float)((int32_t)(s >> 16U) - 32768) / 32768.0f) * 0.06f;
                }
                CHECK_RC(velri_model_bind_weight(model, specs[i].name, wbufs[i],
                                                 specs[i].n * sizeof(float)),
                         specs[i].name);
            }
        } else {
            struct { const char *name; size_t n; float bias; } specs[] = {
                {"model.embed_tokens.weight", (size_t)V * D, 0.0f},
                {"model.layers.0.input_layernorm.weight", D, 1.0f},
                {"model.layers.0.self_attn.q_proj.weight", (size_t)H * HD * D, 0.0f},
                {"model.layers.0.self_attn.k_proj.weight", (size_t)KVH * HD * D, 0.0f},
                {"model.layers.0.self_attn.v_proj.weight", (size_t)KVH * HD * D, 0.0f},
                {"model.layers.0.self_attn.o_proj.weight", (size_t)D * H * HD, 0.0f},
                {"model.layers.0.post_attention_layernorm.weight", D, 1.0f},
                {"model.layers.0.mlp.gate_proj.weight", (size_t)FF * D, 0.0f},
                {"model.layers.0.mlp.up_proj.weight", (size_t)FF * D, 0.0f},
                {"model.layers.0.mlp.down_proj.weight", (size_t)D * FF, 0.0f},
                {"model.norm.weight", D, 1.0f},
            };
            nw = sizeof(specs) / sizeof(specs[0]);
            for (size_t i = 0U; i < nw; ++i) {
                wbufs[i] = (float *)malloc(specs[i].n * sizeof(float));
                uint32_t s = 1100U + (uint32_t)i * 23U;
                for (size_t k = 0U; k < specs[i].n; ++k) {
                    s = s * 1664525U + 1013904223U;
                    wbufs[i][k] =
                        specs[i].bias + ((float)((int32_t)(s >> 16U) - 32768) / 32768.0f) * 0.06f;
                }
                CHECK_RC(velri_model_bind_weight(model, specs[i].name, wbufs[i],
                                                 specs[i].n * sizeof(float)),
                         specs[i].name);
            }
        }

        const char *cfg_vk_f16 =
            "{\"model\":{\"store\":\"vram:0\",\"compute\":\"vulkan:0\"},"
            "\"kv-quantization\":{\"k-bits\":16,\"v-bits\":16}}";
        const char *cfg_cpu_f16 =
            "{\"model\":{\"store\":\"ram:0\",\"compute\":\"cpu:0\"},"
            "\"kv-quantization\":{\"k-bits\":16,\"v-bits\":16}}";
        const char *cfg_json = use_gpt2 ? nullptr : (use_vk ? cfg_vk_f16 : cfg_cpu_f16);

        velri_program_options popts = {
            .max_ctx = CTX,
            .prefill_chunk_size = 32U,
            .placement_json = cfg_json,
            .placement_json_len = cfg_json ? strlen(cfg_json) : 0U,
        };
        velri_program *prog = nullptr;
        CHECK_RC(velri_program_prepare(ctx, model, &popts, &prog), "w7b prep prog");

        /* Build B=1 reference outputs for 3 distinct prompts (A & B share a 4-token prefix). */
        const int32_t pA[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
        const int32_t pB[6] = {1, 2, 3, 4, 15, 16};
        const int32_t pC[11] = {10, 11, 12, 13, 14, 17, 18, 19, 20, 21, 22};
        const int32_t *prompts[3] = {pA, pB, pC};
        const uint32_t plens[3] = {9U, 6U, 11U};

        int32_t ref_toks[3][5];
        float ref_logits[3][V];
        velri_sampling_params greedy = {.temperature = 0.0f};
        for (int s = 0; s < 3; ++s) {
            velri_session *rs = nullptr;
            CHECK_RC(velri_session_create(prog, nullptr, &rs), "ref sess");
            velri_step_result sr;
            CHECK_RC(velri_session_step(rs, prompts[s], plens[s], &greedy, nullptr, &sr),
                     "ref prefill");
            ref_toks[s][0] = sr.sampled_token;
            for (int k = 1; k < 5; ++k) {
                CHECK_RC(velri_session_step(rs, &ref_toks[s][k - 1], 1U, &greedy, nullptr, &sr),
                         "ref decode");
                ref_toks[s][k] = sr.sampled_token;
            }
            memcpy(ref_logits[s], sr.logits, (size_t)V * sizeof(float));
            CHECK_RC(velri_session_destroy(rs), "destroy ref sess");
        }

        /* Create shared paged KV batch engine (`block_size = 4`, `num_kv_blocks = 24`). */
        velri_batch_options bopts = {
            .max_batch_seqs = 4U,
            .max_batch_tokens = 32U,
            .kv_block_size = 4U,
            .num_kv_blocks = 24U,
        };
        velri_batch_engine *eng = nullptr;
        CHECK_RC(velri_batch_engine_create(prog, &bopts, &eng), "create batch engine");

        /* Lifecycle guard: program_destroy MUST fail with BUSY while batch_engine is alive. */
        CHECK(velri_program_destroy(prog) == VELRI_RC_ERR_BUSY, "prog destroy BUSY with batch_eng");

        velri_batch_pool_stats st;
        CHECK_RC(velri_batch_engine_stats(eng, &st), "initial stats");
        CHECK(st.active_blocks == 0U && st.free_blocks == 24U && st.cached_blocks == 0U,
              "idle batch engine holds 0 active KV blocks");

        uint32_t sids[3] = {0};
        uint32_t cached[3] = {0};
        for (int s = 0; s < 3; ++s) {
            CHECK_RC(velri_batch_seq_alloc(eng, prompts[s], plens[s], true, 42ULL, &sids[s],
                                           &cached[s]),
                     "alloc batch seq");
            CHECK(cached[s] == 0U, "cold cache has 0 cached tokens");
        }

        /* Step 0: chunked prefill of A[0..4] (no logits) + full prefill of B[0..5] (want logits). */
        velri_batch_seq_step_in in0[2] = {
            {.seq_id = sids[0], .token_ids = pA, .num_tokens = 5U, .sampling = nullptr, .want_logits = false},
            {.seq_id = sids[1], .token_ids = pB, .num_tokens = 6U, .sampling = &greedy, .want_logits = true},
        };
        velri_batch_seq_step_out out0[2];
        uint64_t allocs = 0ULL;
        CHECK_RC(velri_batch_step(eng, in0, 2U, nullptr, out0, &allocs), "mixed step 0");
        CHECK(allocs == 0ULL, "0 hot-path allocs on ragged batch step 0");
        CHECK(out0[1].sampled_token == ref_toks[1][0], "seq B tok 0 matches B=1 ref");

        /* Step 1: MIXED prefill + decode in ONE forward pass:
         *   - A finishes prefill (4 tokens, want_logits=true)
         *   - B decodes 1 token (tok 0 -> tok 1)
         *   - C prefills all 11 tokens (want_logits=true) */
        int32_t b_toks[3][5] = {0};
        b_toks[1][0] = out0[1].sampled_token;
        velri_batch_seq_step_in in1[3] = {
            {.seq_id = sids[0], .token_ids = pA + 5, .num_tokens = 4U, .sampling = &greedy, .want_logits = true},
            {.seq_id = sids[1], .token_ids = &b_toks[1][0], .num_tokens = 1U, .sampling = &greedy, .want_logits = true},
            {.seq_id = sids[2], .token_ids = pC, .num_tokens = 11U, .sampling = &greedy, .want_logits = true},
        };
        velri_batch_seq_step_out out1[3];
        CHECK_RC(velri_batch_step(eng, in1, 3U, nullptr, out1, &allocs), "mixed prefill+decode");
        CHECK(allocs == 0ULL, "0 hot-path allocs on mixed prefill+decode");
        b_toks[0][0] = out1[0].sampled_token;
        b_toks[1][1] = out1[1].sampled_token;
        b_toks[2][0] = out1[2].sampled_token;
        CHECK(b_toks[0][0] == ref_toks[0][0] && b_toks[1][1] == ref_toks[1][1] &&
                  b_toks[2][0] == ref_toks[2][0],
              "mixed prefill+decode tokens match B=1 ref");

        /* Joint decode steps (B=3, T=3) until all 3 sequences reach 5 generated tokens. */
        float got_logits[3][V];
        for (int step = 1; step <= 4; ++step) {
            velri_batch_seq_step_in din[3];
            velri_batch_seq_step_out dout[3];
            uint32_t nb = 0U;
            int idx_map[3] = {0};
            for (int s = 0; s < 3; ++s) {
                int cur_gen = (s == 1) ? (step + 1) : step;
                if (cur_gen >= 5) continue;
                idx_map[nb] = s;
                din[nb] = (velri_batch_seq_step_in){
                    .seq_id = sids[s],
                    .token_ids = &b_toks[s][cur_gen - 1],
                    .num_tokens = 1U,
                    .sampling = &greedy,
                    .want_logits = true,
                };
                nb++;
            }
            CHECK_RC(velri_batch_step(eng, din, nb, nullptr, dout, &allocs), "joint decode");
            CHECK(allocs == 0ULL, "0 hot-path allocs on joint decode");
            for (uint32_t k = 0U; k < nb; ++k) {
                int s = idx_map[k];
                int cur_gen = (s == 1) ? (step + 1) : step;
                b_toks[s][cur_gen] = dout[k].sampled_token;
                CHECK(b_toks[s][cur_gen] == ref_toks[s][cur_gen],
                      "joint decode token matches B=1 ref");
                if (cur_gen == 4) {
                    memcpy(got_logits[s], dout[k].logits, (size_t)V * sizeof(float));
                }
            }
        }
        float max_diff = 0.0f;
        for (int s = 0; s < 3; ++s) {
            for (uint32_t i = 0U; i < V; ++i) {
                float df = fabsf(got_logits[s][i] - ref_logits[s][i]);
                if (df > max_diff) max_diff = df;
            }
        }
        CHECK(max_diff < 1e-3f, "ragged B=3 final logits match B=1 ref");

        /* Free Seq A -> full blocks enter LRU prefix cache; re-allocating Seq D with pA + suffix
         * MUST get 8 cached tokens (2 full 4-token blocks) AND match B=1 ref! */
        CHECK_RC(velri_batch_seq_free(eng, sids[0]), "free seq A");
        CHECK_RC(velri_batch_engine_stats(eng, &st), "stats after free A");
        CHECK(st.cached_blocks >= 1U, "freed full blocks retained in LRU prefix cache");

        const int32_t pD[10] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 23};
        uint32_t sidD = 0U, cachedD = 0U;
        CHECK_RC(velri_batch_seq_alloc(eng, pD, 10U, true, 42ULL, &sidD, &cachedD), "alloc seq D");
        CHECK(cachedD == 8U, "LRU prefix cache hit 2 full blocks (8 cached tokens)");

        velri_batch_seq_step_in inD = {
            .seq_id = sidD,
            .token_ids = pD + cachedD,
            .num_tokens = 10U - cachedD,
            .sampling = &greedy,
            .want_logits = true,
        };
        velri_batch_seq_step_out outD;
        CHECK_RC(velri_batch_step(eng, &inD, 1U, nullptr, &outD, &allocs), "step D delta");

        velri_session *rsD = nullptr;
        velri_step_result srD;
        CHECK_RC(velri_session_create(prog, nullptr, &rsD), "ref D");
        CHECK_RC(velri_session_step(rsD, pD, 10U, &greedy, nullptr, &srD), "ref D prefill");
        CHECK(outD.sampled_token == srD.sampled_token, "LRU-cached seq D matches B=1 ref token");
        for (uint32_t i = 0U; i < V; ++i) {
            CHECK(fabsf(outD.logits[i] - srD.logits[i]) < 1e-3f, "LRU-cached seq D logits match");
        }

        /* Verify batch_engine_memory_report matches dry-run program_batch_memory_report and
         * sampling->skip_logits works identically in velri_batch_step (incl. 4B GPU argmax). */
        velri_program_mem_report emr, pmr;
        CHECK_RC(velri_batch_engine_memory_report(eng, &emr), "live batch memory report");
        CHECK_RC(velri_program_batch_memory_report(prog, &bopts, &pmr),
                 "program dry batch memory report");
        CHECK(emr.total_physical_bytes == pmr.total_physical_bytes &&
                  emr.total_physical_bytes > 0U,
              "batch memory report matches dry-run estimate");

        velri_sampling_params skip_greedy = {.temperature = 0.0f, .skip_logits = true};
        velri_batch_seq_step_in inD_skip = {
            .seq_id = sidD,
            .token_ids = &outD.sampled_token,
            .num_tokens = 1U,
            .sampling = &skip_greedy,
            .want_logits = true,
        };
        velri_batch_seq_step_out outD_skip;
        CHECK_RC(velri_batch_step(eng, &inD_skip, 1U, nullptr, &outD_skip, &allocs),
                 "batch step with skip_logits=true");
        velri_step_result srD_next;
        CHECK_RC(velri_session_step(rsD, &srD.sampled_token, 1U, &skip_greedy, nullptr, &srD_next),
                 "ref D decode with skip_logits=true");
        CHECK(outD_skip.sampled_token == srD_next.sampled_token && outD_skip.logits == nullptr &&
                  srD_next.logits == nullptr && allocs == 0ULL,
              "batch step honors sampling->skip_logits (exact greedy token, null logits, 0 allocs)");
        CHECK_RC(velri_session_destroy(rsD), "destroy ref D");

        CHECK_RC(velri_batch_seq_free(eng, sidD), "free D");
        CHECK_RC(velri_batch_seq_free(eng, sids[1]), "free B");
        CHECK_RC(velri_batch_seq_free(eng, sids[2]), "free C");
        CHECK_RC(velri_batch_engine_stats(eng, &st), "stats all idle");
        CHECK(st.active_blocks == 0U && st.prefix_hit_blocks >= 2ULL,
              "all idle => 0 active blocks, prefix hits recorded");
        CHECK_RC(velri_batch_engine_destroy(eng), "destroy batch eng");

        /* Test LRU eviction + NOMEM safety on a tight 4-block pool (CPU pass 0). */
        if (pass == 0) {
            velri_batch_options tight = {
                .max_batch_seqs = 2U, .max_batch_tokens = 16U, .kv_block_size = 4U, .num_kv_blocks = 4U,
            };
            velri_batch_engine *teng = nullptr;
            CHECK_RC(velri_batch_engine_create(prog, &tight, &teng), "tight batch eng");
            uint32_t t0 = 0U, t1 = 0U, c0 = 0U;
            CHECK_RC(velri_batch_seq_alloc(teng, pA, 9U, true, 1ULL, &t0, &c0), "t0 alloc");
            velri_batch_seq_step_in ti0 = {.seq_id = t0, .token_ids = pA, .num_tokens = 9U, .want_logits = true};
            velri_batch_seq_step_out to0;
            CHECK_RC(velri_batch_step(teng, &ti0, 1U, nullptr, &to0, nullptr), "t0 uses 3/4 blks");
            /* Active seq t1 requesting 8 tokens (2 blks) needs 5 > 4 -> clean NOMEM without corrupting t0! */
            CHECK_RC(velri_batch_seq_alloc(teng, pC, 8U, true, 1ULL, &t1, &c0), "t1 alloc");
            velri_batch_seq_step_in ti1 = {.seq_id = t1, .token_ids = pC, .num_tokens = 8U, .want_logits = true};
            CHECK(velri_batch_step(teng, &ti1, 1U, nullptr, &to0, nullptr) == VELRI_RC_ERR_NOMEM,
                  "exhausted tight pool returns clean VELRI_RC_ERR_NOMEM");
            /* Freeing t0 puts its 2 full blocks in LRU cache; t1 now cleanly evicts them and succeeds! */
            CHECK_RC(velri_batch_seq_free(teng, t0), "free t0");
            CHECK_RC(velri_batch_step(teng, &ti1, 1U, nullptr, &to0, nullptr),
                     "t1 evicts LRU cached blocks and succeeds");
            CHECK_RC(velri_batch_seq_free(teng, t1), "free t1");

            /* Verify config model.sampling.seed inheritance (has_prng_seed=false) and explicit
             * seed 0 (has_prng_seed=true, prng_seed=0) match session RNG over >=8 tokens. */
            {
                enum { SEED_TOKS = 10 };
                const velri_sampling_params stoch = {.temperature = 1.0f, .top_p = 1.0f};
                const char *cfg_seeded =
                    "{\"model\":{\"store\":\"ram:0\",\"compute\":\"cpu:0\","
                    "\"sampling\":{\"seed\":1337}},"
                    "\"kv-quantization\":{\"k-bits\":16,\"v-bits\":16}}";
                velri_program_options seeded_popts = {
                    .max_ctx = CTX,
                    .prefill_chunk_size = 32U,
                    .placement_json = cfg_seeded,
                    .placement_json_len = strlen(cfg_seeded),
                };
                velri_program *seeded_prog = nullptr;
                CHECK_RC(velri_program_prepare(ctx, model, &seeded_popts, &seeded_prog),
                         "prep seeded prog");
                velri_batch_options seeded_bopts = {
                    .max_batch_seqs = 2U, .max_batch_tokens = 16U, .kv_block_size = 4U, .num_kv_blocks = 8U,
                };
                velri_batch_engine *seng = nullptr;
                CHECK_RC(velri_batch_engine_create(seeded_prog, &seeded_bopts, &seng),
                         "create seeded batch eng");

                /* 1. has_prng_seed=false inherits model.sampling.seed (1337) for session & batch. */
                int32_t sess_cfg[SEED_TOKS] = {0};
                int32_t batch_cfg[SEED_TOKS] = {0};
                {
                    velri_session *sc = nullptr;
                    velri_session_options sopts_unset = {.has_prng_seed = false, .prng_seed = 999999ULL};
                    CHECK_RC(velri_session_create(seeded_prog, &sopts_unset, &sc),
                             "session unset seed (seeded prog)");
                    velri_step_result sr;
                    CHECK_RC(velri_session_step(sc, pA, 4U, &stoch, nullptr, &sr), "sess cfg prefill");
                    sess_cfg[0] = sr.sampled_token;
                    for (int k = 1; k < SEED_TOKS; ++k) {
                        CHECK_RC(velri_session_step(sc, &sess_cfg[k - 1], 1U, &stoch, nullptr, &sr),
                                 "sess cfg decode");
                        sess_cfg[k] = sr.sampled_token;
                    }
                    CHECK_RC(velri_session_destroy(sc), "destroy sess cfg");

                    uint32_t bid = 0U, bc = 0U;
                    CHECK_RC(velri_batch_seq_alloc(seng, pA, 4U, false, 888888ULL, &bid, &bc),
                             "batch seq unset seed (seeded prog)");
                    velri_batch_seq_step_in bi = {
                        .seq_id = bid, .token_ids = pA + bc, .num_tokens = 4U - bc,
                        .sampling = &stoch, .want_logits = true};
                    velri_batch_seq_step_out bo;
                    CHECK_RC(velri_batch_step(seng, &bi, 1U, nullptr, &bo, nullptr), "batch cfg prefill");
                    batch_cfg[0] = bo.sampled_token;
                    for (int k = 1; k < SEED_TOKS; ++k) {
                        bi = (velri_batch_seq_step_in){
                            .seq_id = bid, .token_ids = &batch_cfg[k - 1], .num_tokens = 1U,
                            .sampling = &stoch, .want_logits = true};
                        CHECK_RC(velri_batch_step(seng, &bi, 1U, nullptr, &bo, nullptr),
                                 "batch cfg decode");
                        batch_cfg[k] = bo.sampled_token;
                    }
                    CHECK_RC(velri_batch_seq_free(seng, bid), "free batch cfg");
                    CHECK(memcmp(batch_cfg, sess_cfg, sizeof(batch_cfg)) == 0,
                          "batch has_prng_seed=false matches session under model.sampling.seed (10 toks)");
                }

                /* 2. has_prng_seed=false under unseeded prog falls back identically AND differs from seed 1337. */
                int32_t sess_fb[SEED_TOKS] = {0};
                int32_t batch_fb[SEED_TOKS] = {0};
                {
                    velri_session *sf = nullptr;
                    velri_session_options sopts_unset = {.has_prng_seed = false, .prng_seed = 777777ULL};
                    CHECK_RC(velri_session_create(prog, &sopts_unset, &sf),
                             "session unset seed (unseeded prog)");
                    velri_step_result sr;
                    CHECK_RC(velri_session_step(sf, pA, 4U, &stoch, nullptr, &sr), "sess fb prefill");
                    sess_fb[0] = sr.sampled_token;
                    for (int k = 1; k < SEED_TOKS; ++k) {
                        CHECK_RC(velri_session_step(sf, &sess_fb[k - 1], 1U, &stoch, nullptr, &sr),
                                 "sess fb decode");
                        sess_fb[k] = sr.sampled_token;
                    }
                    CHECK_RC(velri_session_destroy(sf), "destroy sess fb");

                    uint32_t bid = 0U, bc = 0U;
                    CHECK_RC(velri_batch_seq_alloc(teng, pA, 4U, false, 666666ULL, &bid, &bc),
                             "batch seq unset seed (unseeded prog)");
                    velri_batch_seq_step_in bi = {
                        .seq_id = bid, .token_ids = pA + bc, .num_tokens = 4U - bc,
                        .sampling = &stoch, .want_logits = true};
                    velri_batch_seq_step_out bo;
                    CHECK_RC(velri_batch_step(teng, &bi, 1U, nullptr, &bo, nullptr), "batch fb prefill");
                    batch_fb[0] = bo.sampled_token;
                    for (int k = 1; k < SEED_TOKS; ++k) {
                        bi = (velri_batch_seq_step_in){
                            .seq_id = bid, .token_ids = &batch_fb[k - 1], .num_tokens = 1U,
                            .sampling = &stoch, .want_logits = true};
                        CHECK_RC(velri_batch_step(teng, &bi, 1U, nullptr, &bo, nullptr),
                                 "batch fb decode");
                        batch_fb[k] = bo.sampled_token;
                    }
                    CHECK_RC(velri_batch_seq_free(teng, bid), "free batch fb");
                    CHECK(memcmp(batch_fb, sess_fb, sizeof(batch_fb)) == 0,
                          "batch has_prng_seed=false matches session fallback seed (10 toks)");
                    CHECK(memcmp(batch_cfg, sess_fb, sizeof(batch_cfg)) != 0,
                          "model.sampling.seed produces distinct trajectory from fallback default seed");
                }

                /* 3. Explicit seed 0 (has_prng_seed=true, prng_seed=0) overrides config seed and matches session. */
                int32_t sess_zero[SEED_TOKS] = {0};
                int32_t batch_zero[SEED_TOKS] = {0};
                {
                    velri_session *s_zero = nullptr;
                    velri_session_options sopts0 = {.has_prng_seed = true, .prng_seed = 0ULL};
                    CHECK_RC(velri_session_create(seeded_prog, &sopts0, &s_zero), "session explicit seed 0");
                    velri_step_result sr;
                    CHECK_RC(velri_session_step(s_zero, pA, 4U, &stoch, nullptr, &sr), "sess0 prefill");
                    sess_zero[0] = sr.sampled_token;
                    for (int k = 1; k < SEED_TOKS; ++k) {
                        CHECK_RC(velri_session_step(s_zero, &sess_zero[k - 1], 1U, &stoch, nullptr, &sr),
                                 "sess0 decode");
                        sess_zero[k] = sr.sampled_token;
                    }
                    CHECK_RC(velri_session_destroy(s_zero), "destroy s_zero");

                    uint32_t b0 = 0U, bc0 = 0U;
                    CHECK_RC(velri_batch_seq_alloc(seng, pA, 4U, true, 0ULL, &b0, &bc0),
                             "batch seq explicit seed 0");
                    velri_batch_seq_step_in bi0 = {
                        .seq_id = b0, .token_ids = pA + bc0, .num_tokens = 4U - bc0,
                        .sampling = &stoch, .want_logits = true};
                    velri_batch_seq_step_out bo0;
                    CHECK_RC(velri_batch_step(seng, &bi0, 1U, nullptr, &bo0, nullptr), "batch0 prefill");
                    batch_zero[0] = bo0.sampled_token;
                    for (int k = 1; k < SEED_TOKS; ++k) {
                        bi0 = (velri_batch_seq_step_in){
                            .seq_id = b0, .token_ids = &batch_zero[k - 1], .num_tokens = 1U,
                            .sampling = &stoch, .want_logits = true};
                        CHECK_RC(velri_batch_step(seng, &bi0, 1U, nullptr, &bo0, nullptr),
                                 "batch0 decode");
                        batch_zero[k] = bo0.sampled_token;
                    }
                    CHECK_RC(velri_batch_seq_free(seng, b0), "free b0");
                    CHECK(memcmp(batch_zero, sess_zero, sizeof(batch_zero)) == 0,
                          "batch explicit seed 0 matches session seed 0 (10 toks)");
                    CHECK(memcmp(batch_zero, batch_cfg, sizeof(batch_zero)) != 0,
                          "explicit seed 0 overrides model.sampling.seed");
                }

                CHECK_RC(velri_batch_engine_destroy(seng), "destroy seeded batch eng");
                CHECK_RC(velri_program_destroy(seeded_prog), "destroy seeded prog");
            }

            CHECK_RC(velri_batch_engine_destroy(teng), "destroy tight eng");
        }

        CHECK_RC(velri_program_destroy(prog), "destroy w7b prog");
        CHECK_RC(velri_model_destroy(model), "destroy w7b model");
        CHECK_RC(velri_ctx_destroy(ctx), "destroy w7b ctx");
        for (size_t i = 0U; i < nw; ++i) free(wbufs[i]);
    }
    printf("  [PASS] Wave 7: session prefix rewind + sliding-window safety + paged KV continuous batching (CPU & %s, 0 allocs).\n",
           has_vk ? "Vulkan" : "CPU-only");
}

static void test_wave1_universal_architectures(void) {
    velri_ctx *ctx = nullptr;
    CHECK_RC(velri_ctx_create(nullptr, &ctx), "universal arch ctx");
    bool has_vk = false;
    for (uint32_t d = 0U; d < velri_ctx_device_count(ctx); ++d) {
        velri_device_info di;
        if (velri_ctx_device_info(ctx, d, &di) == VELRI_RC_OK &&
            strcmp(di.backend_name, "vulkan") == 0) {
            has_vk = true;
            break;
        }
    }
    const char *cpu_json = "{\"model\":{\"store\":\"ram:0\",\"compute\":\"cpu:0\"}}";
    const char *vk_json = "{\"model\":{\"store\":\"vram:0\",\"compute\":\"vulkan:0\"}}";
    const int32_t prompt[5] = {1, 4, 7, 11, 2};
    const int32_t next_tok = 9;
    const velri_sampling_params greedy = {.temperature = 0.0f};

    velri_arch gemma_arch = VELRI_ARCH_GPT2;
    CHECK_RC(velri_arch_from_name("gemma", &gemma_arch), "lookup gemma arch");

    /* 1. Synthetic Qwen3: QK-Norm (rank-3 RMSNorm) + YaRN RoPE scaling. */
    {
        enum { V = 32, D = 32, H = 4, KVH = 2, HD = 8, FF = 64, L = 2 };
        velri_model_desc md = {
            .arch = VELRI_ARCH_LLAMA,
            .vocab_size = V,
            .max_position_embeddings = 64U,
            .hidden_size = D,
            .num_hidden_layers = L,
            .num_attention_heads = H,
            .num_key_value_heads = KVH,
            .head_dim = HD,
            .intermediate_size = FF,
            .norm_eps = 1e-6f,
            .hidden_act = VELRI_ACTIVATION_SILU,
            .tie_word_embeddings = true,
            .weight_type = VELRI_TYPE_F32,
            .rope_theta = 1000000.0f,
            .rotary_dim = HD,
            .rope_mode = VELRI_ROTARY_HALF,
            .rope_scaling_type = VELRI_ROPE_SCALING_YARN,
            .rope_scaling_factor = 4.0f,
            .rope_original_max_pos = 16U,
            .rope_yarn_beta_fast = 32.0f,
            .rope_yarn_beta_slow = 1.0f,
            .qk_norm = true,
        };
        float emb[V * D], norm_d[D], norm_hd[HD], q_w[D * D], kv_w[(KVH * HD) * D];
        float o_w[D * D], gu_w[FF * D], dn_w[D * FF];
        for (size_t i = 0; i < V * D; ++i) emb[i] = 0.05f * sinf((float)i * 0.17f + 0.3f);
        for (size_t i = 0; i < D; ++i) norm_d[i] = 0.9f + 0.2f * cosf((float)i * 0.29f);
        for (size_t i = 0; i < HD; ++i) norm_hd[i] = 1.05f + 0.15f * sinf((float)i * 0.41f);
        for (size_t i = 0; i < D * D; ++i) {
            q_w[i] = 0.04f * cosf((float)i * 0.13f);
            o_w[i] = 0.04f * sinf((float)i * 0.19f);
        }
        for (size_t i = 0; i < (KVH * HD) * D; ++i) kv_w[i] = 0.04f * sinf((float)i * 0.23f);
        for (size_t i = 0; i < FF * D; ++i) {
            gu_w[i] = 0.03f * sinf((float)i * 0.11f);
            dn_w[i] = 0.03f * cosf((float)i * 0.09f);
        }

        velri_model *m = nullptr;
        CHECK_RC(velri_model_create_synthetic(ctx, &md, &m), "qwen3 synth");
        CHECK_RC(velri_model_bind_weight(m, "model.embed_tokens.weight", emb, sizeof(emb)), "q3 emb");
        CHECK_RC(velri_model_bind_weight(m, "model.norm.weight", norm_d, sizeof(norm_d)), "q3 norm");
        for (int l = 0; l < L; ++l) {
            char nm[96];
            snprintf(nm, sizeof(nm), "model.layers.%d.input_layernorm.weight", l);
            CHECK_RC(velri_model_bind_weight(m, nm, norm_d, sizeof(norm_d)), nm);
            snprintf(nm, sizeof(nm), "model.layers.%d.post_attention_layernorm.weight", l);
            CHECK_RC(velri_model_bind_weight(m, nm, norm_d, sizeof(norm_d)), nm);
            snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.q_norm.weight", l);
            CHECK_RC(velri_model_bind_weight(m, nm, norm_hd, sizeof(norm_hd)), nm);
            snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.k_norm.weight", l);
            CHECK_RC(velri_model_bind_weight(m, nm, norm_hd, sizeof(norm_hd)), nm);
            snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.q_proj.weight", l);
            CHECK_RC(velri_model_bind_weight(m, nm, q_w, sizeof(q_w)), nm);
            snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.k_proj.weight", l);
            CHECK_RC(velri_model_bind_weight(m, nm, kv_w, sizeof(kv_w)), nm);
            snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.v_proj.weight", l);
            CHECK_RC(velri_model_bind_weight(m, nm, kv_w, sizeof(kv_w)), nm);
            snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.o_proj.weight", l);
            CHECK_RC(velri_model_bind_weight(m, nm, o_w, sizeof(o_w)), nm);
            snprintf(nm, sizeof(nm), "model.layers.%d.mlp.gate_proj.weight", l);
            CHECK_RC(velri_model_bind_weight(m, nm, gu_w, sizeof(gu_w)), nm);
            snprintf(nm, sizeof(nm), "model.layers.%d.mlp.up_proj.weight", l);
            CHECK_RC(velri_model_bind_weight(m, nm, gu_w, sizeof(gu_w)), nm);
            snprintf(nm, sizeof(nm), "model.layers.%d.mlp.down_proj.weight", l);
            CHECK_RC(velri_model_bind_weight(m, nm, dn_w, sizeof(dn_w)), nm);
        }

        float ref_logits[V] = {0};
        for (int pass = 0; pass < (has_vk ? 2 : 1); ++pass) {
            const char *pj = (pass == 0) ? cpu_json : vk_json;
            velri_program_options po = {
                .placement_json = pj, .placement_json_len = strlen(pj),
                .max_ctx = 32U, .prefill_chunk_size = 8U,
            };
            velri_program *prog = nullptr;
            CHECK_RC(velri_program_prepare(ctx, m, &po, &prog), "qwen3 prep");
            velri_session *sess = nullptr;
            CHECK_RC(velri_session_create(prog, nullptr, &sess), "qwen3 sess");
            velri_step_result res;
            CHECK_RC(velri_session_step(sess, prompt, 5U, &greedy, nullptr, &res), "qwen3 prefill");
            CHECK_RC(velri_session_step(sess, &next_tok, 1U, &greedy, nullptr, &res), "qwen3 decode");
            CHECK(res.last_step_allocs == 0ULL, "qwen3 decode 0 hot-path allocs");
            for (int v = 0; v < V; ++v) {
                CHECK(isfinite(res.logits[v]), "qwen3 logit finite");
                if (pass == 0) {
                    ref_logits[v] = res.logits[v];
                } else {
                    CHECK(fabsf(res.logits[v] - ref_logits[v]) < 1e-3f,
                          "qwen3 CPU vs Vulkan parity");
                }
            }
            CHECK_RC(velri_session_destroy(sess), "qwen3 sess destroy");
            CHECK_RC(velri_program_destroy(prog), "qwen3 prog destroy");
        }
        CHECK_RC(velri_model_destroy(m), "qwen3 model destroy");
    }

    /* 2. Synthetic Gemma-3: 4 norms/layer, rms_unit_offset, embed_scale, QK-Norm, GeGLU + clamp,
     *    dual local/global RoPE, hybrid sliding_window_pattern=2, custom query_pre_attn_scalar. */
    {
        enum { V = 32, D = 32, H = 2, KVH = 1, HD = 16, FF = 64, L = 2 };
        velri_model_desc md = {
            .arch = gemma_arch,
            .vocab_size = V,
            .max_position_embeddings = 64U,
            .hidden_size = D,
            .num_hidden_layers = L,
            .num_attention_heads = H,
            .num_key_value_heads = KVH,
            .head_dim = HD,
            .intermediate_size = FF,
            .sliding_window = 3U,
            .sliding_window_pattern = 2U,
            .norm_eps = 1e-6f,
            .hidden_act = VELRI_ACTIVATION_GELU_TANH,
            .tie_word_embeddings = true,
            .weight_type = VELRI_TYPE_F32,
            .rope_theta = 1000000.0f,
            .rope_local_theta = 10000.0f,
            .rotary_dim = HD,
            .rope_mode = VELRI_ROTARY_HALF,
            .qk_norm = true,
            .rms_unit_offset = true,
            .post_layer_norms = true,
            .embed_scale = sqrtf((float)D),
            .mlp_clamp = 4.0f,
            .query_pre_attn_scalar = 32.0f,
        };
        float emb[V * D], norm_d[D], norm_hd[HD], q_w[D * D], kv_w[(KVH * HD) * D];
        float o_w[D * D], gu_w[FF * D], dn_w[D * FF];
        for (size_t i = 0; i < V * D; ++i) emb[i] = 0.04f * cosf((float)i * 0.21f);
        for (size_t i = 0; i < D; ++i) norm_d[i] = 0.05f * sinf((float)i * 0.31f);
        for (size_t i = 0; i < HD; ++i) norm_hd[i] = 0.05f * cosf((float)i * 0.37f);
        for (size_t i = 0; i < D * D; ++i) {
            q_w[i] = 0.04f * sinf((float)i * 0.15f);
            o_w[i] = 0.04f * cosf((float)i * 0.17f);
        }
        for (size_t i = 0; i < (KVH * HD) * D; ++i) kv_w[i] = 0.04f * cosf((float)i * 0.27f);
        for (size_t i = 0; i < FF * D; ++i) {
            gu_w[i] = 0.03f * cosf((float)i * 0.13f);
            dn_w[i] = 0.03f * sinf((float)i * 0.11f);
        }

        velri_model *m = nullptr;
        CHECK_RC(velri_model_create_synthetic(ctx, &md, &m), "gemma3 synth");
        CHECK_RC(velri_model_bind_weight(m, "model.embed_tokens.weight", emb, sizeof(emb)), "g3 emb");
        CHECK_RC(velri_model_bind_weight(m, "model.norm.weight", norm_d, sizeof(norm_d)), "g3 norm");
        for (int l = 0; l < L; ++l) {
            char nm[96];
            snprintf(nm, sizeof(nm), "model.layers.%d.input_layernorm.weight", l);
            CHECK_RC(velri_model_bind_weight(m, nm, norm_d, sizeof(norm_d)), nm);
            snprintf(nm, sizeof(nm), "model.layers.%d.post_attention_layernorm.weight", l);
            CHECK_RC(velri_model_bind_weight(m, nm, norm_d, sizeof(norm_d)), nm);
            snprintf(nm, sizeof(nm), "model.layers.%d.pre_feedforward_layernorm.weight", l);
            CHECK_RC(velri_model_bind_weight(m, nm, norm_d, sizeof(norm_d)), nm);
            snprintf(nm, sizeof(nm), "model.layers.%d.post_feedforward_layernorm.weight", l);
            CHECK_RC(velri_model_bind_weight(m, nm, norm_d, sizeof(norm_d)), nm);
            snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.q_norm.weight", l);
            CHECK_RC(velri_model_bind_weight(m, nm, norm_hd, sizeof(norm_hd)), nm);
            snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.k_norm.weight", l);
            CHECK_RC(velri_model_bind_weight(m, nm, norm_hd, sizeof(norm_hd)), nm);
            snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.q_proj.weight", l);
            CHECK_RC(velri_model_bind_weight(m, nm, q_w, sizeof(q_w)), nm);
            snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.k_proj.weight", l);
            CHECK_RC(velri_model_bind_weight(m, nm, kv_w, sizeof(kv_w)), nm);
            snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.v_proj.weight", l);
            CHECK_RC(velri_model_bind_weight(m, nm, kv_w, sizeof(kv_w)), nm);
            snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.o_proj.weight", l);
            CHECK_RC(velri_model_bind_weight(m, nm, o_w, sizeof(o_w)), nm);
            snprintf(nm, sizeof(nm), "model.layers.%d.mlp.gate_proj.weight", l);
            CHECK_RC(velri_model_bind_weight(m, nm, gu_w, sizeof(gu_w)), nm);
            snprintf(nm, sizeof(nm), "model.layers.%d.mlp.up_proj.weight", l);
            CHECK_RC(velri_model_bind_weight(m, nm, gu_w, sizeof(gu_w)), nm);
            snprintf(nm, sizeof(nm), "model.layers.%d.mlp.down_proj.weight", l);
            CHECK_RC(velri_model_bind_weight(m, nm, dn_w, sizeof(dn_w)), nm);
        }

        float ref_logits[V] = {0};
        for (int pass = 0; pass < (has_vk ? 2 : 1); ++pass) {
            const char *pj = (pass == 0) ? cpu_json : vk_json;
            velri_program_options po = {
                .placement_json = pj, .placement_json_len = strlen(pj),
                .max_ctx = 32U, .prefill_chunk_size = 8U,
            };
            velri_program *prog = nullptr;
            CHECK_RC(velri_program_prepare(ctx, m, &po, &prog), "gemma3 prep");
            velri_session *sess = nullptr;
            CHECK_RC(velri_session_create(prog, nullptr, &sess), "gemma3 sess");
            velri_step_result res;
            CHECK_RC(velri_session_step(sess, prompt, 5U, &greedy, nullptr, &res), "gemma3 prefill");
            CHECK_RC(velri_session_step(sess, &next_tok, 1U, &greedy, nullptr, &res), "gemma3 decode");
            CHECK(res.last_step_allocs == 0ULL, "gemma3 decode 0 hot-path allocs");
            for (int v = 0; v < V; ++v) {
                CHECK(isfinite(res.logits[v]), "gemma3 logit finite");
                if (pass == 0) {
                    ref_logits[v] = res.logits[v];
                } else {
                    CHECK(fabsf(res.logits[v] - ref_logits[v]) < 1e-3f,
                          "gemma3 CPU vs Vulkan parity");
                }
            }
            CHECK_RC(velri_session_destroy(sess), "gemma3 sess destroy");
            CHECK_RC(velri_program_destroy(prog), "gemma3 prog destroy");
        }
        CHECK_RC(velri_model_destroy(m), "gemma3 model destroy");
    }

    /* 3. Synthetic Phi-3: fused QKV + exact GELU / ReLU + Dynamic NTK RoPE. */
    const velri_activation acts[2] = {VELRI_ACTIVATION_GELU_EXACT, VELRI_ACTIVATION_RELU};
    for (int ai = 0; ai < 2; ++ai) {
        enum { V = 32, D = 32, H = 4, KVH = 2, HD = 8, FF = 64, QKV_OUT = D + 2 * KVH * HD };
        velri_model_desc md = {
            .arch = VELRI_ARCH_LLAMA,
            .vocab_size = V,
            .max_position_embeddings = 64U,
            .hidden_size = D,
            .num_hidden_layers = 1U,
            .num_attention_heads = H,
            .num_key_value_heads = KVH,
            .head_dim = HD,
            .intermediate_size = FF,
            .norm_eps = 1e-5f,
            .hidden_act = acts[ai],
            .tie_word_embeddings = true,
            .weight_type = VELRI_TYPE_F32,
            .rope_theta = 10000.0f,
            .rotary_dim = HD,
            .rope_mode = VELRI_ROTARY_HALF,
            .rope_scaling_type = VELRI_ROPE_SCALING_DYNAMIC,
            .rope_scaling_factor = 2.0f,
            .rope_original_max_pos = 16U,
            .fused_qkv = true,
        };
        float emb[V * D], norm_d[D], qkv_w[QKV_OUT * D], o_w[D * D], gu_w[FF * D], dn_w[D * FF];
        for (size_t i = 0; i < V * D; ++i) emb[i] = 0.05f * sinf((float)i * 0.19f);
        for (size_t i = 0; i < D; ++i) norm_d[i] = 1.0f;
        for (size_t i = 0; i < QKV_OUT * D; ++i) qkv_w[i] = 0.03f * cosf((float)i * 0.11f);
        for (size_t i = 0; i < D * D; ++i) o_w[i] = 0.03f * sinf((float)i * 0.17f);
        for (size_t i = 0; i < FF * D; ++i) {
            gu_w[i] = 0.03f * sinf((float)i * 0.13f);
            dn_w[i] = 0.03f * cosf((float)i * 0.07f);
        }

        velri_model *m = nullptr;
        CHECK_RC(velri_model_create_synthetic(ctx, &md, &m), "phi3 synth");
        CHECK_RC(velri_model_bind_weight(m, "model.embed_tokens.weight", emb, sizeof(emb)), "p3 emb");
        CHECK_RC(velri_model_bind_weight(m, "model.norm.weight", norm_d, sizeof(norm_d)), "p3 norm");
        CHECK_RC(velri_model_bind_weight(m, "model.layers.0.input_layernorm.weight", norm_d,
                                         sizeof(norm_d)), "p3 ln1");
        CHECK_RC(velri_model_bind_weight(m, "model.layers.0.post_attention_layernorm.weight",
                                         norm_d, sizeof(norm_d)), "p3 ln2");
        CHECK_RC(velri_model_bind_weight(m, "model.layers.0.self_attn.qkv_proj.weight", qkv_w,
                                         sizeof(qkv_w)), "p3 qkv");
        CHECK_RC(velri_model_bind_weight(m, "model.layers.0.self_attn.o_proj.weight", o_w,
                                         sizeof(o_w)), "p3 o");
        CHECK_RC(velri_model_bind_weight(m, "model.layers.0.mlp.gate_proj.weight", gu_w,
                                         sizeof(gu_w)), "p3 gate");
        CHECK_RC(velri_model_bind_weight(m, "model.layers.0.mlp.up_proj.weight", gu_w,
                                         sizeof(gu_w)), "p3 up");
        CHECK_RC(velri_model_bind_weight(m, "model.layers.0.mlp.down_proj.weight", dn_w,
                                         sizeof(dn_w)), "p3 down");

        float ref_logits[V] = {0};
        for (int pass = 0; pass < (has_vk ? 2 : 1); ++pass) {
            const char *pj = (pass == 0) ? cpu_json : vk_json;
            velri_program_options po = {
                .placement_json = pj, .placement_json_len = strlen(pj),
                .max_ctx = 32U, .prefill_chunk_size = 8U,
            };
            velri_program *prog = nullptr;
            CHECK_RC(velri_program_prepare(ctx, m, &po, &prog), "phi3 prep");
            velri_session *sess = nullptr;
            CHECK_RC(velri_session_create(prog, nullptr, &sess), "phi3 sess");
            velri_step_result res;
            CHECK_RC(velri_session_step(sess, prompt, 5U, &greedy, nullptr, &res), "phi3 prefill");
            CHECK_RC(velri_session_step(sess, &next_tok, 1U, &greedy, nullptr, &res), "phi3 decode");
            CHECK(res.last_step_allocs == 0ULL, "phi3 decode 0 hot-path allocs");
            for (int v = 0; v < V; ++v) {
                CHECK(isfinite(res.logits[v]), "phi3 logit finite");
                if (pass == 0) {
                    ref_logits[v] = res.logits[v];
                } else {
                    CHECK(fabsf(res.logits[v] - ref_logits[v]) < 1e-3f,
                          "phi3 CPU vs Vulkan parity");
                }
            }
            CHECK_RC(velri_session_destroy(sess), "phi3 sess destroy");
            CHECK_RC(velri_program_destroy(prog), "phi3 prog destroy");
        }
        CHECK_RC(velri_model_destroy(m), "phi3 model destroy");
    }

    CHECK_RC(velri_ctx_destroy(ctx), "universal arch ctx destroy");
    printf("  [PASS] Wave 1: universal architectures (Qwen3 QK-Norm+YaRN, Gemma-3 4-norm+dual-RoPE+hybrid-SW, Phi-3 fused-QKV+GELU_EXACT/RELU, CPU & %s).\n",
           has_vk ? "Vulkan" : "CPU-only");
}

/* ---- Test 9: Wave 3 W8A8 Fast-Decode Elided-Slice, Wide-K (>2048) & D=256 Parity ---- */
static void test_wave3_w8a8_fast_decode_parity(void) {
    velri_ctx *ctx = nullptr;
    CHECK_RC(velri_ctx_create(nullptr, &ctx), "w8 fast ctx");

    bool has_vk = false;
    for (uint32_t d = 0U; d < velri_ctx_device_count(ctx); ++d) {
        velri_device_info di;
        if (velri_ctx_device_info(ctx, d, &di) == VELRI_RC_OK &&
            strcmp(di.backend_name, "vulkan") == 0) {
            has_vk = true;
            break;
        }
    }

    const struct {
        const char *label;
        velri_model_desc desc;
    } cases[] = {
        {
            "wide-K hd128 SiLU",
            {
                .arch = VELRI_ARCH_LLAMA,
                .vocab_size = 64U,
                .max_position_embeddings = 64U,
                .hidden_size = 2560U,
                .num_hidden_layers = 1U,
                .num_attention_heads = 20U,
                .num_key_value_heads = 4U,
                .head_dim = 128U,
                .intermediate_size = 2560U,
                .norm_eps = 1e-5f,
                .hidden_act = VELRI_ACTIVATION_SILU,
                .weight_type = VELRI_TYPE_W8A8,
                .rope_theta = 500000.0f,
                .rotary_dim = 128U,
                .rope_mode = VELRI_ROTARY_HALF,
            },
        },
        {
            "Gemma hd256 GeGLU clamp+escale",
            {
                .arch = VELRI_ARCH_LLAMA,
                .vocab_size = 64U,
                .max_position_embeddings = 64U,
                .hidden_size = 512U,
                .num_hidden_layers = 1U,
                .num_attention_heads = 2U,
                .num_key_value_heads = 2U,
                .head_dim = 256U,
                .intermediate_size = 1024U,
                .norm_eps = 1e-6f,
                .hidden_act = VELRI_ACTIVATION_GELU_TANH,
                .weight_type = VELRI_TYPE_W8A8,
                .rope_theta = 10000.0f,
                .rotary_dim = 256U,
                .rope_mode = VELRI_ROTARY_HALF,
                .embed_scale = 22.627417f,
                .mlp_clamp = 3.0f,
                .rms_unit_offset = true,
            },
        },
    };

    const char *cpu_json =
        "{\"model\":{\"store\":\"ram:0\",\"compute\":\"cpu:0\"},"
        "\"kv-quantization\":{\"k-bits\":16,\"v-bits\":16}}";
    const char *vk_json =
        "{\"model\":{\"store\":\"vram:0\",\"compute\":\"vulkan:0\"},"
        "\"kv-quantization\":{\"k-bits\":16,\"v-bits\":16}}";
    const int32_t prompt[4] = {3, 17, 29, 41};
    const int32_t dec_tok = 11;
    const velri_sampling_params greedy = {.temperature = 0.0f};

    for (size_t ci = 0U; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const velri_model_desc *md = &cases[ci].desc;
        velri_model *m = nullptr;
        CHECK_RC(velri_model_create_synthetic(ctx, md, &m), "w8 fast model");

        weight_pool f32_pool = {0};
        void *i8_ptrs[16] = {nullptr};
        uint32_t n_i8 = 0U;
        uint32_t seed = (uint32_t)(1200U + ci * 100U);
        const uint32_t V = md->vocab_size, D = md->hidden_size, I = md->intermediate_size;
        const uint32_t q_dim = md->num_attention_heads * md->head_dim;
        const uint32_t kv_dim = md->num_key_value_heads * md->head_dim;

        bind_w(m, &f32_pool, "model.embed_tokens.weight", (size_t)V * D, seed++, 0.08f, 0.0f);
        bind_w(m, &f32_pool, "model.layers.0.input_layernorm.weight", D, seed++, 0.05f, 1.0f);
        bind_w(m, &f32_pool, "model.layers.0.post_attention_layernorm.weight", D, seed++, 0.05f, 1.0f);
        bind_w(m, &f32_pool, "model.norm.weight", D, seed++, 0.05f, 1.0f);

        const struct {
            const char *name;
            uint32_t out_dim;
            uint32_t in_dim;
        } projs[] = {
            {"model.layers.0.self_attn.q_proj", q_dim, D},
            {"model.layers.0.self_attn.k_proj", kv_dim, D},
            {"model.layers.0.self_attn.v_proj", kv_dim, D},
            {"model.layers.0.self_attn.o_proj", D, q_dim},
            {"model.layers.0.mlp.gate_proj", I, D},
            {"model.layers.0.mlp.up_proj", I, D},
            {"model.layers.0.mlp.down_proj", D, I},
            {"lm_head", V, D},
        };
        for (size_t pi = 0U; pi < sizeof(projs) / sizeof(projs[0]); ++pi) {
            char wn[128], sn[128];
            snprintf(wn, sizeof(wn), "%s.weight", projs[pi].name);
            snprintf(sn, sizeof(sn), "%s.weight_scale", projs[pi].name);
            int8_t *w = alloc_i8_weights(i8_ptrs, &n_i8,
                                         (size_t)projs[pi].out_dim * projs[pi].in_dim, seed++);
            CHECK_RC(velri_model_bind_weight(m, wn, w, (size_t)projs[pi].out_dim * projs[pi].in_dim),
                     "w8 fast bind w");
            bind_w(m, &f32_pool, sn, projs[pi].out_dim, seed++, 0.0002f, 0.0008f);
        }

        /* Prefill chunk > 1 forces `last_row_only` SLICE_READ before final MLP, directly testing
         * `try_capture_fast_w8a8_decode`'s private `x_work` isolation against scratch aliasing. */
        velri_program_options cpu_po = {.placement_json = cpu_json,
                                        .placement_json_len = strlen(cpu_json),
                                        .max_ctx = 64U,
                                        .prefill_chunk_size = 8U};
        velri_program *p_cpu = nullptr;
        velri_session *s_cpu = nullptr;
        CHECK_RC(velri_program_prepare(ctx, m, &cpu_po, &p_cpu), "w8 fast cpu prog");
        CHECK_RC(velri_session_create(p_cpu, nullptr, &s_cpu), "w8 fast cpu sess");

        velri_step_result r_cpu = {0};
        CHECK_RC(velri_session_step(s_cpu, prompt, 4U, &greedy, nullptr, &r_cpu), "w8 cpu prefill");
        CHECK_RC(velri_session_step(s_cpu, &dec_tok, 1U, &greedy, nullptr, &r_cpu), "w8 cpu dec");
        float cpu_dec[64];
        memcpy(cpu_dec, r_cpu.logits, V * sizeof(float));
        int32_t cpu_tok = r_cpu.sampled_token;

        if (has_vk) {
            velri_program_options vk_po = {.placement_json = vk_json,
                                           .placement_json_len = strlen(vk_json),
                                           .max_ctx = 64U,
                                           .prefill_chunk_size = 8U};
            velri_program *p_vk = nullptr;
            velri_session *s_vk = nullptr;
            CHECK_RC(velri_program_prepare(ctx, m, &vk_po, &p_vk), "w8 fast vk prog");
            CHECK_RC(velri_session_create(p_vk, nullptr, &s_vk), "w8 fast vk sess");

            velri_step_result r_vk1 = {0}, r_vk2 = {0};
            CHECK_RC(velri_session_step(s_vk, prompt, 4U, &greedy, nullptr, &r_vk1), "w8 vk pre1");
            CHECK_RC(velri_session_step(s_vk, &dec_tok, 1U, &greedy, nullptr, &r_vk1), "w8 vk dec1");
            CHECK(r_vk1.last_step_allocs == 0ULL, "w8 fast vk decode 0 allocs");
            CHECK(r_vk1.last_step_graph_replays >= 1ULL, "w8 fast vk decode captured");
            float vk_dec1[64];
            memcpy(vk_dec1, r_vk1.logits, V * sizeof(float));
            int32_t vk_tok = r_vk1.sampled_token;

            /* Repeat after reset: bit-exact determinism proves zero SMEM/scratch aliasing race. */
            CHECK_RC(velri_session_reset(s_vk), "w8 vk reset");
            CHECK_RC(velri_session_step(s_vk, prompt, 4U, &greedy, nullptr, &r_vk2), "w8 vk pre2");
            CHECK_RC(velri_session_step(s_vk, &dec_tok, 1U, &greedy, nullptr, &r_vk2), "w8 vk dec2");

            float max_rep = max_abs_diff(vk_dec1, r_vk2.logits, V);
            float max_cpu = max_abs_diff(vk_dec1, cpu_dec, V);
            float max_mag = 0.0f;
            for (uint32_t v = 0U; v < V; ++v) {
                CHECK(isfinite(vk_dec1[v]), "w8 fast vk logit finite");
                if (fabsf(cpu_dec[v]) > max_mag) max_mag = fabsf(cpu_dec[v]);
            }
            CHECK(max_rep == 0.0f, "w8 fast vk decode deterministic across reset");
            CHECK(max_cpu <= 0.10f * (max_mag + 1.0f), "w8 fast vk vs cpu parity");
            CHECK(vk_tok == cpu_tok, "w8 fast vk vs cpu greedy token parity");

            CHECK_RC(velri_session_destroy(s_vk), "w8 vk sess destroy");
            CHECK_RC(velri_program_destroy(p_vk), "w8 vk prog destroy");
        }

        CHECK_RC(velri_session_destroy(s_cpu), "w8 cpu sess destroy");
        CHECK_RC(velri_program_destroy(p_cpu), "w8 cpu prog destroy");
        CHECK_RC(velri_model_destroy(m), "w8 fast model destroy");
        for (uint32_t j = 0U; j < n_i8; ++j) free(i8_ptrs[j]);
        pool_destroy(&f32_pool);
    }

    CHECK_RC(velri_ctx_destroy(ctx), "w8 fast ctx destroy");
    printf("  [PASS] Wave 3: W8A8 fast-decode elided-slice, wide-K (>2048), hd=128/256 & Gemma clamp parity (%s).\n",
           has_vk ? "CPU+Vulkan" : "CPU-only");
}

static char *read_text_file_alloc(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return nullptr;
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return nullptr;
    }
    long sz = ftell(f);
    if (sz <= 0 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return nullptr;
    }
    char *buf = (char *)malloc((size_t)sz + 1U);
    if (!buf) {
        fclose(f);
        return nullptr;
    }
    size_t got = fread(buf, 1U, (size_t)sz, f);
    fclose(f);
    if (got != (size_t)sz) {
        free(buf);
        return nullptr;
    }
    buf[sz] = '\0';
    if (out_len) *out_len = (size_t)sz;
    return buf;
}

static void test_runnable_example_config_dryrun(void) {
    const char *ver = velri_version_string();
    CHECK(ver != nullptr && ver[0] != '\0' && strchr(ver, '.') != nullptr,
          "velri_version_string returns semantic version");
    uint64_t t0 = velri_monotonic_ns();

    const char *path = VELRI_SOURCE_DIR "/examples/serve-dense.json";
    size_t json_len = 0U;
    char *json = read_text_file_alloc(path, &json_len);
    CHECK(json != nullptr && json_len > 0U, "read examples/serve-dense.json");

    velri_config *cfg = nullptr;
    char err[256] = {0};
    CHECK_RC(velri_config_parse(json, json_len, &cfg, err, sizeof(err)),
             "parse examples/serve-dense.json");
    velri_server_config scfg;
    CHECK_RC(velri_config_get_server(cfg, &scfg), "get server config from serve-dense.json");
    CHECK(strcmp(scfg.host, "127.0.0.1") == 0 && scfg.port == 8080U &&
              scfg.max_concurrent_requests == 1U && scfg.enable_thinking,
          "serve-dense.json server defaults match");
    velri_config_destroy(cfg);

    velri_ctx *ctx = nullptr;
    CHECK_RC(velri_ctx_create_from_json(nullptr, json, json_len, &ctx, err, sizeof(err)),
             "create ctx from serve-dense.json");

    velri_model_desc md = {
        .arch = VELRI_ARCH_LLAMA,
        .vocab_size = 64U,
        .max_position_embeddings = 4096U,
        .hidden_size = 64U,
        .num_hidden_layers = 2U,
        .num_attention_heads = 4U,
        .num_key_value_heads = 2U,
        .head_dim = 16U,
        .intermediate_size = 128U,
        .norm_eps = 1e-5f,
        .hidden_act = VELRI_ACTIVATION_SILU,
        .weight_type = VELRI_TYPE_F32,
        .rope_theta = 10000.0f,
        .rotary_dim = 16U,
        .rope_mode = VELRI_ROTARY_HALF,
    };
    velri_model *m = nullptr;
    CHECK_RC(velri_model_create_synthetic(ctx, &md, &m), "synthetic model for example dry-run");

    velri_program_options popts = {
        .max_ctx = 256U,
        .prefill_chunk_size = 64U,
        .placement_json = json,
        .placement_json_len = json_len,
        .dry_run = true,
    };
    velri_program *prog = nullptr;
    CHECK_RC(velri_program_prepare(ctx, m, &popts, &prog),
             "dry-run prepare examples/serve-dense.json");

    char inspect[2048] = {0};
    CHECK(velri_program_inspect(prog, inspect, sizeof(inspect)) > 0U,
          "inspect serve-dense.json dry-run program");
    velri_program_mem_report rep;
    CHECK_RC(velri_program_memory_report(prog, &rep), "memory report for serve-dense.json");
    CHECK(rep.num_devices >= 1U && rep.devices[0].weight_bytes > 0U,
          "serve-dense.json reports non-zero planned weights");

    CHECK_RC(velri_program_destroy(prog), "destroy serve-dense dry-run program");
    CHECK_RC(velri_model_destroy(m), "destroy serve-dense model");
    CHECK_RC(velri_ctx_destroy(ctx), "destroy serve-dense ctx");
    free(json);
    CHECK(velri_monotonic_ns() >= t0, "velri_monotonic_ns non-decreasing");
    printf("  [PASS] Runnable example config examples/serve-dense.json dry-run prepare & inspect.\n");
}

static void test_synthetic_model_disk_store_rejection(void) {
    velri_ctx *ctx = nullptr;
    CHECK_RC(velri_ctx_create(nullptr, &ctx), "create ctx for synthetic disk test");

    velri_model_desc md = {
        .arch = VELRI_ARCH_LLAMA,
        .vocab_size = 32U,
        .max_position_embeddings = 64U,
        .hidden_size = 32U,
        .num_hidden_layers = 1U,
        .num_attention_heads = 4U,
        .num_key_value_heads = 2U,
        .head_dim = 8U,
        .intermediate_size = 64U,
        .norm_eps = 1e-5f,
        .hidden_act = VELRI_ACTIVATION_SILU,
        .weight_type = VELRI_TYPE_F32,
        .rope_theta = 10000.0f,
        .rotary_dim = 8U,
        .rope_mode = VELRI_ROTARY_HALF,
    };
    velri_model *m = nullptr;
    CHECK_RC(velri_model_create_synthetic(ctx, &md, &m), "create synthetic llama for disk test");

    const char *disk_json = "{\"model\":{\"input-layer\":{\"store\":\"disk\"}}}";
    velri_program_options dry_opts = {
        .max_ctx = 16U,
        .prefill_chunk_size = 4U,
        .dry_run = true,
        .placement_json = disk_json,
        .placement_json_len = strlen(disk_json),
    };
    velri_program *dry_prog = nullptr;
    CHECK_RC(velri_program_prepare(ctx, m, &dry_opts, &dry_prog),
             "synthetic model with store='disk' supports dry_run");
    velri_program_mem_report rep;
    CHECK_RC(velri_program_memory_report(dry_prog, &rep), "synthetic dry_run mem report");
    CHECK(rep.disk_bytes == (size_t)md.vocab_size * (size_t)md.hidden_size * sizeof(float),
          "synthetic dry_run reports expected disk_bytes");
    CHECK(rep.ram_staging_bytes >= 8U * 4096U,
          "dry_run budgets the shared direct I/O pages");
    CHECK_RC(velri_program_destroy(dry_prog), "destroy synthetic dry_run prog");

    velri_program_options live_opts = {
        .max_ctx = 16U,
        .prefill_chunk_size = 4U,
        .dry_run = false,
        .placement_json = disk_json,
        .placement_json_len = strlen(disk_json),
    };
    velri_program *live_prog = nullptr;
    velri_rc rc = velri_program_prepare(ctx, m, &live_opts, &live_prog);
    CHECK(rc == VELRI_RC_ERR_UNSUPPORTED && live_prog == nullptr,
          "synthetic in-memory model rejects non-dry-run store='disk' with VELRI_RC_ERR_UNSUPPORTED");
    CHECK(strstr(velri_ctx_last_error(ctx), "file-backed") != nullptr,
          "synthetic store='disk' diagnostic explains file-backed requirement");

    CHECK_RC(velri_model_destroy(m), "destroy synthetic disk model");
    CHECK_RC(velri_ctx_destroy(ctx), "destroy synthetic disk ctx");
    printf("  [PASS] Synthetic in-memory model store='disk' dry-run & live UNSUPPORTED rejection.\n");
}

int main(void) {
    printf("=== Velri Engine Public C23 Runtime Suite ===\n");
    test_sampler_unit();
    test_cpu_pool_configuration();
    test_lifecycle_and_diagnostics();
    test_ctx_last_error_no_cross_thread_aba();
    test_gpt2_runtime_e2e();
    test_w8a8_model(false);
    test_w8a8_model(true);
    test_llama_auto_rope_and_cancellation();
    test_dual_plan_prefill_compute_and_vulkan();
    test_synthetic_f16_bf16_and_prefill_chunk_override();
    test_wave1_prefill_dryrun_and_config_strictness();
    test_wave7_prefix_rewind_and_paged_batching();
    test_wave1_universal_architectures();
    test_wave3_w8a8_fast_decode_parity();
    test_runnable_example_config_dryrun();
    test_synthetic_model_disk_store_rejection();
    printf("=== All Engine Runtime Tests PASSED ===\n");
    return 0;
}
