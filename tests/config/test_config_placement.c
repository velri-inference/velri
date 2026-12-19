#include "config/placement.h"
#include "formats/format.h"
#include "models/arch_registry.h"

#include <math.h>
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

#define CHECK_OK(st, msg)                                                                          \
    do {                                                                                           \
        velri_status _st = (st);                                                                   \
        if (_st != VELRI_OK) {                                                                     \
            fprintf(stderr, "FAIL [%s:%d]: %s (status=%d)\n", __FILE__, __LINE__, (msg),           \
                    (int)_st);                                                                     \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)

#define CHECK_RC(rc, msg)                                                                          \
    do {                                                                                           \
        velri_rc _rc = (rc);                                                                       \
        if (_rc != VELRI_RC_OK) {                                                                  \
            fprintf(stderr, "FAIL [%s:%d]: %s (rc=%d)\n", __FILE__, __LINE__, (msg), (int)_rc);    \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)

/* ---- 4. End-to-End JSON-Driven Hybrid GPT-2 Execution + Inspect ---- */

static float det_val(uint64_t seed, size_t idx, float scale) {
    uint64_t x = seed ^ ((uint64_t)idx * 0x9E3779B97F4A7C15ULL);
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31;
    double u = (double)(x >> 11) * (1.0 / 9007199254740992.0);
    return (float)((u * 2.0 - 1.0) * (double)scale);
}

static bool run_json_gpt2(velri_context *ctx, const velri_placement_plan *pplan, bool is_prefill,
                          const velri_model_params *meta, const int32_t *seq, size_t seq_len,
                          float *out_logits, velri_memory_report *out_rep) {
    velri_graph *g = nullptr;
    CHECK_OK(velri_graph_create(&g), "graph create");
    velri_manifest manifest;
    velri_manifest_init(&manifest);

    velri_model_builder *b = nullptr;
    velri_placement_builder_adapter ad = {
        .plan = pplan,
        .is_prefill = is_prefill,
    };
    CHECK_OK(velri_mb_create(g, &manifest, pplan->default_store_dev, pplan->default_compute_dev,
                             velri_placement_builder_cb, &ad, &b),
             "create builder");
    const velri_arch_ops *ops = velri_arch_find(VELRI_ARCH_GPT2);
    CHECK(ops && ops->build_graph, "registered GPT-2 graph builder");
    CHECK_OK(ops->build_graph(b, meta), "build gpt2 from placement plan");
    velri_mb_destroy(b);

    velri_plan *plan = nullptr;
    CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "prepare gpt2");

    /* Deterministically populate every weight in manifest (honoring cross-device `source_name`
     * for replicated tied weights such as wte on ram:0 + lm_head on vulkan:0). */
    float **w_bufs = (float **)calloc(manifest.num_weights, sizeof(float *));
    CHECK(w_bufs != nullptr, "w_bufs");
    for (uint32_t i = 0U; i < manifest.num_weights; ++i) {
        const velri_manifest_entry *e = &manifest.weights[i];
        size_t n = 1U;
        for (uint32_t d = 0U; d < e->rank; ++d) n *= e->dims[d];
        const float *bind_ptr = nullptr;
        if (e->source_name[0] != '\0') {
            for (uint32_t j = 0U; j < i; ++j) {
                if (strcmp(manifest.weights[j].name, e->source_name) == 0) {
                    bind_ptr = w_bufs[j];
                    break;
                }
            }
            CHECK(bind_ptr != nullptr, "tied weight source_name must resolve to earlier entry");
        } else {
            w_bufs[i] = (float *)malloc(n * sizeof(float));
            CHECK(w_bufs[i] != nullptr, "w_buf");
            uint64_t seed = 0xCAFE0001ULL + (uint64_t)i * 131U;
            for (size_t k = 0U; k < n; ++k) {
                w_bufs[i][k] = det_val(seed, k, 0.04f);
            }
            bind_ptr = w_bufs[i];
        }
        CHECK_OK(velri_plan_bind_weight_host(plan, e->storage_id, bind_ptr, n * sizeof(float)),
                 "bind weight");
    }

    if (out_rep) {
        CHECK_OK(velri_plan_memory_report(plan, out_rep), "memory report");
    }

    velri_slot *slot = nullptr;
    CHECK_OK(velri_slot_create(plan, &slot), "slot create");
    int32_t *toks = (int32_t *)calloc(meta->max_seq_len, sizeof(int32_t));
    CHECK(toks != nullptr, "toks");
    memcpy(toks, seq, seq_len * sizeof(int32_t));
    CHECK_OK(velri_slot_bind_host(slot, manifest.token_ids_in, toks,
                                  meta->max_seq_len * sizeof(int32_t)),
             "bind in");
    CHECK_OK(velri_slot_bind_host(slot, manifest.logits_out, out_logits,
                                  meta->vocab_size * sizeof(float)),
             "bind out");

    velri_step_params sp = {
        .has_pos_offset = true, .pos_offset_override = 0U,
        .has_seq_len = true, .seq_len_override = seq_len,
        .has_kv_len = true, .kv_len_override = 0U,
    };
    CHECK_OK(velri_slot_run(slot, &sp, nullptr), "slot run");
    CHECK(velri_slot_last_run_allocs(slot) == 0U, "0 hot-path allocs");

    free(toks);
    velri_slot_destroy(slot);
    velri_plan_destroy(plan);
    for (uint32_t i = 0U; i < manifest.num_weights; ++i) free(w_bufs[i]);
    free(w_bufs);
    velri_manifest_destroy(&manifest);
    velri_graph_destroy(g);
    return ad.distinct_compute;
}

static void test_json_driven_gpt2_hybrid(velri_context *ctx, velri_device_id cpu_dev, bool has_vk,
                                         velri_device_id vk_dev) {
    const velri_model_params meta = {
        .vocab_size = 128U,
        .max_position_embeddings = 32U,
        .hidden_size = 64U,
        .num_hidden_layers = 4U,
        .num_attention_heads = 4U,
        .num_key_value_heads = 4U,
        .head_dim = 16U,
        .intermediate_size = 256U,
        .norm_eps = 1e-5f,
        .hidden_act = VELRI_ACT_GELU_TANH,
        .tie_word_embeddings = true,
        .qkv_bias = true,
        .o_bias = true,
        .mlp_bias = true,
        .fused_qkv = true,
        .dtype = VELRI_DTYPE_F32,
        .max_seq_len = 8U,
        .max_ctx = 32U,
        .latent_kv = false,
    };
    const int32_t seq[4] = {3, 41, 12, 99};

    /* Baseline pure CPU JSON config. */
    const char *cpu_json = "{\"model\":{\"store\":\"ram:0\",\"compute\":\"cpu:0\"}}";
    velri_engine_config cpu_cfg;
    velri_engine_config_init(&cpu_cfg);
    char err[VELRI_CFG_ERR_MAX] = {0};
    CHECK_OK(velri_engine_config_parse(cpu_json, strlen(cpu_json), &cpu_cfg, err, sizeof(err)),
             "parse cpu json");
    velri_placement_plan cpu_pplan;
    CHECK_OK(velri_placement_plan_bind(&cpu_cfg, ctx, cpu_dev, &cpu_pplan, err, sizeof(err)),
             "bind cpu pplan");

    float *cpu_logits = (float *)calloc(meta.vocab_size, sizeof(float));
    CHECK(cpu_logits != nullptr, "cpu_logits");
    velri_memory_report cpu_rep;
    CHECK(!run_json_gpt2(ctx, &cpu_pplan, false, &meta, seq, 4U, cpu_logits, &cpu_rep),
          "pure CPU graph uses one compute placement");

    char inspect_buf[4096];
    size_t ilen = velri_placement_format_inspect(&cpu_pplan, meta.num_hidden_layers, &cpu_rep,
                                                 inspect_buf, sizeof(inspect_buf));
    CHECK(ilen > 0U && strstr(inspect_buf, "Memory Plan:") != nullptr, "inspect format cpu");

    if (has_vk) {
        /* Hybrid JSON: layers 0-1 on vulkan:0, layers 2-3 dense-mlp split (decode=cpu, prefill=vk),
         * input-layer & kv-cache stored in ram:0. */
        const char *hyb_json =
            "{"
            "  \"model\": {"
            "    \"store\": \"vram:0\","
            "    \"compute\": \"vulkan:0\","
            "    \"input-layer\": { \"store\": \"ram:0\" },"
            "    \"hidden-layers\": {"
            "      \"attention\": { \"kv-cache\": { \"store\": \"ram:0\" } },"
            "      \"2-3\": {"
            "        \"dense-mlp\": {"
            "          \"store\": \"ram:0\","
            "          \"compute\": \"cpu:0\","
            "          \"prefill-compute\": \"vulkan:0\""
            "        }"
            "      }"
            "    }"
            "  }"
            "}";
        velri_engine_config hyb_cfg;
        velri_engine_config_init(&hyb_cfg);
        CHECK_OK(velri_engine_config_parse(hyb_json, strlen(hyb_json), &hyb_cfg, err, sizeof(err)),
                 "parse hybrid json");
        CHECK_OK(velri_engine_config_validate_layers(&hyb_cfg, meta.num_hidden_layers, true, err,
                                                     sizeof(err)),
                 "validate hybrid layers");
        velri_placement_plan hyb_pplan;
        CHECK_OK(velri_placement_plan_bind(&hyb_cfg, ctx, vk_dev, &hyb_pplan, err, sizeof(err)),
                 "bind hybrid pplan");

        float *dec_logits = (float *)calloc(meta.vocab_size, sizeof(float));
        float *pre_logits = (float *)calloc(meta.vocab_size, sizeof(float));
        CHECK(dec_logits && pre_logits, "hyb logits");
        velri_memory_report dec_rep, pre_rep;
        CHECK(run_json_gpt2(ctx, &hyb_pplan, false, &meta, seq, 4U, dec_logits, &dec_rep),
              "hybrid graph uses distinct dense-mlp compute placement");
        run_json_gpt2(ctx, &hyb_pplan, true, &meta, seq, 4U, pre_logits, &pre_rep);

        CHECK(dec_rep.ram_staging_bytes == 0U && pre_rep.ram_staging_bytes == 0U,
              "0 B ram_staging on CPU<->Vulkan hybrid");
        CHECK(dec_rep.devices[vk_dev].state_bytes == 0U &&
                  dec_rep.devices[cpu_dev].state_bytes > 0U,
              "kv-cache stored on ram:0 (cpu_dev)");
        /* input-layer.store=ram:0 runs GATHER locally on cpu:0 — must NOT stage wte into VRAM scratch! */
        const size_t wte_bytes = (size_t)meta.vocab_size * meta.hidden_size * sizeof(float);
        CHECK(dec_rep.devices[vk_dev].scratch_packed_bytes < wte_bytes,
              "store-local input-layer avoids staging wte table into Vulkan scratch");

        double max_dec = 0.0, max_pre = 0.0;
        for (uint32_t i = 0U; i < meta.vocab_size; ++i) {
            double dd = fabs((double)dec_logits[i] - (double)cpu_logits[i]);
            double dp = fabs((double)pre_logits[i] - (double)cpu_logits[i]);
            if (dd > max_dec) max_dec = dd;
            if (dp > max_pre) max_pre = dp;
        }
        CHECK(max_dec < 1e-4 && max_pre < 1e-4, "hybrid JSON GPT-2 logits match pure CPU");

        ilen = velri_placement_format_inspect(&hyb_pplan, meta.num_hidden_layers, &dec_rep,
                                              inspect_buf, sizeof(inspect_buf));
        CHECK(ilen > 0U && strstr(inspect_buf, "layers[2..3].dense-mlp") != nullptr,
              "inspect groups layers[2..3]");
        printf("  [PASS] JSON-driven hybrid GPT-2 (decode err=%.2e | prefill err=%.2e | "
               "ram_staging=0 B)\n",
               max_dec, max_pre);

        free(dec_logits);
        free(pre_logits);
        velri_engine_config_destroy(&hyb_cfg);
    } else {
        printf("  [PASS] JSON-driven CPU GPT-2 (vulkan skipped in this build)\n");
    }

    free(cpu_logits);
    velri_engine_config_destroy(&cpu_cfg);
}

static void test_format_registry(void) {
    const velri_format_vtable *exl3 = velri_format_find("exl3");
    CHECK(exl3 != nullptr && exl3->name != nullptr && strcmp(exl3->name, "exl3") == 0,
          "built-in exl3 format vtable");
    const uint8_t magic_ok[24] = {16U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, '{', '"', 'a', '.',
                                  't', 'r', 'e', 'l', 'l', 'i', 's', '"', ':', '{', '}', '}'};
    const uint8_t magic_no[4] = {'G', 'G', 'U', 'F'};
    CHECK(velri_format_probe(magic_ok, sizeof(magic_ok)) == exl3,
          "probe matching safetensors/EXL3 magic");
    CHECK(velri_format_probe(magic_no, sizeof(magic_no)) == nullptr, "probe non-matching magic");
    printf("  [PASS] static built-in format table (exl3 vtable, probe)\n");
}

static void test_prefill_chunk_precedence(bool has_vk) {
    char err[256] = {0};
    const velri_model_desc md = {
        .arch = VELRI_ARCH_GPT2,
        .vocab_size = 64U,
        .max_position_embeddings = 1024U,
        .hidden_size = 32U,
        .num_hidden_layers = 2U,
        .num_attention_heads = 2U,
        .num_key_value_heads = 2U,
        .head_dim = 16U,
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

    /* Single-device CPU precedence: explicit program prefill-chunk-size overrides context preferred. */
    {
        const char *ctx_json =
            "{\"backends\":{\"cpu\":{\"threads\":2,\"prefill-chunk-size\":128}}}";
        velri_ctx *rt_ctx = nullptr;
        CHECK_RC(velri_ctx_create_from_json(nullptr, ctx_json, strlen(ctx_json), &rt_ctx, err,
                                            sizeof(err)),
                 "create cpu prefill-chunk ctx");
        velri_model *m = nullptr;
        CHECK_RC(velri_model_create_synthetic(rt_ctx, &md, &m), "create synthetic gpt2");

        const char *p_inherit = "{\"model\":{\"store\":\"ram:0\",\"compute\":\"cpu:0\"}}";
        velri_program *prog = nullptr;
        velri_program_options popts = {
            .dry_run = true,
            .placement_json = p_inherit,
            .placement_json_len = strlen(p_inherit),
        };
        CHECK_RC(velri_program_prepare(rt_ctx, m, &popts, &prog), "prepare cpu inherit chunk");
        velri_program_mem_report rep;
        CHECK_RC(velri_program_memory_report(prog, &rep), "report cpu inherit chunk");
        CHECK(rep.prefill_chunk_size == 128U,
              "program without explicit prefill-chunk-size uses context preferred (128)");
        CHECK_RC(velri_program_destroy(prog), "destroy cpu inherit prog");

        const char *p_override =
            "{\"model\":{\"store\":\"ram:0\",\"compute\":\"cpu:0\"},"
            "\"backends\":{\"cpu\":{\"prefill-chunk-size\":512}}}";
        popts.placement_json = p_override;
        popts.placement_json_len = strlen(p_override);
        CHECK_RC(velri_program_prepare(rt_ctx, m, &popts, &prog), "prepare cpu override chunk");
        CHECK_RC(velri_program_memory_report(prog, &rep), "report cpu override chunk");
        CHECK(rep.prefill_chunk_size == 512U,
              "explicit program backends.cpu.prefill-chunk-size=512 overrides context 128");
        CHECK_RC(velri_program_destroy(prog), "destroy cpu override prog");

        CHECK_RC(velri_model_destroy(m), "destroy synthetic gpt2");
        CHECK_RC(velri_ctx_destroy(rt_ctx), "destroy cpu prefill-chunk ctx");
    }

    if (has_vk) {
        /* Multi-device precedence (context vulkan=128, program cpu=512 -> 512): an explicit
         * program-level `backends.<x>.prefill-chunk-size` beats every device's preferred value. */
        const char *ctx_json =
            "{\"backends\":{\"cpu\":{\"threads\":2},\"vulkan\":{\"prefill-chunk-size\":128}}}";
        velri_ctx *rt_ctx = nullptr;
        CHECK_RC(velri_ctx_create_from_json(nullptr, ctx_json, strlen(ctx_json), &rt_ctx, err,
                                            sizeof(err)),
                 "create hybrid prefill-chunk ctx");
        velri_model *m = nullptr;
        CHECK_RC(velri_model_create_synthetic(rt_ctx, &md, &m), "create synthetic hybrid gpt2");

        const char *p_cpu_exp =
            "{"
            "  \"model\": {"
            "    \"store\": \"vram:0\","
            "    \"compute\": \"vulkan:0\","
            "    \"hidden-layers\": {"
            "      \"dense-mlp\": { \"store\": \"ram:0\", \"compute\": \"cpu:0\" }"
            "    }"
            "  },"
            "  \"backends\": { \"cpu\": { \"prefill-chunk-size\": 512 } }"
            "}";
        velri_program *prog = nullptr;
        velri_program_options popts = {
            .dry_run = true,
            .placement_json = p_cpu_exp,
            .placement_json_len = strlen(p_cpu_exp),
        };
        CHECK_RC(velri_program_prepare(rt_ctx, m, &popts, &prog), "prepare hybrid cpu=512");
        velri_program_mem_report rep;
        CHECK_RC(velri_program_memory_report(prog, &rep), "report hybrid cpu=512");
        CHECK(rep.prefill_chunk_size == 512U,
              "context vulkan=128 + program cpu=512 resolves to 512 (explicit beats preferred)");
        CHECK_RC(velri_program_destroy(prog), "destroy hybrid cpu=512");

        /* Without program overrides, device preferred chunk (vulkan=128) applies. */
        const char *p_no_exp =
            "{"
            "  \"model\": {"
            "    \"store\": \"vram:0\","
            "    \"compute\": \"vulkan:0\","
            "    \"hidden-layers\": {"
            "      \"dense-mlp\": { \"store\": \"ram:0\", \"compute\": \"cpu:0\" }"
            "    }"
            "  }"
            "}";
        popts.placement_json = p_no_exp;
        popts.placement_json_len = strlen(p_no_exp);
        CHECK_RC(velri_program_prepare(rt_ctx, m, &popts, &prog), "prepare hybrid preferred");
        CHECK_RC(velri_program_memory_report(prog, &rep), "report hybrid preferred");
        CHECK(rep.prefill_chunk_size == 128U,
              "hybrid without program override uses context preferred vulkan=128");
        CHECK_RC(velri_program_destroy(prog), "destroy hybrid preferred");

        /* With both program overrides active, minimum across explicit overrides applies (256). */
        const char *p_both_exp =
            "{"
            "  \"model\": {"
            "    \"store\": \"vram:0\","
            "    \"compute\": \"vulkan:0\","
            "    \"hidden-layers\": {"
            "      \"dense-mlp\": { \"store\": \"ram:0\", \"compute\": \"cpu:0\" }"
            "    }"
            "  },"
            "  \"backends\": {"
            "    \"cpu\": { \"prefill-chunk-size\": 512 },"
            "    \"vulkan\": { \"prefill-chunk-size\": 256 }"
            "  }"
            "}";
        popts.placement_json = p_both_exp;
        popts.placement_json_len = strlen(p_both_exp);
        CHECK_RC(velri_program_prepare(rt_ctx, m, &popts, &prog), "prepare hybrid both explicit");
        CHECK_RC(velri_program_memory_report(prog, &rep), "report hybrid both explicit");
        CHECK(rep.prefill_chunk_size == 256U,
              "hybrid with both explicit overrides takes min(512, 256) == 256");
        CHECK_RC(velri_program_destroy(prog), "destroy hybrid both explicit");

        CHECK_RC(velri_model_destroy(m), "destroy synthetic hybrid gpt2");
        CHECK_RC(velri_ctx_destroy(rt_ctx), "destroy hybrid prefill-chunk ctx");
        printf("  [PASS] prefill-chunk-size precedence (context vulkan=128 + program cpu=512 -> 512)\n");
    } else {
        printf("  [PASS] prefill-chunk-size precedence (CPU; vulkan skipped in this build)\n");
    }
}

int main(void) {
    printf("=== Velri Config & Cascading Placement Suite ===\n");
    test_format_registry();

    const velri_backend_option c_opts[] = {
        {.backend_name = "cpu", .key = "threads", .value = "4"},
    };
    velri_context_config ccfg = {
        .options = c_opts,
        .num_options = 1U,
    };
    velri_context *ctx = nullptr;
    CHECK_OK(velri_context_create(&ccfg, &ctx), "ctx create");

    velri_device_id cpu_dev = 0U, vk_dev = 0U;
    CHECK_OK(velri_context_find_device(ctx, "cpu", 0U, &cpu_dev), "find cpu");
    bool has_vk = (velri_context_find_device(ctx, "vulkan", 0U, &vk_dev) == VELRI_OK);

    test_json_driven_gpt2_hybrid(ctx, cpu_dev, has_vk, vk_dev);
    test_prefill_chunk_precedence(has_vk);

    velri_context_destroy(ctx);
    printf("=== Config & Placement Suite PASSED ===\n");
    return 0;
}
