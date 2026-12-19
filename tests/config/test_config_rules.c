#include "config/placement.h"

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

static void test_example_configs_and_cascade(velri_context *ctx, velri_device_id cpu_dev,
                                             bool has_vk, velri_device_id vk_dev) {
    char err[VELRI_CFG_ERR_MAX] = {0};

    const char *dense_txt =
        "{"
        "  \"model\": {"
        "    \"path\": \"models/qwen3.8-27b/model.vtq\","
        "    \"compute\": \"vulkan:0\","
        "    \"store\": \"vram:0\","
        "    \"input-layer\": { \"store\": \"ram:0\" },"
        "    \"hidden-layers\": {"
        "      \"dense-mlp\": {"
        "        \"compute\": \"cpu:0\","
        "        \"store\": \"ram:0\","
        "        \"prefill-compute\": \"vulkan:0\""
        "      },"
        "      \"36-63\": {"
        "        \"dense-mlp\": {"
        "          \"compute\": \"vulkan:0\","
        "          \"store\": \"vram:0\""
        "        }"
        "      }"
        "    },"
        "    \"sampling\": {"
        "      \"temperature\": 0.6,"
        "      \"top-p\": 0.95,"
        "      \"top-k\": 20,"
        "      \"min-p\": 0.0"
        "    }"
        "  },"
        "  \"chat-template\": {"
        "    \"name\": \"chatml\","
        "    \"kwargs\": { \"enable_thinking\": false }"
        "  },"
        "  \"context\": { \"size\": 262144 },"
        "  \"kv-quantization\": { \"k-bits\": 16, \"v-bits\": 16 },"
        "  \"backends\": {"
        "    \"vulkan\": { \"prefill-chunk-size\": 512 },"
        "    \"cpu\": { \"threads\": 16, \"reserve-cores\": 1, \"affinity\": \"auto\" }"
        "  },"
        "  \"disk\": { \"io-threads\": 4, \"prefetch-mib\": 96 },"
        "  \"server\": { \"host\": \"127.0.0.1\", \"port\": 8080, \"max-concurrent-requests\": 4 },"
        "  \"attention-mechanism\": \"auto\""
        "}";

    velri_engine_config dense_cfg;
    velri_engine_config_init(&dense_cfg);
    CHECK_OK(velri_engine_config_parse(dense_txt, strlen(dense_txt), &dense_cfg, err, sizeof(err)),
             "parse implemented dense config");

    CHECK(strcmp(dense_cfg.model_path, "models/qwen3.8-27b/model.vtq") == 0, "dense model path");
    CHECK(dense_cfg.context_size == 262144U, "dense context size");
    CHECK(strcmp(dense_cfg.chat_template_name, "chatml") == 0 &&
              !dense_cfg.chat_template_enable_thinking,
          "chat-template name and enable_thinking parsed");
    CHECK(dense_cfg.disk_prefetch_mib == 96U, "fixed prefetch window");
    CHECK(dense_cfg.disk_io_threads == 4U, "disk io threads");
    CHECK(dense_cfg.server_max_concurrent_requests == 4U, "server concurrency");
    const char *d_thr = velri_engine_config_find_backend_opt(&dense_cfg, "cpu", "threads");
    const char *d_res = velri_engine_config_find_backend_opt(&dense_cfg, "cpu", "reserve-cores");
    const char *d_vkc = velri_engine_config_find_backend_opt(&dense_cfg, "vulkan", "prefill-chunk-size");
    CHECK(d_thr && strcmp(d_thr, "16") == 0 && d_res && strcmp(d_res, "1") == 0,
          "dense cpu backend cfg");
    CHECK(d_vkc && strcmp(d_vkc, "512") == 0, "dense vk chunk");
    CHECK(velri_engine_config_find_backend_opt(&dense_cfg, "vulkan", "prefill-matmul-bits") == nullptr,
          "default matmul precision");
    CHECK(velri_engine_config_find_backend_opt(&dense_cfg, "vulkan", "prefill-attention-bits") == nullptr,
          "default attention precision");
    CHECK(dense_cfg.kv_k_bits == 16U && dense_cfg.kv_v_bits == 16U, "dense kv quant 16/16");
    CHECK(dense_cfg.attn_mechanism == VELRI_ATTN_MECH_AUTO, "dense attn mech");
    {
        const char *def_kv_json = "{\"model\":{}}";
        velri_engine_config def_kv_cfg;
        velri_engine_config_init(&def_kv_cfg);
        CHECK_OK(velri_engine_config_parse(def_kv_json, strlen(def_kv_json), &def_kv_cfg, err,
                                           sizeof(err)),
                 "parse default kv-quantization config");
        CHECK(def_kv_cfg.kv_k_bits == 0U && def_kv_cfg.kv_v_bits == 0U,
              "omitted kv-quantization parses as 0/0 (defaults to F16 at prepare time)");
        velri_engine_config_destroy(&def_kv_cfg);

        const char *f32_kv_json =
            "{\"model\":{},\"kv-quantization\":{\"k-bits\":32,\"v-bits\":32}}";
        velri_engine_config f32_kv_cfg;
        velri_engine_config_init(&f32_kv_cfg);
        CHECK_OK(velri_engine_config_parse(f32_kv_json, strlen(f32_kv_json), &f32_kv_cfg, err,
                                           sizeof(err)),
                 "parse explicit F32 kv-quantization 32/32");
        CHECK(f32_kv_cfg.kv_k_bits == 32U && f32_kv_cfg.kv_v_bits == 32U,
              "explicit kv quant 32/32");
        velri_engine_config_destroy(&f32_kv_cfg);
    }
    {
        const char *lkv_json = "{\"model\":{},\"attention-mechanism\":\"latent-kv\"}";
        velri_engine_config lkv_cfg;
        velri_engine_config_init(&lkv_cfg);
        CHECK_OK(velri_engine_config_parse(lkv_json, strlen(lkv_json), &lkv_cfg, err, sizeof(err)),
                 "parse latent-kv attention-mechanism");
        CHECK(lkv_cfg.attn_mechanism == VELRI_ATTN_MECH_LATENT_KV, "latent-kv attn mech");
        velri_engine_config_destroy(&lkv_cfg);
    }
    CHECK(fabsf(dense_cfg.sampling.temperature - 0.6f) < 1e-5f && dense_cfg.sampling.top_k == 20U,
          "dense sampling cfg");

    /* Strict vs non-strict layer range validation. */
    CHECK(velri_engine_config_validate_layers(&dense_cfg, 16U, true, err, sizeof(err)) ==
              VELRI_ERR_INVALID,
          "strict validation rejects selector 36-63 for 16-layer model");
    CHECK_OK(velri_engine_config_validate_layers(&dense_cfg, 16U, false, err, sizeof(err)),
             "non-strict allows out-of-range selector");
    CHECK_OK(velri_engine_config_validate_layers(&dense_cfg, 64U, true, err, sizeof(err)),
             "strict passes for 64-layer model");

    if (has_vk) {
        velri_placement_plan plan;
        CHECK_OK(velri_placement_plan_bind(&dense_cfg, ctx, vk_dev, &plan, err, sizeof(err)),
                 "bind dense plan");

        velri_resolved_placement r;
        /* input-layer is store-only & store-local: store=ram:0 -> compute=cpu:0, prefill=cpu:0 */
        CHECK_OK(velri_placement_resolve(&plan, "input-layer", -1, &r, err, sizeof(err)),
                 "resolve input-layer");
        CHECK(r.store_dev == cpu_dev && r.compute_dev == cpu_dev && r.prefill_dev == cpu_dev &&
                  strcmp(r.compute_source, "store-local") == 0,
              "input-layer executes locally on its store device");

        /* layer 0 dense-mlp: store=ram:0, compute=cpu:0, prefill=vulkan:0 */
        CHECK_OK(velri_placement_resolve(&plan, "hidden-layers/dense-mlp", 0, &r, err, sizeof(err)),
                 "resolve l0 mlp");
        CHECK(r.store_dev == cpu_dev && r.compute_dev == cpu_dev && r.prefill_dev == vk_dev,
              "l0 dense-mlp split prefill/decode");

        /* layer 36 dense-mlp: selector 36-63 overrides store=vram:0, compute=vulkan:0 */
        CHECK_OK(
            velri_placement_resolve(&plan, "hidden-layers/dense-mlp", 36, &r, err, sizeof(err)),
            "resolve l36 mlp");
        CHECK(r.store_dev == vk_dev && r.store_spec.kind == VELRI_LOC_VRAM &&
                  r.store_spec.local_index == 0U && r.compute_dev == vk_dev &&
                  r.prefill_dev == vk_dev,
              "l36 dense-mlp selector wins with vram:0 store");
        CHECK(strstr(r.compute_source, "[36-63]") != nullptr, "provenance records [36-63]");

        char dense_inspect[8192];
        size_t dlen = velri_placement_format_inspect(&plan, 64U, nullptr, dense_inspect,
                                                     sizeof(dense_inspect));
        CHECK(dlen > 0U && strstr(dense_inspect, "store=vram:0") != nullptr &&
                  strstr(dense_inspect, "layers[0..35].dense-mlp") != nullptr &&
                  strstr(dense_inspect, "layers[36..63].dense-mlp") != nullptr,
              "inspect displays vram:0 and dense selector groups");
    }

    /* Unimplemented scopes/fields and disallowed `store: "disk"` scopes must be rejected at parse time. */
    const char *unsup_cases[] = {
        "{\"model\":{\"store\":\"disk\",\"compute\":\"cpu:0\"}}",
        "{\"model\":{\"lm-head\":{\"store\":\"disk\"}}}",
        "{\"model\":{\"hidden-layers\":{\"store\":\"disk\"}}}",
        "{\"model\":{\"hidden-layers\":{\"attention\":{\"store\":\"disk\"}}}}",
        "{\"model\":{\"hidden-layers\":{\"attention\":{\"kv-cache\":{\"store\":\"disk\"}}}}}",
        "{\"model\":{\"hidden-layers\":{\"attention\":{\"indexer\":{\"store\":\"disk\"}}}}}",
        "{\"model\":{\"hidden-layers\":{\"attention\":{\"indexer\":{\"keys\":{\"store\":\"disk\"}}}}}}",
        "{\"model\":{\"hidden-layers\":{\"dense-mlp\":{\"store\":\"disk\"}}}}",
        "{\"model\":{\"hidden-layers\":{\"moe\":{\"store\":\"disk\"}}}}",
        "{\"model\":{\"hidden-layers\":{\"moe\":{\"routed-experts\":{\"store\":\"disk\"}}}}}",
        "{\"model\":{\"hidden-layers\":{\"moe\":{\"shared-expert\":{\"store\":\"disk\"}}}}}",
        "{\"model\":{\"hidden-layers\":{\"gdn\":{\"store\":\"disk\"}}}}",
        "{\"model\":{\"hidden-layers\":{\"conv\":{\"store\":\"ram:0\"}}}}",
        "{\"model\":{},\"kv-quantization\":{\"k-bits\":8,\"v-bits\":5}}",
        "{\"model\":{},\"kv-quantization\":{\"k-bits\":8,\"v-bits\":8}}",
        "{\"model\":{},\"kv-quantization\":{\"k-bits\":16,\"v-bits\":32}}",
        "{\"model\":{},\"kv-quantization\":{\"k-bits\":32,\"v-bits\":16}}",
        "{\"model\":{},\"kv-quantization\":{\"k-bits\":16}}",
        "{\"model\":{},\"kv-quantization\":{\"k-bits\":32}}",
    };
    for (size_t i = 0U; i < sizeof(unsup_cases) / sizeof(unsup_cases[0]); ++i) {
        velri_engine_config ucfg;
        velri_engine_config_init(&ucfg);
        velri_status ust =
            velri_engine_config_parse(unsup_cases[i], strlen(unsup_cases[i]), &ucfg, err, sizeof(err));
        CHECK(ust == VELRI_ERR_UNSUPPORTED,
              "unimplemented config feature/scope or disallowed disk scope rejected with VELRI_ERR_UNSUPPORTED");
        velri_engine_config_destroy(&ucfg);
    }

    /* New scopes (`ple`, `ple.table`, `moe`, `moe.routed-experts`, `moe.shared-expert`, `gdn`,
     * `attention.indexer`, `attention.indexer.keys`) and `store: "disk"` on allowed scopes. */
    {
        const char *qwen4_json =
            "{"
            "  \"model\": {"
            "    \"compute\": \"cpu:0\","
            "    \"store\": \"ram:0\","
            "    \"input-layer\": { \"store\": \"disk\" },"
            "    \"ple\": {"
            "      \"compute\": \"cpu:0\","
            "      \"table\": { \"store\": \"disk\" }"
            "    },"
            "    \"hidden-layers\": {"
            "      \"attention\": {"
            "        \"indexer\": { \"store\": \"ram:0\", \"compute\": \"cpu:0\", \"keys\": { \"store\": \"ram:0\" } }"
            "      },"
            "      \"moe\": {"
            "        \"store\": \"ram:0\","
            "        \"compute\": \"cpu:0\","
            "        \"routed-experts\": { \"store\": \"ram:0\", \"compute\": \"cpu:0\" },"
            "        \"shared-expert\": { \"store\": \"ram:0\", \"compute\": \"cpu:0\" }"
            "      },"
            "      \"gdn\": { \"store\": \"ram:0\", \"compute\": \"cpu:0\" },"
            "      \"2-3\": {"
            "        \"moe\": { \"routed-experts\": { \"store\": \"ram:0\", \"compute\": \"cpu:0\" } },"
            "        \"gdn\": { \"store\": \"ram:0\", \"compute\": \"cpu:0\" }"
            "      }"
            "    }"
            "  },"
            "  \"disk\": { \"io-threads\": 4 }"
            "}";
        velri_engine_config qcfg;
        velri_engine_config_init(&qcfg);
        CHECK_OK(velri_engine_config_parse(qwen4_json, strlen(qwen4_json), &qcfg, err, sizeof(err)),
                 "parse Qwen4-style disk + ple + moe + gdn + indexer config");
        CHECK(qcfg.disk_prefetch_mib == 0U, "adaptive prefetch by default");
        CHECK(qcfg.disk_io_threads == 4U, "disk io-threads parsed");

        velri_placement_plan qplan;
        CHECK_OK(velri_placement_plan_bind(&qcfg, ctx, cpu_dev, &qplan, err, sizeof(err)),
                 "bind Qwen4-style config");

        velri_resolved_placement qr;
        CHECK_OK(velri_placement_resolve(&qplan, "input-layer", -1, &qr, err, sizeof(err)),
                 "resolve input-layer disk");
        CHECK(qr.store_is_disk && qr.store_spec.kind == VELRI_LOC_DISK &&
                  qr.compute_dev == cpu_dev && qr.store_dev == cpu_dev,
              "input-layer store=disk resolves store_is_disk=true and store_dev=compute_dev");
        char fmt_disk[16] = {0};
        velri_device_spec_format(&qr.store_spec, fmt_disk, sizeof(fmt_disk));
        CHECK(strcmp(fmt_disk, "disk") == 0, "velri_device_spec_format formats VELRI_LOC_DISK as disk");

        CHECK_OK(velri_placement_resolve(&qplan, "ple", -1, &qr, err, sizeof(err)), "resolve ple");
        CHECK(!qr.store_is_disk && qr.store_dev == cpu_dev && qr.compute_dev == cpu_dev,
              "ple projections remain on default store while ple.table is on disk");
        CHECK_OK(velri_placement_resolve(&qplan, "ple/table", -1, &qr, err, sizeof(err)),
                 "resolve ple/table disk");
        CHECK(qr.store_is_disk && qr.store_spec.kind == VELRI_LOC_DISK &&
                  qr.compute_dev == cpu_dev && qr.store_dev == cpu_dev,
              "ple/table resolves store=disk");

        CHECK_OK(velri_placement_resolve(&qplan, "hidden-layers/moe/routed-experts", 2, &qr, err,
                                         sizeof(err)),
                 "resolve layer 2 moe/routed-experts");
        CHECK(strstr(qr.compute_source, "[2-3].moe.routed-experts") != nullptr,
              "layer selector precedence for moe/routed-experts");
        CHECK_OK(velri_placement_resolve(&qplan, "hidden-layers/moe/shared-expert", 1, &qr, err,
                                         sizeof(err)),
                 "resolve layer 1 moe/shared-expert");
        CHECK(strstr(qr.compute_source, "moe.shared-expert") != nullptr,
              "resolve moe/shared-expert");
        CHECK_OK(velri_placement_resolve(&qplan, "hidden-layers/gdn", 3, &qr, err, sizeof(err)),
                 "resolve layer 3 gdn");
        CHECK(strstr(qr.compute_source, "[2-3].gdn") != nullptr, "layer selector precedence for gdn");
        CHECK_OK(velri_placement_resolve(&qplan, "hidden-layers/attention/indexer/keys", 0, &qr,
                                         err, sizeof(err)),
                 "resolve indexer/keys");
        CHECK(!qr.store_is_disk && qr.store_spec.kind == VELRI_LOC_RAM,
              "indexer/keys resolves to ram:0");

        /* When indexer.keys and indexer do not override store, indexer.keys inherits kv-cache.store. */
        {
            const char *inherit_json =
                "{\"model\":{\"compute\":\"cpu:0\",\"store\":\"ram:0\","
                "\"hidden-layers\":{\"attention\":{\"kv-cache\":{\"store\":\"ram:0\"}}}}}";
            velri_engine_config icfg;
            velri_engine_config_init(&icfg);
            CHECK_OK(velri_engine_config_parse(inherit_json, strlen(inherit_json), &icfg, err,
                                               sizeof(err)),
                     "parse kv-cache inherit config");
            velri_placement_plan iplan;
            CHECK_OK(velri_placement_plan_bind(&icfg, ctx, cpu_dev, &iplan, err, sizeof(err)),
                     "bind kv-cache inherit config");
            velri_resolved_placement ir;
            CHECK_OK(velri_placement_resolve(&iplan, "hidden-layers/attention/indexer/keys", 0, &ir,
                                             err, sizeof(err)),
                     "resolve inherited indexer/keys");
            CHECK(!ir.store_is_disk && ir.store_spec.kind == VELRI_LOC_RAM &&
                      strstr(ir.store_source, "kv-cache") != nullptr,
                  "indexer/keys inherits kv-cache.store when unspecified");
            velri_engine_config_destroy(&icfg);
        }

        char qinspect[8192];
        size_t qn = velri_placement_format_inspect(&qplan, 4U, nullptr, qinspect, sizeof(qinspect));
        CHECK(qn > 0U && strstr(qinspect, "store=disk") != nullptr &&
                  strstr(qinspect, "ple.table") != nullptr &&
                  strstr(qinspect, "moe.routed-experts") != nullptr &&
                  strstr(qinspect, "attention.indexer.keys") != nullptr &&
                  strstr(qinspect, ".gdn") != nullptr,
              "inspect formats disk and new scopes");

        velri_engine_config_destroy(&qcfg);

        /* Also verify `ple: { "store": "disk" }` cascades cleanly to `ple/table`. */
        const char *ple_cascade_json =
            "{\"model\":{\"compute\":\"cpu:0\",\"ple\":{\"store\":\"disk\"}}}";
        velri_engine_config pcfg;
        velri_engine_config_init(&pcfg);
        CHECK_OK(velri_engine_config_parse(ple_cascade_json, strlen(ple_cascade_json), &pcfg, err,
                                           sizeof(err)),
                 "parse ple store=disk cascade");
        velri_placement_plan pplan;
        CHECK_OK(velri_placement_plan_bind(&pcfg, ctx, cpu_dev, &pplan, err, sizeof(err)),
                 "bind ple store=disk cascade");
        CHECK_OK(velri_placement_resolve(&pplan, "ple/table", -1, &qr, err, sizeof(err)),
                 "resolve ple/table cascaded from ple.store=disk");
        CHECK(qr.store_is_disk && strstr(qr.store_source, "model.ple.store") != nullptr,
              "ple.store=disk cascades to ple/table");
        velri_engine_config_destroy(&pcfg);
    }

    /* Default store spec formatting when omitted: ram:0 on host fallback, vram:0 on GPU fallback. */
    {
        const char *empty_json = "{\"model\":{}}";
        velri_engine_config ecfg;
        velri_engine_config_init(&ecfg);
        CHECK_OK(velri_engine_config_parse(empty_json, strlen(empty_json), &ecfg, err, sizeof(err)),
                 "parse empty model config");
        velri_placement_plan eplan;
        CHECK_OK(velri_placement_plan_bind(&ecfg, ctx, cpu_dev, &eplan, err, sizeof(err)),
                 "bind default cpu fallback");
        velri_resolved_placement er;
        CHECK_OK(velri_placement_resolve(&eplan, "input-layer", -1, &er, err, sizeof(err)),
                 "resolve default cpu store");
        CHECK(er.store_spec.kind == VELRI_LOC_RAM && er.store_dev == cpu_dev &&
                  er.compute_spec.kind == VELRI_LOC_BACKEND && er.compute_dev == cpu_dev,
              "host fallback formats default store as ram:0");
        if (has_vk) {
            velri_placement_plan vplan;
            CHECK_OK(velri_placement_plan_bind(&ecfg, ctx, vk_dev, &vplan, err, sizeof(err)),
                     "bind default vk fallback");
            CHECK_OK(velri_placement_resolve(&vplan, "input-layer", -1, &er, err, sizeof(err)),
                     "resolve default vk store");
            CHECK(er.store_spec.kind == VELRI_LOC_VRAM && er.store_spec.local_index == 0U &&
                      er.store_dev == vk_dev && er.compute_spec.kind == VELRI_LOC_BACKEND &&
                      er.compute_dev == vk_dev,
                  "non-host fallback formats default store as vram:0");

            /* Omitting root `store` or `compute` couples the omitted default to the set device. */
            const char *only_comp = "{\"model\":{\"compute\":\"cpu:0\"}}";
            velri_engine_config c1;
            velri_engine_config_init(&c1);
            CHECK_OK(velri_engine_config_parse(only_comp, strlen(only_comp), &c1, err, sizeof(err)),
                     "parse compute-only model");
            velri_placement_plan p1;
            CHECK_OK(velri_placement_plan_bind(&c1, ctx, vk_dev, &p1, err, sizeof(err)),
                     "bind compute-only model");
            CHECK_OK(velri_placement_resolve(&p1, "input-layer", -1, &er, err, sizeof(err)),
                     "resolve input-layer on compute-only cpu config");
            CHECK(er.store_dev == cpu_dev && er.compute_dev == cpu_dev && er.prefill_dev == cpu_dev,
                  "omitted root store couples to root compute (cpu:0 -> ram:0)");
            CHECK_OK(velri_placement_resolve(&p1, "hidden-layers/dense-mlp", 0, &er, err, sizeof(err)),
                     "resolve dense-mlp on compute-only cpu config");
            CHECK(er.store_dev == cpu_dev && er.compute_dev == cpu_dev,
                  "dense-mlp store couples to root compute");
            velri_engine_config_destroy(&c1);

            const char *only_store = "{\"model\":{\"store\":\"ram:0\"}}";
            velri_engine_config c2;
            velri_engine_config_init(&c2);
            CHECK_OK(velri_engine_config_parse(only_store, strlen(only_store), &c2, err, sizeof(err)),
                     "parse store-only model");
            velri_placement_plan p2;
            CHECK_OK(velri_placement_plan_bind(&c2, ctx, vk_dev, &p2, err, sizeof(err)),
                     "bind store-only model");
            CHECK_OK(velri_placement_resolve(&p2, "hidden-layers/dense-mlp", 0, &er, err, sizeof(err)),
                     "resolve dense-mlp on store-only ram config");
            CHECK(er.store_dev == cpu_dev && er.compute_dev == cpu_dev && er.prefill_dev == cpu_dev,
                  "omitted root compute couples to root store (ram:0 -> cpu:0)");
            velri_engine_config_destroy(&c2);
        }
        velri_engine_config_destroy(&ecfg);
    }

    /* Inspect grouping must NOT merge differing storage specs or provenance. */
    {
        const char *split_json =
            "{"
            "  \"model\": {"
            "    \"store\": \"ram:0\","
            "    \"compute\": \"cpu:0\","
            "    \"hidden-layers\": {"
            "      \"0\": { \"dense-mlp\": { \"store\": \"ram:0\" } },"
            "      \"1\": { \"dense-mlp\": { \"compute\": \"cpu:0\" } }"
            "    }"
            "  }"
            "}";
        velri_engine_config scfg;
        velri_engine_config_init(&scfg);
        CHECK_OK(velri_engine_config_parse(split_json, strlen(split_json), &scfg, err, sizeof(err)),
                 "parse split inspect test");
        velri_placement_plan splan;
        CHECK_OK(velri_placement_plan_bind(&scfg, ctx, cpu_dev, &splan, err, sizeof(err)),
                 "bind split inspect test");
        char ibuf[4096];
        velri_placement_format_inspect(&splan, 3U, nullptr, ibuf, sizeof(ibuf));
        CHECK(strstr(ibuf, "layers[0..0].dense-mlp") != nullptr &&
                  strstr(ibuf, "layers[1..1].dense-mlp") != nullptr &&
                  strstr(ibuf, "layers[2..2].dense-mlp") != nullptr,
              "inspect must not falsely merge differing rule provenance");
        velri_engine_config_destroy(&scfg);
    }

    /* Optional prefill-compute inheritance: when omitted, prefill always equals compute. */
    {
        const char *no_pre_json =
            "{"
            "  \"model\": {"
            "    \"store\": \"ram:0\","
            "    \"compute\": \"cpu:0\","
            "    \"hidden-layers\": {"
            "      \"0,2-3\": { \"dense-mlp\": { \"store\": \"ram:0\" } }"
            "    }"
            "  }"
            "}";
        velri_engine_config cfg;
        velri_engine_config_init(&cfg);
        CHECK_OK(velri_engine_config_parse(no_pre_json, strlen(no_pre_json), &cfg, err, sizeof(err)),
                 "parse no-prefill json");
        velri_placement_plan plan;
        CHECK_OK(velri_placement_plan_bind(&cfg, ctx, cpu_dev, &plan, err, sizeof(err)),
                 "bind no-prefill");
        velri_resolved_placement r;
        CHECK_OK(velri_placement_resolve(&plan, "hidden-layers/dense-mlp", 2, &r, err, sizeof(err)),
                 "resolve l2");
        CHECK(r.compute_dev == cpu_dev && r.prefill_dev == cpu_dev,
              "prefill inherits from compute");
        velri_engine_config_destroy(&cfg);
    }

    velri_engine_config_destroy(&dense_cfg);
    printf("  [PASS] implemented placement schema, parse-time rejection & cascading resolution\n");
}

/* ---- 3. Negative Validation & Migration Diagnostics ---- */

static void test_placement_validation_errors(velri_context *ctx, velri_device_id cpu_dev) {
    struct {
        const char *json;
        const char *expected_substr;
    } cases[] = {
        {"{\"model\":{\"compute\":\"vram:0\"}}", "store-only"},
        {"{\"model\":{\"prefill-compute\":\"vram:0\"}}", "store-only"},
        {"{\"model\":{\"store\":\"vulkan:0\"}}", "storage location"},
        {"{\"model\":{\"store\":\"cpu:0\"}}", "storage location"},
        {"{\"model\":{\"store\":\"vram\"}}", "vram:<index>"},
        {"{\"model\":{\"store\":\"vram:00\"}}", "leading zero"},
        {"{\"model\":{\"compute\":\"device:0\"}}", "ambiguous"},
        {"{\"model\":{\"compute\":\"ram:0\"}}", "store-only"},
        {"{\"model\":{\"compute\":\"disk\"}}", "store-only"},
        {"{\"model\":{\"prefill-compute\":\"disk\"}}", "store-only"},
        {"{\"model\":{\"input-layer\":{\"compute\":\"cpu:0\"}}}", "store-only"},
        {"{\"model\":{\"input-layer\":{\"prefill-compute\":\"vulkan:0\"}}}", "store-only"},
        {"{\"model\":{\"ple\":{\"table\":{\"compute\":\"cpu:0\"}}}}", "store-only"},
        {"{\"model\":{\"ple\":{\"table\":{\"prefill-compute\":\"vulkan:0\"}}}}", "store-only"},
        {"{\"model\":{\"hidden-layers\":{\"attention\":{\"kv-cache\":{\"compute\":\"cpu:0\"}}}}}",
         "store-only"},
        {"{\"model\":{\"hidden-layers\":{\"attention\":{\"kv-cache\":{\"prefill-compute\":\"vulkan:0\"}}}}}",
         "store-only"},
        {"{\"model\":{\"hidden-layers\":{\"attention\":{\"indexer\":{\"keys\":{\"compute\":\"cpu:0\"}}}}}}",
         "store-only"},
        {"{\"model\":{\"hidden-layers\":{\"attention\":{\"indexer\":{\"keys\":{\"prefill-compute\":\"vulkan:0\"}}}}}}",
         "store-only"},
        {"{\"model\":{\"store\":\"ram:1\"}}", "ram:0"},
        {"{\"model\":{\"store\":\"disk:0\"}}", "without a device index"},
        {"{\"model\":{},\"server\":{\"max-concurrent-requests\":65}}", "1..64"},
        {"{\"model\":{},\"chat-template\":{\"unknown\":1}}", "unknown key"},
        {"{\"model\":{},\"chat-template\":{\"kwargs\":{\"enable_thinking\":\"yes\"}}}", "boolean"},
        {"{\"model\":{\"compute\":\"cpu:0\\u0000evil\"}}", "NUL"},
        {"{\"model\":{\"path\":\"ok\\u0000evil\"}}", "NUL"},
        {"{\"model\":{\"hidden-layers\":{\"0-3\\u0000x\":{}}}}", "NUL"},
        {"{\"model\":{\"sampling\":{\"temperature\":1e39}}}", "temperature"},
        {"{\"model\":{\"sampling\":{\"temperature\":1e-100}}}", "temperature"},
        {"{\"model\":{\"sampling\":{\"top-p\":1e-46}}}", "top-p"},
        {"{\"model\":{\"sampling\":{\"min-p\":1e-100}}}", "min-p"},
        {"{\"model\":{},\"kv-quantization\":{\"k-bits\":99}}", "1..32"},
        {"{\"model\":{},\"attention-mechanism\":\"flash-attention\"}", "attention-mechanism"},
        {"{\"model\":{\"hidden-layers\":{\"0-3\":{},\"3-5\":{}}}}", "overlapping"},
        {"{\"model\":{\"hidden-layers\":{\"1,1-2\":{}}}}", "duplicated"},
        {"{\"model\":{\"hidden-layers\":{\"5-2\":{}}}}", "invalid layer range"},
        {"{\"model\":{\"dense-mlpp\":{}}}", "unknown key"},
        {"{\"model\":{\"store\":\"vram:0\",\"store\":\"ram:0\"}}", "duplicate"},
        {"{\"model\":{},\"context\":{\"max-seq-len\":128}}", "prefill-chunk-size"},
        {"{\"unknown-top\":{}}", "unknown top-level"},
        {"{}", "missing required"},
    };
    for (size_t i = 0U; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        velri_engine_config cfg;
        velri_engine_config_init(&cfg);
        char err[VELRI_CFG_ERR_MAX] = {0};
        velri_status st = velri_engine_config_parse(cases[i].json, strlen(cases[i].json), &cfg, err,
                                                    sizeof(err));
        CHECK(st == VELRI_ERR_INVALID, "invalid config must return VELRI_ERR_INVALID");
        CHECK(strstr(err, cases[i].expected_substr) != nullptr,
              "diagnostic message must explain the error clearly");
        velri_engine_config_destroy(&cfg);
    }

    if (velri_builtin_backend_exists("cpu")) {
        const char *bad_aff = "{\"model\":{},\"backends\":{\"cpu\":{\"affinity\":\"bogus\"}}}";
        velri_engine_config cfg;
        velri_engine_config_init(&cfg);
        char err[VELRI_CFG_ERR_MAX] = {0};
        CHECK(velri_engine_config_parse(bad_aff, strlen(bad_aff), &cfg, err, sizeof(err)) ==
                  VELRI_ERR_INVALID &&
                  strstr(err, "affinity") != nullptr,
              "invalid cpu affinity rejected by cpu brick validator");
        velri_engine_config_destroy(&cfg);
    }

    if (velri_builtin_backend_exists("vulkan")) {
        const char *vk_bad[] = {
            "{\"model\":{},\"backends\":{\"vulkan\":{\"prefill-matmul-bits\":24}}}",
            "{\"model\":{},\"backends\":{\"vulkan\":{\"prefill-attention-bits\":24}}}",
        };
        for (size_t i = 0U; i < 2U; ++i) {
            velri_engine_config cfg;
            velri_engine_config_init(&cfg);
            char err[VELRI_CFG_ERR_MAX] = {0};
            CHECK(velri_engine_config_parse(vk_bad[i], strlen(vk_bad[i]), &cfg, err, sizeof(err)) ==
                      VELRI_ERR_INVALID &&
                      strstr(err, "16 or 32") != nullptr,
                  "invalid vulkan precision option rejected by vulkan brick validator");
            velri_engine_config_destroy(&cfg);
        }
    }

    for (unsigned bits = 16U; bits <= 32U; bits += 16U) {
        char json[128], error[VELRI_CFG_ERR_MAX], exp_m[16], exp_a[16];
        snprintf(json, sizeof(json), "{\"model\":{},\"backends\":{\"vulkan\":{"
                 "\"prefill-matmul-bits\":%u,\"prefill-attention-bits\":%u}}}", bits, 48U - bits);
        snprintf(exp_m, sizeof(exp_m), "%u", bits);
        snprintf(exp_a, sizeof(exp_a), "%u", 48U - bits);
        velri_engine_config cfg;
        velri_engine_config_init(&cfg);
        CHECK_OK(velri_engine_config_parse(json, strlen(json), &cfg, error, sizeof(error)), "parse matmul precision");
        const char *mb = velri_engine_config_find_backend_opt(&cfg, "vulkan", "prefill-matmul-bits");
        const char *ab = velri_engine_config_find_backend_opt(&cfg, "vulkan", "prefill-attention-bits");
        CHECK(mb && strcmp(mb, exp_m) == 0, "configured matmul precision");
        CHECK(ab && strcmp(ab, exp_a) == 0, "independent attention precision");
        velri_engine_config_destroy(&cfg);
    }

    /* Missing backend / device index out of range at bind time. */
    {
        const char *missing_backends[] = {"nonexistent:0", "cuda:0"};
        for (size_t bi = 0U; bi < 2U; ++bi) {
            if (bi == 1U && velri_builtin_backend_exists("cuda")) {
                continue;
            }
            char bad_dev[96];
            snprintf(bad_dev, sizeof(bad_dev), "{\"model\":{\"compute\":\"%s\"}}",
                     missing_backends[bi]);
            velri_engine_config cfg;
            velri_engine_config_init(&cfg);
            char err[VELRI_CFG_ERR_MAX] = {0};
            CHECK_OK(velri_engine_config_parse(bad_dev, strlen(bad_dev), &cfg, err, sizeof(err)),
                     "parse unknown backend");
            velri_placement_plan plan;
            CHECK(velri_placement_plan_bind(&cfg, ctx, cpu_dev, &plan, err, sizeof(err)) ==
                      VELRI_ERR_NOT_FOUND,
                  "missing backend fails at bind time");
            CHECK(strstr(err, "not available") != nullptr, "missing backend diagnostic");
            velri_engine_config_destroy(&cfg);
        }
    }
    {
        const char *bad_idx = "{\"model\":{\"compute\":\"cpu:99\"}}";
        velri_engine_config cfg;
        velri_engine_config_init(&cfg);
        char err[VELRI_CFG_ERR_MAX] = {0};
        CHECK_OK(velri_engine_config_parse(bad_idx, strlen(bad_idx), &cfg, err, sizeof(err)),
                 "parse bad cpu index");
        velri_placement_plan plan;
        CHECK(velri_placement_plan_bind(&cfg, ctx, cpu_dev, &plan, err, sizeof(err)) ==
                  VELRI_ERR_NOT_FOUND,
              "out-of-range device index fails at bind time");
        CHECK(strstr(err, "cpu:99") != nullptr, "bad index diagnostic");
        velri_engine_config_destroy(&cfg);
    }
    {
        const char *bad_vram = "{\"model\":{\"store\":\"vram:99\"}}";
        velri_engine_config cfg;
        velri_engine_config_init(&cfg);
        char err[VELRI_CFG_ERR_MAX] = {0};
        CHECK_OK(velri_engine_config_parse(bad_vram, strlen(bad_vram), &cfg, err, sizeof(err)),
                 "parse out-of-range vram index");
        velri_placement_plan plan;
        CHECK(velri_placement_plan_bind(&cfg, ctx, cpu_dev, &plan, err, sizeof(err)) ==
                  VELRI_ERR_NOT_FOUND,
              "out-of-range vram index fails at bind time");
        CHECK(strstr(err, "vram:99") != nullptr, "bad vram index diagnostic");
        velri_engine_config_destroy(&cfg);
    }

    /* Empty option keys and duplicate non-scalar options for uncompiled backends must be rejected. */
    {
        const char *empty_key = "{\"model\":{},\"backends\":{\"cpu\":{\"\":1}}}";
        velri_engine_config cfg;
        velri_engine_config_init(&cfg);
        char err[VELRI_CFG_ERR_MAX] = {0};
        CHECK(velri_engine_config_parse(empty_key, strlen(empty_key), &cfg, err, sizeof(err)) ==
                  VELRI_ERR_INVALID,
              "reject empty backend option key");
        velri_engine_config_destroy(&cfg);
    }
    {
        const char *dup_obj =
            "{\"model\":{},\"backends\":{\"future\":{\"nested\":{},\"nested\":{}}}}";
        velri_engine_config cfg;
        velri_engine_config_init(&cfg);
        char err[VELRI_CFG_ERR_MAX] = {0};
        CHECK(velri_engine_config_parse(dup_obj, strlen(dup_obj), &cfg, err, sizeof(err)) ==
                  VELRI_ERR_INVALID,
              "reject duplicate non-scalar backend option key");
        velri_engine_config_destroy(&cfg);
    }

    printf("  [PASS] placement schema validation, overlap rejection & migration diagnostics\n");
}

static char *read_file_alloc(const char *path, size_t *out_len) {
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

static void test_shipped_example_files(const velri_context *ctx, velri_device_id cpu_dev,
                                       bool has_vk, velri_device_id vk_dev) {
    char err[VELRI_CFG_ERR_MAX] = {0};
    velri_engine_config cfg;

    size_t len = 0U;
    char *serve_txt = read_file_alloc(VELRI_SOURCE_DIR "/examples/serve-dense.json", &len);
    CHECK(serve_txt != nullptr && len > 0U, "read examples/serve-dense.json");
    velri_engine_config_init(&cfg);
    CHECK_OK(velri_engine_config_parse(serve_txt, len, &cfg, err, sizeof(err)),
             "examples/serve-dense.json parses cleanly");
    velri_engine_config_destroy(&cfg);
    free(serve_txt);

    /* `example-dense.json` still requests unimplemented k-bits:8/v-bits:5 KV quantization. */
    {
        size_t dlen = 0U;
        char *txt = read_file_alloc(VELRI_SOURCE_DIR "/examples/target-schema/example-dense.json",
                                    &dlen);
        CHECK(txt != nullptr && dlen > 0U, "read target-schema example-dense.json");
        velri_engine_config_init(&cfg);
        velri_status st = velri_engine_config_parse(txt, dlen, &cfg, err, sizeof(err));
        CHECK(st == VELRI_ERR_UNSUPPORTED,
              "example-dense.json rejected for unimplemented 8/5-bit KV quant");
        velri_engine_config_destroy(&cfg);
        free(txt);
    }

    /* `example-moe.json` now parses and resolves cleanly verbatim! */
    {
        size_t mlen = 0U;
        char *txt = read_file_alloc(VELRI_SOURCE_DIR "/examples/target-schema/example-moe.json",
                                    &mlen);
        CHECK(txt != nullptr && mlen > 0U, "read target-schema example-moe.json");
        velri_engine_config_init(&cfg);
        CHECK_OK(velri_engine_config_parse(txt, mlen, &cfg, err, sizeof(err)),
                 "examples/target-schema/example-moe.json parses cleanly");
        CHECK(cfg.disk_io_threads == 4U, "example-moe.json disk.io-threads == 4");
        if (has_vk) {
            velri_placement_plan mplan;
            CHECK_OK(velri_placement_plan_bind(&cfg, ctx, vk_dev, &mplan, err, sizeof(err)),
                     "bind example-moe.json with CPU+Vulkan");
            velri_resolved_placement r;
            CHECK_OK(velri_placement_resolve(&mplan, "ple/table", -1, &r, err, sizeof(err)),
                     "example-moe resolve ple/table");
            CHECK(r.store_is_disk && r.store_spec.kind == VELRI_LOC_DISK &&
                      r.compute_dev == vk_dev && r.store_dev == vk_dev,
                  "example-moe ple.table resolves to store=disk, compute=vulkan:0");
            CHECK_OK(velri_placement_resolve(&mplan, "hidden-layers/attention/indexer/keys", 0, &r,
                                             err, sizeof(err)),
                     "example-moe resolve attention.indexer.keys");
            CHECK(!r.store_is_disk && r.store_spec.kind == VELRI_LOC_RAM && r.store_dev == cpu_dev,
                  "example-moe indexer.keys resolves to ram:0");
            CHECK_OK(velri_placement_resolve(&mplan, "hidden-layers/moe/routed-experts", 0, &r,
                                             err, sizeof(err)),
                     "example-moe resolve layer 0 routed-experts");
            CHECK(r.store_dev == cpu_dev && r.compute_dev == cpu_dev && r.prefill_dev == vk_dev,
                  "example-moe layer 0 routed-experts: ram:0 / cpu:0 / prefill vulkan:0");
            CHECK_OK(velri_placement_resolve(&mplan, "hidden-layers/moe/routed-experts", 32, &r,
                                             err, sizeof(err)),
                     "example-moe resolve layer 32 routed-experts");
            CHECK(r.store_dev == vk_dev && r.compute_dev == vk_dev && r.prefill_dev == vk_dev,
                  "example-moe layer 32 routed-experts: vram:0 / vulkan:0");
        }
        velri_engine_config_destroy(&cfg);
        free(txt);
    }
    printf("  [PASS] shipped examples (serve-dense & example-moe runnable; example-dense kv-quant rejected)\n");
}

int main(void) {
    printf("=== Velri Config & Cascading Placement Suite ===\n");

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

    test_example_configs_and_cascade(ctx, cpu_dev, has_vk, vk_dev);
    test_shipped_example_files(ctx, cpu_dev, has_vk, vk_dev);
    test_placement_validation_errors(ctx, cpu_dev);
    velri_context_destroy(ctx);
    printf("=== Config & Placement Suite PASSED ===\n");
    return 0;
}
