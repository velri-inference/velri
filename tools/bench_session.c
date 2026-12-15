#include <velri_lib/platform.h>
#include <velri_lib/velri_lib.h>
#include "runtime_fixture.h"

#include <errno.h>
#include <inttypes.h>
#include <math.h>

enum { DEFAULT_PROMPT = 128, DEFAULT_DECODE = 64 };

static unsigned parse_number(const char *word, unsigned minimum, unsigned maximum) {
    char *end;
    errno = 0;
    unsigned long value = strtoul(word, &end, 10);
    CHECK(!errno && *word && !*end && value >= minimum && value <= maximum, "invalid numeric option");
    return (unsigned)value;
}

static double parse_positive_double(const char *word) {
    char *end;
    errno = 0;
    double value = strtod(word, &end);
    CHECK(!errno && *word && !*end && isfinite(value) && value > 0.0, "invalid positive float option");
    return value;
}

static void save_logits(FILE *file, const velri_step_result *result) {
    if (file) CHECK(fwrite(result->logits, sizeof(float), result->vocab_size, file) == result->vocab_size,
                    "save logits");
}

static const char *weight_type_name(const velri_model_desc *d) {
    if (d->is_quantized) return "quant";
    switch (d->weight_type) {
    case VELRI_TYPE_F32:  return "f32";
    case VELRI_TYPE_F16:  return "f16";
    case VELRI_TYPE_BF16: return "bf16";
    case VELRI_TYPE_W8A8: return "w8a8";
    default:              return "unknown";
    }
}

static void fill_bench_buf(velri_dtype dt, void *buf, size_t elems, uint32_t seed) {
    uint32_t s = seed * 2654435761U + 17U;
    if (dt == VELRI_DTYPE_F32) {
        float *p = (float *)buf;
        for (size_t i = 0U; i < elems; ++i) {
            s = s * 1664525U + 1013904223U;
            p[i] = (((float)((s >> 8U) & 0xFFFFU) / 32767.5f) - 1.0f) * 0.25f;
        }
    } else if (dt == VELRI_DTYPE_F16 || dt == VELRI_DTYPE_BF16) {
        uint16_t *p = (uint16_t *)buf;
        bool bf16 = (dt == VELRI_DTYPE_BF16);
        for (size_t i = 0U; i < elems; ++i) {
            s = s * 1664525U + 1013904223U;
            float v = (((float)((s >> 8U) & 0xFFFFU) / 32767.5f) - 1.0f) * 0.25f;
            p[i] = bf16 ? fixture_f32_to_bf16(v) : fixture_f32_to_f16(v);
        }
    } else if (dt == VELRI_DTYPE_I8) {
        int8_t *p = (int8_t *)buf;
        for (size_t i = 0U; i < elems; ++i) {
            s = s * 1664525U + 1013904223U;
            p[i] = (int8_t)((int32_t)((s >> 16U) % 127U) - 63);
        }
    }
}

static double bench_builtin_linear_sec(velri_context *vl_ctx, velri_device_id dev,
                                       velri_linear_desc d, size_t rows, size_t m, size_t k,
                                       size_t ring_len, uint32_t batch_reps, bool pack_weights,
                                       bool gpu) {
    size_t xb = velri_dtype_bytes(d.x_dtype);
    size_t wb = velri_dtype_bytes(d.w_dtype);
    size_t yb = velri_dtype_bytes(d.y_dtype);
    size_t align = gpu ? 256U : 64U;

    velri_graph *g = nullptr;
    if (velri_graph_create(&g) != VELRI_OK) return -1.0;

    velri_storage_id sx = 0U, sy = 0U, sxs = 0U, sws = 0U;
    velri_storage_id sw[16];
    velri_view_id vw[16];
    CHECK(ring_len > 0U && ring_len <= 16U, "ring_len out of range");

    velri_storage_desc dx = {
        .kind = gpu ? VELRI_STORAGE_WEIGHT : VELRI_STORAGE_INPUT,
        .dtype = d.x_dtype, .byte_size = rows * k * xb, .align = align, .device_id = dev,
    };
    velri_storage_desc dy = {
        .kind = gpu ? VELRI_STORAGE_STATE : VELRI_STORAGE_OUTPUT,
        .dtype = d.y_dtype, .byte_size = rows * m * yb, .align = align, .device_id = dev,
    };
    CHECK(velri_graph_add_storage(g, &dx, &sx) == VELRI_OK, "ceiling sx");
    CHECK(velri_graph_add_storage(g, &dy, &sy) == VELRI_OK, "ceiling sy");
    if (d.has_x_scale) {
        velri_storage_desc dxs = {
            .kind = gpu ? VELRI_STORAGE_WEIGHT : VELRI_STORAGE_INPUT,
            .dtype = VELRI_DTYPE_F32, .byte_size = rows * sizeof(float),
            .align = align, .device_id = dev,
        };
        CHECK(velri_graph_add_storage(g, &dxs, &sxs) == VELRI_OK, "ceiling sxs");
    }
    if (d.has_w_scale) {
        velri_storage_desc dws = {
            .kind = VELRI_STORAGE_WEIGHT, .dtype = VELRI_DTYPE_F32,
            .byte_size = m * sizeof(float), .align = align, .device_id = dev,
        };
        CHECK(velri_graph_add_storage(g, &dws, &sws) == VELRI_OK, "ceiling sws");
    }

    size_t xd[2] = {rows, k}, wd[2] = {m, k}, yd[2] = {rows, m}, xsd[1] = {rows}, wsd[1] = {m};
    velri_tensor_view vxt, vyt, vxst, vwst;
    velri_view_id vx = 0U, vy = 0U, vxs = VELRI_INVALID_ID, vws = VELRI_INVALID_ID;
    CHECK(velri_tensor_view_contiguous(sx, d.x_dtype, 2U, xd, 0U, &vxt) == VELRI_OK, "vx");
    CHECK(velri_tensor_view_contiguous(sy, d.y_dtype, 2U, yd, 0U, &vyt) == VELRI_OK, "vy");
    CHECK(velri_graph_add_view(g, &vxt, &vx) == VELRI_OK, "avx");
    CHECK(velri_graph_add_view(g, &vyt, &vy) == VELRI_OK, "avy");
    if (d.has_x_scale) {
        CHECK(velri_tensor_view_contiguous(sxs, VELRI_DTYPE_F32, 1U, xsd, 0U, &vxst) == VELRI_OK, "vxs");
        CHECK(velri_graph_add_view(g, &vxst, &vxs) == VELRI_OK, "avxs");
    }
    if (d.has_w_scale) {
        CHECK(velri_tensor_view_contiguous(sws, VELRI_DTYPE_F32, 1U, wsd, 0U, &vwst) == VELRI_OK, "vws");
        CHECK(velri_graph_add_view(g, &vwst, &vws) == VELRI_OK, "avws");
    }

    for (size_t r = 0U; r < ring_len; ++r) {
        velri_storage_desc dw = {
            .kind = VELRI_STORAGE_WEIGHT, .dtype = d.w_dtype,
            .byte_size = m * k * wb, .align = align, .device_id = dev,
        };
        CHECK(velri_graph_add_storage(g, &dw, &sw[r]) == VELRI_OK, "sw");
        velri_tensor_view vwt;
        CHECK(velri_tensor_view_contiguous(sw[r], d.w_dtype, 2U, wd, 0U, &vwt) == VELRI_OK, "vw");
        CHECK(velri_graph_add_view(g, &vwt, &vw[r]) == VELRI_OK, "avw");
    }

    velri_op_desc op = {
        .kind = VELRI_OP_LINEAR, .num_inputs = 5U, .num_outputs = 1U,
        .inputs = {vx, VELRI_INVALID_ID, VELRI_INVALID_ID, vxs, vws}, .outputs = {vy},
        .attr.linear.desc = d,
    };
    for (uint32_t rep = 0U; rep < batch_reps; ++rep) {
        op.inputs[1] = vw[rep % ring_len];
        CHECK(velri_graph_add_op(g, &op, dev, nullptr) == VELRI_OK, "ceiling op");
    }

    velri_plan *plan = nullptr;
    uint32_t pflags = pack_weights ? VELRI_PLAN_PACK_WEIGHTS : 0U;
    velri_status pst = velri_plan_prepare_ex(vl_ctx, g, nullptr, pflags, &plan);
    if (pst != VELRI_OK) {
        velri_graph_destroy(g);
        return -1.0;
    }

    void *hx = calloc(1U, rows * k * xb);
    void *hy = gpu ? nullptr : calloc(1U, rows * m * yb);
    float *hxs = d.has_x_scale ? (float *)calloc(rows, sizeof(float)) : nullptr;
    float *hws = d.has_w_scale ? (float *)calloc(m, sizeof(float)) : nullptr;
    void *hw[16] = {nullptr};
    CHECK(hx != nullptr && (gpu || hy != nullptr) && (!d.has_x_scale || hxs != nullptr) &&
              (!d.has_w_scale || hws != nullptr),
          "ceiling host alloc");
    fill_bench_buf(d.x_dtype, hx, rows * k, 101U);
    if (hxs) {
        for (size_t j = 0U; j < rows; ++j) hxs[j] = 0.02f;
    }
    if (hws) {
        for (size_t j = 0U; j < m; ++j) hws[j] = 0.02f;
        CHECK(velri_plan_bind_weight_host(plan, sws, hws, m * sizeof(float)) == VELRI_OK, "bws");
    }
    if (gpu) {
        CHECK(velri_plan_bind_weight_host(plan, sx, hx, rows * k * xb) == VELRI_OK, "bx gpu");
        if (hxs) CHECK(velri_plan_bind_weight_host(plan, sxs, hxs, rows * sizeof(float)) == VELRI_OK, "bxs gpu");
    }
    for (size_t r = 0U; r < ring_len; ++r) {
        hw[r] = calloc(1U, m * k * wb);
        CHECK(hw[r] != nullptr, "ceiling weight alloc");
        fill_bench_buf(d.w_dtype, hw[r], m * k, (uint32_t)(200U + r));
        CHECK(velri_plan_bind_weight_host(plan, sw[r], hw[r], m * k * wb) == VELRI_OK, "bw");
        if (gpu || velri_plan_weight_is_packed(plan, sw[r])) {
            free(hw[r]);
            hw[r] = nullptr;
        }
    }

    velri_slot *slot = nullptr;
    CHECK(velri_slot_create(plan, &slot) == VELRI_OK, "ceiling slot");
    if (!gpu) {
        CHECK(velri_slot_bind_host(slot, sx, hx, rows * k * xb) == VELRI_OK, "bx cpu");
        CHECK(velri_slot_bind_host(slot, sy, hy, rows * m * yb) == VELRI_OK, "by cpu");
        if (hxs) CHECK(velri_slot_bind_host(slot, sxs, hxs, rows * sizeof(float)) == VELRI_OK, "bxs cpu");
    }

    uint64_t warm_t0 = velri_os_monotonic_ns();
    do {
        CHECK(velri_slot_run(slot, nullptr, nullptr) == VELRI_OK, "ceiling warmup");
    } while (velri_os_monotonic_ns() - warm_t0 < 60000000ULL);

    double best_sec = 1e30;
    for (int s = 0; s < 5; ++s) {
        uint64_t t0 = velri_os_monotonic_ns(), dt = 0ULL;
        size_t calls = 0U;
        do {
            CHECK(velri_slot_run(slot, nullptr, nullptr) == VELRI_OK, "ceiling timed");
            ++calls;
            dt = velri_os_monotonic_ns() - t0;
        } while (dt < 40000000ULL);
        double sec_per_op = ((double)dt * 1e-9) / (double)(calls * (size_t)batch_reps);
        if (sec_per_op < best_sec) best_sec = sec_per_op;
    }

    velri_slot_destroy(slot);
    velri_plan_destroy(plan);
    velri_graph_destroy(g);
    for (size_t r = 0U; r < ring_len; ++r) free(hw[r]);
    free(hws);
    free(hxs);
    free(hy);
    free(hx);
    return best_sec;
}

static void measure_builtin_ceilings(bool gpu, bool f16_matmul, unsigned workers, const char *isa,
                                     const velri_model_desc *desc,
                                     bool need_stream, bool need_gemm,
                                     double *out_stream_gbps, double *out_gemm_tflops) {
    const char *be_name = gpu ? "vulkan" : "cpu";
    const char *backends[1] = {be_name};
    velri_backend_option bopts[2];
    uint32_t nbopts = 0U;
    char wbuf[32];
    if (!gpu) {
        bopts[nbopts++] = (velri_backend_option){.backend_name = "cpu", .key = "variant", .value = isa};
        if (workers > 0U) {
            snprintf(wbuf, sizeof(wbuf), "%u", workers);
            bopts[nbopts++] = (velri_backend_option){.backend_name = "cpu", .key = "threads", .value = wbuf};
        }
    } else {
        bopts[nbopts++] = (velri_backend_option){
            .backend_name = "vulkan",
            .key = "prefill-matmul-bits",
            .value = f16_matmul ? "16" : "32",
        };
    }
    velri_context_config cfg = {
        .enabled_backends = backends,
        .num_enabled_backends = 1U,
        .options = nbopts ? bopts : nullptr,
        .num_options = nbopts,
    };
    velri_context *vl_ctx = nullptr;
    CHECK(velri_context_create(&cfg, &vl_ctx) == VELRI_OK, "ceiling velri_context_create");
    velri_device_id dev = 0U;
    CHECK(velri_context_find_device(vl_ctx, be_name, 0U, &dev) == VELRI_OK, "ceiling find_device");

    if (need_stream) {
        size_t sm = gpu ? 14336U : 4096U;
        size_t sk = 4096U;
        size_t ring = gpu ? 2U : 8U;
        uint32_t reps = gpu ? 4U : 8U;
        double sec = bench_builtin_linear_sec(vl_ctx, dev, velri_desc_f32(), 1U, sm, sk,
                                              ring, reps, false, gpu);
        if (sec > 0.0) {
            double bytes = (double)((sm * sk + sk + sm) * sizeof(float));
            *out_stream_gbps = bytes / sec / 1e9;
        }
    }

    if (need_gemm) {
        velri_linear_desc primary = velri_desc_f32();
        velri_linear_desc fallback = velri_desc_f32();
        bool has_fallback = false;
        bool pack = false;
        if (desc->is_quantized) {
            primary = gpu ? velri_desc_f16(VELRI_DTYPE_F32) : velri_desc_f32();
            fallback = velri_desc_f32();
            has_fallback = gpu;
        } else if (desc->weight_type == VELRI_TYPE_F16) {
            primary = (gpu && f16_matmul) ? velri_desc_f16(VELRI_DTYPE_F32) : velri_desc_f32x_f16w();
            fallback = velri_desc_f32x_f16w();
            has_fallback = true;
        } else if (desc->weight_type == VELRI_TYPE_BF16) {
            primary = (gpu && f16_matmul) ? velri_desc_bf16(VELRI_DTYPE_F32) : velri_desc_f32x_bf16w();
            fallback = velri_desc_f32x_bf16w();
            has_fallback = true;
        } else if (desc->weight_type == VELRI_TYPE_W8A8) {
            primary = velri_desc_w8a8_f32();
            pack = !gpu;
        }
        size_t gr = gpu ? 2048U : 512U;
        size_t gm = gpu ? 2048U : 4096U;
        size_t gk = gpu ? 2048U : 4096U;
        uint32_t greps = gpu ? 8U : 1U;
        double sec = bench_builtin_linear_sec(vl_ctx, dev, primary, gr, gm, gk, 1U, greps, pack, gpu);
        if (sec <= 0.0 && has_fallback) {
            sec = bench_builtin_linear_sec(vl_ctx, dev, fallback, gr, gm, gk, 1U, greps, pack, gpu);
        }
        if (sec > 0.0) {
            *out_gemm_tflops = (2.0 * (double)gr * (double)gm * (double)gk) / sec / 1e12;
        }
    }

    velri_context_destroy(vl_ctx);
}

static char *read_file_all(const char *path, size_t *out_len) {
    *out_len = 0U;
    FILE *f = fopen(path, "rb");
    if (!f) return nullptr;
    size_t cap = 4096U, len = 0U;
    char *buf = (char *)malloc(cap);
    if (!buf) {
        fclose(f);
        return nullptr;
    }
    for (;;) {
        if (len + 4096U >= cap) {
            if (cap > 32U * 1024U * 1024U) {
                free(buf);
                fclose(f);
                return nullptr;
            }
            cap *= 2U;
            char *nb = (char *)realloc(buf, cap);
            if (!nb) {
                free(buf);
                fclose(f);
                return nullptr;
            }
            buf = nb;
        }
        size_t got = fread(buf + len, 1U, cap - len - 1U, f);
        len += got;
        if (got == 0U) {
            if (ferror(f)) {
                free(buf);
                fclose(f);
                return nullptr;
            }
            break;
        }
    }
    fclose(f);
    buf[len] = '\0';
    *out_len = len;
    return buf;
}

static bool file_exists_readable(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    fclose(f);
    return true;
}

static void resolve_model_path_rel(const char *config_path, const char *raw_model_path,
                                   char *out, size_t out_cap) {
    if (!raw_model_path || !raw_model_path[0]) {
        if (out_cap > 0U) out[0] = '\0';
        return;
    }
    if (raw_model_path[0] == '/' || raw_model_path[0] == '\\' ||
        (raw_model_path[0] != '\0' && raw_model_path[1] == ':') ||
        file_exists_readable(raw_model_path)) {
        snprintf(out, out_cap, "%s", raw_model_path);
        return;
    }
    const char *last_sep = nullptr;
    for (const char *p = config_path; p && *p != '\0'; ++p) {
        if (*p == '/' || *p == '\\') last_sep = p;
    }
    if (last_sep) {
        size_t dir_len = (size_t)(last_sep - config_path);
        char cand[1024];
        snprintf(cand, sizeof(cand), "%.*s/%s", (int)dir_len, config_path, raw_model_path);
        if (file_exists_readable(cand)) {
            snprintf(out, out_cap, "%s", cand);
            return;
        }
    }
    snprintf(out, out_cap, "%s", raw_model_path);
}

int main(int argc, char **argv) {
    if (argc < 2 ||
        (strcmp(argv[1], "cpu") && strcmp(argv[1], "vulkan") && strcmp(argv[1], "--config"))) {
        fprintf(stderr,
                "usage: %s [cpu|vulkan [cpu-workers]] [--config FILE.json] [--weights MODEL.vtq]"
                " [--isa auto|base|avx2|avx512] [--warmups N] [--runs N] [--logits FILE]"
                " [--dtype f32|f16|bf16|w8a8] [--large] [--prompt T] [--decode D] [--ctx C]"
                " [--chunk N] [--roofline] [--f16-matmul | --f32-matmul]"
                " [--stream-ceiling GBPS] [--gemm-ceiling TFLOPS]\n",
                argv[0]);
        return 2;
    }
    bool explicit_backend = (!strcmp(argv[1], "cpu") || !strcmp(argv[1], "vulkan"));
    bool gpu = explicit_backend ? (strcmp(argv[1], "vulkan") == 0) : true;
    unsigned workers = 0U, warmups = 2U, runs = 3U;
    unsigned prompt_len = DEFAULT_PROMPT, decode_len = DEFAULT_DECODE, ctx_len = 0U;
    unsigned chunk_override = 0U;
    bool has_prompt = false, has_ctx = false, has_chunk = false, has_isa = false;
    bool large = false, roofline = false, f16_matmul = true, matmul_bits_set = false;
    double stream_ceiling_override = 0.0, gemm_ceiling_override = 0.0;
    velri_type synth_dtype = VELRI_TYPE_F32;

    int i = explicit_backend ? 2 : 1;
    if (explicit_backend && i < argc && argv[i][0] != '-') {
        workers = parse_number(argv[i++], 1U, 256U);
    }
    const char *config_path = nullptr, *weights = nullptr, *logits_path = nullptr, *isa = "auto";
    while (i < argc) {
        const char *key = argv[i++];
        if (!strcmp(key, "--large")) {
            large = true;
            continue;
        }
        if (!strcmp(key, "--roofline")) {
            roofline = true;
            continue;
        }
        if (!strcmp(key, "--f16-matmul")) {
            f16_matmul = true;
            matmul_bits_set = true;
            continue;
        }
        if (!strcmp(key, "--f32-matmul")) {
            f16_matmul = false;
            matmul_bits_set = true;
            continue;
        }
        CHECK(i < argc, "missing option value");
        const char *value = argv[i++];
        if (!strcmp(key, "--config")) config_path = value;
        else if (!strcmp(key, "--weights")) weights = value;
        else if (!strcmp(key, "--logits")) logits_path = value;
        else if (!strcmp(key, "--isa")) { isa = value; has_isa = true; }
        else if (!strcmp(key, "--runs")) runs = parse_number(value, 1U, 10000U);
        else if (!strcmp(key, "--warmups")) warmups = parse_number(value, 0U, 10000U);
        else if (!strcmp(key, "--prompt")) { prompt_len = parse_number(value, 1U, 32768U); has_prompt = true; }
        else if (!strcmp(key, "--decode")) decode_len = parse_number(value, 1U, 8192U);
        else if (!strcmp(key, "--ctx")) { ctx_len = parse_number(value, 1U, 32768U); has_ctx = true; }
        else if (!strcmp(key, "--chunk")) { chunk_override = parse_number(value, 1U, 8192U); has_chunk = true; }
        else if (!strcmp(key, "--stream-ceiling")) stream_ceiling_override = parse_positive_double(value);
        else if (!strcmp(key, "--gemm-ceiling")) gemm_ceiling_override = parse_positive_double(value);
        else if (!strcmp(key, "--dtype")) {
            if (!strcmp(value, "f32")) synth_dtype = VELRI_TYPE_F32;
            else if (!strcmp(value, "f16")) synth_dtype = VELRI_TYPE_F16;
            else if (!strcmp(value, "bf16")) synth_dtype = VELRI_TYPE_BF16;
            else if (!strcmp(value, "w8a8")) synth_dtype = VELRI_TYPE_W8A8;
            else CHECK(false, "unknown --dtype (expected f32|f16|bf16|w8a8)");
        } else {
            CHECK(false, "unknown benchmark option");
        }
    }
    if (has_ctx && !has_prompt) prompt_len = ctx_len;
    unsigned init_ctx = has_ctx ? ctx_len : prompt_len;
    CHECK(init_ctx >= prompt_len, "--ctx must be >= --prompt");
    CHECK(!weights || !logits_path || strcmp(weights, logits_path), "weights and logits need distinct paths");
    CHECK(!strcmp(isa, "auto") || !strcmp(isa, "base") || !strcmp(isa, "avx2") || !strcmp(isa, "avx512"),
          "unknown CPU ISA");

    velri_ctx *ctx = nullptr;
    velri_config *vcfg = nullptr;
    char resolved_model_path[1024] = {0};
    char error[512] = {0};
    char workers_buf[32];
    const char *cpu_only[] = {"cpu"};
    velri_backend_opt bopts[3];
    uint32_t num_bopts = 0U;
    if (workers > 0U) {
        snprintf(workers_buf, sizeof(workers_buf), "%u", workers);
        bopts[num_bopts++] = (velri_backend_opt){"cpu", "threads", workers_buf};
    }

    if (config_path) {
        size_t cfg_len = 0U;
        char *cfg_json = read_file_all(config_path, &cfg_len);
        CHECK(cfg_json != nullptr && cfg_len > 0U, "failed reading --config JSON file");
        velri_rc prc = velri_config_parse(cfg_json, cfg_len, &vcfg, error, sizeof(error));
        free(cfg_json);
        CHECK_RC(prc, error[0] ? error : "velri_config_parse");
        velri_server_config srv_cfg;
        memset(&srv_cfg, 0, sizeof(srv_cfg));
        CHECK_RC(velri_config_get_server(vcfg, &srv_cfg), "velri_config_get_server");
        if (!weights && srv_cfg.model_path[0] != '\0') {
            resolve_model_path_rel(config_path, srv_cfg.model_path, resolved_model_path,
                                   sizeof(resolved_model_path));
            weights = resolved_model_path;
        }
        if (has_isa) {
            bopts[num_bopts++] = (velri_backend_opt){"cpu", "variant", isa};
        }
        if (matmul_bits_set) {
            bopts[num_bopts++] =
                (velri_backend_opt){"vulkan", "prefill-matmul-bits", f16_matmul ? "16" : "32"};
        }
        velri_ctx_options options = {
            .backends = (explicit_backend && !gpu) ? cpu_only : nullptr,
            .num_backends = (explicit_backend && !gpu) ? 1U : 0U,
            .backend_options = num_bopts ? bopts : nullptr,
            .num_backend_options = num_bopts,
        };
        velri_rc rc = velri_ctx_create_from_config(&options, vcfg, &ctx, error, sizeof(error));
        CHECK_RC(rc, error[0] ? error : "velri_ctx_create_from_config");
    } else {
        char config[256];
        if (gpu) {
            snprintf(config, sizeof(config),
                     "{\"backends\":{\"cpu\":{\"variant\":\"%s\"},\"vulkan\":{\"prefill-matmul-bits\":%u}}}",
                     isa, f16_matmul ? 16U : 32U);
        } else {
            snprintf(config, sizeof(config), "{\"backends\":{\"cpu\":{\"variant\":\"%s\"}}}", isa);
        }
        velri_ctx_options options = {
            .backends = gpu ? nullptr : cpu_only,
            .num_backends = gpu ? 0U : 1U,
            .backend_options = num_bopts ? bopts : nullptr,
            .num_backend_options = num_bopts,
        };
        velri_rc rc = velri_ctx_create_from_json(&options, config, strlen(config), &ctx, error, sizeof(error));
        CHECK_RC(rc, error);
    }

    velri_model_desc desc = {
        .arch = VELRI_ARCH_LLAMA, .vocab_size = 8192U, .max_position_embeddings = 9216U,
        .hidden_size = large ? 4096U : 768U,
        .num_hidden_layers = large ? 4U : 8U,
        .num_attention_heads = large ? 32U : 12U,
        .num_key_value_heads = large ? 8U : 4U,
        .head_dim = large ? 128U : 64U,
        .intermediate_size = large ? 11008U : 2048U,
        .norm_eps = 1e-6f, .hidden_act = VELRI_ACTIVATION_SILU, .weight_type = synth_dtype,
        .rope_theta = 10000.0f, .rotary_dim = large ? 128U : 64U, .rope_mode = VELRI_ROTARY_HALF,
    };
    velri_model *model;
    weight_pool pool = {0};
    if (weights) {
        CHECK_RC(velri_model_load_file(ctx, weights, &model), velri_ctx_last_error(ctx));
        CHECK_RC(velri_model_get_desc(model, &desc), velri_ctx_last_error(ctx));
    } else {
        CHECK_RC(velri_model_create_synthetic(ctx, &desc, &model), "synthetic Llama");
        populate_llama_weights(model, &desc, &pool);
    }
    CHECK(desc.max_position_embeddings >= init_ctx + decode_len, "checkpoint context too short");

    uint32_t req_chunk = 512U;
    velri_program_options opts;
    memset(&opts, 0, sizeof(opts));
    if (vcfg) {
        opts.config = vcfg;
        opts.max_ctx = has_ctx ? (init_ctx + decode_len) : 0U;
        opts.prefill_chunk_size = has_chunk ? chunk_override : 0U;
    } else {
        const char *placement = gpu ? "{\"model\":{\"store\":\"vram:0\",\"compute\":\"vulkan:0\"}}"
                                    : "{\"model\":{\"store\":\"ram:0\",\"compute\":\"cpu:0\"}}";
        uint32_t req_max_ctx = (weights || large || has_prompt || has_ctx)
                                   ? (init_ctx + decode_len)
                                   : desc.max_position_embeddings;
        if (has_chunk) {
            req_chunk = chunk_override;
        } else if (weights || has_prompt || large) {
            req_chunk = prompt_len <= 512U ? prompt_len : 512U;
        }
        opts.max_ctx = req_max_ctx;
        opts.prefill_chunk_size = req_chunk;
        opts.placement_json = placement;
        opts.placement_json_len = strlen(placement);
    }
    velri_program *program;
    velri_rc rc = velri_program_prepare(ctx, model, &opts, &program);
    if (vcfg) {
        velri_config_destroy(vcfg);
        vcfg = nullptr;
    }
    CHECK_RC(rc, velri_ctx_last_error(ctx));

    velri_program_mem_report mem_report = {0};
    CHECK_RC(velri_program_memory_report(program, &mem_report), "program memory report");
    CHECK(mem_report.max_ctx >= init_ctx + decode_len, "program max_ctx shorter than prompt+decode");
    req_chunk = mem_report.prefill_chunk_size;

    /* Record per-device host/GPU classification before context teardown for roofline summary. */
    bool dev_is_host[VELRI_PROGRAM_MAX_DEVICES] = {false};
    bool any_gpu_active = false;
    for (uint32_t d = 0U; d < mem_report.num_devices; ++d) {
        velri_device_info dinfo;
        memset(&dinfo, 0, sizeof(dinfo));
        if (velri_ctx_device_info(ctx, mem_report.devices[d].device_id, &dinfo) == VELRI_RC_OK) {
            dev_is_host[d] = dinfo.is_host_memory;
            if (!dinfo.is_host_memory &&
                (mem_report.devices[d].weight_bytes > 0U || mem_report.devices[d].state_bytes > 0U)) {
                any_gpu_active = true;
            }
        }
    }
    if (config_path && !explicit_backend) {
        gpu = any_gpu_active;
    }

    velri_session *session;
    CHECK_RC(velri_session_create(program, nullptr, &session), "create session");

    int32_t *prompt_buf = (int32_t *)calloc(init_ctx, sizeof(int32_t));
    int32_t *reference = (int32_t *)calloc((size_t)decode_len + 1U, sizeof(int32_t));
    int32_t *trajectory = (int32_t *)calloc((size_t)decode_len + 1U, sizeof(int32_t));
    CHECK(prompt_buf && reference && trajectory, "alloc token buffers");
    for (uint32_t j = 0U; j < init_ctx; ++j) prompt_buf[j] = (int32_t)((37U * j + 11U) % desc.vocab_size);

    const velri_sampling_params greedy = {.temperature = 0.0f};
    FILE *oracle = logits_path ? fopen(logits_path, "wb") : nullptr;
    CHECK(!logits_path || oracle, "open logits snapshot");
    if (oracle && warmups == 0U) warmups = 1U;
    double total_ms = 0.0;
    double total_prefill_ms = 0.0;
    puts("run,tokens,total_ms,ms_per_token,tokens_per_s");
    for (unsigned run = 0U; run < warmups + runs; ++run) {
        if (run) CHECK_RC(velri_session_reset(session), "reset");
        velri_step_result result;
        uint64_t p_start = velri_os_monotonic_ns();
        CHECK_RC(velri_session_step(session, prompt_buf, prompt_len, &greedy, nullptr, &result), "prefill");
        double p_ms = (double)(velri_os_monotonic_ns() - p_start) * 1e-6;
        if (init_ctx > prompt_len) {
            CHECK_RC(velri_session_step(session, prompt_buf + prompt_len, init_ctx - prompt_len,
                                        &greedy, nullptr, &result),
                     "ctx fill");
        }
        save_logits(oracle, &result);
        trajectory[0] = result.sampled_token;
        uint64_t start = velri_os_monotonic_ns();
        for (unsigned j = 0U; j < decode_len; ++j) {
            CHECK_RC(velri_session_step(session, &trajectory[j], 1U, &greedy, nullptr, &result), "decode");
            trajectory[j + 1U] = result.sampled_token;
            save_logits(oracle, &result);
        }
        double ms = (double)(velri_os_monotonic_ns() - start) * 1e-6;
        if (oracle) {
            CHECK(!fclose(oracle), "close logits snapshot");
            oracle = nullptr;
        }
        CHECK(result.kv_len == init_ctx + decode_len, "unexpected final KV length");
        if (!run) memcpy(reference, trajectory, ((size_t)decode_len + 1U) * sizeof(int32_t));
        else CHECK(!memcmp(reference, trajectory, ((size_t)decode_len + 1U) * sizeof(int32_t)),
                   "greedy token sequence changed");
        if (run >= warmups) {
            printf("%u,%u,%.4f,%.6f,%.3f\n", run - warmups + 1U, decode_len, ms, ms / decode_len,
                   decode_len * 1000.0 / ms);
            total_ms += ms;
            total_prefill_ms += p_ms;
        }
    }
    printf("all,%u,%.4f,%.6f,%.3f\n", runs * decode_len, total_ms, total_ms / (runs * decode_len),
           runs * decode_len * 1000.0 / total_ms);
    uint64_t hash = UINT64_C(14695981039346656037);
    for (unsigned j = 0U; j <= decode_len; ++j)
        for (unsigned shift = 0U; shift < 32U; shift += 8U)
            hash = (hash ^ (((uint32_t)reference[j] >> shift) & 255U)) * UINT64_C(1099511628211);
    fprintf(stderr, "trajectory_fnv1a64=%016" PRIx64 "\n", hash);

    free(trajectory);
    free(reference);
    free(prompt_buf);
    CHECK_RC(velri_session_destroy(session), "destroy session");
    CHECK_RC(velri_program_destroy(program), "destroy program");
    CHECK_RC(velri_model_destroy(model), "destroy model");
    pool_destroy(&pool);
    CHECK_RC(velri_ctx_destroy(ctx), "destroy context");

    if (roofline) {
        size_t weight_bytes = 0U, gpu_weight_bytes = 0U, cpu_weight_bytes = 0U;
        size_t kv_bytes = 0U, scratch_bytes = 0U;
        for (uint32_t d = 0U; d < mem_report.num_devices; ++d) {
            weight_bytes += mem_report.devices[d].weight_bytes;
            if (dev_is_host[d]) cpu_weight_bytes += mem_report.devices[d].weight_bytes;
            else gpu_weight_bytes += mem_report.devices[d].weight_bytes;
            kv_bytes += mem_report.devices[d].state_bytes;
            scratch_bytes += mem_report.devices[d].scratch_packed_bytes;
        }

        double stream_gbps = stream_ceiling_override;
        double gemm_tflops = gemm_ceiling_override;
        if (stream_gbps <= 0.0 || gemm_tflops <= 0.0) {
            measure_builtin_ceilings(gpu, f16_matmul, workers, isa, &desc,
                                     stream_gbps <= 0.0, gemm_tflops <= 0.0,
                                     &stream_gbps, &gemm_tflops);
        }

        const double L = (double)desc.num_hidden_layers;
        const double D = (double)desc.hidden_size;
        const double I = (double)desc.intermediate_size;
        const double V = (double)desc.vocab_size;
        const double nh = (double)desc.num_attention_heads;
        const double nkvh = (double)(desc.num_key_value_heads ? desc.num_key_value_heads
                                                              : desc.num_attention_heads);
        const double hd = (double)(desc.head_dim ? desc.head_dim
                                                 : (desc.hidden_size / desc.num_attention_heads));
        const double q_dim = nh * hd;
        const double kv_dim = nkvh * hd;
        const double mlp_mats = (desc.arch == VELRI_ARCH_GPT2) ? 2.0 : 3.0;
        const double T = (double)prompt_len;

        double prefill_flops = 0.0;
        double total_kv_cap_elems = 0.0;
        double total_kv_read_elems = 0.0;
        double gdn_state_bytes_total = 0.0;
        double gdn_state_rw_bytes = 0.0;
        size_t active_weight_bytes = 0U;

        if (desc.arch == VELRI_ARCH_QWEN4) {
            const double hc = (desc.hc_count > 1U) ? (double)desc.hc_count : 1.0;
            const double hc_lr = (double)desc.hc_lowrank;
            const double hc_dim = hc * D;
            const double gdn_hk = (double)desc.linear_num_key_heads;
            const double gdn_hv = (double)desc.linear_num_value_heads;
            const double gdn_dk = (double)desc.linear_key_head_dim;
            const double gdn_dv = (double)desc.linear_value_head_dim;
            const double gdn_kdim = gdn_hk * gdn_dk;
            const double gdn_vdim = gdn_hv * gdn_dv;
            const double gdn_cdim = 2.0 * gdn_kdim + gdn_vdim;
            const double conv_k = (double)(desc.linear_conv_kernel_dim ? desc.linear_conv_kernel_dim : 4U);
            const double q_proj_out = desc.attn_gated_q ? (2.0 * q_dim) : q_dim;
            const double idx_q = (double)desc.indexer_n_heads * (double)desc.indexer_head_dim;
            const double idx_kv = (double)desc.indexer_kv_heads * (double)desc.indexer_head_dim;
            const bool has_idx = (desc.indexer_budget > 0U);
            const bool has_moe = (desc.num_experts > 0U);
            const double n_exp = (double)desc.num_experts;
            const double top_k = (double)desc.num_experts_per_tok;
            const double moe_i = (double)desc.moe_intermediate_size;
            const double sh_i = (double)desc.shared_expert_intermediate_size;

            double dense_elems = 0.0;
            double moe_elems = 0.0;
            double active_moe_elems = 0.0;

            for (uint32_t l = 0U; l < desc.num_hidden_layers; ++l) {
                const bool is_linear = (desc.layer_types[l] == (uint8_t)VELRI_LAYER_LINEAR_ATTN);
                const double T_mlp = (l + 1U == desc.num_hidden_layers) ? 1.0 : T;

                /* Hyper-Connections: 2 HC blocks/layer (pre-token-mixer + pre-channel-mixer). */
                if (hc > 1.0) {
                    const double hc_one_elems = 2.0 * hc_lr * hc_dim + hc * hc_dim;
                    dense_elems += 2.0 * hc_one_elems;
                    prefill_flops += 2.0 * T * hc_one_elems + 2.0 * T_mlp * hc_one_elems;
                }

                if (is_linear) {
                    const double gdn_lin_elems =
                        (gdn_cdim + gdn_vdim + 2.0 * gdn_hv) * D + D * gdn_vdim;
                    dense_elems += gdn_lin_elems;
                    prefill_flops += 2.0 * T * gdn_lin_elems + 6.0 * T * gdn_hv * gdn_dk * gdn_dv;
                    const double layer_state_b =
                        (gdn_hv * gdn_dk * gdn_dv + gdn_cdim * (conv_k > 1.0 ? (conv_k - 1.0) : 0.0)) *
                        (double)sizeof(float);
                    gdn_state_bytes_total += layer_state_b;
                    gdn_state_rw_bytes += 2.0 * layer_state_b;
                } else {
                    double qsa_lin_elems = (q_proj_out + 2.0 * kv_dim) * D + D * q_dim;
                    if (has_idx) {
                        qsa_lin_elems += (idx_q + idx_kv) * D;
                    }
                    dense_elems += qsa_lin_elems;
                    prefill_flops += 2.0 * T * qsa_lin_elems;

                    uint32_t eff_w = has_idx ? desc.indexer_budget : desc.sliding_window;
                    double pairs = 0.0;
                    if (eff_w == 0U || eff_w >= prompt_len) {
                        pairs = 0.5 * T * (T + 1.0);
                    } else {
                        double w = (double)eff_w;
                        pairs = 0.5 * w * (w + 1.0) + (T - w) * w;
                    }
                    prefill_flops += 4.0 * nh * hd * pairs;

                    uint32_t cap = mem_report.max_ctx;
                    if (desc.sliding_window > 0U && desc.sliding_window < mem_report.max_ctx) {
                        uint32_t ring_cap = desc.sliding_window + req_chunk - 1U;
                        if (ring_cap < cap) cap = ring_cap;
                    }
                    total_kv_cap_elems += 2.0 * (double)cap * nkvh * hd;

                    double sum_ctx = 0.0;
                    for (unsigned j = 0U; j < decode_len; ++j) {
                        uint32_t c = init_ctx + j + 1U;
                        if (eff_w > 0U && c > eff_w) c = eff_w;
                        sum_ctx += (double)c;
                    }
                    double avg_c = (decode_len > 0U) ? (sum_ctx / (double)decode_len) : 0.0;
                    total_kv_read_elems += 2.0 * avg_c * nkvh * hd;
                }

                /* Channel mixer: routed MoE + shared expert or dense MLP. */
                if (has_moe) {
                    const double router_e = n_exp * D;
                    const double shared_e = 3.0 * sh_i * D + (desc.has_shared_expert_gate ? D : 0.0);
                    const double routed_all_e = n_exp * 3.0 * moe_i * D;
                    const double routed_act_e = top_k * 3.0 * moe_i * D;
                    dense_elems += router_e + shared_e;
                    moe_elems += routed_all_e;
                    active_moe_elems += routed_act_e;
                    prefill_flops += 2.0 * T_mlp * (router_e + shared_e + routed_act_e);
                } else {
                    const double mlp_e = 3.0 * I * D;
                    dense_elems += mlp_e;
                    prefill_flops += 2.0 * T_mlp * mlp_e;
                }
            }

            /* PLE per-layer projections (key_proj + value_proj). */
            if (desc.ple_num_layers > 0U && desc.ple_embed_dim > 0U) {
                const double ple_proj_e = (double)desc.ple_num_layers * (hc_dim + D) * (double)desc.ple_embed_dim;
                dense_elems += ple_proj_e;
                prefill_flops += 2.0 * T * ple_proj_e;
            }
            /* Final HC mixer + LM head (last token only). */
            if (hc > 1.0) {
                const double final_hc_e = 2.0 * hc_lr * hc_dim;
                dense_elems += final_hc_e;
                prefill_flops += 2.0 * final_hc_e;
            }
            dense_elems += V * D;
            prefill_flops += 2.0 * V * D;

            const double active_elems = dense_elems + active_moe_elems;
            const double ple_table_elems =
                (desc.ple_num_layers > 0U && desc.ple_embed_dim > 0U &&
                 desc.ngram_vocab_size_base > 0U)
                    ? ((double)desc.ple_num_layers * (double)desc.ngram_vocab_size_base *
                       (double)desc.ple_embed_dim)
                    : 0.0;
            const double ple_row_elems =
                (desc.ple_num_layers > 0U && desc.ple_embed_dim > 0U)
                    ? ((double)desc.ple_num_layers * (double)desc.ple_embed_dim)
                    : 0.0;
            if (!desc.is_quantized) {
                const double w_elem_b =
                    (desc.weight_type == VELRI_TYPE_W8A8)
                        ? 1.0
                        : ((desc.weight_type == VELRI_TYPE_F16 || desc.weight_type == VELRI_TYPE_BF16)
                               ? 2.0
                               : 4.0);
                active_weight_bytes = (size_t)(active_elems * w_elem_b +
                                               ple_row_elems * (double)sizeof(float));
            } else {
                const double embed_elems = desc.tie_word_embeddings ? 0.0 : (V * D);
                const double resident_ple_elems = (mem_report.disk_bytes == 0U) ? ple_table_elems : 0.0;
                const double resident_elems = dense_elems + moe_elems + embed_elems + resident_ple_elems;
                const double frac = (resident_elems > 0.0)
                                        ? ((active_elems + ple_row_elems) / resident_elems)
                                        : 1.0;
                active_weight_bytes = (size_t)((double)weight_bytes * frac);
            }
        } else {
            /* Strictly useful prefill FLOPs: linear projections + causal/sliding SDPA + final-token LM head. */
            const double linear_flops_per_layer =
                2.0 * T * (q_dim * D + 2.0 * kv_dim * D + D * q_dim + mlp_mats * I * D);
            double total_attn_flops = 0.0;
            for (uint32_t l = 0U; l < desc.num_hidden_layers; ++l) {
                bool is_global = (desc.sliding_window_pattern > 0U) &&
                                 (((l + 1U) % desc.sliding_window_pattern) == 0U);
                uint32_t sw = is_global ? 0U : desc.sliding_window;
                double pairs = 0.0;
                if (sw == 0U || sw >= prompt_len) {
                    pairs = 0.5 * T * (T + 1.0);
                } else {
                    double w = (double)sw;
                    pairs = 0.5 * w * (w + 1.0) + (T - w) * w;
                }
                total_attn_flops += 4.0 * nh * hd * pairs;

                uint32_t cap = mem_report.max_ctx;
                if (sw > 0U && sw < mem_report.max_ctx) {
                    uint32_t ring_cap = sw + req_chunk - 1U;
                    if (ring_cap < cap) cap = ring_cap;
                }
                total_kv_cap_elems += 2.0 * (double)cap * nkvh * hd;

                double sum_ctx = 0.0;
                for (unsigned j = 0U; j < decode_len; ++j) {
                    uint32_t c = init_ctx + j + 1U;
                    if (sw > 0U && c > sw) c = sw;
                    sum_ctx += (double)c;
                }
                double avg_c = (decode_len > 0U) ? (sum_ctx / (double)decode_len) : 0.0;
                total_kv_read_elems += 2.0 * avg_c * nkvh * hd;
            }
            prefill_flops = L * linear_flops_per_layer + total_attn_flops + 2.0 * V * D;

            /* Honest logical decode bytes read per token (excluding untied full embeddings, RoPE tables,
             * and any backend-private weight panel padding). */
            if (!desc.is_quantized) {
                const bool is_gpt2 = (desc.arch == VELRI_ARCH_GPT2);
                const bool is_w8 = (desc.weight_type == VELRI_TYPE_W8A8);
                const size_t w_elem_b =
                    is_w8 ? 1U
                          : ((desc.weight_type == VELRI_TYPE_F16 || desc.weight_type == VELRI_TYPE_BF16)
                                 ? 2U
                                 : 4U);
                const size_t embed_elem_b = (is_w8) ? 4U : w_elem_b;
                const size_t qd = (size_t)desc.num_attention_heads * (size_t)hd;
                const size_t kvd = (size_t)nkvh * (size_t)hd;
                const size_t hs = (size_t)desc.hidden_size;
                const size_t isz = (size_t)desc.intermediate_size;
                const size_t vs = (size_t)desc.vocab_size;
                const size_t n_mlp = is_gpt2 ? 2U : 3U;

                size_t per_layer = (qd * hs + 2U * kvd * hs + hs * qd + n_mlp * isz * hs) * w_elem_b;
                if (is_w8) {
                    size_t out_ch = qd + 2U * kvd + hs + (is_gpt2 ? (isz + hs) : (2U * isz + hs));
                    per_layer += out_ch * sizeof(float);
                }
                if (is_gpt2) {
                    per_layer += (qd + 2U * kvd + hs + isz + hs + 4U * hs) * sizeof(float);
                } else {
                    if (desc.qkv_bias) per_layer += (qd + 2U * kvd) * sizeof(float);
                    if (desc.o_bias) per_layer += hs * sizeof(float);
                    if (desc.mlp_bias) per_layer += (2U * isz + hs) * sizeof(float);
                    per_layer += (desc.post_layer_norms ? 4U : 2U) * hs * sizeof(float);
                    if (desc.qk_norm) per_layer += 2U * (size_t)hd * sizeof(float);
                }
                size_t lm_elem_b = (desc.tie_word_embeddings && is_w8) ? 4U : w_elem_b;
                size_t lm_bytes = vs * hs * lm_elem_b +
                                  ((!desc.tie_word_embeddings && is_w8) ? (vs * sizeof(float)) : 0U);
                size_t final_norm_bytes = (is_gpt2 ? 2U : 1U) * hs * sizeof(float);
                size_t embed_row_bytes = desc.tie_word_embeddings ? 0U : (hs * embed_elem_b);
                active_weight_bytes = (size_t)desc.num_hidden_layers * per_layer + lm_bytes +
                                      final_norm_bytes + embed_row_bytes;
            } else {
                size_t excl = 0U;
                if (!desc.tie_word_embeddings) {
                    size_t embed_elem_b =
                        (desc.weight_type == VELRI_TYPE_F16 || desc.weight_type == VELRI_TYPE_BF16)
                            ? 2U
                            : 4U;
                    size_t full_embed = (size_t)desc.vocab_size * (size_t)desc.hidden_size * embed_elem_b;
                    size_t one_row = (size_t)desc.hidden_size * embed_elem_b;
                    if (full_embed > one_row) excl += (full_embed - one_row);
                }
                if (desc.arch != VELRI_ARCH_GPT2) {
                    size_t rot_dim = desc.rotary_dim ? (size_t)desc.rotary_dim : (size_t)hd;
                    size_t n_tables = (desc.rope_local_theta > 0.0f) ? 2U : 1U;
                    if (mem_report.max_ctx > 1U) {
                        excl += n_tables * (size_t)(mem_report.max_ctx - 1U) * rot_dim * sizeof(float);
                    }
                }
                active_weight_bytes = (weight_bytes > excl) ? (weight_bytes - excl) : weight_bytes;
            }
        }

        const double prefill_ms = total_prefill_ms / (double)runs;
        const double prefill_s = prefill_ms * 1e-3;
        const double prefill_tok_s = (prefill_s > 0.0) ? (T / prefill_s) : 0.0;
        const double prefill_tflops = (prefill_s > 0.0) ? (prefill_flops / prefill_s / 1e12) : 0.0;
        const double prefill_pct_gemm =
            (gemm_tflops > 0.0) ? (100.0 * prefill_tflops / gemm_tflops) : 0.0;

        const double kv_only_bytes =
            ((double)kv_bytes > gdn_state_bytes_total) ? ((double)kv_bytes - gdn_state_bytes_total) : 0.0;
        const double kv_elem_b =
            (total_kv_cap_elems > 0.0 && kv_only_bytes >= total_kv_cap_elems * 3.5) ? 4.0 : 2.0;
        const double kv_read_bytes = total_kv_read_elems * kv_elem_b;

        const double decode_ms_tok = total_ms / (double)(runs * decode_len);
        const double decode_s_tok = decode_ms_tok * 1e-3;
        const double decode_tok_s = (decode_s_tok > 0.0) ? (1.0 / decode_s_tok) : 0.0;
        const double decode_total_bytes =
            (double)active_weight_bytes + gdn_state_rw_bytes + kv_read_bytes;
        const double decode_eff_gbps =
            (decode_s_tok > 0.0) ? (decode_total_bytes / decode_s_tok / 1e9) : 0.0;
        const double decode_pct_stream =
            (stream_gbps > 0.0) ? (100.0 * decode_eff_gbps / stream_gbps) : 0.0;

        printf("\n=== Roofline Summary ===\n");
        printf("backend=%s dtype=%s prompt=%u ctx=%u chunk=%u decode=%u\n",
               gpu ? "vulkan" : "cpu", weight_type_name(&desc), prompt_len, init_ctx, req_chunk,
               decode_len);
        printf("weight_bytes=%zu gpu_weight_bytes=%zu cpu_weight_bytes=%zu disk_bytes=%zu "
               "kv_bytes=%zu scratch_bytes=%zu\n",
               weight_bytes, gpu_weight_bytes, cpu_weight_bytes, mem_report.disk_bytes,
               kv_bytes, scratch_bytes);
        if (gdn_state_rw_bytes > 0.0) {
            printf("decode_active_weight_bytes=%zu decode_gdn_state_rw_bytes=%.0f "
                   "decode_kv_read_bytes=%.0f\n",
                   active_weight_bytes, gdn_state_rw_bytes, kv_read_bytes);
        } else {
            printf("decode_active_weight_bytes=%zu decode_kv_read_bytes=%.0f\n",
                   active_weight_bytes, kv_read_bytes);
        }
        printf("stream_ceiling_gbps=%.2f (%s) gemm_ceiling_tflops=%.3f (%s)\n",
               stream_gbps, stream_ceiling_override > 0.0 ? "override" : "measured",
               gemm_tflops, gemm_ceiling_override > 0.0 ? "override" : "measured");
        printf("prefill_ms=%.4f prefill_tok_s=%.2f prefill_tflops=%.4f prefill_pct_gemm=%.1f%%\n",
               prefill_ms, prefill_tok_s, prefill_tflops, prefill_pct_gemm);
        printf("decode_ms_tok=%.4f decode_tok_s=%.2f decode_eff_gbps=%.2f decode_pct_stream=%.1f%%\n",
               decode_ms_tok, decode_tok_s, decode_eff_gbps, decode_pct_stream);
    }
    return 0;
}
