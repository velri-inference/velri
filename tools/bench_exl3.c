#include "formats/exl3/exl3_internal.h"
#include "velri/velri.h"

#include <velri_lib/platform.h>
#include <velri_lib/velri_lib.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * EXL3 Roofline Micro-Benchmark (`bench_exl3`).
 *
 * Measures effective memory bandwidth (GB/s) and latency (us) for EXL3 dense & MoE
 * projections across `mul1` (3.0 / 3.5 / 4.0 bpw), `mcg` (4.0 bpw), and `3inst` (4.0 bpw)
 * on Vulkan GPU and CPU backends.
 */

static uint64_t g_rng = UINT64_C(0x123456789ABCDEF0);

static uint32_t rng_u32(void) {
    uint64_t x = g_rng;
    x ^= x >> 12U;
    x ^= x << 25U;
    x ^= x >> 27U;
    g_rng = x;
    return (uint32_t)((x * UINT64_C(2685821657736338717)) >> 32U);
}

static velri_status query_single_dev(velri_model_builder *mb, bool is_gather, bool is_tied,
                                     void *user, velri_format_weight_consumers *out) {
    (void)mb;
    (void)is_tied;
    uint32_t dev = *(const uint32_t *)user;
    memset(out, 0, sizeof(*out));
    if (dev >= 64U) {
        out->force_fallback = true;
    } else if (is_gather) {
        out->gather_consumers = UINT64_C(1) << dev;
    } else {
        out->linear_consumers = UINT64_C(1) << dev;
    }
    return VELRI_OK;
}

/* Trigger EXL3 ext-op registration on `vl_ctx` via a tiny dummy reader. */
static void ensure_exl3_ops_registered(velri_context *vl_ctx, uint32_t dev) {
    velri_format_reader dummy;
    memset(&dummy, 0, sizeof(dummy));
    dummy.num_linears = 1U;
    velri_graph *g = nullptr;
    velri_manifest man;
    velri_manifest_init(&man);
    velri_model_builder *mb = nullptr;
    velri_graph_create(&g);
    velri_mb_create(g, &man, dev, dev, nullptr, nullptr, &mb);
    velri_format_attach_opts aopts = {
        .disabled_provider_mask = 0U,
        .query_consumers = query_single_dev,
        .query_consumers_user = &dev,
    };
    velri_format_builder_ctx bctx;
    memset(&bctx, 0, sizeof(bctx));
    (void)velri_exl3_attach_builder(&dummy, vl_ctx, mb, &aopts, &bctx);
    velri_mb_destroy(mb);
    velri_graph_destroy(g);
    velri_manifest_destroy(&man);
}

static void bench_dense_case(velri_context *vl_ctx, uint32_t dev, velri_ext_op_id op_id,
                             const char *label, uint32_t rows, uint32_t in_dim, uint32_t out_dim,
                             uint32_t k2, uint32_t cb, int iters) {
    velri_graph *g = nullptr;
    if (velri_graph_create(&g) != VELRI_OK) return;
    velri_builder *b = nullptr;
    if (velri_b_create(g, dev, dev, &b) != VELRI_OK) {
        velri_graph_destroy(g);
        return;
    }

    const size_t x_dims[2] = {rows, in_dim};
    const size_t tr_bytes =
        (size_t)(in_dim / 16U) * (size_t)(out_dim / 16U) * exl3_tile_bytes(k2);
    const size_t tr_dims[1] = {tr_bytes};
    const size_t su_dims[1] = {in_dim};
    const size_t sv_dims[1] = {out_dim};
    const size_t y_dims[2] = {rows, out_dim};

    /* Allocate enough distinct cold weight slabs (>= 160 MiB, >= 3 ops/run on GPU) to exceed
     * the 48 MiB GPU L2 cache and amortize Vulkan submit + PCIe readback latency! */
    uint32_t ops_per_run = 8U;
    if (rows == 1U) {
        ops_per_run = (uint32_t)((160ULL * 1024ULL * 1024ULL + tr_bytes - 1U) / tr_bytes);
        if (ops_per_run > 20U) ops_per_run = 20U;
        if (ops_per_run < 3U) ops_per_run = 3U;
        while (ops_per_run > 1U && (uint64_t)ops_per_run * (uint64_t)tr_bytes > 1024ULL * 1024ULL * 1024ULL) {
            --ops_per_run;
        }
    } else if ((uint64_t)ops_per_run * (uint64_t)tr_bytes > 256ULL * 1024ULL * 1024ULL) {
        ops_per_run = 4U;
    }

    velri_tensor x = velri_b_input(b, VELRI_DTYPE_F32, 2U, x_dims);
    velri_tensor suh = velri_b_weight(b, 2ULL, VELRI_DTYPE_F16, 1U, su_dims);
    velri_tensor svh = velri_b_weight(b, 3ULL, VELRI_DTYPE_F16, 1U, sv_dims);
    velri_tensor y = velri_b_output(b, VELRI_DTYPE_F32, 2U, y_dims);
    velri_tensor tr_list[20];
    exl3_linear_op_params p = {
        .in_dim = in_dim,
        .out_dim = out_dim,
        .k2 = k2,
        .cb = cb,
        .flags = 0U,
        .pad = 0U,
    };
    for (uint32_t r = 0U; r < ops_per_run; ++r) {
        tr_list[r] = velri_b_weight(b, 100ULL + r, VELRI_DTYPE_U8, 1U, tr_dims);
        velri_tensor out_r = (r + 1U == ops_per_run)
                                 ? y
                                 : velri_b_scratch(b, VELRI_DTYPE_F32, 2U, y_dims);
        velri_tensor ins[5] = {x, tr_list[r], suh, svh, VELRI_TENSOR_NONE};
        (void)velri_b_custom_op(b, op_id, ins, 5U, out_r, &p, (uint32_t)sizeof(p), true);
    }
    velri_b_destroy(b);

    velri_plan *plan = nullptr;
    velri_plan_options popts = {.allow_host_fallback = false};
    velri_status st = velri_plan_prepare(vl_ctx, g, &popts, &plan);
    if (st != VELRI_OK) {
        fprintf(stderr, "  [SKIP] %s: prepare failed (%d)\n", label, (int)st);
        velri_graph_destroy(g);
        return;
    }

    uint8_t *tr_h = (uint8_t *)malloc(tr_bytes);
    uint16_t *su_h = (uint16_t *)malloc((size_t)in_dim * sizeof(uint16_t));
    uint16_t *sv_h = (uint16_t *)malloc((size_t)out_dim * sizeof(uint16_t));
    float *x_h = (float *)malloc((size_t)rows * in_dim * sizeof(float));
    float *y_h = (float *)malloc((size_t)rows * out_dim * sizeof(float));
    for (size_t i = 0U; i < tr_bytes; ++i) tr_h[i] = (uint8_t)(rng_u32() & 0xFFU);
    for (uint32_t i = 0U; i < in_dim; ++i) su_h[i] = 0x3C00U;
    for (uint32_t i = 0U; i < out_dim; ++i) sv_h[i] = 0x3C00U;
    for (size_t i = 0U; i < (size_t)rows * in_dim; ++i) {
        x_h[i] = ((float)(rng_u32() & 1023U) / 512.0f) - 1.0f;
    }

    for (uint32_t r = 0U; r < ops_per_run; ++r) {
        velri_plan_bind_weight_host(plan, tr_list[r].storage_id, tr_h, tr_bytes);
    }
    velri_plan_bind_weight_host(plan, suh.storage_id, su_h, (size_t)in_dim * sizeof(uint16_t));
    velri_plan_bind_weight_host(plan, svh.storage_id, sv_h, (size_t)out_dim * sizeof(uint16_t));

    velri_slot *slot = nullptr;
    velri_slot_create(plan, &slot);
    velri_slot_bind_host(slot, x.storage_id, x_h, (size_t)rows * in_dim * sizeof(float));
    velri_slot_bind_host(slot, y.storage_id, y_h, (size_t)rows * out_dim * sizeof(float));

    /* Warmup */
    for (int i = 0; i < 4; ++i) {
        velri_slot_run(slot, nullptr, nullptr);
    }

    int run_iters = (iters + (int)ops_per_run - 1) / (int)ops_per_run;
    if (run_iters < 5) run_iters = 5;
    uint64_t t0 = velri_os_monotonic_ns();
    for (int i = 0; i < run_iters; ++i) {
        velri_slot_run(slot, nullptr, nullptr);
    }
    uint64_t t1 = velri_os_monotonic_ns();
    double us = (double)(t1 - t0) / (1000.0 * (double)run_iters * (double)ops_per_run);
    double total_bytes = (double)tr_bytes + (double)(in_dim + out_dim) * 2.0 +
                         (double)rows * (double)(in_dim + out_dim) * 4.0;
    double gbps = (total_bytes / 1e9) / (us / 1e6);
    double tflops = (2.0 * (double)rows * (double)in_dim * (double)out_dim / 1e12) / (us / 1e6);

    printf("  %-26s T=%-3u K=%.1f cb=%-5s | %8.2f us | %6.1f GB/s | %5.2f TFLOPS | %.2f MiB\n",
           label, rows, (double)k2 * 0.5,
           (cb == EXL3_CB_MUL1) ? "mul1" : ((cb == EXL3_CB_MCG) ? "mcg" : "3inst"), us, gbps,
           tflops, (double)tr_bytes / (1024.0 * 1024.0));

    velri_slot_destroy(slot);
    velri_plan_destroy(plan);
    velri_graph_destroy(g);
    free(tr_h);
    free(su_h);
    free(sv_h);
    free(x_h);
    free(y_h);
}

static void bench_moe_case(velri_context *vl_ctx, uint32_t dev_id, velri_ext_op_id op_id,
                           const char *label, uint32_t active_t, uint32_t r_count,
                           uint32_t num_experts, uint32_t in_dim, uint32_t out_dim, uint32_t k2,
                           uint32_t cb, bool reduce_sum, int iters) {
    velri_graph *g = nullptr;
    velri_graph_create(&g);
    velri_builder *b = nullptr;
    velri_b_create(g, dev_id, dev_id, &b);

    const size_t e_tr_bytes =
        (size_t)(in_dim / 16U) * (size_t)(out_dim / 16U) * exl3_tile_bytes(k2);
    const size_t e_tr_aligned = (e_tr_bytes + 15U) & ~(size_t)15U;
    const size_t stack_bytes = (size_t)num_experts * e_tr_aligned;
    const size_t scales_elems = (size_t)num_experts * ((size_t)in_dim + (size_t)out_dim);
    const size_t meta_bytes = (size_t)num_experts * sizeof(exl3_moe_expert_meta);

    const size_t x_dims[2] = {active_t, in_dim};
    const size_t id_dims[2] = {active_t, r_count};
    const size_t tr_dims[1] = {stack_bytes};
    const size_t sc_dims[1] = {scales_elems};
    const size_t mt_dims[1] = {meta_bytes};
    const size_t y_dims2[2] = {active_t, out_dim};
    const size_t y_dims3[3] = {active_t, r_count, out_dim};

    velri_tensor x = velri_b_input(b, VELRI_DTYPE_F32, 2U, x_dims);
    velri_tensor ids = velri_b_input(b, VELRI_DTYPE_I32, 2U, id_dims);
    velri_tensor wts = velri_b_input(b, VELRI_DTYPE_F32, 2U, id_dims);
    velri_tensor tr = velri_b_weight(b, 10ULL, VELRI_DTYPE_U8, 1U, tr_dims);
    velri_tensor sc = velri_b_weight(b, 11ULL, VELRI_DTYPE_F16, 1U, sc_dims);
    velri_tensor mt = velri_b_weight(b, 12ULL, VELRI_DTYPE_U8, 1U, mt_dims);
    velri_tensor y = reduce_sum ? velri_b_output(b, VELRI_DTYPE_F32, 2U, y_dims2)
                                : velri_b_output(b, VELRI_DTYPE_F32, 3U, y_dims3);

    const uint32_t ops_per_run = (active_t == 1U) ? 8U : 4U;
    exl3_moe_op_params p = {
        .num_experts = num_experts,
        .in_dim = in_dim,
        .out_dim = out_dim,
        .flags = reduce_sum ? EXL3_FLAG_REDUCE_SUM : 0U,
        .cb_mask = (cb < 32U) ? (1U << cb) : 0U,
        .k2_mask = (k2 < 32U) ? (1U << k2) : 0U,
    };
    velri_tensor ins[6] = {x, ids, wts, tr, sc, mt};
    for (uint32_t op_i = 0U; op_i < ops_per_run; ++op_i) {
        velri_tensor out_t = (op_i + 1U == ops_per_run)
                                 ? y
                                 : (reduce_sum ? velri_b_scratch(b, VELRI_DTYPE_F32, 2U, y_dims2)
                                               : velri_b_scratch(b, VELRI_DTYPE_F32, 3U, y_dims3));
        (void)velri_b_custom_op(b, op_id, ins, 6U, out_t, &p, (uint32_t)sizeof(p), true);
    }
    velri_b_destroy(b);

    velri_plan *plan = nullptr;
    velri_plan_options popts = {.allow_host_fallback = false};
    if (velri_plan_prepare(vl_ctx, g, &popts, &plan) != VELRI_OK) {
        fprintf(stderr, "  [SKIP] %s: prepare failed\n", label);
        velri_graph_destroy(g);
        return;
    }

    uint8_t *tr_h = (uint8_t *)calloc(1U, stack_bytes);
    uint16_t *sc_h = (uint16_t *)malloc(scales_elems * sizeof(uint16_t));
    exl3_moe_expert_meta *mt_h =
        (exl3_moe_expert_meta *)calloc(num_experts, sizeof(exl3_moe_expert_meta));
    float *x_h = (float *)malloc((size_t)active_t * in_dim * sizeof(float));
    int32_t *id_h = (int32_t *)malloc((size_t)active_t * r_count * sizeof(int32_t));
    float *wt_h = (float *)malloc((size_t)active_t * r_count * sizeof(float));
    const size_t y_elems =
        reduce_sum ? (size_t)active_t * out_dim : (size_t)active_t * r_count * out_dim;
    float *y_h = (float *)malloc(y_elems * sizeof(float));

    for (size_t i = 0U; i < stack_bytes; ++i) tr_h[i] = (uint8_t)(rng_u32() & 0xFFU);
    for (size_t i = 0U; i < scales_elems; ++i) sc_h[i] = 0x3C00U;
    for (uint32_t e = 0U; e < num_experts; ++e) {
        mt_h[e].trellis_byte_off = (uint64_t)e * (uint64_t)e_tr_aligned;
        mt_h[e].k2 = k2;
        mt_h[e].cb = cb;
    }
    for (size_t i = 0U; i < (size_t)active_t * in_dim; ++i) {
        x_h[i] = ((float)(rng_u32() & 1023U) / 512.0f) - 1.0f;
    }
    for (uint32_t t = 0U; t < active_t; ++t) {
        for (uint32_t r = 0U; r < r_count; ++r) {
            id_h[t * r_count + r] = (int32_t)((t * r_count + r * 7U) % num_experts);
            wt_h[t * r_count + r] = 1.0f / (float)r_count;
        }
    }

    velri_plan_bind_weight_host(plan, tr.storage_id, tr_h, stack_bytes);
    velri_plan_bind_weight_host(plan, sc.storage_id, sc_h, scales_elems * sizeof(uint16_t));
    velri_plan_bind_weight_host(plan, mt.storage_id, mt_h, meta_bytes);

    velri_slot *slot = nullptr;
    velri_slot_create(plan, &slot);
    velri_slot_bind_host(slot, x.storage_id, x_h, (size_t)active_t * in_dim * sizeof(float));
    velri_slot_bind_host(slot, ids.storage_id, id_h, (size_t)active_t * r_count * sizeof(int32_t));
    velri_slot_bind_host(slot, wts.storage_id, wt_h, (size_t)active_t * r_count * sizeof(float));
    velri_slot_bind_host(slot, y.storage_id, y_h, y_elems * sizeof(float));

    for (int i = 0; i < 4; ++i) velri_slot_run(slot, nullptr, nullptr);

    int run_iters = (iters + (int)ops_per_run - 1) / (int)ops_per_run;
    if (run_iters < 5) run_iters = 5;
    uint64_t t0 = velri_os_monotonic_ns();
    for (int i = 0; i < run_iters; ++i) {
        velri_slot_run(slot, nullptr, nullptr);
    }
    uint64_t t1 = velri_os_monotonic_ns();

    double us = (double)(t1 - t0) / (1000.0 * (double)run_iters * (double)ops_per_run);
    double active_bytes = (double)active_t * (double)r_count *
                          ((double)e_tr_bytes + (double)(in_dim + out_dim) * 2.0);
    double gbps = (active_bytes / 1e9) / (us / 1e6);
    double tflops =
        (2.0 * (double)active_t * (double)r_count * (double)in_dim * (double)out_dim / 1e12) /
        (us / 1e6);
    printf("  %-26s T=%-3u K=%.1f cb=%-5s | %8.2f us | %6.1f GB/s | %5.2f TFLOPS | %.2f MiB (r=%u)\n",
           label, active_t, (double)k2 * 0.5,
           (cb == EXL3_CB_MUL1) ? "mul1" : ((cb == EXL3_CB_MCG) ? "mcg" : "3inst"), us, gbps,
           tflops, active_bytes / (1024.0 * 1024.0), r_count);

    velri_slot_destroy(slot);
    velri_plan_destroy(plan);
    velri_graph_destroy(g);
    free(tr_h);
    free(sc_h);
    free(mt_h);
    free(x_h);
    free(id_h);
    free(wt_h);
    free(y_h);
}

static void bench_gated_case(velri_context *vl_ctx, uint32_t dev_id, velri_ext_op_id op_id,
                             const char *label, uint32_t rows, uint32_t in_dim, uint32_t out_dim,
                             uint32_t k2, uint32_t cb, int iters) {
    velri_graph *g = nullptr;
    velri_graph_create(&g);
    velri_builder *b = nullptr;
    velri_b_create(g, dev_id, dev_id, &b);

    const size_t tr_bytes =
        (size_t)(in_dim / 16U) * (size_t)(out_dim / 16U) * exl3_tile_bytes(k2);
    const size_t sc_elems = 2U * (size_t)in_dim + 2U * (size_t)out_dim;
    const size_t x_dims[2] = {rows, in_dim};
    const size_t tr_dims[1] = {tr_bytes};
    const size_t sc_dims[1] = {sc_elems};
    const size_t y_dims[2] = {rows, out_dim};

    velri_tensor x = velri_b_input(b, VELRI_DTYPE_F32, 2U, x_dims);
    velri_tensor trg = velri_b_weight(b, 40ULL, VELRI_DTYPE_U8, 1U, tr_dims);
    velri_tensor tru = velri_b_weight(b, 41ULL, VELRI_DTYPE_U8, 1U, tr_dims);
    velri_tensor sc = velri_b_weight(b, 42ULL, VELRI_DTYPE_F16, 1U, sc_dims);
    velri_tensor y = velri_b_output(b, VELRI_DTYPE_F32, 2U, y_dims);

    const uint32_t ops_per_run = (rows == 1U) ? 8U : 4U;
    exl3_gated_linear_op_params p = {
        .in_dim = in_dim,
        .out_dim = out_dim,
        .k2_gate = k2,
        .cb_gate = cb,
        .k2_up = k2,
        .cb_up = cb,
        .flags = EXL3_FLAG_ACT_SILU_GATED,
        .pad = 0U,
    };
    velri_tensor ins[6] = {x, trg, tru, sc, VELRI_TENSOR_NONE, VELRI_TENSOR_NONE};
    for (uint32_t op_i = 0U; op_i < ops_per_run; ++op_i) {
        velri_tensor out_t = (op_i + 1U == ops_per_run)
                                 ? y
                                 : velri_b_scratch(b, VELRI_DTYPE_F32, 2U, y_dims);
        (void)velri_b_custom_op(b, op_id, ins, 6U, out_t, &p, (uint32_t)sizeof(p), true);
    }
    velri_b_destroy(b);

    velri_plan *plan = nullptr;
    velri_plan_options popts = {.allow_host_fallback = false};
    if (velri_plan_prepare(vl_ctx, g, &popts, &plan) != VELRI_OK) {
        fprintf(stderr, "  [SKIP] %s: prepare failed\n", label);
        velri_graph_destroy(g);
        return;
    }

    uint8_t *trg_h = (uint8_t *)malloc(tr_bytes);
    uint8_t *tru_h = (uint8_t *)malloc(tr_bytes);
    uint16_t *sc_h = (uint16_t *)malloc(sc_elems * sizeof(uint16_t));
    float *x_h = (float *)malloc((size_t)rows * in_dim * sizeof(float));
    float *y_h = (float *)malloc((size_t)rows * out_dim * sizeof(float));
    for (size_t i = 0U; i < tr_bytes; ++i) {
        trg_h[i] = (uint8_t)(rng_u32() & 0xFFU);
        tru_h[i] = (uint8_t)(rng_u32() & 0xFFU);
    }
    for (size_t i = 0U; i < sc_elems; ++i) sc_h[i] = 0x3C00U;
    for (size_t i = 0U; i < (size_t)rows * in_dim; ++i) {
        x_h[i] = ((float)(rng_u32() & 1023U) / 512.0f) - 1.0f;
    }

    velri_plan_bind_weight_host(plan, trg.storage_id, trg_h, tr_bytes);
    velri_plan_bind_weight_host(plan, tru.storage_id, tru_h, tr_bytes);
    velri_plan_bind_weight_host(plan, sc.storage_id, sc_h, sc_elems * sizeof(uint16_t));

    velri_slot *slot = nullptr;
    velri_slot_create(plan, &slot);
    velri_slot_bind_host(slot, x.storage_id, x_h, (size_t)rows * in_dim * sizeof(float));
    velri_slot_bind_host(slot, y.storage_id, y_h, (size_t)rows * out_dim * sizeof(float));

    for (int i = 0; i < 4; ++i) velri_slot_run(slot, nullptr, nullptr);

    int run_iters = (iters + (int)ops_per_run - 1) / (int)ops_per_run;
    if (run_iters < 5) run_iters = 5;
    uint64_t t0 = velri_os_monotonic_ns();
    for (int i = 0; i < run_iters; ++i) {
        velri_slot_run(slot, nullptr, nullptr);
    }
    uint64_t t1 = velri_os_monotonic_ns();

    double us = (double)(t1 - t0) / (1000.0 * (double)run_iters * (double)ops_per_run);
    double bytes = 2.0 * (double)tr_bytes + (double)sc_elems * 2.0 +
                   (double)rows * (double)(in_dim + out_dim) * 4.0;
    double gbps = (bytes / 1e9) / (us / 1e6);
    double tflops =
        (4.0 * (double)rows * (double)in_dim * (double)out_dim / 1e12) / (us / 1e6);
    printf("  %-26s T=%-3u K=%.1f cb=%-5s | %8.2f us | %6.1f GB/s | %5.2f TFLOPS | %.2f MiB\n",
           label, rows, (double)k2 * 0.5,
           (cb == EXL3_CB_MUL1) ? "mul1" : ((cb == EXL3_CB_MCG) ? "mcg" : "3inst"), us, gbps,
           tflops, (2.0 * (double)tr_bytes) / (1024.0 * 1024.0));

    velri_slot_destroy(slot);
    velri_plan_destroy(plan);
    velri_graph_destroy(g);
    free(trg_h);
    free(tru_h);
    free(sc_h);
    free(x_h);
    free(y_h);
}

int main(int argc, char **argv) {
    const char *want = (argc > 1) ? argv[1] : "vulkan";
    const char *cpu_var = (argc > 2) ? argv[2] : nullptr;
    velri_backend_option bopt = {.backend_name = "cpu", .key = "variant", .value = cpu_var};
    velri_context_config copts = {0};
    if (cpu_var) {
        copts.options = &bopt;
        copts.num_options = 1U;
    }
    velri_context *vl_ctx = nullptr;
    if (velri_context_create(cpu_var ? &copts : nullptr, &vl_ctx) != VELRI_OK) {
        fprintf(stderr, "failed creating context\n");
        return 1;
    }

    uint32_t ndev = velri_context_device_count(vl_ctx);
    uint32_t chosen = UINT32_MAX;
    for (uint32_t d = 0U; d < ndev; ++d) {
        velri_device_caps caps;
        if (velri_context_device_caps(vl_ctx, d, &caps) != VELRI_OK) continue;
        if (strcmp(want, "cpu") == 0 && caps.is_host_memory) {
            chosen = d;
            break;
        }
        if (strcmp(want, "vulkan") == 0 && !caps.is_host_memory &&
            strstr(caps.device_name, "llvmpipe") == nullptr) {
            chosen = d;
            break;
        }
    }
    if (chosen == UINT32_MAX) {
        fprintf(stderr, "device '%s' not found\n", want);
        velri_context_destroy(vl_ctx);
        return 1;
    }

    velri_device_caps caps;
    velri_context_device_caps(vl_ctx, chosen, &caps);
    printf("=== EXL3 Roofline Benchmark on dev %u (%s%s%s) ===\n", chosen, caps.device_name,
           cpu_var ? ", variant=" : "", cpu_var ? cpu_var : "");

    ensure_exl3_ops_registered(vl_ctx, chosen);
    velri_ext_op_id lin_id = VELRI_EXT_OP_INVALID_ID;
    velri_ext_op_id moe_id = VELRI_EXT_OP_INVALID_ID;
    velri_ext_op_id gated_id = VELRI_EXT_OP_INVALID_ID;
    if (velri_context_find_ext_op(vl_ctx, VELRI_EXL3_LINEAR_EXT_OP_NAME, &lin_id) != VELRI_OK ||
        velri_context_find_ext_op(vl_ctx, VELRI_EXL3_MOE_EXT_OP_NAME, &moe_id) != VELRI_OK ||
        velri_context_find_ext_op(vl_ctx, VELRI_EXL3_GATED_LINEAR_EXT_OP_NAME, &gated_id) !=
            VELRI_OK) {
        fprintf(stderr, "failed finding EXL3 ext ops\n");
        velri_context_destroy(vl_ctx);
        return 1;
    }

    const int dec_iters = (strcmp(want, "cpu") == 0) ? 20 : 100;
    const int pre_iters = (strcmp(want, "cpu") == 0) ? 3 : 20;

    printf("\n--- Decode (T=1) ---\n");
    bench_dense_case(vl_ctx, chosen, lin_id, "dense_4096x4096", 1U, 4096U, 4096U, 6U, EXL3_CB_MUL1, dec_iters);
    bench_dense_case(vl_ctx, chosen, lin_id, "dense_4096x4096", 1U, 4096U, 4096U, 7U, EXL3_CB_MUL1, dec_iters);
    bench_dense_case(vl_ctx, chosen, lin_id, "dense_4096x4096", 1U, 4096U, 4096U, 8U, EXL3_CB_MUL1, dec_iters);
    bench_dense_case(vl_ctx, chosen, lin_id, "dense_4096x4096_mcg", 1U, 4096U, 4096U, 8U, EXL3_CB_MCG, dec_iters);
    bench_dense_case(vl_ctx, chosen, lin_id, "dense_4096x14336", 1U, 4096U, 14336U, 7U, EXL3_CB_MUL1, dec_iters);
    bench_dense_case(vl_ctx, chosen, lin_id, "dense_4096x14336", 1U, 4096U, 14336U, 8U, EXL3_CB_MUL1, dec_iters);
    bench_dense_case(vl_ctx, chosen, lin_id, "dense_2048x10240", 1U, 2048U, 10240U, 7U, EXL3_CB_MUL1, dec_iters);
    bench_dense_case(vl_ctx, chosen, lin_id, "dense_2048x512", 1U, 2048U, 512U, 14U, EXL3_CB_MUL1, dec_iters);
    bench_gated_case(vl_ctx, chosen, gated_id, "gated_2048x512_silu", 1U, 2048U, 512U, 14U, EXL3_CB_MUL1, dec_iters);
    bench_dense_case(vl_ctx, chosen, lin_id, "dense_512x2048", 1U, 512U, 2048U, 14U, EXL3_CB_MUL1, dec_iters);
    bench_dense_case(vl_ctx, chosen, lin_id, "dense_2048x4096", 1U, 2048U, 4096U, 14U, EXL3_CB_MUL1, dec_iters);
    bench_dense_case(vl_ctx, chosen, lin_id, "dense_4096x2048", 1U, 4096U, 2048U, 14U, EXL3_CB_MUL1, dec_iters);
    bench_dense_case(vl_ctx, chosen, lin_id, "dense_2048x8192", 1U, 2048U, 8192U, 14U, EXL3_CB_MUL1, dec_iters);
    bench_dense_case(vl_ctx, chosen, lin_id, "dense_4096x4096", 1U, 4096U, 4096U, 4U, EXL3_CB_MUL1, dec_iters);
    bench_dense_case(vl_ctx, chosen, lin_id, "dense_4096x4096", 1U, 4096U, 4096U, 10U, EXL3_CB_MUL1, dec_iters);
    bench_dense_case(vl_ctx, chosen, lin_id, "dense_4096x4096", 1U, 4096U, 4096U, 16U, EXL3_CB_MUL1, dec_iters);
    bench_dense_case(vl_ctx, chosen, lin_id, "lm_head_4096x151936", 1U, 4096U, 151936U, 8U, EXL3_CB_MUL1, dec_iters);
    bench_dense_case(vl_ctx, chosen, lin_id, "lm_head_2048x248320", 1U, 2048U, 248320U, 7U, EXL3_CB_MUL1, dec_iters);

    printf("\n--- MoE Decode (T=1, r=8, E=64) ---\n");
    bench_moe_case(vl_ctx, chosen, moe_id, "moe_2048x1024_r8_up", 1U, 8U, 64U, 2048U, 1024U, 7U, EXL3_CB_MUL1, false, dec_iters);
    bench_moe_case(vl_ctx, chosen, moe_id, "moe_2048x1024_r8_up", 1U, 8U, 64U, 2048U, 1024U, 8U, EXL3_CB_MUL1, false, dec_iters);
    bench_moe_case(vl_ctx, chosen, moe_id, "moe_512x2048_r8_dn", 1U, 8U, 64U, 512U, 2048U, 7U, EXL3_CB_MUL1, true, dec_iters);
    bench_moe_case(vl_ctx, chosen, moe_id, "moe_512x2048_r8_dn", 1U, 8U, 64U, 512U, 2048U, 8U, EXL3_CB_MUL1, true, dec_iters);

    printf("\n--- MoE Decode 3bpw (T=1, r=8, E=256) ---\n");
    bench_moe_case(vl_ctx, chosen, moe_id, "moe_2048x512_r8_gate", 1U, 8U, 256U, 2048U, 512U, 6U, EXL3_CB_MUL1, false, dec_iters);
    bench_moe_case(vl_ctx, chosen, moe_id, "moe_2048x1024_r8_gu", 1U, 8U, 256U, 2048U, 1024U, 6U, EXL3_CB_MUL1, false, dec_iters);
    bench_moe_case(vl_ctx, chosen, moe_id, "moe_512x2048_r8_dn", 1U, 8U, 256U, 512U, 2048U, 6U, EXL3_CB_MUL1, true, dec_iters);

    printf("\n--- Prefill (T=512) ---\n");
    bench_dense_case(vl_ctx, chosen, lin_id, "prefill_2048x6144", 512U, 2048U, 6144U, 7U, EXL3_CB_MUL1, pre_iters);
    bench_dense_case(vl_ctx, chosen, lin_id, "prefill_2048x6144", 512U, 2048U, 6144U, 8U, EXL3_CB_MUL1, pre_iters);
    bench_dense_case(vl_ctx, chosen, lin_id, "prefill_2048x8192", 512U, 2048U, 8192U, 14U, EXL3_CB_MUL1, pre_iters);
    bench_dense_case(vl_ctx, chosen, lin_id, "prefill_2048x512", 512U, 2048U, 512U, 14U, EXL3_CB_MUL1, pre_iters);
    bench_gated_case(vl_ctx, chosen, gated_id, "prefill_gated_2048x512", 512U, 2048U, 512U, 14U, EXL3_CB_MUL1, pre_iters);
    bench_moe_case(vl_ctx, chosen, moe_id, "prefill_moe_2048x1024", 512U, 8U, 256U, 2048U, 1024U, 6U, EXL3_CB_MUL1, false, pre_iters);
    bench_moe_case(vl_ctx, chosen, moe_id, "prefill_moe_512x2048", 512U, 8U, 256U, 512U, 2048U, 6U, EXL3_CB_MUL1, true, pre_iters);
    bench_moe_case(vl_ctx, chosen, moe_id, "prefill_moe_e64_2048x1024", 512U, 8U, 64U, 2048U, 1024U, 6U, EXL3_CB_MUL1, false, pre_iters);
    bench_moe_case(vl_ctx, chosen, moe_id, "prefill_moe_e64_512x2048", 512U, 8U, 64U, 512U, 2048U, 6U, EXL3_CB_MUL1, true, pre_iters);

    velri_context_destroy(vl_ctx);
    return 0;
}
