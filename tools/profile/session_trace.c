/* Benchmark-only observers. The timed executable links the ordinary backend directly. */
#include "session_trace.h"
#include "velri/velri.h"
#include <velri_lib/platform.h>
#include "runtime/sampler.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

bool trace_active;
static unsigned run, position;
static FILE *trace_file;

void trace_fail(const char *message) {
    fprintf(stderr, "session profiler: %s\n", message);
    exit(EXIT_FAILURE);
}

static int shape_item(char *dst, size_t size, const velri_submit_item *item) {
    if (item->region) {
        const velri_resolved_region *reg = item->region;
        const size_t x_last = (reg->num_inputs > 0U && reg->inputs[0].rank > 0U)
                                  ? reg->inputs[0].dims[reg->inputs[0].rank - 1U]
                                  : 0U;
        switch (reg->kind) {
        case VELRI_REGION_SDPA: {
            const uint32_t dk = reg->raw.attr.sdpa.head_dim_k;
            const uint32_t dv = reg->raw.attr.sdpa.head_dim_v;
            return snprintf(dst, size, "sdpa:%ux%ux%ux%ux%zu",
                            reg->raw.attr.sdpa.n_heads, reg->raw.attr.sdpa.n_kv_heads,
                            dk, dv ? dv : dk, velri_dtype_bytes(reg->outputs[1].dtype));
        }
        case VELRI_REGION_ADD_RMSNORM:
            return snprintf(dst, size, "add_rmsnorm:%zu", x_last);
        case VELRI_REGION_NORM_QUANT:
            return snprintf(dst, size, "norm_quant:%zu", x_last);
        case VELRI_REGION_GATED_ACT:
            return snprintf(dst, size, "gated_act:%zu", x_last);
        case VELRI_REGION_MULTI_LINEAR:
            return snprintf(dst, size, "multi_linear:%ux%zux%zu",
                            reg->raw.attr.multi_linear.num_projs, reg->inputs[2].dims[0], x_last);
        case VELRI_REGION_ROPE_QK:
            return snprintf(dst, size, "rope_qk:%zux%zux%zu",
                            reg->inputs[0].dims[1], x_last, reg->raw.attr.rope_qk.rotary_dim);
        case VELRI_REGION_QKV_PROJ:
            return snprintf(dst, size, "qkv_proj:%ux%ux%ux%zu",
                            reg->raw.attr.qkv_proj.n_heads, reg->raw.attr.qkv_proj.n_kv_heads,
                            reg->raw.attr.qkv_proj.head_dim, x_last);
        case VELRI_REGION_GATED_MLP:
            return snprintf(dst, size, "gated_mlp:%zux%zu", reg->inputs[2].dims[0], x_last);
        case VELRI_REGION_LINEAR_RESIDUAL:
            return snprintf(dst, size, "linear_residual:%zux%zu", reg->inputs[1].dims[0], x_last);
        default:
            return snprintf(dst, size, "region-%d", (int)reg->kind);
        }
    }
    const velri_resolved_op *op = item->op;
    if (!op) return snprintf(dst, size, "null-op:0");
    const velri_tensor_view *x = &op->inputs[0];
    const size_t d = (op->num_inputs > 0U && x->rank > 0U) ? x->dims[x->rank - 1U] : 0U;
    const size_t out_d = (op->num_outputs > 0U && op->outputs[0].rank > 0U)
                             ? op->outputs[0].dims[op->outputs[0].rank - 1U]
                             : 0U;
    switch (op->kind) {
    case VELRI_OP_LINEAR:
        if (op->num_inputs > 1U && op->inputs[1].rank >= 2U) {
            return snprintf(dst, size, "%s:%zux%zu",
                            op->inputs[1].dtype == VELRI_DTYPE_I8 ? "W8A8" : "linear",
                            op->inputs[1].dims[0], op->inputs[1].dims[1]);
        }
        return snprintf(dst, size, "linear:%zux%zu", out_d, d);
    case VELRI_OP_BATCHED_MATMUL:
        return snprintf(dst, size, "bmm:%ux%ux%ux%u", op->raw.attr.batched_matmul.n_heads,
                        op->raw.attr.batched_matmul.n_groups, op->raw.attr.batched_matmul.out_dim,
                        op->raw.attr.batched_matmul.in_dim);
    case VELRI_OP_RMSNORM:
        return snprintf(dst, size, "rms:%zu", d);
    case VELRI_OP_LAYERNORM:
        return snprintf(dst, size, "ln:%zu", d);
    case VELRI_OP_ROPE:
        return snprintf(dst, size, "rope:%zux%zux%zu", x->rank >= 2U ? x->dims[1] : 1U, d,
                        op->raw.attr.rope.rotary_dim);
    case VELRI_OP_ACTIVATION:
        return snprintf(dst, size, "act:%zu", d);
    case VELRI_OP_SOFTMAX:
        if (x->rank == 3U) {
            return snprintf(dst, size, "softmax:%zux%zu", x->dims[1], x->dims[2]);
        }
        return snprintf(dst, size, "softmax:%zu", d);
    case VELRI_OP_MASK:
        if (x->rank == 3U) {
            return snprintf(dst, size, "mask:%zux%zu", x->dims[1], x->dims[2]);
        }
        return snprintf(dst, size, "mask:%zu", d);
    case VELRI_OP_VEC_AXPBY:
        return snprintf(dst, size, "residual:%zu", d);
    case VELRI_OP_VEC_MUL:
        return snprintf(dst, size, "mul:%zu", d);
    case VELRI_OP_FWHT:
        return snprintf(dst, size, "fwht:%zux%zux%zu", out_d, d, op->raw.attr.fwht.block_size);
    case VELRI_OP_QUANTIZE_ROW:
        return snprintf(dst, size, "quant:%zu", d);
    case VELRI_OP_GATHER:
        return snprintf(dst, size, "gather:%zu", d);
    case VELRI_OP_SLICE_READ:
        return snprintf(dst, size, "slice-read:%zu", d);
    case VELRI_OP_SLICE_WRITE:
        return snprintf(dst, size, "slice-write:%zu", d);
    case VELRI_OP_CONV1D:
        return snprintf(dst, size, "conv1d:%zux%u", d, op->raw.attr.conv1d.kernel_size);
    case VELRI_OP_DELTA_RULE:
        return snprintf(dst, size, "delta_rule:%ux%ux%u", op->raw.attr.delta_rule.n_v_heads,
                        op->raw.attr.delta_rule.head_dim_k, op->raw.attr.delta_rule.head_dim_v);
    case VELRI_OP_TOPK:
        return snprintf(dst, size, "topk:%zux%u", d, op->raw.attr.topk.k);
    case VELRI_OP_INDEXED_LINEAR:
        if (op->num_inputs >= 3U && op->inputs[1].rank >= 3U && op->inputs[2].rank >= 2U) {
            return snprintf(dst, size, "idx_linear:%zux%zux%zux%zu", op->inputs[2].dims[1],
                            op->inputs[1].dims[0], op->inputs[1].dims[1], op->inputs[1].dims[2]);
        }
        return snprintf(dst, size, "idx_linear:%zux%zu", out_d, d);
    case VELRI_OP_AXIS_OP:
        return snprintf(dst, size, "axis_op:%zux%zu", x->rank == 3U ? x->dims[1] : 1U, d);
    case VELRI_OP_CUSTOM: {
        const char *name = (op->ext_op && op->ext_op->name && op->ext_op->name[0])
                               ? op->ext_op->name
                               : "unknown";
        if (strcmp(name, "vtq.moe_trellis_16x256") == 0 && op->num_inputs >= 2U &&
            op->inputs[1].rank >= 2U) {
            return snprintf(dst, size, "custom:vtq.moe_trellis_16x256:%zux%zux%zux%zu",
                            op->inputs[1].dims[0], op->inputs[1].dims[1], out_d, d);
        }
        if (strcmp(name, "vtq.trellis_gather_16x256") == 0 && op->num_outputs > 0U &&
            op->outputs[0].rank >= 2U) {
            return snprintf(dst, size, "custom:vtq.trellis_gather_16x256:%zux%zu",
                            op->outputs[0].dims[0], op->outputs[0].dims[1]);
        }
        return snprintf(dst, size, "custom:%.48s:%zux%zu", name, out_d, d);
    }
    default:
        return snprintf(dst, size, "op-%d:%zu", (int)op->kind, d);
    }
}

void trace_shape(char *out, size_t size, const velri_submit_item *items, uint32_t count) {
    if (!out || size == 0U) return;
    size_t offset = 0;
    for (uint32_t i = 0; i < count; ++i) {
        if (i) {
            if (offset + 2U >= size) break;
            out[offset++] = '+';
        }
        int n = shape_item(out + offset, size - offset, &items[i]);
        if (n < 0) trace_fail("formatting shape descriptor");
        if ((size_t)n >= size - offset) {
            out[size - 1U] = '\0';
            return;
        }
        offset += (size_t)n;
    }
    out[offset] = '\0';
}

void trace_sample(int pipe, const char *description, double ns, uint32_t gx, uint32_t gy) {
    fprintf(trace_file, "%u,%u,%d,%s,%u,%u,%.1f\n", run, position, pipe, description, gx, gy, ns);
}

#ifdef TRACE_CPU
static const velri_backend_vtable *cpu;
typedef struct { const velri_resolved_op *op; const velri_resolved_region *region; uint64_t ns; } cpu_sample;
static cpu_sample *samples;
static size_t length, capacity;

static velri_status cpu_submit(velri_backend_device *dev, const velri_submit_item *item,
                               velri_completion **completion) {
    if (!trace_active) return cpu->submit(dev, item, completion);
    uint64_t start = velri_os_monotonic_ns();
    velri_status rc = cpu->submit(dev, item, completion);
    uint64_t elapsed = velri_os_monotonic_ns() - start;
    if (rc == VELRI_OK) {
        if (length == capacity) {
            size_t new_cap = capacity ? capacity * 2U : 1024U;
            cpu_sample *grown = realloc(samples, new_cap * sizeof(*samples));
            if (!grown) trace_fail("allocating CPU samples");
            samples = grown;
            capacity = new_cap;
        }
        samples[length++] = (cpu_sample){item->op, item->region, elapsed};
    }
    return rc;
}

static velri_status cpu_submit_batch(velri_backend_device *dev, const velri_submit_item *items,
                                     uint32_t count, velri_completion **completion) {
    if (!trace_active) return cpu->submit_batch(dev, items, count, completion);
    if (!completion) return VELRI_ERR_INVALID;
    *completion = nullptr;
    if (!dev || !items || count == 0U) return VELRI_ERR_INVALID;
    for (uint32_t i = 0U; i < count; ++i) {
        velri_completion *comp = nullptr;
        velri_status rc = cpu_submit(dev, &items[i], &comp);
        if (rc != VELRI_OK) return rc;
    }
    return VELRI_OK;
}

const velri_backend_vtable *__real_velri_backend_cpu_vtable(void);
const velri_backend_vtable *__wrap_velri_backend_cpu_vtable(void) {
    static velri_backend_vtable copy;
    cpu = __real_velri_backend_cpu_vtable();
    copy = *cpu;
    copy.submit = cpu_submit;
    if (cpu->submit_batch) copy.submit_batch = cpu_submit_batch;
    return &copy;
}
#endif

static void trace_cleanup(void) {
#ifdef TRACE_CPU
    free(samples);
    samples = nullptr;
    length = 0U;
    capacity = 0U;
#endif
    if (trace_file) {
        FILE *f = trace_file;
        trace_file = nullptr;
        if (fclose(f) != 0) {
            fprintf(stderr, "session profiler: failed flushing trace file\n");
        }
    }
}

static uint64_t sampler_ns;
static uint32_t sampler_vocab;
velri_rc __real_velri_sampler_sample(velri_sampler *, const float *, const velri_sampling_params *, int32_t *);
velri_rc __wrap_velri_sampler_sample(velri_sampler *sampler, const float *logits,
                                     const velri_sampling_params *params, int32_t *token) {
    if (!trace_active) return __real_velri_sampler_sample(sampler, logits, params, token);
    uint64_t start = velri_os_monotonic_ns();
    velri_rc rc = __real_velri_sampler_sample(sampler, logits, params, token);
    sampler_ns = velri_os_monotonic_ns() - start;
    sampler_vocab = sampler->vocab_size;
    return rc;
}

velri_rc __real_velri_session_step(velri_session *, const int32_t *, uint32_t,
                                   const velri_sampling_params *, velri_cancel *, velri_step_result *);
velri_rc __wrap_velri_session_step(velri_session *session, const int32_t *ids, uint32_t count,
                                   const velri_sampling_params *sampling, velri_cancel *cancel,
                                   velri_step_result *result) {
    if (!trace_file) {
        static bool cleanup_registered = false;
        if (!cleanup_registered) {
            (void)atexit(trace_cleanup);
            cleanup_registered = true;
        }
        const char *path = getenv("VELRI_TRACE_FILE");
        if (!path || !(trace_file = fopen(path, "w"))) trace_fail("set VELRI_TRACE_FILE to a writable path");
        fputs("sequence,position,pipeline,ops,gx,gy,ns\n", trace_file);
    }
    if (count > 1) ++run;
    position = velri_session_kv_len(session);
    const char *pick = getenv("VELRI_TRACE_RUN");
    const char *pf = getenv("VELRI_TRACE_PREFILL");
    bool want_pf = (pf && pf[0] == '1');
    trace_active = (want_pf ? (count > 1U) : (count == 1U)) &&
                   (!pick || strtoul(pick, NULL, 10) == run);
#ifdef TRACE_CPU
    length = 0;
#endif
    sampler_ns = 0;
    velri_rc rc = __real_velri_session_step(session, ids, count, sampling, cancel, result);
    if (trace_active && rc == VELRI_RC_OK) {
        char description[256];
        if (sampler_ns) {
            snprintf(description, sizeof(description), "sampler:%u", sampler_vocab);
            trace_sample(-5, description, (double)sampler_ns, 0, 0);
        }
#ifdef TRACE_CPU
        for (size_t i = 0; i < length; ++i) {
            velri_submit_item item = {.op = samples[i].op, .region = samples[i].region};
            trace_shape(description, sizeof(description), &item, 1);
            trace_sample(-1, description, samples[i].ns, 0, 0);
        }
#endif
#ifdef TRACE_VULKAN
        trace_gpu_collect();
#endif
    } else if (trace_active) {
        trace_active = false;
#ifdef TRACE_VULKAN
        /* Clear pending `submitted` flags on failed/cancelled steps without reading queries. */
        trace_gpu_collect();
#endif
    }
    trace_active = false;
    return rc;
}
