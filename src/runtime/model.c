#include "runtime/runtime_internal.h"
#include "tokenizer/tokenizer_internal.h"
#include "util/errf.h"
#include "util/float16.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

/* ---- Public-to-VelriLib Enum Mapping (switch retains -Wswitch exhaustiveness checks) ---- */

static bool map_type_to_vl(velri_type t, velri_dtype *out) {
    switch (t) {
    case VELRI_TYPE_F32:
        *out = VELRI_DTYPE_F32;
        return true;
    case VELRI_TYPE_F16:
        *out = VELRI_DTYPE_F16;
        return true;
    case VELRI_TYPE_BF16:
        *out = VELRI_DTYPE_BF16;
        return true;
    case VELRI_TYPE_W8A8:
        *out = VELRI_DTYPE_I8;
        return true;
    default:
        return false;
    }
}

static bool map_act_to_vl(velri_activation a, velri_act_kind *out) {
    switch (a) {
    case VELRI_ACTIVATION_SILU:
        *out = VELRI_ACT_SILU;
        return true;
    case VELRI_ACTIVATION_GELU_TANH:
        *out = VELRI_ACT_GELU_TANH;
        return true;
    case VELRI_ACTIVATION_RELU2:
        *out = VELRI_ACT_RELU2;
        return true;
    case VELRI_ACTIVATION_GELU_EXACT:
        *out = VELRI_ACT_GELU_EXACT;
        return true;
    case VELRI_ACTIVATION_RELU:
        *out = VELRI_ACT_RELU;
        return true;
    default:
        return false;
    }
}

static bool map_rope_to_vl(velri_rotary_mode m, velri_rope_mode *out) {
    switch (m) {
    case VELRI_ROTARY_HALF:
        *out = VELRI_ROPE_HALF;
        return true;
    case VELRI_ROTARY_INTERLEAVED:
        *out = VELRI_ROPE_INTERLEAVED;
        return true;
    default:
        return false;
    }
}

/* ---- Model Lifecycle & Weight Registry API ---- */

velri_rc velri_model_create_synthetic(velri_ctx *ctx, const velri_model_desc *desc,
                                      velri_model **out_model) {
    if (!out_model) {
        return VELRI_RC_ERR_INVALID;
    }
    *out_model = nullptr;
    if (!ctx || !desc) {
        if (ctx) {
            velri_rt_ctx_set_error(ctx, "model_create_synthetic: null descriptor");
        }
        return VELRI_RC_ERR_INVALID;
    }
    velri_rt_ctx_clear_tls_error(ctx);
    if (!velri_rt_try_acquire_child(&ctx->live_children)) {
        velri_rt_ctx_set_error(ctx, "model_create_synthetic: context is being destroyed");
        return VELRI_RC_ERR_BUSY;
    }

    velri_rc rc = VELRI_RC_ERR_INVALID;
    velri_model_desc norm = *desc;
    const velri_arch_ops *arch_ops = velri_arch_find(norm.arch);
    velri_dtype vl_dtype = VELRI_DTYPE_F32;
    velri_act_kind vl_act = VELRI_ACT_SILU;
    velri_rope_mode vl_rope = VELRI_ROPE_HALF;

    if (!arch_ops) {
        velri_rt_ctx_set_error(ctx, "model_create_synthetic: unsupported architecture %d",
                               (int)norm.arch);
        rc = VELRI_RC_ERR_UNSUPPORTED;
        goto fail;
    }
    if (!map_type_to_vl(norm.weight_type, &vl_dtype) || !map_act_to_vl(norm.hidden_act, &vl_act) ||
        !map_rope_to_vl(norm.rope_mode, &vl_rope)) {
        velri_rt_ctx_set_error(ctx,
                               "model_create_synthetic: invalid dtype, activation, or rotary mode");
        goto fail;
    }
    const bool has_ffn =
        (norm.intermediate_size > 0U) || (norm.num_experts > 0U && norm.moe_intermediate_size > 0U);
    if (norm.vocab_size == 0U || norm.vocab_size > (uint32_t)INT32_MAX ||
        norm.max_position_embeddings == 0U || norm.hidden_size == 0U ||
        norm.num_hidden_layers == 0U || norm.num_attention_heads == 0U || !has_ffn) {
        velri_rt_ctx_set_error(ctx,
                               "model_create_synthetic: model dimensions must be non-zero and valid");
        goto fail;
    }

    if (norm.num_key_value_heads == 0U) {
        norm.num_key_value_heads = norm.num_attention_heads;
    }
    if (norm.num_key_value_heads > norm.num_attention_heads ||
        (norm.num_attention_heads % norm.num_key_value_heads) != 0U) {
        velri_rt_ctx_set_error(
            ctx,
            "model_create_synthetic: num_attention_heads (%u) must be a multiple of num_key_value_heads (%u)",
            norm.num_attention_heads, norm.num_key_value_heads);
        goto fail;
    }
    if (norm.head_dim == 0U) {
        if ((norm.hidden_size % norm.num_attention_heads) != 0U) {
            velri_rt_ctx_set_error(
                ctx,
                "model_create_synthetic: hidden_size (%u) not divisible by num_attention_heads (%u)",
                norm.hidden_size, norm.num_attention_heads);
            goto fail;
        }
        norm.head_dim = norm.hidden_size / norm.num_attention_heads;
    }
    if (norm.head_dim == 0U || norm.head_dim > VELRI_ATTN_MAX_HEAD_DIM) {
        velri_rt_ctx_set_error(ctx, "model_create_synthetic: invalid head_dim %u", norm.head_dim);
        goto fail;
    }
    if (norm.norm_eps == 0.0f) {
        norm.norm_eps = 1e-5f;
    }
    if (!isfinite(norm.norm_eps) || norm.norm_eps <= 0.0f) {
        velri_rt_ctx_set_error(ctx, "model_create_synthetic: norm_eps must be finite and > 0");
        goto fail;
    }
    if (!isfinite(norm.attn_logit_softcap) || norm.attn_logit_softcap < 0.0f ||
        !isfinite(norm.final_logit_softcap) || norm.final_logit_softcap < 0.0f) {
        velri_rt_ctx_set_error(ctx, "model_create_synthetic: logit softcap must be finite and >= 0");
        goto fail;
    }
    if (norm.attn_logit_softcap > 0.0f || norm.final_logit_softcap > 0.0f) {
        velri_rt_ctx_set_error(ctx, "model_create_synthetic: logit softcapping is not yet supported");
        rc = VELRI_RC_ERR_UNSUPPORTED;
        goto fail;
    }
    if (arch_ops->policy->validate_desc) {
        char arch_err[192] = {0};
        rc = arch_ops->policy->validate_desc(&norm, arch_err, sizeof(arch_err));
        if (rc != VELRI_RC_OK) {
            velri_rt_ctx_set_error(ctx, "model_create_synthetic: %s",
                                   arch_err[0] ? arch_err : "invalid architecture parameters");
            goto fail;
        }
    }

    velri_model *m = (velri_model *)calloc(1U, sizeof(*m));
    if (!m) {
        velri_rt_ctx_set_error(ctx, "model_create_synthetic: out of memory");
        rc = VELRI_RC_ERR_NOMEM;
        goto fail;
    }
    m->ctx = ctx;
    m->desc = norm;
    m->arch_ops = arch_ops;
    m->vl_dtype = vl_dtype;
    m->vl_act = vl_act;
    m->vl_rope = vl_rope;
    atomic_init(&m->live_programs, 0U);
    atomic_init(&m->num_weights, 0U);
    *out_model = m;
    return VELRI_RC_OK;

fail:
    velri_rt_release_child(&ctx->live_children);
    return rc;
}

/* 65536-entry branch-free IEEE-754 F16 -> F32 bit LUT (256 KiB BSS, lazily initialized once). */
static uint32_t g_f16_to_f32_lut[65536];
static atomic_uint g_f16_lut_state = 0U; /* 0=uninit, 1=init-in-progress, 2=ready */

static const uint32_t *get_f16_to_f32_lut(void) {
    if (atomic_load_explicit(&g_f16_lut_state, memory_order_acquire) == 2U) {
        return g_f16_to_f32_lut;
    }
    unsigned expected = 0U;
    if (atomic_compare_exchange_strong_explicit(&g_f16_lut_state, &expected, 1U,
                                                memory_order_acq_rel, memory_order_acquire)) {
        for (uint32_t h = 0U; h < 65536U; ++h) {
            float f = velri_f16_to_f32((uint16_t)h);
            uint32_t bits = 0U;
            memcpy(&bits, &f, sizeof(bits));
            g_f16_to_f32_lut[h] = bits;
        }
        atomic_store_explicit(&g_f16_lut_state, 2U, memory_order_release);
    } else {
        while (atomic_load_explicit(&g_f16_lut_state, memory_order_acquire) != 2U) {
            velri_os_cpu_relax();
        }
    }
    return g_f16_to_f32_lut;
}

void velri_rt_convert_f16_to_f32(const uint16_t *src, float *dst, size_t elems) {
    const uint32_t *lut = get_f16_to_f32_lut();
    for (size_t i = 0U; i < elems; ++i) {
        uint32_t bits = lut[src[i]];
        memcpy(&dst[i], &bits, sizeof(bits));
    }
}

void velri_rt_convert_bf16_to_f32(const uint16_t *src, float *dst, size_t elems) {
    velri_bf16_to_f32_bulk(src, dst, elems);
}

void velri_rt_convert_f32_to_f16(const float *src, uint16_t *dst, size_t elems) {
    velri_f32_to_f16_bulk(src, dst, elems);
}

void velri_rt_convert_f32_to_bf16(const float *src, uint16_t *dst, size_t elems) {
    velri_f32_to_bf16_bulk(src, dst, elems);
}

void velri_rt_convert_f16_to_bf16(const uint16_t *src, uint16_t *dst, size_t elems) {
    const uint32_t *lut = get_f16_to_f32_lut();
    for (size_t i = 0U; i < elems; ++i) {
        uint32_t bits = lut[src[i]];
        float f = 0.0f;
        memcpy(&f, &bits, sizeof(f));
        dst[i] = velri_f32_to_bf16(f);
    }
}

void velri_rt_convert_bf16_to_f16(const uint16_t *src, uint16_t *dst, size_t elems) {
    for (size_t i = 0U; i < elems; ++i) {
        dst[i] = velri_f32_to_f16(velri_bf16_to_f32(src[i]));
    }
}

velri_rc velri_model_load_file(velri_ctx *ctx, const char *path, velri_model **out_model) {
    if (!out_model) {
        return VELRI_RC_ERR_INVALID;
    }
    *out_model = nullptr;
    if (!ctx || !path || path[0] == '\0') {
        if (ctx) {
            velri_rt_ctx_set_error(ctx, "model_load_file: null context or empty path");
        }
        return VELRI_RC_ERR_INVALID;
    }
    velri_rt_ctx_clear_tls_error(ctx);

    const velri_format_vtable *vt = nullptr;
    char probe_err[256] = {0};
    velri_rc prc = velri_format_probe_file(path, &vt, probe_err, sizeof(probe_err));
    if (prc != VELRI_RC_OK) {
        velri_rt_ctx_set_error(ctx, "model_load_file: %s",
                               probe_err[0] ? probe_err : velri_rc_str(prc));
        return prc;
    }

    char fmt_err[256] = {0};
    velri_format_reader *reader = nullptr;
    velri_rc rc = vt->open(path, &reader, fmt_err, sizeof(fmt_err));
    if (rc != VELRI_RC_OK) {
        velri_rt_ctx_set_error(ctx, "model_load_file: %s",
                               fmt_err[0] ? fmt_err : velri_rc_str(rc));
        return rc;
    }

    const char *codecs_name = nullptr;
    const void *codecs_data = nullptr;
    size_t codecs_bytes = 0U;
    bool has_codecs =
        (vt->read_quant_codecs &&
         vt->read_quant_codecs(reader, &codecs_name, &codecs_data, &codecs_bytes) == VELRI_RC_OK);

    if (vt->read_metadata) {
        velri_format_metadata meta;
        memset(&meta, 0, sizeof(meta));
        if (vt->read_metadata(reader, &meta) == VELRI_RC_OK) {
            if (meta.has_unsupported_ring_weights) {
                vt->close(reader);
                velri_rt_ctx_set_error(
                    ctx, "model_load_file: ring-quantized tensors are not yet supported");
                return VELRI_RC_ERR_UNSUPPORTED;
            }
            if (meta.has_quantized_weights && vt->read_quant_codecs && !has_codecs) {
                vt->close(reader);
                velri_rt_ctx_set_error(
                    ctx, "model_load_file: quantized container is missing quantization.formats codecs");
                return VELRI_RC_ERR_UNSUPPORTED;
            }
        }
    }

    velri_model_desc desc;
    memset(&desc, 0, sizeof(desc));
    rc = vt->read_desc(reader, &desc, fmt_err, sizeof(fmt_err));
    if (rc != VELRI_RC_OK) {
        vt->close(reader);
        velri_rt_ctx_set_error(ctx, "model_load_file: %s",
                               fmt_err[0] ? fmt_err : velri_rc_str(rc));
        return rc;
    }

    /* Dense F16/BF16 tensors remain raw mmap'd in `model` with `raw_dtype` recorded;
     * `velri_program_prepare` converts them to FP32 per placement while preserving `desc.weight_type`. */
    if (desc.weight_type != VELRI_TYPE_F32 && desc.weight_type != VELRI_TYPE_F16 &&
        desc.weight_type != VELRI_TYPE_BF16 && desc.weight_type != VELRI_TYPE_W8A8) {
        vt->close(reader);
        velri_rt_ctx_set_error(ctx, "model_load_file: unsupported dense container weight type %d",
                               (int)desc.weight_type);
        return VELRI_RC_ERR_UNSUPPORTED;
    }

    velri_model *m = nullptr;
    rc = velri_model_create_synthetic(ctx, &desc, &m);
    if (rc != VELRI_RC_OK) {
        vt->close(reader);
        return rc;
    }
    m->format_vt = vt;
    m->format_reader = reader;

    if (!vt->tensor_count || !vt->tensor_at) {
        (void)velri_model_destroy(m);
        velri_rt_ctx_set_error(ctx, "model_load_file: format '%s' lacks indexed enumeration",
                               vt->name);
        return VELRI_RC_ERR_UNSUPPORTED;
    }

    uint32_t count = vt->tensor_count(reader);
    for (uint32_t i = 0U; i < count; ++i) {
        velri_format_tensor_desc td;
        const void *data = nullptr;
        rc = vt->tensor_at(reader, i, &td, &data);
        if (rc != VELRI_RC_OK) {
            (void)velri_model_destroy(m);
            velri_rt_ctx_set_error(ctx, "model_load_file: failed reading tensor %u", i);
            return rc;
        }
        if (td.raw_dtype == VELRI_FMT_DTYPE_F32 || td.raw_dtype == VELRI_FMT_DTYPE_U8 ||
            td.raw_dtype == VELRI_FMT_DTYPE_I32 || td.raw_dtype == VELRI_FMT_DTYPE_I8) {
            rc = velri_rt_model_bind_weight_typed(m, td.name, data, td.byte_size, td.raw_dtype,
                                                  true, td.shard_index, td.byte_offset);
        } else if (td.raw_dtype == VELRI_FMT_DTYPE_F16 || td.raw_dtype == VELRI_FMT_DTYPE_BF16) {
            if ((td.byte_size % 2U) != 0U || td.byte_size == 0U) {
                (void)velri_model_destroy(m);
                velri_rt_ctx_set_error(ctx, "model_load_file: invalid 16-bit tensor '%s'", td.name);
                return VELRI_RC_ERR_INVALID;
            }
            if ((td.byte_size / 2U) > SIZE_MAX / sizeof(float)) {
                (void)velri_model_destroy(m);
                velri_rt_ctx_set_error(ctx, "model_load_file: tensor '%s' size overflow", td.name);
                return VELRI_RC_ERR_OVERFLOW;
            }
            rc = velri_rt_model_bind_weight_typed(m, td.name, data, td.byte_size, td.raw_dtype,
                                                  true, td.shard_index, td.byte_offset);
        } else {
            (void)velri_model_destroy(m);
            velri_rt_ctx_set_error(ctx, "model_load_file: unsupported tensor dtype for '%s'",
                                   td.name);
            return VELRI_RC_ERR_UNSUPPORTED;
        }
        if (rc != VELRI_RC_OK) {
            (void)velri_model_destroy(m);
            return rc;
        }
    }
    if (has_codecs) {
        rc = velri_rt_model_bind_weight_typed(m, codecs_name, codecs_data, codecs_bytes,
                                              VELRI_FMT_DTYPE_U8, false, 0U, 0ULL);
        if (rc != VELRI_RC_OK) {
            (void)velri_model_destroy(m);
            return rc;
        }
    }

    *out_model = m;
    return VELRI_RC_OK;
}

velri_rc velri_model_load_from_config(velri_ctx *ctx, const char *config_json,
                                      size_t config_json_len, velri_model **out_model) {
    if (!out_model) {
        return VELRI_RC_ERR_INVALID;
    }
    *out_model = nullptr;
    if (!ctx || !config_json || config_json_len == 0U) {
        if (ctx) {
            velri_rt_ctx_set_error(ctx, "model_load_from_config: null context or empty config");
        }
        return VELRI_RC_ERR_INVALID;
    }
    velri_rt_ctx_clear_tls_error(ctx);

    velri_engine_config cfg;
    velri_engine_config_init(&cfg);
    char err_buf[VELRI_CFG_ERR_MAX] = {0};
    velri_status st =
        velri_engine_config_parse(config_json, config_json_len, &cfg, err_buf, sizeof(err_buf));
    if (st != VELRI_OK) {
        velri_rt_ctx_set_error(ctx, "model_load_from_config: %s",
                               err_buf[0] ? err_buf : "invalid config JSON");
        velri_engine_config_destroy(&cfg);
        return velri_rt_rc_from_vl(st);
    }
    if (cfg.model_path[0] == '\0') {
        velri_engine_config_destroy(&cfg);
        velri_rt_ctx_set_error(ctx, "model_load_from_config: missing 'model.path' in config");
        return VELRI_RC_ERR_INVALID;
    }

    char path_copy[VELRI_CFG_PATH_MAX];
    snprintf(path_copy, sizeof(path_copy), "%s", cfg.model_path);
    velri_engine_config_destroy(&cfg);
    return velri_model_load_file(ctx, path_copy, out_model);
}

velri_rc velri_model_destroy(velri_model *model) {
    if (!model) {
        return VELRI_RC_OK;
    }
    if (!velri_rt_try_acquire_exclusive(&model->live_programs)) {
        velri_rt_ctx_set_error(model->ctx, "model_destroy: model has active programs or a weight binding");
        return VELRI_RC_ERR_BUSY;
    }
    velri_ctx *ctx = model->ctx;
    if (model->format_vt && model->format_reader && model->format_vt->close) {
        model->format_vt->close(model->format_reader);
    }
    free(model->weights);
    free(model);
    velri_rt_release_child(&ctx->live_children);
    return VELRI_RC_OK;
}

velri_rc velri_model_get_desc(const velri_model *model, velri_model_desc *out_desc) {
    if (!model || !out_desc) {
        return VELRI_RC_ERR_INVALID;
    }
    *out_desc = model->desc;
    return VELRI_RC_OK;
}

velri_rc velri_tokenizer_load_from_metadata(const velri_format_metadata *meta,
                                            velri_tokenizer **out_tok, char *err_msg,
                                            size_t err_cap) {
    if (err_msg && err_cap > 0U) err_msg[0] = '\0';
    if (!meta || !out_tok) return VELRI_RC_ERR_INVALID;
    *out_tok = nullptr;

    if (meta->tokenizer_source != nullptr) {
        velri_tokenizer_source src = *meta->tokenizer_source;
        if ((!src.chat_template || src.chat_template_len == 0U) && meta->chat_template &&
            meta->chat_template_len > 0U) {
            src.chat_template = meta->chat_template;
            src.chat_template_len = meta->chat_template_len;
        }
        return velri_tokenizer_build_from_source(&src, out_tok, err_msg, err_cap);
    }
    if (!meta->tokenizer_json || meta->tokenizer_len == 0U) {
        /* Fallback for containers embedding `tokenizer_config` (e.g. Qwen4 `.vtq`) paired with
         * a sibling `tiktoken.model` rank table in the same directory as the container file. */
        if (meta->tokenizer_config_json && meta->tokenizer_config_len > 0U &&
            meta->container_path && meta->container_path[0] != '\0') {
            const char *slash = strrchr(meta->container_path, '/');
            const char *bslash = strrchr(meta->container_path, '\\');
            if (bslash && (!slash || bslash > slash)) slash = bslash;
            size_t dir_prefix = slash ? (size_t)(slash - meta->container_path) + 1U : 0U;
            static const char k_tt_file[] = "tiktoken.model";
            size_t path_cap = dir_prefix + sizeof(k_tt_file);
            char *tt_path = (char *)malloc(path_cap);
            if (!tt_path) {
                return VELRI_RC_ERR_NOMEM;
            }
            if (dir_prefix > 0U) {
                memcpy(tt_path, meta->container_path, dir_prefix);
            }
            memcpy(tt_path + dir_prefix, k_tt_file, sizeof(k_tt_file));
            velri_sys_mmap *tt_map = nullptr;
            velri_sys_mmap_status mst = velri_sys_mmap_open_ro(tt_path, &tt_map, nullptr, 0U);
            free(tt_path);
            if (mst == VELRI_SYS_MMAP_OK && tt_map) {
                const velri_tok_hf_buffers bufs = {
                    .tokenizer_json = nullptr,
                    .tokenizer_len = 0U,
                    .config_json = meta->config_json,
                    .config_len = meta->config_len,
                    .tokenizer_config_json = meta->tokenizer_config_json,
                    .tokenizer_config_len = meta->tokenizer_config_len,
                    .generation_config_json = meta->generation_config_json,
                    .generation_config_len = meta->generation_config_len,
                    .chat_template = meta->chat_template,
                    .chat_template_len = meta->chat_template_len,
                };
                velri_rc trc = velri_tokenizer_load_from_tiktoken_hf(
                    (const char *)velri_sys_mmap_data(tt_map), velri_sys_mmap_size(tt_map), &bufs,
                    out_tok, err_msg, err_cap);
                velri_sys_mmap_close(tt_map);
                return trc;
            }
        }
        velri_set_errf(err_msg, err_cap,
                       "container provides neither typed tokenizer source nor 'tokenizer' JSON");
        return VELRI_RC_ERR_NOT_FOUND;
    }

    const velri_tok_hf_buffers bufs = {
        .tokenizer_json = meta->tokenizer_json,
        .tokenizer_len = meta->tokenizer_len,
        .config_json = meta->config_json,
        .config_len = meta->config_len,
        .tokenizer_config_json = meta->tokenizer_config_json,
        .tokenizer_config_len = meta->tokenizer_config_len,
        .generation_config_json = meta->generation_config_json,
        .generation_config_len = meta->generation_config_len,
        .chat_template = meta->chat_template,
        .chat_template_len = meta->chat_template_len,
    };
    return velri_tokenizer_load_from_hf_buffers(&bufs, out_tok, err_msg, err_cap);
}

velri_rc velri_tokenizer_load_from_file(const char *path, velri_tokenizer **out_tok, char *err_msg,
                                        size_t err_cap) {
    if (err_msg && err_cap > 0U) err_msg[0] = '\0';
    if (!path || path[0] == '\0' || !out_tok) return VELRI_RC_ERR_INVALID;
    *out_tok = nullptr;

    /* 1. Probe registered model weight container formats (.vtq, .toy, etc.). */
    const velri_format_vtable *vt = nullptr;
    char probe_err[256] = {0};
    velri_rc prc = velri_format_probe_file(path, &vt, probe_err, sizeof(probe_err));
    if (prc == VELRI_RC_OK && vt) {
        if (!vt->read_metadata) return VELRI_RC_ERR_UNSUPPORTED;
        velri_format_reader *rd = nullptr;
        velri_rc rc = vt->open(path, &rd, err_msg, err_cap);
        if (rc != VELRI_RC_OK) return rc;
        velri_format_metadata meta;
        memset(&meta, 0, sizeof(meta));
        rc = vt->read_metadata(rd, &meta);
        if (rc == VELRI_RC_OK) {
            rc = velri_tokenizer_load_from_metadata(&meta, out_tok, err_msg, err_cap);
        }
        vt->close(rd);
        return rc;
    }

    /* 2. Fall back to HuggingFace tokenizer directory or standalone `tokenizer.json`. */
    velri_rc hrc = velri_tokenizer_load_from_hf_path(path, out_tok, err_msg, err_cap);
    if (hrc != VELRI_RC_ERR_NOT_FOUND) {
        return hrc;
    }

    if (err_msg && err_cap > 0U && probe_err[0] != '\0') {
        velri_set_errf(err_msg, err_cap, "%s", probe_err);
    }
    return prc;
}

velri_rc velri_tokenizer_load_from_model(const velri_model *model, velri_tokenizer **out_tok) {
    if (!out_tok) {
        return VELRI_RC_ERR_INVALID;
    }
    *out_tok = nullptr;
    if (!model) {
        return VELRI_RC_ERR_INVALID;
    }
    if (!model->format_vt || !model->format_reader || !model->format_vt->read_metadata) {
        velri_rt_ctx_set_error(model->ctx,
                               "tokenizer_load_from_model: model has no attached container metadata");
        return VELRI_RC_ERR_NOT_FOUND;
    }
    velri_format_metadata meta;
    memset(&meta, 0, sizeof(meta));
    velri_rc rc = model->format_vt->read_metadata(model->format_reader, &meta);
    if (rc != VELRI_RC_OK) {
        return rc;
    }
    char err[256] = {0};
    rc = velri_tokenizer_load_from_metadata(&meta, out_tok, err, sizeof(err));
    if (rc != VELRI_RC_OK) {
        velri_rt_ctx_set_error(model->ctx, "tokenizer_load_from_model: %s",
                               err[0] ? err : velri_rc_str(rc));
    }
    return rc;
}
