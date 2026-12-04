#include "blocks/internal.h"

#include <limits.h>
#include <string.h>

static bool format_lm_head_bias_name(velri_model_builder *mb, char out[VELRI_MANIFEST_NAME_MAX],
                                     const char *weight_name) {
    static const char k_suffix[] = ".weight";
    const size_t suf_len = sizeof(k_suffix) - 1U;
    size_t wlen = strlen(weight_name);
    int n = 0;
    if (wlen > suf_len && strcmp(weight_name + (wlen - suf_len), k_suffix) == 0) {
        size_t base_len = wlen - suf_len;
        if (base_len > (size_t)INT_MAX) {
            velri_mb_set_error(mb, VELRI_ERR_OVERFLOW);
            return false;
        }
        n = snprintf(out, VELRI_MANIFEST_NAME_MAX, "%.*s.bias", (int)base_len, weight_name);
    } else {
        n = snprintf(out, VELRI_MANIFEST_NAME_MAX, "%s.bias", weight_name);
    }
    if (n < 0 || (size_t)n >= VELRI_MANIFEST_NAME_MAX) {
        velri_mb_set_error(mb, VELRI_ERR_OVERFLOW);
        return false;
    }
    return true;
}

velri_tensor velri_block_lm_head(velri_model_builder *mb, velri_tensor x,
                                 const velri_lm_head_spec *spec) {
    if (velri_mb_status(mb) != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!x.valid || x.rank != 2U || !spec || spec->vocab_size == 0U || spec->dim == 0U ||
        x.dims[1] != (size_t)spec->dim || velri_dtype_bytes(spec->dtype) == 0U) {
        velri_mb_set_error(mb, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    if (spec->tie_to != nullptr) {
        if (spec->tie_to[0] == '\0' ||
            (spec->weight_name != nullptr && spec->weight_name[0] == '\0')) {
            velri_mb_set_error(mb, VELRI_ERR_INVALID);
            return VELRI_TENSOR_NONE;
        }
    } else if (!spec->weight_name || spec->weight_name[0] == '\0') {
        velri_mb_set_error(mb, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    if (spec->has_bias && (!spec->weight_name || spec->weight_name[0] == '\0')) {
        velri_mb_set_error(mb, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    if (spec->norm_name != nullptr) {
        if (spec->norm_name[0] == '\0') {
            velri_mb_set_error(mb, VELRI_ERR_INVALID);
            return VELRI_TENSOR_NONE;
        }
        if (!velri_blocks_validate_norm_spec(mb, &spec->norm)) {
            return VELRI_TENSOR_NONE;
        }
    }

    /* Slice the final active sequence row on `x.device_id` before entering `lm-head` scope
     * unless full-sequence logits were explicitly requested or `x` has capacity 1 row. */
    bool single_row = (x.dims[0] == 1U);
    velri_tensor h =
        (spec->full_seq_logits || single_row) ? x : velri_b_copy_last_row(velri_mb_graph(mb), x);
    if (velri_mb_status(mb) != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }

    bool pushed_scope = false;
    velri_tensor logits = VELRI_TENSOR_NONE;
    velri_tensor out = VELRI_TENSOR_NONE;

    if (spec->scope) {
        velri_mb_push_scope(mb, spec->scope);
        if (velri_mb_status(mb) != VELRI_OK) {
            goto cleanup;
        }
        pushed_scope = true;
    }

    bool has_prequant = false;
    velri_tensor q_h = VELRI_TENSOR_NONE;
    velri_tensor s_h = VELRI_TENSOR_NONE;
    if (spec->norm_name != nullptr) {
        const bool want_quant =
            spec->dtype == VELRI_DTYPE_I8 && !mb->custom_linear_fn && h.dtype == VELRI_DTYPE_F32;
        h = velri_blocks_norm_or_add_norm_quant(mb, &h, nullptr, spec->norm_name, &spec->norm,
                                                want_quant, &q_h, &s_h);
        if (!h.valid) {
            goto cleanup;
        }
        has_prequant = want_quant;
    } else {
        velri_blocks_flush_pending_add_for(mb, &h);
        if (velri_mb_status(mb) != VELRI_OK) {
            goto cleanup;
        }
    }

    velri_dtype out_dtype = velri_blocks_linear_out_dtype(h.dtype, spec->dtype);
    const size_t dim_logits[2] = {h.dims[0], spec->vocab_size};
    logits = velri_b_output(velri_mb_compute(mb), out_dtype, 2U, dim_logits);
    if (!logits.valid) {
        goto cleanup;
    }
    logits.is_seq_dynamic = h.is_seq_dynamic;

    const char *custom_w_name = spec->tie_to ? spec->tie_to : spec->weight_name;
    if (custom_w_name && mb->custom_linear_fn && out_dtype == VELRI_DTYPE_F32) {
        char b_name[VELRI_MANIFEST_NAME_MAX];
        const char *bias_arg = nullptr;
        if (spec->has_bias) {
            if (!format_lm_head_bias_name(mb, b_name, spec->weight_name)) {
                goto cleanup;
            }
            bias_arg = b_name;
        }
        velri_tensor custom_out = VELRI_TENSOR_NONE;
        if (mb->custom_linear_fn(mb, custom_w_name, bias_arg, h, logits, spec->vocab_size,
                                 spec->tie_to != nullptr, mb->custom_linear_user, &custom_out)) {
            if (velri_mb_status(mb) != VELRI_OK) {
                goto cleanup;
            }
            if (!custom_out.valid || custom_out.storage_id != logits.storage_id ||
                custom_out.view_id != logits.view_id || custom_out.dtype != out_dtype ||
                custom_out.rank != 2U || custom_out.dims[0] != h.dims[0] ||
                custom_out.dims[1] != spec->vocab_size) {
                velri_mb_set_error(mb, VELRI_ERR_INVALID);
                goto cleanup;
            }
            out = custom_out;
            goto cleanup;
        }
        if (velri_mb_status(mb) != VELRI_OK) {
            goto cleanup;
        }
    }

    const size_t dim_w[2] = {spec->vocab_size, spec->dim};
    velri_tensor lm_head_w =
        velri_mb_weight_tied(mb, spec->weight_name, spec->tie_to, spec->dtype, 2U, dim_w);
    if (!lm_head_w.valid) {
        goto cleanup;
    }

    velri_tensor lm_head_b = VELRI_TENSOR_NONE;
    if (spec->has_bias) {
        char b_name[VELRI_MANIFEST_NAME_MAX];
        if (!format_lm_head_bias_name(mb, b_name, spec->weight_name)) {
            goto cleanup;
        }
        const size_t dim_b[1] = {spec->vocab_size};
        lm_head_b = velri_mb_weight(mb, b_name, out_dtype, 1U, dim_b);
        if (!lm_head_b.valid) {
            goto cleanup;
        }
    }

    velri_projection_input input =
        has_prequant ? velri_blocks_projection_input_prequant(h, q_h, s_h, spec->dtype)
                     : velri_blocks_projection_input(mb, h, spec->dtype);
    if (!velri_blocks_materialize_projection_input(mb, &input)) {
        goto cleanup;
    }
    const char *scale_base = spec->weight_name ? spec->weight_name : spec->tie_to;
    velri_tensor scale = velri_blocks_weight_scale(mb, nullptr, scale_base, "_scale", lm_head_w);
    out = velri_blocks_linear_into(mb, input, lm_head_w, lm_head_b, scale, logits);

cleanup:
    if (pushed_scope) {
        velri_mb_pop_scope(mb);
    }
    if (velri_mb_status(mb) != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (mb->manifest) {
        mb->manifest->logits_out = logits.storage_id;
    }
    return out;
}
