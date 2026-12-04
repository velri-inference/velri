#include "blocks/internal.h"

static velri_tensor emit_block_norm_ex(velri_model_builder *mb, velri_tensor *io_x,
                                       const char *prefix, const char *norm_name,
                                       const velri_norm_spec *spec, bool inplace, bool want_quant,
                                       velri_tensor *out_q, velri_tensor *out_scale) {
    if (out_q) {
        *out_q = VELRI_TENSOR_NONE;
    }
    if (out_scale) {
        *out_scale = VELRI_TENSOR_NONE;
    }
    if (velri_mb_status(mb) != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!io_x || !io_x->valid || (io_x->rank != 2U && io_x->rank != 3U) || !norm_name ||
        norm_name[0] == '\0') {
        velri_mb_set_error(mb, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    velri_tensor x = *io_x;
    if (!velri_blocks_validate_norm_spec(mb, spec)) {
        return VELRI_TENSOR_NONE;
    }
    if (spec->kind == VELRI_NORM_LAYER && (x.rank != 2U || inplace)) {
        velri_mb_set_error(mb, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }

    /* Resolve current compute device before deciding whether a deferred residual add can be
     * folded into `VELRI_REGION_ADD_RMSNORM` on the same device. */
    (void)velri_mb_compute_raw(mb);
    if (velri_mb_status(mb) != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    const bool consume_add =
        mb->has_pending_add && !inplace && spec->kind == VELRI_NORM_RMS && x.rank == 2U &&
        x.dtype == VELRI_DTYPE_F32 && x.storage_id == mb->pending_res.storage_id &&
        x.view_id == mb->pending_res.view_id && mb->cur_compute_dev == mb->pending_dev &&
        mb->pending_res.device_id == mb->cur_compute_dev;
    if (!consume_add) {
        velri_blocks_flush_pending_add_for(mb, io_x);
        if (velri_mb_status(mb) != VELRI_OK) {
            return VELRI_TENSOR_NONE;
        }
        x = *io_x;
    }

    char w_name[VELRI_MANIFEST_NAME_MAX];
    if (!velri_blocks_format_name(mb, w_name, prefix, norm_name, ".weight")) {
        return VELRI_TENSOR_NONE;
    }
    const size_t dim_norm[1] = {x.dims[x.rank - 1U]};
    velri_tensor norm_w = velri_mb_weight(mb, w_name, x.dtype, 1U, dim_norm);
    if (!norm_w.valid) {
        return VELRI_TENSOR_NONE;
    }

    const bool do_quant =
        want_quant && out_q && out_scale && x.rank == 2U && x.dtype == VELRI_DTYPE_F32;

    if (consume_add) {
        velri_tensor res = mb->pending_res;
        velri_tensor delta = mb->pending_delta;
        mb->has_pending_add = false;
        mb->pending_res = VELRI_TENSOR_NONE;
        mb->pending_delta = VELRI_TENSOR_NONE;
        mb->pending_dev = 0U;

        const velri_add_rmsnorm_params p = {
            .eps = spec->eps,
            .unit_offset = spec->rms_unit_offset,
            .quantize_out = do_quant,
        };
        velri_tensor updated_res = VELRI_TENSOR_NONE;
        velri_tensor norm_out = velri_region_add_rmsnorm(
            velri_mb_compute_raw(mb), res, delta, norm_w, &p, &updated_res,
            do_quant ? out_q : nullptr, do_quant ? out_scale : nullptr);
        if (updated_res.valid) {
            *io_x = updated_res;
        }
        return norm_out;
    }

    velri_tensor norm_b = VELRI_TENSOR_NONE;
    if (spec->kind == VELRI_NORM_LAYER && spec->has_bias) {
        char b_name[VELRI_MANIFEST_NAME_MAX];
        if (!velri_blocks_format_name(mb, b_name, prefix, norm_name, ".bias")) {
            return VELRI_TENSOR_NONE;
        }
        norm_b = velri_mb_weight(mb, b_name, x.dtype, 1U, dim_norm);
        if (!norm_b.valid) {
            return VELRI_TENSOR_NONE;
        }
    }

    if (do_quant) {
        const velri_norm_quant_params p = {
            .is_layernorm = (spec->kind == VELRI_NORM_LAYER),
            .eps = spec->eps,
            .unit_offset = (spec->kind == VELRI_NORM_RMS) && spec->rms_unit_offset,
            .inplace = inplace,
        };
        return velri_region_norm_quant(velri_mb_compute_raw(mb), x, norm_w, norm_b, &p, out_q,
                                       out_scale);
    }

    if (spec->kind == VELRI_NORM_LAYER) {
        return velri_b_layernorm(velri_mb_compute(mb), x, norm_w, norm_b, spec->eps);
    }

    return inplace
               ? velri_b_rmsnorm_inplace(velri_mb_compute(mb), x, norm_w, spec->eps,
                                         spec->rms_unit_offset)
               : velri_b_rmsnorm(velri_mb_compute(mb), x, norm_w, spec->eps, spec->rms_unit_offset);
}

velri_tensor velri_blocks_norm_or_add_norm_quant(velri_model_builder *mb, velri_tensor *io_x,
                                                 const char *prefix, const char *norm_name,
                                                 const velri_norm_spec *spec, bool want_quant,
                                                 velri_tensor *out_q, velri_tensor *out_scale) {
    return emit_block_norm_ex(mb, io_x, prefix, norm_name, spec, false, want_quant, out_q,
                              out_scale);
}

velri_tensor velri_block_norm(velri_model_builder *mb, velri_tensor x, const char *prefix,
                              const char *norm_name, const velri_norm_spec *spec) {
    return emit_block_norm_ex(mb, &x, prefix, norm_name, spec, false, false, nullptr, nullptr);
}

velri_tensor velri_block_norm_inplace(velri_model_builder *mb, velri_tensor x, const char *prefix,
                                      const char *norm_name, const velri_norm_spec *spec) {
    return emit_block_norm_ex(mb, &x, prefix, norm_name, spec, true, false, nullptr, nullptr);
}
