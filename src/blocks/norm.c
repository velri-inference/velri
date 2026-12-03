#include "blocks/internal.h"

static velri_tensor emit_block_norm(velri_model_builder *mb, velri_tensor x, const char *prefix,
                                    const char *norm_name, const velri_norm_spec *spec,
                                    bool inplace) {
    if (velri_mb_status(mb) != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!x.valid || (x.rank != 2U && x.rank != 3U) || !norm_name || norm_name[0] == '\0') {
        velri_mb_set_error(mb, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    if (!velri_blocks_validate_norm_spec(mb, spec)) {
        return VELRI_TENSOR_NONE;
    }
    if (spec->kind == VELRI_NORM_LAYER && (x.rank != 2U || inplace)) {
        velri_mb_set_error(mb, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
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

    if (spec->kind == VELRI_NORM_LAYER) {
        velri_tensor norm_b = VELRI_TENSOR_NONE;
        if (spec->has_bias) {
            char b_name[VELRI_MANIFEST_NAME_MAX];
            if (!velri_blocks_format_name(mb, b_name, prefix, norm_name, ".bias")) {
                return VELRI_TENSOR_NONE;
            }
            norm_b = velri_mb_weight(mb, b_name, x.dtype, 1U, dim_norm);
            if (!norm_b.valid) {
                return VELRI_TENSOR_NONE;
            }
        }
        return velri_b_layernorm(velri_mb_compute(mb), x, norm_w, norm_b, spec->eps);
    }

    return inplace
               ? velri_b_rmsnorm_inplace(velri_mb_compute(mb), x, norm_w, spec->eps,
                                         spec->rms_unit_offset)
               : velri_b_rmsnorm(velri_mb_compute(mb), x, norm_w, spec->eps, spec->rms_unit_offset);
}

velri_tensor velri_block_norm(velri_model_builder *mb, velri_tensor x, const char *prefix,
                              const char *norm_name, const velri_norm_spec *spec) {
    return emit_block_norm(mb, x, prefix, norm_name, spec, false);
}

velri_tensor velri_block_norm_inplace(velri_model_builder *mb, velri_tensor x, const char *prefix,
                                      const char *norm_name, const velri_norm_spec *spec) {
    return emit_block_norm(mb, x, prefix, norm_name, spec, true);
}
