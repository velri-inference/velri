#ifndef VELRI_MODEL_LAYERS_HYBRID_INTERNAL_H
#define VELRI_MODEL_LAYERS_HYBRID_INTERNAL_H

#include "models/layers.h"

/* Shared hybrid decoder layer prologue & epilogue (used by gdn_layer.c and qsa_layer.c).
 *
 * begin: formats layer prefix, applies optional PLE (under top-level `ple`/`ple/table` scope),
 *        pushes `hidden-layers` + layer index, and runs pre-token-mixer HC mix or RMSNorm.
 * end:   combines token-mixer output via HC combine or residual add, optionally slices to the
 *        last row (`cfg->last_row_only`), runs channel-mixer (MoE or dense MLP) with HC/Norm,
 *        and pops layer index + `hidden-layers` scope.
 */
velri_tensor velri_hybrid_layer_begin(velri_model_builder *b, velri_tensor x, uint32_t layer_idx,
                                      const velri_model_params *p,
                                      const velri_hybrid_layer_desc *cfg,
                                      char lpfx[VELRI_MANIFEST_NAME_MAX], velri_tensor *out_res,
                                      velri_tensor *out_inj);

velri_tensor velri_hybrid_layer_end(velri_model_builder *b, velri_tensor res, velri_tensor tok_out,
                                    velri_tensor tok_inj, const char *lpfx,
                                    const velri_model_params *p,
                                    const velri_hybrid_layer_desc *cfg);

#endif /* VELRI_MODEL_LAYERS_HYBRID_INTERNAL_H */
