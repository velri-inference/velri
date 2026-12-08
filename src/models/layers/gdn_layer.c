#include "models/layers/hybrid_internal.h"
#include "config/placement_scopes.h"

velri_tensor velri_layer_gdn(velri_model_builder *b, velri_tensor x, uint32_t layer_idx,
                             const velri_model_params *p, const velri_hybrid_layer_desc *cfg) {
    if (velri_mb_status(b) != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!p || !p->desc || !cfg) {
        velri_mb_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }

    char lpfx[VELRI_MANIFEST_NAME_MAX];
    velri_tensor res = VELRI_TENSOR_NONE;
    velri_tensor tok_inj = VELRI_TENSOR_NONE;
    velri_tensor tok_in = velri_hybrid_layer_begin(b, x, layer_idx, p, cfg, lpfx, &res, &tok_inj);
    if (velri_mb_status(b) != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }

    const velri_model_desc *d = p->desc;
    const char *mod = cfg->gdn_module ? cfg->gdn_module : "linear_attn";
    const velri_gdn_spec gdn_spec = {
        .scope = VELRI_SCOPE_KEY_GDN,
        .module_name = mod,
        .state_prefix = mod,
        .n_k_heads = d->linear_num_key_heads,
        .n_v_heads = d->linear_num_value_heads,
        .head_dim_k = d->linear_key_head_dim,
        .head_dim_v = d->linear_value_head_dim,
        .conv_kernel_size = d->linear_conv_kernel_dim ? d->linear_conv_kernel_dim : 4U,
        .norm_eps = p->norm_eps,
        .output_gate_act = d->linear_output_gate_sigmoid ? VELRI_ACT_SIGMOID : p->hidden_act,
        .dtype = p->dtype,
    };
    velri_tensor tok_out = velri_block_gdn(b, tok_in, lpfx, &gdn_spec);
    return velri_hybrid_layer_end(b, res, tok_out, tok_inj, lpfx, p, cfg);
}
