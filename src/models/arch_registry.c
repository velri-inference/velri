#include "models/arch_registry.h"

#include "models.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

const velri_arch_ops *velri_arch_find(velri_arch arch) {
    for (size_t i = 0U; k_arch_table[i]; ++i) {
        if (k_arch_table[i]->arch == arch) {
            return k_arch_table[i];
        }
    }
    return nullptr;
}

const velri_arch_ops *velri_arch_find_by_hf_type(const char *model_type) {
    if (!model_type || !model_type[0]) {
        return nullptr;
    }
    for (size_t i = 0U; k_arch_table[i]; ++i) {
        const velri_arch_ops *ops = k_arch_table[i];
        if (ops->policy && ops->policy->hf_model_types) {
            for (size_t j = 0U; ops->policy->hf_model_types[j]; ++j) {
                if (strcmp(model_type, ops->policy->hf_model_types[j]) == 0) {
                    return ops;
                }
            }
        }
        if (ops->name && strcmp(model_type, ops->name) == 0) {
            return ops;
        }
    }
    return nullptr;
}

velri_rc velri_arch_from_name(const char *name, velri_arch *out_arch) {
    if (!name || !*name || !out_arch) {
        return VELRI_RC_ERR_INVALID;
    }
    for (size_t i = 0U; k_arch_table[i]; ++i) {
        const velri_arch_ops *ops = k_arch_table[i];
        if (strcmp(name, ops->name) == 0) {
            *out_arch = ops->arch;
            return VELRI_RC_OK;
        }
    }
    return VELRI_RC_ERR_NOT_FOUND;
}

const char *velri_arch_name(velri_arch arch) {
    const velri_arch_ops *ops = velri_arch_find(arch);
    return ops ? ops->name : nullptr;
}

velri_rc velri_arch_parse_hf_activation(const char *hidden_act, velri_activation def_act,
                                        velri_activation *out, char *err_buf, size_t err_cap) {
    if (!out) {
        return VELRI_RC_ERR_INVALID;
    }
    if (!hidden_act || hidden_act[0] == '\0') {
        *out = def_act;
        return VELRI_RC_OK;
    }
    if (strcmp(hidden_act, "silu") == 0 || strcmp(hidden_act, "swish") == 0) {
        *out = VELRI_ACTIVATION_SILU;
    } else if (strcmp(hidden_act, "gelu_pytorch_tanh") == 0 || strcmp(hidden_act, "gelu_new") == 0 ||
               strcmp(hidden_act, "gelu_fast") == 0) {
        *out = VELRI_ACTIVATION_GELU_TANH;
    } else if (strcmp(hidden_act, "gelu") == 0) {
        *out = VELRI_ACTIVATION_GELU_EXACT;
    } else if (strcmp(hidden_act, "relu") == 0) {
        *out = VELRI_ACTIVATION_RELU;
    } else if (strcmp(hidden_act, "relu2") == 0) {
        *out = VELRI_ACTIVATION_RELU2;
    } else {
        if (err_buf && err_cap > 0U) {
            snprintf(err_buf, err_cap, "unsupported hidden_act '%s'", hidden_act);
        }
        return VELRI_RC_ERR_UNSUPPORTED;
    }
    return VELRI_RC_OK;
}

velri_rc velri_arch_apply_hf_rotary(const velri_hf_config *raw, velri_model_desc *d, char *err_buf,
                                    size_t err_cap) {
    d->rope_theta = raw->rope_theta > 0.0f ? raw->rope_theta : 10000.0f;
    d->rope_local_theta = raw->rope_local_theta;
    if (raw->has_partial_rotary && d->head_dim > 0U) {
        uint32_t rdim = (uint32_t)floor((double)d->head_dim * raw->partial_rotary_factor + 0.5);
        rdim &= ~1U;
        if (rdim == 0U || rdim > d->head_dim) {
            if (err_buf && err_cap > 0U) {
                snprintf(err_buf, err_cap,
                         "partial_rotary_factor yields invalid rotary_dim %u for head_dim %u", rdim,
                         d->head_dim);
            }
            return VELRI_RC_ERR_INVALID;
        }
        d->rotary_dim = rdim;
    } else {
        d->rotary_dim = d->head_dim;
    }
    d->rope_mode = VELRI_ROTARY_HALF;
    d->rope_scaling_type = raw->rope_scaling_type;
    d->rope_scaling_factor = raw->rope_scaling_factor;
    d->rope_low_freq_factor = raw->rope_low_freq_factor;
    d->rope_high_freq_factor = raw->rope_high_freq_factor;
    d->rope_original_max_pos = raw->rope_original_max_pos;
    d->rope_yarn_beta_fast = raw->rope_yarn_beta_fast;
    d->rope_yarn_beta_slow = raw->rope_yarn_beta_slow;
    d->rope_yarn_mscale = raw->rope_yarn_mscale;
    return VELRI_RC_OK;
}

velri_rc velri_arch_validate_rope_desc(velri_model_desc *norm, char *err_buf, size_t err_cap) {
    if (norm->rope_theta == 0.0f) {
        norm->rope_theta = 10000.0f;
    }
    if (!isfinite(norm->rope_theta) || norm->rope_theta <= 0.0f) {
        snprintf(err_buf, err_cap, "rope_theta must be finite and > 0");
        return VELRI_RC_ERR_INVALID;
    }
    if (norm->rope_local_theta != 0.0f &&
        (!isfinite(norm->rope_local_theta) || norm->rope_local_theta <= 0.0f)) {
        snprintf(err_buf, err_cap, "rope_local_theta must be finite and > 0");
        return VELRI_RC_ERR_INVALID;
    }
    if (norm->rotary_dim == 0U) {
        norm->rotary_dim = norm->head_dim;
    }
    if (norm->rotary_dim > norm->head_dim || (norm->rotary_dim & 1U) != 0U) {
        snprintf(err_buf, err_cap, "rotary_dim (%u) must be even and <= head_dim (%u)",
                 norm->rotary_dim, norm->head_dim);
        return VELRI_RC_ERR_INVALID;
    }
    if (norm->rope_scaling_type == VELRI_ROPE_SCALING_LINEAR ||
        norm->rope_scaling_type == VELRI_ROPE_SCALING_DYNAMIC) {
        if (!isfinite(norm->rope_scaling_factor) || norm->rope_scaling_factor <= 0.0f) {
            snprintf(err_buf, err_cap, "rope_scaling requires finite factor > 0");
            return VELRI_RC_ERR_INVALID;
        }
    } else if (norm->rope_scaling_type == VELRI_ROPE_SCALING_LLAMA3) {
        if (norm->rope_low_freq_factor == 0.0f) norm->rope_low_freq_factor = 1.0f;
        if (norm->rope_high_freq_factor == 0.0f) norm->rope_high_freq_factor = 4.0f;
        if (!isfinite(norm->rope_scaling_factor) || norm->rope_scaling_factor <= 0.0f ||
            !isfinite(norm->rope_low_freq_factor) || !isfinite(norm->rope_high_freq_factor) ||
            norm->rope_low_freq_factor <= 0.0f ||
            norm->rope_high_freq_factor <= norm->rope_low_freq_factor ||
            norm->rope_original_max_pos == 0U) {
            snprintf(err_buf, err_cap, "invalid llama3 rope_scaling parameters");
            return VELRI_RC_ERR_INVALID;
        }
    } else if (norm->rope_scaling_type == VELRI_ROPE_SCALING_YARN) {
        if (norm->rope_yarn_beta_fast == 0.0f) norm->rope_yarn_beta_fast = 32.0f;
        if (norm->rope_yarn_beta_slow == 0.0f) norm->rope_yarn_beta_slow = 1.0f;
        if (!isfinite(norm->rope_scaling_factor) || norm->rope_scaling_factor <= 0.0f ||
            !isfinite(norm->rope_yarn_beta_fast) || !isfinite(norm->rope_yarn_beta_slow) ||
            norm->rope_yarn_beta_slow <= 0.0f ||
            norm->rope_yarn_beta_fast <= norm->rope_yarn_beta_slow) {
            snprintf(err_buf, err_cap, "invalid yarn rope_scaling parameters");
            return VELRI_RC_ERR_INVALID;
        }
    } else if (norm->rope_scaling_type != VELRI_ROPE_SCALING_NONE) {
        snprintf(err_buf, err_cap, "unsupported rope_scaling_type %d", (int)norm->rope_scaling_type);
        return VELRI_RC_ERR_UNSUPPORTED;
    }
    return VELRI_RC_OK;
}
