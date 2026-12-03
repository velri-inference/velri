#ifndef VELRI_CONFIG_PLACEMENT_SCOPES_H
#define VELRI_CONFIG_PLACEMENT_SCOPES_H

/*
 * Canonical Velri Implemented Placement Scope Keys & Paths (Single Source of Truth).
 *
 * Shared across config parsing (`config_parse.c`, `placement_rules.c`), cascading resolution
 * (`placement_resolve.c`), inspect formatting (`placement_inspect.c`) and model layer builders
 * (`src/models/layers.c`).
 */

#define VELRI_SCOPE_ROOT            ""
#define VELRI_SCOPE_INPUT_LAYER     "input-layer"
#define VELRI_SCOPE_LM_HEAD         "lm-head"

#define VELRI_SCOPE_HIDDEN_LAYERS   "hidden-layers"
#define VELRI_SCOPE_KEY_ATTENTION   "attention"
#define VELRI_SCOPE_KEY_KV_CACHE    "kv-cache"
#define VELRI_SCOPE_KEY_DENSE_MLP   "dense-mlp"

#define VELRI_SCOPE_HL_ATTENTION    "hidden-layers/attention"
#define VELRI_SCOPE_HL_KV_CACHE     "hidden-layers/attention/kv-cache"
#define VELRI_SCOPE_HL_DENSE_MLP    "hidden-layers/dense-mlp"

#endif /* VELRI_CONFIG_PLACEMENT_SCOPES_H */
