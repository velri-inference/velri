#ifndef VELRI_CONFIG_PLACEMENT_INTERNAL_H
#define VELRI_CONFIG_PLACEMENT_INTERNAL_H

#include "config/placement.h"
#include "config/placement_scopes.h"
#include "util/errf.h"

#include <velri/json.h>

#define VELRI_CFG_ARRAY_COUNT(arr) (sizeof(arr) / sizeof((arr)[0]))

static inline velri_status velri_cfg_st_from_rc(velri_rc rc) {
    switch (rc) {
    case VELRI_RC_OK:              return VELRI_OK;
    case VELRI_RC_ERR_OVERFLOW:    return VELRI_ERR_OVERFLOW;
    case VELRI_RC_ERR_UNSUPPORTED: return VELRI_ERR_UNSUPPORTED;
    case VELRI_RC_ERR_NOMEM:       return VELRI_ERR_NOMEM;
    case VELRI_RC_ERR_NOT_FOUND:   return VELRI_ERR_NOT_FOUND;
    default:                       return VELRI_ERR_INVALID;
    }
}

/* Shared helpers in config_parse.c */
void velri_cfg_join_label4(char *dst, size_t cap, const char *a, const char *b, const char *c,
                           const char *d);
velri_status velri_cfg_decode_cstr_buf(velri_json_str s, char *dst, size_t dst_cap,
                                       const char *path, char *err_msg, size_t err_cap);
velri_status velri_cfg_read_cstr_buf(velri_json_reader *r, char *dst, size_t dst_cap,
                                     const char *path, char *err_msg, size_t err_cap);
velri_status velri_cfg_fail_unknown_key(velri_json_str key, const char *prefix, char *err_msg,
                                        size_t err_cap);
bool velri_cfg_check_dup(uint32_t *seen, uint32_t bit, const char *obj, const char *key,
                         char *err_msg, size_t err_cap);
bool velri_cfg_grow_array(void *old_ptr, void **out_ptr, uint32_t *cap, uint32_t count,
                          size_t elem_size);
bool velri_cfg_is_valid_ident(const char *s, size_t len);
velri_status velri_cfg_parse_sampling(velri_json_reader *r, velri_sampling_config *out,
                                      char *err_msg, size_t err_cap);

/* Placement tree & selector rules in placement_rules.c */
bool velri_cfg_scope_is_store_only(const char *scope_path);
bool velri_cfg_scope_allows_disk(const char *scope_path);
bool velri_cfg_selector_matches_layer(const velri_layer_selector *sel, uint32_t layer);
velri_status velri_cfg_parse_model_object(velri_json_reader *r, velri_engine_config *cfg,
                                          char *err_msg, size_t err_cap);

#endif /* VELRI_CONFIG_PLACEMENT_INTERNAL_H */
