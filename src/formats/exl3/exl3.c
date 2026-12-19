#include "formats/exl3/exl3_internal.h"

#include <stdio.h>
#include <stdlib.h>

/*
 * EXL3 Weight Container Format VTable (`velri_format_exl3_vtable`).
 *
 * Bridges native HuggingFace EXL3 `.safetensors` directories and files into Velri's
 * pluggable format registry (`src/formats/format.h`).
 */

static void exl3_close(velri_format_reader *rd) {
    if (!rd) {
        return;
    }
    for (uint32_t i = 0U; i < rd->num_shards; ++i) {
        velri_sys_mmap_close(rd->shards[i].map);
        free(rd->shards[i].path);
    }
    free(rd->shards);

    velri_sys_mmap_close(rd->config_map);
    velri_sys_mmap_close(rd->tokenizer_map);
    velri_sys_mmap_close(rd->tokenizer_cfg_map);
    velri_sys_mmap_close(rd->gen_cfg_map);
    velri_sys_mmap_close(rd->chat_tmpl_map);

    for (uint32_t i = 0U; i < rd->num_raw_tensors; ++i) {
        free(rd->raw_tensors[i].name);
    }
    free(rd->raw_tensors);
    free(rd->raw_hash);

    for (uint32_t i = 0U; i < rd->num_linears; ++i) {
        free(rd->linears[i].base_name);
        free(rd->linears[i].logical_weight_name);
        free(rd->linears[i].trellis_name);
        free(rd->linears[i].suh_name);
        free(rd->linears[i].svh_name);
    }
    free(rd->linears);
    free(rd->linear_by_weight_hash);

    for (uint32_t i = 0U; i < rd->num_moe_groups; ++i) {
        free(rd->moe_groups[i].prefix);
        free(rd->moe_groups[i].proj_name);
        free(rd->moe_groups[i].trellis_vname);
        free(rd->moe_groups[i].scales_vname);
        free(rd->moe_groups[i].meta_vname);
        free(rd->moe_groups[i].fallback_vname);
        free(rd->moe_groups[i].linear_ids);
    }
    free(rd->moe_groups);

    exl3_free_ngram_sidecar(rd);

    free(rd->exposed);
    free(rd->exposed_hash);
    free(rd->qembed.signs_scaled);
    free(rd->root_path);
    free(rd);
}

static bool exl3_probe(const uint8_t *magic, size_t magic_len) {
    return exl3_probe_safetensors_file(magic, magic_len);
}

static bool exl3_probe_dir(const char *dir_path) {
    return exl3_probe_dir_impl(dir_path);
}

static velri_rc exl3_open(const char *path, velri_format_reader **out_reader, char *err_msg,
                          size_t err_cap) {
    if (!path || path[0] == '\0' || !out_reader) {
        return VELRI_RC_ERR_INVALID;
    }
    *out_reader = nullptr;

    velri_format_reader *rd = (velri_format_reader *)calloc(1U, sizeof(*rd));
    if (!rd) {
        velri_set_errf(err_msg, err_cap, "exl3: out of memory");
        return VELRI_RC_ERR_NOMEM;
    }
    velri_rc rc = exl3_load_container(rd, path, err_msg, err_cap);
    if (rc != VELRI_RC_OK) {
        exl3_close(rd);
        return rc;
    }
    *out_reader = rd;
    return VELRI_RC_OK;
}

static velri_rc exl3_read_desc(const velri_format_reader *rd, velri_model_desc *out_desc,
                               char *err_msg, size_t err_cap) {
    if (!rd || !out_desc) {
        return VELRI_RC_ERR_INVALID;
    }
    if (!rd->meta.config_json || rd->meta.config_len == 0U) {
        velri_set_errf(err_msg, err_cap, "exl3: missing config.json in model directory");
        return VELRI_RC_ERR_INVALID;
    }
    velri_model_desc d;
    memset(&d, 0, sizeof(d));
    velri_rc rc = velri_format_read_hf_desc(rd->meta.config_json, rd->meta.config_len,
                                            velri_format_exl3_vtable(), rd, &d, err_msg, err_cap);
    if (rc != VELRI_RC_OK) {
        return rc;
    }

    /* Select model-wide dense weight type from unquantized 2D tensors (default BF16/F16/F32). */
    d.weight_type = VELRI_TYPE_F32;
    d.is_quantized = (rd->num_linears > 0U);
    const char *best_name = nullptr;
    velri_type best_type = VELRI_TYPE_F32;
    for (uint32_t i = 0U; i < rd->num_exposed; ++i) {
        const velri_format_tensor_desc *td = &rd->exposed[i].desc;
        if (td->rank < 2U) {
            continue;
        }
        if (td->type != VELRI_TYPE_F32 && td->type != VELRI_TYPE_F16 &&
            td->type != VELRI_TYPE_BF16) {
            continue;
        }
        if (strncmp(td->name, "mtp.", 4U) == 0 || strncmp(td->name, "model.visual.", 13U) == 0 ||
            strncmp(td->name, "visual.", 7U) == 0) {
            continue;
        }
        if (!best_name || strcmp(td->name, best_name) < 0) {
            best_name = td->name;
            best_type = td->type;
        }
    }
    if (best_name) {
        d.weight_type = best_type;
    }
    *out_desc = d;
    return VELRI_RC_OK;
}

static uint32_t exl3_tensor_count(const velri_format_reader *rd) {
    return rd ? rd->num_exposed : 0U;
}

static velri_rc exl3_tensor_at(const velri_format_reader *rd, uint32_t index,
                               velri_format_tensor_desc *out_desc, const void **out_data) {
    if (!rd || index >= rd->num_exposed) {
        return VELRI_RC_ERR_NOT_FOUND;
    }
    const exl3_exposed_tensor *ex = &rd->exposed[index];
    if (out_desc) {
        *out_desc = ex->desc;
    }
    if (out_data) {
        *out_data = exl3_raw_tensor_ptr(rd, ex->raw_idx);
    }
    return VELRI_RC_OK;
}

static velri_rc exl3_find_tensor(const velri_format_reader *rd, const char *name,
                                 velri_format_tensor_desc *out_desc, const void **out_data) {
    if (!rd || !name || name[0] == '\0') {
        return VELRI_RC_ERR_INVALID;
    }
    if (rd->exposed_hash) {
        uint64_t h = exl3_fnv1a64(name);
        uint32_t pos = (uint32_t)h & rd->exposed_hash_mask;
        while (rd->exposed_hash[pos].value != 0U) {
            if (rd->exposed_hash[pos].hash == h) {
                uint32_t idx = rd->exposed_hash[pos].value - 1U;
                if (strcmp(rd->exposed[idx].logical_name, name) == 0) {
                    return exl3_tensor_at(rd, idx, out_desc, out_data);
                }
            }
            pos = (pos + 1U) & rd->exposed_hash_mask;
        }
    }
    /* For architecture `detect_from_tensors` probes (e.g. `model.layers.0.self_attn.q_proj.weight`),
     * report quantized EXL3 logical weights as present when `out_data == nullptr`. */
    if (!out_data) {
        const exl3_linear_entry *le = exl3_find_linear_by_weight(rd, name);
        if (le) {
            if (out_desc) {
                memset(out_desc, 0, sizeof(*out_desc));
                snprintf(out_desc->name, sizeof(out_desc->name), "%s", name);
                out_desc->type = VELRI_TYPE_F32;
                out_desc->raw_dtype = VELRI_FMT_DTYPE_F32;
                out_desc->rank = 2U;
                out_desc->dims[0] = le->out_dim;
                out_desc->dims[1] = le->in_dim;
                out_desc->byte_size = (size_t)le->out_dim * (size_t)le->in_dim * sizeof(float);
            }
            return VELRI_RC_OK;
        }
        if (rd->has_qembed && strcmp(name, rd->qembed.weight_name) == 0) {
            if (out_desc) {
                const size_t cols = (size_t)rd->qembed.groups * 256U;
                memset(out_desc, 0, sizeof(*out_desc));
                snprintf(out_desc->name, sizeof(out_desc->name), "%s", name);
                out_desc->type = VELRI_TYPE_F32;
                out_desc->raw_dtype = VELRI_FMT_DTYPE_F32;
                out_desc->rank = 2U;
                out_desc->dims[0] = rd->qembed.rows;
                out_desc->dims[1] = cols;
                out_desc->byte_size = (size_t)rd->qembed.rows * cols * sizeof(float);
            }
            return VELRI_RC_OK;
        }
    }
    return VELRI_RC_ERR_NOT_FOUND;
}

static velri_rc exl3_read_metadata(const velri_format_reader *rd, velri_format_metadata *out_meta) {
    if (!rd || !out_meta) {
        return VELRI_RC_ERR_INVALID;
    }
    *out_meta = rd->meta;
    return VELRI_RC_OK;
}

static const uint16_t *resolve_suh_or_svh_f16(const velri_format_reader *rd, uint32_t direct_idx,
                                              uint32_t bitfield_idx, uint32_t count,
                                              uint16_t **owned_tmp) {
    *owned_tmp = nullptr;
    if (direct_idx != UINT32_MAX) {
        return (const uint16_t *)exl3_raw_tensor_ptr(rd, direct_idx);
    }
    if (bitfield_idx != UINT32_MAX) {
        uint16_t *buf = (uint16_t *)malloc((size_t)count * sizeof(uint16_t));
        if (!buf) {
            return nullptr;
        }
        const uint16_t *bits = (const uint16_t *)exl3_raw_tensor_ptr(rd, bitfield_idx);
        exl3_unpack_bitfield_f16(bits, count, buf);
        *owned_tmp = buf;
        return buf;
    }
    return nullptr;
}

static velri_rc exl3_materialize_weight(const velri_format_reader *rd, const char *name,
                                        velri_dtype dst_dtype, uint32_t rank, const size_t *dims,
                                        void *dst, size_t dst_bytes) {
    if (!rd || !name || !dst) {
        return VELRI_RC_ERR_INVALID;
    }

    /* 1. Synthesized legacy `suh` / `svh` F16 vectors from packed `su`/`sv` bitfields. */
    size_t nlen = strlen(name);
    if (nlen > 4U && (strcmp(name + nlen - 4U, ".suh") == 0 ||
                      strcmp(name + nlen - 4U, ".svh") == 0)) {
        const bool is_suh = (name[nlen - 3U] == 'u');
        char wname[VELRI_FORMAT_TENSOR_NAME_MAX + 16U];
        if (snprintf(wname, sizeof(wname), "%.*s.weight", (int)(nlen - 4U), name) <
            (int)sizeof(wname)) {
            const exl3_linear_entry *le = exl3_find_linear_by_weight(rd, wname);
            if (le && dst_dtype == VELRI_DTYPE_F16 && rank == 1U) {
                uint32_t dim = is_suh ? le->in_dim : le->out_dim;
                uint32_t bidx = is_suh ? le->su_idx : le->sv_idx;
                if (bidx != UINT32_MAX && dims && dims[0] == dim &&
                    dst_bytes == (size_t)dim * sizeof(uint16_t)) {
                    const uint16_t *bits = (const uint16_t *)exl3_raw_tensor_ptr(rd, bidx);
                    exl3_unpack_bitfield_f16(bits, dim, (uint16_t *)dst);
                    return VELRI_RC_OK;
                }
            }
        }
    }

    /* 2. Dense F32/F16 trellis token-embedding table (`<key>.weight`). */
    if (rd->has_qembed && strcmp(name, rd->qembed.weight_name) == 0) {
        const size_t rows = rd->qembed.rows;
        const size_t cols = (size_t)rd->qembed.groups * 256U;
        const size_t esz = (dst_dtype == VELRI_DTYPE_F32) ? 4U
                           : (dst_dtype == VELRI_DTYPE_F16) ? 2U
                                                            : 0U;
        if (esz == 0U || rank != 2U || !dims || dims[0] != rows || dims[1] != cols ||
            dst_bytes != rows * cols * esz) {
            return VELRI_RC_ERR_INVALID;
        }
        float *tmp = (esz == 2U) ? (float *)malloc(cols * sizeof(float)) : nullptr;
        if (esz == 2U && !tmp) {
            return VELRI_RC_ERR_NOMEM;
        }
        const uint16_t *packed = (const uint16_t *)exl3_raw_tensor_ptr(rd, rd->qembed.trellis_idx);
        for (size_t r = 0U; r < rows; ++r) {
            const uint16_t *src = packed + r * rd->qembed.words_per_row;
            if (esz == 4U) {
                exl3_qembed_decode_row(rd, src, (float *)dst + r * cols);
            } else {
                exl3_qembed_decode_row(rd, src, tmp);
                velri_f32_to_f16_bulk(tmp, (uint16_t *)dst + r * cols, cols);
            }
        }
        free(tmp);
        return VELRI_RC_OK;
    }

    /* 3. Dense F32 pure-MatOp fallback for an EXL3 linear weight (`<base>.weight`). */
    const exl3_linear_entry *le = exl3_find_linear_by_weight(rd, name);
    if (le) {
        if (dst_dtype != VELRI_DTYPE_F32 || rank != 2U || !dims || dims[0] != le->out_dim ||
            dims[1] != le->in_dim ||
            dst_bytes != (size_t)le->out_dim * (size_t)le->in_dim * sizeof(float)) {
            return VELRI_RC_ERR_INVALID;
        }
        uint16_t *tmp_suh = nullptr;
        uint16_t *tmp_svh = nullptr;
        const uint16_t *suh =
            resolve_suh_or_svh_f16(rd, le->suh_idx, le->su_idx, le->in_dim, &tmp_suh);
        const uint16_t *svh =
            resolve_suh_or_svh_f16(rd, le->svh_idx, le->sv_idx, le->out_dim, &tmp_svh);
        if (!suh || !svh) {
            free(tmp_suh);
            free(tmp_svh);
            return VELRI_RC_ERR_NOMEM;
        }
        const uint16_t *trellis = (const uint16_t *)exl3_raw_tensor_ptr(rd, le->trellis_idx);
        exl3_reconstruct_dense_f32(trellis, suh, svh, le->in_dim, le->out_dim, le->k2, le->cb,
                                   (float *)dst);
        free(tmp_suh);
        free(tmp_svh);
        return VELRI_RC_OK;
    }

    /* 4. Stacked MoE group virtual tensors (`trellis`, `suh`, `svh`, `meta`, or dense F32 fallback). */
    for (uint32_t gi = 0U; gi < rd->num_moe_groups; ++gi) {
        const exl3_moe_group *g = &rd->moe_groups[gi];
        if (strcmp(name, g->trellis_vname) == 0) {
            if (dst_dtype != VELRI_DTYPE_U8 || dst_bytes != (size_t)g->total_trellis_bytes) {
                return VELRI_RC_ERR_INVALID;
            }
            uint8_t *out = (uint8_t *)dst;
            memset(out, 0, dst_bytes);
            uint64_t off = 0U;
            for (uint32_t e = 0U; e < g->num_experts; ++e) {
                const exl3_linear_entry *el = &rd->linears[g->linear_ids[e]];
                const exl3_st_tensor *tt = &rd->raw_tensors[el->trellis_idx];
                memcpy(out + off, exl3_raw_tensor_ptr(rd, el->trellis_idx), tt->byte_size);
                off += ((uint64_t)tt->byte_size + 15ULL) & ~15ULL;
            }
            return VELRI_RC_OK;
        }
        if (strcmp(name, g->scales_vname) == 0) {
            const size_t suh_elems = (size_t)g->num_experts * (size_t)g->in_dim;
            const size_t svh_elems = (size_t)g->num_experts * (size_t)g->out_dim;
            const size_t expect = (suh_elems + svh_elems) * sizeof(uint16_t);
            if (dst_dtype != VELRI_DTYPE_F16 || dst_bytes != expect) {
                return VELRI_RC_ERR_INVALID;
            }
            uint16_t *suh_out = (uint16_t *)dst;
            uint16_t *svh_out = suh_out + suh_elems;
            for (uint32_t e = 0U; e < g->num_experts; ++e) {
                const exl3_linear_entry *el = &rd->linears[g->linear_ids[e]];
                uint16_t *tmp_u = nullptr;
                uint16_t *tmp_v = nullptr;
                const uint16_t *su =
                    resolve_suh_or_svh_f16(rd, el->suh_idx, el->su_idx, g->in_dim, &tmp_u);
                const uint16_t *sv =
                    resolve_suh_or_svh_f16(rd, el->svh_idx, el->sv_idx, g->out_dim, &tmp_v);
                if (!su || !sv) {
                    free(tmp_u);
                    free(tmp_v);
                    return VELRI_RC_ERR_NOMEM;
                }
                memcpy(suh_out + (size_t)e * (size_t)g->in_dim, su,
                       (size_t)g->in_dim * sizeof(uint16_t));
                memcpy(svh_out + (size_t)e * (size_t)g->out_dim, sv,
                       (size_t)g->out_dim * sizeof(uint16_t));
                free(tmp_u);
                free(tmp_v);
            }
            return VELRI_RC_OK;
        }
        if (strcmp(name, g->meta_vname) == 0) {
            size_t expect = (size_t)g->num_experts * sizeof(exl3_moe_expert_meta);
            if (dst_dtype != VELRI_DTYPE_U8 || dst_bytes != expect) {
                return VELRI_RC_ERR_INVALID;
            }
            exl3_moe_expert_meta *out = (exl3_moe_expert_meta *)dst;
            uint64_t off = 0U;
            for (uint32_t e = 0U; e < g->num_experts; ++e) {
                const exl3_linear_entry *el = &rd->linears[g->linear_ids[e]];
                const exl3_st_tensor *tt = &rd->raw_tensors[el->trellis_idx];
                out[e].trellis_byte_off = off;
                out[e].k2 = el->k2;
                out[e].cb = el->cb;
                off += ((uint64_t)tt->byte_size + 15ULL) & ~15ULL;
            }
            return VELRI_RC_OK;
        }
        if (!g->is_fused_gate_up && strcmp(name, g->fallback_vname) == 0) {
            size_t expert_elems = (size_t)g->out_dim * (size_t)g->in_dim;
            size_t expect = (size_t)g->num_experts * expert_elems * sizeof(float);
            if (dst_dtype != VELRI_DTYPE_F32 || dst_bytes != expect) {
                return VELRI_RC_ERR_INVALID;
            }
            float *out = (float *)dst;
            for (uint32_t e = 0U; e < g->num_experts; ++e) {
                const exl3_linear_entry *el = &rd->linears[g->linear_ids[e]];
                uint16_t *tmp_suh = nullptr;
                uint16_t *tmp_svh = nullptr;
                const uint16_t *suh =
                    resolve_suh_or_svh_f16(rd, el->suh_idx, el->su_idx, g->in_dim, &tmp_suh);
                const uint16_t *svh =
                    resolve_suh_or_svh_f16(rd, el->svh_idx, el->sv_idx, g->out_dim, &tmp_svh);
                if (!suh || !svh) {
                    free(tmp_suh);
                    free(tmp_svh);
                    return VELRI_RC_ERR_NOMEM;
                }
                const uint16_t *trellis =
                    (const uint16_t *)exl3_raw_tensor_ptr(rd, el->trellis_idx);
                exl3_reconstruct_dense_f32(trellis, suh, svh, g->in_dim, g->out_dim, el->k2, el->cb,
                                           out + (size_t)e * expert_elems);
                free(tmp_suh);
                free(tmp_svh);
            }
            return VELRI_RC_OK;
        }
    }

    /* 5. Synthesized fused `gate_up_proj.exl3_f32` fallback from separate `gate_proj` + `up_proj`. */
    const char *gu_suf = ".gate_up_proj.exl3_f32";
    const size_t gu_suf_len = strlen(gu_suf);
    if (nlen > gu_suf_len && strcmp(name + (nlen - gu_suf_len), gu_suf) == 0 &&
        dst_dtype == VELRI_DTYPE_F32 && rank == 3U && dims != nullptr) {
        char prefix[VELRI_FORMAT_TENSOR_NAME_MAX];
        size_t plen = nlen - gu_suf_len;
        if (plen < sizeof(prefix)) {
            memcpy(prefix, name, plen);
            prefix[plen] = '\0';
            const exl3_moe_group *gg =
                exl3_find_moe_group(rd, prefix, "gate_proj", (uint32_t)dims[0]);
            const exl3_moe_group *ug =
                exl3_find_moe_group(rd, prefix, "up_proj", (uint32_t)dims[0]);
            if (gg && ug && dims[1] == (size_t)gg->out_dim * 2U && dims[2] == (size_t)gg->in_dim) {
                const size_t half_elems = (size_t)gg->out_dim * (size_t)gg->in_dim;
                const size_t expect = (size_t)gg->num_experts * half_elems * 2U * sizeof(float);
                if (dst_bytes != expect) {
                    return VELRI_RC_ERR_INVALID;
                }
                float *out = (float *)dst;
                for (uint32_t e = 0U; e < gg->num_experts; ++e) {
                    const exl3_linear_entry *parts[2] = {
                        &rd->linears[gg->linear_ids[e]],
                        &rd->linears[ug->linear_ids[e]],
                    };
                    for (uint32_t p = 0U; p < 2U; ++p) {
                        uint16_t *tmp_suh = nullptr;
                        uint16_t *tmp_svh = nullptr;
                        const uint16_t *suh = resolve_suh_or_svh_f16(
                            rd, parts[p]->suh_idx, parts[p]->su_idx, gg->in_dim, &tmp_suh);
                        const uint16_t *svh = resolve_suh_or_svh_f16(
                            rd, parts[p]->svh_idx, parts[p]->sv_idx, gg->out_dim, &tmp_svh);
                        if (!suh || !svh) {
                            free(tmp_suh);
                            free(tmp_svh);
                            return VELRI_RC_ERR_NOMEM;
                        }
                        const uint16_t *trellis =
                            (const uint16_t *)exl3_raw_tensor_ptr(rd, parts[p]->trellis_idx);
                        exl3_reconstruct_dense_f32(
                            trellis, suh, svh, gg->in_dim, gg->out_dim, parts[p]->k2, parts[p]->cb,
                            out + ((size_t)e * 2U + (size_t)p) * half_elems);
                        free(tmp_suh);
                        free(tmp_svh);
                    }
                }
                return VELRI_RC_OK;
            }
        }
    }

    /* 6. Packed F16 scales `[suh_gate(K), suh_up(K), svh_gate(N), svh_up(N)]` for `exl3.gated_linear`. */
    const char *gu_sc_suf = ".exl3_gu_scales";
    const size_t gu_sc_len = strlen(gu_sc_suf);
    if (nlen > gu_sc_len && strcmp(name + (nlen - gu_sc_len), gu_sc_suf) == 0 &&
        dst_dtype == VELRI_DTYPE_F16 && rank == 1U && dims != nullptr) {
        const size_t stem_len = nlen - gu_sc_len;
        const char *plus = (const char *)memchr(name, '+', stem_len);
        if (plus && plus > name && (size_t)(plus - name) + 1U < stem_len &&
            memchr(plus + 1U, '+', stem_len - (size_t)(plus - name) - 1U) == nullptr) {
            const size_t plus_off = (size_t)(plus - name);
            size_t dot_off = SIZE_MAX;
            for (size_t i = plus_off; i > 0U; --i) {
                if (name[i - 1U] == '.') {
                    dot_off = i - 1U;
                    break;
                }
            }
            const size_t gate_start = (dot_off == SIZE_MAX) ? 0U : (dot_off + 1U);
            const size_t gate_len = plus_off - gate_start;
            const size_t up_start = plus_off + 1U;
            const size_t up_len = stem_len - up_start;
            char gate_wname[VELRI_FORMAT_TENSOR_NAME_MAX + 16U];
            char up_wname[VELRI_FORMAT_TENSOR_NAME_MAX + 16U];
            int gn = 0;
            int un = 0;
            if (dot_off == SIZE_MAX) {
                gn = snprintf(gate_wname, sizeof(gate_wname), "%.*s.weight", (int)gate_len,
                              name + gate_start);
                un = snprintf(up_wname, sizeof(up_wname), "%.*s.weight", (int)up_len,
                              name + up_start);
            } else {
                gn = snprintf(gate_wname, sizeof(gate_wname), "%.*s.%.*s.weight", (int)dot_off,
                              name, (int)gate_len, name + gate_start);
                un = snprintf(up_wname, sizeof(up_wname), "%.*s.%.*s.weight", (int)dot_off, name,
                              (int)up_len, name + up_start);
            }
            if (gate_len > 0U && up_len > 0U && gn > 0 && (size_t)gn < sizeof(gate_wname) &&
                un > 0 && (size_t)un < sizeof(up_wname)) {
                const exl3_linear_entry *ge = exl3_find_linear_by_weight(rd, gate_wname);
                const exl3_linear_entry *ue = exl3_find_linear_by_weight(rd, up_wname);
                if (ge && ue && ge->in_dim == ue->in_dim && ge->out_dim == ue->out_dim) {
                    const size_t in_d = ge->in_dim;
                    const size_t out_d = ge->out_dim;
                    const size_t total_elems = 2U * in_d + 2U * out_d;
                    if (dims[0] != total_elems || dst_bytes != total_elems * sizeof(uint16_t)) {
                        return VELRI_RC_ERR_INVALID;
                    }
                    uint16_t *tmp_ug = nullptr;
                    uint16_t *tmp_uu = nullptr;
                    uint16_t *tmp_vg = nullptr;
                    uint16_t *tmp_vu = nullptr;
                    const uint16_t *suh_g =
                        resolve_suh_or_svh_f16(rd, ge->suh_idx, ge->su_idx, ge->in_dim, &tmp_ug);
                    const uint16_t *suh_u =
                        resolve_suh_or_svh_f16(rd, ue->suh_idx, ue->su_idx, ue->in_dim, &tmp_uu);
                    const uint16_t *svh_g =
                        resolve_suh_or_svh_f16(rd, ge->svh_idx, ge->sv_idx, ge->out_dim, &tmp_vg);
                    const uint16_t *svh_u =
                        resolve_suh_or_svh_f16(rd, ue->svh_idx, ue->sv_idx, ue->out_dim, &tmp_vu);
                    if (!suh_g || !suh_u || !svh_g || !svh_u) {
                        free(tmp_ug);
                        free(tmp_uu);
                        free(tmp_vg);
                        free(tmp_vu);
                        return VELRI_RC_ERR_NOMEM;
                    }
                    uint16_t *out = (uint16_t *)dst;
                    memcpy(out, suh_g, in_d * sizeof(uint16_t));
                    memcpy(out + in_d, suh_u, in_d * sizeof(uint16_t));
                    memcpy(out + 2U * in_d, svh_g, out_d * sizeof(uint16_t));
                    memcpy(out + 2U * in_d + out_d, svh_u, out_d * sizeof(uint16_t));
                    free(tmp_ug);
                    free(tmp_uu);
                    free(tmp_vg);
                    free(tmp_vu);
                    return VELRI_RC_OK;
                }
            }
        }
    }

    return VELRI_RC_ERR_NOT_FOUND;
}

static void raw_range(const velri_format_reader *rd, uint32_t idx, velri_format_range_fn emit,
                      void *ctx) {
    if (idx == UINT32_MAX) return;
    const exl3_st_tensor *t = &rd->raw_tensors[idx];
    emit(ctx, rd->shards[t->shard_idx].map, (size_t)t->byte_offset, t->byte_size);
}

static void linear_ranges(const velri_format_reader *rd, const exl3_linear_entry *le,
                          bool trellis, bool scales, velri_format_range_fn emit, void *ctx) {
    if (trellis) raw_range(rd, le->trellis_idx, emit, ctx);
    if (scales) {
        raw_range(rd, le->suh_idx != UINT32_MAX ? le->suh_idx : le->su_idx, emit, ctx);
        raw_range(rd, le->svh_idx != UINT32_MAX ? le->svh_idx : le->sv_idx, emit, ctx);
    }
}

static void exl3_weight_ranges(const velri_format_reader *rd, const char *name,
                               velri_format_range_fn emit, void *ctx) {
    velri_format_tensor_desc desc;
    const void *data = nullptr;
    if (exl3_find_tensor(rd, name, &desc, &data) == VELRI_RC_OK && data) {
        emit(ctx, rd->shards[desc.shard_index].map, (size_t)desc.byte_offset, desc.byte_size);
        return;
    }
    if (rd->has_qembed && strcmp(name, rd->qembed.weight_name) == 0) {
        raw_range(rd, rd->qembed.trellis_idx, emit, ctx);
        return;
    }
    const exl3_linear_entry *le = exl3_find_linear_by_weight(rd, name);
    if (le) {
        linear_ranges(rd, le, true, true, emit, ctx);
        return;
    }
    for (uint32_t i = 0; i < rd->num_moe_groups; ++i) {
        const exl3_moe_group *g = &rd->moe_groups[i];
        bool dense = strcmp(name, g->fallback_vname) == 0;
        bool scales = dense || strcmp(name, g->scales_vname) == 0;
        bool trellis = dense || strcmp(name, g->trellis_vname) == 0;
        if (!trellis && !scales) continue;
        for (uint32_t e = 0; e < g->num_experts; ++e) {
            linear_ranges(rd, &rd->linears[g->linear_ids[e]], trellis, scales, emit, ctx);
        }
        return;
    }
}

static void exl3_release_host_pages(const velri_format_reader *rd, const void *data, size_t bytes) {
    if (!rd) {
        return;
    }
    if (!data && bytes == 0U) {
        for (uint32_t s = 0U; s < rd->num_shards; ++s) {
            velri_sys_mmap_evict(rd->shards[s].map, rd->shards[s].data_base_off,
                                 rd->shards[s].data_size);
        }
        return;
    }
    if (!data || bytes == 0U) {
        return;
    }
    const uintptr_t p = (uintptr_t)data;
    for (uint32_t s = 0U; s < rd->num_shards; ++s) {
        const uint8_t *base = velri_sys_mmap_data(rd->shards[s].map);
        size_t sz = velri_sys_mmap_size(rd->shards[s].map);
        const uintptr_t lo = (uintptr_t)base;
        const uintptr_t hi = lo + sz;
        if (p >= lo && p < hi) {
            size_t off = (size_t)(p - lo);
            size_t avail = sz - off;
            velri_sys_mmap_evict(rd->shards[s].map, off, bytes < avail ? bytes : avail);
            return;
        }
    }
}

const velri_format_vtable *velri_format_exl3_vtable(void) {
    static const velri_format_vtable k_vt = {
        .name = "exl3",
        .probe = exl3_probe,
        .probe_dir = exl3_probe_dir,
        .open = exl3_open,
        .read_desc = exl3_read_desc,
        .find_tensor = exl3_find_tensor,
        .close = exl3_close,
        .tensor_count = exl3_tensor_count,
        .tensor_at = exl3_tensor_at,
        .read_metadata = exl3_read_metadata,
        .attach_builder = velri_exl3_attach_builder,
        .materialize_weight = exl3_materialize_weight,
        .read_u64_buffer = exl3_read_u64_buffer_impl,
        .weight_ranges = exl3_weight_ranges,
        .release_host_pages = exl3_release_host_pages,
        .disk_query_table = exl3_disk_query_table_impl,
    };
    return &k_vt;
}
