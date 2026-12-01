#include "formats/vtq/vtq_internal.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * `.vtq` Quantization Codec Table Parser & Logical Weight Descriptor Resolver.
 *
 * Parses `quantization.formats` from `.vtq` JSON footers into format-agnostic
 * `velri_trellis_codec_entry` POD tables consumed by `velri-lib` backends.
 * Zero compute kernels live here.
 */

typedef struct {
    uint16_t fmt_code;
    uint8_t k_base;
    uint8_t frac_kind;
    uint8_t nl;
    uint8_t h_bits;
    uint8_t u_layout;
    uint16_t st_bytes;
} vtq_fmt_meta_row;

static const vtq_fmt_meta_row k_fmt_meta[] = {
    {15U, 2U, VTQ_TRELLIS_FRAC_GOSSET84, 16U, 1U, VTQ_TRELLIS_U_LSB_ONLY,       816U},
    {17U, 2U, VTQ_TRELLIS_FRAC_D4,       16U, 1U, VTQ_TRELLIS_U_LSB_ONLY,       944U},
    {20U, 2U, VTQ_TRELLIS_FRAC_PLAIN,    16U, 1U, VTQ_TRELLIS_U_EO1,           1072U},
    {22U, 3U, VTQ_TRELLIS_FRAC_D4_EQ,    16U, 1U, VTQ_TRELLIS_U_GENERAL_EO_LSB, 1200U},
    {25U, 3U, VTQ_TRELLIS_FRAC_GOSSET84, 16U, 1U, VTQ_TRELLIS_U_GENERAL_EO_LSB, 1328U},
    {24U, 3U, VTQ_TRELLIS_FRAC_GOSSET84, 16U, 2U, VTQ_TRELLIS_U_GENERAL_EO_LSB, 1360U},
    {26U, 3U, VTQ_TRELLIS_FRAC_D4,       16U, 1U, VTQ_TRELLIS_U_GENERAL_EO_LSB, 1456U},
    {27U, 3U, VTQ_TRELLIS_FRAC_D4,       16U, 2U, VTQ_TRELLIS_U_GENERAL_EO_LSB, 1488U},
    {30U, 3U, VTQ_TRELLIS_FRAC_PLAIN,     8U, 2U, VTQ_TRELLIS_U_GENERAL_EO_LSB, 1616U},
    {31U, 3U, VTQ_TRELLIS_FRAC_PLAIN,    16U, 2U, VTQ_TRELLIS_U_GENERAL_EO_LSB, 1616U},
    {32U, 4U, VTQ_TRELLIS_FRAC_D4_EQ,    16U, 2U, VTQ_TRELLIS_U_GENERAL_EO_LSB, 1744U},
    {35U, 4U, VTQ_TRELLIS_FRAC_GOSSET84, 16U, 2U, VTQ_TRELLIS_U_GENERAL_EO_LSB, 1872U},
    {37U, 4U, VTQ_TRELLIS_FRAC_D4,       16U, 2U, VTQ_TRELLIS_U_GENERAL_EO_LSB, 2000U},
    {40U, 4U, VTQ_TRELLIS_FRAC_PLAIN,    16U, 3U, VTQ_TRELLIS_U_EO_U2,         2160U},
    {42U, 5U, VTQ_TRELLIS_FRAC_D4_EQ,    16U, 2U, VTQ_TRELLIS_U_GENERAL_EO_LSB, 2256U},
    {45U, 5U, VTQ_TRELLIS_FRAC_GOSSET84, 16U, 2U, VTQ_TRELLIS_U_GENERAL_EO_LSB, 2384U},
    {47U, 5U, VTQ_TRELLIS_FRAC_D4,       16U, 2U, VTQ_TRELLIS_U_GENERAL_EO_LSB, 2512U},
    {50U, 5U, VTQ_TRELLIS_FRAC_PLAIN,     4U, 3U, VTQ_TRELLIS_U_EO_U2_EO,      2672U},
    {51U, 5U, VTQ_TRELLIS_FRAC_PLAIN,    16U, 3U, VTQ_TRELLIS_U_EO_U2_EO,      2672U},
    {55U, 6U, VTQ_TRELLIS_FRAC_GOSSET84, 16U, 3U, VTQ_TRELLIS_U_GENERAL_EO_LSB, 2928U},
    {57U, 6U, VTQ_TRELLIS_FRAC_D4,       16U, 3U, VTQ_TRELLIS_U_GENERAL_EO_LSB, 3056U},
    {60U, 6U, VTQ_TRELLIS_FRAC_PLAIN,    16U, 3U, VTQ_TRELLIS_U_EO_U4,         3184U},
};

static const vtq_fmt_meta_row *find_fmt_meta(uint32_t fmt_code) {
    for (size_t i = 0U; i < sizeof(k_fmt_meta) / sizeof(k_fmt_meta[0]); ++i) {
        if ((uint32_t)k_fmt_meta[i].fmt_code == fmt_code) {
            return &k_fmt_meta[i];
        }
    }
    return nullptr;
}

static velri_rc read_i32_array(velri_json_reader *r, int32_t *out, uint32_t max_len,
                               uint32_t *out_len, char *err_msg, size_t err_cap,
                               const char *field_name) {
    velri_json_iter ait;
    if (velri_json_begin_array(r, &ait) != VELRI_OK) {
        velri_vtq_set_errf(err_msg, err_cap, "vtq: %s: %s", field_name, r->err_msg);
        return VELRI_RC_ERR_INVALID;
    }
    uint32_t n = 0U;
    bool more = false;
    velri_status st;
    while ((st = velri_json_next_elem(r, &ait, &more)) == VELRI_OK && more) {
        int64_t v = 0;
        if (velri_json_read_i64(r, &v) != VELRI_OK || v < INT32_MIN || v > INT32_MAX) {
            velri_vtq_set_errf(err_msg, err_cap, "vtq: %s: invalid integer element", field_name);
            return VELRI_RC_ERR_INVALID;
        }
        if (n >= max_len) {
            velri_vtq_set_errf(err_msg, err_cap, "vtq: %s: array exceeds max length %u",
                               field_name, max_len);
            return VELRI_RC_ERR_INVALID;
        }
        out[n++] = (int32_t)v;
    }
    if (st != VELRI_OK) {
        velri_vtq_set_errf(err_msg, err_cap, "vtq: %s: %s", field_name, r->err_msg);
        return VELRI_RC_ERR_INVALID;
    }
    *out_len = n;
    return VELRI_RC_OK;
}

typedef struct {
    char type_str[24];
    int32_t qmax;
    int32_t tab_div;
    int32_t tab_s8[32];
    uint32_t tab_s8_len;
    int32_t tab_u8[64];
    uint32_t tab_u8_len;
    int32_t ta_u8[32];
    uint32_t ta_u8_len;
    int32_t tb_u8[32];
    uint32_t tb_u8_len;
} vtq_hw_cb_parsed;

static velri_rc parse_hw_codebook(velri_json_reader *r, vtq_hw_cb_parsed *out, char *err_msg,
                                  size_t err_cap) {
    memset(out, 0, sizeof(*out));
    out->qmax = 127;
    out->tab_div = 64;

    velri_json_iter it;
    if (velri_json_begin_object(r, &it) != VELRI_OK) {
        velri_vtq_set_errf(err_msg, err_cap, "vtq: hw_codebook: %s", r->err_msg);
        return VELRI_RC_ERR_INVALID;
    }
    bool more = false;
    velri_json_str k;
    velri_status st;
    while ((st = velri_json_next_member(r, &it, &k, &more)) == VELRI_OK && more) {
        if (velri_json_str_eq(k, "type")) {
            size_t tlen = 0U;
            if (velri_json_read_string_buf(r, out->type_str, sizeof(out->type_str), &tlen) !=
                VELRI_OK) {
                velri_vtq_set_errf(err_msg, err_cap, "vtq: invalid hw_codebook.type");
                return VELRI_RC_ERR_INVALID;
            }
        } else if (velri_json_str_eq(k, "qmax")) {
            int64_t v = 0;
            if (velri_json_read_i64(r, &v) != VELRI_OK || v <= 0 || v > 255) {
                velri_vtq_set_errf(err_msg, err_cap, "vtq: invalid hw_codebook.qmax");
                return VELRI_RC_ERR_INVALID;
            }
            out->qmax = (int32_t)v;
        } else if (velri_json_str_eq(k, "tab_div")) {
            int64_t v = 0;
            if (velri_json_read_i64(r, &v) != VELRI_OK || v <= 0 || v > 65536) {
                velri_vtq_set_errf(err_msg, err_cap, "vtq: invalid hw_codebook.tab_div");
                return VELRI_RC_ERR_INVALID;
            }
            out->tab_div = (int32_t)v;
        } else if (velri_json_str_eq(k, "tab_s8")) {
            velri_rc rc =
                read_i32_array(r, out->tab_s8, 32U, &out->tab_s8_len, err_msg, err_cap, "tab_s8");
            if (rc != VELRI_RC_OK) return rc;
        } else if (velri_json_str_eq(k, "tab_u8")) {
            velri_rc rc =
                read_i32_array(r, out->tab_u8, 64U, &out->tab_u8_len, err_msg, err_cap, "tab_u8");
            if (rc != VELRI_RC_OK) return rc;
        } else if (velri_json_str_eq(k, "TA_u8")) {
            velri_rc rc =
                read_i32_array(r, out->ta_u8, 32U, &out->ta_u8_len, err_msg, err_cap, "TA_u8");
            if (rc != VELRI_RC_OK) return rc;
        } else if (velri_json_str_eq(k, "TB_u8")) {
            velri_rc rc =
                read_i32_array(r, out->tb_u8, 32U, &out->tb_u8_len, err_msg, err_cap, "TB_u8");
            if (rc != VELRI_RC_OK) return rc;
        } else if (velri_json_skip(r) != VELRI_OK) {
            velri_vtq_set_errf(err_msg, err_cap, "vtq: hw_codebook: %s", r->err_msg);
            return VELRI_RC_ERR_INVALID;
        }
    }
    return (st == VELRI_OK) ? VELRI_RC_OK : VELRI_RC_ERR_INVALID;
}

static velri_rc build_codec_entry(uint32_t fmt_code, const vtq_hw_cb_parsed *hw,
                                  const int32_t *gain_raw, uint32_t gain_len,
                                  vtq_trellis_codec_entry *out, char *err_msg, size_t err_cap) {
    const vtq_fmt_meta_row *meta = find_fmt_meta(fmt_code);
    if (!meta) {
        velri_vtq_set_errf(err_msg, err_cap, "vtq: unsupported fmt_code %u", fmt_code);
        return VELRI_RC_ERR_UNSUPPORTED;
    }
    uint32_t n_gains = 1U << meta->h_bits;
    if (gain_len != n_gains) {
        velri_vtq_set_errf(err_msg, err_cap,
                           "vtq: fmt_code %u requires exactly %u gains, got %u", fmt_code, n_gains,
                           gain_len);
        return VELRI_RC_ERR_INVALID;
    }

    memset(out, 0, sizeof(*out));
    out->k_bits = meta->k_base;
    out->frac_kind = meta->frac_kind;
    out->nl = meta->nl;
    out->h_bits = meta->h_bits;
    out->u_layout = meta->u_layout;
    out->st_bytes = meta->st_bytes;
    out->hdr_offset = (uint16_t)(meta->st_bytes - 16U - (uint32_t)meta->h_bits * 32U);
    out->tab_unit = 1.0f / (float)hw->tab_div;
    out->gain_unit = 1.0f / 64.0f;
    out->usb_unit = 1.0f / 128.0f;

    for (uint32_t g = 0U; g < n_gains; ++g) {
        int32_t gv = gain_raw[g];
        if (gv < 1 || gv > 255) {
            velri_vtq_set_errf(err_msg, err_cap, "vtq: gain_u8[%u]=%d out of [1,255] range", g, gv);
            return VELRI_RC_ERR_INVALID;
        }
        out->gain_u8[g] = (uint8_t)gv;
        out->gain_f32[g] = (float)out->gain_u8[g] * out->gain_unit;
    }

    const uint32_t u_cnt = 1U << (meta->k_base - 1U);
    const uint32_t nl = meta->nl;

    if (strcmp(hw->type_str, "s8_32") == 0) {
        if ((fmt_code != 15U && fmt_code != 17U) || hw->tab_s8_len != 32U) {
            velri_vtq_set_errf(err_msg, err_cap, "vtq: invalid s8_32 codebook for fmt_code %u",
                               fmt_code);
            return VELRI_RC_ERR_INVALID;
        }
        out->cb_kind = VTQ_TRELLIS_CB_S8_32;
        for (uint32_t i = 0U; i < 32U; ++i) {
            int32_t v = hw->tab_s8[i];
            if (v < -128 || v > 127) {
                velri_vtq_set_errf(err_msg, err_cap, "vtq: tab_s8 out of int8 range");
                return VELRI_RC_ERR_INVALID;
            }
            out->hw_ta[i] = (uint8_t)(int8_t)v;
        }
        for (uint32_t lb = 0U; lb < 16U; ++lb) {
            for (uint32_t u = 0U; u < 2U; ++u) {
                out->signed_lut[lb * 2U + u] = (int8_t)out->hw_ta[(u << 4U) | lb];
            }
        }
        return vtq_trellis_codec_valid(out) ? VELRI_RC_OK : VELRI_RC_ERR_INVALID;
    }

    if (hw->qmax > 127) {
        velri_vtq_set_errf(err_msg, err_cap, "vtq: hw_codebook.qmax=%d exceeds 127", hw->qmax);
        return VELRI_RC_ERR_UNSUPPORTED;
    }

    const uint32_t m_mag = nl * (u_cnt / 2U);
    uint8_t canon[256];
    memset(canon, 0, sizeof(canon));

    if (strcmp(hw->type_str, "u8") == 0) {
        if (m_mag == 0U || m_mag > 32U || hw->tab_u8_len != m_mag) {
            velri_vtq_set_errf(err_msg, err_cap, "vtq: invalid u8 codebook for fmt_code %u",
                               fmt_code);
            return VELRI_RC_ERR_INVALID;
        }
        out->cb_kind = VTQ_TRELLIS_CB_U8;
        for (uint32_t i = 0U; i < m_mag; ++i) {
            int32_t v = hw->tab_u8[i];
            if (v < 0 || v > 127) {
                velri_vtq_set_errf(err_msg, err_cap, "vtq: tab_u8 out of [0,127] range");
                return VELRI_RC_ERR_INVALID;
            }
            canon[i] = (uint8_t)v;
            out->hw_ta[i] = (uint8_t)v;
        }
    } else if (strcmp(hw->type_str, "at2_16_16") == 0) {
        if (meta->k_base != 4U || nl != 16U || hw->ta_u8_len != 16U || hw->tb_u8_len != 16U) {
            velri_vtq_set_errf(err_msg, err_cap, "vtq: invalid at2_16_16 codebook for fmt_code %u",
                               fmt_code);
            return VELRI_RC_ERR_INVALID;
        }
        out->cb_kind = VTQ_TRELLIS_CB_AT2_16_16;
        for (uint32_t i = 0U; i < 16U; ++i) {
            if (hw->ta_u8[i] < 0 || hw->ta_u8[i] > 255 || hw->tb_u8[i] < 0 || hw->tb_u8[i] > 255) {
                velri_vtq_set_errf(err_msg, err_cap, "vtq: at2_16_16 entry out of uint8 range");
                return VELRI_RC_ERR_INVALID;
            }
            out->hw_ta[i] = (uint8_t)hw->ta_u8[i];
            out->hw_tb[i] = (uint8_t)hw->tb_u8[i];
        }
        for (uint32_t um = 0U; um < 4U; ++um) {
            for (uint32_t lb = 0U; lb < 16U; ++lb) {
                uint32_t ia = um | ((lb & 3U) << 2U);
                uint32_t ib = um | ((lb >> 2U) << 2U);
                int32_t sum = (int32_t)out->hw_ta[ia] + (int32_t)out->hw_tb[ib];
                if (sum > hw->qmax) sum = hw->qmax;
                canon[(um * 16U) | lb] = (uint8_t)sum;
            }
        }
    } else if (strcmp(hw->type_str, "at2z_32_32") == 0) {
        if ((meta->k_base != 5U && meta->k_base != 6U) || nl != 16U ||
            hw->ta_u8_len != 32U || hw->tb_u8_len != 32U) {
            velri_vtq_set_errf(err_msg, err_cap, "vtq: invalid at2z_32_32 codebook for fmt_code %u",
                               fmt_code);
            return VELRI_RC_ERR_INVALID;
        }
        out->cb_kind = VTQ_TRELLIS_CB_AT2Z_32_32;
        for (uint32_t i = 0U; i < 32U; ++i) {
            if (hw->ta_u8[i] < 0 || hw->ta_u8[i] > 255 || hw->tb_u8[i] < 0 || hw->tb_u8[i] > 255) {
                velri_vtq_set_errf(err_msg, err_cap, "vtq: at2z_32_32 entry out of uint8 range");
                return VELRI_RC_ERR_INVALID;
            }
            out->hw_ta[i] = (uint8_t)hw->ta_u8[i];
            out->hw_tb[i] = (uint8_t)hw->tb_u8[i];
        }
        uint32_t u_mag_cnt = 1U << (meta->k_base - 2U);
        for (uint32_t um = 0U; um < u_mag_cnt; ++um) {
            for (uint32_t lb = 0U; lb < 16U; ++lb) {
                uint32_t ia = (meta->k_base == 5U) ? (um | ((lb & 3U) << 3U))
                                                   : (um | ((lb & 1U) << 4U));
                uint32_t ib = (meta->k_base == 5U) ? (um | ((lb >> 2U) << 3U))
                                                   : ((um >> 2U) | ((lb >> 1U) << 2U));
                int32_t sum = (int32_t)out->hw_ta[ia] + (int32_t)out->hw_tb[ib];
                if (sum > hw->qmax) sum = hw->qmax;
                canon[(um * 16U) | lb] = (uint8_t)sum;
            }
        }
    } else {
        velri_vtq_set_errf(err_msg, err_cap, "vtq: unsupported hw_codebook.type '%s'",
                           hw->type_str);
        return VELRI_RC_ERR_UNSUPPORTED;
    }

    /* Antipodal LUT reconstruction matching `reconstruct_lut_from_hw_vtq` (exact int8 [-127..127]). */
    const uint32_t u_mag_mask = (1U << (meta->k_base - 2U)) - 1U;
    for (uint32_t lb = 0U; lb < nl; ++lb) {
        for (uint32_t u = 0U; u < u_cnt; ++u) {
            uint32_t neg = (u >> (meta->k_base - 2U)) & 1U;
            uint32_t u_mag = u & u_mag_mask;
            uint32_t idx = ((u_mag * nl) | lb) ^ (neg ? (m_mag - 1U) : 0U);
            int32_t mag = (int32_t)canon[idx];
            out->signed_lut[lb * u_cnt + u] = (int8_t)(neg ? -mag : mag);
        }
    }

    return vtq_trellis_codec_valid(out) ? VELRI_RC_OK : VELRI_RC_ERR_INVALID;
}

static velri_rc parse_formats_array(velri_json_reader *r, struct velri_format_reader *rd,
                                    char *err_msg, size_t err_cap) {
    velri_json_iter ait;
    if (velri_json_begin_array(r, &ait) != VELRI_OK) {
        velri_vtq_set_errf(err_msg, err_cap, "vtq: quantization.formats: %s", r->err_msg);
        return VELRI_RC_ERR_INVALID;
    }

    vtq_trellis_codec_entry *entries = (vtq_trellis_codec_entry *)calloc(
        VTQ_TRELLIS_MAX_CODECS, sizeof(vtq_trellis_codec_entry));
    if (!entries) {
        velri_vtq_set_errf(err_msg, err_cap, "vtq: out of memory allocating codec table");
        return VELRI_RC_ERR_NOMEM;
    }

    uint32_t count = 0U;
    bool more = false;
    velri_status st;
    while ((st = velri_json_next_elem(r, &ait, &more)) == VELRI_OK && more) {
        if (count >= VTQ_TRELLIS_MAX_CODECS) {
            free(entries);
            velri_vtq_set_errf(err_msg, err_cap, "vtq: quantization.formats exceeds %u entries",
                               (unsigned)VTQ_TRELLIS_MAX_CODECS);
            return VELRI_RC_ERR_UNSUPPORTED;
        }
        velri_json_iter oit;
        if (velri_json_begin_object(r, &oit) != VELRI_OK) {
            free(entries);
            velri_vtq_set_errf(err_msg, err_cap, "vtq: format entry: %s", r->err_msg);
            return VELRI_RC_ERR_INVALID;
        }
        uint32_t fmt_code = 0U;
        bool has_fc = false;
        bool has_hw = false;
        vtq_hw_cb_parsed hw;
        int32_t gain_raw[8] = {0};
        uint32_t gain_len = 0U;
        bool omore = false;
        velri_json_str k;
        while ((st = velri_json_next_member(r, &oit, &k, &omore)) == VELRI_OK && omore) {
            if (velri_json_str_eq(k, "fmt_code")) {
                uint64_t fc = 0U;
                if (velri_json_read_u64(r, &fc) != VELRI_OK || fc > UINT32_MAX) {
                    free(entries);
                    velri_vtq_set_errf(err_msg, err_cap, "vtq: invalid fmt_code");
                    return VELRI_RC_ERR_INVALID;
                }
                fmt_code = (uint32_t)fc;
                has_fc = true;
            } else if (velri_json_str_eq(k, "hw_codebook")) {
                velri_rc rc = parse_hw_codebook(r, &hw, err_msg, err_cap);
                if (rc != VELRI_RC_OK) {
                    free(entries);
                    return rc;
                }
                has_hw = true;
            } else if (velri_json_str_eq(k, "gain_u8") || velri_json_str_eq(k, "gain_i")) {
                velri_rc rc =
                    read_i32_array(r, gain_raw, 8U, &gain_len, err_msg, err_cap, "gain_u8");
                if (rc != VELRI_RC_OK) {
                    free(entries);
                    return rc;
                }
            } else if (velri_json_skip(r) != VELRI_OK) {
                free(entries);
                velri_vtq_set_errf(err_msg, err_cap, "vtq: format entry: %s", r->err_msg);
                return VELRI_RC_ERR_INVALID;
            }
        }
        if (st != VELRI_OK || !has_fc || !has_hw || gain_len == 0U) {
            free(entries);
            velri_vtq_set_errf(err_msg, err_cap, "vtq: incomplete format entry %u", count);
            return VELRI_RC_ERR_INVALID;
        }
        velri_rc rc = build_codec_entry(fmt_code, &hw, gain_raw, gain_len, &entries[count],
                                        err_msg, err_cap);
        if (rc != VELRI_RC_OK) {
            free(entries);
            return rc;
        }
        count++;
    }
    if (st != VELRI_OK) {
        free(entries);
        velri_vtq_set_errf(err_msg, err_cap, "vtq: quantization.formats: %s", r->err_msg);
        return VELRI_RC_ERR_INVALID;
    }
    if (rd->codecs != nullptr) {
        bool match = (count == rd->num_codecs) &&
                     (memcmp(entries, rd->codecs,
                             (size_t)count * sizeof(vtq_trellis_codec_entry)) == 0);
        free(entries);
        if (!match) {
            velri_vtq_set_errf(err_msg, err_cap,
                               "vtq: quantization.formats mismatch across shards");
            return VELRI_RC_ERR_INVALID;
        }
        return VELRI_RC_OK;
    }
    if (count == 0U) {
        free(entries);
        return VELRI_RC_OK;
    }
    rd->codecs = entries;
    rd->num_codecs = count;
    rd->meta.has_quantized_weights = true;
    return VELRI_RC_OK;
}

velri_rc velri_vtq_parse_quantization(velri_json_reader *r, struct velri_format_reader *rd,
                                      char *err_msg, size_t err_cap) {
    velri_json_iter it;
    if (velri_json_begin_object(r, &it) != VELRI_OK) {
        velri_vtq_set_errf(err_msg, err_cap, "vtq: quantization: %s", r->err_msg);
        return VELRI_RC_ERR_INVALID;
    }
    bool more = false;
    velri_json_str k;
    velri_status st;
    while ((st = velri_json_next_member(r, &it, &k, &more)) == VELRI_OK && more) {
        if (velri_json_str_eq(k, "quant_method")) {
            if (velri_json_peek(r) == VELRI_JSON_STRING) {
                char qm[32];
                size_t qlen = 0U;
                velri_status qst = velri_json_read_string_buf(r, qm, sizeof(qm), &qlen);
                if (qst != VELRI_OK) {
                    velri_vtq_set_errf(err_msg, err_cap, "vtq: invalid quant_method string");
                    return VELRI_RC_ERR_INVALID;
                }
                if (strcmp(qm, "vtq") == 0) {
                    rd->meta.has_quantized_weights = true;
                }
            } else if (velri_json_skip(r) != VELRI_OK) {
                velri_vtq_set_errf(err_msg, err_cap, "vtq: quant_method: %s", r->err_msg);
                return VELRI_RC_ERR_INVALID;
            }
        } else if (velri_json_str_eq(k, "formats")) {
            if (velri_json_peek(r) == VELRI_JSON_ARRAY) {
                velri_rc rc = parse_formats_array(r, rd, err_msg, err_cap);
                if (rc != VELRI_RC_OK) return rc;
            } else if (velri_json_skip(r) != VELRI_OK) {
                return VELRI_RC_ERR_INVALID;
            }
        } else if (velri_json_skip(r) != VELRI_OK) {
            velri_vtq_set_errf(err_msg, err_cap, "vtq: quantization: %s", r->err_msg);
            return VELRI_RC_ERR_INVALID;
        }
    }
    return (st == VELRI_OK) ? VELRI_RC_OK : VELRI_RC_ERR_INVALID;
}

static bool map_raw_to_vl_dtype(velri_format_raw_dtype raw, velri_dtype *out) {
    if (raw == VELRI_FMT_DTYPE_F32) {
        *out = VELRI_DTYPE_F32;
        return true;
    }
    if (raw == VELRI_FMT_DTYPE_F16) {
        *out = VELRI_DTYPE_F16;
        return true;
    }
    return false;
}

bool velri_vtq_query_trellis_weight(const velri_format_reader *reader,
                                    const char *logical_weight_name,
                                    vtq_trellis_weight_info *out_info) {
    if (!reader || !logical_weight_name || !out_info || reader->num_codecs == 0U) {
        return false;
    }
    size_t wlen = strlen(logical_weight_name);
    size_t base_len = wlen;
    if (velri_vtq_has_suffix(logical_weight_name, ".weight")) {
        base_len = wlen - 7U;
    }
    if (base_len == 0U || base_len > (size_t)INT_MAX) {
        return false;
    }

    char data_name[VELRI_MANIFEST_NAME_MAX];
    char slices_name[VELRI_MANIFEST_NAME_MAX];
    char d_row_name[VELRI_MANIFEST_NAME_MAX];
    char suh_name[VELRI_MANIFEST_NAME_MAX];
    int n0 = snprintf(data_name, sizeof(data_name), "%.*s.vtq.data", (int)base_len,
                      logical_weight_name);
    int n1 = snprintf(slices_name, sizeof(slices_name), "%.*s.vtq.slices", (int)base_len,
                      logical_weight_name);
    int n2 = snprintf(d_row_name, sizeof(d_row_name), "%.*s.vtq.d_row", (int)base_len,
                      logical_weight_name);
    int n3 = snprintf(suh_name, sizeof(suh_name), "%.*s.vtq.suh", (int)base_len,
                      logical_weight_name);
    if (n0 < 0 || (size_t)n0 >= sizeof(data_name) || n1 < 0 || (size_t)n1 >= sizeof(slices_name) ||
        n2 < 0 || (size_t)n2 >= sizeof(d_row_name) || n3 < 0 || (size_t)n3 >= sizeof(suh_name)) {
        return false;
    }

    velri_format_tensor_desc td_data, td_slices, td_drow, td_suh;
    const void *slices_ptr = nullptr;
    if (velri_vtq_find_tensor(reader, data_name, &td_data, nullptr) != VELRI_RC_OK ||
        velri_vtq_find_tensor(reader, slices_name, &td_slices, &slices_ptr) != VELRI_RC_OK ||
        velri_vtq_find_tensor(reader, d_row_name, &td_drow, nullptr) != VELRI_RC_OK) {
        return false;
    }
    if (td_data.rank != 1U || td_data.raw_dtype != VELRI_FMT_DTYPE_U8 || td_data.byte_size == 0U ||
        td_slices.rank != 2U || td_slices.raw_dtype != VELRI_FMT_DTYPE_I32 ||
        td_slices.dims[0] == 0U || td_slices.dims[0] > UINT32_MAX ||
        (td_slices.dims[1] != 5U && td_slices.dims[1] != 7U) ||
        td_drow.rank != 1U || td_drow.dims[0] == 0U || td_drow.dims[0] > UINT32_MAX) {
        return false;
    }
    velri_dtype dr_dtype = VELRI_DTYPE_F32;
    if (!map_raw_to_vl_dtype(td_drow.raw_dtype, &dr_dtype)) {
        return false;
    }

    bool has_suh = (velri_vtq_find_tensor(reader, suh_name, &td_suh, nullptr) == VELRI_RC_OK);
    velri_dtype suh_dtype = VELRI_DTYPE_F16;
    uint32_t padded_k = 0U;
    if (has_suh) {
        if (td_suh.rank != 1U || td_suh.dims[0] == 0U || td_suh.dims[0] > UINT32_MAX ||
            !map_raw_to_vl_dtype(td_suh.raw_dtype, &suh_dtype)) {
            return false;
        }
        padded_k = (uint32_t)td_suh.dims[0];
    }

    const int32_t *sl = (const int32_t *)slices_ptr;
    const uint32_t num_slices = (uint32_t)td_slices.dims[0];
    const uint32_t slice_cols = (uint32_t)td_slices.dims[1];
    const uint32_t padded_m = (uint32_t)td_drow.dims[0];
    int32_t rot_block = sl[4];
    for (uint32_t s = 1U; s < num_slices; ++s) {
        if (sl[(size_t)s * slice_cols + 4U] != rot_block) {
            return false;
        }
    }

    vtq_rot_kind rot_kind = VTQ_ROT_NONE;
    uint32_t rot_block_size = 0U;
    if (rot_block == 0) {
        rot_kind = VTQ_ROT_NONE;
    } else if (rot_block == -1 || rot_block == -2) {
        rot_kind = VTQ_ROT_INNER_DCT;
    } else if (rot_block > 0) {
        rot_kind = VTQ_ROT_BLOCK_FWHT;
        rot_block_size = (uint32_t)rot_block;
    } else {
        return false;
    }

    if (!has_suh) {
        /* Deriving padded_k without suh is only permitted when unrotated (rot_block == 0). */
        if (rot_block != 0) {
            return false;
        }
        int32_t r0 = sl[0], r1 = sl[1], fi = sl[2], off0 = sl[3];
        if (r0 != 0 || r1 <= r0 || (uint32_t)r1 > padded_m || fi < 0 ||
            (uint32_t)fi >= reader->num_codecs || off0 < 0 ||
            (size_t)off0 >= td_data.byte_size) {
            return false;
        }
        uint32_t nbg = ((uint32_t)(r1 - r0) + VTQ_TRELLIS_SUPER_ROWS - 1U) /
                       VTQ_TRELLIS_SUPER_ROWS;
        uint32_t st_b = reader->codecs[fi].st_bytes;
        size_t s0_bytes = 0U;
        if (num_slices > 1U) {
            int32_t off1 = sl[slice_cols + 3U];
            if (off1 <= off0 || (size_t)off1 > td_data.byte_size) {
                return false;
            }
            s0_bytes = (size_t)(off1 - off0);
        } else {
            s0_bytes = td_data.byte_size - (size_t)off0;
        }
        size_t denom = (size_t)nbg * (size_t)st_b;
        if (denom == 0U || (s0_bytes % denom) != 0U) {
            return false;
        }
        size_t nsb = s0_bytes / denom;
        if (nsb == 0U || nsb > (size_t)UINT32_MAX / VTQ_TRELLIS_TILE_COLS) {
            return false;
        }
        padded_k = (uint32_t)(nsb * VTQ_TRELLIS_TILE_COLS);
    }
    if (padded_k < VTQ_TRELLIS_TILE_COLS || (padded_k % VTQ_TRELLIS_TILE_COLS) != 0U) {
        return false;
    }

    uint32_t orig_m_check = padded_m;
    uint32_t orig_m_explicit = 0U;
    uint32_t orig_k_explicit = 0U;
    if (slice_cols == 7U) {
        int32_t om0 = sl[5], ok0 = sl[6];
        if (om0 <= 0 || (uint32_t)om0 > padded_m || ok0 <= 0 || (uint32_t)ok0 > padded_k) {
            return false;
        }
        for (uint32_t s = 1U; s < num_slices; ++s) {
            if (sl[(size_t)s * slice_cols + 5U] != om0 ||
                sl[(size_t)s * slice_cols + 6U] != ok0) {
                return false;
            }
        }
        orig_m_check = (uint32_t)om0;
        orig_m_explicit = (uint32_t)om0;
        orig_k_explicit = (uint32_t)ok0;
    }

    if (!vtq_trellis_slices_valid(sl, num_slices, slice_cols, orig_m_check, padded_m, padded_k,
                                  td_data.byte_size, reader->codecs, reader->num_codecs,
                                  nullptr)) {
        return false;
    }

    memset(out_info, 0, sizeof(*out_info));
    out_info->rot_kind = rot_kind;
    out_info->rot_block_size = rot_block_size;
    out_info->orig_m = orig_m_explicit;
    out_info->orig_k = orig_k_explicit;
    out_info->padded_m = padded_m;
    out_info->padded_k = padded_k;
    out_info->suh_dtype = suh_dtype;
    out_info->has_suh = has_suh;
    if (has_suh) {
        snprintf(out_info->suh_name, sizeof(out_info->suh_name), "%s", suh_name);
    }
    out_info->data_bytes = td_data.byte_size;
    out_info->num_slices = num_slices;
    out_info->slice_cols = slice_cols;
    out_info->num_codecs = reader->num_codecs;
    out_info->d_row_dtype = dr_dtype;
    snprintf(out_info->data_name, sizeof(out_info->data_name), "%s", data_name);
    snprintf(out_info->slices_name, sizeof(out_info->slices_name), "%s", slices_name);
    snprintf(out_info->d_row_name, sizeof(out_info->d_row_name), "%s", d_row_name);
    snprintf(out_info->codecs_name, sizeof(out_info->codecs_name), "%s",
             VELRI_VTQ_CODECS_TENSOR_NAME);
    return true;
}

velri_rc velri_vtq_read_quant_codecs(const velri_format_reader *reader, const char **out_name,
                                     const void **out_data, size_t *out_bytes) {
    if (!reader || !out_name || !out_data || !out_bytes) {
        return VELRI_RC_ERR_INVALID;
    }
    if (!reader->codecs || reader->num_codecs == 0U) {
        return VELRI_RC_ERR_NOT_FOUND;
    }
    *out_name = VELRI_VTQ_CODECS_TENSOR_NAME;
    *out_data = reader->codecs;
    *out_bytes = (size_t)reader->num_codecs * sizeof(vtq_trellis_codec_entry);
    return VELRI_RC_OK;
}
