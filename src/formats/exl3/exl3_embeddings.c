#include "formats/exl3/exl3_internal.h"
#include <velri_lib/platform.h>

#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if (defined(__clang__) || defined(__GNUC__)) && defined(__x86_64__) && !defined(_MSC_VER)
#include <immintrin.h>
#define EXL3_HAVE_X86_AVX2_DISPATCH 1
#else
#define EXL3_HAVE_X86_AVX2_DISPATCH 0
#endif

/* EXL3 sidecar metadata, row addressing and embedding codecs. */
static inline uint64_t read_u64_le(const uint8_t *p) {
    return (uint64_t)p[0] | ((uint64_t)p[1] << 8U) | ((uint64_t)p[2] << 16U) |
           ((uint64_t)p[3] << 24U) | ((uint64_t)p[4] << 32U) | ((uint64_t)p[5] << 40U) |
           ((uint64_t)p[6] << 48U) | ((uint64_t)p[7] << 56U);
}

static inline float exl3_decode_mul1_state_f32(uint32_t state16) {
    uint32_t p = (state16 & 0xFFFFU) * EXL3_MUL1_MULT;
    uint32_t bsum = (p & 0xFFU) + ((p >> 8U) & 0xFFU) + ((p >> 16U) & 0xFFU) + (p >> 24U);
    return (float)bsum * EXL3_MUL1_K_INV_F32 + EXL3_MUL1_UBIAS_F32;
}

static void strip_lang_prefix(const char *src, char *dst, size_t cap) {
    static const char k_pfx[] = "model.language_model.";
    const size_t plen = sizeof(k_pfx) - 1U;
    if (strncmp(src, k_pfx, plen) == 0) {
        snprintf(dst, cap, "model.%s", src + plen);
    } else {
        snprintf(dst, cap, "%s", src);
    }
}

static bool parse_u64_str(const char *s, uint64_t *out) {
    if (!s || s[0] < '0' || s[0] > '9') {
        return false;
    }
    char *end = nullptr;
    unsigned long long v = strtoull(s, &end, 10);
    if (!end || *end != '\0') {
        return false;
    }
    *out = (uint64_t)v;
    return true;
}

typedef struct {
    uint64_t off0;
    uint64_t off1;
    uint64_t shape[4];
    uint32_t rank;
    bool found;
} ngram_tensor_loc;

static bool valid_payload(const ngram_tensor_loc *loc, uint64_t payload, size_t width) {
    if (loc->off1 > payload) return false;
    uint64_t bytes = width;
    for (uint32_t i = 0; i < loc->rank; ++i) {
        if (!loc->shape[i] || loc->shape[i] > payload / bytes) return false;
        bytes *= loc->shape[i];
    }
    return bytes == loc->off1 - loc->off0;
}

static bool parse_st_entry(velri_json_reader *jr, ngram_tensor_loc *out) {
    memset(out, 0, sizeof(*out));
    velri_json_iter it;
    if (velri_json_begin_object(jr, &it) != VELRI_RC_OK) {
        return false;
    }
    bool has_shape = false;
    bool has_offs = false;
    velri_json_str k;
    bool more = false;
    while (velri_json_next_member(jr, &it, &k, &more) == VELRI_RC_OK && more) {
        if (velri_json_str_eq(k, "shape")) {
            velri_json_iter ait;
            if (velri_json_begin_array(jr, &ait) != VELRI_RC_OK) {
                return false;
            }
            uint32_t r = 0U;
            bool amore = false;
            while (velri_json_next_elem(jr, &ait, &amore) == VELRI_RC_OK && amore) {
                uint64_t d = 0ULL;
                if (r >= 4U || velri_json_read_u64(jr, &d) != VELRI_RC_OK) {
                    return false;
                }
                out->shape[r++] = d;
            }
            if (amore) {
                return false;
            }
            out->rank = r;
            has_shape = true;
        } else if (velri_json_str_eq(k, "data_offsets")) {
            velri_json_iter ait;
            if (velri_json_begin_array(jr, &ait) != VELRI_RC_OK) {
                return false;
            }
            uint64_t vals[2] = {0ULL, 0ULL};
            uint32_t idx = 0U;
            bool amore = false;
            while (velri_json_next_elem(jr, &ait, &amore) == VELRI_RC_OK && amore) {
                if (idx >= 2U || velri_json_read_u64(jr, &vals[idx]) != VELRI_RC_OK) {
                    return false;
                }
                idx++;
            }
            if (amore || idx != 2U || vals[1] < vals[0]) {
                return false;
            }
            out->off0 = vals[0];
            out->off1 = vals[1];
            has_offs = true;
        } else {
            if (velri_json_skip(jr) != VELRI_RC_OK) {
                return false;
            }
        }
    }
    if (more || !has_shape || !has_offs) {
        return false;
    }
    out->found = true;
    return true;
}

void exl3_free_ngram_sidecar(velri_format_reader *rd) {
    if (!rd) {
        return;
    }
    free(rd->ngram.file_path);
    free(rd->ngram.shard_offsets);
    free(rd->ngram.shard_row_counts);
    free(rd->ngram.head_bias_f32);
    free(rd->ngram.head_offsets);
    free(rd->ngram.head_vocab_sizes);
    free(rd->ngram.layer_multipliers);
    memset(&rd->ngram, 0, sizeof(rd->ngram));
    rd->has_ngram = false;
}

velri_rc exl3_load_ngram_sidecar(velri_format_reader *rd, const char *dir_path, char *err_msg,
                                 size_t err_cap) {
    if (!rd || !dir_path || dir_path[0] == '\0') {
        return VELRI_RC_OK;
    }
    char path[1024];
    int n = snprintf(path, sizeof(path), "%s/ngram_embedding.safetensors", dir_path);
    if (n <= 0 || (size_t)n >= sizeof(path)) {
        return VELRI_RC_OK;
    }
    velri_sys_file *f = nullptr;
    if (velri_sys_file_open_ro(path, false, &f, nullptr, 0U) != VELRI_SYS_IO_OK || !f) {
        return VELRI_RC_OK; /* Sidecar absent — normal for non-PLE models. */
    }
    const uint64_t fsize = velri_sys_file_size(f);
    if (fsize < 16ULL) {
        velri_sys_file_close(f);
        return VELRI_RC_OK;
    }
    uint8_t hlen_buf[8];
    if (!velri_sys_file_read_exact(f, 0ULL, hlen_buf, 8U)) {
        velri_sys_file_close(f);
        return VELRI_RC_OK;
    }
    const uint64_t hlen = read_u64_le(hlen_buf);
    if (hlen == 0ULL || hlen > 64ULL * 1024ULL * 1024ULL || 8ULL + hlen > fsize) {
        velri_sys_file_close(f);
        return VELRI_RC_OK;
    }
    char *hdr_json = (char *)malloc((size_t)hlen + 1U);
    if (!hdr_json) {
        velri_sys_file_close(f);
        return VELRI_RC_ERR_NOMEM;
    }
    if (!velri_sys_file_read_exact(f, 8ULL, hdr_json, (size_t)hlen)) {
        free(hdr_json);
        velri_sys_file_close(f);
        return VELRI_RC_ERR_IO;
    }
    hdr_json[hlen] = '\0';

    const uint64_t data_base = 8ULL + hlen;
    bool is_ngram_trellis = false;
    bool bad_codebook = false;
    uint64_t k_bits = 0ULL, row_dim = 0ULL, total_rows = 0ULL, shard_rows = 0ULL;

    char raw_prefix[VELRI_FORMAT_TENSOR_NAME_MAX] = {0};
    ngram_tensor_loc loc_bias = {0}, loc_offs = {0}, loc_vsz = {0}, loc_mult = {0}, loc_single = {0};
    uint64_t *shard_offs = nullptr;
    uint64_t *shard_cnts = nullptr;
    uint64_t *shard_cols = nullptr;
    uint32_t shard_cap = 0U;
    uint32_t max_shard_plus1 = 0U;
    velri_rc rc = VELRI_RC_OK;

    velri_json_reader jr;
    velri_json_init(&jr, hdr_json, (size_t)hlen);
    velri_json_iter root_it;
    if (velri_json_begin_object(&jr, &root_it) != VELRI_RC_OK) {
        free(hdr_json);
        velri_sys_file_close(f);
        return VELRI_RC_OK;
    }

    velri_json_str k_str;
    bool root_more = false;
    while (velri_json_next_member(&jr, &root_it, &k_str, &root_more) == VELRI_RC_OK && root_more) {
        if (velri_json_str_eq(k_str, "__metadata__")) {
            velri_json_iter mit;
            if (velri_json_begin_object(&jr, &mit) != VELRI_RC_OK) {
                rc = VELRI_RC_ERR_INVALID;
                break;
            }
            velri_json_str mk;
            bool m_more = false;
            while (velri_json_next_member(&jr, &mit, &mk, &m_more) == VELRI_RC_OK && m_more) {
                char val[64];
                size_t vlen = 0U;
                if (velri_json_peek(&jr) != VELRI_JSON_STRING) {
                    if (velri_json_skip(&jr) != VELRI_RC_OK) {
                        rc = VELRI_RC_ERR_INVALID;
                        break;
                    }
                    continue;
                }
                if (velri_json_read_string_buf(&jr, val, sizeof(val), &vlen) != VELRI_RC_OK) {
                    rc = VELRI_RC_ERR_INVALID;
                    break;
                }
                if (velri_json_str_eq(mk, "format")) {
                    is_ngram_trellis = (strcmp(val, "exl3_ngram_trellis") == 0);
                } else if (velri_json_str_eq(mk, "codebook")) {
                    if (val[0] != '\0' && strcmp(val, "mul1") != 0) {
                        bad_codebook = true;
                    }
                } else if (velri_json_str_eq(mk, "K")) {
                    (void)parse_u64_str(val, &k_bits);
                } else if (velri_json_str_eq(mk, "row_dim")) {
                    (void)parse_u64_str(val, &row_dim);
                } else if (velri_json_str_eq(mk, "rows")) {
                    (void)parse_u64_str(val, &total_rows);
                } else if (velri_json_str_eq(mk, "shard_rows")) {
                    (void)parse_u64_str(val, &shard_rows);
                }
            }
            if (rc != VELRI_RC_OK || m_more) {
                rc = VELRI_RC_ERR_INVALID;
                break;
            }
            continue;
        }

        char key[256];
        size_t klen = 0U;
        if (velri_json_str_decode(k_str, key, sizeof(key), &klen) != VELRI_RC_OK) {
            if (velri_json_skip(&jr) != VELRI_RC_OK) {
                rc = VELRI_RC_ERR_INVALID;
                break;
            }
            continue;
        }
        const char *dot_hb = strstr(key, ".head_bias");
        const char *dot_ho = strstr(key, ".head_offsets");
        const char *dot_hv = strstr(key, ".head_vocab_sizes");
        const char *dot_lm = strstr(key, ".layer_multipliers");
        const char *dot_sh = strstr(key, ".shard_");
        const char *dot_tr = (klen > 8U && strcmp(key + klen - 8U, ".trellis") == 0)
                                 ? (key + klen - 8U)
                                 : nullptr;

        if (dot_hb && dot_hb[10] == '\0') {
            if (!parse_st_entry(&jr, &loc_bias)) {
                rc = VELRI_RC_ERR_INVALID;
                break;
            }
            if (raw_prefix[0] == '\0') {
                size_t plen = (size_t)(dot_hb - key);
                if (plen < sizeof(raw_prefix)) {
                    memcpy(raw_prefix, key, plen);
                    raw_prefix[plen] = '\0';
                }
            }
        } else if (dot_ho && dot_ho[13] == '\0') {
            if (!parse_st_entry(&jr, &loc_offs)) {
                rc = VELRI_RC_ERR_INVALID;
                break;
            }
        } else if (dot_hv && dot_hv[17] == '\0') {
            if (!parse_st_entry(&jr, &loc_vsz)) {
                rc = VELRI_RC_ERR_INVALID;
                break;
            }
        } else if (dot_lm && dot_lm[18] == '\0') {
            if (!parse_st_entry(&jr, &loc_mult)) {
                rc = VELRI_RC_ERR_INVALID;
                break;
            }
        } else if (dot_sh && dot_tr) {
            char *endp = nullptr;
            unsigned long sidx = strtoul(dot_sh + 7, &endp, 10);
            if (!endp || strcmp(endp, ".trellis") != 0 || sidx >= 4096UL) {
                if (velri_json_skip(&jr) != VELRI_RC_OK) {
                    rc = VELRI_RC_ERR_INVALID;
                    break;
                }
                continue;
            }
            ngram_tensor_loc loc;
            if (!parse_st_entry(&jr, &loc) || loc.rank != 2U ||
                !valid_payload(&loc, fsize - data_base, sizeof(uint16_t))) {
                rc = VELRI_RC_ERR_INVALID;
                break;
            }
            uint32_t need = (uint32_t)sidx + 1U;
            if (need > shard_cap) {
                uint32_t ncap = shard_cap ? shard_cap : 16U;
                while (ncap < need) {
                    ncap *= 2U;
                }
                uint64_t *no = (uint64_t *)realloc(shard_offs, (size_t)ncap * sizeof(uint64_t));
                uint64_t *nc = (uint64_t *)realloc(shard_cnts, (size_t)ncap * sizeof(uint64_t));
                uint64_t *nw = (uint64_t *)realloc(shard_cols, (size_t)ncap * sizeof(uint64_t));
                if (!no || !nc || !nw) {
                    shard_offs = no ? no : shard_offs;
                    shard_cnts = nc ? nc : shard_cnts;
                    shard_cols = nw ? nw : shard_cols;
                    rc = VELRI_RC_ERR_NOMEM;
                    break;
                }
                memset(no + shard_cap, 0, (size_t)(ncap - shard_cap) * sizeof(uint64_t));
                memset(nc + shard_cap, 0, (size_t)(ncap - shard_cap) * sizeof(uint64_t));
                memset(nw + shard_cap, 0, (size_t)(ncap - shard_cap) * sizeof(uint64_t));
                shard_offs = no;
                shard_cnts = nc;
                shard_cols = nw;
                shard_cap = ncap;
            }
            shard_offs[sidx] = data_base + loc.off0;
            shard_cnts[sidx] = loc.shape[0];
            shard_cols[sidx] = loc.shape[1];
            if (need > max_shard_plus1) {
                max_shard_plus1 = need;
            }
        } else if (dot_tr) {
            if (!parse_st_entry(&jr, &loc_single)) {
                rc = VELRI_RC_ERR_INVALID;
                break;
            }
        } else {
            if (velri_json_skip(&jr) != VELRI_RC_OK) {
                rc = VELRI_RC_ERR_INVALID;
                break;
            }
        }
    }

    free(hdr_json);
    if (!is_ngram_trellis) {
        free(shard_offs);
        free(shard_cnts);
        free(shard_cols);
        velri_sys_file_close(f);
        return VELRI_RC_OK; /* Not an exl3_ngram_trellis sidecar — ignore cleanly. */
    }
    if (rc != VELRI_RC_OK || root_more || bad_codebook || k_bits < 1ULL || k_bits > 8ULL ||
        row_dim == 0ULL || (row_dim % 16ULL) != 0ULL || row_dim > 512ULL || total_rows == 0ULL) {
        velri_set_errf(err_msg, err_cap, "exl3: invalid exl3_ngram_trellis metadata in %s", path);
        free(shard_offs);
        free(shard_cnts);
        free(shard_cols);
        velri_sys_file_close(f);
        return (rc == VELRI_RC_ERR_NOMEM) ? rc : VELRI_RC_ERR_INVALID;
    }

    const uint32_t words_per_row = (uint32_t)(1ULL + (row_dim * k_bits) / 16ULL);
    const uint32_t num_shards =
        (max_shard_plus1 > 0U) ? max_shard_plus1 : (loc_single.found ? 1U : 0U);
    if (num_shards == 0U || raw_prefix[0] == '\0' || !loc_bias.found || !loc_offs.found ||
        !loc_vsz.found || !loc_mult.found) {
        velri_set_errf(err_msg, err_cap, "exl3: incomplete exl3_ngram_trellis tensors in %s", path);
        free(shard_offs);
        free(shard_cnts);
        free(shard_cols);
        velri_sys_file_close(f);
        return VELRI_RC_ERR_INVALID;
    }

    if (max_shard_plus1 > 0U) {
        for (uint32_t s = 0U; s < num_shards; ++s) {
            if (shard_cnts[s] == 0ULL || shard_cols[s] != (uint64_t)words_per_row) {
                velri_set_errf(err_msg, err_cap,
                               "exl3: invalid exl3_ngram_trellis shard_%u in %s", s, path);
                free(shard_offs);
                free(shard_cnts);
                free(shard_cols);
                velri_sys_file_close(f);
                return VELRI_RC_ERR_INVALID;
            }
        }
        if (shard_rows == 0ULL) {
            shard_rows = shard_cnts[0];
        }
    } else {
        if (loc_single.rank != 2U || loc_single.shape[1] != (uint64_t)words_per_row ||
            !valid_payload(&loc_single, fsize - data_base, sizeof(uint16_t))) {
            velri_set_errf(err_msg, err_cap, "exl3: invalid exl3_ngram_trellis shape in %s", path);
            free(shard_offs);
            free(shard_cnts);
            free(shard_cols);
            velri_sys_file_close(f);
            return VELRI_RC_ERR_INVALID;
        }
        shard_offs = (uint64_t *)calloc(1U, sizeof(uint64_t));
        shard_cnts = (uint64_t *)calloc(1U, sizeof(uint64_t));
        if (!shard_offs || !shard_cnts) {
            free(shard_offs);
            free(shard_cnts);
            free(shard_cols);
            velri_sys_file_close(f);
            return VELRI_RC_ERR_NOMEM;
        }
        shard_offs[0] = data_base + loc_single.off0;
        shard_cnts[0] = loc_single.shape[0];
        shard_rows = loc_single.shape[0];
    }
    free(shard_cols);
    shard_cols = nullptr;

    /* Read small metadata tensors into RAM via `pread` (~5 KiB total). */
    const uint32_t num_heads = (uint32_t)loc_offs.shape[0];
    const uint32_t num_mults = (uint32_t)loc_mult.shape[0];
    if (loc_offs.rank != 1U || loc_vsz.rank != 1U || loc_mult.rank != 1U || loc_bias.rank != 2U ||
        num_heads == 0U || num_heads > VELRI_MAX_PLE_HEADS || loc_vsz.shape[0] != num_heads ||
        loc_bias.shape[0] != num_heads || loc_bias.shape[1] != row_dim || num_mults == 0U ||
        num_mults > 16U || loc_mult.shape[0] != num_mults || loc_offs.shape[0] != num_heads ||
        !valid_payload(&loc_bias, fsize - data_base, sizeof(uint16_t)) ||
        !valid_payload(&loc_offs, fsize - data_base, sizeof(uint64_t)) ||
        !valid_payload(&loc_vsz, fsize - data_base, sizeof(uint64_t)) ||
        !valid_payload(&loc_mult, fsize - data_base, sizeof(uint64_t))) {
        velri_set_errf(err_msg, err_cap, "exl3: invalid exl3_ngram_trellis head metadata in %s",
                       path);
        free(shard_offs);
        free(shard_cnts);
        velri_sys_file_close(f);
        return VELRI_RC_ERR_INVALID;
    }

    uint16_t *hb_f16 = (uint16_t *)malloc((size_t)num_heads * (size_t)row_dim * sizeof(uint16_t));
    float *hb_f32 = (float *)malloc((size_t)num_heads * (size_t)row_dim * sizeof(float));
    uint64_t *ho = (uint64_t *)malloc((size_t)num_heads * sizeof(uint64_t));
    uint64_t *hv = (uint64_t *)malloc((size_t)num_heads * sizeof(uint64_t));
    uint64_t *lm = (uint64_t *)malloc((size_t)num_mults * sizeof(uint64_t));
    char *fpath_dup = (char *)malloc((size_t)n + 1U);
    if (!hb_f16 || !hb_f32 || !ho || !hv || !lm || !fpath_dup ||
        !velri_sys_file_read_exact(f, data_base + loc_bias.off0, hb_f16,
                     (size_t)num_heads * (size_t)row_dim * sizeof(uint16_t)) ||
        !velri_sys_file_read_exact(f, data_base + loc_offs.off0, ho, (size_t)num_heads * sizeof(uint64_t)) ||
        !velri_sys_file_read_exact(f, data_base + loc_vsz.off0, hv, (size_t)num_heads * sizeof(uint64_t)) ||
        !velri_sys_file_read_exact(f, data_base + loc_mult.off0, lm, (size_t)num_mults * sizeof(uint64_t))) {
        free(hb_f16);
        free(hb_f32);
        free(ho);
        free(hv);
        free(lm);
        free(fpath_dup);
        free(shard_offs);
        free(shard_cnts);
        velri_sys_file_close(f);
        return VELRI_RC_ERR_IO;
    }
    for (size_t i = 0U; i < (size_t)num_heads * (size_t)row_dim; ++i) {
        hb_f32[i] = velri_f16_to_f32(hb_f16[i]);
    }
    free(hb_f16);
    memcpy(fpath_dup, path, (size_t)n + 1U);

    /* Build canonical HF names expected by `ple.c` and `program.c`. */
    char canon_pfx[VELRI_FORMAT_TENSOR_NAME_MAX];
    strip_lang_prefix(raw_prefix, canon_pfx, sizeof(canon_pfx));
    /* Strip trailing `.ngram_embedding` to get `model.layers.L.ple.ple_embedding`. */
    char ple_emb_pfx[VELRI_FORMAT_TENSOR_NAME_MAX];
    snprintf(ple_emb_pfx, sizeof(ple_emb_pfx), "%s", canon_pfx);
    char *ng_tail = strstr(ple_emb_pfx, ".ngram_embedding");
    if (ng_tail && ng_tail[16] == '\0') {
        *ng_tail = '\0';
    }

    rd->ngram.file_path = fpath_dup;
    (void)snprintf(rd->ngram.table_name, sizeof(rd->ngram.table_name), "%.110s.weight", canon_pfx);
    (void)snprintf(rd->ngram.mult_name, sizeof(rd->ngram.mult_name), "%.96s.layer_multipliers",
                   ple_emb_pfx);
    (void)snprintf(rd->ngram.offs_name, sizeof(rd->ngram.offs_name), "%.96s.ngram_heads_offsets",
                   ple_emb_pfx);
    (void)snprintf(rd->ngram.vsz_name, sizeof(rd->ngram.vsz_name), "%.96s.ngram_heads_vocab_sizes",
                   ple_emb_pfx);
    rd->ngram.k_bits = (uint32_t)k_bits;
    rd->ngram.row_dim = (uint32_t)row_dim;
    rd->ngram.words_per_row = words_per_row;
    rd->ngram.total_rows = total_rows;
    rd->ngram.shard_rows = shard_rows;
    rd->ngram.num_shards = num_shards;
    rd->ngram.shard_offsets = shard_offs;
    rd->ngram.shard_row_counts = shard_cnts;
    rd->ngram.num_heads = num_heads;
    rd->ngram.head_bias_f32 = hb_f32;
    rd->ngram.head_offsets = ho;
    rd->ngram.head_vocab_sizes = hv;
    rd->ngram.num_layer_mults = num_mults;
    rd->ngram.layer_multipliers = lm;
    rd->ngram.file_size = fsize;
    rd->has_ngram = true;

    velri_sys_file_close(f);
    return VELRI_RC_OK;
}

velri_rc exl3_read_u64_buffer_impl(const velri_format_reader *rd, const char *canonical_name,
                                   const uint64_t **out_data, size_t *out_len) {
    if (!rd || !canonical_name || !out_data || !out_len) {
        return VELRI_RC_ERR_INVALID;
    }
    if (!rd->has_ngram) {
        return VELRI_RC_ERR_NOT_FOUND;
    }
    if (strcmp(canonical_name, rd->ngram.mult_name) == 0) {
        *out_data = rd->ngram.layer_multipliers;
        *out_len = rd->ngram.num_layer_mults;
        return VELRI_RC_OK;
    }
    if (strcmp(canonical_name, rd->ngram.offs_name) == 0) {
        *out_data = rd->ngram.head_offsets;
        *out_len = rd->ngram.num_heads;
        return VELRI_RC_OK;
    }
    if (strcmp(canonical_name, rd->ngram.vsz_name) == 0) {
        *out_data = rd->ngram.head_vocab_sizes;
        *out_len = rd->ngram.num_heads;
        return VELRI_RC_OK;
    }
    return VELRI_RC_ERR_NOT_FOUND;
}

/* ---- Disk Table Handles & Row Reader ---- */

static const exl3_exposed_tensor *find_exposed_2d(const velri_format_reader *rd, const char *name) {
    if (!rd || !rd->exposed_hash || !name) {
        return nullptr;
    }
    uint64_t h = exl3_fnv1a64(name);
    uint32_t pos = (uint32_t)h & rd->exposed_hash_mask;
    while (rd->exposed_hash[pos].value != 0U) {
        if (rd->exposed_hash[pos].hash == h) {
            uint32_t idx = rd->exposed_hash[pos].value - 1U;
            if (strcmp(rd->exposed[idx].logical_name, name) == 0) {
                const exl3_exposed_tensor *ex = &rd->exposed[idx];
                if (ex->desc.rank == 2U &&
                    (ex->desc.raw_dtype == VELRI_FMT_DTYPE_F32 ||
                     ex->desc.raw_dtype == VELRI_FMT_DTYPE_F16 ||
                     ex->desc.raw_dtype == VELRI_FMT_DTYPE_BF16)) {
                    return ex;
                }
                return nullptr;
            }
        }
        pos = (pos + 1U) & rd->exposed_hash_mask;
    }
    return nullptr;
}

static void decode_ngram_ring_row(const uint16_t *raw_u16, uint32_t k_bits, uint32_t row_dim,
                                  const float *head_bias, float *out_f32) {
    const float scale = velri_f16_to_f32(raw_u16[0]);
    const uint16_t *stream = raw_u16 + 1;
    if (k_bits == 8U) {
        const uint8_t *bytes = (const uint8_t *)stream;
        uint32_t prev = bytes[row_dim - 1U];
        if (head_bias) {
            for (uint32_t i = 0U; i < row_dim; ++i) {
                const uint32_t cur = bytes[i];
                const uint32_t state16 = cur | (prev << 8U);
                prev = cur;
                out_f32[i] = exl3_decode_mul1_state_f32(state16) * scale + head_bias[i];
            }
        } else {
            for (uint32_t i = 0U; i < row_dim; ++i) {
                const uint32_t cur = bytes[i];
                const uint32_t state16 = cur | (prev << 8U);
                prev = cur;
                out_f32[i] = exl3_decode_mul1_state_f32(state16) * scale;
            }
        }
        return;
    }
    const uint32_t words = (row_dim * k_bits) / 16U;
    const uint32_t kmask = (1U << k_bits) - 1U;
    const uint32_t steps = (15U + k_bits) / k_bits;
    uint32_t sym[528];
    for (uint32_t i = 0U; i < row_dim; ++i) {
        const uint32_t bit = i * k_bits;
        const uint32_t w0 = bit >> 4U;
        const uint32_t w1 = (w0 + 1U < words) ? (w0 + 1U) : 0U;
        const uint32_t win = (uint32_t)stream[w0] | ((uint32_t)stream[w1] << 16U);
        sym[steps + i] = (win >> (bit & 15U)) & kmask;
    }
    for (uint32_t p = 0U; p < steps; ++p) {
        const uint32_t back = (steps - p) % row_dim;
        const uint32_t src_idx = (back == 0U) ? 0U : (row_dim - back);
        sym[p] = sym[steps + src_idx];
    }
    if (k_bits == 4U) {
        if (head_bias) {
            for (uint32_t i = 0U; i < row_dim; ++i) {
                const uint32_t st = sym[4U + i] | (sym[3U + i] << 4U) | (sym[2U + i] << 8U) |
                                    (sym[1U + i] << 12U);
                out_f32[i] = exl3_decode_mul1_state_f32(st) * scale + head_bias[i];
            }
        } else {
            for (uint32_t i = 0U; i < row_dim; ++i) {
                const uint32_t st = sym[4U + i] | (sym[3U + i] << 4U) | (sym[2U + i] << 8U) |
                                    (sym[1U + i] << 12U);
                out_f32[i] = exl3_decode_mul1_state_f32(st) * scale;
            }
        }
        return;
    }
    if (k_bits == 6U) {
        if (head_bias) {
            for (uint32_t i = 0U; i < row_dim; ++i) {
                const uint32_t st = (sym[3U + i] | (sym[2U + i] << 6U) | (sym[1U + i] << 12U)) &
                                    0xFFFFU;
                out_f32[i] = exl3_decode_mul1_state_f32(st) * scale + head_bias[i];
            }
        } else {
            for (uint32_t i = 0U; i < row_dim; ++i) {
                const uint32_t st = (sym[3U + i] | (sym[2U + i] << 6U) | (sym[1U + i] << 12U)) &
                                    0xFFFFU;
                out_f32[i] = exl3_decode_mul1_state_f32(st) * scale;
            }
        }
        return;
    }
    for (uint32_t i = 0U; i < row_dim; ++i) {
        uint32_t st = 0U;
        for (uint32_t j = 0U; j < steps; ++j) {
            st |= sym[steps + i - j] << (j * k_bits);
        }
        out_f32[i] =
            exl3_decode_mul1_state_f32(st & 0xFFFFU) * scale + (head_bias ? head_bias[i] : 0.0f);
    }
}

#if EXL3_HAVE_X86_AVX2_DISPATCH
static void qembed_cpuid(uint32_t leaf, uint32_t subleaf, uint32_t *eax, uint32_t *ebx,
                         uint32_t *ecx, uint32_t *edx) {
    __asm__ __volatile__("cpuid"
                         : "=a"(*eax), "=b"(*ebx), "=c"(*ecx), "=d"(*edx)
                         : "a"(leaf), "c"(subleaf));
}

__attribute__((target("xsave"))) static uint64_t qembed_read_xcr0(void) {
    return (uint64_t)_xgetbv(0);
}

static bool qembed_detect_avx2(void) {
    uint32_t eax = 0U, ebx = 0U, ecx = 0U, edx = 0U;
    qembed_cpuid(0U, 0U, &eax, &ebx, &ecx, &edx);
    if (eax < 7U) {
        return false;
    }
    qembed_cpuid(1U, 0U, &eax, &ebx, &ecx, &edx);
    const bool osxsave = (ecx & (1U << 27)) != 0U;
    const bool avx = (ecx & (1U << 28)) != 0U;
    if (!osxsave || !avx) {
        return false;
    }
    if ((qembed_read_xcr0() & 0x6ULL) != 0x6ULL) {
        return false;
    }
    qembed_cpuid(7U, 0U, &eax, &ebx, &ecx, &edx);
    return (ebx & (1U << 5)) != 0U;
}

static bool qembed_cpu_has_avx2(void) {
    static _Atomic int s_state = 0; /* 0 = uninit, 1 = initing, 2 = ready */
    static bool s_has_avx2 = false;
    if (atomic_load_explicit(&s_state, memory_order_acquire) == 2) {
        return s_has_avx2;
    }
    int expected = 0;
    if (!atomic_compare_exchange_strong_explicit(&s_state, &expected, 1, memory_order_acq_rel,
                                                 memory_order_acquire)) {
        while (atomic_load_explicit(&s_state, memory_order_acquire) != 2) {
            velri_os_cpu_relax();
        }
        return s_has_avx2;
    }
    s_has_avx2 = qembed_detect_avx2();
    atomic_store_explicit(&s_state, 2, memory_order_release);
    return s_has_avx2;
}

__attribute__((target("avx2"))) static void qembed_fwht256_avx2(float *v,
                                                                const float *signs_scaled_f32) {
    const __m256 sign1 = _mm256_setr_ps(0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f);
    const __m256 sign2 = _mm256_setr_ps(0.0f, 0.0f, -0.0f, -0.0f, 0.0f, 0.0f, -0.0f, -0.0f);
    const __m256 sign4 = _mm256_setr_ps(0.0f, 0.0f, 0.0f, 0.0f, -0.0f, -0.0f, -0.0f, -0.0f);

    /* Stages h = 1, 2, 4 in-register across each 8-float chunk (bit-exact IEEE-754 order). */
    for (uint32_t j = 0U; j < 256U; j += 8U) {
        __m256 a = _mm256_loadu_ps(v + j);
        __m256 even1 = _mm256_moveldup_ps(a);
        __m256 odd1 = _mm256_movehdup_ps(a);
        a = _mm256_add_ps(even1, _mm256_xor_ps(odd1, sign1));

        __m256 lo2 = _mm256_shuffle_ps(a, a, 0x44);
        __m256 hi2 = _mm256_shuffle_ps(a, a, 0xEE);
        a = _mm256_add_ps(lo2, _mm256_xor_ps(hi2, sign2));

        __m256 lo4 = _mm256_permute2f128_ps(a, a, 0x00);
        __m256 hi4 = _mm256_permute2f128_ps(a, a, 0x11);
        a = _mm256_add_ps(lo4, _mm256_xor_ps(hi4, sign4));
        _mm256_storeu_ps(v + j, a);
    }

    /* Stages h = 8, 16, 32, 64: 8-wide vector add/sub butterflies. */
    for (uint32_t h = 8U; h < 128U; h <<= 1U) {
        for (uint32_t b = 0U; b < 256U; b += 2U * h) {
            for (uint32_t j = b; j < b + h; j += 8U) {
                __m256 x = _mm256_loadu_ps(v + j);
                __m256 y = _mm256_loadu_ps(v + j + h);
                _mm256_storeu_ps(v + j, _mm256_add_ps(x, y));
                _mm256_storeu_ps(v + j + h, _mm256_sub_ps(x, y));
            }
        }
    }

    /* Fuse the last butterfly with the scaled signs. */
    for (uint32_t j = 0U; j < 128U; j += 8U) {
        __m256 x = _mm256_loadu_ps(v + j);
        __m256 y = _mm256_loadu_ps(v + j + 128U);
        __m256 s0 = _mm256_loadu_ps(signs_scaled_f32 + j);
        __m256 s1 = _mm256_loadu_ps(signs_scaled_f32 + j + 128U);
        _mm256_storeu_ps(v + j, _mm256_mul_ps(_mm256_add_ps(x, y), s0));
        _mm256_storeu_ps(v + j + 128U, _mm256_mul_ps(_mm256_sub_ps(x, y), s1));
    }
}
#endif

static void qembed_fwht256_scalar(float *v) {
    for (uint32_t h = 1U; h < 256U; h <<= 1U) {
        for (uint32_t b = 0U; b < 256U; b += 2U * h) {
            for (uint32_t j = b; j < b + h; ++j) {
                const float x = v[j];
                const float y = v[j + h];
                v[j] = x + y;
                v[j + h] = x - y;
            }
        }
    }
}

/* Token-embedding row: `G` back-to-back 256-wide rings, each `signs[g] * H256(ring * scale)`
 * with the orthonormal Walsh-Hadamard butterfly order of exllamav3 `ngram_codec`. */
static void decode_groups(const velri_format_reader *rd, const void *packed, float *out) {
    const size_t bytes = (1U + 16U * rd->qembed.k_bits) * sizeof(uint16_t);
#if EXL3_HAVE_X86_AVX2_DISPATCH
    const bool use_avx2 = qembed_cpu_has_avx2();
#endif
    /* Packed input can alias the output. Expand backwards, saving only the
     * current 256-symbol ring (scale + at most 8 bits per symbol). */
    for (size_t g = rd->qembed.groups; g-- > 0;) {
        uint16_t ring[1 + 256 * 8 / 16];
        memcpy(ring, (const unsigned char *)packed + g * bytes, bytes);
        float *v = out + g * 256U;
        const float *signs = rd->qembed.signs_scaled + g * 256U;
        decode_ngram_ring_row(ring, rd->qembed.k_bits, 256U, nullptr, v);
#if EXL3_HAVE_X86_AVX2_DISPATCH
        if (use_avx2) {
            qembed_fwht256_avx2(v, signs);
            continue;
        }
#endif
        qembed_fwht256_scalar(v);
        for (size_t j = 0; j < 256; ++j) v[j] *= signs[j];
    }
}

void exl3_qembed_decode_row(const velri_format_reader *rd, const uint16_t *packed, float *out) {
    decode_groups(rd, packed, out);
}

static void unpack_embedding(const void *ctx, uint32_t id, void *dst, size_t bytes) {
    (void)id;
    (void)bytes;
    decode_groups(ctx, dst, dst);
}

static bool locate_ngram(const void *ctx, uint32_t id, uint64_t *offset) {
    const velri_format_reader *rd = ctx;
    uint64_t s = id / rd->ngram.shard_rows;
    uint64_t local = id % rd->ngram.shard_rows;
    if (s >= rd->ngram.num_shards || local >= rd->ngram.shard_row_counts[s]) return false;
    *offset = rd->ngram.shard_offsets[s] + local * rd->ngram.words_per_row * sizeof(uint16_t);
    return true;
}

static void unpack_ngram(const void *ctx, uint32_t id, void *dst, size_t bytes) {
    (void)bytes;
    const velri_format_reader *rd = ctx;
    uint32_t head = 0;
    for (uint32_t h = 0; h < rd->ngram.num_heads; ++h) {
        uint64_t base = rd->ngram.head_offsets[h];
        if (id >= base && id - base < rd->ngram.head_vocab_sizes[h]) {
            head = h;
            break;
        }
    }
    uint16_t ring[1 + 512 * 8 / 16];
    memcpy(ring, dst, rd->ngram.words_per_row * sizeof(uint16_t));
    decode_ngram_ring_row(ring, rd->ngram.k_bits, rd->ngram.row_dim,
                          rd->ngram.head_bias_f32 + (size_t)head * rd->ngram.row_dim, dst);
}

static void unpack_dense(const void *ctx, uint32_t id, void *dst, size_t bytes) {
    (void)id;
    const exl3_exposed_tensor *ex = ctx;
    float *out = dst;
    for (size_t c = bytes / sizeof(float); c-- > 0;) {
        uint16_t bits;
        memcpy(&bits, (const unsigned char *)dst + c * sizeof(bits), sizeof(bits));
        out[c] = ex->desc.raw_dtype == VELRI_FMT_DTYPE_F16 ? velri_f16_to_f32(bits)
                                                            : velri_bf16_to_f32(bits);
    }
}

velri_rc exl3_disk_query_table_impl(const velri_format_reader *rd, const char *name,
                                    velri_format_disk_table_info *info, velri_sys_row_source *src) {
    if (!rd || !name || !info) return VELRI_RC_ERR_INVALID;
    if (rd->has_ngram && strcmp(name, rd->ngram.table_name) == 0) {
        if (!rd->ngram.shard_rows || rd->ngram.total_rows > UINT32_MAX) return VELRI_RC_ERR_INVALID;
        *info = (velri_format_disk_table_info){.disk_bytes = rd->ngram.file_size,
            .num_rows = (uint32_t)rd->ngram.total_rows, .cols = rd->ngram.row_dim};
        if (src) *src = (velri_sys_row_source){.path = rd->ngram.file_path, .ctx = rd,
            .row_bytes = rd->ngram.words_per_row * sizeof(uint16_t),
            .locate = locate_ngram, .decode = unpack_ngram};
        return VELRI_RC_OK;
    }
    if (rd->has_qembed && strcmp(name, rd->qembed.weight_name) == 0) {
        const exl3_st_tensor *rt = &rd->raw_tensors[rd->qembed.trellis_idx];
        *info = (velri_format_disk_table_info){.disk_bytes = rt->byte_size,
            .num_rows = rd->qembed.rows, .cols = rd->qembed.groups * 256U};
        if (src) *src = (velri_sys_row_source){.path = rd->shards[rt->shard_idx].path,
            .offset = rt->byte_offset, .row_bytes = rd->qembed.words_per_row * sizeof(uint16_t),
            .ctx = rd, .decode = unpack_embedding};
        return VELRI_RC_OK;
    }
    const exl3_exposed_tensor *ex = find_exposed_2d(rd, name);
    if (!ex) return VELRI_RC_ERR_NOT_FOUND;
    if (ex->desc.dims[0] > UINT32_MAX || ex->desc.dims[1] > UINT32_MAX ||
        ex->desc.dims[1] > SIZE_MAX / sizeof(float)) return VELRI_RC_ERR_INVALID;
    const exl3_st_tensor *rt = &rd->raw_tensors[ex->raw_idx];
    bool f32 = ex->desc.raw_dtype == VELRI_FMT_DTYPE_F32;
    *info = (velri_format_disk_table_info){.disk_bytes = ex->desc.byte_size,
        .num_rows = (uint32_t)ex->desc.dims[0], .cols = (uint32_t)ex->desc.dims[1]};
    if (src) *src = (velri_sys_row_source){.path = rd->shards[rt->shard_idx].path,
        .offset = rt->byte_offset, .row_bytes = ex->desc.dims[1] * (f32 ? 4U : 2U),
        .ctx = ex, .decode = f32 ? nullptr : unpack_dense};
    return VELRI_RC_OK;
}
