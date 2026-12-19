#include "formats/exl3/exl3_internal.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>

/*
 * Native HuggingFace EXL3 Safetensors Container Loader (`src/formats/exl3/exl3_safetensors.c`).
 *
 * Supports:
 *   - Multi-shard HF directories (`config.json` + `model.safetensors.index.json` + shards)
 *   - Single-shard HF directories (`config.json` + `model.safetensors`)
 *   - Direct single `.safetensors` file paths
 *   - Canonical HuggingFace name normalization (`model.language_model.*` -> `model.*`)
 *   - EXL3 linear grouping (`*.trellis` + `*.suh`/`*.su` + `*.svh`/`*.sv` + `*.mul1`/`*.mcg`)
 *   - MoE expert group indexing (`<prefix>.<e>.<proj>`)
 */

enum {
    EXL3_MAX_SHARDS = 1024U,
    EXL3_MAX_HEADER_BYTES = 128U * 1024U * 1024U, /* 128 MiB safetensors header cap */
    EXL3_PATH_MAX = 4096U
};

uint64_t exl3_fnv1a64(const char *s) {
    uint64_t h = UINT64_C(14695981039346656037);
    for (const unsigned char *p = (const unsigned char *)s; *p != 0U; ++p) {
        h ^= (uint64_t)*p;
        h *= UINT64_C(1099511628211);
    }
    return h;
}

static char *exl3_strdup(const char *s) {
    if (!s) {
        return nullptr;
    }
    size_t n = strlen(s);
    char *p = (char *)malloc(n + 1U);
    if (!p) {
        return nullptr;
    }
    memcpy(p, s, n + 1U);
    return p;
}

static char *exl3_strndup(const char *s, size_t n) {
    char *p = (char *)malloc(n + 1U);
    if (!p) {
        return nullptr;
    }
    if (n > 0U) {
        memcpy(p, s, n);
    }
    p[n] = '\0';
    return p;
}

static bool has_suffix(const char *s, const char *suf) {
    size_t sl = strlen(s);
    size_t fl = strlen(suf);
    return sl >= fl && memcmp(s + (sl - fl), suf, fl) == 0;
}

static bool join_dir_file(const char *dir, const char *file, char *out, size_t cap) {
    if (!dir || !file || file[0] == '\0' || cap == 0U) {
        return false;
    }
    /* Reject absolute paths or path traversal components from untrusted JSON indexes. */
    if (file[0] == '/' || file[0] == '\\' || strstr(file, "..") != nullptr) {
        return false;
    }
    size_t dl = strlen(dir);
    while (dl > 0U && (dir[dl - 1U] == '/' || dir[dl - 1U] == '\\')) {
        dl--;
    }
    size_t fl = strlen(file);
    if (dl + 1U + fl + 1U > cap) {
        return false;
    }
    memcpy(out, dir, dl);
    out[dl] = '/';
    memcpy(out + dl + 1U, file, fl + 1U);
    return true;
}

static bool file_exists_regular(const char *path) {
    uint8_t tmp[1] = {0};
    size_t nread = 0U;
    return velri_sys_read_file_prefix(path, tmp, sizeof(tmp), &nread, nullptr, 0U) ==
           VELRI_SYS_IO_OK;
}

static bool parse_st_dtype(const char *s, exl3_st_dtype *out_dtype, size_t *out_item_bytes) {
    static const struct {
        const char *name;
        exl3_st_dtype dt;
        size_t bytes;
    } k_tab[] = {
        {"F32", EXL3_ST_DTYPE_F32, 4U},  {"F16", EXL3_ST_DTYPE_F16, 2U},
        {"BF16", EXL3_ST_DTYPE_BF16, 2U}, {"I32", EXL3_ST_DTYPE_I32, 4U},
        {"I16", EXL3_ST_DTYPE_I16, 2U},  {"U16", EXL3_ST_DTYPE_U16, 2U},
        {"I8", EXL3_ST_DTYPE_I8, 1U},    {"U8", EXL3_ST_DTYPE_U8, 1U},
        {"U32", EXL3_ST_DTYPE_U32, 4U},  {"I64", EXL3_ST_DTYPE_I64, 8U},
        {"U64", EXL3_ST_DTYPE_U64, 8U},  {"BOOL", EXL3_ST_DTYPE_BOOL, 1U},
    };
    for (size_t i = 0U; i < sizeof(k_tab) / sizeof(k_tab[0]); ++i) {
        if (strcmp(s, k_tab[i].name) == 0) {
            *out_dtype = k_tab[i].dt;
            *out_item_bytes = k_tab[i].bytes;
            return true;
        }
    }
    return false;
}

static char *canonicalize_hf_name(const char *raw_name) {
    static const char k_lm_prefix[] = "model.language_model.";
    const size_t lm_len = sizeof(k_lm_prefix) - 1U;
    if (strncmp(raw_name, k_lm_prefix, lm_len) == 0) {
        const char *rest = raw_name + lm_len;
        size_t rlen = strlen(rest);
        char *out = (char *)malloc(6U + rlen + 1U);
        if (!out) {
            return nullptr;
        }
        memcpy(out, "model.", 6U);
        memcpy(out + 6U, rest, rlen + 1U);
        return out;
    }
    return exl3_strdup(raw_name);
}

static bool exl3_hash_alloc(uint32_t count, exl3_hash_slot **out_slots, uint32_t *out_mask) {
    uint32_t cap = 16U;
    uint32_t need = (count < UINT32_MAX / 2U) ? (count * 2U + 1U) : count;
    while (cap < need && cap < (1U << 30U)) {
        cap <<= 1U;
    }
    exl3_hash_slot *slots = (exl3_hash_slot *)calloc(cap, sizeof(*slots));
    if (!slots) {
        return false;
    }
    *out_slots = slots;
    *out_mask = cap - 1U;
    return true;
}

static void exl3_hash_insert(exl3_hash_slot *slots, uint32_t mask, const char *key,
                             uint32_t index) {
    uint64_t h = exl3_fnv1a64(key);
    uint32_t pos = (uint32_t)h & mask;
    while (slots[pos].value != 0U) {
        pos = (pos + 1U) & mask;
    }
    slots[pos].hash = h;
    slots[pos].value = index + 1U;
}

uint32_t exl3_find_raw_tensor(const velri_format_reader *rd, const char *name) {
    if (!rd || !rd->raw_hash || !name || name[0] == '\0') {
        return UINT32_MAX;
    }
    uint64_t h = exl3_fnv1a64(name);
    uint32_t pos = (uint32_t)h & rd->raw_hash_mask;
    while (rd->raw_hash[pos].value != 0U) {
        if (rd->raw_hash[pos].hash == h) {
            uint32_t idx = rd->raw_hash[pos].value - 1U;
            if (strcmp(rd->raw_tensors[idx].name, name) == 0) {
                return idx;
            }
        }
        pos = (pos + 1U) & rd->raw_hash_mask;
    }
    return UINT32_MAX;
}

const exl3_linear_entry *exl3_find_linear_by_weight(const velri_format_reader *rd,
                                                    const char *logical_weight_name) {
    if (!rd || !rd->linear_by_weight_hash || !logical_weight_name) {
        return nullptr;
    }
    uint64_t h = exl3_fnv1a64(logical_weight_name);
    uint32_t pos = (uint32_t)h & rd->linear_hash_mask;
    while (rd->linear_by_weight_hash[pos].value != 0U) {
        if (rd->linear_by_weight_hash[pos].hash == h) {
            uint32_t idx = rd->linear_by_weight_hash[pos].value - 1U;
            if (strcmp(rd->linears[idx].logical_weight_name, logical_weight_name) == 0) {
                return &rd->linears[idx];
            }
        }
        pos = (pos + 1U) & rd->linear_hash_mask;
    }
    return nullptr;
}

const exl3_moe_group *exl3_find_moe_group(const velri_format_reader *rd, const char *prefix,
                                          const char *proj_name, uint32_t num_experts) {
    if (!rd || !prefix || !proj_name) {
        return nullptr;
    }
    for (uint32_t i = 0U; i < rd->num_moe_groups; ++i) {
        const exl3_moe_group *g = &rd->moe_groups[i];
        if (!g->is_fused_gate_up && g->num_experts == num_experts &&
            strcmp(g->prefix, prefix) == 0 && strcmp(g->proj_name, proj_name) == 0) {
            return g;
        }
    }
    return nullptr;
}

const exl3_moe_group *exl3_find_fused_gate_up_group(const velri_format_reader *rd,
                                                    const char *prefix, uint32_t num_experts) {
    if (!rd || !prefix) {
        return nullptr;
    }
    for (uint32_t i = 0U; i < rd->num_moe_groups; ++i) {
        const exl3_moe_group *g = &rd->moe_groups[i];
        if (g->is_fused_gate_up && g->num_experts == 2U * num_experts &&
            strcmp(g->prefix, prefix) == 0) {
            return g;
        }
    }
    return nullptr;
}

/* ---- Probing ---- */

bool exl3_probe_safetensors_file(const uint8_t *magic, size_t magic_len) {
    /* A single safetensors file starts with uint64_le header_len followed by '{'.
     * We only claim single-file safetensors if the prefix looks like a safetensors header
     * containing ".trellis" (so non-EXL3 safetensors files remain distinguishable). */
    if (!magic || magic_len < 16U) {
        return false;
    }
    uint64_t hlen = velri_read_u64_le(magic);
    if (hlen < 2U || hlen > (uint64_t)EXL3_MAX_HEADER_BYTES) {
        return false;
    }
    if (magic[8] != '{') {
        return false;
    }
    /* Check if ".trellis" appears within the magic prefix, if available. */
    const char *p = (const char *)(magic + 8U);
    size_t rem = magic_len - 8U;
    if (rem >= 8U) {
        for (size_t i = 0U; i + 8U <= rem; ++i) {
            if (memcmp(p + i, ".trellis", 8U) == 0) {
                return true;
            }
        }
    }
    return false;
}

static bool buf_contains_substr(const uint8_t *buf, size_t len, const char *needle) {
    size_t nlen = strlen(needle);
    if (!buf || len < nlen || nlen == 0U) {
        return false;
    }
    for (size_t i = 0U; i + nlen <= len; ++i) {
        if (memcmp(buf + i, needle, nlen) == 0) {
            return true;
        }
    }
    return false;
}

bool exl3_probe_dir_impl(const char *dir_path) {
    if (!dir_path || dir_path[0] == '\0') {
        return false;
    }
    char cfg_path[EXL3_PATH_MAX];
    char idx_path[EXL3_PATH_MAX];
    char st_path[EXL3_PATH_MAX];
    if (!join_dir_file(dir_path, "config.json", cfg_path, sizeof(cfg_path)) ||
        !join_dir_file(dir_path, "model.safetensors.index.json", idx_path, sizeof(idx_path)) ||
        !join_dir_file(dir_path, "model.safetensors", st_path, sizeof(st_path))) {
        return false;
    }
    if (!file_exists_regular(cfg_path)) {
        return false;
    }
    const bool has_index = file_exists_regular(idx_path);
    const bool has_single = file_exists_regular(st_path);
    if (!has_index && !has_single) {
        return false;
    }
    /* Check config.json for `"exl3"` marker (typical HF EXL3 quantization_config). */
    velri_sys_mmap *cfg_map = nullptr;
    if (velri_sys_mmap_open_ro(cfg_path, &cfg_map, nullptr, 0U) == VELRI_SYS_MMAP_OK) {
        bool is_exl3 = buf_contains_substr(velri_sys_mmap_data(cfg_map),
                                           velri_sys_mmap_size(cfg_map), "\"exl3\"");
        velri_sys_mmap_close(cfg_map);
        if (is_exl3) {
            return true;
        }
    }
    /* Fallback: check index or single safetensors header for `.trellis"` tensor names. */
    const char *check_path = has_index ? idx_path : st_path;
    uint8_t prefix[4096] = {0};
    size_t nread = 0U;
    if (velri_sys_read_file_prefix(check_path, prefix, sizeof(prefix), &nread, nullptr, 0U) ==
        VELRI_SYS_IO_OK) {
        if (buf_contains_substr(prefix, nread, ".trellis\"")) {
            return true;
        }
    }
    /* For larger single-shard headers or index files, scan the header slice only. */
    velri_sys_mmap *m = nullptr;
    if (velri_sys_mmap_open_ro(check_path, &m, nullptr, 0U) == VELRI_SYS_MMAP_OK) {
        const uint8_t *data = velri_sys_mmap_data(m);
        size_t sz = velri_sys_mmap_size(m);
        bool found = false;
        if (has_index) {
            size_t scan = sz < (4U * 1024U * 1024U) ? sz : (4U * 1024U * 1024U);
            found = buf_contains_substr(data, scan, ".trellis\"");
        } else if (sz > 8U) {
            uint64_t hlen = velri_read_u64_le(data);
            if (hlen <= (uint64_t)(sz - 8U) && hlen <= (uint64_t)EXL3_MAX_HEADER_BYTES) {
                found = buf_contains_substr(data + 8U, (size_t)hlen, ".trellis\"");
            }
        }
        velri_sys_mmap_close(m);
        return found;
    }
    return false;
}

/* ---- Safetensors Shard Parsing ---- */

static velri_rc append_raw_tensor(velri_format_reader *rd, uint32_t *cap,
                                  const exl3_st_tensor *item) {
    if (rd->num_raw_tensors == *cap) {
        uint32_t ncap = (*cap == 0U) ? 256U : (*cap * 2U);
        exl3_st_tensor *nb = (exl3_st_tensor *)realloc(rd->raw_tensors, (size_t)ncap * sizeof(*nb));
        if (!nb) {
            return VELRI_RC_ERR_NOMEM;
        }
        rd->raw_tensors = nb;
        *cap = ncap;
    }
    rd->raw_tensors[rd->num_raw_tensors++] = *item;
    return VELRI_RC_OK;
}

static velri_rc parse_safetensors_shard(velri_format_reader *rd, uint32_t shard_idx,
                                        uint32_t *raw_cap, char *err_msg, size_t err_cap) {
    exl3_shard *sh = &rd->shards[shard_idx];
    const uint8_t *base = velri_sys_mmap_data(sh->map);
    const size_t file_sz = velri_sys_mmap_size(sh->map);
    if (file_sz < 10U) {
        velri_set_errf(err_msg, err_cap, "exl3: safetensors shard '%s' truncated", sh->path);
        return VELRI_RC_ERR_INVALID;
    }
    uint64_t hlen = velri_read_u64_le(base);
    if (hlen < 2U || hlen > (uint64_t)EXL3_MAX_HEADER_BYTES ||
        hlen > (uint64_t)(file_sz - 8U)) {
        velri_set_errf(err_msg, err_cap, "exl3: invalid safetensors header length in '%s'",
                       sh->path);
        return VELRI_RC_ERR_INVALID;
    }
    sh->data_base_off = 8U + (size_t)hlen;
    sh->data_size = file_sz - sh->data_base_off;

    velri_json_reader r;
    velri_json_init(&r, (const char *)(base + 8U), (size_t)hlen);
    velri_json_iter it;
    if (velri_json_begin_object(&r, &it) != VELRI_RC_OK) {
        velri_set_errf(err_msg, err_cap, "exl3: invalid safetensors JSON header in '%s': %s",
                       sh->path, r.err_msg);
        return VELRI_RC_ERR_INVALID;
    }

    bool more = false;
    velri_json_str k;
    velri_rc st;
    while ((st = velri_json_next_member(&r, &it, &k, &more)) == VELRI_RC_OK && more) {
        if (velri_json_str_eq(k, "__metadata__")) {
            if (velri_json_skip(&r) != VELRI_RC_OK) {
                velri_set_errf(err_msg, err_cap, "exl3: invalid __metadata__ in '%s'", sh->path);
                return VELRI_RC_ERR_INVALID;
            }
            continue;
        }
        char *raw_key = exl3_strndup(k.ptr, k.len);
        if (!raw_key) {
            return VELRI_RC_ERR_NOMEM;
        }
        char *canon = canonicalize_hf_name(raw_key);
        free(raw_key);
        if (!canon) {
            return VELRI_RC_ERR_NOMEM;
        }

        velri_json_iter tit;
        if (velri_json_begin_object(&r, &tit) != VELRI_RC_OK) {
            free(canon);
            velri_set_errf(err_msg, err_cap, "exl3: invalid tensor entry in '%s'", sh->path);
            return VELRI_RC_ERR_INVALID;
        }
        exl3_st_tensor t;
        memset(&t, 0, sizeof(t));
        t.name = canon;
        t.shard_idx = shard_idx;
        bool has_dtype = false;
        bool has_shape = false;
        bool has_offsets = false;
        size_t item_bytes = 0U;
        uint64_t off_start = 0U;
        uint64_t off_end = 0U;

        bool tmore = false;
        velri_json_str tk;
        velri_rc tst;
        while ((tst = velri_json_next_member(&r, &tit, &tk, &tmore)) == VELRI_RC_OK && tmore) {
            if (velri_json_str_eq(tk, "dtype")) {
                char dbuf[16] = {0};
                size_t dlen = 0U;
                if (velri_json_read_string_buf(&r, dbuf, sizeof(dbuf), &dlen) != VELRI_RC_OK ||
                    !parse_st_dtype(dbuf, &t.st_dtype, &item_bytes)) {
                    free(canon);
                    velri_set_errf(err_msg, err_cap, "exl3: unsupported dtype '%s' in '%s'", dbuf,
                                   sh->path);
                    return VELRI_RC_ERR_UNSUPPORTED;
                }
                has_dtype = true;
            } else if (velri_json_str_eq(tk, "shape")) {
                velri_json_iter sit;
                if (velri_json_begin_array(&r, &sit) != VELRI_RC_OK) {
                    free(canon);
                    return VELRI_RC_ERR_INVALID;
                }
                bool smore = false;
                while (velri_json_next_elem(&r, &sit, &smore) == VELRI_RC_OK && smore) {
                    uint64_t dim = 0U;
                    if (velri_json_read_u64(&r, &dim) != VELRI_RC_OK ||
                        t.rank >= VELRI_FORMAT_MAX_RANK || dim > (uint64_t)SIZE_MAX) {
                        free(canon);
                        return VELRI_RC_ERR_INVALID;
                    }
                    t.dims[t.rank++] = (size_t)dim;
                }
                has_shape = true;
            } else if (velri_json_str_eq(tk, "data_offsets")) {
                velri_json_iter oit;
                if (velri_json_begin_array(&r, &oit) != VELRI_RC_OK) {
                    free(canon);
                    return VELRI_RC_ERR_INVALID;
                }
                bool omore = false;
                uint32_t oi = 0U;
                while (velri_json_next_elem(&r, &oit, &omore) == VELRI_RC_OK && omore) {
                    uint64_t v = 0U;
                    if (velri_json_read_u64(&r, &v) != VELRI_RC_OK || oi >= 2U) {
                        free(canon);
                        return VELRI_RC_ERR_INVALID;
                    }
                    if (oi == 0U) {
                        off_start = v;
                    } else {
                        off_end = v;
                    }
                    oi++;
                }
                if (oi != 2U) {
                    free(canon);
                    return VELRI_RC_ERR_INVALID;
                }
                has_offsets = true;
            } else if (velri_json_skip(&r) != VELRI_RC_OK) {
                free(canon);
                return VELRI_RC_ERR_INVALID;
            }
        }
        if (tst != VELRI_RC_OK || !has_dtype || !has_shape || !has_offsets ||
            off_end < off_start || off_end > (uint64_t)sh->data_size) {
            free(canon);
            velri_set_errf(err_msg, err_cap, "exl3: malformed tensor header in '%s'", sh->path);
            return VELRI_RC_ERR_INVALID;
        }
        /* Validate exact byte count matches product(dims) * item_bytes. */
        uint64_t elems = 1U;
        for (uint32_t d = 0U; d < t.rank; ++d) {
            if (t.dims[d] > 0U && elems > UINT64_MAX / (uint64_t)t.dims[d]) {
                free(canon);
                return VELRI_RC_ERR_OVERFLOW;
            }
            elems *= (uint64_t)t.dims[d];
        }
        if (item_bytes > 0U && elems > UINT64_MAX / (uint64_t)item_bytes) {
            free(canon);
            return VELRI_RC_ERR_OVERFLOW;
        }
        uint64_t expected_bytes = elems * (uint64_t)item_bytes;
        uint64_t actual_bytes = off_end - off_start;
        if (actual_bytes != expected_bytes || actual_bytes > (uint64_t)SIZE_MAX) {
            free(canon);
            velri_set_errf(err_msg, err_cap, "exl3: tensor byte size mismatch in '%s'", sh->path);
            return VELRI_RC_ERR_INVALID;
        }
        t.byte_offset = (uint64_t)sh->data_base_off + off_start;
        t.byte_size = (size_t)actual_bytes;
        velri_rc arc = append_raw_tensor(rd, raw_cap, &t);
        if (arc != VELRI_RC_OK) {
            free(canon);
            return arc;
        }
    }
    if (st != VELRI_RC_OK || velri_json_finish(&r) != VELRI_RC_OK) {
        velri_set_errf(err_msg, err_cap, "exl3: truncated safetensors JSON in '%s'", sh->path);
        return VELRI_RC_ERR_INVALID;
    }
    return VELRI_RC_OK;
}

static velri_rc add_shard_file(velri_format_reader *rd, uint32_t *shard_cap, const char *path,
                               char *err_msg, size_t err_cap) {
    /* Deduplicate shard paths. */
    for (uint32_t i = 0U; i < rd->num_shards; ++i) {
        if (strcmp(rd->shards[i].path, path) == 0) {
            return VELRI_RC_OK;
        }
    }
    if (rd->num_shards >= EXL3_MAX_SHARDS) {
        velri_set_errf(err_msg, err_cap, "exl3: too many safetensors shards (> %u)",
                       (unsigned)EXL3_MAX_SHARDS);
        return VELRI_RC_ERR_OVERFLOW;
    }
    if (rd->num_shards == *shard_cap) {
        uint32_t ncap = (*shard_cap == 0U) ? 8U : (*shard_cap * 2U);
        exl3_shard *nb = (exl3_shard *)realloc(rd->shards, (size_t)ncap * sizeof(*nb));
        if (!nb) {
            return VELRI_RC_ERR_NOMEM;
        }
        rd->shards = nb;
        *shard_cap = ncap;
    }
    velri_sys_mmap *map = nullptr;
    char io_err[256] = {0};
    velri_sys_mmap_status ms = velri_sys_mmap_open_ro(path, &map, io_err, sizeof(io_err));
    if (ms != VELRI_SYS_MMAP_OK) {
        velri_set_errf(err_msg, err_cap, "exl3: failed opening shard '%s': %s", path,
                       io_err[0] ? io_err : "mmap error");
        return VELRI_RC_ERR_IO;
    }
    char *dup = exl3_strdup(path);
    if (!dup) {
        velri_sys_mmap_close(map);
        return VELRI_RC_ERR_NOMEM;
    }
    exl3_shard *sh = &rd->shards[rd->num_shards++];
    memset(sh, 0, sizeof(*sh));
    sh->path = dup;
    sh->map = map;
    return VELRI_RC_OK;
}

static velri_rc collect_shards_from_index(velri_format_reader *rd, const char *dir_path,
                                          const char *idx_path, uint32_t *shard_cap, char *err_msg,
                                          size_t err_cap) {
    velri_sys_mmap *imap = nullptr;
    char io_err[256] = {0};
    if (velri_sys_mmap_open_ro(idx_path, &imap, io_err, sizeof(io_err)) != VELRI_SYS_MMAP_OK) {
        velri_set_errf(err_msg, err_cap, "exl3: failed opening index '%s': %s", idx_path, io_err);
        return VELRI_RC_ERR_IO;
    }
    velri_json_reader r;
    velri_json_init(&r, (const char *)velri_sys_mmap_data(imap), velri_sys_mmap_size(imap));
    velri_json_iter it;
    velri_rc rc = VELRI_RC_OK;
    if (velri_json_begin_object(&r, &it) != VELRI_RC_OK) {
        velri_set_errf(err_msg, err_cap, "exl3: invalid index JSON: %s", r.err_msg);
        rc = VELRI_RC_ERR_INVALID;
        goto done;
    }
    bool found_wm = false;
    bool more = false;
    velri_json_str k;
    while ((rc = velri_json_next_member(&r, &it, &k, &more)) == VELRI_RC_OK && more) {
        if (velri_json_str_eq(k, "weight_map")) {
            found_wm = true;
            velri_json_iter wit;
            if (velri_json_begin_object(&r, &wit) != VELRI_RC_OK) {
                velri_set_errf(err_msg, err_cap, "exl3: invalid weight_map in index JSON");
                rc = VELRI_RC_ERR_INVALID;
                goto done;
            }
            bool wmore = false;
            velri_json_str wk;
            while ((rc = velri_json_next_member(&r, &wit, &wk, &wmore)) == VELRI_RC_OK && wmore) {
                char fname[512] = {0};
                size_t flen = 0U;
                if (velri_json_read_string_buf(&r, fname, sizeof(fname), &flen) != VELRI_RC_OK) {
                    velri_set_errf(err_msg, err_cap, "exl3: invalid shard filename in weight_map");
                    rc = VELRI_RC_ERR_INVALID;
                    goto done;
                }
                char full[EXL3_PATH_MAX];
                if (!join_dir_file(dir_path, fname, full, sizeof(full))) {
                    velri_set_errf(err_msg, err_cap, "exl3: unsafe shard filename '%s'", fname);
                    rc = VELRI_RC_ERR_INVALID;
                    goto done;
                }
                rc = add_shard_file(rd, shard_cap, full, err_msg, err_cap);
                if (rc != VELRI_RC_OK) {
                    goto done;
                }
            }
            if (rc != VELRI_RC_OK) {
                goto done;
            }
        } else if (velri_json_skip(&r) != VELRI_RC_OK) {
            rc = VELRI_RC_ERR_INVALID;
            goto done;
        }
    }
    if (rc == VELRI_RC_OK && (!found_wm || rd->num_shards == 0U)) {
        velri_set_errf(err_msg, err_cap, "exl3: weight_map missing or empty in index JSON");
        rc = VELRI_RC_ERR_INVALID;
    }
done:
    velri_sys_mmap_close(imap);
    return rc;
}

static void map_optional_sidecar(const char *dir_path, const char *filename,
                                 velri_sys_mmap **out_map, const char **out_ptr, size_t *out_len) {
    char p[EXL3_PATH_MAX];
    if (!join_dir_file(dir_path, filename, p, sizeof(p))) {
        return;
    }
    velri_sys_mmap *m = nullptr;
    if (velri_sys_mmap_open_ro(p, &m, nullptr, 0U) == VELRI_SYS_MMAP_OK) {
        *out_map = m;
        *out_ptr = (const char *)velri_sys_mmap_data(m);
        *out_len = velri_sys_mmap_size(m);
    }
}

/* ---- EXL3 Linear & MoE Indexing ---- */

/* Rank-2 `<key>.trellis` + `<key>.signs` = rotated-group trellis token embedding table. */
static velri_rc index_qembed(velri_format_reader *rd, uint32_t trellis_idx, char *err_msg,
                             size_t err_cap) {
    const exl3_st_tensor *tt = &rd->raw_tensors[trellis_idx];
    const size_t blen = strlen(tt->name) - strlen(".trellis");
    char sname[VELRI_FORMAT_TENSOR_NAME_MAX];
    if (blen + sizeof(".weight") > sizeof(sname)) {
        velri_set_errf(err_msg, err_cap, "exl3: embedding name too long");
        return VELRI_RC_ERR_INVALID;
    }
    (void)snprintf(sname, sizeof(sname), "%.*s.signs", (int)blen, tt->name);
    const uint32_t sidx = exl3_find_raw_tensor(rd, sname);
    const exl3_st_tensor *st = (sidx != UINT32_MAX) ? &rd->raw_tensors[sidx] : nullptr;
    if (!st || st->st_dtype != EXL3_ST_DTYPE_F16 || st->rank != 2U || st->dims[1] != 256U ||
        st->dims[0] == 0U || st->dims[0] > 64U) {
        velri_set_errf(err_msg, err_cap, "exl3: rank-2 '%s' needs F16 [G, 256] '%s'", tt->name,
                       sname);
        return VELRI_RC_ERR_INVALID;
    }
    const size_t groups = st->dims[0];
    const size_t words = tt->dims[1];
    const size_t per = (words % groups == 0U) ? words / groups : 0U;
    const size_t k = (per > 1U && (per - 1U) % 16U == 0U) ? (per - 1U) / 16U : 0U;
    if (k == 0U || k > 8U || tt->dims[0] == 0U || tt->dims[0] > UINT32_MAX) {
        velri_set_errf(err_msg, err_cap, "exl3: invalid trellis embedding shape for '%s'",
                       tt->name);
        return VELRI_RC_ERR_INVALID;
    }
    if (rd->has_qembed) {
        velri_set_errf(err_msg, err_cap, "exl3: multiple trellis embedding tables");
        return VELRI_RC_ERR_INVALID;
    }
    (void)snprintf(rd->qembed.weight_name, sizeof(rd->qembed.weight_name), "%.*s.weight",
                   (int)blen, tt->name);
    rd->qembed.trellis_idx = trellis_idx;
    rd->qembed.signs_idx = sidx;
    rd->qembed.rows = (uint32_t)tt->dims[0];
    rd->qembed.groups = (uint32_t)groups;
    rd->qembed.k_bits = (uint32_t)k;
    rd->qembed.words_per_row = (uint32_t)words;
    /* Shared by materialization and positional reads, independent of placement. */
    const uint16_t *signs = (const uint16_t *)exl3_raw_tensor_ptr(rd, sidx);
    rd->qembed.signs_scaled = malloc(groups * 256U * sizeof(float));
    if (!rd->qembed.signs_scaled) return VELRI_RC_ERR_NOMEM;
    for (size_t j = 0; j < groups * 256U; ++j) {
        rd->qembed.signs_scaled[j] = 0.0625f * velri_f16_to_f32(signs[j]);
    }
    rd->has_qembed = true;
    return VELRI_RC_OK;
}

static velri_rc index_exl3_linears(velri_format_reader *rd, char *err_msg, size_t err_cap) {
    /* Count `.trellis` raw tensors first. */
    uint32_t count = 0U;
    for (uint32_t i = 0U; i < rd->num_raw_tensors; ++i) {
        if (has_suffix(rd->raw_tensors[i].name, ".trellis")) {
            count++;
        }
    }
    if (count == 0U) {
        return VELRI_RC_OK;
    }
    rd->linears = (exl3_linear_entry *)calloc(count, sizeof(*rd->linears));
    if (!rd->linears) {
        return VELRI_RC_ERR_NOMEM;
    }

    for (uint32_t i = 0U; i < rd->num_raw_tensors; ++i) {
        const exl3_st_tensor *tt = &rd->raw_tensors[i];
        if (!has_suffix(tt->name, ".trellis")) {
            continue;
        }
        if ((tt->st_dtype == EXL3_ST_DTYPE_I16 || tt->st_dtype == EXL3_ST_DTYPE_U16) &&
            tt->rank == 2U) {
            velri_rc qrc = index_qembed(rd, i, err_msg, err_cap);
            if (qrc != VELRI_RC_OK) {
                return qrc;
            }
            continue;
        }
        if ((tt->st_dtype != EXL3_ST_DTYPE_I16 && tt->st_dtype != EXL3_ST_DTYPE_U16) ||
            tt->rank != 3U) {
            velri_set_errf(err_msg, err_cap, "exl3: '%s' must be rank-3 I16/U16 trellis tensor",
                           tt->name);
            return VELRI_RC_ERR_INVALID;
        }
        const size_t tiles_k = tt->dims[0];
        const size_t tiles_n = tt->dims[1];
        const size_t tile_u16 = tt->dims[2];
        if (tiles_k == 0U || tiles_n == 0U || (tiles_k % 8U) != 0U || (tiles_n % 8U) != 0U ||
            (tile_u16 % 8U) != 0U || tiles_k > (UINT32_MAX / 16U) || tiles_n > (UINT32_MAX / 16U)) {
            velri_set_errf(err_msg, err_cap, "exl3: invalid trellis shape on '%s'", tt->name);
            return VELRI_RC_ERR_INVALID;
        }
        const uint32_t in_dim = (uint32_t)(tiles_k * 16U);
        const uint32_t out_dim = (uint32_t)(tiles_n * 16U);
        const uint32_t k2 = (uint32_t)(tile_u16 / 8U);

        size_t base_len = strlen(tt->name) - 8U; /* strip ".trellis" */
        char *base = exl3_strndup(tt->name, base_len);
        if (!base) {
            return VELRI_RC_ERR_NOMEM;
        }

        char aux[VELRI_FORMAT_TENSOR_NAME_MAX + 64U];
        uint32_t cb = EXL3_CB_3INST;
        if (snprintf(aux, sizeof(aux), "%s.mul1", base) < (int)sizeof(aux) &&
            exl3_find_raw_tensor(rd, aux) != UINT32_MAX) {
            cb = EXL3_CB_MUL1;
        } else if (snprintf(aux, sizeof(aux), "%s.mcg", base) < (int)sizeof(aux) &&
                   exl3_find_raw_tensor(rd, aux) != UINT32_MAX) {
            cb = EXL3_CB_MCG;
        }
        if (!exl3_k2_is_valid(k2, cb)) {
            free(base);
            velri_set_errf(err_msg, err_cap, "exl3: unsupported bitrate k2=%u for cb=%u on '%s'",
                           k2, cb, tt->name);
            return VELRI_RC_ERR_UNSUPPORTED;
        }

        uint32_t suh_idx = UINT32_MAX;
        uint32_t su_idx = UINT32_MAX;
        uint32_t svh_idx = UINT32_MAX;
        uint32_t sv_idx = UINT32_MAX;
        if (snprintf(aux, sizeof(aux), "%s.suh", base) < (int)sizeof(aux)) {
            suh_idx = exl3_find_raw_tensor(rd, aux);
        }
        if (suh_idx == UINT32_MAX && snprintf(aux, sizeof(aux), "%s.su", base) < (int)sizeof(aux)) {
            su_idx = exl3_find_raw_tensor(rd, aux);
        }
        if (snprintf(aux, sizeof(aux), "%s.svh", base) < (int)sizeof(aux)) {
            svh_idx = exl3_find_raw_tensor(rd, aux);
        }
        if (svh_idx == UINT32_MAX && snprintf(aux, sizeof(aux), "%s.sv", base) < (int)sizeof(aux)) {
            sv_idx = exl3_find_raw_tensor(rd, aux);
        }
        if ((suh_idx == UINT32_MAX && su_idx == UINT32_MAX) ||
            (svh_idx == UINT32_MAX && sv_idx == UINT32_MAX)) {
            free(base);
            velri_set_errf(err_msg, err_cap, "exl3: '%s' missing suh/su or svh/sv vectors",
                           tt->name);
            return VELRI_RC_ERR_INVALID;
        }
        /* Validate suh/su and svh/sv shapes and dtypes. */
        if (suh_idx != UINT32_MAX) {
            const exl3_st_tensor *s = &rd->raw_tensors[suh_idx];
            if (s->st_dtype != EXL3_ST_DTYPE_F16 || s->rank != 1U || s->dims[0] != in_dim) {
                free(base);
                velri_set_errf(err_msg, err_cap, "exl3: invalid suh tensor for '%s'", tt->name);
                return VELRI_RC_ERR_INVALID;
            }
        } else {
            const exl3_st_tensor *s = &rd->raw_tensors[su_idx];
            if ((s->st_dtype != EXL3_ST_DTYPE_I16 && s->st_dtype != EXL3_ST_DTYPE_U16) ||
                s->rank != 1U || s->dims[0] != (size_t)(in_dim / 16U)) {
                free(base);
                velri_set_errf(err_msg, err_cap, "exl3: invalid su bitfield for '%s'", tt->name);
                return VELRI_RC_ERR_INVALID;
            }
        }
        if (svh_idx != UINT32_MAX) {
            const exl3_st_tensor *s = &rd->raw_tensors[svh_idx];
            if (s->st_dtype != EXL3_ST_DTYPE_F16 || s->rank != 1U || s->dims[0] != out_dim) {
                free(base);
                velri_set_errf(err_msg, err_cap, "exl3: invalid svh tensor for '%s'", tt->name);
                return VELRI_RC_ERR_INVALID;
            }
        } else {
            const exl3_st_tensor *s = &rd->raw_tensors[sv_idx];
            if ((s->st_dtype != EXL3_ST_DTYPE_I16 && s->st_dtype != EXL3_ST_DTYPE_U16) ||
                s->rank != 1U || s->dims[0] != (size_t)(out_dim / 16U)) {
                free(base);
                velri_set_errf(err_msg, err_cap, "exl3: invalid sv bitfield for '%s'", tt->name);
                return VELRI_RC_ERR_INVALID;
            }
        }

        exl3_linear_entry *e = &rd->linears[rd->num_linears];
        e->base_name = base;
        e->trellis_idx = i;
        e->suh_idx = suh_idx;
        e->svh_idx = svh_idx;
        e->su_idx = su_idx;
        e->sv_idx = sv_idx;
        e->in_dim = in_dim;
        e->out_dim = out_dim;
        e->k2 = k2;
        e->cb = cb;

        size_t wlen = base_len + 8U;
        e->logical_weight_name = (char *)malloc(wlen);
        e->trellis_name = (char *)malloc(base_len + 9U);
        e->suh_name = (char *)malloc(base_len + 5U);
        e->svh_name = (char *)malloc(base_len + 5U);
        if (!e->logical_weight_name || !e->trellis_name || !e->suh_name || !e->svh_name) {
            return VELRI_RC_ERR_NOMEM;
        }
        snprintf(e->logical_weight_name, wlen, "%s.weight", base);
        snprintf(e->trellis_name, base_len + 9U, "%s.trellis", base);
        snprintf(e->suh_name, base_len + 5U, "%s.suh", base);
        snprintf(e->svh_name, base_len + 5U, "%s.svh", base);
        rd->num_linears++;
    }

    if (!exl3_hash_alloc(rd->num_linears, &rd->linear_by_weight_hash, &rd->linear_hash_mask)) {
        return VELRI_RC_ERR_NOMEM;
    }
    for (uint32_t i = 0U; i < rd->num_linears; ++i) {
        exl3_hash_insert(rd->linear_by_weight_hash, rd->linear_hash_mask,
                         rd->linears[i].logical_weight_name, i);
    }
    return VELRI_RC_OK;
}

static bool parse_expert_linear_name(const char *base_name, char *out_prefix, size_t prefix_cap,
                                     uint32_t *out_expert_id, char *out_proj, size_t proj_cap) {
    const char *needle = ".experts.";
    const char *pos = strstr(base_name, needle);
    if (!pos) {
        return false;
    }
    size_t plen = (size_t)(pos - base_name) + 8U; /* include ".experts" */
    if (plen >= prefix_cap) {
        return false;
    }
    const char *p = pos + 9U; /* after ".experts." */
    if (!isdigit((unsigned char)*p)) {
        return false;
    }
    uint64_t eid = 0U;
    while (isdigit((unsigned char)*p)) {
        eid = eid * 10U + (uint64_t)(*p - '0');
        if (eid > 65535U) {
            return false;
        }
        p++;
    }
    if (*p != '.' || p[1] == '\0') {
        return false;
    }
    p++;
    if (strchr(p, '.') != nullptr) {
        return false;
    }
    size_t proj_len = strlen(p);
    if (proj_len >= proj_cap) {
        return false;
    }
    memcpy(out_prefix, base_name, plen);
    out_prefix[plen] = '\0';
    memcpy(out_proj, p, proj_len + 1U);
    *out_expert_id = (uint32_t)eid;
    return true;
}

/* Synthesize a fused `gate_up_proj` group (`2E` slabs: gate experts then up experts) for every
 * `<prefix>.{gate,up}_proj` pair of equal shape so the MoE gate+up GEMV runs as one dispatch. */
static velri_rc synthesize_fused_gate_up_groups(velri_format_reader *rd) {
    const uint32_t base_groups = rd->num_moe_groups;
    for (uint32_t gi = 0U; gi < base_groups; ++gi) {
        const exl3_moe_group *gg = &rd->moe_groups[gi];
        if (strcmp(gg->proj_name, "gate_proj") != 0) {
            continue;
        }
        const exl3_moe_group *ug = exl3_find_moe_group(rd, gg->prefix, "up_proj", gg->num_experts);
        if (!ug || ug->in_dim != gg->in_dim || ug->out_dim != gg->out_dim ||
            exl3_find_moe_group(rd, gg->prefix, "gate_up_proj", gg->num_experts) != nullptr) {
            continue;
        }
        const uint32_t ne = gg->num_experts;
        uint32_t *ids = (uint32_t *)malloc((size_t)ne * 2U * sizeof(*ids));
        if (!ids) {
            return VELRI_RC_ERR_NOMEM;
        }
        memcpy(ids, gg->linear_ids, (size_t)ne * sizeof(*ids));
        memcpy(ids + ne, ug->linear_ids, (size_t)ne * sizeof(*ids));
        exl3_moe_group *g = &rd->moe_groups[rd->num_moe_groups];
        memset(g, 0, sizeof(*g));
        g->prefix = exl3_strdup(gg->prefix);
        g->proj_name = exl3_strdup("gate_up_proj");
        const size_t ncap = strlen(gg->prefix) + 48U;
        g->trellis_vname = (char *)malloc(ncap);
        g->scales_vname = (char *)malloc(ncap);
        g->meta_vname = (char *)malloc(ncap);
        g->fallback_vname = (char *)malloc(ncap);
        g->linear_ids = ids;
        rd->num_moe_groups++;
        if (!g->prefix || !g->proj_name || !g->trellis_vname || !g->scales_vname ||
            !g->meta_vname || !g->fallback_vname) {
            return VELRI_RC_ERR_NOMEM;
        }
        snprintf(g->trellis_vname, ncap, "%s.gate_up_proj.exl3_trellis", g->prefix);
        snprintf(g->scales_vname, ncap, "%s.gate_up_proj.exl3_scales", g->prefix);
        snprintf(g->meta_vname, ncap, "%s.gate_up_proj.exl3_meta", g->prefix);
        snprintf(g->fallback_vname, ncap, "%s.gate_up_proj.exl3_f32", g->prefix);
        g->num_experts = 2U * ne;
        g->in_dim = gg->in_dim;
        g->out_dim = gg->out_dim;
        g->is_fused_gate_up = true;
        g->total_trellis_bytes = gg->total_trellis_bytes + ug->total_trellis_bytes;
    }
    return VELRI_RC_OK;
}

static velri_rc index_exl3_moe_groups(velri_format_reader *rd) {
    /* Discover all unique `(prefix, proj_name)` pairs among expert linear entries. */
    typedef struct {
        char prefix[128];
        char proj[64];
        uint32_t max_e;
        uint32_t count;
    } moe_cand;

    moe_cand *cands = nullptr;
    uint32_t num_cands = 0U;
    uint32_t cap_cands = 0U;

    for (uint32_t i = 0U; i < rd->num_linears; ++i) {
        char pref[128];
        char proj[64];
        uint32_t eid = 0U;
        if (!parse_expert_linear_name(rd->linears[i].base_name, pref, sizeof(pref), &eid, proj,
                                      sizeof(proj))) {
            continue;
        }
        uint32_t found = UINT32_MAX;
        for (uint32_t c = 0U; c < num_cands; ++c) {
            if (strcmp(cands[c].prefix, pref) == 0 && strcmp(cands[c].proj, proj) == 0) {
                found = c;
                break;
            }
        }
        if (found == UINT32_MAX) {
            if (num_cands == cap_cands) {
                uint32_t nc = (cap_cands == 0U) ? 16U : (cap_cands * 2U);
                moe_cand *nb = (moe_cand *)realloc(cands, (size_t)nc * sizeof(*nb));
                if (!nb) {
                    free(cands);
                    return VELRI_RC_ERR_NOMEM;
                }
                cands = nb;
                cap_cands = nc;
            }
            moe_cand *mc = &cands[num_cands++];
            memcpy(mc->prefix, pref, sizeof(mc->prefix));
            memcpy(mc->proj, proj, sizeof(mc->proj));
            mc->max_e = eid;
            mc->count = 1U;
        } else {
            if (eid > cands[found].max_e) {
                cands[found].max_e = eid;
            }
            cands[found].count++;
        }
    }

    if (num_cands == 0U) {
        free(cands);
        return VELRI_RC_OK;
    }

    /* Room for every candidate plus one synthesized fused `gate_up_proj` per gate/up pair. */
    rd->moe_groups =
        (exl3_moe_group *)calloc((size_t)num_cands + num_cands / 2U, sizeof(*rd->moe_groups));
    if (!rd->moe_groups) {
        free(cands);
        return VELRI_RC_ERR_NOMEM;
    }

    for (uint32_t c = 0U; c < num_cands; ++c) {
        const uint32_t ne = cands[c].max_e + 1U;
        if (cands[c].count != ne || ne == 0U) {
            continue;
        }
        uint32_t *ids = (uint32_t *)malloc((size_t)ne * sizeof(*ids));
        if (!ids) {
            free(cands);
            return VELRI_RC_ERR_NOMEM;
        }
        for (uint32_t e = 0U; e < ne; ++e) {
            ids[e] = UINT32_MAX;
        }
        bool ok = true;
        uint32_t in_dim = 0U;
        uint32_t out_dim = 0U;
        uint64_t total_bytes = 0U;
        for (uint32_t e = 0U; e < ne; ++e) {
            char wname[256];
            if (snprintf(wname, sizeof(wname), "%s.%u.%s.weight", cands[c].prefix, e,
                         cands[c].proj) >= (int)sizeof(wname)) {
                ok = false;
                break;
            }
            const exl3_linear_entry *le = exl3_find_linear_by_weight(rd, wname);
            if (!le) {
                ok = false;
                break;
            }
            if (e == 0U) {
                in_dim = le->in_dim;
                out_dim = le->out_dim;
            } else if (le->in_dim != in_dim || le->out_dim != out_dim) {
                ok = false;
                break;
            }
            ids[e] = (uint32_t)(le - rd->linears);
            uint64_t eb = (uint64_t)rd->raw_tensors[le->trellis_idx].byte_size;
            /* Keep every expert's trellis slice 16-byte aligned in the stacked buffer. */
            eb = (eb + 15ULL) & ~15ULL;
            total_bytes += eb;
        }
        if (!ok) {
            free(ids);
            continue;
        }
        exl3_moe_group *g = &rd->moe_groups[rd->num_moe_groups];
        g->prefix = exl3_strdup(cands[c].prefix);
        g->proj_name = exl3_strdup(cands[c].proj);
        size_t ncap = strlen(cands[c].prefix) + strlen(cands[c].proj) + 32U;
        g->trellis_vname = (char *)malloc(ncap);
        g->scales_vname = (char *)malloc(ncap);
        g->meta_vname = (char *)malloc(ncap);
        g->fallback_vname = (char *)malloc(ncap);
        if (!g->prefix || !g->proj_name || !g->trellis_vname || !g->scales_vname ||
            !g->meta_vname || !g->fallback_vname) {
            free(ids);
            free(cands);
            return VELRI_RC_ERR_NOMEM;
        }
        snprintf(g->trellis_vname, ncap, "%s.%s.exl3_trellis", g->prefix, g->proj_name);
        snprintf(g->scales_vname, ncap, "%s.%s.exl3_scales", g->prefix, g->proj_name);
        snprintf(g->meta_vname, ncap, "%s.%s.exl3_meta", g->prefix, g->proj_name);
        snprintf(g->fallback_vname, ncap, "%s.%s.exl3_f32", g->prefix, g->proj_name);
        g->num_experts = ne;
        g->in_dim = in_dim;
        g->out_dim = out_dim;
        g->is_fused_gate_up = false;
        g->linear_ids = ids;
        g->total_trellis_bytes = total_bytes;
        rd->num_moe_groups++;
    }
    free(cands);
    return synthesize_fused_gate_up_groups(rd);
}

static bool map_st_to_format_dtype(exl3_st_dtype st, velri_format_raw_dtype *out_raw,
                                   velri_type *out_type) {
    switch (st) {
    case EXL3_ST_DTYPE_F32:
        *out_raw = VELRI_FMT_DTYPE_F32;
        *out_type = VELRI_TYPE_F32;
        return true;
    case EXL3_ST_DTYPE_F16:
        *out_raw = VELRI_FMT_DTYPE_F16;
        *out_type = VELRI_TYPE_F16;
        return true;
    case EXL3_ST_DTYPE_BF16:
        *out_raw = VELRI_FMT_DTYPE_BF16;
        *out_type = VELRI_TYPE_BF16;
        return true;
    case EXL3_ST_DTYPE_I32:
        *out_raw = VELRI_FMT_DTYPE_I32;
        *out_type = VELRI_TYPE_F32;
        return true;
    case EXL3_ST_DTYPE_I8:
        *out_raw = VELRI_FMT_DTYPE_I8;
        *out_type = VELRI_TYPE_W8A8;
        return true;
    case EXL3_ST_DTYPE_U8:
        *out_raw = VELRI_FMT_DTYPE_U8;
        *out_type = VELRI_TYPE_W8A8;
        return true;
    default:
        return false;
    }
}

static velri_rc build_exposed_table(velri_format_reader *rd) {
    /* Expose all regular dense tensors (F32/F16/BF16/I32/I8/U8) plus raw EXL3 auxiliary
     * tensors (`.trellis` exposed as U8 byte buffer, `.suh`/`.svh` as F16) so the generic
     * weight binder can upload dense weights and EXL3 weights seamlessly. */
    uint32_t cap = rd->num_raw_tensors;
    if (cap == 0U) {
        return VELRI_RC_OK;
    }
    rd->exposed = (exl3_exposed_tensor *)calloc(cap, sizeof(*rd->exposed));
    if (!rd->exposed) {
        return VELRI_RC_ERR_NOMEM;
    }

    for (uint32_t i = 0U; i < rd->num_raw_tensors; ++i) {
        const exl3_st_tensor *t = &rd->raw_tensors[i];
        if (strlen(t->name) >= VELRI_FORMAT_TENSOR_NAME_MAX) {
            continue;
        }
        if (rd->has_qembed && (i == rd->qembed.trellis_idx || i == rd->qembed.signs_idx)) {
            continue;
        }
        velri_format_raw_dtype rdt = VELRI_FMT_DTYPE_U8;
        velri_type vty = VELRI_TYPE_F32;
        bool is_trellis = has_suffix(t->name, ".trellis");
        if (is_trellis) {
            /* Expose `.trellis` as flat 1D U8 payload for direct zero-copy upload to VRAM/RAM. */
            exl3_exposed_tensor *ex = &rd->exposed[rd->num_exposed++];
            ex->logical_name = t->name;
            ex->raw_idx = i;
            snprintf(ex->desc.name, sizeof(ex->desc.name), "%s", t->name);
            ex->desc.type = VELRI_TYPE_W8A8;
            ex->desc.raw_dtype = VELRI_FMT_DTYPE_U8;
            ex->desc.rank = 1U;
            ex->desc.dims[0] = t->byte_size;
            ex->desc.shard_index = t->shard_idx;
            ex->desc.byte_offset = t->byte_offset;
            ex->desc.byte_size = t->byte_size;
            continue;
        }
        if (has_suffix(t->name, ".mul1") || has_suffix(t->name, ".mcg") ||
            has_suffix(t->name, ".su") || has_suffix(t->name, ".sv")) {
            continue;
        }
        if (!map_st_to_format_dtype(t->st_dtype, &rdt, &vty)) {
            continue;
        }
        exl3_exposed_tensor *ex = &rd->exposed[rd->num_exposed++];
        ex->logical_name = t->name;
        ex->raw_idx = i;
        snprintf(ex->desc.name, sizeof(ex->desc.name), "%s", t->name);
        ex->desc.type = vty;
        ex->desc.raw_dtype = rdt;
        ex->desc.rank = t->rank;
        for (uint32_t d = 0U; d < t->rank; ++d) {
            ex->desc.dims[d] = t->dims[d];
        }
        ex->desc.shard_index = t->shard_idx;
        ex->desc.byte_offset = t->byte_offset;
        ex->desc.byte_size = t->byte_size;
    }

    if (!exl3_hash_alloc(rd->num_exposed, &rd->exposed_hash, &rd->exposed_hash_mask)) {
        return VELRI_RC_ERR_NOMEM;
    }
    for (uint32_t i = 0U; i < rd->num_exposed; ++i) {
        exl3_hash_insert(rd->exposed_hash, rd->exposed_hash_mask, rd->exposed[i].logical_name, i);
    }
    return VELRI_RC_OK;
}

velri_rc exl3_load_container(velri_format_reader *rd, const char *path, char *err_msg,
                             size_t err_cap) {
    rd->root_path = exl3_strdup(path);
    if (!rd->root_path) {
        return VELRI_RC_ERR_NOMEM;
    }
    rd->meta.container_path = rd->root_path;

    uint8_t probe_buf[16] = {0};
    size_t nread = 0U;
    velri_sys_io_status ist =
        velri_sys_read_file_prefix(path, probe_buf, sizeof(probe_buf), &nread, nullptr, 0U);
    rd->is_dir = (ist == VELRI_SYS_IO_ERR_IS_DIR);

    uint32_t shard_cap = 0U;
    velri_rc rc = VELRI_RC_OK;

    if (rd->is_dir) {
        map_optional_sidecar(path, "config.json", &rd->config_map, &rd->meta.config_json,
                             &rd->meta.config_len);
        map_optional_sidecar(path, "tokenizer.json", &rd->tokenizer_map, &rd->meta.tokenizer_json,
                             &rd->meta.tokenizer_len);
        map_optional_sidecar(path, "tokenizer_config.json", &rd->tokenizer_cfg_map,
                             &rd->meta.tokenizer_config_json, &rd->meta.tokenizer_config_len);
        map_optional_sidecar(path, "generation_config.json", &rd->gen_cfg_map,
                             &rd->meta.generation_config_json, &rd->meta.generation_config_len);
        map_optional_sidecar(path, "chat_template.jinja", &rd->chat_tmpl_map,
                             &rd->meta.chat_template, &rd->meta.chat_template_len);

        char idx_path[EXL3_PATH_MAX];
        char st_path[EXL3_PATH_MAX];
        if (!join_dir_file(path, "model.safetensors.index.json", idx_path, sizeof(idx_path)) ||
            !join_dir_file(path, "model.safetensors", st_path, sizeof(st_path))) {
            velri_set_errf(err_msg, err_cap, "exl3: path too long");
            return VELRI_RC_ERR_INVALID;
        }
        if (file_exists_regular(idx_path)) {
            rc = collect_shards_from_index(rd, path, idx_path, &shard_cap, err_msg, err_cap);
        } else if (file_exists_regular(st_path)) {
            rc = add_shard_file(rd, &shard_cap, st_path, err_msg, err_cap);
        } else {
            velri_set_errf(err_msg, err_cap,
                           "exl3: directory '%s' missing model.safetensors[.index.json]", path);
            rc = VELRI_RC_ERR_INVALID;
        }
        if (rc != VELRI_RC_OK) {
            return rc;
        }
    } else {
        rc = add_shard_file(rd, &shard_cap, path, err_msg, err_cap);
        if (rc != VELRI_RC_OK) {
            return rc;
        }
    }

    uint32_t raw_cap = 0U;
    for (uint32_t s = 0U; s < rd->num_shards; ++s) {
        rc = parse_safetensors_shard(rd, s, &raw_cap, err_msg, err_cap);
        if (rc != VELRI_RC_OK) {
            return rc;
        }
    }

    if (!exl3_hash_alloc(rd->num_raw_tensors, &rd->raw_hash, &rd->raw_hash_mask)) {
        return VELRI_RC_ERR_NOMEM;
    }
    for (uint32_t i = 0U; i < rd->num_raw_tensors; ++i) {
        exl3_hash_insert(rd->raw_hash, rd->raw_hash_mask, rd->raw_tensors[i].name, i);
    }

    rc = index_exl3_linears(rd, err_msg, err_cap);
    if (rc != VELRI_RC_OK) {
        return rc;
    }
    rc = index_exl3_moe_groups(rd);
    if (rc != VELRI_RC_OK) {
        return rc;
    }
    rc = build_exposed_table(rd);
    if (rc != VELRI_RC_OK) {
        return rc;
    }
    if (rd->is_dir) {
        rc = exl3_load_ngram_sidecar(rd, path, err_msg, err_cap);
        if (rc != VELRI_RC_OK) {
            return rc;
        }
    }

    rd->meta.has_quantized_weights = (rd->num_linears > 0U);
    return VELRI_RC_OK;
}
