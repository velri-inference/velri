#include "formats/vtq/vtq_internal.h"
#include "models/arch_registry.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * `.vtq` v2 Container Reader (`VTQ\0`, little-endian mmap layout):
 *   Offset  0..3   (4 B) : MAGIC         = "VTQ\0"
 *   Offset  4..7   (4 B) : VERSION       = uint32_le(2)
 *   Offset  8..15  (8 B) : header_offset = uint64_le(footer_offset)
 *   Offset 16..23  (8 B) : header_len    = uint64_le(len(json_bytes))
 *   Offset 24..31  (8 B) : data_off      = uint64_le(64) (% 64 == 0)
 *   Offset 32..63  (32B) : reserved      = 0
 *   [data_off .. header_offset)          : 64-byte-aligned raw tensor payloads
 *   [header_offset .. header_offset+len) : UTF-8 JSON footer
 */

enum {
    VTQ_PREFIX_BYTES = 64U,
    VTQ_VERSION_2 = 2U,
    VTQ_MAX_SHARDS = 1024U
};

static const uint8_t k_vtq_magic[4] = {'V', 'T', 'Q', '\0'};

void velri_vtq_set_errf(char *err_msg, size_t err_cap, const char *fmt, ...) {
    if (!err_msg || err_cap == 0U || err_msg[0] != '\0') {
        return;
    }
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err_msg, err_cap, fmt, ap);
    va_end(ap);
    err_msg[err_cap - 1U] = '\0';
}

#define set_errf velri_vtq_set_errf

static void skip_ws(velri_json_reader *r) {
    while (r->pos < r->len) {
        char c = r->data[r->pos];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            r->pos++;
        } else {
            break;
        }
    }
}

static velri_rc capture_json_slice(velri_json_reader *r, const char **out_ptr, size_t *out_len,
                                    char *err_msg, size_t err_cap, const char *field_name) {
    skip_ws(r);
    size_t start = r->pos;
    velri_status st = velri_json_skip(r);
    if (st != VELRI_OK) {
        set_errf(err_msg, err_cap, "vtq: invalid JSON in '%s': %s", field_name, r->err_msg);
        return (st == VELRI_ERR_OVERFLOW) ? VELRI_RC_ERR_OVERFLOW : VELRI_RC_ERR_INVALID;
    }
    if (r->pos <= start) {
        set_errf(err_msg, err_cap, "vtq: empty JSON in '%s'", field_name);
        return VELRI_RC_ERR_INVALID;
    }
    *out_ptr = r->data + start;
    *out_len = r->pos - start;
    return VELRI_RC_OK;
}

static bool parse_dtype_str(const char *s, velri_format_raw_dtype *out_raw, velri_type *out_type,
                            size_t *out_item_bytes) {
    if (strcmp(s, "f32") == 0) {
        *out_raw = VELRI_FMT_DTYPE_F32;
        *out_type = VELRI_TYPE_F32;
        *out_item_bytes = 4U;
        return true;
    }
    if (strcmp(s, "f16") == 0) {
        *out_raw = VELRI_FMT_DTYPE_F16;
        *out_type = VELRI_TYPE_F16;
        *out_item_bytes = 2U;
        return true;
    }
    if (strcmp(s, "bf16") == 0) {
        *out_raw = VELRI_FMT_DTYPE_BF16;
        *out_type = VELRI_TYPE_BF16;
        *out_item_bytes = 2U;
        return true;
    }
    if (strcmp(s, "i32") == 0) {
        *out_raw = VELRI_FMT_DTYPE_I32;
        *out_type = VELRI_TYPE_F32;
        *out_item_bytes = 4U;
        return true;
    }
    if (strcmp(s, "i8") == 0) {
        *out_raw = VELRI_FMT_DTYPE_I8;
        *out_type = VELRI_TYPE_W8A8;
        *out_item_bytes = 1U;
        return true;
    }
    if (strcmp(s, "u8") == 0) {
        *out_raw = VELRI_FMT_DTYPE_U8;
        *out_type = VELRI_TYPE_W8A8;
        *out_item_bytes = 1U;
        return true;
    }
    return false;
}

bool velri_vtq_has_suffix(const char *s, const char *suffix) {
    size_t sl = strlen(s);
    size_t fl = strlen(suffix);
    return sl >= fl && memcmp(s + sl - fl, suffix, fl) == 0;
}

#define has_suffix velri_vtq_has_suffix

static velri_rc add_tensor_entry(struct velri_format_reader *rd, const velri_format_tensor_desc *td,
                                 uint32_t shard_idx, char *err_msg, size_t err_cap) {
    if (rd->num_tensors == rd->cap_tensors) {
        if (rd->cap_tensors > UINT32_MAX / 2U) {
            return VELRI_RC_ERR_OVERFLOW;
        }
        uint32_t nc = rd->cap_tensors ? rd->cap_tensors * 2U : 128U;
        vtq_tensor_entry *nt =
            (vtq_tensor_entry *)realloc(rd->tensors, (size_t)nc * sizeof(*rd->tensors));
        if (!nt) {
            set_errf(err_msg, err_cap, "vtq: out of memory allocating tensor table");
            return VELRI_RC_ERR_NOMEM;
        }
        rd->tensors = nt;
        rd->cap_tensors = nc;
    }
    vtq_tensor_entry *ent = &rd->tensors[rd->num_tensors++];
    ent->desc = *td;
    ent->shard_idx = shard_idx;
    return VELRI_RC_OK;
}

static velri_rc build_tensor_hash(struct velri_format_reader *rd, char *err_msg, size_t err_cap) {
    uint32_t cap = 64U;
    while (cap < rd->num_tensors * 2U) {
        if (cap > UINT32_MAX / 2U) {
            return VELRI_RC_ERR_OVERFLOW;
        }
        cap *= 2U;
    }
    uint32_t *buckets = (uint32_t *)calloc((size_t)cap, sizeof(uint32_t));
    if (!buckets) {
        set_errf(err_msg, err_cap, "vtq: out of memory allocating tensor hash");
        return VELRI_RC_ERR_NOMEM;
    }
    uint32_t mask = cap - 1U;
    for (uint32_t i = 0U; i < rd->num_tensors; ++i) {
        const char *name = rd->tensors[i].desc.name;
        uint32_t slot = velri_fnv1a_32(name) & mask;
        while (buckets[slot] != 0U) {
            if (strcmp(rd->tensors[buckets[slot] - 1U].desc.name, name) == 0) {
                free(buckets);
                set_errf(err_msg, err_cap, "vtq: duplicate tensor '%s'", name);
                return VELRI_RC_ERR_INVALID;
            }
            slot = (slot + 1U) & mask;
        }
        buckets[slot] = i + 1U;
    }
    rd->hash_buckets = buckets;
    rd->hash_cap = cap;
    return VELRI_RC_OK;
}

static velri_rc parse_single_tensor(velri_json_reader *r, struct velri_format_reader *rd,
                                    uint32_t shard_idx, const char *name, char *err_msg,
                                    size_t err_cap) {
    enum { SEEN_DTYPE = 1U << 0, SEEN_SHAPE = 1U << 1, SEEN_OFFSET = 1U << 2 };

    velri_json_iter it;
    if (velri_json_begin_object(r, &it) != VELRI_OK) {
        set_errf(err_msg, err_cap, "vtq: tensor '%s': %s", name, r->err_msg);
        return VELRI_RC_ERR_INVALID;
    }

    velri_format_tensor_desc td;
    memset(&td, 0, sizeof(td));
    snprintf(td.name, sizeof(td.name), "%s", name);
    size_t item_bytes = 0U;
    uint64_t rel_off = 0U;
    uint32_t seen = 0U;

    bool more = false;
    velri_json_str k;
    velri_status st;
    while ((st = velri_json_next_member(r, &it, &k, &more)) == VELRI_OK && more) {
        if (velri_json_str_eq(k, "dtype")) {
            char dt_str[16];
            size_t dt_len = 0U;
            if (velri_json_read_string_buf(r, dt_str, sizeof(dt_str), &dt_len) != VELRI_OK ||
                !parse_dtype_str(dt_str, &td.raw_dtype, &td.type, &item_bytes)) {
                set_errf(err_msg, err_cap, "vtq: unsupported dtype on tensor '%s'", name);
                return VELRI_RC_ERR_UNSUPPORTED;
            }
            seen |= SEEN_DTYPE;
        } else if (velri_json_str_eq(k, "shape")) {
            velri_json_iter ait;
            if (velri_json_begin_array(r, &ait) != VELRI_OK) {
                set_errf(err_msg, err_cap, "vtq: bad shape array on '%s'", name);
                return VELRI_RC_ERR_INVALID;
            }
            bool amore = false;
            while ((st = velri_json_next_elem(r, &ait, &amore)) == VELRI_OK && amore) {
                uint64_t dim_v = 0U;
                if (velri_json_read_u64(r, &dim_v) != VELRI_OK || dim_v == 0U ||
                    dim_v > (uint64_t)SIZE_MAX) {
                    set_errf(err_msg, err_cap, "vtq: invalid dimension on '%s'", name);
                    return VELRI_RC_ERR_INVALID;
                }
                if (td.rank >= VELRI_FORMAT_MAX_RANK) {
                    set_errf(err_msg, err_cap, "vtq: tensor '%s' rank > %u", name,
                             (unsigned)VELRI_FORMAT_MAX_RANK);
                    return VELRI_RC_ERR_UNSUPPORTED;
                }
                td.dims[td.rank++] = (size_t)dim_v;
            }
            if (st != VELRI_OK || td.rank == 0U) {
                set_errf(err_msg, err_cap, "vtq: empty or invalid shape on '%s'", name);
                return VELRI_RC_ERR_INVALID;
            }
            seen |= SEEN_SHAPE;
        } else if (velri_json_str_eq(k, "offset")) {
            if (velri_json_read_u64(r, &rel_off) != VELRI_OK) {
                set_errf(err_msg, err_cap, "vtq: invalid offset on '%s'", name);
                return VELRI_RC_ERR_INVALID;
            }
            seen |= SEEN_OFFSET;
        } else {
            if (velri_json_skip(r) != VELRI_OK) {
                set_errf(err_msg, err_cap, "vtq: %s", r->err_msg);
                return VELRI_RC_ERR_INVALID;
            }
        }
    }
    if (st != VELRI_OK || seen != (SEEN_DTYPE | SEEN_SHAPE | SEEN_OFFSET)) {
        set_errf(err_msg, err_cap, "vtq: incomplete tensor metadata for '%s'", name);
        return VELRI_RC_ERR_INVALID;
    }

    size_t elems = 1U;
    for (uint32_t d = 0U; d < td.rank; ++d) {
        if (td.dims[d] > SIZE_MAX / elems) {
            set_errf(err_msg, err_cap, "vtq: byte size overflow on '%s'", name);
            return VELRI_RC_ERR_OVERFLOW;
        }
        elems *= td.dims[d];
    }
    if (elems > SIZE_MAX / item_bytes) {
        set_errf(err_msg, err_cap, "vtq: byte size overflow on '%s'", name);
        return VELRI_RC_ERR_OVERFLOW;
    }
    td.byte_size = elems * item_bytes;
    const vtq_shard *sh = &rd->shards[shard_idx];
    uint64_t data_bytes = sh->header_offset - sh->data_off;
    if ((rel_off % (uint64_t)item_bytes) != 0U) {
        set_errf(err_msg, err_cap, "vtq: tensor '%s' offset %llu not aligned to %zu bytes", name,
                 (unsigned long long)rel_off, item_bytes);
        return VELRI_RC_ERR_INVALID;
    }
    if (rel_off > data_bytes || (uint64_t)td.byte_size > data_bytes - rel_off) {
        set_errf(err_msg, err_cap, "vtq: tensor '%s' payload exceeds data area", name);
        return VELRI_RC_ERR_INVALID;
    }
    if (strcmp(name, VELRI_VTQ_CODECS_TENSOR_NAME) == 0) {
        set_errf(err_msg, err_cap, "vtq: reserved tensor name '%s'", name);
        return VELRI_RC_ERR_INVALID;
    }
    td.shard_index = shard_idx;
    td.byte_offset = sh->data_off + rel_off;

    if (has_suffix(name, ".vtq.data")) {
        rd->meta.has_quantized_weights = true;
    }
    if (has_suffix(name, ".ring.data")) {
        rd->has_ring_tensors = true;
        rd->meta.has_unsupported_ring_weights = true;
    }
    return add_tensor_entry(rd, &td, shard_idx, err_msg, err_cap);
}

static velri_rc parse_tensors_object(velri_json_reader *r, struct velri_format_reader *rd,
                                     uint32_t shard_idx, char *err_msg, size_t err_cap) {
    velri_json_iter it;
    if (velri_json_begin_object(r, &it) != VELRI_OK) {
        set_errf(err_msg, err_cap, "vtq: tensors: %s", r->err_msg);
        return VELRI_RC_ERR_INVALID;
    }
    bool more = false;
    velri_json_str key;
    velri_status st;
    while ((st = velri_json_next_member(r, &it, &key, &more)) == VELRI_OK && more) {
        char name[VELRI_FORMAT_TENSOR_NAME_MAX];
        size_t nlen = 0U;
        velri_status dst = velri_json_str_decode(key, name, sizeof(name), &nlen);
        if (dst != VELRI_OK || memchr(name, '\0', nlen) != nullptr) {
            set_errf(err_msg, err_cap, "vtq: tensor name exceeds %u bytes or has NUL",
                     (unsigned)(VELRI_FORMAT_TENSOR_NAME_MAX - 1U));
            return (dst == VELRI_ERR_OVERFLOW) ? VELRI_RC_ERR_OVERFLOW : VELRI_RC_ERR_INVALID;
        }
        velri_rc rc = parse_single_tensor(r, rd, shard_idx, name, err_msg, err_cap);
        if (rc != VELRI_RC_OK) {
            return rc;
        }
    }
    if (st != VELRI_OK) {
        set_errf(err_msg, err_cap, "vtq: tensors: %s", r->err_msg);
        return VELRI_RC_ERR_INVALID;
    }
    return VELRI_RC_OK;
}

static velri_rc inspect_shard_object(velri_json_reader *r, uint32_t expected_index,
                                     uint32_t expected_count, char *err_msg, size_t err_cap) {
    enum { SEEN_INDEX = 1U << 0, SEEN_COUNT = 1U << 1 };
    velri_json_iter it;
    if (velri_json_begin_object(r, &it) != VELRI_OK) {
        set_errf(err_msg, err_cap, "vtq: shard: %s", r->err_msg);
        return VELRI_RC_ERR_INVALID;
    }
    uint64_t idx = 0U;
    uint64_t cnt = 0U;
    uint32_t seen = 0U;
    bool more = false;
    velri_json_str k;
    velri_status st;
    while ((st = velri_json_next_member(r, &it, &k, &more)) == VELRI_OK && more) {
        if (velri_json_str_eq(k, "index")) {
            if (velri_json_read_u64(r, &idx) != VELRI_OK) {
                set_errf(err_msg, err_cap, "vtq: invalid shard.index");
                return VELRI_RC_ERR_INVALID;
            }
            seen |= SEEN_INDEX;
        } else if (velri_json_str_eq(k, "count")) {
            if (velri_json_read_u64(r, &cnt) != VELRI_OK) {
                set_errf(err_msg, err_cap, "vtq: invalid shard.count");
                return VELRI_RC_ERR_INVALID;
            }
            seen |= SEEN_COUNT;
        } else if (velri_json_skip(r) != VELRI_OK) {
            set_errf(err_msg, err_cap, "vtq: shard: %s", r->err_msg);
            return VELRI_RC_ERR_INVALID;
        }
    }
    if (st != VELRI_OK || seen != (SEEN_INDEX | SEEN_COUNT) ||
        idx != (uint64_t)expected_index || cnt != (uint64_t)expected_count) {
        set_errf(err_msg, err_cap,
                 "vtq: shard metadata mismatch (expected index=%u count=%u, got index=%llu count=%llu)",
                 expected_index, expected_count, (unsigned long long)idx, (unsigned long long)cnt);
        return VELRI_RC_ERR_INVALID;
    }
    return VELRI_RC_OK;
}

static velri_rc parse_vtq_footer(struct velri_format_reader *rd, uint32_t shard_idx, char *err_msg,
                                 size_t err_cap) {
    const vtq_shard *sh = &rd->shards[shard_idx];
    const char *json = (const char *)(sh->base + sh->header_offset);
    velri_json_reader r;
    velri_json_init(&r, json, (size_t)sh->header_len);

    velri_json_iter it;
    if (velri_json_begin_object(&r, &it) != VELRI_OK) {
        set_errf(err_msg, err_cap, "vtq: invalid JSON footer: %s", r.err_msg);
        return VELRI_RC_ERR_INVALID;
    }

    bool more = false;
    velri_json_str key;
    velri_status st;
    velri_rc rc = VELRI_RC_OK;
    while ((st = velri_json_next_member(&r, &it, &key, &more)) == VELRI_OK && more) {
        if (velri_json_str_eq(key, "config")) {
            if (!rd->meta.config_json) {
                rc = capture_json_slice(&r, &rd->meta.config_json, &rd->meta.config_len, err_msg,
                                        err_cap, "config");
            } else if (velri_json_skip(&r) != VELRI_OK) {
                return VELRI_RC_ERR_INVALID;
            }
        } else if (velri_json_str_eq(key, "tokenizer")) {
            if (!rd->meta.tokenizer_json) {
                rc = capture_json_slice(&r, &rd->meta.tokenizer_json, &rd->meta.tokenizer_len,
                                        err_msg, err_cap, "tokenizer");
            } else if (velri_json_skip(&r) != VELRI_OK) {
                return VELRI_RC_ERR_INVALID;
            }
        } else if (velri_json_str_eq(key, "tokenizer_config")) {
            if (!rd->meta.tokenizer_config_json) {
                rc = capture_json_slice(&r, &rd->meta.tokenizer_config_json,
                                        &rd->meta.tokenizer_config_len, err_msg, err_cap,
                                        "tokenizer_config");
            } else if (velri_json_skip(&r) != VELRI_OK) {
                return VELRI_RC_ERR_INVALID;
            }
        } else if (velri_json_str_eq(key, "generation_config")) {
            if (!rd->meta.generation_config_json) {
                rc = capture_json_slice(&r, &rd->meta.generation_config_json,
                                        &rd->meta.generation_config_len, err_msg, err_cap,
                                        "generation_config");
            } else if (velri_json_skip(&r) != VELRI_OK) {
                return VELRI_RC_ERR_INVALID;
            }
        } else if (velri_json_str_eq(key, "chat_template")) {
            if (!rd->meta.chat_template && velri_json_peek(&r) == VELRI_JSON_STRING) {
                velri_json_str cts;
                if (velri_json_read_string(&r, &cts) != VELRI_OK) {
                    set_errf(err_msg, err_cap, "vtq: chat_template: %s", r.err_msg);
                    return VELRI_RC_ERR_INVALID;
                }
                size_t cap = cts.len + 1U;
                char *buf = (char *)malloc(cap);
                if (!buf) {
                    return VELRI_RC_ERR_NOMEM;
                }
                size_t dec_len = 0U;
                if (velri_json_str_decode(cts, buf, cap, &dec_len) != VELRI_OK) {
                    free(buf);
                    return VELRI_RC_ERR_INVALID;
                }
                free(rd->chat_template_buf);
                rd->chat_template_buf = buf;
                rd->meta.chat_template = buf;
                rd->meta.chat_template_len = dec_len;
            } else if (velri_json_skip(&r) != VELRI_OK) {
                set_errf(err_msg, err_cap, "vtq: chat_template: %s", r.err_msg);
                return VELRI_RC_ERR_INVALID;
            }
        } else if (velri_json_str_eq(key, "shard")) {
            rc = inspect_shard_object(&r, shard_idx + 1U, rd->num_shards, err_msg, err_cap);
        } else if (velri_json_str_eq(key, "quantization")) {
            if (velri_json_peek(&r) == VELRI_JSON_OBJECT) {
                rc = velri_vtq_parse_quantization(&r, rd, err_msg, err_cap);
            } else if (velri_json_skip(&r) != VELRI_OK) {
                return VELRI_RC_ERR_INVALID;
            }
        } else if (velri_json_str_eq(key, "tensors")) {
            rc = parse_tensors_object(&r, rd, shard_idx, err_msg, err_cap);
        } else {
            if (velri_json_skip(&r) != VELRI_OK) {
                set_errf(err_msg, err_cap, "vtq: footer: %s", r.err_msg);
                return VELRI_RC_ERR_INVALID;
            }
        }
        if (rc != VELRI_RC_OK) {
            return rc;
        }
    }
    if (st != VELRI_OK || velri_json_finish(&r) != VELRI_OK) {
        set_errf(err_msg, err_cap, "vtq: footer: %s", r.err_msg);
        return VELRI_RC_ERR_INVALID;
    }
    return VELRI_RC_OK;
}

static bool vtq_probe(const uint8_t *magic, size_t magic_len) {
    return magic && magic_len >= 4U && memcmp(magic, k_vtq_magic, 4U) == 0;
}

static void unmap_vtq_shard(vtq_shard *sh) {
    if (!sh) {
        return;
    }
    velri_sys_mmap_close(sh->map);
    free(sh->path);
    memset(sh, 0, sizeof(*sh));
}

static void vtq_close(velri_format_reader *reader) {
    if (!reader) {
        return;
    }
    if (reader->shards) {
        for (uint32_t s = 0U; s < reader->num_shards; ++s) {
            unmap_vtq_shard(&reader->shards[s]);
        }
        free(reader->shards);
    }
    free(reader->tensors);
    free(reader->hash_buckets);
    free(reader->chat_template_buf);
    free(reader->codecs);
    free(reader);
}

typedef struct {
    bool is_sharded;
    size_t prefix_len; /* byte length up to and including '-' before <idx> */
    const char *total_str;
    size_t total_len;
    uint32_t pad_width;
    uint32_t shard_count;
} vtq_shard_path_info;

static bool parse_u64_slice(const char *s, size_t n, uint64_t *out) {
    if (!s || n == 0U) {
        return false;
    }
    uint64_t v = 0U;
    for (size_t i = 0U; i < n; ++i) {
        if (s[i] < '0' || s[i] > '9') {
            return false;
        }
        uint64_t d = (uint64_t)(s[i] - '0');
        if (v > (UINT64_MAX - d) / 10ULL) {
            return false;
        }
        v = v * 10ULL + d;
    }
    *out = v;
    return true;
}

static velri_rc parse_vtq_shard_path(const char *path, vtq_shard_path_info *out, char *err_msg,
                                     size_t err_cap) {
    memset(out, 0, sizeof(*out));
    out->shard_count = 1U;
    size_t len = strlen(path);
    if (len <= 4U || memcmp(path + len - 4U, ".vtq", 4U) != 0) {
        /* Format is identified by magic bytes; non-.vtq filenames open as a single container. */
        return VELRI_RC_OK;
    }

    const char *base_start = velri_sys_path_basename(path);
    const char *stem_end = path + len - 4U;
    if (stem_end <= base_start) {
        return VELRI_RC_OK;
    }

    const char *total_start = stem_end;
    while (total_start > base_start && total_start[-1] >= '0' && total_start[-1] <= '9') {
        total_start--;
    }
    size_t total_len = (size_t)(stem_end - total_start);
    if (total_len > 0U && (size_t)(total_start - base_start) >= 4U &&
        memcmp(total_start - 4U, "-of-", 4U) == 0) {
        const char *idx_end = total_start - 4U;
        const char *idx_start = idx_end;
        while (idx_start > base_start && idx_start[-1] >= '0' && idx_start[-1] <= '9') {
            idx_start--;
        }
        size_t idx_len = (size_t)(idx_end - idx_start);
        if (idx_len > 0U && idx_start > base_start && idx_start[-1] == '-' &&
            (idx_start - 1) > base_start) {
            uint64_t idx = 0U;
            uint64_t total = 0U;
            if (!parse_u64_slice(idx_start, idx_len, &idx) ||
                !parse_u64_slice(total_start, total_len, &total) || total < 1ULL ||
                total > (uint64_t)VTQ_MAX_SHARDS || idx < 1ULL || idx > total) {
                set_errf(err_msg, err_cap, "vtq: invalid shard index/count in '%s'", path);
                return VELRI_RC_ERR_INVALID;
            }
            uint32_t pad_width = 0U;
            if (total_start[0] == '0') {
                if (idx_len != total_len) {
                    set_errf(err_msg, err_cap, "vtq: mismatched padded shard width in '%s'", path);
                    return VELRI_RC_ERR_INVALID;
                }
                pad_width = (uint32_t)total_len;
            } else if (idx_len > 1U && idx_start[0] == '0') {
                set_errf(err_msg, err_cap, "vtq: invalid leading zero in shard index '%s'", path);
                return VELRI_RC_ERR_INVALID;
            }
            out->is_sharded = true;
            out->prefix_len = (size_t)(idx_start - path);
            out->total_str = total_start;
            out->total_len = total_len;
            out->pad_width = pad_width;
            out->shard_count = (uint32_t)total;
            return VELRI_RC_OK;
        }
    }
    return VELRI_RC_OK;
}

static velri_rc map_vtq_shard(const char *path, vtq_shard *sh, char *err_msg, size_t err_cap) {
    char map_err[256] = {0};
    velri_sys_mmap *map = nullptr;
    velri_sys_mmap_status mst = velri_sys_mmap_open_ro(path, &map, map_err, sizeof(map_err));
    if (mst != VELRI_SYS_MMAP_OK) {
        set_errf(err_msg, err_cap, "vtq: %s", map_err[0] ? map_err : "failed mapping file");
        switch (mst) {
        case VELRI_SYS_MMAP_ERR_IS_DIR:
        case VELRI_SYS_MMAP_ERR_EMPTY:
        case VELRI_SYS_MMAP_ERR_INVALID:
            return VELRI_RC_ERR_INVALID;
        case VELRI_SYS_MMAP_ERR_TOO_LARGE:
            return VELRI_RC_ERR_OVERFLOW;
        case VELRI_SYS_MMAP_ERR_NOMEM:
            return VELRI_RC_ERR_NOMEM;
        case VELRI_SYS_MMAP_ERR_IO:
        default:
            return VELRI_RC_ERR_IO;
        }
    }

    const uint8_t *base = velri_sys_mmap_data(map);
    size_t file_size = velri_sys_mmap_size(map);
    if (file_size < VTQ_PREFIX_BYTES) {
        velri_sys_mmap_close(map);
        set_errf(err_msg, err_cap, "vtq: truncated prefix in '%s'", path);
        return VELRI_RC_ERR_INVALID;
    }

    size_t plen = strlen(path);
    char *path_copy = (char *)malloc(plen + 1U);
    if (!path_copy) {
        velri_sys_mmap_close(map);
        set_errf(err_msg, err_cap, "vtq: out of memory storing shard path");
        return VELRI_RC_ERR_NOMEM;
    }
    memcpy(path_copy, path, plen + 1U);

    sh->path = path_copy;
    sh->map = map;
    sh->base = base;
    sh->file_size = file_size;

    if (memcmp(base, k_vtq_magic, 4U) != 0) {
        set_errf(err_msg, err_cap, "vtq: invalid magic bytes in '%s'", path);
        unmap_vtq_shard(sh);
        return VELRI_RC_ERR_INVALID;
    }
    uint32_t ver = velri_read_u32_le(base + 4U);
    if (ver != VTQ_VERSION_2) {
        set_errf(err_msg, err_cap, "vtq: unsupported container version %u (expected 2)", ver);
        unmap_vtq_shard(sh);
        return VELRI_RC_ERR_UNSUPPORTED;
    }
    sh->header_offset = velri_read_u64_le(base + 8U);
    sh->header_len = velri_read_u64_le(base + 16U);
    sh->data_off = velri_read_u64_le(base + 24U);

    for (size_t i = 32U; i < VTQ_PREFIX_BYTES; ++i) {
        if (base[i] != 0U) {
            set_errf(err_msg, err_cap, "vtq: non-zero reserved prefix bytes in '%s'", path);
            unmap_vtq_shard(sh);
            return VELRI_RC_ERR_INVALID;
        }
    }
    if (sh->data_off < VTQ_PREFIX_BYTES || (sh->data_off % 64U) != 0U ||
        sh->header_offset < sh->data_off || sh->header_len == 0U ||
        sh->header_offset > (uint64_t)file_size ||
        sh->header_len > (uint64_t)file_size - sh->header_offset) {
        set_errf(err_msg, err_cap, "vtq: invalid container offsets in '%s'", path);
        unmap_vtq_shard(sh);
        return VELRI_RC_ERR_INVALID;
    }
    return VELRI_RC_OK;
}

static velri_rc vtq_open(const char *path, velri_format_reader **out_reader, char *err_msg,
                       size_t err_cap) {
    if (err_msg && err_cap > 0U) {
        err_msg[0] = '\0';
    }
    if (!out_reader || !path || path[0] == '\0') {
        return VELRI_RC_ERR_INVALID;
    }
    *out_reader = nullptr;
    if (!velri_is_little_endian()) {
        set_errf(err_msg, err_cap, "vtq: little-endian host required");
        return VELRI_RC_ERR_UNSUPPORTED;
    }

    vtq_shard_path_info sp;
    velri_rc rc = parse_vtq_shard_path(path, &sp, err_msg, err_cap);
    if (rc != VELRI_RC_OK) {
        return rc;
    }

    struct velri_format_reader *rd = (struct velri_format_reader *)calloc(1U, sizeof(*rd));
    if (!rd) {
        return VELRI_RC_ERR_NOMEM;
    }
    rd->shards = (vtq_shard *)calloc(sp.shard_count, sizeof(*rd->shards));
    if (!rd->shards) {
        free(rd);
        return VELRI_RC_ERR_NOMEM;
    }
    rd->num_shards = sp.shard_count;

    char *shard_path_buf = nullptr;
    size_t shard_path_cap = 0U;
    if (sp.is_sharded) {
        shard_path_cap = sp.prefix_len + sp.total_len + 64U;
        shard_path_buf = (char *)malloc(shard_path_cap);
        if (!shard_path_buf) {
            vtq_close(rd);
            return VELRI_RC_ERR_NOMEM;
        }
    }

    for (uint32_t s = 0U; s < sp.shard_count; ++s) {
        const char *shard_path = path;
        if (sp.is_sharded) {
            if (sp.pad_width > 0U) {
                snprintf(shard_path_buf, shard_path_cap, "%.*s%0*u-of-%.*s.vtq",
                         (int)sp.prefix_len, path, (int)sp.pad_width, s + 1U, (int)sp.total_len,
                         sp.total_str);
            } else {
                snprintf(shard_path_buf, shard_path_cap, "%.*s%u-of-%.*s.vtq", (int)sp.prefix_len,
                         path, s + 1U, (int)sp.total_len, sp.total_str);
            }
            shard_path = shard_path_buf;
        }
        rc = map_vtq_shard(shard_path, &rd->shards[s], err_msg, err_cap);
        if (rc == VELRI_RC_OK) {
            rc = parse_vtq_footer(rd, s, err_msg, err_cap);
        }
        if (rc != VELRI_RC_OK) {
            free(shard_path_buf);
            vtq_close(rd);
            return rc;
        }
    }
    free(shard_path_buf);

    rc = build_tensor_hash(rd, err_msg, err_cap);
    if (rc != VELRI_RC_OK) {
        vtq_close(rd);
        return rc;
    }

    *out_reader = rd;
    return VELRI_RC_OK;
}

static velri_rc vtq_parse_hf_config_obj(velri_json_reader *r, velri_hf_config *cfg, uint32_t depth,
                                        char *err_msg, size_t err_cap) {
    if (depth > 4U) {
        set_errf(err_msg, err_cap, "vtq: config nesting too deep");
        return VELRI_RC_ERR_INVALID;
    }
    velri_json_iter it;
    if (velri_json_begin_object(r, &it) != VELRI_OK) {
        set_errf(err_msg, err_cap, "vtq: config: %s", r->err_msg);
        return VELRI_RC_ERR_INVALID;
    }

    bool more = false;
    velri_json_str k;
    velri_status st;
    while ((st = velri_json_next_member(r, &it, &k, &more)) == VELRI_OK && more) {
        if (velri_json_str_eq(k, "text_config")) {
            if (velri_json_peek(r) == VELRI_JSON_NULL) {
                (void)velri_json_read_null(r);
            } else if (velri_json_peek(r) == VELRI_JSON_OBJECT) {
                velri_rc rc = vtq_parse_hf_config_obj(r, cfg, depth + 1U, err_msg, err_cap);
                if (rc != VELRI_RC_OK) {
                    return rc;
                }
            } else if (velri_json_skip(r) != VELRI_OK) {
                set_errf(err_msg, err_cap, "vtq: text_config: %s", r->err_msg);
                return VELRI_RC_ERR_INVALID;
            }
        } else if (velri_json_str_eq(k, "model_type")) {
            size_t len = 0U;
            if (velri_json_read_string_buf(r, cfg->model_type, sizeof(cfg->model_type), &len) !=
                VELRI_OK) {
                set_errf(err_msg, err_cap, "vtq: invalid model_type");
                return VELRI_RC_ERR_INVALID;
            }
        } else if (velri_json_str_eq(k, "hidden_activation") ||
                   velri_json_str_eq(k, "hidden_act") ||
                   velri_json_str_eq(k, "activation_function")) {
            if (velri_json_peek(r) == VELRI_JSON_NULL) {
                (void)velri_json_read_null(r);
            } else {
                char act_buf[64] = {0};
                size_t len = 0U;
                if (velri_json_read_string_buf(r, act_buf, sizeof(act_buf), &len) != VELRI_OK) {
                    set_errf(err_msg, err_cap, "vtq: invalid activation string");
                    return VELRI_RC_ERR_INVALID;
                }
                if (cfg->hidden_act[0] == '\0' || velri_json_str_eq(k, "hidden_activation")) {
                    memcpy(cfg->hidden_act, act_buf, sizeof(cfg->hidden_act));
                }
            }
        } else if (velri_json_str_eq(k, "vocab_size")) {
            uint64_t v = 0U;
            if (velri_json_read_u64(r, &v) != VELRI_OK || v > UINT32_MAX) return VELRI_RC_ERR_INVALID;
            cfg->vocab_size = (uint32_t)v;
        } else if (velri_json_str_eq(k, "max_position_embeddings") ||
                   velri_json_str_eq(k, "n_positions") || velri_json_str_eq(k, "n_ctx")) {
            uint64_t v = 0U;
            if (velri_json_read_u64(r, &v) != VELRI_OK || v > UINT32_MAX) return VELRI_RC_ERR_INVALID;
            if (cfg->max_position_embeddings == 0U ||
                velri_json_str_eq(k, "max_position_embeddings")) {
                cfg->max_position_embeddings = (uint32_t)v;
            }
        } else if (velri_json_str_eq(k, "hidden_size") || velri_json_str_eq(k, "n_embd")) {
            uint64_t v = 0U;
            if (velri_json_read_u64(r, &v) != VELRI_OK || v > UINT32_MAX) return VELRI_RC_ERR_INVALID;
            cfg->hidden_size = (uint32_t)v;
        } else if (velri_json_str_eq(k, "num_hidden_layers") || velri_json_str_eq(k, "n_layer")) {
            uint64_t v = 0U;
            if (velri_json_read_u64(r, &v) != VELRI_OK || v > UINT32_MAX) return VELRI_RC_ERR_INVALID;
            cfg->num_hidden_layers = (uint32_t)v;
        } else if (velri_json_str_eq(k, "num_attention_heads") || velri_json_str_eq(k, "n_head")) {
            uint64_t v = 0U;
            if (velri_json_read_u64(r, &v) != VELRI_OK || v > UINT32_MAX) return VELRI_RC_ERR_INVALID;
            cfg->num_attention_heads = (uint32_t)v;
        } else if (velri_json_str_eq(k, "num_key_value_heads")) {
            if (velri_json_peek(r) == VELRI_JSON_NULL) {
                (void)velri_json_read_null(r);
            } else {
                uint64_t v = 0U;
                if (velri_json_read_u64(r, &v) != VELRI_OK || v > UINT32_MAX) return VELRI_RC_ERR_INVALID;
                cfg->num_key_value_heads = (uint32_t)v;
            }
        } else if (velri_json_str_eq(k, "head_dim")) {
            if (velri_json_peek(r) == VELRI_JSON_NULL) {
                (void)velri_json_read_null(r);
            } else {
                uint64_t v = 0U;
                if (velri_json_read_u64(r, &v) != VELRI_OK || v > UINT32_MAX) return VELRI_RC_ERR_INVALID;
                cfg->head_dim = (uint32_t)v;
            }
        } else if (velri_json_str_eq(k, "intermediate_size") || velri_json_str_eq(k, "n_inner")) {
            if (velri_json_peek(r) == VELRI_JSON_NULL) {
                (void)velri_json_read_null(r);
            } else {
                uint64_t v = 0U;
                if (velri_json_read_u64(r, &v) != VELRI_OK || v > UINT32_MAX) return VELRI_RC_ERR_INVALID;
                cfg->intermediate_size = (uint32_t)v;
            }
        } else if (velri_json_str_eq(k, "sliding_window")) {
            if (velri_json_peek(r) == VELRI_JSON_NULL) {
                (void)velri_json_read_null(r);
            } else {
                uint64_t v = 0U;
                if (velri_json_read_u64(r, &v) != VELRI_OK || v > UINT32_MAX) return VELRI_RC_ERR_INVALID;
                cfg->sliding_window = (uint32_t)v;
            }
        } else if (velri_json_str_eq(k, "sliding_window_pattern")) {
            if (velri_json_peek(r) == VELRI_JSON_NULL) {
                (void)velri_json_read_null(r);
            } else {
                uint64_t v = 0U;
                if (velri_json_read_u64(r, &v) != VELRI_OK || v > UINT32_MAX) return VELRI_RC_ERR_INVALID;
                cfg->sliding_window_pattern = (uint32_t)v;
            }
        } else if (velri_json_str_eq(k, "rms_norm_eps") ||
                   velri_json_str_eq(k, "layer_norm_epsilon")) {
            double dv = 0.0;
            if (velri_json_read_f64(r, &dv) != VELRI_OK || !isfinite(dv) || dv <= 0.0) {
                return VELRI_RC_ERR_INVALID;
            }
            cfg->norm_eps = (float)dv;
        } else if (velri_json_str_eq(k, "rope_theta")) {
            double dv = 0.0;
            if (velri_json_read_f64(r, &dv) != VELRI_OK || !isfinite(dv) || dv <= 0.0) {
                return VELRI_RC_ERR_INVALID;
            }
            cfg->rope_theta = (float)dv;
        } else if (velri_json_str_eq(k, "rope_local_base_freq")) {
            if (velri_json_peek(r) == VELRI_JSON_NULL) {
                (void)velri_json_read_null(r);
            } else {
                double dv = 0.0;
                if (velri_json_read_f64(r, &dv) != VELRI_OK || !isfinite(dv) || dv <= 0.0) {
                    return VELRI_RC_ERR_INVALID;
                }
                cfg->rope_local_theta = (float)dv;
            }
        } else if (velri_json_str_eq(k, "query_pre_attn_scalar")) {
            if (velri_json_peek(r) == VELRI_JSON_NULL) {
                (void)velri_json_read_null(r);
            } else {
                double dv = 0.0;
                if (velri_json_read_f64(r, &dv) != VELRI_OK || !isfinite(dv) || dv <= 0.0) {
                    return VELRI_RC_ERR_INVALID;
                }
                cfg->query_pre_attn_scalar = (float)dv;
            }
        } else if (velri_json_str_eq(k, "attn_logit_softcapping")) {
            if (velri_json_peek(r) == VELRI_JSON_NULL) {
                (void)velri_json_read_null(r);
            } else {
                double dv = 0.0;
                if (velri_json_read_f64(r, &dv) != VELRI_OK || !isfinite(dv) || dv < 0.0) {
                    return VELRI_RC_ERR_INVALID;
                }
                cfg->attn_logit_softcap = (float)dv;
            }
        } else if (velri_json_str_eq(k, "final_logit_softcapping")) {
            if (velri_json_peek(r) == VELRI_JSON_NULL) {
                (void)velri_json_read_null(r);
            } else {
                double dv = 0.0;
                if (velri_json_read_f64(r, &dv) != VELRI_OK || !isfinite(dv) || dv < 0.0) {
                    return VELRI_RC_ERR_INVALID;
                }
                cfg->final_logit_softcap = (float)dv;
            }
        } else if (velri_json_str_eq(k, "partial_rotary_factor")) {
            if (velri_json_peek(r) == VELRI_JSON_NULL) {
                (void)velri_json_read_null(r);
            } else {
                double dv = 0.0;
                if (velri_json_read_f64(r, &dv) != VELRI_OK || !isfinite(dv) || dv <= 0.0 ||
                    dv > 1.0) {
                    set_errf(err_msg, err_cap, "vtq: invalid partial_rotary_factor");
                    return VELRI_RC_ERR_INVALID;
                }
                cfg->partial_rotary_factor = dv;
                cfg->has_partial_rotary = true;
            }
        } else if (velri_json_str_eq(k, "rope_scaling")) {
            if (velri_json_peek(r) == VELRI_JSON_NULL) {
                (void)velri_json_read_null(r);
            } else {
                velri_json_iter rs_it;
                if (velri_json_begin_object(r, &rs_it) != VELRI_OK) {
                    set_errf(err_msg, err_cap, "vtq: invalid rope_scaling object");
                    return VELRI_RC_ERR_INVALID;
                }
                char rs_type_str[64] = {0};
                bool has_rope_type_key = false;
                bool rs_more = false;
                velri_json_str rk;
                velri_status rst;
                while ((rst = velri_json_next_member(r, &rs_it, &rk, &rs_more)) == VELRI_OK &&
                       rs_more) {
                    if (velri_json_str_eq(rk, "rope_type") ||
                        (!has_rope_type_key && velri_json_str_eq(rk, "type"))) {
                        size_t rlen = 0U;
                        if (velri_json_read_string_buf(r, rs_type_str, sizeof(rs_type_str),
                                                       &rlen) != VELRI_OK) {
                            set_errf(err_msg, err_cap, "vtq: invalid rope_scaling type");
                            return VELRI_RC_ERR_INVALID;
                        }
                        if (velri_json_str_eq(rk, "rope_type")) {
                            has_rope_type_key = true;
                        }
                    } else if (velri_json_str_eq(rk, "factor")) {
                        double dv = 0.0;
                        if (velri_json_read_f64(r, &dv) != VELRI_OK || !isfinite(dv) ||
                            dv <= 0.0) {
                            set_errf(err_msg, err_cap, "vtq: invalid rope_scaling.factor");
                            return VELRI_RC_ERR_INVALID;
                        }
                        cfg->rope_scaling_factor = (float)dv;
                    } else if (velri_json_str_eq(rk, "low_freq_factor")) {
                        double dv = 0.0;
                        if (velri_json_read_f64(r, &dv) != VELRI_OK || !isfinite(dv) ||
                            dv <= 0.0) {
                            set_errf(err_msg, err_cap, "vtq: invalid rope_scaling.low_freq_factor");
                            return VELRI_RC_ERR_INVALID;
                        }
                        cfg->rope_low_freq_factor = (float)dv;
                    } else if (velri_json_str_eq(rk, "high_freq_factor")) {
                        double dv = 0.0;
                        if (velri_json_read_f64(r, &dv) != VELRI_OK || !isfinite(dv) ||
                            dv <= 0.0) {
                            set_errf(err_msg, err_cap,
                                     "vtq: invalid rope_scaling.high_freq_factor");
                            return VELRI_RC_ERR_INVALID;
                        }
                        cfg->rope_high_freq_factor = (float)dv;
                    } else if (velri_json_str_eq(rk, "original_max_position_embeddings")) {
                        uint64_t uv = 0U;
                        if (velri_json_read_u64(r, &uv) != VELRI_OK || uv == 0U ||
                            uv > UINT32_MAX) {
                            set_errf(err_msg, err_cap,
                                     "vtq: invalid rope_scaling.original_max_position_embeddings");
                            return VELRI_RC_ERR_INVALID;
                        }
                        cfg->rope_original_max_pos = (uint32_t)uv;
                    } else if (velri_json_str_eq(rk, "beta_fast")) {
                        double dv = 0.0;
                        if (velri_json_read_f64(r, &dv) != VELRI_OK || !isfinite(dv) ||
                            dv <= 0.0) {
                            set_errf(err_msg, err_cap, "vtq: invalid rope_scaling.beta_fast");
                            return VELRI_RC_ERR_INVALID;
                        }
                        cfg->rope_yarn_beta_fast = (float)dv;
                    } else if (velri_json_str_eq(rk, "beta_slow")) {
                        double dv = 0.0;
                        if (velri_json_read_f64(r, &dv) != VELRI_OK || !isfinite(dv) ||
                            dv <= 0.0) {
                            set_errf(err_msg, err_cap, "vtq: invalid rope_scaling.beta_slow");
                            return VELRI_RC_ERR_INVALID;
                        }
                        cfg->rope_yarn_beta_slow = (float)dv;
                    } else if (velri_json_str_eq(rk, "mscale")) {
                        double dv = 0.0;
                        if (velri_json_read_f64(r, &dv) != VELRI_OK || !isfinite(dv) ||
                            dv <= 0.0) {
                            set_errf(err_msg, err_cap, "vtq: invalid rope_scaling.mscale");
                            return VELRI_RC_ERR_INVALID;
                        }
                        cfg->rope_yarn_mscale = (float)dv;
                    } else if (velri_json_skip(r) != VELRI_OK) {
                        set_errf(err_msg, err_cap, "vtq: rope_scaling: %s", r->err_msg);
                        return VELRI_RC_ERR_INVALID;
                    }
                }
                if (rst != VELRI_OK) {
                    set_errf(err_msg, err_cap, "vtq: rope_scaling: %s", r->err_msg);
                    return VELRI_RC_ERR_INVALID;
                }
                if (rs_type_str[0] == '\0' || strcmp(rs_type_str, "default") == 0 ||
                    strcmp(rs_type_str, "none") == 0) {
                    cfg->rope_scaling_type = VELRI_ROPE_SCALING_NONE;
                } else if (strcmp(rs_type_str, "linear") == 0) {
                    if (!(cfg->rope_scaling_factor > 0.0f)) {
                        set_errf(err_msg, err_cap,
                                 "vtq: rope_scaling type='linear' requires positive factor");
                        return VELRI_RC_ERR_INVALID;
                    }
                    cfg->rope_scaling_type = VELRI_ROPE_SCALING_LINEAR;
                } else if (strcmp(rs_type_str, "llama3") == 0) {
                    if (!(cfg->rope_scaling_factor > 0.0f) || cfg->rope_original_max_pos == 0U) {
                        set_errf(err_msg, err_cap,
                                 "vtq: rope_scaling type='llama3' requires factor and "
                                 "original_max_position_embeddings");
                        return VELRI_RC_ERR_INVALID;
                    }
                    cfg->rope_scaling_type = VELRI_ROPE_SCALING_LLAMA3;
                } else if (strcmp(rs_type_str, "yarn") == 0) {
                    if (!(cfg->rope_scaling_factor > 0.0f)) {
                        set_errf(err_msg, err_cap,
                                 "vtq: rope_scaling type='yarn' requires positive factor");
                        return VELRI_RC_ERR_INVALID;
                    }
                    cfg->rope_scaling_type = VELRI_ROPE_SCALING_YARN;
                } else if (strcmp(rs_type_str, "dynamic") == 0) {
                    if (!(cfg->rope_scaling_factor > 0.0f)) {
                        set_errf(err_msg, err_cap,
                                 "vtq: rope_scaling type='dynamic' requires positive factor");
                        return VELRI_RC_ERR_INVALID;
                    }
                    cfg->rope_scaling_type = VELRI_ROPE_SCALING_DYNAMIC;
                } else {
                    set_errf(err_msg, err_cap,
                             "vtq: unsupported rope_scaling type '%s' "
                             "(supported: default, linear, llama3, yarn, dynamic)",
                             rs_type_str);
                    return VELRI_RC_ERR_UNSUPPORTED;
                }
            }
        } else if (velri_json_str_eq(k, "tie_word_embeddings")) {
            if (velri_json_read_bool(r, &cfg->tie_word_embeddings) != VELRI_OK) {
                return VELRI_RC_ERR_INVALID;
            }
            cfg->has_tie_word_embeddings = true;
        } else if (velri_json_str_eq(k, "attention_bias")) {
            if (velri_json_read_bool(r, &cfg->attention_bias) != VELRI_OK) {
                return VELRI_RC_ERR_INVALID;
            }
            cfg->has_attention_bias = true;
        } else if (velri_json_str_eq(k, "mlp_bias")) {
            if (velri_json_read_bool(r, &cfg->mlp_bias) != VELRI_OK) {
                return VELRI_RC_ERR_INVALID;
            }
            cfg->has_mlp_bias = true;
        } else if (velri_json_str_eq(k, "qk_norm")) {
            if (velri_json_read_bool(r, &cfg->qk_norm) != VELRI_OK) {
                return VELRI_RC_ERR_INVALID;
            }
            cfg->has_qk_norm = true;
        } else if (velri_json_skip(r) != VELRI_OK) {
            set_errf(err_msg, err_cap, "vtq: config: %s", r->err_msg);
            return VELRI_RC_ERR_INVALID;
        }
    }
    if (st != VELRI_OK) {
        set_errf(err_msg, err_cap, "vtq: config: %s", r->err_msg);
        return VELRI_RC_ERR_INVALID;
    }
    return VELRI_RC_OK;
}

static velri_rc vtq_read_desc(const velri_format_reader *reader, velri_model_desc *out_desc,
                            char *err_msg, size_t err_cap) {
    if (!reader || !out_desc) {
        return VELRI_RC_ERR_INVALID;
    }
    if (!reader->meta.config_json || reader->meta.config_len == 0U) {
        set_errf(err_msg, err_cap, "vtq: missing 'config' section in footer");
        return VELRI_RC_ERR_INVALID;
    }

    velri_json_reader r;
    velri_json_init(&r, reader->meta.config_json, reader->meta.config_len);
    velri_hf_config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.partial_rotary_factor = 1.0;

    velri_rc rc = vtq_parse_hf_config_obj(&r, &cfg, 0U, err_msg, err_cap);
    if (rc != VELRI_RC_OK) {
        return rc;
    }
    if (velri_json_finish(&r) != VELRI_OK) {
        set_errf(err_msg, err_cap, "vtq: config: %s", r.err_msg);
        return VELRI_RC_ERR_INVALID;
    }

    const velri_arch_ops *arch = velri_arch_find_by_hf_type(cfg.model_type);
    if (!arch || !arch->policy || !arch->policy->parse_hf_config) {
        set_errf(err_msg, err_cap, "vtq: unsupported model_type '%s'",
                 cfg.model_type[0] ? cfg.model_type : "<missing>");
        return VELRI_RC_ERR_UNSUPPORTED;
    }

    velri_model_desc d;
    memset(&d, 0, sizeof(d));
    d.arch = arch->arch;
    char arch_err[256] = {0};
    rc = arch->policy->parse_hf_config(&cfg, &d, arch_err, sizeof(arch_err));
    if (rc != VELRI_RC_OK) {
        set_errf(err_msg, err_cap, "vtq: %s", arch_err[0] ? arch_err : "invalid model config");
        return rc;
    }

    /* Data-driven QK-Norm and fused-QKV detection from container tensors when config omits them. */
    if (!cfg.has_qk_norm && !d.qk_norm &&
        velri_vtq_find_tensor(reader, "model.layers.0.self_attn.q_norm.weight", nullptr, nullptr) ==
            VELRI_RC_OK) {
        d.qk_norm = true;
    }
    if (!d.fused_qkv &&
        velri_vtq_find_tensor(reader, "model.layers.0.self_attn.qkv_proj.weight", nullptr,
                              nullptr) == VELRI_RC_OK) {
        d.fused_qkv = true;
    }

    /* Deterministic weight_type detection independent of footer JSON key / shard ordering:
     *   1) Any 2D I8 `.weight` projection => VELRI_TYPE_W8A8;
     *   2) Otherwise lexicographically smallest canonical projection (`_proj.weight` / `.c_attn.weight`);
     *   3) Fallback: lexicographically smallest 2D dense (`F32`/`F16`/`BF16`) tensor. */
    d.weight_type = VELRI_TYPE_F32;
    d.is_quantized = (reader->num_codecs > 0U);
    const char *best_proj_name = nullptr;
    velri_type best_proj_type = VELRI_TYPE_F32;
    const char *best_any_name = nullptr;
    velri_type best_any_type = VELRI_TYPE_F32;
    bool found_w8a8 = false;
    for (uint32_t i = 0U; i < reader->num_tensors; ++i) {
        const velri_format_tensor_desc *td = &reader->tensors[i].desc;
        if (td->rank < 2U) {
            continue;
        }
        if (td->raw_dtype == VELRI_FMT_DTYPE_I8 && has_suffix(td->name, ".weight")) {
            found_w8a8 = true;
            break;
        }
        if (td->raw_dtype == VELRI_FMT_DTYPE_F16 || td->raw_dtype == VELRI_FMT_DTYPE_BF16 ||
            td->raw_dtype == VELRI_FMT_DTYPE_F32) {
            if (has_suffix(td->name, "_proj.weight") || has_suffix(td->name, ".c_attn.weight")) {
                if (!best_proj_name || strcmp(td->name, best_proj_name) < 0) {
                    best_proj_name = td->name;
                    best_proj_type = td->type;
                }
            }
            if (!best_any_name || strcmp(td->name, best_any_name) < 0) {
                best_any_name = td->name;
                best_any_type = td->type;
            }
        }
    }
    if (found_w8a8) {
        d.weight_type = VELRI_TYPE_W8A8;
    } else if (best_proj_name) {
        d.weight_type = best_proj_type;
    } else if (best_any_name) {
        d.weight_type = best_any_type;
    }

    *out_desc = d;
    return VELRI_RC_OK;
}

velri_rc velri_vtq_find_tensor(const velri_format_reader *reader, const char *name,
                               velri_format_tensor_desc *out_desc, const void **out_data) {
    if (!reader || !name || name[0] == '\0' || !reader->hash_buckets) {
        return VELRI_RC_ERR_INVALID;
    }
    uint32_t mask = reader->hash_cap - 1U;
    uint32_t slot = velri_fnv1a_32(name) & mask;
    while (reader->hash_buckets[slot] != 0U) {
        uint32_t idx = reader->hash_buckets[slot] - 1U;
        if (strcmp(reader->tensors[idx].desc.name, name) == 0) {
            if (out_desc) *out_desc = reader->tensors[idx].desc;
            if (out_data) {
                uint32_t sidx = reader->tensors[idx].shard_idx;
                *out_data = reader->shards[sidx].base + reader->tensors[idx].desc.byte_offset;
            }
            return VELRI_RC_OK;
        }
        slot = (slot + 1U) & mask;
    }
    return VELRI_RC_ERR_NOT_FOUND;
}

static uint32_t vtq_tensor_count(const velri_format_reader *reader) {
    return reader ? reader->num_tensors : 0U;
}

static velri_rc vtq_tensor_at(const velri_format_reader *reader, uint32_t index,
                            velri_format_tensor_desc *out_desc, const void **out_data) {
    if (!reader || index >= reader->num_tensors) {
        return VELRI_RC_ERR_NOT_FOUND;
    }
    if (out_desc) *out_desc = reader->tensors[index].desc;
    if (out_data) {
        uint32_t sidx = reader->tensors[index].shard_idx;
        *out_data = reader->shards[sidx].base + reader->tensors[index].desc.byte_offset;
    }
    return VELRI_RC_OK;
}

static velri_rc vtq_read_metadata(const velri_format_reader *reader,
                                velri_format_metadata *out_meta) {
    if (!reader || !out_meta) {
        return VELRI_RC_ERR_INVALID;
    }
    *out_meta = reader->meta;
    return VELRI_RC_OK;
}

static void vtq_release_host_pages(const velri_format_reader *reader, const void *data,
                                   size_t bytes) {
    if (!reader || !reader->shards) {
        return;
    }
    if (!data && bytes == 0U) {
        for (uint32_t s = 0U; s < reader->num_shards; ++s) {
            const vtq_shard *sh = &reader->shards[s];
            if (sh->map && sh->header_offset > 0U) {
                velri_sys_mmap_evict(sh->map, 0U, (size_t)sh->header_offset);
            }
        }
        return;
    }
    if (!data || bytes == 0U) {
        return;
    }
    uintptr_t p = (uintptr_t)data;
    for (uint32_t s = 0U; s < reader->num_shards; ++s) {
        const vtq_shard *sh = &reader->shards[s];
        if (!sh->map || !sh->base || bytes > sh->file_size) {
            continue;
        }
        uintptr_t b = (uintptr_t)sh->base;
        if (p >= b && (size_t)(p - b) <= sh->file_size - bytes) {
            size_t off = (size_t)(p - b);
            size_t len = bytes;
            /* Offset `data_off` (64 B) follows only the read-once prefix header; extend back to 0
             * so Linux large page-cache folios starting at offset 0 can be fully evicted too. */
            if (off == (size_t)sh->data_off) {
                len += off;
                off = 0U;
            }
            velri_sys_mmap_evict(sh->map, off, len);
            return;
        }
    }
}

/* ---- Multi-Worker Eager-Prefetch Direct-I/O Sequential Weight Streamer ---- */

enum {
    VTQ_STREAM_BLOCK_BYTES = 8U * 1024U * 1024U,
    VTQ_STREAM_MIN_BYTES = 4U * 1024U * 1024U,
    VTQ_STREAM_SLOTS = 8U,
    VTQ_STREAM_DEFAULT_WORKERS = 2U,
    VTQ_STREAM_MAX_WORKERS = 16U,
    VTQ_STREAM_PREFETCH_AHEAD = 6U
};

typedef enum {
    VTQ_SLOT_EMPTY = 0,
    VTQ_SLOT_QUEUED = 1,
    VTQ_SLOT_LOADING = 2,
    VTQ_SLOT_READY = 3,
    VTQ_SLOT_ERROR = 4
} vtq_stream_slot_state;

typedef struct {
    uint8_t *buf;
    vtq_stream_slot_state state;
    uint32_t shard_idx;
    uint64_t block_off;
    size_t valid_bytes;
    velri_rc err_rc;
    uint64_t seq;
    uint32_t priority;
    bool pinned;
} vtq_stream_slot;

typedef struct {
    const velri_format_reader *reader;
    size_t page_size;
    size_t block_bytes;

    velri_sys_file **shard_files; /* Opened on demand under `mtx`; `pread` is lock-free & thread-safe */
    uint32_t num_shards;

    vtq_stream_slot slots[VTQ_STREAM_SLOTS];
    uint64_t seq_gen;
    bool stop;

    velri_sys_mutex *mtx;
    velri_sys_cond *cv_worker;
    velri_sys_cond *cv_consumer;
    velri_sys_thread *workers[VTQ_STREAM_MAX_WORKERS];
    uint32_t num_workers;
} vtq_stream;

static bool vtq_stream_next_block(const vtq_stream *st, uint32_t shard_idx, uint64_t block_off,
                                  uint32_t *out_shard, uint64_t *out_off) {
    if (shard_idx >= st->reader->num_shards) {
        return false;
    }
    const vtq_shard *sh = &st->reader->shards[shard_idx];
    uint64_t next = block_off + (uint64_t)st->block_bytes;
    if (next < sh->header_offset) {
        *out_shard = shard_idx;
        *out_off = next;
        return true;
    }
    for (uint32_t s = shard_idx + 1U; s < st->reader->num_shards; ++s) {
        if (st->reader->shards[s].header_offset > st->reader->shards[s].data_off) {
            *out_shard = s;
            *out_off = 0ULL;
            return true;
        }
    }
    return false;
}

static velri_sys_file *vtq_stream_get_shard_file(vtq_stream *st, uint32_t shard_idx) {
    if (shard_idx >= st->num_shards) {
        return nullptr;
    }
    velri_sys_mutex_lock(st->mtx);
    velri_sys_file *f = st->shard_files[shard_idx];
    if (!f) {
        const vtq_shard *sh = &st->reader->shards[shard_idx];
        if (sh->path && sh->path[0] != '\0') {
            velri_sys_file *nf = nullptr;
            if (velri_sys_file_open_ro(sh->path, true, &nf, nullptr, 0U) == VELRI_SYS_IO_OK && nf) {
                st->shard_files[shard_idx] = nf;
                f = nf;
            }
        }
    }
    velri_sys_mutex_unlock(st->mtx);
    return f;
}

static velri_rc vtq_stream_read_block(vtq_stream *st, uint32_t shard_idx, uint64_t block_off,
                                      uint8_t *dst_buf, size_t *out_valid_bytes) {
    *out_valid_bytes = 0U;
    if (shard_idx >= st->reader->num_shards) {
        return VELRI_RC_ERR_INVALID;
    }
    const vtq_shard *sh = &st->reader->shards[shard_idx];
    if (!sh->path || block_off >= (uint64_t)sh->file_size) {
        return VELRI_RC_ERR_INVALID;
    }

    velri_sys_file *f = vtq_stream_get_shard_file(st, shard_idx);
    if (!f) {
        return VELRI_RC_ERR_IO;
    }

    uint64_t file_sz = velri_sys_file_size(f);
    if (block_off >= file_sz) {
        return VELRI_RC_ERR_IO;
    }
    uint64_t rem64 = file_sz - block_off;
    size_t expect = (rem64 < (uint64_t)st->block_bytes) ? (size_t)rem64 : st->block_bytes;

    /* For direct I/O, request size must satisfy OS page/sector alignment. Rounding the tail read
     * up to `page_size` (capped at `block_bytes`) stays within `dst_buf`, and `velri_sys_file_pread`
     * stops cleanly at `file_sz` returning `got == expect`. */
    size_t req = expect;
    if (velri_sys_file_is_direct(f)) {
        size_t mask = st->page_size - 1U;
        req = (expect + mask) & ~mask;
        if (req > st->block_bytes) {
            req = st->block_bytes;
        }
    }

    size_t got = 0U;
    velri_sys_io_status ist = velri_sys_file_pread(f, block_off, dst_buf, req, &got);
    if (ist != VELRI_SYS_IO_OK || got < expect) {
        return VELRI_RC_ERR_IO;
    }
    *out_valid_bytes = expect;
    return VELRI_RC_OK;
}

static bool slot_in_window(uint32_t s, uint64_t o, uint32_t cur_s, uint64_t cur_o,
                           const uint32_t *ws, const uint64_t *wo, uint32_t wn) {
    if (s == cur_s && o == cur_o) {
        return true;
    }
    for (uint32_t i = 0U; i < wn; ++i) {
        if (ws[i] == s && wo[i] == o) {
            return true;
        }
    }
    return false;
}

static void vtq_stream_enqueue_ahead_locked(vtq_stream *st, uint32_t cur_shard, uint64_t cur_off,
                                            uint32_t max_blocks, bool include_cur) {
    uint32_t ws[VTQ_STREAM_SLOTS];
    uint64_t wo[VTQ_STREAM_SLOTS];
    uint32_t wn = 0U;
    uint32_t s = cur_shard;
    uint64_t o = cur_off;

    if (include_cur && max_blocks > 0U) {
        if (s < st->reader->num_shards && o < st->reader->shards[s].header_offset) {
            ws[wn] = s;
            wo[wn] = o;
            wn++;
        }
    }
    while (wn < max_blocks && wn < VTQ_STREAM_SLOTS) {
        uint32_t ns = 0U;
        uint64_t no = 0ULL;
        if (!vtq_stream_next_block(st, s, o, &ns, &no)) {
            break;
        }
        ws[wn] = ns;
        wo[wn] = no;
        wn++;
        s = ns;
        o = no;
    }

    bool enqueued = false;
    for (uint32_t w = 0U; w < wn; ++w) {
        bool exists = false;
        for (uint32_t i = 0U; i < VTQ_STREAM_SLOTS; ++i) {
            if (st->slots[i].state != VTQ_SLOT_EMPTY && st->slots[i].shard_idx == ws[w] &&
                st->slots[i].block_off == wo[w]) {
                exists = true;
                break;
            }
        }
        if (exists) {
            continue;
        }

        int victim = -1;
        for (uint32_t i = 0U; i < VTQ_STREAM_SLOTS; ++i) {
            const vtq_stream_slot *sl = &st->slots[i];
            if (sl->pinned || sl->state == VTQ_SLOT_LOADING || sl->state == VTQ_SLOT_QUEUED) {
                continue;
            }
            if (sl->state == VTQ_SLOT_READY &&
                slot_in_window(sl->shard_idx, sl->block_off, cur_shard, cur_off, ws, wo, wn)) {
                continue;
            }
            if (victim < 0) {
                victim = (int)i;
            } else {
                const vtq_stream_slot *v = &st->slots[victim];
                bool sl_free = (sl->state == VTQ_SLOT_EMPTY || sl->state == VTQ_SLOT_ERROR);
                bool v_free = (v->state == VTQ_SLOT_EMPTY || v->state == VTQ_SLOT_ERROR);
                if (sl_free && !v_free) {
                    victim = (int)i;
                } else if (sl_free == v_free && sl->seq < v->seq) {
                    victim = (int)i;
                }
            }
        }
        if (victim < 0) {
            break;
        }
        vtq_stream_slot *vs = &st->slots[victim];
        vs->shard_idx = ws[w];
        vs->block_off = wo[w];
        vs->valid_bytes = 0U;
        vs->err_rc = VELRI_RC_OK;
        vs->priority = 0U;
        vs->seq = ++st->seq_gen;
        vs->state = VTQ_SLOT_QUEUED;
        enqueued = true;
    }
    if (enqueued) {
        velri_sys_cond_broadcast(st->cv_worker);
    }
}

static void vtq_stream_worker(void *raw) {
    vtq_stream *st = (vtq_stream *)raw;
    for (;;) {
        velri_sys_mutex_lock(st->mtx);
        int pick = -1;
        while (!st->stop) {
            for (uint32_t i = 0U; i < VTQ_STREAM_SLOTS; ++i) {
                const vtq_stream_slot *sl = &st->slots[i];
                if (sl->state != VTQ_SLOT_QUEUED) {
                    continue;
                }
                if (pick < 0) {
                    pick = (int)i;
                } else {
                    const vtq_stream_slot *p = &st->slots[pick];
                    if (sl->priority > p->priority ||
                        (sl->priority == p->priority &&
                         (sl->shard_idx < p->shard_idx ||
                          (sl->shard_idx == p->shard_idx && sl->block_off < p->block_off)))) {
                        pick = (int)i;
                    }
                }
            }
            if (pick >= 0) {
                break;
            }
            velri_sys_cond_wait(st->cv_worker, st->mtx);
        }
        if (st->stop) {
            velri_sys_mutex_unlock(st->mtx);
            break;
        }
        uint32_t sidx = (uint32_t)pick;
        st->slots[sidx].state = VTQ_SLOT_LOADING;
        uint32_t shard_idx = st->slots[sidx].shard_idx;
        uint64_t block_off = st->slots[sidx].block_off;
        uint8_t *dst_buf = st->slots[sidx].buf;
        velri_sys_mutex_unlock(st->mtx);

        size_t valid_bytes = 0U;
        velri_rc read_rc = vtq_stream_read_block(st, shard_idx, block_off, dst_buf, &valid_bytes);

        velri_sys_mutex_lock(st->mtx);
        if (read_rc == VELRI_RC_OK) {
            st->slots[sidx].valid_bytes = valid_bytes;
            st->slots[sidx].err_rc = VELRI_RC_OK;
            st->slots[sidx].state = VTQ_SLOT_READY;
        } else {
            st->slots[sidx].valid_bytes = 0U;
            st->slots[sidx].err_rc = read_rc;
            st->slots[sidx].state = VTQ_SLOT_ERROR;
        }
        velri_sys_cond_broadcast(st->cv_consumer);
        velri_sys_mutex_unlock(st->mtx);
    }
}

static velri_rc vtq_stream_acquire_block(vtq_stream *st, uint32_t shard_idx, uint64_t block_off,
                                         uint32_t *out_slot, const uint8_t **out_buf,
                                         size_t *out_valid_bytes) {
    velri_sys_mutex_lock(st->mtx);
    for (;;) {
        int match = -1;
        for (uint32_t i = 0U; i < VTQ_STREAM_SLOTS; ++i) {
            if (st->slots[i].state != VTQ_SLOT_EMPTY && st->slots[i].shard_idx == shard_idx &&
                st->slots[i].block_off == block_off) {
                match = (int)i;
                break;
            }
        }
        if (match >= 0) {
            uint32_t i = (uint32_t)match;
            if (st->slots[i].state == VTQ_SLOT_READY) {
                st->slots[i].pinned = true;
                st->slots[i].seq = ++st->seq_gen;
                vtq_stream_enqueue_ahead_locked(st, shard_idx, block_off,
                                                VTQ_STREAM_PREFETCH_AHEAD, false);
                *out_slot = i;
                *out_buf = st->slots[i].buf;
                *out_valid_bytes = st->slots[i].valid_bytes;
                velri_sys_mutex_unlock(st->mtx);
                return VELRI_RC_OK;
            }
            if (st->slots[i].state == VTQ_SLOT_ERROR) {
                velri_rc rc = st->slots[i].err_rc;
                st->slots[i].state = VTQ_SLOT_EMPTY;
                velri_sys_mutex_unlock(st->mtx);
                return (rc != VELRI_RC_OK) ? rc : VELRI_RC_ERR_IO;
            }
            if (st->slots[i].state == VTQ_SLOT_QUEUED && st->slots[i].priority == 0U) {
                st->slots[i].priority = 1U;
                velri_sys_cond_broadcast(st->cv_worker);
            }
            velri_sys_cond_wait(st->cv_consumer, st->mtx);
            continue;
        }

        int victim = -1;
        int victim_tier = 99;
        for (uint32_t i = 0U; i < VTQ_STREAM_SLOTS; ++i) {
            const vtq_stream_slot *sl = &st->slots[i];
            if (sl->pinned || sl->state == VTQ_SLOT_LOADING) {
                continue;
            }
            int tier = (sl->state == VTQ_SLOT_EMPTY || sl->state == VTQ_SLOT_ERROR) ? 0
                       : (sl->state == VTQ_SLOT_READY)                              ? 1
                                                                                    : 2;
            if (victim < 0 || tier < victim_tier ||
                (tier == victim_tier && sl->seq < st->slots[victim].seq)) {
                victim = (int)i;
                victim_tier = tier;
            }
        }
        if (victim >= 0) {
            vtq_stream_slot *vs = &st->slots[victim];
            vs->shard_idx = shard_idx;
            vs->block_off = block_off;
            vs->valid_bytes = 0U;
            vs->err_rc = VELRI_RC_OK;
            vs->priority = 1U;
            vs->seq = ++st->seq_gen;
            vs->state = VTQ_SLOT_QUEUED;
            vtq_stream_enqueue_ahead_locked(st, shard_idx, block_off, VTQ_STREAM_PREFETCH_AHEAD,
                                            false);
            velri_sys_cond_broadcast(st->cv_worker);
        }
        velri_sys_cond_wait(st->cv_consumer, st->mtx);
    }
}

static void vtq_stream_release_block(vtq_stream *st, uint32_t slot_idx) {
    velri_sys_mutex_lock(st->mtx);
    st->slots[slot_idx].pinned = false;
    velri_sys_mutex_unlock(st->mtx);
}

static void vtq_stream_end(void *stream_raw) {
    vtq_stream *st = (vtq_stream *)stream_raw;
    if (!st) {
        return;
    }
    if (st->num_workers > 0U) {
        velri_sys_mutex_lock(st->mtx);
        st->stop = true;
        velri_sys_cond_broadcast(st->cv_worker);
        velri_sys_mutex_unlock(st->mtx);
        for (uint32_t w = 0U; w < st->num_workers; ++w) {
            velri_sys_thread_join(st->workers[w]);
            st->workers[w] = nullptr;
        }
        st->num_workers = 0U;
    }
    if (st->shard_files) {
        for (uint32_t s = 0U; s < st->num_shards; ++s) {
            velri_sys_file_close(st->shard_files[s]);
        }
        free(st->shard_files);
        st->shard_files = nullptr;
    }
    for (uint32_t i = 0U; i < VTQ_STREAM_SLOTS; ++i) {
        velri_sys_aligned_free(st->slots[i].buf);
        st->slots[i].buf = nullptr;
    }
    velri_sys_cond_destroy(st->cv_consumer);
    velri_sys_cond_destroy(st->cv_worker);
    velri_sys_mutex_destroy(st->mtx);
    free(st);
}

static void *vtq_stream_begin(const velri_format_reader *reader, uint32_t io_threads) {
    if (!reader || !reader->shards || reader->num_shards == 0U) {
        return nullptr;
    }
    size_t page_size = velri_sys_page_size();
    if (page_size < 4096U || (page_size & (page_size - 1U)) != 0U ||
        page_size > (size_t)VTQ_STREAM_BLOCK_BYTES ||
        ((size_t)VTQ_STREAM_BLOCK_BYTES % page_size) != 0U) {
        return nullptr;
    }

    uint64_t total_payload = 0U;
    for (uint32_t s = 0U; s < reader->num_shards; ++s) {
        const vtq_shard *sh = &reader->shards[s];
        if (!sh->path || sh->path[0] == '\0') {
            return nullptr;
        }
        uint64_t span = (sh->header_offset > sh->data_off) ? (sh->header_offset - sh->data_off) : 0ULL;
        total_payload = (span > UINT64_MAX - total_payload) ? UINT64_MAX : (total_payload + span);
    }
    if (total_payload < (uint64_t)VTQ_STREAM_MIN_BYTES) {
        return nullptr;
    }

    /* Probe shard 0 with direct I/O; on filesystems where direct I/O is unavailable (e.g. tmpfs)
     * zero-copy mmap is already optimal, so return nullptr to stay on the mmap path. */
    velri_sys_file *f0 = nullptr;
    if (velri_sys_file_open_ro(reader->shards[0].path, true, &f0, nullptr, 0U) != VELRI_SYS_IO_OK ||
        !f0) {
        return nullptr;
    }
    if (!velri_sys_file_is_direct(f0) ||
        velri_sys_file_size(f0) < reader->shards[0].header_offset) {
        velri_sys_file_close(f0);
        return nullptr;
    }

    vtq_stream *st = (vtq_stream *)calloc(1U, sizeof(*st));
    if (!st) {
        velri_sys_file_close(f0);
        return nullptr;
    }
    st->shard_files = (velri_sys_file **)calloc(reader->num_shards, sizeof(*st->shard_files));
    if (!st->shard_files) {
        velri_sys_file_close(f0);
        free(st);
        return nullptr;
    }
    st->reader = reader;
    st->page_size = page_size;
    st->block_bytes = (size_t)VTQ_STREAM_BLOCK_BYTES;
    st->num_shards = reader->num_shards;
    st->shard_files[0] = f0;

    for (uint32_t i = 0U; i < VTQ_STREAM_SLOTS; ++i) {
        uint8_t *buf = (uint8_t *)velri_sys_aligned_alloc(page_size, st->block_bytes);
        if (!buf) {
            vtq_stream_end(st);
            return nullptr;
        }
        /* Pre-fault every page upfront so direct-I/O `pread` hits zero minor page faults. */
        for (size_t off = 0U; off < st->block_bytes; off += page_size) {
            buf[off] = 0U;
        }
        st->slots[i].buf = buf;
    }
    if (!velri_sys_mutex_create(&st->mtx) || !velri_sys_cond_create(&st->cv_worker) ||
        !velri_sys_cond_create(&st->cv_consumer)) {
        vtq_stream_end(st);
        return nullptr;
    }

    /* Queue the first `VTQ_STREAM_SLOTS` blocks immediately so workers saturate NVMe from t=0. */
    velri_sys_mutex_lock(st->mtx);
    vtq_stream_enqueue_ahead_locked(st, 0U, 0ULL, VTQ_STREAM_SLOTS, true);
    velri_sys_mutex_unlock(st->mtx);

    uint32_t target_workers = (io_threads > 0U) ? io_threads : (uint32_t)VTQ_STREAM_DEFAULT_WORKERS;
    if (target_workers > (uint32_t)VTQ_STREAM_MAX_WORKERS) {
        target_workers = (uint32_t)VTQ_STREAM_MAX_WORKERS;
    }
    for (uint32_t w = 0U; w < target_workers; ++w) {
        if (!velri_sys_thread_spawn(&st->workers[w], vtq_stream_worker, st)) {
            if (w == 0U) {
                vtq_stream_end(st);
                return nullptr;
            }
            break;
        }
        st->num_workers++;
    }
    return st;
}

static velri_rc vtq_stream_tensor(void *stream_raw, const char *name, velri_format_chunk_fn cb,
                                  void *cb_ctx) {
    vtq_stream *st = (vtq_stream *)stream_raw;
    if (!st || !name || name[0] == '\0' || !cb || !st->reader->hash_buckets) {
        return VELRI_RC_ERR_INVALID;
    }

    const vtq_tensor_entry *ent = nullptr;
    uint32_t mask = st->reader->hash_cap - 1U;
    uint32_t slot = velri_fnv1a_32(name) & mask;
    while (st->reader->hash_buckets[slot] != 0U) {
        uint32_t idx = st->reader->hash_buckets[slot] - 1U;
        if (strcmp(st->reader->tensors[idx].desc.name, name) == 0) {
            ent = &st->reader->tensors[idx];
            break;
        }
        slot = (slot + 1U) & mask;
    }
    if (!ent) {
        return VELRI_RC_ERR_NOT_FOUND;
    }

    const uint32_t shard_idx = ent->shard_idx;
    const uint64_t tensor_off = ent->desc.byte_offset;
    const size_t total_bytes = ent->desc.byte_size;
    size_t done = 0U;

    while (done < total_bytes) {
        uint64_t cur_off = tensor_off + (uint64_t)done;
        uint64_t blk_off = (cur_off / (uint64_t)st->block_bytes) * (uint64_t)st->block_bytes;
        size_t in_blk = (size_t)(cur_off - blk_off);
        size_t take = st->block_bytes - in_blk;
        if (take > total_bytes - done) {
            take = total_bytes - done;
        }

        uint32_t sidx = 0U;
        const uint8_t *blk_buf = nullptr;
        size_t valid_bytes = 0U;
        velri_rc rc =
            vtq_stream_acquire_block(st, shard_idx, blk_off, &sidx, &blk_buf, &valid_bytes);
        if (rc != VELRI_RC_OK) {
            return rc;
        }
        if (in_blk > valid_bytes || take > valid_bytes - in_blk) {
            vtq_stream_release_block(st, sidx);
            return VELRI_RC_ERR_IO;
        }

        rc = cb(cb_ctx, done, blk_buf + in_blk, take);
        vtq_stream_release_block(st, sidx);
        if (rc != VELRI_RC_OK) {
            return rc;
        }
        done += take;
    }
    return VELRI_RC_OK;
}

const velri_format_vtable *velri_format_vtq_vtable(void) {
    static const velri_format_vtable k_vtq = {
        .name = "vtq",
        .probe = vtq_probe,
        .open = vtq_open,
        .read_desc = vtq_read_desc,
        .find_tensor = velri_vtq_find_tensor,
        .close = vtq_close,
        .tensor_count = vtq_tensor_count,
        .tensor_at = vtq_tensor_at,
        .read_metadata = vtq_read_metadata,
        .attach_builder = velri_vtq_attach_builder,
        .read_quant_codecs = velri_vtq_read_quant_codecs,
        .release_host_pages = vtq_release_host_pages,
        .stream_begin = vtq_stream_begin,
        .stream_tensor = vtq_stream_tensor,
        .stream_end = vtq_stream_end,
    };
    return &k_vtq;
}
