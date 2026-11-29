#if !defined(_WIN32)
#define _POSIX_C_SOURCE 200809L
#endif

#include "formats/vtq/vtq_internal.h"

#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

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

static uint32_t read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8U) | ((uint32_t)p[2] << 16U) |
           ((uint32_t)p[3] << 24U);
}

static uint64_t read_u64_le(const uint8_t *p) {
    return (uint64_t)p[0] | ((uint64_t)p[1] << 8U) | ((uint64_t)p[2] << 16U) |
           ((uint64_t)p[3] << 24U) | ((uint64_t)p[4] << 32U) | ((uint64_t)p[5] << 40U) |
           ((uint64_t)p[6] << 48U) | ((uint64_t)p[7] << 56U);
}

static bool is_little_endian_host(void) {
    const uint32_t v = 1U;
    return *(const uint8_t *)&v == 1U;
}

static uint32_t fnv1a_32(const char *s) {
    uint32_t h = 2166136261U;
    for (const unsigned char *p = (const unsigned char *)s; *p; ++p) {
        h = (h ^ *p) * 16777619U;
    }
    return h;
}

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
        uint32_t slot = fnv1a_32(name) & mask;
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
    if (!sh || !sh->base) {
        return;
    }
#if !defined(_WIN32)
    if (sh->is_mmap) {
        (void)munmap((void *)sh->base, sh->file_size);
    } else {
        free((void *)sh->base);
    }
#else
    free((void *)sh->base);
#endif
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

    const char *base_start = path;
    for (size_t i = 0U; i < len; ++i) {
        if (path[i] == '/' || path[i] == '\\') {
            base_start = path + i + 1U;
        }
    }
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
    const uint8_t *base = nullptr;
    size_t file_size = 0U;
    bool is_mmap = false;

#if !defined(_WIN32)
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        set_errf(err_msg, err_cap, "vtq: cannot open '%s': %s", path, strerror(errno));
        return VELRI_RC_ERR_IO;
    }
    struct stat st_buf;
    if (fstat(fd, &st_buf) != 0) {
        int e = errno;
        close(fd);
        set_errf(err_msg, err_cap, "vtq: cannot stat '%s': %s", path, strerror(e));
        return VELRI_RC_ERR_IO;
    }
    if (S_ISDIR(st_buf.st_mode)) {
        close(fd);
        set_errf(err_msg, err_cap, "vtq: '%s' is a directory, expected a .vtq file", path);
        return VELRI_RC_ERR_INVALID;
    }
    if (st_buf.st_size < 0 || (uint64_t)st_buf.st_size > (uint64_t)SIZE_MAX) {
        close(fd);
        set_errf(err_msg, err_cap, "vtq: file size out of range for '%s'", path);
        return VELRI_RC_ERR_IO;
    }
    file_size = (size_t)st_buf.st_size;
    if (file_size < VTQ_PREFIX_BYTES) {
        close(fd);
        set_errf(err_msg, err_cap, "vtq: truncated prefix in '%s'", path);
        return VELRI_RC_ERR_INVALID;
    }
    void *mapped = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    int map_err = errno;
    close(fd);
    if (mapped == MAP_FAILED) {
        set_errf(err_msg, err_cap, "vtq: mmap failed for '%s': %s", path, strerror(map_err));
        return VELRI_RC_ERR_IO;
    }
    base = (const uint8_t *)mapped;
    is_mmap = true;
#else
    FILE *f = fopen(path, "rb");
    if (!f) {
        set_errf(err_msg, err_cap, "vtq: cannot open '%s'", path);
        return VELRI_RC_ERR_IO;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return VELRI_RC_ERR_IO;
    }
    long lsz = ftell(f);
    if (lsz < (long)VTQ_PREFIX_BYTES) {
        fclose(f);
        set_errf(err_msg, err_cap, "vtq: truncated prefix in '%s'", path);
        return VELRI_RC_ERR_INVALID;
    }
    rewind(f);
    file_size = (size_t)lsz;
    uint8_t *buf = (uint8_t *)malloc(file_size);
    if (!buf || fread(buf, 1U, file_size, f) != file_size) {
        free(buf);
        fclose(f);
        return VELRI_RC_ERR_IO;
    }
    fclose(f);
    base = buf;
    is_mmap = false;
#endif

    sh->base = base;
    sh->file_size = file_size;
    sh->is_mmap = is_mmap;

    if (memcmp(base, k_vtq_magic, 4U) != 0) {
        set_errf(err_msg, err_cap, "vtq: invalid magic bytes in '%s'", path);
        unmap_vtq_shard(sh);
        return VELRI_RC_ERR_INVALID;
    }
    uint32_t ver = read_u32_le(base + 4U);
    if (ver != VTQ_VERSION_2) {
        set_errf(err_msg, err_cap, "vtq: unsupported container version %u (expected 2)", ver);
        unmap_vtq_shard(sh);
        return VELRI_RC_ERR_UNSUPPORTED;
    }
    sh->header_offset = read_u64_le(base + 8U);
    sh->header_len = read_u64_le(base + 16U);
    sh->data_off = read_u64_le(base + 24U);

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
    if (!is_little_endian_host()) {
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
    velri_json_iter it;
    if (velri_json_begin_object(&r, &it) != VELRI_OK) {
        set_errf(err_msg, err_cap, "vtq: config: %s", r.err_msg);
        return VELRI_RC_ERR_INVALID;
    }

    char model_type[64] = {0};
    char hidden_act[64] = {0};
    uint32_t vocab_size = 0U, max_pos = 0U, hidden = 0U, layers = 0U;
    uint32_t heads = 0U, kv_heads = 0U, head_dim = 0U, inter = 0U, sw = 0U;
    float norm_eps = 0.0f, rope_theta = 0.0f;
    bool tie_emb = false, has_tie = false;
    bool attn_bias = false, has_attn_bias = false, mlp_bias = false;

    bool more = false;
    velri_json_str k;
    velri_status st;
    while ((st = velri_json_next_member(&r, &it, &k, &more)) == VELRI_OK && more) {
        if (velri_json_str_eq(k, "model_type")) {
            size_t len = 0U;
            if (velri_json_read_string_buf(&r, model_type, sizeof(model_type), &len) != VELRI_OK) {
                set_errf(err_msg, err_cap, "vtq: invalid model_type");
                return VELRI_RC_ERR_INVALID;
            }
        } else if (velri_json_str_eq(k, "hidden_act") ||
                   velri_json_str_eq(k, "activation_function")) {
            size_t len = 0U;
            if (velri_json_read_string_buf(&r, hidden_act, sizeof(hidden_act), &len) != VELRI_OK) {
                set_errf(err_msg, err_cap, "vtq: invalid activation string");
                return VELRI_RC_ERR_INVALID;
            }
        } else if (velri_json_str_eq(k, "vocab_size")) {
            uint64_t v = 0U;
            if (velri_json_read_u64(&r, &v) != VELRI_OK || v > UINT32_MAX) return VELRI_RC_ERR_INVALID;
            vocab_size = (uint32_t)v;
        } else if (velri_json_str_eq(k, "max_position_embeddings") ||
                   velri_json_str_eq(k, "n_positions") || velri_json_str_eq(k, "n_ctx")) {
            uint64_t v = 0U;
            if (velri_json_read_u64(&r, &v) != VELRI_OK || v > UINT32_MAX) return VELRI_RC_ERR_INVALID;
            if (max_pos == 0U || velri_json_str_eq(k, "max_position_embeddings")) {
                max_pos = (uint32_t)v;
            }
        } else if (velri_json_str_eq(k, "hidden_size") || velri_json_str_eq(k, "n_embd")) {
            uint64_t v = 0U;
            if (velri_json_read_u64(&r, &v) != VELRI_OK || v > UINT32_MAX) return VELRI_RC_ERR_INVALID;
            hidden = (uint32_t)v;
        } else if (velri_json_str_eq(k, "num_hidden_layers") || velri_json_str_eq(k, "n_layer")) {
            uint64_t v = 0U;
            if (velri_json_read_u64(&r, &v) != VELRI_OK || v > UINT32_MAX) return VELRI_RC_ERR_INVALID;
            layers = (uint32_t)v;
        } else if (velri_json_str_eq(k, "num_attention_heads") || velri_json_str_eq(k, "n_head")) {
            uint64_t v = 0U;
            if (velri_json_read_u64(&r, &v) != VELRI_OK || v > UINT32_MAX) return VELRI_RC_ERR_INVALID;
            heads = (uint32_t)v;
        } else if (velri_json_str_eq(k, "num_key_value_heads")) {
            if (velri_json_peek(&r) == VELRI_JSON_NULL) {
                (void)velri_json_read_null(&r);
            } else {
                uint64_t v = 0U;
                if (velri_json_read_u64(&r, &v) != VELRI_OK || v > UINT32_MAX) return VELRI_RC_ERR_INVALID;
                kv_heads = (uint32_t)v;
            }
        } else if (velri_json_str_eq(k, "head_dim")) {
            if (velri_json_peek(&r) == VELRI_JSON_NULL) {
                (void)velri_json_read_null(&r);
            } else {
                uint64_t v = 0U;
                if (velri_json_read_u64(&r, &v) != VELRI_OK || v > UINT32_MAX) return VELRI_RC_ERR_INVALID;
                head_dim = (uint32_t)v;
            }
        } else if (velri_json_str_eq(k, "intermediate_size") || velri_json_str_eq(k, "n_inner")) {
            if (velri_json_peek(&r) == VELRI_JSON_NULL) {
                (void)velri_json_read_null(&r);
            } else {
                uint64_t v = 0U;
                if (velri_json_read_u64(&r, &v) != VELRI_OK || v > UINT32_MAX) return VELRI_RC_ERR_INVALID;
                inter = (uint32_t)v;
            }
        } else if (velri_json_str_eq(k, "sliding_window")) {
            if (velri_json_peek(&r) == VELRI_JSON_NULL) {
                (void)velri_json_read_null(&r);
            } else {
                uint64_t v = 0U;
                if (velri_json_read_u64(&r, &v) != VELRI_OK || v > UINT32_MAX) return VELRI_RC_ERR_INVALID;
                sw = (uint32_t)v;
            }
        } else if (velri_json_str_eq(k, "rms_norm_eps") ||
                   velri_json_str_eq(k, "layer_norm_epsilon")) {
            double dv = 0.0;
            if (velri_json_read_f64(&r, &dv) != VELRI_OK || !isfinite(dv) || dv <= 0.0) {
                return VELRI_RC_ERR_INVALID;
            }
            norm_eps = (float)dv;
        } else if (velri_json_str_eq(k, "rope_theta")) {
            double dv = 0.0;
            if (velri_json_read_f64(&r, &dv) != VELRI_OK || !isfinite(dv) || dv <= 0.0) {
                return VELRI_RC_ERR_INVALID;
            }
            rope_theta = (float)dv;
        } else if (velri_json_str_eq(k, "tie_word_embeddings")) {
            if (velri_json_read_bool(&r, &tie_emb) != VELRI_OK) return VELRI_RC_ERR_INVALID;
            has_tie = true;
        } else if (velri_json_str_eq(k, "attention_bias")) {
            if (velri_json_read_bool(&r, &attn_bias) != VELRI_OK) return VELRI_RC_ERR_INVALID;
            has_attn_bias = true;
        } else if (velri_json_str_eq(k, "mlp_bias")) {
            if (velri_json_read_bool(&r, &mlp_bias) != VELRI_OK) return VELRI_RC_ERR_INVALID;
        } else if (velri_json_skip(&r) != VELRI_OK) {
            set_errf(err_msg, err_cap, "vtq: config: %s", r.err_msg);
            return VELRI_RC_ERR_INVALID;
        }
    }
    if (st != VELRI_OK || velri_json_finish(&r) != VELRI_OK) {
        set_errf(err_msg, err_cap, "vtq: config: %s", r.err_msg);
        return VELRI_RC_ERR_INVALID;
    }
    if (mlp_bias) {
        set_errf(err_msg, err_cap, "vtq: mlp_bias=true is not yet supported");
        return VELRI_RC_ERR_UNSUPPORTED;
    }

    velri_model_desc d;
    memset(&d, 0, sizeof(d));
    if (strcmp(model_type, "gpt2") == 0) {
        d.arch = VELRI_ARCH_GPT2;
        d.vocab_size = vocab_size;
        d.max_position_embeddings = max_pos ? max_pos : 1024U;
        d.hidden_size = hidden;
        d.num_hidden_layers = layers;
        d.num_attention_heads = heads;
        d.num_key_value_heads = heads;
        d.head_dim = heads ? hidden / heads : 0U;
        d.intermediate_size = inter ? inter : (hidden <= UINT32_MAX / 4U ? hidden * 4U : 0U);
        d.norm_eps = norm_eps > 0.0f ? norm_eps : 1e-5f;
        d.hidden_act = VELRI_ACTIVATION_GELU_TANH;
        d.tie_word_embeddings = has_tie ? tie_emb : true;
        d.qkv_bias = true;
    } else if (strcmp(model_type, "llama") == 0 || strcmp(model_type, "qwen2") == 0) {
        bool is_qwen2 = strcmp(model_type, "qwen2") == 0;
        d.arch = VELRI_ARCH_LLAMA;
        d.vocab_size = vocab_size;
        d.max_position_embeddings = max_pos;
        d.hidden_size = hidden;
        d.num_hidden_layers = layers;
        d.num_attention_heads = heads;
        d.num_key_value_heads = kv_heads ? kv_heads : heads;
        d.head_dim = head_dim ? head_dim : (heads ? hidden / heads : 0U);
        d.intermediate_size = inter;
        d.sliding_window = sw;
        d.norm_eps = norm_eps > 0.0f ? norm_eps : 1e-5f;
        d.tie_word_embeddings = has_tie ? tie_emb : false;
        d.rope_theta = rope_theta > 0.0f ? rope_theta : 10000.0f;
        d.rotary_dim = d.head_dim;
        d.rope_mode = VELRI_ROTARY_HALF;
        d.qkv_bias = has_attn_bias ? attn_bias : is_qwen2;
        if (hidden_act[0] == '\0' || strcmp(hidden_act, "silu") == 0) {
            d.hidden_act = VELRI_ACTIVATION_SILU;
        } else if (strcmp(hidden_act, "gelu") == 0 ||
                   strcmp(hidden_act, "gelu_pytorch_tanh") == 0 ||
                   strcmp(hidden_act, "gelu_new") == 0) {
            d.hidden_act = VELRI_ACTIVATION_GELU_TANH;
        } else if (strcmp(hidden_act, "relu2") == 0) {
            d.hidden_act = VELRI_ACTIVATION_RELU2;
        } else {
            set_errf(err_msg, err_cap, "vtq: unsupported hidden_act '%s'", hidden_act);
            return VELRI_RC_ERR_UNSUPPORTED;
        }
    } else {
        set_errf(err_msg, err_cap, "vtq: unsupported model_type '%s'",
                 model_type[0] ? model_type : "<missing>");
        return VELRI_RC_ERR_UNSUPPORTED;
    }

    /* Inspect tensor dtypes for weight_type metadata (prefer first 2D projection/embedding). */
    d.weight_type = VELRI_TYPE_F32;
    for (uint32_t i = 0U; i < reader->num_tensors; ++i) {
        const velri_format_tensor_desc *td = &reader->tensors[i].desc;
        if (td->rank >= 2U) {
            if (td->raw_dtype == VELRI_FMT_DTYPE_I8 && has_suffix(td->name, ".weight")) {
                d.weight_type = VELRI_TYPE_W8A8;
                break;
            }
            if (td->raw_dtype == VELRI_FMT_DTYPE_F16 || td->raw_dtype == VELRI_FMT_DTYPE_BF16 ||
                td->raw_dtype == VELRI_FMT_DTYPE_F32) {
                d.weight_type = td->type;
                if (has_suffix(td->name, "_proj.weight") ||
                    has_suffix(td->name, ".c_attn.weight")) {
                    break;
                }
            }
        }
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
    uint32_t slot = fnv1a_32(name) & mask;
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
    };
    return &k_vtq;
}
