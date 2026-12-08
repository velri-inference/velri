#include "formats/vtq/vtq_internal.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Zero-Copy Random-Access NVMe Row Streaming for `.vtq` v2 Containers (`store: "disk"`).
 *
 * Supports all 3 table representations with `0 B` full-table RAM/VRAM allocation and
 * `0 B` hot-path heap allocations during `velri_vtq_disk_read_rows`:
 *   1. Dense 2D `F32` / `F16` / `BF16` tables (`[vocab, dim]`)
 *   2. Symmetric per-row `i8` + `f32 <name>_scale` (`aux_int8`, e.g. PLE n-gram tables)
 *   3. Quantized `.vtq` Trellis (`[vocab, dim]` via `.vtq.data`, `.vtq.slices`, `.vtq.d_row`,
 *      optional `.vtq.suh` with exact inverse `NONE`, `BLOCK_FWHT`, or `INNER_DCT` rotation)
 *
 * Uses buffered positional `velri_sys_file_pread` (never faulting the container mmap) with
 * inline zero-latency execution for small decode batches (`num_rows < 8`) and a persistent
 * worker pool (`io_threads` clamped to 1..16) for parallel prefill reads.
 */

enum {
    VTQ_DISK_DEFAULT_THREADS = 4U,
    VTQ_DISK_MAX_THREADS = 16U,
    VTQ_DISK_PARALLEL_THRESHOLD = 8U,
    VTQ_DISK_MIN_DCT_P2 = 32U,
    VTQ_DISK_MAX_ODD_Q = 512U
};

typedef enum {
    VTQ_DISK_TBL_DENSE = 0,
    VTQ_DISK_TBL_AUX_INT8 = 1,
    VTQ_DISK_TBL_TRELLIS = 2
} vtq_disk_table_kind;

typedef struct vtq_disk_table {
    char name[VELRI_MANIFEST_NAME_MAX];
    vtq_disk_table_kind kind;
    uint64_t disk_bytes;

    uint32_t vocab_size;
    uint32_t cols;
    bool cols_padded;

    /* Dense & aux_int8 payload location */
    velri_format_raw_dtype raw_dtype;
    uint32_t data_shard_idx;
    uint64_t data_offset;
    size_t row_bytes;

    /* aux_int8 sibling `<name>_scale` (F32 [vocab]) */
    uint32_t scale_shard_idx;
    uint64_t scale_offset;

    /* Quantized `.vtq` Trellis tiny metadata (0 B for `.vtq.data` / `.vtq.d_row` payload) */
    uint32_t drow_shard_idx;
    uint64_t drow_offset;
    bool drow_is_f16;
    uint32_t padded_m;
    uint32_t padded_k;
    uint32_t nsb;
    vtq_rot_kind rot_kind;
    uint32_t rot_block_size;
    uint32_t num_slices;
    uint32_t slice_cols;
    int32_t *slices;
    float *suh_f32;
    uint32_t dct_p2;
    uint32_t dct_q;
    float *dct_tbl;
} vtq_disk_table;

typedef struct {
    const vtq_disk_table *table;
    const int32_t *row_ids;
    size_t num_rows;
    float *out_f32;
    size_t row_dim;
} vtq_disk_job;

typedef struct vtq_disk_ctx vtq_disk_ctx;

typedef struct {
    vtq_disk_ctx *ctx;
    uint32_t worker_idx;
    velri_os_thread *thread;
    uint8_t *byte_scratch;
    float *float_scratch;
    float *dct_tmp;
} vtq_disk_worker;

struct vtq_disk_ctx {
    const velri_format_reader *reader;
    velri_sys_file **shard_files;
    uint32_t num_shards;

    vtq_disk_table **tables;
    uint32_t num_tables;
    uint32_t cap_tables;

    uint32_t num_threads; /* Total participating threads including caller (1..16) */
    uint32_t num_bg_workers;
    vtq_disk_worker workers[VTQ_DISK_MAX_THREADS];
    size_t byte_scratch_cap;
    size_t float_scratch_cap;
    size_t dct_tmp_cap;

    /* Serializes `disk_read_rows` across concurrent sessions sharing one program. */
    velri_os_mutex *call_mtx;

    /* Persistent worker-pool synchronization (only created when num_bg_workers > 0). */
    velri_os_mutex *pool_mtx;
    velri_os_cond *cv_work;
    velri_os_cond *cv_done;
    uint64_t job_gen;
    uint32_t workers_done;
    bool stop;
    vtq_disk_job active_job;
    velri_rc job_rc;
};

/* ---- Exact Positional I/O & Format Classification Helpers ---- */

static velri_rc pread_exact(const velri_sys_file *file, uint64_t offset, void *dst, size_t bytes) {
    uint8_t *p = (uint8_t *)dst;
    size_t done = 0U;
    while (done < bytes) {
        size_t got = 0U;
        velri_sys_io_status st =
            velri_sys_file_pread(file, offset + (uint64_t)done, p + done, bytes - done, &got);
        if (st != VELRI_SYS_IO_OK || got == 0U) {
            return VELRI_RC_ERR_IO;
        }
        done += got;
    }
    return VELRI_RC_OK;
}

static size_t dense_elem_bytes(velri_format_raw_dtype dt) {
    switch (dt) {
    case VELRI_FMT_DTYPE_F32:  return 4U;
    case VELRI_FMT_DTYPE_F16:  return 2U;
    case VELRI_FMT_DTYPE_BF16: return 2U;
    default:                   return 0U;
    }
}

static bool format_scale_name(const char *canonical_name, char out[VELRI_MANIFEST_NAME_MAX]) {
    int n = snprintf(out, VELRI_MANIFEST_NAME_MAX, "%s_scale", canonical_name);
    return n > 0 && (size_t)n < VELRI_MANIFEST_NAME_MAX;
}

static void build_dct_table_f32(uint32_t q, float *dct_tbl) {
    const double pi_over_2q = 3.14159265358979323846 / (2.0 * (double)q);
    const double c0 = sqrt(1.0 / (double)q);
    const double c1 = sqrt(2.0 / (double)q);
    for (uint32_t m = 0U; m < q; ++m) {
        const double sc = (m == 0U) ? c0 : c1;
        for (uint32_t n = 0U; n < q; ++n) {
            dct_tbl[(size_t)m * (size_t)q + (size_t)n] =
                (float)(sc * cos(pi_over_2q * (double)m * (double)(2U * n + 1U)));
        }
    }
}

/* ---- Exact Inverse Rotation Transforms (matching velri-lib FWHT / Inner-DCT) ---- */

static void fwht_strided_inplace_f32(float *buf, uint32_t n_pow2, uint32_t stride) {
    for (uint32_t h = 1U; h < n_pow2; h <<= 1U) {
        uint32_t step = h << 1U;
        for (uint32_t p = 0U; p < n_pow2; p += step) {
            for (uint32_t i = 0U; i < h; ++i) {
                float *a = buf + (size_t)(p + i) * (size_t)stride;
                float *b = buf + (size_t)(p + i + h) * (size_t)stride;
                for (uint32_t m = 0U; m < stride; ++m) {
                    float u = a[m];
                    float v = b[m];
                    a[m] = u + v;
                    b[m] = u - v;
                }
            }
        }
    }
    const float inv_sqrt = 1.0f / sqrtf((float)n_pow2);
    const size_t total = (size_t)n_pow2 * (size_t)stride;
    for (size_t i = 0U; i < total; ++i) {
        buf[i] *= inv_sqrt;
    }
}

static void apply_trellis_inv_rotation(const vtq_disk_table *tbl, float *rot_row, float *dct_tmp,
                                       float *out_row, size_t row_dim) {
    if (tbl->rot_kind == VTQ_ROT_NONE) {
        if (tbl->suh_f32) {
            for (size_t j = 0U; j < row_dim; ++j) {
                out_row[j] = rot_row[j] * tbl->suh_f32[j];
            }
        } else {
            memcpy(out_row, rot_row, row_dim * sizeof(float));
        }
        return;
    }

    if (tbl->rot_kind == VTQ_ROT_BLOCK_FWHT) {
        const uint32_t bs = tbl->rot_block_size;
        for (uint32_t c0 = 0U; c0 < tbl->padded_k; c0 += bs) {
            fwht_strided_inplace_f32(rot_row + c0, bs, 1U);
        }
        if (tbl->suh_f32) {
            for (size_t j = 0U; j < row_dim; ++j) {
                out_row[j] = rot_row[j] * tbl->suh_f32[j];
            }
        } else {
            memcpy(out_row, rot_row, row_dim * sizeof(float));
        }
        return;
    }

    /* VTQ_ROT_INNER_DCT (inverse Kronecker DCT-II + FWHT, post-suh). */
    const uint32_t p2 = tbl->dct_p2;
    const uint32_t q = tbl->dct_q;
    if (q > 1U) {
        for (uint32_t p = 0U; p < p2; ++p) {
            float *seg = rot_row + (size_t)p * (size_t)q;
            memset(dct_tmp, 0, (size_t)q * sizeof(float));
            for (uint32_t j = 0U; j < q; ++j) {
                float sj = seg[j];
                const float *trow = tbl->dct_tbl + (size_t)j * (size_t)q;
                for (uint32_t i = 0U; i < q; ++i) {
                    dct_tmp[i] += trow[i] * sj;
                }
            }
            memcpy(seg, dct_tmp, (size_t)q * sizeof(float));
        }
    }
    fwht_strided_inplace_f32(rot_row, p2, q);
    if (tbl->suh_f32) {
        for (size_t j = 0U; j < row_dim; ++j) {
            out_row[j] = rot_row[j] * tbl->suh_f32[j];
        }
    } else {
        memcpy(out_row, rot_row, row_dim * sizeof(float));
    }
}

/* ---- Per-Row Readers (Zero Hot-Path Allocations) ---- */

static velri_rc read_single_row(const vtq_disk_ctx *ctx, vtq_disk_worker *w,
                                const vtq_disk_table *tbl, int32_t row_id, float *out_row,
                                size_t row_dim) {
    if (row_id < 0 || (uint32_t)row_id >= tbl->vocab_size) {
        return VELRI_RC_ERR_INVALID;
    }
    const uint32_t ridx = (uint32_t)row_id;

    if (tbl->kind == VTQ_DISK_TBL_DENSE) {
        const velri_sys_file *f = ctx->shard_files[tbl->data_shard_idx];
        const uint64_t off = tbl->data_offset + (uint64_t)ridx * (uint64_t)tbl->row_bytes;
        if (tbl->raw_dtype == VELRI_FMT_DTYPE_F32) {
            return pread_exact(f, off, out_row, row_dim * sizeof(float));
        }
        velri_rc rc = pread_exact(f, off, w->byte_scratch, row_dim * sizeof(uint16_t));
        if (rc != VELRI_RC_OK) {
            return rc;
        }
        const uint16_t *src16 = (const uint16_t *)w->byte_scratch;
        if (tbl->raw_dtype == VELRI_FMT_DTYPE_F16) {
            for (size_t j = 0U; j < row_dim; ++j) {
                out_row[j] = velri_f16_to_f32(src16[j]);
            }
        } else {
            velri_bf16_to_f32_bulk(src16, out_row, row_dim);
        }
        return VELRI_RC_OK;
    }

    if (tbl->kind == VTQ_DISK_TBL_AUX_INT8) {
        const velri_sys_file *df = ctx->shard_files[tbl->data_shard_idx];
        const velri_sys_file *sf = ctx->shard_files[tbl->scale_shard_idx];
        const uint64_t doff = tbl->data_offset + (uint64_t)ridx * (uint64_t)tbl->row_bytes;
        const uint64_t soff = tbl->scale_offset + (uint64_t)ridx * sizeof(float);
        velri_rc rc = pread_exact(df, doff, w->byte_scratch, row_dim);
        if (rc != VELRI_RC_OK) {
            return rc;
        }
        float scale = 0.0f;
        rc = pread_exact(sf, soff, &scale, sizeof(scale));
        if (rc != VELRI_RC_OK) {
            return rc;
        }
        const int8_t *q = (const int8_t *)w->byte_scratch;
        for (size_t j = 0U; j < row_dim; ++j) {
            out_row[j] = (float)q[j] * scale;
        }
        return VELRI_RC_OK;
    }

    /* VTQ_DISK_TBL_TRELLIS: locate slice, pread ONLY 1 super-tile row group + 1 d_row entry. */
    for (uint32_t s = 0U; s < tbl->num_slices; ++s) {
        const int32_t *srow = tbl->slices + (size_t)s * (size_t)tbl->slice_cols;
        uint32_t r0 = (uint32_t)srow[0];
        uint32_t r1 = (uint32_t)srow[1];
        if (ridx < r0 || ridx >= r1) {
            continue;
        }
        const vtq_trellis_codec_entry *codec = &ctx->reader->codecs[(uint32_t)srow[2]];
        const uint32_t local_r = ridx - r0;
        const uint32_t bg = local_r >> 4U;
        const uint32_t r = local_r & 15U;
        const size_t bg_bytes = (size_t)tbl->nsb * (size_t)codec->st_bytes;
        const uint64_t bg_off =
            tbl->data_offset + (uint64_t)(uint32_t)srow[3] + (uint64_t)bg * (uint64_t)bg_bytes;

        velri_rc rc = pread_exact(ctx->shard_files[tbl->data_shard_idx], bg_off, w->byte_scratch,
                                  bg_bytes);
        if (rc != VELRI_RC_OK) {
            return rc;
        }

        float dr = 0.0f;
        if (tbl->drow_is_f16) {
            uint16_t bits = 0U;
            rc = pread_exact(ctx->shard_files[tbl->drow_shard_idx],
                             tbl->drow_offset + (uint64_t)ridx * sizeof(uint16_t), &bits,
                             sizeof(bits));
            if (rc != VELRI_RC_OK) {
                return rc;
            }
            dr = velri_f16_to_f32(bits);
        } else {
            rc = pread_exact(ctx->shard_files[tbl->drow_shard_idx],
                             tbl->drow_offset + (uint64_t)ridx * sizeof(float), &dr, sizeof(dr));
            if (rc != VELRI_RC_OK) {
                return rc;
            }
        }

        vtq_trellis_decode_single_row_base(w->byte_scratch, dr, codec, r, tbl->padded_k,
                                           w->float_scratch);
        apply_trellis_inv_rotation(tbl, w->float_scratch, w->dct_tmp, out_row, row_dim);
        return VELRI_RC_OK;
    }

    memset(out_row, 0, row_dim * sizeof(float));
    return VELRI_RC_OK;
}

static velri_rc exec_worker_slice(vtq_disk_ctx *ctx, const vtq_disk_job *job, uint32_t worker_idx,
                                  uint32_t num_active) {
    size_t start = (job->num_rows * (size_t)worker_idx) / (size_t)num_active;
    size_t end = (job->num_rows * (size_t)(worker_idx + 1U)) / (size_t)num_active;
    vtq_disk_worker *w = &ctx->workers[worker_idx];
    for (size_t i = start; i < end; ++i) {
        velri_rc rc = read_single_row(ctx, w, job->table, job->row_ids[i],
                                      job->out_f32 + i * job->row_dim, job->row_dim);
        if (rc != VELRI_RC_OK) {
            return rc;
        }
    }
    return VELRI_RC_OK;
}

static void vtq_disk_worker_main(void *arg) {
    vtq_disk_worker *w = (vtq_disk_worker *)arg;
    vtq_disk_ctx *ctx = w->ctx;
    uint64_t seen_gen = 0ULL;

    velri_os_mutex_lock(ctx->pool_mtx);
    for (;;) {
        while (!ctx->stop && ctx->job_gen == seen_gen) {
            velri_os_cond_wait(ctx->cv_work, ctx->pool_mtx);
        }
        if (ctx->stop) {
            velri_os_mutex_unlock(ctx->pool_mtx);
            return;
        }
        seen_gen = ctx->job_gen;
        vtq_disk_job job = ctx->active_job;
        velri_os_mutex_unlock(ctx->pool_mtx);

        velri_rc rc = exec_worker_slice(ctx, &job, w->worker_idx, ctx->num_threads);

        velri_os_mutex_lock(ctx->pool_mtx);
        if (rc != VELRI_RC_OK && ctx->job_rc == VELRI_RC_OK) {
            ctx->job_rc = rc;
        }
        ctx->workers_done++;
        if (ctx->workers_done == ctx->num_bg_workers) {
            velri_os_cond_signal(ctx->cv_done);
        }
    }
}

/* ---- Pre-Allocated Per-Worker Scratch Growth (Prepare-Time Only) ---- */

static bool ensure_worker_scratch(vtq_disk_ctx *ctx, size_t need_bytes, size_t need_floats,
                                  size_t need_dct_tmp) {
    bool grow_b = (need_bytes > ctx->byte_scratch_cap);
    bool grow_f = (need_floats > ctx->float_scratch_cap);
    bool grow_d = (need_dct_tmp > ctx->dct_tmp_cap);
    if (!grow_b && !grow_f && !grow_d) {
        return true;
    }

    uint8_t *new_b[VTQ_DISK_MAX_THREADS] = {nullptr};
    float *new_f[VTQ_DISK_MAX_THREADS] = {nullptr};
    float *new_d[VTQ_DISK_MAX_THREADS] = {nullptr};

    for (uint32_t i = 0U; i < ctx->num_threads; ++i) {
        if (grow_b) {
            new_b[i] = (uint8_t *)velri_os_aligned_alloc(64U, need_bytes);
            if (!new_b[i]) goto fail;
        }
        if (grow_f) {
            new_f[i] = (float *)velri_os_aligned_alloc(64U, need_floats * sizeof(float));
            if (!new_f[i]) goto fail;
        }
        if (grow_d) {
            new_d[i] = (float *)velri_os_aligned_alloc(64U, need_dct_tmp * sizeof(float));
            if (!new_d[i]) goto fail;
        }
    }

    for (uint32_t i = 0U; i < ctx->num_threads; ++i) {
        if (grow_b) {
            velri_os_aligned_free(ctx->workers[i].byte_scratch);
            ctx->workers[i].byte_scratch = new_b[i];
        }
        if (grow_f) {
            velri_os_aligned_free(ctx->workers[i].float_scratch);
            ctx->workers[i].float_scratch = new_f[i];
        }
        if (grow_d) {
            velri_os_aligned_free(ctx->workers[i].dct_tmp);
            ctx->workers[i].dct_tmp = new_d[i];
        }
    }
    if (grow_b) ctx->byte_scratch_cap = need_bytes;
    if (grow_f) ctx->float_scratch_cap = need_floats;
    if (grow_d) ctx->dct_tmp_cap = need_dct_tmp;
    return true;

fail:
    for (uint32_t i = 0U; i < ctx->num_threads; ++i) {
        velri_os_aligned_free(new_b[i]);
        velri_os_aligned_free(new_f[i]);
        velri_os_aligned_free(new_d[i]);
    }
    return false;
}

static void destroy_disk_table(vtq_disk_table *tbl) {
    if (!tbl) {
        return;
    }
    free(tbl->slices);
    velri_os_aligned_free(tbl->suh_f32);
    velri_os_aligned_free(tbl->dct_tbl);
    free(tbl);
}

static velri_rc validate_trellis_dct_dims(uint32_t padded_k, uint32_t *out_p2, uint32_t *out_q) {
    uint32_t p2 = padded_k & (~padded_k + 1U);
    uint32_t q = (p2 > 0U) ? (padded_k / p2) : 0U;
    if (p2 < (uint32_t)VTQ_DISK_MIN_DCT_P2 || q == 0U) {
        return VELRI_RC_ERR_INVALID;
    }
    if (q > (uint32_t)VTQ_DISK_MAX_ODD_Q) {
        return VELRI_RC_ERR_UNSUPPORTED;
    }
    if (out_p2) *out_p2 = p2;
    if (out_q) *out_q = q;
    return VELRI_RC_OK;
}

static void fill_table_info(const vtq_disk_table *tbl, velri_format_disk_table_info *out_info) {
    if (!out_info) {
        return;
    }
    *out_info = (velri_format_disk_table_info){
        .disk_bytes = tbl->disk_bytes,
        .num_rows = tbl->vocab_size,
        .cols = tbl->cols,
        .cols_padded = tbl->cols_padded,
    };
}

/* ---- Public VTQ Disk Vtable Implementation ---- */

velri_rc velri_vtq_disk_query_table(const velri_format_reader *reader, const char *canonical_name,
                                    velri_format_disk_table_info *out_info) {
    if (!reader || !canonical_name || canonical_name[0] == '\0' || !out_info) {
        return VELRI_RC_ERR_INVALID;
    }
    memset(out_info, 0, sizeof(*out_info));

    vtq_trellis_weight_info qi;
    if (velri_vtq_query_trellis_weight(reader, canonical_name, &qi)) {
        if (qi.rot_kind == VTQ_ROT_INNER_DCT) {
            velri_rc drc = validate_trellis_dct_dims(qi.padded_k, nullptr, nullptr);
            if (drc != VELRI_RC_OK) {
                return drc;
            }
        }
        velri_format_tensor_desc td_data, td_drow, td_slices, td_suh;
        if (velri_vtq_find_tensor(reader, qi.data_name, &td_data, nullptr) != VELRI_RC_OK ||
            velri_vtq_find_tensor(reader, qi.d_row_name, &td_drow, nullptr) != VELRI_RC_OK ||
            velri_vtq_find_tensor(reader, qi.slices_name, &td_slices, nullptr) != VELRI_RC_OK) {
            return VELRI_RC_ERR_NOT_FOUND;
        }
        uint64_t total = (uint64_t)td_data.byte_size + (uint64_t)td_drow.byte_size +
                         (uint64_t)td_slices.byte_size;
        if (qi.has_suh) {
            if (velri_vtq_find_tensor(reader, qi.suh_name, &td_suh, nullptr) != VELRI_RC_OK) {
                return VELRI_RC_ERR_NOT_FOUND;
            }
            total += (uint64_t)td_suh.byte_size;
        }
        *out_info = (velri_format_disk_table_info){
            .disk_bytes = total,
            .num_rows = (qi.orig_m > 0U) ? qi.orig_m : qi.padded_m,
            .cols = (qi.orig_k > 0U) ? qi.orig_k : qi.padded_k,
            .cols_padded = (qi.orig_k == 0U),
        };
        return VELRI_RC_OK;
    }

    velri_format_tensor_desc td;
    velri_rc rc = velri_vtq_find_tensor(reader, canonical_name, &td, nullptr);
    if (rc != VELRI_RC_OK) {
        return rc;
    }
    if (td.rank != 2U || td.dims[0] == 0U || td.dims[1] == 0U ||
        td.dims[0] > (size_t)UINT32_MAX || td.dims[1] > (size_t)UINT32_MAX) {
        return VELRI_RC_ERR_UNSUPPORTED;
    }
    if (dense_elem_bytes(td.raw_dtype) > 0U) {
        *out_info = (velri_format_disk_table_info){
            .disk_bytes = (uint64_t)td.byte_size,
            .num_rows = (uint32_t)td.dims[0],
            .cols = (uint32_t)td.dims[1],
            .cols_padded = false,
        };
        return VELRI_RC_OK;
    }
    if (td.raw_dtype == VELRI_FMT_DTYPE_I8) {
        char scale_name[VELRI_MANIFEST_NAME_MAX];
        if (!format_scale_name(canonical_name, scale_name)) {
            return VELRI_RC_ERR_OVERFLOW;
        }
        velri_format_tensor_desc sd;
        rc = velri_vtq_find_tensor(reader, scale_name, &sd, nullptr);
        if (rc != VELRI_RC_OK) {
            return rc;
        }
        if (sd.raw_dtype != VELRI_FMT_DTYPE_F32 || sd.rank != 1U || sd.dims[0] != td.dims[0]) {
            return VELRI_RC_ERR_INVALID;
        }
        *out_info = (velri_format_disk_table_info){
            .disk_bytes = (uint64_t)td.byte_size + (uint64_t)sd.byte_size,
            .num_rows = (uint32_t)td.dims[0],
            .cols = (uint32_t)td.dims[1],
            .cols_padded = false,
        };
        return VELRI_RC_OK;
    }
    return VELRI_RC_ERR_UNSUPPORTED;
}

void *velri_vtq_disk_open(const velri_format_reader *reader, uint32_t io_threads, char *err_msg,
                          size_t err_cap) {
    if (err_msg && err_cap > 0U) {
        err_msg[0] = '\0';
    }
    if (!reader || reader->num_shards == 0U) {
        velri_set_errf(err_msg, err_cap, "vtq disk: invalid container reader");
        return nullptr;
    }
    vtq_disk_ctx *ctx = (vtq_disk_ctx *)calloc(1U, sizeof(*ctx));
    if (!ctx) {
        velri_set_errf(err_msg, err_cap, "vtq disk: out of memory");
        return nullptr;
    }
    ctx->reader = reader;
    ctx->num_shards = reader->num_shards;
    ctx->shard_files = (velri_sys_file **)calloc(reader->num_shards, sizeof(*ctx->shard_files));
    if (!ctx->shard_files) {
        velri_set_errf(err_msg, err_cap, "vtq disk: out of memory");
        velri_vtq_disk_close(ctx);
        return nullptr;
    }

    for (uint32_t s = 0U; s < reader->num_shards; ++s) {
        if (!reader->shards[s].path || reader->shards[s].path[0] == '\0') {
            velri_set_errf(err_msg, err_cap, "vtq disk: missing path for shard %u", s);
            velri_vtq_disk_close(ctx);
            return nullptr;
        }
        velri_sys_io_status st = velri_sys_file_open_ro(reader->shards[s].path, false,
                                                        &ctx->shard_files[s], err_msg, err_cap);
        if (st != VELRI_SYS_IO_OK) {
            velri_vtq_disk_close(ctx);
            return nullptr;
        }
    }

    if (!velri_os_mutex_create(&ctx->call_mtx)) {
        velri_set_errf(err_msg, err_cap, "vtq disk: failed creating call mutex");
        velri_vtq_disk_close(ctx);
        return nullptr;
    }

    uint32_t nthreads = (io_threads > 0U) ? io_threads : (uint32_t)VTQ_DISK_DEFAULT_THREADS;
    if (nthreads > (uint32_t)VTQ_DISK_MAX_THREADS) {
        nthreads = (uint32_t)VTQ_DISK_MAX_THREADS;
    }
    ctx->num_threads = 1U;
    ctx->workers[0].ctx = ctx;
    ctx->workers[0].worker_idx = 0U;

    if (nthreads > 1U) {
        if (!velri_os_mutex_create(&ctx->pool_mtx) || !velri_os_cond_create(&ctx->cv_work) ||
            !velri_os_cond_create(&ctx->cv_done)) {
            velri_set_errf(err_msg, err_cap, "vtq disk: failed creating worker pool sync");
            velri_vtq_disk_close(ctx);
            return nullptr;
        }
        for (uint32_t w = 1U; w < nthreads; ++w) {
            ctx->workers[w].ctx = ctx;
            ctx->workers[w].worker_idx = w;
            if (!velri_os_thread_spawn(&ctx->workers[w].thread, vtq_disk_worker_main,
                                       &ctx->workers[w])) {
                break;
            }
            ctx->num_bg_workers++;
            ctx->num_threads++;
        }
    }
    return ctx;
}

velri_rc velri_vtq_disk_prepare_table(void *disk_ctx_raw, const char *canonical_name,
                                      void **out_table_handle,
                                      velri_format_disk_table_info *out_info) {
    vtq_disk_ctx *ctx = (vtq_disk_ctx *)disk_ctx_raw;
    if (!ctx || !canonical_name || canonical_name[0] == '\0' || !out_table_handle) {
        return VELRI_RC_ERR_INVALID;
    }
    *out_table_handle = nullptr;
    if (out_info) {
        memset(out_info, 0, sizeof(*out_info));
    }

    for (uint32_t i = 0U; i < ctx->num_tables; ++i) {
        if (strcmp(ctx->tables[i]->name, canonical_name) == 0) {
            *out_table_handle = ctx->tables[i];
            fill_table_info(ctx->tables[i], out_info);
            return VELRI_RC_OK;
        }
    }

    vtq_disk_table *tbl = (vtq_disk_table *)calloc(1U, sizeof(*tbl));
    if (!tbl) {
        return VELRI_RC_ERR_NOMEM;
    }
    snprintf(tbl->name, sizeof(tbl->name), "%s", canonical_name);

    size_t need_bytes = 0U;
    size_t need_floats = 0U;
    size_t need_dct_tmp = 0U;

    vtq_trellis_weight_info qi;
    if (velri_vtq_query_trellis_weight(ctx->reader, canonical_name, &qi)) {
        velri_format_tensor_desc td_data, td_drow, td_slices, td_suh;
        const void *slices_ptr = nullptr;
        const void *suh_ptr = nullptr;
        if (velri_vtq_find_tensor(ctx->reader, qi.data_name, &td_data, nullptr) != VELRI_RC_OK ||
            velri_vtq_find_tensor(ctx->reader, qi.d_row_name, &td_drow, nullptr) != VELRI_RC_OK ||
            velri_vtq_find_tensor(ctx->reader, qi.slices_name, &td_slices, &slices_ptr) !=
                VELRI_RC_OK ||
            !slices_ptr) {
            destroy_disk_table(tbl);
            return VELRI_RC_ERR_NOT_FOUND;
        }
        if (td_data.shard_index >= ctx->num_shards || td_drow.shard_index >= ctx->num_shards) {
            destroy_disk_table(tbl);
            return VELRI_RC_ERR_INVALID;
        }
        tbl->kind = VTQ_DISK_TBL_TRELLIS;
        tbl->data_shard_idx = td_data.shard_index;
        tbl->data_offset = td_data.byte_offset;
        tbl->drow_shard_idx = td_drow.shard_index;
        tbl->drow_offset = td_drow.byte_offset;
        tbl->drow_is_f16 = (qi.d_row_dtype == VELRI_DTYPE_F16);
        tbl->padded_m = qi.padded_m;
        tbl->padded_k = qi.padded_k;
        tbl->nsb = qi.padded_k / VTQ_TRELLIS_TILE_COLS;
        tbl->vocab_size = (qi.orig_m > 0U) ? qi.orig_m : qi.padded_m;
        tbl->cols = (qi.orig_k > 0U) ? qi.orig_k : qi.padded_k;
        tbl->cols_padded = (qi.orig_k == 0U);
        tbl->rot_kind = qi.rot_kind;
        tbl->rot_block_size = qi.rot_block_size;
        tbl->num_slices = qi.num_slices;
        tbl->slice_cols = qi.slice_cols;
        tbl->disk_bytes = (uint64_t)td_data.byte_size + (uint64_t)td_drow.byte_size +
                          (uint64_t)td_slices.byte_size;

        tbl->slices = (int32_t *)malloc(td_slices.byte_size);
        if (!tbl->slices) {
            destroy_disk_table(tbl);
            return VELRI_RC_ERR_NOMEM;
        }
        memcpy(tbl->slices, slices_ptr, td_slices.byte_size);

        if (qi.has_suh) {
            if (velri_vtq_find_tensor(ctx->reader, qi.suh_name, &td_suh, &suh_ptr) != VELRI_RC_OK ||
                !suh_ptr) {
                destroy_disk_table(tbl);
                return VELRI_RC_ERR_NOT_FOUND;
            }
            tbl->disk_bytes += (uint64_t)td_suh.byte_size;
            tbl->suh_f32 = (float *)velri_os_aligned_alloc(64U, (size_t)qi.padded_k * sizeof(float));
            if (!tbl->suh_f32) {
                destroy_disk_table(tbl);
                return VELRI_RC_ERR_NOMEM;
            }
            if (td_suh.raw_dtype == VELRI_FMT_DTYPE_F32) {
                memcpy(tbl->suh_f32, suh_ptr, (size_t)qi.padded_k * sizeof(float));
            } else if (td_suh.raw_dtype == VELRI_FMT_DTYPE_F16) {
                const uint16_t *s16 = (const uint16_t *)suh_ptr;
                for (uint32_t i = 0U; i < qi.padded_k; ++i) {
                    tbl->suh_f32[i] = velri_f16_to_f32(s16[i]);
                }
            } else {
                destroy_disk_table(tbl);
                return VELRI_RC_ERR_UNSUPPORTED;
            }
        }

        if (tbl->rot_kind == VTQ_ROT_INNER_DCT) {
            velri_rc drc = validate_trellis_dct_dims(qi.padded_k, &tbl->dct_p2, &tbl->dct_q);
            if (drc != VELRI_RC_OK) {
                destroy_disk_table(tbl);
                return drc;
            }
            if (tbl->dct_q > 1U) {
                tbl->dct_tbl = (float *)velri_os_aligned_alloc(
                    64U, (size_t)tbl->dct_q * (size_t)tbl->dct_q * sizeof(float));
                if (!tbl->dct_tbl) {
                    destroy_disk_table(tbl);
                    return VELRI_RC_ERR_NOMEM;
                }
                build_dct_table_f32(tbl->dct_q, tbl->dct_tbl);
                need_dct_tmp = (size_t)tbl->dct_q;
            }
        } else if (tbl->rot_kind == VTQ_ROT_BLOCK_FWHT) {
            if (tbl->rot_block_size == 0U || (tbl->rot_block_size & (tbl->rot_block_size - 1U)) != 0U ||
                (qi.padded_k % tbl->rot_block_size) != 0U) {
                destroy_disk_table(tbl);
                return VELRI_RC_ERR_INVALID;
            }
        }

        uint32_t max_st_bytes = 0U;
        for (uint32_t s = 0U; s < tbl->num_slices; ++s) {
            uint32_t fi = (uint32_t)tbl->slices[(size_t)s * (size_t)tbl->slice_cols + 2U];
            uint32_t sb = ctx->reader->codecs[fi].st_bytes;
            if (sb > max_st_bytes) {
                max_st_bytes = sb;
            }
        }
        need_bytes = (size_t)tbl->nsb * (size_t)max_st_bytes;
        need_floats = (size_t)tbl->padded_k;
    } else {
        velri_format_tensor_desc td;
        velri_rc rc = velri_vtq_find_tensor(ctx->reader, canonical_name, &td, nullptr);
        if (rc != VELRI_RC_OK) {
            destroy_disk_table(tbl);
            return rc;
        }
        if (td.rank != 2U || td.dims[0] == 0U || td.dims[1] == 0U ||
            td.dims[0] > (size_t)UINT32_MAX || td.dims[1] > (size_t)UINT32_MAX ||
            td.shard_index >= ctx->num_shards) {
            destroy_disk_table(tbl);
            return VELRI_RC_ERR_UNSUPPORTED;
        }
        tbl->vocab_size = (uint32_t)td.dims[0];
        tbl->cols = (uint32_t)td.dims[1];
        tbl->raw_dtype = td.raw_dtype;
        tbl->data_shard_idx = td.shard_index;
        tbl->data_offset = td.byte_offset;

        size_t eb = dense_elem_bytes(td.raw_dtype);
        if (eb > 0U) {
            tbl->kind = VTQ_DISK_TBL_DENSE;
            tbl->row_bytes = (size_t)tbl->cols * eb;
            tbl->disk_bytes = (uint64_t)td.byte_size;
            if (td.raw_dtype != VELRI_FMT_DTYPE_F32) {
                need_bytes = tbl->row_bytes;
            }
        } else if (td.raw_dtype == VELRI_FMT_DTYPE_I8) {
            char scale_name[VELRI_MANIFEST_NAME_MAX];
            if (!format_scale_name(canonical_name, scale_name)) {
                destroy_disk_table(tbl);
                return VELRI_RC_ERR_OVERFLOW;
            }
            velri_format_tensor_desc sd;
            rc = velri_vtq_find_tensor(ctx->reader, scale_name, &sd, nullptr);
            if (rc != VELRI_RC_OK) {
                destroy_disk_table(tbl);
                return rc;
            }
            if (sd.raw_dtype != VELRI_FMT_DTYPE_F32 || sd.rank != 1U ||
                sd.dims[0] != td.dims[0] || sd.shard_index >= ctx->num_shards) {
                destroy_disk_table(tbl);
                return VELRI_RC_ERR_INVALID;
            }
            tbl->kind = VTQ_DISK_TBL_AUX_INT8;
            tbl->row_bytes = (size_t)tbl->cols;
            tbl->scale_shard_idx = sd.shard_index;
            tbl->scale_offset = sd.byte_offset;
            tbl->disk_bytes = (uint64_t)td.byte_size + (uint64_t)sd.byte_size;
            need_bytes = tbl->row_bytes;
        } else {
            destroy_disk_table(tbl);
            return VELRI_RC_ERR_UNSUPPORTED;
        }
    }

    if (!ensure_worker_scratch(ctx, need_bytes, need_floats, need_dct_tmp)) {
        destroy_disk_table(tbl);
        return VELRI_RC_ERR_NOMEM;
    }

    if (ctx->num_tables == ctx->cap_tables) {
        uint32_t nc = ctx->cap_tables ? ctx->cap_tables * 2U : 4U;
        vtq_disk_table **nt =
            (vtq_disk_table **)realloc(ctx->tables, (size_t)nc * sizeof(*ctx->tables));
        if (!nt) {
            destroy_disk_table(tbl);
            return VELRI_RC_ERR_NOMEM;
        }
        ctx->tables = nt;
        ctx->cap_tables = nc;
    }
    ctx->tables[ctx->num_tables++] = tbl;
    *out_table_handle = tbl;
    fill_table_info(tbl, out_info);
    return VELRI_RC_OK;
}

velri_rc velri_vtq_disk_read_rows(void *disk_ctx_raw, void *table_handle, const int32_t *row_ids,
                                  size_t num_rows, float *out_f32, size_t row_dim) {
    vtq_disk_ctx *ctx = (vtq_disk_ctx *)disk_ctx_raw;
    const vtq_disk_table *tbl = (const vtq_disk_table *)table_handle;
    if (!ctx || !tbl || (num_rows > 0U && (!row_ids || !out_f32)) || row_dim == 0U ||
        row_dim > (size_t)tbl->cols) {
        return VELRI_RC_ERR_INVALID;
    }
    if (num_rows == 0U) {
        return VELRI_RC_OK;
    }

    velri_os_mutex_lock(ctx->call_mtx);

    const vtq_disk_job job = {
        .table = tbl,
        .row_ids = row_ids,
        .num_rows = num_rows,
        .out_f32 = out_f32,
        .row_dim = row_dim,
    };

    velri_rc rc = VELRI_RC_OK;
    if (ctx->num_bg_workers == 0U || num_rows < (size_t)VTQ_DISK_PARALLEL_THRESHOLD) {
        rc = exec_worker_slice(ctx, &job, 0U, 1U);
    } else {
        velri_os_mutex_lock(ctx->pool_mtx);
        ctx->active_job = job;
        ctx->job_rc = VELRI_RC_OK;
        ctx->workers_done = 0U;
        ctx->job_gen++;
        velri_os_cond_broadcast(ctx->cv_work);
        velri_os_mutex_unlock(ctx->pool_mtx);

        /* Caller executes slice 0 in parallel with background workers 1..num_threads-1. */
        velri_rc rc0 = exec_worker_slice(ctx, &job, 0U, ctx->num_threads);

        velri_os_mutex_lock(ctx->pool_mtx);
        while (ctx->workers_done < ctx->num_bg_workers) {
            velri_os_cond_wait(ctx->cv_done, ctx->pool_mtx);
        }
        rc = (rc0 != VELRI_RC_OK) ? rc0 : ctx->job_rc;
        velri_os_mutex_unlock(ctx->pool_mtx);
    }

    velri_os_mutex_unlock(ctx->call_mtx);
    return rc;
}

void velri_vtq_disk_close(void *disk_ctx_raw) {
    vtq_disk_ctx *ctx = (vtq_disk_ctx *)disk_ctx_raw;
    if (!ctx) {
        return;
    }
    if (ctx->pool_mtx && ctx->cv_work && ctx->num_bg_workers > 0U) {
        velri_os_mutex_lock(ctx->pool_mtx);
        ctx->stop = true;
        velri_os_cond_broadcast(ctx->cv_work);
        velri_os_mutex_unlock(ctx->pool_mtx);
    }
    for (uint32_t w = 1U; w < ctx->num_threads; ++w) {
        if (ctx->workers[w].thread) {
            velri_os_thread_join(ctx->workers[w].thread);
        }
    }
    for (uint32_t w = 0U; w < VTQ_DISK_MAX_THREADS; ++w) {
        velri_os_aligned_free(ctx->workers[w].byte_scratch);
        velri_os_aligned_free(ctx->workers[w].float_scratch);
        velri_os_aligned_free(ctx->workers[w].dct_tmp);
    }
    velri_os_cond_destroy(ctx->cv_done);
    velri_os_cond_destroy(ctx->cv_work);
    velri_os_mutex_destroy(ctx->pool_mtx);
    velri_os_mutex_destroy(ctx->call_mtx);

    for (uint32_t i = 0U; i < ctx->num_tables; ++i) {
        destroy_disk_table(ctx->tables[i]);
    }
    free(ctx->tables);

    if (ctx->shard_files) {
        for (uint32_t s = 0U; s < ctx->num_shards; ++s) {
            velri_sys_file_close(ctx->shard_files[s]);
        }
        free(ctx->shard_files);
    }
    free(ctx);
}
