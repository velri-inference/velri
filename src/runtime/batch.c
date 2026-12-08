#include "runtime/runtime_internal.h"

#include <string.h>

/*
 * Shared Paged KV Block Pool (O(1) LRU Prefix-Block Cache) & Ragged Continuous Batching Engine.
 *
 * - Shares 100% of physical weight slabs with `prog->decode_plan` (0 B duplicate weights).
 * - Decouples physical KV blocks from logical request slots: idle slots consume 0 KV blocks.
 * - Full blocks (`kv_block_size` tokens) are immutable, content-addressed by chained 64-bit hash
 *   + exact token equality (zero hash-collision risk), reference-counted across concurrent
 *   requests, and retained in an O(1) LRU prefix cache when unpinned.
 * - `velri_batch_step()` performs 0 B hot-path heap/device allocations.
 */

enum {
    BATCH_DEFAULT_MAX_SEQS = 4U,
    BATCH_DEFAULT_BLOCK_SIZE = 16U,
    BATCH_MIN_BLOCK_SIZE = 4U,
    BATCH_MAX_BLOCK_SIZE = 64U,
    BATCH_MAX_SEQS_CAP = 256U,
    BATCH_AUTO_POOL_MAX_ROWS = 32768U,
    BATCH_HT_EMPTY = 0xFFFFFFFFU
};

typedef struct {
    uint32_t ref_count;
    bool in_lru;
    bool has_hash;
    uint64_t parent_hash;
    uint64_t block_hash;
    int32_t tokens[BATCH_MAX_BLOCK_SIZE];
    uint32_t lru_prev;
    uint32_t lru_next;
} batch_kv_block;

typedef struct {
    bool active;
    uint32_t kv_len;
    uint32_t num_blocks;
    uint32_t *blocks; /* [max_blocks_per_seq] physical block IDs */
    uint64_t last_full_hash;
    int32_t tail_tokens[BATCH_MAX_BLOCK_SIZE];
    uint32_t tail_len;
    uint64_t rng_state;
} batch_seq_slot;

struct velri_batch_engine {
    velri_program *prog;
    velri_manifest manifest;
    velri_plan *plan;
    velri_slot *slot;

    uint32_t max_batch_seqs;
    uint32_t max_batch_tokens;
    uint32_t max_ctx;
    uint32_t vocab_size;
    uint32_t kv_block_size;
    uint32_t num_blocks;
    uint32_t max_blocks_per_seq;

    /* Shared paged KV block pool & O(1) LRU prefix cache. */
    batch_kv_block *blocks;
    uint32_t *ht_slots; /* Open-addressed hash table (backward-shift deletion, 0 tombstones). */
    uint32_t ht_mask;
    uint32_t lru_head; /* Evict first (free/partial blocks pushed here). */
    uint32_t lru_tail; /* Evict last (recently unpinned full prefix blocks pushed here). */

    uint32_t active_blocks;
    uint32_t cached_blocks;
    uint32_t free_blocks;
    uint64_t prefix_hit_blocks;

    batch_seq_slot *seqs;
    uint32_t *seq_blocks_arena; /* Flat [max_batch_seqs * max_blocks_per_seq] */

    /* Pre-allocated host IO & step-param scratch (0 hot-path heap allocations). */
    int32_t *token_ids_buf;
    size_t token_ids_bytes;
    float *logits_buf;
    size_t logits_bytes;
    float *disk_staging_buf;
    size_t disk_staging_bytes;
    size_t *disk_offsets;
    void **disk_handles;
    velri_batch_seq_desc *step_seqs;
    uint32_t *step_block_table;
    uint32_t step_block_table_cap;
    uint32_t *prev_num_blocks; /* Rollback snapshot per active step item */

    velri_sampler sampler;
};

static uint64_t hash_kv_block(uint64_t parent_hash, const int32_t *tokens, uint32_t n) {
    uint64_t h = parent_hash ^ UINT64_C(0xCBF29CE484222325);
    for (uint32_t i = 0U; i < n; ++i) {
        uint64_t v = (uint64_t)(uint32_t)tokens[i] + UINT64_C(0x9E3779B97F4A7C15);
        h ^= v;
        h *= UINT64_C(0x100000001B3);
        h ^= h >> 31U;
    }
    h *= UINT64_C(0xBF58476D1CE4E5B9);
    h ^= h >> 27U;
    h *= UINT64_C(0x94D049BB133111EB);
    h ^= h >> 31U;
    return h ? h : 1ULL;
}

static uint32_t ht_find_block(const velri_batch_engine *eng, uint64_t parent_hash,
                              uint64_t block_hash, const int32_t *tokens) {
    uint32_t slot = (uint32_t)block_hash & eng->ht_mask;
    const size_t tok_bytes = (size_t)eng->kv_block_size * sizeof(int32_t);
    for (;;) {
        uint32_t bid = eng->ht_slots[slot];
        if (bid == BATCH_HT_EMPTY) {
            return BATCH_HT_EMPTY;
        }
        const batch_kv_block *b = &eng->blocks[bid];
        if (b->has_hash && b->block_hash == block_hash && b->parent_hash == parent_hash &&
            memcmp(b->tokens, tokens, tok_bytes) == 0) {
            return bid;
        }
        slot = (slot + 1U) & eng->ht_mask;
    }
}

static void ht_insert_block(velri_batch_engine *eng, uint32_t bid) {
    uint32_t slot = (uint32_t)eng->blocks[bid].block_hash & eng->ht_mask;
    while (eng->ht_slots[slot] != BATCH_HT_EMPTY) {
        if (eng->ht_slots[slot] == bid) {
            return;
        }
        slot = (slot + 1U) & eng->ht_mask;
    }
    eng->ht_slots[slot] = bid;
}

/* Linear-probing backward-shift deletion (preserves O(1) lookup with zero tombstones). */
static void ht_remove_block(velri_batch_engine *eng, uint32_t bid) {
    uint32_t slot = (uint32_t)eng->blocks[bid].block_hash & eng->ht_mask;
    while (eng->ht_slots[slot] != BATCH_HT_EMPTY) {
        if (eng->ht_slots[slot] == bid) {
            uint32_t hole = slot;
            uint32_t cur = (hole + 1U) & eng->ht_mask;
            while (eng->ht_slots[cur] != BATCH_HT_EMPTY) {
                uint32_t cbid = eng->ht_slots[cur];
                uint32_t ideal = (uint32_t)eng->blocks[cbid].block_hash & eng->ht_mask;
                uint32_t dist_cur = (cur - ideal) & eng->ht_mask;
                uint32_t dist_hole = (hole - ideal) & eng->ht_mask;
                if (dist_hole < dist_cur) {
                    eng->ht_slots[hole] = cbid;
                    hole = cur;
                }
                cur = (cur + 1U) & eng->ht_mask;
            }
            eng->ht_slots[hole] = BATCH_HT_EMPTY;
            return;
        }
        slot = (slot + 1U) & eng->ht_mask;
    }
}

static void lru_remove(velri_batch_engine *eng, uint32_t bid) {
    batch_kv_block *b = &eng->blocks[bid];
    if (!b->in_lru) {
        return;
    }
    if (b->lru_prev != BATCH_HT_EMPTY) {
        eng->blocks[b->lru_prev].lru_next = b->lru_next;
    } else {
        eng->lru_head = b->lru_next;
    }
    if (b->lru_next != BATCH_HT_EMPTY) {
        eng->blocks[b->lru_next].lru_prev = b->lru_prev;
    } else {
        eng->lru_tail = b->lru_prev;
    }
    b->lru_prev = BATCH_HT_EMPTY;
    b->lru_next = BATCH_HT_EMPTY;
    b->in_lru = false;
}

static void lru_push_head(velri_batch_engine *eng, uint32_t bid) {
    batch_kv_block *b = &eng->blocks[bid];
    b->lru_prev = BATCH_HT_EMPTY;
    b->lru_next = eng->lru_head;
    if (eng->lru_head != BATCH_HT_EMPTY) {
        eng->blocks[eng->lru_head].lru_prev = bid;
    } else {
        eng->lru_tail = bid;
    }
    eng->lru_head = bid;
    b->in_lru = true;
}

static void lru_push_tail(velri_batch_engine *eng, uint32_t bid) {
    batch_kv_block *b = &eng->blocks[bid];
    b->lru_prev = eng->lru_tail;
    b->lru_next = BATCH_HT_EMPTY;
    if (eng->lru_tail != BATCH_HT_EMPTY) {
        eng->blocks[eng->lru_tail].lru_next = bid;
    } else {
        eng->lru_head = bid;
    }
    eng->lru_tail = bid;
    b->in_lru = true;
}

static bool pool_alloc_block(velri_batch_engine *eng, uint32_t *out_bid) {
    if (eng->lru_head == BATCH_HT_EMPTY) {
        return false;
    }
    uint32_t bid = eng->lru_head;
    lru_remove(eng, bid);
    batch_kv_block *b = &eng->blocks[bid];
    if (b->has_hash) {
        ht_remove_block(eng, bid);
        b->has_hash = false;
        b->parent_hash = 0ULL;
        b->block_hash = 0ULL;
        eng->cached_blocks--;
    } else {
        eng->free_blocks--;
    }
    b->ref_count = 1U;
    eng->active_blocks++;
    *out_bid = bid;
    return true;
}

static void pool_pin_block(velri_batch_engine *eng, uint32_t bid) {
    batch_kv_block *b = &eng->blocks[bid];
    if (b->ref_count == 0U) {
        lru_remove(eng, bid);
        if (b->has_hash) {
            eng->cached_blocks--;
        } else {
            eng->free_blocks--;
        }
        eng->active_blocks++;
    }
    b->ref_count++;
}

static void pool_unpin_block(velri_batch_engine *eng, uint32_t bid) {
    batch_kv_block *b = &eng->blocks[bid];
    if (b->ref_count == 0U) {
        return;
    }
    b->ref_count--;
    if (b->ref_count == 0U) {
        eng->active_blocks--;
        if (b->has_hash) {
            eng->cached_blocks++;
            lru_push_tail(eng, bid);
        } else {
            eng->free_blocks++;
            lru_push_head(eng, bid);
        }
    }
}

static void batch_engine_cleanup(velri_batch_engine *eng) {
    if (!eng) {
        return;
    }
    if (eng->slot) {
        velri_slot_destroy(eng->slot);
    }
    if (eng->plan) {
        velri_plan_destroy(eng->plan);
    }
    velri_manifest_destroy(&eng->manifest);
    velri_sampler_destroy(&eng->sampler);
    velri_os_aligned_free(eng->token_ids_buf);
    velri_os_aligned_free(eng->logits_buf);
    velri_os_aligned_free(eng->disk_staging_buf);
    free(eng->disk_offsets);
    free(eng->disk_handles);
    free(eng->blocks);
    free(eng->ht_slots);
    free(eng->seqs);
    free(eng->seq_blocks_arena);
    free(eng->step_seqs);
    free(eng->step_block_table);
    free(eng->prev_num_blocks);
    free(eng);
}

/* ---- Public Paged Batch Engine API ---- */

typedef struct {
    uint32_t max_seqs;
    uint32_t blk_sz;
    uint32_t max_tokens;
    uint32_t blks_per_ctx;
    uint32_t num_blocks;
    uint32_t kv_cap_rows;
} batch_geometry;

static velri_rc resolve_batch_geometry(velri_program *prog, const velri_batch_options *opts,
                                       const char *fn_name, batch_geometry *out) {
    uint32_t max_seqs =
        (opts && opts->max_batch_seqs > 0U) ? opts->max_batch_seqs : BATCH_DEFAULT_MAX_SEQS;
    if (max_seqs > BATCH_MAX_SEQS_CAP) {
        max_seqs = BATCH_MAX_SEQS_CAP;
    }
    uint32_t blk_sz =
        (opts && opts->kv_block_size > 0U) ? opts->kv_block_size : BATCH_DEFAULT_BLOCK_SIZE;
    if (blk_sz < BATCH_MIN_BLOCK_SIZE || blk_sz > BATCH_MAX_BLOCK_SIZE ||
        (blk_sz & (blk_sz - 1U)) != 0U) {
        velri_rt_ctx_set_error(prog->ctx,
                               "%s: kv_block_size (%u) must be power of 2 in 4..64", fn_name,
                               blk_sz);
        return VELRI_RC_ERR_INVALID;
    }

    uint32_t max_tokens = (opts && opts->max_batch_tokens > 0U)
                              ? opts->max_batch_tokens
                              : ((prog->prefill_chunk_size > max_seqs) ? prog->prefill_chunk_size
                                                                       : max_seqs);
    if (max_tokens < max_seqs) {
        max_tokens = max_seqs;
    }

    uint32_t blks_per_ctx = (prog->max_ctx + blk_sz - 1U) / blk_sz;
    if (blks_per_ctx == 0U) {
        blks_per_ctx = 1U;
    }
    uint32_t num_blocks = 0U;
    if (opts && opts->num_kv_blocks > 0U) {
        num_blocks = opts->num_kv_blocks;
    } else {
        uint64_t desired_rows = (uint64_t)blks_per_ctx * (uint64_t)blk_sz * (uint64_t)max_seqs;
        if (desired_rows <= (uint64_t)BATCH_AUTO_POOL_MAX_ROWS) {
            num_blocks = blks_per_ctx * max_seqs;
        } else {
            uint32_t cap_blks = BATCH_AUTO_POOL_MAX_ROWS / blk_sz;
            uint32_t two_ctx =
                (blks_per_ctx <= UINT32_MAX / 2U) ? (blks_per_ctx * 2U) : blks_per_ctx;
            num_blocks = (cap_blks > two_ctx) ? cap_blks : two_ctx;
        }
    }
    if (num_blocks == 0U || (uint64_t)num_blocks * (uint64_t)blk_sz > (uint64_t)UINT32_MAX) {
        velri_rt_ctx_set_error(prog->ctx, "%s: invalid num_kv_blocks (%u)", fn_name, num_blocks);
        return VELRI_RC_ERR_OVERFLOW;
    }
    uint32_t kv_cap_rows = num_blocks * blk_sz;
    if (max_tokens > kv_cap_rows) {
        max_tokens = kv_cap_rows;
    }

    *out = (batch_geometry){
        .max_seqs = max_seqs,
        .blk_sz = blk_sz,
        .max_tokens = max_tokens,
        .blks_per_ctx = blks_per_ctx,
        .num_blocks = num_blocks,
        .kv_cap_rows = kv_cap_rows,
    };
    return VELRI_RC_OK;
}

velri_rc velri_batch_engine_create(velri_program *prog, const velri_batch_options *opts,
                                   velri_batch_engine **out_eng) {
    if (!out_eng) {
        return VELRI_RC_ERR_INVALID;
    }
    *out_eng = nullptr;
    if (!prog) {
        return VELRI_RC_ERR_INVALID;
    }
    velri_rt_ctx_clear_tls_error(prog->ctx);
    if (prog->dry_run) {
        velri_rt_ctx_set_error(prog->ctx,
                               "batch_engine_create: cannot create batch engine from dry-run program");
        return VELRI_RC_ERR_INVALID;
    }
    if (prog->has_recurrent_state) {
        velri_rt_ctx_set_error(
            prog->ctx,
            "batch_engine_create: paged multi-sequence batching is unsupported for recurrent-state models");
        return VELRI_RC_ERR_UNSUPPORTED;
    }

    batch_geometry geom;
    velri_rc grc = resolve_batch_geometry(prog, opts, "batch_engine_create", &geom);
    if (grc != VELRI_RC_OK) {
        return grc;
    }
    uint32_t max_seqs = geom.max_seqs;
    uint32_t blk_sz = geom.blk_sz;
    uint32_t max_tokens = geom.max_tokens;
    uint32_t blks_per_ctx = geom.blks_per_ctx;
    uint32_t num_blocks = geom.num_blocks;
    uint32_t kv_cap_rows = geom.kv_cap_rows;

    if (!velri_rt_try_acquire_child(&prog->live_sessions)) {
        velri_rt_ctx_set_error(prog->ctx, "batch_engine_create: program is being destroyed");
        return VELRI_RC_ERR_BUSY;
    }

    velri_batch_engine *eng = (velri_batch_engine *)calloc(1U, sizeof(*eng));
    if (!eng) {
        velri_rt_release_child(&prog->live_sessions);
        return VELRI_RC_ERR_NOMEM;
    }
    eng->prog = prog;
    eng->max_batch_seqs = max_seqs;
    eng->max_batch_tokens = max_tokens;
    eng->max_ctx = prog->max_ctx;
    eng->vocab_size = prog->vocab_size;
    eng->kv_block_size = blk_sz;
    eng->num_blocks = num_blocks;
    eng->max_blocks_per_seq = blks_per_ctx;
    eng->lru_head = BATCH_HT_EMPTY;
    eng->lru_tail = BATCH_HT_EMPTY;
    velri_manifest_init(&eng->manifest);

    velri_rc fail_rc = VELRI_RC_ERR_NOMEM;
    size_t tok_bytes = (size_t)max_tokens * sizeof(int32_t);
    size_t log_elems = (size_t)max_tokens * (size_t)prog->vocab_size;
    if (log_elems / (size_t)prog->vocab_size != (size_t)max_tokens ||
        log_elems > SIZE_MAX / sizeof(float)) {
        fail_rc = VELRI_RC_ERR_OVERFLOW;
        goto fail;
    }
    eng->token_ids_bytes = tok_bytes;
    eng->logits_bytes = log_elems * sizeof(float);

    uint32_t ht_cap = 16U;
    while (ht_cap < num_blocks * 4U && ht_cap < (1U << 30U)) {
        ht_cap <<= 1U;
    }
    eng->ht_mask = ht_cap - 1U;
    eng->step_block_table_cap = max_seqs * blks_per_ctx;

    eng->blocks = (batch_kv_block *)calloc((size_t)num_blocks, sizeof(*eng->blocks));
    eng->ht_slots = (uint32_t *)malloc((size_t)ht_cap * sizeof(uint32_t));
    eng->seqs = (batch_seq_slot *)calloc((size_t)max_seqs, sizeof(*eng->seqs));
    eng->seq_blocks_arena =
        (uint32_t *)calloc((size_t)eng->step_block_table_cap, sizeof(uint32_t));
    eng->step_seqs = (velri_batch_seq_desc *)calloc((size_t)max_seqs, sizeof(*eng->step_seqs));
    eng->step_block_table =
        (uint32_t *)malloc((size_t)eng->step_block_table_cap * sizeof(uint32_t));
    eng->prev_num_blocks = (uint32_t *)calloc((size_t)max_seqs, sizeof(uint32_t));
    eng->token_ids_buf = (int32_t *)velri_os_aligned_alloc(64U, eng->token_ids_bytes);
    eng->logits_buf = (float *)velri_os_aligned_alloc(64U, eng->logits_bytes);
    if (!eng->blocks || !eng->ht_slots || !eng->seqs || !eng->seq_blocks_arena || !eng->step_seqs ||
        !eng->step_block_table || !eng->prev_num_blocks || !eng->token_ids_buf ||
        !eng->logits_buf) {
        goto fail;
    }

    for (uint32_t i = 0U; i < ht_cap; ++i) {
        eng->ht_slots[i] = BATCH_HT_EMPTY;
    }
    for (uint32_t i = 0U; i < num_blocks; ++i) {
        eng->blocks[i].lru_prev = BATCH_HT_EMPTY;
        eng->blocks[i].lru_next = BATCH_HT_EMPTY;
        lru_push_tail(eng, i);
    }
    eng->free_blocks = num_blocks;

    for (uint32_t s = 0U; s < max_seqs; ++s) {
        eng->seqs[s].blocks = eng->seq_blocks_arena + (size_t)s * (size_t)blks_per_ctx;
    }

    /* `eng->sampler` holds shared candidate scratch; per-sequence `rng_state` is loaded per sample. */
    fail_rc = velri_sampler_init(&eng->sampler, prog->vocab_size, 0ULL);
    if (fail_rc != VELRI_RC_OK) {
        goto fail;
    }

    fail_rc = velri_rt_program_build_batch_plan(prog, max_tokens, kv_cap_rows, false,
                                                &eng->manifest, &eng->plan);
    if (fail_rc != VELRI_RC_OK) {
        goto fail;
    }

    if (eng->manifest.num_disk_inputs > 0U) {
        eng->disk_offsets =
            (size_t *)calloc((size_t)eng->manifest.num_disk_inputs, sizeof(*eng->disk_offsets));
        eng->disk_handles =
            (void **)calloc((size_t)eng->manifest.num_disk_inputs, sizeof(*eng->disk_handles));
        if (!eng->disk_offsets || !eng->disk_handles) {
            fail_rc = VELRI_RC_ERR_NOMEM;
            goto fail;
        }
        size_t cur_off = 0U;
        for (uint32_t i = 0U; i < eng->manifest.num_disk_inputs; ++i) {
            const velri_manifest_disk_input *di = &eng->manifest.disk_inputs[i];
            void *h = velri_rt_program_find_disk_table(prog, di->name);
            if (!h) {
                fail_rc = VELRI_RC_ERR_NOT_FOUND;
                goto fail;
            }
            if ((size_t)di->max_seq_len > SIZE_MAX / (size_t)di->dim) {
                fail_rc = VELRI_RC_ERR_OVERFLOW;
                goto fail;
            }
            size_t elems = (size_t)di->max_seq_len * (size_t)di->dim;
            if (elems > SIZE_MAX - 15U) {
                fail_rc = VELRI_RC_ERR_OVERFLOW;
                goto fail;
            }
            size_t aligned = (elems + 15U) & ~(size_t)15U;
            if (cur_off > SIZE_MAX - aligned) {
                fail_rc = VELRI_RC_ERR_OVERFLOW;
                goto fail;
            }
            eng->disk_offsets[i] = cur_off;
            eng->disk_handles[i] = h;
            cur_off += aligned;
        }
        if (cur_off > SIZE_MAX / sizeof(float)) {
            fail_rc = VELRI_RC_ERR_OVERFLOW;
            goto fail;
        }
        eng->disk_staging_bytes = cur_off * sizeof(float);
        eng->disk_staging_buf = (float *)velri_os_aligned_alloc(64U, eng->disk_staging_bytes);
        if (!eng->disk_staging_buf) {
            fail_rc = VELRI_RC_ERR_NOMEM;
            goto fail;
        }
        memset(eng->disk_staging_buf, 0, eng->disk_staging_bytes);
    }

    velri_status st = velri_slot_create_ex(eng->plan, nullptr, VELRI_SLOT_NO_CAPTURE, &eng->slot);
    if (st == VELRI_OK && eng->manifest.token_ids_in != VELRI_INVALID_ID) {
        st = velri_slot_bind_host(eng->slot, eng->manifest.token_ids_in, eng->token_ids_buf,
                                  eng->token_ids_bytes);
    }
    for (uint32_t i = 0U; st == VELRI_OK && i < eng->manifest.num_disk_inputs; ++i) {
        const velri_manifest_disk_input *di = &eng->manifest.disk_inputs[i];
        size_t bytes = (size_t)di->max_seq_len * (size_t)di->dim * sizeof(float);
        st = velri_slot_bind_host(eng->slot, di->storage_id,
                                  eng->disk_staging_buf + eng->disk_offsets[i], bytes);
    }
    if (st == VELRI_OK) {
        st = velri_slot_bind_host(eng->slot, eng->manifest.logits_out, eng->logits_buf,
                                  eng->logits_bytes);
    }
    if (st != VELRI_OK) {
        fail_rc = velri_rt_rc_from_vl(st);
        velri_rt_ctx_set_error(prog->ctx, "batch_engine_create: slot init failed (%s)",
                               velri_rc_str(fail_rc));
        goto fail;
    }

    *out_eng = eng;
    return VELRI_RC_OK;

fail:
    batch_engine_cleanup(eng);
    velri_rt_release_child(&prog->live_sessions);
    return fail_rc;
}

velri_rc velri_batch_engine_destroy(velri_batch_engine *eng) {
    if (!eng) {
        return VELRI_RC_OK;
    }
    velri_program *prog = eng->prog;
    batch_engine_cleanup(eng);
    velri_rt_release_child(&prog->live_sessions);
    return VELRI_RC_OK;
}

velri_rc velri_batch_engine_stats(const velri_batch_engine *eng,
                                  velri_batch_pool_stats *out_stats) {
    if (!eng || !out_stats) {
        return VELRI_RC_ERR_INVALID;
    }
    *out_stats = (velri_batch_pool_stats){
        .total_blocks = eng->num_blocks,
        .active_blocks = eng->active_blocks,
        .cached_blocks = eng->cached_blocks,
        .free_blocks = eng->free_blocks,
        .kv_block_size = eng->kv_block_size,
        .max_batch_tokens = eng->max_batch_tokens,
        .max_ctx = eng->max_ctx,
        .prefix_hit_blocks = eng->prefix_hit_blocks,
    };
    return VELRI_RC_OK;
}

velri_rc velri_batch_engine_memory_report(const velri_batch_engine *eng,
                                          velri_program_mem_report *out_report) {
    if (!eng || !out_report) {
        return VELRI_RC_ERR_INVALID;
    }
    return velri_rt_fill_batch_memory_report(eng->prog, eng->plan, out_report);
}

velri_rc velri_program_batch_memory_report(velri_program *prog, const velri_batch_options *opts,
                                           velri_program_mem_report *out_report) {
    if (!prog || !out_report) {
        return VELRI_RC_ERR_INVALID;
    }
    velri_rt_ctx_clear_tls_error(prog->ctx);
    batch_geometry geom;
    velri_rc rc = resolve_batch_geometry(prog, opts, "program_batch_memory_report", &geom);
    if (rc != VELRI_RC_OK) {
        return rc;
    }
    velri_manifest manifest;
    velri_plan *plan = nullptr;
    rc = velri_rt_program_build_batch_plan(prog, geom.max_tokens, geom.kv_cap_rows, true, &manifest,
                                           &plan);
    if (rc != VELRI_RC_OK) {
        return rc;
    }
    rc = velri_rt_fill_batch_memory_report(prog, plan, out_report);
    velri_plan_destroy(plan);
    velri_manifest_destroy(&manifest);
    return rc;
}

velri_rc velri_batch_seq_alloc(velri_batch_engine *eng, const int32_t *prompt_ids,
                               uint32_t num_prompt_tokens, bool has_prng_seed, uint64_t prng_seed,
                               uint32_t *out_seq_id, uint32_t *out_cached_tokens) {
    if (!eng || !out_seq_id || (num_prompt_tokens > 0U && !prompt_ids)) {
        return VELRI_RC_ERR_INVALID;
    }
    if (num_prompt_tokens > eng->max_ctx) {
        return VELRI_RC_ERR_OVERFLOW;
    }

    uint32_t sid = BATCH_HT_EMPTY;
    for (uint32_t i = 0U; i < eng->max_batch_seqs; ++i) {
        if (!eng->seqs[i].active) {
            sid = i;
            break;
        }
    }
    if (sid == BATCH_HT_EMPTY) {
        return VELRI_RC_ERR_BUSY;
    }

    batch_seq_slot *s = &eng->seqs[sid];
    s->active = true;
    s->kv_len = 0U;
    s->num_blocks = 0U;
    s->last_full_hash = 0ULL;
    s->tail_len = 0U;
    s->rng_state = velri_rt_default_seed(eng->prog, has_prng_seed, prng_seed);

    /* Match longest full-block prefix in the shared LRU cache (leave >= 1 prompt token uncached
     * so forward evaluation produces fresh logits for the final prompt token). */
    uint32_t cached = 0U;
    uint32_t max_full = (num_prompt_tokens > 1U) ? ((num_prompt_tokens - 1U) / eng->kv_block_size)
                                                 : 0U;
    uint64_t prev_h = 0ULL;
    for (uint32_t b = 0U; b < max_full && s->num_blocks < eng->max_blocks_per_seq; ++b) {
        const int32_t *blk_toks = prompt_ids + (size_t)b * (size_t)eng->kv_block_size;
        uint64_t h = hash_kv_block(prev_h, blk_toks, eng->kv_block_size);
        uint32_t bid = ht_find_block(eng, prev_h, h, blk_toks);
        if (bid == BATCH_HT_EMPTY) {
            break;
        }
        pool_pin_block(eng, bid);
        s->blocks[s->num_blocks++] = bid;
        cached += eng->kv_block_size;
        prev_h = h;
        eng->prefix_hit_blocks++;
    }
    s->kv_len = cached;
    s->last_full_hash = prev_h;

    *out_seq_id = sid;
    if (out_cached_tokens) {
        *out_cached_tokens = cached;
    }
    return VELRI_RC_OK;
}

velri_rc velri_batch_seq_free(velri_batch_engine *eng, uint32_t seq_id) {
    if (!eng || seq_id >= eng->max_batch_seqs) {
        return VELRI_RC_ERR_INVALID;
    }
    batch_seq_slot *s = &eng->seqs[seq_id];
    if (!s->active) {
        return VELRI_RC_OK;
    }
    for (uint32_t i = 0U; i < s->num_blocks; ++i) {
        pool_unpin_block(eng, s->blocks[i]);
    }
    s->active = false;
    s->kv_len = 0U;
    s->num_blocks = 0U;
    s->last_full_hash = 0ULL;
    s->tail_len = 0U;
    return VELRI_RC_OK;
}

velri_rc velri_batch_step(velri_batch_engine *eng, const velri_batch_seq_step_in *inputs,
                          uint32_t num_seqs, velri_cancel *cancel,
                          velri_batch_seq_step_out *outputs, uint64_t *out_allocs) {
    if (out_allocs) *out_allocs = 0ULL;
    if (!eng || !inputs || !outputs || num_seqs == 0U || num_seqs > eng->max_batch_seqs) {
        return VELRI_RC_ERR_INVALID;
    }
    velri_rt_ctx_clear_tls_error(eng->prog->ctx);

    if (cancel && velri_cancel_is_requested(&cancel->tok)) {
        return VELRI_RC_ERR_CANCELLED;
    }

    /* 1. Pure pre-accept validation & physical block capacity check (0 mutations on failure). */
    uint32_t total_tokens = 0U;
    uint32_t total_new_blocks = 0U;
    bool any_need_outputs = false;
    for (uint32_t k = 0U; k < num_seqs; ++k) {
        uint32_t sid = inputs[k].seq_id;
        if (sid >= eng->max_batch_seqs || !eng->seqs[sid].active || !inputs[k].token_ids ||
            inputs[k].num_tokens == 0U) {
            return VELRI_RC_ERR_INVALID;
        }
        for (uint32_t prev = 0U; prev < k; ++prev) {
            if (inputs[prev].seq_id == sid) {
                return VELRI_RC_ERR_INVALID;
            }
        }
        if (inputs[k].sampling) {
            velri_rc src = velri_sampler_validate_params(inputs[k].sampling);
            if (src != VELRI_RC_OK) {
                return src;
            }
        }
        const batch_seq_slot *s = &eng->seqs[sid];
        if (inputs[k].num_tokens > eng->max_ctx || s->kv_len > eng->max_ctx - inputs[k].num_tokens) {
            return VELRI_RC_ERR_OVERFLOW;
        }
        if (inputs[k].num_tokens > eng->max_batch_tokens - total_tokens) {
            return VELRI_RC_ERR_OVERFLOW;
        }
        for (uint32_t i = 0U; i < inputs[k].num_tokens; ++i) {
            if (inputs[k].token_ids[i] < 0 || (uint32_t)inputs[k].token_ids[i] >= eng->vocab_size) {
                return VELRI_RC_ERR_INVALID;
            }
        }
        uint32_t end_kv = s->kv_len + inputs[k].num_tokens;
        uint32_t need_blks = (end_kv + eng->kv_block_size - 1U) / eng->kv_block_size;
        if (need_blks > s->num_blocks) {
            total_new_blocks += (need_blks - s->num_blocks);
        }
        total_tokens += inputs[k].num_tokens;
        if (inputs[k].want_logits || inputs[k].sampling != nullptr) {
            any_need_outputs = true;
        }
    }

    if (total_new_blocks > eng->free_blocks + eng->cached_blocks) {
        velri_rt_ctx_set_error(eng->prog->ctx,
                               "batch_step: paged KV pool exhausted (need %u blocks, avail %u)",
                               total_new_blocks, eng->free_blocks + eng->cached_blocks);
        return VELRI_RC_ERR_NOMEM;
    }

    /* 2. Allocate on-demand blocks & pack ragged inputs + flat block table (0 heap allocs). */
    uint32_t tok_off = 0U;
    uint32_t bt_off = 0U;
    for (uint32_t k = 0U; k < num_seqs; ++k) {
        batch_seq_slot *s = &eng->seqs[inputs[k].seq_id];
        eng->prev_num_blocks[k] = s->num_blocks;
        uint32_t end_kv = s->kv_len + inputs[k].num_tokens;
        uint32_t need_blks = (end_kv + eng->kv_block_size - 1U) / eng->kv_block_size;
        while (s->num_blocks < need_blks) {
            uint32_t bid = 0U;
            if (!pool_alloc_block(eng, &bid)) {
                /* Roll back any blocks allocated earlier in this step. */
                for (uint32_t r = 0U; r <= k; ++r) {
                    batch_seq_slot *rs = &eng->seqs[inputs[r].seq_id];
                    while (rs->num_blocks > eng->prev_num_blocks[r]) {
                        rs->num_blocks--;
                        pool_unpin_block(eng, rs->blocks[rs->num_blocks]);
                    }
                }
                return VELRI_RC_ERR_NOMEM;
            }
            s->blocks[s->num_blocks++] = bid;
        }

        memcpy(eng->token_ids_buf + tok_off, inputs[k].token_ids,
               (size_t)inputs[k].num_tokens * sizeof(int32_t));
        memcpy(eng->step_block_table + bt_off, s->blocks, (size_t)s->num_blocks * sizeof(uint32_t));
        eng->step_seqs[k] = (velri_batch_seq_desc){
            .token_offset = tok_off,
            .seq_len = inputs[k].num_tokens,
            .kv_len = s->kv_len,
            .pos_offset = s->kv_len,
            .block_table_off = bt_off,
            .num_blocks = s->num_blocks,
        };
        tok_off += inputs[k].num_tokens;
        bt_off += s->num_blocks;
    }

    /* 2b. Stream any `store: "disk"` token embeddings for packed tokens (0 B heap allocs). */
    for (uint32_t i = 0U; i < eng->manifest.num_disk_inputs; ++i) {
        const velri_manifest_disk_input *di = &eng->manifest.disk_inputs[i];
        if (di->kind != VELRI_DISK_INPUT_TOKEN_EMBED) {
            continue;
        }
        velri_rc drc = eng->prog->model->format_vt->disk_read_rows(
            eng->prog->disk_ctx, eng->disk_handles[i], eng->token_ids_buf, (size_t)total_tokens,
            eng->disk_staging_buf + eng->disk_offsets[i], (size_t)di->row_dim);
        if (drc != VELRI_RC_OK) {
            for (uint32_t k = 0U; k < num_seqs; ++k) {
                batch_seq_slot *s = &eng->seqs[inputs[k].seq_id];
                while (s->num_blocks > eng->prev_num_blocks[k]) {
                    s->num_blocks--;
                    pool_unpin_block(eng, s->blocks[s->num_blocks]);
                }
            }
            velri_rt_ctx_set_error(eng->prog->ctx, "batch_step: disk row read failed for '%s' (%s)",
                                   di->name, velri_rc_str(drc));
            return drc;
        }
    }

    /* 3. Execute ONE ragged forward pass over all `num_seqs` sequences sharing model weights! */
    int32_t gpu_argmax = -1;
    bool want_gpu_argmax = (num_seqs == 1U && total_tokens == 1U && inputs[0].sampling != nullptr &&
                            inputs[0].sampling->temperature == 0.0f &&
                            inputs[0].sampling->skip_logits);
    velri_step_params sp = {
        .seq_len_override = (size_t)total_tokens,
        .has_seq_len = true,
        .skip_outputs = !any_need_outputs,
        .output_argmax_out = want_gpu_argmax ? &gpu_argmax : nullptr,
        .seqs = eng->step_seqs,
        .num_seqs = num_seqs,
        .block_table = eng->step_block_table,
        .block_table_len = bt_off,
        .kv_block_size = eng->kv_block_size,
    };
    velri_cancel_token *vl_cancel = cancel ? &cancel->tok : nullptr;
    velri_status st = velri_slot_run(eng->slot, &sp, vl_cancel);
    if (out_allocs) {
        *out_allocs = velri_slot_last_run_allocs(eng->slot);
    }
    if (st != VELRI_OK) {
        for (uint32_t k = 0U; k < num_seqs; ++k) {
            batch_seq_slot *s = &eng->seqs[inputs[k].seq_id];
            while (s->num_blocks > eng->prev_num_blocks[k]) {
                s->num_blocks--;
                pool_unpin_block(eng, s->blocks[s->num_blocks]);
            }
        }
        if (velri_slot_needs_reset(eng->slot)) {
            (void)velri_slot_reset(eng->slot);
        }
        return velri_rt_rc_from_vl(st);
    }

    /* 4. Commit newly filled blocks into the collision-free LRU prefix cache & sample outputs. */
    const uint32_t bsz = eng->kv_block_size;
    for (uint32_t k = 0U; k < num_seqs; ++k) {
        batch_seq_slot *s = &eng->seqs[inputs[k].seq_id];
        uint32_t cur_pos = s->kv_len;
        for (uint32_t i = 0U; i < inputs[k].num_tokens; ++i) {
            s->tail_tokens[s->tail_len++] = inputs[k].token_ids[i];
            cur_pos++;
            if (s->tail_len == bsz) {
                uint32_t blk_idx = (cur_pos / bsz) - 1U;
                uint32_t bid = s->blocks[blk_idx];
                uint64_t h = hash_kv_block(s->last_full_hash, s->tail_tokens, bsz);
                uint32_t existing = ht_find_block(eng, s->last_full_hash, h, s->tail_tokens);
                if (existing != BATCH_HT_EMPTY && existing != bid) {
                    /* Automatic zero-copy KV deduplication across concurrent sequences! */
                    pool_pin_block(eng, existing);
                    s->blocks[blk_idx] = existing;
                    pool_unpin_block(eng, bid);
                } else if (!eng->blocks[bid].has_hash) {
                    memcpy(eng->blocks[bid].tokens, s->tail_tokens, (size_t)bsz * sizeof(int32_t));
                    eng->blocks[bid].parent_hash = s->last_full_hash;
                    eng->blocks[bid].block_hash = h;
                    eng->blocks[bid].has_hash = true;
                    ht_insert_block(eng, bid);
                }
                s->last_full_hash = h;
                s->tail_len = 0U;
            }
        }
        s->kv_len = cur_pos;

        outputs[k].seq_id = inputs[k].seq_id;
        outputs[k].kv_len = s->kv_len;
        outputs[k].sampled_token = -1;
        outputs[k].logits = nullptr;

        bool expose_logits =
            inputs[k].want_logits && !(inputs[k].sampling && inputs[k].sampling->skip_logits);
        if (inputs[k].want_logits || inputs[k].sampling != nullptr) {
            if (k == 0U && want_gpu_argmax && gpu_argmax >= 0) {
                if (inputs[0].sampling->reseed) {
                    s->rng_state = inputs[0].sampling->seed;
                }
                outputs[0].sampled_token = gpu_argmax;
                outputs[0].logits = nullptr;
            } else {
                uint32_t last_row =
                    eng->step_seqs[k].token_offset + eng->step_seqs[k].seq_len - 1U;
                const float *row_logits =
                    eng->logits_buf + (size_t)last_row * (size_t)eng->vocab_size;
                outputs[k].logits = expose_logits ? row_logits : nullptr;
                if (inputs[k].sampling) {
                    eng->sampler.rng_state = s->rng_state;
                    velri_rc src = velri_sampler_sample(&eng->sampler, row_logits,
                                                        inputs[k].sampling,
                                                        &outputs[k].sampled_token);
                    s->rng_state = eng->sampler.rng_state;
                    if (src != VELRI_RC_OK) {
                        return src;
                    }
                }
            }
        }
    }

    return VELRI_RC_OK;
}
