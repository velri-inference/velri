#include "tokenizer/tok_pipe.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t hash_pair_u64(uint64_t pair) {
    pair ^= pair >> 33U;
    pair *= UINT64_C(0xff51afd7ed558ccd);
    pair ^= pair >> 33U;
    pair *= UINT64_C(0xc4ceb9fe1a85ec53);
    pair ^= pair >> 33U;
    return pair;
}

velri_rc velri_tok_bpe_alloc_merges(velri_tok_model *m, size_t num_merges) {
    if (!m) return VELRI_RC_ERR_INVALID;
    free(m->u.bpe.merges);
    m->u.bpe.merges = nullptr;
    m->u.bpe.merges_cap = 0U;
    if (num_merges == 0U) return VELRI_RC_OK;
    if (num_merges > ((size_t)1U << 30)) return VELRI_RC_ERR_OVERFLOW;

    uint32_t cap = 64U;
    while ((size_t)cap < num_merges * 2U) {
        if (cap > UINT32_MAX / 2U) return VELRI_RC_ERR_OVERFLOW;
        cap *= 2U;
    }
    velri_tok_merge_slot *slots = (velri_tok_merge_slot *)calloc((size_t)cap, sizeof(*slots));
    if (!slots) return VELRI_RC_ERR_NOMEM;
    m->u.bpe.merges = slots;
    m->u.bpe.merges_cap = cap;
    return VELRI_RC_OK;
}

void velri_tok_bpe_insert_merge(velri_tok_model *m, int32_t left, int32_t right, uint32_t rank,
                                int32_t merged_id) {
    if (!m || !m->u.bpe.merges || m->u.bpe.merges_cap == 0U || left < 0 || right < 0 ||
        merged_id < 0) {
        return;
    }
    uint64_t pair = ((uint64_t)(uint32_t)left << 32U) | (uint32_t)right;
    uint32_t mask = m->u.bpe.merges_cap - 1U;
    uint32_t slot = (uint32_t)(hash_pair_u64(pair) & mask);
    while (m->u.bpe.merges[slot].merged_id_plus1 != 0U) {
        if (m->u.bpe.merges[slot].pair == pair) {
            if (rank < m->u.bpe.merges[slot].rank) {
                m->u.bpe.merges[slot].rank = rank;
                m->u.bpe.merges[slot].merged_id_plus1 = (uint32_t)merged_id + 1U;
            }
            return;
        }
        slot = (slot + 1U) & mask;
    }
    m->u.bpe.merges[slot] = (velri_tok_merge_slot){
        .pair = pair,
        .rank = rank,
        .merged_id_plus1 = (uint32_t)merged_id + 1U,
    };
}

static bool bpe_merge_lookup(const velri_tok_model *m, int32_t left, int32_t right,
                             uint32_t *out_rank, int32_t *out_merged_id) {
    if (!m->u.bpe.merges || m->u.bpe.merges_cap == 0U || left < 0 || right < 0) {
        return false;
    }
    uint64_t pair = ((uint64_t)(uint32_t)left << 32U) | (uint32_t)right;
    uint32_t mask = m->u.bpe.merges_cap - 1U;
    uint32_t slot = (uint32_t)(hash_pair_u64(pair) & mask);
    while (m->u.bpe.merges[slot].merged_id_plus1 != 0U) {
        if (m->u.bpe.merges[slot].pair == pair) {
            *out_rank = m->u.bpe.merges[slot].rank;
            *out_merged_id = (int32_t)(m->u.bpe.merges[slot].merged_id_plus1 - 1U);
            return true;
        }
        slot = (slot + 1U) & mask;
    }
    return false;
}

void velri_tok_bpe_populate_byte_tokens(velri_tok_model *m, const velri_tok_vocab *vocab) {
    if (!m) return;
    for (unsigned i = 0U; i < 256U; ++i) {
        m->u.bpe.byte_token_ids[i] = -1;
    }
    if (!m->u.bpe.byte_fallback || !vocab) return;
    char key[8];
    for (unsigned i = 0U; i < 256U; ++i) {
        int n = snprintf(key, sizeof(key), "<0x%02X>", i);
        if (n == 6) {
            m->u.bpe.byte_token_ids[i] = velri_tok_vocab_lookup_model(vocab, key, 6U);
        }
    }
}

/* ---- Min-Heap Priority Queue for O(N log N) BPE Merges ---- */

typedef struct {
    uint32_t rank;
    uint32_t pos;
} bpe_cand;

typedef struct {
    bpe_cand *items;
    size_t len;
    size_t cap;
} bpe_heap;

static inline bool bpe_cand_less(bpe_cand a, bpe_cand b) {
    return (a.rank < b.rank) || (a.rank == b.rank && a.pos < b.pos);
}

static velri_rc bpe_heap_push(bpe_heap *h, bpe_cand c) {
    if (h->len == h->cap) {
        size_t nc = h->cap ? h->cap * 2U : 64U;
        if (nc > SIZE_MAX / sizeof(bpe_cand)) return VELRI_RC_ERR_NOMEM;
        bpe_cand *ni = (bpe_cand *)realloc(h->items, nc * sizeof(bpe_cand));
        if (!ni) return VELRI_RC_ERR_NOMEM;
        h->items = ni;
        h->cap = nc;
    }
    size_t idx = h->len++;
    while (idx > 0U) {
        size_t parent = (idx - 1U) >> 1U;
        if (!bpe_cand_less(c, h->items[parent])) break;
        h->items[idx] = h->items[parent];
        idx = parent;
    }
    h->items[idx] = c;
    return VELRI_RC_OK;
}

static bpe_cand bpe_heap_pop(bpe_heap *h) {
    bpe_cand top = h->items[0];
    bpe_cand last = h->items[--h->len];
    if (h->len > 0U) {
        size_t idx = 0U;
        for (;;) {
            size_t left = idx * 2U + 1U;
            if (left >= h->len) break;
            size_t right = left + 1U;
            size_t smallest = (right < h->len && bpe_cand_less(h->items[right], h->items[left]))
                                  ? right
                                  : left;
            if (!bpe_cand_less(h->items[smallest], last)) break;
            h->items[idx] = h->items[smallest];
            idx = smallest;
        }
        h->items[idx] = last;
    }
    return top;
}

static velri_rc build_bpe_char_key(const velri_tok_model *m, const char *ch, size_t ch_len,
                                   bool is_first, bool is_last, char stack_k[128],
                                   velri_tok_buf *scratch, const char **out_key,
                                   size_t *out_key_len) {
    const char *pfx = (!is_first && m->u.bpe.prefix_len > 0U)
                          ? m->u.bpe.continuing_subword_prefix
                          : nullptr;
    size_t pfx_len = pfx ? m->u.bpe.prefix_len : 0U;
    const char *sfx = (is_last && m->u.bpe.suffix_len > 0U) ? m->u.bpe.end_of_word_suffix : nullptr;
    size_t sfx_len = sfx ? m->u.bpe.suffix_len : 0U;

    if (pfx_len == 0U && sfx_len == 0U) {
        *out_key = ch;
        *out_key_len = ch_len;
        return VELRI_RC_OK;
    }

    if (pfx_len > SIZE_MAX - ch_len || pfx_len + ch_len > SIZE_MAX - sfx_len) {
        return VELRI_RC_ERR_OVERFLOW;
    }
    size_t total = pfx_len + ch_len + sfx_len;
    if (total <= 128U) {
        if (pfx_len > 0U) memcpy(stack_k, pfx, pfx_len);
        memcpy(stack_k + pfx_len, ch, ch_len);
        if (sfx_len > 0U) memcpy(stack_k + pfx_len + ch_len, sfx, sfx_len);
        *out_key = stack_k;
        *out_key_len = total;
        return VELRI_RC_OK;
    }

    velri_tok_buf_clear(scratch);
    velri_rc rc = velri_tok_buf_reserve(scratch, total);
    if (rc != VELRI_RC_OK) return rc;
    if (pfx_len > 0U) (void)velri_tok_buf_append(scratch, pfx, pfx_len);
    (void)velri_tok_buf_append(scratch, ch, ch_len);
    if (sfx_len > 0U) (void)velri_tok_buf_append(scratch, sfx, sfx_len);
    *out_key = scratch->data;
    *out_key_len = scratch->len;
    return VELRI_RC_OK;
}

velri_rc velri_tok_bpe_encode_piece(const velri_tok_model *m, const velri_tok_vocab *vocab,
                                    const char *piece, size_t len, bool allow_special,
                                    velri_tok_ids *out) {
    if (!m || !vocab || !out) return VELRI_RC_ERR_INVALID;
    if (len == 0U) return VELRI_RC_OK;

    /* `ignore_merges == true`: whole-piece vocab lookup bypasses BPE merges. */
    if (m->u.bpe.ignore_merges) {
        int32_t whole = velri_tok_vocab_lookup_model(vocab, piece, len);
        if (whole >= 0 && (allow_special || !vocab->pieces[whole].is_special)) {
            return velri_tok_ids_push(out, whole);
        }
    }

    if (len > (size_t)(UINT32_MAX - 1U)) return VELRI_RC_ERR_OVERFLOW;

    velri_tok_buf key_scratch;
    velri_tok_buf_init(&key_scratch);
    velri_tok_ids init_syms;
    velri_tok_ids_init(&init_syms);
    bpe_heap heap = {0};
    velri_rc rc = VELRI_RC_OK;

    enum { STACK_N = 128 };
    int32_t stack_ids[STACK_N];
    uint32_t stack_prev[STACK_N];
    uint32_t stack_next[STACK_N];
    uint8_t stack_alive[STACK_N];

    int32_t *sym_ids = stack_ids;
    uint32_t *prev = stack_prev;
    uint32_t *next = stack_next;
    uint8_t *alive = stack_alive;
    bool heap_syms = false;

    /* 1. Split piece into initial UTF-8 char symbols (handling prefix/suffix/byte_fallback/unk). */
    size_t n = 0U;
    bool use_vec = false;
    bool prev_was_unk = false;
    size_t pos = 0U;
    while (pos < len) {
        uint32_t cp = 0U;
        size_t step = 0U;
        if (!velri_tok_utf8_decode_cp(piece + pos, len - pos, &cp, &step) || step == 0U) {
            step = 1U;
        }
        bool is_first = (pos == 0U);
        bool is_last = (pos + step == len);
        char stack_k[128];
        const char *key = nullptr;
        size_t key_len = 0U;
        rc = build_bpe_char_key(m, piece + pos, step, is_first, is_last, stack_k, &key_scratch,
                                &key, &key_len);
        if (rc != VELRI_RC_OK) goto done;

        int32_t tid = velri_tok_vocab_lookup_model(vocab, key, key_len);
        if (tid >= 0 && !allow_special && vocab->pieces[tid].is_special) {
            tid = -1;
        }
        if (tid >= 0) {
            if (!use_vec && n < STACK_N) {
                stack_ids[n++] = tid;
            } else {
                if (!use_vec) {
                    rc = velri_tok_ids_append(&init_syms, stack_ids, n);
                    if (rc != VELRI_RC_OK) goto done;
                    use_vec = true;
                }
                rc = velri_tok_ids_push(&init_syms, tid);
                if (rc != VELRI_RC_OK) goto done;
                n = init_syms.len;
            }
            prev_was_unk = false;
        } else {
            bool bf_ok = false;
            if (m->u.bpe.byte_fallback) {
                /* Match HF BPE::merge_word: byte_fallback applies to the full decorated key
                 * (continuing_subword_prefix + ch + end_of_word_suffix). */
                bf_ok = true;
                for (size_t k = 0U; k < key_len; ++k) {
                    if (m->u.bpe.byte_token_ids[(uint8_t)key[k]] < 0) {
                        bf_ok = false;
                        break;
                    }
                }
                if (bf_ok) {
                    for (size_t k = 0U; k < key_len; ++k) {
                        int32_t bid = m->u.bpe.byte_token_ids[(uint8_t)key[k]];
                        if (!use_vec && n < STACK_N) {
                            stack_ids[n++] = bid;
                        } else {
                            if (!use_vec) {
                                rc = velri_tok_ids_append(&init_syms, stack_ids, n);
                                if (rc != VELRI_RC_OK) goto done;
                                use_vec = true;
                            }
                            rc = velri_tok_ids_push(&init_syms, bid);
                            if (rc != VELRI_RC_OK) goto done;
                            n = init_syms.len;
                        }
                    }
                    prev_was_unk = false;
                }
            }
            if (!bf_ok) {
                if (m->u.bpe.unk_id >= 0) {
                    if (!(m->u.bpe.fuse_unk && prev_was_unk)) {
                        if (!use_vec && n < STACK_N) {
                            stack_ids[n++] = m->u.bpe.unk_id;
                        } else {
                            if (!use_vec) {
                                rc = velri_tok_ids_append(&init_syms, stack_ids, n);
                                if (rc != VELRI_RC_OK) goto done;
                                use_vec = true;
                            }
                            rc = velri_tok_ids_push(&init_syms, m->u.bpe.unk_id);
                            if (rc != VELRI_RC_OK) goto done;
                            n = init_syms.len;
                        }
                    }
                    prev_was_unk = true;
                }
                /* If unk_id < 0 and !byte_fallback: HF skips OOV char completely. */
            }
        }
        pos += step;
    }

    if (n == 0U) {
        goto done;
    }
    sym_ids = use_vec ? init_syms.data : stack_ids;
    if (n == 1U || !m->u.bpe.merges || m->u.bpe.merges_cap == 0U) {
        rc = velri_tok_ids_append(out, sym_ids, n);
        goto done;
    }
    if (n > (size_t)(UINT32_MAX - 1U)) {
        rc = VELRI_RC_ERR_OVERFLOW;
        goto done;
    }
    if (n > STACK_N) {
        heap_syms = true;
        prev = (uint32_t *)malloc(n * sizeof(uint32_t));
        next = (uint32_t *)malloc(n * sizeof(uint32_t));
        alive = (uint8_t *)malloc(n * sizeof(uint8_t));
        if (!prev || !next || !alive) {
            rc = VELRI_RC_ERR_NOMEM;
            goto done;
        }
    }

    /* 2. Priority-queue BPE merge loop over doubly-linked symbol list. */
    const uint32_t NONE = UINT32_MAX;
    for (size_t i = 0U; i < n; ++i) {
        prev[i] = (i == 0U) ? NONE : (uint32_t)(i - 1U);
        next[i] = (i + 1U < n) ? (uint32_t)(i + 1U) : NONE;
        alive[i] = 1U;
    }

    for (size_t i = 0U; i + 1U < n; ++i) {
        uint32_t rank = 0U;
        int32_t mid = -1;
        if (bpe_merge_lookup(m, sym_ids[i], sym_ids[i + 1U], &rank, &mid) &&
            (allow_special || !vocab->pieces[mid].is_special)) {
            rc = bpe_heap_push(&heap, (bpe_cand){.rank = rank, .pos = (uint32_t)i});
            if (rc != VELRI_RC_OK) goto done;
        }
    }

    while (heap.len > 0U) {
        bpe_cand c = bpe_heap_pop(&heap);
        uint32_t p = c.pos;
        if (!alive[p]) continue;
        uint32_t r = next[p];
        if (r == NONE || !alive[r]) continue;

        uint32_t cur_rank = 0U;
        int32_t mid = -1;
        if (!bpe_merge_lookup(m, sym_ids[p], sym_ids[r], &cur_rank, &mid) || cur_rank != c.rank ||
            (!allow_special && vocab->pieces[mid].is_special)) {
            continue;
        }

        sym_ids[p] = mid;
        alive[r] = 0U;
        uint32_t rr = next[r];
        next[p] = rr;
        if (rr != NONE) prev[rr] = p;

        uint32_t lp = prev[p];
        if (lp != NONE && alive[lp]) {
            uint32_t lrank = 0U;
            int32_t lmid = -1;
            if (bpe_merge_lookup(m, sym_ids[lp], sym_ids[p], &lrank, &lmid) &&
                (allow_special || !vocab->pieces[lmid].is_special)) {
                rc = bpe_heap_push(&heap, (bpe_cand){.rank = lrank, .pos = lp});
                if (rc != VELRI_RC_OK) goto done;
            }
        }
        if (rr != NONE && alive[rr]) {
            uint32_t rrank = 0U;
            int32_t rmid = -1;
            if (bpe_merge_lookup(m, sym_ids[p], sym_ids[rr], &rrank, &rmid) &&
                (allow_special || !vocab->pieces[rmid].is_special)) {
                rc = bpe_heap_push(&heap, (bpe_cand){.rank = rrank, .pos = p});
                if (rc != VELRI_RC_OK) goto done;
            }
        }
    }

    /* 3. Emit surviving tokens. */
    for (uint32_t cur = 0U; cur != NONE; cur = next[cur]) {
        if (alive[cur]) {
            rc = velri_tok_ids_push(out, sym_ids[cur]);
            if (rc != VELRI_RC_OK) goto done;
        }
    }

done:
    free(heap.items);
    velri_tok_ids_free(&init_syms);
    velri_tok_buf_free(&key_scratch);
    if (heap_syms) {
        free(prev);
        free(next);
        free(alive);
    }
    return rc;
}
