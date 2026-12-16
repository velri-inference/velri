#include "tokenizer/tok_pipe.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static int uni_hex_nibble(char c) {
    if (c >= '0' && c <= '9') return (int)(c - '0');
    if (c >= 'A' && c <= 'F') return (int)(c - 'A' + 10);
    return -1;
}

static velri_rc uni_new_node(velri_tok_model *m, int32_t *out_idx) {
    if (m->u.unigram.num_nodes == m->u.unigram.cap_nodes) {
        size_t nc = m->u.unigram.cap_nodes ? m->u.unigram.cap_nodes * 2U : 1024U;
        if (nc > (size_t)INT32_MAX || nc > SIZE_MAX / sizeof(velri_tok_uni_node)) {
            return VELRI_RC_ERR_NOMEM;
        }
        velri_tok_uni_node *nn =
            (velri_tok_uni_node *)realloc(m->u.unigram.nodes, nc * sizeof(velri_tok_uni_node));
        if (!nn) return VELRI_RC_ERR_NOMEM;
        m->u.unigram.nodes = nn;
        m->u.unigram.cap_nodes = nc;
    }
    int32_t idx = (int32_t)m->u.unigram.num_nodes++;
    m->u.unigram.nodes[idx] = (velri_tok_uni_node){.token_id = -1, .first_edge = -1};
    *out_idx = idx;
    return VELRI_RC_OK;
}

static int32_t uni_find_child(const velri_tok_model *m, int32_t node, uint8_t b) {
    for (int32_t e = m->u.unigram.nodes[node].first_edge; e >= 0; e = m->u.unigram.edges[e].next) {
        if (m->u.unigram.edges[e].byte == b) {
            return m->u.unigram.edges[e].child;
        }
    }
    return -1;
}

static velri_rc uni_trie_insert(velri_tok_model *m, const char *s, size_t len, int32_t token_id) {
    if (len == 0U) return VELRI_RC_OK;
    uint8_t b0 = (uint8_t)s[0];
    int32_t cur = m->u.unigram.root_child[b0];
    if (cur < 0) {
        velri_rc rc = uni_new_node(m, &cur);
        if (rc != VELRI_RC_OK) return rc;
        m->u.unigram.root_child[b0] = cur;
    }
    for (size_t i = 1U; i < len; ++i) {
        uint8_t b = (uint8_t)s[i];
        int32_t nxt = uni_find_child(m, cur, b);
        if (nxt < 0) {
            velri_rc rc = uni_new_node(m, &nxt);
            if (rc != VELRI_RC_OK) return rc;
            if (m->u.unigram.num_edges == m->u.unigram.cap_edges) {
                size_t nc = m->u.unigram.cap_edges ? m->u.unigram.cap_edges * 2U : 2048U;
                if (nc > (size_t)INT32_MAX || nc > SIZE_MAX / sizeof(velri_tok_uni_edge)) {
                    return VELRI_RC_ERR_NOMEM;
                }
                velri_tok_uni_edge *ne = (velri_tok_uni_edge *)realloc(
                    m->u.unigram.edges, nc * sizeof(velri_tok_uni_edge));
                if (!ne) return VELRI_RC_ERR_NOMEM;
                m->u.unigram.edges = ne;
                m->u.unigram.cap_edges = nc;
            }
            int32_t eid = (int32_t)m->u.unigram.num_edges++;
            m->u.unigram.edges[eid] = (velri_tok_uni_edge){
                .byte = b,
                .child = nxt,
                .next = m->u.unigram.nodes[cur].first_edge,
            };
            m->u.unigram.nodes[cur].first_edge = eid;
        }
        cur = nxt;
    }
    /* Last duplicate entry wins (matches HF Unigram HashMap::insert overwrite). */
    m->u.unigram.nodes[cur].token_id = token_id;
    return VELRI_RC_OK;
}

velri_rc velri_tok_unigram_build(velri_tok_model *m, const velri_tok_vocab *vocab,
                                 const double *scores, uint32_t num_scores, int32_t unk_id,
                                 bool byte_fallback) {
    if (!m || !vocab || (num_scores > 0U && !scores)) return VELRI_RC_ERR_INVALID;
    if (unk_id >= 0) {
        if ((uint32_t)unk_id >= num_scores ||
            velri_tok_vocab_piece(vocab, unk_id, nullptr) == nullptr) {
            return VELRI_RC_ERR_INVALID;
        }
    }
    for (uint32_t id = 0U; id < num_scores; ++id) {
        if (!isfinite(scores[id])) return VELRI_RC_ERR_INVALID;
    }

    m->kind = VELRI_MODEL_UNIGRAM;
    m->u.unigram.unk_id = unk_id;
    m->u.unigram.byte_fallback = byte_fallback;
    for (unsigned i = 0U; i < 256U; ++i) {
        m->u.unigram.byte_token_ids[i] = -1;
        m->u.unigram.root_child[i] = -1;
    }

    if (num_scores > 0U) {
        m->u.unigram.scores = (double *)malloc((size_t)num_scores * sizeof(double));
        if (!m->u.unigram.scores) return VELRI_RC_ERR_NOMEM;
        memcpy(m->u.unigram.scores, scores, (size_t)num_scores * sizeof(double));
        m->u.unigram.scores_cap = num_scores;
    }

    double min_score = INFINITY;
    for (uint32_t id = 0U; id < num_scores; ++id) {
        if (scores[id] < min_score) {
            min_score = scores[id];
        }
        size_t plen = 0U;
        const char *p = velri_tok_vocab_piece(vocab, (int32_t)id, &plen);
        if (!p || plen == 0U) continue;

        velri_rc rc = uni_trie_insert(m, p, plen, (int32_t)id);
        if (rc != VELRI_RC_OK) return rc;

        if (byte_fallback && plen == 6U && p[0] == '<' && p[1] == '0' && p[2] == 'x' &&
            p[5] == '>') {
            int hi = uni_hex_nibble(p[3]);
            int lo = uni_hex_nibble(p[4]);
            if (hi >= 0 && lo >= 0) {
                m->u.unigram.byte_token_ids[(unsigned)((hi << 4) | lo)] = (int32_t)id;
            }
        }
    }

    if (!isfinite(min_score)) min_score = 0.0;
    m->u.unigram.min_score = min_score;
    /* HF SentencePiece kUnkPenalty = 10.0 */
    m->u.unigram.unk_score = min_score - 10.0;
    return VELRI_RC_OK;
}

typedef struct {
    double best_score;
    size_t start;
    int32_t id; /* >= 0 for vocab token, -1 for single-char UNK */
    bool visited;
} uni_dp_node;

typedef struct {
    size_t start;
    size_t end;
    int32_t id;
} uni_seg;

static velri_rc flush_uni_unk(const velri_tok_model *m, const char *piece, size_t start, size_t end,
                              velri_tok_ids *out) {
    if (m->u.unigram.byte_fallback) {
        bool all_ok = true;
        for (size_t i = start; i < end; ++i) {
            if (m->u.unigram.byte_token_ids[(uint8_t)piece[i]] < 0) {
                all_ok = false;
                break;
            }
        }
        if (all_ok) {
            for (size_t i = start; i < end; ++i) {
                velri_rc rc =
                    velri_tok_ids_push(out, m->u.unigram.byte_token_ids[(uint8_t)piece[i]]);
                if (rc != VELRI_RC_OK) return rc;
            }
            return VELRI_RC_OK;
        }
    }
    if (m->u.unigram.unk_id < 0) {
        return VELRI_RC_ERR_INVALID;
    }
    return velri_tok_ids_push(out, m->u.unigram.unk_id);
}

velri_rc velri_tok_unigram_encode_piece_ex(const velri_tok_model *m, const velri_tok_vocab *vocab,
                                           const char *piece, size_t len, bool allow_special,
                                           velri_tok_ids *out) {
    if (!m || !out || (!allow_special && !vocab)) return VELRI_RC_ERR_INVALID;
    if (len == 0U) return VELRI_RC_OK;

    enum { STACK_LEN = 256 };
    uni_dp_node stack_dp[STACK_LEN + 1];
    uni_seg stack_segs[STACK_LEN];

    uni_dp_node *dp = stack_dp;
    uni_seg *segs = stack_segs;
    bool heap_alloc = (len > STACK_LEN);

    if (heap_alloc) {
        if (len > SIZE_MAX / sizeof(uni_dp_node) - 1U) return VELRI_RC_ERR_NOMEM;
        dp = (uni_dp_node *)malloc((len + 1U) * sizeof(uni_dp_node));
        segs = (uni_seg *)malloc(len * sizeof(uni_seg));
        if (!dp || !segs) {
            free(dp);
            free(segs);
            return VELRI_RC_ERR_NOMEM;
        }
    }

    dp[0] = (uni_dp_node){.best_score = 0.0, .start = 0U, .id = -1, .visited = true};
    for (size_t i = 1U; i <= len; ++i) {
        dp[i] = (uni_dp_node){.best_score = -INFINITY, .start = 0U, .id = -1, .visited = false};
    }

    /* Forward Viterbi DP over UTF-8 char boundaries (exact HF Unigram::encode_optimized). */
    size_t starts_at = 0U;
    while (starts_at < len) {
        uint32_t cp = 0U;
        size_t mblen = 0U;
        if (!velri_tok_utf8_decode_cp(piece + starts_at, len - starts_at, &cp, &mblen) ||
            mblen == 0U) {
            mblen = 1U;
        }

        if (!dp[starts_at].visited) {
            starts_at += mblen;
            continue;
        }

        double base_score = dp[starts_at].best_score;
        bool has_single_node = false;

        int32_t cur = m->u.unigram.root_child[(uint8_t)piece[starts_at]];
        size_t pos = starts_at;
        while (cur >= 0) {
            pos++;
            int32_t tid = m->u.unigram.nodes[cur].token_id;
            if (tid >= 0 && (allow_special || (uint32_t)tid >= vocab->cap ||
                             !vocab->pieces[tid].is_special)) {
                double cand = base_score + m->u.unigram.scores[tid];
                bool valid = !isnan(cand);
                if (valid && (!dp[pos].visited || (isfinite(cand) && cand > dp[pos].best_score) ||
                              (!isfinite(dp[pos].best_score) && cand > dp[pos].best_score))) {
                    dp[pos].best_score = cand;
                    dp[pos].start = starts_at;
                    dp[pos].id = tid;
                    dp[pos].visited = true;
                }
                if (valid && pos - starts_at == mblen && dp[pos].visited) {
                    has_single_node = true;
                }
            }
            if (pos >= len) break;
            cur = uni_find_child(m, cur, (uint8_t)piece[pos]);
        }

        if (!has_single_node) {
            size_t target = starts_at + mblen;
            double cand = base_score + m->u.unigram.unk_score;
            if (!isnan(cand) &&
                (!dp[target].visited || (isfinite(cand) && cand > dp[target].best_score) ||
                 (!isfinite(dp[target].best_score) && cand > dp[target].best_score))) {
                dp[target].best_score = cand;
                dp[target].start = starts_at;
                dp[target].id = -1;
                dp[target].visited = true;
            }
        }

        starts_at += mblen;
    }

    /* Backtrack from len -> 0. */
    size_t n_segs = 0U;
    size_t back = len;
    velri_rc rc = VELRI_RC_OK;
    while (back > 0U) {
        if (!dp[back].visited) {
            rc = VELRI_RC_ERR_INVALID;
            goto done;
        }
        size_t prev = dp[back].start;
        if (prev >= back) {
            rc = VELRI_RC_ERR_INVALID;
            goto done;
        }
        segs[n_segs++] = (uni_seg){.start = prev, .end = back, .id = dp[back].id};
        back = prev;
    }

    /* Emit forward with consecutive UNK fusion + optional byte_fallback. */
    bool in_unk = false;
    size_t unk_start = 0U;
    size_t unk_end = 0U;
    for (size_t i = n_segs; i > 0U; --i) {
        const uni_seg *sg = &segs[i - 1U];
        if (sg->id < 0) {
            if (!in_unk) {
                in_unk = true;
                unk_start = sg->start;
                unk_end = sg->end;
            } else {
                unk_end = sg->end;
            }
        } else {
            if (in_unk) {
                rc = flush_uni_unk(m, piece, unk_start, unk_end, out);
                if (rc != VELRI_RC_OK) goto done;
                in_unk = false;
            }
            rc = velri_tok_ids_push(out, sg->id);
            if (rc != VELRI_RC_OK) goto done;
        }
    }
    if (in_unk) {
        rc = flush_uni_unk(m, piece, unk_start, unk_end, out);
    }

done:
    if (heap_alloc) {
        free(dp);
        free(segs);
    }
    return rc;
}

velri_rc velri_tok_unigram_encode_piece(const velri_tok_model *m, const char *piece, size_t len,
                                        velri_tok_ids *out) {
    return velri_tok_unigram_encode_piece_ex(m, nullptr, piece, len, true, out);
}
