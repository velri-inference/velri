#include "tokenizer/tok_pipe.h"

#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Compact Prefix Trie for LeftmostLongest AddedToken Matching
 * ============================================================================ */

typedef struct {
    int32_t first_edge; /* index into edges[], or -1 */
    int32_t entry_idx;  /* index into av->entries[], or -1 */
} velri_ac_node;

typedef struct {
    uint8_t byte;
    int32_t child;
    int32_t next;
} velri_ac_edge;

struct velri_tok_ac {
    int32_t root_next[256];
    velri_ac_node *nodes;
    size_t num_nodes;
    size_t cap_nodes;
    velri_ac_edge *edges;
    size_t num_edges;
    size_t cap_edges;
    bool empty;
};

static void ac_free(velri_tok_ac *ac) {
    if (!ac) return;
    free(ac->nodes);
    free(ac->edges);
    free(ac);
}

static velri_tok_ac *ac_create(void) {
    velri_tok_ac *ac = (velri_tok_ac *)calloc(1U, sizeof(*ac));
    if (!ac) return nullptr;
    for (size_t i = 0U; i < 256U; ++i) {
        ac->root_next[i] = -1;
    }
    ac->empty = true;
    return ac;
}

static int32_t ac_alloc_node(velri_tok_ac *ac) {
    if (ac->num_nodes == ac->cap_nodes) {
        size_t ncap = ac->cap_nodes ? ac->cap_nodes * 2U : 64U;
        if (ncap < ac->cap_nodes || ncap > SIZE_MAX / sizeof(velri_ac_node) || ncap > INT32_MAX) {
            return -1;
        }
        velri_ac_node *nn = (velri_ac_node *)realloc(ac->nodes, ncap * sizeof(velri_ac_node));
        if (!nn) return -1;
        ac->nodes = nn;
        ac->cap_nodes = ncap;
    }
    int32_t id = (int32_t)ac->num_nodes++;
    ac->nodes[id] = (velri_ac_node){.first_edge = -1, .entry_idx = -1};
    return id;
}

static int32_t ac_find_child(const velri_tok_ac *ac, int32_t node, uint8_t b) {
    for (int32_t e = ac->nodes[node].first_edge; e >= 0; e = ac->edges[e].next) {
        if (ac->edges[e].byte == b) {
            return ac->edges[e].child;
        }
    }
    return -1;
}

static velri_rc ac_insert(velri_tok_ac *ac, const char *pat, size_t len, int32_t entry_idx) {
    if (len == 0U) return VELRI_RC_OK;
    uint8_t b0 = (uint8_t)pat[0];
    int32_t cur = ac->root_next[b0];
    if (cur < 0) {
        cur = ac_alloc_node(ac);
        if (cur < 0) return VELRI_RC_ERR_NOMEM;
        ac->root_next[b0] = cur;
    }
    for (size_t i = 1U; i < len; ++i) {
        uint8_t b = (uint8_t)pat[i];
        int32_t nxt = ac_find_child(ac, cur, b);
        if (nxt < 0) {
            nxt = ac_alloc_node(ac);
            if (nxt < 0) return VELRI_RC_ERR_NOMEM;
            if (ac->num_edges == ac->cap_edges) {
                size_t ncap = ac->cap_edges ? ac->cap_edges * 2U : 64U;
                if (ncap < ac->cap_edges || ncap > SIZE_MAX / sizeof(velri_ac_edge) ||
                    ncap > INT32_MAX) {
                    return VELRI_RC_ERR_NOMEM;
                }
                velri_ac_edge *ne =
                    (velri_ac_edge *)realloc(ac->edges, ncap * sizeof(velri_ac_edge));
                if (!ne) return VELRI_RC_ERR_NOMEM;
                ac->edges = ne;
                ac->cap_edges = ncap;
            }
            int32_t eid = (int32_t)ac->num_edges++;
            ac->edges[eid] = (velri_ac_edge){
                .byte = b,
                .child = nxt,
                .next = ac->nodes[cur].first_edge,
            };
            ac->nodes[cur].first_edge = eid;
        }
        cur = nxt;
    }
    if (ac->nodes[cur].entry_idx < 0) {
        ac->nodes[cur].entry_idx = entry_idx;
    }
    ac->empty = false;
    return VELRI_RC_OK;
}

/* ============================================================================
 * AddedVocabulary Lifecycle & Construction
 * ============================================================================ */

void velri_tok_added_init(velri_tok_added_vocab *av) {
    if (!av) return;
    memset(av, 0, sizeof(*av));
}

void velri_tok_added_free(velri_tok_added_vocab *av) {
    if (!av) return;
    for (size_t i = 0U; i < av->count; ++i) {
        free(av->entries[i].content);
    }
    free(av->entries);
    ac_free(av->raw_matcher);
    ac_free(av->norm_matcher);
    memset(av, 0, sizeof(*av));
}

velri_rc velri_tok_added_add(velri_tok_added_vocab *av, int32_t id, const char *content, size_t len,
                             bool special, bool single_word, bool lstrip, bool rstrip,
                             bool normalized) {
    if (!av || (len > 0U && !content)) {
        return VELRI_RC_ERR_INVALID;
    }
    if (av->count == av->cap) {
        size_t ncap = av->cap ? av->cap * 2U : 16U;
        if (ncap < av->cap || ncap > SIZE_MAX / sizeof(velri_tok_added_entry) ||
            ncap > (size_t)INT32_MAX) {
            return VELRI_RC_ERR_NOMEM;
        }
        velri_tok_added_entry *ne =
            (velri_tok_added_entry *)realloc(av->entries, ncap * sizeof(velri_tok_added_entry));
        if (!ne) return VELRI_RC_ERR_NOMEM;
        av->entries = ne;
        av->cap = ncap;
    }
    char *copy = (char *)malloc(len + 1U);
    if (!copy) return VELRI_RC_ERR_NOMEM;
    if (len > 0U) {
        memcpy(copy, content, len);
    }
    copy[len] = '\0';

    av->entries[av->count++] = (velri_tok_added_entry){
        .id = id,
        .content = copy,
        .len = len,
        .special = special,
        .single_word = single_word,
        .lstrip = lstrip,
        .rstrip = rstrip,
        .normalized = normalized,
    };
    return VELRI_RC_OK;
}

velri_rc velri_tok_added_build(velri_tok_added_vocab *av, const velri_tok_norm *norm) {
    if (!av) return VELRI_RC_ERR_INVALID;
    ac_free(av->raw_matcher);
    ac_free(av->norm_matcher);
    av->raw_matcher = nullptr;
    av->norm_matcher = nullptr;

    if (av->count == 0U) {
        return VELRI_RC_OK;
    }

    velri_tok_ac *raw_ac = ac_create();
    velri_tok_ac *norm_ac = ac_create();
    if (!raw_ac || !norm_ac) {
        ac_free(raw_ac);
        ac_free(norm_ac);
        return VELRI_RC_ERR_NOMEM;
    }

    velri_tok_buf nbuf;
    velri_tok_buf_init(&nbuf);
    velri_rc rc = VELRI_RC_OK;

    for (size_t i = 0U; i < av->count; ++i) {
        const velri_tok_added_entry *ent = &av->entries[i];
        if (ent->len == 0U) continue;
        if (!ent->normalized) {
            rc = ac_insert(raw_ac, ent->content, ent->len, (int32_t)i);
        } else if (norm) {
            rc = velri_tok_norm_apply(norm, ent->content, ent->len, &nbuf);
            if (rc == VELRI_RC_OK && nbuf.len > 0U) {
                rc = ac_insert(norm_ac, nbuf.data, nbuf.len, (int32_t)i);
            }
        } else {
            rc = ac_insert(norm_ac, ent->content, ent->len, (int32_t)i);
        }
        if (rc != VELRI_RC_OK) break;
    }

    velri_tok_buf_free(&nbuf);
    if (rc != VELRI_RC_OK) {
        ac_free(raw_ac);
        ac_free(norm_ac);
        return rc;
    }

    if (raw_ac->empty) {
        ac_free(raw_ac);
    } else {
        av->raw_matcher = raw_ac;
    }
    if (norm_ac->empty) {
        ac_free(norm_ac);
    } else {
        av->norm_matcher = norm_ac;
    }
    return VELRI_RC_OK;
}

/* ============================================================================
 * Two-Pass AddedVocabulary Split & Normalize (Exact HF Semantics)
 * ============================================================================ */

static bool prev_utf8_cp(const char *text, size_t limit_start, size_t pos, uint32_t *out_cp,
                         size_t *out_prev_pos) {
    if (pos <= limit_start) return false;
    size_t back_limit = (pos - limit_start >= 4U) ? (pos - 4U) : limit_start;
    size_t p = pos - 1U;
    while (p > back_limit && (((uint8_t)text[p] & 0xC0U) == 0x80U)) {
        p--;
    }
    uint32_t cp = 0U;
    size_t step = 0U;
    if (velri_tok_utf8_decode_cp(text + p, pos - p, &cp, &step) && p + step == pos) {
        *out_cp = cp;
        *out_prev_pos = p;
        return true;
    }
    *out_cp = 0U;
    *out_prev_pos = pos - 1U;
    return false;
}

typedef struct {
    bool parse_special;
    bool force_disallow_special;
    size_t base_off;
    const velri_byte_range *untrusted;
    size_t num_untrusted;
    bool untrusted_sorted;
} velri_added_trust;

static bool ranges_are_sorted_disjoint(const velri_byte_range *ranges, size_t n) {
    if (n == 0U || !ranges) return true;
    for (size_t i = 0U; i < n; ++i) {
        if (ranges[i].start == ranges[i].end) return false;
        if (i > 0U && ranges[i].start < ranges[i - 1U].end) return false;
    }
    return true;
}

static bool span_overlaps_untrusted(size_t start, size_t end, const velri_byte_range *ranges,
                                    size_t num_ranges, bool sorted) {
    if (num_ranges == 0U || !ranges || start >= end) return false;
    if (sorted) {
        size_t lo = 0U;
        size_t hi = num_ranges;
        while (lo < hi) {
            size_t mid = lo + (hi - lo) / 2U;
            if (ranges[mid].end <= start) {
                lo = mid + 1U;
            } else {
                hi = mid;
            }
        }
        return lo < num_ranges && ranges[lo].start < end;
    }
    for (size_t i = 0U; i < num_ranges; ++i) {
        if (ranges[i].start < ranges[i].end && start < ranges[i].end && ranges[i].start < end) {
            return true;
        }
    }
    return false;
}

static bool added_entry_allowed(const velri_tok_added_vocab *av, int32_t entry_idx, size_t m_start,
                                size_t m_end, const velri_added_trust *trust) {
    const velri_tok_added_entry *ent = &av->entries[entry_idx];
    if (!ent->special) return true;
    if (!trust || !trust->parse_special) return false;
    return !span_overlaps_untrusted(trust->base_off + m_start, trust->base_off + m_end,
                                    trust->untrusted, trust->num_untrusted,
                                    trust->untrusted_sorted);
}

static velri_rc push_unmatched_span(velri_tok_spans *out, const char *text, size_t seg_start,
                                    size_t seg_end, const velri_added_trust *trust) {
    velri_rc rc = velri_tok_spans_push(out, text + seg_start, seg_end - seg_start, false, -1, false);
    if (rc != VELRI_RC_OK) return rc;
    velri_tok_span *sp = &out->items[out->len - 1U];
    size_t orig_start = trust ? (trust->base_off + seg_start) : seg_start;
    size_t orig_end = trust ? (trust->base_off + seg_end) : seg_end;
    sp->orig_start = orig_start;
    sp->orig_end = orig_end;
    if (trust) {
        sp->disallow_special =
            trust->force_disallow_special || !trust->parse_special ||
            span_overlaps_untrusted(orig_start, orig_end, trust->untrusted, trust->num_untrusted,
                                    trust->untrusted_sorted);
    }
    return VELRI_RC_OK;
}

static velri_rc split_with_matcher(const velri_tok_added_vocab *av, const velri_tok_ac *matcher,
                                   const char *text, size_t len, const velri_added_trust *trust,
                                   velri_tok_spans *out) {
    if (len == 0U) return VELRI_RC_OK;
    if (!matcher || matcher->empty) {
        return push_unmatched_span(out, text, 0U, len, trust);
    }

    size_t start_offset = 0U;
    size_t search_pos = 0U;

    while (search_pos < len) {
        int32_t node = matcher->root_next[(uint8_t)text[search_pos]];
        if (node < 0) {
            search_pos++;
            continue;
        }

        int32_t best_entry = -1;
        size_t best_len = 0U;
        if (matcher->nodes[node].entry_idx >= 0 &&
            added_entry_allowed(av, matcher->nodes[node].entry_idx, search_pos, search_pos + 1U,
                                trust)) {
            best_entry = matcher->nodes[node].entry_idx;
            best_len = 1U;
        }
        for (size_t k = search_pos + 1U; k < len; ++k) {
            node = ac_find_child(matcher, node, (uint8_t)text[k]);
            if (node < 0) break;
            int32_t eidx = matcher->nodes[node].entry_idx;
            if (eidx >= 0 && added_entry_allowed(av, eidx, search_pos, k + 1U, trust)) {
                best_entry = eidx;
                best_len = k - search_pos + 1U;
            }
        }

        if (best_len == 0U) {
            search_pos++;
            continue;
        }

        size_t m_start = search_pos;
        size_t m_end = search_pos + best_len;
        /* Match HF find_iter semantics: advance search cursor past the matched span. */
        search_pos = m_end;

        const velri_tok_added_entry *ent = &av->entries[best_entry];
        if (ent->single_word) {
            if (m_start > 0U) {
                uint32_t lcp = 0U;
                size_t lpos = 0U;
                if (prev_utf8_cp(text, 0U, m_start, &lcp, &lpos) && velri_tok_cp_is_word(lcp)) {
                    continue;
                }
            }
            if (m_end < len) {
                uint32_t rcp = 0U;
                size_t rstep = 0U;
                if (velri_tok_utf8_decode_cp(text + m_end, len - m_end, &rcp, &rstep) &&
                    velri_tok_cp_is_word(rcp)) {
                    continue;
                }
            }
        }

        size_t eff_start = m_start;
        size_t eff_end = m_end;
        if (ent->lstrip) {
            while (eff_start > start_offset) {
                uint32_t lcp = 0U;
                size_t lpos = 0U;
                if (!prev_utf8_cp(text, start_offset, eff_start, &lcp, &lpos) ||
                    !velri_tok_cp_is_whitespace(lcp)) {
                    break;
                }
                eff_start = lpos;
            }
        }
        if (ent->rstrip) {
            while (eff_end < len) {
                uint32_t rcp = 0U;
                size_t rstep = 0U;
                if (!velri_tok_utf8_decode_cp(text + eff_end, len - eff_end, &rcp, &rstep) ||
                    !velri_tok_cp_is_whitespace(rcp)) {
                    break;
                }
                eff_end += rstep;
            }
        }

        if (eff_start > start_offset) {
            velri_rc rc = push_unmatched_span(out, text, start_offset, eff_start, trust);
            if (rc != VELRI_RC_OK) return rc;
        }
        velri_rc rc = velri_tok_spans_push(out, text + eff_start, eff_end - eff_start, true,
                                           ent->id, ent->special);
        if (rc != VELRI_RC_OK) return rc;
        if (eff_end > start_offset) {
            start_offset = eff_end;
        }
    }

    if (start_offset < len) {
        return push_unmatched_span(out, text, start_offset, len, trust);
    }
    return VELRI_RC_OK;
}

velri_rc velri_tok_added_split_and_normalize_ex(const velri_tok_added_vocab *av,
                                                const velri_tok_norm *norm, const char *text,
                                                size_t len, bool parse_special,
                                                const velri_byte_range *untrusted_ranges,
                                                size_t num_untrusted, velri_tok_spans *out) {
    if (!out || (len > 0U && !text) || (num_untrusted > 0U && !untrusted_ranges)) {
        return VELRI_RC_ERR_INVALID;
    }
    velri_tok_spans_clear(out);
    if (len == 0U) {
        return VELRI_RC_OK;
    }

    bool sorted = ranges_are_sorted_disjoint(untrusted_ranges, num_untrusted);
    velri_added_trust p1_trust = {
        .parse_special = parse_special,
        .force_disallow_special = false,
        .base_off = 0U,
        .untrusted = untrusted_ranges,
        .num_untrusted = num_untrusted,
        .untrusted_sorted = sorted,
    };

    /* Pass 1: split raw text with non-normalized added tokens (normalized == false). */
    velri_tok_spans pass1;
    velri_tok_spans_init(&pass1);
    velri_rc rc =
        split_with_matcher(av, av ? av->raw_matcher : nullptr, text, len, &p1_trust, &pass1);
    if (rc != VELRI_RC_OK) {
        velri_tok_spans_free(&pass1);
        return rc;
    }

    /* Pass 2: normalize each unmatched segment, then split with normalized added tokens. */
    velri_tok_buf nbuf;
    velri_tok_buf_init(&nbuf);
    const velri_tok_ac *norm_ac = av ? av->norm_matcher : nullptr;

    for (size_t i = 0U; i < pass1.len; ++i) {
        const velri_tok_span *sp = &pass1.items[i];
        const char *seg = sp->len ? (pass1.buf.data + sp->off) : "";
        if (sp->is_matched) {
            rc = velri_tok_spans_push(out, seg, sp->len, true, sp->token_id, sp->is_special);
            if (rc != VELRI_RC_OK) break;
            continue;
        }
        const char *norm_ptr = seg;
        size_t norm_len = sp->len;
        bool offsets_preserved = true;
        if (norm) {
            rc = velri_tok_norm_apply(norm, seg, sp->len, &nbuf);
            if (rc != VELRI_RC_OK) break;
            norm_ptr = nbuf.data;
            norm_len = nbuf.len;
            offsets_preserved =
                (norm_len == sp->len && (sp->len == 0U || memcmp(norm_ptr, seg, sp->len) == 0));
        }
        if (norm_len == 0U) {
            continue;
        }
        velri_added_trust p2_trust;
        if (offsets_preserved) {
            p2_trust = (velri_added_trust){
                .parse_special = parse_special,
                .force_disallow_special = false,
                .base_off = sp->orig_start,
                .untrusted = untrusted_ranges,
                .num_untrusted = num_untrusted,
                .untrusted_sorted = sorted,
            };
        } else {
            p2_trust = (velri_added_trust){
                .parse_special = parse_special && !sp->disallow_special,
                .force_disallow_special = sp->disallow_special,
                .base_off = 0U,
                .untrusted = nullptr,
                .num_untrusted = 0U,
                .untrusted_sorted = true,
            };
        }
        rc = split_with_matcher(av, norm_ac, norm_ptr, norm_len, &p2_trust, out);
        if (rc != VELRI_RC_OK) break;
    }

    velri_tok_buf_free(&nbuf);
    velri_tok_spans_free(&pass1);
    return rc;
}

velri_rc velri_tok_added_split_and_normalize(const velri_tok_added_vocab *av,
                                             const velri_tok_norm *norm, const char *text,
                                             size_t len, velri_tok_spans *out) {
    return velri_tok_added_split_and_normalize_ex(av, norm, text, len, true, nullptr, 0U, out);
}
