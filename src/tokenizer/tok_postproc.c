#include "tokenizer/tok_pipe.h"

#include <stdlib.h>

static void free_pp_pieces(velri_tok_pp_piece *pieces, size_t count) {
    if (!pieces) return;
    for (size_t i = 0U; i < count; ++i) {
        free(pieces[i].special_ids);
    }
    free(pieces);
}

void velri_tok_postproc_free(velri_tok_postproc *pp) {
    if (!pp) return;
    switch (pp->kind) {
    case VELRI_PP_SEQUENCE:
        for (size_t i = 0U; i < pp->u.seq.count; ++i) {
            velri_tok_postproc_free(pp->u.seq.items[i]);
        }
        free(pp->u.seq.items);
        break;
    case VELRI_PP_TEMPLATE:
        free_pp_pieces(pp->u.tmpl.single, pp->u.tmpl.single_count);
        free_pp_pieces(pp->u.tmpl.pair, pp->u.tmpl.pair_count);
        break;
    case VELRI_PP_BYTE_LEVEL:
        break;
    }
    free(pp);
}

velri_rc velri_tok_postproc_apply_single(const velri_tok_postproc *pp, velri_tok_ids *ids) {
    if (!pp || !ids) return VELRI_RC_OK;

    switch (pp->kind) {
    case VELRI_PP_SEQUENCE:
        for (size_t i = 0U; i < pp->u.seq.count; ++i) {
            velri_rc rc = velri_tok_postproc_apply_single(pp->u.seq.items[i], ids);
            if (rc != VELRI_RC_OK) return rc;
        }
        return VELRI_RC_OK;

    case VELRI_PP_TEMPLATE: {
        velri_tok_ids out;
        velri_tok_ids_init(&out);
        for (size_t i = 0U; i < pp->u.tmpl.single_count; ++i) {
            const velri_tok_pp_piece *p = &pp->u.tmpl.single[i];
            velri_rc rc = VELRI_RC_OK;
            if (p->is_special) {
                rc = velri_tok_ids_append(&out, p->special_ids, p->num_special_ids);
            } else if (p->seq_id == 0U) {
                rc = velri_tok_ids_append(&out, ids->data, ids->len);
            }
            if (rc != VELRI_RC_OK) {
                velri_tok_ids_free(&out);
                return rc;
            }
        }
        velri_tok_ids_free(ids);
        *ids = out;
        return VELRI_RC_OK;
    }

    case VELRI_PP_BYTE_LEVEL:
        /* Offset trimming only; token IDs are untouched. */
        return VELRI_RC_OK;
    }
    return VELRI_RC_ERR_UNSUPPORTED;
}

int32_t velri_tok_postproc_first_special_id(const velri_tok_postproc *pp) {
    if (!pp) return -1;
    switch (pp->kind) {
    case VELRI_PP_SEQUENCE:
        for (size_t i = 0U; i < pp->u.seq.count; ++i) {
            int32_t id = velri_tok_postproc_first_special_id(pp->u.seq.items[i]);
            if (id >= 0) return id;
        }
        return -1;
    case VELRI_PP_TEMPLATE:
        if (pp->u.tmpl.single_count > 0U && pp->u.tmpl.single[0].is_special &&
            pp->u.tmpl.single[0].num_special_ids > 0U) {
            return pp->u.tmpl.single[0].special_ids[0];
        }
        return -1;
    case VELRI_PP_BYTE_LEVEL:
        return -1;
    }
    return -1;
}
