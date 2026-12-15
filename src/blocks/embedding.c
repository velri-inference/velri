#include "blocks/internal.h"

velri_tensor velri_block_embedding(velri_model_builder *mb, const velri_embedding_spec *spec) {
    velri_blocks_flush_pending_add(mb);
    if (velri_mb_status(mb) != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!spec || !spec->token_weight || spec->token_weight[0] == '\0' || spec->vocab_size == 0U ||
        spec->dim == 0U || spec->max_seq_len == 0U || velri_dtype_bytes(spec->dtype) == 0U) {
        velri_mb_set_error(mb, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    if (spec->pos_weight != nullptr &&
        (spec->pos_weight[0] == '\0' || spec->max_pos == 0U || spec->max_seq_len > spec->max_pos)) {
        velri_mb_set_error(mb, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }

    bool pushed_scope = false;
    velri_tensor token_ids = VELRI_TENSOR_NONE;
    velri_tensor x = VELRI_TENSOR_NONE;

    if (spec->scope) {
        velri_mb_push_scope(mb, spec->scope);
        if (velri_mb_status(mb) != VELRI_OK) {
            goto cleanup;
        }
        pushed_scope = true;
    }

    const size_t dim_ids[1] = {spec->max_seq_len};
    const size_t dim_tok[2] = {spec->vocab_size, spec->dim};

    bool is_disk = velri_mb_store_is_disk(mb);
    if (is_disk) {
        if (spec->dtype != VELRI_DTYPE_F32 && spec->dtype != VELRI_DTYPE_F16 &&
            spec->dtype != VELRI_DTYPE_BF16) {
            velri_mb_set_error(mb, VELRI_ERR_UNSUPPORTED);
            goto cleanup;
        }
        const size_t dim_x[2] = {spec->max_seq_len, spec->dim};
        velri_tensor disk_in = velri_b_input(velri_mb_compute(mb), VELRI_DTYPE_F32, 2U, dim_x);
        if (!disk_in.valid) {
            goto cleanup;
        }
        disk_in.is_seq_dynamic = true;
        if (velri_mb_register_disk_input(mb, spec->token_weight, VELRI_DISK_INPUT_TOKEN_EMBED,
                                         disk_in, spec->vocab_size, spec->dim, 1U, spec->dim,
                                         spec->max_seq_len) != VELRI_OK) {
            goto cleanup;
        }
        if (spec->pos_weight != nullptr) {
            const size_t dim_pos[2] = {spec->max_pos, spec->dim};
            const uint32_t first = velri_blocks_weight_count(mb);
            velri_tensor pos_w = velri_mb_weight(mb, spec->pos_weight, spec->dtype, 2U, dim_pos);
            velri_blocks_sparse_weights(mb, first, 1U, spec->max_pos);
            velri_tensor pos =
                velri_b_gather(velri_mb_compute(mb), pos_w, VELRI_TENSOR_NONE, 0U, spec->max_seq_len);
            /* Write into `pos` (SCRATCH) because `disk_in` is immutable INPUT storage. */
            x = velri_b_add_inplace(velri_mb_compute(mb), pos, disk_in);
        } else {
            /* Materialize writable SCRATCH residual stream from immutable INPUT storage. */
            x = velri_b_activation(velri_mb_compute(mb), disk_in, VELRI_ACT_IDENTITY);
        }
        if (velri_mb_status(mb) == VELRI_OK && spec->embed_scale != 0.0f &&
            spec->embed_scale != 1.0f) {
            x = velri_b_scale_inplace(velri_mb_compute(mb), x, spec->embed_scale);
        }
        goto cleanup;
    }

    token_ids = velri_b_input(velri_mb_compute(mb), VELRI_DTYPE_I32, 1U, dim_ids);
    if (!token_ids.valid) {
        goto cleanup;
    }
    const uint32_t token_start = velri_blocks_weight_count(mb);
    bool custom_handled = false;
    if (mb->custom_gather_fn && spec->dtype == VELRI_DTYPE_F32) {
        velri_tensor custom_x = VELRI_TENSOR_NONE;
        if (mb->custom_gather_fn(mb, spec->token_weight, token_ids, spec->max_seq_len,
                                 spec->vocab_size, spec->dim, mb->custom_gather_user, &custom_x)) {
            if (velri_mb_status(mb) != VELRI_OK) {
                goto cleanup;
            }
            if (!custom_x.valid || custom_x.rank != 2U || custom_x.dtype != spec->dtype ||
                custom_x.dims[0] != spec->max_seq_len || custom_x.dims[1] != spec->dim ||
                !custom_x.is_seq_dynamic || custom_x.strides[1] != 1U ||
                (spec->max_seq_len > 1U && custom_x.strides[0] != spec->dim)) {
                velri_mb_set_error(mb, VELRI_ERR_INVALID);
                goto cleanup;
            }
            x = custom_x;
            custom_handled = true;
        } else if (velri_mb_status(mb) != VELRI_OK) {
            goto cleanup;
        }
    }
    if (!custom_handled) {
        velri_tensor token_w = velri_mb_weight(mb, spec->token_weight, spec->dtype, 2U, dim_tok);
        x = velri_b_gather(velri_mb_compute(mb), token_w, token_ids, 0U, spec->max_seq_len);
    }
    if (velri_mb_status(mb) != VELRI_OK) {
        goto cleanup;
    }

    velri_blocks_sparse_weights(mb, token_start, 1U, spec->vocab_size);
    if (spec->pos_weight != nullptr) {
        const size_t dim_pos[2] = {spec->max_pos, spec->dim};
        const uint32_t first = velri_blocks_weight_count(mb);
        velri_tensor pos_w = velri_mb_weight(mb, spec->pos_weight, spec->dtype, 2U, dim_pos);
        velri_blocks_sparse_weights(mb, first, 1U, spec->max_pos);
        velri_tensor pos =
            velri_b_gather(velri_mb_compute(mb), pos_w, VELRI_TENSOR_NONE, 0U, spec->max_seq_len);
        x = velri_b_add_inplace(velri_mb_compute(mb), x, pos);
    }
    if (velri_mb_status(mb) == VELRI_OK && spec->embed_scale != 0.0f && spec->embed_scale != 1.0f) {
        x = velri_b_scale_inplace(velri_mb_compute(mb), x, spec->embed_scale);
    }

cleanup:
    if (pushed_scope) {
        velri_mb_pop_scope(mb);
    }
    if (velri_mb_status(mb) != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (mb->manifest && token_ids.valid) {
        mb->manifest->token_ids_in = token_ids.storage_id;
    }
    return x;
}
