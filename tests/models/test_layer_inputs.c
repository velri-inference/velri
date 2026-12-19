#include "models/layers.h"
#include "watch_alloc.h"

#include <stdio.h>
#include <string.h>

#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "failed: %s\n", #expr); return 1; } } while (0)

int main(void) {
    float kernel[12];
    velri_qsa_fill_mean_kernel(kernel, 3, 4);
    for (unsigned i = 0; i < 12; ++i) CHECK(kernel[i] == 0.25f);
    const velri_model_desc desc = {.num_hidden_layers = 3, .ple_num_layers = 1, .ple_layer_ids = {2},
        .vocab_size = 32, .ngram_size = 3, .heads_per_ngram = 2, .ngram_vocab_size_base = 128};
    velri_ple_hash_plan hp;
    CHECK(velri_ple_build_hash_plan(&desc, 0, &hp) == VELRI_OK);
    CHECK(strcmp(hp.table_name, "model.layers.1.ple.ple_embedding.ngram_embedding.weight") == 0);
    const uint64_t mult[] = {11, 13, 17}, offsets[] = {0, 10, 20, 30}, sizes[] = {10, 10, 10, 10};
    const velri_ple_buffer buffers[] = {{mult, 3}, {offsets, 4}, {sizes, 4}};
    CHECK(velri_ple_apply_buffers(&hp, buffers, 39) == VELRI_ERR_INVALID);
    CHECK(velri_ple_apply_buffers(&hp, buffers, 40) == VELRI_OK);
    const int32_t tokens[] = {1, 2, 0, 4, 5};
    int32_t host[4 * 8], disk[4 * 5];
#if defined(VELRI_TEST_WRAP_ALLOC)
    atomic_store(&watch_allocs, true);
#endif
    velri_ple_hash_chunk(&hp, nullptr, 0, tokens, 5, host, true, 8);
    velri_ple_hash_chunk(&hp, nullptr, 0, tokens, 4, disk, false, 0);
    velri_ple_hash_chunk(&hp, tokens, 4, tokens + 4, 1, disk + 16, false, 0);
#if defined(VELRI_TEST_WRAP_ALLOC)
    atomic_store(&watch_allocs, false);
    CHECK(atomic_load(&alloc_calls) == 0);
#endif
    for (unsigned t = 0; t < 5; ++t) {
        for (unsigned h = 0; h < 4; ++h) CHECK(host[h * 8 + t] == disk[t * 4 + h]);
    }
    return 0;
}
