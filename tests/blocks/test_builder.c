#include "blocks/blocks.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                      \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)

#define CHECK_OK(st, msg)                                                                          \
    do {                                                                                           \
        velri_status _st = (st);                                                                   \
        if (_st != VELRI_OK) {                                                                     \
            fprintf(stderr, "FAIL [%s:%d]: %s (status=%d)\n", __FILE__, __LINE__, (msg),           \
                    (int)_st);                                                                     \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)

static velri_status failing_store_resolver(const char *scope_path, int32_t layer_idx, void *user,
                                           velri_device_id *out_store,
                                           velri_device_id *out_compute) {
    (void)scope_path;
    (void)layer_idx;
    velri_device_id dev = *(const velri_device_id *)user;
    if (out_store) {
        return VELRI_ERR_UNSUPPORTED;
    }
    if (out_compute) {
        *out_compute = dev;
    }
    return VELRI_OK;
}

int main(void) {
    velri_device_id cpu_dev = 0U;
    /* A storage-only resolver failure aborts the builder even without a back pointer. */
    {
        velri_graph *g = nullptr;
        CHECK_OK(velri_graph_create(&g), "checked-resolver builder graph");
        velri_model_builder *b = nullptr;
        CHECK_OK(velri_mb_create(g, nullptr, cpu_dev, cpu_dev, failing_store_resolver, &cpu_dev,
                                 &b),
                 "create builder");
        const size_t dims[] = {2U};
        CHECK(velri_b_scratch(velri_mb_compute(b), VELRI_DTYPE_F32, 1U, dims).valid,
              "compute-only scratch succeeds when only store fails");
        CHECK(!velri_mb_state(b, "kv", VELRI_DTYPE_F32, 1U, dims).valid &&
                  velri_mb_status(b) == VELRI_ERR_UNSUPPORTED,
              "failing store resolver aborts builder and retains status");
        velri_mb_destroy(b);
        velri_graph_destroy(g);
    }

    return 0;
}
