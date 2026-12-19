/* Include once per executable. The flag also observes calls from persistent workers. */
#include <stddef.h>
#include <stdatomic.h>

#if defined(VELRI_TEST_WRAP_ALLOC)
static atomic_bool watch_allocs;
static atomic_uint alloc_calls;

#define WATCH_ALLOC(ret, name, params, args)                                                      \
    ret __real_##name params;                                                                     \
    ret __wrap_##name params {                                                                    \
        if (atomic_load(&watch_allocs)) atomic_fetch_add(&alloc_calls, 1U);                        \
        return __real_##name args;                                                                \
    }
WATCH_ALLOC(void *, malloc, (size_t n), (n))
WATCH_ALLOC(void *, calloc, (size_t n, size_t size), (n, size))
WATCH_ALLOC(void *, realloc, (void *p, size_t n), (p, n))
WATCH_ALLOC(void *, aligned_alloc, (size_t align, size_t n), (align, n))
WATCH_ALLOC(int, posix_memalign, (void **p, size_t align, size_t n), (p, align, n))
#undef WATCH_ALLOC
#endif
