#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include <velri_lib/io.h>
#include "util/bytes.h"
#include "util/float16.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__linux__)
#include <sys/mman.h>
#include <sys/vfs.h>
#include <unistd.h>
#endif

static int g_failures = 0;

#define EXPECT(cond, msg)                                                        \
    do {                                                                         \
        if (!(cond)) {                                                           \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));    \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

static void test_aligned_alloc(void) {
    void *p64 = velri_os_aligned_alloc(64U, 100U);
    EXPECT(p64 != nullptr, "aligned_alloc(64, 100)");
    EXPECT(((uintptr_t)p64 & 63U) == 0U, "64-byte alignment");
    memset(p64, 0xA5, 100U);
    velri_os_aligned_free(p64);

    void *p0 = velri_os_aligned_alloc(64U, 0U);
    EXPECT(p0 != nullptr, "aligned_alloc(64, 0)");
    velri_os_aligned_free(p0);

    EXPECT(velri_os_aligned_alloc(48U, 64U) == nullptr, "reject non-power-of-two align");
    EXPECT(velri_os_aligned_alloc(64U, SIZE_MAX) == nullptr, "reject size overflow");
    velri_os_aligned_free(nullptr);
}

static void test_system_queries_and_cpu(void) {
    size_t ps = velri_sys_page_size();
    EXPECT(ps >= 4096U && (ps & (ps - 1U)) == 0U, "valid power-of-two page size");
    velri_os_cpu_relax();

    EXPECT(strcmp(velri_sys_path_basename("/a/b/model.vtq"), "model.vtq") == 0,
           "POSIX basename");
    EXPECT(strcmp(velri_sys_path_basename("C:\\models\\gpt2.vtq"), "gpt2.vtq") == 0,
           "Win32 basename");
    EXPECT(strcmp(velri_sys_path_basename("plain.vtq"), "plain.vtq") == 0, "bare filename");
    EXPECT(velri_sys_path_basename(nullptr) == nullptr, "null basename");
}

static void test_ranges(void *ctx, uint32_t index, velri_sys_range_fn emit, void *arg) {
    const velri_sys_mmap *map = ctx;
    size_t bytes = velri_sys_mmap_size(map);
    emit(arg, map, SIZE_MAX, 1U);
    emit(arg, map, 1U, SIZE_MAX);
    emit(arg, map, bytes, 0U);
    if (index == 0U) return; /* No valid ranges for this item. */
    emit(arg, map, 0U, bytes - 1U);
    emit(arg, map, bytes - 1U, 1U);
}

static void test_read_prefix_and_mmap_evict(void) {
    char err[256] = {0};
    velri_sys_mmap *map = nullptr;
    uint8_t prefix[16] = {0};
    size_t nread = 0U;

    EXPECT(velri_sys_read_file_prefix(".", prefix, sizeof(prefix), &nread, err, sizeof(err)) ==
               VELRI_SYS_IO_ERR_IS_DIR,
           "prefix read rejects directory");
    err[0] = '\0';
    EXPECT(velri_sys_read_file_prefix("nonexistent_velri_platform_test_file_xyz", prefix,
                                      sizeof(prefix), &nread, err, sizeof(err)) ==
               VELRI_SYS_IO_ERR_IO,
           "prefix read rejects missing file");

    err[0] = '\0';
    EXPECT(velri_sys_mmap_open_ro(".", &map, err, sizeof(err)) == VELRI_SYS_MMAP_ERR_IS_DIR,
           "reject directory mmap");
    EXPECT(map == nullptr, "dir mmap leaves handle null");

    err[0] = '\0';
    EXPECT(velri_sys_mmap_open_ro("nonexistent_velri_platform_test_file_xyz", &map, err,
                                  sizeof(err)) == VELRI_SYS_MMAP_ERR_IO,
           "reject missing file mmap");

    /* Empty 0-byte file */
    const char *empty_path = "velri_platform_test_empty.bin";
    FILE *ef = fopen(empty_path, "wb");
    EXPECT(ef != nullptr, "create empty test file");
    if (ef) fclose(ef);
    err[0] = '\0';
    EXPECT(velri_sys_read_file_prefix(empty_path, prefix, sizeof(prefix), &nread, err,
                                      sizeof(err)) == VELRI_SYS_IO_OK &&
               nread == 0U,
           "prefix read on empty file returns OK with 0 bytes");
    err[0] = '\0';
    EXPECT(velri_sys_mmap_open_ro(empty_path, &map, err, sizeof(err)) == VELRI_SYS_MMAP_ERR_EMPTY,
           "reject 0-byte file mmap");
    remove(empty_path);

    /* Create an 8 MiB file in the current build directory (disk-backed on Linux) so Linux 6.x
     * large page-cache folios (up to 2 MiB) have clear full interior folios to evict. */
    const size_t ps = velri_sys_page_size();
    const size_t total_bytes = 8U * 1024U * 1024U;
    const size_t npages = total_bytes / ps;
    const char *data_path = "velri_platform_test_data.bin";

    uint8_t *pattern = (uint8_t *)malloc(total_bytes);
    EXPECT(pattern != nullptr, "alloc test pattern");
    if (!pattern) return;
    for (size_t i = 0U; i < total_bytes; ++i) {
        pattern[i] = (uint8_t)((i * 131U + 17U) & 0xFFU);
    }

    FILE *df = fopen(data_path, "wb");
    EXPECT(df != nullptr && fwrite(pattern, 1U, total_bytes, df) == total_bytes, "write test file");
    if (df) {
        fflush(df);
#if defined(__linux__)
        (void)fsync(fileno(df));
#endif
        fclose(df);
    }

    err[0] = '\0';
    EXPECT(velri_sys_read_file_prefix(data_path, prefix, sizeof(prefix), &nread, err,
                                      sizeof(err)) == VELRI_SYS_IO_OK &&
               nread == sizeof(prefix) && memcmp(prefix, pattern, sizeof(prefix)) == 0,
           "read_file_prefix matches initial bytes");

    err[0] = '\0';
    velri_sys_mmap_status st = velri_sys_mmap_open_ro(data_path, &map, err, sizeof(err));
    EXPECT(st == VELRI_SYS_MMAP_OK && map != nullptr, "mmap regular file");
    if (st == VELRI_SYS_MMAP_OK && map) {
        const uint8_t *base = velri_sys_mmap_data(map);
        EXPECT(base != nullptr, "mmap data non-null");
        EXPECT(velri_sys_mmap_size(map) == total_bytes, "mmap size matches file");

        /* One empty item plus 16 x 8 MiB fills the hint window exactly. */
        velri_sys_prefetch hints = {.fixed_mib = 128U};
        uint32_t next = velri_sys_prefetch_batch(&hints, 0U, 18U, test_ranges, map);
        EXPECT(next == 17U, "prefetch counts only valid ranges");
        EXPECT(velri_sys_prefetch_batch(&hints, next, 18U, test_ranges, map) == 18U, "prefetch tail");
        EXPECT(velri_sys_prefetch_batch(&hints, 18U, 18U, test_ranges, map) == 18U, "empty batch");

        /* Fault every page in and verify contents. */
        EXPECT(memcmp(base, pattern, total_bytes) == 0, "initial mmap contents match");

        /* 1) Partial unaligned inward evict: [ps/2 .. total_bytes - ps/2).
         *    Must preserve boundary pages 0 and npages-1 while evicting interior 2 MiB folios. */
        const size_t evict_off = ps / 2U;
        const size_t evict_len = total_bytes - ps;
        velri_sys_mmap_evict(map, evict_off, evict_len);

#if defined(__linux__)
        struct statfs sfs;
        bool is_tmpfs = (statfs(data_path, &sfs) == 0 && (unsigned long)sfs.f_type == 0x01021994UL);
        unsigned char *vec = (unsigned char *)calloc(npages, 1U);
        if (vec && mincore((void *)base, total_bytes, vec) == 0) {
            EXPECT((vec[0] & 1U) == 1U, "boundary page 0 preserved after inward evict");
            EXPECT((vec[npages - 1U] & 1U) == 1U,
                   "boundary last page preserved after inward evict");
            size_t resident_partial = 0U;
            for (size_t p = 0U; p < npages; ++p) {
                resident_partial += (size_t)(vec[p] & 1U);
            }
            printf("platform_os: resident after partial evict = %zu / %zu pages\n",
                   resident_partial, npages);
            if (!is_tmpfs) {
                EXPECT(resident_partial <= npages / 2U,
                       "Linux page cache evicted interior large folios on partial evict");
            }
        }

        /* 2) Full-range evict [0 .. total_bytes): must evict 100% of clean file pages. */
        velri_sys_mmap_evict(map, 0U, total_bytes);
        if (vec && mincore((void *)base, total_bytes, vec) == 0) {
            size_t resident_full = 0U;
            for (size_t p = 0U; p < npages; ++p) {
                resident_full += (size_t)(vec[p] & 1U);
            }
            printf("platform_os: resident after full evict = %zu / %zu pages\n",
                   resident_full, npages);
            if (!is_tmpfs) {
                EXPECT(resident_full == 0U,
                       "Linux page cache evicted 100% of pages on full evict");
            }
        }
        if (!is_tmpfs && vec) {
            velri_sys_row_reader *reader = velri_sys_rows_open(1);
            velri_sys_row_table *table = nullptr;
            int32_t id = 0;
            uint8_t row[17];
            velri_sys_row_source src = {.path = data_path, .rows = 1, .offset = ps - 5,
                                        .row_bytes = sizeof(row), .output_bytes = sizeof(row)};
            EXPECT(velri_sys_rows_add(reader, &src, &table) == VELRI_SYS_IO_OK &&
                   velri_sys_rows_is_direct(table), "disk table must be direct");
            for (unsigned repeat = 0; repeat < 2; ++repeat) {
                EXPECT(velri_sys_rows_read(table, &id, 1, row, sizeof(row)) == VELRI_SYS_IO_OK &&
                       !memcmp(row, pattern + ps - 5, sizeof(row)), "cross-page disk row");
                EXPECT(mincore((void *)base, 2 * ps, vec) == 0 && !(vec[0] & 1) && !(vec[1] & 1),
                       "disk reads must not populate the page cache");
            }
            velri_sys_rows_close(reader);
        }
        free(vec);
#else
        velri_sys_mmap_evict(map, 0U, total_bytes);
#endif

        /* Re-reading evicted range must transparently fault back exact identical bytes. */
        EXPECT(memcmp(base, pattern, total_bytes) == 0,
               "re-read after evict matches original bytes");

        /* Sub-page evict and out-of-range evict must be harmless no-ops. */
        velri_sys_mmap_evict(map, 100U, 200U);
        velri_sys_mmap_evict(map, total_bytes + 4096U, 4096U);
        velri_sys_mmap_evict(map, 0U, 0U);
        velri_sys_mmap_close(map);
    }

    remove(data_path);
    free(pattern);
}

typedef struct {
    const velri_sys_file *file;
    const uint8_t *expected;
    uint64_t offset;
    size_t len;
    size_t align;
    bool ok;
} pread_worker_arg;

static void pread_worker(void *raw) {
    pread_worker_arg *a = (pread_worker_arg *)raw;
    uint8_t *buf = (uint8_t *)velri_os_aligned_alloc(a->align, a->len);
    if (!buf) {
        a->ok = false;
        return;
    }
    size_t got = 0U;
    velri_sys_io_status st = velri_sys_file_pread(a->file, a->offset, buf, a->len, &got);
    a->ok = (st == VELRI_SYS_IO_OK && got == a->len &&
             memcmp(buf, a->expected + a->offset, a->len) == 0);
    velri_os_aligned_free(buf);
}

typedef struct {
    velri_os_mutex *mtx;
    velri_os_cond *cv;
    int value;
    bool ready;
} sync_handoff;

static void producer_thread(void *raw) {
    sync_handoff *h = (sync_handoff *)raw;
    velri_os_mutex_lock(h->mtx);
    h->value = 42;
    h->ready = true;
    velri_os_cond_signal(h->cv);
    velri_os_mutex_unlock(h->mtx);
}

static bool locate_test_row(const void *ctx, uint32_t id, uint64_t *offset) {
    (void)ctx;
    if (id == 1) return false;
    *offset = id == 2 ? UINT64_MAX : 3U;
    return true;
}

typedef struct {
    velri_sys_row_table *table;
    const uint8_t *pattern;
    bool ok;
} row_test;

static void row_caller(void *arg) {
    row_test *test = arg;
    int32_t ids[65];
    uint8_t out[65][7];
    for (size_t i = 0; i < 65; ++i) ids[i] = (int32_t)(i % 5) - 1;
    for (size_t n = 0; n <= 65; ++n) {
        memset(out, 0xff, sizeof(out));
        if (velri_sys_rows_read(test->table, ids, n, out, 7) != VELRI_SYS_IO_OK) return;
        for (size_t i = 0; i < n; ++i) {
            uint8_t zeros[7] = {0};
            const uint8_t *expected = ids[i] < 0 || ids[i] >= 3 ? zeros
                                      : test->pattern + 3 + 7 * ids[i];
            if (memcmp(out[i], expected, 7)) return;
        }
    }
    test->ok = true;
}

static void test_rows(const char *path, const uint8_t *pattern, size_t size) {
    EXPECT(velri_sys_rows_staging_bytes(0) == 8 * velri_sys_page_size() &&
           velri_sys_rows_staging_bytes(1) == velri_sys_page_size() &&
           velri_sys_rows_staging_bytes(UINT32_MAX) == 16 * velri_sys_page_size(),
           "one direct I/O page per configured reader");
    EXPECT(velri_sys_row_parallelism(1, 7, 0, 0) == 1, "single row stays local");
    EXPECT(velri_sys_row_parallelism(2, 7, 0, 0) == 2, "probe bounded by rows");
    EXPECT(velri_sys_row_parallelism(16, 7, 200000, 10000) == 8, "slow rows use the pool");
    EXPECT(velri_sys_row_parallelism(16, 7, 3000, 10000) == 2, "stop at marginal saving");
    EXPECT(velri_sys_row_parallelism(16, 7, 1000, 10000) == 1, "cached rows stay local");
    EXPECT(velri_sys_row_parallelism(16, 0, 200000, 10000) == 1, "respect single-reader mode");
    velri_sys_row_reader *reader = velri_sys_rows_open(4);
    velri_sys_row_table *flat = nullptr, *mapped = nullptr;
    velri_sys_row_source src = {.path = path, .offset = size - 1, .rows = 3,
                                .row_bytes = 7, .output_bytes = 7};
    EXPECT(velri_sys_rows_add(reader, &src, &flat) == VELRI_SYS_IO_ERR_IO, "short table");
    src.offset = 3;
    EXPECT(velri_sys_rows_add(reader, &src, &flat) == VELRI_SYS_IO_OK, "flat table");
    EXPECT(velri_sys_rows_is_direct(flat), "flat disk table must use direct I/O");
    size_t width = 2 * velri_sys_page_size() + 13;
    velri_sys_row_source tail = {.path = path, .rows = 1, .offset = size - width,
                                 .row_bytes = width, .output_bytes = width};
    velri_sys_row_table *wide = nullptr;
    int32_t id = 0;
    uint8_t *buf = malloc(width + 1);
    EXPECT(velri_sys_rows_add(reader, &tail, &wide) == VELRI_SYS_IO_OK && buf &&
           velri_sys_rows_read(wide, &id, 1, buf + 1, width) == VELRI_SYS_IO_OK &&
           memcmp(buf + 1, pattern + tail.offset, width) == 0, "unaligned multi-page row at EOF");
    free(buf);
    src.locate = locate_test_row;
    EXPECT(velri_sys_rows_add(reader, &src, &mapped) == VELRI_SYS_IO_OK, "scattered table");
    int32_t ids[64] = {2, 1};
    uint8_t out[64][7];
    EXPECT(velri_sys_rows_read(mapped, ids, 64, out, 6) == VELRI_SYS_IO_ERR_INVALID, "bad stride");
    EXPECT(velri_sys_rows_read(mapped, ids, 64, out, 7) == VELRI_SYS_IO_ERR_IO, "bad offset");
    ids[0] = 0;
    EXPECT(velri_sys_rows_read(mapped, ids, 64, out, 7) == VELRI_SYS_IO_OK &&
           !memcmp(out[0], pattern + 3, 7) && !memcmp(out[1], (uint8_t[7]){0}, 7),
           "pool recovers after I/O error, missing rows are zero");
    /* The first chunk crosses a table boundary. A missing mapped row must
     * not zero the adjacent output, including after a failed submission. */
    int32_t first = 2;
    uint8_t head[7];
    velri_sys_row_request pair[] = {{flat, &first, 1, head, sizeof(head)},
                                    {mapped, ids, 64, out, 7}};
    ids[63] = 2;
    EXPECT(velri_sys_rows_readv(pair, 2) == VELRI_SYS_IO_ERR_IO, "second table read error");
    ids[63] = 0;
    memset(out, 0xff, sizeof(out));
    EXPECT(velri_sys_rows_readv(pair, 2) == VELRI_SYS_IO_OK &&
           !memcmp(head, pattern + 17, 7) && !memcmp(out[0], pattern + 3, 7) &&
           !memcmp(out[1], (uint8_t[7]){0}, 7) && !memcmp(out[63], pattern + 3, 7),
           "batch recovers and preserves table and row destinations");
    pair[1].stride = 6;
    memset(head, 0, sizeof(head));
    EXPECT(velri_sys_rows_readv(pair, 2) == VELRI_SYS_IO_ERR_INVALID &&
           !memcmp(head, (uint8_t[7]){0}, 7), "validate all requests before writing");
    pair[1].stride = 7;
    pair[0].count = 0;
    EXPECT(velri_sys_rows_readv(pair, 2) == VELRI_SYS_IO_OK && !memcmp(out[0], pattern + 3, 7),
           "empty leading request");
    velri_sys_row_reader *other = velri_sys_rows_open(1);
    EXPECT(other && velri_sys_rows_add(other, &tail, &pair[0].table) == VELRI_SYS_IO_OK,
           "separate reader");
    pair[0].stride = width;
    EXPECT(velri_sys_rows_readv(pair, 2) == VELRI_SYS_IO_ERR_INVALID, "reject mixed ownership");
    velri_sys_rows_close(other);
    row_test a = {flat, pattern, false}, b = a;
    velri_os_thread *thread = nullptr;
    EXPECT(velri_os_thread_spawn(&thread, row_caller, &a), "spawn concurrent reader");
    row_caller(&b);
    if (thread) velri_os_thread_join(thread);
    EXPECT(a.ok && b.ok, "independent simultaneous reads with varying job sizes");
    velri_sys_rows_close(reader);
}

static void test_file_pread_and_threads(void) {
    /* 1) Mutex + Condvar + Thread handoff */
    sync_handoff h = {0};
    EXPECT(velri_os_mutex_create(&h.mtx), "mutex create");
    EXPECT(velri_os_cond_create(&h.cv), "cond create");
    velri_os_thread *pt = nullptr;
    EXPECT(velri_os_thread_spawn(&pt, producer_thread, &h), "spawn producer thread");
    velri_os_mutex_lock(h.mtx);
    while (!h.ready) {
        velri_os_cond_wait(h.cv, h.mtx);
    }
    int got_val = h.value;
    velri_os_mutex_unlock(h.mtx);
    velri_os_thread_join(pt);
    velri_os_cond_destroy(h.cv);
    velri_os_mutex_destroy(h.mtx);
    EXPECT(got_val == 42, "condvar handoff value == 42");

    /* 2) Concurrent pread (both buffered and direct_io=true) + unaligned EOF direct read */
    const size_t ps = velri_sys_page_size();
    const size_t unaligned_tail = 123U;
    const size_t total = 16U * ps + unaligned_tail;
    uint8_t *pattern = (uint8_t *)malloc(total);
    EXPECT(pattern != nullptr, "alloc pread pattern");
    if (!pattern) return;
    for (size_t i = 0U; i < total; ++i) {
        pattern[i] = (uint8_t)((i * 73U + 5U) & 0xFFU);
    }
    const char *path = "velri_platform_test_pread.bin";
    FILE *f = fopen(path, "wb");
    EXPECT(f != nullptr && fwrite(pattern, 1U, total, f) == total, "write pread test file");
    if (f) fclose(f);

    test_rows(path, pattern, total);
    for (int direct = 0; direct <= 1; ++direct) {
        char err[256] = {0};
        velri_sys_file *sf = nullptr;
        velri_sys_io_status st = velri_sys_file_open_ro(path, direct != 0, &sf, err, sizeof(err));
        EXPECT(st == VELRI_SYS_IO_OK && sf != nullptr, "open velri_sys_file");
        if (st == VELRI_SYS_IO_OK && sf) {
            EXPECT(velri_sys_file_is_direct(sf) == (direct != 0), "requested mode is mandatory");
            EXPECT(velri_sys_file_size(sf) == (uint64_t)total, "velri_sys_file_size");
            pread_worker_arg args[4];
            velri_os_thread *threads[4] = {nullptr};
            for (int t = 0; t < 4; ++t) {
                args[t] = (pread_worker_arg){
                    .file = sf,
                    .expected = pattern,
                    .offset = (uint64_t)((size_t)t * 4U * ps),
                    .len = 4U * ps,
                    .align = ps,
                    .ok = false,
                };
                EXPECT(velri_os_thread_spawn(&threads[t], pread_worker, &args[t]),
                       "spawn pread worker");
            }
            for (int t = 0; t < 4; ++t) {
                velri_os_thread_join(threads[t]);
                EXPECT(args[t].ok, "concurrent pread slice matched");
            }

            /* Aligned over-read at unaligned EOF (required for O_DIRECT tail blocks). */
            uint8_t *tail_buf = (uint8_t *)velri_os_aligned_alloc(ps, 2U * ps);
            EXPECT(tail_buf != nullptr, "alloc tail_buf");
            if (tail_buf) {
                size_t tail_got = 0U;
                uint64_t tail_off = (uint64_t)(15U * ps);
                size_t expect_tail = ps + unaligned_tail;
                velri_sys_io_status tst =
                    velri_sys_file_pread(sf, tail_off, tail_buf, 2U * ps, &tail_got);
                EXPECT(tst == VELRI_SYS_IO_OK, "unaligned-EOF pread succeeds");
                EXPECT(tail_got == expect_tail, "unaligned-EOF pread returns exact remaining bytes");
                EXPECT(tail_got == expect_tail &&
                           memcmp(tail_buf, pattern + tail_off, expect_tail) == 0,
                       "unaligned-EOF pread payload matches");
                velri_os_aligned_free(tail_buf);
            }
            velri_sys_file_close(sf);
        }
    }

#if defined(__linux__)
    velri_sys_file *proc = nullptr;
    char err_direct[128] = {0};
    EXPECT(velri_sys_file_open_ro("/proc/self/status", true, &proc, err_direct,
                                  sizeof(err_direct)) != VELRI_SYS_IO_OK && !proc &&
           strstr(err_direct, "direct I/O"), "no buffered retry on unsupported direct open");
    velri_sys_file_close(proc);
#endif
    char derr[128] = {0};
    velri_sys_file *df = nullptr;
    EXPECT(velri_sys_file_open_ro(".", false, &df, derr, sizeof(derr)) == VELRI_SYS_IO_ERR_IS_DIR,
           "file_open_ro rejects directory");

    remove(path);
    free(pattern);
}

static void test_util_bytes_and_float16(void) {
    const uint8_t buf[8] = {0x78, 0x56, 0x34, 0x12, 0xF0, 0xDE, 0xBC, 0x9A};
    EXPECT(velri_read_u16_le(buf) == 0x5678U, "read_u16_le");
    EXPECT(velri_read_u32_le(buf) == 0x12345678U, "read_u32_le");
    EXPECT(velri_read_u64_le(buf) == UINT64_C(0x9ABCDEF012345678), "read_u64_le");
    EXPECT(velri_fnv1a_32("hello") == 0x4F9F2CABU, "fnv1a_32 standard test vector");

    /* IEEE 754 binary16 special & normal values */
    EXPECT(velri_f16_to_f32(0x0000U) == 0.0f && !signbit(velri_f16_to_f32(0x0000U)), "f16 +0");
    EXPECT(velri_f16_to_f32(0x8000U) == 0.0f && signbit(velri_f16_to_f32(0x8000U)), "f16 -0");
    EXPECT(velri_f16_to_f32(0x3C00U) == 1.0f, "f16 1.0");
    EXPECT(velri_f16_to_f32(0xC000U) == -2.0f, "f16 -2.0");
    EXPECT(fabsf(velri_f16_to_f32(0x0001U) - 5.9604645e-8f) < 1e-12f, "f16 min subnormal");
    EXPECT(isinf(velri_f16_to_f32(0x7C00U)) && !signbit(velri_f16_to_f32(0x7C00U)), "f16 +Inf");
    EXPECT(isinf(velri_f16_to_f32(0xFC00U)) && signbit(velri_f16_to_f32(0xFC00U)), "f16 -Inf");
    EXPECT(isnan(velri_f16_to_f32(0x7E00U)), "f16 NaN");

    /* BF16 */
    const uint16_t bf16_in[3] = {0x3F80U, 0xC000U, 0x3FC0U};
    float f32_out[3] = {0};
    velri_bf16_to_f32_bulk(bf16_in, f32_out, 3U);
    EXPECT(f32_out[0] == 1.0f && f32_out[1] == -2.0f && f32_out[2] == 1.5f, "bf16 bulk");
}

static void test_prefetch_control(void) {
    velri_sys_prefetch s = {0};
    velri_sys_prefetch_update(&s, 0);
    EXPECT(s.window_mib == 32U, "start small");
    s.sample_bytes = 256ULL << 20;
    velri_sys_prefetch_update(&s, 0);
    EXPECT(s.window_mib == 32U, "ignore zero duration");
    velri_sys_prefetch_update(&s, 100000000);
    EXPECT(s.window_mib == 64U, "probe a larger window");
    s.sample_bytes = 256ULL << 20;
    velri_sys_prefetch_update(&s, 180000000);
    EXPECT(s.window_mib == 128U, "continue after improvement");
    s.sample_bytes = 256ULL << 20;
    velri_sys_prefetch_update(&s, 260000000);
    EXPECT(s.window_mib == 64U, "revert when throughput plateaus");
    s.sample_bytes = 256ULL << 20;
    velri_sys_prefetch_update(&s, 340000000);
    EXPECT(s.window_mib == 64U, "avoid immediate retry");
    for (unsigned i = 0; i < 5; ++i) {
        s.sample_bytes = 256ULL << 20;
        velri_sys_prefetch_update(&s, s.started_ns + 2000000000ULL);
    }
    EXPECT(s.window_mib == 16U, "128 MiB/s fits 16 MiB in 150 ms");
    for (unsigned i = 0; i < 2; ++i) {
        s.sample_bytes = 256ULL << 20;
        velri_sys_prefetch_update(&s, s.started_ns + 4000000000ULL);
    }
    EXPECT(s.window_mib == 8U, "back off on slow media without reaching zero");
    s = (velri_sys_prefetch){.fixed_mib = 96U, .sample_bytes = 256ULL << 20};
    velri_sys_prefetch_update(&s, 2000000000ULL);
    EXPECT(s.window_mib == 96U, "manual mode bypasses feedback");
}

int main(void) {
    test_prefetch_control();
    test_aligned_alloc();
    test_system_queries_and_cpu();
    test_read_prefix_and_mmap_evict();
    test_file_pread_and_threads();
    test_util_bytes_and_float16();
    if (g_failures > 0) {
        fprintf(stderr, "test_platform_os: %d failure(s)\n", g_failures);
        return 1;
    }
    printf("test_platform_os: ALL PASSED\n");
    return 0;
}
