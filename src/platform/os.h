#ifndef VELRI_ENGINE_PLATFORM_OS_H
#define VELRI_ENGINE_PLATFORM_OS_H

#include <stddef.h>
#include <stdint.h>

/*
 * Single OS Abstraction Boundary for Velri Engine (`src/platform/`).
 *
 * All OS-specific headers (<sys/mman.h>, <sys/stat.h>, <fcntl.h>, <unistd.h>,
 * <pthread.h>, <windows.h>, <malloc.h>, <cpuid.h>, <intrin.h>) and platform
 * `#ifdef`s live strictly inside `os_posix.c` and `os_win32.c`.
 *
 * Symbols are prefixed with `velri_sys_*` so they never collide with
 * `velri-lib`'s internal `velri_os_*` symbols when statically linked.
 */

/* Shared alignment/size validation helper for `velri_sys_aligned_alloc`. */
static inline bool velri_sys_aligned_size(size_t align, size_t bytes, size_t *out_align,
                                          size_t *out_sz) {
    size_t eff = (align < sizeof(void *)) ? sizeof(void *) : align;
    if ((eff & (eff - 1U)) != 0U) {
        return false;
    }
    size_t req = bytes ? bytes : 1U;
    if (req > SIZE_MAX - (eff - 1U)) {
        return false;
    }
    *out_align = eff;
    *out_sz = (req + (eff - 1U)) & ~(eff - 1U);
    return true;
}

/* ---- Aligned Host Memory ---- */

void *velri_sys_aligned_alloc(size_t align, size_t bytes);
void velri_sys_aligned_free(void *ptr);

/* ---- System Page Size, Host RAM, Monotonic Clock ---- */

/* Returns the OS virtual memory page size in bytes (power of two, >= 4096). */
size_t velri_sys_page_size(void);

typedef struct {
    uint64_t total_bytes;
    uint64_t available_bytes; /* 0 when unknown */
} velri_sys_ram_info;

/* Query total and currently available physical host RAM. Returns false if unavailable. */
bool velri_sys_query_ram(velri_sys_ram_info *out_info);

/* Monotonic steady clock in nanoseconds (suitable for elapsed-time measurement). */
uint64_t velri_sys_monotonic_ns(void);

/* ---- CPU Hints & Runtime ISA Capabilities ---- */

enum {
    VELRI_SYS_CPU_NONE        = 0U,
    VELRI_SYS_CPU_AVX2        = 1U << 0,
    VELRI_SYS_CPU_FMA         = 1U << 1,
    VELRI_SYS_CPU_AVX512F     = 1U << 2,
    VELRI_SYS_CPU_AVX512_VNNI = 1U << 3,
    VELRI_SYS_CPU_NEON        = 1U << 4
};

void velri_sys_cpu_relax(void);
uint32_t velri_sys_cpu_isa_mask(void);
uint32_t velri_sys_hardware_threads(void);

/* ---- Filesystem Path Queries & Prefix Reading (UTF-8 paths on all OSes) ---- */

typedef enum {
    VELRI_SYS_PATH_MISSING = 0,
    VELRI_SYS_PATH_FILE = 1,
    VELRI_SYS_PATH_DIR = 2,
    VELRI_SYS_PATH_OTHER = 3
} velri_sys_path_kind;

velri_sys_path_kind velri_sys_path_stat(const char *path);

/* Return pointer to filename component after the last '/' or '\' (or `path` itself). */
static inline const char *velri_sys_path_basename(const char *path) {
    if (!path) {
        return nullptr;
    }
    const char *base = path;
    for (const char *p = path; *p != '\0'; ++p) {
        if (*p == '/' || *p == '\\') {
            base = p + 1;
        }
    }
    return base;
}

typedef enum {
    VELRI_SYS_IO_OK = 0,
    VELRI_SYS_IO_ERR_INVALID = 1,
    VELRI_SYS_IO_ERR_IS_DIR = 2,
    VELRI_SYS_IO_ERR_IO = 3
} velri_sys_io_status;

/* Atomically open a regular file (UTF-8 path) and read up to `max_bytes` from offset 0.
 * Rejects directories (`IS_DIR`). Sets `*out_read` to bytes read (may be 0 for empty files). */
velri_sys_io_status velri_sys_read_file_prefix(const char *path, void *buf, size_t max_bytes,
                                               size_t *out_read, char *err_msg, size_t err_cap);

/* ---- Thread-Safe Positional Read-Only File Handle (for `store: "disk"` streaming) ---- */

typedef struct velri_sys_file velri_sys_file;

/* Open an existing regular file read-only for concurrent positional reads (`pread`).
 * When `direct_io` is true, requests OS unbuffered I/O (`O_DIRECT` / `FILE_FLAG_NO_BUFFERING`)
 * with transparent fallback to buffered I/O when the filesystem does not support it. */
velri_sys_io_status velri_sys_file_open_ro(const char *path, bool direct_io,
                                           velri_sys_file **out_file, char *err_msg,
                                           size_t err_cap);
void velri_sys_file_close(velri_sys_file *file);
uint64_t velri_sys_file_size(const velri_sys_file *file);
bool velri_sys_file_is_direct(const velri_sys_file *file);

/* Thread-safe positional read of up to `bytes` starting at `offset` without mutating any shared
 * file cursor. For `direct_io` handles, `offset`, `bytes`, and `dst` alignment must satisfy OS
 * sector/page requirements (typically `velri_sys_page_size()`). */
velri_sys_io_status velri_sys_file_pread(const velri_sys_file *file, uint64_t offset, void *dst,
                                         size_t bytes, size_t *out_read);

/* ---- Read-Only Memory-Mapped Files & Page-Cache Control ---- */

typedef struct velri_sys_mmap velri_sys_mmap;

typedef enum {
    VELRI_SYS_MMAP_OK = 0,
    VELRI_SYS_MMAP_ERR_INVALID = 1,
    VELRI_SYS_MMAP_ERR_IO = 2,
    VELRI_SYS_MMAP_ERR_IS_DIR = 3,
    VELRI_SYS_MMAP_ERR_EMPTY = 4,
    VELRI_SYS_MMAP_ERR_TOO_LARGE = 5,
    VELRI_SYS_MMAP_ERR_NOMEM = 6
} velri_sys_mmap_status;

/* Map an existing regular non-empty file (UTF-8 path) read-only into process address space.
 * Rejects directories (`IS_DIR`), 0-byte files (`EMPTY`), and files exceeding `SIZE_MAX`. */
velri_sys_mmap_status velri_sys_mmap_open_ro(const char *path, velri_sys_mmap **out_map,
                                             char *err_msg, size_t err_cap);
void velri_sys_mmap_close(velri_sys_mmap *map);

const uint8_t *velri_sys_mmap_data(const velri_sys_mmap *map);
size_t velri_sys_mmap_size(const velri_sys_mmap *map);

/* Hint that `[offset, offset + bytes)` will be read sequentially. Best-effort; safe no-op
 * when unsupported or out of range. */
void velri_sys_mmap_advise_sequential(const velri_sys_mmap *map, size_t offset, size_t bytes);

/* Evict clean file-backed pages within `[offset, offset + bytes)` from both process working set
 * and OS page cache. Aligns strictly INWARD to full page boundaries so partial boundary pages
 * shared with neighboring tensors or container metadata are never disturbed.
 * Virtual addresses remain valid: subsequent reads transparently fault pages back from disk. */
void velri_sys_mmap_evict(const velri_sys_mmap *map, size_t offset, size_t bytes);

/* ---- Threads, Mutex, Condition Variable (for disk I/O workers & server) ---- */

typedef struct velri_sys_thread velri_sys_thread;
typedef struct velri_sys_mutex velri_sys_mutex;
typedef struct velri_sys_cond velri_sys_cond;

typedef void (*velri_sys_thread_fn)(void *arg);

bool velri_sys_thread_spawn(velri_sys_thread **out_thread, velri_sys_thread_fn fn, void *arg);
void velri_sys_thread_join(velri_sys_thread *thread);

bool velri_sys_mutex_create(velri_sys_mutex **out_mtx);
void velri_sys_mutex_destroy(velri_sys_mutex *mtx);
void velri_sys_mutex_lock(velri_sys_mutex *mtx);
void velri_sys_mutex_unlock(velri_sys_mutex *mtx);

bool velri_sys_cond_create(velri_sys_cond **out_cv);
void velri_sys_cond_destroy(velri_sys_cond *cv);
void velri_sys_cond_wait(velri_sys_cond *cv, velri_sys_mutex *mtx);
void velri_sys_cond_signal(velri_sys_cond *cv);
void velri_sys_cond_broadcast(velri_sys_cond *cv);

#endif /* VELRI_ENGINE_PLATFORM_OS_H */
