#ifndef VELRI_ENGINE_PLATFORM_OS_H
#define VELRI_ENGINE_PLATFORM_OS_H

#include <velri_lib/platform.h>

#include <stddef.h>
#include <stdint.h>

/*
 * Single OS Abstraction Boundary for Velri Engine (`src/platform/`).
 *
 * All OS-specific headers (<sys/mman.h>, <sys/stat.h>, <fcntl.h>, <unistd.h>,
 * <windows.h>) and platform `#ifdef`s live strictly inside `os_posix.c` and
 * `os_win32.c`. Aligned memory, CPU relax, and thread/mutex/cond primitives
 * delegate directly to `<velri_lib/platform.h>`.
 */

/* ---- Aligned Host Memory ---- */

static inline void *velri_sys_aligned_alloc(size_t align, size_t bytes) {
    return velri_os_aligned_alloc(align, bytes);
}
static inline void velri_sys_aligned_free(void *ptr) { velri_os_aligned_free(ptr); }

/* ---- System Page Size & CPU Pause Hint ---- */

/* Returns the OS virtual memory page size in bytes (power of two, >= 4096). */
size_t velri_sys_page_size(void);

static inline void velri_sys_cpu_relax(void) { velri_os_cpu_relax(); }

/* ---- Filesystem Path Helpers & Prefix Reading (UTF-8 paths on all OSes) ---- */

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

/* Evict clean file-backed pages within `[offset, offset + bytes)` from both process working set
 * and OS page cache. Aligns strictly INWARD to full page boundaries so partial boundary pages
 * shared with neighboring tensors or container metadata are never disturbed.
 * Virtual addresses remain valid: subsequent reads transparently fault pages back from disk. */
void velri_sys_mmap_evict(const velri_sys_mmap *map, size_t offset, size_t bytes);

/* ---- Threads, Mutex, Condition Variable (delegated to velri-lib/platform.h) ---- */

typedef velri_os_thread velri_sys_thread;
typedef velri_os_mutex velri_sys_mutex;
typedef velri_os_cond velri_sys_cond;
typedef velri_os_thread_fn velri_sys_thread_fn;

static inline bool velri_sys_thread_spawn(velri_sys_thread **out_thread, velri_sys_thread_fn fn,
                                          void *arg) {
    return velri_os_thread_spawn(out_thread, fn, arg);
}
static inline void velri_sys_thread_join(velri_sys_thread *thread) { velri_os_thread_join(thread); }

static inline bool velri_sys_mutex_create(velri_sys_mutex **out_mtx) {
    return velri_os_mutex_create(out_mtx);
}
static inline void velri_sys_mutex_destroy(velri_sys_mutex *mtx) { velri_os_mutex_destroy(mtx); }
static inline void velri_sys_mutex_lock(velri_sys_mutex *mtx) { velri_os_mutex_lock(mtx); }
static inline void velri_sys_mutex_unlock(velri_sys_mutex *mtx) { velri_os_mutex_unlock(mtx); }

static inline bool velri_sys_cond_create(velri_sys_cond **out_cv) {
    return velri_os_cond_create(out_cv);
}
static inline void velri_sys_cond_destroy(velri_sys_cond *cv) { velri_os_cond_destroy(cv); }
static inline void velri_sys_cond_wait(velri_sys_cond *cv, velri_sys_mutex *mtx) {
    velri_os_cond_wait(cv, mtx);
}
static inline void velri_sys_cond_signal(velri_sys_cond *cv) { velri_os_cond_signal(cv); }
static inline void velri_sys_cond_broadcast(velri_sys_cond *cv) { velri_os_cond_broadcast(cv); }

#endif /* VELRI_ENGINE_PLATFORM_OS_H */
