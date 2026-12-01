#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0601
#endif
#define WIN32_LEAN_AND_MEAN

#include "platform/os.h"

#include <limits.h>
#include <malloc.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>

#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#include <immintrin.h>
#endif

static void set_errf(char *err_msg, size_t err_cap, const char *fmt, ...) {
    if (!err_msg || err_cap == 0U || err_msg[0] != '\0') {
        return;
    }
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err_msg, err_cap, fmt, ap);
    va_end(ap);
    err_msg[err_cap - 1U] = '\0';
}

/* Convert a NUL-terminated UTF-8 path into a heap-allocated UTF-16LE wide string for `*W` APIs. */
static wchar_t *utf8_to_wide(const char *utf8) {
    if (!utf8 || utf8[0] == '\0') {
        return nullptr;
    }
    int needed = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8, -1, nullptr, 0);
    if (needed <= 0) {
        return nullptr;
    }
    wchar_t *wide = (wchar_t *)malloc((size_t)needed * sizeof(wchar_t));
    if (!wide) {
        return nullptr;
    }
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8, -1, wide, needed) != needed) {
        free(wide);
        return nullptr;
    }
    return wide;
}

/* ---- Aligned Host Memory ---- */

void *velri_sys_aligned_alloc(size_t align, size_t bytes) {
    size_t eff_align = 0U, sz = 0U;
    if (!velri_sys_aligned_size(align, bytes, &eff_align, &sz)) {
        return nullptr;
    }
    return _aligned_malloc(sz, eff_align);
}

void velri_sys_aligned_free(void *ptr) { _aligned_free(ptr); }

/* ---- System Page Size, Host RAM, Monotonic Clock ---- */

size_t velri_sys_page_size(void) {
    static _Atomic size_t g_page_size = 0U;
    size_t ps = atomic_load_explicit(&g_page_size, memory_order_relaxed);
    if (ps == 0U) {
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        size_t v = (size_t)si.dwPageSize;
        if (v >= 4096U && (v & (v - 1U)) == 0U) {
            ps = v;
        } else {
            ps = 4096U;
        }
        atomic_store_explicit(&g_page_size, ps, memory_order_relaxed);
    }
    return ps;
}

bool velri_sys_query_ram(velri_sys_ram_info *out_info) {
    if (!out_info) {
        return false;
    }
    memset(out_info, 0, sizeof(*out_info));
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof(ms);
    if (!GlobalMemoryStatusEx(&ms) || ms.ullTotalPhys == 0U) {
        return false;
    }
    out_info->total_bytes = (uint64_t)ms.ullTotalPhys;
    out_info->available_bytes = (uint64_t)ms.ullAvailPhys;
    return true;
}

uint64_t velri_sys_monotonic_ns(void) {
    static _Atomic uint64_t g_qpf = 0U;
    uint64_t freq = atomic_load_explicit(&g_qpf, memory_order_relaxed);
    if (freq == 0U) {
        LARGE_INTEGER f;
        QueryPerformanceFrequency(&f);
        freq = (f.QuadPart > 0) ? (uint64_t)f.QuadPart : UINT64_C(1);
        atomic_store_explicit(&g_qpf, freq, memory_order_relaxed);
    }
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    uint64_t q = (uint64_t)c.QuadPart;
    return (q / freq) * UINT64_C(1000000000) + ((q % freq) * UINT64_C(1000000000)) / freq;
}

/* ---- CPU Hints & Runtime ISA Capabilities ---- */

void velri_sys_cpu_relax(void) {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_pause();
#elif defined(_MSC_VER) && defined(_M_ARM64)
    __yield();
#elif defined(__x86_64__) || defined(__i386__)
    __asm__ volatile("pause" ::: "memory");
#elif defined(__aarch64__)
    __asm__ volatile("yield" ::: "memory");
#else
    YieldProcessor();
#endif
}

uint32_t velri_sys_cpu_isa_mask(void) {
    static _Atomic uint32_t g_isa_cached = UINT32_MAX;
    uint32_t cached = atomic_load_explicit(&g_isa_cached, memory_order_relaxed);
    if (cached != UINT32_MAX) {
        return cached;
    }

    uint32_t mask = VELRI_SYS_CPU_NONE;
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int info[4] = {0, 0, 0, 0};
    __cpuid(info, 0);
    int max_leaf = info[0];
    if (max_leaf >= 1) {
        __cpuid(info, 1);
        bool has_osxsave = ((unsigned int)info[2] & (1U << 27U)) != 0U;
        bool has_fma = ((unsigned int)info[2] & (1U << 12U)) != 0U;
        if (has_osxsave) {
            unsigned long long xcr0 = _xgetbv(0);
            bool os_avx = (xcr0 & 0x6ULL) == 0x6ULL;
            bool os_avx512 = os_avx && ((xcr0 & 0xE0ULL) == 0xE0ULL);
            if (max_leaf >= 7) {
                __cpuidex(info, 7, 0);
                if (os_avx && ((unsigned int)info[1] & (1U << 5U)) != 0U) {
                    mask |= VELRI_SYS_CPU_AVX2;
                    if (has_fma) {
                        mask |= VELRI_SYS_CPU_FMA;
                    }
                }
                if (os_avx512 && ((unsigned int)info[1] & (1U << 16U)) != 0U) {
                    mask |= VELRI_SYS_CPU_AVX512F;
                    if (((unsigned int)info[2] & (1U << 11U)) != 0U) {
                        mask |= VELRI_SYS_CPU_AVX512_VNNI;
                    }
                }
            }
        }
    }
#elif defined(__x86_64__) || defined(__i386__)
    unsigned int eax = 0U, ebx = 0U, ecx = 0U, edx = 0U;
    unsigned int max_leaf = __get_cpuid_max(0U, nullptr);
    if (max_leaf >= 1U && __get_cpuid(1U, &eax, &ebx, &ecx, &edx)) {
        bool has_osxsave = (ecx & (1U << 27U)) != 0U;
        bool has_fma = (ecx & (1U << 12U)) != 0U;
        if (has_osxsave) {
            uint32_t xa = 0U, xd = 0U;
            __asm__ volatile("xgetbv" : "=a"(xa), "=d"(xd) : "c"(0U));
            uint64_t xcr0 = ((uint64_t)xd << 32U) | (uint64_t)xa;
            bool os_avx = (xcr0 & 0x6ULL) == 0x6ULL;
            bool os_avx512 = os_avx && ((xcr0 & 0xE0ULL) == 0xE0ULL);
            if (max_leaf >= 7U && __get_cpuid_count(7U, 0U, &eax, &ebx, &ecx, &edx)) {
                if (os_avx && (ebx & (1U << 5U)) != 0U) {
                    mask |= VELRI_SYS_CPU_AVX2;
                    if (has_fma) {
                        mask |= VELRI_SYS_CPU_FMA;
                    }
                }
                if (os_avx512 && (ebx & (1U << 16U)) != 0U) {
                    mask |= VELRI_SYS_CPU_AVX512F;
                    if ((ecx & (1U << 11U)) != 0U) {
                        mask |= VELRI_SYS_CPU_AVX512_VNNI;
                    }
                }
            }
        }
    }
#elif defined(_M_ARM64) || defined(__aarch64__)
    mask |= VELRI_SYS_CPU_NEON;
#endif
    atomic_store_explicit(&g_isa_cached, mask, memory_order_relaxed);
    return mask;
}

uint32_t velri_sys_hardware_threads(void) {
    DWORD n = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    if (n == 0U) {
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        n = si.dwNumberOfProcessors;
    }
    return n > 0U ? (uint32_t)n : 1U;
}

/* ---- Filesystem Path Queries & Prefix Reading (UTF-8 -> UTF-16LE `*W` APIs) ---- */

velri_sys_path_kind velri_sys_path_stat(const char *path) {
    wchar_t *wpath = utf8_to_wide(path);
    if (!wpath) {
        return VELRI_SYS_PATH_MISSING;
    }
    DWORD attrs = GetFileAttributesW(wpath);
    free(wpath);
    if (attrs == INVALID_FILE_ATTRIBUTES) {
        return VELRI_SYS_PATH_MISSING;
    }
    if ((attrs & FILE_ATTRIBUTE_DIRECTORY) != 0U) {
        return VELRI_SYS_PATH_DIR;
    }
    return VELRI_SYS_PATH_FILE;
}

velri_sys_io_status velri_sys_read_file_prefix(const char *path, void *buf, size_t max_bytes,
                                               size_t *out_read, char *err_msg, size_t err_cap) {
    if (out_read) {
        *out_read = 0U;
    }
    if (!path || path[0] == '\0' || (!buf && max_bytes > 0U)) {
        set_errf(err_msg, err_cap, "invalid arguments");
        return VELRI_SYS_IO_ERR_INVALID;
    }
    wchar_t *wpath = utf8_to_wide(path);
    if (!wpath) {
        set_errf(err_msg, err_cap, "invalid UTF-8 path '%s'", path);
        return VELRI_SYS_IO_ERR_INVALID;
    }
    DWORD attrs = GetFileAttributesW(wpath);
    if (attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_DIRECTORY) != 0U) {
        free(wpath);
        set_errf(err_msg, err_cap, "'%s' is a directory", path);
        return VELRI_SYS_IO_ERR_IS_DIR;
    }
    HANDLE fh = CreateFileW(wpath, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL, nullptr);
    DWORD open_err = GetLastError();
    free(wpath);
    if (fh == INVALID_HANDLE_VALUE) {
        set_errf(err_msg, err_cap, "cannot open '%s' (win32 error %lu)", path,
                 (unsigned long)open_err);
        return VELRI_SYS_IO_ERR_IO;
    }
    size_t total = 0U;
    uint8_t *dst = (uint8_t *)buf;
    while (total < max_bytes) {
        size_t rem = max_bytes - total;
        DWORD chunk = (rem > (size_t)0x7FFFFFFFU) ? (DWORD)0x7FFFFFFFU : (DWORD)rem;
        DWORD got = 0U;
        if (!ReadFile(fh, dst + total, chunk, &got, nullptr)) {
            DWORD rerr = GetLastError();
            CloseHandle(fh);
            set_errf(err_msg, err_cap, "cannot read '%s' (win32 error %lu)", path,
                     (unsigned long)rerr);
            return VELRI_SYS_IO_ERR_IO;
        }
        if (got == 0U) {
            break;
        }
        total += (size_t)got;
    }
    CloseHandle(fh);
    if (out_read) {
        *out_read = total;
    }
    return VELRI_SYS_IO_OK;
}

/* ---- Thread-Safe Positional Read-Only File Handle ---- */

struct velri_sys_file {
    HANDLE handle;
    uint64_t size;
    bool direct_io;
};

velri_sys_io_status velri_sys_file_open_ro(const char *path, bool direct_io,
                                           velri_sys_file **out_file, char *err_msg,
                                           size_t err_cap) {
    if (!out_file) {
        return VELRI_SYS_IO_ERR_INVALID;
    }
    *out_file = nullptr;
    if (!path || path[0] == '\0') {
        set_errf(err_msg, err_cap, "empty file path");
        return VELRI_SYS_IO_ERR_INVALID;
    }
    wchar_t *wpath = utf8_to_wide(path);
    if (!wpath) {
        set_errf(err_msg, err_cap, "invalid UTF-8 path '%s'", path);
        return VELRI_SYS_IO_ERR_INVALID;
    }
    DWORD attrs = GetFileAttributesW(wpath);
    if (attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_DIRECTORY) != 0U) {
        free(wpath);
        set_errf(err_msg, err_cap, "'%s' is a directory", path);
        return VELRI_SYS_IO_ERR_IS_DIR;
    }

    HANDLE fh = INVALID_HANDLE_VALUE;
    bool used_direct = false;
    if (direct_io) {
        fh = CreateFileW(wpath, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                         FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED,
                         nullptr);
        if (fh != INVALID_HANDLE_VALUE) {
            used_direct = true;
        }
    }
    if (fh == INVALID_HANDLE_VALUE) {
        fh = CreateFileW(wpath, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                         FILE_ATTRIBUTE_NORMAL, nullptr);
    }
    DWORD open_err = GetLastError();
    free(wpath);
    if (fh == INVALID_HANDLE_VALUE) {
        set_errf(err_msg, err_cap, "cannot open '%s' (win32 error %lu)", path,
                 (unsigned long)open_err);
        return VELRI_SYS_IO_ERR_IO;
    }

    LARGE_INTEGER fsz;
    if (!GetFileSizeEx(fh, &fsz) || fsz.QuadPart < 0) {
        DWORD serr = GetLastError();
        CloseHandle(fh);
        set_errf(err_msg, err_cap, "cannot stat '%s' (win32 error %lu)", path, (unsigned long)serr);
        return VELRI_SYS_IO_ERR_IO;
    }

    velri_sys_file *f = (velri_sys_file *)calloc(1U, sizeof(*f));
    if (!f) {
        CloseHandle(fh);
        set_errf(err_msg, err_cap, "out of memory allocating file handle");
        return VELRI_SYS_IO_ERR_IO;
    }
    f->handle = fh;
    f->size = (uint64_t)fsz.QuadPart;
    f->direct_io = used_direct;
    *out_file = f;
    return VELRI_SYS_IO_OK;
}

void velri_sys_file_close(velri_sys_file *file) {
    if (!file) {
        return;
    }
    if (file->handle && file->handle != INVALID_HANDLE_VALUE) {
        CloseHandle(file->handle);
    }
    free(file);
}

uint64_t velri_sys_file_size(const velri_sys_file *file) { return file ? file->size : 0U; }

bool velri_sys_file_is_direct(const velri_sys_file *file) { return file ? file->direct_io : false; }

velri_sys_io_status velri_sys_file_pread(const velri_sys_file *file, uint64_t offset, void *dst,
                                         size_t bytes, size_t *out_read) {
    if (out_read) {
        *out_read = 0U;
    }
    if (!file || !file->handle || file->handle == INVALID_HANDLE_VALUE || (!dst && bytes > 0U)) {
        return VELRI_SYS_IO_ERR_INVALID;
    }
    if (bytes == 0U || offset >= file->size) {
        return VELRI_SYS_IO_OK;
    }
    HANDLE ev = nullptr;
    if (file->direct_io) {
        ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (!ev) {
            return VELRI_SYS_IO_ERR_IO;
        }
    }
    velri_sys_io_status ret = VELRI_SYS_IO_OK;
    size_t total = 0U;
    uint8_t *out = (uint8_t *)dst;
    while (total < bytes && offset + (uint64_t)total < file->size) {
        uint64_t cur_off = offset + (uint64_t)total;
        size_t rem = bytes - total;
        DWORD chunk = (rem > (size_t)0x7FFFFFFFU) ? (DWORD)0x7FFFFFFFU : (DWORD)rem;
        OVERLAPPED ov;
        memset(&ov, 0, sizeof(ov));
        ov.Offset = (DWORD)(cur_off & 0xFFFFFFFFULL);
        ov.OffsetHigh = (DWORD)(cur_off >> 32U);
        ov.hEvent = ev;
        if (ev) {
            ResetEvent(ev);
        }
        DWORD got = 0U;
        if (!ReadFile(file->handle, out + total, chunk, &got, &ov)) {
            DWORD err = GetLastError();
            if (ev && err == ERROR_IO_PENDING) {
                if (!GetOverlappedResult(file->handle, &ov, &got, TRUE)) {
                    DWORD oerr = GetLastError();
                    if (oerr == ERROR_HANDLE_EOF) {
                        break;
                    }
                    ret = VELRI_SYS_IO_ERR_IO;
                    break;
                }
            } else if (err == ERROR_HANDLE_EOF) {
                break;
            } else {
                ret = VELRI_SYS_IO_ERR_IO;
                break;
            }
        }
        if (got == 0U) {
            break;
        }
        total += (size_t)got;
        if (file->direct_io && got < chunk) {
            size_t page = velri_sys_page_size();
            if (((size_t)got & (page - 1U)) != 0U) {
                break;
            }
        }
    }
    if (ev) {
        CloseHandle(ev);
    }
    if (ret == VELRI_SYS_IO_OK && out_read) {
        *out_read = total;
    }
    return ret;
}

/* ---- Read-Only Memory-Mapped Files & Page-Cache Control ---- */

struct velri_sys_mmap {
    HANDLE file;
    HANDLE mapping;
    const uint8_t *base;
    size_t size;
};

velri_sys_mmap_status velri_sys_mmap_open_ro(const char *path, velri_sys_mmap **out_map,
                                             char *err_msg, size_t err_cap) {
    if (!out_map) {
        return VELRI_SYS_MMAP_ERR_INVALID;
    }
    *out_map = nullptr;
    if (!path || path[0] == '\0') {
        set_errf(err_msg, err_cap, "empty file path");
        return VELRI_SYS_MMAP_ERR_INVALID;
    }

    wchar_t *wpath = utf8_to_wide(path);
    if (!wpath) {
        set_errf(err_msg, err_cap, "invalid UTF-8 path '%s'", path);
        return VELRI_SYS_MMAP_ERR_INVALID;
    }

    DWORD attrs = GetFileAttributesW(wpath);
    if (attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_DIRECTORY) != 0U) {
        free(wpath);
        set_errf(err_msg, err_cap, "'%s' is a directory", path);
        return VELRI_SYS_MMAP_ERR_IS_DIR;
    }

    HANDLE fh = CreateFileW(wpath, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL, nullptr);
    DWORD open_err = GetLastError();
    free(wpath);
    if (fh == INVALID_HANDLE_VALUE) {
        set_errf(err_msg, err_cap, "cannot open '%s' (win32 error %lu)", path,
                 (unsigned long)open_err);
        return VELRI_SYS_MMAP_ERR_IO;
    }

    LARGE_INTEGER fsz;
    if (!GetFileSizeEx(fh, &fsz)) {
        DWORD err = GetLastError();
        CloseHandle(fh);
        set_errf(err_msg, err_cap, "cannot stat '%s' (win32 error %lu)", path, (unsigned long)err);
        return VELRI_SYS_MMAP_ERR_IO;
    }
    if (fsz.QuadPart == 0) {
        CloseHandle(fh);
        set_errf(err_msg, err_cap, "'%s' is empty", path);
        return VELRI_SYS_MMAP_ERR_EMPTY;
    }
    if (fsz.QuadPart < 0 || (uint64_t)fsz.QuadPart > (uint64_t)SIZE_MAX) {
        CloseHandle(fh);
        set_errf(err_msg, err_cap, "file size out of range for '%s'", path);
        return VELRI_SYS_MMAP_ERR_TOO_LARGE;
    }

    HANDLE mh = CreateFileMappingW(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!mh) {
        DWORD err = GetLastError();
        CloseHandle(fh);
        set_errf(err_msg, err_cap, "CreateFileMapping failed for '%s' (win32 error %lu)", path,
                 (unsigned long)err);
        return VELRI_SYS_MMAP_ERR_IO;
    }

    void *view = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
    if (!view) {
        DWORD err = GetLastError();
        CloseHandle(mh);
        CloseHandle(fh);
        set_errf(err_msg, err_cap, "MapViewOfFile failed for '%s' (win32 error %lu)", path,
                 (unsigned long)err);
        return VELRI_SYS_MMAP_ERR_IO;
    }

    velri_sys_mmap *m = (velri_sys_mmap *)calloc(1U, sizeof(*m));
    if (!m) {
        UnmapViewOfFile(view);
        CloseHandle(mh);
        CloseHandle(fh);
        set_errf(err_msg, err_cap, "out of memory allocating mmap handle");
        return VELRI_SYS_MMAP_ERR_NOMEM;
    }
    m->file = fh;
    m->mapping = mh;
    m->base = (const uint8_t *)view;
    m->size = (size_t)fsz.QuadPart;
    *out_map = m;
    return VELRI_SYS_MMAP_OK;
}

void velri_sys_mmap_close(velri_sys_mmap *map) {
    if (!map) {
        return;
    }
    if (map->base) {
        UnmapViewOfFile(map->base);
    }
    if (map->mapping) {
        CloseHandle(map->mapping);
    }
    if (map->file && map->file != INVALID_HANDLE_VALUE) {
        CloseHandle(map->file);
    }
    free(map);
}

const uint8_t *velri_sys_mmap_data(const velri_sys_mmap *map) {
    return map ? map->base : nullptr;
}

size_t velri_sys_mmap_size(const velri_sys_mmap *map) { return map ? map->size : 0U; }

void velri_sys_mmap_advise_sequential(const velri_sys_mmap *map, size_t offset, size_t bytes) {
    (void)map;
    (void)offset;
    (void)bytes;
}

void velri_sys_mmap_evict(const velri_sys_mmap *map, size_t offset, size_t bytes) {
    /* Windows trims clean read-only file-backed views automatically under memory pressure;
     * `DiscardVirtualMemory` applies only to private committed pages, so evict is a safe no-op. */
    (void)map;
    (void)offset;
    (void)bytes;
}

/* ---- Threads, Mutex, Condition Variable ---- */

struct velri_sys_thread {
    HANDLE handle;
    velri_sys_thread_fn fn;
    void *arg;
};

struct velri_sys_mutex {
    SRWLOCK handle;
};

struct velri_sys_cond {
    CONDITION_VARIABLE handle;
};

static DWORD WINAPI win32_thread_trampoline(LPVOID raw) {
    velri_sys_thread *t = (velri_sys_thread *)raw;
    t->fn(t->arg);
    return 0U;
}

bool velri_sys_thread_spawn(velri_sys_thread **out_thread, velri_sys_thread_fn fn, void *arg) {
    if (!out_thread || !fn) {
        return false;
    }
    *out_thread = nullptr;
    velri_sys_thread *t = (velri_sys_thread *)calloc(1U, sizeof(*t));
    if (!t) {
        return false;
    }
    t->fn = fn;
    t->arg = arg;
    t->handle = CreateThread(nullptr, 0U, win32_thread_trampoline, t, 0U, nullptr);
    if (!t->handle) {
        free(t);
        return false;
    }
    *out_thread = t;
    return true;
}

void velri_sys_thread_join(velri_sys_thread *thread) {
    if (!thread) {
        return;
    }
    if (thread->handle) {
        WaitForSingleObject(thread->handle, INFINITE);
        CloseHandle(thread->handle);
    }
    free(thread);
}

bool velri_sys_mutex_create(velri_sys_mutex **out_mtx) {
    if (!out_mtx) {
        return false;
    }
    *out_mtx = nullptr;
    velri_sys_mutex *m = (velri_sys_mutex *)calloc(1U, sizeof(*m));
    if (!m) {
        return false;
    }
    InitializeSRWLock(&m->handle);
    *out_mtx = m;
    return true;
}

void velri_sys_mutex_destroy(velri_sys_mutex *mtx) { free(mtx); }

void velri_sys_mutex_lock(velri_sys_mutex *mtx) { AcquireSRWLockExclusive(&mtx->handle); }

void velri_sys_mutex_unlock(velri_sys_mutex *mtx) { ReleaseSRWLockExclusive(&mtx->handle); }

bool velri_sys_cond_create(velri_sys_cond **out_cv) {
    if (!out_cv) {
        return false;
    }
    *out_cv = nullptr;
    velri_sys_cond *c = (velri_sys_cond *)calloc(1U, sizeof(*c));
    if (!c) {
        return false;
    }
    InitializeConditionVariable(&c->handle);
    *out_cv = c;
    return true;
}

void velri_sys_cond_destroy(velri_sys_cond *cv) { free(cv); }

void velri_sys_cond_wait(velri_sys_cond *cv, velri_sys_mutex *mtx) {
    SleepConditionVariableSRW(&cv->handle, &mtx->handle, INFINITE, 0U);
}

void velri_sys_cond_signal(velri_sys_cond *cv) { WakeConditionVariable(&cv->handle); }

void velri_sys_cond_broadcast(velri_sys_cond *cv) { WakeAllConditionVariable(&cv->handle); }
