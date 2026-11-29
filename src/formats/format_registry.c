#include "formats/format.h"

#include <stdatomic.h>
#include <string.h>

static atomic_flag g_fmt_lock = ATOMIC_FLAG_INIT;
static const velri_format_vtable *g_formats[VELRI_FORMAT_MAX_REGISTERED];
static uint32_t g_num_formats = 0U;

static inline void fmt_lock(void) {
    while (atomic_flag_test_and_set_explicit(&g_fmt_lock, memory_order_acquire)) {
    }
}

static inline void fmt_unlock(void) {
    atomic_flag_clear_explicit(&g_fmt_lock, memory_order_release);
}

static bool valid_vtable(const velri_format_vtable *vt) {
    return vt && vt->name && vt->name[0] != '\0' && strlen(vt->name) < VELRI_FORMAT_NAME_MAX &&
           vt->probe && vt->open && vt->read_desc && vt->find_tensor && vt->close;
}

velri_rc velri_format_register(const velri_format_vtable *vtable) {
    if (!valid_vtable(vtable)) {
        return VELRI_RC_ERR_INVALID;
    }
    fmt_lock();
    for (uint32_t i = 0U; i < g_num_formats; ++i) {
        if (strcmp(g_formats[i]->name, vtable->name) == 0) {
            fmt_unlock();
            return VELRI_RC_ERR_INVALID;
        }
    }
    if (g_num_formats >= VELRI_FORMAT_MAX_REGISTERED) {
        fmt_unlock();
        return VELRI_RC_ERR_OVERFLOW;
    }
    g_formats[g_num_formats++] = vtable;
    fmt_unlock();
    return VELRI_RC_OK;
}

velri_rc velri_format_unregister(const char *name) {
    if (!name || name[0] == '\0') {
        return VELRI_RC_ERR_INVALID;
    }
    fmt_lock();
    for (uint32_t i = 0U; i < g_num_formats; ++i) {
        if (strcmp(g_formats[i]->name, name) == 0) {
            for (uint32_t j = i + 1U; j < g_num_formats; ++j) {
                g_formats[j - 1U] = g_formats[j];
            }
            g_formats[--g_num_formats] = nullptr;
            fmt_unlock();
            return VELRI_RC_OK;
        }
    }
    fmt_unlock();
    return VELRI_RC_ERR_NOT_FOUND;
}

const velri_format_vtable *velri_format_find(const char *name) {
    if (!name || name[0] == '\0') {
        return nullptr;
    }
    fmt_lock();
    const velri_format_vtable *hit = nullptr;
    for (uint32_t i = 0U; i < g_num_formats; ++i) {
        if (strcmp(g_formats[i]->name, name) == 0) {
            hit = g_formats[i];
            break;
        }
    }
    fmt_unlock();
    return hit;
}

const velri_format_vtable *velri_format_probe(const uint8_t *magic, size_t magic_len) {
    if (!magic || magic_len == 0U) {
        return nullptr;
    }
    /* Copy the vtable pointers under the lock so external probe callbacks never run locked. */
    const velri_format_vtable *snap[VELRI_FORMAT_MAX_REGISTERED];
    fmt_lock();
    uint32_t n = g_num_formats;
    for (uint32_t i = 0U; i < n; ++i) {
        snap[i] = g_formats[i];
    }
    fmt_unlock();
    for (uint32_t i = 0U; i < n; ++i) {
        if (snap[i]->probe(magic, magic_len)) {
            return snap[i];
        }
    }
    return nullptr;
}

uint32_t velri_format_count(void) {
    fmt_lock();
    uint32_t n = g_num_formats;
    fmt_unlock();
    return n;
}

void velri_formats_register_builtin(void) {
    if (!velri_format_find("vtq")) {
        (void)velri_format_register(velri_format_vtq_vtable());
    }
}
