#include "formats/format.h"
#include "platform/os.h"
#include "util/errf.h"

#include <string.h>

typedef const velri_format_vtable *(*velri_format_getter_fn)(void);

static const velri_format_getter_fn k_builtin_formats[] = {
    velri_format_vtq_vtable,
};

const velri_format_vtable *velri_format_find(const char *name) {
    if (!name || name[0] == '\0') {
        return nullptr;
    }
    for (size_t i = 0U; i < sizeof(k_builtin_formats) / sizeof(k_builtin_formats[0]); ++i) {
        const velri_format_vtable *vt = k_builtin_formats[i]();
        if (vt && vt->name && strcmp(vt->name, name) == 0) {
            return vt;
        }
    }
    return nullptr;
}

const velri_format_vtable *velri_format_probe(const uint8_t *magic, size_t magic_len) {
    if (!magic || magic_len == 0U) {
        return nullptr;
    }
    for (size_t i = 0U; i < sizeof(k_builtin_formats) / sizeof(k_builtin_formats[0]); ++i) {
        const velri_format_vtable *vt = k_builtin_formats[i]();
        if (vt && vt->probe && vt->probe(magic, magic_len)) {
            return vt;
        }
    }
    return nullptr;
}

velri_rc velri_format_probe_file(const char *path, const velri_format_vtable **out_vt,
                                 char *err_msg, size_t err_cap) {
    if (err_msg && err_cap > 0U) {
        err_msg[0] = '\0';
    }
    if (!path || path[0] == '\0' || !out_vt) {
        return VELRI_RC_ERR_INVALID;
    }
    *out_vt = nullptr;

    uint8_t magic[64] = {0};
    size_t nread = 0U;
    char io_err[256] = {0};
    velri_sys_io_status ist =
        velri_sys_read_file_prefix(path, magic, sizeof(magic), &nread, io_err, sizeof(io_err));
    if (ist == VELRI_SYS_IO_ERR_IS_DIR) {
        velri_set_errf(err_msg, err_cap, "'%s' is a directory; expected a model file", path);
        return VELRI_RC_ERR_INVALID;
    }
    if (ist != VELRI_SYS_IO_OK) {
        velri_set_errf(err_msg, err_cap, "%s", io_err[0] ? io_err : "failed reading file header");
        return (ist == VELRI_SYS_IO_ERR_INVALID) ? VELRI_RC_ERR_INVALID : VELRI_RC_ERR_IO;
    }
    if (nread == 0U) {
        velri_set_errf(err_msg, err_cap, "failed reading header of '%s'", path);
        return VELRI_RC_ERR_IO;
    }

    const velri_format_vtable *vt = velri_format_probe(magic, nread);
    if (!vt) {
        velri_set_errf(err_msg, err_cap, "unrecognized container format in '%s'", path);
        return VELRI_RC_ERR_UNSUPPORTED;
    }
    *out_vt = vt;
    return VELRI_RC_OK;
}

uint32_t velri_format_count(void) {
    return (uint32_t)(sizeof(k_builtin_formats) / sizeof(k_builtin_formats[0]));
}
