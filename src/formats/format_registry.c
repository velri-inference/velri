#include "formats/format.h"
#include "formats.h"
#include "platform/os.h"
#include "util/errf.h"

#include <string.h>

const velri_format_vtable *velri_format_find(const char *name) {
    if (!name || name[0] == '\0') {
        return nullptr;
    }
    for (size_t i = 0U; k_format_table[i] != nullptr; ++i) {
        const velri_format_vtable *vt = k_format_table[i]();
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
    for (size_t i = 0U; k_format_table[i] != nullptr; ++i) {
        const velri_format_vtable *vt = k_format_table[i]();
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

velri_rc velri_format_canonical_name(const velri_format_vtable *vt,
                                     const velri_format_reader *reader, const char *native_name,
                                     char *out_canonical, size_t out_cap) {
    if (!vt || !native_name || native_name[0] == '\0' || !out_canonical || out_cap == 0U) {
        return VELRI_RC_ERR_INVALID;
    }
    out_canonical[0] = '\0';
    if (vt->canonical_name) {
        return vt->canonical_name(reader, native_name, out_canonical, out_cap);
    }
    size_t n = strlen(native_name);
    if (n >= out_cap) {
        return VELRI_RC_ERR_OVERFLOW;
    }
    memcpy(out_canonical, native_name, n + 1U);
    return VELRI_RC_OK;
}

bool velri_format_has_tensor_cb(const void *ctx, const char *canonical_name) {
    const velri_format_tensor_probe *probe = (const velri_format_tensor_probe *)ctx;
    if (!probe || !probe->vt || !probe->vt->find_tensor || !probe->reader || !canonical_name) {
        return false;
    }
    return probe->vt->find_tensor(probe->reader, canonical_name, nullptr, nullptr) == VELRI_RC_OK;
}

velri_status velri_format_device_supports_graph(velri_context *vl_ctx,
                                                const velri_graph *probe_graph) {
    if (!vl_ctx || !probe_graph) {
        return VELRI_ERR_INVALID;
    }
    const velri_plan_options popts = {
        .allow_host_fallback = false,
        .share_weights_from = nullptr,
    };
    velri_plan *plan = nullptr;
    velri_status st =
        velri_plan_prepare_ex(vl_ctx, probe_graph, &popts, VELRI_PLAN_DRY_RUN, &plan);
    if (plan) {
        velri_plan_destroy(plan);
    }
    return st;
}

velri_rc velri_format_rc_from_status(velri_status st) {
    switch (st) {
    case VELRI_OK:
        return VELRI_RC_OK;
    case VELRI_ERR_INVALID:
        return VELRI_RC_ERR_INVALID;
    case VELRI_ERR_OVERFLOW:
        return VELRI_RC_ERR_OVERFLOW;
    case VELRI_ERR_UNSUPPORTED:
        return VELRI_RC_ERR_UNSUPPORTED;
    case VELRI_ERR_NOMEM:
        return VELRI_RC_ERR_NOMEM;
    case VELRI_ERR_CANCELLED:
        return VELRI_RC_ERR_CANCELLED;
    case VELRI_ERR_EXEC:
        return VELRI_RC_ERR_EXEC;
    case VELRI_ERR_BUSY:
        return VELRI_RC_ERR_BUSY;
    case VELRI_ERR_NOT_FOUND:
        return VELRI_RC_ERR_NOT_FOUND;
    default:
        return VELRI_RC_ERR_EXEC;
    }
}
