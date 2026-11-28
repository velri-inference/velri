#ifndef VELRI_FORMATS_FORMAT_H
#define VELRI_FORMATS_FORMAT_H

#include "velri/velri.h"

#include <stddef.h>
#include <stdint.h>

/*
 * Pluggable Model Weight Container Registry (`src/formats/`).
 *
 * Keeps file format parsers (`.vtq`, `.gguf`, `.safetensors`, etc.) completely
 * decoupled from `src/runtime/` and `src/models/`. Each format registers a
 * `velri_format_vtable` capable of magic-byte probing, descriptor extraction,
 * and zero-copy tensor lookup.
 */

enum {
    VELRI_FORMAT_NAME_MAX = 32,
    VELRI_FORMAT_TENSOR_NAME_MAX = 128,
    VELRI_FORMAT_MAX_RANK = 4,
    VELRI_FORMAT_MAX_REGISTERED = 16
};

typedef struct velri_format_reader velri_format_reader;

typedef struct {
    char name[VELRI_FORMAT_TENSOR_NAME_MAX];
    velri_type type;
    uint32_t rank;
    size_t dims[VELRI_FORMAT_MAX_RANK];
    uint64_t byte_offset;
    size_t byte_size;
} velri_format_tensor_desc;

typedef struct velri_format_vtable {
    const char *name;
    bool (*probe)(const uint8_t *magic, size_t magic_len);
    velri_rc (*open)(const char *path, velri_format_reader **out_reader, char *err_msg,
                     size_t err_cap);
    velri_rc (*read_desc)(const velri_format_reader *reader, velri_model_desc *out_desc,
                          char *err_msg, size_t err_cap);
    velri_rc (*find_tensor)(const velri_format_reader *reader, const char *name,
                            velri_format_tensor_desc *out_desc, const void **out_data);
    void (*close)(velri_format_reader *reader);
} velri_format_vtable;

velri_rc velri_format_register(const velri_format_vtable *vtable);
velri_rc velri_format_unregister(const char *name);
const velri_format_vtable *velri_format_find(const char *name);
const velri_format_vtable *velri_format_probe(const uint8_t *magic, size_t magic_len);
uint32_t velri_format_count(void);

#endif /* VELRI_FORMATS_FORMAT_H */
