#ifndef VELRI_ENGINE_UTIL_BYTES_H
#define VELRI_ENGINE_UTIL_BYTES_H

#include <stddef.h>
#include <stdint.h>

/*
 * Shared byte-order and hashing primitives for Velri Engine (`src/util/`).
 * Pure ISO C23, zero OS or backend dependencies.
 */

static inline bool velri_is_little_endian(void) {
    const uint32_t v = 1U;
    return *(const uint8_t *)&v == 1U;
}

static inline uint16_t velri_read_u16_le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8U));
}

static inline uint32_t velri_read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8U) | ((uint32_t)p[2] << 16U) |
           ((uint32_t)p[3] << 24U);
}

static inline uint64_t velri_read_u64_le(const uint8_t *p) {
    return (uint64_t)p[0] | ((uint64_t)p[1] << 8U) | ((uint64_t)p[2] << 16U) |
           ((uint64_t)p[3] << 24U) | ((uint64_t)p[4] << 32U) | ((uint64_t)p[5] << 40U) |
           ((uint64_t)p[6] << 48U) | ((uint64_t)p[7] << 56U);
}

static inline uint32_t velri_fnv1a_32(const char *s) {
    uint32_t h = 2166136261U;
    for (const unsigned char *p = (const unsigned char *)s; *p; ++p) {
        h = (h ^ (uint32_t)*p) * 16777619U;
    }
    return h;
}

#endif /* VELRI_ENGINE_UTIL_BYTES_H */
