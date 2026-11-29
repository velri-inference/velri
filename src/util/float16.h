#ifndef VELRI_ENGINE_UTIL_FLOAT16_H
#define VELRI_ENGINE_UTIL_FLOAT16_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

/*
 * Canonical IEEE 754 binary16 (F16) and bfloat16 (BF16) host conversion helpers.
 * Pure ISO C23, exact subnormal/Inf/NaN/signed-zero preservation.
 */

static inline float velri_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15U) << 31U;
    uint32_t exp = (uint32_t)((h >> 10U) & 0x1FU);
    uint32_t mant = (uint32_t)(h & 0x3FFU);
    uint32_t bits = 0U;
    if (exp == 0U) {
        if (mant == 0U) {
            bits = sign;
        } else {
            exp = 1U;
            while ((mant & 0x400U) == 0U) {
                mant <<= 1U;
                exp--;
            }
            mant &= 0x3FFU;
            bits = sign | ((exp + (127U - 15U)) << 23U) | (mant << 13U);
        }
    } else if (exp == 0x1FU) {
        bits = sign | 0x7F800000U | (mant << 13U);
    } else {
        bits = sign | ((exp + (127U - 15U)) << 23U) | (mant << 13U);
    }
    float out = 0.0f;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline float velri_bf16_to_f32(uint16_t b) {
    uint32_t bits = (uint32_t)b << 16U;
    float out = 0.0f;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline void velri_f16_to_f32_bulk(const uint16_t *src, float *dst, size_t elems) {
    for (size_t i = 0U; i < elems; ++i) {
        dst[i] = velri_f16_to_f32(src[i]);
    }
}

static inline void velri_bf16_to_f32_bulk(const uint16_t *src, float *dst, size_t elems) {
    for (size_t i = 0U; i < elems; ++i) {
        dst[i] = velri_bf16_to_f32(src[i]);
    }
}

#endif /* VELRI_ENGINE_UTIL_FLOAT16_H */
