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

static inline uint16_t velri_f32_to_f16(float x) {
    uint32_t u = 0U;
    memcpy(&u, &x, sizeof(u));
    uint32_t sign = (u >> 16U) & 0x8000U;
    uint32_t abs_u = u & 0x7FFFFFFFU;
    if (abs_u > 0x7F800000U) {
        return (uint16_t)(sign | 0x7E00U | ((abs_u >> 13U) & 0x03FFU));
    }
    if (abs_u >= 0x477FF000U) {
        return (uint16_t)(sign | 0x7C00U);
    }
    if (abs_u < 0x33000000U) {
        return (uint16_t)sign;
    }
    if (abs_u < 0x38800000U) {
        uint32_t f_exp = abs_u >> 23U;
        uint32_t sig = (abs_u & 0x007FFFFFU) | 0x00800000U;
        uint32_t shift = 126U - f_exp;
        uint32_t q = sig >> shift;
        uint32_t rem = sig & ((1U << shift) - 1U);
        uint32_t half_b = 1U << (shift - 1U);
        if (rem > half_b || (rem == half_b && (q & 1U) != 0U)) {
            q += 1U;
        }
        return (uint16_t)(sign | q);
    }
    uint32_t exp = (abs_u >> 23U) - (127U - 15U);
    uint32_t mant = abs_u & 0x007FFFFFU;
    uint32_t rounded = mant + 0x0FFFU + ((mant >> 13U) & 1U);
    if (rounded >= 0x00800000U) {
        rounded -= 0x00800000U;
        exp += 1U;
        if (exp >= 31U) {
            return (uint16_t)(sign | 0x7C00U);
        }
    }
    return (uint16_t)(sign | (exp << 10U) | (rounded >> 13U));
}

static inline uint16_t velri_f32_to_bf16(float x) {
    uint32_t u = 0U;
    memcpy(&u, &x, sizeof(u));
    if ((u & 0x7FFFFFFFU) > 0x7F800000U) {
        return (uint16_t)((u >> 16U) | 0x0040U);
    }
    uint32_t rounding = 0x7FFFU + ((u >> 16U) & 1U);
    return (uint16_t)((u + rounding) >> 16U);
}

static inline void velri_f16_to_f32_bulk(const uint16_t *src, float *dst, size_t elems) {
    for (size_t i = 0U; i < elems; ++i) {
        dst[i] = velri_f16_to_f32(src[i]);
    }
}

static inline void velri_bf16_to_f32_bulk(const uint16_t *src, float *dst, size_t elems) {
    for (size_t i = 0U; i < elems; ++i) {
        uint32_t bits = (uint32_t)src[i] << 16U;
        memcpy(&dst[i], &bits, sizeof(bits));
    }
}

static inline void velri_f32_to_f16_bulk(const float *src, uint16_t *dst, size_t elems) {
    for (size_t i = 0U; i < elems; ++i) {
        dst[i] = velri_f32_to_f16(src[i]);
    }
}

static inline void velri_f32_to_bf16_bulk(const float *src, uint16_t *dst, size_t elems) {
    for (size_t i = 0U; i < elems; ++i) {
        dst[i] = velri_f32_to_bf16(src[i]);
    }
}

#endif /* VELRI_ENGINE_UTIL_FLOAT16_H */
