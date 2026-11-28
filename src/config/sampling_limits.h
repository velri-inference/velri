#ifndef VELRI_CONFIG_SAMPLING_LIMITS_H
#define VELRI_CONFIG_SAMPLING_LIMITS_H

#include <float.h>

/* Explicit zero selects greedy argmax. A positive temperature must survive conversion to F32. */
static inline bool velri_sampling_valid_temperature(double value) {
    return value >= 0.0 && value <= FLT_MAX && (value == 0.0 || (float)value > 0.0f);
}

/* Explicit zero disables min-p/top-p. A positive cutoff must survive conversion to F32. */
static inline bool velri_sampling_valid_probability(double value) {
    return value >= 0.0 && value <= 1.0 && (value == 0.0 || (float)value > 0.0f);
}

/* Explicit zero disables top-p. A positive cutoff must survive conversion to F32. */
static inline bool velri_sampling_valid_top_p(double value) {
    return velri_sampling_valid_probability(value);
}

#endif
