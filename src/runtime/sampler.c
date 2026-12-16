#include "runtime/sampler.h"
#include "config/sampling_limits.h"

#include <math.h>
#include <stdlib.h>

#if (defined(__clang__) || defined(__GNUC__)) && defined(__x86_64__) && !defined(_MSC_VER)
#include <immintrin.h>
#include <stdatomic.h>
#define VELRI_SAMPLER_HAS_AVX2_DISPATCH 1
#endif

static uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31U);
}

static double rng_uniform_f64(uint64_t *state) {
    /* 53 bits of precision uniformly in [0.0, 1.0). */
    uint64_t bits = splitmix64_next(state) >> 11U;
    return (double)bits * (1.0 / 9007199254740992.0);
}

/* Strict weak order: returns true when `a` should rank BEFORE `b` (higher value, lower index). */
static inline bool cand_better(velri_sampler_cand a, velri_sampler_cand b) {
    if (a.value != b.value) {
        return a.value > b.value;
    }
    return a.index < b.index;
}

/* Iterative in-place min-heap sift-down (worst element at root) for descending heapsort. */
static void heap_sift_down_worst(velri_sampler_cand *arr, uint32_t start, uint32_t end) {
    uint32_t root = start;
    for (;;) {
        uint32_t child = root * 2U + 1U;
        if (child >= end) {
            break;
        }
        uint32_t worst = root;
        if (cand_better(arr[worst], arr[child])) {
            worst = child;
        }
        if (child + 1U < end && cand_better(arr[worst], arr[child + 1U])) {
            worst = child + 1U;
        }
        if (worst == root) {
            break;
        }
        velri_sampler_cand tmp = arr[root];
        arr[root] = arr[worst];
        arr[worst] = tmp;
        root = worst;
    }
}

/* Sort `arr[0..n-1]` descending by `value`, tie-breaking ascending by `index` (0 allocs). */
static void heapsort_desc(velri_sampler_cand *arr, uint32_t n) {
    if (n <= 1U) {
        return;
    }
    for (uint32_t i = n / 2U; i > 0U; --i) {
        heap_sift_down_worst(arr, i - 1U, n);
    }
    for (uint32_t end = n; end > 1U; --end) {
        velri_sampler_cand tmp = arr[0];
        arr[0] = arr[end - 1U];
        arr[end - 1U] = tmp;
        heap_sift_down_worst(arr, 0U, end - 1U);
    }
}

velri_rc velri_sampler_init(velri_sampler *s, uint32_t vocab_size, uint64_t seed) {
    if (!s || vocab_size == 0U) {
        return VELRI_RC_ERR_INVALID;
    }
    size_t n_vocab = vocab_size;
    if (n_vocab > SIZE_MAX / sizeof(velri_sampler_cand)) {
        return VELRI_RC_ERR_OVERFLOW;
    }
    velri_sampler_cand *buf = (velri_sampler_cand *)malloc(n_vocab * sizeof(velri_sampler_cand));
    if (!buf) {
        return VELRI_RC_ERR_NOMEM;
    }
    s->initial_seed = seed;
    s->rng_state = seed;
    s->scratch = buf;
    s->vocab_size = vocab_size;
    return VELRI_RC_OK;
}

void velri_sampler_destroy(velri_sampler *s) {
    if (!s) {
        return;
    }
    free(s->scratch);
    s->scratch = nullptr;
    s->vocab_size = 0U;
}

void velri_sampler_reset(velri_sampler *s) {
    if (!s) {
        return;
    }
    s->rng_state = s->initial_seed;
}

velri_rc velri_sampler_validate_params(const velri_sampling_params *params) {
    if (!params) {
        return VELRI_RC_ERR_INVALID;
    }
    if (!velri_sampling_valid_temperature(params->temperature)) {
        return VELRI_RC_ERR_INVALID;
    }
    if (!velri_sampling_valid_top_p(params->top_p)) {
        return VELRI_RC_ERR_INVALID;
    }
    if (!velri_sampling_valid_probability(params->min_p)) {
        return VELRI_RC_ERR_INVALID;
    }
    return VELRI_RC_OK;
}

/* Independent lane maxima vectorize without relaxing floating-point semantics.
 * A second scan returns the first matching index, including signed-zero ties. */
static uint32_t first_maximum_scalar(const float *logits, uint32_t count) {
    enum { width = 8 };
    float peaks[width];
    for (uint32_t j = 0U; j < width; ++j) peaks[j] = -INFINITY;

    bool valid = true;
    uint32_t i = 0U;
    for (; count - i >= width; i += width) {
        for (uint32_t j = 0U; j < width; ++j) {
            float v = logits[i + j];
            valid &= v < INFINITY;
            if (v > peaks[j]) peaks[j] = v;
        }
    }
    float peak = -INFINITY;
    for (uint32_t j = 0U; j < width; ++j) {
        if (peaks[j] > peak) peak = peaks[j];
    }
    for (; i < count; ++i) {
        float v = logits[i];
        valid &= v < INFINITY;
        if (v > peak) peak = v;
    }
    if (!valid || peak == -INFINITY) return UINT32_MAX;

    i = 0U;
    for (; count - i >= width; i += width) {
        bool found = false;
        for (uint32_t j = 0U; j < width; ++j) found |= logits[i + j] == peak;
        if (found) break;
    }
    while (logits[i] != peak) ++i;
    return i;
}

#if defined(VELRI_SAMPLER_HAS_AVX2_DISPATCH)
/* Single-pass 4x-unrolled AVX2 scan (128 B/iter): preserves exact IEEE-754 validity (rejects any
 * NaN or +INFINITY, or all -INFINITY) and lowest-index tie-breaking including -0.0f/+0.0f. */
__attribute__((target("avx2"))) static uint32_t first_maximum_avx2(const float *logits,
                                                                   uint32_t count) {
    const __m256 vinf = _mm256_set1_ps(INFINITY);
    __m256 vbad = _mm256_setzero_ps();
    float cur_max = -INFINITY;
    __m256 vcur_max = _mm256_set1_ps(cur_max);
    uint32_t best_idx = UINT32_MAX;
    uint32_t i = 0U;

    for (; count - i >= 32U; i += 32U) {
        __m256 v0 = _mm256_loadu_ps(logits + i);
        __m256 v1 = _mm256_loadu_ps(logits + i + 8U);
        __m256 v2 = _mm256_loadu_ps(logits + i + 16U);
        __m256 v3 = _mm256_loadu_ps(logits + i + 24U);

        /* _CMP_NLT_UQ is !(v < +INFINITY), i.e. true iff v is NaN or +INFINITY. */
        __m256 b01 = _mm256_or_ps(_mm256_cmp_ps(v0, vinf, _CMP_NLT_UQ),
                                  _mm256_cmp_ps(v1, vinf, _CMP_NLT_UQ));
        __m256 b23 = _mm256_or_ps(_mm256_cmp_ps(v2, vinf, _CMP_NLT_UQ),
                                  _mm256_cmp_ps(v3, vinf, _CMP_NLT_UQ));
        vbad = _mm256_or_ps(vbad, _mm256_or_ps(b01, b23));

        __m256 m01 = _mm256_max_ps(v0, v1);
        __m256 m23 = _mm256_max_ps(v2, v3);
        __m256 m = _mm256_max_ps(m01, m23);
        /* Strict ordered > skips ties (incl. -0.0f/+0.0f) and -INFINITY; triggers O(ln N) times. */
        if (__builtin_expect(_mm256_movemask_ps(_mm256_cmp_ps(m, vcur_max, _CMP_GT_OQ)) != 0, 0)) {
            for (uint32_t k = 0U; k < 32U; ++k) {
                float v = logits[i + k];
                if (v > cur_max) {
                    cur_max = v;
                    best_idx = i + k;
                }
            }
            vcur_max = _mm256_set1_ps(cur_max);
        }
    }

    if (_mm256_movemask_ps(vbad) != 0) {
        return UINT32_MAX;
    }

    for (; i < count; ++i) {
        float v = logits[i];
        if (!(v < INFINITY)) {
            return UINT32_MAX;
        }
        if (v > cur_max) {
            cur_max = v;
            best_idx = i;
        }
    }
    return best_idx;
}
static void sampler_cpuid(uint32_t leaf, uint32_t subleaf, uint32_t *eax, uint32_t *ebx,
                          uint32_t *ecx, uint32_t *edx) {
    __asm__ __volatile__("cpuid"
                         : "=a"(*eax), "=b"(*ebx), "=c"(*ecx), "=d"(*edx)
                         : "a"(leaf), "c"(subleaf));
}

__attribute__((target("xsave"))) static uint64_t sampler_read_xcr0(void) {
    return (uint64_t)_xgetbv(0);
}

static bool sampler_detect_avx2(void) {
    uint32_t eax = 0U, ebx = 0U, ecx = 0U, edx = 0U;
    sampler_cpuid(0U, 0U, &eax, &ebx, &ecx, &edx);
    if (eax < 7U) {
        return false;
    }
    sampler_cpuid(1U, 0U, &eax, &ebx, &ecx, &edx);
    const bool osxsave = (ecx & (1U << 27)) != 0U;
    const bool avx = (ecx & (1U << 28)) != 0U;
    if (!osxsave || !avx) {
        return false;
    }
    if ((sampler_read_xcr0() & 0x6ULL) != 0x6ULL) {
        return false;
    }
    sampler_cpuid(7U, 0U, &eax, &ebx, &ecx, &edx);
    return (ebx & (1U << 5)) != 0U;
}

static bool sampler_cpu_has_avx2(void) {
    static _Atomic int s_state = 0; /* 0 = uninit, 1 = initing, 2 = ready */
    static bool s_has_avx2 = false;
    if (atomic_load_explicit(&s_state, memory_order_acquire) == 2) {
        return s_has_avx2;
    }
    int expected = 0;
    if (!atomic_compare_exchange_strong_explicit(&s_state, &expected, 1, memory_order_acq_rel,
                                                 memory_order_acquire)) {
        while (atomic_load_explicit(&s_state, memory_order_acquire) != 2) {
            _mm_pause();
        }
        return s_has_avx2;
    }
    s_has_avx2 = sampler_detect_avx2();
    atomic_store_explicit(&s_state, 2, memory_order_release);
    return s_has_avx2;
}
#endif

static inline bool cand_passes_min_p(float v, float max_logit, double inv_t, double min_p,
                                     double min_logit_lo, double min_logit_hi) {
    if (v >= max_logit) return true;
    double vd = (double)v;
    if (vd < min_logit_lo) return false;
    if (vd <= min_logit_hi && exp((vd - (double)max_logit) * inv_t) < min_p) return false;
    return true;
}

#if defined(VELRI_SAMPLER_HAS_AVX2_DISPATCH)
/* Single-pass 4x-unrolled AVX2 top-k selector (128 B/iter): maintains a size-k min-heap directly
 * in `heap[0..k-1]` without materializing all V candidates. Because `i` increases monotonically,
 * ties (`v == heap[0].value`) can never beat `heap[0]` (`i > heap[0].index`), so strict `_CMP_GT_OQ`
 * is 100% bit-exact with `cand_better`. Assumes `first_maximum` already rejected any NaN/+Inf. */
__attribute__((target("avx2"))) static uint32_t collect_topk_avx2(
    const float *logits, uint32_t count, uint32_t k, float max_logit, double inv_t, bool use_min_p,
    double min_p, double min_logit_lo, double min_logit_hi, velri_sampler_cand *heap) {
    uint32_t hn = 0U;
    uint32_t i = 0U;
    for (; i < count && hn < k; ++i) {
        float v = logits[i];
        if (!isfinite(v)) continue;
        if (use_min_p && !cand_passes_min_p(v, max_logit, inv_t, min_p, min_logit_lo, min_logit_hi)) {
            continue;
        }
        heap[hn++] = (velri_sampler_cand){.value = v, .index = i};
    }
    if (hn < k) {
        return hn;
    }
    for (uint32_t j = k / 2U; j > 0U; --j) {
        heap_sift_down_worst(heap, j - 1U, k);
    }

    float thresh = heap[0].value;
    __m256 vthresh = _mm256_set1_ps(thresh);

    for (; count - i >= 32U; i += 32U) {
        __m256 v0 = _mm256_loadu_ps(logits + i);
        __m256 v1 = _mm256_loadu_ps(logits + i + 8U);
        __m256 v2 = _mm256_loadu_ps(logits + i + 16U);
        __m256 v3 = _mm256_loadu_ps(logits + i + 24U);
        __m256 m01 = _mm256_max_ps(v0, v1);
        __m256 m23 = _mm256_max_ps(v2, v3);
        __m256 m = _mm256_max_ps(m01, m23);
        if (__builtin_expect(_mm256_movemask_ps(_mm256_cmp_ps(m, vthresh, _CMP_GT_OQ)) != 0, 0)) {
            for (uint32_t lane = 0U; lane < 32U; ++lane) {
                float v = logits[i + lane];
                if (v > thresh) {
                    if (use_min_p &&
                        !cand_passes_min_p(v, max_logit, inv_t, min_p, min_logit_lo, min_logit_hi)) {
                        continue;
                    }
                    heap[0] = (velri_sampler_cand){.value = v, .index = i + lane};
                    heap_sift_down_worst(heap, 0U, k);
                    thresh = heap[0].value;
                }
            }
            vthresh = _mm256_set1_ps(thresh);
        }
    }

    for (; i < count; ++i) {
        float v = logits[i];
        if (v > thresh) {
            if (use_min_p &&
                !cand_passes_min_p(v, max_logit, inv_t, min_p, min_logit_lo, min_logit_hi)) {
                continue;
            }
            heap[0] = (velri_sampler_cand){.value = v, .index = i};
            heap_sift_down_worst(heap, 0U, k);
            thresh = heap[0].value;
        }
    }
    return k;
}
#endif

static uint32_t collect_topk_scalar(const float *logits, uint32_t count, uint32_t k,
                                    float max_logit, double inv_t, bool use_min_p, double min_p,
                                    double min_logit_lo, double min_logit_hi,
                                    velri_sampler_cand *heap) {
    uint32_t hn = 0U;
    uint32_t i = 0U;
    for (; i < count && hn < k; ++i) {
        float v = logits[i];
        if (!isfinite(v)) continue;
        if (use_min_p && !cand_passes_min_p(v, max_logit, inv_t, min_p, min_logit_lo, min_logit_hi)) {
            continue;
        }
        heap[hn++] = (velri_sampler_cand){.value = v, .index = i};
    }
    if (hn < k) {
        return hn;
    }
    for (uint32_t j = k / 2U; j > 0U; --j) {
        heap_sift_down_worst(heap, j - 1U, k);
    }
    float thresh = heap[0].value;
    for (; i < count; ++i) {
        float v = logits[i];
        if (v > thresh) {
            if (use_min_p &&
                !cand_passes_min_p(v, max_logit, inv_t, min_p, min_logit_lo, min_logit_hi)) {
                continue;
            }
            heap[0] = (velri_sampler_cand){.value = v, .index = i};
            heap_sift_down_worst(heap, 0U, k);
            thresh = heap[0].value;
        }
    }
    return k;
}

static uint32_t first_maximum(const float *logits, uint32_t count) {
#if defined(VELRI_SAMPLER_HAS_AVX2_DISPATCH)
    if (count >= 32U && sampler_cpu_has_avx2()) {
        return first_maximum_avx2(logits, count);
    }
#endif
    return first_maximum_scalar(logits, count);
}

/* exp(-60) ~= 8.7e-27: negligible relative to total_w >= 1.0 even across 262k tokens. */
static const double k_neg_exp_skip = -60.0;

static inline double cand_weight(float value, double max_d, double inv_t) {
    double scaled = ((double)value - max_d) * inv_t;
    return (scaled >= k_neg_exp_skip) ? exp(scaled) : 0.0;
}

static double sum_cand_weights(const velri_sampler_cand *cands, uint32_t count, double max_d,
                               double inv_t) {
    double total = 0.0;
    for (uint32_t i = 0U; i < count; ++i) {
        total += cand_weight(cands[i].value, max_d, inv_t);
    }
    return total;
}

static uint32_t nucleus_cutoff_range(const velri_sampler_cand *cands, uint32_t start, uint32_t end,
                                     double max_d, double inv_t, double cutoff, uint32_t keep,
                                     double *cum, double *kept_w) {
    for (uint32_t i = start; i < end; ++i) {
        double w = cand_weight(cands[i].value, max_d, inv_t);
        if (w <= 0.0 && keep > 0U) break;
        *cum += w;
        *kept_w += w;
        keep = i + 1U;
        if (*cum >= cutoff) break;
    }
    return keep;
}

velri_rc velri_sampler_sample(velri_sampler *s, const float *logits,
                              const velri_sampling_params *params, int32_t *out_token) {
    if (!s || !s->scratch || s->vocab_size == 0U || !logits || !params || !out_token) {
        return VELRI_RC_ERR_INVALID;
    }
    if (s->vocab_size > (uint32_t)INT32_MAX) {
        return VELRI_RC_ERR_OVERFLOW;
    }
    velri_rc vrc = velri_sampler_validate_params(params);
    if (vrc != VELRI_RC_OK) {
        return vrc;
    }

    uint32_t best_idx = first_maximum(logits, s->vocab_size);
    if (best_idx == UINT32_MAX) {
        return VELRI_RC_ERR_EXEC;
    }
    float max_logit = logits[best_idx];

    if (params->reseed) {
        s->rng_state = params->seed;
    }

    /* Fast deterministic greedy path (`temperature == 0.0f`). */
    if (params->temperature == 0.0f) {
        *out_token = (int32_t)best_idx;
        return VELRI_RC_OK;
    }

    /* Pass 2: collect finite candidates and apply exact `min_p` threshold via hoisted log(min_p). */
    double inv_t = 1.0 / (double)params->temperature;
    double min_p = (double)params->min_p;
    bool use_min_p = (min_p > 0.0);
    double min_logit_lo = -INFINITY;
    double min_logit_hi = -INFINITY;
    if (use_min_p) {
        double thresh = (double)max_logit + (double)params->temperature * log(min_p);
        double eps = fabs(thresh) * 1e-12 + 1e-9;
        min_logit_lo = thresh - eps;
        min_logit_hi = thresh + eps;
    }

    double max_d = (double)max_logit;
    double total_w = 0.0;
    uint32_t n = 0U;
    uint32_t keep = 0U;
    bool use_top_p = (params->top_p > 0.0f && params->top_p < 1.0f);
    bool use_top_k = (params->top_k > 0U && params->top_k < s->vocab_size);

    if (use_top_k) {
        /* Single-pass O(V) top-k min-heap (AVX2 32-elem scan skips writing 2 MB to scratch). */
        uint32_t k = params->top_k;
#if defined(VELRI_SAMPLER_HAS_AVX2_DISPATCH)
        if (s->vocab_size >= 32U && sampler_cpu_has_avx2()) {
            n = collect_topk_avx2(logits, s->vocab_size, k, max_logit, inv_t, use_min_p, min_p,
                                  min_logit_lo, min_logit_hi, s->scratch);
        } else
#endif
        {
            n = collect_topk_scalar(logits, s->vocab_size, k, max_logit, inv_t, use_min_p, min_p,
                                    min_logit_lo, min_logit_hi, s->scratch);
        }
        if (n == 0U) {
            *out_token = (int32_t)best_idx;
            return VELRI_RC_OK;
        }
        heapsort_desc(s->scratch, n);
        keep = n;
        total_w = sum_cand_weights(s->scratch, n, max_d, inv_t);
    } else {
        for (uint32_t i = 0U; i < s->vocab_size; ++i) {
            float v = logits[i];
            if (!isfinite(v)) {
                continue;
            }
            if (use_min_p &&
                !cand_passes_min_p(v, max_logit, inv_t, min_p, min_logit_lo, min_logit_hi)) {
                continue;
            }
            s->scratch[n++] = (velri_sampler_cand){.value = v, .index = i};
        }
        if (n == 0U) {
            *out_token = (int32_t)best_idx;
            return VELRI_RC_OK;
        }
        keep = n;
        if (use_top_p) {
            /* Avoid O(V log V) full-vocab sort: partition high-probability candidates first and
             * sort only the head when it already covers `top_p * total_w`. */
            uint32_t high_cnt = 0U;
            if (n > 256U) {
                static const double k_high_scaled = -16.0;
                for (uint32_t i = 0U; i < n; ++i) {
                    double scaled = ((double)s->scratch[i].value - max_d) * inv_t;
                    if (scaled >= k_neg_exp_skip) total_w += exp(scaled);
                    if (scaled >= k_high_scaled) {
                        velri_sampler_cand tmp = s->scratch[high_cnt];
                        s->scratch[high_cnt] = s->scratch[i];
                        s->scratch[i] = tmp;
                        high_cnt++;
                    }
                }
                heapsort_desc(s->scratch, high_cnt);
            } else {
                total_w = sum_cand_weights(s->scratch, n, max_d, inv_t);
                heapsort_desc(s->scratch, n);
                high_cnt = n;
            }
            if (!(total_w > 0.0) || !isfinite(total_w)) {
                *out_token = (int32_t)best_idx;
                return VELRI_RC_OK;
            }

            double cutoff = (double)params->top_p * total_w;
            double cum = 0.0, kept_w = 0.0;
            keep = nucleus_cutoff_range(s->scratch, 0U, high_cnt, max_d, inv_t, cutoff, 0U, &cum,
                                        &kept_w);
            if (cum < cutoff && high_cnt < n) {
                heapsort_desc(s->scratch + high_cnt, n - high_cnt);
                keep = nucleus_cutoff_range(s->scratch, high_cnt, n, max_d, inv_t, cutoff, keep,
                                            &cum, &kept_w);
            }
            total_w = kept_w;
        } else {
            total_w = sum_cand_weights(s->scratch, n, max_d, inv_t);
        }
    }

    if (!(total_w > 0.0) || !isfinite(total_w)) {
        *out_token = (int32_t)best_idx;
        return VELRI_RC_OK;
    }

    /* When both top_k and top_p are active, apply the nucleus cutoff over the sorted top-k prefix. */
    if (use_top_k && use_top_p) {
        double cum = 0.0, kept_w = 0.0;
        keep = nucleus_cutoff_range(s->scratch, 0U, n, max_d, inv_t,
                                    (double)params->top_p * total_w, 0U, &cum, &kept_w);
        total_w = kept_w;
    }

    /* Pass 5: draw uniform sample in [0, total_w); fallback is strictly last nonzero weight. */
    double target = rng_uniform_f64(&s->rng_state) * total_w;
    double acc = 0.0;
    uint32_t chosen = UINT32_MAX;
    uint32_t last_nonzero = 0U;
    for (uint32_t i = 0U; i < keep; ++i) {
        double w = cand_weight(s->scratch[i].value, max_d, inv_t);
        if (w > 0.0) last_nonzero = i;
        acc += w;
        if (acc > target) {
            chosen = i;
            break;
        }
    }
    if (chosen == UINT32_MAX) {
        chosen = last_nonzero;
    }
    *out_token = (int32_t)s->scratch[chosen].index;
    return VELRI_RC_OK;
}
