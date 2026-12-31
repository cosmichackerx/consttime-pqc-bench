#ifndef DUDECT_HARNESS_H
#define DUDECT_HARNESS_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <x86intrin.h>
static inline uint64_t ct_now_cycles(void) {
    unsigned int aux = 0;
    return __rdtscp(&aux);
}
#else
static inline uint64_t ct_now_cycles(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}
#endif

/* Online Welford variance accumulator for Welch's t-test (dudect style). */
typedef struct {
    double mean[2];
    double m2[2];
    double n[2];
} ct_ttest_t;

static inline void ct_ttest_init(ct_ttest_t *ctx) {
    ctx->mean[0] = ctx->mean[1] = 0.0;
    ctx->m2[0]   = ctx->m2[1]   = 0.0;
    ctx->n[0]    = ctx->n[1]    = 0.0;
}

static inline void ct_ttest_push(ct_ttest_t *ctx, int cls, double x) {
    ctx->n[cls] += 1.0;
    double delta = x - ctx->mean[cls];
    ctx->mean[cls] += delta / ctx->n[cls];
    double delta2 = x - ctx->mean[cls];
    ctx->m2[cls] += delta * delta2;
}

static inline double ct_ttest_compute(const ct_ttest_t *ctx) {
    if (ctx->n[0] < 2.0 || ctx->n[1] < 2.0) return 0.0;
    double v0 = ctx->m2[0] / (ctx->n[0] - 1.0);
    double v1 = ctx->m2[1] / (ctx->n[1] - 1.0);
    double denom = sqrt(v0 / ctx->n[0] + v1 / ctx->n[1]);
    if (denom <= 0.0) return 0.0;
    return (ctx->mean[0] - ctx->mean[1]) / denom;
}

/* |t| > 4.5 rejects constant-time null hypothesis at p < ~1e-5 (standard dudect bar). */
static inline int ct_is_leaky(double t_val) {
    return fabs(t_val) > 4.5;
}

#endif /* DUDECT_HARNESS_H */
