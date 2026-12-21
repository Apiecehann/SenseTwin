// One shared bank. Dense FP64 forces in N by source, mode, then sample.
// State rows are q and v. Prefix rows in J are storage, total input,
// radiation, loss, residual, then signed work for each source in order.
#pragma once
#include <stdint.h>

typedef struct PbrSharedWorkJob {
    const double *modes;
    const double *radiation;
    const double *initial;
    const double *forces;
    double *prefixes;
    double *terminal;
    int32_t n_modes;
    int32_t n_samples;
    int32_t n_sources;
} PbrSharedWorkJob;

typedef struct PbrPortWorkJob {
    const double *modes;
    const double *radiation;
    const double *initial;
    const double *forces;
    double *prefixes;
    double *terminal;
    double *motion;
    const int32_t *sizes;
    int32_t n_modes;
    int32_t n_samples;
    int32_t n_banks;
    int32_t n_sources;
} PbrPortWorkJob;

// One bank in time order. Concatenate each step's [source, mode, sample]
// forces, [row, sample] prefixes and [mode, sample, 2] opening motion.
// Each terminal [q, v] becomes the next step's initial state.
typedef struct PbrPortIntervalJob {
    const double *modes;
    const double *radiation;
    const double *initial;
    const double *forces;
    double *prefixes;
    double *terminal;
    double *motion;
    const int32_t *lengths;
    int32_t n_modes;
    int32_t n_samples;
    int32_t n_steps;
    int32_t n_sources;
} PbrPortIntervalJob;
