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

// One connected component. Concatenate banks' modes, then pack initial
// [q,v], external forces [source,mode,sample], motion [mode,sample,2],
// terminal [step,2,mode] and prefixes [bank,5+sources+links,sample].
// Per step and link supply [carry, active samples, k, c, J...]. Opening
// extension in m is by link. Traces [link,2,sample] give force and dx.
typedef struct PbrLinearIntervalJob {
    const double *modes;
    const double *radiation;
    const double *initial;
    const double *forces;
    const int32_t *lengths;
    const int32_t *sizes;
    const double *links;
    const double *opening;
    double *prefixes;
    double *terminal;
    double *motion;
    double *traces;
    int32_t n_modes;
    int32_t n_samples;
    int32_t n_steps;
    int32_t n_sources;
    int32_t n_banks;
    int32_t n_links;
} PbrLinearIntervalJob;

// Fixed pickups [link,6,mode] and other forces [mode,sample].
// Controls [link,sample,10] = k, kt, mu, baseline, surface dx[6].
// Opening [link,10] = deformation[6], previous k, kt, baseline, slip.
// Prefixes [bank,6+2*links,sample] and traces [link,sample,26].
typedef struct PbrNonlinearIntervalJob {
    const double *modes;
    const double *radiation;
    const double *initial;
    const double *forces;
    const int32_t *sizes;
    const double *pickups;
    const double *controls;
    const double *opening;
    double *prefixes;
    double *terminal;
    double *motion;
    double *traces;
    int32_t n_modes;
    int32_t n_samples;
    int32_t n_banks;
    int32_t n_links;
    int32_t max_depth;
    double tolerance;
} PbrNonlinearIntervalJob;
