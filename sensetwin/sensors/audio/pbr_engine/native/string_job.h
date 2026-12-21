// One coupled string, one cavity, one radiating port at 48 kHz.
// An all-zero descriptor queries support without a solve.
// Packed doubles: model, opening state and [nut, tip xyz] rows.
// Result: closing state and interval rows in native_string.py order.
#pragma once
#include <stdint.h>

typedef struct PbrStringJob {
    const double *input;
    double *result;
    int32_t inputs, outputs;
    int32_t modes, spans, air, poles, node, samples;
} PbrStringJob;

// STRINGS uses total spans and a one-based flattened interior node.
// After blade parameters pack preload per string, then preload, EA
// and length per span (three arrays). Nut drives and efforts use
// string order. All other sections follow the single-string layout.
typedef struct PbrStringsJob {
    const double *input;
    double *result;
    int32_t inputs, outputs;
    int32_t modes, spans, air, poles, node, samples, strings;
} PbrStringsJob;
