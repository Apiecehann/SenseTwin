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
