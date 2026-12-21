// One independent measured point per row. Offsets (n_rows + 1) partition
// the output into unit-mean weights. Shape seeds have two columns per row.
#pragma once
#include <stdint.h>

typedef struct PbrReconstructionJob {
    const double *rows;
    const int32_t *offsets;
    const int32_t *seeds;
    double *weights;
    int32_t n_rows;
    int32_t n_samples;
} PbrReconstructionJob;
