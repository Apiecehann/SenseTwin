// FP64 moving posed-source retarded-distance execution.
#pragma once

#include <cstddef>

#include "job_abi.h"

namespace pbr {

int execute_moving_distance(const PbrMovingDistanceJob &job, double sample_rate,
                            double *distances, int32_t *flags);

}  // namespace pbr
