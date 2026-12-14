// Shared validation and cache probes for moving-distance execution.
#pragma once

#include <cstddef>
#include <cstdint>

#include "job_abi.h"
#include "moving_distance_reuse.h"

namespace pbr {
namespace moving_detail {

inline bool reused_cell(MovingDistanceReuse *reuse,
                        const PbrMovingDistanceJob &job, size_t index,
                        size_t sample, double sample_rate, double *distance,
                        int32_t *flag) {
    return reuse != nullptr && reuse->hit(
        job, index, sample, sample_rate, *distance, *flag);
}

inline void store_cell(MovingDistanceReuse *reuse,
                       const PbrMovingDistanceJob &job, double emission,
                       double sample_rate, size_t index, double *distances,
                       int32_t *flags) {
    if (reuse == nullptr) return;
    reuse->store(job, emission, sample_rate, distances[index], flags[index]);
}

inline bool same_receiver_row(const PbrMovingDistanceJob &job, size_t sample) {
    for (size_t axis = 0; axis < 3; ++axis) {
        if (job.receivers[sample * 3 + axis] != job.receivers[axis]) {
            return false;
        }
    }
    return true;
}

inline bool fixed_receiver(const PbrMovingDistanceJob &job) {
    for (size_t sample = 1; sample < static_cast<size_t>(job.n_samples);
         ++sample) {
        if (!same_receiver_row(job, sample)) return false;
    }
    return true;
}

}  // namespace moving_detail
}  // namespace pbr
