// Per-job temporary storage and ordered, all-or-nothing publication planning.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "job_layout.h"

namespace pbr {

struct JobTemps {
    std::vector<double> cells;
    std::vector<size_t> offsets;
    double *output(size_t index);
    const double *output(size_t index) const;
    int32_t *output_i32(size_t index);
    const int32_t *output_i32(size_t index) const;
    bool empty_output(size_t index) const;
};

bool allocate_job_temps(const JobLayout &layout, JobTemps &temps);

struct CommitRange {
    void *target = nullptr;
    size_t element_size = sizeof(double);
    bool additive = false;
    std::vector<uint8_t> values;
};

bool plan_commit(const std::vector<JobLayout> &layouts,
                 const std::vector<JobTemps> &temps,
                 std::vector<CommitRange> &plan, int &failure);
void publish_commit(const std::vector<CommitRange> &plan);

}  // namespace pbr
