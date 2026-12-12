// Checked dispatcher scratch reservation and per-job kernel budgets.
#pragma once

#include <cstddef>
#include <vector>

#include "job_layout.h"

namespace pbr {

struct ScratchPlan {
    size_t output_bytes = 0;
    size_t kernel_bytes = 0;
    size_t per_job_extra = 0;
};

bool make_scratch_plan(const std::vector<JobLayout> &layouts,
                       ScratchPlan &plan);
size_t job_scratch_budget(const JobLayout &layout, const ScratchPlan &plan);

}  // namespace pbr
