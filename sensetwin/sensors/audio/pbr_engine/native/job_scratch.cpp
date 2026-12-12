// Output staging and minimal kernel scratch are reserved before any worker.
#include "job_scratch.h"

#include <limits>

#include "pbr_parallel.h"

namespace pbr {
namespace {

bool add_checked(size_t &total, size_t bytes) {
    if (bytes > std::numeric_limits<size_t>::max() - total) return false;
    total += bytes;
    return true;
}

bool staged_output_bytes(const JobLayout &layout, size_t &staged) {
    if (layout.output_cells
        > std::numeric_limits<size_t>::max() / sizeof(double)) return false;
    staged = layout.output_cells * sizeof(double);
    return true;
}

bool reserve_staged_output(ScratchPlan &plan, size_t staged) {
    return add_checked(plan.output_bytes, staged)
        && add_checked(plan.output_bytes, staged);
}

bool reserve_layout_scratch(const JobLayout &layout, ScratchPlan &plan) {
    size_t staged = 0;
    if (!staged_output_bytes(layout, staged)) return false;
    return reserve_staged_output(plan, staged)
        && add_checked(plan.kernel_bytes, layout.scratch_bytes);
}

}  // namespace

bool make_scratch_plan(const std::vector<JobLayout> &layouts,
                       ScratchPlan &plan) {
    for (const JobLayout &layout : layouts) {
        if (!reserve_layout_scratch(layout, plan)) return false;
    }
    const size_t total = plan.output_bytes + plan.kernel_bytes;
    if (total > scratch_limit_bytes()) return false;
    plan.per_job_extra = (scratch_limit_bytes() - total) / layouts.size();
    return true;
}

size_t job_scratch_budget(const JobLayout &layout, const ScratchPlan &plan) {
    return layout.scratch_bytes + plan.per_job_extra;
}

}  // namespace pbr
