// Input/output alias validation for transactional native job batches.
#include "job_layout.h"

#include <cstdint>

namespace pbr {
namespace {

bool overlaps(const ByteRange &a, const ByteRange &b) {
    return a.begin < b.end && b.begin < a.end;
}

bool same_range(const ByteRange &a, const ByteRange &b) {
    return a.begin == b.begin && a.end == b.end;
}

ByteRange output_range(const OutputRange &output) {
    const uintptr_t begin = reinterpret_cast<uintptr_t>(output.target);
    const size_t bytes = output.count * output.element_size;
    return {begin, begin + bytes};
}

bool output_clear_of_inputs(const ByteRange &range,
                            const std::vector<JobLayout> &layouts) {
    for (const JobLayout &layout : layouts) {
        for (const ByteRange &input : layout.inputs) {
            if (overlaps(range, input)) return false;
        }
    }
    return true;
}

bool output_pair_is_clear(const ByteRange &range, const OutputRange &current,
                          const OutputRange &other, bool same_job) {
    const ByteRange other_range = output_range(other);
    if (!overlaps(range, other_range)) return true;
    return !same_job && same_range(range, other_range)
        && current.element_size == other.element_size
        && current.additive == other.additive;
}

bool output_at_is_clear(const ByteRange &range, const OutputRange &current,
                        const OutputRange &other, bool same_job,
                        bool same_output) {
    if (same_output) return true;
    return output_pair_is_clear(range, current, other, same_job);
}

bool same_output_location(size_t job, size_t out,
                          size_t current_job, size_t current_output) {
    return job == current_job && out == current_output;
}

bool single_layout_outputs_are_clear(
    const ByteRange &range, const OutputRange &current,
    const JobLayout &layout, size_t job,
    size_t current_job, size_t current_output) {
    for (size_t out = 0; out < layout.outputs.size(); ++out) {
        const bool same_output = same_output_location(
            job, out, current_job, current_output);
        if (!output_at_is_clear(range, current, layout.outputs[out],
                                job == current_job, same_output)) return false;
    }
    return true;
}

bool output_clear_of_outputs(const ByteRange &range,
                             const OutputRange &current,
                             const std::vector<JobLayout> &layouts,
                             size_t current_job, size_t current_output) {
    for (size_t job = 0; job < layouts.size(); ++job) {
        if (!single_layout_outputs_are_clear(range, current, layouts[job],
                                             job, current_job,
                                             current_output)) {
            return false;
        }
    }
    return true;
}

bool output_is_clear(const OutputRange &output,
                     const std::vector<JobLayout> &layouts,
                     size_t current_job, size_t current_output) {
    if (output.count == 0) return true;
    const ByteRange range = output_range(output);
    return output_clear_of_inputs(range, layouts)
        && output_clear_of_outputs(range, output, layouts, current_job,
                                   current_output);
}

bool layout_is_clear(const JobLayout &layout,
                     const std::vector<JobLayout> &layouts, size_t job) {
    for (size_t out = 0; out < layout.outputs.size(); ++out) {
        if (!output_is_clear(layout.outputs[out], layouts, job, out)) {
            return false;
        }
    }
    return true;
}

}  // namespace

bool layouts_are_compatible(const std::vector<JobLayout> &layouts) {
    for (size_t job = 0; job < layouts.size(); ++job) {
        if (!layout_is_clear(layouts[job], layouts, job)) return false;
    }
    return true;
}

}  // namespace pbr
