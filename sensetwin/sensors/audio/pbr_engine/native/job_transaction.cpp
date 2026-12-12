// Transactional output temporaries and deterministic ordered commit planning.
#include "job_transaction.h"

#include <algorithm>

#include "pbr_common.h"

namespace pbr {
namespace {

CommitRange *find_commit(std::vector<CommitRange> &plan,
                         const OutputRange &output) {
    for (CommitRange &range : plan) {
        if (range.target == output.target
            && range.values.size() == output.count) return &range;
    }
    return nullptr;
}

bool add_commit_values(CommitRange &range, const double *temporary) {
    for (size_t i = 0; i < range.values.size(); ++i) {
        range.values[i] += temporary[i];
    }
    return finite_array(range.values.data(), range.values.size());
}

bool initialize_commit(CommitRange &range, const OutputRange &output,
                       const double *temporary) {
    if (!output.additive) {
        range.values.assign(temporary, temporary + output.count);
        return true;
    }
    range.values.assign(output.target, output.target + output.count);
    if (!finite_array(range.values.data(), range.values.size())) return false;
    return add_commit_values(range, temporary);
}

bool merge_commit(CommitRange &range, const OutputRange &output,
                  const double *temporary) {
    if (!output.additive) {
        range.values.assign(temporary, temporary + output.count);
        return true;
    }
    return add_commit_values(range, temporary);
}

bool plan_output(std::vector<CommitRange> &plan, const OutputRange &output,
                 const double *temporary) {
    if (output.count == 0) return true;
    CommitRange *range = find_commit(plan, output);
    if (range == nullptr) {
        plan.push_back({output.target, {}});
        return initialize_commit(plan.back(), output, temporary);
    }
    return merge_commit(*range, output, temporary);
}

}  // namespace

bool JobTemps::empty_output(size_t index) const {
    return offsets[index] == offsets[index + 1];
}

double *JobTemps::output(size_t index) {
    if (empty_output(index)) return nullptr;
    return cells.data() + offsets[index];
}

const double *JobTemps::output(size_t index) const {
    if (empty_output(index)) return nullptr;
    return cells.data() + offsets[index];
}

bool allocate_job_temps(const JobLayout &layout, JobTemps &temps) {
    temps.offsets.resize(layout.outputs.size() + 1, 0);
    for (size_t i = 0; i < layout.outputs.size(); ++i) {
        temps.offsets[i + 1] = temps.offsets[i] + layout.outputs[i].count;
    }
    temps.cells.resize(layout.output_cells, 0.0);
    return true;
}

bool plan_job_outputs(const JobLayout &layout, const JobTemps &temps,
                      std::vector<CommitRange> &plan, int &failure) {
    for (size_t out = 0; out < layout.outputs.size(); ++out) {
        const OutputRange &output = layout.outputs[out];
        const double *values = temps.output(out);
        if (!plan_output(plan, output, values)) {
            failure = static_cast<int>(out);
            return false;
        }
    }
    return true;
}

bool plan_commit(const std::vector<JobLayout> &layouts,
                 const std::vector<JobTemps> &temps,
                 std::vector<CommitRange> &plan, int &failure) {
    for (size_t job = 0; job < layouts.size(); ++job) {
        if (!plan_job_outputs(layouts[job], temps[job], plan, failure)) {
            failure = static_cast<int>(job);
            return false;
        }
    }
    return true;
}

void publish_commit(const std::vector<CommitRange> &plan) {
    for (const CommitRange &range : plan) {
        std::copy(range.values.begin(), range.values.end(), range.target);
    }
}

}  // namespace pbr
