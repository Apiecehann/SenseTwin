// Transactional output temporaries and deterministic ordered commit planning.
#include "job_transaction.h"

#include <algorithm>
#include <cstring>

#include "pbr_common.h"

namespace pbr {
namespace {

bool same_commit_output(const CommitRange &range, const OutputRange &output) {
    return range.element_size == output.element_size
        && range.values.size() / range.element_size == output.count
        && range.additive == output.additive;
}

CommitRange *find_commit(std::vector<CommitRange> &plan,
                         const OutputRange &output, bool &compatible) {
    compatible = true;
    for (CommitRange &range : plan) {
        if (range.target != output.target) continue;
        if (!same_commit_output(range, output)) {
            compatible = false;
            return nullptr;
        }
        return &range;
    }
    return nullptr;
}

const uint8_t *temporary_bytes(const JobTemps &temps, size_t index) {
    return reinterpret_cast<const uint8_t *>(temps.output(index));
}

bool add_doubles(CommitRange &range, const uint8_t *temporary,
                 bool initialize) {
    auto *target = static_cast<const double *>(range.target);
    auto *values = reinterpret_cast<double *>(range.values.data());
    const auto *incoming = reinterpret_cast<const double *>(temporary);
    const size_t count = range.values.size() / sizeof(double);
    for (size_t i = 0; i < count; ++i) {
        values[i] = initialize ? target[i] + incoming[i]
                               : values[i] + incoming[i];
    }
    return finite_array(values, count);
}

bool merge_values(CommitRange &range, const OutputRange &output,
                  const uint8_t *temporary) {
    const size_t bytes = output.count * output.element_size;
    if (!output.additive) {
        std::memcpy(range.values.data(), temporary, bytes);
        return true;
    }
    if (output.element_size == sizeof(double)) {
        return add_doubles(range, temporary, false);
    }
    return false;
}

bool initialize_commit(CommitRange &range, const OutputRange &output,
                       const uint8_t *temporary) {
    range.values.assign(temporary,
                        temporary + output.count * output.element_size);
    if (!output.additive) return true;
    return add_doubles(range, temporary, true);
}

bool plan_output(std::vector<CommitRange> &plan, const OutputRange &output,
                 const JobTemps &temps, size_t index) {
    if (output.count == 0) return true;
    const uint8_t *temporary = temporary_bytes(temps, index);
    bool compatible = true;
    CommitRange *range = find_commit(plan, output, compatible);
    if (!compatible) return false;
    if (range == nullptr) {
        plan.push_back({output.target, output.element_size,
                        output.additive, {}});
        return initialize_commit(plan.back(), output, temporary);
    }
    return merge_values(*range, output, temporary);
}

}  // namespace

bool JobTemps::empty_output(size_t index) const {
    return offsets[index] == offsets[index + 1];
}

double *JobTemps::output(size_t index) {
    if (empty_output(index)) return nullptr;
    return reinterpret_cast<double *>(
        reinterpret_cast<uint8_t *>(cells.data()) + offsets[index]);
}

const double *JobTemps::output(size_t index) const {
    if (empty_output(index)) return nullptr;
    return reinterpret_cast<const double *>(
        reinterpret_cast<const uint8_t *>(cells.data()) + offsets[index]);
}

int32_t *JobTemps::output_i32(size_t index) {
    return reinterpret_cast<int32_t *>(output(index));
}

const int32_t *JobTemps::output_i32(size_t index) const {
    return reinterpret_cast<const int32_t *>(output(index));
}

bool allocate_job_temps(const JobLayout &layout, JobTemps &temps) {
    temps.offsets.resize(layout.outputs.size() + 1, 0);
    for (size_t i = 0; i < layout.outputs.size(); ++i) {
        const size_t bytes = layout.outputs[i].count
            * layout.outputs[i].element_size;
        temps.offsets[i + 1] = temps.offsets[i] + bytes;
    }
    const size_t doubles = (layout.output_bytes + sizeof(double) - 1)
        / sizeof(double);
    temps.cells.assign(doubles, 0.0);
    return true;
}

bool plan_job_outputs(const JobLayout &layout, const JobTemps &temps,
                      std::vector<CommitRange> &plan, int &failure) {
    for (size_t out = 0; out < layout.outputs.size(); ++out) {
        if (!plan_output(plan, layout.outputs[out], temps, out)) {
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
        std::memcpy(range.target, range.values.data(), range.values.size());
    }
}

}  // namespace pbr
