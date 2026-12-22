// Operation registry and staging adapter for synchronous FP64 jobs.
#include "job_numeric.hpp"

#include <map>
#include "job_layout_internal.h"
#include "pbr_common.h"

static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);

namespace pbr {
namespace {

auto &registry() {
    static std::map<int32_t, NumericKernel> kernels;
    return kernels;
}

NumericKernel lookup(int32_t operation) {
    const auto &kernels = registry();
    const auto it = kernels.find(operation);
    return it == kernels.end() ? nullptr : it->second;
}

template<class T>
bool aligned(T *ptr) {
    return reinterpret_cast<uintptr_t>(ptr) % alignof(T) == 0;
}

bool valid(const PbrNumericJob &d) {
    return all_true({
        d.operation > 0, lookup(d.operation) != nullptr,
        d.n_params >= 0, d.n_input >= 0, d.n_output > 0,
        aligned(d.params), aligned(d.input), aligned(d.output),
        aligned(d.error_index),
    });
}

int result_status(const PbrNumericJob &d) {
    return finite_array(d.output, d.n_output) ? 0 : -2;
}

}  // namespace

NumericRegistration::NumericRegistration(int32_t op, NumericKernel kernel) {
    auto entry = registry().emplace(op, kernel);
    if (!entry.second) entry.first->second = nullptr;
}

bool numeric_layout(LayoutBuilder &b, const PbrJob &job) {
    const auto &d = job.data.numeric;
    if (!valid(d)) return false;
    b.layout.diagnostic = d.error_index;
    return all_true({
        b.required_input(d.params, d.n_params, sizeof(double)),
        b.required_input(d.input, d.n_input, sizeof(double)),
        b.output(d.output, d.n_output, false),
    });
}

int execute_numeric(const PbrJob &job, double *const *out, size_t) {
    auto d = job.data.numeric;
    d.output = out[0];
    if (d.error_index) *d.error_index = -1;
    const int status = lookup(d.operation)(d, d.output);
    if (status) return status;
    return result_status(d);
}

}  // namespace pbr
