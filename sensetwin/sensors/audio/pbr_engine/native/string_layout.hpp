#pragma once
#include "job_layout_internal.h"
#include "pbr_common.h"

namespace pbr {

constexpr int max_dof = 96;
constexpr int max_air = 256;
constexpr int max_poles = 512;

inline bool string_limits(const PbrStringJob &d) {
    return all_true({
        d.modes > 0, d.modes <= max_dof,
        d.spans >= 2, d.spans <= max_dof / 3 + 1,
        d.air > 0, d.air <= max_air,
        d.poles > 0, d.poles <= max_poles,
        d.node > 0, d.node < d.spans, d.samples > 0,
    });
}

inline bool string_sizes(const PbrStringJob &d) {
    const int64_t n = d.modes + 3 * (d.spans - 1);
    const auto size = n + 1;
    const auto model = 10 + size * (size + 3 * d.spans)
        + 2 * n * n + 3 * n + (2LL + d.modes) * d.air
        + d.modes + 5 * d.poles;
    const auto state = size + n + 4 + 2 * (d.air + d.poles);
    return all_true({
        n <= max_dof,
        d.inputs == model + state + 4LL * d.samples,
        d.outputs == state + (11LL + d.modes) * d.samples,
    });
}

inline bool string_probe(const PbrStringJob &d) {
    return all_true({
        !d.input, !d.result, !d.inputs, !d.outputs, !d.modes,
        !d.spans, !d.air, !d.poles, !d.node, !d.samples,
    });
}

inline bool string_buffers(LayoutBuilder &b, const PbrStringJob &d) {
    if (!string_limits(d)) return false;
    if (!string_sizes(d)) return false;
    return all_true({
        b.required_input(d.input, d.inputs, sizeof(double)),
        b.output(d.result, d.outputs, false),
        b.scratch_bytes(65536),
    });
}

inline bool string_layout(LayoutBuilder &b, const PbrJob &job) {
    if (job.sample_rate != 48000) return false;
    const auto &d = job.data.string;
    if (string_probe(d)) return true;
    return string_buffers(b, d);
}

int execute_string(const PbrJob &, double *const *, size_t);

}  // namespace pbr
