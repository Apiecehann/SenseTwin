#pragma once
#include "job_layout_internal.h"
#include "pbr_common.h"

namespace pbr {

constexpr int string_scratch = 131072;
constexpr int max_dof = 96;
constexpr int max_strings = max_dof / 3;
constexpr int max_spans = 2 * max_strings;
constexpr int max_air = 256;
constexpr int max_poles = 512;

inline PbrStringsJob strings_job(const PbrJob &job) {
    if (job.kind == PBR_JOB_STRINGS) return job.data.strings;
    const auto &d = job.data.string;
    return {d.input, d.result, d.inputs, d.outputs, d.modes, d.spans,
            d.air, d.poles, d.node, d.samples, 1};
}

inline bool string_limits(const PbrStringsJob &d) {
    return all_true({
        d.modes > 0, d.modes <= max_dof,
        d.spans >= 2, d.spans <= max_spans,
        d.strings > 0, d.strings <= d.spans / 2,
        d.air > 0, d.air <= max_air,
        d.poles > 0, d.poles <= max_poles,
        d.node > 0, d.node <= int64_t(d.spans) - d.strings, d.samples > 0,
    });
}

inline bool string_sizes(const PbrStringsJob &d) {
    const int64_t n = d.modes + 3 * (d.spans - d.strings);
    const auto size = n + d.strings;
    const int wire = d.strings == 1 ? 3 : d.strings + 3 * d.spans;
    const auto model = 7 + wire + size * (size + 3 * d.spans)
        + 2 * n * n + 3 * n + (2LL + d.modes) * d.air
        + d.modes + 5 * d.poles;
    const auto state = size + n + 4 + 2 * (d.air + d.poles);
    return all_true({
        n <= max_dof,
        d.inputs == model + state + (3LL + d.strings) * d.samples,
        d.outputs == state + (10LL + d.strings + d.modes) * d.samples,
    });
}

inline bool string_probe(const PbrStringsJob &d) {
    return all_true({
        !d.input, !d.result, !d.inputs, !d.outputs, !d.modes,
        !d.spans, !d.air, !d.poles, !d.node, !d.samples,
    });
}

inline bool string_buffers(LayoutBuilder &b, const PbrStringsJob &d) {
    if (!string_limits(d)) return false;
    if (!string_sizes(d)) return false;
    return all_true({
        b.required_input(d.input, d.inputs, sizeof(double)),
        b.output(d.result, d.outputs, false),
        b.scratch_bytes(string_scratch),
    });
}

inline bool string_layout(LayoutBuilder &b, const PbrJob &job) {
    const auto d = strings_job(job);
    const bool single = job.kind == PBR_JOB_STRING;
    if (string_probe(d))
        return all_true({job.sample_rate == 48000, d.strings == int(single)});
    if (!all_true({job.sample_rate == 48000, single == (d.strings == 1)}))
        return false;
    return string_buffers(b, d);
}

int execute_string(const PbrJob &, double *const *, size_t);

}  // namespace pbr
