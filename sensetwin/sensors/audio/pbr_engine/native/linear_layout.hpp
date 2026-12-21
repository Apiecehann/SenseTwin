// Preflight storage for a whole coupled observation.
#pragma once
#include "shared_job.hpp"

namespace pbr {

inline bool linear_dimensions(const PbrLinearIntervalJob &d) {
    return all_true({d.n_modes > 0, d.n_samples > 0, d.n_steps > 0,
                     d.n_steps <= d.n_samples, d.n_sources >= 0,
                     d.n_sources % 2 == 0, d.n_banks > 0,
                     d.n_links > 0});
}

inline bool linear_layout(LayoutBuilder &b, const PbrJob &job) {
    const auto &d = job.data.linear_interval;
    if (!linear_dimensions(d)) return false;
    const size_t m = d.n_modes, n = d.n_samples, s = d.n_sources;
    const size_t p = d.n_links, t = d.n_steps, a = d.n_banks;
    size_t dense = 0, links = 0, rows = 0;
    if (!all_true({b.cells(m * n, s, dense),
                   b.cells((4 + m) * p, t, links),
                   b.cells((5 + s + p) * n, a, rows)})) return false;
    return all_true({
        b.mode_inputs(d.modes, d.n_modes, nullptr),
        b.required_input(d.radiation, m, sizeof(double)),
        b.required_input(d.initial, 2 * m, sizeof(double)),
        b.required_input(d.forces, dense, sizeof(double)),
        b.required_input(d.lengths, t, sizeof(int32_t)),
        b.required_input(d.sizes, a, sizeof(int32_t)),
        b.required_input(d.links, links, sizeof(double)),
        b.required_input(d.opening, p, sizeof(double)),
        b.output(d.prefixes, rows, false),
        b.output(d.terminal, 2 * m * t, false),
        b.output(d.motion, 2 * m * n, false),
        b.output(d.traces, 2 * p * n, false),
        b.scratch_product(m, sizeof(ForcedMode)),
        b.scratch_cells(3 * m + 3 * p + p * p + a),
    });
}

int execute_linear(const PbrJob &, double *const *, size_t);

}  // namespace pbr
