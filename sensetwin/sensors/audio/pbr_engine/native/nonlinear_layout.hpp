// Checked bounds for a transactional coupled contact component.
#pragma once
#include "shared_job.hpp"

namespace pbr {

inline bool nonlinear_layout(LayoutBuilder &b, const PbrJob &job) {
    const auto &d = job.data.nonlinear_interval;
    if (!all_true({d.n_modes > 0, d.n_samples > 0, d.n_banks > 0,
                   d.n_links > 0, d.max_depth > 0, d.max_depth <= 12,
                   d.tolerance > 0, d.tolerance <= 1})) return false;
    const size_t m = d.n_modes, n = d.n_samples, p = d.n_links;
    const size_t a = d.n_banks;
    size_t rows, traces, matrix, pickups;
    if (!all_true({b.cells((6 + 2 * p) * n, a, rows),
                   b.cells(p * n, 26, traces),
                   b.cells(p * p, 36, matrix),
                   b.cells(m * p, 6, pickups)})) return false;
    return all_true({
        b.mode_inputs(d.modes, d.n_modes, nullptr),
        b.required_input(d.radiation, m, sizeof(double)),
        b.required_input(d.initial, 2 * m, sizeof(double)),
        b.required_input(d.forces, m * n, sizeof(double)),
        b.required_input(d.sizes, a, sizeof(int32_t)),
        b.required_input(d.pickups, pickups, sizeof(double)),
        b.required_input(d.controls, p * n, 10 * sizeof(double)),
        b.required_input(d.opening, p, 10 * sizeof(double)),
        b.output(d.prefixes, rows, false),
        b.output(d.terminal, 2 * m, false),
        b.output(d.motion, 2 * m * n, false),
        b.output(d.traces, traces, false),
        b.scratch_product(4 * m, sizeof(ForcedMode)),
        b.scratch_product(matrix, 2 * sizeof(double)),
        b.scratch_cells(256 * p + 8 * m + 4 * a),
    });
}

int execute_nonlinear(const PbrJob &, double *const *, size_t);

}  // namespace pbr
