// Transactional layouts for projected port forces.
#pragma once
#include "shared_job.hpp"
#include "linear_layout.hpp"
#include "nonlinear_layout.hpp"

namespace pbr {

inline bool port_sizes(const PbrPortWorkJob &d) {
    return all_true({d.n_modes > 0, d.n_banks > 0, d.n_samples > 0,
                     d.n_sources >= 0, d.n_sources % 2 == 0});
}

inline bool port_layout(LayoutBuilder &b, const PbrJob &job) {
    const auto &d = job.data.port_work;
    if (!port_sizes(d)) return false;
    const size_t m = d.n_modes, s = d.n_sources, n = d.n_samples;
    size_t rows = 0, prefixes = 0, cells = 0, dense = 0;
    if (!all_true({b.cells(5 + s, d.n_banks, rows),
                   b.cells(m, n, cells)})) return false;
    const bool valid = all_true({b.cells(rows, n, prefixes),
                                 b.cells(cells, s, dense)});
    return all_true({
        valid, b.mode_inputs(d.modes, d.n_modes, nullptr),
        b.required_input(d.radiation, m, sizeof(double)),
        b.required_input(d.initial, 2 * m, sizeof(double)),
        b.required_input(d.forces, s * m, sizeof(double)),
        b.required_input(d.sizes, d.n_banks, sizeof(int32_t)),
        b.output(d.prefixes, prefixes, false),
        b.output(d.terminal, 2 * m, false),
        b.output(d.motion, 2 * cells, false),
        b.scratch_cells(cells), b.scratch_cells(dense),
        b.scratch_product(m, sizeof(ForcedMode)),
        b.scratch_product(s, sizeof(forced_detail::WorkSource)),
    });
}

int execute_port(const PbrJob &, double *const *, size_t);

inline bool interval_layout(LayoutBuilder &b, const PbrJob &job) {
    const auto &d = job.data.port_interval;
    if (!all_true({d.n_modes > 0, d.n_samples > 0, d.n_steps > 0,
                   d.n_steps <= d.n_samples, d.n_sources >= 0,
                   d.n_sources % 2 == 0})) return false;
    const size_t m = d.n_modes, n = d.n_samples, s = d.n_sources;
    size_t cells = 0, dense = 0, rows = 0, states = 0;
    if (!all_true({b.cells(m, n, cells), b.cells(cells, s, dense),
                   b.cells(5 + s, n, rows),
                   b.cells(2 * m, d.n_steps, states)})) return false;
    return all_true({
        b.mode_inputs(d.modes, d.n_modes, nullptr),
        b.required_input(d.radiation, m, sizeof(double)),
        b.required_input(d.initial, 2 * m, sizeof(double)),
        b.required_input(d.forces, dense, sizeof(double)),
        b.required_input(d.lengths, d.n_steps, sizeof(int32_t)),
        b.output(d.prefixes, rows, false),
        b.output(d.terminal, states, false),
        b.output(d.motion, 2 * cells, false),
        b.scratch_cells(cells),
        b.scratch_product(m, sizeof(ForcedMode)),
        b.scratch_product(s, sizeof(forced_detail::WorkSource)),
    });
}

int execute_interval(const PbrJob &, double *const *, size_t);

}  // namespace pbr
