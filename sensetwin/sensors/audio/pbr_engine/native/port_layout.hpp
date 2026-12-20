// Transactional layout for a collection of constant-force banks.
#pragma once
#include "shared_job.hpp"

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
        b.required_input(d.limits, 3 * s, sizeof(double)),
        b.required_input(d.sizes, d.n_banks, sizeof(int32_t)),
        b.output(d.prefixes, prefixes, false),
        b.output(d.terminal, 2 * m, false),
        b.output(d.motion, 2 * cells, false),
        b.output(d.transmission, s, false),
        b.scratch_cells(cells), b.scratch_cells(dense),
        b.scratch_product(m, sizeof(ForcedMode)),
        b.scratch_product(s, sizeof(forced_detail::WorkSource)),
    });
}

int execute_port(const PbrJob &, double *const *, size_t);

}  // namespace pbr
