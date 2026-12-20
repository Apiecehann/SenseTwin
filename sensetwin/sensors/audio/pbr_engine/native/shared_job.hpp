// Transactional descriptor for the CPU shared-force trajectory.
#pragma once
#include "job_layout_internal.h"
#include "shared_work.hpp"

namespace pbr {

inline bool shared_dimensions(const PbrSharedWorkJob &d) {
    return all_true({d.n_modes > 0, d.n_samples > 0, d.n_sources >= 0});
}

inline bool shared_buffers(LayoutBuilder &b, const PbrSharedWorkJob &d,
                           size_t cells) {
    const size_t modes = d.n_modes;
    const size_t sources = d.n_sources;
    size_t inputs = 0, outputs = 0, state = 0;
    if (!all_true({b.cells(cells, sources, inputs),
                   b.cells(5 + sources, d.n_samples, outputs),
                   b.cells(2, modes, state)})) return false;
    return all_true({
        b.mode_inputs(d.modes, d.n_modes, nullptr),
        b.required_input(d.radiation, modes, sizeof(double)),
        b.required_input(d.initial, state, sizeof(double)),
        b.required_input(d.forces, inputs, sizeof(double)),
        b.output(d.prefixes, outputs, false),
        b.output(d.terminal, state, false),
        b.scratch_cells(cells),
        b.scratch_product(modes, sizeof(ForcedMode)),
        b.scratch_product(sources, sizeof(forced_detail::WorkSource)),
    });
}

inline bool shared_layout(LayoutBuilder &b, const PbrJob &job) {
    const auto &d = job.data.shared_work;
    size_t cells = 0;
    if (!shared_dimensions(d)) return false;
    if (!b.cells(d.n_modes, d.n_samples, cells)) return false;
    return shared_buffers(b, d, cells);
}

inline forced_detail::Sources shared_sources(const PbrSharedWorkJob &d,
                                              double *rows) {
    const size_t samples = d.n_samples;
    const size_t cells = samples * d.n_modes;
    forced_detail::Sources sources;
    sources.reserve(d.n_sources);
    for (int i = 0; i < d.n_sources; ++i) {
        sources.push_back({d.forces + cells * i, rows + samples * i});
    }
    return sources;
}

inline forced_detail::ForcedBank shared_bank(const PbrSharedWorkJob &d,
                                             double rate,
                                             double *const *out) {
    const size_t n = d.n_samples;
    forced_detail::ForcedBank bank;
    bank.n_modes = d.n_modes;
    bank.n_samples = d.n_samples;
    bank.sample_rate = rate;
    bank.modes = d.modes;
    bank.radiation = d.radiation;
    bank.initial_q = d.initial;
    bank.initial_v = d.initial + d.n_modes;
    bank.final_q = out[1];
    bank.final_v = out[1] + d.n_modes;
    bank.energy = out[0];
    bank.work = out[0] + n;
    bank.radiated = out[0] + 2 * n;
    bank.nonradiative = out[0] + 3 * n;
    bank.residual = out[0] + 4 * n;
    return bank;
}

inline int execute_shared(const PbrJob &job, double *const *out, size_t) {
    const auto &d = job.data.shared_work;
    auto bank = shared_bank(d, job.sample_rate, out);
    const size_t n = d.n_samples;
    auto sources = shared_sources(d, out[0] + 5 * n);
    const int status = forced_detail::shared_work(bank, sources);
    if (status) return status;
    return finite_array(out[1], 2ULL * d.n_modes) ? 0 : -2;
}

}  // namespace pbr
