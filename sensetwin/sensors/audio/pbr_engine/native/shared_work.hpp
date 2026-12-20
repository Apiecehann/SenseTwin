// CPU reference for simultaneous generalized forces on one physical bank.
#pragma once

#include <numeric>
#include "forced_energy_internal.hpp"

namespace pbr::forced_detail {

// Non-overlapping buffers. Forces are mode-major in N, work is a prefix
// in J per sample. Supply zero force throughout elapsed silent intervals.
struct WorkSource {
    const double *force;
    double *work;
};

using Sources = std::vector<WorkSource>;

inline bool valid_sources(const Sources &sources, size_t cells) {
    for (const auto &source : sources) {
        if (!all_true({source.force != nullptr, source.work != nullptr,
                       values_are_finite(source.force, cells)})) return false;
    }
    return true;
}

inline double total_force(const Sources &sources, size_t index) {
    double total = 0.0;
    for (const auto &source : sources) total += source.force[index];
    return total;
}

inline void sum_tracks(const ForcedBank &bank, const Sources &sources,
                       double *tracks) {
    for (int mode = 0; mode < bank.n_modes; ++mode) {
        const double mass = bank.modes[4ULL * mode + 2];
        for (int i = 0; i < bank.n_samples; ++i) {
            const auto index = drive_index(bank, mode, i);
            tracks[index] = total_force(sources, index) / mass;
        }
    }
}

inline void attribute_step(const Sources &sources, size_t index,
                           int sample, double dq) {
    for (const auto &source : sources) {
        source.work[sample] += source.force[index] * dq;
    }
}

inline void shared_sample(const ForcedBank &bank, const Sources &sources,
                          std::vector<ForcedMode> &states, int i,
                          double *motion) {
    EnergyStep step;
    for (int j = 0; j < bank.n_modes; ++j) {
        auto &mode = states[j];
        const double before = mode.q;
        if (motion) {
            const auto k = drive_index(bank, j, i);
            const double u = bank.forcing[k];
            const double w = mode.omega;
            motion[2 * k] = mode.v;
            motion[2 * k + 1] = (u - 2 * mode.gamma * mode.v
                                 - w * w * mode.q) / w;
        }
        advance_energy_mode(bank, mode, j, i, step);
        attribute_step(sources, drive_index(bank, j, i), i, mode.q - before);
    }
    bank.energy[i] = step.energy;
    bank.work[i] = step.work;
    bank.radiated[i] = step.radiated;
    bank.nonradiative[i] = step.nonradiative;
}

inline bool prefix_sources(const Sources &sources, int samples) {
    for (const auto &source : sources) {
        auto *end = source.work + samples;
        std::partial_sum(source.work, end, source.work);
        if (!finite_array(source.work, samples)) return false;
    }
    return true;
}

inline void save_states(const ForcedBank &bank,
                        const std::vector<ForcedMode> &states) {
    for (int j = 0; j < bank.n_modes; ++j) {
        bank.final_q[j] = states[j].q;
        bank.final_v[j] = states[j].v;
    }
}

inline int finish_shared(const ForcedBank &bank, const Sources &sources,
                         double initial) {
    if (!prefix_sources(sources, bank.n_samples)) return -2;
    detail::EnergyPlanes planes(bank.n_samples, {
        bank.energy, bank.work, bank.radiated, bank.nonradiative});
    return detail::finish_energy_render(
        0, planes, bank.residual, initial, 1.0);
}

inline int integrate_shared(const ForcedBank &bank, const Sources &sources,
                            double *motion) {
    EnergyLedger ledger;
    auto states = make_energy_states(bank, ledger);
    for (const auto &source : sources) {
        std::fill_n(source.work, bank.n_samples, 0.0);
    }
    for (int i = 0; i < bank.n_samples; ++i) {
        shared_sample(bank, sources, states, i, motion);
    }
    save_states(bank, states);
    return finish_shared(bank, sources, ledger.initial);
}

inline int run_shared(const ForcedBank &bank, const Sources &sources,
                      double *tracks, double *motion) {
    const int code = validate(bank);
    if (code != 0) return code;
    sum_tracks(bank, sources, tracks);
    if (!finite_array(tracks, static_cast<size_t>(bank.n_samples)
                              * bank.n_modes)) return -2;
    return integrate_shared(bank, sources, motion);
}

// Caller supplies dense energy and final state buffers. Discard outputs
// on failure. The bank's forcing pointer is replaced locally.
inline int shared_work(ForcedBank bank, const Sources &sources,
                       double *motion = nullptr) {
    if (!all_true({bank.n_modes > 0, bank.n_samples > 0,
                   bank.final_q != nullptr, bank.final_v != nullptr,
                   bank.summary == nullptr, bank.modes != nullptr,
                   table_is_addressable(bank)})) return -1;
    const size_t cells = static_cast<size_t>(bank.n_modes) * bank.n_samples;
    if (!valid_sources(sources, cells)) return -2;
    std::vector<double> tracks(cells);
    bank.measure_energy = true;
    bank.forcing = tracks.data();
    return run_shared(bank, sources, tracks.data(), motion);
}

}  // namespace pbr::forced_detail
