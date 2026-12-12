// Shared single-mode forced energy math and fixed-width block accumulation.
#pragma once

#include <array>
#include <vector>

#include "energy_blocks.hpp"
#include "forced_bank_internal.hpp"

namespace pbr {
namespace forced_detail {

struct EnergyLedger {
    double initial = 0.0;
    double work = 0.0;
    double radiated = 0.0;
    double nonradiative = 0.0;
};

struct EnergyStep {
    double energy = 0.0;
    double work = 0.0;
    double radiated = 0.0;
    double nonradiative = 0.0;
};

inline void advance_energy_mode(const ForcedBank &bank, ForcedMode &mode,
                                int mode_index, int sample, EnergyStep &step) {
    const double u = bank.forcing[drive_index(bank, mode_index, sample)];
    const double previous_q = mode.q;
    const double speed2 = modal_speed_integral(mode, u);
    forced_step(mode, u);
    step.energy += modal_energy(mode);
    step.work += mode.mass * u * (mode.q - previous_q);
    step.radiated += mode.radiation * speed2;
    step.nonradiative += mode.nonradiative * speed2;
}

inline std::vector<ForcedMode> make_energy_states(const ForcedBank &bank,
                                                  EnergyLedger &ledger) {
    std::vector<ForcedMode> states;
    states.reserve(static_cast<size_t>(bank.n_modes));
    for (int j = 0; j < bank.n_modes; ++j) {
        states.push_back(make_mode(bank, j));
        ledger.initial += modal_energy(states.back());
    }
    return states;
}

inline EnergyStep measure_energy_sample(const ForcedBank &bank,
                                        std::vector<ForcedMode> &states,
                                        int sample) {
    EnergyStep step;
    for (int j = 0; j < bank.n_modes; ++j) {
        advance_energy_mode(bank, states[static_cast<size_t>(j)], j, sample,
                            step);
    }
    return step;
}

inline int make_energy_block_states(const ForcedBank &bank, int block,
                                    std::array<ForcedMode, 8> &states,
                                    double &initial) {
    const int first = block * kModeBlockWidth;
    const int end = std::min(first + kModeBlockWidth, bank.n_modes);
    for (int j = first; j < end; ++j) {
        ForcedMode &mode = states[static_cast<size_t>(j - first)];
        mode = make_mode(bank, j);
        initial += modal_energy(mode);
    }
    return end - first;
}

inline void accumulate_energy_mode(const ForcedBank &bank, ForcedMode &mode,
                                   int mode_index, int sample,
                                   detail::EnergyBlockSlot &slot) {
    EnergyStep step;
    advance_energy_mode(bank, mode, mode_index, sample, step);
    const size_t out = static_cast<size_t>(sample);
    slot.partial[0][out] += step.energy;
    slot.partial[1][out] += step.work;
    slot.partial[2][out] += step.radiated;
    slot.partial[3][out] += step.nonradiative;
}

inline bool render_block_mode(const ForcedBank &bank, ForcedMode &mode,
                              int mode_index, detail::EnergyBlockSlot &slot) {
    for (int i = 0; i < bank.n_samples; ++i) {
        accumulate_energy_mode(bank, mode, mode_index, i, slot);
    }
    if (!slot.finite()) {
        slot.valid = false;
        return false;
    }
    return true;
}

inline void render_energy_block(const ForcedBank &bank, int block,
                                detail::EnergyBlockSlot &slot) {
    const int first = block * kModeBlockWidth;
    std::array<ForcedMode, kModeBlockWidth> states{};
    const int count = make_energy_block_states(bank, block, states,
                                               slot.initial);
    for (int local = 0; local < count; ++local) {
        if (!render_block_mode(bank, states[static_cast<size_t>(local)],
                               first + local, slot)) return;
    }
}

}  // namespace forced_detail
}  // namespace pbr
