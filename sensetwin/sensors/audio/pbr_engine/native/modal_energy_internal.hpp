// Shared validation and single-mode stepping for continuous modal energy.
#pragma once

#include <array>
#include <complex>
#include <limits>
#include <vector>

#include "energy_blocks.hpp"
#include "modal_energy.h"

namespace pbr {
namespace modal_detail {

struct ModalEnergyBank {
    const double *modes = nullptr;
    const double *quad = nullptr;
    const double *radiation = nullptr;
    const double *drive = nullptr;
    double *energy = nullptr;
    double *work = nullptr;
    double *radiated = nullptr;
    double *nonradiative = nullptr;
    double *residual = nullptr;
    int n_modes = 0;
    int n_samples = 0;
    double sample_rate = 0.0;
};

struct ModeState {
    std::complex<double> pole{0.0, 0.0};
    std::complex<double> state{0.0, 0.0};
    double omega = 0.0;
    double mass = 0.0;
    double damping_ratio = 0.0;
    double radiation = 0.0;
    double nonradiative = 0.0;
};

struct ModeStep {
    double energy = 0.0;
    double input_work = 0.0;
    double radiated = 0.0;
    double nonradiative = 0.0;
};

inline bool required_buffer(const double *values, int count) {
    return count == 0 || values != nullptr;
}

inline bool table_is_addressable(const ModalEnergyBank &bank) {
    if (bank.n_modes == 0) return true;
    const auto modes = static_cast<size_t>(bank.n_modes);
    const auto samples = static_cast<size_t>(bank.n_samples);
    return samples <= std::numeric_limits<size_t>::max() / modes;
}

inline bool buffers_are_addressable(const ModalEnergyBank &bank) {
    return all_true({
        bank.n_samples > 0, bank.n_modes >= 0,
        std::isfinite(bank.sample_rate), bank.sample_rate > 0.0,
        bank.sample_rate <= 1.0e7, table_is_addressable(bank),
        bank.energy != nullptr, bank.work != nullptr,
        bank.radiated != nullptr, bank.nonradiative != nullptr,
        bank.residual != nullptr, required_buffer(bank.modes, bank.n_modes),
        required_buffer(bank.radiation, bank.n_modes),
        required_buffer(bank.drive, bank.n_modes),
    });
}

inline bool values_are_finite(const double *values, size_t count) {
    return values == nullptr || finite_array(values, count);
}

inline double mode_value(const double *values, int mode) {
    return values ? values[mode] : 0.0;
}

inline bool mode_tables_are_finite(const ModalEnergyBank &bank) {
    const size_t modes = static_cast<size_t>(bank.n_modes);
    bool finite = values_are_finite(bank.radiation, modes);
    for (int j = 0; j < bank.n_modes; ++j) {
        const double *row = bank.modes + 4 * static_cast<size_t>(j);
        finite = finite && finite_values({
            row[0], row[1], row[2], row[3], mode_value(bank.quad, j),
        });
    }
    return finite;
}

inline bool inputs_are_finite(const ModalEnergyBank &bank) {
    const size_t cells = static_cast<size_t>(bank.n_modes)
        * static_cast<size_t>(bank.n_samples);
    return mode_tables_are_finite(bank)
        && values_are_finite(bank.drive, cells);
}

inline bool modes_are_valid(const ModalEnergyBank &bank) {
    for (int j = 0; j < bank.n_modes; ++j) {
        const double *row = bank.modes + 4 * static_cast<size_t>(j);
        const double omega = 2.0 * pi * row[0];
        const double gamma = ln1000() / row[1];
        const double resistance = 2.0 * row[2] * gamma;
        if (!all_true({
                row[0] > 0.0, row[0] < 0.5 * bank.sample_rate,
                row[1] > 0.0, row[2] > 0.0, std::isfinite(omega),
                std::isfinite(gamma), std::isfinite(resistance),
                bank.radiation[j] >= 0.0,
                bank.radiation[j] <= resistance,
            })) return false;
    }
    return true;
}

inline int content_error(const ModalEnergyBank &bank) {
    if (!inputs_are_finite(bank)) return -2;
    return modes_are_valid(bank) ? 0 : -2;
}

inline int validate(const ModalEnergyBank &bank) {
    if (!buffers_are_addressable(bank)) return -1;
    return content_error(bank);
}

inline ModeState make_mode_state(const ModalEnergyBank &bank, int mode) {
    const double *row = bank.modes + 4 * static_cast<size_t>(mode);
    ModeState result;
    result.omega = 2.0 * pi * row[0];
    const double gamma = ln1000() / row[1];
    const double angle = result.omega / bank.sample_rate;
    const double radius = std::exp(-gamma / bank.sample_rate);
    result.pole = {radius * std::cos(angle), radius * std::sin(angle)};
    result.mass = row[2];
    result.damping_ratio = gamma / result.omega;
    result.radiation = bank.radiation[mode];
    result.nonradiative = 2.0 * result.mass * gamma - result.radiation;
    return result;
}

inline double mode_velocity(const ModeState &mode) {
    return mode.state.real() - mode.damping_ratio * mode.state.imag();
}

inline ModeStep advance_mode(ModeState &mode, double drive) {
    const double previous_velocity = mode_velocity(mode);
    mode.state = mode.pole * mode.state + drive;
    const double displacement = mode.state.imag();
    const double velocity = mode_velocity(mode);
    const double speed_squared = velocity * velocity;
    ModeStep step;
    step.input_work = mode.mass * drive
        * 0.5 * (previous_velocity + velocity);
    step.energy = 0.5 * mode.mass
        * (speed_squared + displacement * displacement);
    step.radiated = mode.radiation * speed_squared;
    step.nonradiative = mode.nonradiative * speed_squared;
    return step;
}

inline void accumulate_mode(const ModalEnergyBank &bank, ModeState &state,
                            int mode, int sample,
                            detail::EnergyBlockSlot &slot) {
    const size_t index = static_cast<size_t>(mode)
        * static_cast<size_t>(bank.n_samples) + static_cast<size_t>(sample);
    const ModeStep step = advance_mode(state, bank.drive[index]);
    const size_t out = static_cast<size_t>(sample);
    slot.partial[0][out] += step.energy;
    slot.partial[1][out] += step.input_work;
    slot.partial[2][out] += step.radiated;
    slot.partial[3][out] += step.nonradiative;
}

inline void make_block_states(const ModalEnergyBank &bank, int first, int end,
                              std::array<ModeState, kModeBlockWidth> &states) {
    for (int j = first; j < end; ++j) {
        states[static_cast<size_t>(j - first)] = make_mode_state(bank, j);
    }
}

inline bool render_block_mode(const ModalEnergyBank &bank, ModeState &state,
                              int mode, detail::EnergyBlockSlot &slot) {
    for (int i = 0; i < bank.n_samples; ++i) {
        accumulate_mode(bank, state, mode, i, slot);
    }
    if (!slot.finite()) {
        slot.valid = false;
        return false;
    }
    return true;
}

inline void render_block(const ModalEnergyBank &bank, int block,
                         detail::EnergyBlockSlot &slot) {
    const int first = block * kModeBlockWidth;
    const int end = std::min(first + kModeBlockWidth, bank.n_modes);
    std::array<ModeState, kModeBlockWidth> states{};
    make_block_states(bank, first, end, states);
    for (int j = first; j < end; ++j) {
        if (!render_block_mode(bank, states[static_cast<size_t>(j - first)],
                               j, slot)) return;
    }
}

}  // namespace modal_detail
}  // namespace pbr
