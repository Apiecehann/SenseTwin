// Shared validation and state construction for forced native modal banks.
#pragma once

#include "forced_bank.h"
#include "forced_speed.hpp"

#include <limits>
#include <vector>

namespace pbr {
namespace forced_detail {

struct ForcedBank {
    const double *modes = nullptr;
    const double *quad = nullptr;
    const double *initial_q = nullptr;
    const double *initial_v = nullptr;
    const double *listener_real = nullptr;
    const double *listener_imag = nullptr;
    const double *forcing = nullptr;
    const double *radiation = nullptr;
    const double *allowance = nullptr;
    double *audio = nullptr;
    double *energy = nullptr;
    double *work = nullptr;
    double *radiated = nullptr;
    double *nonradiative = nullptr;
    double *residual = nullptr;
    double *summary = nullptr;
    const int *checkpoints = nullptr;
    double *checkpoint_work = nullptr;
    int n_checkpoints = 0;
    int n_modes = 0;
    int n_samples = 0;
    int listener_stride = 0;
    double sample_rate = 0.0;
    bool measure_energy = false;
};

inline bool required_buffer(const double *values, int count) {
    return count == 0 || values != nullptr;
}

inline bool table_is_addressable(const ForcedBank &bank) {
    if (bank.n_modes == 0) return true;
    const auto modes = static_cast<size_t>(bank.n_modes);
    const auto samples = static_cast<size_t>(bank.n_samples);
    return samples <= std::numeric_limits<size_t>::max() / modes;
}

inline bool checkpoints_are_present(const ForcedBank &bank) {
    return bank.n_checkpoints == 0
        || (bank.checkpoints != nullptr && bank.checkpoint_work != nullptr);
}

inline bool outputs_are_present(const ForcedBank &bank) {
    if (!bank.measure_energy) return bank.audio != nullptr;
    if (bank.summary != nullptr) {
        return all_true({bank.allowance != nullptr,
                         checkpoints_are_present(bank)});
    }
    return all_true({
        bank.energy != nullptr, bank.work != nullptr,
        bank.radiated != nullptr, bank.nonradiative != nullptr,
        bank.residual != nullptr,
    });
}

inline bool checkpoint_is_valid(int boundary, int previous, int n_samples) {
    return boundary >= previous && boundary <= n_samples;
}

inline bool checkpoint_values_are_valid(const ForcedBank &bank) {
    int previous = 0;
    for (int i = 0; i < bank.n_checkpoints; ++i) {
        const int boundary = bank.checkpoints[i];
        if (!checkpoint_is_valid(boundary, previous, bank.n_samples)) {
            return false;
        }
        previous = boundary;
    }
    return true;
}

inline bool checkpoints_are_valid(const ForcedBank &bank) {
    if (bank.checkpoints == nullptr) return bank.n_checkpoints == 0;
    return checkpoint_values_are_valid(bank);
}

inline bool buffers_are_addressable(const ForcedBank &bank) {
    const int radiation_count = bank.measure_energy ? bank.n_modes : 0;
    return all_true({
        bank.n_samples > 0, bank.n_modes >= 0,
        std::isfinite(bank.sample_rate), bank.sample_rate > 0.0,
        bank.sample_rate <= 1.0e7, table_is_addressable(bank),
        outputs_are_present(bank), bank.n_checkpoints >= 0,
        checkpoints_are_valid(bank),
        bank.listener_stride == 0 || bank.listener_stride == bank.n_samples,
        required_buffer(bank.modes, bank.n_modes),
        required_buffer(bank.forcing, bank.n_modes),
        required_buffer(bank.radiation, radiation_count),
    });
}

inline bool values_are_finite(const double *values, size_t count) {
    return values == nullptr || finite_array(values, count);
}

inline double optional_value(const double *values, int index) {
    return values ? values[index] : 0.0;
}

inline bool mode_is_finite(const ForcedBank &bank, int mode) {
    const double *row = bank.modes + 4 * static_cast<size_t>(mode);
    return finite_values({row[0], row[1], row[2], row[3],
                          optional_value(bank.quad, mode),
                          optional_value(bank.initial_q, mode),
                          optional_value(bank.initial_v, mode),
                          optional_value(bank.radiation, mode)});
}

inline size_t gain_cells(const ForcedBank &bank) {
    const size_t per_mode = bank.listener_stride == 0
        ? 1 : static_cast<size_t>(bank.n_samples);
    return static_cast<size_t>(bank.n_modes) * per_mode;
}

inline bool modes_are_finite(const ForcedBank &bank) {
    for (int j = 0; j < bank.n_modes; ++j) {
        if (!mode_is_finite(bank, j)) return false;
    }
    return true;
}

inline bool inputs_are_finite(const ForcedBank &bank) {
    const size_t modes = static_cast<size_t>(bank.n_modes);
    const size_t samples = static_cast<size_t>(bank.n_samples);
    return all_true({
        modes_are_finite(bank),
        values_are_finite(bank.forcing, modes * samples),
        values_are_finite(bank.allowance, samples),
        values_are_finite(bank.audio, samples),
        values_are_finite(bank.listener_real, gain_cells(bank)),
        values_are_finite(bank.listener_imag, gain_cells(bank)),
    });
}

inline double radiation_limit(double resistance) {
    return resistance + 32.0 * std::numeric_limits<double>::epsilon()
        * std::max(1.0, resistance);
}

inline bool mode_is_valid(const ForcedBank &bank, int mode) {
    const double *row = bank.modes + 4 * static_cast<size_t>(mode);
    const double omega = 2.0 * pi * row[0];
    const double omega2 = omega * omega;
    const double gamma = ln1000() / row[1];
    const double resistance = 2.0 * row[2] * gamma;
    bool radiation_valid = true;
    if (bank.measure_energy) {
        radiation_valid = all_true({
            bank.radiation[mode] >= 0.0,
            bank.radiation[mode] <= radiation_limit(resistance),
        });
    }
    return all_true({
        row[0] > 0.0, row[0] < 0.5 * bank.sample_rate,
        row[1] > 0.0, row[2] > 0.0, omega2 > 0.0,
        std::isfinite(omega2), std::isfinite(gamma),
        std::isfinite(resistance), radiation_valid,
    });
}

inline bool modes_are_valid(const ForcedBank &bank) {
    for (int j = 0; j < bank.n_modes; ++j) {
        if (!mode_is_valid(bank, j)) return false;
    }
    return true;
}

inline int content_error(const ForcedBank &bank) {
    if (!inputs_are_finite(bank)) return -2;
    if (!modes_are_valid(bank)) return -2;
    return 0;
}

inline int validate(const ForcedBank &bank) {
    if (!buffers_are_addressable(bank)) return -1;
    return content_error(bank);
}

inline ForcedMode make_mode(const ForcedBank &bank, int mode) {
    const double *row = bank.modes + 4 * static_cast<size_t>(mode);
    ForcedMode result;
    result.omega = 2.0 * pi * row[0];
    result.gamma = ln1000() / row[1];
    result.mass = row[2];
    result.q = optional_value(bank.initial_q, mode);
    result.v = optional_value(bank.initial_v, mode);
    result.radiation = bank.measure_energy ? bank.radiation[mode] : 0.0;
    result.nonradiative = 2.0 * result.mass * result.gamma
        - result.radiation;
    cache_mode_coefficients(result, 1.0 / bank.sample_rate);
    return result;
}

inline size_t drive_index(const ForcedBank &bank, int mode, int sample) {
    return static_cast<size_t>(mode) * static_cast<size_t>(bank.n_samples)
        + static_cast<size_t>(sample);
}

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

inline std::vector<ForcedMode> make_energy_states(const ForcedBank &bank,
                                                  EnergyLedger &ledger) {
    std::vector<ForcedMode> states;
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
        ForcedMode &mode = states[static_cast<size_t>(j)];
        const double u = bank.forcing[
            forced_detail::drive_index(bank, j, sample)];
        const double previous_q = mode.q;
        const double speed2 = modal_speed_integral(mode, u);
        forced_step(mode, u);
        step.energy += modal_energy(mode);
        step.work += mode.mass * u * (mode.q - previous_q);
        step.radiated += mode.radiation * speed2;
        step.nonradiative += mode.nonradiative * speed2;
    }
    return step;
}

inline double listener_component(const double *values, int mode, int sample,
                                 const ForcedBank &bank) {
    const size_t index = bank.listener_stride == 0
        ? static_cast<size_t>(mode)
        : static_cast<size_t>(mode) * static_cast<size_t>(bank.n_samples)
            + static_cast<size_t>(sample);
    return values[index];
}

inline double readout_component(const double *values, double fallback,
                                int mode, int sample, const ForcedBank &bank) {
    return values ? listener_component(values, mode, sample, bank) : fallback;
}

}  // namespace forced_detail
}  // namespace pbr
