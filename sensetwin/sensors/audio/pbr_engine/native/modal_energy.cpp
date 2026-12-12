// Exact loaded-oscillator energy ledger for continuous native modal tracks.
#include "modal_energy.h"

#include <complex>
#include <limits>
#include <vector>

namespace pbr {
namespace {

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
    double velocity = 0.0;
    double input_work = 0.0;
    double radiated = 0.0;
    double nonradiative = 0.0;
};

struct Ledger {
    double work = 0.0;
    double radiated = 0.0;
    double nonradiative = 0.0;
};

bool required_buffer(const double *values, int count) {
    return count == 0 || values != nullptr;
}

bool table_is_addressable(const ModalEnergyBank &bank) {
    if (bank.n_modes == 0) return true;
    const auto modes = static_cast<size_t>(bank.n_modes);
    const auto samples = static_cast<size_t>(bank.n_samples);
    return samples <= std::numeric_limits<size_t>::max() / modes;
}

bool sample_arguments_are_valid(const ModalEnergyBank &bank) {
    return all_true({
        bank.n_samples > 0,
        bank.n_modes >= 0,
        std::isfinite(bank.sample_rate),
        bank.sample_rate > 0.0,
        bank.sample_rate <= 1.0e7,
        table_is_addressable(bank),
    });
}

bool outputs_are_present(const ModalEnergyBank &bank) {
    return all_true({
        bank.energy != nullptr,
        bank.work != nullptr,
        bank.radiated != nullptr,
        bank.nonradiative != nullptr,
        bank.residual != nullptr,
    });
}

bool buffers_are_addressable(const ModalEnergyBank &bank) {
    return all_true({
        sample_arguments_are_valid(bank),
        outputs_are_present(bank),
        required_buffer(bank.modes, bank.n_modes),
        required_buffer(bank.radiation, bank.n_modes),
        required_buffer(bank.drive, bank.n_modes),
    });
}

bool values_are_finite(const double *values, size_t count) {
    return values == nullptr || finite_array(values, count);
}

double mode_value(const double *values, int mode) {
    return values ? values[mode] : 0.0;
}

bool mode_is_finite(const ModalEnergyBank &bank, int mode) {
    const double *row = bank.modes + 4 * static_cast<size_t>(mode);
    return finite_values({row[0], row[1], row[2], row[3],
                          mode_value(bank.quad, mode)});
}

bool mode_values_are_finite(const ModalEnergyBank &bank) {
    for (int j = 0; j < bank.n_modes; ++j) {
        if (!mode_is_finite(bank, j)) return false;
    }
    return true;
}

bool inputs_are_finite(const ModalEnergyBank &bank) {
    const size_t modes = static_cast<size_t>(bank.n_modes);
    const size_t samples = static_cast<size_t>(bank.n_samples);
    return all_true({
        mode_values_are_finite(bank),
        values_are_finite(bank.radiation, modes),
        values_are_finite(bank.drive, modes * samples),
    });
}

bool mode_row_is_valid(const ModalEnergyBank &bank, int mode) {
    const double *row = bank.modes + 4 * static_cast<size_t>(mode);
    const double omega = 2.0 * pi * row[0];
    const double gamma = ln1000() / row[1];
    const double resistance = 2.0 * row[2] * gamma;
    return all_true({
        row[0] > 0.0,
        row[0] < 0.5 * bank.sample_rate,
        row[1] > 0.0,
        row[2] > 0.0,
        std::isfinite(omega),
        std::isfinite(gamma),
        std::isfinite(resistance),
        bank.radiation[mode] >= 0.0,
        bank.radiation[mode] <= resistance,
    });
}

bool modes_are_valid(const ModalEnergyBank &bank) {
    for (int j = 0; j < bank.n_modes; ++j) {
        if (!mode_row_is_valid(bank, j)) return false;
    }
    return true;
}
int content_error(const ModalEnergyBank &bank) {
    if (!inputs_are_finite(bank)) return -2;
    if (!modes_are_valid(bank)) return -2;
    return 0;
}
int validate(const ModalEnergyBank &bank) {
    if (!buffers_are_addressable(bank)) return -1;
    return content_error(bank);
}

ModeState make_mode_state(const ModalEnergyBank &bank, int mode) {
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

double mode_velocity(const ModeState &mode) {
    return mode.state.real() - mode.damping_ratio * mode.state.imag();
}

ModeStep advance_mode(ModeState &mode, std::complex<double> drive) {
    const double previous_velocity = mode_velocity(mode);
    mode.state = mode.pole * mode.state + drive;
    const double displacement = mode.state.imag();
    const double velocity = mode_velocity(mode);
    const double speed_squared = velocity * velocity;
    ModeStep step;
    step.velocity = velocity;
    step.input_work = mode.mass * drive.real()
        * 0.5 * (previous_velocity + velocity);
    // Legacy state.imag is omega*q, so its norm is the potential term.
    step.energy = 0.5 * mode.mass
        * (speed_squared + displacement * displacement);
    step.radiated = mode.radiation * speed_squared;
    step.nonradiative = mode.nonradiative * speed_squared;
    return step;
}

void measure_sample(const ModalEnergyBank &bank,
                    std::vector<ModeState> &states, Ledger &ledger,
                    int sample) {
    double energy = 0.0;
    double input_work = 0.0;
    double radiated_power = 0.0;
    double nonradiative_power = 0.0;
    for (int j = 0; j < bank.n_modes; ++j) {
        const size_t index = static_cast<size_t>(j)
            * static_cast<size_t>(bank.n_samples)
            + static_cast<size_t>(sample);
        const ModeStep step = advance_mode(states[static_cast<size_t>(j)],
                                           bank.drive[index]);
        energy += step.energy;
        input_work += step.input_work;
        radiated_power += step.radiated;
        nonradiative_power += step.nonradiative;
    }
    const double radiated = radiated_power / bank.sample_rate;
    const double nonradiative = nonradiative_power / bank.sample_rate;
    ledger.work += input_work;
    ledger.radiated += radiated;
    ledger.nonradiative += nonradiative;
    const size_t out = static_cast<size_t>(sample);
    bank.energy[out] = energy;
    bank.work[out] = ledger.work;
    bank.radiated[out] = ledger.radiated;
    bank.nonradiative[out] = ledger.nonradiative;
    bank.residual[out] = energy - ledger.work + ledger.radiated
        + ledger.nonradiative;
}

bool outputs_are_finite(const ModalEnergyBank &bank) {
    const size_t samples = static_cast<size_t>(bank.n_samples);
    return all_true({
        finite_array(bank.energy, samples),
        finite_array(bank.work, samples),
        finite_array(bank.radiated, samples),
        finite_array(bank.nonradiative, samples),
        finite_array(bank.residual, samples),
    });
}
std::vector<ModeState> make_states(const ModalEnergyBank &bank) {
    std::vector<ModeState> states;
    states.reserve(static_cast<size_t>(bank.n_modes));
    for (int j = 0; j < bank.n_modes; ++j) {
        states.push_back(make_mode_state(bank, j));
    }
    return states;
}

bool commit_measurement(const ModalEnergyBank &bank) {
    const size_t samples = static_cast<size_t>(bank.n_samples);
    std::vector<double> energy(samples);
    std::vector<double> work(samples);
    std::vector<double> radiated(samples);
    std::vector<double> nonradiative(samples);
    std::vector<double> residual(samples);
    ModalEnergyBank rendered = bank;
    rendered.energy = energy.data();
    rendered.work = work.data();
    rendered.radiated = radiated.data();
    rendered.nonradiative = nonradiative.data();
    rendered.residual = residual.data();
    std::vector<ModeState> states = make_states(bank);
    Ledger ledger;
    for (int i = 0; i < bank.n_samples; ++i) {
        measure_sample(rendered, states, ledger, i);
    }
    if (!outputs_are_finite(rendered)) return false;
    std::copy_n(energy.begin(), samples, bank.energy);
    std::copy_n(work.begin(), samples, bank.work);
    std::copy_n(radiated.begin(), samples, bank.radiated);
    std::copy_n(nonradiative.begin(), samples, bank.nonradiative);
    std::copy_n(residual.begin(), samples, bank.residual);
    return true;
}

}  // namespace

int measure_principled_modal_energy_impl(
    const double *modes, int n_modes, const double *quad,
    const double *radiation_resistance, const double *drive_tracks,
    double sample_rate, double *out_energy, double *out_input_work,
    double *out_radiated_energy, double *out_nonradiative_loss,
    double *out_balance_residual, int n_samples
) {
    ModalEnergyBank bank;
    bank.modes = modes;
    bank.quad = quad;
    bank.radiation = radiation_resistance;
    bank.drive = drive_tracks;
    bank.energy = out_energy;
    bank.work = out_input_work;
    bank.radiated = out_radiated_energy;
    bank.nonradiative = out_nonradiative_loss;
    bank.residual = out_balance_residual;
    bank.n_modes = n_modes;
    bank.n_samples = n_samples;
    bank.sample_rate = sample_rate;
    const int code = validate(bank);
    if (code != 0) return code;
    return commit_measurement(bank) ? 0 : -2;
}

}  // namespace pbr
