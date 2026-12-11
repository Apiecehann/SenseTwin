// Complex modal bank: one pole recurrence, two radiation conventions.
#include "modal_bank.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <vector>

namespace pbr {
namespace {

// One bank render: the context every mode of a body shares.
struct BankContext {
    const double *modes = nullptr;
    const double *quad = nullptr;
    const double *listener_real = nullptr;
    const double *listener_imag = nullptr;
    int listener_stride = 0;
    bool listener_readout = false;
    const double *pickup = nullptr;
    int n_modes = 0;
    int n_events = 0;
    const int *start = nullptr;
    const int *length = nullptr;
    const double *pulses = nullptr;
    int stride = 0;
    const double *seating = nullptr;
    double sample_rate = 0.0;
    int n_samples = 0;
    double *audio = nullptr;
};

// One mode row: frequency, RT60, modal mass and the native complex radiation
// gain (real part on the velocity channel, imaginary part on acceleration).
struct ModeRow {
    double hz = 0.0;
    double rt60 = 0.0;
    double mass = 0.0;
    std::complex<double> gain{0.0, 0.0};
};

// Optional per-mode value: absent means the model does not contribute it.
double optional_gain(const double *values, int index) {
    return values ? values[index] : 0.0;
}

// Seating decay multiplies the pole radius every sample; absent means unity.
double seating_at(const double *seating, int index) {
    return seating ? seating[index] : 1.0;
}

// The radiated pressure of one mode is
//   p = Re(g) * v + Im(g) * (a / omega)
// with v = re - q im and a/omega = -2 q re - (1 - q^2) im. The gain is one
// native complex value; the same recurrence serves a real legacy gain.

bool mode_rows_are_valid(const BankContext &bank) {
    for (int j = 0; j < bank.n_modes; ++j) {
        const double *row = bank.modes + 4 * static_cast<size_t>(j);
        const double quad_gain = optional_gain(bank.quad, j);
        const bool ok = all_true({
            finite_values({row[0], row[1], row[2], row[3], quad_gain}),
            row[0] > 0.0,
            row[0] < 0.5 * bank.sample_rate,
            row[1] > 0.0,
            row[2] > 0.0,
        });
        if (!ok) return false;
    }
    return true;
}

size_t listener_gain_count(const BankContext &bank) {
    const size_t per_mode = bank.listener_stride == 0
        ? 1 : static_cast<size_t>(bank.n_samples);
    return static_cast<size_t>(bank.n_modes) * per_mode;
}

bool listener_values_are_valid(const double *values, size_t count) {
    return values == nullptr || finite_array(values, count);
}

bool listener_arrays_are_valid(const BankContext &bank) {
    const bool stride_ok = !bank.listener_readout || bank.listener_stride == 0
        || bank.listener_stride == bank.n_samples;
    const size_t count = listener_gain_count(bank);
    return all_true({
        stride_ok,
        listener_values_are_valid(bank.listener_real, count),
        listener_values_are_valid(bank.listener_imag, count),
    });
}

bool bank_is_renderable(const BankContext &bank) {
    return all_true({
        bank.n_modes >= 0,
        bank.n_events >= 0,
        finite_array(bank.pickup,
                     static_cast<size_t>(bank.n_events)
                         * static_cast<size_t>(bank.n_modes)),
        mode_rows_are_valid(bank),
        listener_arrays_are_valid(bank),
    });
}

ModeRow read_mode(const BankContext &bank, int j) {
    const double *row = bank.modes + 4 * static_cast<size_t>(j);
    ModeRow mode;
    mode.hz = row[0];
    mode.rt60 = row[1];
    mode.mass = row[2];
    mode.gain = std::complex<double>(
        row[3], optional_gain(bank.quad, j));
    return mode;
}

// Accumulates every event's pickup-weighted pulse train for one mode.
void accumulate_drive(const BankContext &bank, int mode_index, double mass,
                      double *drive) {
    const size_t nm = static_cast<size_t>(bank.n_modes);
    const size_t stride = static_cast<size_t>(bank.stride);
    for (int e = 0; e < bank.n_events; ++e) {
        const double pickup = bank.pickup[static_cast<size_t>(e) * nm
                                          + static_cast<size_t>(mode_index)];
        const double weight = pickup / (mass * bank.sample_rate);
        const int first = bank.start[e];
        const int span = std::min(bank.length[e], bank.n_samples - first);
        const double *row = bank.pulses + static_cast<size_t>(e) * stride;
        for (int i = 0; i < span; ++i) {
            drive[static_cast<size_t>(first) + static_cast<size_t>(i)] +=
                weight * row[i];
        }
    }
}

// Listener gain at one mode/sample; a null component is silent.
double listener_component(const double *values, int mode, int sample,
                          const BankContext &bank) {
    if (!values) return 0.0;
    const size_t index = bank.listener_stride == 0
        ? static_cast<size_t>(mode)
        : static_cast<size_t>(mode) * bank.n_samples
            + static_cast<size_t>(sample);
    return values[index];
}

double readout_gain(const double *listener_values, double legacy_gain,
                   int mode_index, int sample, const BankContext &bank) {
    return bank.listener_readout
        ? listener_component(listener_values, mode_index, sample, bank)
        : legacy_gain;
}

// Rotates one complex pole pair per sample and adds the radiated pressure.
void run_poles(const ModeRow &mode, int mode_index,
               const std::vector<double> &drive, const BankContext &bank) {
    const double angle = 2.0 * pi * mode.hz / bank.sample_rate;
    const double gamma = ln1000() / mode.rt60;
    const double radius = std::exp(-gamma / bank.sample_rate);
    const std::complex<double> pole(
        radius * std::cos(angle), radius * std::sin(angle));
    const double damp_ratio =
        gamma / (2.0 * pi * mode.hz);
    std::complex<double> state{0.0, 0.0};
    for (int i = 0; i < bank.n_samples; ++i) {
        const double decay = seating_at(bank.seating, i);
        state = pole * state * decay
            + drive[static_cast<size_t>(i)];
        const double velocity =
            state.real() - damp_ratio * state.imag();
        const double accel =
            -2.0 * damp_ratio * state.real()
            - (1.0 - damp_ratio * damp_ratio) * state.imag();
        const double real_gain = readout_gain(
            bank.listener_real, mode.gain.real(), mode_index, i, bank);
        const double imag_gain = readout_gain(
            bank.listener_imag, mode.gain.imag(), mode_index, i, bank);
        bank.audio[i] += real_gain * velocity + imag_gain * accel;
    }
}

void render_mode(const BankContext &bank, int j, std::vector<double> &drive) {
    const ModeRow mode = read_mode(bank, j);
    std::fill(drive.begin(), drive.end(), 0.0);
    accumulate_drive(bank, j, mode.mass, drive.data());
    run_poles(mode, j, drive, bank);
}

}  // namespace

bool render_modal_bank(const double *modes, int n_modes, const double *quad,
                       const double *listener_real, const double *listener_imag,
                       int listener_stride, bool listener_readout,
                       const double *pickup, int n_events,
                       const int *start, const int *length,
                       const double *pulses, int stride,
                       const double *seating_decay,
                       double sample_rate, double *audio, int n_samples) {
    BankContext bank;
    bank.modes = modes;
    bank.quad = quad;
    bank.listener_real = listener_real;
    bank.listener_imag = listener_imag;
    bank.listener_stride = listener_stride;
    bank.listener_readout = listener_readout;
    bank.pickup = pickup;
    bank.n_modes = n_modes;
    bank.n_events = n_events;
    bank.start = start;
    bank.length = length;
    bank.pulses = pulses;
    bank.stride = stride;
    bank.seating = seating_decay;
    bank.sample_rate = sample_rate;
    bank.n_samples = n_samples;
    bank.audio = audio;
    if (!bank_is_renderable(bank)) return false;
    std::vector<double> drive(static_cast<size_t>(n_samples));
    for (int j = 0; j < n_modes; ++j) {
        render_mode(bank, j, drive);
    }
    return finite_array(audio, static_cast<size_t>(n_samples));
}

}  // namespace pbr
