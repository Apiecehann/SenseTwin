// Complex modal bank: one pole recurrence, two radiation conventions.
#include "modal_bank.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace pbr {
namespace {

// One bank render: the context every mode of a body shares.
struct BankContext {
    const double *modes = nullptr;
    const double *quad = nullptr;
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

// One mode row: frequency, RT60, modal mass, radiation gain and the optional
// quadrature gain.
struct ModeRow {
    double hz = 0.0;
    double rt60 = 0.0;
    double mass = 0.0;
    double gain = 0.0;
    double quad_gain = 0.0;
};

// Optional per-mode value: absent means the model does not contribute it.
double optional_gain(const double *values, int index) {
    return values ? values[index] : 0.0;
}

// Seating decay multiplies the pole radius every sample; absent means unity.
double seating_at(const double *seating, int index) {
    return seating ? seating[index] : 1.0;
}

// Linear combination of the complex pole state that produces the radiated
// pressure of one mode. A velocity pickup reads `re - q im`; the complex
// Rayleigh model reads the acceleration-proportional `-2 q re - (1 - q^2) im`
// plus a quadrature velocity term. Both are linear in (re, im), so a single
// recurrence serves both conventions.
struct Radiation {
    double re = 0.0;
    double im = 0.0;
};

Radiation radiation_of(const ModeRow &row, double damp_ratio,
                       bool complex_rayleigh) {
    if (complex_rayleigh) {
        return {-2.0 * damp_ratio * row.gain - row.quad_gain,
                -(1.0 - damp_ratio * damp_ratio) * row.gain
                    + row.quad_gain * damp_ratio};
    }
    return {row.gain, -row.gain * damp_ratio};
}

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
            row[3] >= 0.0,
        });
        if (!ok) return false;
    }
    return true;
}

bool bank_is_renderable(const BankContext &bank) {
    return all_true({
        bank.n_modes >= 0,
        bank.n_events >= 0,
        finite_array(bank.pickup,
                     static_cast<size_t>(bank.n_events)
                         * static_cast<size_t>(bank.n_modes)),
        mode_rows_are_valid(bank),
    });
}

ModeRow read_mode(const BankContext &bank, int j) {
    const double *row = bank.modes + 4 * static_cast<size_t>(j);
    ModeRow mode;
    mode.hz = row[0];
    mode.rt60 = row[1];
    mode.mass = row[2];
    mode.gain = row[3];
    mode.quad_gain = optional_gain(bank.quad, j);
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

// Rotates one complex pole pair per sample and adds the radiated pressure.
void run_poles(const ModeRow &mode, const Radiation &out,
               const std::vector<double> &drive, const BankContext &bank) {
    const double angle = 2.0 * pi * mode.hz / bank.sample_rate;
    const double gamma = ln1000() / mode.rt60;
    const double radius = std::exp(-gamma / bank.sample_rate);
    const double cosine = radius * std::cos(angle);
    const double sine = radius * std::sin(angle);
    double re = 0.0;
    double im = 0.0;
    for (int i = 0; i < bank.n_samples; ++i) {
        const double decay = seating_at(bank.seating, i);
        const double next =
            (cosine * re - sine * im) * decay + drive[static_cast<size_t>(i)];
        im = (sine * re + cosine * im) * decay;
        re = next;
        bank.audio[i] += out.re * re + out.im * im;
    }
}

void render_mode(const BankContext &bank, int j, std::vector<double> &drive) {
    const ModeRow mode = read_mode(bank, j);
    std::fill(drive.begin(), drive.end(), 0.0);
    accumulate_drive(bank, j, mode.mass, drive.data());
    const double damp_ratio = ln1000() / mode.rt60 / (2.0 * pi * mode.hz);
    const Radiation out =
        radiation_of(mode, damp_ratio, bank.quad != nullptr);
    run_poles(mode, out, drive, bank);
}

}  // namespace

bool render_modal_bank(const double *modes, int n_modes, const double *quad,
                       const double *pickup, int n_events, const int *start,
                       const int *length, const double *pulses, int stride,
                       const double *seating_decay, double sample_rate,
                       double *audio, int n_samples) {
    BankContext bank;
    bank.modes = modes;
    bank.quad = quad;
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
