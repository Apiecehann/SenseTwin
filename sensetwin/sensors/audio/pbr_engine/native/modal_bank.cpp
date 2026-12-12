// Complex modal bank: bounded block partials with ordered additive merges.
#include "modal_bank.h"

#include "bounded_audio.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <vector>

namespace pbr {
namespace {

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
};

struct ModeRow {
    double hz = 0.0;
    double rt60 = 0.0;
    double mass = 0.0;
    std::complex<double> gain{0.0, 0.0};
};

struct ModalSlot {
    std::vector<double> partial;
    std::vector<double> drive;
    bool valid = true;
};

double optional_gain(const double *values, int index) {
    return values ? values[index] : 0.0;
}

double seating_at(const double *seating, int index) {
    return seating ? seating[index] : 1.0;
}

bool mode_rows_are_valid(const BankContext &bank) {
    for (int j = 0; j < bank.n_modes; ++j) {
        const double *row = bank.modes + 4 * static_cast<size_t>(j);
        const double quad_gain = optional_gain(bank.quad, j);
        const bool ok = all_true({
            finite_values({row[0], row[1], row[2], row[3], quad_gain}),
            row[0] > 0.0, row[0] < 0.5 * bank.sample_rate,
            row[1] > 0.0, row[2] > 0.0,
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
        bank.n_modes >= 0, bank.n_events >= 0,
        finite_array(bank.pickup,
                     static_cast<size_t>(bank.n_events)
                         * static_cast<size_t>(bank.n_modes)),
        mode_rows_are_valid(bank), listener_arrays_are_valid(bank),
    });
}

ModeRow read_mode(const BankContext &bank, int j) {
    const double *row = bank.modes + 4 * static_cast<size_t>(j);
    return {row[0], row[1], row[2],
            std::complex<double>(row[3], optional_gain(bank.quad, j))};
}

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

void run_poles(const ModeRow &mode, int mode_index,
               const std::vector<double> &drive, const BankContext &bank,
               std::vector<double> &partial) {
    const double angle = 2.0 * pi * mode.hz / bank.sample_rate;
    const double gamma = ln1000() / mode.rt60;
    const double radius = std::exp(-gamma / bank.sample_rate);
    const std::complex<double> pole(
        radius * std::cos(angle), radius * std::sin(angle));
    const double damp_ratio = gamma / (2.0 * pi * mode.hz);
    std::complex<double> state{0.0, 0.0};
    for (int i = 0; i < bank.n_samples; ++i) {
        const double decay = seating_at(bank.seating, i);
        state = pole * state * decay + drive[static_cast<size_t>(i)];
        const double velocity = state.real() - damp_ratio * state.imag();
        const double accel = -2.0 * damp_ratio * state.real()
            - (1.0 - damp_ratio * damp_ratio) * state.imag();
        const double real_gain = readout_gain(
            bank.listener_real, mode.gain.real(), mode_index, i, bank);
        const double imag_gain = readout_gain(
            bank.listener_imag, mode.gain.imag(), mode_index, i, bank);
        partial[static_cast<size_t>(i)] +=
            real_gain * velocity + imag_gain * accel;
    }
}

void render_block(const BankContext &bank, int block, ModalSlot &slot) {
    const int first = block * kModeBlockWidth;
    const int end = std::min(first + kModeBlockWidth, bank.n_modes);
    for (int j = first; j < end; ++j) {
        const ModeRow mode = read_mode(bank, j);
        std::fill(slot.drive.begin(), slot.drive.end(), 0.0);
        accumulate_drive(bank, j, mode.mass, slot.drive.data());
        run_poles(mode, j, slot.drive, bank, slot.partial);
        if (!finite_array(slot.partial.data(), slot.partial.size())) {
            slot.valid = false;
            return;
        }
    }
}

size_t modal_slot_bytes(int n_samples) {
    const size_t samples = static_cast<size_t>(n_samples);
    return 3 * samples * sizeof(double)
        + kModeBlockWidth * sizeof(std::complex<double>)
        + kWaveSlotOverheadBytes;
}

int validate_modal_audio(const BankContext &bank, const double *audio) {
    if (!bank_is_renderable(bank)) return -2;
    if (!finite_array(audio, static_cast<size_t>(bank.n_samples))) return -2;
    return 0;
}

}  // namespace

int render_modal_bank(
    const double *modes, int n_modes, const double *quad,
    const double *listener_real, const double *listener_imag,
    int listener_stride, bool listener_readout,
    const double *pickup, int n_events, const int *start, const int *length,
    const double *pulses, int stride, const double *seating_decay,
    double sample_rate, double *audio, int n_samples, size_t scratch_budget) {
    BankContext bank;
    bank.modes = modes; bank.quad = quad;
    bank.listener_real = listener_real; bank.listener_imag = listener_imag;
    bank.listener_stride = listener_stride;
    bank.listener_readout = listener_readout;
    bank.pickup = pickup; bank.n_modes = n_modes; bank.n_events = n_events;
    bank.start = start; bank.length = length; bank.pulses = pulses;
    bank.stride = stride; bank.seating = seating_decay;
    bank.sample_rate = sample_rate; bank.n_samples = n_samples;
    const int valid = validate_modal_audio(bank, audio);
    if (valid != 0) return valid;
    if (n_modes == 0) return 0;
    const size_t slot_bytes = modal_slot_bytes(n_samples);
    std::vector<ModalSlot> slots;
    const auto render = [&](int block, ModalSlot &slot) {
        slot.drive.resize(static_cast<size_t>(n_samples));
        render_block(bank, block, slot);
    };
    return detail::render_bounded_audio(n_modes, n_samples, slot_bytes,
                                        scratch_budget, audio, slots, render);
}

}  // namespace pbr
