// Exact loaded oscillators rendered as bounded ordered block partials.
#include "continuous_bank.h"

#include "bounded_audio.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <vector>

namespace pbr {
namespace {

struct ContinuousBank {
    const double *modes = nullptr;
    const double *quad = nullptr;
    const double *listener_real = nullptr;
    const double *listener_imag = nullptr;
    const double *drive = nullptr;
    int n_modes = 0;
    int listener_stride = 0;
    int n_samples = 0;
    double sample_rate = 0.0;
    double *audio = nullptr;
};

struct ContinuousSlot {
    std::vector<double> partial;
    bool valid = true;
};

size_t table_cells(const ContinuousBank &bank) {
    const size_t modes = static_cast<size_t>(bank.n_modes);
    const size_t samples = static_cast<size_t>(bank.n_samples);
    return modes * samples;
}

size_t gain_cells(const ContinuousBank &bank) {
    const size_t per_mode = bank.listener_stride == 0
        ? 1 : static_cast<size_t>(bank.n_samples);
    return static_cast<size_t>(bank.n_modes) * per_mode;
}

bool required_buffer(const double *values, int count) {
    return count == 0 || values != nullptr;
}

bool sample_arguments_are_valid(const ContinuousBank &bank) {
    return all_true({
        bank.n_samples > 0, bank.n_modes >= 0,
        std::isfinite(bank.sample_rate), bank.sample_rate > 0.0,
        bank.sample_rate <= 1.0e7, bank.audio != nullptr,
    });
}

bool addressable(const ContinuousBank &bank) {
    const bool stride_ok = bank.listener_stride == 0
        || bank.listener_stride == bank.n_samples;
    return all_true({
        stride_ok, sample_arguments_are_valid(bank),
        required_buffer(bank.modes, bank.n_modes),
        required_buffer(bank.drive, bank.n_modes),
    });
}

double mode_value(const double *values, int mode) {
    return values ? values[mode] : 0.0;
}

bool modes_are_finite(const ContinuousBank &bank) {
    for (int j = 0; j < bank.n_modes; ++j) {
        const double *row = bank.modes + 4 * static_cast<size_t>(j);
        if (!finite_values({row[0], row[1], row[2], row[3],
                            mode_value(bank.quad, j)})) return false;
    }
    return true;
}

bool values_are_finite(const double *values, size_t count) {
    return values == nullptr || finite_array(values, count);
}

bool inputs_are_finite(const ContinuousBank &bank) {
    return all_true({
        modes_are_finite(bank),
        values_are_finite(bank.drive, table_cells(bank)),
        values_are_finite(bank.listener_real, gain_cells(bank)),
        values_are_finite(bank.listener_imag, gain_cells(bank)),
        finite_array(bank.audio, static_cast<size_t>(bank.n_samples)),
    });
}

bool mode_row_is_valid(const ContinuousBank &bank, int mode) {
    const double *row = bank.modes + 4 * static_cast<size_t>(mode);
    return all_true({
        row[0] > 0.0, row[0] < 0.5 * bank.sample_rate,
        row[1] > 0.0, row[2] > 0.0,
    });
}

bool modes_are_valid(const ContinuousBank &bank) {
    for (int j = 0; j < bank.n_modes; ++j) {
        if (!mode_row_is_valid(bank, j)) return false;
    }
    return true;
}

int content_error(const ContinuousBank &bank) {
    if (!inputs_are_finite(bank)) return -2;
    if (!modes_are_valid(bank)) return -2;
    return 0;
}

int validate(const ContinuousBank &bank) {
    if (!addressable(bank)) return -1;
    return content_error(bank);
}

double listener_component(const double *values, int mode, int sample,
                          const ContinuousBank &bank) {
    if (!values) return 0.0;
    const size_t index = bank.listener_stride == 0
        ? static_cast<size_t>(mode)
        : static_cast<size_t>(mode) * static_cast<size_t>(bank.n_samples)
            + static_cast<size_t>(sample);
    return values[index];
}

double readout_component(const double *listener, double mode_gain,
                         int mode, int sample, const ContinuousBank &bank) {
    return listener ? listener_component(listener, mode, sample, bank)
                    : mode_gain;
}

void render_mode(const ContinuousBank &bank, int mode,
                 std::vector<double> &partial) {
    const double *row = bank.modes + 4 * static_cast<size_t>(mode);
    const double omega = 2.0 * pi * row[0];
    const double gamma = ln1000() / row[1];
    const double angle = omega / bank.sample_rate;
    const double radius = std::exp(-gamma / bank.sample_rate);
    const std::complex<double> pole(
        radius * std::cos(angle), radius * std::sin(angle));
    const double damp_ratio = gamma / omega;
    const double real_gain = row[3];
    const double imag_gain = mode_value(bank.quad, mode);
    std::complex<double> state{0.0, 0.0};
    for (int i = 0; i < bank.n_samples; ++i) {
        const size_t index = static_cast<size_t>(mode)
            * static_cast<size_t>(bank.n_samples) + static_cast<size_t>(i);
        state = pole * state + bank.drive[index];
        const double velocity = state.real() - damp_ratio * state.imag();
        const double accel = -2.0 * damp_ratio * state.real()
            - (1.0 - damp_ratio * damp_ratio) * state.imag();
        const double real_part = readout_component(
            bank.listener_real, real_gain, mode, i, bank);
        const double imag_part = readout_component(
            bank.listener_imag, imag_gain, mode, i, bank);
        partial[static_cast<size_t>(i)] +=
            real_part * velocity + imag_part * accel;
    }
}

void render_block(const ContinuousBank &bank, int block,
                  ContinuousSlot &slot) {
    const int first = block * kModeBlockWidth;
    const int end = std::min(first + kModeBlockWidth, bank.n_modes);
    for (int j = first; j < end; ++j) {
        render_mode(bank, j, slot.partial);
        if (!finite_array(slot.partial.data(), slot.partial.size())) {
            slot.valid = false;
            return;
        }
    }
}

}  // namespace

int render_principled_bank_from_tracks_impl(
    const double *modes, int n_modes, const double *quad,
    const double *listener_real, const double *listener_imag,
    int listener_stride, const double *drive_tracks, double sample_rate,
    double *audio, int n_samples, size_t scratch_budget) {
    ContinuousBank bank;
    bank.modes = modes; bank.quad = quad;
    bank.listener_real = listener_real; bank.listener_imag = listener_imag;
    bank.drive = drive_tracks; bank.n_modes = n_modes;
    bank.listener_stride = listener_stride; bank.n_samples = n_samples;
    bank.sample_rate = sample_rate; bank.audio = audio;
    const int code = validate(bank);
    if (code != 0) return code;
    if (n_modes == 0) return 0;
    const size_t samples = static_cast<size_t>(n_samples);
    const size_t slot_bytes = 2 * samples * sizeof(double)
        + kWaveSlotOverheadBytes;
    std::vector<ContinuousSlot> slots;
    const auto render = [&](int block, ContinuousSlot &slot) {
        render_block(bank, block, slot);
    };
    return detail::render_bounded_audio(n_modes, n_samples, slot_bytes,
                                        scratch_budget, audio, slots, render);
}

}  // namespace pbr
