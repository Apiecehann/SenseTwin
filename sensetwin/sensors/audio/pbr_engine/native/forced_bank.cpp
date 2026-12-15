// Physical forced-ZOH modal pressure with bounded ordered block partials.
#include "forced_bank.h"

#include "bounded_audio.h"
#include "forced_bank_internal.hpp"

#include <algorithm>
#include <vector>

namespace pbr {
namespace {

using forced_detail::ForcedBank;

struct ForcedSlot {
    std::vector<double> partial;
    bool valid = true;
};

void render_mode(const ForcedBank &bank, ForcedMode &mode, int mode_index,
                 std::vector<double> &partial) {
    const double *row = bank.modes + 4 * static_cast<size_t>(mode_index);
    const double omega2 = mode.omega * mode.omega;
    for (int sample = 0; sample < bank.n_samples; ++sample) {
        const double u = bank.forcing[
            forced_detail::drive_index(bank, mode_index, sample)];
        forced_step(mode, u);
        const double accel = (u - 2.0 * mode.gamma * mode.v - omega2
                              * mode.q) / mode.omega;
        const double real = forced_detail::readout_component(
            bank.listener_real, row[3], mode_index, sample, bank);
        const double imag = forced_detail::readout_component(
            bank.listener_imag, forced_detail::optional_value(bank.quad,
                                                               mode_index),
            mode_index, sample, bank);
        partial[static_cast<size_t>(sample)] +=
            real * mode.v + imag * accel;
    }
    bank.final_q[static_cast<size_t>(mode_index)] = mode.q;
    bank.final_v[static_cast<size_t>(mode_index)] = mode.v;
}

void render_block(const ForcedBank &bank, int block, ForcedSlot &slot) {
    const int first = block * kModeBlockWidth;
    const int end = std::min(first + kModeBlockWidth, bank.n_modes);
    for (int j = first; j < end; ++j) {
        ForcedMode mode = forced_detail::make_mode(bank, j);
        render_mode(bank, mode, j, slot.partial);
    }
}

size_t forced_slot_bytes(int n_samples) {
    return 2 * static_cast<size_t>(n_samples) * sizeof(double)
        + kWaveSlotOverheadBytes;
}

}  // namespace

int render_principled_bank_from_forcing_impl(
    const double *modes, int n_modes, const double *quad,
    const double *initial_q, const double *initial_v,
    const double *listener_real, const double *listener_imag,
    int listener_stride, const double *forcing_tracks, double sample_rate,
    double *out_audio, double *final_q, double *final_v, int n_samples,
    size_t scratch_budget) {
    ForcedBank bank;
    bank.modes = modes; bank.quad = quad;
    bank.initial_q = initial_q; bank.initial_v = initial_v;
    bank.listener_real = listener_real; bank.listener_imag = listener_imag;
    bank.listener_stride = listener_stride; bank.forcing = forcing_tracks;
    bank.audio = out_audio; bank.n_modes = n_modes; bank.n_samples = n_samples;
    bank.final_q = final_q; bank.final_v = final_v;
    bank.sample_rate = sample_rate;
    const int code = forced_detail::validate(bank);
    if (code != 0) return code;
    if (n_modes == 0) return 0;
    const size_t samples = static_cast<size_t>(n_samples);
    const size_t slot_bytes = forced_slot_bytes(n_samples);
    std::vector<ForcedSlot> slots;
    const auto render = [&](int block, ForcedSlot &slot) {
        render_block(bank, block, slot);
    };
    return detail::render_bounded_audio(n_modes, n_samples, slot_bytes,
                                        scratch_budget, bank.audio, slots,
                                        render);
}

}  // namespace pbr
