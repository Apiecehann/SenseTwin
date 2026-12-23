// Physical forced-ZOH modal pressure with bounded ordered block partials.
#include "forced_bank.h"

#include "bounded_audio.h"
#include "forced_bank_internal.hpp"
#include "modal_receiver.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
#include <optional>

namespace pbr {
namespace {

using forced_detail::ForcedBank;

struct ForcedSlot {
    std::vector<double> partial;
    bool valid = true;
};

struct ModeReadout {
    const double *track = nullptr;
    double fallback = 0.0;
    int stride = 0;
};

struct BlockMode {
    ForcedMode state;
    int index = 0;
    const double *drive = nullptr;
    ModeReadout real;
    ModeReadout imag;
    std::optional<ModalReceiver> receiver;
};

double readout_value(const ModeReadout &readout, int sample) {
    return readout.track
        ? readout.track[static_cast<size_t>(sample) * readout.stride]
        : readout.fallback;
}

ModeReadout make_readout(const ForcedBank &bank, const double *values,
                         double fallback, int mode) {
    ModeReadout readout;
    readout.fallback = fallback;
    if (values != nullptr) {
        readout.stride = static_cast<int>(bank.listener_stride != 0);
        readout.track = values + (bank.listener_stride == 0
            ? static_cast<size_t>(mode)
            : forced_detail::drive_index(bank, mode, 0));
    }
    return readout;
}

bool positive_zero(double value) {
    return value == 0.0 && !std::signbit(value);
}

// Exact silent-state predicate: negative zero is retained because its signed
// arithmetic is observable in final state and readout. Validation has already
// established that every forcing value is finite.
bool mode_is_silent(const ForcedBank &bank, int mode) {
    if (!positive_zero(forced_detail::optional_value(bank.initial_q, mode))
        || !positive_zero(forced_detail::optional_value(bank.initial_v,
                                                       mode))) {
        return false;
    }
    const double *drive = bank.forcing
        + forced_detail::drive_index(bank, mode, 0);
    return std::all_of(drive, drive + bank.n_samples, positive_zero);
}

int load_block(const ForcedBank &bank, int block,
               std::array<BlockMode, kModeBlockWidth> &modes) {
    const int first = block * kModeBlockWidth;
    const int end = std::min(first + kModeBlockWidth, bank.n_modes);
    int count = 0;
    for (int j = first; j < end; ++j) {
        if (mode_is_silent(bank, j)) {
            bank.final_q[static_cast<size_t>(j)] = 0.0;
            bank.final_v[static_cast<size_t>(j)] = 0.0;
            continue;
        }
        const double *row = bank.modes + 4 * static_cast<size_t>(j);
        BlockMode &loaded = modes[static_cast<size_t>(count++)];
        loaded.index = j;
        loaded.state = forced_detail::make_mode(bank, j);
        loaded.drive = bank.forcing + forced_detail::drive_index(bank, j, 0);
        loaded.real = make_readout(bank, bank.listener_real, row[3], j);
        loaded.imag = make_readout(bank, bank.listener_imag,
                                   forced_detail::optional_value(bank.quad,
                                                                  j), j);
    }
    return count;
}

void save_final_state(const ForcedBank &bank, const BlockMode *modes,
                      int count) {
    for (int j = 0; j < count; ++j) {
        const BlockMode &loaded = modes[j];
        bank.final_q[static_cast<size_t>(loaded.index)] = loaded.state.q;
        bank.final_v[static_cast<size_t>(loaded.index)] = loaded.state.v;
    }
}

bool needs_receiver(const ForcedBank &bank) {
    for (int j = 0; j < bank.n_modes; ++j) {
        if (bank.modes[4ULL * j] >= 0.5 * bank.sample_rate) return true;
    }
    return false;
}

double acceleration(const ForcedMode &m, double u) {
    return (u - 2.0 * m.gamma * m.v - m.omega * m.omega * m.q) / m.omega;
}

double pressure(BlockMode &loaded, int sample, double rate) {
    auto &m = loaded.state;
    const double u = loaded.drive[sample];
    const double real = readout_value(loaded.real, sample);
    const double imag = readout_value(loaded.imag, sample);
    if (!loaded.receiver) {
        forced_step(m, u);
        return real * m.v + imag * acceleration(m, u);
    }
    // During a hold p'' + 2 gamma p' + omega^2 p = 0.
    const double a = acceleration(m, u);
    const double p = real * m.v + imag * a;
    const double dp = real * m.omega * a
        - imag * (2.0 * m.gamma * a + m.omega * m.v);
    const double slope = (dp + m.gamma * p) / rate;
    forced_step(m, u);
    return loaded.receiver->sample({p, -slope});
}

void attach_receivers(BlockMode *modes, int count, double rate,
                      bool integrate) {
    if (!integrate) return;
    for (int j = 0; j < count; ++j) {
        const auto &state = modes[j].state;
        modes[j].receiver.emplace(state.omega, state.gamma, rate);
    }
}

void render_block(const ForcedBank &bank, int block, ForcedSlot &slot,
                  bool integrate) {
    std::array<BlockMode, kModeBlockWidth> modes;
    const int count = load_block(bank, block, modes);
    attach_receivers(modes.data(), count, bank.sample_rate, integrate);
    double *partial = slot.partial.data();
    for (int sample = 0; sample < bank.n_samples; ++sample) {
        double sum = 0.0;
        for (int j = 0; j < count; ++j) {
            BlockMode &loaded = modes[static_cast<size_t>(j)];
            sum += pressure(loaded, sample, bank.sample_rate);
        }
        partial[static_cast<size_t>(sample)] = sum;
    }
    save_final_state(bank, modes.data(), count);
}

}  // namespace

size_t forced_detail::forced_slot_bytes(int n_samples) {
    return 2 * static_cast<size_t>(n_samples) * sizeof(double)
        + sizeof(std::array<BlockMode, kModeBlockWidth>)
        + kWaveSlotOverheadBytes;
}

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
    const size_t slot_bytes = forced_detail::forced_slot_bytes(n_samples);
    std::vector<ForcedSlot> slots;
    const bool integrate = needs_receiver(bank);
    const auto render = [&](int block, ForcedSlot &slot) {
        render_block(bank, block, slot, integrate);
    };
    return detail::render_bounded_audio(n_modes, n_samples, slot_bytes,
                                         scratch_budget, bank.audio, slots,
                                         render);
}

}  // namespace pbr
