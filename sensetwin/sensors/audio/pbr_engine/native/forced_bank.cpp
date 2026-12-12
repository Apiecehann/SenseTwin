// Physical forced-ZOH modal pressure with optional listener readout.
#include "forced_bank.h"

#include "forced_bank_internal.hpp"

namespace pbr {
namespace {

using forced_detail::ForcedBank;

void render_audio_sample(const ForcedBank &bank,
                         std::vector<ForcedMode> &states,
                         std::vector<double> &rendered, int sample) {
    for (int j = 0; j < bank.n_modes; ++j) {
        ForcedMode &mode = states[static_cast<size_t>(j)];
        const double u = bank.forcing[
            forced_detail::drive_index(bank, j, sample)];
        forced_step(mode, u);
        const double omega2 = mode.omega * mode.omega;
        const double accel = (u - 2.0 * mode.gamma * mode.v - omega2
                              * mode.q) / mode.omega;
        const double *row = bank.modes + 4 * static_cast<size_t>(j);
        const double real = forced_detail::readout_component(
            bank.listener_real, row[3], j, sample, bank);
        const double imag = forced_detail::readout_component(
            bank.listener_imag,
            forced_detail::optional_value(bank.quad, j), j, sample, bank);
        rendered[static_cast<size_t>(sample)] += real * mode.v + imag * accel;
    }
}

std::vector<ForcedMode> make_audio_states(const ForcedBank &bank) {
    std::vector<ForcedMode> states;
    for (int j = 0; j < bank.n_modes; ++j) {
        states.push_back(forced_detail::make_mode(bank, j));
    }
    return states;
}

bool render_audio(const ForcedBank &bank) {
    const size_t samples = static_cast<size_t>(bank.n_samples);
    std::vector<double> rendered(bank.audio, bank.audio + samples);
    std::vector<ForcedMode> states = make_audio_states(bank);
    for (int i = 0; i < bank.n_samples; ++i) {
        render_audio_sample(bank, states, rendered, i);
    }
    if (!finite_array(rendered.data(), samples)) return false;
    std::copy(rendered.begin(), rendered.end(), bank.audio);
    return true;
}

}  // namespace

int render_principled_bank_from_forcing_impl(
    const double *modes, int n_modes, const double *quad,
    const double *initial_q, const double *initial_v,
    const double *listener_real, const double *listener_imag,
    int listener_stride, const double *forcing_tracks, double sample_rate,
    double *out_audio, int n_samples
) {
    ForcedBank bank;
    bank.modes = modes;
    bank.quad = quad;
    bank.initial_q = initial_q;
    bank.initial_v = initial_v;
    bank.listener_real = listener_real;
    bank.listener_imag = listener_imag;
    bank.listener_stride = listener_stride;
    bank.forcing = forcing_tracks;
    bank.audio = out_audio;
    bank.n_modes = n_modes;
    bank.n_samples = n_samples;
    bank.sample_rate = sample_rate;
    const int code = forced_detail::validate(bank);
    if (code != 0) return code;
    return render_audio(bank) ? 0 : -2;
}

}  // namespace pbr
