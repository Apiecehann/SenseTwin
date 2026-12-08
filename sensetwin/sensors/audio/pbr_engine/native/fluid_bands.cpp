// The spectral bands of the liquid voice: stream shear, spray, the enclosed
// source cup, the open vessel's air column and the droplet train.
#include "fluid_voice.h"

#include <algorithm>
#include <cmath>

namespace pbr {
namespace {

// Power at which the opening envelope reaches half of full scale.
constexpr double kPowerHalf = 0.045;
// The SDT average-rate setters run at control rate, every 32 samples.
constexpr int kRateUpdateMask = 31;

// Normalised opening drive of one power sample; the knee keeps a quiet stream
// audible without letting the loud end saturate.
double opening_drive(double power_w) {
    const double power = std::max(power_w, 0.0);
    return power > 1.0e-9 ? std::sqrt(power / (power + kPowerHalf)) : 0.0;
}

}  // namespace

double FluidVoice::opening_envelope(int i) {
    const double power = std::max(inputs_->power_w[i], 0.0);
    open_env_.follow(opening_drive(power), power);
    return open_env_.value();
}

double FluidVoice::aux_envelope(int i) {
    const double power = inputs_->aux_power_w
        ? std::max(inputs_->aux_power_w[i], 0.0)
        : 0.0;
    aux_env_.follow(opening_drive(power), power);
    return aux_env_.value();
}

void FluidVoice::update_bubble_rates(int i) {
    if ((i & kRateUpdateMask) != 0) return;
    const double rate = inputs_->bubble_rate_hz[i];
    SDTFluidFlow_setAvgRate(flow_mid_.get(), std::clamp(rate, 0.0, 420.0));
    const double spray_rate = rate * 5.2 * spray_visc_scale_;
    SDTFluidFlow_setAvgRate(flow_fine_.get(),
                            std::clamp(spray_rate, 0.0, 1800.0));
}

double FluidVoice::bubble_stream() {
    const double mid = SDTFluidFlow_dsp(flow_mid_.get());
    const double fine = SDTFluidFlow_dsp(flow_fine_.get());
    return (mid + 0.34 * fine) * bubble_gain_;
}

double FluidVoice::bubble_band(double stream) {
    bubble_low_.process(stream, 5800.0 * visc_scale_, 0.72, sample_rate_);
    const double warm = bubble_low_.lowpass();
    bubble_high_.process(warm, 140.0, 0.707, sample_rate_);
    const double low = bubble_high_.lowpass();
    const double midband = bubble_high_.bandpass();
    return warm - low - midband / 0.707;
}

double FluidVoice::droplet_band(int i) {
    fire_due_drops(i);
    return drop_voices_.dsp();
}

void FluidVoice::fire_due_drops(int i) {
    while (next_drop_ < static_cast<int>(drop_at_.size())
           && i >= drop_at_[static_cast<size_t>(next_drop_)]) {
        drop_voices_.trigger(drop_radius_[static_cast<size_t>(next_drop_)],
                             bounds_.rise_factor,
                             drop_amp_[static_cast<size_t>(next_drop_)]);
        ++next_drop_;
    }
}

// One noise draw feeds every turbulent band, so the bands stay correlated.
double FluidVoice::draw_noise(double open, double aux) {
    const bool active = open > EnvelopeFollower::kFloor
        || aux > EnvelopeFollower::kFloor;
    return active ? rng_.white() : 0.0;
}

double FluidVoice::shear_band(double noise, double open, double flow_mod) {
    if (open <= EnvelopeFollower::kFloor) return 0.0;
    const double mod = std::clamp(flow_mod, 0.0, 2.2);
    const double fc1 = (180.0 + 310.0 * open * (0.6 + 0.4 * mod)) * visc_scale_;
    const double fc2 =
        (460.0 + 680.0 * open * (0.55 + 0.45 * mod)) * visc_scale_;
    slosh_1_.process(noise, fc1, 1.75, sample_rate_);
    slosh_2_.process(noise, fc2, 1.85, sample_rate_);
    // Subordinate aerated spray, roughly 15 dB below the primary stream.
    spray_high_.process(noise, 1550.0, 0.707, sample_rate_);
    spray_low_.process(spray_high_.highpass(noise), 7800.0 * visc_scale_,
                       0.75, sample_rate_);
    const double spray = spray_low_.lowpass() * 0.022 * spray_visc_scale_
        * std::clamp(0.4 + 0.6 * mod, 0.0, 1.6);
    const double raw =
        0.62 * slosh_1_.bandpass() + 0.44 * slosh_2_.bandpass() + spray;
    shear_high_.process(raw, hp_cut_hz_, 0.707, sample_rate_);
    return shear_high_.highpass(raw) * open * (0.38 + 0.62 * mod) * shear_gain_;
}

// Enclosed source-cup swirl, muffled through the cup wall and without spray.
double FluidVoice::slosh_band(double noise, double aux) {
    if (aux <= EnvelopeFollower::kFloor) return 0.0;
    const double fc = (225.0 + 340.0 * aux) * visc_scale_;
    aux_slosh_.process(noise, fc, 1.50, sample_rate_);
    return aux_slosh_.bandpass() * aux * (shear_gain_ * 0.92);
}

// Quarter-wave air-column resonance of the open vessel, excited by the stream
// and the bubbles through the same wall. `air` is the free column height above
// the fill level plus the end correction of the rim.
double FluidVoice::cup_band(double bubble, double shear, int i) {
    if (mix_cup_eff_ <= 1.0e-4) return 0.0;
    const double fill = inputs_->fill_fraction
        ? std::clamp(inputs_->fill_fraction[i], 0.0, 0.90)
        : 0.0;
    const double air = std::max(cup_height_nom_ * (1.0 - fill), 0.012)
        + 0.61 * cup_radius_nom_;
    const double f1 = std::clamp(343.0 / (4.0 * air), 240.0, 2600.0);
    const double f3 = std::clamp(3.0 * f1, 720.0, 6200.0);
    const double excitation = 0.80 * bubble + 0.75 * shear;
    cup_f1_.process(excitation, f1, cup_q_eff_, sample_rate_);
    cup_f3_.process(excitation, f3, cup_q_eff_ * 0.85, sample_rate_);
    return mix_cup_eff_
        * (0.95 * cup_f1_.bandpass() + 0.24 * cup_f3_.bandpass());
}

double FluidVoice::mix_bands(double shear, double slosh, double bubble,
                             double cup, double drops) {
    const double sample = shear + slosh + bubble + cup + drops;
    return std::isfinite(sample) ? sample : 0.0;
}

}  // namespace pbr
