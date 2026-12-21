// Liquid voice state: allocation, droplet schedule and the per-clip loop. The
// spectral bands themselves live in fluid_bands.cpp.
#include "fluid_voice.h"

#include <algorithm>
#include <cmath>

namespace pbr {
namespace {

constexpr uint64_t kRngSalt = 0xA5A5F0F012345678ULL;

double viscosity_scale(double viscosity_cst) {
    const double damped = std::max(viscosity_cst, 0.8);
    return std::clamp(std::pow(damped, -0.22), 0.38, 1.10);
}

double spray_viscosity_scale(double viscosity_cst) {
    return std::pow(std::max(viscosity_cst, 0.8), -1.15);
}

// MaxRadius is configured before MinRadius because SDT clips MinRadius against
// the current MaxRadius, whose 15 mm default would truncate the span.
void configure_flow(SDTFluidFlow *flow, double lo, double hi, double exponent,
                    double depth, double rise, double threshold) {
    SDTFluidFlow_setMaxRadius(flow, hi);
    SDTFluidFlow_setMinRadius(flow, lo);
    SDTFluidFlow_setExpRadius(flow, exponent);
    SDTFluidFlow_setMinDepth(flow, depth);
    SDTFluidFlow_setMaxDepth(flow, 0.96);
    SDTFluidFlow_setExpDepth(flow, 1.0);
    SDTFluidFlow_setRiseFactor(flow, rise);
    SDTFluidFlow_setRiseCutoff(flow, threshold);
    SDTFluidFlow_setAvgRate(flow, 0.0);
}

}  // namespace

bool DropVoices::allocate() {
    for (auto &owner : voices_) {
        owner = SdtOwner<SDTBubble, SDTBubble_free>(SDTBubble_new());
        if (!owner.valid()) return false;
    }
    return true;
}

void DropVoices::trigger(double radius_m, double rise_factor, double amp) {
    const int index = next_ % kDropVoices;
    ++next_;
    amps_[index] = amp;
    const double rise = std::clamp(rise_factor * 1.10, 0.015, 0.28);
    SDTBubble *bubble = voices_[index].get();
    SDTBubble_setRadius(bubble, std::clamp(radius_m, 0.0008, 0.0100));
    SDTBubble_setDepth(bubble, 0.80);
    SDTBubble_setRiseFactor(bubble, rise);
    SDTBubble_trigger(bubble);
    SDTBubble_normAmp(bubble);
}

double DropVoices::dsp() {
    double sum = 0.0;
    for (int v = 0; v < kDropVoices; ++v) {
        sum += SDTBubble_dsp(voices_[v].get()) * amps_[v];
    }
    return sum;
}

FluidVoice::FluidVoice(const FluidBounds &bounds, double sample_rate,
                       uint64_t seed)
    : bounds_(bounds),
      sample_rate_(sample_rate),
      rng_(seed ^ kRngSalt),
      visc_scale_(viscosity_scale(bounds.viscosity_cst)),
      spray_visc_scale_(spray_viscosity_scale(bounds.viscosity_cst)),
      hp_cut_hz_(165.0 * std::clamp(visc_scale_ * 1.45, 0.55, 1.0)),
      shear_gain_(bounds.shear_gain),
      bubble_gain_(bounds.bubble_gain),
      cup_height_nom_(std::clamp(bounds.cup_height_m, 0.040, 0.280)),
      cup_radius_nom_(std::clamp(bounds.cup_radius_m, 0.015, 0.160)),
      cup_q_eff_(std::clamp(bounds.cup_q, 2.2, 6.8)),
      mix_cup_eff_(std::clamp(bounds.cup_mix, 0.0, 0.78)) {
    open_env_.set_times(0.010, 0.042, sample_rate_);
    aux_env_.set_times(0.018, 0.060, sample_rate_);
    bubble_low_.configure(5800.0 * visc_scale_, 0.72, sample_rate_);
    bubble_high_.configure(140.0, 0.707, sample_rate_);
    spray_high_.configure(1550.0, 0.707, sample_rate_);
    spray_low_.configure(7800.0 * visc_scale_, 0.75, sample_rate_);
    shear_high_.configure(hp_cut_hz_, 0.707, sample_rate_);
}

int FluidVoice::run(const FluidInputs &inputs, double *out_audio) {
    if (!allocate()) return -2;
    schedule_drops(inputs);
    render(inputs, out_audio);
    const size_t count = static_cast<size_t>(inputs.n_samples);
    return finite_array(out_audio, count) ? 0 : -4;
}

bool FluidVoice::allocate() {
    using Flow = SdtOwner<SDTFluidFlow, SDTFluidFlow_free>;
    flow_mid_ = Flow(SDTFluidFlow_new(128));
    flow_fine_ = Flow(SDTFluidFlow_new(160));
    if (!all_true({flow_mid_.valid(), flow_fine_.valid()})) return false;
    configure_flows();
    return drop_voices_.allocate();
}

void FluidVoice::configure_flows() {
    const double lo = std::clamp(bounds_.min_radius_m, 0.00055, 0.025);
    const double hi = std::clamp(bounds_.max_radius_m, lo + 0.0003, 0.035);
    const double exponent = std::clamp(bounds_.exp_radius, 0.6, 5.0);
    const double rise = std::clamp(bounds_.rise_factor, 0.02, 0.34);
    const double fine_rise =
        std::clamp(bounds_.rise_factor * 1.25, 0.04, 0.32);
    configure_flow(flow_mid_.get(), lo, hi, exponent, 0.18, rise, 0.35);
    configure_flow(flow_fine_.get(), 0.00038, 0.00145, 2.6, 0.25, fine_rise,
                   0.30);
}

// Drops outside the clip and pre-clipped sentinels leave the schedule, so the
// render loop only has to fire the ones that are due.
void FluidVoice::schedule_drops(const FluidInputs &inputs) {
    for (int k = 0; k < inputs.n_drops; ++k) {
        const double position = inputs.drop_times_s[k] * sample_rate_;
        const bool inside = all_true({inputs.drop_times_s[k] >= 0.0,
                                      std::isfinite(position),
                                      position < inputs.n_samples});
        if (!inside) continue;
        // Undo one ulp of error in an exact sample -> seconds round trip.
        const double at = std::ceil(std::nextafter(position, 0.0));
        drop_at_.push_back(static_cast<int>(at));
        drop_radius_.push_back(inputs.drop_radii_m[k]);
        drop_amp_.push_back(inputs.drop_amps[k]);
    }
}

void FluidVoice::render(const FluidInputs &inputs, double *out) {
    inputs_ = &inputs;
    for (int i = 0; i < inputs.n_samples; ++i) {
        out[i] = render_frame(i);
    }
}

// Bands are summed in a fixed order so a clip renders identically twice.
double FluidVoice::render_frame(int i) {
    const double open = opening_envelope(i);
    const double aux = aux_envelope(i);
    update_bubble_rates(i);
    const double bubble = bubble_band(bubble_stream());
    const double drops = droplet_band(i);
    const double noise = draw_noise(open, aux);
    const double shear = shear_band(noise, open, inputs_->flow_mod[i]);
    const double slosh = slosh_band(noise, aux);
    const double cup = cup_band(bubble, shear, i);
    return mix_bands(shear, slosh, bubble, cup, drops);
}

}  // namespace pbr
