// The liquid voice: an SDT bubble stream plus the shear, spray,
// vessel-resonance and droplet bands that give it a physical place to happen.
#pragma once

#include <cstdint>
#include <vector>

#include "pbr_dsp.h"
#include "sdt_runtime.h"

extern "C" {
#include "SDT/SDTLiquids.h"
}

namespace pbr {

// Six droplet voices allow overlapping bubbles without audible voice stealing.
constexpr int kDropVoices = 6;

// Physical span of the modelled stream, vessel and droplets.
struct FluidBounds {
    double min_radius_m = 0.0;
    double max_radius_m = 0.0;
    double exp_radius = 0.0;
    double rise_factor = 0.0;
    double viscosity_cst = 0.0;
    double shear_gain = 0.0;
    double bubble_gain = 0.0;
    double cup_height_m = 0.0;
    double cup_radius_m = 0.0;
    double cup_q = 0.0;
    double cup_mix = 0.0;
};

// Per-sample control channels and droplet table of one render.
struct FluidInputs {
    const double *power_w = nullptr;
    const double *aux_power_w = nullptr;
    const double *flow_mod = nullptr;
    const double *bubble_rate_hz = nullptr;
    const double *fill_fraction = nullptr;
    const double *drop_times_s = nullptr;
    const double *drop_radii_m = nullptr;
    const double *drop_amps = nullptr;
    int n_drops = 0;
    int n_samples = 0;
};

// Six droplet voices, assigned round-robin, each with its own amplitude.
class DropVoices {
public:
    bool allocate();
    void trigger(double radius_m, double rise_factor, double amp);
    double dsp();

private:
    SdtOwner<SDTBubble, SDTBubble_free> voices_[kDropVoices];
    double amps_[kDropVoices] = {};
    int next_ = 0;
};

// One liquid clip: allocate the SDT objects, schedule the droplets, render.
class FluidVoice {
public:
    FluidVoice(const FluidBounds &bounds, double sample_rate, uint64_t seed);

    // Renders the whole clip; returns the C ABI status of that clip.
    int run(const FluidInputs &inputs, double *out_audio);

private:
    bool allocate();
    void configure_flows();
    void schedule_drops(const FluidInputs &inputs);
    void render(const FluidInputs &inputs, double *out);
    double render_frame(int i);
    double opening_envelope(int i);
    double aux_envelope(int i);
    void update_bubble_rates(int i);
    double bubble_stream();
    double bubble_band(double stream);
    double droplet_band(int i);
    void fire_due_drops(int i);
    double draw_noise(double open, double aux);
    double shear_band(double noise, double open, double flow_mod);
    double slosh_band(double noise, double aux);
    double cup_band(double bubble, double shear, int i);
    double mix_bands(double shear, double slosh, double bubble, double cup,
                     double drops);

    FluidBounds bounds_;
    double sample_rate_;
    XorShift64 rng_;
    double visc_scale_;
    double spray_visc_scale_;
    double hp_cut_hz_;
    double shear_gain_;
    double bubble_gain_;
    double cup_height_nom_;
    double cup_radius_nom_;
    double cup_q_eff_;
    double mix_cup_eff_;
    SdtOwner<SDTFluidFlow, SDTFluidFlow_free> flow_mid_;
    SdtOwner<SDTFluidFlow, SDTFluidFlow_free> flow_fine_;
    DropVoices drop_voices_;
    Svf bubble_low_;
    Svf bubble_high_;
    Svf slosh_1_;
    Svf slosh_2_;
    Svf spray_high_;
    Svf spray_low_;
    Svf aux_slosh_;
    Svf shear_high_;
    Svf cup_f1_;
    Svf cup_f3_;
    EnvelopeFollower open_env_;
    EnvelopeFollower aux_env_;
    const FluidInputs *inputs_ = nullptr;
    std::vector<int> drop_at_;
    std::vector<double> drop_radius_;
    std::vector<double> drop_amp_;
    int next_drop_ = 0;
};

}  // namespace pbr
