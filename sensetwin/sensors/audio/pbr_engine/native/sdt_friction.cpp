// Friction voice: an SDT LuGre contact pair between a velocity-driven guide and
// a modal body, band-limited into radiated pressure.
#include <algorithm>
#include <cmath>
#include <cstdint>

#include "pbr_common.h"
#include "pbr_dsp.h"
#include "sdt_runtime.h"

extern "C" {
#include "SDT/SDTInteractors.h"
}

namespace pbr {
namespace {

// Below this normal force the contact is separated, not lightly loaded.
constexpr double kSeparationFloor = 1.0e-7;
// Right-hand side of the radiation highpass; the panel radiates above it.
constexpr double kRadiationCutoffHz = 185.0;
// Decay of the quasi-static force estimate that separates sticking from slip.
constexpr double kQuasiStaticSeconds = 0.004;
constexpr uint64_t kBenchSalt = 0x3C6EF372FE94F82BULL;

// Modal and LuGre parameters of one friction render.
struct FrictionParams {
    const double *frequency_hz = nullptr;
    const double *rt60_s = nullptr;
    const double *modal_mass_kg = nullptr;
    const double *gain = nullptr;
    int n_modes = 0;
    double k_static = 0.0;
    double k_dynamic = 0.0;
    double stribeck_vel = 0.0;
    double break_away = 0.0;
    double bristle_stiffness = 0.0;
    double bristle_dissipation = 0.0;
    double viscosity = 0.0;
    double noisiness = 0.0;
    double sample_rate = 0.0;
};

// Per-sample contact drive and the clip buffer it fills.
struct FrictionInputs {
    const double *slip_vel_m_s = nullptr;
    const double *normal_force_n = nullptr;
    double *out_audio = nullptr;
    int n_samples = 0;
};

bool mode_rows_are_positive(const FrictionParams &params) {
    for (int k = 0; k < params.n_modes; ++k) {
        const bool positive = all_true({params.frequency_hz[k] > 0.0,
                                        params.rt60_s[k] > 0.0,
                                        params.modal_mass_kg[k] > 0.0});
        if (!positive) return false;
    }
    return true;
}

bool friction_arguments_are_valid(const FrictionParams &params,
                                  const FrictionInputs &inputs) {
    if (!all_true({
            params.frequency_hz != nullptr,
            params.rt60_s != nullptr,
            params.modal_mass_kg != nullptr,
            params.gain != nullptr,
            inputs.slip_vel_m_s != nullptr,
            inputs.normal_force_n != nullptr,
            inputs.out_audio != nullptr,
            params.n_modes >= 1,
            params.n_modes <= 128,
            inputs.n_samples >= 1,
            std::isfinite(params.sample_rate),
            params.sample_rate >= 1000.0,
            params.sample_rate <= 1.0e7,
        })) {
        return false;
    }
    const size_t modes = static_cast<size_t>(params.n_modes);
    const size_t samples = static_cast<size_t>(inputs.n_samples);
    return all_true({
        finite_values({params.k_static, params.k_dynamic, params.stribeck_vel,
                       params.break_away, params.bristle_stiffness,
                       params.bristle_dissipation, params.viscosity,
                       params.noisiness}),
        params.k_static >= 0.0,
        params.k_dynamic >= 0.0,
        finite_array(params.frequency_hz, modes),
        finite_array(params.rt60_s, modes),
        finite_array(params.modal_mass_kg, modes),
        finite_array(params.gain, modes),
        finite_array(inputs.slip_vel_m_s, samples),
        finite_array(inputs.normal_force_n, samples),
        mode_rows_are_positive(params),
    });
}

// Both Coulomb coefficients zero is a frictionless contact: silence, not a
// render. This is checked before any SDT object exists.
bool friction_is_silent(const FrictionParams &params) {
    return params.k_static == 0.0 && params.k_dynamic == 0.0;
}

class FrictionVoice {
public:
    FrictionVoice(const FrictionParams &params, double sample_rate);

    // Allocates, configures and renders; returns the C ABI status of the clip.
    int run(const FrictionInputs &inputs);

private:
    bool allocate();
    void configure();
    void render(const FrictionInputs &inputs);
    double render_frame(int i);
    void separate();
    void load(double slip_vel, double normal_force);
    double radiated_velocity();

    FrictionParams params_;
    SdtOwner<SDTResonator, SDTResonator_free> guide_;
    SdtOwner<SDTResonator, SDTResonator_free> body_;
    SdtOwner<SDTInteractor, SDTFriction_free> contact_;
    Svf radiation_high_;
    double alpha_dc_ = 0.0;
    double cap_slope_ = 0.0;
    double quasi_static_ = 0.0;
    FrictionInputs inputs_;
};

FrictionVoice::FrictionVoice(const FrictionParams &params, double sample_rate)
    : params_(params),
      alpha_dc_(1.0 - std::exp(-1.0 / (kQuasiStaticSeconds * sample_rate))) {}

int FrictionVoice::run(const FrictionInputs &inputs) {
    if (!allocate()) return -2;
    configure();
    render(inputs);
    return finite_array(inputs.out_audio,
                        static_cast<size_t>(inputs.n_samples)) ? 0 : -4;
}

void FrictionVoice::render(const FrictionInputs &inputs) {
    inputs_ = inputs;
    for (int i = 0; i < inputs.n_samples; ++i) {
        inputs.out_audio[i] = render_frame(i);
    }
}

bool FrictionVoice::allocate() {
    guide_ = SdtOwner<SDTResonator, SDTResonator_free>(SDTResonator_new(1, 1));
    body_ = SdtOwner<SDTResonator, SDTResonator_free>(
        SDTResonator_new(params_.n_modes, 1));
    contact_ = SdtOwner<SDTInteractor, SDTFriction_free>(SDTFriction_new());
    return all_true({guide_.valid(), body_.valid(), contact_.valid()});
}

void FrictionVoice::configure() {
    configure_velocity_source(guide_.get());
    configure_modes(body_.get(), params_.frequency_hz, params_.rt60_s,
                    params_.modal_mass_kg, params_.gain, params_.n_modes,
                    params_.sample_rate);
    SDTInteractor *friction = contact_.get();
    const double ks = std::clamp(params_.k_static, 0.0, 1.2);
    const double kd = std::clamp(params_.k_dynamic, 0.0, ks);
    SDTInteractor_setFirstResonator(friction, guide_.get());
    SDTInteractor_setSecondResonator(friction, body_.get());
    SDTInteractor_setFirstPoint(friction, 0);
    SDTInteractor_setSecondPoint(friction, 0);
    SDTFriction_setStaticCoefficient(friction, ks);
    SDTFriction_setDynamicCoefficient(friction, kd);
    SDTFriction_setStribeckVelocity(friction,
                                    std::max(params_.stribeck_vel, 0.003));
    SDTFriction_setBreakAway(friction,
                             std::clamp(params_.break_away, 0.02, 0.95));
    SDTFriction_setStiffness(
        friction, std::clamp(params_.bristle_stiffness, 20.0, 2.5e5));
    SDTFriction_setDissipation(
        friction, std::clamp(params_.bristle_dissipation, 0.2, 5.0e3));
    SDTFriction_setViscosity(friction, std::max(params_.viscosity, 0.0));
    SDTFriction_setNoisiness(friction,
                             std::clamp(params_.noisiness, 0.0, 1.0));
    cap_slope_ = 2.5 * std::max(ks, kd);
}

double FrictionVoice::render_frame(int i) {
    const double normal = std::max(inputs_.normal_force_n[i], 0.0);
    if (normal <= kSeparationFloor) {
        separate();
    } else {
        load(inputs_.slip_vel_m_s[i], normal);
    }
    SDTResonator_dsp(body_.get());
    return radiated_velocity();
}

// True separation. The contact is still evaluated at zero normal force so SDT
// resets the bristle displacement instead of keeping it frozen.
void FrictionVoice::separate() {
    quasi_static_ *= 0.98;
    SDTResonator_setVelocity(guide_.get(), 0, 0.0);
    SDTFriction_setNormalForce(contact_.get(), 0.0);
    (void)SDTInteractor_computeForce(contact_.get());
    SDTResonator_applyForce(body_.get(), 0, 0.0);
}

// Loaded contact, including a stationary guide while the body still rings.
void FrictionVoice::load(double slip_vel, double normal_force) {
    SDTResonator_setVelocity(guide_.get(), 0, slip_vel);
    SDTFriction_setNormalForce(contact_.get(), normal_force);
    const double raw = SDTInteractor_computeForce(contact_.get());
    const double bounded = std::isfinite(raw) ? raw : 0.0;
    const double cap = cap_slope_ * normal_force + 0.5;
    const double force = std::clamp(bounded, -cap, cap);
    quasi_static_ += alpha_dc_ * (force - quasi_static_);
    const double dynamic = force - quasi_static_;
    SDTResonator_applyForce(body_.get(), 0, -dynamic);
}

double FrictionVoice::radiated_velocity() {
    const double velocity = SDTResonator_getVelocity(body_.get(), 0);
    const double bounded = std::isfinite(velocity) ? velocity : 0.0;
    radiation_high_.process(bounded, kRadiationCutoffHz, 0.707,
                            params_.sample_rate);
    return radiation_high_.highpass(bounded);
}

// A frictionless contact renders as a silent clip rather than as a render, and
// the decision precedes any SDT object.
int render_friction_clip(const FrictionParams &params,
                         const FrictionInputs &inputs, uint64_t seed) {
    if (friction_is_silent(params)) {
        std::fill_n(inputs.out_audio, static_cast<size_t>(inputs.n_samples),
                    0.0);
        return 0;
    }
    SdtSession session(params.sample_rate);
    sdt_bench_seed(seed ^ kBenchSalt);
    FrictionVoice voice(params, params.sample_rate);
    return voice.run(inputs);
}

}  // namespace

PBR_ABI int sdt_pbr_render_lugre_friction(
    const double *freq_hz,
    const double *rt60_s,
    const double *modal_mass_kg,
    const double *gains,
    int n_modes,
    double k_static,
    double k_dynamic,
    double stribeck_vel,
    double break_away,
    double bristle_stiffness,
    double bristle_dissipation,
    double viscosity,
    double noisiness,
    uint64_t seed,
    double sample_rate,
    const double *slip_vel_m_s,
    const double *normal_force_n,
    double *out_audio,
    int n_samples
) {
    try {
        FrictionParams params;
        params.frequency_hz = freq_hz;
        params.rt60_s = rt60_s;
        params.modal_mass_kg = modal_mass_kg;
        params.gain = gains;
        params.n_modes = n_modes;
        params.k_static = k_static;
        params.k_dynamic = k_dynamic;
        params.stribeck_vel = stribeck_vel;
        params.break_away = break_away;
        params.bristle_stiffness = bristle_stiffness;
        params.bristle_dissipation = bristle_dissipation;
        params.viscosity = viscosity;
        params.noisiness = noisiness;
        params.sample_rate = sample_rate;
        FrictionInputs inputs;
        inputs.slip_vel_m_s = slip_vel_m_s;
        inputs.normal_force_n = normal_force_n;
        inputs.out_audio = out_audio;
        inputs.n_samples = n_samples;
        if (!friction_arguments_are_valid(params, inputs)) return -1;
        return render_friction_clip(params, inputs, seed);
    } catch (...) {
        return -99;
    }
}

}  // namespace pbr
