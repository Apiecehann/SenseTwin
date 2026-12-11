// Runtime support for the optional SDT-backed voices.
#include "sdt_runtime.h"

namespace pbr {
namespace {

// SDT keeps the process-global sample rate in SDTCommon.c. This mutex
// serialises bridge renders only within the current pbr_sdt DSO image.
std::mutex g_sdt_mutex;

}  // namespace

SdtSession::SdtSession(double sample_rate) : lock_(g_sdt_mutex) {
    SDT_setSampleRate(sample_rate);
}

SdtSession::~SdtSession() = default;

void configure_modes(SDTResonator *resonator, const double *frequency_hz,
                     const double *rt60_s, const double *modal_mass_kg,
                     const double *gain, int n_modes, double sample_rate) {
    for (int k = 0; k < n_modes; ++k) {
        const double hz = std::clamp(frequency_hz[k], 30.0, 0.44 * sample_rate);
        const double mass = std::max(modal_mass_kg[k], 5.0e-4);
        const double decay = sdt_decay_from_rt60(rt60_s[k], 2.0e-4);
        SDTResonator_setFrequency(resonator, k, hz);
        SDTResonator_setDecay(resonator, k, decay);
        SDTResonator_setWeight(resonator, k, mass);
        SDTResonator_setGain(resonator, 0, k, std::max(gain[k], 1.0e-9));
    }
    SDTResonator_setFragmentSize(resonator, 1.0);
    SDTResonator_setActiveModes(resonator, n_modes);
}

void configure_velocity_source(SDTResonator *resonator) {
    SDTResonator_setFrequency(resonator, 0, 0.0);
    SDTResonator_setDecay(resonator, 0, 0.0);
    SDTResonator_setWeight(resonator, 0, 1.0);
    SDTResonator_setGain(resonator, 0, 0, 1.0);
    SDTResonator_setFragmentSize(resonator, 1.0);
    SDTResonator_setActiveModes(resonator, 1);
}

}  // namespace pbr
