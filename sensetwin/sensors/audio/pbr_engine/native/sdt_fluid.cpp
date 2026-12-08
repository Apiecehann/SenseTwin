// C ABI of the liquid voice: argument validation and the SDT session.
#include <cmath>
#include <cstdint>

#include "fluid_voice.h"
#include "pbr_common.h"
#include "sdt_runtime.h"

namespace pbr {
namespace {

constexpr uint64_t kBenchSalt = 0x517CC1B727220A95ULL;

bool optional_finite(const double *values, size_t count) {
    return values == nullptr || finite_array(values, count);
}

bool drop_buffers_present(const FluidInputs &inputs) {
    return inputs.n_drops == 0
        || all_true({inputs.drop_times_s != nullptr,
                     inputs.drop_radii_m != nullptr,
                     inputs.drop_amps != nullptr});
}

bool drop_rows_are_finite(const FluidInputs &inputs) {
    for (int k = 0; k < inputs.n_drops; ++k) {
        const bool finite = finite_values({inputs.drop_times_s[k],
                                          inputs.drop_radii_m[k],
                                          inputs.drop_amps[k]});
        if (!finite) return false;
    }
    return true;
}

bool bounds_are_finite(const FluidBounds &bounds) {
    return finite_values({bounds.min_radius_m, bounds.max_radius_m,
                          bounds.exp_radius, bounds.rise_factor,
                          bounds.viscosity_cst, bounds.shear_gain,
                          bounds.bubble_gain, bounds.cup_height_m,
                          bounds.cup_radius_m, bounds.cup_q, bounds.cup_mix});
}

// Two phases, because the buffer scans are only safe once the sizes and the
// pointers they depend on are known to be valid.
bool fluid_arguments_are_valid(const FluidInputs &inputs,
                               const double *out_audio,
                               const FluidBounds &bounds,
                               double sample_rate) {
    if (!all_true({
            inputs.power_w != nullptr,
            inputs.flow_mod != nullptr,
            inputs.bubble_rate_hz != nullptr,
            out_audio != nullptr,
            inputs.n_samples > 0,
            inputs.n_drops >= 0,
            std::isfinite(sample_rate),
            sample_rate >= 1000.0,
            sample_rate <= 1.0e7,
            drop_buffers_present(inputs),
        })) {
        return false;
    }
    const size_t count = static_cast<size_t>(inputs.n_samples);
    return all_true({
        bounds_are_finite(bounds),
        finite_array(inputs.power_w, count),
        finite_array(inputs.flow_mod, count),
        finite_array(inputs.bubble_rate_hz, count),
        optional_finite(inputs.aux_power_w, count),
        optional_finite(inputs.fill_fraction, count),
        drop_rows_are_finite(inputs),
    });
}

}  // namespace

PBR_ABI int sdt_pbr_render_fluid_stir(
    const double *power_w,
    const double *aux_power_w,
    const double *flow_mod,
    const double *bubble_rate_hz,
    const double *fill_fraction,
    double min_radius_m,
    double max_radius_m,
    double exp_radius,
    double rise_factor,
    double viscosity_cst,
    double shear_gain,
    double bubble_gain,
    double cup_height_m,
    double cup_radius_m,
    double cup_q,
    double cup_mix,
    const double *drop_times_s,
    const double *drop_radii_m,
    const double *drop_amps,
    int n_drops,
    uint64_t seed,
    double sample_rate,
    double *out_audio,
    int n_samples
) {
    try {
        FluidInputs inputs;
        inputs.power_w = power_w;
        inputs.aux_power_w = aux_power_w;
        inputs.flow_mod = flow_mod;
        inputs.bubble_rate_hz = bubble_rate_hz;
        inputs.fill_fraction = fill_fraction;
        inputs.drop_times_s = drop_times_s;
        inputs.drop_radii_m = drop_radii_m;
        inputs.drop_amps = drop_amps;
        inputs.n_drops = n_drops;
        inputs.n_samples = n_samples;
        FluidBounds bounds;
        bounds.min_radius_m = min_radius_m;
        bounds.max_radius_m = max_radius_m;
        bounds.exp_radius = exp_radius;
        bounds.rise_factor = rise_factor;
        bounds.viscosity_cst = viscosity_cst;
        bounds.shear_gain = shear_gain;
        bounds.bubble_gain = bubble_gain;
        bounds.cup_height_m = cup_height_m;
        bounds.cup_radius_m = cup_radius_m;
        bounds.cup_q = cup_q;
        bounds.cup_mix = cup_mix;
        const bool valid =
            fluid_arguments_are_valid(inputs, out_audio, bounds, sample_rate);
        if (!valid) return -1;
        SdtSession session(sample_rate);
        sdt_bench_seed(seed ^ kBenchSalt);
        FluidVoice voice(bounds, sample_rate, seed);
        return voice.run(inputs, out_audio);
    } catch (...) {
        return -99;
    }
}

}  // namespace pbr
