// Session-free LuGre descriptor execution for the generic PBR ABI.
#include "pbr_common.h"
#include "sdt_friction_internal.h"
#include "sdt_jobs.h"

namespace pbr {
namespace {

FrictionParams make_params(const PbrLugreJob &d, double sample_rate) {
    FrictionParams params;
    params.frequency_hz = d.frequency_hz;
    params.rt60_s = d.rt60_s;
    params.modal_mass_kg = d.modal_mass_kg;
    params.gain = d.gains;
    params.n_modes = d.n_modes;
    params.k_static = d.k_static;
    params.k_dynamic = d.k_dynamic;
    params.stribeck_vel = d.stribeck_vel;
    params.break_away = d.break_away;
    params.bristle_stiffness = d.bristle_stiffness;
    params.bristle_dissipation = d.bristle_dissipation;
    params.viscosity = d.viscosity;
    params.noisiness = d.noisiness;
    params.sample_rate = sample_rate;
    return params;
}

FrictionInputs make_inputs(const PbrLugreJob &d, double *out_audio) {
    FrictionInputs inputs;
    inputs.slip_vel_m_s = d.slip_vel_m_s;
    inputs.normal_force_n = d.normal_force_n;
    inputs.out_audio = out_audio;
    inputs.n_samples = d.n_samples;
    return inputs;
}

}  // namespace

int execute_sdt_lugre_job(const PbrJob &job, double *out_audio) {
    const auto &d = job.data.lugre;
    const FrictionParams params = make_params(d, job.sample_rate);
    const FrictionInputs inputs = make_inputs(d, out_audio);
    if (!validate_friction_arguments(params, inputs)) return -1;
    return render_friction_clip_session_free(params, inputs, d.seed);
}

}  // namespace pbr
