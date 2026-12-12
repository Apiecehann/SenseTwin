// Internal LuGre parameter records and session-free render operations.
#pragma once

#include <cstdint>

namespace pbr {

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

struct FrictionInputs {
    const double *slip_vel_m_s = nullptr;
    const double *normal_force_n = nullptr;
    double *out_audio = nullptr;
    int n_samples = 0;
};

bool validate_friction_arguments(const FrictionParams &params,
                                 const FrictionInputs &inputs);
int render_friction_clip(const FrictionParams &params,
                         const FrictionInputs &inputs, uint64_t seed);
int render_friction_clip_session_free(const FrictionParams &params,
                                      const FrictionInputs &inputs,
                                      uint64_t seed);

}  // namespace pbr
