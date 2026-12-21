// Payloads for the two SDT kernels.
#pragma once
#include <stdint.h>

typedef struct PbrFluidJob {
    const double *power_w;
    const double *aux_power_w;
    const double *flow_mod;
    const double *bubble_rate_hz;
    const double *fill_fraction;
    double min_radius_m;
    double max_radius_m;
    double exp_radius;
    double rise_factor;
    double viscosity_cst;
    double shear_gain;
    double bubble_gain;
    double cup_height_m;
    double cup_radius_m;
    double cup_q;
    double cup_mix;
    const double *drop_times_s;
    const double *drop_radii_m;
    const double *drop_amps;
    int32_t n_drops;
    uint64_t seed;
    double *out_audio;
    int32_t n_samples;
} PbrFluidJob;
typedef struct PbrLugreJob {
    const double *frequency_hz;
    const double *rt60_s;
    const double *modal_mass_kg;
    const double *gains;
    int32_t n_modes;
    double k_static;
    double k_dynamic;
    double stribeck_vel;
    double break_away;
    double bristle_stiffness;
    double bristle_dissipation;
    double viscosity;
    double noisiness;
    uint64_t seed;
    const double *slip_vel_m_s;
    const double *normal_force_n;
    double *out_audio;
    int32_t n_samples;
} PbrLugreJob;
