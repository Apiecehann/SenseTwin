// Exact principled modal impact kernel: Hunt-Crossley contact pulses,
// causal linear-phase decimation and the complex Rayleigh modal bank.
// Independent of SDT (no external SDK, no global sample-rate state).
#pragma once

#include <cstddef>

#if defined(_WIN32)
#  define PBR_ABI extern "C" __declspec(dllexport)
#else
#  define PBR_ABI extern "C" __attribute__((visibility("default")))
#endif

namespace pbr {
// Render both modal banks for one plan. Returns 0 on success, negative on
// rejected input. See principled_exports.cpp for the C ABI of this kernel.
int render_principled_impacts_impl(
    const double *modes_a, int n_modes_a, const double *quad_a,
    const double *ev_pickup_a,
    const double *modes_b, int n_modes_b, const double *quad_b,
    const double *ev_pickup_b,
    const double *events, int n_events, const double *seating_decay,
    double sample_rate, double *out_audio, double *out_force,
    double *out_dforce_dt, double *event_force, double *event_dforce_dt,
    int pulse_stride, int n_samples);

}  // namespace pbr
