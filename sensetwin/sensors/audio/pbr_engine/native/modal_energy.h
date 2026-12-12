// SDT-free object-level modal energy measurement.
#pragma once

#include "pbr_common.h"
#include "pbr_parallel.h"

namespace pbr {

// Measure one bank from zero state using the continuous-bank pole recurrence.
// Mode rows are {frequency_hz, rt60_s, modal_mass_kg, real_gain}; quad is an
// optional finite-checked imaginary radiation gain per mode. Neither radiation
// gain enters mechanical energy. radiation_resistance is nonnegative and may
// not exceed the total modal resistance implied by RT60.
// Drive rows use the continuous ABI's direct complex state increments:
// state = pole * state + drive[mode * n_samples + sample]. Physical
// generalized-force conversion belongs to the layer above this measurement.
// The real drive increment is the velocity impulse per unit modal mass;
// input work uses its trapezoidal pre/post-velocity average independently
// of the energy balance. The imaginary increment remains a direct state jump.
// Legacy state.imag is omega*q, so direct energy uses v^2 + state.imag^2;
// this empirical metric is distinct from the physical forced-ZOH ledger.
// Each output has n_samples samples and is replaced only after full success.
// Balance residual is energy - input_work + radiated + nonradiative.
int measure_principled_modal_energy_impl(
    const double *modes, int n_modes, const double *quad,
    const double *radiation_resistance, const double *drive_tracks,
    double sample_rate, double *out_energy, double *out_input_work,
    double *out_radiated_energy, double *out_nonradiative_loss,
    double *out_balance_residual, int n_samples,
    size_t scratch_budget = scratch_limit_bytes(), bool transactional = false);

}  // namespace pbr
