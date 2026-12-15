// SDT-free forced modal pressure and object-level energy measurement.
#pragma once

#include "pbr_common.h"
#include "pbr_parallel.h"

namespace pbr {

// Physical acceleration tracks are u=F/m in m/s^2, sampled at the start of
// each zero-order-hold interval. Simultaneous forces must be summed into u
// before this call. Optional initial_q/initial_v carry [q,v] across windows;
// null components start at zero. Listener stride is zero for fixed per-mode
// gains or n_samples for [mode*n_samples+sample] tracks; null real/imaginary
// components fall back independently to the mode row/quad. Pressure includes
// the direct u/omega term. Audio is additive; all five energy outputs have
// n_samples samples. Forced residual subtracts the initial stored energy.
int render_principled_bank_from_forcing_impl(
    const double *modes, int n_modes, const double *quad,
    const double *initial_q, const double *initial_v,
    const double *listener_real, const double *listener_imag,
    int listener_stride, const double *forcing_tracks, double sample_rate,
    double *out_audio, double *final_q, double *final_v, int n_samples,
    size_t scratch_budget = scratch_limit_bytes());

int measure_principled_modal_energy_forced_impl(
    const double *modes, int n_modes, const double *quad,
    const double *initial_q, const double *initial_v,
    const double *radiation_resistance, const double *forcing_tracks,
    double sample_rate, double *out_energy, double *out_input_work,
    double *out_radiated_energy, double *out_nonradiative_loss,
    double *out_balance_residual, int n_samples,
    size_t scratch_budget = scratch_limit_bytes(), bool transactional = false);

// Streaming fixed-size summary of the same forced ZOH/PSD energy ledger.
// forcing_tracks is [mode*n_samples+sample]; allowance_tracks is a 1D
// cumulative mechanical-work upper bound with n_samples entries. out_summary
// is [final_vibration, final_input_work, final_radiated, final_loss,
// max_abs_residual, max_abs_vibration, max_abs_work, max_abs_radiated,
// max_abs_loss, max_work_ratio]. The ratio considers work > allowance > 0
// and is 1 when no sample qualifies.
int measure_principled_modal_energy_forced_summary_impl(
    const double *modes, int n_modes, const double *quad,
    const double *initial_q, const double *initial_v,
    const double *radiation_resistance, const double *forcing_tracks,
    const double *allowance_tracks, double sample_rate,
    double *out_summary, int n_samples,
    size_t scratch_budget = scratch_limit_bytes());

// Versioned sparse object-audit entry: disjoint sorted intervals share one
// continuous modal state. Silent gaps use exact ZOH advancement and analytic
// speed integrals, without materializing or scanning zero-filled drive. The
// output is the same ten-value summary as the dense entry; tail_samples adds
// unforced decay after the final interval.
int measure_principled_modal_energy_sparse_summary_impl(
    const double *modes, int n_modes, const double *quad,
    const double *initial_q, const double *initial_v,
    const double *radiation_resistance, const double *forcing_tracks,
    const double *allowance_tracks, const int *interval_offsets,
    const int *interval_lengths, int n_intervals, int n_drive_samples,
    int tail_samples, double sample_rate, double *out_summary,
    size_t scratch_budget = scratch_limit_bytes());

// Same single-pass ledger, with cumulative signed input work at each sorted
// sample boundary. Boundaries lie in [0, n_samples] and duplicates are legal.
// Zero checkpoints permit null checkpoint buffers. Validation and rendering
// failures write neither summary nor checkpoint outputs.
int measure_forced_summary_checkpoints_impl(
    const double *modes, int n_modes, const double *quad,
    const double *initial_q, const double *initial_v,
    const double *radiation_resistance, const double *forcing_tracks,
    const double *allowance_tracks, double sample_rate,
    double *out_summary, int n_samples, const int *checkpoints,
    int n_checkpoints, double *out_checkpoint_work,
    size_t scratch_budget = scratch_limit_bytes());

}  // namespace pbr
