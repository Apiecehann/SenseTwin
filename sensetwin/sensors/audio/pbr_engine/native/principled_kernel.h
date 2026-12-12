// Orchestration of the SDT-free principled impact kernel: validate one impact
// plan, render its contact pulses, then drive both modal banks.
//
// The kernel owns no state and reads no globals, so it can be called from any
// thread; job_execute.cpp submits these operations through the generic ABI.
#pragma once

#include "continuous_bank.h"
#include "pbr_common.h"

namespace pbr {

// Render both modal banks for one plan. Returns 0 on success and a negative
// code on rejected input.
//
// Each mode row is `{frequency Hz, RT60 s, modal mass kg, radiation gain}`.
// Event rows are `{time s, approach velocity m/s, effective mass kg,
// Hunt-Crossley stiffness, Hunt-Crossley dissipation, contact duration s}`.
// `quad_a`/`quad_b` optionally supply the quadrature radiation gain per mode.
int render_principled_impacts_impl(
    const double *modes_a, int n_modes_a, const double *quad_a,
    const double *ev_pickup_a,
    const double *modes_b, int n_modes_b, const double *quad_b,
    const double *ev_pickup_b,
    const double *events, int n_events, const double *seating_decay,
    double sample_rate, double *out_audio, double *out_force,
    double *out_dforce_dt, double *event_force, double *event_dforce_dt,
    int pulse_stride, int n_samples,
    const double *listener_real_a = nullptr,
    const double *listener_imag_a = nullptr,
    const double *listener_real_b = nullptr,
    const double *listener_imag_b = nullptr,
    int listener_stride = 0, bool listener_readout = false,
    size_t scratch_budget = scratch_limit_bytes());

// Add one bank's pressure from read-only precomputed pulses. The caller clears
// audio; this function never changes pulses or force/derivative tables.
int render_principled_bank_from_pulses_impl(
    const double *modes, int n_modes, const double *quad,
    const double *listener_real, const double *listener_imag,
    int listener_stride, const double *pickup, const double *events,
    int n_events, const double *seating_decay, double sample_rate,
    double *audio, const double *pulses, int pulse_stride, int n_samples,
    size_t scratch_budget = scratch_limit_bytes());

// Render only the per-event Hunt-Crossley force and derivative tables. No
// clip audio/force buffers, modal banks or seating envelope are accessed.
int prepare_principled_impact_pulses_impl(
    const double *events, int n_events, double sample_rate,
    double *out_pulses, double *out_derivatives, int pulse_stride,
    int n_samples, size_t scratch_budget = scratch_limit_bytes());

}  // namespace pbr
