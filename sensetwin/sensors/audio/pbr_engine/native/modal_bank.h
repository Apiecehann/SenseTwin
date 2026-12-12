// Complex modal bank: exact damped poles driven by the per-event contact
// pulses, with optional Rayleigh quadrature radiation.
#pragma once

#include "pbr_common.h"
#include "pbr_parallel.h"

namespace pbr {

// Renders one body's modal bank into `audio`. Each mode row carries frequency,
// RT60, modal mass and the real part of one complex radiation gain; `quad`
// optionally carries its imaginary part (the acceleration/omega channel), in
// which case its length is `n_modes`. The rendered pressure is
// `Re(g) v + Im(g) a/omega`; a zero imaginary part is the legacy velocity-only
// readout. Event `e` drives the bank through its own pickup row of `n_modes`
// gains and a pulse train of `stride` samples at `pulses + e*stride`, starting
// at sample `start[e]` and spanning `length[e]`.
//
// Precondition: `modes`, `pulses`, `start` and `length` are readable, and when
// `n_modes` is positive so is `pickup`. `listener_stride` is zero for one
// complex gain per mode, or `n_samples` for [mode*n_samples + sample] tracks.
// Null listener components contribute zero. `listener_readout` selects the
// listener readout even when both components are null; otherwise two null
// components select the legacy radiation gain.
int render_modal_bank(const double *modes, int n_modes, const double *quad,
                       const double *listener_real, const double *listener_imag,
                       int listener_stride, bool listener_readout,
                       const double *pickup, int n_events,
                       const int *start, const int *length,
                       const double *pulses, int stride,
                       const double *seating_decay,
                       double sample_rate, double *audio, int n_samples,
                       size_t scratch_budget = scratch_limit_bytes());

}  // namespace pbr
