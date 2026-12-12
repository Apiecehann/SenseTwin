// SDT-free continuous generalized-force modal tracks.
#pragma once

#include "pbr_common.h"
#include "pbr_parallel.h"

namespace pbr {

// Add one bank's listener pressure from sample-aligned generalized forces.
// Each mode row is `{frequency Hz, RT60 s, modal mass kg, radiation gain}`;
// `quad` optionally supplies the imaginary radiation gain per mode. Force
// rows are already generalized force per unit modal mass, so no impact pickup,
// mass or sample-rate conversion is applied. Listener stride is zero for one
// complex gain per mode, or `n_samples` for [mode*n_samples + sample] tracks.
// Null listener components fall back independently to the mode/quad gain.
// The caller owns `audio`; this function adds to it and leaves it unchanged
// when validation/rendering fails.
int render_principled_bank_from_tracks_impl(
    const double *modes, int n_modes, const double *quad,
    const double *listener_real, const double *listener_imag,
    int listener_stride, const double *drive_tracks, double sample_rate,
    double *audio, int n_samples,
    size_t scratch_budget = scratch_limit_bytes());

}  // namespace pbr
