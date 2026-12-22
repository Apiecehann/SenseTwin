#pragma once

namespace pbr::response {

enum Diagnostic {
    interval_trials = 8, reduced_trials, entry_retry, forced,
    port_limit, refresh_limit, endpoint_residual, diagnostic_width
};

struct Dimensions {
    int count, modes, dof, cavity, poles, samples, policy;
};

// Policy bit 0 retries first entry, bit 1 forces full propagation.
// Caller supplies private staging buffers. Return signed 1-based sample
// on failure (negative for a missed crossing), zero on success.
int drive(double *whole, const double *half, int model_size,
          double *state, const double *params, const double *inputs,
          double *rows, Dimensions dims,
          double *diagnostics = nullptr) noexcept;

}  // namespace pbr::response
