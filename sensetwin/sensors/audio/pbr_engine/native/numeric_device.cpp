// Host preparation for FP64 Warp kernels.
#include "job_numeric.hpp"
#include "pbr_common.h"
#include "forced_mode.hpp"

namespace pbr {
namespace {
using Job = const PbrNumericJob &;

bool layout(Job j, int params) {
    if (j.n_params != params) return false;
    return finite_array(j.params, params);
}

int generate_grid(Job j, double *out);

int clock_grid(Job j, double *out) {
    if (!layout(j, 1)) return -1;
    if (!all_true({j.n_input == 0, j.params[0] > 0})) return -1;
    return generate_grid(j, out);
}

int generate_grid(Job j, double *out) {
    for (int i = 0; i < j.n_output; ++i) out[i] = i / j.params[0];
    return 0;
}

int lugre(Job j, double *out) {
    if (!layout(j, 9)) return -1;
    auto p = j.params;
    if (!all_true({j.n_input == 0, j.n_output == 10,
                   in_range(p[0], 1000., 1e7), p[1] >= 0, p[2] >= 0,
                   p[8] == 0})) return -1;
    const double ks = std::min(p[1], 1.2);
    out[0] = p[0];
    out[1] = 1. - std::exp(-1. / (0.004 * p[0]));
    out[2] = ks;
    out[3] = std::min(ks, 1.);
    out[4] = std::min(p[2], out[3]);
    out[5] = std::max(p[3], 0.003);
    out[6] = std::clamp(p[4], 0.02, 0.95);
    out[7] = std::clamp(p[5], 20., 2.5e5);
    out[8] = std::clamp(p[6], 0.2, 5.e3);
    out[9] = std::max(p[7], 0.);
    return 0;
}

bool coefficients(const double *row, double rate, double *out) {
    ForcedMode mode;
    mode.omega = 2. * pi * row[0];
    mode.gamma = ln1000() / row[1];
    if (!all_true({row[0] > 0., row[0] < 0.5 * rate, row[1] > 0.,
                   row[2] > 0., finite_array(row, 4),
                   std::isfinite(2. * row[2] * mode.gamma)})) return false;
    zoh_matrix(mode, 1. / rate, out, out + 4, out + 5);
    out[6] = mode.omega;
    out[7] = mode.gamma;
    return finite_array(out, 8);
}

bool forced_layout(Job j) {
    if (!layout(j, 1)) return false;
    return all_true({j.n_input % 4 == 0, 2LL * j.n_input == j.n_output,
                     j.params[0] > 0., j.params[0] <= 1.e7});
}

int pack_modes(Job j, double *out) {
    for (int i = 0; i < j.n_input; i += 4) {
        if (!coefficients(j.input + i, j.params[0], out + 2*i)) return -1;
    }
    return 0;
}

int forced(Job j, double *out) {
    if (!forced_layout(j)) return -1;
    return pack_modes(j, out);
}

int free_step(Job j, double *out) {
    if (!layout(j, 3)) return -1;
    const auto p = j.params;
    if (!all_true({j.n_input == 0, j.n_output == 4, p[0] > 0.,
                   p[1] >= 0., p[2] >= 0.})) return -1;
    ForcedMode mode{p[0], p[1]};
    double matrix[4], q, v;
    zoh_matrix(mode, p[2], matrix, &q, &v);
    out[0] = matrix[0];
    out[1] = matrix[1];
    out[2] = matrix[3];
    out[3] = -q * (mode.omega * mode.omega);
    return 0;
}

NumericRegistration free_op(709, free_step);
NumericRegistration grid_op(700, clock_grid);
NumericRegistration lugre_op(701, lugre);
NumericRegistration forced_op(702, forced);
}  // namespace
}  // namespace pbr
