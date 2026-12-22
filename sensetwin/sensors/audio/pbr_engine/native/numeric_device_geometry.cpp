// Prepare current receiver coordinates and validate propagation bounds.
#include "job_numeric.hpp"
#include "pbr_common.h"

namespace pbr {
namespace {
using Job = const PbrNumericJob &;

double squared(double x) { return x*x; }

double norm(const double *a, const double *b) {
    return std::sqrt(squared(a[0]-b[0]) + squared(a[1]-b[1])
                     + squared(a[2]-b[2]));
}

bool distance_layout(Job j) {
    if (j.n_params != 2) return false;
    const double n = j.params[0];
    const double m = j.n_input / 3. - n;
    return all_true({n > 0, m > 0, std::trunc(n) == n, j.n_input % 3 == 0,
                     n*m == j.n_output, std::isfinite(j.params[1])});
}

bool distances(Job j, int n, double *out) {
    const int m = j.n_input / 3 - n;
    const double *receivers = j.input + 3*n;
    for (int i = 0; i < j.n_output; ++i) {
        const double d = norm(j.input + 3*(i/m), receivers + 3*(i%m));
        if (!all_true({d > 0., std::isfinite(d)})) return false;
        out[i] = std::max(d, j.params[1]);
    }
    return true;
}

int current(Job j, double *out) {
    if (!distance_layout(j)) return -1;
    // A zero marker requests rejection even with a positive distance floor.
    if (!distances(j, static_cast<int>(j.params[0]), out))
        std::fill_n(out, j.n_output, 0.);
    return 0;
}

int subsonic(Job j, double *out) {
    if (!all_true({j.n_params == 3, j.n_input % 3 == 0, j.n_output == 1,
                   finite_array(j.input, j.n_input)})) return -1;
    constexpr double zero[] = {0., 0., 0.};
    double radius = 0.;
    for (int i = 0; i < j.n_input; i += 3)
        radius = std::max(radius, norm(j.input + i, zero));
    auto p = j.params;
    out[0] = (p[0] + p[1]*radius) / p[2] < 1.;
    return 0;
}

void rotate(const double *x, const double *p, double *out) {
    for (int i = 0; i < 3; ++i) {
        out[i] = (x[0]-p[0])*p[i+3] + (x[1]-p[1])*p[i+6]
                 + (x[2]-p[2])*p[i+9];
    }
}

int local(Job j, double *out) {
    if (!all_true({j.n_params == 12, j.n_input % 3 == 0,
                   j.n_output == j.n_input})) return -1;
    for (int i = 0; i < j.n_input; i += 3)
        rotate(j.input + i, j.params, out + i);
    return 0;
}

int floor_distance(Job j, double *out) {
    if (!all_true({j.n_params == 1, j.n_input == j.n_output})) return -1;
    for (int i = 0; i < j.n_input; ++i)
        out[i] = std::max(j.input[i], j.params[0]);
    return 0;
}

NumericRegistration current_op(703, current);
NumericRegistration speed_op(704, subsonic);
NumericRegistration local_op(705, local);
NumericRegistration floor_op(706, floor_distance);
}  // namespace
}  // namespace pbr
