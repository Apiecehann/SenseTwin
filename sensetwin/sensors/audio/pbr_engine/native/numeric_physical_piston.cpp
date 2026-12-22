// Baffled circular piston impedance.
#include "job_numeric.hpp"
#include "pbr_common.h"

namespace pbr {
namespace {
// H1(x) = Y1(x) + 2/pi integral exp(-t) hypot(1,t/x) dt.
// Composite Simpson on the exponentially small tail and smooth core.
double large_h1(double x) {
    constexpr int count = 2048;
    constexpr double step = 40. / count;
    double sum = 1.;
    for (int i = 1; i < count; ++i) {
        double t = i * step;
        sum += (2 + 2*(i%2)) * std::exp(-t) * std::hypot(1., t/x);
    }
    double correction = 1 + 3/(x*x);
    double bias = std::pow(step, 4) * correction / 180;
    return std::cyl_neumann(1., x) + 2/pi * (step * sum/3 - bias);
}

double h1(double x) {
    if (x >= 8.) return large_h1(x);
    double term = 2*x*x / (3*pi), sum = term;
    for (int i = 3; i < 65; i += 2) {
        term *= -x*x / (i*(i+2));
        sum += term;
    }
    return sum;
}

double resistance(double r) {
    if (r < 1e-3) return r*r * (.5-r*r/12);
    return 1 - std::cyl_bessel_j(1., 2*r) / r;
}

double reactance(double r) {
    return r == 0 ? 0 : h1(2*r) / r;
}

int piston(const PbrNumericJob &j, double *out) {
    auto radius = [](double r) { return in_range(r, 0, 1e4); };
    if (!all_true({j.n_params == 0, j.n_output == 2.*j.n_input,
            std::all_of(j.input, j.input + j.n_input, radius)})) return -1;
    for (int i = 0; i < j.n_input; ++i) {
        const double r = j.input[i];
        out[i] = resistance(r);
        out[i + j.n_input] = reactance(r);
    }
    return 0;
}

NumericRegistration impedance(744, piston);
}  // namespace
}  // namespace pbr
