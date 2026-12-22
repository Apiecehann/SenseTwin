// Finite geometric trains and normalized modal impulses.
#include "job_numeric.hpp"
#include "pbr_common.h"
#include <complex>

namespace pbr {
namespace {
using Job = PbrNumericJob;
using C = std::complex<double>;

C minus_one(C z) {
    const double x = z.real(), y = z.imag();
    const double half = std::sin(.5*y);
    return {std::expm1(x)*std::cos(y) - 2*half*half,
            std::exp(x)*std::sin(y)};
}

C series(C z, double n) {
    return minus_one(n*z)/minus_one(z);
}

int train(const Job &d, double *out) {
    if (!all_true({d.n_params == 1, d.n_input % 2 == 0,
                   d.n_output == d.n_input})) return -1;
    for (int i = 0; i < d.n_input; i += 2) {
        C value = series({d.input[i], d.input[i+1]}, d.params[0]);
        out[i] = value.real();
        out[i+1] = value.imag();
    }
    return 0;
}

bool include(const double *p, double sr) {
    return all_true({finite_array(p, 3), p[0] > 0., p[0] < sr/2,
                     p[1] > 0., p[2] > 0.});
}

struct Scale {
    double length = 1., energy = 0.;
    void add(const double *p, double sr) {
        if (!include(p, sr)) return;
        length = std::max({length, 2., std::ceil(sr*p[1])});
        energy += p[2]*p[2];
    }
};

void accumulate(double *out, int n, const double *p, double sr,
                double norm) {
    const double w = 2*pi*p[0]/sr, rate = 2*ln1000()/(p[1]*sr);
    const double dc = std::expm1(-rate*n)/std::expm1(-rate);
    const double power = (dc-series({-rate, 2*w}, n).real())/2;
    const double scale = p[2]/norm;
    if (!(power > 0.)) {
        out[0] += scale;
        return;
    }
    const double gain = 1/std::sqrt(power);
    for (int j = 0; j < n; ++j) {
        out[j] += scale*(gain*std::sin(w*j)*std::exp(-rate*j/2));
    }
}

int synthesize(const Job &d, double *out, Scale scale) {
    std::fill_n(out, d.n_output, 0.);
    *out = double(scale.length == 1.);
    for (int i = 0; i < d.n_input; i += 3) {
        if (include(d.input+i, d.params[0])) {
            accumulate(out, d.n_output, d.input+i, d.params[0],
                       std::sqrt(scale.energy));
        }
    }
    return 0;
}

int publish(const Job &d, double *out, Scale scale) {
    if (d.operation == 983) {
        *out = scale.length;
        return 0;
    }
    if (d.n_output != scale.length) return -1;
    return synthesize(d, out, scale);
}

bool valid(const Job &d) {
    return all_true({d.n_params == 1, d.n_input % 3 == 0,
                     d.operation == 984 || d.n_output == 1});
}

int kernel(const Job &d, double *out) {
    if (!valid(d)) return -1;
    Scale scale;
    for (int i = 0; i < d.n_input; i += 3) {
        scale.add(d.input+i, d.params[0]);
    }
    return publish(d, out, scale);
}

NumericRegistration measure(983, kernel);
NumericRegistration impulse(984, kernel);
NumericRegistration geometric(985, train);
}  // namespace
}  // namespace pbr
