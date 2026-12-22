// FIR design, linear convolution and filter calibration.
#include "job_numeric.hpp"
#include "pbr_common.h"
#include <complex>
#include <vector>
#include <unsupported/Eigen/FFT>

namespace pbr {
namespace {
using Job = PbrNumericJob;
using C = std::complex<double>;

std::vector<C> spectrum(const double *x, int n, size_t size) {
    std::vector<double> signal(size);
    std::copy_n(x, n, signal.begin());
    std::vector<C> bins;
    Eigen::FFT<double> fft;
    fft.fwd(bins, signal);
    return bins;
}

void direct(const Job &d, double *out) {
    std::fill_n(out, d.n_output, 0.);
    for (int i = 0; i < d.n_input; ++i) {
        for (int j = 0; j < d.n_params; ++j) {
            out[i + j] += d.input[i] * d.params[j];
        }
    }
}

void accumulate(double *out, double x, const double *taps, int count) {
    if (x == 0.) return;
    for (int j = 0; j < count; ++j) out[j] += x * taps[j];
}

int causal(const Job &d, double *out) {
    if (!all_true({d.n_output == d.n_input, d.n_params > 0})) return -1;
    std::fill_n(out, d.n_output, 0.);
    for (int i = 0; i < d.n_input; ++i) {
        const double x = d.input[i];
        const auto count = std::min(d.n_params, d.n_input - i);
        accumulate(out + i, x, d.params, count);
    }
    return 0;
}

int transform(const Job &d, double *out, int n, int m);

int convolve(const Job &d, double *out) {
    const auto n = d.n_input;
    const auto m = d.n_params;
    if (!all_true({n > 0, m > 0, d.n_output == n - 1LL + m,
                   d.n_output <= (1 << 29)})) return -1;
    if (1LL * n * m <= 262144) {
        direct(d, out);
        return 0;
    }
    return transform(d, out, n, m);
}

int transform(const Job &d, double *out, int n, int m) {
    size_t size = 1;
    while (size < d.n_output) size *= 2;
    auto x = spectrum(d.input, n, size);
    const auto y = spectrum(d.params, m, size);
    for (size_t i = 0; i < size; ++i) x[i] *= y[i];
    std::vector<double> samples;
    Eigen::FFT<double> fft;
    fft.inv(samples, x);
    std::copy_n(samples.begin(), d.n_output, out);
    return 0;
}

double sinc(double arg) {
    return arg == 0. ? 1. : std::sin(arg) / arg;
}

int fir(const Job &d, double *out) {
    if (!all_true({d.n_params == 2, d.n_output > 1})) return -1;
    const double freq = 2. * d.params[0] / d.params[1];
    const double width = d.n_output - 1.;
    double sum = 0.;
    for (int i = 0; i < d.n_output; ++i) {
        const auto arg = pi * freq * (i - width * .5);
        const auto window = .54 - .46 * std::cos(2. * pi * i / width);
        out[i] = window * sinc(arg);
        sum += out[i];
    }
    std::transform(out, out + d.n_output, out, [=](double x) {
        return x / sum;
    });
    return 0;
}

C poly(const double *b, C z) {
    return b[0] + z * (b[1] + z * b[2]);
}

double power(const Job &d, C z) {
    C value = 1.;
    for (int j = 0; j < d.n_input; j += 6) {
        const auto b = d.input + j;
        value *= poly(b, z) / poly(b + 3, z);
    }
    return norm(value);
}

int variance(const Job &d, double *out) {
    if (!all_true({d.n_input % 6 == 0, d.n_output == 1})) return -1;
    double sum = 0.;
    for (int i = 0; i < 4096; ++i) {
        const C z = std::polar(1., -pi * i / 4096);
        sum += power(d, z);
    }
    out[0] = sum / 4096;
    return 0;
}

int duration(const Job &d, double *out) {
    if (!all_true({d.n_params == 2, d.n_input % 6 == 0,
                   d.n_output == 2})) return -1;
    double radius = 1.e-12;
    for (int j = 0; j < d.n_input; j += 6) {
        const double a = -.5 * d.input[j + 4];
        const auto b = sqrt(C(a * a - d.input[j + 5]));
        radius = std::max({radius, abs(a + b), abs(a - b)});
    }
    const double sr = d.params[0];
    radius = std::min(radius, 1. - 1.e-12);
    const auto length = std::ceil(std::log(1.e-10) / (2 * std::log(radius)));
    const auto chunk = std::ceil(12 * sr / d.params[1]);
    out[1] = std::clamp(chunk, 256., 4096.);
    out[0] = std::min(std::max(out[1], length), 60 * sr);
    return 0;
}

NumericRegistration causal_kernel(660, causal);
NumericRegistration convolution_kernel(656, convolve);
NumericRegistration fir_kernel(657, fir);
NumericRegistration variance_kernel(658, variance);
NumericRegistration duration_kernel(659, duration);
}  // namespace
}  // namespace pbr
