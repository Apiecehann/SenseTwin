// Mix pressure, calibrate passbands, and meter delivery windows.
#include "job_numeric.hpp"
#include "numeric_window_filter.hpp"
#include "pbr_common.h"
#include <functional>
#include <limits>
#include <numeric>
#include <vector>

namespace pbr {
namespace {
using Job = PbrNumericJob;
using Track = std::vector<double>;

int mix(const Job &d, double *out) {
    if (!all_true({d.n_params == 0, d.n_input % d.n_output == 0})) {
        return -1;
    }
    std::fill_n(out, d.n_output, 0.);
    for (int i = 0; i < d.n_input; i += d.n_output) {
        std::transform(out, out+d.n_output, d.input+i, out, std::plus<>{});
    }
    return 0;
}

void filter(const Job &d, double *x, int n, Track &state) {
    for (int i = 0; i < d.n_params-2; i += 6) {
        auto b = d.params+2+i;
        section(b, b+3, 2, x, n, state.data()+i/3);
    }
}

double variance(const Job &d, int duration, int chunk) {
    Track x(std::min(chunk, duration)), state((d.n_params-2)/3);
    double sum = 0.;
    for (int remaining = duration; remaining > 0; remaining -= chunk) {
        const int n = std::min(chunk, remaining);
        std::fill_n(x.begin(), n, 0.);
        x[0] = double(remaining == duration);
        filter(d, x.data(), n, state);
        sum += std::inner_product(x.begin(), x.begin()+n, x.begin(), 0.);
    }
    return sum;
}

bool length(double n) {
    return in_range(n, 1., std::numeric_limits<int>::max()) &&
           n == std::floor(n);
}

bool valid_band(const Job &d) {
    if (!all_true({d.n_params >= 8, (d.n_params-2)%6 == 0,
                   d.n_input == d.n_output})) return false;
    return all_true({length(d.params[0]), length(d.params[1])});
}

int band(const Job &d, double *out, size_t budget) {
    if (!valid_band(d)) return -1;
    const size_t chunk = size_t(std::min(d.params[0], d.params[1]));
    const size_t cells = chunk + (d.n_params-2)/3;
    if (cells > budget / sizeof(double)) return -1;
    const double energy = variance(d, int(d.params[0]), int(d.params[1]));
    const double gain = std::sqrt(energy);
    std::transform(d.input, d.input+d.n_input, out,
                   [gain](double x) { return x/gain; });
    Track state((d.n_params-2)/3);
    filter(d, out, d.n_output, state);
    return 0;
}

void sample(double x, double *out) {
    out[0] = std::max(out[0], x);
    out[2] += x*x;
    if (x > 1.) {
        ++out[1];
        out[3] += x*x;
    }
}

int meter(const Job &d, double *out) {
    if (!all_true({d.n_output == 4, d.n_params == 0})) return -1;
    std::fill_n(out, 4, 0.);
    for (int i = 0; i < d.n_input; ++i) {
        sample(std::abs(d.input[i]), out);
    }
    return 0;
}

bool silent(const Job &d, int j, int n) {
    for (size_t i = j; i < size_t(d.n_input); i += n) {
        if (d.input[i] != 0.) return false;
    }
    return true;
}

bool valid_activity(const Job &d) {
    if (!all_true({d.n_params == 1, d.n_output == 1})) return false;
    if (!length(d.params[0])) return false;
    return d.n_input % int(d.params[0]) == 0;
}

int activity(const Job &d, double *out) {
    if (!valid_activity(d)) return -1;
    const int n = int(d.params[0]);
    *out = 0.;
    for (int j = 0; j < n; ++j) *out += silent(d, j, n);
    return 0;
}

double scaled(double value, double precision) {
    const double x = std::clamp(value, -1., 1.);
    // Half precision rounds the full-scale multiplier to a power of two.
    if (precision == 16.) return x*32768.;
    return precision == 32. ? double(float(x)*32767.f) : x*32767.;
}

int quantize(const Job &d, double *out) {
    if (!all_true({d.n_params == 1, d.n_output-1 == d.n_input})) return -1;
    double peak = 0.;
    for (int i = 0; i < d.n_input; ++i) {
        const double pcm = std::nearbyint(scaled(d.input[i], d.params[0]));
        out[i] = pcm;
        peak = std::max(peak, std::abs(pcm));
    }
    out[d.n_input] = peak/32768.;
    return 0;
}

NumericRegistration interleaved(991, quantize);
NumericRegistration pressure(986, mix);
NumericRegistration passband(987, band);
NumericRegistration delivery(988, meter);
NumericRegistration silence(989, activity);
}  // namespace
}  // namespace pbr
