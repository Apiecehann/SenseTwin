// Transposed direct form II. State follows samples in the output.
#include "job_numeric.hpp"
#include "pbr_common.h"
#include <complex>
#include <vector>

namespace pbr {
namespace {
using Job = PbrNumericJob;

template<typename T>
void section(const T *b, const T *a, int order,
             T *signal, int count, T *state) {
    for (int i = 0; i < count; ++i) {
        const T x = signal[i];
        const T y = state[0] + x * b[0];
        for (int k = 1; k < order; ++k) {
            state[k - 1] = state[k] + x * b[k] - y * a[k];
        }
        state[order - 1] = x * b[order] - y * a[order];
        signal[i] = y;
    }
}

void filter(const Job &d, double *out, int order) {
    const auto width = order + 1;
    const auto a = d.params + width;
    std::vector<double> coefficients;
    const double *b = d.params;
    if (a[0] != 1.) {
        coefficients.resize(2 * width);
        std::transform(b, b + 2 * width, coefficients.begin(),
                       [a](double value) { return value / a[0]; });
        b = coefficients.data();
    }
    std::copy_n(d.input, d.n_input, out);
    std::copy_n(a + width, order, out + d.n_input);
    section(b, b + width, order, out, d.n_input, out + d.n_input);
}

int linear(const Job &d, double *out) {
    const int n = d.n_input;
    const int order = d.n_output - n;
    if (!all_true({order > 0, d.n_params == 3LL * order + 2})) return -1;
    if (d.params[order + 1] == 0.) return -1;
    filter(d, out, order);
    return 0;
}

using C = std::complex<double>;

std::vector<C> unpack(const double *values, int count) {
    std::vector<C> result(count);
    for (int i = 0; i < count; ++i) {
        result[i] = C(values[2*i], values[2*i + 1]);
    }
    return result;
}

void apply_complex(C *b, int order, C *signal, int n) {
    auto a = b + order + 1;
    auto state = a + order + 1;
    const C lead = a[0];
    std::transform(b, state, b, [lead](C value) { return value / lead; });
    if (order > 0) return section(b, a, order, signal, n, state);
    for (int i = 0; i < n; ++i) signal[i] *= b[0];
}

int complex_linear(const Job &d, double *out) {
    const int n = d.n_input / 2;
    const int order = d.n_output / 2 - n;
    if (!all_true({order >= 0, d.n_params == 6LL * order + 4,
                   d.n_input % 2 == 0, d.n_output % 2 == 0})) return -1;
    auto params = unpack(d.params, d.n_params / 2);
    const auto lead = params[order + 1];
    if (lead == C{}) return -1;
    auto signal = unpack(d.input, n);
    apply_complex(params.data(), order, signal.data(), n);
    signal.insert(signal.end(), params.end() - order, params.end());
    std::copy_n(reinterpret_cast<const double *>(signal.data()),
                d.n_output, out);
    return 0;
}

bool normalized(const double *sections, int count) {
    for (int i = 0; i < count; ++i) {
        if (sections[6 * i + 3] != 1.) return false;
    }
    return true;
}

int cascade(const Job &d, double *out) {
    const int count = d.n_params / 8;
    const int n = d.n_input;
    if (!all_true({count > 0, d.n_params % 8 == 0,
                   d.n_output - n == count * 2,
                   normalized(d.params, count)})) return -1;
    std::copy_n(d.input, n, out);
    std::copy_n(d.params + 6 * count, count * 2, out + n);
    for (int k = 0; k < count; ++k) {
        const auto b = d.params + 6 * k;
        section(b, b + 3, 2, out, n, out + n + 2 * k);
    }
    return 0;
}

double query(const Job &d, int i) {
    const double rate = d.params[0];
    return rate == 0. ? d.input[i] : i / rate;
}

bool valid_query(const Job &d) {
    if (!all_true({d.n_params >= 4, d.n_params % 2 == 0})) return false;
    const auto t = d.params + 2;
    const auto n = (d.n_params - 2) / 2;
    const int expected = d.params[0] == 0 ? d.n_output : 0;
    return all_true({d.n_input == expected, std::is_sorted(t, t + n)});
}

double sample(const double *t, const double *end, double q, double pre) {
    const auto pos = std::upper_bound(t, end, q);
    return pos == t ? pre : end[pos - t - 1];
}

int hold(const Job &d, double *out) {
    if (!valid_query(d)) return -1;
    const auto t = d.params + 2;
    const auto end = t + (d.n_params - 2) / 2;

    for (int i = 0; i < d.n_output; ++i) {
        out[i] = sample(t, end, query(d, i), d.params[1]);
    }
    return 0;
}

int smooth(const Job &d, double *out) {
    if (!all_true({d.n_input == d.n_output, d.n_params == 3})) return -1;
    const double length = std::max(d.params[0] * d.params[1], 1.);
    const double alpha = 1. - std::exp(-1. / length);
    const double base = d.params[2];
    double state = 0.;
    for (int i = 0; i < d.n_input; ++i) {
        const double y = alpha * (d.input[i] - base) + state;
        state = (1. - alpha) * y;
        out[i] = base + y;
    }
    return 0;
}

NumericRegistration filter_kernel(650, linear);
NumericRegistration complex_kernel(669, complex_linear);
NumericRegistration cascade_kernel(651, cascade);
NumericRegistration hold_kernel(652, hold);
NumericRegistration smooth_kernel(653, smooth);
}  // namespace
}  // namespace pbr
