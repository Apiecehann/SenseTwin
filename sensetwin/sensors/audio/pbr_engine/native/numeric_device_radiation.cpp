// Absolute-phase node contraction and host accumulation of GPU partials.
#include "job_numeric.hpp"
#include "pbr_common.h"
#include <complex>

namespace pbr {
namespace {
using Job = const PbrNumericJob &;
using Complex = std::complex<double>;

bool positive(double n) {
    return in_range(n, 1., INT32_MAX) && std::trunc(n) == n;
}

bool valid_rows(double flag, double rows, double frequencies) {
    return flag == 0. || (flag == 1. && rows == frequencies);
}

bool valid(Job j) {
    if (j.n_params != 6) return false;
    const auto p = j.params;
    const double n = p[0], t = p[1], f = p[2], r = p[3];
    const double rows = p[4] ? 1. : r;
    return all_true({
        std::all_of(p, p+4, positive), p[5] > 0.,
        valid_rows(p[4], r, f),
        n*(t+1.+2.*r) + f + j.n_output == j.n_input,
        2.*t*f*rows == j.n_output
    });
}

struct Nodes {
    int n, samples, frequencies, rows;
    bool diagonal;
    const double *distance, *frequency, *weight, *modes, *initial;
    double speed;

    explicit Nodes(Job j)
        : n(static_cast<int>(j.params[0])),
          samples(static_cast<int>(j.params[1])),
          frequencies(static_cast<int>(j.params[2])),
          rows(static_cast<int>(j.params[3])),
          diagonal(j.params[4] != 0.), distance(j.input),
          frequency(distance + n*samples), weight(frequency + frequencies),
          modes(weight + n), initial(modes + 2*n*rows), speed(j.params[5]) {}

    int row_count() const { return diagonal ? 1 : rows; }

    void project(int i, double *out) const {
        const int width = row_count();
        const int f = i / width / samples;
        const int t = i / width % samples;
        const int r = diagonal ? f : i % width;
        const auto mode = modes + 2*n*r;
        const double wave = 2.*pi*frequency[f] / speed;
        Complex sum{};
        for (int k = 0; k < n; ++k) {
            const double d = distance[t*n+k];
            const auto kernel = std::polar(1., -wave*d) / d;
            sum += Complex(mode[2*k], mode[2*k+1]) * (kernel*weight[k]);
        }
        out[2*i] = initial[2*i] + sum.real();
        out[2*i+1] = initial[2*i+1] + sum.imag();
    }
};

int contract(Job j, double *out) {
    if (!valid(j)) return -1;
    Nodes nodes(j);
    for (int i = 0; i < j.n_output/2; ++i) nodes.project(i, out);
    return 0;
}

int accumulate(Job j, double *out) {
    const int n = j.n_output/2;
    if (!all_true({j.n_params == 0, 4LL*n == j.n_input,
                   2*n == j.n_output})) return -1;
    const auto x = j.input;
    for (int i = 0; i < n; ++i) {
        out[2*i] = x[2*i] + x[2*n+i];
        out[2*i+1] = x[2*i+1] + x[3*n+i];
    }
    return 0;
}

NumericRegistration contract_op(707, contract);
NumericRegistration accumulate_op(708, accumulate);
}  // namespace
}  // namespace pbr
