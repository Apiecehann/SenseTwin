// Butterworth prototypes mapped through the bilinear transform.
#include "job_numeric.hpp"
#include "pbr_common.h"
#include <complex>
#include <vector>

namespace pbr {
namespace {
using C = std::complex<double>;
using Job = PbrNumericJob;

struct Pair {
    C a, b;
    double radius() const { return std::max(abs(a), abs(b)); }
};

C digital(C s) { return (1. + s) * (1. / (1. - s)); }

void band_pair(std::vector<Pair> &pairs, C p, double lo, double hi) {
    const C c = (hi - lo) * p / 2.;
    const C d = sqrt(c * c - lo * hi);
    const C a = digital(c + d);
    const C b = digital(c - d);
    if (p.imag() == 0.) {
        pairs.push_back({a, b});
        return;
    }
    pairs.push_back({a, conj(a)});
    pairs.push_back({b, conj(b)});
}

Pair low_pair(C p, double lo, int m) {
    const C a = digital(lo * p);
    return {a, m ? conj(a) : C{}};
}

auto sections(int order, double lo, double hi) {
    std::vector<Pair> pairs;
    for (int m = order - 1; m >= 0; m -= 2) {
        const C p = -std::polar(1., pi * m / (2 * order));
        if (hi > 0.) {
            band_pair(pairs, p, lo, hi);
        } else {
            pairs.push_back(low_pair(p, lo, m));
        }
    }
    std::sort(pairs.begin(), pairs.end(), [](Pair a, Pair b) {
        return a.radius() < b.radius();
    });
    return pairs;
}

void polynomial(double *out, double a, double b) {
    out[0] = 1.;
    out[1] = -a - b;
    out[2] = a * b;
}

double zero(int &positive, int &negative, double real) {
    const bool nearest = real >= 0. || !negative;
    if (all_true({positive > 0, nearest})) {
        --positive;
        return 1.;
    }
    --negative;
    return -1.;
}

void design(double *out, const std::vector<Pair> &pairs,
            int order, bool high, bool band) {
    int positive = order * (static_cast<int>(band) + high);
    int negative = order * static_cast<int>(!high);
    int padding = order % 2 * static_cast<int>(!band);
    for (int i = static_cast<int>(pairs.size()) - 1; i >= 0; --i) {
        const auto [a, b] = pairs[i];
        const double x = padding ? 0. : zero(positive, negative, a.real());
        padding = 0;
        polynomial(out + 6 * i, x, zero(positive, negative, a.real()));
        auto d = out + 6 * i + 3;
        d[0] = 1.;
        d[1] = -(a + b).real();
        d[2] = (a * b).real();
    }
}

double gain(int order, double lo, double hi, bool high) {
    const double width = std::abs(hi - lo);
    C den = 1.;
    for (int m = 1 - order; m < order; m += 2) {
        const auto pole = std::polar(width, pi * m / (2 * order));
        den *= (1. + lo * hi) + pole;
    }
    return std::pow(high ? 1. : width, order) * (1. / den.real());
}

bool valid_edges(const double *p) {
    if (p[3] == 0) return true;
    return all_true({p[3] > p[2], p[3] < .5 * p[1], p[4] == 0});
}

int section_count(bool band, int n) {
    return band ? n : (n + 1) / 2;
}

bool valid_design(const Job &d) {
    if (d.n_params != 5) return false;
    const auto p = d.params;
    return all_true({in_range(p[0], 1., 64.), std::floor(p[0]) == p[0],
                   finite_array(p, 5), valid_edges(p),
                   p[1] > 0., p[2] > 0., p[2] < .5 * p[1]});
}

int butter(const Job &d, double *out) {
    if (!valid_design(d)) return -1;
    const auto p = d.params;
    const int n = static_cast<int>(p[0]);
    const bool band = p[3] > 0.;
    const bool high = p[4] != 0.;
    if (d.n_output != 6 * section_count(band, n)) return -1;
    const double lo = std::tan(pi * (p[2] / p[1]));
    const double hi = std::tan(pi * (p[3] / p[1]));
    design(out, sections(n, lo, hi), n, high, band);
    const auto scale = gain(n, lo, hi, high);
    std::transform(out, out + 3, out, [=](double x) { return x * scale; });
    return 0;
}

int peak(const Job &d, double *out) {
    if (!all_true({d.n_params == 3, d.n_output == 6})) return -1;
    const double w = 2 * pi * d.params[0] / d.params[2];
    const double g = 1. / (1. + std::tan(w / (2 * d.params[1])));
    out[0] = 1. - g;
    out[1] = 0.;
    out[2] = g - 1.;
    out[3] = 1.;
    out[4] = -2 * g * std::cos(w);
    out[5] = 2 * g - 1.;
    return 0;
}

NumericRegistration butter_kernel(654, butter);
NumericRegistration peak_kernel(655, peak);
}  // namespace
}  // namespace pbr
