// Contact-space elimination of exact held modal increments.
#pragma once

#include "shared_job.hpp"

namespace pbr::linear {

using Values = std::vector<double>;
using Modes = std::vector<ForcedMode>;

inline double dot(const double *a, const Values &x, size_t n) {
    return std::inner_product(a, a + n, x.begin(), 0.);
}

struct Ports {
    size_t m, p;
    double rate;
    Values extension, scale, reaction, factor;
    const double *rows = nullptr;

    Ports(const PbrLinearIntervalJob &d, double sample_rate)
        : m(d.n_modes), p(d.n_links), rate(sample_rate),
          extension(d.opening, d.opening + p), scale(p), reaction(p),
          factor(p * p) {}

    const double *row(size_t i) const { return rows + i * (4 + m); }
    const double *pickup(size_t i) const { return row(i) + 4; }
    double stop(size_t i) const { return row(i)[1]; }
    double spring(size_t i) const { return row(i)[2]; }
    double dashpot(size_t i) const { return row(i)[3]; }
    double *lower(size_t i) { return factor.data() + p * i; }

    bool valid(size_t i, int count) const {
        const double carry = row(i)[0];
        return all_true({finite_array(row(i), m + 4),
                         carry == 0 || carry == 1,
                         stop(i) >= 0, stop(i) <= count,
                         stop(i) == std::floor(stop(i)),
                         spring(i) >= 0, dashpot(i) >= 0});
    }

    bool begin(const double *data, int count) {
        rows = data;
        for (size_t i = 0; i < p; ++i) {
            if (!valid(i, count)) return false;
            extension[i] *= row(i)[0];
        }
        return true;
    }

    double response(const Modes &modes, size_t i, size_t j) const {
        const auto *a = pickup(i);
        const auto *b = pickup(j);
        double h = 0;
        for (size_t k = 0; k < m; ++k) {
            const auto &mode = modes[k];
            h += a[k] * (mode.input_q / mode.mass) * b[k];
        }
        return h;
    }

    // Cholesky of I + sqrt(D) H sqrt(D), D = K/2 + C/h. Collinear
    // pickups are harmless because H itself is never inverted.
    void factor_row(const Modes &modes, size_t i) {
        double *r = lower(i);
        for (size_t j = 0; j <= i; ++j) {
            const double h = response(modes, i, j);
            const double a = scale[i] * h * scale[j] + double(i == j);
            const double b = std::inner_product(r, r + j, lower(j), 0.);
            r[j] = i == j ? std::sqrt(a - b) : (a - b) / lower(j)[j];
        }
    }

    bool update(const Modes &modes, int sample) {
        bool changed = sample == 0;
        for (size_t i = 0; i < p; ++i) {
            changed |= stop(i) == sample;
        }
        if (!changed) return true;
        return refactor(modes, sample);
    }

    bool refactor(const Modes &modes, int sample) {
        for (size_t i = 0; i < p; ++i) {
            scale[i] = impedance(i, sample);
            factor_row(modes, i);
            if (!(lower(i)[i] > 0)) return false;
        }
        return finite_array(factor.data(), factor.size());
    }

    double impedance(size_t i, int sample) const {
        const double d = .5 * spring(i) + rate * dashpot(i);
        return sample < stop(i) ? std::sqrt(d) : 0.;
    }

    void solve(const Values &free) {
        for (size_t i = 0; i < p; ++i) {
            const double d = scale[i];
            const double x = dot(pickup(i), free, m);
            const double f = d ? -spring(i) * extension[i] / d - d * x : 0;
            reaction[i] = (f - dot(lower(i), reaction, i)) / lower(i)[i];
        }
        substitute();
    }

    void substitute() {
        for (size_t i = p; i-- > 0;) {
            const double value = reaction[i] / lower(i)[i];
            for (size_t j = 0; j < i; ++j) {
                reaction[j] -= lower(i)[j] * value;
            }
            reaction[i] = scale[i] * value;
        }
    }

    void record(const Values &delta, size_t n, double *out, int sample) {
        for (size_t i = 0; i < p; ++i) {
            const double dx = dot(pickup(i), delta, m);
            out[2 * n * i] = reaction[i];
            out[(2 * i + 1) * n] = dx;
            extension[i] = sample < stop(i) ? extension[i] + dx : 0.;
        }
    }
};

}  // namespace pbr::linear
