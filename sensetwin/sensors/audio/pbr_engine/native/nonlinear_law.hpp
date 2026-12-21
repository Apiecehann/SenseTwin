// Contact coordinates in metres (radius times angle for rotation).
#pragma once
#include <array>
#include <numeric>

namespace pbr::nonlinear {

using Vector = std::array<double, 6>;

inline double shear2(const Vector &x) {
    return std::inner_product(x.begin() + 1, x.end(), x.begin() + 1, 0.);
}

inline double positive(double x) { return std::max(0., x); }

// Divided difference of the half squared positive part.
inline double slope(double a, double b) {
    const auto high = std::max(a, b);
    const auto low = std::min(a, b);
    if (high <= 0) return 0;
    if (low >= 0) return .5 * (a + b);
    return .5 * high * (high / (high - low));
}

inline double project(Vector &x, double bound) {
    const double length = std::sqrt(shear2(x));
    if (length <= bound) return 0.;
    for (size_t j = 1; j < 6; ++j) x[j] *= bound / length;
    return length - bound;
}

struct Material {
    double k, kt, base;

    bool valid() const {
        return all_true({k > 0, kt >= 0, base >= 0});
    }

    double depth(double gap) const { return base / k - gap; }

    double energy(const Vector &x) const {
        const double limit = base / k;
        const double dx = std::min(x[0], limit);
        return .5 * (k * dx * dx + kt * shear2(x))
            + base * positive(x[0] - limit);
    }
};

struct Response {
    Vector x{}, f{};
    double loss = 0;
    bool sliding = false, crossing = false;

    void shear(const Material &law, double mu, Vector before,
               const double *dx) {
        const double bound = mu * f[0] / law.kt;
        const double opening = shear2(before);
        project(before, bound);
        loss = .5 * law.kt * positive(opening - shear2(before));
        for (size_t j = 1; j < 6; ++j) x[j] = before[j] + dx[j];
        const Vector trial = x;
        sliding = project(x, bound) > 0;
        loss += slip(law.kt, before, trial);
        if (law.depth(x[0]) <= 0) release(law.kt);
    }

    double slip(double kt, const Vector &before, const Vector &trial) {
        double heat = 0;
        for (size_t j = 1; j < 6; ++j) {
            f[j] = -.5 * kt * (before[j] + x[j]);
            heat -= f[j] * (trial[j] - x[j]);
        }
        return positive(heat);
    }

    void release(double kt) {
        loss += .5 * kt * shear2(x);
        std::fill(x.begin() + 1, x.end(), 0.);
    }
};

struct Contact {
    Material law;
    Vector x;
    double mu = 0;

    bool valid() const {
        return law.valid() && mu >= 0;
    }

    double update(const double *control) {
        const double initial = law.energy(x);
        law = {control[0], control[1], control[3]};
        mu = control[2];
        return law.energy(x) - initial;
    }

    Response apply(const double *dx) const {
        Response r;
        r.x[0] = x[0] + dx[0];
        const double a = law.depth(x[0]), b = law.depth(r.x[0]);
        r.f[0] = law.k * slope(a, b);
        r.crossing = (a > 0) != (b > 0);
        if (law.kt > 0) r.shear(law, mu, x, dx);
        return r;
    }
};

}  // namespace pbr::nonlinear
