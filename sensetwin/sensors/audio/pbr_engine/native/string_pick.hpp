// Secant normal law and regularized Coulomb slip.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>

namespace pbr::strings {

constexpr double dt = 1.0 / 48000;
using Vec = std::array<double, 3>;

inline double dot(const double *x, const double *y, int n) {
    return std::inner_product(x, x + n, y, 0.);
}

inline double dot(Vec x, Vec y) { return dot(x.data(), y.data(), 3); }

inline Vec operator+(Vec x, Vec y) {
    return {x[0] + y[0], x[1] + y[1], x[2] + y[2]};
}

inline Vec operator*(double a, Vec x) {
    return {a * x[0], a * x[1], a * x[2]};
}

inline Vec operator-(Vec x, Vec y) { return x + (-1. * y); }

inline double norm(Vec x) { return std::sqrt(dot(x, x)); }

struct Contact {
    Vec force{};
    double slip{}, heat{};
};

inline double mean(double c, double d, double h) {
    if (std::min(c, d) >= h) return (c + d - h) / 2;
    if (std::max(c, d) <= h) return (c*c + c*d + d*d) / (6*h);
    const auto lo = std::min(c, d), hi = std::max(c, d);
    const double lower = (lo*lo + lo*h + h*h) / (6*h);
    return ((h - lo) * lower + (hi - h) * hi / 2) / (hi - lo);
}

struct Invalid {};

struct Blade {
    double radius, stiffness, friction, slip, knee, damping;

    double normal(double a, double b) const {
        const double c = std::max(0., radius - a);
        const double d = std::max(0., radius - b);
        double scale = 1;
        if (std::max(a, b) > radius)
            scale = std::abs(c - d) / std::abs(a - b);
        return stiffness * mean(c, d, knee) * scale;
    }

    Contact detached(Vec old, Vec delta) const {
        const double square = dot(delta, delta);
        const double f = std::clamp(-dot(old, delta), 0., square);
        if (!(norm(square * old + f * delta) >= square * radius))
            throw Invalid{};
        return {};
    }

    Contact resolve(Vec old, Vec next) const {
        const double a = norm(old), b = norm(next);
        const Vec delta = next - old;
        if (std::min(a, b) >= radius) return detached(old, delta);
        if (!(norm(delta) < std::min(a, b))) throw Invalid{};
        const Vec axis = (1 / (a + b)) * (old + next);
        const Vec unit = (1 / norm(axis)) * axis;
        const Vec tangent = delta - dot(unit, delta) * unit;
        const double elastic = normal(a, b);
        const double loss = elastic * std::max(-1., damping * (a-b) / dt);
        const double load = elastic + loss;
        const double scale = load * friction / std::hypot(dt*slip,
                                                         norm(tangent));
        const Vec drag = scale * tangent;
        return {load * axis - drag, dot(drag, tangent), loss * (a - b)};
    }
};

}  // namespace pbr::strings
