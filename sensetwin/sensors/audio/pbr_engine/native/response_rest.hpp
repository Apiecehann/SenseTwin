#pragma once
#include "response_solve.hpp"

namespace pbr::response {

inline bool positive_zero(double x) {
    return x == 0. && !std::signbit(x);
}

inline bool still(const double *x, int n) {
    return std::all_of(x, x+n, positive_zero);
}

inline bool still(const Air& air) {
    return still(air.real, 2*air.count) && still(air.x, 2*air.poles);
}

inline bool still(const Solve& s) {
    return still(s.q.data(), s.n) && still(s.v.data(), s.n);
}

// A shared separating coordinate bounds the entire linear sweep.
// Retain the solver's own rounded closest-point check as well.
inline bool separated(double x, double y, double radius) {
    return std::min(x, y) > radius || std::max(x, y) < -radius;
}

inline bool clear_sweep(Vec from, Vec to, const Blade& pick) {
    for (int i = 0; i < 3; ++i) {
        if (separated(from[i], to[i], pick.radius)) {
            pick.detached(from, to-from);
            return true;
        }
    }
    return false;
}

inline bool outside(Vec from, Vec to, const Blade& pick) {
    if (!(std::min(norm(from), norm(to)) > pick.radius)) return false;
    try {
        return clear_sweep(from, to, pick);
    } catch (Invalid&) {
        return false;
    }
}

// Qualify the first real solve in a block as a fixed point. The only
// varying input thereafter is the tip. Detached contact returns an
// empty Contact and hence identical loads, work and diagnostic decisions.
struct Rest {
    const double *row{};
    bool candidate{};
    double radiation{};

    bool stable(const Solve& s, const Air& air, const double *nut) const {
        return still(nut, s.count) && still(s) && still(air);
    }

    bool eligible(const Solve& s, const double *nut,
                  const double *input) const {
        if (!still(input, s.count)) return false;
        Vec origin{};
        return outside(origin-point(nut+s.count),
                       origin-point(input+s.count), s.pick);
    }

    void begin(const Solve& s, const Air& air, const double *nut) {
        radiation = *air.radiated;
        candidate = stable(s, air, nut) && !std::signbit(radiation);
    }

    void confirm(const Solve& s, const Air& air, const double *nut,
                 const double *out) {
        if (stable(s, air, nut) && radiation == *air.radiated)
            row = out;
        candidate = false;
    }

    void repeat(const Solve& s, double *nut, const double *input,
                double *out) const {
        std::copy_n(row, s.count+10+s.m, out);
        std::copy_n(input, s.count+3, nut);
        if (s.stats) {
            auto prev = s.stats-diagnostic_width;
            std::copy_n(prev, diagnostic_width, s.stats);
        }
    }
};

}  // namespace pbr::response
