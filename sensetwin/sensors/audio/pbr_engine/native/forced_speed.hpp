// Stable one-time derivation of forced modal speed-integral quadratics.
#pragma once

#include "forced_mode.hpp"

#include <array>

namespace pbr {
namespace {

struct SpeedIntegrals {
    double cc = 0.0;
    double cs = 0.0;
    double ss = 0.0;
};

inline double real_exponential_integral(double rate, double dt) {
    return rate == 0.0 ? dt : std::expm1(rate * dt) / rate;
}

inline std::array<double, 15> small_damped_moments(double rate, double dt) {
    std::array<double, 15> moments{};
    const double scaled = rate * dt;
    double dt_power = dt;
    for (int n = 0; n < 15; ++n) {
        double sum = 0.0;
        double term = 1.0;
        for (int m = 0; m < 48; ++m) {
            sum += term / (n + m + 1.0);
            term *= -scaled / (m + 1.0);
        }
        moments[static_cast<size_t>(n)] = dt_power * sum;
        dt_power *= dt;
    }
    return moments;
}

inline std::array<double, 15> damped_moments(double rate, double dt) {
    if (rate * dt < 8.0) return small_damped_moments(rate, dt);
    std::array<double, 15> moments{};
    const double decay = std::exp(-rate * dt);
    moments[0] = -std::expm1(-rate * dt) / rate;
    double dt_power = 1.0;
    for (int n = 1; n < 15; ++n) {
        dt_power *= dt;
        moments[static_cast<size_t>(n)] =
            (n * moments[static_cast<size_t>(n - 1)] - dt_power * decay)
            / rate;
    }
    return moments;
}

inline SpeedIntegrals small_span_integrals(double gamma, double delta,
                                            double dt, bool hyperbolic) {
    const auto moments = damped_moments(2.0 * gamma, dt);
    const double span = 2.0 * delta;
    const double span2 = span * span;
    const double alternate = hyperbolic ? 1.0 : -1.0;
    double odd = span;
    double even = span2;
    double odd_factorial = 1.0;
    double even_factorial = 2.0;
    double sign = 1.0;
    SpeedIntegrals result;
    for (int k = 0; k < 7; ++k) {
        result.cs += 0.5 * sign * odd / odd_factorial
            * moments[static_cast<size_t>(2 * k + 1)];
        result.ss += 0.5 * sign * even / even_factorial
            * moments[static_cast<size_t>(2 * k + 2)];
        sign *= alternate;
        odd *= span2;
        even *= span2;
        odd_factorial *= (2 * k + 2.0) * (2 * k + 3.0);
        even_factorial *= (2 * k + 3.0) * (2 * k + 4.0);
    }
    result.cc = moments[0] + alternate * result.ss;
    return result;
}

inline SpeedIntegrals large_span_integrals(double gamma, double delta,
                                            double dt, bool hyperbolic) {
    const double zero = real_exponential_integral(-2.0 * gamma, dt);
    SpeedIntegrals result;
    if (hyperbolic) {
        const double plus = real_exponential_integral(
            -2.0 * gamma + 2.0 * delta, dt);
        const double minus = real_exponential_integral(
            -2.0 * gamma - 2.0 * delta, dt);
        result.ss = 0.5 * (0.5 * (plus + minus) - zero);
        result.cs = 0.25 * (plus - minus);
    } else {
        const auto integral = exponential_integral(
            std::complex<double>(-2.0 * gamma, 2.0 * delta), dt);
        result.ss = 0.5 * (zero - integral.real());
        result.cs = 0.5 * integral.imag();
    }
    result.cc = zero + (hyperbolic ? result.ss : -result.ss);
    return result;
}

inline SpeedIntegrals speed_integrals(double gamma, double delta,
                                      double dt, bool hyperbolic) {
    if (std::abs(2.0 * delta * dt) < 0.1) {
        return small_span_integrals(gamma, delta, dt, hyperbolic);
    }
    return large_span_integrals(gamma, delta, dt, hyperbolic);
}

inline SpeedQuadratic factor_speed_integrals(const SpeedIntegrals &integrals,
                                              double divisor) {
    SpeedQuadratic result;
    result.divisor = divisor;
    result.scale = integrals.cc;
    if (result.scale > 0.0) {
        result.mix = integrals.cs / result.scale;
        const double residual = integrals.ss - integrals.cs * result.mix;
        result.residual = residual < 0.0 ? 0.0 : residual;
    } else {
        result.scale = integrals.ss;
    }
    return result;
}

}  // namespace

inline SpeedQuadratic make_speed_quadratic(const ForcedMode &mode,
                                           double dt) {
    const double omega2 = mode.omega * mode.omega;
    const double discriminant = mode.gamma * mode.gamma - omega2;
    SpeedIntegrals integrals;
    double divisor = 1.0;
    if (near_critical(omega2, mode.gamma * mode.gamma)) {
        integrals.cc = critical_moments(mode.gamma, dt, &integrals.cs,
                                         &integrals.ss);
    } else {
        divisor = std::sqrt(std::abs(discriminant));
        integrals = speed_integrals(mode.gamma, divisor, dt,
                                    discriminant > 0.0);
    }
    return factor_speed_integrals(integrals, divisor);
}

inline void cache_mode_coefficients(ForcedMode &mode, double dt) {
    double matrix[4] = {0.0, 0.0, 0.0, 0.0};
    zoh_matrix(mode, dt, matrix, &mode.input_q, &mode.input_v);
    mode.a00 = matrix[0];
    mode.a01 = matrix[1];
    mode.a10 = matrix[2];
    mode.a11 = matrix[3];
    const auto speed = make_speed_quadratic(mode, dt);
    mode.speed_q = mode.omega * mode.omega / speed.divisor;
    mode.speed_v = mode.gamma / speed.divisor;
    mode.speed_u = 1.0 / speed.divisor;
    mode.speed_scale = speed.scale;
    mode.speed_mix = speed.mix;
    mode.speed_residual = speed.residual;
}

inline bool coefficients_are_finite(const ForcedMode &mode) {
    return finite_values({
        mode.a00, mode.a01, mode.a10, mode.a11,
        mode.input_q, mode.input_v,
        mode.speed_q, mode.speed_v, mode.speed_u,
        mode.speed_scale, mode.speed_mix, mode.speed_residual,
    });
}

}  // namespace pbr
