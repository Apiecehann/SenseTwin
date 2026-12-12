// Exact zero-order-hold discretization for physical forced modal banks.
#pragma once

#include <cmath>
#include <complex>
#include <limits>

namespace pbr {

struct ForcedMode {
    double omega = 0.0;
    double gamma = 0.0;
    double mass = 1.0;
    double q = 0.0;
    double v = 0.0;
    double radiation = 0.0;
    double nonradiative = 0.0;
    double a00 = 0.0;
    double a01 = 0.0;
    double a10 = 0.0;
    double a11 = 0.0;
    double input_q = 0.0;
    double input_v = 0.0;
    double speed_q = 0.0;
    double speed_v = 0.0;
    double speed_u = 0.0;
    double speed_scale = 0.0;
    double speed_mix = 0.0;
    double speed_residual = 0.0;
};

struct ForcedState {
    double q = 0.0;
    double v = 0.0;
};

struct SpeedQuadratic {
    double divisor = 1.0;
    double scale = 0.0;
    double mix = 0.0;
    double residual = 0.0;
};

inline std::complex<double> complex_expm1(std::complex<double> value) {
    if (std::abs(value) >= 1.0e-5) return std::exp(value) - 1.0;
    const std::complex<double> s2 = value * value / 2.0;
    const std::complex<double> s3 = s2 * value / 3.0;
    const std::complex<double> s4 = s3 * value / 4.0;
    return value + s2 + s3 + s4;
}

inline bool near_critical(double omega2, double gamma2) {
    return std::abs(gamma2 - omega2)
        <= 64.0 * std::numeric_limits<double>::epsilon() * omega2;
}

inline std::complex<double> exponential_integral(
    std::complex<double> rate, double dt) {
    const std::complex<double> scaled = rate * dt;
    if (std::abs(scaled) < 1.0e-5) {
        const std::complex<double> s2 = scaled * scaled / 2.0;
        const std::complex<double> s3 = s2 * scaled / 3.0;
        const std::complex<double> s4 = s3 * scaled / 4.0;
        return dt * (1.0 + scaled + s2 + s3 + s4);
    }
    return complex_expm1(scaled) / rate;
}

inline double critical_moments(double gamma, double dt, double *first,
                               double *second) {
    const double decay = std::exp(-2.0 * gamma * dt);
    const double zero = gamma == 0.0
        ? dt : -std::expm1(-2.0 * gamma * dt) / (2.0 * gamma);
    const double scaled = 2.0 * gamma * dt;
    if (std::abs(scaled) < 1.0e-4) {
        const double dt2 = dt * dt;
        *first = dt2 * (0.5 - scaled / 3.0 + scaled * scaled / 8.0
                        - scaled * scaled * scaled / 30.0);
        *second = dt2 * dt * (1.0 / 3.0 - scaled / 4.0
                              + scaled * scaled / 10.0
                              - scaled * scaled * scaled / 36.0);
    } else {
        const double rate = 2.0 * gamma;
        *first = (zero - dt * decay) / rate;
        *second = (2.0 * zero - dt * decay * (2.0 + scaled))
            / (rate * rate);
    }
    return zero;
}

inline void zoh_matrix(const ForcedMode &mode, double dt, double *matrix,
                       double *input_q, double *input_v);

SpeedQuadratic make_speed_quadratic(const ForcedMode &mode, double dt);
void cache_mode_coefficients(ForcedMode &mode, double dt);

inline void zoh_matrix(const ForcedMode &mode, double dt, double *matrix,
                       double *input_q, double *input_v) {
    const double omega2 = mode.omega * mode.omega;
    const double discriminant = mode.gamma * mode.gamma - omega2;
    double a = 0.0;
    double b = 0.0;
    double d = 0.0;
    double a_minus_one = 0.0;
    if (near_critical(omega2, mode.gamma * mode.gamma)) {
        const double decay = std::exp(-mode.gamma * dt);
        a = decay * (1.0 + mode.gamma * dt);
        b = decay * dt;
        d = decay * (1.0 - mode.gamma * dt);
        a_minus_one = std::expm1(-mode.gamma * dt)
            + mode.gamma * dt * decay;
    } else if (discriminant < 0.0) {
        const double delta = std::sqrt(-discriminant);
        const double angle = delta * dt;
        const double decay = std::exp(-mode.gamma * dt);
        const double sine = std::sin(angle) / delta;
        b = decay * sine;
        a = decay * std::cos(angle) + mode.gamma * b;
        d = a - 2.0 * mode.gamma * b;
        a_minus_one = complex_expm1(
            std::complex<double>(-mode.gamma * dt, angle)).real()
            + mode.gamma * b;
    } else {
        const double delta = std::sqrt(discriminant);
        const double plus = std::exp((-mode.gamma + delta) * dt);
        const double minus = plus * std::exp(-2.0 * delta * dt);
        b = plus * (-std::expm1(-2.0 * delta * dt)) / (2.0 * delta);
        const double mean = 0.5 * (plus + minus);
        a = mean + mode.gamma * b;
        d = mean - mode.gamma * b;
        a_minus_one = 0.5 * (std::expm1((-mode.gamma + delta) * dt)
                             + std::expm1((-mode.gamma - delta) * dt))
            + mode.gamma * b;
    }
    matrix[0] = a;
    matrix[1] = b;
    matrix[2] = -omega2 * b;
    matrix[3] = d;
    *input_q = -a_minus_one / omega2;
    *input_v = b;
}

inline ForcedState forced_step(ForcedMode &mode, double u) {
    const ForcedState result{
        mode.a00 * mode.q + mode.a01 * mode.v + mode.input_q * u,
        mode.a10 * mode.q + mode.a11 * mode.v + mode.input_v * u,
    };
    mode.q = result.q;
    mode.v = result.v;
    return result;
}

inline double modal_speed_integral(const ForcedMode &mode, double u) {
    const double sine = mode.speed_u * u - mode.speed_q * mode.q
        - mode.speed_v * mode.v;
    const double mixed = mode.v + mode.speed_mix * sine;
    const double value = mode.speed_scale * mixed * mixed
        + mode.speed_residual * sine * sine;
    return value < 0.0 ? 0.0 : value;
}

inline double modal_energy(const ForcedMode &mode) {
    return 0.5 * mode.mass * (mode.v * mode.v
        + mode.omega * mode.omega * mode.q * mode.q);
}

}  // namespace pbr
