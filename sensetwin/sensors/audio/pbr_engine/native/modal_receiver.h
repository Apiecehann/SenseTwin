// Causal pressure integrals for the rigid impact bank.
#pragma once

#include "pbr_common.h"

#include <array>
#include <complex>

namespace pbr {

class ModalReceiver {
    using Complex = std::complex<double>;
    static constexpr int span = 96;
    static constexpr int band = 42;
    using Samples = std::array<Complex, span>;

    Samples taps{};
    Samples history{};
    int cursor = 0;

    // Multiplication by the centered Blackman window convolves the
    // rectangular Fourier series with five real Fourier coefficients.
    static double weight(int k) {
        return (0.42 * (std::abs(k) <= band)
            + 0.25 * (std::abs(k - 1) <= band)
            + 0.25 * (std::abs(k + 1) <= band)
            + 0.04 * (std::abs(k - 2) <= band)
            + 0.04 * (std::abs(k + 2) <= band)) / span;
    }

    // Integral of exp(z*u) over 0 <= u <= 1, including near resonance.
    static Complex integral(Complex z) {
        if (std::abs(z) < 1e-5) {
            return 1.0 + z * (0.5 + z / 6.0);
        }
        return (std::exp(z) - 1.0) / z;
    }

    // Integral of u*exp(z*u), the limit for a repeated real pole.
    static Complex moment(Complex z) {
        if (std::abs(z) < 1e-4) {
            return 0.5 + z * (1.0 / 3.0 + z / 8.0);
        }
        return (std::exp(z) - integral(z)) / z;
    }

    // Pack the two real impulse responses of a held oscillator into
    // real and imaginary taps. Time is measured in sample periods.
    static Complex pair_integral(Complex z, Complex delta) {
        const Complex i(0., 1.);
        if (std::abs(delta) < 1e-7) {
            return integral(z) + i * moment(z);
        }
        const Complex plus = integral(z + delta);
        const Complex minus = integral(z - delta);
        return 0.5 * (plus + minus + i * (plus - minus) / delta);
    }

    template<class Integral>
    void add_harmonic(Integral evaluate, int k) {
        const Complex phase(0.0, 2.0 * pi * k / span);
        const Complex step = std::exp(phase);
        Complex value = weight(k) * evaluate(phase)
            * std::exp(phase * (1.0 - span / 2));
        for (auto &tap : taps) {
            tap += value;
            value *= step;
        }
    }

public:
    explicit ModalReceiver(Complex exponent) {
        for (int k = -band - 2; k <= band + 2; ++k) {
            add_harmonic([=](Complex p) { return integral(exponent - p); },
                         k);
        }
    }

    ModalReceiver(double frequency, double decay, double rate) {
        const double omega = frequency / rate;
        const double gamma = decay / rate;
        const auto delta = std::sqrt(Complex(gamma * gamma - omega * omega));
        const auto evaluate = [=](Complex phase) {
            return pair_integral(-gamma - phase, delta);
        };
        for (int k = -band - 2; k <= band + 2; ++k) {
            add_harmonic(evaluate, k);
        }
    }

    // Sample at interval opening. Only completed intervals contribute.
    double sample(Complex opening) {
        double result = 0.0;
        int index = cursor;
        for (const auto &tap : taps) {
            index = (index + span - 1) % span;
            const auto &past = history[index];
            result += tap.real() * past.real() - tap.imag() * past.imag();
        }
        history[cursor] = opening;
        cursor = (cursor + 1) % span;
        return result;
    }
};

}  // namespace pbr
