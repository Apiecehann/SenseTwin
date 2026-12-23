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

    void add_harmonic(Complex exponent, int k) {
        const Complex phase(0.0, 2.0 * pi * k / span);
        const Complex step = std::exp(phase);
        Complex value = weight(k) * integral(exponent - phase)
            * std::exp(phase * (1.0 - span / 2));
        for (auto &tap : taps) {
            tap += value;
            value *= step;
        }
    }

public:
    explicit ModalReceiver(Complex exponent) {
        for (int k = -band - 2; k <= band + 2; ++k) {
            add_harmonic(exponent, k);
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
