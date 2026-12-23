// Time grid and causal receiver for one SDT friction voice.
#pragma once

#include <array>
#include <limits>

#include "pbr_dsp.h"
#include "sdt_friction_internal.h"
#include "sdt_runtime.h"

namespace pbr {

inline int friction_steps(const FrictionParams &p) {
    const auto band = std::minmax_element(p.frequency_hz,
                                          p.frequency_hz + p.n_modes);
    const double peak = *band.second;
    // Preserve resolved SDT voices. For refinement, sinc loss < 0.001.
    const double steps = 12.0 * peak <= p.sample_rate
        ? 1.0 : std::ceil(96.0 * peak / p.sample_rate);
    const double angle = 2 * pi * *band.first / (steps * p.sample_rate);
    // Below this angle 1-cos(angle) loses >0.1% precision in FP64.
    if (!all_true({steps <= std::numeric_limits<int>::max(),
                   angle >= 1.e-6})) return 0;
    return static_cast<int>(steps);
}

// The batch session already owns the SDT mutex.
class FrictionRate {
public:
    FrictionRate(double output, int steps) : output_(output) {
        SDT_setSampleRate(output * steps);
    }
    ~FrictionRate() { SDT_setSampleRate(output_); }

private:
    double output_;
};

class FrictionReceiver {
public:
    FrictionReceiver(double output, int steps) : active_(steps > 1) {
        for (size_t i = 0; i < filters_.size(); ++i) {
            const double angle = (i + 0.5) * pi / (2 * filters_.size());
            const double q = 0.5 / std::cos(angle);
            filters_[i].configure(0.42 * output, q, output * steps);
        }
    }

    double process(double x) {
        if (!active_) return x;
        for (auto &filter : filters_) {
            filter.process(x);
            x = filter.lowpass();
        }
        return x;
    }

private:
    bool active_;
    std::array<Svf, 24> filters_;
};

}  // namespace pbr
