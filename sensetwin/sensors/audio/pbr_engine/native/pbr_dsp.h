// Stateful DSP primitives shared by the SDT voices: a topology-preserving
// state-variable filter, an asymmetric envelope follower and a seeded
// xorshift generator.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <tuple>

#include "pbr_common.h"

namespace pbr {

// Topology-preserving state-variable filter (Zavalishin). One `process` call
// updates the state and exposes the lowpass and bandpass outputs; `highpass`
// is the residual `input - lowpass` of that same call, so a highpass stage
// never needs a second filter instance.
class Svf {
public:
    // Caches one coefficient set. The key is exact cutoff/q/sample-rate;
    // callers must use this for time-varying controls as well.
    void configure(double cutoff_hz, double q, double sample_rate) {
        if (key_matches(cutoff_hz, q, sample_rate)) return;
        cutoff_ = cutoff_hz;
        q_ = q;
        sample_rate_ = sample_rate;
        update_coefficients(cutoff_hz, q, sample_rate);
    }

    void process(double x, double cutoff_hz, double q, double sample_rate) {
        configure(cutoff_hz, q, sample_rate);
        process(x);
    }

    // Processes with coefficients configured outside the sample loop.
    void process(double x) {
        const double v3 = x - ic2_;
        const double v1 = a1_ * ic1_ + a2_ * v3;
        const double v2 = ic2_ + a2_ * ic1_ + a3_ * v3;
        ic1_ = 2.0 * v1 - ic1_;
        ic2_ = 2.0 * v2 - ic2_;
        low_ = v2;
        band_ = v1;
    }

    double lowpass() const { return low_; }

    double bandpass() const { return band_; }

    double highpass(double x) const { return x - low_; }

private:
    void update_coefficients(double cutoff_hz, double q, double sample_rate) {
        const double hi = 0.42 * sample_rate;
        const double lo = std::min(45.0, hi * 0.5);
        const double fc = std::clamp(cutoff_hz, lo, hi);
        const double g = std::tan(pi * fc / sample_rate);
        const double k = 1.0 / std::max(q, 0.35);
        const double a1 = 1.0 / (1.0 + g * (g + k));
        const double a2 = g * a1;
        const double a3 = g * a2;
        a1_ = a1;
        a2_ = a2;
        a3_ = a3;
    }

    bool key_matches(double cutoff_hz, double q, double sample_rate) const {
        return std::tie(cutoff_, q_, sample_rate_)
            == std::tie(cutoff_hz, q, sample_rate);
    }

    double ic1_ = 0.0;
    double ic2_ = 0.0;
    double low_ = 0.0;
    double band_ = 0.0;
    double cutoff_ = -1.0;
    double q_ = 0.0;
    double sample_rate_ = 0.0;
    double a1_ = 0.0;
    double a2_ = 0.0;
    double a3_ = 0.0;
};

// Asymmetric one-pole envelope follower. `follow` takes the raw drive as well
// as the target so a silent source can snap the state to zero: a silent clip
// must stay bit-silent instead of leaking a decaying tail.
class EnvelopeFollower {
public:
    void set_times(double attack_s, double release_s, double sample_rate) {
        attack_ = 1.0 - std::exp(-1.0 / (attack_s * sample_rate));
        release_ = 1.0 - std::exp(-1.0 / (release_s * sample_rate));
    }

    void follow(double target, double drive) {
        value_ += coefficient_for(target) * (target - value_);
        if (drive <= 0.0 && value_ < kFloor) value_ = 0.0;
    }

    double value() const { return value_; }

    bool active() const { return value_ > kFloor; }

    static constexpr double kFloor = 1.0e-7;

private:
    double coefficient_for(double target) const {
        return target > value_ ? attack_ : release_;
    }

    double value_ = 0.0;
    double attack_ = 0.0;
    double release_ = 0.0;
};

// Seeded xorshift generator. The voices must be reproducible across processes
// for the same seed, so no standard library distribution is involved.
struct XorShift64 {
    explicit XorShift64(uint64_t seed)
        : state(seed ? seed : 0x9E3779B97F4A7C15ULL) {}

    double uniform01() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return static_cast<double>(state >> 11) * (1.0 / 9007199254740992.0);
    }

    double white() { return 2.0 * uniform01() - 1.0; }

    uint64_t state;
};

}  // namespace pbr
