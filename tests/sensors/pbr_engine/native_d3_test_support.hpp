// Reusable fixtures and strict comparisons for native D3 energy diagnostics.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "energy_blocks.hpp"
#include "forced_bank.h"
#include "modal_energy.h"

namespace d3 {

constexpr double kRate = 48000.0;
inline constexpr std::array<int, 8> kModeCounts{{
    0, 1, 7, 8, 9, 16, 17, 40,
}};
inline constexpr std::array<int, 4> kSampleCounts{{1, 2, 31, 257}};

inline void require(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}

inline void require_unchanged(
    const std::array<std::vector<double>, 5> &values) {
    for (const auto &plane : values) {
        for (double value : plane) {
            require(value == 0.25, "output write");
        }
    }
}

struct Case {
    int n_modes = 0;
    int n_samples = 0;
    std::vector<double> modes;
    std::vector<double> quad;
    std::vector<double> radiation;
    std::vector<double> forcing;
    std::vector<double> initial_q;
    std::vector<double> initial_v;
    std::vector<double> allowance;
    std::vector<int32_t> checkpoints;
};

struct Outputs {
    std::array<std::vector<double>, 5> values;

    explicit Outputs(int samples, double fill = 0.25)
        : values{std::vector<double>(static_cast<size_t>(samples), fill),
                 std::vector<double>(static_cast<size_t>(samples), fill),
                 std::vector<double>(static_cast<size_t>(samples), fill),
                 std::vector<double>(static_cast<size_t>(samples), fill),
                 std::vector<double>(static_cast<size_t>(samples), fill)} {}
};

inline void require_unchanged(const Outputs &out) {
    require_unchanged(out.values);
}

inline double damping_scale(int mode) {
    if (mode % 3 == 0) return 2.0;
    return mode % 3 == 1 ? 1.0 : 0.5;
}

inline double quad_sign(int mode) {
    return mode % 2 == 0 ? 1.0 : -1.0;
}

inline double initial_q_sign(int mode) {
    return mode % 2 == 0 ? 1.0 : -1.0;
}

inline double initial_v_sign(int mode) {
    return mode % 3 == 0 ? -1.0 : 1.0;
}

inline void configure_mode(Case &c, int j) {
    const double frequency = 100.0 + 37.0 * j;
    const double omega = 2.0 * pbr::pi * frequency;
    const double rt60 = pbr::ln1000() / omega * damping_scale(j);
    const double mass = 0.5 + 0.01 * j;
    const size_t mode = static_cast<size_t>(j);
    c.modes[4 * mode] = frequency;
    c.modes[4 * mode + 1] = rt60;
    c.modes[4 * mode + 2] = mass;
    c.modes[4 * mode + 3] = 0.2 - 0.003 * j;
    c.quad[mode] = 0.01 * quad_sign(j);
    c.radiation[mode] = 0.25 * 2.0 * mass * pbr::ln1000() / rt60;
    c.initial_q[mode] = 0.001 * initial_q_sign(j);
    c.initial_v[mode] = 0.002 * initial_v_sign(j);
}

inline void fill_forcing_mode(Case &c, int j) {
    const size_t mode = static_cast<size_t>(j);
    for (int i = 0; i < c.n_samples; ++i) {
        const size_t sample = static_cast<size_t>(i);
        c.forcing[mode * c.n_samples + sample] = 0.01
            * std::sin(0.17 * i + 0.3 * j);
    }
}

inline void fill_allowance(Case &c) {
    for (int i = 0; i < c.n_samples; ++i) {
        c.allowance[static_cast<size_t>(i)] = i % 11 == 0 ? 0.0
            : 0.0001 * (1 + i % 7);
    }
}

inline Case make_case(int n_modes, int n_samples) {
    Case c;
    c.n_modes = n_modes;
    c.n_samples = n_samples;
    c.modes.resize(static_cast<size_t>(4 * n_modes));
    c.quad.resize(static_cast<size_t>(n_modes));
    c.radiation.resize(static_cast<size_t>(n_modes));
    c.initial_q.resize(static_cast<size_t>(n_modes));
    c.initial_v.resize(static_cast<size_t>(n_modes));
    c.forcing.resize(static_cast<size_t>(n_modes) * n_samples);
    c.allowance.resize(static_cast<size_t>(n_samples));
    for (int j = 0; j < n_modes; ++j) {
        configure_mode(c, j);
        fill_forcing_mode(c, j);
    }
    fill_allowance(c);
    c.checkpoints = {0, 0, 1, n_samples / 2, n_samples / 2,
                     n_samples - 1, n_samples, n_samples};
    std::sort(c.checkpoints.begin(), c.checkpoints.end());
    return c;
}

inline void compare(const std::vector<double> &a,
                    const std::vector<double> &b, const char *label) {
    require(a.size() == b.size(), "size mismatch");
    double max_abs = 0.0;
    double scale = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        max_abs = std::max(max_abs, std::abs(a[i] - b[i]));
        scale = std::max(scale, std::abs(b[i]));
    }
    const double relative = max_abs / std::max(scale, 1.0e-300);
    std::printf("%s max_abs=%.17g relative=%.17g\n", label, max_abs,
                relative);
    require(max_abs <= 2.0e-12 + 2.0e-11 * scale, "numeric mismatch");
}

inline void compare_outputs(const Outputs &a, const Outputs &b,
                            const char *label) {
    for (size_t i = 0; i < a.values.size(); ++i) {
        compare(a.values[i], b.values[i], label);
    }
}

inline size_t slot_bytes(int samples) {
    return pbr::detail::energy_slot_bytes(samples);
}

inline size_t energy_min(int samples) {
    return 5 * static_cast<size_t>(samples) * sizeof(double)
        + slot_bytes(samples);
}

inline size_t summary_min(const Case &c, bool checkpoints) {
    return pbr::detail::energy_summary_staging_bytes(c.n_samples)
        + (checkpoints ? c.checkpoints.size() * sizeof(double) : 0)
        + slot_bytes(c.n_samples);
}

inline int modal(const Case &c, Outputs &out, size_t budget,
                 bool transactional = false) {
    return pbr::measure_principled_modal_energy_impl(
        c.modes.data(), c.n_modes, c.quad.data(), c.radiation.data(),
        c.forcing.data(), kRate, out.values[0].data(), out.values[1].data(),
        out.values[2].data(), out.values[3].data(), out.values[4].data(),
        c.n_samples, budget, transactional);
}

inline int forced(const Case &c, Outputs &out, size_t budget,
                  bool transactional = false) {
    return pbr::measure_principled_modal_energy_forced_impl(
        c.modes.data(), c.n_modes, c.quad.data(), c.initial_q.data(),
        c.initial_v.data(), c.radiation.data(), c.forcing.data(), kRate,
        out.values[0].data(), out.values[1].data(), out.values[2].data(),
        out.values[3].data(), out.values[4].data(), c.n_samples, budget,
        transactional);
}

inline int summary(const Case &c, std::vector<double> &out, size_t budget) {
    return pbr::measure_principled_modal_energy_forced_summary_impl(
        c.modes.data(), c.n_modes, c.quad.data(), c.initial_q.data(),
        c.initial_v.data(), c.radiation.data(), c.forcing.data(),
        c.allowance.data(), kRate, out.data(), c.n_samples, budget);
}

inline int checkpoints(const Case &c, std::vector<double> &out,
                       std::vector<double> &work, size_t budget) {
    return pbr::measure_forced_summary_checkpoints_impl(
        c.modes.data(), c.n_modes, c.quad.data(), c.initial_q.data(),
        c.initial_v.data(), c.radiation.data(), c.forcing.data(),
        c.allowance.data(), kRate, out.data(), c.n_samples,
        c.checkpoints.data(), static_cast<int>(c.checkpoints.size()),
        work.data(), budget);
}

inline void check_residual(const Case &c, const Outputs &out) {
    double scale = 0.0;
    for (const auto &values : out.values) {
        for (double value : values) scale = std::max(scale, std::abs(value));
    }
    double max_residual = 0.0;
    for (double value : out.values[4]) {
        max_residual = std::max(max_residual, std::abs(value));
    }
    std::printf("residual max_abs=%.17g scale=%.17g\n", max_residual, scale);
    for (double value : out.values[4]) {
        require(std::abs(value) <= 5.0e-12 * std::max(scale, 1.0e-300),
                "residual exceeds scale tolerance");
    }
}

inline double updated_ratio(double work, double allowance, double ratio) {
    if (work > allowance && allowance > 0.0) {
        return std::max(ratio, work / allowance);
    }
    return ratio;
}

inline void check_summary_parity(const Case &c, const Outputs &full,
                                 const std::vector<double> &summary) {
    require(summary.size() == 10, "summary size");
    const auto &energy = full.values[0];
    const auto &work = full.values[1];
    const auto &radiated = full.values[2];
    const auto &loss = full.values[3];
    const auto &residual = full.values[4];
    double max_residual = 0.0;
    double max_energy = 0.0;
    double max_work = 0.0;
    double max_radiated = 0.0;
    double max_loss = 0.0;
    double ratio = 1.0;
    for (int i = 0; i < c.n_samples; ++i) {
        const size_t s = static_cast<size_t>(i);
        max_residual = std::max(max_residual, std::abs(residual[s]));
        max_energy = std::max(max_energy, std::abs(energy[s]));
        max_work = std::max(max_work, std::abs(work[s]));
        max_radiated = std::max(max_radiated, std::abs(radiated[s]));
        max_loss = std::max(max_loss, std::abs(loss[s]));
        ratio = updated_ratio(work[s], c.allowance[s], ratio);
    }
    const std::vector<double> expected = {
        energy.back(), work.back(), radiated.back(), loss.back(), max_residual,
        max_energy, max_work, max_radiated, max_loss, ratio,
    };
    compare(summary, expected, "summary-vs-full");
}

}  // namespace d3
