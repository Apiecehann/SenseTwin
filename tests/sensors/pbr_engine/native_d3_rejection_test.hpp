// Transactional NaN, infinity, and overflow diagnostics for native D3 energy.
#pragma once

#include <array>
#include <limits>

#include "native_d3_test_support.hpp"

namespace d3_rejection {
namespace {

using d3::Case;
using d3::Outputs;

inline void set_nonfinite(Case &c, int field, double value) {
    const std::array<double *, 7> targets = {
        c.modes.data(), c.quad.data(), c.radiation.data(), c.forcing.data(),
        c.initial_q.data(), c.initial_v.data(), c.allowance.data(),
    };
    *targets.at(static_cast<size_t>(field)) = value;
}

inline void require_summary_sentinels(const std::vector<double> &summary,
                                      const std::vector<double> &work) {
    for (double item : summary) {
        d3::require(item == 0.25, "summary write");
    }
    for (double item : work) {
        d3::require(item == 0.25, "checkpoint work write");
    }
}

inline void check_nonfinite_case(const Case &c, int field, size_t budget) {
    Outputs out(c.n_samples);
    std::vector<double> summary(10, 0.25);
    std::vector<double> work(c.checkpoints.size(), 0.25);
    if (field < 4) {
        d3::require(d3::modal(c, out, budget) == -2, "modal nonfinite");
        d3::require_unchanged(out);
    }
    if (field < 6) {
        d3::require(d3::forced(c, out, budget) == -2, "forced nonfinite");
        d3::require_unchanged(out);
    }
    d3::require(d3::summary(c, summary, d3::summary_min(c, false)) == -2,
                "summary nonfinite");
    d3::require(d3::checkpoints(c, summary, work, d3::summary_min(c, true))
                == -2, "checkpoint nonfinite");
    require_summary_sentinels(summary, work);
}

inline void check_overflow(size_t budget) {
    Case c = d3::make_case(9, 17);
    std::fill(c.forcing.begin(), c.forcing.end(), 1.0e308);
    Outputs out(c.n_samples);
    std::vector<double> summary(10, 0.25);
    std::vector<double> work(c.checkpoints.size(), 0.25);
    d3::require(d3::modal(c, out, budget) == -2, "modal overflow");
    d3::require_unchanged(out);
    d3::require(d3::forced(c, out, budget) == -2, "forced overflow");
    d3::require_unchanged(out);
    d3::require(d3::summary(c, summary, d3::summary_min(c, false)) == -2,
                "summary overflow");
    d3::require(d3::checkpoints(c, summary, work, d3::summary_min(c, true))
                == -2, "checkpoint overflow");
    require_summary_sentinels(summary, work);
}

inline void run() {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const size_t budget = d3::energy_min(17);
    for (double value : {nan, inf}) {
        for (int field = 0; field < 7; ++field) {
            Case c = d3::make_case(9, 17);
            set_nonfinite(c, field, value);
            check_nonfinite_case(c, field, budget);
        }
    }
    check_overflow(budget);
}

}  // namespace
}  // namespace d3_rejection
