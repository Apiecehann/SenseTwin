// Internal impact-plan storage and argument validation.
#pragma once

#include "pbr_common.h"

#include <cmath>
#include <vector>

#include "contact_pulse.h"

namespace pbr {
namespace {

// Width of one event row: time, approach velocity, effective mass, contact
// stiffness, contact dissipation and contact duration.
constexpr int kEventRow = 6;
}  // namespace

// One impact plan: the two modal banks, the event table and the caller's
// buffers, plus the per-event schedule this kernel derives from them.
struct Plan {
    const double *modes_a = nullptr;
    int n_modes_a = 0;
    const double *quad_a = nullptr;
    const double *pickup_a = nullptr;
    const double *modes_b = nullptr;
    int n_modes_b = 0;
    const double *quad_b = nullptr;
    const double *pickup_b = nullptr;
    const double *listener_real_a = nullptr;
    const double *listener_imag_a = nullptr;
    const double *listener_real_b = nullptr;
    const double *listener_imag_b = nullptr;
    int listener_stride = 0;
    bool listener_readout = false;
    const double *events = nullptr;
    int n_events = 0;
    const double *seating = nullptr;
    double sample_rate = 0.0;
    double *audio = nullptr;
    double *force = nullptr;
    double *dforce_dt = nullptr;
    double *event_force = nullptr;
    double *event_dforce_dt = nullptr;
    const double *pulses = nullptr;
    int stride = 0;
    int n_samples = 0;
    std::vector<int> start;
    std::vector<int> length;
};

namespace {

// A bank is unused, or it is present in both its buffers and its pickups.
inline bool present_or_unused(const double *values, int count) {
    return count == 0 || values != nullptr;
}

// The event table is `n_events * stride` cells; the product must not wrap.
inline bool event_table_is_addressable(int n_events, int stride) {
    if (n_events == 0) return true;
    const size_t cells = static_cast<size_t>(n_events)
        * static_cast<size_t>(stride);
    return cells / static_cast<size_t>(n_events)
        == static_cast<size_t>(stride);
}

inline bool clip_arguments_are_valid(const Plan &plan) {
    const bool listener_stride_ok = !plan.listener_readout
        || plan.listener_stride == 0 || plan.listener_stride == plan.n_samples;
    return all_true({
        listener_stride_ok,
        plan.n_samples > 0,
        plan.n_events >= 0,
        plan.n_modes_a >= 0,
        plan.n_modes_b >= 0,
        std::isfinite(plan.sample_rate),
        plan.sample_rate > 0.0,
        plan.sample_rate <= 1.0e7,
        plan.audio != nullptr,
    });
}

inline bool full_clip_arguments_are_valid(const Plan &plan) {
    return clip_arguments_are_valid(plan)
        && plan.force != nullptr && plan.dforce_dt != nullptr;
}

inline bool event_buffers_are_valid(const Plan &plan) {
    return all_true({
        plan.events != nullptr,
        plan.event_force != nullptr,
        plan.event_dforce_dt != nullptr,
    });
}

inline bool bank_buffers_are_valid(const Plan &plan) {
    return all_true({
        present_or_unused(plan.modes_a, plan.n_modes_a),
        present_or_unused(plan.pickup_a, plan.n_modes_a),
        present_or_unused(plan.modes_b, plan.n_modes_b),
        present_or_unused(plan.pickup_b, plan.n_modes_b),
    });
}

inline bool event_arguments_are_valid(const Plan &plan) {
    return all_true({
        event_buffers_are_valid(plan),
        plan.stride > fir_span,
        bank_buffers_are_valid(plan),
        event_table_is_addressable(plan.n_events, plan.stride),
    });
}

inline bool seating_in_unit_range(const double *seating, int n_samples) {
    for (int i = 0; i < n_samples; ++i) {
        if (!in_range(seating[i], 0.0, 1.0)) return false;
    }
    return true;
}

// An absent seating envelope means the body is not damped by the seat.
inline bool seating_is_valid(const double *seating, int n_samples) {
    return seating == nullptr || seating_in_unit_range(seating, n_samples);
}

}  // namespace
}  // namespace pbr
