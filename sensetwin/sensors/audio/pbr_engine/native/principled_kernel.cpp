// Orchestration of the SDT-free principled impact kernel.
#include "principled_kernel.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include "contact_pulse.h"
#include "modal_bank.h"

namespace pbr {
namespace {

// Width of one event row: time, approach velocity, effective mass, contact
// stiffness, contact dissipation and contact duration.
constexpr int kEventRow = 6;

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
    int stride = 0;
    int n_samples = 0;
    std::vector<int> start;
    std::vector<int> length;
};

// A bank is unused, or it is present in both its buffers and its pickups.
bool present_or_unused(const double *values, int count) {
    return count == 0 || values != nullptr;
}

// The event table is `n_events * stride` cells; the product must not wrap.
bool event_table_is_addressable(int n_events, int stride) {
    if (n_events == 0) return true;
    const size_t cells = static_cast<size_t>(n_events)
        * static_cast<size_t>(stride);
    return cells / static_cast<size_t>(n_events) == static_cast<size_t>(stride);
}

bool clip_arguments_are_valid(const Plan &plan) {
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
        plan.force != nullptr,
        plan.dforce_dt != nullptr,
    });
}

bool event_arguments_are_valid(const Plan &plan) {
    return all_true({
        plan.events != nullptr,
        plan.event_force != nullptr,
        plan.event_dforce_dt != nullptr,
        plan.stride > fir_span,
        present_or_unused(plan.modes_a, plan.n_modes_a),
        present_or_unused(plan.pickup_a, plan.n_modes_a),
        present_or_unused(plan.modes_b, plan.n_modes_b),
        present_or_unused(plan.pickup_b, plan.n_modes_b),
        event_table_is_addressable(plan.n_events, plan.stride),
    });
}

bool seating_in_unit_range(const double *seating, int n_samples) {
    for (int i = 0; i < n_samples; ++i) {
        if (!in_range(seating[i], 0.0, 1.0)) return false;
    }
    return true;
}

// An absent seating envelope means the body is not damped by the seat.
bool seating_is_valid(const double *seating, int n_samples) {
    return seating == nullptr || seating_in_unit_range(seating, n_samples);
}

void clear_clip_buffers(const Plan &plan) {
    std::fill_n(plan.audio, plan.n_samples, 0.0);
    std::fill_n(plan.force, plan.n_samples, 0.0);
    std::fill_n(plan.dforce_dt, plan.n_samples, 0.0);
}

void clear_event_buffers(const Plan &plan) {
    const size_t cells = static_cast<size_t>(plan.n_events)
        * static_cast<size_t>(plan.stride);
    std::fill_n(plan.event_force, cells, 0.0);
    std::fill_n(plan.event_dforce_dt, cells, 0.0);
}

bool event_row_is_valid(const double *event, double sample_rate,
                        int n_samples) {
    const double position = event[0] * sample_rate;
    return all_true({
        finite_array(event, kEventRow),
        event[0] >= 0.0,
        std::isfinite(position),
        position < static_cast<double>(n_samples),
    });
}

// Cell offset of event `e` inside the event table.
size_t event_offset(const Plan &plan, int e) {
    return static_cast<size_t>(e) * static_cast<size_t>(plan.stride);
}

// Adds one event's pulse into the clip's contact-force channels.
void mix_event(const Plan &plan, int e) {
    const double *force = plan.event_force + event_offset(plan, e);
    const double *slope = plan.event_dforce_dt + event_offset(plan, e);
    const int first = plan.start[e];
    const int span = std::min(plan.length[e], plan.n_samples - first);
    for (int i = 0; i < span; ++i) {
        plan.force[first + i] += force[i];
        plan.dforce_dt[first + i] += slope[i];
    }
}

int render_event(Plan &plan, int e, const std::vector<double> &fir8,
                 const std::vector<double> &fir16) {
    const double *event =
        plan.events + static_cast<size_t>(e) * static_cast<size_t>(kEventRow);
    if (!event_row_is_valid(event, plan.sample_rate, plan.n_samples)) return -2;
    const double position = event[0] * plan.sample_rate;
    plan.start[e] = static_cast<int>(std::floor(position));
    // The pulse buffer is the event's own row; the clip mix is applied after.
    const bool rendered = render_contact_pulse(
        event, plan.sample_rate, fir8, fir16,
        plan.event_force + event_offset(plan, e),
        plan.event_dforce_dt + event_offset(plan, e), plan.stride,
        plan.length[e]);
    if (!rendered) return -3;
    mix_event(plan, e);
    return 0;
}

int render_event_pulses(Plan &plan) {
    const std::vector<double> fir8 = decimation_kernel(8);
    const std::vector<double> fir16 = decimation_kernel(16);
    for (int e = 0; e < plan.n_events; ++e) {
        const int code = render_event(plan, e, fir8, fir16);
        if (code) return code;
    }
    return 0;
}

const double *selected_listener_gain(const double *values, const Plan &plan) {
    return plan.listener_readout ? values : nullptr;
}

// A bank with no modes contributes nothing and is not an error.
bool render_bank(const Plan &plan, const double *modes, int n_modes,
                 const double *quad, const double *pickup,
                 const double *listener_real, const double *listener_imag) {
    if (n_modes == 0) return true;
    return render_modal_bank(modes, n_modes, quad,
                             selected_listener_gain(listener_real, plan),
                             selected_listener_gain(listener_imag, plan),
                             plan.listener_stride, plan.listener_readout,
                             pickup, plan.n_events,
                             plan.start.data(), plan.length.data(),
                             plan.event_force, plan.stride, plan.seating,
                             plan.sample_rate, plan.audio, plan.n_samples);
}

bool render_both_banks(const Plan &plan) {
    const bool banks_ok =
        render_bank(plan, plan.modes_a, plan.n_modes_a, plan.quad_a,
                    plan.pickup_a, plan.listener_real_a,
                    plan.listener_imag_a) &&
        render_bank(plan, plan.modes_b, plan.n_modes_b, plan.quad_b,
                    plan.pickup_b, plan.listener_real_b,
                    plan.listener_imag_b);
    return all_true({
        banks_ok,
        finite_array(plan.force, static_cast<size_t>(plan.n_samples)),
        finite_array(plan.dforce_dt, static_cast<size_t>(plan.n_samples)),
    });
}

int render_banks(const Plan &plan) {
    if (!seating_is_valid(plan.seating, plan.n_samples)) return -2;
    return render_both_banks(plan) ? 0 : -2;
}

int render_plan(Plan &plan) {
    if (!event_arguments_are_valid(plan)) return -1;
    plan.start.assign(static_cast<size_t>(plan.n_events), 0);
    plan.length.assign(static_cast<size_t>(plan.n_events), 0);
    clear_event_buffers(plan);
    const int code = render_event_pulses(plan);
    return code ? code : render_banks(plan);
}

}  // namespace

int render_principled_impacts_impl(
    const double *modes_a, int n_modes_a, const double *quad_a,
    const double *ev_pickup_a, const double *modes_b, int n_modes_b,
    const double *quad_b, const double *ev_pickup_b, const double *events,
    int n_events, const double *seating_decay, double sample_rate,
    double *out_audio, double *out_force, double *out_dforce_dt,
    double *event_force, double *event_dforce_dt, int pulse_stride,
    int n_samples, const double *listener_real_a,
    const double *listener_imag_a, const double *listener_real_b,
    const double *listener_imag_b, int listener_stride, bool listener_readout
) {
    Plan plan;
    plan.modes_a = modes_a;
    plan.n_modes_a = n_modes_a;
    plan.quad_a = quad_a;
    plan.pickup_a = ev_pickup_a;
    plan.modes_b = modes_b;
    plan.n_modes_b = n_modes_b;
    plan.quad_b = quad_b;
    plan.pickup_b = ev_pickup_b;
    plan.listener_real_a = listener_real_a;
    plan.listener_imag_a = listener_imag_a;
    plan.listener_real_b = listener_real_b;
    plan.listener_imag_b = listener_imag_b;
    plan.listener_stride = listener_stride;
    plan.listener_readout = listener_readout;
    plan.events = events;
    plan.n_events = n_events;
    plan.seating = seating_decay;
    plan.sample_rate = sample_rate;
    plan.audio = out_audio;
    plan.force = out_force;
    plan.dforce_dt = out_dforce_dt;
    plan.event_force = event_force;
    plan.event_dforce_dt = event_dforce_dt;
    plan.stride = pulse_stride;
    plan.n_samples = n_samples;
    if (!clip_arguments_are_valid(plan)) return -1;
    clear_clip_buffers(plan);
    if (n_events == 0) return 0;
    return render_plan(plan);
}

}  // namespace pbr
