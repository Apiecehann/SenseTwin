// Orchestration of the SDT-free principled impact kernel.
#include "principled_kernel.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include "modal_bank.h"
#include "principled_plan.h"

namespace pbr {
namespace {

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
    if (plan.force == nullptr) return;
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
    if (!event_row_is_valid(event, plan.sample_rate, plan.n_samples)) {
        return -2;
    }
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
                             plan.pulses, plan.stride, plan.seating,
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

bool bank_pulse_arguments_are_valid(const Plan &plan) {
    const size_t cells = static_cast<size_t>(plan.n_events)
        * static_cast<size_t>(plan.stride);
    return all_true({
        plan.events != nullptr,
        plan.pulses != nullptr,
        plan.stride > fir_span,
        present_or_unused(plan.modes_a, plan.n_modes_a),
        present_or_unused(plan.pickup_a, plan.n_modes_a),
        event_table_is_addressable(plan.n_events, plan.stride),
        finite_array(plan.pulses, cells),
    });
}

bool prepare_pulse_starts(Plan &plan) {
    plan.start.assign(static_cast<size_t>(plan.n_events), 0);
    plan.length.assign(static_cast<size_t>(plan.n_events), plan.stride);
    for (int e = 0; e < plan.n_events; ++e) {
        const double *event =
            plan.events + static_cast<size_t>(e) * kEventRow;
        if (!event_row_is_valid(event, plan.sample_rate, plan.n_samples)) {
            return false;
        }
        plan.start[e] = static_cast<int>(
            std::floor(event[0] * plan.sample_rate));
    }
    return true;
}

Plan make_pulse_plan(const double *events, int n_events, double sample_rate,
                     const double *pulses, double *derivatives, int stride,
                     int n_samples) {
    Plan plan;
    plan.events = events; plan.n_events = n_events;
    plan.sample_rate = sample_rate; plan.event_dforce_dt = derivatives;
    plan.pulses = pulses; plan.stride = stride; plan.n_samples = n_samples;
    return plan;
}

int validate_nonempty_bank_pulses(const Plan &plan) {
    if (!bank_pulse_arguments_are_valid(plan)) return -1;
    return seating_is_valid(plan.seating, plan.n_samples) ? 0 : -2;
}

int bank_render_code(const Plan &plan) {
    const bool rendered = render_bank(
        plan, plan.modes_a, plan.n_modes_a, plan.quad_a, plan.pickup_a,
        plan.listener_real_a, plan.listener_imag_a);
    return rendered && finite_array(plan.audio,
                                    static_cast<size_t>(plan.n_samples))
        ? 0 : -2;
}

int render_nonempty_bank_pulses(Plan &plan) {
    const int valid = validate_nonempty_bank_pulses(plan);
    if (valid) return valid;
    if (!prepare_pulse_starts(plan)) return -2;
    return bank_render_code(plan);
}

bool pulse_only_arguments_are_valid(const Plan &plan) {
    return all_true({
        plan.n_samples > 0, plan.n_events >= 0, plan.stride >= 0,
        std::isfinite(plan.sample_rate), plan.sample_rate > 0.0,
        plan.sample_rate <= 1.0e7,
        present_or_unused(plan.events, plan.n_events),
        present_or_unused(plan.event_force, plan.n_events),
        present_or_unused(plan.event_dforce_dt, plan.n_events),
        plan.n_events == 0 || plan.stride > fir_span,
        event_table_is_addressable(plan.n_events, plan.stride),
    });
}

int prepare_pulse_only(Plan &plan) {
    if (!pulse_only_arguments_are_valid(plan)) return -1;
    return prepare_pulse_starts(plan) ? 0 : -2;
}

int render_prepared_pulses(Plan &plan) {
    const size_t cells = static_cast<size_t>(plan.n_events)
        * static_cast<size_t>(plan.stride);
    std::vector<double> pulses(cells), derivatives(cells);
    Plan temporary = plan;
    temporary.event_force = pulses.data();
    temporary.event_dforce_dt = derivatives.data();
    clear_event_buffers(temporary);
    const int code = render_event_pulses(temporary);
    if (code) return code;
    if (!all_true({finite_array(pulses.data(), cells),
                   finite_array(derivatives.data(), cells)})) return -2;
    std::copy(pulses.begin(), pulses.end(), plan.event_force);
    std::copy(derivatives.begin(), derivatives.end(), plan.event_dforce_dt);
    return 0;
}

}  // namespace

int prepare_principled_impact_pulses_impl(
    const double *events, int n_events, double sample_rate,
    double *out_pulses, double *out_derivatives, int pulse_stride,
    int n_samples
) {
    Plan plan = make_pulse_plan(events, n_events, sample_rate, out_pulses,
                                out_derivatives, pulse_stride, n_samples);
    plan.event_force = out_pulses;
    const int code = prepare_pulse_only(plan);
    if (code != 0 || plan.n_events == 0) return code;
    return render_prepared_pulses(plan);
}

int render_principled_impacts_impl(
    const double *modes_a, int n_modes_a, const double *quad_a,
    const double *ev_pickup_a, const double *modes_b, int n_modes_b,
    const double *quad_b, const double *ev_pickup_b, const double *events,
    int n_events, const double *seating_decay, double sample_rate,
    double *out_audio, double *out_force, double *out_dforce_dt,
    double *event_force, double *event_dforce_dt, int pulse_stride,
    int n_samples, const double *real_a, const double *imag_a,
    const double *real_b, const double *imag_b, int stride, bool readout
) {
    Plan plan = make_pulse_plan(events, n_events, sample_rate, event_force,
                                event_dforce_dt, pulse_stride, n_samples);
    plan.event_force = event_force; plan.modes_a = modes_a;
    plan.n_modes_a = n_modes_a; plan.quad_a = quad_a;
    plan.pickup_a = ev_pickup_a; plan.modes_b = modes_b;
    plan.n_modes_b = n_modes_b; plan.quad_b = quad_b;
    plan.pickup_b = ev_pickup_b;
    plan.listener_real_a = real_a; plan.listener_imag_a = imag_a;
    plan.listener_real_b = real_b; plan.listener_imag_b = imag_b;
    plan.listener_stride = stride; plan.listener_readout = readout;
    plan.seating = seating_decay; plan.audio = out_audio;
    plan.force = out_force; plan.dforce_dt = out_dforce_dt;
    if (!full_clip_arguments_are_valid(plan)) return -1;
    clear_clip_buffers(plan);
    if (n_events == 0) return 0;
    return render_plan(plan);
}

int render_principled_bank_from_pulses_impl(
    const double *modes, int n_modes, const double *quad,
    const double *listener_real, const double *listener_imag,
    int listener_stride, const double *pickup, const double *events,
    int n_events, const double *seating_decay, double sample_rate,
    double *audio, const double *pulses, int pulse_stride, int n_samples
) {
    Plan plan = make_pulse_plan(events, n_events, sample_rate,
                                pulses, nullptr, pulse_stride, n_samples);
    plan.modes_a = modes; plan.n_modes_a = n_modes; plan.quad_a = quad;
    plan.pickup_a = pickup; plan.listener_stride = listener_stride;
    plan.listener_real_a = listener_real; plan.listener_imag_a = listener_imag;
    plan.listener_readout = true; plan.seating = seating_decay;
    plan.audio = audio;
    if (!clip_arguments_are_valid(plan)) return -1;
    if (n_events == 0) return 0;
    return render_nonempty_bank_pulses(plan);
}

}  // namespace pbr
