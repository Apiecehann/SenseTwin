// Parallel contact rows with deterministic event-ordered error/force mixing.
#include "principled_pulse_internal.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include "contact_pulse.h"
#include "pbr_common.h"
#include "pbr_parallel.h"

namespace pbr {
namespace {

size_t event_offset(const Plan &plan, int e) {
    return static_cast<size_t>(e) * static_cast<size_t>(plan.stride);
}

void clear_event_buffers(const Plan &plan) {
    const size_t cells = static_cast<size_t>(plan.n_events)
        * static_cast<size_t>(plan.stride);
    std::fill_n(plan.event_force, cells, 0.0);
    std::fill_n(plan.event_dforce_dt, cells, 0.0);
}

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
    if (!impact_event_row_is_valid(event, plan.sample_rate, plan.n_samples)) {
        return -2;
    }
    const double position = event[0] * plan.sample_rate;
    plan.start[e] = static_cast<int>(std::floor(position));
    const bool rendered = render_contact_pulse(
        event, plan.sample_rate, fir8, fir16,
        plan.event_force + event_offset(plan, e),
        plan.event_dforce_dt + event_offset(plan, e), plan.stride,
        plan.length[e]);
    return rendered ? 0 : -3;
}

int first_event_error(const std::vector<int> &statuses) {
    for (int status : statuses) {
        if (status != 0) return status;
    }
    return 0;
}

bool pulse_scratch_valid(size_t cells, size_t scratch_budget) {
    return cells <= scratch_budget / (2 * sizeof(double));
}

bool publish_finite_pulses(const std::vector<double> &pulses,
                           const std::vector<double> &derivatives,
                           Plan &plan) {
    if (!all_true({finite_array(pulses.data(), pulses.size()),
                   finite_array(derivatives.data(), derivatives.size())})) {
        return false;
    }
    std::copy(pulses.begin(), pulses.end(), plan.event_force);
    std::copy(derivatives.begin(), derivatives.end(), plan.event_dforce_dt);
    return true;
}

}  // namespace

bool impact_event_row_is_valid(const double *event, double sample_rate,
                               int n_samples) {
    const double position = event[0] * sample_rate;
    return all_true({
        finite_array(event, kEventRow), event[0] >= 0.0,
        std::isfinite(position), position < static_cast<double>(n_samples),
    });
}

int render_impact_event_pulses(Plan &plan) {
    const std::vector<double> fir8 = decimation_kernel(8);
    const std::vector<double> fir16 = decimation_kernel(16);
    std::vector<int> statuses(static_cast<size_t>(plan.n_events), 0);
    const auto render = [&](int e) {
        statuses[static_cast<size_t>(e)] =
            render_event(plan, e, fir8, fir16);
    };
    ParallelRuntime::instance().run_independent(plan.n_events, render);
    const int error = first_event_error(statuses);
    if (error != 0) return error;
    for (int e = 0; e < plan.n_events; ++e) mix_event(plan, e);
    return 0;
}

int finish_prepared_pulses(int code, const std::vector<double> &pulses,
                           const std::vector<double> &derivatives,
                           Plan &plan) {
    if (code != 0) return code;
    return publish_finite_pulses(pulses, derivatives, plan) ? 0 : -2;
}

int prepare_impact_pulse_tables(Plan &plan, size_t scratch_budget) {
    const size_t cells = static_cast<size_t>(plan.n_events)
        * static_cast<size_t>(plan.stride);
    if (!pulse_scratch_valid(cells, scratch_budget)) return -1;
    std::vector<double> pulses(cells), derivatives(cells);
    Plan temporary = plan;
    temporary.event_force = pulses.data();
    temporary.event_dforce_dt = derivatives.data();
    clear_event_buffers(temporary);
    const int code = render_impact_event_pulses(temporary);
    return finish_prepared_pulses(code, pulses, derivatives, plan);
}

}  // namespace pbr
