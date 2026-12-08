// Hunt-Crossley contact pulse: one event, integrated then decimated.
#include "contact_pulse.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace pbr {
namespace {

// At least 160 integration points per elastic collision keep a light, stiff
// tip resolved; the ceiling stops a degenerate event from running forever.
constexpr double kIntegrationPoints = 160.0;
constexpr double kSubstepLimit = 4096.0;
// Contacts shorter than this need the finer oversampling factor.
constexpr double kShortContactSeconds = 8.0e-5;
constexpr int kOversampleFine = 16;
constexpr int kOversampleCoarse = 8;

// Resolved integration settings for one event: the contact duration chooses the
// oversampling factor, which in turn sets the substep count and the FIR.
struct ContactPlan {
    double v0 = 0.0;
    double mass = 0.0;
    double stiffness = 0.0;
    double dissipation = 0.0;
    double tau = 0.0;
    int oversample = kOversampleCoarse;
    double rate = 0.0;
    int substeps = 0;
    const std::vector<double> *fir = nullptr;
};

// Drift-kick Euler state of one unilateral Hunt-Crossley contact, where
// F = k x^1.5 max(0, 1 + hc v) for penetration x and closing velocity v.
class ContactState {
public:
    explicit ContactState(const ContactPlan &plan)
        : v_(plan.v0),
          mass_(plan.mass),
          stiffness_(plan.stiffness),
          dissipation_(plan.dissipation) {}

    // Integrates one output-rate frame and returns its mean force. Release
    // ends the frame early; the remaining substeps contribute nothing.
    double integrate_frame(double dt, int substeps) {
        double sum = 0.0;
        for (int i = 0; i < substeps; ++i) {
            x_ += dt * v_;
            if (x_ <= 0.0) {
                released_ = true;
                break;
            }
            const double force = force_at_state();
            v_ -= dt * force / mass_;
            sum += force;
        }
        return sum / static_cast<double>(substeps);
    }

    bool released() const { return released_; }

private:
    double force_at_state() const {
        return stiffness_ * x_ * std::sqrt(x_)
            * std::max(0.0, 1.0 + dissipation_ * v_);
    }

    double x_ = 0.0;
    double v_;
    double mass_;
    double stiffness_;
    double dissipation_;
    bool released_ = false;
};

bool contact_parameters_are_valid(const double *event) {
    return all_true({
        finite_array(event, 6),
        event[1] > 0.0,
        event[2] > 0.0,
        event[3] > 0.0,
        event[4] >= 0.0,
        event[5] > 0.0,
    });
}

// Hertzian-like contact duration: the reference form of a damped rebound.
double contact_duration(const ContactPlan &plan) {
    const double mass = plan.mass;
    const double stiffness = plan.stiffness;
    const double damping = 0.5625 * stiffness * stiffness * plan.v0;
    return 2.87 * std::pow((mass * mass) / damping, 0.2);
}

int oversample_for(double tau) {
    return tau < kShortContactSeconds ? kOversampleFine : kOversampleCoarse;
}

int substeps_for(double rate, double tau) {
    const double needed = std::ceil(kIntegrationPoints / (rate * tau));
    if (!std::isfinite(needed) || needed > kSubstepLimit) return 0;
    return std::max(1, static_cast<int>(needed));
}

bool plan_contact(const double *event, double sample_rate,
                  const std::vector<double> &fir8,
                  const std::vector<double> &fir16, ContactPlan &plan) {
    plan.v0 = event[1];
    plan.mass = event[2];
    plan.stiffness = event[3];
    plan.dissipation = event[4];
    plan.tau = contact_duration(plan);
    plan.oversample = oversample_for(plan.tau);
    plan.rate = plan.oversample * sample_rate;
    plan.substeps = substeps_for(plan.rate, plan.tau);
    plan.fir = plan.oversample == kOversampleFine ? &fir16 : &fir8;
    return all_true({
        contact_parameters_are_valid(event),
        std::isfinite(plan.tau),
        plan.tau > 0.0,
        plan.substeps > 0,
    });
}

// Fractional start of the event inside its sample, expressed in fine-rate
// steps, so the pulse keeps the sub-sample phase of the impact.
int initial_phase(double time_s, double sample_rate, int oversample) {
    const double position = time_s * sample_rate;
    const double fraction = position - std::floor(position);
    return std::clamp(static_cast<int>(std::llround(fraction * oversample)),
                      0, oversample);
}

// Upper bound on the fine-rate trace that still leaves room for the FIR tail
// inside a `capacity`-sample event buffer.
size_t max_trace_frames(int capacity, int oversample) {
    const int room = capacity - fir_span - 2;
    if (room <= 0) return 0;
    return static_cast<size_t>(room) * static_cast<size_t>(oversample);
}

bool integrate_contact(const ContactPlan &plan, size_t max_frames,
                       std::vector<double> &trace) {
    const double dt = 1.0 / (plan.rate * plan.substeps);
    ContactState state(plan);
    while (!state.released() && trace.size() < max_frames) {
        trace.push_back(state.integrate_frame(dt, plan.substeps));
    }
    return all_true({
        state.released(),
        finite_array(trace.data(), trace.size()),
    });
}

// Number of output-rate samples the decimated trace occupies, or 0 when that
// does not fit the event buffer.
int frame_count(size_t trace_size, size_t fir_size, int oversample,
                int capacity) {
    const size_t os = static_cast<size_t>(oversample);
    const size_t frames = (trace_size + fir_size - 1 + os - 1) / os;
    if (frames > static_cast<size_t>(capacity)) return 0;
    if (frames > static_cast<size_t>(std::numeric_limits<int>::max())) return 0;
    return static_cast<int>(frames);
}

// Differentiates at the fine rate. The trailing element is the final step from
// the last positive force back to zero, so release is not a discontinuity.
std::vector<double> differentiate(const std::vector<double> &trace,
                                  double rate) {
    std::vector<double> slope(trace.size() + 1);
    double previous = 0.0;
    for (size_t j = 0; j < slope.size(); ++j) {
        const double now = j < trace.size() ? trace[j] : 0.0;
        slope[j] = (now - previous) * rate;
        previous = now;
    }
    return slope;
}

// Polyphase decimation of the force and its derivative. The trace is padded
// with one trailing zero so the FIR window can run past the last frame without
// a bounds test in the inner loop.
void decimate_into(const std::vector<double> &trace,
                   const std::vector<double> &slope,
                   const std::vector<double> &fir, int oversample, int count,
                   double *force, double *derivative) {
    std::vector<double> padded(trace);
    padded.push_back(0.0);
    const int64_t fir_len = static_cast<int64_t>(fir.size());
    const int64_t trace_len = static_cast<int64_t>(trace.size());
    for (int i = 0; i < count; ++i) {
        const int64_t end = static_cast<int64_t>(i) * oversample;
        const int64_t first = std::max<int64_t>(0, end - fir_len + 1);
        const int64_t last = std::min<int64_t>(end, trace_len);
        double force_sum = 0.0;
        double slope_sum = 0.0;
        for (int64_t j = first; j <= last; ++j) {
            const double tap = fir[static_cast<size_t>(end - j)];
            force_sum += tap * padded[static_cast<size_t>(j)];
            slope_sum += tap * slope[static_cast<size_t>(j)];
        }
        force[i] += force_sum;
        derivative[i] += slope_sum;
    }
}

bool render_planned_pulse(const ContactPlan &plan, int capacity, double time_s,
                          double sample_rate, double *force,
                          double *derivative, int &count) {
    std::vector<double> trace;
    const int phase = initial_phase(time_s, sample_rate, plan.oversample);
    trace.assign(static_cast<size_t>(phase), 0.0);
    const size_t frame_limit = max_trace_frames(capacity, plan.oversample);
    if (!integrate_contact(plan, frame_limit, trace)) return false;
    const int frames =
        frame_count(trace.size(), plan.fir->size(), plan.oversample, capacity);
    if (frames < 1) return false;
    const std::vector<double> slope = differentiate(trace, plan.rate);
    decimate_into(trace, slope, *plan.fir, plan.oversample, frames, force,
                  derivative);
    count = frames;
    return true;
}

}  // namespace

std::vector<double> decimation_kernel(int oversample) {
    const int length = fir_span * oversample + 1;
    std::vector<double> taps(static_cast<size_t>(length));
    double sum = 0.0;
    for (int i = 0; i < length; ++i) {
        const double x = (i - length / 2) / static_cast<double>(oversample);
        const double phase = 2.0 * pi * i / (length - 1);
        const double window =
            0.42 - 0.5 * std::cos(phase) + 0.08 * std::cos(2.0 * phase);
        const double sinc =
            x == 0.0 ? 0.89 : std::sin(0.89 * pi * x) / (pi * x);
        taps[static_cast<size_t>(i)] = window * sinc;
        sum += taps[static_cast<size_t>(i)];
    }
    for (double &tap : taps) tap /= sum;
    return taps;
}

bool render_contact_pulse(const double *event, double sample_rate,
                          const std::vector<double> &fir8,
                          const std::vector<double> &fir16,
                          double *force, double *derivative, int capacity,
                          int &count) {
    ContactPlan plan;
    if (!plan_contact(event, sample_rate, fir8, fir16, plan)) return false;
    return render_planned_pulse(plan, capacity, event[0], sample_rate, force,
                                derivative, count);
}

}  // namespace pbr
