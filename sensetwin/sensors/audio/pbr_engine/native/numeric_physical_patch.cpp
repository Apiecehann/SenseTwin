// Discrete-gradient contact of two ports. Every impulse trial begins
// from the same measured state and recomputes the full gap trajectory.
#include "job_numeric.hpp"
#include "pbr_common.h"

namespace pbr {
namespace {
struct Motion {
    double q, v;

    void advance(double speed, double dt) {
        q += dt * speed;
        v = 2*speed - v;
    }
};

struct State {
    Motion a, b;
    double gap;

    double depth() const { return -(gap + a.q + b.q); }
};

struct Port {
    double mass, stiffness, damping;

    double mobility(double dt) const {
        return 1 / (mass + .5*dt*(damping + .5*dt*stiffness));
    }

    double free(Motion m, double dt) const {
        return (mass*m.v - .5*dt*stiffness*m.q) * mobility(dt);
    }
};

double slope(double a, double b) {
    const auto [low, high] = std::minmax(a, b);
    if (high <= 0) return 0;
    if (low >= 0) return .5*(low + high);
    return .5*high*(high/(high-low));
}

double crossing(double a, double free, double compliance, double k,
                double upper) {
    double low = 0;
    for (int i = 0; i < 80; ++i) {
        double mid = .5*(low + upper);
        if (mid < k*slope(a, free - compliance*mid)) low = mid;
        else upper = mid;
    }
    return upper;
}

double force(double a, double free, double compliance, double k) {
    double upper = k*slope(a, free);
    double closed = upper/(1 + .5*k*compliance);
    if (upper == 0) return 0;
    if (std::min(a, free - compliance*closed) >= 0) return closed;
    return crossing(a, free, compliance, k, upper);
}

struct Patch {
    Port a, b;
    double stiffness, dt;
    State initial;
    int samples;

    double advance(State &s, double gap, double *out) const {
        const double closing = s.gap - gap;
        double va = a.free(s.a, dt), vb = b.free(s.b, dt);
        double ma = .5*dt*a.mobility(dt), mb = .5*dt*b.mobility(dt);
        double depth = s.depth();
        double free = depth + closing - dt*va - dt*vb;
        double load = force(depth, free, dt*(ma+mb), stiffness);
        va += ma*load;
        vb += mb*load;
        s.a.advance(va, dt);
        s.b.advance(vb, dt);
        s.gap = gap;
        out[0] = s.a.q;
        out[1] = s.a.v;
        out[2] = s.b.q;
        out[3] = s.b.v;
        out[4] = gap;
        out[5] = load;
        out[6] = dt*(a.damping*va*va + b.damping*vb*vb);
        out[7] = load*closing;
        return load;
    }

    double trial(double gap, double *out) const {
        auto s = initial;
        const double distance = gap - s.gap;
        double sum = 0, correction = 0;
        for (int i = 1; i <= samples; ++i) {
            double end = initial.gap + distance*(double(i)/samples);
            double f = advance(s, i == samples ? gap : end, out);
            double add = f - correction;
            double next = sum + add;
            correction = (next - sum) - add;
            sum = next;
            out += 8;
        }
        return dt*sum;
    }
};

bool close(double actual, double target) {
    return std::abs(actual-target) <= 1e-11*std::max(actual, target);
}

void move_bound(double &left, double &right, double mid,
                double low, double value) {
    if (std::signbit(value) == std::signbit(low)) left = mid;
    else right = mid;
}

bool bisect(const Patch &p, double target, double left,
            double right, double *out) {
    double low = p.trial(left, out) - target;
    for (int i = 0; i < 100; ++i) {
        double mid = .5*(left + right);
        double actual = p.trial(mid, out);
        if (std::abs(actual-target) <= 1.e-14*target) return true;
        move_bound(left, right, mid, low, actual - target);
    }
    return close(p.trial(right, out), target);
}

bool bracketed(const Patch &p, double target, double left, double right,
               double *out, double low, double high) {
    return std::signbit(low) != std::signbit(high)
        && bisect(p, target, left, right, out);
}

bool fit(const Patch &p, double target, double gap, double error,
         double *out) {
    double left = gap - error, right = gap + error;
    double low = p.trial(left, out) - target;
    if (low == 0) return true;
    double high = p.trial(right, out) - target;
    if (high == 0) return true;
    return bracketed(p, target, left, right, out, low, high);
}

int resolve(const Patch &p, const double *a, double *out) {
    double actual = p.trial(a[8], out);
    if (!all_true({a[9] >= 0, !close(actual, a[9])})) return 0;
    return fit(p, a[9], a[8], a[10], out) ? 0 : -2;
}

int patch(const PbrNumericJob &j, double *out) {
    if (!all_true({j.n_params == 11, j.n_input == 5,
                   j.n_output%8 == 0})) return -1;
    const auto a = j.params, s = j.input;
    Patch p{{a[0], a[1], a[2]}, {a[3], a[4], a[5]}, a[6], a[7],
            {{s[0], s[1]}, {s[2], s[3]}, s[4]}, j.n_output/8};
    return resolve(p, a, out);
}

NumericRegistration measured(751, patch);
}  // namespace
}  // namespace pbr
