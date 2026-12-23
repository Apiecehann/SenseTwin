// Held-load compliance and simultaneous Hertz / Coulomb update.
#pragma once

#include "../native/forced_mode.hpp"
#include "../native/numeric_physical.hpp"
#include <algorithm>

namespace pbr::physical::contact {
using Pair = Eigen::Vector2d;
using Square = Eigen::Matrix2d;

inline double potential(double k, double e) {
    const double x = std::max(e, 0.);
    return 0.4*k*x*x*std::sqrt(x);
}

inline double hertz(double k, double a, double b) {
    const double x = std::max(a, b), y = std::min(a, b);
    if (x <= 0) return 0;
    if (y <= 0) return potential(k, x)/(x-y);
    // Factored difference quotient, including the equal-endpoint limit.
    const double r = std::sqrt(x), s = std::sqrt(y);
    return 0.4*k*(x*x + x*y + y*y + r*s*(x+y))/(r+s);
}

inline double traction(double slip, double c, double cap) {
    if (c > 0) return std::clamp(slip/c, -cap, cap);
    return slip == 0 ? 0 : std::copysign(cap, slip);
}

struct Step {
    const double k, mu;
    const Pair from, to;
    Pair start = Pair::Zero(), speed = Pair::Zero();
    Pair free_end = Pair::Zero(), force = Pair::Zero();
    Square compliance = Square::Zero();
    double bound = 0, work = 0, curvature = 0, jerk = 0;
    Pair end = Pair::Zero();

    void add(ForcedMode &m, Pair b, double dt) {
        double a[4];
        zoh_matrix(m, dt, a, &m.input_q, &m.input_v);
        m.a00 = a[0];
        m.a01 = a[1];
        m.a10 = a[2];
        m.a11 = a[3];
        start += b*m.q;
        speed += b*m.v;
        free_end += b*(a[0]*m.q + a[1]*m.v);
        compliance += (m.input_q/m.mass)*b*b.transpose();
    }

    Pair update() const {
        const Pair gap = to - free_end - compliance*force;
        const double n = hertz(k, from[0]-start[0], gap[0]);
        const double s = to[1]-from[1] + start[1]-free_end[1];
        const double d = s - compliance(1,0)*n;
        return {n, traction(d, compliance(1,1), mu*n)};
    }

    bool converge() {
        for (int i = 0; i < 48; ++i) {
            const Pair next = update();
            const double diff = (next-force).lpNorm<Eigen::Infinity>();
            force = next;
            if (diff <= 1e-13*(1+force.lpNorm<Eigen::Infinity>()))
                return force.allFinite();
        }
        return false;
    }

    void apply(ForcedMode &m, Pair b) {
        const double load = b.dot(force);
        const double u = load/m.mass;
        const double w = m.omega;
        const double limit = std::hypot(m.v, w*m.q-u/w);
        const double scale = w+2*m.gamma;
        const double a = std::abs(b[0])*scale*limit;
        bound += a;
        jerk += a*scale;
        curvature += b[0]*(w*w*m.q+2*m.gamma*m.v-u);
        const double q = m.q;
        forced_step(m, u);
        work += load*(m.q-q);
        end += b*m.q;
    }

    double left() const { return from[0]-start[0]; }
    double right() const { return to[0]-end[0]; }

    bool monotone(double h) const {
        const double rate = (to[0]-from[0])/h - speed[0];
        if (std::abs(rate) > bound*h) return true;
        return all_true({
            std::abs(curvature) > jerk*h, rate*curvature >= 0
        });
    }

    bool isolated(double h, double tolerance) const {
        const double a = left(), b = right();
        const double error = bound*h*h/8;
        const bool same = all_true({a != 0, b != 0, (a > 0) == (b > 0)});
        const double near = std::min(std::abs(a), std::abs(b));
        if (all_true({same, near > error})) return true;
        if (!monotone(h))
            return all_true({bound == 0, a == 0, b == 0});
        return !all_true({!same, near > 0, h > tolerance});
    }

    double heat() const {
        return force[1]*((to[1]-from[1])-(end[1]-start[1]));
    }

    double residual() const {
        const double delta = potential(k,right()) - potential(k,left());
        return work + delta + heat() - force.dot(to-from);
    }
};
}  // namespace pbr::physical::contact
