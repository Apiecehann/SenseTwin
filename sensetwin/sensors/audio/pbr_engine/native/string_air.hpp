// One cavity in generalized body coordinates and one exterior port.
#pragma once
#include "string_pick.hpp"

namespace pbr::strings {

constexpr int max_poles = 512;

template<class T>
struct Cursor {
    T *next;
    T *take(int n) {
        next += n;
        return next - n;
    }
};

struct Air {
    int m, count, poles;
    const double *cosine, *sine, *coupling, *trace;
    double impedance;
    const double *weight, *half_k, *denom, *slope, *damping;
    double *real, *imag, *x, *v, *radiated;
    double mid[max_poles], bias;

    Air(int modes, int cavity, int n_poles, Cursor<const double> &in,
        Cursor<double> &state)
        : m(modes), count(cavity), poles(n_poles),
          cosine(in.take(count)), sine(in.take(count)),
          coupling(in.take(m * count)), trace(in.take(m)),
          impedance(*in.take(1)), weight(in.take(poles)),
          half_k(in.take(poles)), denom(in.take(poles)),
          slope(in.take(poles)), damping(in.take(poles)),
          real(state.take(count)), imag(state.take(count)),
          x(state.take(poles)), v(state.take(poles)),
          radiated(state.take(1)) {}

    void rotate(int i) {
        const double r = cosine[i] * real[i] - sine[i] * imag[i];
        imag[i] = cosine[i] * imag[i] + sine[i] * real[i];
        real[i] = r;
    }

    void cavity_rhs(double *rhs, int i) {
        rotate(i);
        for (int j = 0; j < m; ++j)
            rhs[j] -= coupling[i*m + j] * real[i];
    }

    void reaction(double *rhs) {
        for (int i = 0; i < count; ++i) cavity_rhs(rhs, i);
        bias = 0;
        for (int i = 0; i < poles; ++i) {
            mid[i] = (v[i] - half_k[i] * x[i]) / denom[i];
            bias += weight[i] * mid[i];
        }
        subtract(rhs);
    }

    void subtract(double *rhs) const {
        for (int i = 0; i < m; ++i) rhs[i] -= trace[i] * bias;
    }

    double advance_cavity(const double *body) {
        double work = 0;
        for (int i = 0; i < count; ++i) {
            const double flow = dot(body, coupling + i*m, m);
            real[i] += 0.5 * dt * flow;
            work += dt * flow * real[i];
            real[i] += 0.5 * dt * flow;
            rotate(i);
        }
        return work;
    }

    void advance(const double *body, double *out) {
        const double speed = dot(body, trace, m);
        out[0] = advance_cavity(body);
        out[1] = dt * speed * (bias + impedance * speed);
        out[2] = speed;
        double power = 0;
        for (int i = 0; i < poles; ++i) {
            const double u = mid[i] + slope[i] * speed;
            x[i] += dt * u;
            v[i] = 2 * u - v[i];
            power += damping[i] * (u * weight[i] * u);
        }
        *radiated += dt * power;
    }
};

}  // namespace pbr::strings
