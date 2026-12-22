// One cavity in generalized body coordinates and one exterior port.
#pragma once
#include "string_pick.hpp"
#if defined(_M_X64) || defined(__SSE2__)
#include <emmintrin.h>
#endif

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
    double mid[max_poles], inverse[max_poles], bias;

    static int checked_poles(int n) {
        if (n < 0 || n > max_poles) throw Invalid{};
        return n;
    }

    Air(int modes, int cavity, int n_poles, Cursor<const double> &in,
        Cursor<double> &state)
        : m(modes), count(cavity), poles(checked_poles(n_poles)),
          cosine(in.take(count)), sine(in.take(count)),
          coupling(in.take(m * count)), trace(in.take(m)),
          impedance(*in.take(1)), weight(in.take(poles)),
          half_k(in.take(poles)), denom(in.take(poles)),
          slope(in.take(poles)), damping(in.take(poles)),
          real(state.take(count)), imag(state.take(count)),
          x(state.take(poles)), v(state.take(poles)),
          radiated(state.take(1)) {
        for (int i = 0; i < poles; ++i) inverse[i] = 1 / denom[i];
    }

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

#if defined(_M_X64) || defined(__SSE2__)
    static double merge(__m128d lanes) {
        auto high = _mm_unpackhi_pd(lanes, lanes);
        return _mm_cvtsd_f64(lanes) + _mm_cvtsd_f64(high);
    }
#endif

    double paired_bias(int& i) {
#if defined(_M_X64) || defined(__SSE2__)
        auto lanes = _mm_setzero_pd();
        for (; i + 1 < poles; i += 2) {
            auto kx = _mm_mul_pd(_mm_loadu_pd(half_k+i), _mm_loadu_pd(x+i));
            auto free = _mm_sub_pd(_mm_loadu_pd(v+i), kx);
            auto u = _mm_mul_pd(free, _mm_loadu_pd(inverse+i));
            _mm_storeu_pd(mid+i, u);
            lanes = _mm_add_pd(lanes, _mm_mul_pd(_mm_loadu_pd(weight+i), u));
        }
        return merge(lanes);
#else
        return 0;
#endif
    }

    double pole_bias() {
        int i = 0;
        double sum = paired_bias(i);
        for (; i < poles; ++i) {
            mid[i] = (v[i] - half_k[i] * x[i]) * inverse[i];
            sum += weight[i] * mid[i];
        }
        return sum;
    }

    void reaction(double *rhs) {
        for (int i = 0; i < count; ++i) cavity_rhs(rhs, i);
        bias = pole_bias();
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

    double paired_power(int& i, double speed) {
#if defined(_M_X64) || defined(__SSE2__)
        auto lanes = _mm_setzero_pd();
        for (; i + 1 < poles; i += 2) {
            auto du = _mm_mul_pd(_mm_loadu_pd(slope+i), _mm_set1_pd(speed));
            auto u = _mm_add_pd(_mm_loadu_pd(mid+i), du);
            auto dx = _mm_mul_pd(_mm_set1_pd(dt), u);
            _mm_storeu_pd(x+i, _mm_add_pd(_mm_loadu_pd(x+i), dx));
            auto next = _mm_sub_pd(_mm_add_pd(u, u), _mm_loadu_pd(v+i));
            _mm_storeu_pd(v+i, next);
            auto flux = _mm_mul_pd(_mm_mul_pd(u, _mm_loadu_pd(weight+i)), u);
            auto loss = _mm_mul_pd(_mm_loadu_pd(damping+i), flux);
            lanes = _mm_add_pd(lanes, loss);
        }
        return merge(lanes);
#else
        return 0;
#endif
    }

    double advance_poles(double speed) {
        int i = 0;
        double power = paired_power(i, speed);
        for (; i < poles; ++i) {
            const double u = mid[i] + slope[i] * speed;
            x[i] += dt * u;
            v[i] = 2 * u - v[i];
            power += damping[i] * (u * weight[i] * u);
        }
        return power;
    }

    void advance(const double *body, double *out) {
        const double speed = dot(body, trace, m);
        out[0] = advance_cavity(body);
        out[1] = dt * speed * (bias + impedance * speed);
        out[2] = speed;
        *radiated += dt * advance_poles(speed);
    }
};

}  // namespace pbr::strings
