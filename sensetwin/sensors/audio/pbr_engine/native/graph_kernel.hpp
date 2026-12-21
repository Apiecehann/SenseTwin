// Test-only trusted packed arrays supplied by graph_bench.py.
#include "graph_decay.hpp"
#pragma once

namespace graph {
template<class T, class R>
struct Kernel {
    int n, m;
    T dt;
    Array<T> shear, sine, scale, q, v;
    Decay<T> damping;
    Array<Wire<R>> wires;
    Array<R> position, force, gradient, speed;
    double heat = 0;

    Kernel(Reader r, int count, const R *nut = nullptr)
        : n(int(*r.data++)), m(int(*r.data++)), dt(T(*r.data++)),
          shear(r.load<T>(n)), sine(r.load<T>(n)), scale(r.load<T>(n)),
          q(r.load<T>(n)), v(r.load<T>(n)), damping(r, m, n),
          position(n), force(n), gradient(n), speed(n) {
        int start = m;
        for (int i = 0; i < count; ++i) {
            wires.emplace_back(r, start, m);
            start += 3*(wires.back().n-1);
        }
        if (start != n) throw n;
        evaluate(nut);
    }

    void evaluate(const R *nut = nullptr) {
        for (int i = 0; i < n; ++i) position[i] = R(q[i]/scale[i]);
        std::fill_n(force.data(), m, R(0));
        for (auto& w : wires) {
            w.gradients(position.data(), w.strain.data());
            R axial = nut ? *nut++ / w.h : R(0);
            w.strain[0] += axial;
            w.nonlinear();
            w.stress[0] -= w.ea * axial;
            w.scatter(position.data(), force.data());
        }
    }

    void differentiate() {
        std::fill_n(gradient.data(), m, R(0));
        for (auto& w : wires) {
            w.gradients(force.data(), w.direction.data());
            w.tangent();
            w.scatter(force.data(), gradient.data());
        }
    }

    void middle() {
        differentiate();
        for (int i = 0; i < n; ++i) {
            T f = force[i] + dt*dt/T(24)*gradient[i];
            v[i] += (T(2)*dt/T(3))*f;
        }
    }

    void harmonic() {
        for (int i = 0; i < n; ++i) {
            q[i] += shear[i]*v[i];
            v[i] -= sine[i]*q[i];
            q[i] += shear[i]*v[i];
        }
    }

    void drift() {
        heat += damping.apply(v.data());
        harmonic();
        heat += damping.apply(v.data());
    }

    void rotate() {
        drift();
        evaluate();
    }

    void step() {
        for (int i = 0; i < n; ++i) v[i] += dt/T(6)*force[i];
        rotate();
        middle();
        rotate();
        for (int i = 0; i < n; ++i) v[i] += dt/T(6)*force[i];
    }

    void save(double *out) {
        for (int i = 0; i < n; ++i) {
            out[i] = double(q[i])/scale[i];
            out[n+i] = v[i];
            speed[i] = R(v[i]);
        }
        out[2*n] = heat;
        out += 2*n+1;
        for (auto& w : wires) {
            w.observe(speed.data(), out);
            out += 3;
        }
    }
};

}  // namespace graph
