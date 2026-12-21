// Midpoint damping in local modal coordinates, with a shared body solve.
#pragma once
#include "graph_force.hpp"

namespace graph {
template<class T>
struct Decay {
    int m, n;
    Array<T> body, coupling, local, inverse, schur, rhs, change;

    Decay(Reader& r, int modes, int size)
        : m(modes), n(size-m), body(r.load<T>(m*m)),
          coupling(r.load<T>(m*n)), local(r.load<T>(n)),
          inverse(r.load<T>(n)), schur(r.load<T>(m*m)),
          rhs(size), change(size) {}

    // A = dt*D/2. Form -2*A*v without subtracting nearby velocities.
    void prepare(const T *v) {
        project(body, v, rhs.data(), m, m);
        for (int i = 0; i < n; ++i) {
            auto row = &coupling[i*m];
            add(rhs.data(), v[m+i], row, m);
            rhs[m+i] = local[i]*v[m+i] + dot(row, v, m);
        }
        for (auto& x : rhs) x *= T(-2);
    }

    void solve() {
        for (int i = 0; i < n; ++i)
            add(rhs.data(), -inverse[i]*rhs[m+i], &coupling[i*m], m);
        project(schur, rhs.data(), change.data(), m, m);
        for (int i = 0; i < n; ++i) {
            T drive = dot(&coupling[i*m], change.data(), m);
            change[m+i] = inverse[i]*(rhs[m+i] - drive);
        }
    }

    double apply(T *v) {
        prepare(v);
        solve();
        double heat = 0;
        for (int i = 0; i < n+m; ++i) {
            double delta = change[i];
            heat -= (double(v[i]) + delta*0.5)*delta;
            v[i] += change[i];
        }
        return heat;
    }
};
}  // namespace graph
