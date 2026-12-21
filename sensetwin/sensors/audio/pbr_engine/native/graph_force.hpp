// Conservative residual in mass-normalized coordinates.
#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

namespace graph {

template<class T> using Array = std::vector<T>;

struct Reader {
    const double *data;

    template<class T>
    Array<T> load(int n) {
        auto first = data;
        data += n;
        return Array<T>(first, data);
    }
};

template<class T>
T dot(const T *a, const T *b, int n) {
    T result = 0;
    for (int i = 0; i < n; ++i) result += a[i]*b[i];
    return result;
}

template<class T>
void add(T *__restrict dst, T gain, const T *__restrict src, int n) {
    for (int i = 0; i < n; ++i) dst[i] += gain*src[i];
}

// Input-major matrix. Independent output lanes preserve sum order.
template<class T>
void project(const Array<T>& basis, const T *q, T *out, int m, int n) {
    std::fill_n(out, n, T(0));
    for (int i = 0; i < m; ++i) add(out, q[i], &basis[i*n], n);
}

template<class T>
struct Wire {
    int offset, m, n;
    T h, ea, tension, loss;
    Array<T> trace, slopes, back, cross, diagonal, edge;
    Array<T> strain, direction, stress;
    T port[3], reaction[3];

    Wire(Reader& r, int start, int modes)
        : offset(start), m(modes), n(int(*r.data++)),
          h(T(*r.data++)), ea(T(*r.data++)), tension(T(*r.data++)),
          loss(T(*r.data++)), trace(r.load<T>(3*m)),
          slopes(r.load<T>(n*(n-1))), back(r.load<T>(n*(n-1))),
          cross(r.load<T>(3*(n-1))), diagonal(r.load<T>(3)),
          edge(r.load<T>(n-1)), strain(3*n), direction(3*n),
          stress(3*n) {}

    int local(int a) const { return offset + a*(n-1); }

    void gradients(const T *q, T *out) {
        for (int a = 0; a < 3; ++a) {
            port[a] = dot(q, &trace[m*a], m);
            project(slopes, q+local(a), out+a*n, n-1, n);
            out[(a+1)*n-1] += port[a]/h;
        }
    }

    void nonlinear() {
        for (int i = 0; i < n; ++i) {
            T y = strain[i+n], z = strain[i+2*n];
            T extra = (y*y + z*z)*T(0.5);
            T e = strain[i] + extra;
            if (!(tension + ea*e > 0)) throw i;
            stress[i] = -ea*extra;
            stress[i+n] = -ea*e*y;
            stress[i+2*n] = -ea*e*z;
        }
    }

    void tangent() {
        for (int i = 0; i < n; ++i) {
            T y = strain[i+n], z = strain[i+2*n];
            T dy = direction[i+n], dz = direction[i+2*n];
            T e = strain[i] + (y*y + z*z)*T(0.5);
            T extra = y*dy + z*dz;
            T de = direction[i] + extra;
            stress[i] = -ea*extra;
            stress[i+n] = -ea*(de*y + e*dy);
            stress[i+2*n] = -ea*(de*z + e*dz);
        }
    }

    void scatter(const T *q, T *out) {
        for (int a = 0; a < 3; ++a) {
            auto x = local(a);
            auto k = &cross[a*(n-1)];
            project(back, &stress[a*n], out+x, n, n-1);
            add(out+x, -port[a], k, n-1);
            reaction[a] = stress[(a+1)*n-1] - diagonal[a]*port[a]
                          - dot(q+x, k, n-1);
            add(out, reaction[a], &trace[m*a], m);
        }
    }

    void observe(const T *v, double *out) const {
        out[0] = reaction[0];
        for (int a = 1; a < 3; ++a) {
            T relative = dot(v, &trace[a*m], m)
                         - dot(v+local(a), edge.data(), n-1);
            out[a] = reaction[a] - loss*relative;
        }
    }
};
}  // namespace graph
