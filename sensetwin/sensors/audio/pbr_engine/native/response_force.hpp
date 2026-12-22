// Conservative residual in mass-normalized coordinates.
#pragma once
#include "string_pick.hpp"
#include <algorithm>
#include <cmath>
#include <vector>
#if defined(_M_X64) || defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace pbr::response {

using Data = std::vector<double>;

inline void require(bool ok) {
    if (!ok) throw strings::Invalid{};
}

struct Reader {
    const double *data;
    int left;

    Data load(int n) {
        require(n >= 0 && n <= left);
        left -= n;
        data += n;
        return Data(data-n, data);
    }

    double value() {
        require(left > 0);
        --left;
        return *data++;
    }

    int spans(int remaining) {
        double x = value();
        require(x >= 2 && x <= 1 + remaining/3);
        require(int(x) == x);
        return int(x);
    }
};

using strings::dot;

inline void add(double *__restrict dst, double gain,
                const double *__restrict src, int n) {
    for (int i = 0; i < n; ++i) dst[i] += gain*src[i];
}

#if defined(_M_X64) || defined(__SSE2__)
template<int pairs>
inline void accumulate_row(__m128d *sums, double gain, const double *row) {
    auto x = _mm_set1_pd(gain);
    for (int j = 0; j < pairs; ++j) {
        auto a = _mm_loadu_pd(row+2*j);
        sums[j] = _mm_add_pd(sums[j], _mm_mul_pd(x, a));
    }
}

// Keep independent output sums in registers across all input rows.
template<int width>
inline void block(const double *row, const double *q, double *out,
                  int m, int stride) {
    __m128d sums[width/2]{};
    for (int i = 0; i < m; ++i)
        accumulate_row<width/2>(sums, q[i], row+i*stride);
    for (int j = 0; j < width/2; ++j)
        _mm_storeu_pd(out+2*j, sums[j]);
}

inline int blocks(const double *row, const double *q, double *out,
                  int m, int n) {
    int j = 0;
    for (; j+12 <= n; j += 12) block<12>(row+j, q, out+j, m, n);
    for (; j+4 <= n; j += 4) block<4>(row+j, q, out+j, m, n);
    return j;
}
#else
inline int blocks(const double *, const double *, double *, int, int) {
    return 0;
}
#endif

inline void project(const Data& basis, const double *q,
                    double *out, int m, int n) {
    int j = blocks(basis.data(), q, out, m, n);
    for (; j < n; ++j) {
        double sum = 0.;
        for (int i = 0; i < m; ++i) sum += q[i]*basis[i*n+j];
        out[j] = sum;
    }
}

struct Wire {
    int offset, m, n;
    double h, ea, tension, loss;
    Data trace, slopes, back, cross, diagonal, edge;
    Data strain, direction, stress;
    double port[3]{};

    Wire(Reader& r, int start, int modes, int remaining)
        : offset(start), m(modes), n(r.spans(remaining)),
          h(r.value()), ea(r.value()), tension(r.value()),
          loss(r.value()), trace(r.load(3*m)),
          slopes(r.load(n*(n-1))), back(r.load(n*(n-1))),
          cross(r.load(3*(n-1))), diagonal(r.load(3)),
          edge(r.load(n-1)), strain(3*n), direction(3*n),
          stress(3*n) {}

    int local(int a) const { return offset + a*(n-1); }

    void gradients(const double *q, double *out) {
        for (int a = 0; a < 3; ++a) {
            port[a] = dot(q, &trace[m*a], m);
            project(slopes, q+local(a), out+a*n, n-1, n);
            out[(a+1)*n-1] += port[a]/h;
        }
    }

    double load() const {
        double y = strain[n], z = strain[2*n];
        return tension + ea*(strain[0] + (y*y+z*z)/2);
    }

    double perturbation(double strain_bound) const {
        for (int i = 0; i < n; ++i) {
            double y = strain[i+n], z = strain[i+2*n];
            strain_bound = std::max(strain_bound, (y*y+z*z)*.5);
        }
        return ea*strain_bound/tension;
    }

    void nonlinear() {
        for (int i = 0; i < n; ++i) {
            double y = strain[i+n], z = strain[i+2*n];
            double extra = (y*y + z*z)*0.5;
            double e = strain[i] + extra;
            if (!(tension + ea*e > 0)) throw strings::Invalid{};
            stress[i] = -ea*extra;
            stress[i+n] = -ea*e*y;
            stress[i+2*n] = -ea*e*z;
        }
    }

    void tangent() {
        for (int i = 0; i < n; ++i) {
            double y = strain[i+n], z = strain[i+2*n];
            double dy = direction[i+n], dz = direction[i+2*n];
            double e = strain[i] + (y*y + z*z)*0.5;
            double extra = y*dy + z*dz;
            double de = direction[i] + extra;
            stress[i] = -ea*extra;
            stress[i+n] = -ea*(de*y + e*dy);
            stress[i+2*n] = -ea*(de*z + e*dz);
        }
    }

    void scatter(const double *q, double *out) {
        for (int a = 0; a < 3; ++a) {
            auto x = local(a);
            auto k = &cross[a*(n-1)];
            project(back, &stress[a*n], out+x, n, n-1);
            add(out+x, -port[a], k, n-1);
            double reaction = stress[(a+1)*n-1] - diagonal[a]*port[a]
                          - dot(q+x, k, n-1);
            add(out, reaction, &trace[m*a], m);
        }
    }
};
}  // namespace pbr::response
