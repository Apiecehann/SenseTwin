// Regular radial basis for a moment- and shear-free disk.
#include "job_numeric.hpp"
#include "pbr_common.h"

namespace pbr {
namespace {
using Job = const PbrNumericJob &;

struct Edge {
    double moment, shear;
};

Edge edge(int n, double k, double nu, double value, double next,
          double sign) {
    const double slope = n*value + sign*k*next;
    const double lambda = sign*k*k;
    return {
        lambda*value - (1-nu)*(slope - n*n*value),
        lambda*slope - (1-nu)*n*n*(slope - value)
    };
}

struct Disk {
    int n;
    double nu;

    double determinant(double k) const {
        Edge j = edge(n, k, nu, std::cyl_bessel_j(n, k),
                      std::cyl_bessel_j(n+1, k), -1);
        Edge i = edge(n, k, nu, std::cyl_bessel_i(n, k),
                      std::cyl_bessel_i(n+1, k), 1);
        return j.moment*i.shear - i.moment*j.shear;
    }

    double root(double right, bool negative) const {
        double left = right - .25;
        for (int i = 0; i < 52; ++i) {
            double mid = (left + right)/2;
            if ((determinant(mid) < 0) == negative) right = mid;
            else left = mid;
        }
        return (left + right)/2;
    }

    void scan(double *out, int limit) const {
        bool previous = determinant(.5) < 0;
        for (int i = 3; i <= 4*limit; ++i) {
            const double k = .25*i;
            bool negative = determinant(k) < 0;
            if (previous != negative) *out++ = root(k, negative);
            previous = negative;
        }
    }
};

bool valid_scan(Job j) {
    if (!all_true({j.n_params == 2, j.n_input == 0})) return false;
    double limit = j.params[0];
    return all_true({in_range(limit, 2, 54), std::trunc(limit) == limit,
                     in_range(j.params[1], 0., .5),
                     j.n_output == (limit + 4)*4*limit});
}

int roots(Job j, double *out) {
    if (!valid_scan(j)) return -1;
    double limit = j.params[0];
    std::fill_n(out, j.n_output, 0.);
    for (int n = 0; n < limit + 4; ++n)
        Disk{n, j.params[1]}.scan(out + 4*n*int(limit), int(limit));
    return 0;
}

bool valid_order(Job j) {
    if (!all_true({j.n_params == 1, j.n_output == 2.*j.n_input}))
        return false;
    double n = j.params[0];
    auto radial = [](double k) { return in_range(k, 0, 55); };
    return all_true({in_range(n, 0, 58), n == std::trunc(n),
                     std::all_of(j.input, j.input + j.n_input, radial)});
}

int basis(Job j, double *out) {
    if (!valid_order(j)) return -1;
    const double n = j.params[0];
    for (int i = 0; i < j.n_input; ++i) {
        double k = j.input[i];
        out[i] = std::cyl_bessel_j(n, k);
        out[j.n_input + i] = std::cyl_bessel_i(n, k);
    }
    return 0;
}

NumericRegistration scan_modes(745, roots);
NumericRegistration evaluate(746, basis);
}  // namespace
}  // namespace pbr
