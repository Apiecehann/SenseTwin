// Retarded-time continuation across caller-owned geometry evaluations.
#include "numeric_physical.hpp"

namespace pbr::physical {
namespace {
using Array = Eigen::ArrayXd;
using Read = Eigen::Map<const Array>;
using Write = Eigen::Map<Array>;

void track(Input x, double rate, double *out) {
    int first = 0;
    double previous = 0, travel = 0;
    for (int i = 1; i < x.rows(); ++i) {
        if (x.row(i) == x.row(i - 1)) continue;
        double step = (x.row(i) - x.row(i - 1)).norm();
        double hold = i - first;
        out[0] = std::min(out[0], hold);
        out[1] = std::max(out[1], step);
        out[2] = std::max(out[2], std::max(previous, step)*rate/hold);
        travel += step;
        first = i;
        previous = step;
    }
    double tail = double(x.rows() - first);
    out[0] = std::min(out[0], tail);
    out[2] = std::max(out[2], previous*rate/tail);
    out[3] = std::max(out[3], travel);
}

bool rotates(Input x) {
    if (x.cols() != 7) return false;
    return !(x.rightCols(4).rowwise() - x.row(0).tail(4)).isZero(0.);
}

double hold_limit(Input x) {
    return rotates(x) ? 1. : double(x.rows());
}

bool tracks(Job j) {
    if (!valid(j, 3, 2)) return false;
    auto cols = j.params[1], n = j.params[0];
    return all_true({j.n_output == 4, n*cols <= j.n_input,
                     std::fmod(j.n_input, n*cols) == 0});
}

int bounds(Job j, double *out) {
    if (!tracks(j)) return -1;
    auto cols = j.params[1], n = j.params[0];
    std::fill_n(out, 4, 0.);
    out[0] = n;
    for (int i = 0; i < j.n_input; i += int(n*cols)) {
        Input row(j.input + i, int(n), int(cols));
        out[0] = std::min(out[0], hold_limit(row));
        track(row, j.params[2], out);
    }
    return 0;
}

int distance(Job j, double *out) {
    if (!valid(j, 1, 0)) return -1;
    if (3.*j.n_output != j.n_input) return -1;
    Input xyz(j.input, j.n_output, 3);
    Write(out, j.n_output) = xyz.rowwise().norm().array().max(j.params[0]);
    return 0;
}

bool arrays(Job j, int params, int inputs) {
    if (!valid(j, params, 0)) return false;
    int n = j.n_input/inputs;
    return all_true({inputs*n == j.n_input, 4*n == j.n_output});
}

int iterate(Job j, double *out) {
    if (!arrays(j, 3, 4)) return -1;
    int n = j.n_input/4;
    Read t(j.input, n), r(j.input+n, n), d(j.input+2*n, n);
    Read mask(j.input+3*n, n);
    Array delay = d/j.params[0], next = t - delay;
    Array residual = (t - r - delay).abs();
    Array pending = mask;
    if (j.params[2]) {
        pending *= (residual >= j.params[1]).cast<double>();
    }
    pending *= ((next - r).abs() >= j.params[1]).cast<double>();
    Write(out, n) = (pending != 0).select(next, r);
    Write(out+n, n) = pending;
    Write(out+2*n, n) = residual;
    Write(out+3*n, n) = j.params[1] +
        32*std::numeric_limits<double>::epsilon()*t.abs().max(1.);
    return 0;
}

int bisect(Job j, double *out) {
    if (!arrays(j, 1, 5)) return -1;
    int n = j.n_input/5;
    Read t(j.input, n), lo(j.input+n, n), hi(j.input+2*n, n);
    Read mask(j.input+3*n, n), actual(j.input+4*n, n);
    Array mid = .5*(lo + hi);
    Write left(out, n), right(out+n, n);
    left = (mask != 0).select((mid <= actual).select(mid, lo), lo);
    right = (mask != 0).select((mid > actual).select(mid, hi), hi);
    Write(out+2*n, n) = .5*(left + right);
    Write(out+3*n, n) = t - Read(out+2*n, n)/j.params[0];
    return 0;
}

NumericRegistration motion(954, bounds);
NumericRegistration offsets(955, distance);
NumericRegistration fixed(956, iterate);
NumericRegistration bracket(957, bisect);
}  // namespace
}  // namespace pbr::physical
