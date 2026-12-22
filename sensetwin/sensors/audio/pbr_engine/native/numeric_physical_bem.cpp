// Complex boundary solve and coherent power on the planar baffle.
#include "numeric_physical.hpp"
#include <Eigen/LU>

namespace pbr::physical {
namespace {
using Complex = Eigen::MatrixXcd;

Complex unpack(const double *data, int n, int m) {
    Complex a(n, m);
    a.real() = Input(data, n, m);
    a.imag() = Input(data + n*m, n, m);
    return a;
}

bool valid_solve(Job j) {
    if (!valid(j, 2, 2)) return false;
    const double rows = j.params[0], cols = j.params[1];
    return all_true({2*rows*(rows+cols) == j.n_input,
                     2*rows*cols+1 == j.n_output});
}

int solve(Job j, double *out) {
    if (!valid_solve(j)) return -1;
    const int n = int(j.params[0]), m = int(j.params[1]);
    auto lu = unpack(j.input, n, n).partialPivLu();
    std::fill_n(out, j.n_output, 0.);
    out[0] = lu.rcond();
    if (!(out[0] > 1e-4)) return 0;
    Complex x = lu.solve(unpack(j.input + 2*n*n, n, m));
    Output(out + 1, n, m) = x.real();
    Output(out + 1 + n*m, n, m) = x.imag();
    return 0;
}

Vector row(const Input &points, int i, double k, double mirror) {
    Eigen::RowVector3d point = points.row(i);
    point[0] *= mirror;
    Vector phase = k * (points.rowwise() - point).rowwise().norm();
    return phase.unaryExpr([](double x) {
        return x == 0 ? 1. : std::sin(x) / x;
    });
}

bool valid_gram(Job j) {
    if (!valid(j, 4, 2)) return false;
    const double rows = j.params[0], cols = j.params[1];
    return all_true({rows*(3+cols) == j.n_input,
                     cols*cols == j.n_output});
}

int gram(Job j, double *out) {
    if (!valid_gram(j)) return -1;
    const int n = int(j.params[0]), m = int(j.params[1]);
    Input points(j.input, n, 3);
    Input w(j.input + 3*n, n, m);
    Matrix tmp(n, m);
    for (int i = 0; i < n; ++i) {
        Vector kernel = row(points, i, j.params[2], j.params[3]);
        tmp.row(i).noalias() = kernel.transpose() * w;
    }
    Output(out, m, m).noalias() = w.transpose() * tmp;
    return 0;
}

NumericRegistration helmholtz(742, solve);
NumericRegistration power(743, gram);
}  // namespace
}  // namespace pbr::physical
