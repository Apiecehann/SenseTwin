// Positive real matrix fit with normalized projected gradient steps.
#include "numeric_physical.hpp"
#include <Eigen/Eigenvalues>

namespace pbr::physical {
namespace {
using Complex = std::complex<double>;
using Basis = Eigen::MatrixXcd;

Basis response(Job j) {
    const int n = int(j.params[0]), k = int(j.params[1]);
    const auto w = j.input + n, d = w + k;
    Basis h(n, k);
    for (int i = 0; i < n; ++i) {
        Complex s(0, 2 * std::acos(-1.) * j.input[i]);
        for (int a = 0; a < k; ++a)
            h(i, a) = s / (s*s + s*d[a] + w[a]*w[a]);
    }
    return h;
}

bool layout(Job j, bool fit) {
    if (!valid(j, 3, 3)) return false;
    const auto p = j.params;
    double b = p[1]*p[2]*p[2], z = 2*p[0]*p[2]*p[2];
    if (fit) std::swap(z, b);
    return all_true({
        j.n_input == p[0] + 2*p[1] + b,
        j.n_output == z, 2*p[0]*p[1] <= INT32_MAX
    });
}

// All matrix element counts below are bounded by INT32_MAX after layout.
// Count doubles in 64 bits, including Eigen product packing and temporaries.
uint64_t basis_cells(Job j) {
    return 2 * uint64_t(j.params[0]) * uint64_t(j.params[1]);
}

uint64_t fit_cells(Job j) {
    const auto side = std::min(2 * uint64_t(j.params[0]),
                               uint64_t(j.params[1]));
    const auto ports = uint64_t(j.params[2]);
    // Complex response, design, adjoint, normalization and product buffers.
    const auto design = 6 * basis_cells(j);
    // Target, residuals, iterates and gradient products.
    const auto steps = 5 * uint64_t(j.n_input) + 8 * uint64_t(j.n_output);
    // Gram and port eigensolves, vectors and projection products.
    return design + steps + 12 * (side*side + ports*ports);
}

int impedance(Job j, double *out, size_t budget) {
    if (!layout(j, false)) return -1;
    const auto cells = basis_cells(j) + uint64_t(j.n_input) + j.n_output;
    if (4 * cells > budget / sizeof(double)) return -1;
    int n = int(j.params[0]), k = int(j.params[1]);
    int r = int(j.params[2]*j.params[2]);
    Input b(j.input + n + 2*k, k, r);
    Basis z = response(j)*b;
    Output(out, n, r) = z.real();
    Output(out + n*r, n, r) = z.imag();
    return 0;
}

bool project(RowMatrix &b, int p) {
    Eigen::SelfAdjointEigenSolver<Matrix> eig(p);
    for (int i = 0; i < b.rows(); ++i) {
        Output x(b.row(i).data(), p, p);
        eig.compute(x);
        if (eig.info() != Eigen::Success) return false;
        const auto &u = eig.eigenvectors();
        x = u*eig.eigenvalues().cwiseMax(0.).asDiagonal()*u.transpose();
    }
    return true;
}

bool positive(RowMatrix &b, int p) {
    if (p > 1) return project(b, p);
    b = b.cwiseMax(0.);
    return true;
}

double scale(const Matrix &a) {
    Matrix gram;
    if (a.rows() < a.cols()) gram = a*a.transpose();
    else gram = a.transpose()*a;
    Eigen::SelfAdjointEigenSolver<Matrix> eig(gram, Eigen::EigenvaluesOnly);
    if (eig.info() != Eigen::Success) return 0;
    return eig.eigenvalues().maxCoeff();
}

int optimize(const Matrix &a, const Matrix &adj, const Matrix &z,
             RowMatrix &b, int p, const Vector &norm, double *out) {
    int k = int(b.rows());
    RowMatrix y = b;
    for (int i = 0; i < 1800; ++i) {
        RowMatrix next = y - adj*(a*y - z);
        if (!positive(next, p)) return -2;
        y = next + (double(i)/(i + 3))*(next - b);
        b.swap(next);
    }
    Output(out, k, p*p) = b.array().colwise()/norm.array();
    return 0;
}

bool admit_fit(Job j, size_t budget) {
    return layout(j, true) && fit_cells(j) <= budget / sizeof(double);
}

int fit_load(Job j, double *out, size_t budget) {
    if (!admit_fit(j, budget)) return -1;
    int n = int(j.params[0]), k = int(j.params[1]), p = int(j.params[2]);
    Basis h = response(j);
    Matrix a(2*n, k);
    a << h.real(), h.imag()*.1;
    Matrix z = Input(j.input + n + 2*k, 2*n, p*p);
    z.bottomRows(n) *= .1;
    Vector norm = a.colwise().norm();
    a.array().rowwise() /= norm.transpose().array();
    double l = scale(a);
    if (!(l > 0)) return -2;
    Matrix adj = a.transpose()/l;
    RowMatrix b = Matrix::Zero(k, p*p);
    return optimize(a, adj, z, b, p, norm, out);
}

NumericRegistration fit(950, fit_load);
NumericRegistration evaluate(951, impedance);
}  // namespace
}  // namespace pbr::physical
