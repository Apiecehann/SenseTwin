// Solve symmetric generalized modes and filter the positive spectrum.
#include "numeric_graph.hpp"
#ifdef PBR_OPENBLAS
#include "numeric_lapack.hpp"
#else
#include <Eigen/Eigenvalues>
#endif

namespace pbr::graph {
namespace {

bool valid(Job j) {
    if (!layout(j, 2, 2)) return false;
    const double n = j.params[0], k = j.params[1];
    return all_true({
        n >= k, k > 0, n * (2 * n + k) == j.n_input,
        1 + k * (2 + n) == j.n_output
    });
}

Matrix reduced(const Input &basis, const double *data) {
    const int n = int(basis.rows());
#ifdef PBR_OPENBLAS
    single_thread();
    const int k = int(basis.cols());
    RowMatrix tmp(k, n), a(k, k);
    scipy_cblas_dgemm(101, 112, 111, k, n, n, 1., basis.data(), k,
                      data, n, 0., tmp.data(), n);
    scipy_cblas_dgemm(101, 111, 111, k, k, n, 1., tmp.data(), n,
                      basis.data(), k, 0., a.data(), k);
#else
    Matrix a = basis.transpose() * Input(data, n, n) * basis;
#endif
    return .5 * (a + a.transpose());
}

int eigensystem(Matrix &a, Matrix &b, Vector &values) {
#ifdef PBR_OPENBLAS
    single_thread();
    int n = int(a.rows());
    return scipy_LAPACKE_dsygvd(102, 1, 'V', 'L', n, a.data(), n,
                                b.data(), n, values.data());
#else
    if (b.llt().info() != Eigen::Success) return int(b.rows()) + 1;
    Eigen::GeneralizedSelfAdjointEigenSolver<Matrix> solver(a, b);
    if (solver.info() != Eigen::Success) return -1;
    a = solver.eigenvectors();
    values = solver.eigenvalues();
    return 0;
#endif
}

int publish(const Input &basis, const Matrix &modes,
            const Vector &values, double *out) {
    const double limit = values.size() * eps * values.cwiseAbs().maxCoeff();
    if (values[0] < -limit) {
        out[0] = -2;
        return 0;
    }
    const auto k = (values.array() > limit).count();
    out[0] = double(k);
    Result(out + 1, k) = values.tail(k);
    Result(out + 1 + k, k) = values.tail(k).cwiseSqrt() / (2 * pi);
    Matrix vectors = modes.rightCols(k);
    canonical(vectors);
    Output(out + 1 + 2 * k, basis.rows(), k) = basis * vectors;
    return 0;
}

int compute(Job j, double *out) {
    const int n = int(j.params[0]), k = int(j.params[1]);
    std::fill_n(out, j.n_output, 0.);
    Input basis(j.input + 2 * n * n, n, k);
    Matrix mass = reduced(basis, j.input);
    Matrix a = reduced(basis, j.input + n * n);
    Vector values(k);
    const auto info = eigensystem(a, mass, values);
    if (info == 0) return publish(basis, a, values, out);
    if (info <= k) return -2;
    out[0] = -1;
    return 0;
}

int modes(Job j, double *out) {
    return valid(j) ? compute(j, out) : -1;
}

int band(Job j, double *out) {
    if (!all_true({layout(j, 2, 1), j.n_input == j.n_output})) return -1;
    int budget = int(j.params[0]);
    for (int i = 0; i < j.n_input; ++i) {
        const bool pass = all_true({
            budget > 0, j.input[i] > 0., j.input[i] <= j.params[1]
        });
        budget -= pass;
        out[i] = pass;
    }
    return 0;
}

NumericRegistration solve(501, modes);
NumericRegistration mask(502, band);
}  // namespace
}  // namespace pbr::graph
