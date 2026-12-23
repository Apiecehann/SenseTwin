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

// A congruence preserves inertia while removing coordinate units.
// An isolated soft spring then has the same scale as a stiff one.
Vector scaling(const Matrix &a) {
    Vector d = a.diagonal().cwiseAbs();
    for (Eigen::Index i = 0; i < d.size(); ++i) {
        if (!d[i]) d[i] = a.col(i).cwiseAbs().maxCoeff();
    }
    return (d.array() > 0.).select(d, 1.).cwiseSqrt().cwiseInverse();
}

int inertia(const Matrix &a) {
    const auto n = a.rows();
    Vector scale = scaling(a);
    Matrix form = scale.asDiagonal() * a * scale.asDiagonal();
    Matrix unit = Matrix::Identity(n, n);
    Vector values(n);
    if (eigensystem(form, unit, values)) return -1;
    const double tol = n * eps * values.cwiseAbs().maxCoeff();
    if (values[0] < -tol) return -2;
    return int((values.array() > tol).count());
}

int positive_count(const Matrix &a, const Vector &values) {
    const auto n = values.size();
    if (values[0] > n * eps * values[n - 1]) return int(n);
    return inertia(a);
}

void project_modes(const Input &basis, Matrix vectors, double *out) {
    canonical(vectors);
    Output(out, basis.rows(), vectors.cols()) = basis * vectors;
}

bool resolved(const Vector &values, int k) {
    return k >= 0 && (values.tail(k).array() > 0.).all();
}

int publish(const Input &basis, const Matrix &modes,
            const Vector &values, int k, double *out) {
    if (k == -2) {
        out[0] = -2;
        return 0;
    }
    if (!resolved(values, k)) return -2;
    out[0] = double(k);
    Result(out + 1, k) = values.tail(k);
    Result(out + 1 + k, k) = values.tail(k).cwiseSqrt() / (2 * pi);
    double *start = out + 1 + 2 * k;
    project_modes(basis, modes.rightCols(k), start);
    project_modes(basis, modes.leftCols(modes.cols() - k),
                  start + k * basis.rows());
    return 0;
}

int compute(Job j, double *out) {
    const int n = int(j.params[0]), k = int(j.params[1]);
    std::fill_n(out, j.n_output, 0.);
    Input basis(j.input + 2 * n * n, n, k);
    Matrix mass = reduced(basis, j.input);
    Matrix a = reduced(basis, j.input + n * n);
    const Matrix stiffness = a;
    Vector values(k);
    const auto info = eigensystem(a, mass, values);
    if (info == 0) {
        const int count = positive_count(stiffness, values);
        return publish(basis, a, values, count, out);
    }
    if (info <= k) return -2;
    out[0] = -1;
    return 0;
}

int modes(Job j, double *out) {
    return valid(j) ? compute(j, out) : -1;
}

NumericRegistration solve(501, modes);
}  // namespace
}  // namespace pbr::graph
