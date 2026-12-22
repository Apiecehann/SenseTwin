// Reveal constraint rank without dropping the right nullspace of wide rows.
#include "numeric_graph.hpp"
#ifdef PBR_OPENBLAS
#include "numeric_lapack.hpp"
#else
#include <Eigen/SVD>
#endif

namespace pbr::graph {
namespace {

bool valid(Job j) {
    if (!layout(j, 4, 2)) return false;
    double m = j.params[0], n = j.params[1];
    return all_true({
        m * n == j.n_input, n * n + std::min(m, n) + 2 == j.n_output,
        n > 0, m > 0
    });
}

double tolerance(Job j, double largest) {
    const auto p = j.params;
    return p[2] ? p[3] : std::max(p[0], p[1])*eps*std::max(tiny, largest);
}

bool decompose(const Input &a, Vector &s, Matrix &vt) {
#ifdef PBR_OPENBLAS
    single_thread();
    const int m = int(a.rows()), n = int(a.cols());
    Matrix copy = a;
    // For tall matrices the compact decomposition already gives full V.
    Matrix u(m, std::min(m, n));
    return !scipy_LAPACKE_dgesdd(102, m > n ? 'S' : 'A', m, n,
        copy.data(), m, s.data(), u.data(), m, vt.data(), n);
#else
    Eigen::JacobiSVD<Matrix> svd(a, Eigen::ComputeFullV);
    if (svd.info() != Eigen::Success) return false;
    s = svd.singularValues();
    vt = svd.matrixV().transpose();
    return true;
#endif
}

int constraints(Job j, double *out) {
    if (!valid(j)) return -1;
    const int m = int(j.params[0]), n = int(j.params[1]);
    Input a(j.input, m, n);
    Matrix vt(n, n);
    Vector s(std::min(m, n));
    if (!decompose(a, s, vt)) return -2;
    const double limit = tolerance(j, s[0]);
    const auto rank = (s.array() > limit).count();
    Matrix basis = vt.bottomRows(n - rank).transpose();
    canonical(basis);
    out[0] = double(rank);
    out[1] = (a * basis).norm() / std::max(tiny, a.norm());
    Result(out + 2, s.size()) = s;
    double *data = out + 2 + s.size();
    Output(data, n, n - rank) = basis;
    std::fill(data + basis.size(), out + j.n_output, 0.);
    return 0;
}

NumericRegistration svd(500, constraints);
}  // namespace
}  // namespace pbr::graph
