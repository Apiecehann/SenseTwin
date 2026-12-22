// Active-set NNLS in contact coordinates. The supplied inverse inertia
// is already the positive definite Hessian of the compression problem.
#include "numeric_physical.hpp"
#include <Eigen/Cholesky>
#include <vector>

namespace pbr::physical {
namespace {
using Indices = std::vector<int>;

bool trial(const Matrix &a, const Vector &v, const Indices &free,
           Vector &candidate, int remaining) {
    if (!all_true({remaining > 0, !free.empty()})) return false;
    Matrix reduced = a(free, free);
    auto factor = reduced.llt();
    if (factor.info() != Eigen::Success) return false;
    candidate.setZero();
    candidate(free) = factor.solve(Vector(v(free))).eval();
    return candidate.allFinite();
}

double fraction(double x, double y) {
    if (y > 0) return 2.;
    return x > 0 ? x / (x - y) : 0.;
}

void release(Vector &x, const Vector &candidate, Indices &free) {
    // Stop at the first contact that loses compression.
    auto ratio = [&](int i) { return fraction(x[i], candidate[i]); };
    auto first = std::min_element(free.begin(), free.end(),
        [&](int i, int k) { return ratio(i) < ratio(k); });
    x += ratio(*first) * (candidate - x);
    x = x.cwiseMax(0.);
    x[*first] = 0.;
    free.erase(first);
}

bool refine(const Matrix &a, const Vector &v, Indices &free,
            Vector &x, Vector &candidate, int &remaining) {
    while (trial(a, v, free, candidate, remaining)) {
        if (candidate(free).minCoeff() > 0) {
            x = candidate;
            return true;
        }
        release(x, candidate, free);
        --remaining;
    }
    return false;
}

bool compress(const Matrix &a, const Vector &v, Vector &x) {
    Indices free;
    Vector candidate(x.size());
    const double tol = 8 * std::numeric_limits<double>::epsilon()
                     * v.lpNorm<Eigen::Infinity>();
    int remaining = 3 * int(x.size());
    bool success = a.llt().info() == Eigen::Success;
    while (success) {
        Vector residual = v - a * x;
        residual(free).setZero();
        Eigen::Index i;
        if (residual.maxCoeff(&i) <= tol) return true;
        free.push_back(int(i));
        success = refine(a, v, free, x, candidate, remaining);
    }
    return false;
}

int compression(Job j, double *out) {
    const double size = j.n_output;
    if (!all_true({valid(j, 0, 0), j.n_input == size * (size + 1)}))
        return -1;
    const int n = j.n_output;
    Matrix a = Input(j.input, n, n).selfadjointView<Eigen::Lower>();
    Vector v = Eigen::Map<const Vector>(j.input + n*n, n);
    Vector x = Vector::Zero(n);
    if (!compress(a, v, x)) return -2;
    Eigen::Map<Vector>(out, n) = x;
    return 0;
}

NumericRegistration solve(741, compression);
}  // namespace
}  // namespace pbr::physical
