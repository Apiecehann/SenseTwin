// Full mass-normalized spectrum including the constant cavity mode.
#include "numeric_physical.hpp"
#include <Eigen/Eigenvalues>

namespace pbr::physical {
namespace {
bool shape(Job j) {
    if (!valid(j, 1, 1)) return false;
    const double size = j.params[0];
    return all_true({2*size*size == j.n_input,
                     size*(size+1) == j.n_output});
}

int modes(Job j, double *out) {
    if (!shape(j)) return -1;
    const int n = int(j.params[0]);
    Matrix mass = Input(j.input + n*n, n, n);
    Eigen::GeneralizedSelfAdjointEigenSolver<Matrix> solver(
        Input(j.input, n, n), mass);
    if (solver.info() != Eigen::Success) return -2;
    Eigen::Map<Vector>(out, n) = solver.eigenvalues();
    Output(out + n, n, n) = solver.eigenvectors();
    return 0;
}

NumericRegistration spectrum(747, modes);
}  // namespace
}  // namespace pbr::physical
