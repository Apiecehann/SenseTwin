// Exact forced linear propagator for a held drive.
#include "numeric_physical.hpp"
#include <unsupported/Eigen/MatrixFunctions>

namespace pbr::physical {
namespace {
int step(Job j, double *out) {
    if (!valid(j, 3, 2)) return -1;
    const double size = j.params[0] * j.params[0];
    if (!all_true({j.n_output == size, j.n_input == size,
                   j.params[1] < j.params[0], j.params[2] > 0})) return -1;
    const int n = int(j.params[0]), m = int(j.params[1]);
    const double sr = j.params[2];
    // Measure displacement in velocity units to keep the norm of
    // the generator near unity and avoid excessive Padé squaring.
    Matrix a = Input(j.input, n, n) / sr;
    a.topRows(m) *= sr;
    a.leftCols(m) /= sr;
    Output result(out, n, n);
    result = a.exp();
    result.topRows(m) /= sr;
    result.leftCols(m) *= sr;
    return 0;
}

NumericRegistration propagate(740, step);
}  // namespace
}  // namespace pbr::physical
