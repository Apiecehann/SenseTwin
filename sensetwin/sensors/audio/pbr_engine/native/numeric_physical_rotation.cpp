// Group frame interpolation and receiver-local directions.
#include "numeric_physical.hpp"
#include <Eigen/Geometry>

namespace pbr::physical {
namespace {
using Q = Eigen::Quaterniond;

int blend(Job j, double *out) {
    if (!all_true({valid(j, 1, 0), j.n_input == 18, j.n_output == 9}))
        return -1;
    Q left(Eigen::Matrix3d(Input(j.input, 3, 3)));
    Q right(Eigen::Matrix3d(Input(j.input + 9, 3, 3)));
    Q q = left.normalized().slerp(j.params[0], right.normalized());
    Output(out, 3, 3) = q.toRotationMatrix();
    return 0;
}

int local(Job j, double *out) {
    if (!all_true({valid(j, 4, 0), j.n_input == j.n_output,
                   j.n_input%3 == 0})) return -1;
    Q q = Eigen::Map<const Q>(j.params);
    if (!(q.norm() > 0)) return -1;
    int n = j.n_input / 3;
    Output(out, n, 3) = Input(j.input, n, 3)
                      * q.normalized().toRotationMatrix();
    return 0;
}

NumericRegistration interpolate(749, blend);
NumericRegistration directions(750, local);
}  // namespace
}  // namespace pbr::physical
