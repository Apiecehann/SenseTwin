// Resolve global and saddle frames before compiling a connected instrument.
#include "numeric_physical.hpp"
#include <Eigen/LU>

namespace pbr::physical {
namespace {
int rotate(Job j, double *out) {
    if (!all_true({valid(j, 1, 0), j.n_input >= 9, j.n_input%3 == 0,
                   j.n_output == j.n_input - 7})) return -1;
    Eigen::Matrix3d frame = Input(j.input, 3, 3);
    Eigen::Matrix3d gram = frame.transpose() * frame;
    out[0] = frame.determinant();
    double error = (gram - Eigen::Matrix3d::Identity()).cwiseAbs().maxCoeff();
    out[1] = error <= j.params[0];
    int modes = (j.n_input - 9)/3;
    Output(out+2, modes, 3) = Input(j.input+9, modes, 3) * frame.transpose();
    return 0;
}

int dry(Job j, double *out) {
    if (!all_true({valid(j, 1, 0), j.n_input%3 == 0,
                   j.n_output == 2*(j.n_input/3)})) return -1;
    int n = j.n_input/3;
    Input bank(j.input, 3, n);
    Output body(out, 2, n);
    body.row(0) = j.params[0] * bank.row(0);
    body.row(1) = (body.row(0).cwiseProduct(bank.row(1)) - bank.row(2))/2;
    return 0;
}

NumericRegistration rotation(930, rotate);
NumericRegistration dry_body(931, dry);
}  // namespace
}  // namespace pbr::physical
