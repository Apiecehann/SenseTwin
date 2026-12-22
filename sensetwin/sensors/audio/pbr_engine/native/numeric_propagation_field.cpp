// Receiver pressure transfer and causal delayed FIR accumulation.
#include "numeric_physical.hpp"
#include <Eigen/SVD>

namespace pbr::physical {
namespace {
using Complex = std::complex<double>;
using Vec = Eigen::Map<Vector>;
using Read = Eigen::Map<const Vector>;

void build(Job j, Eigen::MatrixXcd &basis, Eigen::VectorXcd &target) {
    int n = j.n_input/3;
    for (int i = 0; i < n; ++i) {
        Complex phase(0, -2*std::acos(-1.)*j.input[i]/j.params[0]);
        Complex h(j.input[n+i], j.input[2*n+i]);
        target[i] = h*std::exp(-phase*j.params[1]);
        for (int a = 0; a < 5; ++a)
            basis(i, a) = std::exp(phase*double(a));
    }
}

int fit(Job j, double *out) {
    if (!valid(j, 3, 0)) return -1;
    int n = j.n_input/3;
    if (!all_true({n >= 4, n*3 == j.n_input, j.n_output == 6,
                   j.params[0] > 0})) return -1;
    Eigen::MatrixXcd basis(n, 5);
    Eigen::VectorXcd target(n);
    build(j, basis, target);
    Eigen::MatrixXcd design = basis.leftCols(4) - basis.rightCols(4);
    Matrix a(2*n, 4);
    Vector rhs(2*n);
    a << design.real(), design.imag();
    rhs << target.real(), target.imag();
    Eigen::JacobiSVD<Matrix> svd(a, Eigen::ComputeThinU|Eigen::ComputeThinV);
    svd.setThreshold(1.e-4);
    Vector weights = svd.solve(rhs);
    Vector error = (design*weights - target).cwiseAbs();
    Vector scale = target.cwiseAbs();
    scale = scale.cwiseMax(scale.maxCoeff()*1.e-6);
    out[0] = (error.array() <= j.params[2]*scale.array()).all();
    out[1] = weights[0];
    Vec(out + 2, 3) = weights.tail(3) - weights.head(3);
    out[5] = -weights[3];
    return 0;
}

bool layout(Job j) {
    if (!valid(j, 3, 3)) return false;
    double m = j.params[0], p = j.params[1], n = j.params[2];
    return all_true({
        j.n_output % int(m) == 0,
        j.n_input == 6*m*p + n*p + j.n_output
    });
}

bool delay(double x, int rows, int n) {
    return all_true({x >= 0, x == std::floor(x), x + n + 4 <= rows});
}

void emit(Output &history, Input paths, Input speed, int i) {
    int p = int(speed.cols());
    for (int path = 0; path < paths.rows(); ++path) {
        int start = int(paths(path, 0)) + i;
        history.col(path/p).segment(start, 5) +=
            speed(i, path%p)*paths.row(path).tail(5).transpose();
    }
}

bool delays(Input paths, int rows, int n) {
    for (int a = 0; a < paths.rows(); ++a)
        if (!delay(paths(a, 0), rows, n)) return false;
    return true;
}

void render(Output &history, Input paths, Input speed) {
    for (int i = 0; i < speed.rows(); ++i) emit(history, paths, speed, i);
}

int receive(Job j, double *out) {
    if (!layout(j)) return -1;
    int m = int(j.params[0]), p = int(j.params[1]), n = int(j.params[2]);
    int rows = j.n_output/m;
    Input paths(j.input, m*p, 6), speed(j.input + 6*m*p, n, p);
    if (!delays(paths, rows, n)) return -1;
    Output history(out, rows, m);
    history = Input(speed.data() + n*p, rows, m);
    render(history, paths, speed);
    return 0;
}

NumericRegistration pressure(958, fit);
NumericRegistration window(959, receive);
}  // namespace
}  // namespace pbr::physical
