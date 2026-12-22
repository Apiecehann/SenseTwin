#include "numeric_material.hpp"
#include <Eigen/LU>

namespace pbr::material {
namespace {
bool invert(Mat &b, bool enabled) {
    if (!enabled) return true;
    if (b.determinant() == 0.) return false;
    b = b.inverse().eval();
    return true;
}

int compose(Job j, double *out) {
    if (!layout(j,1,32,16)) return -1;
    Mat a = Mat::Map(j.input), b = Mat::Map(j.input+16);
    const bool ok = invert(b,j.params[0] != 0.);
    if (!ok) return -1;
    Mat::Map(out) = a*b;
    return 0;
}

int orient(Job j, double *out) {
    if (!layout(j,1,4,9)) return -1;
    auto q = rotation(j.input);
    if (!(q.norm() > 0.)) return -1;
    Matrix::Map(out) = q.normalized().toRotationMatrix();
    return 0;
}

bool axes(Job j) {
    for (int i = 0; i < j.n_params; ++i) {
        double v = j.params[i];
        if (!all_true({v >= 0.,v < 3.,v == std::floor(v)})) return false;
    }
    return true;
}

int euler(Job j, double *out) {
    int n = j.n_params;
    if (!all_true({layout(j,n,n,9),axes(j)})) return -1;
    Matrix r = Matrix::Identity();
    for (int i = 0; i < n; ++i) {
        double axis = j.params[i];
        const double angle = j.input[i] * (std::acos(-1.)/180.);
        r = Eigen::AngleAxisd(angle,V::Unit(int(axis))) * r;
    }
    Matrix::Map(out) = r;
    return 0;
}

int bounds(Job j, double *out) {
    if (!all_true({layout(j,17,j.n_input,6),
                   j.n_input >= 3,j.n_input%3 == 0})) return -1;
    Mat xf = Mat::Map(j.params+1);
    V lo = V::Constant(INFINITY), hi = -lo;
    for (int i = 0; i < j.n_input; i += 3) {
        V p = xf.topLeftCorner<3,3>()*V::Map(j.input+i);
        p = j.params[0]*(p + xf.topRightCorner<3,1>());
        lo = lo.cwiseMin(p);
        hi = hi.cwiseMax(p);
    }
    V::Map(out) = lo;
    V::Map(out+3) = hi;
    return 0;
}

NumericRegistration product_job(603, compose);
NumericRegistration rotation_job(604, orient);
NumericRegistration angle_job(605, euler);
NumericRegistration bounds_job(606, bounds);
}
}
