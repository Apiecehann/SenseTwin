// Analytic support and equivalent dimensions of affine primitives.
#include "numeric_material.hpp"
#include <Eigen/LU>

namespace pbr::material {
namespace {
enum Kind { Sphere, Cylinder, Capsule, Cone };

struct Primitive {
    int kind, axis;
    double r, h;
    Matrix lin;
    V center;

    double volume(double radius, double height) const {
        const double disk = std::acos(-1.) * radius * radius;
        if (kind == Sphere) return 4./3.*disk*radius;
        if (kind == Cone) return disk*height/3.;
        return disk*(height + (kind == Capsule)*4./3.*radius);
    }

    void support(int i, double *out) const {
        double half = h * lin(i,axis) / 2.;
        double radial = std::hypot(lin(i,(axis+1)%3), lin(i,(axis+2)%3));
        if (kind == Cone) {
            out[i] = center[i]+std::min(half,-half-r*radial);
            out[i+3] = center[i]+std::max(half,-half+r*radial);
            return;
        }
        double norm = kind == Cylinder ? radial : lin.row(i).norm();
        double extent = std::abs(half) + r*norm;
        out[i] = center[i]-extent;
        out[i+3] = center[i]+extent;
    }

    void support_all(double *out) const {
        for (int i = 0; i < 3; ++i) support(i,out);
    }

    void measure(bool fallback, double *out) const {
        double det = std::abs(lin.determinant());
        double scale = lin.col(axis).norm();
        double area = lin.col((axis+1)%3).norm()*lin.col((axis+2)%3).norm();
        out[6] = r*(kind == Sphere ? std::cbrt(det) : std::sqrt(area));
        out[7] = (h+(kind == Capsule)*2*r)*scale;
        out[8] = fallback ? volume(out[6],h*scale) : volume(r,h)*det;
        out[9] = r;
        out[10] = h;
    }
};

bool index(double v, double limit) {
    return all_true({v >= 0., v < limit, v == std::floor(v)});
}

int primitive(Job j, double *out) {
    if (!layout(j,9,16,11)) return -1;
    const auto p = j.params;
    if (!all_true({index(p[0],4),index(p[1],3)})) return -1;
    const Mat xf = Mat::Map(j.input);
    const V scale = V::Map(p+5).cwiseAbs();
    Primitive shape{int(p[0]),int(p[1]),p[2]*p[4],p[3]*p[4],
                    scale.asDiagonal()*xf.topLeftCorner<3,3>(),
                    p[4]*xf.topRightCorner<3,1>()};
    shape.support_all(out);
    shape.measure(p[8] != 0.,out);
    return 0;
}

int scaled(Job j, double *out) {
    if (!layout(j,3,6,9)) return -1;
    V scale = V::Map(j.params);
    V a = V::Map(j.input).cwiseProduct(scale);
    V b = V::Map(j.input+3).cwiseProduct(scale);
    V::Map(out) = a.cwiseMin(b);
    V::Map(out+3) = a.cwiseMax(b);
    V::Map(out+6) = (a-b).cwiseAbs();
    return 0;
}

int dims(Job j, double *out) {
    if (!layout(j,3,3,3)) return -1;
    V::Map(out) = V::Map(j.input).cwiseProduct(V::Map(j.params).cwiseAbs());
    return 0;
}

NumericRegistration primitive_job(607, primitive);
NumericRegistration scaled_job(608, scaled);
NumericRegistration dims_job(609, dims);
}
}
