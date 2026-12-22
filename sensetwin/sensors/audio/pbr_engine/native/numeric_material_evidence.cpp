// Contact evidence in the authored support frame.
#include "numeric_material.hpp"

namespace pbr::material {
namespace {
V local(const double *row, Q fallback) {
    Q q = Eigen::Map<const Q>(row+6);  // XYZW support packet
    if (q.norm() == 0.) q = fallback;
    if (q.norm() == 0.) return V::Constant(NAN);
    return q.normalized().conjugate()*(V::Map(row)-V::Map(row+3));
}

double classify(V point, V edge, V dir) {
    if (!point.allFinite()) return NAN;
    return (point-edge).dot(dir) >= 0.;
}

int seam(Job j, double *out) {
    if (!all_true({layout(j,16,j.n_input,j.n_output),
                   j.n_input == 10LL*(j.n_output-1)})) return -1;
    auto p = j.params;
    V a = V::Map(p), b = V::Map(p+3), c = V::Map(p+6), d = V::Map(p+9);
    V dir = (c+d)-(a+b);
    dir[2] = 0.;
    dir.normalize();
    V edge = .5*(dir.array() >= 0.).select(b+c,a+d);
    out[0] = dir.norm();
    for (int i = 0; i < j.n_output-1; ++i) {
        V point = local(j.input+10*i, rotation(p+12));
        out[i+1] = classify(point,edge,dir);
    }
    return 0;
}

double ratio(const double *row) {
    double a = std::max(0.,row[0]), b = std::max(0.,row[1]);
    return a+b > 0. ? b/(a+b) : row[2];
}

int load(Job j, double *out) {
    if (!all_true({layout(j,1,j.n_input,j.n_output),
                   j.n_input == 3LL*j.n_output})) return -1;
    for (int i = 0; i < j.n_output; ++i) {
        out[i] = ratio(j.input+3*i);
    }
    return 0;
}

double top(const double *p) {
    Q q = rotation(p+6);
    if (q.norm() == 0.) q = Q::Identity();
    V z = q.normalized().toRotationMatrix().row(2);
    return p[2]+.5*z.cwiseAbs().dot(V::Map(p+3));
}

int funnel(Job j, double *out) {
    if (!all_true({layout(j,1,j.n_input,1),
                   j.n_input >= 20, j.n_input%10 == 0})) return -1;
    auto rim = top(j.input);
    *out = 0.;
    for (int i = 10; i < j.n_input; i += 10)
        *out = std::max(*out, top(j.input+i)-rim);
    return 0;
}

void stroke(const double *p, const double *row, bool active, bool &seated,
            double *out) {
    const double clearance = row[2]-p[0]-p[1];
    bool down = clearance <= p[4]+p[5];
    out[0] = all_true({active, clearance >= std::max(0.,p[2]),
                       clearance <= p[3]});
    out[1] = all_true({active, down, !seated});
    seated = down;
}

void contact(const double *p, const double *row, bool active, bool &seated,
             double *out) {
    if (p[6]) return stroke(p,row,active,seated,out);
    out[0] = active;
    out[1] = all_true({active,row[0] >= .99});
}

int blade(Job j, double *out) {
    if (!all_true({layout(j,7,j.n_input,j.n_output),
                   j.n_input*2LL == j.n_output*3LL})) return -1;
    bool seated = false;
    double prev = j.input[0];
    for (int i = 0; i < j.n_input; i += 3) {
        auto row = j.input+i;
        bool active = all_true({row[0] > prev, !row[1]});
        contact(j.params,row,active,seated,out);
        prev = row[0];
        out += 2;
    }
    return 0;
}

int aggregate(Job j, double *out) {
    if (!all_true({layout(j,1,j.n_input,9),
                   j.n_input > 0, j.n_input%3 == 0})) return -1;
    V lo = V::Map(j.input), hi = lo;
    for (int i = 3; i < j.n_input; i += 3) {
        lo = lo.cwiseMin(V::Map(j.input+i));
        hi = hi.cwiseMax(V::Map(j.input+i));
    }
    V::Map(out) = lo;
    V::Map(out+3) = hi;
    V::Map(out+6) = hi-lo;
    return 0;
}

NumericRegistration seam_job(618, seam);
NumericRegistration load_job(619, load);
NumericRegistration funnel_job(620, funnel);
NumericRegistration blade_job(621, blade);
NumericRegistration aggregate_job(622, aggregate);
}
}
