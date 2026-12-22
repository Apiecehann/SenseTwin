// Solver calibration surfaces and receiver-local strike evidence.
#include "numeric_material.hpp"
#include <algorithm>
#include <cmath>
#include <functional>

namespace pbr::material {
namespace {
struct Interval {
    int index;
    double width, offset;

    double blend(double a, double b) const {
        if (offset == width) return b;
        return a + (b-a)/width*offset;
    }
};

double coordinate(double value, bool logarithmic) {
    return logarithmic ? std::log(value) : value;
}

Interval locate(const double *grid, int n, double value, bool logarithmic) {
    const auto split = std::upper_bound(grid,grid+n,value);
    const int i = std::clamp(int(split-grid)-1,0,n-2);
    const double start = coordinate(grid[i],logarithmic);
    const double end = coordinate(grid[i+1],logarithmic);
    const double x = coordinate(std::clamp(value,grid[i],grid[i+1]),
                                logarithmic);
    return {i,end-start,x-start};
}

bool valid_axis(const double *grid, int n, bool logarithmic) {
    if (logarithmic && grid[0] <= 0.) return false;
    return std::adjacent_find(grid,grid+n,std::greater_equal<double>())
        == grid+n;
}

bool count(double x) {
    return all_true({x >= 2., x <= 2147483647., x == std::floor(x)});
}

bool surface_layout(Job j) {
    if (!layout(j,6,j.n_input,1)) return false;
    const auto p = j.params;
    if (!all_true({count(p[0]),count(p[1])})) return false;
    return j.n_input == p[0]*p[1]+p[0]+p[1];
}

int surface(Job j, double *out) {
    if (!surface_layout(j)) return -1;
    const auto p = j.params;
    const int m = int(p[0]), n = int(p[1]);
    const auto xs = j.input, ys = xs+m;
    if (!all_true({valid_axis(xs,m,p[4]),valid_axis(ys,n,p[5])})) return -1;
    const auto x = locate(xs,m,p[2],p[4]);
    const auto y = locate(ys,n,p[3],p[5]);
    const auto z = ys+n+x.index*n+y.index;
    *out = x.blend(y.blend(z[0],z[1]),y.blend(z[n],z[n+1]));
    return 0;
}

int strike(Job j, double *out) {
    if (!layout(j,7,7,4)) return -1;
    const auto receiver = j.params;
    const Q q = Eigen::Map<const Q>(receiver+3);
    V rel = V::Map(j.input)-V::Map(receiver);
    const double norm = q.norm();
    if (norm > 0.) {
        const V axis = -q.vec()/norm;
        const V delta = 2.*axis.cross(rel);
        rel = (rel+(q.w()/norm)*delta+axis.cross(delta)).eval();
    }
    V::Map(out) = rel;
    out[3] = all_true({norm > 0., Eigen::Map<const Q>(j.input+3).norm()>0.});
    return 0;
}

NumericRegistration surface_job(1000,surface);
NumericRegistration strike_job(1001,strike);
}
}
