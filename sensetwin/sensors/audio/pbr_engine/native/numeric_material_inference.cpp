// Physical inferences from dimensions, inertia and material density.
#include "numeric_material.hpp"
#include <numeric>
#include <vector>

namespace pbr::material {
namespace {
const double pi = std::acos(-1.);

int vessel(Job j, double *out) {
    if (!layout(j,1,4,1)) return -1;
    const auto v = j.input;
    double r = v[0], h = v[1];
    double rise = j.params[0] ? 2.*r*h : h*h;
    *out = v[2]/(v[3]*pi*(r*r+rise));
    return 0;
}

int shaft(Job j, double *out) {
    if (!layout(j,1,2,2)) return -1;
    double volume = j.input[0]/j.input[1];
    double h = 2.*j.params[0];
    if (!h) h = 8.*std::cbrt(volume/(8.*pi));
    out[0] = std::sqrt(volume/(pi*h));
    out[1] = h;
    return 0;
}

int bowl(Job j, double *out) {
    if (!layout(j,1,4,2)) return -1;
    auto v = j.input;
    out[0] = std::sqrt(v[1]*(2.*v[0]-v[1]));
    out[1] = std::min(v[1],v[3]/(v[2]*2.*pi*v[0]*v[1]));
    return 0;
}

int inertia(Job j, double *out) {
    if (!layout(j,1,3,3)) return -1;
    V moments = V::Map(j.input);
    auto squares = 6.*(moments.sum()-2.*moments.array())/j.params[0];
    V::Map(out) = squares.max(0.).sqrt();
    return 0;
}

int mass(Job j, double *out) {
    if (!layout(j,2,j.n_input,1)) return -1;
    double volume = std::accumulate(j.input,j.input+j.n_input,1.,
                                    std::multiplies<double>());
    double fraction = j.params[1] ? pi/j.params[1] : 1.;
    *out = j.params[0]*volume*fraction;
    return 0;
}

int pair_scale(Job j, double *out) {
    if (!layout(j,1,j.n_input,1)) return -1;
    double product = std::accumulate(j.input,j.input+j.n_input,1.,
                                     std::multiplies<double>());
    *out = std::sqrt(product)*j.params[0];
    return 0;
}

int bearing(Job j, double *out) {
    if (!layout(j,1,1,1)) return -1;
    *out = std::cbrt(3.*j.input[0]/(4.*pi*j.params[0]));
    return 0;
}

int rails(Job j, double *out) {
    if (!layout(j,4,12,4)) return -1;
    auto p = j.input;
    V c0 = .5*(V::Map(p)+V::Map(p+3));
    V c1 = .5*(V::Map(p+6)+V::Map(p+9));
    V delta = (c0-c1).cwiseAbs();
    int axis = int(delta[0] < delta[1]);
    double volume = V::Map(j.params).prod();
    double radius = 0.;
    for (int i = 0; i < 2; ++i, p += 6) {
        V dims = (V::Map(p+3)-V::Map(p)).cwiseMax(0.);
        const double r = dims[2]*.5;
        volume += pi*r*r*dims[1-axis];
        radius += r*.5;
    }
    out[0] = std::hypot(delta[0],delta[1]);
    out[1] = axis;
    out[2] = radius;
    out[3] = j.params[3]*volume;
    return 0;
}

int cylinder(Job j, double *out) {
    if (!layout(j,1,3,2)) return -1;
    auto d = j.input;
    V diff(std::abs(d[0]-d[1]),std::abs(d[1]-d[2]),std::abs(d[0]-d[2]));
    Eigen::Index i;
    diff.minCoeff(&i);
    out[0] = .5*std::min(d[i],d[(i+1)%3]);
    out[1] = d[(i+2)%3];
    return 0;
}

double radial_scale(V s, int i, bool sphere) {
    if (sphere) return std::cbrt(s.prod());
    return std::min(s[(i+1)%3],s[(i+2)%3]);
}

int scale(Job j, double *out) {
    if (!layout(j,2,5,2)) return -1;
    const double axis = j.params[0];
    if (!all_true({axis >= 0,axis < 3,axis == std::floor(axis)})) return -1;
    const int i = int(axis);
    V s = V::Map(j.input).cwiseAbs();
    out[0] = j.input[3]*radial_scale(s,i,j.params[1] != 0.);
    out[1] = j.input[4]*s[i];
    return 0;
}

int convert(Job j, double *out) {
    if (!layout(j,3,j.n_output,j.n_output)) return -1;
    auto p = j.params;
    const double scale = p[0]*std::pow(p[1],std::max(0.,p[2]));
    const double divisor = std::pow(p[1],std::max(0.,-p[2]));
    for (int i = 0; i < j.n_input; ++i) out[i] = scale*j.input[i]/divisor;
    return 0;
}

int sum(Job j, double *out) {
    if (!layout(j,1,j.n_input,1)) return -1;
    *out = std::accumulate(j.input,j.input+j.n_input,0.);
    return 0;
}

std::vector<double> widths(Job j) {
    std::vector<double> values;
    for (int i = 0; i < j.n_input; i += 2) {
        double width = j.input[i+1]-j.input[i];
        if (width > 0.) values.push_back(width);
    }
    return values;
}

int tread(Job j, double *out) {
    if (!all_true({layout(j,1,j.n_input,1), j.n_input%2 == 0})) return -1;
    auto values = widths(j);
    std::sort(values.begin(),values.end());
    *out = values.empty() ? 0. : values[values.size()/2];
    return 0;
}

int radius(Job j, double *out) {
    if (!layout(j,1,j.n_input,1) || !j.n_input) return -1;
    *out =  .5 * *std::min_element(j.input,j.input+j.n_input);
    return 0;
}

NumericRegistration convert_job(633, convert);
NumericRegistration sum_job(634, sum);
NumericRegistration tread_job(635, tread);
NumericRegistration radius_job(636, radius);
NumericRegistration vessel_job(623, vessel);
NumericRegistration shaft_job(624, shaft);
NumericRegistration bowl_job(625, bowl);
NumericRegistration inertia_job(626, inertia);
NumericRegistration mass_job(627, mass);
NumericRegistration pair_job(628, pair_scale);
NumericRegistration bearing_job(629, bearing);
NumericRegistration rails_job(630, rails);
NumericRegistration cylinder_job(631, cylinder);
NumericRegistration scale_job(632, scale);
}
}
