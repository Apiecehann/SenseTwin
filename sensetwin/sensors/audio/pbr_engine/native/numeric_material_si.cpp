// SI calibration and interpolation. Zero hardness encodes zero compliance.
#include "numeric_material.hpp"

namespace pbr::material {
namespace {
double tension(double v) {
    return std::max(.020, .072-.045*v);
}

int project(Job j, double *out) {
    if (!layout(j,3,1,1)) return -1;
    double k = (std::log10(j.input[0])-j.params[0])/j.params[1];
    *out = std::min(1.,std::max(j.params[2],k));
    return 0;
}

int recover(Job j, double *out) {
    if (!layout(j,2,1,1)) return -1;
    *out = std::pow(10.,j.params[0]+j.params[1]*j.input[0]);
    return 0;
}

int friction(Job j, double *out) {
    if (!layout(j,3,3,2)) return -1;
    const auto p = j.params;
    const auto v = j.input;
    out[0] = p[0]+p[1]*v[0];
    const auto ratio = v[1]/std::max(v[2],p[0]);
    out[1] = std::min(p[2],std::max(out[0],out[0]*ratio));
    return 0;
}

int modulus(Job j, double *out) {
    if (!layout(j,1,2,1)) return -1;
    *out = j.input[0]*(j.input[1]*j.input[1]);
    return 0;
}

int surface(Job j, double *out) {
    if (!layout(j,1,1,1)) return -1;
    *out = tension(j.input[0]);
    return 0;
}

double transverse(const double *p, const double *v) {
    double perp = p[0] ? v[0]*(1.6/12.) : v[1];
    return v[2] ? v[1]*v[2] : perp;
}

int elastic(Job j, double *out) {
    if (!layout(j,4,6,5)) return -1;
    const auto p = j.params;
    const auto v = j.input;
    out[0] = transverse(p,v);
    out[1] = p[1] ? v[0] : v[0]/std::max(3.*(1.-2.*v[3]),1.e-9);
    out[2] = std::sqrt(v[0]/v[4]);
    out[3] = std::clamp((v[5]-p[2])/p[3],0.,1.);
    out[4] = out[0]/v[1];
    return 0;
}

double blend(double a, double b, double t) {
    return (1.-t)*a+t*b;
}

int knobs(Job j, double *out) {
    const int n = j.n_output;
    if (!all_true({layout(j,1,j.n_input,n), j.n_input == 2LL*n})) return -1;
    for (int i = 0; i < n; ++i)
        out[i] = blend(j.input[i],j.input[i+n],j.params[0]);
    return 0;
}

double reciprocal(double x) { return x > 0. ? 1./x : 0.; }

void liquid(double *out, double viscosity) {
    out[0] = .5;
    if (out[1] <= 0.) out[1] = tension(viscosity);
    out[2] = out[3] = out[4] = 0.;
}

void solid(double *out, bool cross) {
    if (cross) out[0] = std::min(.5-1.e-6,out[0]);
    out[1] = 0.;
}

double modulus_blend(const double *p, double a, double b, double nu) {
    if (!p[2]) return p[4];
    double k = std::pow(a,1.-p[0])*std::pow(b,p[0]);
    return p[1] ? k : k*3.*(1.-2.*nu);
}

void mix(const double *p, const double *a, const double *b, double *out) {
    for (int i = 0; i < 6; ++i) out[i] = blend(a[i],b[i],p[0]);
    out[3] = reciprocal(blend(reciprocal(a[3]),reciprocal(b[3]),p[0]));
}

int interpolate(Job j, double *out) {
    if (!layout(j,5,14,7)) return -1;
    auto p = j.params;
    auto a = j.input, b = a+7;
    mix(p,a,b,out);
    if (p[1]) liquid(out,p[3]);
    else solid(out,p[2] != 0.);
    out[6] = modulus_blend(p,a[6],b[6],out[0]);
    return 0;
}

NumericRegistration project_job(610, project);
NumericRegistration recover_job(611, recover);
NumericRegistration friction_job(612, friction);
NumericRegistration modulus_job(613, modulus);
NumericRegistration surface_job(614, surface);
NumericRegistration elastic_job(615, elastic);
NumericRegistration knobs_job(616, knobs);
NumericRegistration interpolate_job(617, interpolate);
}
}
