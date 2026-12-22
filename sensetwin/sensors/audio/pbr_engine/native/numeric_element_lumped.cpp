// Air, compression, shear and rigid-frame reduced element laws.
#include "numeric_graph.hpp"

namespace pbr::graph {
namespace {
bool fixed(Job j, int params, int output) {
    return all_true({layout(j,params,0),j.n_input==0,j.n_output==output});
}

int cavity(Job j, double *out) {
    if (!fixed(j,5,7)) return -1;
    auto p=j.params;
    double area=p[0]*p[1], mass=p[3]*(area*p[2]);
    double bulk=p[3]*(p[4]*p[4])*area/p[2];
    Result(out,7) << mass,mass/3,mass/pi,mass/pi,mass*.5,
                     bulk,bulk*(pi*pi)/2;
    return 0;
}

int column(Job j, double *out) {
    if (!fixed(j,5,4)) return -1;
    auto p=j.params;
    double r=p[1]/2, area=pi*r*r;
    double hz=p[2]/(4*(p[0]+.61*r));
    double ka=2*pi*hz*r/p[2];
    Result(out,4) << r,hz,p[3]*area*ka*ka/(4+ka*ka),p[4]*area*p[0];
    return 0;
}

int duct(Job j, double *out) {
    if (!fixed(j,5,2)) return -1;
    auto p=j.params;
    double area=p[1]*p[2], end=p[4]*std::sqrt(area/pi);
    out[0] = p[3]*(p[0]+end)/area;
    out[1] = p[3]*area*p[0];
    return 0;
}

int planar(Job j, double *out) {
    if (!fixed(j,4,3)) return -1;
    auto p=j.params;
    double a=p[0], b=p[1], density=2*p[2]*p[3];
    // The affine tilt has mean square 1/3 along a parallel member.
    Result(out,3) << density*(a+b),density*(a/3+b),density*(a+b/3);
    return 0;
}

void compression(Output &modes, double mass) {
    for (int i=0; i<modes.cols(); ++i) {
        modes(1,i) = mass/(i+1);
        modes(2,i) = 1./(i+1);
    }
    modes.row(2) /= modes.row(2).sum();
}

int pad(Job j, double *out) {
    if (!fixed(j,6,14)) return -1;
    auto p=j.params;
    double area=p[0]*p[1], mass=p[3]*area*p[2];
    double drainage=std::sqrt(p[2]*std::sqrt(area/pi));
    double slow=p[4]*std::sqrt(1-p[5]);
    out[0]=mass;
    out[1]=area;
    Output modes(out+2,3,4);
    compression(modes,mass/2);
    for (int i=0; i<4; ++i)
        modes(0,i) = slow*std::sqrt(i+1.)/(4*drainage);
    return 0;
}

int loss(Job j, double *out) {
    if (!all_true({layout(j,3,0),j.n_input==2.*j.n_output})) return -1;
    auto p=j.params;
    for (int i=0; i<j.n_output; ++i) {
        double hz=j.input[i], resistance=j.input[i+j.n_output];
        double eta=p[0]*std::pow(std::max(hz,1.)/250,p[1]);
        eta += p[2]+p[0]+.004;
        double limit=std::max(1/2.2,std::log(1000.)/(pi*hz*.018));
        out[i]=std::max(eta,limit-resistance/(2*pi*hz));
    }
    return 0;
}

int loaded(Job j, double *out) {
    if (!all_true({layout(j,11,0),j.n_input==3,j.n_output==10})) return -1;
    auto p=j.params;
    double t=p[2], area=std::min(p[0]*p[1],pi*std::pow(p[3],2));
    double r=std::sqrt(area/pi);
    double compliance=t*(1-p[4]*p[4])/p[5]+p[7]*(1-p[10]*p[10])/p[9];
    double mass=p[8]/area+p[6]*t/3;
    double shear=p[5]/(2*(1+p[4]));
    Output modes(out,3,3);
    compression(modes,mass*area);
    for (int i=0; i<3; ++i) {
        double k=1/compliance+shear*t/3*std::pow(j.input[i]/r,2);
        modes(0,i)=std::sqrt(k/mass)/(2*pi);
    }
    out[9]=std::min(p[0]*p[1],pi*std::pow(p[3]+t,2));
    return 0;
}

int shear(Job j, double *out) {
    if (!fixed(j,6,2)) return -1;
    auto p=j.params;
    double speed=std::sqrt(p[3]/(2*(1+p[4])*p[5]));
    double kh=pi*p[0]/p[1], tangent=std::tanh(kh);
    double share=.5*(1-tangent*tangent+tangent/kh);
    out[0]=speed/(2*p[1]);
    out[1]=p[5]*p[2]*p[0]*share/4;
    return 0;
}

int scalar_sphere(Job j, double *out) {
    if (!all_true({layout(j,3,0),j.n_input==j.n_output})) return -1;
    auto p=j.params;
    double speed=p[0]/std::sqrt(2*(1+p[1]));
    Values orders(j.input,j.n_input);
    auto k=orders.array();
    Result(out,j.n_output) = speed*((k-1)*(k+2)).sqrt()/(2*pi*p[2]);
    return 0;
}

int beam(Job j, double *out) {
    if (!all_true({layout(j,3,0),j.n_input==j.n_output})) return -1;
    auto p=j.params;
    double factor=p[0]*p[1]/std::sqrt(12.);
    Result(out,j.n_output) =
        factor*(Values(j.input,j.n_input)/p[2]).array().square()/(2*pi);
    return 0;
}

NumericRegistration volume(837,cavity);
NumericRegistration quarter(838,column);
NumericRegistration neck(839,duct);
NumericRegistration frame(840,planar);
NumericRegistration porous(841,pad);
NumericRegistration backing(842,loss);
NumericRegistration compression_modes(843,loaded);
NumericRegistration patch(844,shear);
NumericRegistration sphere(845,scalar_sphere);
NumericRegistration bend(846,beam);
}  // namespace
}  // namespace pbr::graph
