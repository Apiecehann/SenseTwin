// Shared loss, radiation and port scaling for element modal coordinates.
#include "numeric_graph.hpp"

namespace pbr::graph {
namespace {
bool batch(Job j, int params, int fields) {
    return all_true({layout(j,params,0),
                     j.n_input==double(fields)*j.n_output});
}

int stiffness(Job j, double *out) {
    if (!batch(j,0,1)) return -1;
    Result(out,j.n_output) =
        (2*pi*Values(j.input,j.n_input)).array().square();
    return 0;
}

double tread_ratio(int i, double ratio) {
    return i%2 ? std::min(ratio,1.) : ratio;
}

int damping(Job j, double *out) {
    if (!batch(j,6,1)) return -1;
    auto p=j.params;
    for (int i=0; i<j.n_output; ++i) {
        double eta = p[0]*std::pow(std::max(j.input[i],1.)/250,p[1]);
        double ratio = tread_ratio(i,p[5]);
        out[i] = std::max((eta+ratio+p[2])*p[3],p[4]);
    }
    return 0;
}

int radiation(Job j, double *out) {
    if (!batch(j,2,4)) return -1;
    int n=j.n_output;
    Input a(j.input,4,n);
    for (int i=0; i<n; ++i) {
        double ka = 2*pi*a(0,i)*std::sqrt(a(1,i)/pi)/j.params[0];
        double sigma = ka*ka/(1+ka*ka);
        out[i] = j.params[1]*a(1,i)*sigma*a(2,i)/a(3,i);
    }
    return 0;
}

double coupling_gain(double w, double m) {
    return w == 1. ? 1./std::sqrt(m) : std::sqrt(w/m);
}

int coupling(Job j, double *out) {
    if (!batch(j,1,2)) return -1;
    auto n=j.n_output;
    Input a(j.input,2,n);
    for (int i = 0; i < n; ++i) {
        const double w = a(0,i), m = a(1,i);
        out[i] = j.params[0] * coupling_gain(w,m);
    }
    return 0;
}

int scaled(Job j, double *out) {
    if (!layout(j,2,2)) return -1;
    if (!all_true({j.params[0]*j.params[1]==j.n_output,
                   j.params[0]+j.n_output==j.n_input})) return -1;
    int n=int(j.params[0]), k=int(j.params[1]);
    Output(out,n,k) =
        Values(j.input,n).asDiagonal()*Input(j.input+n,n,k);
    return 0;
}

int head(Job j, double *out) {
    if (!all_true({batch(j,5,1),j.n_input%3==0})) return -1;
    auto p=j.params;
    int n=j.n_input/3;
    Input points(j.input,n,3);
    Output h(out,3,n);
    h.row(0).setConstant(1/std::sqrt(p[2]));
    for (int i=0; i<2; ++i)
        h.row(1+i) = 2*points.col(i).transpose()/(p[i]*std::sqrt(p[3+i]));
    return 0;
}

int line(Job j, double *out) {
    if (!all_true({batch(j,7,0),j.n_output%3==0})) return -1;
    int n=j.n_output/3;
    Eigen::Vector3d direction=Values(j.params+3,3);
    direction.normalize();
    Output points(out,n,3);
    for (int i=0; i<n; ++i)
        points.row(i) = (Values(j.params,3)+
            ((i+.5)/n-.5)*j.params[6]*direction).transpose();
    return 0;
}

int ring(Job j, double *out) {
    if (!all_true({batch(j,4,0),j.n_output%3==0})) return -1;
    int n=j.n_output/3;
    Output points(out,n,3);
    for (int i=0; i<n; ++i) {
        double angle=2*pi*i/n;
        points(i,0) = j.params[0]+j.params[3]*std::cos(angle);
        points(i,1) = j.params[1]+j.params[3]*std::sin(angle);
        points(i,2) = j.params[2];
    }
    return 0;
}

int rod(Job j, double *out) {
    if (!batch(j,3,0)) return -1;
    const double l=j.params[0], d=j.params[1], c=j.params[2];
    for (int i=0; i<j.n_output-1; ++i) {
        double wave = (i+1.5)*pi/l;
        double correction = std::sqrt(1+std::pow(wave*d/4,2));
        out[i] = wave*wave*d*c/(8*pi*correction);
    }
    out[j.n_output-1] = c/(2*l);
    return 0;
}

int tread(Job j, double *out) {
    if (!all_true({batch(j,4,0),j.n_output%2==0})) return -1;
    const double l=j.params[0], t=j.params[1], c=j.params[2];
    double ratio=2*(1+j.params[3]);
    double shear=c/std::sqrt(ratio);
    for (int i=0; i<j.n_output; i+=2) {
        double order=i/2+1;
        double wave=(order+.5)*pi/l;
        double thin=std::pow(wave*t,2)/12;
        double correction=std::sqrt(1+thin*(1+ratio/(5./6)));
        out[i] = wave*wave*t*c/(std::sqrt(12.)*2*pi*correction);
        out[i+1] = .92*shear*order/(2*l);
    }
    return 0;
}

NumericRegistration spring(812,stiffness);
NumericRegistration loss(813,damping);
NumericRegistration radiate(814,radiation);
NumericRegistration pickup(815,coupling);
NumericRegistration scale(816,scaled);
NumericRegistration rigid(817,head);
NumericRegistration segment(818,line);
NumericRegistration circle(819,ring);
NumericRegistration cylinder(820,rod);
NumericRegistration thick(821,tread);
}  // namespace
}  // namespace pbr::graph
