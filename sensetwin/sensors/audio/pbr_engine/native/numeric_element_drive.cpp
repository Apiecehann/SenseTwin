// Audible drive normalization and mass-normalized vector fields.
#include "numeric_graph.hpp"

namespace pbr::graph {
namespace {
double rolloff(double hz, double corner, int order) {
    return corner>0 ? 1/(1+std::pow(hz/corner,order)) : 1;
}

double block(const double *p, const double *mode) {
    double taper = mode[1] ? p[0] : 0.;
    return rolloff(mode[0],taper,4)*rolloff(mode[0],p[1],2);
}

double shell(const double *p, const double *mode) {
    if (mode[2]) return p[4];
    double coherence = std::pow(2/std::max(mode[4],2.),p[2]);
    return mode[3] ? coherence : coherence*p[3];
}

double weight(const double *p, const double *mode) {
    if (p[5]) return block(p,mode);
    if (p[6]) return shell(p,mode);
    return 1/std::max(mode[4],1.);
}

int weights(Job j, double *out) {
    if (!all_true({layout(j,8,0),5.*j.n_output==j.n_input}))
        return -1;
    double total=0;
    for (int i=0; i<j.n_output; ++i) {
        const double *mode=j.input+5*i;
        out[i] = weight(j.params,mode);
        total += out[i]*in_range(mode[0],tiny,j.params[7]);
    }
    Result(out,j.n_output) /= std::max(total,1.);
    return 0;
}

int transit(Job j, double *out) {
    if (!all_true({layout(j,3,0),j.n_input==0,j.n_output==1}))
        return -1;
    auto p=j.params;
    *out = p[0]/(2*p[1])/std::sqrt(2*(1+p[2]));
    return 0;
}

double panel_order(double legacy, double m, double n) {
    return legacy ? m*n : 1.;
}

int plate(Job j, double *out) {
    if (!all_true({layout(j,2,0),4.*j.n_output==j.n_input}))
        return -1;
    Input modes(j.input,j.n_output,4);
    for (int i=0; i<j.n_output; ++i) {
        double order = panel_order(j.params[0],modes(i,0),modes(i,1));
        out[i] = rolloff(modes(i,2),j.params[1],2)/(order*order);
    }
    Result result(out,j.n_output);
    result /= std::max(result.sum(),1.);
    return 0;
}

int cylinder(Job j, double *out) {
    if (!all_true({layout(j,4,0),j.n_output==3.*j.n_input+18}))
        return -1;
    double length=j.params[0], radius=j.params[1];
    double tilt=.25+std::pow(length/radius,2)/12;
    int n=j.n_input+6;
    Output result(out,3,n);
    result.setZero();
    result.row(0).tail(n-6) =
        Values(j.input,n-6).transpose()*std::pow(j.params[3],2);
    result.row(1) = result.row(0).cwiseSqrt()/(2*pi);
    result.row(2).setOnes();
    result.row(2).segment(3,3) << .5,tilt,tilt;
    result.row(2) *= j.params[2];
    return 0;
}

int sphere(Job j, double *out) {
    if (!all_true({layout(j,6,0),j.n_input==0,j.n_output==36}))
        return -1;
    auto p=j.params;
    double shear=p[0]/(2*(1+p[1]));
    double scale=5/(p[2]*p[3]*p[3]);
    Output result(out,3,12);
    result.setZero();
    result.row(0).segment(6,5).setConstant(scale*2*shear);
    result(0,11) = scale*3*p[4];
    result.row(1) = result.row(0).cwiseSqrt()/(2*pi);
    result.row(2).head(3).setConstant(p[5]);
    result.row(2).segment(3,3).setConstant(.4*p[5]);
    result.row(2).tail(6).setConstant(.2*p[5]);
    return 0;
}

bool surface_layout(Job j) {
    if (!layout(j,2,2)) return false;
    double a=j.params[0], b=j.params[1];
    return all_true({j.n_output==a*b,j.n_input==3*a*(b+1)});
}

int surface(Job j, double *out) {
    if (!surface_layout(j)) return -1;
    int n=int(j.params[0]), m=int(j.params[1]);
    Input normals(j.input,n,3);
    Output result(out,m,n);
    for (int i=0; i<n; ++i)
        result.col(i) = Input(j.input+3*(n+i*m),m,3) *
            normals.row(i).transpose();
    return 0;
}

int vector_map(Job j, double *out) {
    if (!all_true({layout(j,0,0),j.n_output%3==0,
                   j.n_input==4.*(j.n_output/3)+9})) return -1;
    int n=j.n_output/3;
    Input frame(j.input,3,3), field(j.input+9,n,3);
    Values masses(j.input+9+n*3,n);
    Output(out,n,3) = (field*frame).array().colwise() /
        masses.array().sqrt();
    return 0;
}

int offset(Job j, double *out) {
    if (!all_true({layout(j,0,0),j.n_input==15,j.n_output==3}))
        return -1;
    Result(out,3) = Values(j.input,3) +
        Input(j.input+3,3,3).transpose()*Values(j.input+12,3);
    return 0;
}

int elastic(Job j, double *out) {
    if (!layout(j,2,2)) return -1;
    double a=j.params[0], b=j.params[1];
    if (!all_true({j.n_output==3*b,j.n_input==9+a*(b+4)}))
        return -1;
    int n=int(a), m=int(b);
    Input rotation(j.input,3,3), rows(j.input+9,n,m);
    Values masses(j.input+9+n*m,n);
    Input change(masses.data()+n,n,3);
    Matrix projected = rows.transpose().array().rowwise() /
        masses.array().sqrt().transpose();
    Output(out,m,3) = projected*change*rotation.transpose();
    return 0;
}

NumericRegistration raw(822,weights);
NumericRegistration corner(823,transit);
NumericRegistration panel(824,plate);
NumericRegistration rod_modes(825,cylinder);
NumericRegistration ball_modes(826,sphere);
NumericRegistration normals(827,surface);
NumericRegistration traction(828,vector_map);
NumericRegistration point(829,offset);
NumericRegistration sample(830,elastic);
}  // namespace
}  // namespace pbr::graph
