// Kirchhoff mode, plate-edge lifts, and mass-normalized boundary blocks.
#include "numeric_graph.hpp"

namespace pbr::graph {
namespace {
struct Factor {
    double value, first, second;
};

Factor factor(double order, double x, bool held) {
    double k=pi*order;
    double s=std::sin(k*x), c=std::cos(k*x);
    if (!held) return {s,k*c,-k*k*s};
    double a=std::sin(pi*x), b=std::cos(pi*x);
    return {a*s,pi*b*s+k*a*c,
            -pi*pi*(1+order*order)*a*s+2*pi*pi*order*b*c};
}

Factor profile(double x, bool held) {
    if (!held) return {x,1,0};
    return {3*x*x-2*x*x*x,6*x-6*x*x,6-12*x};
}

Factor bump(double x, double length, double center, double radius) {
    double t=((x-.5)*length-center)/radius;
    if (std::abs(t)>=1) return {};
    double c=1-t*t;
    return {c*c*c,-6*t*c*c/radius*length,
            (-6+36*t*t-30*t*t*t*t)/(radius*radius)*length*length};
}

bool grid(Job j, int params, int dimensions) {
    return all_true({layout(j,params,dimensions),j.n_input%2==0,
                     j.n_output==2.*j.n_input});
}

void shape(Output &out, int i, Factor u, Factor v, double sign) {
    out.col(i) << u.value*v.value, u.second*v.value, u.value*v.second,
                  sign*u.first*v.first;
}

int mode(Job j, double *out) {
    if (!grid(j,3,0)) return -1;
    int n=j.n_input/2;
    Output result(out,4,n);
    bool held=j.params[2]!=0;
    for (int i=0; i<n; ++i)
        shape(result,i,factor(j.params[0],j.input[i],held),
              factor(j.params[1],j.input[n+i],held),1);
    return 0;
}

struct Edge {
    int axis;
    double side;
    Input points;
    Edge(Job j) : axis(int(j.params[0])), side(j.params[1]),
                  points(j.input,2,j.n_input/2) {}

    double normal(int i) const {
        double x=points(axis,i);
        return side<0 ? 1-x : x;
    }

    double tangent(int i) const { return points(1-axis,i); }

    void write(Output &out, int i, Factor normal, Factor tangent,
               double sign) const {
        if (axis==0) shape(out,i,normal,tangent,sign);
        else shape(out,i,tangent,normal,sign);
    }
};

Factor along(const double *p, double t) {
    if (p[5]>0) return bump(t,p[3],p[4],p[5]);
    return factor(1,t,p[2]!=0);
}

bool settlement_layout(Job j) {
    return grid(j,6,1) && j.params[0]<=1;
}

int settlement(Job j, double *out) {
    if (!settlement_layout(j)) return -1;
    Edge edge(j);
    Output result(out,4,j.n_input/2);
    for (int i=0; i<result.cols(); ++i)
        edge.write(result,i,profile(edge.normal(i),j.params[2]!=0),
                   along(j.params,edge.tangent(i)),edge.side);
    return 0;
}

Factor hermite(int channel, double x) {
    if (channel>=4) {
        double right=channel-4;
        double sign=2*right-1;
        return {1-right+sign*x,sign,0};
    }
    double flip=1-2*(channel%2);
    double s=.5+flip*(x-.5);
    if (channel<2)
        return {2*s*s*s-3*s*s+1,flip*(6*s*s-6*s),12*s-6};
    return {flip*(s*s*s-2*s*s+s),3*s*s-4*s+1,flip*(6*s-4)};
}

Factor across(int channel, double x, double a, double b) {
    Factor f = channel<4 ? profile(x,true) : Factor{1-x,-1,0};
    double v=x*x*(1-x)*(1-x), d=2*x-6*x*x+4*x*x*x;
    double c=2-12*x+12*x*x, affine=a+b*x;
    return {f.value+v*affine,f.first+d*affine+v*b,
            f.second+c*affine+2*d*b};
}

bool frame_layout(Job j) {
    if (!grid(j,7,1)) return false;
    return all_true({j.params[0]<=1,dimension(j.params[2]),j.params[2]<6});
}

int frame(Job j, double *out) {
    if (!frame_layout(j)) return -1;
    Edge edge(j);
    auto p=j.params;
    int channel=int(p[2]);
    Output result(out,4,j.n_input/2);
    for (int i=0; i<result.cols(); ++i) {
        Factor v=across(channel,edge.normal(i),p[5],p[6]);
        Factor u=hermite(channel,.5+p[3]*(edge.tangent(i)-.5));
        edge.write(result,i,v,u,p[3]);
    }
    result *= p[4];
    return 0;
}

double coordinate(double x, double length) {
    return std::clamp(.5+x/length,0.,1.);
}

bool trace_layout(Job j) {
    if (!layout(j,8,3)) return false;
    double n=j.params[0], m=j.params[1];
    return all_true({j.params[2]<=1,j.n_input==3*n+4*m,
                     j.n_output==3*n*m});
}

void trace_values(Input points, Input modes, Output rows,
                  const double *p, int axis) {
    int n=int(points.rows()), m=int(modes.rows());
    for (int i=0; i<m; ++i) {
        double scale=std::sqrt(modes(i,3));
        for (int k=0; k<n; ++k) {
            Factor u=factor(modes(i,0),coordinate(points(k,0),p[3]),p[5]);
            Factor v=factor(modes(i,1),coordinate(points(k,1),p[4]),p[5]);
            double d[2]={u.first*v.value,u.value*v.first};
            rows(i,3*k) = u.value*v.value/scale;
            rows(i,3*k+1) = p[6]*d[1-axis]/p[4-axis]/scale;
            rows(i,3*k+2) = p[7]*d[axis]/p[3+axis]/scale;
        }
    }
}

int trace(Job j, double *out) {
    if (!trace_layout(j)) return -1;
    auto p=j.params;
    int n=int(p[0]), m=int(p[1]), axis=int(p[2]);
    Input points(j.input,n,3), modes(j.input+3*n,m,4);
    Output rows(out,m,3*n);
    trace_values(points,modes,rows,p,axis);
    return 0;
}

bool valid_blocks(Job j) {
    if (!layout(j,3,3)) return false;
    double n=j.params[0], b=j.params[1], m=j.params[2];
    return all_true({n>=m,b>0,j.n_input==2*(n*n+b*b)+m*b,
                     j.n_output==2*(n+b)*(n+b)+b});
}

int append(Job j, double *out) {
    if (!valid_blocks(j)) return -1;
    int n=int(j.params[0]), b=int(j.params[1]), m=int(j.params[2]);
    Input mass(j.input+2*n*n,b,b), stiffness(mass.data()+b*b,b,b);
    Input coupling(stiffness.data()+b*b,m,b);
    Result scale(out,b);
    scale = mass.diagonal().cwiseSqrt();
    Matrix pair=scale*scale.transpose();
    Output M(out+b,n+b,n+b), K(out+b+(n+b)*(n+b),n+b,n+b);
    M.setZero();
    K.setZero();
    M.topLeftCorner(n,n) = Input(j.input,n,n);
    K.topLeftCorner(n,n) = Input(j.input+n*n,n,n);
    M.bottomRightCorner(b,b) = mass.cwiseQuotient(pair);
    K.bottomRightCorner(b,b) = stiffness.cwiseQuotient(pair);
    M.block(n-m,n,m,b) = coupling.array().rowwise()/scale.transpose().array();
    M.block(n,n-m,b,m) = M.block(n-m,n,m,b).transpose();
    return 0;
}

int rigidities(Job j, double *out) {
    if (!all_true({layout(j,5,0),j.n_input==0,j.n_output==4}))
        return -1;
    auto p=j.params;
    double plate=p[0]*std::pow(p[1],3);
    out[0] = plate/(12*(1-p[2]*p[2]*p[3]));
    out[1] = p[3]*out[0];
    out[2] = p[2]*out[1];
    out[3] = plate*p[4]/12;
    return 0;
}

NumericRegistration field(831,mode);
NumericRegistration lift(832,settlement);
NumericRegistration rail(833,frame);
NumericRegistration trace_rows(834,trace);
NumericRegistration blocks(835,append);
NumericRegistration bending(836,rigidities);
}  // namespace
}  // namespace pbr::graph
