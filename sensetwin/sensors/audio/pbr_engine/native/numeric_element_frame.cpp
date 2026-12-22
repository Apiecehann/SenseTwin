// Rectangular beam section, cage assembly and rigid displacement fields.
#include "numeric_graph.hpp"
#include <Eigen/Geometry>

namespace pbr::graph {
namespace {
using V3 = Eigen::Vector3d;
using M3 = Eigen::Matrix3d;
using Member = Eigen::Matrix<double,12,12>;

double torsion(double width, double height) {
    double a = std::max(width,height), b = std::min(width,height);
    double terms = 0;
    for (double k=1; k<128; k+=2)
        terms += std::tanh(k*pi*b/(2*a))/std::pow(k,5);
    return a*std::pow(b,3)*(1-192/std::pow(pi,5)*terms)/3;
}

struct Section {
    double area, iy, iz, polar, shear, young, density, scale;
    explicit Section(const double *p) {
        double w=p[0], h=p[1];
        area = w*h;
        iy = w*std::pow(h,3)/12;
        iz = h*std::pow(w,3)/12;
        polar = torsion(w,h);
        young = p[2];
        shear = young/(2*(1+p[3]));
        density = p[4];
        scale = p[5];
    }
};

struct Rail {
    Member m=Member::Zero(), k=Member::Zero();

    void pair(int i, double axial, double inertia) {
        Eigen::Vector2i dofs(i,i+6);
        k(dofs,dofs) = axial*Eigen::Matrix2d{{1,-1},{-1,1}};
        m(dofs,dofs) = inertia/6*Eigen::Matrix2d{{2,1},{1,2}};
    }

    void bend(Eigen::Vector4i dofs, double l, double mass,
              double stiffness, double s) {
        double q = l*l;
        Eigen::Matrix4d local, inertia;
        local << 12, 6*l, -12, 6*l,
                 6*l, 4*q, -6*l, 2*q,
                 -12, -6*l, 12, -6*l,
                 6*l, 2*q, -6*l, 4*q;
        inertia << 156,22*l,54,-13*l,
                   22*l,4*q,13*l,-3*q,
                   54,13*l,156,-22*l,
                   -13*l,-3*q,-22*l,4*q;
        Eigen::Vector4d signs(1,s,1,s);
        Eigen::Matrix4d direction = signs*signs.transpose();
        k(dofs,dofs) = (stiffness*local/std::pow(l,3))
            .cwiseProduct(direction);
        m(dofs,dofs) = (mass*inertia/420).cwiseProduct(direction);
    }

    Rail(const Section &a, double l) {
        double mass = a.density*a.area*l;
        pair(0,a.young*a.area/l,mass);
        pair(3,a.shear*a.polar/l,a.density*a.polar*l);
        bend({1,5,7,11},l,mass,a.young*a.iz,1);
        bend({2,4,8,10},l,mass,a.young*a.iy,-1);
        Eigen::Matrix<double,12,1> scale;
        for (int i=0; i<12; ++i)
            scale[i] = i%6>=3 ? 1/a.scale : 1;
        m = m.cwiseProduct(scale*scale.transpose());
        k = k.cwiseProduct(scale*scale.transpose());
    }
};

bool fixed(Job j, int params, int output) {
    return all_true({layout(j,params,0),j.n_input==0,j.n_output==output});
}

int section(Job j, double *out) {
    if (!fixed(j,6,5)) return -1;
    Section a(j.params);
    Result(out,5) << a.area,a.iy,a.iz,a.polar,a.shear;
    return 0;
}

int member(Job j, double *out) {
    if (!fixed(j,7,288)) return -1;
    Rail rail(Section(j.params),j.params[6]);
    Output(out,12,12) = rail.m;
    Output(out+144,12,12) = rail.k;
    return 0;
}

struct Beam {
    Eigen::Matrix<int,12,1> dofs;
    Member rotation=Member::Zero();
    double length;

    explicit Beam(const double *p) : length(p[2]) {
        for (int i=0; i<12; ++i)
            dofs[i] = 6*int(p[i/6])+i%6;
        for (int i=0; i<12; i+=3)
            rotation.block<3,3>(i,i) = Input(p+3,3,3).transpose();
    }
};

bool endpoints(const double *p) {
    return all_true({dimension(p[0]),dimension(p[1]),p[0]<8,p[1]<8});
}

bool cage_layout(Job j) {
    bool valid = all_true({layout(j,6,0),j.n_input==144,
                           j.n_output==4608});
    if (!valid) return false;
    for (int i=0; i<144; i+=12)
        valid &= endpoints(j.input+i);
    return valid;
}

int assemble(Job j, double *out) {
    if (!cage_layout(j)) return -1;
    Section a(j.params);
    Output m(out,48,48), k(out+2304,48,48);
    m.setZero();
    k.setZero();
    for (int i=0; i<144; i+=12) {
        Beam b(j.input+i);
        Rail rail(a,b.length);
        auto &r = b.rotation;
        m(b.dofs,b.dofs) += r*rail.m*r.transpose();
        k(b.dofs,b.dofs) += r*rail.k*r.transpose();
    }
    return 0;
}

struct Interpolation {
    double s, h, t, dh, dt;
    explicit Interpolation(double x) : s(x) {
        h = 2*x*x*x-3*x*x+1;
        t = x*x*x-2*x*x+x;
        dh = 6*x*x-6*x;
        dt = 3*x*x-4*x+1;
    }

    void fill(Output &map, int col, V3 normal, double sign, double edge,
              double l, double scale) const {
        map(0,col) = normal[0]*(1-s);
        map(6,col) = normal[0]*s;
        map(3,col+2) = edge*(1-s)/scale;
        map(9,col+2) = edge*s/scale;
        for (int i=1; i<=2; ++i) {
            double a = normal[i], r = (i==1 ? a : -a)/scale;
            map(i,col) = a*h;
            map(6+i,col) = a*(1-h);
            map(6-i,col) = r*t*l;
            map(12-i,col) = r*(s*s*s-s*s)*l;
            map(i,col+1) = sign*a*dh/l;
            map(6+i,col+1) = -sign*a*dh/l;
            map(6-i,col+1) = sign*r*dt;
            map(12-i,col+1) = sign*r*(3*s*s-2*s);
        }
    }
};

bool valid_trace(Job j) {
    if (!layout(j,2,1)) return false;
    if (!all_true({j.n_input==21,j.n_output==144*j.params[0]}))
        return false;
    return endpoints(j.input);
}

double orientation(V3 direction, V3 tangent) {
    return direction.dot(tangent)>=0 ? 1 : -1;
}

double position_at(double sign, double x) {
    return sign>0 ? x : 1-x;
}

int trace(Job j, double *out) {
    if (!valid_trace(j)) return -1;
    Beam b(j.input);
    int n=int(j.params[0]);
    V3 tangent = b.rotation.col(0).head<3>();
    V3 normal = Values(j.input+12,3);
    V3 position = Values(j.input+15,3);
    V3 direction = Values(j.input+18,3);
    V3 outward = position-position.dot(tangent)*tangent
                 - position.dot(normal)*normal;
    double edge = outward.normalized().dot(normal.cross(tangent));
    double sign = orientation(direction,tangent);
    V3 axis = b.rotation.topLeftCorner<3,3>().transpose()*normal;
    RowMatrix local(12,3*n);
    Output map(local.data(),12,3*n);
    map.setZero();
    for (int i=0; i<n; ++i) {
        double s = (i+.5)/n;
        Interpolation h(position_at(sign,s));
        h.fill(map,3*i,axis,sign,edge,b.length,j.params[1]);
    }
    Output result(out,48,3*n);
    result.setZero();
    result(b.dofs,Eigen::all) = b.rotation*local;
    return 0;
}

using Field = Eigen::Matrix<double,3,6>;
Field rigid(V3 position, double scale, bool integral=false) {
    double x=position.x(), y=position.y(), z=position.z();
    auto neg = [integral](double v) { return integral ? 0.-v : -v; };
    M3 skew;
    skew << 0,neg(z),y,z,0,neg(x),neg(y),x,0;
    Field field;
    field << M3::Identity(), -skew/scale;
    return field;
}

int fields(Job j, double *out) {
    if (!all_true({layout(j,2,0),j.n_input%3==0,
                   j.n_output==6.*j.n_input})) return -1;
    for (int i=0; i<j.n_input; i+=3)
        Output(out+i*6,3,6) = rigid(Values(j.input+i,3),j.params[0],
                                    j.params[1]!=0);
    return 0;
}

int rigid_mass(Job j, double *out) {
    if (!all_true({layout(j,3,0),j.n_input==84,j.n_output==36}))
        return -1;
    Output mass(out,6,6);
    mass.setZero();
    for (int i=0; i<84; i+=7) {
        V3 a=Values(j.input+i,3), b=Values(j.input+i+3,3);
        double l=j.input[i+6];
        for (double t : {-1.,1.}) {
            V3 p = (a+b)/2+t/std::sqrt(3.)*l/2*(b-a)/l;
            Field f = rigid(p,j.params[0]);
            mass += j.params[1]*j.params[2]*(l/2*f.transpose()*f);
        }
    }
    return 0;
}

NumericRegistration properties(806,section);
NumericRegistration rail(807,member);
NumericRegistration cage(808,assemble);
NumericRegistration port(809,trace);
NumericRegistration field(810,fields);
NumericRegistration rigid_cage(811,rigid_mass);
}  // namespace
}  // namespace pbr::graph
