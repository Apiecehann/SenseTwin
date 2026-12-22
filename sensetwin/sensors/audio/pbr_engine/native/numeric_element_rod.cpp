// Isotropic cylinder, parity-separated polynomial Ritz approximation.
#include "numeric_graph.hpp"
#include <Eigen/Eigenvalues>
#include <array>
#include <numeric>

namespace pbr::graph {
namespace {
using Triple = Eigen::Array3d;
using Group = std::vector<int>;

double moment(Triple power) {
    for (double x : power)
        if (std::fmod(x, 2)) return 0;
    power = power.max(0.);
    const double a = (power[1]+1)/2, b = (power[2]+1)/2;
    return std::tgamma(a)*std::tgamma(b) /
        (pi * std::tgamma(a+b+1) * (power[0]+1));
}

struct Term {
    Triple power, gradient;
    int axis;

    int parity() const {
        Triple counts = power + Eigen::Vector3d::Unit(axis).array();
        int code = 0;
        for (int i=0; i<3; ++i)
            code += int(std::fmod(counts[i], 2)) << i;
        return code;
    }
};

double shear_dot(const Term &a, const Term &b, Triple sum) {
    if (a.axis != b.axis) return 0.;
    double result = 0.;
    for (int k=0; k<3; ++k)
        result += a.gradient[k]*b.gradient[k] *
            moment(sum - 2*Eigen::Vector3d::Unit(k).array());
    return result;
}

double elastic(const Term &a, const Term &b, double nu) {
    Triple sum = a.power + b.power;
    Triple mixed = sum;
    mixed[a.axis]--;
    mixed[b.axis]--;
    const double m = moment(mixed);
    const double trace = a.gradient[a.axis]*b.gradient[b.axis]*m;
    const double shear = a.gradient[b.axis]*b.gradient[a.axis]*m +
        shear_dot(a, b, sum);
    return nu/((1+nu)*(1-2*nu))*trace + shear/(2*(1+nu));
}

struct Pencil {
    std::vector<Term> terms;
    std::array<Group, 8> groups;
    Vector waves;
    Matrix basis;

    Pencil(Input powers, Triple scale) {
        for (int i=0; i<3*powers.rows(); ++i) {
            Triple p = powers.row(i/3).transpose();
            terms.push_back({p, p/scale, i%3});
            groups[terms.back().parity()].push_back(i);
        }
    }

    void fill(const Group &g, Matrix &k, Matrix &m, double nu) {
        for (int i=0; i<k.rows(); ++i) {
            const auto &a = terms[g[i]];
            for (int j=0; j<=i; ++j) {
                const auto &b = terms[g[j]];
                k(i,j) = k(j,i) = elastic(a,b,nu);
                m(i,j) = m(j,i) = (a.axis == b.axis) *
                    moment(a.power + b.power);
            }
        }
    }

    bool block(const Group &g, double nu) {
        if (g.empty()) return true;
        Matrix k(g.size(),g.size()), m(g.size(),g.size());
        fill(g,k,m,nu);
        Eigen::GeneralizedSelfAdjointEigenSolver<Matrix> solver(k,m);
        if (solver.info()!=Eigen::Success) return false;
        waves(g) = solver.eigenvalues();
        basis(g,g) = solver.eigenvectors();
        return true;
    }

    bool solve(double nu) {
        waves.resize(terms.size());
        basis = Matrix::Zero(terms.size(),terms.size());
        for (const auto &g : groups)
            if (!block(g,nu)) return false;
        return true;
    }

    void publish(double *out) {
        int n = int(waves.size());
        Group order(n);
        std::iota(order.begin(),order.end(),0);
        std::stable_sort(order.begin(),order.end(),[&](int i,int j) {
            return waves[i]<waves[j];
        });
        order.erase(order.begin(),order.begin()+6);
        Result(out,n-6) = waves(order);
        Output(out+n-6,n,n-6) = basis(Eigen::all,order);
    }
};

bool power(double v) {
    return dimension(v) && v<=32;
}

int spectrum(Job j, double *out) {
    double n = j.n_input;
    if (!all_true({layout(j,4,0), n>6, j.n_input%3==0,
                   j.n_output==(n+1)*(n-6),
                   std::all_of(j.input,j.input+j.n_input,power)}))
        return -1;
    Pencil rod(Input(j.input,j.n_input/3,3),Values(j.params,3));
    if (!rod.solve(j.params[3])) return -2;
    rod.publish(out);
    return 0;
}

double monomial(Triple xyz, Triple powers) {
    double value = 1;
    for (int k=0; k<3; ++k)
        for (int n=0; n<powers[k]; ++n) value *= xyz[k];
    return value;
}

bool sampling_layout(Job j) {
    if (!layout(j,6,3)) return false;
    double a=j.params[0], b=j.params[1], c=j.params[2];
    if (!all_true({a>0, j.n_output==3*b*c,
                   j.n_input==3*(a+a*c+b)})) return false;
    return std::all_of(j.input,j.input+3*int(a),power);
}

void evaluate(Vector &row, Triple xyz, Input powers) {
    for (int k=0; k<row.size(); ++k)
        row[k] = monomial(xyz,powers.row(k).transpose());
}

int displacement(Job j, double *out) {
    if (!sampling_layout(j)) return -1;
    int n=int(j.params[0]), count=int(j.params[1]), modes=int(j.params[2]);
    Input powers(j.input,n,3), coeff(j.input+3*n,n,3*modes);
    Input points(coeff.data()+coeff.size(),count,3);
    Triple scale = Values(j.params+3,3);
    Vector row(n);
    for (int i=0; i<count; ++i) {
        Triple xyz = points.row(i).transpose().array()/scale;
        evaluate(row,xyz,powers);
        Output(out,count,3*modes).row(i) = row.transpose()*coeff;
    }
    return 0;
}

NumericRegistration ritz(800,spectrum);
NumericRegistration sample(801,displacement);
}  // namespace
}  // namespace pbr::graph
