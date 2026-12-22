// Kirchhoff inner products and static condensation of edge lifts.
#include "numeric_graph.hpp"
#include <Eigen/Eigenvalues>

namespace pbr::graph {
namespace {
template<class Sample>
double tail(int start, int i, int n, double sum, const Sample &sample) {
    for (; i < n; ++i) sum += sample(start+i);
    return sum;
}

// Keep the quadrature's balanced reduction independent of SIMD width.
template<class Sample>
double integral(int start, int size, const Sample &sample) {
    if (size > 128) {
        const int half = size/16*8;
        return integral(start, half, sample)
             + integral(start+half, size-half, sample);
    }
    double lane[8] = {};
    int i = 0;
    for (; i < size-size%8; ++i) lane[i%8] += sample(start+i);
    double result = ((lane[0]+lane[1])+(lane[2]+lane[3]))
                  + ((lane[4]+lane[5])+(lane[6]+lane[7]));
    return tail(start, i, size, result, sample);
}

struct Plate {
    const double *p;
    double area, total_mass, x4, y4, square;
    Values weights;
    Input fields;

    Plate(Job j, int n, int rows, int modes)
        : p(j.params), area(p[3]*p[4]), total_mass(p[5]*p[3]*p[4]),
          x4(std::pow(p[3],4.)), y4(std::pow(p[4],4.)),
          square(p[3]*p[3]*p[4]*p[4]),
          weights(j.input+modes,n), fields(j.input+modes+n,4*rows,n) {}

    double form(int i, int k) const {
        auto a = fields.middleRows(4*i,4);
        auto b = fields.middleRows(4*k,4);
        return area*integral(0, int(weights.size()), [&](int j) {
            double mixed = a(1,j)*b(2,j) + a(2,j)*b(1,j);
            double d = p[6]*a(1,j)*b(1,j)/x4 + p[7]*a(2,j)*b(2,j)/y4
                     + p[8]*mixed/square + 4*p[9]*a(3,j)*b(3,j)/square;
            return weights[j]*d;
        });
    }

    double mass(int i, int k) const {
        return total_mass*integral(0, int(weights.size()), [&](int j) {
            return weights[j]*fields(4*i,j)*fields(4*k,j);
        });
    }
};

bool valid(Job j) {
    if (!layout(j,10,3)) return false;
    double n=j.params[0], m=j.params[1], b=j.params[2];
    return all_true({n>0, b>0, j.n_input==m+n*(1+4*(m+b)),
                     j.n_output==2*b*(m+b)});
}

void interior(const Plate &plate, int m, int b, Job j, Matrix &load,
              Matrix &inertia, Output &correction) {
    for (int i=0; i<m; ++i) {
        double root = std::sqrt(j.input[i]);
        double diagonal = plate.form(i,i)/j.input[i];
        for (int k=0; k<b; ++k) {
            load(i,k) = plate.form(i,m+k)/root;
            inertia(i,k) = plate.mass(i,m+k)/root;
            correction(i,k) = -load(i,k)/diagonal;
        }
    }
}

void edge_pairs(const Plate &plate, int m, int b, Output &stiffness,
                Output &mass) {
    for (int i=0; i<b; ++i) {
        for (int k=0; k<b; ++k) {
            stiffness(i,k) = plate.form(m+i,m+k);
            mass(i,k) = plate.mass(m+i,m+k);
        }
    }
}

int condense(Job j, double *out) {
    if (!valid(j)) return -1;
    int n=int(j.params[0]), m=int(j.params[1]), b=int(j.params[2]);
    Plate plate(j,n,m+b,m);
    Output stiffness(out,b,b), mass(out+b*b,b,b);
    Output correction(out+2*b*b,m,b), coupling(out+2*b*b+m*b,m,b);
    Matrix load(m,b), inertia(m,b);
    interior(plate,m,b,j,load,inertia,correction);
    edge_pairs(plate,m,b,stiffness,mass);
    stiffness += load.transpose()*correction;
    mass += inertia.transpose()*correction;
    mass += correction.transpose()*inertia;
    mass += correction.transpose()*correction;
    coupling = correction + inertia;
    return 0;
}

bool pair_layout(Job j) {
    if (!layout(j,2,2)) return false;
    double m=j.params[0], b=j.params[1];
    return all_true({b>0,j.n_input==2*b*(m+b),j.n_output==j.n_input});
}

bool positive(const Eigen::SelfAdjointEigenSolver<Matrix> &solver) {
    return solver.info()==Eigen::Success &&
        solver.eigenvalues().minCoeff()>0;
}

int orthogonal(Job j, double *out) {
    if (!pair_layout(j)) return -1;
    int m=int(j.params[0]), b=int(j.params[1]);
    Input stiffness(j.input,b,b), mass(j.input+b*b,b,b);
    Eigen::SelfAdjointEigenSolver<Matrix> solver(mass);
    if (!positive(solver)) return -1;
    Output t(out+b*b,b,b);
    t = solver.eigenvectors() *
        solver.eigenvalues().cwiseSqrt().cwiseInverse().asDiagonal();
    Output(out,b,b) = t.transpose()*stiffness*t;
    Output(out+2*b*b,2*m,b) = Input(j.input+2*b*b,2*m,b)*t;
    return 0;
}

bool square(Job j, double blocks, double tail) {
    if (!layout(j,1,1)) return false;
    double n = j.params[0];
    double size = std::max(1.,blocks*n*n+tail*n);
    return all_true({n>0,j.n_input==n*n,j.n_output==size});
}

int minimum(Job j, double *out) {
    if (!square(j,0,0)) return -1;
    int n=int(j.params[0]);
    Eigen::SelfAdjointEigenSolver<Matrix> solver(
        Input(j.input,n,n),Eigen::EigenvaluesOnly);
    if (solver.info()!=Eigen::Success) return -2;
    *out = solver.eigenvalues().minCoeff();
    return 0;
}

int normalization(Job j, double *out) {
    if (!square(j,2,1)) return -1;
    int n=int(j.params[0]);
    Eigen::LLT<Matrix> solver(Input(j.input,n,n));
    if (solver.info()!=Eigen::Success) return -2;
    Output(out,n,n) = solver.matrixL();
    Output(out+n*n,n,n) = solver.matrixL().solve(Matrix::Identity(n,n));
    Result(out+2*n*n,n) =
        solver.solve(Matrix::Identity(n,n)).diagonal().cwiseInverse();
    return 0;
}

NumericRegistration edges(802,condense);
NumericRegistration frame(803,orthogonal);
NumericRegistration lowest(804,minimum);
NumericRegistration normalize(805,normalization);
}  // namespace
}  // namespace pbr::graph
