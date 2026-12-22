// Implicit midpoint update for exterior poles and coupled robot motion.
#include "numeric_physical.hpp"
#include <Eigen/LU>
#include <array>

namespace pbr::physical {
namespace {
using Vec = Eigen::Map<Vector>;
using Read = Eigen::Map<const Vector>;

struct Air {
    int k, p;
    Read w, d, area;
    Input b;
    RowMatrix x, v, free;
    double radiation;
    Vector stiffness, denom, slope;
    Matrix jac;

    Air(Job j, double dt) :
        k(int(j.params[0])), p(int(j.params[1])),
        w(j.input, k), d(j.input + k, k), area(j.input + 2*k, p),
        b(area.data() + p, k, p*p),
        x(Input(b.data() + b.size(), k, p)),
        v(Input(b.data() + b.size() + k*p, k, p)),
        radiation(b.data()[b.size() + 2*k*p]),
        stiffness(w.array().square()),
        denom(1. + dt/2*(d.array() + dt/2*stiffness.array())),
        slope((dt/2)/denom.array()), jac(Matrix::Zero(p, p)) {
        for (int i = 0; i < k; ++i) jac += slope[i]*pole(i);
    }

    Input pole(int i) const { return Input(b.row(i).data(), p, p); }

    Vector force(const RowMatrix &speed) const {
        Vector f = Vector::Zero(p);
        for (int i = 0; i < k; ++i)
            f.noalias() += pole(i)*speed.row(i).transpose();
        return f;
    }

    double work(const RowMatrix &a, int i) const {
        return a.row(i).dot(pole(i)*a.row(i).transpose());
    }

    double stored() const {
        double sum = 0;
        for (int i = 0; i < k; ++i)
            sum += stiffness[i]*work(x, i) + work(v, i);
        return sum/2;
    }

    void prepare(double dt) {
        free = v - (dt/2*stiffness).asDiagonal()*x;
        free.array().colwise() /= denom.array();
    }

    void advance(double dt, const Vector &u) {
        free.noalias() += slope*u.transpose();
        x += dt*free;
        v = 2*free - v;
        double loss = 0;
        for (int i = 0; i < k; ++i) loss += d[i]*work(free, i);
        radiation += dt*loss;
    }

    void publish(double *out) const {
        Output(out, k, p) = x;
        Output(out + k*p, k, p) = v;
        out[2*k*p] = radiation;
    }
};

double state(double k, double p) { return 2*k*p + 1; }
double size(double k, double p) {
    return 2*k + p + k*p*p + state(k, p);
}

bool layout(Job j) {
    if (!valid(j, 3, 2)) return false;
    const double k = j.params[0], p = j.params[1];
    return all_true({
        j.n_input == size(k, p) + p,
        j.n_output == 1 + p + p*p + p + state(k, p),
        j.params[2] >= 0
    });
}

int radiation(Job j, double *out) {
    if (!layout(j)) return -1;
    double dt = j.params[2];
    Air a(j, dt);
    int p = a.p;
    *out++ = a.stored();
    a.prepare(dt);
    Vec(out, p) = a.force(a.free);
    Output(out + p, p, p) = a.jac;
    out += p + p*p;
    a.advance(dt, Read(j.input + j.n_input - p, p));
    Vec(out, p) = a.force(a.free).array()/a.area.array();
    a.publish(out + p);
    return 0;
}

struct Chain {
    Air air;
    double dt;
    int n;
    Input mass, spring, damping, trace;
    Vector q, v;
    Matrix inertia;
    Eigen::PartialPivLU<Matrix> lu;

    Chain(Job j, const double *data) :
        air(j, j.params[4]), dt(j.params[4]), n(int(j.params[2])),
        mass(data, n, n), spring(data + n*n, n, n),
        damping(data + 2*n*n, n, n), trace(data + 3*n*n, air.p, n),
        q(Read(trace.data() + trace.size(), n)),
        v(Read(trace.data() + trace.size() + n, n)),
        inertia(2*mass/dt),
        lu(inertia + damping + dt/2*spring + trace.transpose()*air.jac*trace)
        {}

    double stored() const {
        return (q.dot(spring*q) + v.dot(mass*v))/2 + air.stored();
    }

    void step(Read load, double *out) {
        air.prepare(dt);
        Vector bias = air.force(air.free);
        Vector rhs = inertia*v - spring*q + load - trace.transpose()*bias;
        Vector speed = lu.solve(rhs);
        Vector surface = trace*speed;
        Vec(out, n) = speed;
        Vec(out + n, air.p) = surface;
        out += n + air.p;
        double opening = air.radiation;
        out[0] = (dt*speed).dot(damping*speed);
        out[2] = stored();
        q += dt*speed;
        v = 2*speed - v;
        air.advance(dt, surface);
        out[1] = air.radiation - opening;
        out[3] = stored();
    }
};

bool chain_layout(Job j) {
    if (!valid(j, 5, 4)) return false;
    auto [k, p, n, t] = std::array<double, 4>{
        j.params[0], j.params[1], j.params[2], j.params[3]};
    return all_true({
        j.params[4] > 0,
        j.n_input == size(k, p) + 3*n*n + p*n + 2*n + t*n,
        j.n_output == t*(n + p + 4) + 2*n + state(k, p)
    });
}

int robot(Job j, double *out) {
    if (!chain_layout(j)) return -1;
    int count = int(j.params[3]);
    Chain c(j, j.input + int(size(j.params[0], j.params[1])));
    auto loads = j.input + j.n_input - count*c.n;
    for (int i = 0; i < count; ++i) {
        c.step(Read(loads + i*c.n, c.n), out);
        out += c.n + c.air.p + 4;
    }
    Vec(out, c.n) = c.q;
    Vec(out + c.n, c.n) = c.v;
    c.air.publish(out + 2*c.n);
    return 0;
}

NumericRegistration exterior(952, radiation);
NumericRegistration motion(953, robot);
}  // namespace
}  // namespace pbr::physical
