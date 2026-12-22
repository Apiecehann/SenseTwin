// Compile physical initial data into paired response models.
#include "compiled_wire.hpp"
#include <Eigen/Cholesky>

namespace pbr::compiled {
namespace {
constexpr double dt = 1./48000;

void damping(Sink &out, const Mechanics &w, double step) {
    const double factor = step/4;
    Matrix block = factor*w.body;
    Matrix cross = factor*w.coupling;
    Vector local = factor*w.local;
    Vector inv = (1 + local.array()).inverse();
    Matrix schur = block - cross.transpose()*inv.asDiagonal()*cross;
    schur.diagonal().array() += 1;
    Eigen::LLT<Matrix> solve(schur);
    check(solve.info() == Eigen::Success);
    out.write(block);
    out.write(cross);
    out.write(local);
    out.write(inv);
    out.write(solve.solve(Matrix::Identity(w.s.m,w.s.m)));
}

struct Initial {
    Vector q, v, nuts, tip, blade;
    Initial(const Mechanics &w, Source &in) {
        auto n = w.s.n;
        q = in.vector(n);
        nuts = in.vector(w.s.count);
        v = in.vector(n);
        tip = in.vector(3);
        blade = in.vector(6);
        check(blade.minCoeff() >= 0);
        check(blade.head(2).minCoeff() > 0);
        check(blade[3] > 0);
        check((q.segment(w.contact,3)-tip).norm() >= blade[0]);
        q = w.u.transpose()*w.mass.cwiseProduct(q);
        v = w.u.transpose()*w.mass.cwiseProduct(v);
    }
};

void model(Sink &out, const Mechanics &w, const Initial &x, double step) {
    out.values({double(w.s.n), double(w.s.m), step});
    Vector scale = w.omega;
    Vector shear(w.s.n), sine(w.s.n);
    for (int i = 0; i < w.s.n; ++i) {
        const double t = scale[i]*step/4;
        shear[i] = std::tan(t);
        sine[i] = std::sin(2*t);
        if (scale[i] == 0) {
            shear[i] = step/4;
            scale[i] = 1;
        }
    }
    out.write(shear);
    out.write(sine);
    out.write(scale);
    out.write(scale.cwiseProduct(x.q));
    out.write(x.v);
    damping(out, w, step);
    for (const auto &wire : w.wires) wire.pack(out);
}

struct Air {
    Matrix coupling, trace, impedance;
    Vector cosine, sine, weight, stiffness, denom, slope, drag;
    double resistance;

    Air(const Shape &s, Source &in) {
        Vector phase = (dt/2)*in.vector(s.cavity);
        check((phase.array() >= 0).all());
        cosine = phase.unaryExpr([](double x){ return std::cos(x); });
        sine = phase.unaryExpr([](double x){ return std::sin(x); });
        Vector gain = (phase.array() == 0).select(
            1., sine.array()/phase.array());
        Vector area = in.vector(s.ports);
        check((area.array() > 0).all());
        Matrix pressure = in.matrix(s.ports,s.cavity);
        Matrix wall = in.matrix(s.ports,s.m);
        coupling = gain.asDiagonal()*pressure.transpose()
            *area.asDiagonal()*wall;
        trace = in.matrix(1,s.m);
        exterior(s.poles, in);
        impedance = (dt/2)*coupling.transpose()*coupling
            + resistance*trace.transpose()*trace;
    }

    void exterior(int poles, Source &in) {
        double limit = dt*in.scalar();
        check(limit > 0 && limit <= 0.05);
        Vector omega = in.vector(poles);
        drag = in.vector(poles);
        weight = in.vector(poles);
        check((omega.array() >= 0).all());
        check((drag.array() >= 0).all());
        check((weight.array() >= 0).all());
        stiffness = (dt/2)*omega.array().square();
        denom = 1 + (dt/2)*(drag+stiffness).array();
        slope = (dt/2)/denom.array();
        resistance = slope.dot(weight);
    }

    void write(Sink &out) const {
        out.write(cosine);
        out.write(sine);
        out.write(coupling);
        out.write(trace);
        out.values({resistance});
        out.write(weight);
        out.write(stiffness);
        out.write(denom);
        out.write(slope);
        out.write(drag);
    }
};

void compile(Source args, Source in, Sink out) {
    Shape s(args);
    check(out.left >= s.n*s.n);
    Mechanics w(s, in);
    Initial initial(w, in);
    Air air(s, in);
    model(out, w, initial, dt);
    model(out, w, initial, dt/2);
    out.write(initial.nuts);
    out.write(initial.tip);
    out.write(in.vector(2*(s.cavity+s.poles)+1));
    out.write(w.u.middleRows(w.contact,3));
    out.write(air.impedance);
    out.write(initial.blade);
    air.write(out);
    out.write(w.u);
    out.write(w.mass);
    out.write(w.omega.head(s.m));
    for (const auto &wire : w.wires) {
        out.values({double(wire.spans),wire.h,wire.ea,wire.tension,
                    wire.bend});
        out.write(wire.bridge);
    }
    check(in.left == 0);
    check(out.left == 0);
}

void restore(Source args, Source in, Sink out) {
    int n = integer(args.scalar(), 1, 4096);
    int count = integer(args.scalar(), 1, 1365);
    check(args.left == 0);
    Matrix u = in.matrix(n,n);
    Vector scale = in.vector(n);
    check(scale.minCoeff() > 0);
    out.write(u*in.vector(n).cwiseQuotient(scale));
    Vector v = in.vector(n);
    out.write(in.vector(count));
    out.write(u*v);
    out.write(in.vector(in.left));
    check(out.left == 0);
}

template<void (*operation)(Source, Source, Sink)>
int run(const PbrNumericJob &job, double *out) {
    try {
        check(Eigen::Map<const Vector>(job.input, job.n_input).allFinite());
        operation({job.params,job.n_params}, {job.input,job.n_input},
                  {out,job.n_output});
        return 0;
    } catch (Invalid) {
        return -1;
    }
}

const NumericRegistration compiler{200, run<compile>};
const NumericRegistration coordinates{201, run<restore>};
}  // namespace
}  // namespace pbr::compiled
