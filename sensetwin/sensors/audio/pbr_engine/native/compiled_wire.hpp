// Fixed-end modal string blocks and reciprocal bridge coupling.
#pragma once
#include "compiled_layout.hpp"

namespace pbr::compiled {
inline Matrix basis(int spans, double mass) {
    Matrix result(spans-1, spans-1);
    const double step = std::acos(-1.)/spans;
    const double factor = std::sqrt(2/mass);
    for (int i = 1; i < spans; ++i)
        for (int j = 1; j < spans; ++j)
            result(i-1,j-1) = factor*std::sin(step*(i*j));
    return result;
}

struct Wire {
    int spans;
    double h, ea, tension, loss, bend;
    Matrix bridge, diff, cross;

    void pack(Sink &out) const {
        const double end = tension/h + bend;
        out.values({double(spans), h, ea, tension, loss});
        out.write(bridge);
        out.write(diff.transpose()/h);
        out.write(diff);
        out.write(cross);
        out.values({ea/h, end, end});
        out.write(-diff.bottomRows(1));
    }
};

struct Mechanics {
    const Shape &s;
    Matrix u, body, coupling;
    Vector mass, omega, local;
    std::vector<Wire> wires;
    int start, contact = 0;

    Mechanics(const Shape &shape, Source &in)
        : s(shape), u(Matrix::Identity(s.n,s.n)),
          body(Matrix::Zero(s.m,s.m)),
          coupling(Matrix::Zero(s.n-s.m,s.m)),
          mass(Vector::Ones(s.n)), omega(s.n), local(s.n-s.m),
          start(s.m) {
        omega.head(s.m) = in.vector(s.m);
        body.diagonal() = 2*in.vector(s.m);
        check(omega.head(s.m).minCoeff() >= 0);
        check(body.diagonal().minCoeff() >= 0);
        for (int i = 0; i < s.count; ++i) {
            if (i == s.picked) contact = start + 3*(s.node-1);
            append(in, s.spans[i]);
        }
    }

    void append(Source &in, int n) {
        const Vector p = in.vector(7);
        check(p.head(5).minCoeff() > 0);
        check(p.tail(2).minCoeff() >= 0);
        const double h = p[0]/n;
        const double bend = p[4]/(h*h*h);
        Wire w{n, h, p[3], p[2], p[6]*p[2]/h, bend,
               in.matrix(3,s.m), Matrix(n,n-1), Matrix(3,n-1)};
        check(w.bridge.cwiseAbs().maxCoeff() > 0);
        Matrix modes = basis(n, p[0]*p[1]);
        transform(modes);
        mass.segment(start,3*(n-1)).setConstant(h*p[1]);
        Matrix shape = Matrix::Zero(n+1,n-1);
        shape.middleRows(1,n-1) = modes;
        w.diff = shape.bottomRows(n) - shape.topRows(n);
        populate(w, p[5]);
        wires.emplace_back(std::move(w));
        start += 3*(n-1);
    }

    void transform(const Matrix &modes) {
        const int r = int(modes.rows());
        u.block(start,start,3*r,3*r).setZero();
        for (int i = 0; i < r; ++i)
            for (int a = 0; a < 3; ++a)
                u.block(start+3*i+a,start+a*r,1,r) = modes.row(i);
    }

    void populate(Wire &w, double decay) {
        const int r = w.spans-1;
        Matrix flex = w.diff.bottomRows(r) - w.diff.topRows(r);
        auto last = w.diff.bottomRows(1);
        w.cross.row(0) = (w.ea/w.h)*last;
        w.cross.row(1) = (w.tension/w.h)*last + w.bend*flex.bottomRows(1);
        w.cross.row(2) = w.cross.row(1);
        auto trace = w.bridge.bottomRows(2);
        body += w.loss*trace.transpose()*trace;
        Vector d = w.diff.colwise().squaredNorm().transpose();
        Vector b = flex.colwise().squaredNorm().transpose();
        omega.segment(start,r) = (w.ea/w.h*d).cwiseSqrt();
        local.segment(start-s.m,r).setConstant(2*decay);
        for (int a = 1; a <= 2; ++a) {
            int offset = start+a*r;
            omega.segment(offset,r) =
                (w.tension/w.h*d + w.bend*b).cwiseSqrt();
            local.segment(offset-s.m,r) = 2*decay + w.loss*d.array();
            coupling.middleRows(offset-s.m,r) =
                w.loss*last.transpose()*w.bridge.row(a);
        }
    }
};
}  // namespace pbr::compiled
