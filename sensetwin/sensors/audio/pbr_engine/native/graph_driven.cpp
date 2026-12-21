// Trusted FP64 diagnostic. One load solve per audio interval.
#define PBR_ABI extern "C"
#include "string_air.hpp"
#include "graph_kernel.hpp"

namespace graph {
using namespace pbr::strings;
using Data = Array<double>;

Vec point(const double *x) { return {x[0], x[1], x[2]}; }

double effort(const Wire<double>& w) {
    const auto& s = w.strain;
    double y = s[w.n], z = s[2*w.n];
    return w.tension + w.ea*(s[0] + (y*y + z*z)/2);
}

// Derivative of -dt^2 |F|^2 / 48 with respect to take-up.
double correction(const Wire<double>& w) {
    const auto& s = w.strain;
    const auto& d = w.direction;
    return w.ea*(d[0] + s[w.n]*d[w.n] + s[2*w.n]*d[2*w.n]);
}

struct Driven : Kernel<double, double> {
    int count, parts;
    double *nut;
    Data travel, external, start, initial, bias, body;
    const double *node, *z;
    Blade pick;
    Vec tip, from, target;
    Contact contact;

    Driven(const double *model, double *state, int strings, int steps,
           Cursor<const double>& in)
        : Kernel({model}, strings, state), count(strings), parts(steps),
          nut(state), travel(count), external(n), start(n), initial(n),
          bias(m), body(m), node(in.take(3*n)), z(in.take(m*m)),
          pick(read(in.take(6))), tip(point(nut+count)) {}

    static Blade read(const double *p) {
        return {p[0], p[1], p[2], p[3], p[4], p[5]};
    }

    Vec picked() const {
        Vec value;
        for (int i = 0; i < 3; ++i)
            value[i] = graph::dot(node+i*n, position.data(), n);
        return value;
    }

    void loads() {
        std::fill_n(external.data(), n, 0.);
        for (int i = 0; i < m; ++i)
            external[i] = bias[i] - graph::dot(z+i*m, body.data(), m);
        for (int a = 0; a < 3; ++a)
            add(external.data(), contact.force[a], node+a*n, n);
    }

    void stage(const double *end, double t) {
        for (int i = 0; i < count; ++i)
            travel[i] = nut[i] + t*(end[i] - nut[i]);
        evaluate(travel.data());
        add(force.data(), 1., external.data(), n);
    }

    void accumulate(double *out, double weight, double factor) {
        for (const auto& w : wires)
            *out++ += weight*(effort(w) + factor*correction(w))/parts;
    }

    void decay() {
        heat += damping.apply(v.data());
        heat += damping.apply(v.data());
    }

    void integrate(const double *end, double *out) {
        stage(end, 0.);
        for (int j = 0; j < parts; ++j) {
            decay();
            accumulate(out, 1./6, 0.);
            add(v.data(), dt/6, force.data(), n);
            harmonic();
            stage(end, (j+0.5)/parts);
            middle();
            accumulate(out, 2./3, dt*dt/24);
            harmonic();
            stage(end, (j+1.)/parts);
            add(v.data(), dt/6, force.data(), n);
            accumulate(out, 1./6, 0.);
            decay();
        }
    }

    double update() {
        auto next = pick.resolve(from, picked() - target);
        double error = norm(next.force - contact.force);
        contact = next;
        for (int i = 0; i < m; ++i) {
            double u = (position[i] - start[i]/scale[i])/pbr::strings::dt;
            error = std::max(error, std::abs(u - body[i]));
            body[i] = u;
        }
        return error;
    }

    void solve(const double *input, double *out) {
        start = q;
        initial = v;
        from = picked() - tip;
        target = point(input+count);
        for (int i = 0; i < 40; ++i) {
            loads();
            heat = 0;
            q = start;
            v = initial;
            std::fill_n(out, count, 0.);
            integrate(input, out);
            if (update() < 1e-12) return;
        }
        throw Invalid{};
    }

    void step(const double *input, double *out, Air& air) {
        std::fill_n(bias.data(), m, 0.);
        air.reaction(bias.data());
        contact = {};
        std::fill_n(body.data(), m, 0.);
        solve(input, out+3);
        std::copy_n(contact.force.data(), 3, out);
        std::copy_n(body.data(), m, out+3+count);
        auto audit = out+3+count+m;
        audit[0] = pbr::strings::dot(contact.force, target-tip);
        audit[1] = 0.;
        for (int i = 0; i < count; ++i)
            audit[1] += out[3+i]*(input[i] - nut[i]);
        audit[2] = heat + contact.heat;
        audit[3] = contact.slip;
        air.advance(body.data(), audit+4);
        std::copy_n(input, count+3, nut);
        tip = target;
    }
};
}  // namespace graph

#ifdef _WIN32
#define GRAPH_EXPORT __declspec(dllexport)
#else
#define GRAPH_EXPORT
#endif

extern "C" GRAPH_EXPORT int graph_drive(
    double *model, double *state, const double *params,
    const double *inputs, double *rows, int count, int parts,
    int cavity, int poles, int samples) {
    using namespace pbr::strings;
    int i = 0;
    try {
        Cursor<const double> in{params};
        Cursor<double> storage{state+count+3};
        graph::Driven kernel(model, state, count, parts, in);
        PbrStringsJob job{};
        job.modes = kernel.m;
        job.air = cavity;
        job.poles = poles;
        Air air(job, in, storage);
        for (; i < samples; ++i) {
            kernel.step(inputs, rows, air);
            inputs += count+3;
            rows += count+10+kernel.m;
        }
        auto q = model+3+3*kernel.n;
        std::copy_n(kernel.q.data(), kernel.n, q);
        std::copy_n(kernel.v.data(), kernel.n, q+kernel.n);
        return 0;
    } catch (...) {
        return i+1;
    }
}
