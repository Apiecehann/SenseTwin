// Fixed-step bridge and discrete-gradient string integrator.
#include "string_air.hpp"
#include "string_matrix.hpp"

namespace pbr::strings {

Vec xyz(const double *x) { return {x[0], x[1], x[2]}; }

double stretch(Vec slope) {
    return (slope[1]*slope[1] + slope[2]*slope[2]) / 2;
}

Blade blade(const double *p) {
    return {p[0], p[1], p[2], p[3], p[4], p[5]};
}

struct Wires {
    const double *preload;
    double tension[max_spans], ea[max_spans], h[max_spans];

    Wires(const PbrStringsJob &d, Cursor<const double> &in)
        : preload(in.take(d.strings)) {
        if (d.strings == 1) {
            std::fill_n(tension, d.spans, *preload);
            std::fill_n(ea, d.spans, *in.take(1));
            std::fill_n(h, d.spans, *in.take(1));
            return;
        }
        std::copy_n(in.take(d.spans), d.spans, tension);
        std::copy_n(in.take(d.spans), d.spans, ea);
        std::copy_n(in.take(d.spans), d.spans, h);
    }
};

struct Solver {
    int m, n, spans, node, count, size;
    Blade pick;
    Wires wires;
    Rows stiffness, gradient, resistance;
    Factor factor;
    const double *drag, *inertia;
    double *q, *v, *tip;
    Air air;
    double rhs[width], speed[width], next[width], stress[width];
    Vec old[max_spans];
    Contact contact;

    Solver(const PbrStringsJob &d, Cursor<const double> &in,
           Cursor<double> &state)
        : m(d.modes), n(m + 3 * (d.spans - d.strings)), spans(d.spans),
          node(m + 3 * (d.node - 1)), count(d.strings),
          size(n + count), pick(blade(in.take(6))), wires(d, in),
          stiffness(in.take(size*size), size, size),
          gradient(in.take(3*spans*size), 3*spans, size),
          resistance(in.take(n*n), n, n),
          factor(in.take(n*n + n), n, m),
          drag(in.take(n)), inertia(in.take(n)),
          q(state.take(size)), v(state.take(n)), tip(state.take(3)),
          air(d, in, state) {}

    Vec slope(int i, const double *x) const {
        return {gradient.product(3*i, x), gradient.product(3*i+1, x),
                gradient.product(3*i+2, x)};
    }

    void prepare(const double *nut) {
        for (int i = 0; i < spans; ++i) old[i] = slope(i, q);
        std::copy_n(q, n, next);
        for (int i = 0; i < count; ++i)
            next[n+i] = (nut[i] + q[n+i]) / 2;
        predict();
        std::copy_n(nut, count, next + n);
    }

    void predict() {
        for (int i = 0; i < n; ++i)
            rhs[i] = inertia[i] * v[i] - stiffness.product(i, next);
        air.reaction(rhs);
        std::copy_n(rhs, n, speed);
        factor.solve(speed);
    }

    void correct(int i) {
        const Vec end = slope(i, next);
        const Vec mid = 0.5 * (old[i] + end);
        const double extra = (stretch(old[i]) + stretch(end)) / 2;
        const double strain = mid[0] + extra;
        const double scale = wires.ea[i] * wires.h[i];
        gradient.add(3*i, scale * extra, stress);
        gradient.add(3*i+1, scale * (mid[1] * strain), stress);
        gradient.add(3*i+2, scale * (mid[2] * strain), stress);
    }

    void trial(Vec target, double *updated) {
        for (int i = 0; i < n; ++i) next[i] = q[i] + dt * speed[i];
        std::fill_n(stress, size, 0.);
        for (int i = 0; i < spans; ++i) correct(i);
        contact = pick.resolve(xyz(q + node) - xyz(tip),
                               xyz(next + node) - target);
        std::copy_n(rhs, n, updated);
        apply_force(updated);
        factor.solve(updated);
    }

    void apply_force(double *updated) const {
        for (int i = 0; i < 3; ++i) updated[node+i] += contact.force[i];
        for (int i = 0; i < n; ++i) updated[i] -= stress[i];
    }

    double change(const double *updated) const {
        if (!finite_array(updated, n)) throw Invalid{};
        double error = 0;
        for (int i = 0; i < n; ++i)
            error = std::max(error, std::abs(updated[i] - speed[i]));
        return error;
    }

    void solve(Vec target) {
        double updated[width];
        for (int iteration = 0; iteration < 40; ++iteration) {
            trial(target, updated);
            if (change(updated) < 1e-12) return;
            std::copy_n(updated, n, speed);
        }
        throw Invalid{};
    }

    void tension() const {
        for (int i = 0; i < spans; ++i) {
            const Vec end = slope(i, next);
            const double strain = end[0] + stretch(end);
            if (!(wires.tension[i] + wires.ea[i] * strain > 0))
                throw Invalid{};
        }
    }

    double tuning(double *forces) const {
        double mid[width];
        for (int i = 0; i < size; ++i) mid[i] = (q[i] + next[i]) / 2;
        double work = 0;
        for (int j = 0; j < count; ++j) {
            const int i = n + j;
            forces[j] = stiffness.product(i, mid)
                      + (wires.preload[j] + stress[i]);
            work += forces[j] * (next[i] - q[i]);
        }
        return work;
    }

    double damping() const {
        double loss = 0, lateral = 0;
        for (int i = 0; i < n; ++i) {
            loss += dt * drag[i] * (speed[i] * speed[i]);
            lateral += dt * speed[i] * resistance.product(i, speed);
        }
        return loss + lateral + contact.heat;
    }

    void step(const double *input, double *out) {
        const Vec target = xyz(input + count);
        prepare(input);
        solve(target);
        tension();
        std::copy_n(contact.force.data(), 3, out);
        auto body = out + 3 + count;
        std::copy_n(speed, m, body);
        auto audit = body + m;
        audit[0] = dot(contact.force, target - xyz(tip));
        audit[1] = tuning(out + 3);
        audit[2] = damping();
        audit[3] = contact.slip;
        air.advance(speed, audit + 4);
        std::copy_n(next, size, q);
        std::copy_n(input + count, 3, tip);
        for (int i = 0; i < n; ++i) v[i] = 2 * speed[i] - v[i];
    }
};

static_assert(sizeof(Solver) + 4096 <= string_scratch);

int result_status(const double *out, int size) {
    return finite_array(out, size) ? 0 : -2;
}

int run(const PbrStringsJob &d, double *out) {
    if (!finite_array(d.input, d.inputs)) return -2;
    Cursor<const double> in{d.input};
    Cursor<double> state{out};
    Solver solver(d, in, state);
    const auto size = state.next - out;
    std::copy_n(in.take(static_cast<int>(size)), size, out);
    for (int i = 0; i < d.samples; ++i)
        solver.step(in.take(3 + d.strings),
                    state.take(10 + d.strings + d.modes));
    return result_status(out, d.outputs);
}

}  // namespace pbr::strings

namespace pbr {

int execute_string(const PbrJob &job, double *const *out, size_t) {
    const auto d = strings_job(job);
    if (string_probe(d)) return 0;
    try {
        return strings::run(d, out[0]);
    } catch (const strings::Invalid &) {
        return -2;
    }
}

}  // namespace pbr
