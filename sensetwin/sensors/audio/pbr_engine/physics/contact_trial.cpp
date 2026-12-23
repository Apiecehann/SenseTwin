// Adaptive physical intervals for prescribed piecewise linear contact.
#include "contact_step.hpp"
#include <vector>

namespace pbr::physical::contact {
namespace {
constexpr int width = 9;

bool layout(Job j) {
    if (!valid(j, 7, 3)) return false;
    const auto p = j.params;
    return all_true({
        p[1] >= 2, p[3] > 0, p[4] >= 0, p[5] > 0, p[6] > 0,
        j.n_input == 7*p[0]+3*p[1],
        j.n_output == 1+2*p[0]+width*p[2]
    });
}

struct Knot {
    double time;
    Pair position;
};

using Bank = std::vector<ForcedMode>;

struct Trial {
    const int n;
    const double k, mu, step, tolerance;
    Input data, knots;
    Output records;
    Bank modes, next;
    int count = 0;

    Trial(Job j, double *out)
        : n(int(j.params[0])), k(j.params[3]), mu(j.params[4]),
          step(mu > 0 ? std::min(j.params[5], j.params[6]) : j.params[5]),
          tolerance(j.params[6]),
          data(j.input, 7, n), knots(j.input+7*n, int(j.params[1]), 3),
          records(out+1+2*n, int(j.params[2]), width), modes(n) {}

    bool init() {
        for (int i = 0; i < n; ++i) {
            auto &m = modes[i];
            m.omega = 2*pi*data(0,i);
            m.gamma = ln1000()/data(1,i);
            m.mass = data(2,i);
            m.q = data(3,i);
            m.v = data(4,i);
            if (!finite_values({m.omega, m.gamma})) return false;
        }
        return data.topRows(3).minCoeff() > 0;
    }

    Pair trace(int i) const {
        return data.col(i).tail<2>();
    }

    bool feedback(Step &s, double dt) {
        next = modes;
        for (int i = 0; i < n; ++i) s.add(next[i], trace(i), dt);
        return s.converge();
    }

    bool evaluate(Step &s, double dt) {
        if (!feedback(s, dt)) return false;
        for (int i = 0; i < n; ++i) s.apply(next[i], trace(i));
        return s.isolated(dt, tolerance);
    }

    bool save(const Step &s, double time) {
        const double drive = s.force.dot(s.to-s.from);
        records.row(count++) <<
            time, s.force[0], s.force[1], s.left(), s.right(),
            drive, s.work, s.heat(), s.residual();
        modes.swap(next);
        return true;
    }

    bool attempt(Knot a, Knot b) {
        const double h = b.time-a.time;
        if (h > step) return false;
        Step s{k, mu, a.position, b.position};
        if (!evaluate(s, h)) return false;
        return save(s, b.time);
    }

    bool split(Knot a, Knot b, int depth) {
        const double dt = b.time-a.time;
        const double t = a.time + dt/2;
        if (!all_true({depth < 60, t > a.time, t < b.time})) return false;
        const double u = (t-a.time)/dt;
        Knot mid{t, a.position + u*(b.position-a.position)};
        return run(a, mid, depth+1) && run(mid, b, depth+1);
    }

    bool run(Knot a, Knot b, int depth) {
        if (count == records.rows()) return false;
        if (attempt(a, b)) return true;
        return split(a, b, depth);
    }

    Knot knot(int i) const {
        return {knots(i,0), knots.row(i).tail<2>().transpose()};
    }

    int execute(Job j, double *out) {
        return init() ? solve(j, out) : -1;
    }

    int solve(Job j, double *out) {
        for (int i = 1; i < knots.rows(); ++i) {
            if (!interval(i)) return reject(j, i);
        }
        publish(out);
        return 0;
    }

    void publish(double *out) const {
        out[0] = count;
        for (int i = 0; i < n; ++i) {
            out[i+1] = modes[i].q;
            out[i+1+n] = modes[i].v;
        }
    }

    bool interval(int i) {
        const double h = knots(i,0)-knots(i-1,0);
        if (!all_true({h > 0, std::isfinite(h)})) return false;
        return run(knot(i-1), knot(i), 0);
    }

    static int reject(Job j, int i) {
        if (j.error_index) *j.error_index = i;
        return -2;
    }
};

int contact_job(Job j, double *out, size_t budget) {
    if (!layout(j)) return -1;
    const size_t bytes = 2*sizeof(ForcedMode)*size_t(j.params[0]);
    if (bytes > budget) return -2;
    std::fill_n(out, j.n_output, 0.);
    Trial trial(j, out);
    return trial.execute(j, out);
}

NumericRegistration contact_trial(1104, contact_job);
}  // namespace
}  // namespace pbr::physical::contact
