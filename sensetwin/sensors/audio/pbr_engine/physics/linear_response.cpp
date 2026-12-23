// Checkpointed modal response to a fixed port load over physical time.
#include "../native/forced_mode.hpp"
#include "../native/numeric_physical.hpp"

namespace pbr::physical {
namespace {
bool count(double x) {
    return in_range(x, 0, INT32_MAX) && x == std::trunc(x);
}

bool layout(Job j) {
    if (!valid(j, 4, 0)) return false;
    const auto p = j.params;
    const double n = p[0], k = p[1], h = p[3]-p[2];
    return all_true({
        count(n), count(k), std::isfinite(h), h >= 0,
        j.n_input == 7*n + k*n + k, j.n_output == 4*n + 2*k + 2
    });
}

void propagate(ForcedMode &mode, double dt, double u) {
    double a[4];
    zoh_matrix(mode, dt, a, &mode.input_q, &mode.input_v);
    mode.a00 = a[0];
    mode.a01 = a[1];
    mode.a10 = a[2];
    mode.a11 = a[3];
    forced_step(mode, u);
}

struct Trial {
    const int n, k;
    const double dt;
    Input bank, trace, loads;
    Output modes, ports;
    double &pressure, &energy;

    Trial(Job j, double *out)
        : n(int(j.params[0])), k(int(j.params[1])),
          dt(j.params[3]-j.params[2]),
          bank(j.input, 7, n), trace(j.input+7*n, k, n),
          loads(j.input+7*n+k*n, k, 1),
          modes(out, 4, n), ports(out+4*n, 2, k),
          pressure(out[j.n_output-2]), energy(out[j.n_output-1]) {}

    bool evolve(int i) {
        ForcedMode m;
        m.omega = 2*pi*bank(0,i);
        m.gamma = ln1000()/bank(1,i);
        m.mass = bank(2,i);
        m.q = bank(5,i);
        m.v = bank(6,i);
        const double f = trace.col(i).dot(loads.col(0));
        const double u = f/m.mass;
        propagate(m, dt, u);
        const double a = u - 2*m.gamma*m.v - m.omega*m.omega*m.q;
        modes.col(i) << m.q, m.v, a, f;
        pressure += bank(3,i)*m.v + bank(4,i)*(a/m.omega);
        energy += modal_energy(m);
        return finite_values({m.omega, m.gamma, u});
    }

    int run() {
        pressure = energy = 0;
        for (int i = 0; i < n; ++i) {
            if (!evolve(i)) return -2;
        }
        ports.noalias() = modes.topRows(2)*trace.transpose();
        return 0;
    }
};

int sample(Job j, double *out) {
    if (!layout(j)) return -1;
    if (!std::all_of(j.input, j.input+3*int(j.params[0]),
                     [](double x) { return x > 0; })) return -1;
    return Trial(j, out).run();
}

bool weights(Job j) {
    if (!valid(j, 2, 2)) return false;
    const double n = j.params[0], k = j.params[1];
    return all_true({
        j.n_input == n*k + n + k, j.n_output == n*k
    });
}

int adjoint(Job j, double *out) {
    if (!weights(j)) return -1;
    const int n = int(j.params[0]), k = int(j.params[1]);
    const double *common = j.input+n*k, *local = common+k;
    if (!std::all_of(common, local+n, [](double x) { return x > 0; }))
        return -1;
    Input b(j.input, n, k);
    Output r(out, k, n);
    r = b.transpose();
    r.array().rowwise() *= Input(local, 1, n).row(0).array();
    r.array().colwise() /= Input(common, k, 1).col(0).array();
    return 0;
}

NumericRegistration modal_trial(1101, sample);
NumericRegistration return_map(1102, adjoint);
}  // namespace
}  // namespace pbr::physical
