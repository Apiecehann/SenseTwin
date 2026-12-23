// Read a held-load segment at arbitrary physical emission times.
#include "../native/forced_mode.hpp"
#include "../native/numeric_physical.hpp"

namespace pbr::physical {
namespace {

bool layout(Job j) {
    if (!valid(j, 2, 1)) return false;
    if (j.n_input != 8*j.params[0] + j.n_output) return false;
    const int n = int(j.params[0]);
    return all_true({
        std::all_of(j.input, j.input + 3*n,
                    [](double x) { return x > 0; }),
        std::all_of(j.input + 8*n, j.input + j.n_input,
                    [&](double t) { return t >= j.params[1]; }),
    });
}

struct Segment {
    ForcedMode initial;
    double u, real, imag;

    Segment(Input bank, int i) {
        initial.omega = 2*pi*bank(0,i);
        initial.gamma = ln1000()/bank(1,i);
        initial.q = bank(5,i);
        initial.v = bank(6,i);
        u = bank(7,i)/bank(2,i);
        real = bank(3,i);
        imag = bank(4,i);
    }

    double pressure(double dt) const {
        ForcedMode m = initial;
        double a[4];
        zoh_matrix(m, dt, a, &m.input_q, &m.input_v);
        m.a00 = a[0];
        m.a01 = a[1];
        m.a10 = a[2];
        m.a11 = a[3];
        forced_step(m, u);
        const double acc = u - 2*m.gamma*m.v - m.omega*m.omega*m.q;
        return real*m.v + imag*(acc/m.omega);
    }

    void add(Job j, const double *time, double *out) const {
        for (int k = 0; k < j.n_output; ++k) {
            out[k] += pressure(time[k] - j.params[1]);
        }
    }
};

int observe(Job j, double *out) {
    if (!layout(j)) return -1;
    const int n = int(j.params[0]);
    const auto time = j.input + 8*n;
    Input bank(j.input, 8, n);
    std::fill_n(out, j.n_output, 0.);
    for (int i = 0; i < n; ++i) {
        Segment(bank, i).add(j, time, out);
    }
    return 0;
}

NumericRegistration modal_readout(1103, observe);
}  // namespace
}  // namespace pbr::physical
