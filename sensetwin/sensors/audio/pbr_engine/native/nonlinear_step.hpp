// Recover modal state, loss, work and port data from accepted increments.
#pragma once
#include "nonlinear_solve.hpp"

namespace pbr::nonlinear {

using namespace forced_detail;
using Request = PbrNonlinearIntervalJob;

struct Step {
    const Request &d;
    double *const *out;
    size_t m, n, p, width, t = 0;
    double rate, fraction = 1;
    Solver solver;
    Modes modes;
    Contacts links;
    Values delta, acceleration, initial;
    ForcedBank bank;
    bool switched = false;

    Step(const Request &input, double *const *buffers, double hz)
        : d(input), out(buffers), m(d.n_modes), n(d.n_samples),
          p(d.n_links), width(6 + 2 * p), rate(hz), solver(d),
          links(p), delta(m), acceleration(m), initial(d.n_banks) {
        bank.n_modes = d.n_modes;
        bank.n_samples = 1;
        bank.sample_rate = rate;
        bank.modes = d.modes;
        bank.initial_q = d.initial;
        bank.initial_v = d.initial + m;
        bank.radiation = d.radiation;
        bank.measure_energy = true;
        bank.forcing = acceleration.data();
    }

    const double *control(size_t i) const {
        return d.controls + (i * n + t) * 10;
    }

    double *trace(size_t i) const {
        return out[3] + (i * n + t) * 26;
    }

    double *prefix(size_t b) const {
        return out[0] + b * n * width + t;
    }

    double other(size_t j) const { return d.forces[j * n + t]; }

    void predict() {
        for (size_t j = 0; j < m; ++j) {
            const auto &mode = modes[j];
            const double net = other(j) / mode.mass
                - mode.omega * mode.omega * mode.q;
            delta[j] = mode.a01 * mode.v + mode.input_q * net;
        }
        for (size_t i = 0; i < 6 * p; ++i) {
            solver.free[i] = dot(solver.pickup(i), delta, m)
                + fraction * control(i / 6)[4 + i % 6];
        }
    }

    double reaction(size_t i, size_t j) const {
        return solver.force[i] * solver.pickup(i)[j];
    }

    double force(size_t j) const {
        double total = other(j);
        for (size_t i = 0; i < 6 * p; ++i) total += reaction(i, j);
        return total;
    }

    void attribute(double *row, size_t j) const {
        row[5 * n] += other(j) * delta[j];
        for (size_t i = 0; i < 6 * p; ++i) {
            const size_t index = 6 + 2 * (i / 6) + (i % 6 != 0);
            row[index * n] += reaction(i, j) * delta[j];
        }
    }

    void advance_bank(int b, int first) {
        auto *row = prefix(b);
        EnergyStep energy;
        for (int j = first; j < first + d.sizes[b]; ++j) {
            acceleration[j] = force(j) / modes[j].mass;
            const double q = modes[j].q;
            advance_energy_mode(bank, modes[j], j, 0, energy);
            delta[j] = modes[j].q - q;
            attribute(row, j);
        }
        row[0] = energy.energy;
        row[n] += energy.work;
        row[2 * n] += energy.radiated;
        row[3 * n] += energy.nonradiative;
    }

    void record(size_t a) {
        auto *r = trace(a);
        auto &link = links[a];
        const auto &effect = solver.result[a];
        const double base = link.law.base;
        const double *surface = control(a) + 4;
        r[24] += base * dot(solver.pickup(6 * a), delta, m);
        r[18] += fraction * (base * surface[0]
            - std::inner_product(effect.f.begin(), effect.f.end(),
                                 surface, 0.));
        r[20] += effect.loss;
        r[21] = link.law.energy(effect.x);
        r[23] = std::max(r[23], link.law.depth(effect.x[0]));
        switched |= effect.crossing;
        switched |= r[25] != double(effect.sliding);
        r[25] = effect.sliding;
        link.x = effect.x;
        for (size_t j = 0; j < 6; ++j) {
            r[j] = effect.x[j];
            r[6 + j] += fraction * effect.f[j];
            r[12 + j] += solver.dx[6 * a + j];
        }
    }

    bool increment() {
        predict();
        if (!solver.solve(links)) return false;
        advance_banks();
        for (size_t a = 0; a < p; ++a) record(a);
        return true;
    }

    void advance_banks() {
        int first = 0;
        for (int b = 0; b < d.n_banks; ++b) {
            advance_bank(b, first);
            first += d.sizes[b];
        }
    }

    void begin(int count) {
        switched = false;
        fraction = 1. / count;
        for (size_t a = 0; a < p; ++a) {
            auto *r = trace(a);
            std::fill_n(r, 26, 0.);
            r[19] = links[a].update(control(a));
            r[22] = count;
            r[23] = positive(links[a].law.depth(links[a].x[0]));
            r[25] = t ? r[-1] : d.opening[10 * a + 9];
        }
        clear_prefixes();
    }

    void clear_prefixes() {
        for (size_t j = 0; j < width * d.n_banks; ++j) {
            out[0][j * n + t] = 0;
        }
    }

    bool trial(int count) {
        begin(count);
        for (auto &mode : modes) {
            cache_mode_coefficients(mode, fraction / rate);
        }
        solver.assemble(modes);
        for (int i = 0; i < count; ++i) {
            if (!increment()) return false;
        }
        return true;
    }
};

}  // namespace pbr::nonlinear
