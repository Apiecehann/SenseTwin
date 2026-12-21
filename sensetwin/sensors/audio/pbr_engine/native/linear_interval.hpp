// Advance each physical mode once and attribute external and internal work.
#pragma once

#include "linear_contact.hpp"

namespace pbr::linear {

using namespace forced_detail;
using Request = PbrLinearIntervalJob;

inline bool partition(const int32_t *widths, int count, int total,
                      int minimum) {
    for (int i = 0; i < count; ++i) {
        if (!all_true({widths[i] >= minimum, widths[i] <= total})) {
            return false;
        }
        total -= widths[i];
    }
    return total == 0;
}

inline bool valid(const Request &d) {
    const size_t cells = size_t(d.n_modes) * d.n_samples;
    // A fixed endpoint owns zero modal coordinates and does no work.
    return all_true({partition(d.lengths, d.n_steps, d.n_samples, 1),
                     partition(d.sizes, d.n_banks, d.n_modes, 0),
                     finite_array(d.opening, d.n_links),
                     values_are_finite(d.forces, cells * d.n_sources)});
}

struct Component {
    const Request &d;
    double *const *out;
    size_t n, m, width;
    Ports ports;
    ForcedBank bank;
    Modes modes;
    Values acceleration, delta, initial;
    size_t start = 0;
    size_t t = 0;

    Component(const Request &data, double *const *buffers, double rate)
        : d(data), out(buffers), n(d.n_samples), m(d.n_modes),
          width(5ULL + d.n_sources + d.n_links), ports(d, rate),
          acceleration(m), delta(m), initial(d.n_banks) {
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

    double external(size_t i, size_t j) const {
        return d.forces[(i * m + j) * n + t];
    }

    void predict() {
        for (size_t j = 0; j < m; ++j) {
            double load = 0;
            for (int i = 0; i < d.n_sources; ++i) load += external(i, j);
            const auto &mode = modes[j];
            acceleration[j] = load;
            delta[j] = mode.a00 * mode.q + mode.a01 * mode.v
                + mode.input_q * (load / mode.mass) - mode.q;
        }
        ports.solve(delta);
    }

    double reaction(size_t i, size_t j) const {
        return ports.pickup(i)[j] * ports.reaction[i];
    }

    double force(size_t j) const {
        double value = acceleration[j];
        for (size_t i = 0; i < ports.p; ++i) value += reaction(i, j);
        return value;
    }

    void attribute(double *row, size_t j) const {
        for (int i = 0; i < d.n_sources; ++i) {
            row[i * n] += external(i, j) * delta[j];
        }
        row += n * d.n_sources;
        for (size_t i = 0; i < ports.p; ++i) {
            row[i * n] += reaction(i, j) * delta[j];
        }
    }

    void advance_mode(int j, EnergyStep &step) {
        auto &mode = modes[j];
        double u = force(j) / mode.mass;
        acceleration[j] = u;
        double *motion = out[2] + 2 * (j * n + t);
        const double w = mode.omega;
        const double q = mode.q;
        motion[0] = mode.v;
        motion[1] = (u - 2 * mode.gamma * mode.v - w * w * q) / w;
        advance_energy_mode(bank, mode, j, 0, step);
        delta[j] = mode.q - q;
    }

    void advance_bank(int k, int first) {
        EnergyStep step;
        double *row = out[0] + k * width * n + t;
        if (t == start) initial[k] = energy(first, d.sizes[k]);
        for (int j = first; j < first + d.sizes[k]; ++j) {
            advance_mode(j, step);
            attribute(row + 5 * n, j);
        }
        row[0] = step.energy;
        row[n] = step.work;
        row[2 * n] = step.radiated;
        row[3 * n] = step.nonradiative;
        accumulate(row, initial[k]);
    }

    void accumulate(double *row, double opening) const {
        if (t != start) {
            for (size_t i = 1; i < width; ++i) row[i * n] += row[i * n - 1];
        }
        row[4 * n] = row[0] - opening - row[n] + row[2 * n] + row[3 * n];
    }

    double energy(int first, int count) const {
        double sum = 0;
        for (int j = first; j < first + count; ++j) {
            sum += modal_energy(modes[j]);
        }
        return sum;
    }

    bool advance(int sample) {
        if (!ports.update(modes, sample)) return false;
        predict();
        int first = 0;
        for (int k = 0; k < d.n_banks; ++k) {
            advance_bank(k, first);
            first += d.sizes[k];
        }
        ports.record(delta, n, out[3] + t, sample);
        ++t;
        return true;
    }

    bool interval(int i) {
        start = t;
        auto *data = d.links + i * ports.p * (4 + m);
        if (!ports.begin(data, d.lengths[i])) return false;
        return samples(d.lengths[i], out[1] + 2 * m * i);
    }

    bool samples(int length, double *terminal) {
        for (int i = 0; i < length; ++i) {
            if (!advance(i)) return false;
        }
        bank.final_q = terminal;
        bank.final_v = terminal + m;
        save_states(bank, modes);
        return true;
    }

    bool finite() const {
        return all_true({
            finite_array(out[0], n * width * d.n_banks),
            finite_array(out[1], 2 * m * d.n_steps),
            finite_array(out[2], 2 * n * m),
            finite_array(out[3], 2 * n * ports.p),
        });
    }

    bool integrate() {
        if (content_error(bank)) return false;
        return integrate_validated();
    }

    bool integrate_validated() {
        EnergyLedger ledger;
        modes = make_energy_states(bank, ledger);
        std::fill_n(out[0], n * width * d.n_banks, 0.);
        for (int i = 0; i < d.n_steps; ++i) {
            if (!interval(i)) return false;
        }
        return finite();
    }

    int run() {
        if (!valid(d)) return -1;
        return integrate() ? 0 : -2;
    }
};

}  // namespace pbr::linear
