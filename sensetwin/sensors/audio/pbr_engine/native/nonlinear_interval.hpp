// Local step doubling from immutable opening state. No audit feedback.
#pragma once
#include "nonlinear_step.hpp"

namespace pbr::nonlinear {

struct Component : Step {
    using Step::Step;

    bool valid() const {
        return all_true({
            linear::partition(d.sizes, d.n_banks, d.n_modes, 0),
            finite_array(d.forces, m * n),
            finite_array(d.pickups, 6 * p * m),
            finite_array(d.controls, 10 * p * n),
            finite_array(d.opening, 10 * p),
            content_error(bank) == 0,
        });
    }

    bool initialize() {
        EnergyLedger ledger;
        modes = make_energy_states(bank, ledger);
        size_t j = 0;
        for (int b = 0; b < d.n_banks; ++b) {
            for (int k = 0; k < d.sizes[b]; ++k) {
                initial[b] += modal_energy(modes[j++]);
            }
        }
        return initialize_links();
    }

    bool initialize_links() {
        for (size_t i = 0; i < p; ++i) {
            const auto *x = d.opening + 10 * i;
            std::copy_n(x, 6, links[i].x.begin());
            links[i].law = {x[6], x[7], x[8]};
            if (!links[i].valid()) return false;
        }
        return true;
    }

    bool close(double a, double b) const {
        const double scale = std::max(std::abs(a), std::abs(b));
        return std::abs(a - b) <= d.tolerance * (1.e-8 + scale);
    }

    bool accurate(const Modes &rough, const Contacts &prior) const {
        for (size_t j = 0; j < m; ++j) {
            const auto &mode = modes[j];
            if (!all_true({close(mode.q, rough[j].q),
                           close(mode.v / mode.omega,
                                 rough[j].v / mode.omega)})) return false;
        }
        return resolved(prior);
    }

    bool resolved(const Contacts &prior) const {
        for (size_t i = 0; i < p; ++i) {
            if (!resolved(links[i].x, prior[i].x)) return false;
        }
        return true;
    }

    bool resolved(const Vector &a, const Vector &b) const {
        for (size_t j = 0; j < 6; ++j) {
            if (!close(a[j], b[j])) return false;
        }
        return true;
    }

    bool controls_valid() const {
        for (size_t i = 0; i < p; ++i) {
            Contact item = links[i];
            item.update(control(i));
            if (!item.valid()) return false;
        }
        return true;
    }

    bool accepted(const Modes &rough, const Contacts &prior, int count) {
        if (rough.empty()) return false;
        if (all_true({switched, count < 8})) return false;
        return accurate(rough, prior);
    }

    bool refine() {
        const Modes opening = modes;
        const Contacts start = links;
        Modes rough;
        Contacts prior;
        for (int count = 1; count <= (1 << d.max_depth); count *= 2) {
            modes = opening;
            links = start;
            if (complete(count, rough, prior)) {
                publish(opening);
                return true;
            }
        }
        return false;
    }

    bool complete(int count, Modes &rough, Contacts &prior) {
        if (!trial(count)) {
            rough.clear();
            return false;
        }
        if (accepted(rough, prior, count)) return true;
        rough = modes;
        prior = links;
        return false;
    }

    void publish(const Modes &opening) {
        for (size_t j = 0; j < m; ++j) {
            auto *motion = out[2] + 2 * (j * n + t);
            const auto &mode = modes[j];
            motion[0] = rate * (mode.q - opening[j].q);
            motion[1] = rate * (mode.v - opening[j].v) / mode.omega;
        }
        for (int b = 0; b < d.n_banks; ++b) accumulate(b);
    }

    void accumulate(int b) {
        auto *r = prefix(b);
        if (t) {
            for (size_t i = 1; i < width; ++i) r[i*n] += r[i*n-1];
        }
        r[4*n] = r[0] - initial[b] - r[n] + r[2*n] + r[3*n];
    }

    bool finish() {
        bank.final_q = out[1];
        bank.final_v = out[1] + m;
        save_states(bank, modes);
        return all_true({
            finite_array(out[0], n * width * d.n_banks),
            finite_array(out[1], 2 * m),
            finite_array(out[2], 2 * m * n),
            finite_array(out[3], 26 * p * n),
        });
    }

    bool sample() {
        return controls_valid() && refine();
    }

    bool integrate() {
        return initialize() && samples();
    }

    bool samples() {
        for (t = 0; t < n; ++t) {
            if (!sample()) return false;
        }
        return finish();
    }

    int run() {
        if (!valid()) return -1;
        return integrate() ? 0 : -2;
    }
};

}  // namespace pbr::nonlinear
