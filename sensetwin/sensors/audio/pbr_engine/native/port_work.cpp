// Work of one held load against the shared displacement is quadratic.
#include "port_layout.hpp"

namespace pbr {
namespace {

using Request = PbrPortWorkJob;

bool valid_partition(const Request &d) {
    int remaining = d.n_modes;
    for (int i = 0; i < d.n_banks; ++i) {
        if (!all_true({d.sizes[i] > 0,
                       d.sizes[i] <= remaining})) return false;
        remaining -= d.sizes[i];
    }
    return remaining == 0;
}

struct Interval {
    const Request &d;
    double rate;
    double *rows;
    double *terminal;
    double *motion;
    double *gain;

    size_t stride() const {
        return (5ULL + d.n_sources) * d.n_samples;
    }

    const double *force(int channel) const {
        return d.forces + static_cast<size_t>(channel) * d.n_modes;
    }

    double work(int channel) const {
        const size_t end = (6ULL + channel) * d.n_samples - 1;
        double value = 0;
        for (int j = 0; j < d.n_banks; ++j) {
            value += rows[j * stride() + end];
        }
        return value;
    }

    void expand(double *loads, size_t start, size_t count) const {
        for (int i = 0; i < d.n_sources; ++i) {
            const auto *f = force(i) + start;
            for (size_t j = 0; j < count; ++j) {
                loads = std::fill_n(loads, d.n_samples, gain[i] * f[j]);
            }
        }
    }

    int integrate_bank(int index, size_t start) const {
        const int count = d.sizes[index];
        const size_t n = d.n_samples;
        std::vector<double> loads(n * count * d.n_sources);
        expand(loads.data(), start, count);
        auto *prefix = rows + index * stride();
        auto *state = terminal + 2 * start;
        PbrSharedWorkJob sub{
            d.modes + 4 * start, d.radiation + start,
            d.initial + 2 * start, loads.data(), prefix, state,
            count, d.n_samples, d.n_sources};
        double *out[] = {prefix, state};
        auto bank = shared_bank(sub, rate, out);
        auto sources = shared_sources(sub, prefix + 5 * n);
        return forced_detail::shared_work(bank, sources,
                                          motion + 2 * n * start);
    }

    int integrate() const {
        size_t start = 0;
        for (int i = 0; i < d.n_banks; ++i) {
            const int status = integrate_bank(i, start);
            if (status) return status;
            start += d.sizes[i];
        }
        return 0;
    }

    // Unit participation from rest over the complete held interval.
    double quadratic(int channel, size_t start, size_t stop) const {
        const auto *f = force(channel);
        double sum = 0;
        for (size_t j = start; j < stop; ++j) {
            const auto *row = d.modes + 4 * j;
            ForcedMode mode;
            mode.omega = 2 * pi * row[0];
            mode.gamma = ln1000() / row[1];
            double matrix[4], q, v;
            zoh_matrix(mode, d.n_samples / rate, matrix, &q, &v);
            sum += f[j] * q * (f[j] / row[2]);
        }
        return sum;
    }

    double root(int i, double value, double limit, double a) const {
        const double b = value / gain[i] - a * gain[i];
        const double disc = std::hypot(b, 2 * std::sqrt(a * limit));
        if (disc == 0) return 0;
        if (b >= 0) return 2 * limit / (disc + b);
        return (disc - b) / (2 * a);
    }

    bool reduce(int i, double value, double cap) const {
        if (value <= cap || gain[i] == 0) return false;
        // Move inward to cover endpoint vs accumulated-work roundoff.
        const double next = root(i, value, std::max(0., cap),
                                 quadratic(i, 0, d.n_modes));
        gain[i] = std::min(gain[i], next) * (1 - 1e-10);
        return true;
    }

    bool adjust(int i) const {
        const double a = work(i), b = work(i + 1);
        const double *limits = d.limits + 3ULL * i;
        const bool full = std::min(gain[i], gain[i + 1]) == 1;
        const double *cap = limits + (full ? 0 : 3);
        if (individual(i, a, b, cap)) return true;
        return joint(i, a, b, cap[2]);
    }

    bool individual(int i, double a, double b, const double *cap) const {
        if (cap[2] < 0) return no_additions(i);
        return reduce(i, a, cap[0]) || reduce(i + 1, b, cap[1]);
    }

    bool no_additions(int i) const {
        return restrict_banks(i) || restrict_banks(i + 1);
    }

    bool restrict_banks(int i) const {
        size_t start = 0;
        const size_t end = (6ULL + i) * d.n_samples - 1;
        for (int j = 0; j < d.n_banks; ++j) {
            const double value = rows[j * stride() + end];
            const size_t stop = start + d.sizes[j];
            if (value > 0) {
                const double a = quadratic(i, start, stop);
                gain[i] = root(i, value, 0, a) * (1 - 1e-10);
                return true;
            }
            start = stop;
        }
        return false;
    }

    bool joint(int i, double a, double b, double cap) const {
        if (!all_true({cap >= 0, a + b > cap})) return false;
        if (a > b) return reduce(i, a, cap - b);
        return reduce(i + 1, b, cap - a);
    }

    bool revise() const {
        bool changed = false;
        for (int i = 0; i < d.n_sources; i += 2) {
            changed |= adjust(i);
        }
        return changed;
    }

    bool finished(int status) const {
        return status || !revise();
    }

    int checked_solve() const {
        const int code = solve();
        if (code) return code;
        const size_t cells = 2ULL * d.n_modes * d.n_samples;
        return finite_array(motion, cells) ? 0 : -2;
    }

    int solve() const {
        std::fill_n(gain, d.n_sources, 1.);
        for (int i = 0; i < 16; ++i) {
            const int status = integrate();
            if (finished(status)) return status;
        }
        // Python checks the final coupled trajectory before publication.
        return integrate();
    }
};

}  // namespace

int execute_port(const PbrJob &job, double *const *out, size_t) {
    const auto &d = job.data.port_work;
    if (!valid_partition(d)) return -1;
    if (!finite_array(d.limits, 3ULL * d.n_sources)) return -2;
    Interval interval{d, job.sample_rate, out[0], out[1], out[2], out[3]};
    return interval.checked_solve();
}

}  // namespace pbr
