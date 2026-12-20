// Integrate held loads once on the shared bank trajectory.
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

    size_t stride() const {
        return (5ULL + d.n_sources) * d.n_samples;
    }

    const double *force(int channel) const {
        return d.forces + static_cast<size_t>(channel) * d.n_modes;
    }

    void expand(double *loads, size_t start, size_t count) const {
        for (int i = 0; i < d.n_sources; ++i) {
            const auto *f = force(i) + start;
            for (size_t j = 0; j < count; ++j) {
                loads = std::fill_n(loads, d.n_samples, f[j]);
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

    int checked_solve() const {
        const int code = integrate();
        if (code) return code;
        const size_t cells = 2ULL * d.n_modes * d.n_samples;
        return finite_array(motion, cells) ? 0 : -2;
    }
};

}  // namespace

int execute_port(const PbrJob &job, double *const *out, size_t) {
    const auto &d = job.data.port_work;
    if (!valid_partition(d)) return -1;
    Interval interval{d, job.sample_rate, out[0], out[1], out[2]};
    return interval.checked_solve();
}

}  // namespace pbr
