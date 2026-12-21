// Integrate projected loads once on the shared bank trajectory.
#include "port_layout.hpp"
#include "linear_interval.hpp"
#include "nonlinear_interval.hpp"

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

namespace {

bool valid_lengths(const PbrPortIntervalJob &d) {
    int remaining = d.n_samples;
    for (int i = 0; i < d.n_steps; ++i) {
        const int n = d.lengths[i];
        if (!all_true({n > 0, n <= remaining})) return false;
        remaining -= n;
    }
    return remaining == 0;
}

struct OrderedBank {
    PbrSharedWorkJob step;
    double rate;
    double *motion;

    int advance(int length) {
        const size_t n = length;
        const size_t cells = n * step.n_modes;
        step.n_samples = length;
        double *out[] = {step.prefixes, step.terminal};
        auto bank = shared_bank(step, rate, out);
        auto sources = shared_sources(step, step.prefixes + 5 * n);
        const int code = forced_detail::shared_work(bank, sources, motion);
        if (code) return code;
        step.initial = step.terminal;
        step.terminal += 2ULL * step.n_modes;
        if (step.n_sources) step.forces += cells * step.n_sources;
        step.prefixes += (5ULL + step.n_sources) * n;
        motion += 2 * cells;
        return 0;
    }
};

int advance_all(OrderedBank &bank, const PbrPortIntervalJob &d) {
    for (int i = 0; i < d.n_steps; ++i) {
        const int code = bank.advance(d.lengths[i]);
        if (code) return code;
    }
    return 0;
}

int check_motion(const PbrPortIntervalJob &d, double *const *out) {
    const size_t width = 2ULL * d.n_modes;
    const bool valid = all_true({
        finite_array(out[1], width * d.n_steps),
        finite_array(out[2], width * d.n_samples),
    });
    return valid ? 0 : -2;
}

}  // namespace

int execute_interval(const PbrJob &job, double *const *out, size_t) {
    const auto &d = job.data.port_interval;
    if (!valid_lengths(d)) return -1;
    OrderedBank bank{
        {d.modes, d.radiation, d.initial, d.forces, out[0], out[1],
         d.n_modes, 0, d.n_sources}, job.sample_rate, out[2]};
    const int code = advance_all(bank, d);
    if (code) return code;
    return check_motion(d, out);
}

int execute_linear(const PbrJob &job, double *const *out, size_t) {
    return linear::Component(job.data.linear_interval, out,
                             job.sample_rate).run();
}

int execute_nonlinear(const PbrJob &job, double *const *out, size_t) {
    return nonlinear::Component(job.data.nonlinear_interval, out,
                                job.sample_rate).run();
}

}  // namespace pbr
