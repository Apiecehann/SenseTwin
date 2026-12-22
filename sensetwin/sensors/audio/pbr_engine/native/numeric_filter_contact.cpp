// Contact point work and causal metering.
#include "job_numeric.hpp"
#include "pbr_common.h"
#include <Eigen/Geometry>

namespace pbr {
namespace {
using Job = PbrNumericJob;
using Vector = Eigen::Vector3d;
using View = Eigen::Map<const Vector>;

void power(View normal, View load, Vector motion, double dt,
           double &axial, double &tangent) {
    const double norm = normal.squaredNorm();
    axial = load.dot(normal) * motion.dot(normal) / norm * dt;
    tangent = load.cross(normal).dot(motion.cross(normal)) / norm * dt;
}

int contact_width(const Job &d) {
    const int n = d.n_params;
    if (!n) return -1;
    if (!all_true({d.n_output == 4LL * n, d.n_input % n == 0})) return -1;
    return d.n_input / n;
}

bool valid_width(int width) { return width == 15 || width == 21; }

Vector midpoint(const double *v, int width) {
    if (width == 15) return View(v);
    return (View(v) + View(v + 6)) * .5;
}

int work_status(const Job &d, const double *result) {
    return finite_array(result, d.n_output) ? 0 : -1;
}

int work(const Job &d, double *result) {
    const int width = contact_width(d);
    if (!valid_width(width)) return -1;
    const int n = d.n_params;
    for (int i = 0; i < n; ++i) {
        auto out = result + 4 * i;
        const auto row = d.input + i * width;
        const auto v = midpoint(row + 9, width);
        const auto w = midpoint(row + 12, width);
        power(View(row), View(row + 3), v, d.params[i], out[0], out[1]);
        power(View(row), View(row + 6), w, d.params[i], out[3], out[2]);
    }
    return work_status(d, result);
}

double compressed(double x, double knee) {
    const double load = std::isfinite(x) ? std::max(0., x) : 0.;
    return load > knee ? knee * (1. + std::log(load / knee)) : load;
}

int compress(const Job &d, double *out) {
    if (!all_true({d.n_output == d.n_input, d.n_params == 1})) return -1;
    const double knee = d.params[0];
    for (int i = 0; i < d.n_input; ++i) {
        out[i] = compressed(d.input[i], knee);
    }
    return 0;
}

double release_fraction(double tau) {
    return tau <= 0. ? 1. : 1. - std::exp(-1. / std::max(1., tau));
}

double gated(bool active, double x) { return active ? x : 0.; }

int release(const Job &d, double *out) {
    if (!all_true({d.n_output * 2LL == d.n_input, d.n_params == 2}))
        return -1;
    const auto tau = d.params[0] * d.params[1];
    const double a = release_fraction(tau);
    double state = 0.;
    for (int i = 0; i < d.n_output; ++i) {
        const bool active = d.input[i + d.n_output] != 0.;
        out[i] = gated(active, state + a * d.input[i]);
        state = (1. - a) * out[i];
    }
    return 0;
}

struct Meter {
    double alpha;
    double rate;
    double state = 0.;

    void reserve(double watts, double energy, double *out) {
        const double available = std::max(0., watts + state / alpha);
        const double request = energy * rate;
        const double debit = std::min(available, request);
        state -= alpha * debit;
        out[0] = debit / rate;
        out[1] = debit > 0 ? std::sqrt(debit / request) : 0.;
    }

    double advance(double watts) {
        const double result = alpha * watts + state;
        state = (1. - alpha) * result;
        return std::max(result, 0.);
    }
};

void consume(Meter &meter, const double *watts, double *out,
             int &sample, int stop) {
    while (sample < stop) {
        out[sample] = meter.advance(watts[sample]);
        ++sample;
    }
}

bool valid_event(double at, int sample, int n) {
    return in_range(at, sample, n - 1) && std::floor(at) == at;
}

bool valid_meter(const Job &d) {
    return all_true({d.n_params >= 2, d.n_params % 2 == 0,
                     d.n_output - d.n_input == d.n_params - 2});
}

int run_meter(const Job &d, double *out) {
    const int n = d.n_input;
    const double rate = d.params[0];
    Meter meter{-std::expm1(-1. / (rate * d.params[1])), rate};
    int sample = 0;
    for (int j = 2; j < d.n_params; j += 2) {
        const double at = d.params[j];
        if (!valid_event(at, sample, n)) return -1;
        consume(meter, d.input, out, sample, static_cast<int>(at));
        meter.reserve(d.input[sample], d.params[j + 1], out + n + (j - 2));
    }
    consume(meter, d.input, out, sample, n);
    return 0;
}

int partition(const Job &d, double *out) {
    if (!valid_meter(d)) return -1;
    return run_meter(d, out);
}

NumericRegistration partition_kernel(666, partition);
NumericRegistration contact_work_kernel(661, work);
NumericRegistration compress_kernel(662, compress);
NumericRegistration release_kernel(663, release);
}  // namespace
}  // namespace pbr
