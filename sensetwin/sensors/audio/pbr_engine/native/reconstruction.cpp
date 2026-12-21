// Reconstruct the distribution of each measured impulse before projection.
#include "reconstruction.hpp"
#include "pbr_common.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <numeric>

namespace pbr {
namespace {

using Vec = std::array<double, 3>;

struct Surface {
    double height, slope;
    Vec anchor, before, after;
};

struct Row {
    double onset, duration, patch, indentation;
    Surface a, b;
};

constexpr size_t width = 26;
static_assert(sizeof(Row) == width * sizeof(double));

bool valid_surface(const Surface &s) {
    return s.height > 0 && s.slope >= 0;
}

bool valid_row(const Row &row, int samples) {
    return all_true({row.patch > 0, row.indentation > 0,
                     row.onset >= 0, row.onset < samples,
                     row.duration >= 0, valid_surface(row.a),
                     valid_surface(row.b)});
}

Row read_row(const PbrReconstructionJob &job, size_t i) {
    Row row;
    std::memcpy(&row, job.rows + width * i, sizeof(Row));
    return row;
}

bool valid_rows(const PbrReconstructionJob &d) {
    for (int i = 0; i < d.n_rows; ++i) {
        const int samples = d.offsets[i + 1] - d.offsets[i];
        if (!valid_row(read_row(d, i), samples)) return false;
    }
    return true;
}

bool valid_data(const PbrReconstructionJob &d) {
    const bool bounds = all_true({
        d.offsets[0] == 0, d.offsets[d.n_rows] == d.n_samples,
        finite_array(d.rows, width * d.n_rows)});
    const auto end = d.offsets + d.n_rows + 1;
    const bool sorted = std::is_sorted(d.offsets, end);
    return all_true({bounds, sorted}) && valid_rows(d);
}

// A fixed isotropic Fourier realization for one material surface. Neither
// contact loading nor observation timing changes the phases or wavelengths.
constexpr int bands = 16;

double uniform(uint32_t &state) {
    state = 1664525u * state + 1013904223u;
    return (state + .5) / 4294967296.;
}

double dot(const Vec &a, const Vec &b) {
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.);
}

Vec direction(uint32_t &state) {
    const double z = 2 * uniform(state) - 1;
    const double phi = 2 * pi * uniform(state);
    const double r = std::sqrt(1 - z * z);
    return {r * std::cos(phi), r * std::sin(phi), z};
}

struct Wave {
    double phase, linear, quadratic, amplitude;
};

Wave wave(const Surface &s, uint32_t &seed, double k,
          double patch, int n, double rate) {
    const Vec axis = direction(seed);
    const double ka = k * patch;
    const double phase = k * dot(s.anchor, axis) + 2 * pi * uniform(seed);
    const double v = k * dot(s.before, axis) / rate;
    const double w = k * dot(s.after, axis) / rate;
    // Smooth over the loaded patch, with a spatial low-pass response.
    const double amplitude = s.height * std::sqrt(2. / bands) / (1 + ka * ka);
    return {phase, v, (w - v) / (2 * n), amplitude};
}

double value(const Wave &w, double t) {
    // Omit waves above the local Nyquist limit. Integrate each retained
    // wave over one sample assuming its instantaneous midpoint velocity.
    const double half = .5 * w.linear + t * w.quadratic;
    if (std::abs(half) >= pi / 2) return 0;
    const double sinc = half == 0 ? 1 : std::sin(half) / half;
    const double angle = w.phase + t * (w.linear + t * w.quadratic);
    return w.amplitude * sinc * std::cos(angle);
}

void texture(const Surface &s, uint32_t seed, double patch,
             int n, double rate, double *height) {
    // Stratify wave numbers. The second moment sets RMS gradient from
    // friction angle and the amplitude sets the material RMS height.
    const double scale = std::sqrt(3.) * s.slope / s.height;
    for (int b = 0; b < bands; ++b) {
        const double k = scale * (b + uniform(seed)) / bands;
        const Wave mode = wave(s, seed, k, patch, n, rate);
        for (int i = 0; i < n; ++i) height[i] += value(mode, i + .5);
    }
}

double power(double x) {
    return x * std::sqrt(x);
}

double impact(const Row &row, int i) {
    if (row.duration == 0) return 1.;
    const double lo = std::max(0., i - row.onset);
    const double hi = std::min(row.duration, i + 1 - row.onset);
    if (lo >= hi) return 0.;
    const double phase = pi * (.5 * (lo + hi) / row.duration);
    return (hi - lo) * power(std::max(0., std::sin(phase)));
}

void normalize(const Row &row, double *out, int n) {
    // Center roughness on the loaded portion of the trajectory. The
    // measured wrench fixes its mean, including partially occupied cells.
    double area = 0, moment = 0;
    for (int i = 0; i < n; ++i) {
        const double weight = impact(row, i);
        area += weight;
        moment += weight * out[i];
    }
    const double mean = moment / area;
    double total = 0;
    for (int i = 0; i < n; ++i) {
        const double x = 1. + (out[i] - mean) / row.indentation;
        out[i] = impact(row, i) * power(std::max(x, 0.));
        total += out[i];
    }
    const double factor = n / total;
    std::for_each(out, out + n, [factor](double &x) { x *= factor; });
}

bool moving(const Surface &s) {
    return s.before != Vec{} || s.after != Vec{};
}

void profile(const Row &row, const int32_t *seeds, double rate,
             double *out, int n) {
    std::fill_n(out, n, 0.);
    if (moving(row.a)) texture(row.a, seeds[0], row.patch, n, rate, out);
    if (moving(row.b)) texture(row.b, seeds[1], row.patch, n, rate, out);
    normalize(row, out, n);
}

}  // namespace

bool reconstruction_layout(LayoutBuilder &b, const PbrJob &job) {
    const auto &d = job.data.reconstruction;
    if (!all_true({d.n_rows > 0, d.n_samples >= d.n_rows,
                   std::isfinite(job.sample_rate), job.sample_rate > 0}))
        return false;
    const size_t rows = d.n_rows;
    return all_true({
        b.required_input(d.rows, rows, sizeof(Row)),
        b.required_input(d.offsets, rows + 1, sizeof(int32_t)),
        b.required_input(d.seeds, rows, 2 * sizeof(int32_t)),
        b.output(d.weights, d.n_samples, false)});
}

int execute_reconstruction(const PbrJob &job, double *const *out, size_t) {
    const auto &d = job.data.reconstruction;
    if (!valid_data(d)) return -1;
    ParallelRuntime::instance().run_range(d.n_rows, [&](size_t i) {
        const int start = d.offsets[i];
        profile(read_row(d, i), d.seeds + 2 * i, job.sample_rate,
                out[0] + start, d.offsets[i + 1] - start);
    });
    return finite_array(out[0], d.n_samples) ? 0 : -2;
}

}  // namespace pbr
