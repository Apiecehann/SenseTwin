// Periodic scan filtering and mirrored aperture sampling.
#include "job_numeric.hpp"
#include "pbr_common.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

namespace pbr {
namespace {
using Job = const PbrNumericJob &;

int wrap(double x, int n) {
    auto i = static_cast<int>(std::fmod(x, n));
    return i < 0 ? i + n : i;
}

std::vector<double> gaussian(int sigma) {
    const int radius = 4 * sigma;
    std::vector<double> weights(2 * radius + 1);
    for (int k = -radius; k <= radius; ++k)
        weights[k + radius] = std::exp(-0.5 * k * k / (sigma * sigma));
    double sum = std::accumulate(weights.begin(), weights.end(), 0.);
    for (auto &v : weights) v /= sum;
    return weights;
}

void smooth(const double *x, int n, int sigma, double *out) {
    const auto g = gaussian(sigma);
    const int r = 4 * sigma;
    for (int i = 0; i < n; ++i) {
        double sum = g[r] * x[i];
        for (int k = r; k > 0; --k)
            sum += g[k+r] * (x[wrap(i-k,n)] + x[wrap(i+double(k),n)]);
        out[i] = sum;
    }
}

double square(double x) { return x * x; }

double rms(const double *x, int n, int start, int count) {
    double sum = 0.;
    for (int i = std::max(start,1); i < start + count; ++i)
        sum += square(x[i%n] - x[(i-1)%n]);
    return std::sqrt(sum / std::max(1, count - (start == 0)));
}

struct Scan {
    const double *x;
    int n;

    double sample(int i) const {
        return x[std::min(i, 2*(n-1)-i)];
    }

    double height(double pos) const {
        if (n == 1) return x[0];
        if (!std::isfinite(pos)) return NAN;
        const double base = std::floor(pos);
        int i = wrap(base, 2*(n-1));
        return sample(i) + (pos-base)*(sample(i+1)-sample(i));
    }

    double gradient(double pos) const {
        return height(pos+.5) - height(pos-.5);
    }
};

bool valid_scan(Job j) {
    return all_true({j.n_params >= 4,j.n_input == j.n_output,
                     j.n_output % 2 == 0,j.n_params < 1073741824});
}

void filter(Scan &scan, bool enabled, std::vector<double> &filtered) {
    if (!enabled) return;
    filtered.resize(scan.n);
    smooth(scan.x, scan.n, 2, filtered.data());
    scan.x = filtered.data();
}

int profile(Job j, double *out) {
    if (!valid_scan(j)) return -1;
    const int n = j.n_output / 2;
    Scan scan{j.params+3, j.n_params-3};
    const double dx = j.params[0];
    std::vector<double> filtered;
    filter(scan, j.params[2] != 0., filtered);
    double scale = std::max(rms(scan.x, scan.n, 0, scan.n), 1.e-15);
    for (int i = 0; i < n; ++i) {
        double x = j.input[i] / dx + j.params[1];
        double span = std::max(j.input[i+n]/dx, 1.);
        double a = x + span/2, b = x - span/2;
        out[i] = (scan.height(a)-scan.height(b))/(span*scale);
        out[i+n] = (scan.gradient(a)-scan.gradient(b))/(span*dx*scale);
    }
    return 0;
}

void normalize(double *x, int n) {
    double mean = std::accumulate(x, x+n, 0.) / n;
    double sum = 0.;
    for (int i = 0; i < n; ++i) sum += square(x[i]-mean);
    double scale = 2.2 * std::max(std::sqrt(sum/n), 1.e-9);
    for (int i = 0; i < n; ++i) x[i] = std::clamp(x[i]/scale,-1.,1.);
}

void log_cells(Job j, int n, double *env) {
    for (int i = 0; i < n; ++i) {
        double v = rms(j.input,j.n_input,i*256,256);
        if (i == 0) v *= std::sqrt(255./256.);
        env[i] = std::log(std::sqrt(v*v+1.e-24)+1.e-15);
    }
}

int grain(Job j, double *out) {
    const int n = std::max(16,j.n_input/256);
    if (!all_true({j.n_input > 0,j.n_output == n,j.n_params == 1})) return -1;
    std::vector<double> env(n);
    log_cells(j,n,env.data());
    smooth(env.data(), n, 12, out);
    for (int i = 0; i < n; ++i) out[i] = env[i]-out[i];
    normalize(out,n);
    return 0;
}

double sample_cell(double x, const double *data, int n) {
    if (!std::isfinite(x)) return NAN;
    double f = x-std::floor(x);
    f *= f*(3.-2.*f);
    int k = wrap(std::floor(x), n);
    return (1.-f)*data[k]+f*data[(k+1)%n];
}

int envelope(Job j, double *out) {
    if (!all_true({j.n_params >= 4,j.n_output == j.n_input})) return -1;
    const auto data = j.params+3;
    int n = j.n_params-3;
    for (int i = 0; i < j.n_output; ++i) {
        double x = j.params[0] + j.input[i]/std::max(j.params[1],1.e-4);
        out[i] = 1.+j.params[2]*sample_cell(x,data,n);
    }
    return 0;
}

NumericRegistration scan_job(600, profile);
NumericRegistration grain_job(601, grain);
NumericRegistration envelope_job(602, envelope);
}
}
