// Velocity responses under force and signed energy increments.
#include "job_numeric.hpp"
#include "numeric_window_filter.hpp"
#include "pbr_common.h"
#include <vector>

namespace pbr {
namespace {
using Job = PbrNumericJob;
using Track = std::vector<double>;

struct Mode {
    double hz, rt, mass, radiation, pickup;
};

Mode mode(const Job &d, int i) {
    const auto p = d.params + 2 + 5*i;
    return {p[0], p[1], p[2], p[3], p[4]};
}

bool driven(const Job &d) { return d.operation == 980; }
bool spatial(const Job &d) { return d.params[1] != 0; }

double weight(const Job &d, Mode m) {
    return (driven(d) ? m.pickup : m.radiation) / std::sqrt(m.mass);
}

double contribution(const Job &d, double w) {
    if (driven(d)) return w*w;
    return spatial(d) ? w : std::abs(w);
}

double norm(const Job &d, int count) {
    double sum = 0.;
    for (int i = 0; i < count; ++i) {
        double w = weight(d, mode(d, i));
        sum += contribution(d, w);
    }
    return driven(d) ? std::sqrt(sum) : std::max(sum, 1.e-15);
}

void velocity(Track &x, Mode m, double sr) {
    const double gamma = ln1000() / m.rt;
    const double w = 2*pi*m.hz;
    const double decay = std::exp(-gamma / sr);
    const double c = std::cos(w/sr), s = std::sin(w/sr);
    const double b[]{1., -decay*(c + gamma/w*s), 0.};
    const double a[]{1., -2*decay*c, std::pow(decay, 2.)};
    double state[2]{};
    section(b, a, 2, x.data(), int(x.size()), state);
}

void traction(Track &x, const Job &d, Mode m, int n) {
    const double sr = d.params[0];
    const double pole = std::exp(-ln1000()/(m.rt*sr));
    const double band = (1-pole*pole)/2;
    for (int j = 0; j < n; ++j) {
        const double cutoff = d.input[2*n+j];
        double coherent = cutoff/std::hypot(cutoff, m.hz);
        x[j] += coherent*d.input[n+j]/std::sqrt(band);
    }
    const double b[]{band, 0., -band};
    const double a[]{1., -2*pole*std::cos(2*pi*m.hz/sr), pole*pole};
    double state[2]{};
    section(b, a, 2, x.data(), n, state);
}

void emit(double *out, const Track &x, double scale) {
    for (size_t j = 0; j < x.size(); ++j) out[j] += scale*x[j];
}

void add_mode(const Job &d, Mode m, double scale, int n, double *out) {
    Track x(d.input, d.input+n);
    if (driven(d)) {
        velocity(x, m, d.params[0]);
        if (!spatial(d)) scale *= m.radiation;
        return emit(out, x, scale*std::sqrt(2/m.mass));
    }
    traction(x, d, m, n);
    emit(out, x, scale);
}

void scale_channel(double *channel, int n, Mode m, double w, double sum) {
    for (int j = 0; j < n; ++j) {
        channel[j] = channel[j]*w/sum/std::sqrt(m.radiation);
    }
}

void readout(const Job &d, Mode m, int i, int n, double sum,
             double *out) {
    const double w = weight(d, m);
    if (!spatial(d)) return add_mode(d, m, w/sum, n, out);
    auto channel = out + i*n;
    if (driven(d)) return add_mode(d, m, w/sum, n, channel);
    add_mode(d, m, 1., n, channel);
    scale_channel(channel, n, m, w, sum);
}

void project(const Job &d, int i, int n, double *out) {
    for (int j = 0; j < n; ++j) {
        const double x = d.input[i+j];
        out[2*j] += x*d.params[2*(i+j)];
        out[2*j+1] += x*d.params[2*(i+j)+1];
    }
}

int listener(const Job &d, double *out) {
    const int n = std::max(1, d.n_output/2);
    if (!all_true({d.n_output == 2*n, d.n_input % n == 0,
                   d.n_params == 2LL*d.n_input})) return -1;
    std::fill_n(out, d.n_output, 0.);
    for (int i = 0; i < d.n_input; i += n) project(d, i, n, out);
    return 0;
}

bool accepted(const Job &d, Mode m) {
    return driven(d) || spatial(d) ||
        all_true({m.hz > 0, m.hz < .495*d.params[0], m.rt > 0});
}

int samples(const Job &d) {
    return d.n_input/(driven(d) ? 1 : 3);
}

int lanes(const Job &d, int count) {
    return spatial(d) ? count : 1;
}

bool valid(const Job &d, int count, int n) {
    if (!all_true({d.n_params >= 2, d.n_params == 2+5*count})) return false;
    const int drive = driven(d) ? 1 : 3;
    return all_true({d.n_output == 1LL*n*lanes(d, count),
                     d.n_input == n*drive});
}

void render(const Job &d, int count, int n, double *out, double sum) {
    for (int i = 0; i < count; ++i) {
        Mode m = mode(d, i);
        if (accepted(d, m)) readout(d, m, i, n, sum, out);
    }
}

int response(const Job &d, double *out) {
    const int count = (d.n_params-2)/5;
    const int n = samples(d);
    if (!valid(d, count, n)) return -1;
    std::fill_n(out, d.n_output, 0.);
    double sum = norm(d, count);
    if (sum != 0.) render(d, count, n, out, sum);
    return 0;
}

double overlap(Mode a, Mode b) {
    const double r = ln1000()/a.rt, s = ln1000()/b.rt;
    const double delta = 2*pi*(a.hz-b.hz);
    return 2*std::sqrt(r*s)*(r+s)/((r+s)*(r+s)+delta*delta);
}

double row(const Job &d, Mode a, int count) {
    double sum = 0.;
    for (int j = 0; j < count; ++j) {
        Mode b = mode(d, j);
        sum += weight(d,b)*overlap(a,b);
    }
    return sum*weight(d,a);
}

double normalize(const Job &d, int count, double total) {
    double magnitude = 0.;
    for (int i = 0; i < count; ++i) {
        magnitude += std::abs(weight(d, mode(d, i)));
    }
    return total > 0. ? magnitude/std::sqrt(total) : 1.;
}

int factor(const Job &d, double *out) {
    const int count = (d.n_params-2)/5;
    if (!all_true({d.n_params == 2+5*count, d.n_output == 1,
                   d.n_input == 0})) return -1;
    double total = 0.;
    for (int i = 0; i < count; ++i) {
        total += row(d, mode(d, i), count);
    }
    *out = normalize(d, count, total);
    return 0;
}

NumericRegistration projection(990, listener);
NumericRegistration energy_bank(980, response);
NumericRegistration force_bank(981, response);
NumericRegistration overlap_factor(982, factor);
}  // namespace
}  // namespace pbr
