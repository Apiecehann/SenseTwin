// Rigid rectangular cavity cosine basis and reciprocal pressure traces.
#include "numeric_physical.hpp"
#include <vector>

namespace pbr::physical {
namespace {
using Vec = Eigen::Vector3d;
using Read = Eigen::Map<const Vec>;

struct Mode {
    Vec wave;
    double scale;
    double hz;
};

double sinc(double x) {
    return x == 0 ? 1. : std::sin(x)/x;
}

double trace(const Mode &mode, const double *patch) {
    Read lo(patch), hi(patch+3);
    Vec center = (hi+lo)/2;
    Vec half = (hi-lo)/2;
    Vec spread = mode.wave.cwiseProduct(half).unaryExpr(&sinc);
    return mode.scale *
        (mode.wave.cwiseProduct(center).array().cos()*spread.array()).prod();
}

double area(const double *patch) {
    Vec size = Read(patch+3) - Read(patch);
    return (size.array() == 0).select(1., size).prod();
}

std::vector<Mode> spectrum(Job j, int count) {
    std::vector<Mode> modes;
    Read lengths(j.input);
    int y = int(j.params[1]), z = int(j.params[2]);
    for (int i = 0; i < count; ++i) {
        Vec order(i/z/y, i/z%y, i%z);
        Vec cycles = order.cwiseQuotient(2*lengths);
        double hz = j.params[3]*cycles.norm();
        if (hz > j.params[4]) continue;
        double factor = 1 << (order.array() != 0).count();
        double scale = std::sqrt(factor/lengths.prod());
        modes.push_back({2*pi*cycles, scale, hz});
    }
    std::stable_sort(modes.begin(), modes.end(),
                     [](auto &a, auto &b) { return a.hz < b.hz; });
    return modes;
}

void publish(Job j, double *out, int ports, int capacity) {
    auto modes = spectrum(j, capacity);
    out[0] = double(modes.size());
    std::transform(modes.begin(), modes.end(), out+1,
                   [](const Mode &m) { return 2*pi*m.hz; });
    for (int p = 0; p < ports; ++p) {
        auto patch = j.input+3+6*p;
        auto row = out + (1+p)*(capacity+1);
        row[0] = area(patch);
        for (size_t i = 0; i < modes.size(); ++i)
            row[i+1] = trace(modes[i], patch);
    }
}

int box(Job j, double *out) {
    if (!all_true({valid(j, 5, 3), j.n_input >= 9,
                   (j.n_input-3)%6 == 0})) return -1;
    int ports = (j.n_input-3)/6;
    double count = j.params[0]*j.params[1]*j.params[2];
    if (!all_true({j.n_output == (1+ports)*(count+1),
                   Read(j.input).minCoeff() > 0, j.params[3] > 0,
                   j.params[4] > 0})) return -1;
    std::fill_n(out, j.n_output, 0.);
    publish(j, out, ports, int(count));
    return 0;
}

int pressure(Job j, double *out) {
    if (!all_true({valid(j, 2, 0), j.n_input == j.n_output})) return -1;
    double scale = j.params[0]*std::sqrt(j.params[1]);
    Output(out, 1, j.n_input) = Input(j.input, 1, j.n_input)*scale;
    return 0;
}

NumericRegistration box_modes(932, box);
NumericRegistration pressure_modes(933, pressure);
}  // namespace
}  // namespace pbr::physical
