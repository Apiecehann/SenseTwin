// Flow-gated texture calibration and wet-window limiting.
#include "job_numeric.hpp"
#include "pbr_common.h"
#include <Eigen/Core>

namespace pbr {
namespace {
using Job = PbrNumericJob;
using Input = Eigen::Map<const Eigen::ArrayXd>;
using Output = Eigen::Map<Eigen::ArrayXd>;

int gate(const Job &d, double *out) {
    const auto n = d.n_output;
    if (d.n_input != n * 3LL) return -1;
    const Input main(d.input, n), aux(d.input + n, n);
    const Input mask(d.input + 2 * n, n);
    Output result(out, n);
    result.setZero();
    if (std::max(main.maxCoeff(), aux.maxCoeff()) <= 1.e-8) return 0;
    const auto flow = main.max(0.) + .55 * aux.max(0.);
    result = mask * (flow / (flow + .018)).sqrt();
    return 0;
}

template<typename T>
double rms(const T &x) {
    return std::sqrt(x.square().mean());
}

void limit(Output result, double level) {
    const double amplitude = rms(result);
    if (amplitude > level) result *= level / amplitude;
    result = .95 * (result / .95).tanh();
}

int mix(const Job &d, double *out) {
    const auto n = d.n_output;
    if (!all_true({d.n_input == 4LL * n, d.n_params == 1})) return -1;
    const Input physical(d.input, n), texture(d.input + n, n);
    const Input gate(d.input + 2 * n, n), duck(d.input + 3 * n, n);
    Output result(out, n);
    result = physical;
    const double level = rms(physical);
    const Eigen::ArrayXd gated = texture * gate;
    const double noise = rms(gated);
    if (!all_true({level >= 1.e-8, noise >= 1.e-9})) return 0;
    const double cap = 2.8 * noise;
    const Eigen::ArrayXd limited = cap * (gated / cap).tanh();
    const double gain = std::pow(10., d.params[0] / 20.);
    const double ratio = gain * level / std::max(rms(limited), 1.e-12);
    result += limited * ratio * duck;
    limit(result, level);
    return 0;
}

NumericRegistration wet_gate_kernel(664, gate);
NumericRegistration wet_mix_kernel(665, mix);
}  // namespace
}  // namespace pbr
