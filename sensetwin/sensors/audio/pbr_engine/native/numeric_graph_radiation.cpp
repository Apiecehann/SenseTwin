// Coherent complex projection and weighted far-field power.
#include "numeric_graph.hpp"
#include <complex>

namespace pbr::graph {
namespace {

using Complex = std::complex<double>;

Complex read(const double *ptr) {
    return {ptr[0], ptr[1]};
}

void write(double *ptr, Complex z) {
    ptr[0] = z.real();
    ptr[1] = z.imag();
}

bool projection_layout(Job j) {
    if (!layout(j, 5, 3)) return false;
    const auto p = j.params;
    const double n = p[0], f = p[1], d = p[2];
    return all_true({
        f*(1+2*n*(1+d)) == j.n_input, 3*f*d == j.n_output,
        n > 0
    });
}

void sample(int n, const double *block, const double *gain,
            Complex factor, double *out) {
    Complex sum{};
    double scale = 0.;
    for (int i = 0; i < n; ++i) {
        const auto b = read(block + 2*i);
        const auto g = read(gain + 2*i);
        scale += std::abs(g)*std::abs(b);
        sum += (g*factor)*b;
    }
    write(out, sum);
    out[2] = std::abs(sum) <= 64.*eps*std::max(scale, 1.);
}

Complex wave(double distance, double speed, double frequency) {
    return std::polar(distance, speed ? 2*pi*frequency/speed : 0.);
}

void project_all(Job j, double *out) {
    const int n = int(j.params[0]), f = int(j.params[1]);
    const int d = int(j.params[2]);
    auto block = j.input + f;
    auto gain = block + 2*n*f;
    const double speed = j.params[3];
    for (int i = 0; i < f; ++i) {
        const auto factor = wave(j.params[4], speed, j.input[i]);
        for (int r = 0; r < d; ++r) {
            sample(n, block, gain, factor, out);
            gain += 2*n;
            out += 3;
        }
        block += 2*n;
    }
}

int projection(Job j, double *out) {
    if (!projection_layout(j)) return -1;
    project_all(j, out);
    return 0;
}

bool valid_sum(Job j) {
    return layout(j, 1, 1) && j.params[0]*j.n_output == j.n_input;
}

int coherent(Job j, double *out) {
    if (!valid_sum(j)) return -1;
    Result sum(out, j.n_output);
    sum.setZero();
    for (int i = 0; i < j.n_input; i += j.n_output)
        sum += Values(j.input + i, j.n_output);
    return 0;
}

void mean_square(Job j, double *out) {
    const int d = int(j.params[0]);
    std::fill_n(out, j.n_output, 0.);
    auto data = j.input + d;
    for (int r = 0; r < d; ++r) {
        for (int i = 0; i < j.n_output; ++i) {
            const double amp = std::abs(read(data));
            out[i] += j.input[r]*(amp*amp);
            data += 2;
        }
    }
}

int power(Job j, double *out) {
    if (!layout(j, 1, 1)) return -1;
    if (j.params[0]*(1+2.*j.n_output) != j.n_input) return -1;
    mean_square(j, out);
    return 0;
}

double distance(Job j) {
    const auto p = j.params;
    const int f = int(p[0]), n = int(p[1]);
    if (!f) return 4.;
    const auto dims = j.input + f;
    const double high = std::max(1., Values(j.input, f).maxCoeff());
    const double k = 2*pi*high/p[2];
    double radius = 4.;
    for (int i = 0; i < n; ++i) {
        const double span = std::max(dims[2*i], dims[2*i+1]);
        radius = std::max(radius, k*span*span/pi);
    }
    return radius;
}

int receivers(Job j, double *out) {
    if (!layout(j, 3, 2)) return -1;
    const double start = j.params[0] + 2*j.params[1];
    if (start+j.n_output-1 != j.n_input) return -1;
    out[0] = distance(j);
    Result(out+1, j.n_output-1) =
        out[0]*Values(j.input + int(start), j.n_output-1);
    return 0;
}

int amplitude(Job j, double *out) {
    if (!all_true({layout(j, 1, 0), j.n_input == j.n_output})) return -1;
    Values resistance(j.input, j.n_input);
    if (resistance.minCoeff() < 0.) return -1;
    Result(out, j.n_output) =
        (j.params[0]/(4*pi)*resistance).cwiseSqrt();
    return 0;
}

NumericRegistration project(509, projection);
NumericRegistration sum(510, coherent);
NumericRegistration average(511, power);
NumericRegistration directions(512, receivers);
NumericRegistration fallback(513, amplitude);
}  // namespace
}  // namespace pbr::graph
