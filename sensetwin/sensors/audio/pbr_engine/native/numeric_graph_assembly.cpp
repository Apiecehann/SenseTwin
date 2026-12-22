// Add component matrices to junction terms and project the retained bank.
#include "numeric_graph.hpp"
#include <vector>

namespace pbr::graph {
namespace {

int project(Job j, double *out) {
    if (!layout(j, 3, 3)) return -1;
    const double n = j.params[0], m = j.params[1], k = j.params[2];
    if (!all_true({n > 0, n*(m+k) == j.n_input, m*k == j.n_output}))
        return -1;
    Input left(j.input, int(n), int(m));
    Input right(j.input + left.size(), int(n), int(k));
    Output(out, int(m), int(k)).noalias() = left.transpose() * right;
    return 0;
}

bool lengths(Job j) {
    double width = 0., count = j.n_output;
    for (int i = 1; i < j.n_params; i += 2) {
        const double k = j.params[i];
        if (j.params[i+1] > 1) return false;
        width += k;
        count += 2*k*k + k + j.params[i+1]*k*(k-1);
    }
    return all_true({width == j.params[0], count == j.n_input,
                     3*width*width == j.n_output});
}

bool valid(Job j) {
    if (j.n_params % 2 != 1) return false;
    return layout(j, j.n_params, j.n_params) && lengths(j);
}

struct Assembly {
    Output mass, stiffness, damping;
    int start = 0;

    const double *append(const double *data, int k, bool full) {
        Input m(data, k, k), s(data + k*k, k, k);
        mass.block(start, start, k, k) += m;
        stiffness.block(start, start, k, k) += s;
        data += 2*k*k;
        auto d = damping.block(start, start, k, k);
        start += k;
        if (full) {
            d += Input(data, k, k);
            return data + k*k;
        }
        // Mass-only coordinates use the established 100 Hz reference.
        Vector scale = m.diagonal().cwiseProduct(s.diagonal()).cwiseSqrt();
        scale = (scale.array() > 0.).select(scale, 2*pi*100.);
        d.diagonal() += scale.cwiseProduct(Values(data, k));
        return data + k;
    }
};

int assemble(Job j, double *out) {
    if (!valid(j)) return -1;
    const int n = int(j.params[0]);
    std::copy_n(j.input, j.n_output, out);
    Assembly bank{Output(out, n, n), Output(out + n*n, n, n),
                  Output(out + 2*n*n, n, n)};
    auto data = j.input + j.n_output;
    for (int i = 1; i < j.n_params; i += 2)
        data = bank.append(data, int(j.params[i]), j.params[i+1] != 0.);
    return 0;
}

bool modal_layout(Job j) {
    if (!layout(j, 3, 2)) return false;
    const double n = j.params[0], k = j.params[1];
    return all_true({n > 0, j.params[2] > 0., 4*k == j.n_output,
                     n*n + n*k + 2*k == j.n_input});
}

// Symmetric partners can differ only by accumulated solver roundoff.
// Prefer an unused label among tied maxima, preserving the vectors.
Eigen::Index dominant(const Vector &mode, const std::vector<bool> &used) {
    Eigen::Index peak;
    const double maximum = mode.cwiseAbs().maxCoeff(&peak);
    const double limit = maximum*(1. - mode.size()*eps);
    for (Eigen::Index i = 0; i < mode.size(); ++i) {
        if (all_true({!used[i], std::abs(mode[i]) >= limit})) return i;
    }
    return peak;
}

int modal(Job j, double *out) {
    if (!modal_layout(j)) return -1;
    const int n = int(j.params[0]), k = int(j.params[1]);
    Input basis(j.input, n, k), damping(j.input + n*k, n, n);
    const double *freq = j.input + n*k + n*n;
    Matrix projected = damping * basis;
    std::vector<bool> used(n);
    for (int i = 0; i < k; ++i) {
        auto mode = basis.col(i);
        const auto peak = dominant(mode, used);
        used[peak] = true;
        const double omega = 2*pi*freq[i];
        const double loss = mode.dot(projected.col(i));
        const double eta = std::max(loss / std::max(omega, 2*pi*1e-12),
                                    1e-5);
        out[k+i] = 4*pi*freq[k+i] / j.params[2];
        out[i] = eta + out[k+i] / omega;
        out[2*k+i] = ln1000() / (pi*freq[i]*out[i]);
        out[3*k+i] = double(peak);
    }
    return 0;
}

int diagnostics(Job j, double *out) {
    if (!layout(j, 2, 2)) return -1;
    const auto p = j.params;
    if (!all_true({j.n_input == 2, j.n_output == 3, p[1] <= p[0]}))
        return -1;
    out[0] = p[0] - p[1];
    out[1] = out[0]/std::max(1., p[0]);
    out[2] = j.input[0]/j.input[1];
    return 0;
}

NumericRegistration summary(514, diagnostics);
NumericRegistration projection(503, project);
NumericRegistration assembly(504, assemble);
NumericRegistration bank(505, modal);
}  // namespace
}  // namespace pbr::graph
