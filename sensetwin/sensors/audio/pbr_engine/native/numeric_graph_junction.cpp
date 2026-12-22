// Compose relative port directions and passive junction energy matrices.
#include "numeric_graph.hpp"

namespace pbr::graph {
namespace {

bool valid(Job j) {
    if (j.n_params % 2 != 1) return false;
    return layout(j, j.n_params, 1) &&
        double(j.n_params - 1)*j.n_output == 2.*j.n_input;
}

void normalize(Result sum, bool enabled) {
    if (enabled) sum.normalize();
}

int combine(Job j, double *out) {
    if (!valid(j)) return -1;
    Result sum(out, j.n_output);
    sum.setZero();
    auto data = j.input;
    for (int i = 1; i < j.n_params; i += 2) {
        sum += (j.params[i]*j.params[i+1])*Values(data, j.n_output);
        data += j.n_output;
    }
    normalize(sum, j.params[0] != 0.);
    return 0;
}

bool energy_layout(Job j) {
    if (!layout(j, 10, 2)) return false;
    const auto p = j.params;
    return all_true({
        p[0]*p[1] == j.n_input, 3*p[0]*p[0] == j.n_output,
        p[1] > 0, p[6] > 0, p[7] >= 0
    });
}

int energy(Job j, double *out) {
    if (!energy_layout(j)) return -1;
    const auto p = j.params;
    const int n = int(p[0]);
    Input direction(j.input, n, int(p[1]));
    Matrix product = (p[5]/p[6]) * (direction * direction.transpose());
    const double stiffness = p[7] ? p[8]*(p[9]*p[9])/p[7] : p[3];
    Output(out, n, n) = p[2]*product;
    Output(out + n*n, n, n) = stiffness*product;
    Output(out + 2*n*n, n, n) = p[4]*product;
    return 0;
}

double modulus(Job j) {
    if (j.params[4]) return j.params[4];
    double inverse = 0.;
    for (int i = 0; i < j.n_input; i += 2) {
        const double nu = j.input[i];
        inverse += (1. - nu*nu)/j.input[i+1];
    }
    return 1./inverse;
}

double stiffness(Job j) {
    const auto p = j.params;
    if (p[0]) return p[1];
    const double hertz = 4./3. * modulus(j) * std::sqrt(p[5]);
    const double indentation = std::pow(p[6]/hertz, 2./3.);
    return 1.5*hertz*std::sqrt(indentation);
}

double reduced_mass(const double *p) {
    return p[9] ? p[8]*p[9]/(p[8]+p[9]) : p[8];
}

int contact(Job j, double *out) {
    if (!all_true({layout(j, 10, 0), j.n_output == 2,
                   j.n_input % 2 == 0})) return -1;
    const auto p = j.params;
    out[0] = stiffness(j);
    const double mass = reduced_mass(p);
    out[1] = p[2] ? p[3] : 2.*p[7]*std::sqrt(out[0]*mass);
    return 0;
}

NumericRegistration weighted(506, combine);
NumericRegistration blocks(507, energy);
NumericRegistration coefficients(508, contact);
}  // namespace
}  // namespace pbr::graph
