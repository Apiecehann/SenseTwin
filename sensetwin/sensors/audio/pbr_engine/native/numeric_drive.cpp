// Convert measured A05 physics endpoints into right-closed audio samples.
#include "job_numeric.hpp"
#include "pbr_common.h"
#include <Eigen/Geometry>

namespace pbr {
namespace {

bool layout(const PbrNumericJob &j, int parameters, int width) {
    return all_true({
        j.n_params == parameters, j.n_input >= width,
        j.n_input % width == 0, finite_array(j.params, j.n_params),
        finite_array(j.input, j.n_input),
    });
}

bool integer(double value, double low, double high) {
    return all_true({in_range(value, low, high), std::trunc(value) == value});
}

bool valid(const PbrNumericJob &j) {
    const auto p = j.params;
    const double size = (j.n_input / 4 - 1) * p[0] * (3 + p[1]);
    return all_true({
        integer(p[0], 1, INT32_MAX), integer(p[1], 1, INT32_MAX),
        integer(p[2], 0, p[1] - 1), p[4] > 0, p[5] > 0, p[6] > 0,
        size == j.n_output,
    });
}

void line(double a, double b, int count, int width, double *out,
          bool fraction_first = false) {
    const double step = (b - a) / count;
    for (int i = 1; i < count; ++i) {
        const double f = static_cast<double>(i) / count;
        const double delta = fraction_first ? f * (b - a) : i * step;
        out[(i - 1) * width] = a + delta;
    }
    out[(count - 1) * width] = b;
}

void wind(const double *p, const double *row, double *out) {
    const int count = static_cast<int>(p[0]);
    const int width = static_cast<int>(p[1]) + 3;
    const int active = static_cast<int>(p[2]) + 3;
    const double rate = p[4] / p[5] * p[6];
    // A fixed nut requires fraction-first rounding on the entire bank.
    for (int k = 3; k < width; ++k) {
        const double scale = k == active ? rate : 0.;
        line((row[3] - p[3]) * scale, (row[7] - p[3]) * scale,
             count, width, out + k, width > 4);
    }
}

void interval(const double *p, const double *row, double *out) {
    const int count = static_cast<int>(p[0]);
    const int width = static_cast<int>(p[1]) + 3;
    wind(p, row, out);
    for (int k = 0; k < 3; ++k) {
        line(row[k], row[k + 4], count, width, out + k);
    }
}

bool drive_layout(const PbrNumericJob &j) {
    return layout(j, 7, 4) && valid(j);
}

int interpolate(const PbrNumericJob &j, double *out) {
    if (!drive_layout(j)) return -1;
    const int steps = j.n_input / 4 - 1;
    for (int i = 0; i < steps; ++i) {
        interval(j.params, j.input + i * 4, out + i * (j.n_output / steps));
    }
    return 0;
}

using Vec = Eigen::Vector3d;
using XYZ = Eigen::Map<const Vec>;
struct Frame {
    Vec point;
    Eigen::Matrix3d basis;
};

Frame node_frame(const double *p) {
    const Vec nut = XYZ(p + 6);
    const Vec direction = XYZ(p + 9) - nut;
    const Vec axis = direction.normalized();
    const Vec up = Vec::UnitZ();
    Frame frame;
    frame.point = nut + (p[12] / p[13]) * direction;
    frame.basis.row(0) = axis.transpose();
    frame.basis.row(1) = up.cross(axis).transpose();
    frame.basis.row(2) = up.transpose();
    return frame;
}

bool project(const Frame &frame, const double *p,
             const double *row, double *out) {
    const Eigen::Map<const Eigen::Quaterniond> q(row + 3);
    if (std::abs(q.squaredNorm() - 1.) > 1e-4) return false;
    const Vec tip = XYZ(row) + q * XYZ(p) - XYZ(p + 3);
    const Vec local = tip.cwiseProduct(Vec(-1, -1, 1)) - frame.point;
    // Match the fused planar dot product used by independent pose audits.
    for (int k = 0; k < 2; ++k) {
        out[k] = std::fma(frame.basis(k, 0), local.x(),
                          frame.basis(k, 1) * local.y());
    }
    out[2] = local.z();
    return true;
}

bool project_all(const PbrNumericJob &j, double *out) {
    const auto frame = node_frame(j.params);
    for (int i = 0; i < j.n_input / 8; ++i) {
        const auto row = j.input + 8 * i;
        if (!project(frame, j.params, row, out + 3 * i)) return false;
    }
    return true;
}

int poses(const PbrNumericJob &j, double *out) {
    if (!layout(j, 14, 8)) return -1;
    const auto p = j.params;
    if (!all_true({j.n_output == j.n_input / 8 * 3, p[13] > 0,
                   in_range(p[12], 0, p[13])})) return -1;
    return -static_cast<int>(!project_all(j, out));
}

NumericRegistration samples(400, interpolate);
NumericRegistration tips(401, poses);

}  // namespace
}  // namespace pbr
