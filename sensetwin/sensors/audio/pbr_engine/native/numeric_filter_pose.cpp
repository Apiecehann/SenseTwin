// Keyway release budget and contact-point correction in body coordinates.
#include "job_numeric.hpp"
#include "pbr_common.h"
#include <Eigen/Geometry>

namespace pbr {
namespace {
using Job = PbrNumericJob;
using Q = Eigen::Quaterniond;
using V = Eigen::Vector3d;
using View = Eigen::Map<const V>;

Q rotation(const double *pose) {
    return Eigen::Map<const Q>(pose).normalized();
}

int punch(const Job &d, double *out) {
    if (!all_true({d.n_params == 3, d.n_input == 10,
                   d.n_output == 2})) return -1;
    const auto p = d.params;
    const Q rel = rotation(d.input).conjugate() * rotation(d.input + 4);
    const V face = rel * V::UnitZ();
    const Eigen::Vector2d tilt =
        face.head<2>() * p[0] / std::max(1.e-12, p[2]);
    Eigen::Map<Eigen::Vector2d> xy(out);
    xy = Eigen::Map<const Eigen::Vector2d>(d.input + 8);
    xy -= face.head<2>() * p[1] / 2.;
    xy += p[0] * tilt / (3. + tilt.norm());
    return 0;
}

struct Keyway {
    double radius, reach, mass;
    Eigen::Vector2d socket;
    double kinetic = 0.;
    const double *previous = nullptr;

    double jaw_speed(const double *row, double speed) {
        return row[9] > 0. ? speed : 0.;
    }

    void advance(const double *before, const double *row, double *out) {
        const double dt = row[0] - before[0];
        const V delta = View(row + 2) - View(before + 2);
        const auto last = rotation(before + 5);
        const Eigen::AngleAxisd angle(last.conjugate() * rotation(row + 5));
        const V angular = angle.axis() * angle.angle() / dt;
        const double omega = angular.norm();
        const double speed = radius * omega;
        Eigen::Index axis;
        angular.cwiseAbs().maxCoeff(&axis);
        if (speed > std::abs(row[1])) {
            out[0] = std::copysign(speed, angular[axis]);
        }
        const auto rim = reach * omega;
        const auto next = .5 * mass *
            (delta.squaredNorm() / (dt * dt) + rim * rim);
        out[1] = jaw_speed(row, speed);
        if (row[9] == 0.) {
            const auto power = kinetic - next - mass * 9.81 * delta.z();
            out[2] = std::max(0., power) / dt;
        }
        kinetic = next;
    }

    void step(const double *row, double *out) {
        out[0] = row[1];
        out[1] = 0.;
        out[2] = -1.;
        const auto last = previous;
        previous = row;
        if (Eigen::Map<const Q>(row + 5).norm() == 0.) {
            previous = nullptr;
            kinetic = 0.;
            return;
        }
        if ((View(row + 2).head<2>() - socket).norm() > reach) {
            out[0] = 0.;
            kinetic = 0.;
            return;
        }
        move(last, row, out);
    }

    void move(const double *last, const double *row, double *out) {
        if (last) advance(last, row, out);
    }
};

int keyway(const Job &d, double *out) {
    const int n = d.n_input / 10;
    if (!all_true({d.n_params == 5, d.n_input == 10 * n,
                   d.n_output == 3 * n})) return -1;
    const auto p = d.params;
    Keyway state{p[0], p[1], p[2], {p[3], p[4]}};
    for (int i = 0; i < n; ++i) {
        state.step(d.input + 10 * i, out + 3 * i);
    }
    return 0;
}

NumericRegistration punch_kernel(667, punch);
NumericRegistration keyway_kernel(668, keyway);
}  // namespace
}  // namespace pbr
