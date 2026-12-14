// FP64 endpoint-clamped rigid pose sampling shared by native moving geometry.
#pragma once

namespace pbr {

struct Vec3 {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

struct Quat {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    double w = 1.0;
};

struct Pose {
    Vec3 position;
    Quat rotation;
};

Vec3 subtract(const Vec3 &a, const Vec3 &b);
Vec3 rotate_inverse(Vec3 value, const Quat &q);
bool finite(const Vec3 &value);
Pose pose_at(const double *track, int count, double emission,
             double sample_rate);
int pose_segment(int count, double sample);

}  // namespace pbr
