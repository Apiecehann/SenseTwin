// Endpoint-clamped position interpolation and shortest-arc quaternion slerp.
#include "moving_pose.h"

#include <algorithm>
#include <cmath>

namespace pbr {
namespace {

constexpr int kPoseWidth = 7;

Vec3 cross(const Vec3 &a, const Vec3 &b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z,
            a.x * b.y - a.y * b.x};
}

Quat quat_at(const double *row) {
    const double norm = std::sqrt(row[3] * row[3] + row[4] * row[4]
                                  + row[5] * row[5] + row[6] * row[6]);
    const double inverse = 1.0 / norm;
    return {row[3] * inverse, row[4] * inverse,
            row[5] * inverse, row[6] * inverse};
}

bool same_rotation(const Quat &a, const Quat &b) {
    bool same = true;
    bool flipped = true;
    const double left[] = {a.x, a.y, a.z, a.w};
    const double right[] = {b.x, b.y, b.z, b.w};
    for (int axis = 0; axis < 4; ++axis) {
        same = same && left[axis] == right[axis];
        flipped = flipped && left[axis] == -right[axis];
    }
    return same || flipped;
}

double dot(const Quat &a, const Quat &b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

Quat multiply(Quat q, double scale) {
    return {q.x * scale, q.y * scale, q.z * scale, q.w * scale};
}

Quat add(const Quat &a, const Quat &b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w};
}

Quat normalize(Quat q) {
    return multiply(q, 1.0 / std::sqrt(dot(q, q)));
}

Quat slerp_general(const Quat &start, const Quat &end, double fraction) {
    const double sign = dot(start, end) < 0.0 ? -1.0 : 1.0;
    const Quat aligned = multiply(end, sign);
    const double cosine = std::max(-1.0, std::min(1.0, dot(start, aligned)));
    const double omega = std::acos(cosine);
    const double sine = std::sin(omega);
    if (std::abs(sine) < 1.0e-12) {
        return normalize(add(
            multiply(start, 1.0 - fraction),
            multiply(aligned, fraction)));
    }
    return normalize(add(
        multiply(start, std::sin((1.0 - fraction) * omega)),
        multiply(aligned, std::sin(fraction * omega))));
}

Quat slerp(const Quat &start, const Quat &end, double fraction) {
    if (same_rotation(start, end)) return start;
    fraction = std::max(0.0, std::min(1.0, fraction));
    if (fraction <= 0.0) return start;
    if (fraction >= 1.0) return end;
    return slerp_general(start, end, fraction);
}

bool constant_pose(const double *start, const double *end) {
    for (int axis = 0; axis < kPoseWidth; ++axis) {
        if (start[axis] != end[axis]) return false;
    }
    return true;
}

double snapped_sample(double sample) {
    const double nearest = std::nearbyint(sample);
    return std::abs(sample - nearest) <= 1.0e-9 ? nearest : sample;
}

int segment_index(int count, double sample) {
    int low = 0;
    int high = count;
    while (low < high) {
        const int middle = low + (high - low) / 2;
        if (sample < static_cast<double>(middle)) high = middle;
        else low = middle + 1;
    }
    return std::max(0, std::min(low - 1, count - 2));
}

Vec3 interpolate_position(const double *start, const double *end,
                          double fraction) {
    return {start[0] + (end[0] - start[0]) * fraction,
            start[1] + (end[1] - start[1]) * fraction,
            start[2] + (end[2] - start[2]) * fraction};
}

}  // namespace

int pose_segment(int count, double sample) {
    return segment_index(count, sample);
}

Vec3 subtract(const Vec3 &a, const Vec3 &b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

Vec3 rotate_inverse(Vec3 value, const Quat &q) {
    const Vec3 vector{q.x, q.y, q.z};
    const Vec3 first = cross(vector, value);
    const Vec3 second = cross(vector, first);
    return {value.x - 2.0 * q.w * first.x + 2.0 * second.x,
            value.y - 2.0 * q.w * first.y + 2.0 * second.y,
            value.z - 2.0 * q.w * first.z + 2.0 * second.z};
}

bool finite(const Vec3 &value) {
    return std::isfinite(value.x) && std::isfinite(value.y)
        && std::isfinite(value.z);
}

Pose pose_at(const double *track, int count, double emission,
             double sample_rate) {
    if (count == 1) {
        return {{track[0], track[1], track[2]}, quat_at(track)};
    }
    const double sample = std::max(0.0, std::min(
        static_cast<double>(count - 1),
        snapped_sample(emission * sample_rate)));
    const int index = pose_segment(count, sample);
    const double *start = track + index * kPoseWidth;
    const double *end = start + kPoseWidth;
    if (constant_pose(start, end)) {
        return {{start[0], start[1], start[2]}, quat_at(start)};
    }
    const double fraction = sample - index;
    return {interpolate_position(start, end, fraction),
            slerp(quat_at(start), quat_at(end), fraction)};
}

}  // namespace pbr
