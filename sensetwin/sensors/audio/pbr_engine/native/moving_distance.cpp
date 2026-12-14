// FP64 posed geometry and retarded root solving for batched moving sources.
#include "moving_distance.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "moving_pose.h"
#include "pbr_parallel.h"

namespace pbr {
namespace {

constexpr double kAirSpeed = 343.0;
constexpr double kTimeTolerance = 1.0e-10 / 48'000.0;
constexpr int kFixedPointLimit = 32;
constexpr int kBisectionLimit = 64;

double positive_clamped(double value, double minimum) {
    if (!std::isfinite(value) || value <= 0.0) return -1.0;
    return std::max(value, minimum);
}

double geometry(const PbrMovingDistanceJob &job, const Vec3 &point,
                const Vec3 &receiver, double sample_rate, double now,
                double emission, double minimum) {
    const Pose pose = pose_at(job.pose_track, job.n_poses, emission,
                              sample_rate);
    const Vec3 local = rotate_inverse(subtract(receiver, pose.position),
                                      pose.rotation);
    const Vec3 offset = subtract(local, point);
    const double squared = offset.x * offset.x + offset.y * offset.y
        + offset.z * offset.z;
    if (squared <= 0.0 || !std::isfinite(squared)) return -1.0;
    return positive_clamped(std::sqrt(squared), minimum);
}

bool converged(double now, double retarded, double distance) {
    return std::abs(now - retarded - distance / kAirSpeed) < kTimeTolerance;
}

struct Root {
    double distance;
    double retarded;
    bool pending;
};

Root fixed_point(const PbrMovingDistanceJob &job, const Vec3 &point,
                 const Vec3 &receiver, double sample_rate, double now,
                 double current, double minimum) {
    double retarded = now - current / kAirSpeed;
    double distance = positive_clamped(geometry(
        job, point, receiver, sample_rate, now, retarded, minimum), minimum);
    for (int iteration = 0; iteration < kFixedPointLimit; ++iteration) {
        if (converged(now, retarded, distance)) {
            return {distance, retarded, false};
        }
        if (distance <= 0.0) return {distance, retarded, true};
        const double updated = now - distance / kAirSpeed;
        if (std::abs(updated - retarded) < kTimeTolerance) {
            return {distance, retarded, false};
        }
        retarded = updated;
        distance = positive_clamped(geometry(
            job, point, receiver, sample_rate, now,
            retarded, minimum), minimum);
    }
    return {distance, retarded, !converged(now, retarded, distance)};
}

double residual(const PbrMovingDistanceJob &job, const Vec3 &point,
                const Vec3 &receiver, double sample_rate, double now,
                double distance, double minimum) {
    const double actual = positive_clamped(geometry(
        job, point, receiver, sample_rate, now,
        now - distance / kAirSpeed, minimum), minimum);
    return distance - actual;
}

bool valid_bracket(const PbrMovingDistanceJob &job, const Vec3 &point,
                   const Vec3 &receiver, double sample_rate, double now,
                   double low, double high, double minimum) {
    const double tolerance = 1.0e-12 * std::max(1.0, high);
    const double lower = residual(job, point, receiver, sample_rate, now,
                                  low, minimum);
    const double upper = residual(job, point, receiver, sample_rate, now,
                                  high, minimum);
    return lower <= tolerance && upper >= -tolerance;
}

Root bisect(const PbrMovingDistanceJob &job, const Vec3 &point,
            const Vec3 &receiver, double sample_rate, double now,
            double current, double ratio, double travel, double minimum) {
    double low = 0.0;
    double high = current + travel;
    if (ratio < 1.0) {
        low = current / (1.0 + ratio);
        high = current / (1.0 - ratio);
    }
    if (!valid_bracket(job, point, receiver, sample_rate, now,
                       low, high, minimum)) {
        return {-1.0, now, true};
    }
    for (int iteration = 0; iteration < kBisectionLimit; ++iteration) {
        const double middle = 0.5 * (low + high);
        const double value = residual(job, point, receiver, sample_rate,
                                      now, middle, minimum);
        if (value <= 0.0) low = middle;
        else high = middle;
    }
    const double distance = 0.5 * (low + high);
    return {distance, now - distance / kAirSpeed, false};
}

bool valid_result(double now, double retarded, double distance) {
    if (distance <= 0.0 || !std::isfinite(distance)) return false;
    const double error = std::abs(now - retarded - distance / kAirSpeed);
    const double tolerance = kTimeTolerance
        + 32.0 * std::numeric_limits<double>::epsilon()
        * std::max(1.0, std::abs(now));
    return std::isfinite(error) && error < tolerance;
}

bool valid_input(double current, double ratio, double travel) {
    return current > 0.0 && std::isfinite(current) && std::isfinite(ratio)
        && ratio >= 0.0 && std::isfinite(travel) && travel >= 0.0;
}

Root solve(const PbrMovingDistanceJob &job, const Vec3 &point,
           const Vec3 &receiver, double sample_rate, double now,
           double current, double ratio, double travel, double minimum) {
    Root root = fixed_point(job, point, receiver, sample_rate, now,
                            current, minimum);
    if (!root.pending) return root;
    return bisect(job, point, receiver, sample_rate, now,
                  current, ratio, travel, minimum);
}

void solve_item(const PbrMovingDistanceJob &job, size_t item,
                double sample_rate, double *distances, int32_t *flags) {
    const size_t node = item % static_cast<size_t>(job.n_nodes);
    const size_t sample = item / static_cast<size_t>(job.n_nodes);
    const size_t index = node * static_cast<size_t>(job.n_samples) + sample;
    const double *point_row = job.points + node * 3;
    const double *receiver_row = job.receivers + sample * 3;
    const Vec3 point{point_row[0], point_row[1], point_row[2]};
    const Vec3 receiver{receiver_row[0], receiver_row[1], receiver_row[2]};
    const double current = job.current[index];
    const double ratio = job.ratios[sample];
    const double travel = job.travel[sample];
    distances[index] = std::numeric_limits<double>::quiet_NaN();
    flags[index] = 1;
    if (!valid_input(current, ratio, travel)
        || !std::isfinite(job.times[sample])
        || !finite(point) || !finite(receiver)) {
        return;
    }
    const Root root = solve(job, point, receiver, sample_rate,
                            job.times[sample], current, ratio, travel,
                            job.minimum_distance);
    if (root.pending || !valid_result(job.times[sample], root.retarded,
                                      root.distance)) {
        return;
    }
    distances[index] = root.distance;
    flags[index] = 0;
}

}  // namespace

int execute_moving_distance(const PbrMovingDistanceJob &job, double sample_rate,
                            double *distances, int32_t *flags) {
    if (!std::isfinite(sample_rate) || sample_rate <= 0.0) return -1;
    const size_t nodes = static_cast<size_t>(job.n_nodes);
    const size_t count = nodes * static_cast<size_t>(job.n_samples);
    ParallelRuntime::instance().run_range(count, [&](size_t item) {
        solve_item(job, item, sample_rate, distances, flags);
    });
    return 0;
}

}  // namespace pbr
