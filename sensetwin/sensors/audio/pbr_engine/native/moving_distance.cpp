// FP64 posed geometry and retarded root solving for batched moving sources.
#include "moving_distance.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "moving_pose.h"
#include "moving_distance_reuse.h"
#include "moving_distance_checks.h"
#include "pbr_parallel.h"

namespace pbr {
namespace {

using moving_detail::fixed_receiver;
using moving_detail::reused_cell;
using moving_detail::store_cell;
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

bool settled(double now, double retarded, double distance) {
    return converged(now, retarded, distance)
        || std::abs(now - distance / kAirSpeed - retarded) < kTimeTolerance;
}

Root iterate_fixed_point(const PbrMovingDistanceJob &job, const Vec3 &point,
                         const Vec3 &receiver, double sample_rate, double now,
                         double retarded, double distance, double minimum) {
    for (int iteration = 0; iteration < kFixedPointLimit; ++iteration) {
        if (distance <= 0.0) return {distance, retarded, true};
        if (settled(now, retarded, distance)) {
            return {distance, retarded, false};
        }
        retarded = now - distance / kAirSpeed;
        distance = geometry(
            job, point, receiver, sample_rate, now, retarded, minimum);
    }
    return {distance, retarded, !settled(now, retarded, distance)};
}

Root fixed_point(const PbrMovingDistanceJob &job, const Vec3 &point,
                 const Vec3 &receiver, double sample_rate, double now,
                 double current, double minimum) {
    const double retarded = now - current / kAirSpeed;
    const double distance = geometry(
        job, point, receiver, sample_rate, now, retarded, minimum);
    return iterate_fixed_point(job, point, receiver, sample_rate, now,
                               retarded, distance, minimum);
}

double residual(const PbrMovingDistanceJob &job, const Vec3 &point,
                const Vec3 &receiver, double sample_rate, double now,
                double distance, double minimum) {
    const double actual = geometry(
        job, point, receiver, sample_rate, now,
        now - distance / kAirSpeed, minimum);
    return distance - actual;
}

bool valid_endpoints(const PbrMovingDistanceJob &job, const Vec3 &point,
                     const Vec3 &receiver, double sample_rate, double now,
                     double low, double high, double minimum) {
    const double lower = geometry(
        job, point, receiver, sample_rate, now, now - low / kAirSpeed,
        minimum);
    const double upper = geometry(
        job, point, receiver, sample_rate, now, now - high / kAirSpeed,
        minimum);
    return lower > 0.0 && upper > 0.0;
}

bool valid_bracket(const PbrMovingDistanceJob &job, const Vec3 &point,
                   const Vec3 &receiver, double sample_rate, double now,
                   double low, double high, double minimum) {
    if (!valid_endpoints(job, point, receiver, sample_rate, now,
                         low, high, minimum)) return false;
    const double tolerance = 1.0e-12 * std::max(1.0, high);
    const double lower = residual(job, point, receiver, sample_rate, now,
                                  low, minimum);
    const double upper = residual(job, point, receiver, sample_rate, now,
                                  high, minimum);
    return lower <= tolerance && upper >= -tolerance;
}

struct Bracket {
    double low;
    double high;
};

Bracket bracket_limits(double current, double ratio, double travel) {
    if (ratio >= 1.0) return {0.0, current + travel};
    return {current / (1.0 + ratio), current / (1.0 - ratio)};
}

Root bisect(const PbrMovingDistanceJob &job, const Vec3 &point,
            const Vec3 &receiver, double sample_rate, double now,
            double current, double ratio, double travel, double minimum) {
    const Bracket bracket = bracket_limits(current, ratio, travel);
    double low = bracket.low;
    double high = bracket.high;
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

bool positive_finite(double value) {
    return value > 0.0 && std::isfinite(value);
}

double result_tolerance(double now) {
    return kTimeTolerance
        + 32.0 * std::numeric_limits<double>::epsilon()
        * std::max(1.0, std::abs(now));
}

bool valid_result(double now, double retarded, double distance) {
    if (!positive_finite(distance)) return false;
    const double error = std::abs(now - retarded - distance / kAirSpeed);
    return std::isfinite(error) && error < result_tolerance(now);
}

bool valid_pose_track(const double *track, int count) {
    bool valid = true;
    for (int row = 0; row < count; ++row) {
        const double *pose = track + row * 7;
        for (int axis = 0; axis < 7; ++axis) {
            valid &= std::isfinite(pose[axis]);
        }
        const double norm = std::sqrt(pose[3] * pose[3] + pose[4] * pose[4]
                                      + pose[5] * pose[5] + pose[6] * pose[6]);
        valid &= std::abs(norm - 1.0) <= 1.0e-9;
    }
    return valid;
}

bool nonnegative_finite(double value) {
    return value >= 0.0 && std::isfinite(value);
}

bool valid_input(double current, double ratio, double travel) {
    return positive_finite(current) && nonnegative_finite(ratio)
        && nonnegative_finite(travel);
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

bool valid_positions(const Vec3 &point, const Vec3 &receiver) {
    return finite(point) && finite(receiver);
}

bool valid_item(const PbrMovingDistanceJob &job, size_t index, size_t sample,
                const Vec3 &point, const Vec3 &receiver) {
    return valid_input(job.current[index], job.ratios[sample],
                       job.travel[sample])
        && std::isfinite(job.times[sample])
        && valid_positions(point, receiver);
}

bool valid_root(const PbrMovingDistanceJob &job, const Vec3 &point,
                const Vec3 &receiver, double sample_rate, double now,
                const Root &root) {
    const double final_distance = geometry(
        job, point, receiver, sample_rate, now, root.retarded,
        job.minimum_distance);
    return !root.pending && final_distance > 0.0
        && valid_result(now, root.retarded, root.distance);
}

void commit_root(const PbrMovingDistanceJob &job, const Vec3 &point,
                 const Vec3 &receiver, double sample_rate, double now,
                 size_t index, const Root &root, double *distances,
                 int32_t *flags) {
    if (!valid_root(job, point, receiver, sample_rate, now, root)) return;
    distances[index] = root.distance;
    flags[index] = 0;
}

void solve_item(const PbrMovingDistanceJob &job, size_t node, size_t sample,
                double sample_rate, double *distances, int32_t *flags,
                MovingDistanceReuse *reuse) {
    const size_t index = node * static_cast<size_t>(job.n_samples) + sample;
    const double *point_row = job.points + node * 3;
    const double *receiver_row = job.receivers + sample * 3;
    const Vec3 point{point_row[0], point_row[1], point_row[2]};
    const Vec3 receiver{receiver_row[0], receiver_row[1], receiver_row[2]};
    distances[index] = std::numeric_limits<double>::quiet_NaN();
    flags[index] = 1;
    if (!valid_item(job, index, sample, point, receiver)) return;
    if (reused_cell(reuse, job, index, sample, sample_rate,
                    &distances[index], &flags[index])) return;
    const Root root = solve(job, point, receiver, sample_rate,
                            job.times[sample], job.current[index],
                            job.ratios[sample], job.travel[sample],
                            job.minimum_distance);
    commit_root(job, point, receiver, sample_rate, job.times[sample], index,
                root, distances, flags);
    store_cell(reuse, job, root.retarded, sample_rate, index, distances,
               flags);
}

void render_fixed_receiver(const PbrMovingDistanceJob &job, double sample_rate,
                           size_t nodes, size_t samples, double *distances,
                           int32_t *flags) {
    const size_t width = std::max(size_t{1}, (nodes + 7) / 8);
    ParallelRuntime::instance().run_range((nodes + width - 1) / width,
        [&](size_t block) {
            for (size_t node = block * width;
                 node < std::min(nodes, (block + 1) * width); ++node) {
                MovingDistanceReuse reuse;
                for (size_t sample = 0; sample < samples; ++sample) {
                    solve_item(job, node, sample, sample_rate, distances,
                               flags, &reuse);
                }
            }
        });
}

void render_moving_receiver(const PbrMovingDistanceJob &job, double sample_rate,
                            size_t nodes, size_t samples, double *distances,
                            int32_t *flags) {
    ParallelRuntime::instance().run_range(nodes * samples, [&](size_t item) {
        solve_item(job, item % nodes, item / nodes, sample_rate, distances,
                   flags, nullptr);
    });
}

bool valid_execution(const PbrMovingDistanceJob &job, double sample_rate) {
    return std::isfinite(sample_rate) && sample_rate > 0.0
        && valid_pose_track(job.pose_track, job.n_poses);
}

}  // namespace

int execute_moving_distance(const PbrMovingDistanceJob &job, double sample_rate,
                            double *distances, int32_t *flags) {
    if (!valid_execution(job, sample_rate)) return -1;
    const size_t nodes = static_cast<size_t>(job.n_nodes);
    const size_t samples = static_cast<size_t>(job.n_samples);
    if (fixed_receiver(job)) {
        render_fixed_receiver(job, sample_rate, nodes, samples, distances,
                              flags);
    } else {
        render_moving_receiver(job, sample_rate, nodes, samples, distances,
                               flags);
    }
    return 0;
}
}  // namespace pbr
