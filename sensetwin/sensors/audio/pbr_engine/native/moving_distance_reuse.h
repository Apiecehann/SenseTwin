// Exact cell reuse by the constant pose at the retarded emission time.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>

#include "moving_pose.h"

namespace pbr {

class MovingDistanceReuse {
    struct Entry {
        bool valid = false;
        double distance = 0.0;
        double pose[7] = {};
    };

public:
    bool hit(const PbrMovingDistanceJob &job, size_t index, size_t sample,
             double sample_rate, double &distance, int32_t &flag) {
        const int segment = emission_segment(
            job, job.times[sample] - job.current[index] / 343.0, sample_rate);
        if (segment < 0) return false;
        for (const auto &entry : entries_) {
            if (!entry.valid
                || !same_row(entry.pose, job.pose_track + segment * 7)) {
                continue;
            }
            const double retarded = job.times[sample] - entry.distance / 343.0;
            if (emission_segment(job, retarded, sample_rate)
                != segment) continue;
            distance = entry.distance;
            flag = 0;
            return true;
        }
        return false;
    }

    void store(const PbrMovingDistanceJob &job, double emission,
               double sample_rate, double distance, int32_t flag) {
        const int segment = stored_segment(job, emission, sample_rate, flag);
        if (segment < 0) return;
        const double *row = job.pose_track + segment * 7;
        Entry *entry = find_entry(row);
        if (entry == nullptr) {
            entry = &entries_[next_];
            next_ = (next_ + 1) % entries_.size();
        }
        entry->valid = true;
        entry->distance = distance;
        for (int axis = 0; axis < 7; ++axis) entry->pose[axis] = row[axis];
    }

private:
    static int stored_segment(const PbrMovingDistanceJob &job, double emission,
                              double sample_rate, int32_t flag) {
        if (flag != 0) return -1;
        return emission_segment(job, emission, sample_rate);
    }

    Entry *find_entry(const double *row) {
        for (auto &entry : entries_) {
            if (entry.valid && same_row(entry.pose, row)) return &entry;
        }
        return nullptr;
    }

    static bool same_row(const double *first, const double *second) {
        for (int axis = 0; axis < 7; ++axis) {
            if (first[axis] != second[axis]) return false;
        }
        return true;
    }

    static int emission_segment(const PbrMovingDistanceJob &job,
                                double emission, double sample_rate) {
        if (job.n_poses == 1) return 0;
        double sample = std::max(0.0, std::min(
            static_cast<double>(job.n_poses - 1),
            snapped_sample(emission * sample_rate)));
        const int segment = pose_segment(job.n_poses, sample);
        if (sample == std::floor(sample)) return segment;
        const double *row = job.pose_track + segment * 7;
        return same_row(row, row + 7) ? segment : -1;
    }

    static double snapped_sample(double sample) {
        const double nearest = std::nearbyint(sample);
        return std::abs(sample - nearest) <= 1.0e-9 ? nearest : sample;
    }

    std::array<Entry, 4> entries_{};
    size_t next_ = 0;
};

}  // namespace pbr
