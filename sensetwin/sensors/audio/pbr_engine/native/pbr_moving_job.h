// Moving-source posed retarded-distance descriptor (included by job_abi.h).
#ifndef SENSETWIN_PBR_MOVING_JOB_H
#define SENSETWIN_PBR_MOVING_JOB_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Pose rows are [px, py, pz, qx, qy, qz, qw]. Receivers are sampled current
// positions in the same local frame as points and pose translations. Current
// distances are [node, sample]; ratios and travel bounds are per sample. Flags
// use 0 for success and 1 for unresolved/invalid geometry.
typedef struct PbrMovingDistanceJob {
    const double *pose_track;
    int32_t n_poses;
    const double *points;
    int32_t n_nodes;
    const double *receivers;
    int32_t n_samples;
    const double *times;
    const double *current;
    const double *ratios;
    const double *travel;
    double minimum_distance;
    double *out_distances;
    int32_t *out_flags;
} PbrMovingDistanceJob;

#ifdef __cplusplus
}
#endif

#endif  // SENSETWIN_PBR_MOVING_JOB_H
