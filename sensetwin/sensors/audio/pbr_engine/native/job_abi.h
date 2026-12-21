// Unified synchronous native job ABI. This header is valid C and C++.
#ifndef SENSETWIN_PBR_JOB_ABI_H
#define SENSETWIN_PBR_JOB_ABI_H

#include <stdint.h>
#include "pbr_moving_job.h"

#ifdef __cplusplus
extern "C" {
#endif

#include "pbr_export.h"
#include "pbr_shared_job.h"
#include "reconstruction_job.h"
#include "string_job.h"

#ifndef PBR_FIXED_PARALLELISM
#define PBR_FIXED_PARALLELISM 8
#endif

#define PBR_SUMMARY_SIZE 10
#define PBR_EVENT_ROW_SIZE 6
#define PBR_MODE_ROW_SIZE 4

typedef enum PbrJobKind {
    PBR_JOB_PREPARE_IMPACT_PULSES = 0,
    PBR_JOB_IMPACT = 1,
    PBR_JOB_PULSE_BANK = 2,
    PBR_JOB_CONTINUOUS_BANK = 3,
    PBR_JOB_FORCED_AUDIO = 4,
    PBR_JOB_MODAL_ENERGY = 5,
    PBR_JOB_FORCED_ENERGY = 6,
    PBR_JOB_FORCED_SUMMARY = 7,
    PBR_JOB_FORCED_CHECKPOINTS = 8,
    PBR_JOB_SDT_FLUID = 9,
    PBR_JOB_SDT_LUGRE = 10,
    PBR_JOB_FORCED_SPARSE_SUMMARY = 11,
    PBR_JOB_MOVING_DISTANCE = 12,
    PBR_JOB_SHARED_WORK = 13,
    PBR_JOB_STRING = 14,
    PBR_JOB_PORT_WORK = 15,
    PBR_JOB_PORT_INTERVAL = 16,
    PBR_JOB_RECONSTRUCTION = 17,
    PBR_JOB_LINEAR_INTERVAL = 18,
    PBR_JOB_KIND_COUNT = 19
} PbrJobKind;

typedef struct PbrPreparePulsesJob {
    const double *events;
    int32_t n_events;
    double *out_pulses;
    double *out_derivatives;
    int32_t pulse_stride;
    int32_t n_samples;
} PbrPreparePulsesJob;
typedef struct PbrImpactJob {
    const double *modes_a;
    int32_t n_modes_a;
    const double *quad_a;
    const double *pickup_a;
    const double *modes_b;
    int32_t n_modes_b;
    const double *quad_b;
    const double *pickup_b;
    const double *listener_real_a;
    const double *listener_imag_a;
    const double *listener_real_b;
    const double *listener_imag_b;
    int32_t listener_stride;
    int32_t listener_readout;
    const double *events;
    int32_t n_events;
    const double *seating_decay;
    double *out_audio;
    double *out_force;
    double *out_dforce_dt;
    double *out_event_force;
    double *out_event_dforce_dt;
    int32_t pulse_stride;
    int32_t n_samples;
} PbrImpactJob;
typedef struct PbrPulseBankJob {
    const double *modes;
    int32_t n_modes;
    const double *quad;
    const double *listener_real;
    const double *listener_imag;
    int32_t listener_stride;
    const double *pickup;
    const double *events;
    int32_t n_events;
    const double *seating_decay;
    const double *pulses;
    int32_t pulse_stride;
    double *out_audio;
    int32_t n_samples;
} PbrPulseBankJob;
typedef struct PbrContinuousBankJob {
    const double *modes;
    int32_t n_modes;
    const double *quad;
    const double *listener_real;
    const double *listener_imag;
    int32_t listener_stride;
    const double *drive_tracks;
    double *out_audio;
    int32_t n_samples;
} PbrContinuousBankJob;

typedef struct PbrForcedAudioJob {
    const double *modes;
    int32_t n_modes;
    const double *quad;
    const double *initial_q;
    const double *initial_v;
    const double *listener_real;
    const double *listener_imag;
    int32_t listener_stride;
    const double *forcing_tracks;
    double *out_audio;
    double *final_q;
    double *final_v;
    int32_t n_samples;
} PbrForcedAudioJob;
typedef struct PbrModalEnergyJob {
    const double *modes;
    int32_t n_modes;
    const double *quad;
    const double *radiation_resistance;
    const double *drive_tracks;
    double *out_energy;
    double *out_input_work;
    double *out_radiated_energy;
    double *out_nonradiative_loss;
    double *out_balance_residual;
    int32_t n_samples;
} PbrModalEnergyJob;
typedef struct PbrForcedEnergyJob {
    const double *modes;
    int32_t n_modes;
    const double *quad;
    const double *initial_q;
    const double *initial_v;
    const double *radiation_resistance;
    const double *forcing_tracks;
    double *out_energy;
    double *out_input_work;
    double *out_radiated_energy;
    double *out_nonradiative_loss;
    double *out_balance_residual;
    int32_t n_samples;
} PbrForcedEnergyJob;

typedef struct PbrForcedSummaryJob {
    const double *modes;
    int32_t n_modes;
    const double *quad;
    const double *initial_q;
    const double *initial_v;
    const double *radiation_resistance;
    const double *forcing_tracks;
    const double *allowance_tracks;
    double *out_summary;
    int32_t n_samples;
} PbrForcedSummaryJob;
typedef struct PbrForcedCheckpointsJob {
    const double *modes;
    int32_t n_modes;
    const double *quad;
    const double *initial_q;
    const double *initial_v;
    const double *radiation_resistance;
    const double *forcing_tracks;
    const double *allowance_tracks;
    double *out_summary;
    int32_t n_samples;
    const int32_t *checkpoints;
    int32_t n_checkpoints;
    double *out_checkpoint_work;
} PbrForcedCheckpointsJob;

// Sparse intervals share state; gaps skip dense drive. Summary matches dense.
typedef struct PbrForcedSparseSummaryJob {
    const double *modes;
    int32_t n_modes;
    const double *quad;
    const double *initial_q;
    const double *initial_v;
    const double *radiation_resistance;
    const double *forcing_tracks;
    const double *allowance_tracks;
    const int32_t *interval_offsets;
    const int32_t *interval_lengths;
    double *out_summary;
    int32_t n_intervals;
    int32_t n_drive_samples;
    int32_t tail_samples;
} PbrForcedSparseSummaryJob;
typedef struct PbrFluidJob {
    const double *power_w;
    const double *aux_power_w;
    const double *flow_mod;
    const double *bubble_rate_hz;
    const double *fill_fraction;
    double min_radius_m;
    double max_radius_m;
    double exp_radius;
    double rise_factor;
    double viscosity_cst;
    double shear_gain;
    double bubble_gain;
    double cup_height_m;
    double cup_radius_m;
    double cup_q;
    double cup_mix;
    const double *drop_times_s;
    const double *drop_radii_m;
    const double *drop_amps;
    int32_t n_drops;
    uint64_t seed;
    double *out_audio;
    int32_t n_samples;
} PbrFluidJob;
typedef struct PbrLugreJob {
    const double *frequency_hz;
    const double *rt60_s;
    const double *modal_mass_kg;
    const double *gains;
    int32_t n_modes;
    double k_static;
    double k_dynamic;
    double stribeck_vel;
    double break_away;
    double bristle_stiffness;
    double bristle_dissipation;
    double viscosity;
    double noisiness;
    uint64_t seed;
    const double *slip_vel_m_s;
    const double *normal_force_n;
    double *out_audio;
    int32_t n_samples;
} PbrLugreJob;
typedef union PbrJobData {
    PbrPreparePulsesJob prepare_pulses;
    PbrImpactJob impact;
    PbrPulseBankJob pulse_bank;
    PbrContinuousBankJob continuous_bank;
    PbrForcedAudioJob forced_audio;
    PbrModalEnergyJob modal_energy;
    PbrForcedEnergyJob forced_energy;
    PbrForcedSummaryJob forced_summary;
    PbrForcedCheckpointsJob forced_checkpoints;
    PbrForcedSparseSummaryJob forced_sparse_summary;
    PbrFluidJob fluid;
    PbrLugreJob lugre;
    PbrMovingDistanceJob moving_distance;
    PbrSharedWorkJob shared_work;
    PbrStringJob string;
    PbrPortWorkJob port_work;
    PbrPortIntervalJob port_interval;
    PbrReconstructionJob reconstruction;
    PbrLinearIntervalJob linear_interval;
} PbrJobData;

typedef struct PbrJob {
    int32_t kind;
    double sample_rate;
    PbrJobData data;
} PbrJob;

typedef struct PbrBatchOptions {
    int32_t parallelism;
    int32_t abi_version;
} PbrBatchOptions;

// Version 2 requires forced-audio final state; other versions reject early.
#define PBR_JOB_ABI_VERSION 2

// Status: 0 success; -1 invalid/unsupported/alias/scratch rejection;
// -2 invalid native content/state or non-finite result; -3 contact pulse
// integration failure; -99 escaping C++ allocation/worker exception.
// Batch return is the lowest-index nonzero status. Preflight rejection
// sets every descriptor to -1; execution keeps each job's own status.
// Inputs are read-only and borrowed only for this synchronous call. No pointer
// is retained. Output/input overlap and partial output/output overlap reject
// the batch; exact output ranges may be shared and commit in descriptor
// order. Pure SDT batches require one common sample rate and run
// under one session. Audio jobs are additive; impact, pulse-table, SDT audio
// and all metadata jobs replace their outputs. Statuses are the only
// diagnostic writes on failure; user payload buffers are never published.
PBR_ABI int sdt_pbr_run_jobs(const PbrJob *jobs, int n_jobs,
                             const PbrBatchOptions *options,
                             int32_t *statuses);
#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // SENSETWIN_PBR_JOB_ABI_H
