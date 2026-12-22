// Typed descriptor execution; all outputs point at transactional temporaries.
#include "job_execute.h"
#include "job_numeric.hpp"

#include "continuous_bank.h"
#include "forced_bank.h"
#include "job_layout.h"
#include "shared_job.hpp"
#include "string_layout.hpp"
#include "port_layout.hpp"
#include "reconstruction.hpp"
#include "modal_energy.h"
#include "moving_distance.h"
#include "principled_kernel.h"

#ifdef PBR_WITH_SDT
#include "sdt_jobs.h"
#endif

namespace pbr {
namespace {

int execute_prepare(const PbrJob &job, double *const *out, size_t budget) {
    const auto &d = job.data.prepare_pulses;
    return prepare_principled_impact_pulses_impl(
        d.events, d.n_events, job.sample_rate, out[0], out[1],
        d.pulse_stride, d.n_samples, budget);
}

int execute_impact(const PbrJob &job, double *const *out, size_t budget) {
    const auto &d = job.data.impact;
    return render_principled_impacts_impl(
        d.modes_a, d.n_modes_a, d.quad_a, d.pickup_a,
        d.modes_b, d.n_modes_b, d.quad_b, d.pickup_b,
        d.events, d.n_events, d.seating_decay, job.sample_rate,
        out[0], out[1], out[2], out[3], out[4], d.pulse_stride, d.n_samples,
        d.listener_real_a, d.listener_imag_a,
        d.listener_real_b, d.listener_imag_b, d.listener_stride,
        d.listener_readout != 0, budget);
}

int execute_pulse_bank(const PbrJob &job, double *const *out, size_t budget) {
    const auto &d = job.data.pulse_bank;
    return render_principled_bank_from_pulses_impl(
        d.modes, d.n_modes, d.quad, d.listener_real, d.listener_imag,
        d.listener_stride, d.pickup, d.events, d.n_events, d.seating_decay,
        job.sample_rate, out[0], d.pulses, d.pulse_stride, d.n_samples,
        budget);
}

int execute_continuous(const PbrJob &job, double *const *out, size_t budget) {
    const auto &d = job.data.continuous_bank;
    return render_principled_bank_from_tracks_impl(
        d.modes, d.n_modes, d.quad, d.listener_real, d.listener_imag,
        d.listener_stride, d.drive_tracks, job.sample_rate, out[0],
        d.n_samples, budget);
}

int execute_forced_audio(const PbrJob &job, double *const *out,
                         size_t budget) {
    const auto &d = job.data.forced_audio;
    return render_principled_bank_from_forcing_impl(
        d.modes, d.n_modes, d.quad, d.initial_q, d.initial_v,
        d.listener_real, d.listener_imag, d.listener_stride, d.forcing_tracks,
        job.sample_rate, out[0], out[1], out[2], d.n_samples, budget);
}

int execute_modal_energy(const PbrJob &job, double *const *out,
                         size_t budget) {
    const auto &d = job.data.modal_energy;
    return measure_principled_modal_energy_impl(
        d.modes, d.n_modes, d.quad, d.radiation_resistance, d.drive_tracks,
        job.sample_rate, out[0], out[1], out[2], out[3], out[4], d.n_samples,
        budget, true);
}

int execute_forced_energy(const PbrJob &job, double *const *out,
                          size_t budget) {
    const auto &d = job.data.forced_energy;
    return measure_principled_modal_energy_forced_impl(
        d.modes, d.n_modes, d.quad, d.initial_q, d.initial_v,
        d.radiation_resistance, d.forcing_tracks, job.sample_rate,
        out[0], out[1], out[2], out[3], out[4], d.n_samples, budget, true);
}

int execute_summary(const PbrJob &job, double *const *out, size_t budget) {
    const auto &d = job.data.forced_summary;
    return measure_principled_modal_energy_forced_summary_impl(
        d.modes, d.n_modes, d.quad, d.initial_q, d.initial_v,
        d.radiation_resistance, d.forcing_tracks, d.allowance_tracks,
        job.sample_rate, out[0], d.n_samples, budget);
}

int execute_checkpoints(const PbrJob &job, double *const *out, size_t budget) {
    const auto &d = job.data.forced_checkpoints;
    return measure_forced_summary_checkpoints_impl(
        d.modes, d.n_modes, d.quad, d.initial_q, d.initial_v,
        d.radiation_resistance, d.forcing_tracks, d.allowance_tracks,
        job.sample_rate, out[0], d.n_samples, d.checkpoints,
        d.n_checkpoints, out[1], budget);
}

int execute_sparse_summary(const PbrJob &job, double *const *out,
                           size_t budget) {
    const auto &d = job.data.forced_sparse_summary;
    return measure_principled_modal_energy_sparse_summary_impl(
        d.modes, d.n_modes, d.quad, d.initial_q, d.initial_v,
        d.radiation_resistance, d.forcing_tracks, d.allowance_tracks,
        d.interval_offsets, d.interval_lengths, d.n_intervals,
        d.n_drive_samples, d.tail_samples, job.sample_rate, out[0], budget);
}

int execute_fluid(const PbrJob &job, double *const *out, size_t budget) {
    (void)budget;
#ifdef PBR_WITH_SDT
    return execute_sdt_fluid_job(job, out[0]);
#else
    (void)job;
    (void)out;
    return -1;
#endif
}

int execute_lugre(const PbrJob &job, double *const *out, size_t budget) {
    (void)budget;
#ifdef PBR_WITH_SDT
    return execute_sdt_lugre_job(job, out[0]);
#else
    (void)job;
    (void)out;
    return -1;
#endif
}

int execute_moving(const PbrJob &job, double *const *out, size_t budget) {
    (void)budget;
    const auto &d = job.data.moving_distance;
    return execute_moving_distance(d, job.sample_rate, out[0],
                                   reinterpret_cast<int32_t *>(out[1]));
}

using Executor = int (*)(const PbrJob &, double *const *, size_t);

constexpr Executor kExecutors[] = {
    execute_prepare, execute_impact, execute_pulse_bank,
    execute_continuous, execute_forced_audio, execute_modal_energy,
    execute_forced_energy, execute_summary, execute_checkpoints,
    execute_fluid, execute_lugre, execute_sparse_summary, execute_moving,
    execute_shared, execute_string, execute_port, execute_interval,
    execute_reconstruction, execute_linear, execute_nonlinear,
    execute_string, execute_numeric,
};

}  // namespace

int execute_job(const PbrJob &job, double *const *outputs,
                size_t scratch_budget) {
    if (!valid_job_kind(job.kind)) return -1;
    const auto execute = kExecutors[static_cast<size_t>(job.kind)];
    return execute(job, outputs, scratch_budget);
}

}  // namespace pbr
