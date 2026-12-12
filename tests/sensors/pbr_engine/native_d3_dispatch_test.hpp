// Dispatcher scratch-layout and budget-plumbing diagnostics for D3 energy.
#pragma once

#include <algorithm>
#include <array>

#include "job_execute.h"
#include "job_layout.h"
#include "native_d3_test_support.hpp"

namespace d3_dispatch {
namespace {

using d3::Case;
using d3::Outputs;

inline PbrJob modal_job(const Case &c, Outputs &out) {
    PbrJob job{};
    job.kind = PBR_JOB_MODAL_ENERGY;
    job.sample_rate = d3::kRate;
    auto &d = job.data.modal_energy;
    d.modes = c.modes.data();
    d.n_modes = c.n_modes;
    d.quad = c.quad.data();
    d.radiation_resistance = c.radiation.data();
    d.drive_tracks = c.forcing.data();
    d.out_energy = out.values[0].data();
    d.out_input_work = out.values[1].data();
    d.out_radiated_energy = out.values[2].data();
    d.out_nonradiative_loss = out.values[3].data();
    d.out_balance_residual = out.values[4].data();
    d.n_samples = c.n_samples;
    return job;
}

inline PbrJob forced_job(const Case &c, Outputs &out) {
    PbrJob job{};
    job.kind = PBR_JOB_FORCED_ENERGY;
    job.sample_rate = d3::kRate;
    auto &d = job.data.forced_energy;
    d.modes = c.modes.data();
    d.n_modes = c.n_modes;
    d.quad = c.quad.data();
    d.initial_q = c.initial_q.data();
    d.initial_v = c.initial_v.data();
    d.radiation_resistance = c.radiation.data();
    d.forcing_tracks = c.forcing.data();
    d.out_energy = out.values[0].data();
    d.out_input_work = out.values[1].data();
    d.out_radiated_energy = out.values[2].data();
    d.out_nonradiative_loss = out.values[3].data();
    d.out_balance_residual = out.values[4].data();
    d.n_samples = c.n_samples;
    return job;
}

inline PbrJob summary_job(const Case &c, double *summary) {
    PbrJob job{};
    job.kind = PBR_JOB_FORCED_SUMMARY;
    job.sample_rate = d3::kRate;
    auto &d = job.data.forced_summary;
    d.modes = c.modes.data();
    d.n_modes = c.n_modes;
    d.quad = c.quad.data();
    d.initial_q = c.initial_q.data();
    d.initial_v = c.initial_v.data();
    d.radiation_resistance = c.radiation.data();
    d.forcing_tracks = c.forcing.data();
    d.allowance_tracks = c.allowance.data();
    d.out_summary = summary;
    d.n_samples = c.n_samples;
    return job;
}

inline PbrJob checkpoint_job(const Case &c, double *summary, double *work) {
    PbrJob job = summary_job(c, summary);
    job.kind = PBR_JOB_FORCED_CHECKPOINTS;
    auto &d = job.data.forced_checkpoints;
    d.checkpoints = c.checkpoints.data();
    d.n_checkpoints = static_cast<int32_t>(c.checkpoints.size());
    d.out_checkpoint_work = work;
    return job;
}

inline void require_layout(const PbrJob &job, size_t expected) {
    pbr::JobLayout layout{};
    d3::require(pbr::make_job_layout(job, layout), "energy layout");
    d3::require(layout.scratch_bytes == expected, "energy scratch reserve");
}

inline void test_full_energy_jobs() {
    const Case c = d3::make_case(17, 129);
    const size_t minimum = d3::slot_bytes(c.n_samples);
    Outputs direct(c.n_samples), staged(c.n_samples);
    std::array<double *, 5> outputs = {
        staged.values[0].data(), staged.values[1].data(),
        staged.values[2].data(), staged.values[3].data(),
        staged.values[4].data(),
    };
    PbrJob modal = modal_job(c, staged);
    require_layout(modal, minimum);
    d3::require(pbr::execute_job(modal, outputs.data(), minimum - 1) == -1,
                "modal dispatcher scratch rejection");
    d3::require_unchanged(staged);
    d3::require(pbr::execute_job(modal, outputs.data(), minimum) == 0,
                "modal dispatcher minimal budget");
    d3::require(d3::modal(c, direct, d3::energy_min(c.n_samples)) == 0,
                "modal dispatcher baseline");
    d3::compare_outputs(direct, staged, "modal dispatcher staging");
    for (auto &plane : staged.values) {
        std::fill(plane.begin(), plane.end(), 0.25);
    }
    PbrJob forced = forced_job(c, staged);
    require_layout(forced, minimum);
    d3::require(pbr::execute_job(forced, outputs.data(), minimum - 1) == -1,
                "forced dispatcher scratch rejection");
    d3::require_unchanged(staged);
    d3::require(pbr::execute_job(forced, outputs.data(), minimum) == 0,
                "forced dispatcher minimal budget");
    d3::require(d3::forced(c, direct, d3::energy_min(c.n_samples)) == 0,
                "forced dispatcher baseline");
    d3::compare_outputs(direct, staged, "forced dispatcher staging");
}

inline void test_summary_jobs() {
    const Case c = d3::make_case(17, 129);
    const size_t summary_minimum = d3::summary_min(c, false);
    const size_t checkpoint_minimum = d3::summary_min(c, true);
    std::vector<double> direct(10), staged(10, 0.25);
    std::array<double *, 1> outputs = {staged.data()};
    PbrJob summary = summary_job(c, staged.data());
    require_layout(summary, summary_minimum);
    d3::require(pbr::execute_job(summary, outputs.data(), summary_minimum - 1)
                == -1, "summary dispatcher scratch rejection");
    d3::require(staged == std::vector<double>(10, 0.25),
                "summary dispatcher no-write");
    d3::require(pbr::execute_job(summary, outputs.data(), summary_minimum)
                == 0, "summary dispatcher minimal budget");
    d3::require(d3::summary(c, direct, summary_minimum) == 0,
                "summary dispatcher baseline");
    d3::compare(direct, staged, "summary dispatcher staging");
    std::vector<double> direct_work(c.checkpoints.size());
    std::vector<double> staged_work(c.checkpoints.size(), 0.25);
    std::fill(staged.begin(), staged.end(), 0.25);
    std::array<double *, 2> checkpoint_outputs = {
        staged.data(), staged_work.data(),
    };
    PbrJob checkpoints = checkpoint_job(c, staged.data(), staged_work.data());
    require_layout(checkpoints, checkpoint_minimum);
    d3::require(pbr::execute_job(checkpoints, checkpoint_outputs.data(),
                                 checkpoint_minimum - 1) == -1,
                "checkpoint dispatcher scratch rejection");
    d3::require(staged == std::vector<double>(10, 0.25),
                "checkpoint summary no-write");
    d3::require(pbr::execute_job(checkpoints, checkpoint_outputs.data(),
                                 checkpoint_minimum) == 0,
                "checkpoint dispatcher minimal budget");
    d3::require(d3::checkpoints(c, direct, direct_work, checkpoint_minimum)
                == 0, "checkpoint dispatcher baseline");
    d3::compare(direct, staged, "checkpoint dispatcher summary");
    d3::compare(direct_work, staged_work, "checkpoint dispatcher work");
}

inline void run() {
    test_full_energy_jobs();
    test_summary_jobs();
}

}  // namespace
}  // namespace d3_dispatch
