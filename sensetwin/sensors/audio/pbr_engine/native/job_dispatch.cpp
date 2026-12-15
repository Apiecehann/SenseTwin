// Unified synchronous, transactional native batch dispatcher.
#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <vector>

#include "job_abi.h"
#include "job_execute.h"
#include "job_layout.h"
#include "job_scratch.h"
#include "job_status.h"
#include "job_transaction.h"
#include "pbr_common.h"
#include "pbr_parallel.h"

#ifdef PBR_WITH_SDT
#include "sdt_runtime.h"
#endif

namespace pbr {
namespace {

bool buffers_valid(const PbrJob *jobs, int count, int32_t *statuses) {
    return count == 0 || all_true({jobs != nullptr, statuses != nullptr});
}

bool options_valid(const PbrBatchOptions *options) {
    return options != nullptr
        && options->parallelism == kFixedParallelism
        && options->abi_version == PBR_JOB_ABI_VERSION;
}

void reject_arguments(int count, int32_t *statuses) {
    if (all_true({count > 0, statuses != nullptr})) {
        fill_statuses(statuses, count, -1);
    }
}

bool arguments_valid(const PbrJob *jobs, int count,
                     const PbrBatchOptions *options, int32_t *statuses) {
    if (all_true({options_valid(options), count >= 0,
                  buffers_valid(jobs, count, statuses)})) return true;
    reject_arguments(count, statuses);
    return false;
}

struct PolicyState {
    bool any_sdt = false;
    bool any_non_sdt = false;
};

int kind_error(const PbrJob &job) {
    if (!valid_job_kind(job.kind)) return -1;
#ifndef PBR_WITH_SDT
    if (sdt_job_kind(job.kind)) return -1;
#endif
    return 0;
}

void record_policy(const PbrJob &job, PolicyState &state) {
    const bool is_sdt = sdt_job_kind(job.kind);
    state.any_sdt = state.any_sdt | is_sdt;
    state.any_non_sdt = state.any_non_sdt | !is_sdt;
}

void classify_policies(const PbrJob *jobs, int count, PolicyState &state,
                       int32_t *statuses) {
    for (int i = 0; i < count; ++i) {
        statuses[i] = kind_error(jobs[i]);
        if (statuses[i] != 0) continue;
        record_policy(jobs[i], state);
    }
}

int first_sdt_job(const PbrJob *jobs, int count) {
    for (int i = 0; i < count; ++i) {
        if (sdt_job_kind(jobs[i].kind)) return i;
    }
    return -1;
}

bool sdt_rate_error(const PbrJob &job, double rate) {
    return !all_true({
        std::isfinite(job.sample_rate), job.sample_rate >= 1000.0,
        job.sample_rate <= 1.0e7, job.sample_rate == rate,
    });
}

bool sdt_job_has_rate_error(const PbrJob &job, double rate) {
    return sdt_job_kind(job.kind) && sdt_rate_error(job, rate);
}

void validate_sdt_rate_range(const PbrJob *jobs, int count, int first,
                             double rate, int32_t *statuses) {
    for (int i = first; i < count; ++i) {
        if (sdt_job_has_rate_error(jobs[i], rate)) statuses[i] = -1;
    }
}

void validate_sdt_rates(const PbrJob *jobs, int count, int32_t *statuses) {
#ifdef PBR_WITH_SDT
    const int first = first_sdt_job(jobs, count);
    if (first < 0) return;
    validate_sdt_rate_range(jobs, count, first, jobs[first].sample_rate,
                            statuses);
#else
    (void)jobs;
    (void)count;
    (void)statuses;
#endif
}

void build_one_layout(const PbrJob &job, int32_t &status, JobLayout &layout) {
    if (status != 0) return;
    if (!make_job_layout(job, layout)) status = -1;
}

void build_layouts(const PbrJob *jobs, int count, int32_t *statuses,
                   std::vector<JobLayout> &layouts) {
    for (int i = 0; i < count; ++i) {
        build_one_layout(jobs[i], statuses[i], layouts[static_cast<size_t>(i)]);
    }
}

int policy_failure(const PolicyState &state, int count, int32_t *statuses) {
#ifdef PBR_WITH_SDT
    if (state.any_sdt && state.any_non_sdt) {
        fill_statuses(statuses, count, -1);
        return -1;
    }
#else
    (void)state;
    (void)count;
    (void)statuses;
#endif
    return 0;
}

int descriptor_failure(const int32_t *statuses, int count) {
    return lowest_status(statuses, count);
}

int scratch_failure(const std::vector<JobLayout> &layouts, int count,
                    int32_t *statuses, ScratchPlan &plan) {
    if (make_scratch_plan(layouts, plan)) return 0;
    fill_statuses(statuses, count, -1);
    return -1;
}

int alias_failure(const std::vector<JobLayout> &layouts, int count,
                  int32_t *statuses) {
    if (layouts_are_compatible(layouts)) return 0;
    fill_statuses(statuses, count, -1);
    return -1;
}

int first_failure(const std::array<int, 4> &failures) {
    for (int failure : failures) {
        if (failure != 0) return failure;
    }
    return 0;
}

int preflight(const PbrJob *jobs, int count, std::vector<JobLayout> &layouts,
              int32_t *statuses, ScratchPlan &plan) {
    PolicyState state;
    classify_policies(jobs, count, state, statuses);
    validate_sdt_rates(jobs, count, statuses);
    build_layouts(jobs, count, statuses, layouts);
    const std::array<int, 4> failures = {
        policy_failure(state, count, statuses),
        descriptor_failure(statuses, count),
        scratch_failure(layouts, count, statuses, plan),
        alias_failure(layouts, count, statuses),
    };
    return first_failure(failures);
}

int execute_one(const PbrJob &job, const JobLayout &layout, JobTemps &temps,
                size_t scratch_budget) {
    try {
        allocate_job_temps(layout, temps);
        std::vector<double *> outputs(layout.outputs.size());
        for (size_t out = 0; out < outputs.size(); ++out) {
            outputs[out] = temps.output(out);
        }
        return execute_job(job, outputs.data(), scratch_budget);
    } catch (...) {
        return -99;
    }
}

#ifdef PBR_WITH_SDT
std::unique_ptr<SdtSession> make_sdt_session(const PbrJob *jobs, int count) {
    if (count > 0 && sdt_job_kind(jobs[0].kind)) {
        return std::make_unique<SdtSession>(jobs[0].sample_rate);
    }
    return nullptr;
}
#endif

void execute_serial_batch(const PbrJob *jobs, int count,
                          const std::vector<JobLayout> &layouts,
                          const ScratchPlan &plan,
                          std::vector<JobTemps> &temps, int32_t *statuses) {
    for (int i = 0; i < count; ++i) {
        const size_t index = static_cast<size_t>(i);
        const size_t budget = job_scratch_budget(layouts[index], plan);
        statuses[i] = execute_one(jobs[i], layouts[index], temps[index],
                                  budget);
    }
}

int execute_batch(const PbrJob *jobs, int count,
                  const std::vector<JobLayout> &layouts,
                  const ScratchPlan &plan,
                  std::vector<JobTemps> &temps, int32_t *statuses) {
    temps.resize(static_cast<size_t>(count));
    if (sdt_job_kind(jobs[0].kind)) {
#ifdef PBR_WITH_SDT
        const auto session = make_sdt_session(jobs, count);
#endif
        execute_serial_batch(jobs, count, layouts, plan, temps, statuses);
    } else {
        const auto execute = [&](int i) {
            const size_t index = static_cast<size_t>(i);
            const size_t budget = job_scratch_budget(layouts[index], plan);
            statuses[i] = execute_one(jobs[i], layouts[index], temps[index],
                                      budget);
        };
        ParallelRuntime::instance().run_independent(count, execute);
    }
    return lowest_status(statuses, count);
}

int commit_batch(const std::vector<JobLayout> &layouts,
                 const std::vector<JobTemps> &temps, int32_t *statuses) {
    std::vector<CommitRange> plan;
    size_t output_count = 0;
    for (const JobLayout &layout : layouts) {
        output_count += layout.outputs.size();
    }
    plan.reserve(output_count);
    int failure = -1;
    const bool planned = plan_commit(layouts, temps, plan, failure);
    if (!planned) {
        statuses[failure] = -2;
        return -2;
    }
    publish_commit(plan);
    return 0;
}

int execute_stage(const PbrJob *jobs, int count,
                  const std::vector<JobLayout> &layouts,
                  const ScratchPlan &plan, int32_t *statuses) {
    std::vector<JobTemps> temps;
    const int executed = execute_batch(jobs, count, layouts, plan, temps,
                                       statuses);
    if (executed != 0) return executed;
    return commit_batch(layouts, temps, statuses);
}

int run_validated(const PbrJob *jobs, int count, int32_t *statuses) {
    std::vector<JobLayout> layouts(static_cast<size_t>(count));
    ScratchPlan plan;
    const int checked = preflight(jobs, count, layouts, statuses, plan);
    if (checked != 0) return checked;
    return execute_stage(jobs, count, layouts, plan, statuses);
}

int run_batch(const PbrJob *jobs, int count,
              const PbrBatchOptions *options, int32_t *statuses) {
    if (!arguments_valid(jobs, count, options, statuses)) return -1;
    if (count == 0) return 0;
    (void)ParallelRuntime::instance();
    fill_statuses(statuses, count, 0);
    return run_validated(jobs, count, statuses);
}

}  // namespace
}  // namespace pbr

PBR_ABI int sdt_pbr_run_jobs(const PbrJob *jobs, int n_jobs,
                             const PbrBatchOptions *options,
                             int32_t *statuses) {
    try {
        return pbr::run_batch(jobs, n_jobs, options, statuses);
    } catch (...) {
        pbr::record_exception(statuses, n_jobs);
        return pbr::lowest_status(statuses, pbr::nonnegative_count(n_jobs));
    }
}
