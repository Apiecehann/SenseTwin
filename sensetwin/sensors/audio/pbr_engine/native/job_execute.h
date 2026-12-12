// Execute one validated descriptor into caller-supplied temporary outputs.
#pragma once

#include "job_abi.h"
#include "pbr_parallel.h"

namespace pbr {

// scratch_budget is this job's checked kernel allocation allowance. It excludes
// dispatcher-owned output temporaries, which preflight has already reserved.
int execute_job(const PbrJob &job, double *const *outputs,
                size_t scratch_budget = scratch_limit_bytes());

}  // namespace pbr
