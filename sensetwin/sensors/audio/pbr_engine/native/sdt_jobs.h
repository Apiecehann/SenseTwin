// Session-free SDT job operations used under the dispatcher's one session.
#pragma once

#include "job_abi.h"

namespace pbr {

int execute_sdt_fluid_job(const PbrJob &job, double *out_audio);
int execute_sdt_lugre_job(const PbrJob &job, double *out_audio);

}  // namespace pbr
