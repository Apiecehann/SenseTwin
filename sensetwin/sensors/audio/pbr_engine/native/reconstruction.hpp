#pragma once
#include "job_layout_internal.h"

namespace pbr {

bool reconstruction_layout(LayoutBuilder &, const PbrJob &);
int execute_reconstruction(const PbrJob &, double *const *, size_t);

}  // namespace pbr
