// Register stateless numeric kernels once at library load.
#pragma once

#include <cstddef>
#include "job_abi.h"

namespace pbr {
class LayoutBuilder;
using NumericKernel = int (*)(const PbrNumericJob &, double *);
using BudgetKernel = int (*)(const PbrNumericJob &, double *, size_t);

// Kernels validate operation-specific counts before indexing any buffer.
// Output is private staging. Only error_index may be published on failure.
struct NumericRegistration {
    NumericRegistration(int32_t operation, NumericKernel kernel);
    NumericRegistration(int32_t operation, BudgetKernel kernel);
};

bool numeric_layout(LayoutBuilder &builder, const PbrJob &job);
int execute_numeric(const PbrJob &job, double *const *out, size_t budget);
}  // namespace pbr
