// Internal per-descriptor status collection and exception reporting.
#pragma once

#include <cstdint>

namespace pbr {

void fill_statuses(int32_t *statuses, int count, int32_t status);
int lowest_status(const int32_t *statuses, int count);
int nonnegative_count(int count);
void record_exception(int32_t *statuses, int count);

}  // namespace pbr
