// Per-descriptor status collection; statuses are diagnostic, not user payload.
#include "job_status.h"

#include <algorithm>

namespace pbr {

void fill_statuses(int32_t *statuses, int count, int32_t status) {
    if (statuses == nullptr) return;
    std::fill_n(statuses, static_cast<size_t>(count), status);
}

int null_status(int count) {
    return count > 0 ? -99 : 0;
}

int first_negative_status(const int32_t *statuses, int count) {
    for (int i = 0; i < count; ++i) {
        if (statuses[i] < 0) return statuses[i];
    }
    return 0;
}

int lowest_status(const int32_t *statuses, int count) {
    if (statuses == nullptr) return null_status(count);
    return first_negative_status(statuses, count);
}

int nonnegative_count(int count) {
    return count > 0 ? count : 0;
}

void mark_zero_as_exception(int32_t &status) {
    if (status == 0) status = -99;
}

void record_exception(int32_t *statuses, int count) {
    if (statuses == nullptr) return;
    const int valid_count = nonnegative_count(count);
    for (int i = 0; i < valid_count; ++i) mark_zero_as_exception(statuses[i]);
}

}  // namespace pbr
