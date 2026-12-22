// Internal descriptor layout, scratch accounting and alias validation.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "job_abi.h"

namespace pbr {

struct ByteRange {
    uintptr_t begin = 0;
    uintptr_t end = 0;
};

struct OutputRange {
    void *target = nullptr;
    size_t count = 0;
    size_t element_size = sizeof(double);
    bool additive = false;
};

struct JobLayout {
    std::vector<ByteRange> inputs;
    std::vector<OutputRange> outputs;
    int32_t *diagnostic = nullptr;
    size_t scratch_bytes = 0;
    size_t output_bytes = 0;
};

bool valid_job_kind(int kind);
bool sdt_job_kind(int kind);
bool make_job_layout(const PbrJob &job, JobLayout &layout);
bool statuses_clear(const PbrJob *jobs, int count,
                    const PbrBatchOptions *options, int32_t *statuses);
void reserve_metadata(JobLayout &layout, const PbrJob *jobs, int count,
                      const PbrBatchOptions *options, int32_t *statuses);
bool layouts_are_compatible(const std::vector<JobLayout> &layouts);

}  // namespace pbr
