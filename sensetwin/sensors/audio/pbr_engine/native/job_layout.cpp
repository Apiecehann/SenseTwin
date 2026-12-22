// Serial, side-effect-free layout and alias checks for every job descriptor.
#include "job_layout.h"
#include "job_numeric.hpp"
#include "shared_job.hpp"
#include "string_layout.hpp"
#include "port_layout.hpp"
#include "reconstruction.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <utility>

#include "job_layout_internal.h"
#include "pbr_common.h"

namespace pbr {
namespace {

bool product(size_t a, size_t b, size_t &result) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) return false;
    result = a * b;
    return true;
}

bool add_size(size_t a, size_t b, size_t &result) {
    if (b > std::numeric_limits<size_t>::max() - a) return false;
    result = a + b;
    return true;
}

bool listener_stride_valid(int32_t stride, int32_t n_samples) {
    return stride == 0 || stride == n_samples;
}

size_t gain_per_mode(int32_t stride, int32_t n_samples) {
    return stride == 0 ? 1 : static_cast<size_t>(n_samples);
}

}  // namespace

bool LayoutBuilder::optional_input(const void *pointer, size_t count,
                                   size_t width) {
    size_t bytes = 0;
    if (pointer == nullptr) return true;
    if (!product(count, width, bytes)) return false;
    return input_range(pointer, bytes);
}

bool LayoutBuilder::required_input(const void *pointer, size_t count,
                                   size_t width) {
    size_t bytes = 0;
    if (pointer == nullptr) return count == 0;
    if (!product(count, width, bytes)) return false;
    return input_range(pointer, bytes);
}

static bool output_pointer_valid(const void *pointer, size_t count,
                                 size_t width, size_t &bytes) {
    if (pointer == nullptr) return count == 0;
    if (!product(count, width, bytes)) return false;
    const uintptr_t begin = reinterpret_cast<uintptr_t>(pointer);
    return bytes <= std::numeric_limits<uintptr_t>::max() - begin;
}

static bool reserve_output(LayoutBuilder &builder, size_t bytes) {
    return add_size(builder.layout.output_bytes, bytes,
                    builder.layout.output_bytes);
}

bool LayoutBuilder::output(double *pointer, size_t count, bool additive) {
    size_t bytes = 0;
    if (!output_pointer_valid(pointer, count, sizeof(double), bytes)) {
        return false;
    }
    if (!reserve_output(*this, bytes)) return false;
    layout.outputs.push_back({pointer, count, sizeof(double), additive});
    return true;
}

bool LayoutBuilder::output_i32(int32_t *pointer, size_t count) {
    size_t bytes = 0;
    if (!output_pointer_valid(pointer, count, sizeof(int32_t), bytes)) {
        return false;
    }
    if (!reserve_output(*this, bytes)) return false;
    layout.outputs.push_back({pointer, count, sizeof(int32_t), false});
    return true;
}

bool LayoutBuilder::scratch_cells(size_t count) {
    size_t bytes = 0;
    return product(count, sizeof(double), bytes)
        && add_size(layout.scratch_bytes, bytes, layout.scratch_bytes);
}

bool LayoutBuilder::scratch_bytes(size_t bytes) {
    return add_size(layout.scratch_bytes, bytes, layout.scratch_bytes);
}

bool LayoutBuilder::cells(size_t a, size_t b, size_t &result) {
    return product(a, b, result);
}

bool LayoutBuilder::scratch_product(size_t count, size_t width) {
    size_t bytes = 0;
    return product(count, width, bytes) && scratch_bytes(bytes);
}

bool LayoutBuilder::mode_inputs(const double *modes, int32_t n_modes,
                                const double *quad) {
    const size_t count = static_cast<size_t>(n_modes);
    return all_true({
        required_input(modes, count, PBR_MODE_ROW_SIZE * sizeof(double)),
        optional_input(quad, count, sizeof(double)),
    });
}

bool LayoutBuilder::gain_inputs(const double *real, const double *imag,
                                int32_t n_modes, int32_t stride,
                                int32_t n_samples) {
    if (!listener_stride_valid(stride, n_samples)) return false;
    const size_t per_mode = gain_per_mode(stride, n_samples);
    size_t count = 0;
    if (!product(static_cast<size_t>(n_modes), per_mode, count)) return false;
    return all_true({
        optional_input(real, count, sizeof(double)),
        optional_input(imag, count, sizeof(double)),
    });
}

bool LayoutBuilder::table_input(const double *values, int32_t n_modes,
                                int32_t n_samples) {
    size_t count = 0;
    if (!product(static_cast<size_t>(n_modes),
                 static_cast<size_t>(n_samples), count)) return false;
    return optional_input(values, count, sizeof(double));
}

bool LayoutBuilder::event_input(const double *events, int32_t n_events) {
    return optional_input(events, static_cast<size_t>(n_events),
                          PBR_EVENT_ROW_SIZE * sizeof(double));
}

bool LayoutBuilder::input_range(const void *pointer, size_t bytes) {
    if (bytes == 0) return true;
    const uintptr_t begin = reinterpret_cast<uintptr_t>(pointer);
    if (bytes > std::numeric_limits<uintptr_t>::max() - begin) return false;
    layout.inputs.push_back({begin, begin + bytes});
    return true;
}

bool energy_outputs(LayoutBuilder &builder, double *energy, double *work,
                    double *radiated, double *nonradiative, double *residual,
                    int32_t n_samples) {
    const size_t count = static_cast<size_t>(n_samples);
    return all_true({
        builder.output(energy, count, false),
        builder.output(work, count, false),
        builder.output(radiated, count, false),
        builder.output(nonradiative, count, false),
        builder.output(residual, count, false),
    });
}

bool valid_job_kind(int kind) {
    return kind >= PBR_JOB_PREPARE_IMPACT_PULSES
        && kind < PBR_JOB_KIND_COUNT;
}

bool sdt_job_kind(int kind) {
    return kind == PBR_JOB_SDT_FLUID || kind == PBR_JOB_SDT_LUGRE;
}

namespace {

using LayoutExecutor = bool (*)(LayoutBuilder &, const PbrJob &);

constexpr std::array<LayoutExecutor, PBR_JOB_KIND_COUNT> kLayoutExecutors = {{
    [](LayoutBuilder &b, const PbrJob &j) {
        return prepare_layout(b, j.data.prepare_pulses);
    },
    [](LayoutBuilder &b, const PbrJob &j) {
        return impact_layout(b, j.data.impact);
    },
    [](LayoutBuilder &b, const PbrJob &j) {
        return pulse_bank_layout(b, j.data.pulse_bank);
    },
    [](LayoutBuilder &b, const PbrJob &j) {
        return continuous_layout(b, j.data.continuous_bank);
    },
    [](LayoutBuilder &b, const PbrJob &j) {
        return forced_audio_layout(b, j.data.forced_audio);
    },
    [](LayoutBuilder &b, const PbrJob &j) {
        return modal_energy_layout(b, j.data.modal_energy);
    },
    [](LayoutBuilder &b, const PbrJob &j) {
        return forced_energy_layout(b, j.data.forced_energy);
    },
    [](LayoutBuilder &b, const PbrJob &j) {
        return summary_layout(b, j.data.forced_summary);
    },
    [](LayoutBuilder &b, const PbrJob &j) {
        return checkpoints_layout(b, j.data.forced_checkpoints);
    },
    [](LayoutBuilder &b, const PbrJob &j) {
        return fluid_layout(b, j.data.fluid);
    },
    [](LayoutBuilder &b, const PbrJob &j) {
        return lugre_layout(b, j.data.lugre);
    },
    [](LayoutBuilder &b, const PbrJob &j) {
        return sparse_summary_layout(b, j.data.forced_sparse_summary);
    },
    [](LayoutBuilder &b, const PbrJob &j) {
        return moving_distance_layout(b, j.data.moving_distance);
    },
    shared_layout, string_layout, port_layout, interval_layout,
    reconstruction_layout, linear_layout, nonlinear_layout, string_layout,
    numeric_layout,
}};

}  // namespace

bool make_job_layout(const PbrJob &job, JobLayout &layout) {
    if (!valid_job_kind(job.kind)) return false;
    LayoutBuilder builder;
    const auto execute = kLayoutExecutors[static_cast<size_t>(job.kind)];
    if (!execute(builder, job)) return false;
    layout = std::move(builder.layout);
    return true;
}

}  // namespace pbr
