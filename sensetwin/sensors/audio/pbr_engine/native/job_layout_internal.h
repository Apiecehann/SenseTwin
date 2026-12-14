// Internal builder shared by descriptor-specific layout translation units.
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "job_layout.h"
#include "pbr_parallel.h"

namespace pbr {

class LayoutBuilder {
public:
    bool samples(int32_t count) { return count > 0; }
    bool modes(int32_t count) { return count >= 0; }
    bool events(int32_t count) { return count >= 0; }

    bool optional_input(const void *pointer, size_t count, size_t width);
    bool required_input(const void *pointer, size_t count, size_t width);
    bool output(double *pointer, size_t count, bool additive);
    bool output_i32(int32_t *pointer, size_t count);
    bool scratch_cells(size_t count);
    bool scratch_bytes(size_t bytes);
    bool cells(size_t a, size_t b, size_t &result);
    bool scratch_product(size_t count, size_t width);
    bool mode_inputs(const double *modes, int32_t n_modes,
                     const double *quad);
    bool gain_inputs(const double *real, const double *imag,
                     int32_t n_modes, int32_t stride, int32_t n_samples);
    bool table_input(const double *values, int32_t n_modes, int32_t n_samples);
    bool event_input(const double *events, int32_t n_events);

    JobLayout layout;

private:
    bool input_range(const void *pointer, size_t bytes);
};

// Reserve one minimal transactional audio slot. Additional admitted slots are
// funded only from the dispatcher's checked remaining-scratch budget.
inline bool audio_slot_tail(LayoutBuilder &builder, int32_t n_samples,
                            bool drive, size_t state_bytes) {
    if (drive && !builder.scratch_cells(n_samples)) return false;
    return builder.scratch_bytes(state_bytes + kWaveSlotOverheadBytes);
}

inline bool audio_slot_scratch(LayoutBuilder &builder, int32_t n_samples,
                               bool drive, size_t state_bytes) {
    if (!builder.scratch_cells(n_samples)) return false;
    if (!builder.scratch_cells(n_samples)) return false;
    return audio_slot_tail(builder, n_samples, drive, state_bytes);
}

bool energy_outputs(LayoutBuilder &builder, double *energy, double *work,
                    double *radiated, double *nonradiative, double *residual,
                    int32_t n_samples);

template <typename Descriptor>
bool forced_summary_inputs(LayoutBuilder &builder,
                           const Descriptor &descriptor) {
    const auto &d = descriptor;
    return builder.mode_inputs(d.modes, d.n_modes, d.quad)
        && builder.optional_input(d.initial_q, d.n_modes, sizeof(double))
        && builder.optional_input(d.initial_v, d.n_modes, sizeof(double))
        && builder.required_input(d.radiation_resistance, d.n_modes,
                                  sizeof(double))
        && builder.table_input(d.forcing_tracks, d.n_modes, d.n_samples)
        && builder.required_input(d.allowance_tracks, d.n_samples,
                                  sizeof(double));
}

#define PBR_DECLARE_LAYOUT(name, descriptor) \
    bool name##_layout(LayoutBuilder &builder, const descriptor &descriptor)

PBR_DECLARE_LAYOUT(prepare, PbrPreparePulsesJob);
PBR_DECLARE_LAYOUT(impact, PbrImpactJob);
PBR_DECLARE_LAYOUT(pulse_bank, PbrPulseBankJob);
PBR_DECLARE_LAYOUT(continuous, PbrContinuousBankJob);
PBR_DECLARE_LAYOUT(forced_audio, PbrForcedAudioJob);
PBR_DECLARE_LAYOUT(modal_energy, PbrModalEnergyJob);
PBR_DECLARE_LAYOUT(forced_energy, PbrForcedEnergyJob);
PBR_DECLARE_LAYOUT(summary, PbrForcedSummaryJob);
PBR_DECLARE_LAYOUT(checkpoints, PbrForcedCheckpointsJob);
PBR_DECLARE_LAYOUT(sparse_summary, PbrForcedSparseSummaryJob);
PBR_DECLARE_LAYOUT(fluid, PbrFluidJob);
PBR_DECLARE_LAYOUT(lugre, PbrLugreJob);
PBR_DECLARE_LAYOUT(moving_distance, PbrMovingDistanceJob);

#undef PBR_DECLARE_LAYOUT

}  // namespace pbr
