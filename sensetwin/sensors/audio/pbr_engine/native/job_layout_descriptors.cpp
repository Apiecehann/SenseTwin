// Descriptor-specific layout and conservative scratch estimates.
#include "job_layout_internal.h"

#include "contact_pulse.h"
#include "energy_blocks.hpp"
#include "pbr_common.h"

#include <limits>

namespace pbr {
namespace {

constexpr size_t kSdtReserveBytes = 64ULL * 1024ULL;

bool summary_scratch(LayoutBuilder &b, int32_t n_samples) {
    const size_t bytes = detail::energy_summary_staging_bytes(n_samples)
        + detail::energy_slot_bytes(n_samples);
    return b.scratch_bytes(bytes);
}

bool pulse_stride_valid(int32_t n_events, int32_t stride, bool prepare) {
    if (n_events == 0) return prepare ? stride >= 0 : true;
    return stride > pbr::fir_span;
}

bool impact_gain_inputs(LayoutBuilder &b, const PbrImpactJob &d) {
    if (d.listener_readout == 0) return true;
    return all_true({
        b.gain_inputs(d.listener_real_a, d.listener_imag_a,
                      d.n_modes_a, d.listener_stride, d.n_samples),
        b.gain_inputs(d.listener_real_b, d.listener_imag_b,
                      d.n_modes_b, d.listener_stride, d.n_samples),
    });
}

}  // namespace

bool prepare_layout(LayoutBuilder &b, const PbrPreparePulsesJob &d) {
    if (!all_true({b.events(d.n_events), b.samples(d.n_samples),
                   pulse_stride_valid(d.n_events, d.pulse_stride, true)})) {
        return false;
    }
    size_t cells = 0;
    if (!b.cells(d.n_events, d.pulse_stride, cells)) return false;
    return all_true({
        b.event_input(d.events, d.n_events),
        b.output(d.out_pulses, cells, false),
        b.output(d.out_derivatives, cells, false),
        b.scratch_cells(cells), b.scratch_cells(cells),
        b.scratch_product(d.n_events, sizeof(int)),
    });
}

bool impact_layout(LayoutBuilder &b, const PbrImpactJob &d) {
    if (!all_true({b.modes(d.n_modes_a), b.modes(d.n_modes_b),
                   b.events(d.n_events), b.samples(d.n_samples),
                   pulse_stride_valid(d.n_events, d.pulse_stride, false)})) {
        return false;
    }
    size_t event_cells = 0;
    if (!b.cells(d.n_events, d.pulse_stride, event_cells)) return false;
    const size_t count = static_cast<size_t>(d.n_samples);
    return all_true({
        b.mode_inputs(d.modes_a, d.n_modes_a, d.quad_a),
        b.optional_input(d.pickup_a, d.n_modes_a, sizeof(double)),
        b.mode_inputs(d.modes_b, d.n_modes_b, d.quad_b),
        b.optional_input(d.pickup_b, d.n_modes_b, sizeof(double)),
        impact_gain_inputs(b, d),
        b.event_input(d.events, d.n_events),
        b.optional_input(d.seating_decay, count, sizeof(double)),
        b.output(d.out_audio, count, false),
        b.output(d.out_force, count, false),
        b.output(d.out_dforce_dt, count, false),
        b.output(d.out_event_force, event_cells, false),
        b.output(d.out_event_dforce_dt, event_cells, false),
        b.scratch_product(d.n_events, 3 * sizeof(int)),
        audio_slot_scratch(b, d.n_samples, true, 128),
    });
}

bool pulse_bank_layout(LayoutBuilder &b, const PbrPulseBankJob &d) {
    if (!all_true({b.modes(d.n_modes), b.events(d.n_events),
                   b.samples(d.n_samples),
                   pulse_stride_valid(d.n_events, d.pulse_stride, false)})) {
        return false;
    }
    size_t cells = 0;
    if (!b.cells(d.n_events, d.pulse_stride, cells)) return false;
    return all_true({
        b.mode_inputs(d.modes, d.n_modes, d.quad),
        b.optional_input(d.pickup, d.n_modes, sizeof(double)),
        b.gain_inputs(d.listener_real, d.listener_imag, d.n_modes,
                      d.listener_stride, d.n_samples),
        b.event_input(d.events, d.n_events),
        b.required_input(d.pulses, cells, sizeof(double)),
        b.optional_input(d.seating_decay, d.n_samples, sizeof(double)),
        b.output(d.out_audio, d.n_samples, true),
        b.scratch_product(d.n_events, 2 * sizeof(int)),
        audio_slot_scratch(b, d.n_samples, true, 128),
    });
}

bool continuous_layout(LayoutBuilder &b, const PbrContinuousBankJob &d) {
    if (!all_true({b.modes(d.n_modes), b.samples(d.n_samples)})) return false;
    return all_true({
        b.mode_inputs(d.modes, d.n_modes, d.quad),
        b.gain_inputs(d.listener_real, d.listener_imag, d.n_modes,
                      d.listener_stride, d.n_samples),
        b.table_input(d.drive_tracks, d.n_modes, d.n_samples),
        b.output(d.out_audio, d.n_samples, true),
        audio_slot_scratch(b, d.n_samples, false, 0),
    });
}

bool forced_audio_layout(LayoutBuilder &b, const PbrForcedAudioJob &d) {
    if (!all_true({b.modes(d.n_modes), b.samples(d.n_samples)})) return false;
    return all_true({
        b.mode_inputs(d.modes, d.n_modes, d.quad),
        b.optional_input(d.initial_q, d.n_modes, sizeof(double)),
        b.optional_input(d.initial_v, d.n_modes, sizeof(double)),
        b.gain_inputs(d.listener_real, d.listener_imag, d.n_modes,
                      d.listener_stride, d.n_samples),
        b.table_input(d.forcing_tracks, d.n_modes, d.n_samples),
        b.output(d.out_audio, d.n_samples, true),
        b.output(d.final_q, d.n_modes, false),
        b.output(d.final_v, d.n_modes, false),
        audio_slot_scratch(b, d.n_samples, false, 0),
    });
}

bool modal_energy_layout(LayoutBuilder &b, const PbrModalEnergyJob &d) {
    if (!all_true({b.modes(d.n_modes), b.samples(d.n_samples)})) return false;
    return all_true({
        b.mode_inputs(d.modes, d.n_modes, d.quad),
        b.required_input(d.radiation_resistance, d.n_modes, sizeof(double)),
        b.table_input(d.drive_tracks, d.n_modes, d.n_samples),
        energy_outputs(b, d.out_energy, d.out_input_work,
                       d.out_radiated_energy, d.out_nonradiative_loss,
                       d.out_balance_residual, d.n_samples),
        b.scratch_bytes(detail::energy_slot_bytes(d.n_samples)),
    });
}

bool forced_energy_layout(LayoutBuilder &b, const PbrForcedEnergyJob &d) {
    if (!all_true({b.modes(d.n_modes), b.samples(d.n_samples)})) return false;
    return all_true({
        b.mode_inputs(d.modes, d.n_modes, d.quad),
        b.optional_input(d.initial_q, d.n_modes, sizeof(double)),
        b.optional_input(d.initial_v, d.n_modes, sizeof(double)),
        b.required_input(d.radiation_resistance, d.n_modes, sizeof(double)),
        b.table_input(d.forcing_tracks, d.n_modes, d.n_samples),
        energy_outputs(b, d.out_energy, d.out_input_work,
                       d.out_radiated_energy, d.out_nonradiative_loss,
                       d.out_balance_residual, d.n_samples),
        b.scratch_bytes(detail::energy_slot_bytes(d.n_samples)),
    });
}

bool summary_layout(LayoutBuilder &b, const PbrForcedSummaryJob &d) {
    if (!all_true({b.modes(d.n_modes), b.samples(d.n_samples)})) return false;
    return all_true({
        forced_summary_inputs(b, d),
        b.output(d.out_summary, PBR_SUMMARY_SIZE, false),
        summary_scratch(b, d.n_samples),
    });
}

bool sparse_interval_valid(int32_t offset, int32_t length, int32_t end) {
    return length > 0 && offset >= end
        && offset <= std::numeric_limits<int32_t>::max() - length;
}

bool sparse_interval_total(int32_t count, int32_t drive_samples,
                           const int32_t *offsets,
                           const int32_t *lengths) {
    int64_t total = 0;
    int32_t end = 0;
    for (int32_t i = 0; i < count; ++i) {
        if (!sparse_interval_valid(offsets[i], lengths[i], end)) return false;
        total += lengths[i];
        end = offsets[i] + lengths[i];
    }
    return total == drive_samples;
}

bool sparse_intervals_valid(int32_t count, int32_t drive_samples,
                            const int32_t *offsets,
                            const int32_t *lengths) {
    if (!all_true({count > 0, drive_samples > 0,
                   offsets != nullptr, lengths != nullptr})) return false;
    return sparse_interval_total(count, drive_samples, offsets, lengths);
}

bool sparse_summary_layout(LayoutBuilder &b,
                           const PbrForcedSparseSummaryJob &d) {
    if (!all_true({b.modes(d.n_modes), d.tail_samples >= 0,
                   sparse_intervals_valid(d.n_intervals, d.n_drive_samples,
                                          d.interval_offsets,
                                          d.interval_lengths)})) {
        return false;
    }
    return all_true({
        b.mode_inputs(d.modes, d.n_modes, d.quad),
        b.optional_input(d.initial_q, d.n_modes, sizeof(double)),
        b.optional_input(d.initial_v, d.n_modes, sizeof(double)),
        b.required_input(d.radiation_resistance, d.n_modes, sizeof(double)),
        b.table_input(d.forcing_tracks, d.n_modes, d.n_drive_samples),
        b.optional_input(d.allowance_tracks, d.n_drive_samples,
                         sizeof(double)),
        b.optional_input(d.interval_offsets, d.n_intervals, sizeof(int32_t)),
        b.optional_input(d.interval_lengths, d.n_intervals, sizeof(int32_t)),
        b.output(d.out_summary, PBR_SUMMARY_SIZE, false),
        b.scratch_product(d.n_modes, 256),
    });
}

bool checkpoints_layout(LayoutBuilder &b, const PbrForcedCheckpointsJob &d) {
    if (!all_true({b.modes(d.n_modes), b.samples(d.n_samples),
                   d.n_checkpoints >= 0})) return false;
    return all_true({
        forced_summary_inputs(b, d),
        b.optional_input(d.checkpoints, d.n_checkpoints, sizeof(int32_t)),
        b.output(d.out_summary, PBR_SUMMARY_SIZE, false),
        b.output(d.out_checkpoint_work, d.n_checkpoints, false),
        b.scratch_cells(d.n_checkpoints),
        summary_scratch(b, d.n_samples),
    });
}

bool fluid_layout(LayoutBuilder &b, const PbrFluidJob &d) {
    if (!all_true({b.samples(d.n_samples), d.n_drops >= 0})) return false;
    const size_t count = static_cast<size_t>(d.n_samples);
    return all_true({
        b.required_input(d.power_w, count, sizeof(double)),
        b.optional_input(d.aux_power_w, count, sizeof(double)),
        b.required_input(d.flow_mod, count, sizeof(double)),
        b.required_input(d.bubble_rate_hz, count, sizeof(double)),
        b.optional_input(d.fill_fraction, count, sizeof(double)),
        b.optional_input(d.drop_times_s, d.n_drops, sizeof(double)),
        b.optional_input(d.drop_radii_m, d.n_drops, sizeof(double)),
        b.optional_input(d.drop_amps, d.n_drops, sizeof(double)),
        b.output(d.out_audio, count, false),
        b.scratch_bytes(kSdtReserveBytes),
        b.scratch_product(d.n_drops, sizeof(int) + 2 * sizeof(double)),
    });
}

bool lugre_layout(LayoutBuilder &b, const PbrLugreJob &d) {
    if (!b.samples(d.n_samples) || d.n_modes < 1) return false;
    // Fifteen resonator doubles plus SDT's force distribution workspace
    // per mode. The fixed reserve covers the guide and contact.
    constexpr size_t mode_bytes = 16 * sizeof(double);
    return all_true({
        b.required_input(d.frequency_hz, d.n_modes, sizeof(double)),
        b.required_input(d.rt60_s, d.n_modes, sizeof(double)),
        b.required_input(d.modal_mass_kg, d.n_modes, sizeof(double)),
        b.required_input(d.gains, d.n_modes, sizeof(double)),
        b.required_input(d.slip_vel_m_s, d.n_samples, sizeof(double)),
        b.required_input(d.normal_force_n, d.n_samples, sizeof(double)),
        b.output(d.out_audio, d.n_samples, false),
        b.scratch_bytes(kSdtReserveBytes),
        b.scratch_product(d.n_modes, mode_bytes),
    });
}

bool moving_distance_layout(LayoutBuilder &b,
                            const PbrMovingDistanceJob &d) {
    if (!all_true({d.n_poses > 0, d.n_nodes > 0, b.samples(d.n_samples),
                   std::isfinite(d.minimum_distance),
                   d.minimum_distance >= 0.0})) {
        return false;
    }
    size_t cells = 0;
    if (!b.cells(d.n_nodes, d.n_samples, cells)) return false;
    return all_true({
        b.required_input(d.pose_track, d.n_poses, 7 * sizeof(double)),
        b.required_input(d.points, d.n_nodes, 3 * sizeof(double)),
        b.required_input(d.receivers, d.n_samples, 3 * sizeof(double)),
        b.required_input(d.times, d.n_samples, sizeof(double)),
        b.required_input(d.current, cells, sizeof(double)),
        b.required_input(d.ratios, d.n_samples, sizeof(double)),
        b.required_input(d.travel, d.n_samples, sizeof(double)),
        b.output(d.out_distances, cells, false),
        b.output_i32(d.out_flags, cells),
    });
}

}  // namespace pbr
