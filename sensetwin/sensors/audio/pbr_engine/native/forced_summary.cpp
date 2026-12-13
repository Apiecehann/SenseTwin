// Fixed-size streaming summary of bounded forced-ZOH/PSD block partials.
#include "forced_bank.h"

#include "forced_energy_internal.hpp"
#include "forced_sparse_summary.hpp"

#include <array>

namespace pbr {
namespace {

using detail::EnergyPlanes;
using forced_detail::EnergyLedger;
using forced_detail::EnergyStep;
using forced_detail::ForcedBank;

constexpr size_t summary_size = 10;

struct EnergySummary {
    EnergyLedger ledger;
    double final_vibration = 0.0;
    double max_abs_residual = 0.0;
    double max_abs_vibration = 0.0;
    double max_abs_work = 0.0;
    double max_abs_radiated = 0.0;
    double max_abs_loss = 0.0;
    double max_work_ratio = 1.0;
    std::vector<double> checkpoint_work;
    size_t next_checkpoint = 0;
};

double work_ratio(double work, double allowance) {
    return work > allowance && allowance > 0.0 ? work / allowance : 1.0;
}

void record_sample(EnergySummary &summary, const EnergyStep &step,
                   double allowance) {
    EnergyLedger &ledger = summary.ledger;
    ledger.work += step.work;
    ledger.radiated += step.radiated;
    ledger.nonradiative += step.nonradiative;
    const double residual = step.energy - ledger.initial - ledger.work
        + ledger.radiated + ledger.nonradiative;
    summary.final_vibration = step.energy;
    summary.max_abs_residual = std::max(summary.max_abs_residual,
                                       std::abs(residual));
    summary.max_abs_vibration = std::max(summary.max_abs_vibration,
                                        std::abs(step.energy));
    summary.max_abs_work = std::max(summary.max_abs_work,
                                   std::abs(ledger.work));
    summary.max_abs_radiated = std::max(summary.max_abs_radiated,
                                       std::abs(ledger.radiated));
    summary.max_abs_loss = std::max(summary.max_abs_loss,
                                   std::abs(ledger.nonradiative));
    summary.max_work_ratio = std::max(summary.max_work_ratio,
                                      work_ratio(ledger.work, allowance));
}

// Output order: final vibration, final input work, final radiated, final loss,
// max |residual|, max |vibration|, max |work|, max |radiated|, max |loss|,
// maximum input_work/allowance over input_work > allowance > 0, else 1.
std::array<double, summary_size> summary_values(const EnergySummary &summary) {
    const EnergyLedger &ledger = summary.ledger;
    return {
        summary.final_vibration,
        ledger.work, ledger.radiated, ledger.nonradiative,
        summary.max_abs_residual, summary.max_abs_vibration,
        summary.max_abs_work, summary.max_abs_radiated,
        summary.max_abs_loss, summary.max_work_ratio,
    };
}

bool summary_is_finite(const EnergySummary &summary) {
    const auto values = summary_values(summary);
    return all_true({
        std::isfinite(summary.ledger.initial),
        finite_array(values.data(), values.size()),
    });
}

void record_checkpoints(EnergySummary &summary, const ForcedBank &bank,
                        int boundary) {
    while (summary.next_checkpoint < summary.checkpoint_work.size()
           && bank.checkpoints[summary.next_checkpoint] == boundary) {
        summary.checkpoint_work[summary.next_checkpoint] = summary.ledger.work;
        ++summary.next_checkpoint;
    }
}

void publish_summary(const ForcedBank &bank, const EnergySummary &summary) {
    const auto values = summary_values(summary);
    std::copy(values.begin(), values.end(), bank.summary);
    if (bank.n_checkpoints == 0) return;
    std::copy(summary.checkpoint_work.begin(),
              summary.checkpoint_work.end(), bank.checkpoint_work);
}

EnergyStep merged_step(const EnergyPlanes &planes, int sample) {
    const size_t out = static_cast<size_t>(sample);
    return {planes[0][out], planes[1][out], planes[2][out], planes[3][out]};
}

bool summarize_samples(const ForcedBank &bank, EnergyPlanes &planes,
                       EnergySummary &summary) {
    record_checkpoints(summary, bank, 0);
    for (int i = 0; i < bank.n_samples; ++i) {
        record_sample(summary, merged_step(planes, i), bank.allowance[i]);
        record_checkpoints(summary, bank, i + 1);
        if (!summary_is_finite(summary)) return false;
    }
    return true;
}

inline size_t summary_staging_bytes(const ForcedBank &bank) {
    const size_t checkpoint_bytes = static_cast<size_t>(bank.n_checkpoints)
        * sizeof(double);
    return detail::energy_summary_staging_bytes(bank.n_samples)
        + checkpoint_bytes;
}

inline bool summarize_and_publish(const ForcedBank &bank, EnergyPlanes &planes,
                                  EnergySummary &summary, double initial) {
    summary.ledger.initial = initial;
    if (!summarize_samples(bank, planes, summary)) return false;
    publish_summary(bank, summary);
    return true;
}

inline bool complete_summary(int code, const ForcedBank &bank,
                             EnergyPlanes &planes, EnergySummary &summary,
                             double initial) {
    if (code != 0) return false;
    return summarize_and_publish(bank, planes, summary, initial);
}

inline bool render_summary(const ForcedBank &bank, size_t scratch_budget) {
    const size_t staging = summary_staging_bytes(bank);
    const size_t slot_bytes = detail::energy_slot_bytes(bank.n_samples);
    if (!detail::energy_scratch_valid(bank.n_modes, scratch_budget, staging,
                                      slot_bytes)) return false;
    EnergyPlanes planes(bank.n_samples);
    EnergySummary summary;
    summary.checkpoint_work.resize(static_cast<size_t>(bank.n_checkpoints));
    double initial = 0.0;
    std::vector<detail::EnergyBlockSlot> slots;
    const auto render = [&](int block, detail::EnergyBlockSlot &slot) {
        forced_detail::render_energy_block(bank, block, slot);
    };
    const int code = detail::render_energy_blocks(
        bank.n_modes, slot_bytes, scratch_budget, staging, planes, initial,
        slots, render);
    return complete_summary(code, bank, planes, summary, initial);
}

ForcedBank make_summary_bank(const double *modes, int n_modes,
                             const double *quad, const double *initial_q,
                             const double *initial_v,
                             const double *radiation_resistance,
                             const double *forcing_tracks,
                             const double *allowance_tracks,
                             double sample_rate, double *out_summary,
                             int n_samples) {
    ForcedBank bank;
    bank.modes = modes;
    bank.quad = quad;
    bank.initial_q = initial_q;
    bank.initial_v = initial_v;
    bank.radiation = radiation_resistance;
    bank.forcing = forcing_tracks;
    bank.allowance = allowance_tracks;
    bank.summary = out_summary;
    bank.n_modes = n_modes;
    bank.n_samples = n_samples;
    bank.sample_rate = sample_rate;
    bank.measure_energy = true;
    return bank;
}

int summary_scratch_error(const ForcedBank &bank, size_t scratch_budget) {
    const size_t staging = summary_staging_bytes(bank);
    const size_t slot_bytes = detail::energy_slot_bytes(bank.n_samples);
    return detail::energy_scratch_valid(bank.n_modes, scratch_budget, staging,
                                        slot_bytes) ? 0 : -1;
}

int summary_render_code(const ForcedBank &bank, size_t scratch_budget) {
    return render_summary(bank, scratch_budget) ? 0 : -2;
}

}  // namespace

int measure_principled_modal_energy_forced_summary_impl(
    const double *modes, int n_modes, const double *quad,
    const double *initial_q, const double *initial_v,
    const double *radiation_resistance, const double *forcing_tracks,
    const double *allowance_tracks, double sample_rate,
    double *out_summary, int n_samples, size_t scratch_budget
) {
    const ForcedBank bank = make_summary_bank(
        modes, n_modes, quad, initial_q, initial_v, radiation_resistance,
        forcing_tracks, allowance_tracks, sample_rate, out_summary, n_samples);
    const int code = forced_detail::validate(bank);
    if (code != 0) return code;
    const int scratch = summary_scratch_error(bank, scratch_budget);
    if (scratch != 0) return scratch;
    return summary_render_code(bank, scratch_budget);
}

int measure_forced_summary_checkpoints_impl(
    const double *modes, int n_modes, const double *quad,
    const double *initial_q, const double *initial_v,
    const double *radiation_resistance, const double *forcing_tracks,
    const double *allowance_tracks, double sample_rate,
    double *out_summary, int n_samples, const int *checkpoints,
    int n_checkpoints, double *out_checkpoint_work, size_t scratch_budget
) {
    ForcedBank bank = make_summary_bank(
        modes, n_modes, quad, initial_q, initial_v, radiation_resistance,
        forcing_tracks, allowance_tracks, sample_rate, out_summary, n_samples);
    bank.checkpoints = checkpoints;
    bank.n_checkpoints = n_checkpoints;
    bank.checkpoint_work = out_checkpoint_work;
    const int code = forced_detail::validate(bank);
    if (code != 0) return code;
    const int scratch = summary_scratch_error(bank, scratch_budget);
    if (scratch != 0) return scratch;
    return summary_render_code(bank, scratch_budget);
}

}  // namespace pbr
