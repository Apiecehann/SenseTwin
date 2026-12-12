// Fixed-size streaming summary of the physical forced ZOH/PSD ledger.
#include "forced_bank.h"

#include "forced_bank_internal.hpp"

#include <array>

namespace pbr {
namespace {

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

bool render_summary(const ForcedBank &bank) {
    EnergySummary summary;
    summary.checkpoint_work.resize(static_cast<size_t>(bank.n_checkpoints));
    record_checkpoints(summary, bank, 0);
    std::vector<ForcedMode> states =
        forced_detail::make_energy_states(bank, summary.ledger);
    for (int i = 0; i < bank.n_samples; ++i) {
        const EnergyStep step = forced_detail::measure_energy_sample(
            bank, states, i);
        record_sample(summary, step, bank.allowance[i]);
        record_checkpoints(summary, bank, i + 1);
        if (!summary_is_finite(summary)) return false;
    }
    publish_summary(bank, summary);
    return true;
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

int render_summary_bank(const ForcedBank &bank) {
    const int code = forced_detail::validate(bank);
    if (code != 0) return code;
    return render_summary(bank) ? 0 : -2;
}

}  // namespace

int measure_principled_modal_energy_forced_summary_impl(
    const double *modes, int n_modes, const double *quad,
    const double *initial_q, const double *initial_v,
    const double *radiation_resistance, const double *forcing_tracks,
    const double *allowance_tracks, double sample_rate,
    double *out_summary, int n_samples
) {
    const ForcedBank bank = make_summary_bank(
        modes, n_modes, quad, initial_q, initial_v, radiation_resistance,
        forcing_tracks, allowance_tracks, sample_rate, out_summary, n_samples);
    return render_summary_bank(bank);
}

int measure_forced_summary_checkpoints_impl(
    const double *modes, int n_modes, const double *quad,
    const double *initial_q, const double *initial_v,
    const double *radiation_resistance, const double *forcing_tracks,
    const double *allowance_tracks, double sample_rate,
    double *out_summary, int n_samples, const int *checkpoints,
    int n_checkpoints, double *out_checkpoint_work
) {
    ForcedBank bank = make_summary_bank(
        modes, n_modes, quad, initial_q, initial_v, radiation_resistance,
        forcing_tracks, allowance_tracks, sample_rate, out_summary, n_samples);
    bank.checkpoints = checkpoints;
    bank.n_checkpoints = n_checkpoints;
    bank.checkpoint_work = out_checkpoint_work;
    return render_summary_bank(bank);
}

}  // namespace pbr
