// Versioned sparse object-audit summary with continuous modal state handoff.
#pragma once

#include <algorithm>
#include <array>
#include <vector>

#include "forced_bank.h"
#include "forced_energy_internal.hpp"

namespace pbr {
namespace sparse_detail {

using forced_detail::EnergyStep;
using forced_detail::ForcedBank;
using pbr::ForcedMode;

struct SparseSummary {
    forced_detail::EnergyLedger ledger;
    double final_vibration = 0.0;
    double max_residual = 0.0;
    double max_vibration = 0.0;
    double max_work = 0.0;
    double max_radiated = 0.0;
    double max_loss = 0.0;
    double max_work_ratio = 1.0;
};

double work_ratio(double work, double allowance) {
    return work > allowance && allowance > 0.0 ? work / allowance : 1.0;
}

std::array<double, 10> summary_values(const SparseSummary &summary) {
    const auto &ledger = summary.ledger;
    return {summary.final_vibration, ledger.work, ledger.radiated,
            ledger.nonradiative, summary.max_residual,
            summary.max_vibration, summary.max_work, summary.max_radiated,
            summary.max_loss, summary.max_work_ratio};
}

bool summary_is_finite(const SparseSummary &summary) {
    const auto values = summary_values(summary);
    return std::isfinite(summary.ledger.initial)
        && finite_array(values.data(), values.size());
}

ForcedBank make_bank(const double *modes, int n_modes, const double *quad,
                     const double *initial_q, const double *initial_v,
                     const double *radiation, const double *forcing,
                     const double *allowance, double sample_rate,
                     int n_samples) {
    ForcedBank bank;
    bank.modes = modes;
    bank.n_modes = n_modes;
    bank.quad = quad;
    bank.initial_q = initial_q;
    bank.initial_v = initial_v;
    bank.radiation = radiation;
    bank.forcing = forcing;
    bank.allowance = allowance;
    bank.sample_rate = sample_rate;
    bank.n_samples = n_samples;
    bank.measure_energy = true;
    return bank;
}

std::vector<ForcedMode> make_states(const ForcedBank &bank,
                                    SparseSummary &summary) {
    std::vector<ForcedMode> states;
    states.reserve(static_cast<size_t>(bank.n_modes));
    for (int j = 0; j < bank.n_modes; ++j) {
        states.push_back(forced_detail::make_mode(bank, j));
        summary.ledger.initial += modal_energy(states.back());
    }
    return states;
}

double total_vibration(const std::vector<ForcedMode> &states) {
    double result = 0.0;
    for (const auto &mode : states) result += modal_energy(mode);
    return result;
}

void record_sample(SparseSummary &summary, const EnergyStep &step,
                   double allowance) {
    auto &ledger = summary.ledger;
    ledger.work += step.work;
    ledger.radiated += step.radiated;
    ledger.nonradiative += step.nonradiative;
    summary.final_vibration = step.energy;
    const double residual = step.energy - ledger.initial - ledger.work
        + ledger.radiated + ledger.nonradiative;
    summary.max_residual = std::max(summary.max_residual,
                                    std::abs(residual));
    summary.max_vibration = std::max(summary.max_vibration,
                                     std::abs(step.energy));
    summary.max_work = std::max(summary.max_work, std::abs(ledger.work));
    summary.max_radiated = std::max(summary.max_radiated,
                                    std::abs(ledger.radiated));
    summary.max_loss = std::max(summary.max_loss,
                                std::abs(ledger.nonradiative));
    summary.max_work_ratio = std::max(summary.max_work_ratio,
                                      work_ratio(ledger.work, allowance));
}

void record_mode_loss(SparseSummary &summary, const ForcedMode &mode,
                      double dissipated) {
    const double resistance = mode.radiation + mode.nonradiative;
    if (resistance <= 0.0) return;
    summary.ledger.radiated += dissipated * mode.radiation / resistance;
    summary.ledger.nonradiative += dissipated * mode.nonradiative / resistance;
}

void record_gap(SparseSummary &summary, std::vector<ForcedMode> &states,
                int samples, double sample_rate) {
    if (samples == 0) return;
    summary.max_vibration = std::max(summary.max_vibration,
                                     total_vibration(states));
    for (auto &mode : states) {
        const double before = modal_energy(mode);
        cache_mode_coefficients(mode, samples / sample_rate);
        forced_step(mode, 0.0);
        cache_mode_coefficients(mode, 1.0 / sample_rate);
        record_mode_loss(summary, mode, before - modal_energy(mode));
    }
    summary.final_vibration = total_vibration(states);
    summary.max_vibration = std::max(summary.max_vibration,
                                     summary.final_vibration);
    summary.max_radiated = std::max(summary.max_radiated,
                                    std::abs(summary.ledger.radiated));
    summary.max_loss = std::max(summary.max_loss,
                                std::abs(summary.ledger.nonradiative));
    const double residual = summary.final_vibration - summary.ledger.initial
        - summary.ledger.work + summary.ledger.radiated
        + summary.ledger.nonradiative;
    summary.max_residual = std::max(summary.max_residual,
                                    std::abs(residual));
}

double allowance_at(const ForcedBank &bank, int sample) {
    return bank.allowance == nullptr
        ? std::numeric_limits<double>::max() : bank.allowance[sample];
}

void summarize_interval(SparseSummary &summary,
                        std::vector<ForcedMode> &states,
                        const ForcedBank &bank, int packed, int length) {
    for (int i = 0; i < length; ++i) {
        EnergyStep step;
        for (int j = 0; j < bank.n_modes; ++j) {
            forced_detail::advance_energy_mode(
                bank, states[static_cast<size_t>(j)], j, packed + i, step);
        }
        record_sample(summary, step, allowance_at(bank, packed + i));
    }
}

bool summarize(const ForcedBank &bank, SparseSummary &summary,
               const int *offsets, const int *lengths, int count, int tail,
               double sample_rate) {
    auto states = make_states(bank, summary);
    int packed = 0;
    int end = 0;
    for (int interval = 0; interval < count; ++interval) {
        record_gap(summary, states, offsets[interval] - end, sample_rate);
        summarize_interval(summary, states, bank, packed, lengths[interval]);
        if (!summary_is_finite(summary)) return false;
        packed += lengths[interval];
        end = offsets[interval] + lengths[interval];
    }
    record_gap(summary, states, tail, sample_rate);
    return summary_is_finite(summary);
}

}  // namespace sparse_detail

int sparse_output_error(double *summary, size_t scratch_budget, int modes) {
    const bool present = summary != nullptr
        && scratch_budget >= static_cast<size_t>(modes) * 256;
    return present ? 0 : -1;
}

int sparse_validation_error(const forced_detail::ForcedBank &bank,
                            const int *offsets, const int *lengths,
                            int count, int tail, double *summary,
                            size_t scratch_budget) {
    const int code = forced_detail::validate_sparse(
        bank, offsets, lengths, count, tail);
    if (code != 0) return code;
    return sparse_output_error(summary, scratch_budget, bank.n_modes);
}

int measure_principled_modal_energy_sparse_summary_impl(
    const double *modes, int n_modes, const double *quad,
    const double *initial_q, const double *initial_v,
    const double *radiation_resistance, const double *forcing_tracks,
    const double *allowance_tracks, const int *interval_offsets,
    const int *interval_lengths, int n_intervals, int n_drive_samples,
    int tail_samples, double sample_rate, double *out_summary,
    size_t scratch_budget) {
    auto bank = sparse_detail::make_bank(
        modes, n_modes, quad, initial_q, initial_v, radiation_resistance,
        forcing_tracks, allowance_tracks, sample_rate, n_drive_samples);
    bank.summary = nullptr;
    bank.n_drive_samples = n_drive_samples;
    const int error = sparse_validation_error(
        bank, interval_offsets, interval_lengths, n_intervals, tail_samples,
        out_summary, scratch_budget);
    if (error != 0) return error;
    sparse_detail::SparseSummary summary;
    if (!sparse_detail::summarize(bank, summary, interval_offsets,
                                  interval_lengths, n_intervals,
                                  tail_samples, sample_rate)) return -2;
    const auto values = sparse_detail::summary_values(summary);
    std::copy(values.begin(), values.end(), out_summary);
    return 0;
}

}  // namespace pbr
