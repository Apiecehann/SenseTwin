// Independent work and loss ledgers for physical forced-ZOH modal states.
#include "forced_bank.h"

#include "forced_bank_internal.hpp"

namespace pbr {
namespace {

using forced_detail::ForcedBank;
using forced_detail::EnergyLedger;
using forced_detail::EnergyStep;

bool outputs_are_finite(const std::vector<double> &energy,
                        const std::vector<double> &work,
                        const std::vector<double> &radiated,
                        const std::vector<double> &nonradiative,
                        const std::vector<double> &residual) {
    return all_true({
        finite_array(energy.data(), energy.size()),
        finite_array(work.data(), work.size()),
        finite_array(radiated.data(), radiated.size()),
        finite_array(nonradiative.data(), nonradiative.size()),
        finite_array(residual.data(), residual.size()),
    });
}

bool render_energy(const ForcedBank &bank) {
    const size_t samples = static_cast<size_t>(bank.n_samples);
    std::vector<double> energy(samples), work(samples), radiated(samples);
    std::vector<double> nonradiative(samples), residual(samples);
    EnergyLedger ledger;
    std::vector<ForcedMode> states = forced_detail::make_energy_states(
        bank, ledger);
    for (int i = 0; i < bank.n_samples; ++i) {
        const EnergyStep step = forced_detail::measure_energy_sample(
            bank, states, i);
        ledger.work += step.work;
        ledger.radiated += step.radiated;
        ledger.nonradiative += step.nonradiative;
        const size_t out = static_cast<size_t>(i);
        energy[out] = step.energy;
        work[out] = ledger.work;
        radiated[out] = ledger.radiated;
        nonradiative[out] = ledger.nonradiative;
        residual[out] = step.energy - ledger.initial - ledger.work
            + ledger.radiated + ledger.nonradiative;
    }
    if (!outputs_are_finite(energy, work, radiated, nonradiative,
                            residual)) return false;
    std::copy(energy.begin(), energy.end(), bank.energy);
    std::copy(work.begin(), work.end(), bank.work);
    std::copy(radiated.begin(), radiated.end(), bank.radiated);
    std::copy(nonradiative.begin(), nonradiative.end(), bank.nonradiative);
    std::copy(residual.begin(), residual.end(), bank.residual);
    return true;
}

}  // namespace

int measure_principled_modal_energy_forced_impl(
    const double *modes, int n_modes, const double *quad,
    const double *initial_q, const double *initial_v,
    const double *radiation_resistance, const double *forcing_tracks,
    double sample_rate, double *out_energy, double *out_input_work,
    double *out_radiated_energy, double *out_nonradiative_loss,
    double *out_balance_residual, int n_samples
) {
    ForcedBank bank;
    bank.modes = modes;
    bank.quad = quad;
    bank.initial_q = initial_q;
    bank.initial_v = initial_v;
    bank.radiation = radiation_resistance;
    bank.forcing = forcing_tracks;
    bank.energy = out_energy;
    bank.work = out_input_work;
    bank.radiated = out_radiated_energy;
    bank.nonradiative = out_nonradiative_loss;
    bank.residual = out_balance_residual;
    bank.n_modes = n_modes;
    bank.n_samples = n_samples;
    bank.sample_rate = sample_rate;
    bank.measure_energy = true;
    const int code = forced_detail::validate(bank);
    if (code != 0) return code;
    return render_energy(bank) ? 0 : -2;
}

}  // namespace pbr
