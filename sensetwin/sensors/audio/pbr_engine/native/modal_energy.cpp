// Exact loaded-oscillator energy ledger with bounded ordered block partials.
#include "modal_energy.h"

#include "modal_energy_internal.hpp"

#include <array>
#include <vector>

namespace pbr {
namespace {

using detail::EnergyRenderBuffers;
using modal_detail::ModalEnergyBank;

void commit_outputs(const ModalEnergyBank &bank,
                    const EnergyRenderBuffers &buffers,
                    bool transactional) {
    if (transactional) return;
    std::copy_n(buffers.planes[0], buffers.planes.size(), bank.energy);
    std::copy_n(buffers.planes[1], buffers.planes.size(), bank.work);
    std::copy_n(buffers.planes[2], buffers.planes.size(), bank.radiated);
    std::copy_n(buffers.planes[3], buffers.planes.size(), bank.nonradiative);
    std::copy(buffers.residual_storage.begin(),
              buffers.residual_storage.end(), bank.residual);
}

int render_energy(const ModalEnergyBank &bank, size_t scratch_budget,
                  bool transactional) {
    const size_t slot_bytes = detail::energy_slot_bytes(bank.n_samples);
    const size_t staging = detail::energy_staging_bytes(bank.n_samples,
                                                        transactional);
    if (!detail::energy_scratch_valid(bank.n_modes, scratch_budget, staging,
                                      slot_bytes)) return -1;
    const std::array<double *, 4> external = {
        bank.energy, bank.work, bank.radiated, bank.nonradiative,
    };
    EnergyRenderBuffers buffers(bank.n_samples, external, bank.residual,
                                transactional);
    buffers.planes.clear();
    double initial = 0.0;
    std::vector<detail::EnergyBlockSlot> slots;
    const auto render = [&](int block, detail::EnergyBlockSlot &slot) {
        modal_detail::render_block(bank, block, slot);
    };
    const int code = detail::render_energy_blocks(
        bank.n_modes, slot_bytes, scratch_budget, staging, buffers.planes,
        initial, slots, render);
    const int result = detail::finish_energy_render(
        code, buffers.planes, buffers.residual, 0.0, bank.sample_rate);
    if (result != 0) return result;
    commit_outputs(bank, buffers, transactional);
    return 0;
}

}  // namespace

int measure_principled_modal_energy_impl(
    const double *modes, int n_modes, const double *quad,
    const double *radiation_resistance, const double *drive_tracks,
    double sample_rate, double *out_energy, double *out_input_work,
    double *out_radiated_energy, double *out_nonradiative_loss,
    double *out_balance_residual, int n_samples, size_t scratch_budget,
    bool transactional
) {
    static_assert(sizeof(modal_detail::ModeState)
                  <= detail::kEnergyStateBytes, "modal slot state bound");
    ModalEnergyBank bank;
    bank.modes = modes;
    bank.quad = quad;
    bank.radiation = radiation_resistance;
    bank.drive = drive_tracks;
    bank.energy = out_energy;
    bank.work = out_input_work;
    bank.radiated = out_radiated_energy;
    bank.nonradiative = out_nonradiative_loss;
    bank.residual = out_balance_residual;
    bank.n_modes = n_modes;
    bank.n_samples = n_samples;
    bank.sample_rate = sample_rate;
    const int code = modal_detail::validate(bank);
    if (code != 0) return code;
    return render_energy(bank, scratch_budget, transactional);
}

}  // namespace pbr
