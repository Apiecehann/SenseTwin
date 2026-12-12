// Shared bounded-wave partial storage for native energy and summary paths.
#pragma once

#include <algorithm>
#include <array>
#include <vector>

#include "pbr_common.h"
#include "pbr_parallel.h"

namespace pbr {
namespace detail {

constexpr size_t kEnergyStateBytes = 192;
constexpr size_t kEnergyInitialBytes = sizeof(double);

inline size_t energy_slot_bytes(int n_samples) {
    const size_t samples = static_cast<size_t>(n_samples);
    return 4 * samples * sizeof(double)
        + kModeBlockWidth * kEnergyStateBytes
        + kEnergyInitialBytes + kWaveSlotOverheadBytes;
}

inline size_t energy_staging_bytes(int n_samples, bool transactional) {
    return transactional ? 0 : 5 * static_cast<size_t>(n_samples)
        * sizeof(double);
}

inline bool energy_scratch_valid(int n_modes, size_t scratch_budget,
                                 size_t staging_bytes, size_t slot_bytes) {
    if (scratch_budget < staging_bytes) return false;
    const size_t wave_budget = scratch_budget - staging_bytes;
    return mode_block_count(n_modes) == 0 || wave_budget >= slot_bytes;
}

inline size_t energy_summary_staging_bytes(int n_samples) {
    return 4 * static_cast<size_t>(n_samples) * sizeof(double);
}

class EnergyPlanes {
public:
    EnergyPlanes(int n_samples, std::array<double *, 4> external = {})
        : samples_(static_cast<size_t>(n_samples)) {
        if (external[0] != nullptr) {
            pointers_ = external;
            return;
        }
        allocate_owned();
    }

    double *operator[](size_t plane) { return pointers_[plane]; }
    const double *operator[](size_t plane) const { return pointers_[plane]; }
    size_t size() const { return samples_; }

    void clear() {
        for (double *plane : pointers_) {
            std::fill_n(plane, samples_, 0.0);
        }
    }

    bool finite() const {
        for (const double *plane : pointers_) {
            if (!finite_array(plane, samples_)) return false;
        }
        return true;
    }

private:
    void allocate_owned() {
        for (auto &plane : owned_) plane.resize(samples_);
        for (size_t plane = 0; plane < owned_.size(); ++plane) {
            pointers_[plane] = owned_[plane].data();
        }
    }

    size_t samples_ = 0;
    std::array<std::vector<double>, 4> owned_;
    std::array<double *, 4> pointers_{};
};

inline std::array<double *, 4> energy_external_view(
    bool transactional, std::array<double *, 4> external) {
    const std::array<double *, 4> empty{};
    return transactional ? external : empty;
}

inline double *energy_residual_view(bool transactional, double *output,
                                    std::vector<double> &storage) {
    return transactional ? output : storage.data();
}

struct EnergyRenderBuffers {
    EnergyPlanes planes;
    std::vector<double> residual_storage;
    double *residual = nullptr;

    EnergyRenderBuffers(int n_samples, std::array<double *, 4> external,
                        double *output, bool transactional)
        : planes(n_samples, energy_external_view(transactional, external)),
          residual_storage(transactional ? 0
                                         : static_cast<size_t>(n_samples)),
          residual(energy_residual_view(transactional, output,
                                        residual_storage)) {}
};

struct EnergyBlockSlot {
    std::array<std::vector<double>, 4> partial;
    double initial = 0.0;
    bool valid = true;

    void reset(size_t samples) {
        for (auto &plane : partial) plane.assign(samples, 0.0);
        initial = 0.0;
        valid = true;
    }

    bool finite() const {
        return std::isfinite(initial) && partials_are_finite();
    }

private:
    bool partials_are_finite() const {
        for (const auto &plane : partial) {
            if (!finite_array(plane.data(), plane.size())) return false;
        }
        return true;
    }
};

inline bool merge_allowed(const EnergyBlockSlot &slot, int &status) {
    if (!slot.valid) status = -2;
    return slot.valid && status == 0;
}

inline void merge_energy_planes(EnergyPlanes &planes,
                                const EnergyBlockSlot &slot) {
    for (size_t p = 0; p < 4; ++p) {
        double *merged = planes[p];
        for (size_t i = 0; i < planes.size(); ++i) {
            merged[i] += slot.partial[p][i];
        }
    }
}

inline void merge_energy_slot(EnergyPlanes &planes, double &initial,
                              const EnergyBlockSlot &slot, int &status) {
    if (!merge_allowed(slot, status)) return;
    merge_energy_planes(planes, slot);
    initial += slot.initial;
}

inline bool finish_energy_prefix(EnergyPlanes &planes, double *residual,
                                 double initial, double loss_divisor) {
    double work = 0.0;
    double radiated = 0.0;
    double loss = 0.0;
    for (size_t i = 0; i < planes.size(); ++i) {
        work += planes[1][i];
        radiated += planes[2][i] / loss_divisor;
        loss += planes[3][i] / loss_divisor;
        planes[1][i] = work;
        planes[2][i] = radiated;
        planes[3][i] = loss;
        residual[i] = planes[0][i] - initial - work + radiated + loss;
        if (!all_true({std::isfinite(planes[0][i]), std::isfinite(work),
                       std::isfinite(radiated), std::isfinite(loss),
                       std::isfinite(residual[i])})) return false;
    }
    return true;
}

inline int finish_energy_render(int code, EnergyPlanes &planes,
                                double *residual, double initial,
                                double loss_divisor) {
    if (code != 0) return code;
    return finish_energy_prefix(planes, residual, initial, loss_divisor)
        ? 0 : -2;
}

inline bool energy_blocks_are_finite(const EnergyPlanes &planes,
                                     double initial) {
    return planes.finite() && std::isfinite(initial);
}

inline int energy_block_status(int status, const EnergyPlanes &planes,
                               double initial) {
    if (status != 0) return status;
    return energy_blocks_are_finite(planes, initial) ? 0 : -2;
}

template <typename Slot, typename RenderBlock>
int render_energy_blocks(int n_modes, size_t slot_bytes,
                         size_t scratch_budget, size_t staging_bytes,
                         EnergyPlanes &planes, double &initial,
                         std::vector<Slot> &slots,
                         const RenderBlock &render_block) {
    if (!energy_scratch_valid(n_modes, scratch_budget, staging_bytes,
                              slot_bytes)) return -1;
    const size_t wave_budget = scratch_budget - staging_bytes;
    int status = 0;
    const int blocks = mode_block_count(n_modes);
    const auto render = [&](int block, Slot &slot) {
        slot.reset(planes.size());
        render_block(block, slot);
    };
    const auto merge = [&](int, const Slot &slot) {
        merge_energy_slot(planes, initial, slot, status);
    };
    const bool admitted = ParallelRuntime::instance().run_waves(
        blocks, slot_bytes, wave_budget, slots, render, merge);
    if (!admitted) return -1;
    return energy_block_status(status, planes, initial);
}

}  // namespace detail
}  // namespace pbr
