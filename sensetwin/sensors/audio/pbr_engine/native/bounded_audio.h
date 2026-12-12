// Shared transactional bounded-wave audio rendering for native modal banks.
#pragma once

#include <algorithm>
#include <vector>

#include "pbr_common.h"
#include "pbr_parallel.h"

namespace pbr {
namespace detail {

template <typename Slot>
void merge_audio_partial(std::vector<double> &rendered, const Slot &slot,
                         int &status) {
    if (!slot.valid) status = -2;
    if (!slot.valid || status != 0) return;
    for (size_t i = 0; i < rendered.size(); ++i) {
        rendered[i] += slot.partial[i];
    }
}

inline int commit_audio_partials(std::vector<double> &rendered, double *audio) {
    if (!finite_array(rendered.data(), rendered.size())) return -2;
    std::copy(rendered.begin(), rendered.end(), audio);
    return 0;
}

// The caller's slot_bytes must include the seeded output copy, private partial,
// private drive/state storage and scheduler overhead. No allocation is admitted
// beyond that per-slot bound; B<2 executes the same partial path serially.
inline int finish_audio_render(std::vector<double> &rendered, double *audio,
                        int status) {
    if (status != 0) return status;
    return commit_audio_partials(rendered, audio);
}

template <typename Slot, typename RenderBlock>
int render_bounded_audio(int n_modes, int n_samples, size_t slot_bytes,
                         size_t scratch_budget, double *audio,
                         std::vector<Slot> &slots,
                         const RenderBlock &render_block) {
    if (scratch_budget < slot_bytes) return -1;
    const size_t samples = static_cast<size_t>(n_samples);
    std::vector<double> rendered(audio, audio + samples);
    int status = 0;
    const auto render = [&](int block, Slot &slot) {
        slot.partial.assign(samples, 0.0);
        slot.valid = true;
        render_block(block, slot);
    };
    const auto merge = [&](int, const Slot &slot) {
        merge_audio_partial(rendered, slot, status);
    };
    const bool admitted = ParallelRuntime::instance().run_waves(
        mode_block_count(n_modes), slot_bytes, scratch_budget, slots,
        render, merge);
    if (!admitted) return -1;
    return finish_audio_render(rendered, audio, status);
}

}  // namespace detail
}  // namespace pbr
