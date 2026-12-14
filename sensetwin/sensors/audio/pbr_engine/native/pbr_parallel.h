// Fixed-width scheduling, bounded scratch admission and ordered slot waves.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace pbr {

constexpr int kFixedParallelism = PBR_FIXED_PARALLELISM;
constexpr int kModeBlockWidth = 8;
// Conservative allowance for the eight caller-visible slot objects and
// scheduler callback storage; payload bytes are supplied separately.
constexpr size_t kWaveSlotOverheadBytes = 512;
static_assert(kFixedParallelism == 8, "PBR fixed parallelism must be 8");

size_t scratch_limit_bytes();
int mode_block_count(int n_modes);

// A wave owns at most eight caller-provided slots. Each slot_bytes includes all
// private render storage for one item. Zero-byte slots are unconstrained.
struct WaveAdmission {
    int remaining_items = 0;
    size_t slot_bytes = 0;
    size_t scratch_bytes = 0;

    int admitted() const;
    bool serial_fallback() const;
};

class ParallelRuntime {
public:
    static ParallelRuntime &instance();

    // Renders ascending waves, then merges each wave in ascending item order.
    // Slots are reused and must be fully overwritten by render. A B<2 decision
    // runs one slot serially; B==0 means the checked budget cannot fit even one
    // slot and returns false without invoking callbacks. Exceptions propagate.
    template <typename Slot, typename Render, typename Merge>
    bool run_waves(int n_items, size_t slot_bytes, size_t scratch_bytes,
                   std::vector<Slot> &slots, const Render &render,
                   const Merge &merge) {
        const WaveAdmission plan{n_items, slot_bytes, scratch_bytes};
        const int width = plan.admitted();
        if (!prepare_slots(plan, width, slots)) return false;
        run_sequence(n_items, width, slots, render, merge);
        record_fallback(n_items > 0 && width < 2);
        return true;
    }

    // Independent non-SDT descriptors use this same arena, never a new pool.
    void run_independent(int count, const std::function<void(int)> &execute);
    void run_range(size_t count, const std::function<void(size_t)> &execute);

#ifdef PBR_PARALLEL_INSTRUMENTATION
    struct Stats {
        uint64_t waves = 0;
        uint64_t blocks = 0;
        uint64_t fallbacks = 0;
        uint64_t max_active = 0;
        int arena_threads = 0;
    };
    Stats stats() const;
    void reset_stats();
#endif

private:
    ParallelRuntime();
    void run_wave(int first, int count,
                  const std::function<void(int)> &render);
    void run_serial(int first, int count,
                    const std::function<void(int)> &render);
    void run_one(int index, const std::function<void(int)> &execute);
    void record_fallback(bool fallback);

    template <typename Slot>
    bool prepare_slots(const WaveAdmission &plan, int width,
                       std::vector<Slot> &slots) {
        if (plan.remaining_items > 0 && width == 0) return false;
        slots.resize(static_cast<size_t>(width));
        return true;
    }

    template <typename Slot, typename Render, typename Merge>
    void run_sequence(int n_items, int width, std::vector<Slot> &slots,
                      const Render &render, const Merge &merge) {
        int first = 0;
        while (first < n_items) {
            const int count = std::min(width, n_items - first);
            run_batch(first, count, slots, render);
            for (int i = 0; i < count; ++i) {
                merge(first + i, slots[static_cast<size_t>(i)]);
            }
            first += count;
        }
    }

    template <typename Slot, typename Render>
    void run_batch(int first, int count, std::vector<Slot> &slots,
                   const Render &render) {
        const auto task = [&](int item) {
            const size_t slot = static_cast<size_t>(item - first);
            render(item, slots[slot]);
        };
        if (count >= 2) run_wave(first, count, task);
        else run_serial(first, count, task);
    }

#ifdef PBR_PARALLEL_INSTRUMENTATION
    mutable std::atomic<uint64_t> waves_{0};
    mutable std::atomic<uint64_t> blocks_{0};
    mutable std::atomic<uint64_t> fallbacks_{0};
    mutable std::atomic<uint64_t> max_active_{0};
#endif
};

}  // namespace pbr
