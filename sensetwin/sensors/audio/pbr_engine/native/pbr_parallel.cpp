// One process-wide fixed-width arena; no per-job thread pools are created.
#include "pbr_parallel.h"

#include "pbr_common.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>

#ifdef PBR_ENABLE_TBB
#include <tbb/task_arena.h>
#include <tbb/parallel_for.h>
#endif

namespace pbr {
namespace {

constexpr size_t kDefaultScratchBytes = 256ULL * 1024ULL * 1024ULL;

#ifdef PBR_PARALLEL_INSTRUMENTATION
std::atomic<uint64_t> g_active{0};
#endif

#ifdef PBR_ENABLE_TBB
tbb::task_arena &shared_arena() {
    static tbb::task_arena arena(kFixedParallelism);
    return arena;
}
#endif

bool scratch_text_present(const char *text) {
    return text != nullptr && *text != '\0';
}

bool parse_scratch_text(const char *text, unsigned long long &value) {
    errno = 0;
    char *end = nullptr;
    value = std::strtoull(text, &end, 10);
    return all_true({errno == 0, end != text, *end == '\0', text[0] != '-'});
}

size_t read_scratch_limit() {
    const char *text = std::getenv("SENSETWIN_PBR_SCRATCH_LIMIT_BYTES");
    if (!scratch_text_present(text)) return kDefaultScratchBytes;
    unsigned long long value = 0;
    if (!parse_scratch_text(text, value)) return kDefaultScratchBytes;
    return static_cast<size_t>(value);
}

}  // namespace

size_t scratch_limit_bytes() {
    static const size_t limit = read_scratch_limit();
    return limit;
}

int mode_block_count(int n_modes) {
    if (n_modes <= 0) return 0;
    return (n_modes - 1) / kModeBlockWidth + 1;
}

int WaveAdmission::admitted() const {
    const int width = std::min(kFixedParallelism, remaining_items);
    if (width <= 0 || slot_bytes == 0) return width;
    const size_t admitted = std::min(static_cast<size_t>(width),
                                      scratch_bytes / slot_bytes);
    return static_cast<int>(admitted);
}

bool WaveAdmission::serial_fallback() const {
    return remaining_items > 0 && admitted() < 2;
}

ParallelRuntime::ParallelRuntime() {
#ifdef PBR_ENABLE_TBB
    (void)shared_arena();
#endif
}

ParallelRuntime &ParallelRuntime::instance() {
    static ParallelRuntime runtime;
    return runtime;
}

void ParallelRuntime::run_wave(
    int first, int count, const std::function<void(int)> &render) {
#ifdef PBR_ENABLE_TBB
    shared_arena().execute([&] {
        tbb::parallel_for(first, first + count, [&](int item) {
            run_one(item, render);
        }, tbb::simple_partitioner{});
    });
#else
    run_serial(first, count, render);
#endif
#ifdef PBR_PARALLEL_INSTRUMENTATION
    ++waves_;
#endif
}

void ParallelRuntime::run_serial(
    int first, int count, const std::function<void(int)> &render) {
    for (int i = 0; i < count; ++i) run_one(first + i, render);
}

void ParallelRuntime::record_fallback(bool fallback) {
#ifdef PBR_PARALLEL_INSTRUMENTATION
    if (fallback) ++fallbacks_;
#else
    (void)fallback;
#endif
}

void ParallelRuntime::run_independent(
    int count, const std::function<void(int)> &execute) {
#ifdef PBR_ENABLE_TBB
    shared_arena().execute([&] {
        tbb::parallel_for(0, count, execute, tbb::simple_partitioner{});
    });
#else
    for (int i = 0; i < count; ++i) execute(i);
#endif
}

void ParallelRuntime::run_range(
    size_t count, const std::function<void(size_t)> &execute) {
#ifdef PBR_ENABLE_TBB
    shared_arena().execute([&] {
        tbb::parallel_for(size_t{0}, count, execute, tbb::simple_partitioner{});
    });
#else
    for (size_t i = 0; i < count; ++i) execute(i);
#endif
}

void ParallelRuntime::run_one(
    int index, const std::function<void(int)> &execute) {
    (void)index;
#ifdef PBR_PARALLEL_INSTRUMENTATION
    const uint64_t active = ++g_active;
    uint64_t observed = max_active_;
    while (active > observed
           && !max_active_.compare_exchange_weak(observed, active)) {}
#endif
    execute(index);
#ifdef PBR_PARALLEL_INSTRUMENTATION
    --g_active;
    ++blocks_;
#endif
}

#ifdef PBR_PARALLEL_INSTRUMENTATION
ParallelRuntime::Stats ParallelRuntime::stats() const {
    return {waves_.load(), blocks_.load(), fallbacks_.load(),
            max_active_.load(),
#ifdef PBR_ENABLE_TBB
            shared_arena().max_concurrency()
#else
            kFixedParallelism
#endif
    };
}

void ParallelRuntime::reset_stats() {
    waves_ = 0;
    blocks_ = 0;
    fallbacks_ = 0;
    max_active_ = 0;
    g_active = 0;
}

PBR_ABI uint64_t sdt_pbr_test_parallel_waves() {
    return ParallelRuntime::instance().stats().waves;
}

PBR_ABI uint64_t sdt_pbr_test_parallel_fallbacks() {
    return ParallelRuntime::instance().stats().fallbacks;
}

PBR_ABI uint64_t sdt_pbr_test_parallel_max_active() {
    return ParallelRuntime::instance().stats().max_active;
}
#endif

}  // namespace pbr
