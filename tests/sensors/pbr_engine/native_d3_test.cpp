// Focused native D3 diagnostics for all bounded-wave energy paths.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>

#include "native_d3_dispatch_test.hpp"
#include "native_d3_rejection_test.hpp"
#include "native_d3_test_support.hpp"

namespace {

using d3::Case;
using d3::Outputs;
using d3::require;
using d3::require_unchanged;

void run_parallel_case(const Case &c) {
    const size_t slot = d3::slot_bytes(c.n_samples);
    const size_t extra = 7 * slot;
    Outputs modal_parallel(c.n_samples), modal_serial(c.n_samples);
    require(d3::modal(c, modal_parallel, d3::energy_min(c.n_samples) + extra)
            == 0, "modal wave render");
    require(d3::modal(c, modal_serial, d3::energy_min(c.n_samples)) == 0,
            "modal serial fallback");
    d3::compare_outputs(modal_parallel, modal_serial, "modal wave-vs-serial");
    Outputs forced_parallel(c.n_samples), forced_serial(c.n_samples);
    require(d3::forced(c, forced_parallel, d3::energy_min(c.n_samples) + extra)
            == 0, "forced wave render");
    require(d3::forced(c, forced_serial, d3::energy_min(c.n_samples)) == 0,
            "forced serial fallback");
    d3::compare_outputs(forced_parallel, forced_serial,
                        "forced wave-vs-serial");
    d3::check_residual(c, forced_serial);
    std::vector<double> summary_parallel(10), summary_serial(10);
    require(d3::summary(c, summary_parallel,
                        d3::summary_min(c, false) + extra) == 0,
            "summary wave render");
    require(d3::summary(c, summary_serial, d3::summary_min(c, false)) == 0,
            "summary serial fallback");
    d3::compare(summary_parallel, summary_serial, "summary wave-vs-serial");
    d3::check_summary_parity(c, forced_serial, summary_serial);
    std::vector<double> work_parallel(c.checkpoints.size());
    std::vector<double> work_serial(c.checkpoints.size());
    require(d3::checkpoints(c, summary_parallel, work_parallel,
                            d3::summary_min(c, true) + extra) == 0,
            "checkpoint wave render");
    require(d3::checkpoints(c, summary_serial, work_serial,
                            d3::summary_min(c, true)) == 0,
            "checkpoint serial fallback");
    d3::compare(summary_parallel, summary_serial, "checkpoint summary");
    d3::compare(work_parallel, work_serial, "checkpoint work");
    for (size_t i = 0; i < work_serial.size(); ++i) {
        const int boundary = c.checkpoints[i];
        const double expected = boundary == 0 ? 0.0
            : forced_serial.values[1][static_cast<size_t>(boundary - 1)];
        d3::require(work_serial[i] == expected, "checkpoint lookup");
    }
}

void test_block_boundaries() {
    for (int modes : d3::kModeCounts) {
        for (int samples : d3::kSampleCounts) {
            std::printf("case modes=%d samples=%d\n", modes, samples);
            run_parallel_case(d3::make_case(modes, samples));
        }
    }
}

void test_transactional_staging() {
    const Case c = d3::make_case(17, 129);
    Outputs direct(c.n_samples), staged(c.n_samples);
    require(d3::modal(c, direct, d3::energy_min(c.n_samples)) == 0,
            "modal direct staging");
    require(d3::modal(c, staged, d3::slot_bytes(c.n_samples), true) == 0,
            "modal transactional staging");
    d3::compare_outputs(direct, staged, "modal transactional");
    require(d3::forced(c, direct, d3::energy_min(c.n_samples)) == 0,
            "forced direct staging");
    require(d3::forced(c, staged, d3::slot_bytes(c.n_samples), true) == 0,
            "forced transactional staging");
    d3::compare_outputs(direct, staged, "forced transactional");
}

void test_signed_initial_and_listener_semantics() {
    Case c = d3::make_case(9, 67);
    Outputs base(c.n_samples);
    require(d3::forced(c, base, d3::energy_min(c.n_samples)) == 0,
            "signed forcing case");
    const auto work = base.values[1];
    d3::require(*std::min_element(work.begin(), work.end()) < 0.0,
                "signed negative work");
    d3::require(*std::max_element(work.begin(), work.end()) > 0.0,
                "signed positive work");
    Case changed = c;
    for (int j = 0; j < c.n_modes; ++j) {
        changed.modes[static_cast<size_t>(4 * j + 3)] *= -13.0;
        changed.quad[static_cast<size_t>(j)] *= -7.0;
    }
    Outputs listener(c.n_samples);
    require(d3::forced(changed, listener, d3::energy_min(c.n_samples)) == 0,
            "listener-independent energy");
    d3::compare_outputs(base, listener, "listener irrelevance");
    std::fill(changed.initial_q.begin(), changed.initial_q.end(), 0.0);
    std::fill(changed.initial_v.begin(), changed.initial_v.end(), 0.0);
    require(d3::forced(changed, listener, d3::energy_min(c.n_samples)) == 0,
            "zero initial state");
    d3::require(listener.values[0] != base.values[0],
                "initial state affects energy");
    d3::require(listener.values[4] != base.values[4],
                "initial energy affects residual");
}

void test_scratch_admission() {
    const Case c = d3::make_case(17, 129);
    const size_t slot = d3::slot_bytes(c.n_samples);
    const size_t minimum = d3::energy_min(c.n_samples);
    Outputs modal_serial(c.n_samples), forced_serial(c.n_samples);
    Outputs rejected(c.n_samples), reduced(c.n_samples);
    require(d3::modal(c, rejected, minimum - 1) == -1, "modal under budget");
    require_unchanged(rejected);
    require(d3::forced(c, rejected, minimum - 1) == -1, "forced under budget");
    require_unchanged(rejected);
    require(d3::modal(c, modal_serial, minimum) == 0, "modal critical budget");
    require(d3::forced(c, forced_serial, minimum) == 0,
            "forced critical budget");
    require(d3::modal(c, reduced, minimum + slot) == 0, "modal B=2");
    d3::compare_outputs(modal_serial, reduced, "modal B=2");
    require(d3::forced(c, reduced, minimum + slot) == 0, "forced B=2");
    d3::compare_outputs(forced_serial, reduced, "forced B=2");
    std::vector<double> summary(10, 0.25);
    std::vector<double> work(c.checkpoints.size(), 0.25);
    const size_t smin = d3::summary_min(c, false);
    const size_t cmin = d3::summary_min(c, true);
    require(d3::summary(c, summary, smin - 1) == -1, "summary under budget");
    require(d3::checkpoints(c, summary, work, cmin - 1) == -1,
            "checkpoint under budget");
    for (double item : summary) {
        d3::require(item == 0.25, "summary reject write");
    }
    for (double item : work) d3::require(item == 0.25, "work reject write");
    require(d3::summary(c, summary, smin) == 0, "summary critical budget");
    require(d3::checkpoints(c, summary, work, cmin) == 0,
            "checkpoint critical budget");
#ifdef PBR_PARALLEL_INSTRUMENTATION
    auto &runtime = pbr::ParallelRuntime::instance();
    runtime.reset_stats();
    require(d3::forced(c, forced_serial, minimum) == 0,
            "instrumented fallback");
    d3::require(runtime.stats().fallbacks == 1, "fallback instrumentation");
    d3::require(runtime.stats().waves == 0, "fallback wave count");
    runtime.reset_stats();
    require(d3::forced(c, reduced, minimum + slot) == 0, "instrumented B=2");
    const auto stats = runtime.stats();
    const pbr::WaveAdmission plan{3, slot, 2 * slot};
    std::printf("B=2 admission=%d blocks=%d width=%llu\n", plan.admitted(),
                pbr::mode_block_count(c.n_modes),
                static_cast<unsigned long long>((minimum + slot) / slot));
    std::printf("B=2 waves=%llu blocks=%llu fallbacks=%llu max_active=%llu\n",
                static_cast<unsigned long long>(stats.waves),
                static_cast<unsigned long long>(stats.blocks),
                static_cast<unsigned long long>(stats.fallbacks),
                static_cast<unsigned long long>(stats.max_active));
    d3::require(stats.waves == 1, "B=2 wave count");
    d3::require(stats.max_active <= 8, "B=2 active bound");
#endif
}

void test_large_instrumentation() {
    const Case c = d3::make_case(40, 32769);
    run_parallel_case(c);
#ifdef PBR_PARALLEL_INSTRUMENTATION
    auto &runtime = pbr::ParallelRuntime::instance();
    runtime.reset_stats();
    const size_t extra = 7 * d3::slot_bytes(c.n_samples);
    Outputs out(c.n_samples);
    std::vector<double> summary(10);
    std::vector<double> work(c.checkpoints.size());
    require(d3::modal(c, out, d3::energy_min(c.n_samples) + extra) == 0,
            "large modal");
    require(d3::forced(c, out, d3::energy_min(c.n_samples) + extra) == 0,
            "large forced");
    require(d3::summary(c, summary, d3::summary_min(c, false) + extra) == 0,
            "large summary");
    require(d3::checkpoints(c, summary, work, d3::summary_min(c, true) + extra)
            == 0, "large checkpoints");
    const auto stats = runtime.stats();
    d3::require(stats.waves == 4, "large wave count");
    d3::require(stats.blocks == 20, "large block count");
    d3::require(stats.max_active <= 8, "large active upper bound");
#ifdef PBR_ENABLE_TBB
    d3::require(stats.max_active >= 2, "large wave concurrency");
#else
    d3::require(stats.max_active == 1, "serial active count");
#endif
    std::printf("large waves=%llu blocks=%llu max_active=%llu arena=%d\n",
                static_cast<unsigned long long>(stats.waves),
                static_cast<unsigned long long>(stats.blocks),
                static_cast<unsigned long long>(stats.max_active),
                stats.arena_threads);
#endif
}

}  // namespace

int main() {
    try {
        test_block_boundaries();
        test_transactional_staging();
        test_signed_initial_and_listener_semantics();
        d3_dispatch::run();
        d3_rejection::run();
        test_scratch_admission();
        test_large_instrumentation();
        std::puts("native D3 diagnostics passed");
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "native D3 failure: %s\n", error.what());
        return 1;
    }
}
