// Focused native D2 diagnostics: bounded waves and numerical equivalence.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <vector>

#include "continuous_bank.h"
#include "forced_bank_internal.hpp"
#include "pbr_parallel.h"

namespace {

constexpr int kSamples = 65537;
constexpr int kModes = 40;
constexpr double kRate = 48000.0;

void require(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}

void compare(const std::vector<double> &a, const std::vector<double> &b,
             const char *label) {
    require(a.size() == b.size(), "size mismatch");
    double max_abs = 0.0;
    double scale = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        max_abs = std::max(max_abs, std::abs(a[i] - b[i]));
        scale = std::max(scale, std::abs(b[i]));
    }
    const double relative = max_abs / std::max(scale, 1.0e-300);
    std::printf("%s max_abs=%.17g relative=%.17g\n", label, max_abs, relative);
    require(max_abs <= 1.0e-12 + 1.0e-9 * scale, "numeric mismatch");
}

std::vector<double> modes() {
    std::vector<double> rows(4 * kModes);
    for (int j = 0; j < kModes; ++j) {
        rows[4 * j] = 300.0 + 71.0 * j;
        rows[4 * j + 1] = 0.08 + 0.001 * j;
        rows[4 * j + 2] = 0.5 + 0.01 * j;
        rows[4 * j + 3] = 0.2 - 0.003 * j;
    }
    return rows;
}

std::vector<double> drive() {
    std::vector<double> values(kModes * kSamples, 0.0);
    for (int j = 0; j < kModes; ++j) {
        for (int i = 0; i < kSamples; ++i) {
            values[j * kSamples + i] = 0.01 * std::sin(0.17 * i + 0.3 * j);
        }
    }
    return values;
}

size_t audio_slot_bytes() {
    return 2 * kSamples * sizeof(double) + pbr::kWaveSlotOverheadBytes;
}

void test_continuous_waves() {
    const auto rows = modes();
    const auto forcing = drive();
    const size_t slot = audio_slot_bytes();
    auto &runtime = pbr::ParallelRuntime::instance();
    runtime.reset_stats();
    std::vector<double> parallel(kSamples, 0.25), serial(kSamples, 0.25);
    require(pbr::render_principled_bank_from_tracks_impl(
        rows.data(), kModes, nullptr, nullptr, nullptr, 0, forcing.data(),
        kRate, parallel.data(), kSamples, 3 * slot) == 0, "continuous TBB");
    require(pbr::render_principled_bank_from_tracks_impl(
        rows.data(), kModes, nullptr, nullptr, nullptr, 0, forcing.data(),
        kRate, serial.data(), kSamples, slot) == 0, "continuous serial");
    compare(parallel, serial, "continuous TBB-vs-serial");
    const auto stats = runtime.stats();
    require(stats.waves == 2, "reduced-B wave count");
#ifdef PBR_ENABLE_TBB
    require(stats.max_active >= 2, "wave concurrency");
#else
    require(stats.max_active == 1, "serial active count");
#endif
    require(stats.max_active <= 8, "arena bound");
    std::printf("reduced-B waves=%llu blocks=%llu max_active=%llu arena=%d\n",
                static_cast<unsigned long long>(stats.waves),
                static_cast<unsigned long long>(stats.blocks),
                static_cast<unsigned long long>(stats.max_active),
                stats.arena_threads);
    runtime.reset_stats();
    require(pbr::render_principled_bank_from_tracks_impl(
        rows.data(), kModes, nullptr, nullptr, nullptr, 0, forcing.data(),
        kRate, serial.data(), kSamples, slot) == 0, "continuous fallback");
    require(runtime.stats().waves == 0, "serial wave count");
    require(runtime.stats().fallbacks == 1, "serial fallback count");
}

void test_forced_waves() {
    std::vector<double> final_q(kModes), final_v(kModes);
    const auto rows = modes();
    const auto forcing = drive();
    const size_t slot = pbr::forced_detail::forced_slot_bytes(kSamples);
    std::vector<double> parallel(kSamples, 0.25), serial(kSamples, 0.25);
    require(pbr::render_principled_bank_from_forcing_impl(
        rows.data(), kModes, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
        forcing.data(), kRate, parallel.data(), final_q.data(),
        final_v.data(), kSamples, 8 * slot) == 0,
        "forced TBB");
    const auto expected_q = final_q;
    const auto expected_v = final_v;
    std::fill(final_q.begin(), final_q.end(), 0.0);
    std::fill(final_v.begin(), final_v.end(), 0.0);
    require(pbr::render_principled_bank_from_forcing_impl(
        rows.data(), kModes, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
        forcing.data(), kRate, serial.data(), final_q.data(),
        final_v.data(), kSamples, slot) == 0,
        "forced serial");
    compare(parallel, serial, "forced TBB-vs-serial");
    compare(final_q, expected_q, "forced final position");
    compare(final_v, expected_v, "forced final velocity");
    const auto before = serial;
    require(pbr::render_principled_bank_from_forcing_impl(
        rows.data(), kModes, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
        forcing.data(), kRate, serial.data(), final_q.data(),
        final_v.data(), kSamples, slot - 1) == -1,
        "minimal scratch rejection");
    compare(serial, before, "forced scratch no-write");
}

}  // namespace

int main() {
    try {
        test_continuous_waves();
        test_forced_waves();
        std::puts("native D2 diagnostics passed");
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "native D2 failure: %s\n", error.what());
        return 1;
    }
}
