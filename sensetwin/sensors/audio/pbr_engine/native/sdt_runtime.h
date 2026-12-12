// Runtime support for the optional SDT-backed voices: the per-image
// sample-rate session, RAII owners for the SDT heap types and the mapping from
// physical modal parameters to SDT resonator settings.
#pragma once

#include <algorithm>
#include <cstdint>
#include <mutex>

#include "pbr_common.h"

extern "C" {
#include "SDT/SDTCommon.h"
#include "SDT/SDTResonators.h"
}

namespace pbr {

// Reseeds the SDT bench generator. Defined by the SDT sources shipped with
// this bridge, not by the bridge itself.
extern "C" void sdt_bench_seed(uint64_t seed);

// SDT keeps the sample rate and its generator state in process globals, so
// every SDT-backed entry point in this pbr_sdt image holds one session for the
// whole render. The mutex does not cover other images or direct SDT calls.
class SdtSession {
public:
    explicit SdtSession(double sample_rate);
    ~SdtSession();
    SdtSession(const SdtSession &) = delete;
    SdtSession &operator=(const SdtSession &) = delete;

private:
    std::unique_lock<std::mutex> lock_;
};

// SDT reports decay as a time constant rather than as RT60.
inline double sdt_decay_from_rt60(double rt60_s, double floor_s) {
    return 2.0 * std::max(rt60_s, floor_s) / ln1000();
}

// RAII owner for one SDT heap type; each type is released through its own hook.
template <typename T, void (*Free)(T *)>
class SdtOwner {
public:
    explicit SdtOwner(T *pointer = nullptr) : pointer_(pointer) {}
    ~SdtOwner() {
        if (pointer_) Free(pointer_);
    }
    SdtOwner(const SdtOwner &) = delete;
    SdtOwner &operator=(const SdtOwner &) = delete;
    SdtOwner(SdtOwner &&other) noexcept : pointer_(other.pointer_) {
        other.pointer_ = nullptr;
    }
    SdtOwner &operator=(SdtOwner &&other) noexcept {
        if (this != &other) {
            if (pointer_) Free(pointer_);
            pointer_ = other.pointer_;
            other.pointer_ = nullptr;
        }
        return *this;
    }
    T *get() const { return pointer_; }
    bool valid() const { return pointer_ != nullptr; }

private:
    T *pointer_;
};

// Configures `n_modes` modes from physical parameters; `gain` is the radiation
// gain into pickup 0.
void configure_modes(SDTResonator *resonator, const double *frequency_hz,
                     const double *rt60_s, const double *modal_mass_kg,
                     const double *gain, int n_modes, double sample_rate);

// Turns a single-mode resonator into a pure velocity source, which is how the
// friction voice injects the guide's slip velocity.
void configure_velocity_source(SDTResonator *resonator);

}  // namespace pbr
