// Vocabulary shared by every native PBR library: the export attribute, the
// physical constants and the requirement-list predicates used to validate an
// entry point's arguments.
//
// Validation is written as a list of requirements (`all_true`, `finite_values`,
// `finite_array`) rather than a chain of negations. An entry point then reads
// as the contract it enforces, and no single function carries the whole input
// contract in its own branch count.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <initializer_list>

#if defined(_WIN32)
#  define PBR_ABI extern "C" __declspec(dllexport)
#else
#  define PBR_ABI extern "C" __attribute__((visibility("default")))
#endif

namespace pbr {

constexpr double pi = 3.14159265358979323846;

// RT60 is the time for a response to fall by 60 dB, which is ln(1000) time
// constants. The analytic modal bank speaks a decay rate and SDT speaks a
// decay time, so both directions start from this one definition.
inline double ln1000() { return std::log(1000.0); }

inline bool in_range(double value, double lo, double hi) {
    return value >= lo && value <= hi;
}

// True when every element of a buffer is finite.
inline bool finite_array(const double *values, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        if (!std::isfinite(values[i])) return false;
    }
    return true;
}

// True when every scalar of a parameter set is finite.
inline bool finite_values(std::initializer_list<double> values) {
    for (double value : values) {
        if (!std::isfinite(value)) return false;
    }
    return true;
}

// True when every requirement holds. Requirements are evaluated eagerly, so a
// list must only contain expressions that are safe for any argument.
inline bool all_true(std::initializer_list<bool> requirements) {
    for (bool requirement : requirements) {
        if (!requirement) return false;
    }
    return true;
}

}  // namespace pbr
