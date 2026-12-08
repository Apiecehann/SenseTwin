// Hunt-Crossley contact pulse: the unilateral viscoelastic force of one impact,
// integrated at an oversampled rate and brought back to the output sample rate
// through a causal linear-phase decimation FIR.
#pragma once

#include <vector>

#include "pbr_common.h"

namespace pbr {

// Base-rate span of the decimation FIR. Its causal linear-phase delay is half
// of that span, in base-rate samples.
constexpr int fir_span = 96;

// Taps of the Blackman-windowed decimation kernel for one oversampling factor.
std::vector<double> decimation_kernel(int oversample);

// Renders one impact event into `force` and its time derivative `derivative`,
// both at the output rate and starting at index 0 of the event's own buffer,
// whose length is `capacity`. Returns false when the event is unphysical or
// does not fit; `count` then carries the number of valid samples written.
bool render_contact_pulse(const double *event, double sample_rate,
                          const std::vector<double> &fir8,
                          const std::vector<double> &fir16,
                          double *force, double *derivative, int capacity,
                          int &count);

}  // namespace pbr
