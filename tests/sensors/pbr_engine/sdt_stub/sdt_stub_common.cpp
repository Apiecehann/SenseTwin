// Stub implementations for the SDT calls the PBR bridge makes.
//
// Every generator returns silence and every setter is inert, except the
// velocity pair in the resonator stub, which round-trips. The build gate this
// serves asserts that the bridge compiles and links; it makes no claim about
// anyone's acoustics.
#include <cstdint>

#include "SDT/SDTCommon.h"

namespace {

double g_sample_rate = 48000.0;

}  // namespace

extern "C" {

void SDT_setSampleRate(double value) { g_sample_rate = value; }

double SDT_getSampleRate(void) { return g_sample_rate; }

// The bench generator is seeded by the SDT build the bridge links against, not
// by the bridge itself, so the stub only has to define the symbol.
void sdt_bench_seed(uint64_t seed) { (void)seed; }

}  // extern "C"
