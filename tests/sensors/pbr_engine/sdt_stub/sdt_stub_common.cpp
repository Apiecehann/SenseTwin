// Stub implementations for the SDT calls the PBR bridge makes.
//
// Generators are silent and most setters are inert. Resonators and the LuGre
// contact are deterministic so focused bridge tests can observe DSP
// progression; SDTStub.h exposes that trace to tests. This still makes no claim
// about the acoustics of any external SDT revision.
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
