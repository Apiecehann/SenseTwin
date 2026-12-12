// Test-only query surface for the instrumented SDT stub.
//
// Production code must not call these functions. They expose the deterministic
// stub's per-sample trace so bridge tests can distinguish a missing DSP advance
// from a duplicated one without inferring either from radiated audio.
#pragma once

// The instrumented bridge target exports these explicitly; keeping the
// declaration non-exporting prevents leakage into the production SDT bridge.
#define SDT_STUB_API

#ifdef __cplusplus
extern "C" {
#endif

SDT_STUB_API void SDTStub_ResetTrace(void);
SDT_STUB_API int SDTStub_TraceCount(void);
SDT_STUB_API int SDTStub_TraceAt(int index, int *resonator_id,
                                 double *velocity, double *force);
SDT_STUB_API int SDTStub_LastDspCount(int resonator_id);
SDT_STUB_API double SDTStub_LastVelocity(int resonator_id);
SDT_STUB_API double SDTStub_LastForce(int resonator_id);

#ifdef __cplusplus
}
#endif
