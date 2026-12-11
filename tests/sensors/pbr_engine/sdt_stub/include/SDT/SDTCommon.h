// Stub of the Sound Design Toolkit C API.
//
// The PBR bridge links against SDT sources that live outside this repository,
// so nothing here compiles it. This stub declares the calls the bridge makes,
// which lets a build of the bridge run in tests. It proves the bridge's own
// translation units agree with each other; it cannot prove compatibility with
// any particular SDT revision. The resonator/contact implementations are
// deterministic test doubles, not acoustic references.
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

void SDT_setSampleRate(double value);
double SDT_getSampleRate(void);

#ifdef __cplusplus
}
#endif
