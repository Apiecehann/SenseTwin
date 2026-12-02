# Physics Presets

`InstanceCfg` owns the resolution, width, seed, device, capture mode, and viewer for a process. A task declares sampling requirements; `InstanceCfg.verify` refuses a preset that cannot satisfy them.

`precise` uses a 600 Hz contact pitch with a 166.7 us solver step. `approximate` uses 300 Hz with the same solver step. Both hold the 30 Hz control rate.

The solver-step plateau is 170-210 us. Finer steps were measured without a grasp benefit and, in one case, with worse placement. The `precise` setting provides 12.5 contact samples per period for the reference task; `approximate` provides 6.25 and retains roughly 11 percent of the measured runtime saving.

CUDA graph capture is a physical realization, not merely a faster copy of the eager path. The recording therefore treats capture mode as part of run provenance.
