# Physics Presets

`InstanceCfg` owns the resolution, width, seed, device, capture mode, and viewer for a process. A task declares sampling requirements; `InstanceCfg.verify` refuses a preset that cannot satisfy them.

`precise` uses a 600 Hz contact pitch with a 166.7 us solver step. `approximate` uses 300 Hz with the same solver step. Both hold the 30 Hz control rate.

The solver-step plateau is 170-210 us. Finer steps were measured without a grasp benefit and, in one case, with worse placement. The `precise` setting provides 12.5 contact samples per period for the reference task; `approximate` provides 6.25 and retains roughly 11 percent of the measured runtime saving.

CUDA graph capture is a physical realization, not merely a faster copy of the eager path. The recording therefore treats capture mode as part of run provenance.

IsaacLab 3.0.0 schedules Newton capture through `_invalidate_graph()` and records it through `_capture_graph(capture_target)`. SenseTwin wraps the latter with a fresh non-blocking stream and CUDA's relaxed capture mode. The two choices answer different risks: the non-blocking stream prevents implicit synchronization with legacy stream 0, while relaxed mode tolerates potentially unsafe runtime calls from the capture thread when they do not necessarily conflict with the graph. It does not make inherently conflicting calls capturable.

CUDA error 901 reports that an earlier capture was already invalidated; it can surface at the next launch rather than at the failing call. The coupled gel-pad manager keeps Newton's own capture window because measurements showed that the relaxed window changes its readings. This adapter is intentionally marked PENDING FIX until the capture experiment can be replaced by a stable upstream contract.
