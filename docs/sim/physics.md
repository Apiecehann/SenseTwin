# Physics Presets

`InstanceCfg` owns the resolution, width, seed, device, capture mode, and viewer for a process. A task declares sampling requirements; `InstanceCfg.verify` refuses a preset that cannot satisfy them.

`precise` uses a 600 Hz contact pitch with a 166.7 us solver step. `approximate` uses 300 Hz with the same solver step. Both hold the 30 Hz control rate.

The solver-step plateau is 170-210 us. Finer steps were measured without a grasp benefit and, in one case, with worse placement. The `precise` setting provides 12.5 contact samples per period for the reference task; `approximate` provides 6.25 and retains roughly 11 percent of the measured runtime saving.

CUDA graph capture is a physical realization, not merely a faster copy of the eager path. The recording therefore treats capture mode as part of run provenance.

IsaacLab 3.0.0 schedules Newton capture through `_invalidate_graph()` and records it through `_capture_graph(capture_target)`. SenseTwin records that window on a fresh non-blocking stream, with torch routed onto it, in CUDA's relaxed capture mode. The three choices answer three different measurements: a non-blocking stream removes the implicit synchronization with legacy stream 0 that CUDA refuses during capture (`cudaErrorStreamCaptureImplicit`, 906, which relaxed mode does not lift); routing torch means a torch call made while the window is open is recorded rather than executed once and lost from every replay; relaxed mode tolerates a capture-unsafe call such as a lazy allocator grow (`cudaErrorStreamCaptureUnsupported`, 900) without making inherently conflicting calls capturable — a context synchronize fails in every stream and mode combination measured.

Module loading is no longer a reason to open the window: on a CUDA 12.3-or-newer driver, a kernel first compiled inside the window captures in every combination measured on this stack.

The recorded body is Warp work only: solver kernels, the post-actuator hooks, and the Newton sensor update. `tests/sim/test_capture_body.py` holds every SenseTwin callback registered into the step and the vendored step bodies away from torch, and `tests/sim/test_capture_audit.py` replays one real scene build through Warp's own window on request (`SENSETWIN_CAPTURE_AUDIT=1`). That audit is the reason the window can stay defensive rather than load-bearing: if a torch call ever reached the region, Warp's own window refuses it (906) instead of the run losing the call from every replay.

The coupled gel-pad manager keeps Newton's own capture window because measurements showed that this window changes its readings. This adapter is intentionally marked PENDING FIX until it can be replaced by a stable upstream contract.

**Contact model and coupling are two different decisions.** The physics block runs Newton's collision pipeline with the hydroelastic SDF model — a compliant pad's contact is a distributed pressure face rather than a point — and every grasp measurement in this project was taken through it. A coupled MJWarp + VBD run therefore keeps that pipeline as the rigid half's contact source: `sensetwin.sensors.tactile.backends.newton_pad_solver` builds both sub-solvers against the task's own blocks and hands the rigid solver the buffer the pipeline filled. IsaacLab v3's `coupled_mjwarp_vbd_manager` builds the same pair but refuses a rigid half that reads Newton's contacts and a run that reports contacts; the coupled route owns its assembly so that neither refusal applies. Reporting is kept as well: the rigid half implements `update_contacts`, which converts the forces MuJoCo solved for the pipeline's contacts back into the shared buffer, and the shared task block's two contact sensors are created before the solver is built.
