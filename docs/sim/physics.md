# Physics Presets

## Process Configuration

`InstanceCfg` owns the resolution, width, seed, device, capture mode, and viewer for a process. A task declares sampling requirements; `InstanceCfg.verify` refuses a preset that cannot satisfy them.

## Presets

| Preset | Contact pitch | Solver step | Reference contact samples | Runtime |
| :--- | ---: | ---: | ---: | :--- |
| `precise` | 600 Hz | 166.7 us | 12.5 per period | Reference path |
| `approximate` | 300 Hz | 166.7 us | 6.25 per period | Lower simulation cost |

Both presets hold the 30 Hz control rate. The 166.7 us solver step is the measured plateau for this stack.

## CUDA Graph Capture

Capture mode is part of run provenance because a CUDA graph is a physical execution path, not a cache of the eager path.

IsaacLab 3.0.0 schedules Newton capture through `_invalidate_graph()` and records it through `_capture_graph(capture_target)`. SenseTwin records that window on a fresh non-blocking stream, with Torch routed onto it, in CUDA's relaxed capture mode. Each part has a current requirement:

- The non-blocking stream prevents implicit synchronization with stream 0, which CUDA refuses during capture (`cudaErrorStreamCaptureImplicit`, 906).
- Routing Torch onto that stream records Torch work performed inside the window instead of executing it only once and losing it from replay.
- Relaxed mode tolerates capture-unsafe calls such as a lazy allocator grow (`cudaErrorStreamCaptureUnsupported`, 900). It does not make inherently conflicting calls such as a context synchronize capturable.

On CUDA 12.3-or-newer drivers, a kernel first compiled inside the window is captured. Module loading does not need a separate guard.

The recorded body is Warp work only: solver kernels, post-actuator hooks, and the Newton sensor update. `tests/sim/test_capture_audit.py` replays one real scene build through Warp's own window when `SENSETWIN_CAPTURE_AUDIT=1` is set, with and without tactile, and turns a Torch call in the region into a test failure.

The coupled gel-pad manager uses Newton's capture window because the window affects its readings. This adapter is marked `PENDING FIX` until a stable upstream contract can replace it.

## Contact Model And Coupling

The physics block uses Newton's collision pipeline with the hydroelastic SDF model. A compliant pad contact is a distributed pressure face rather than a point, and the project's grasp measurements use this path.

A coupled MJWarp + VBD run keeps that pipeline as the rigid half's contact source. `sensetwin.sensors.tactile.backends.newton_pad_solver` builds both sub-solvers against the task's own blocks and gives the rigid solver the buffer filled by the pipeline.

IsaacLab v3's `coupled_mjwarp_vbd_manager` refuses a rigid half that reads Newton's contacts and a run that reports contacts. SenseTwin's coupled route owns the pair assembly so the task can use both.

Contact reporting is part of that assembly. The rigid half implements `update_contacts`, converting MuJoCo forces for the pipeline's contacts back into the shared buffer, and the shared task block's two contact sensors are created before the solver is built.
