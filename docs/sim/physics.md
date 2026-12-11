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

The coupled tiers keep the manager's own capture window because the window affects their readings: the vendored manager cloth still runs, and the two SenseTwin coupler subclasses a pad and a soft specimen run. Each is listed in `newton_capture._KEEP_ITS_OWN_WINDOW`, so the relaxed non-blocking window is given to every other manager and never to them.

## Robot Asset Physics Payload

A robot asset's *variant selection* is part of the physics, not of its appearance. The Panda is spawned as upstream's flat tree with `sensetwin.robots.franka.FRANKA_SPAWN_VARIANTS` — `Physics: mujoco`, `Colliders: primitives` — and the `Physics` variant is what decides how the gripper closes.

```mermaid
flowchart LR
  CFG["FRANKA_SPAWN_VARIANTS<br/>Physics: mujoco, Colliders: primitives"] --> USD["franka_panda.usda + payloads/"]
  USD --> MJC["payloads/Physics/mujoco.usda<br/>mimic equality, finger drive 350/10, armature 0.1"]
  MJC --> MODEL["Newton model<br/>7 arm dofs + 2 finger dofs, equality_constraint_count = 1"]
  MODEL --> CTRL["scripted control: arm gains 400/80, follower moved by the constraint"]
```

Newton has no mimic concept of its own. The Panda's follower jaw (`panda_finger_joint2`) has no drive; it is moved by an equality constraint authored in the `mujoco` payload, so a run that composes the asset's declared `physx` default leaves that jaw free. Measured on this stack with two gel pads and a 0.04 m open command: on `physx` the follower read 0.0001-0.038 m, the pads closed to a **36 mm** gap and one of them pressed the grasped cube's top face; on `mujoco` both joints hold 0.0399999 and the pads stay **75.6 mm** apart. The same payload brings the finger drive (350/10) and a joint armature of 0.1 kg·m²; the arm's own gains stay this project's (400/80, `FRANKA_SCRIPTED_STIFFNESS`), because its actuator group states them explicitly.

## Contact Model And Coupling

The physics block uses Newton's collision pipeline with the hydroelastic SDF model. A compliant pad contact is a distributed pressure face rather than a point, and the project's grasp measurements use this path.

A run that integrates a gel pad or a soft specimen uses `isaaclab_contrib.coupling`: one model partitioned into named entries with disjoint ownership, and a proxy or ADMM interface between them. The rigid entry owns every body and states no explicit shapes, so its view keeps every body's shapes and the world's statics without owning them; the soft entry owns every particle and the static shapes. The task's own `MJWarpSolverCfg` is the rigid entry, so the robot keeps the contact model it was measured with.

```mermaid
flowchart LR
  CFG["CouplerProxyCfg / CouplerAdmmCfg"] --> MGR["NewtonCouplerManager"]
  MGR --> RIG["rigid entry (MJWarp)"]
  MGR --> SOFT["soft entry (VBD)"]
  RIG -. "proxy or ADMM" .-> SOFT
  HOOK["SenseTwin subclass<br/>contact slot / per-substep hooks"] --> MGR
```

Two couplings are selectable by name (`SensorsCfg.pad_coupling`). `proxy` is the default: the contact is resolved once by a solve holding both bodies, and the destination's wrench is harvested. `coupled` states the symmetric ADMM coupling, with no proxy body between the pad and the object. One-way is the proxy's `proxy_relaxation=0`; ADMM has no one-way form.

A proxy mapping's collision pipeline is stated as `None`, which passes the outer pipeline's contacts to the destination. The alternative — leaving the config's own `NewtonCollisionPipelineCfg` — would build a second pipeline at Newton's 10 mm default soft-contact margin, while a pad's whole contact law lives at 0.25 mm.

`sensetwin.sensors.tactile.backends.newton_coupler` is the manager subclass both features run. It sizes each VBD entry's particle-contact list from the finalized model, reports contact forces through the rigid entry's solver (the coupled solver's `update_contacts` raises), and exposes a per-substep seam: a pad carries its gel there, and a soft specimen writes its clip springs and reads its load meter there. The shared task block's two contact sensors are created before the solver is built and read through that slot.

Cloth is the one exception. It still runs the vendored `custom_coupling` manager through `sensetwin.sensors.tactile.backends.newton_audio_legacy`, because its loop reads that manager's private solver slots; migrating it is separate work.

## Raw Contact-Force Capture

The aggregate `PairNormalForce` reading is sufficient for contact and task-state decisions, but it discards the per-contact distribution needed by eccentric support loads. The raw collector observes Newton's solved contact buffer after each solver substep and publishes immutable snapshots without changing the live collision geometry or the solver state.

```mermaid
flowchart LR
    N["Newton Contacts<br/>per-contact wrench · normal · points"] --> H["solver-substep collector"]
    H --> B["separate contact buffer<br/>live geometry preserved"]
    B --> S["immutable snapshot<br/>identity · wrench · geometry · time"]
    S --> A["audio Newton contact adapter"]
    S --> D["contact and force diagnostics"]
```

The collector requests Newton's extended contact-force attribute and exports only active contacts. Each snapshot retains the two shape identities, world association, contact normal, contact points or offsets, linear force, available contact torque, and the substep time. A consumer may aggregate manifold points onto physical support ports, but that mapping belongs to the consumer rather than to simulation.

Capture is opt-in and graph-safe: the collector works on device-resident buffers and performs no host synchronization inside a CUDA graph. The existing aggregate force path remains unchanged. Static preload consumers select a stable pre-impact window; transient consumers retain substep timing. Forces produced by air or magnetic interactions are present only when the simulation itself models those interactions.
