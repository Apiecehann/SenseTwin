# Physics Presets

## Contact impulse evidence

For the approved [cooperative trials](README.md#cooperative-refinement), export signed linear and angular impulses for each pair over its actual Newton load interval $I$. Transform both sides to a common world frame and one fixed origin $O$. For traction $\mathbf t$ on A, position $\mathbf x$ and contact area $\Omega_c(t)$, the one-way reconstruction must satisfy

$$
\mathbf J_N=\int_I\int_{\Omega_c(t)}\mathbf t\,dA\,dt,\qquad
\mathbf K_{N,O}=\int_I\int_{\Omega_c(t)}(\mathbf x-\mathbf O)\times\mathbf t\,dA\,dt+\mathbf K_{\mathrm{couple}}.
$$

Count an independent couple once. Sum child impulses in N·s and angular impulses in N·m·s over the parent interval when subdividing the same evidence. A fresh Newton trial supplies its own constraints. Check [local work](../envs/sim2real_bench/audio_events.md#distributed-contact) separately. In closed loop disable duplicate Newton resolution for the acoustically solved pair and apply its opposite loads once with the correct moments. Audit imposed motion work in one-way operation and exchanged work in feedback.

## Acoustic reaction target

For the [isolated feedback test](README.md#acoustic-step-coordination-target), let $F$ be the world force on the string at $x$. The free pick receives $-F$ and moment $(x-x_{\rm COM})\times(-F)$ about its centre of mass. Use either a point load or the equivalent wrench once. Check opposite impulses, angular impulse and support reactions separately. Separation gives zero contact load.

For a common interval let $B$ map mechanical force samples $f$ to acoustic nodes. With positive quadrature weights $W,W_a$ in seconds, return the conjugate velocities by

$$
R=W^{-1}B^\top W_a,\qquad f^\top W Rv=(Bf)^\top W_a v.
$$

This identity preserves discrete transfer work at an ideal port. The reaction contributes the opposite sign. Account separately for contact storage and loss. Compare actual rigid displacement and velocity against the integrated wrench, then halve the step to check interpolation and feedback convergence. Require recoil to change the next input relative to a prescribed trajectory. Inject a rejected trial and verify one accepted impulse and one clock advance.

The CPU experiment uses one constant force sample per interval and freezes the world lever arm at the opening centre. The conjugate velocity is the closing twist evaluated at that arm, matching the semi-implicit update. The port work reported by the acoustic trial is positive for energy supplied by the moving pick. Compare it with the force dotted into the actual closing point velocity times the duration. This boundary measurement excludes the string's internal storage and losses. Resolve events within the acoustic trial or reject the interval.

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

## Contact Evidence And Capture

The aggregate `PairNormalForce` reading is sufficient for contact and task-state decisions, but it discards the per-contact distribution needed by eccentric support loads. Simulation owns solved rigid-contact evidence and body poses; it does not decide which acoustic member or support port a contact belongs to.

The current raw collector observes Newton's solved contact buffer after each solver substep and publishes immutable ring-buffer snapshots without changing the live collision geometry or the solver state. It is an opt-in diagnostic and legacy adaptation seam. The existing aggregate force path remains unchanged.

```mermaid
flowchart LR
    N["Newton Contacts<br/>per-contact wrench · normal · points"] --> H["current solver-substep collector"]
    H --> B["separate contact buffer<br/>live geometry preserved"]
    B --> S["immutable legacy trace<br/>identity · wrench · geometry · time"]
    S --> A["current audio adapter"]
    S --> D["contact and force diagnostics"]
```

The collector requests Newton's extended contact-force attribute and exports active contacts. Each legacy sample retains the two shape identities, world association, contact normal, contact points or offsets, linear force, available contact torque, and the substep time. The production MJWarp path returns torque about the contact midpoint. The legacy Newton→PBR adapter must preserve that reference point and must not translate the moment to the centre of mass. Capture works on device-resident buffers and performs no host synchronization inside a CUDA graph. Forces produced by air or magnetic interactions are present only when the simulation itself models those interactions.

### Contact observability on Newton df4760d4

The [elliptic contact diagnostic](../../tests/sim/test_newton_solver_diagnostics.py) reads a single eager solve before the next step overwrites its buffers. It compares two representations of the same impulse. The generalized balance includes every live constraint once. Its residual measures agreement between exposed buffers and supplies no per-contact error bound.

```mermaid
flowchart LR
    Native["MJWarp contact frame and constraint rows"] --> Point["Point impulse and velocity"]
    Export["Newton solved wrench on the first shape"] --> Point
    Native --> Sum["All constraint impulses in generalized coordinates"]
    Dynamics["Mass, acceleration and smooth forces"] --> Balance["Generalized impulse balance"]
    Sum --> Balance
    Point --> Probe["Read-only diagnostic"]
    Balance --> Probe
```

The fixture checks a sliding sphere against rigid-body momentum and work, with gravity accounted for separately. Constraint velocity, projected post-step velocity and the midpoint used for work have distinct meanings. Neither the iteration history nor an exact instant of friction application can be recovered from these endpoints.

Set `SENSETWIN_SOLVER_DIAGNOSTICS=1` for the seven-substep eager Collide probe. It also solves the frozen quadratic system independently when all active rows are quadratic. The comparison checks force balance and whether reconstructed point forces remain inside their friction cones. The reference acceleration can oppose slip while coupled accelerations still yield positive tangential midpoint work. A quadratic solver objective supplies no physical energy store or allowance for that work.

Set `SENSETWIN_FP_ORIGIN=1` for the [origin probe](../../tests/sim/test_newton_fp_origin.py). It integrates the initially stationary block in double precision with a fixed support, the recorded inertia and smooth loads, and the fixture's quadratic contact law. It checks cone feasibility and retains the safety floor on the friction reference time. Replaying measured contact arms and gaps while changing only the frame isolates sensitivity to the reported normal. Rebuilding the manifold from the loaded mesh and horizontal plane can also change the first loaded step.

The probe separately bounds the change in signed tangential work from projecting the same impulses and velocities onto the horizontal plane. This conditional bound excludes changes in motion, contact timing and solver output. Neither comparison identifies which collision algorithm operation produced the tilt or supplies a general rounding tolerance.

### Planar support evidence

`newton_contact_faces.py` certifies one narrow case at drain. A convex collider has a rectangular lowest face with four distinct corners, wholly inside a horizontal box top. The collision shapes coincide with their body frames. Both frozen orientations must agree with identity within binary32 directional resolution. All four measured midpoints must match the transformed corner projections halfway to the support plane, one to one. Edges, partial footprints and unresolved rotations receive no certificate.

```mermaid
flowchart LR
    A[Bound collision assets] --> G[Reconstruct support footprint]
    B[Frozen poses and measured midpoints] --> G
    G --> C[Independent plane and directional resolution]
    C --> S[Sealed automatic contact evidence]
```

The eligibility policy uses a spatial resolution of one binary32 relative spacing times the sum of the two local bounding radii. The sum bounds the length of a difference between shape offsets, independent of the world origin. Each end of a footprint edge can move one resolution along a candidate normal. For orthogonal spans \(a,b\) and resolution \(r\), the allowed sine is therefore \(2r\sqrt{a^{-2}+b^{-2}}\). Convert to a unit-vector chord on the acute branch. Require its squared sine to fit within one relative spacing so an ill-conditioned footprint cannot admit a large tilt. This is a geometric comparison scale for the [audio adapter](../sensors/audio/README.md#solve-provenance). It makes no assertion about the source or maximum size of errors inside Newton.

A separate certificate handles collision convergence for the standard Newton convex path with zero shape margins. For an otherwise eligible footprint outside the binary32 chord, reconstruct a supporting triangle of the inflated Minkowski difference from the bound shapes in the level frame. Require a positive portal enclosing the center ray, a support shortfall within the active refinement resolution along its unit normal, and agreement of that normal with every measured direction within binary32 directional resolution. Unsupported paths or missing convergence evidence leave the first test unchanged.

```mermaid
flowchart LR
    A[Bound Newton convex dispatch] --> P[Independent portal witness]
    F[Matched level footprint] --> P
    P --> D[Compare support depths]
    D --> E[Seal separate convergence evidence]
```

For unit directions \(n,m\), each difference of shape points has length at most \(L\), the sum of local bounding radii and center separation. Its projection changes by at most \(L\|n-m\|\). Taking the maximum over point pairs preserves that bound. Spherical inflation adds the same constant to both support depths. Thus a chord no greater than the refinement resolution divided by \(L\) suffices to keep the change within that spatial resolution. This tests compatibility of the two directions. It does not bound all possible collision errors.

```mermaid
flowchart LR
    Start["Common initial motion and material"] --> Replay["Double precision block integration"]
    Geometry["Native or ideal support points"] --> Replay
    Replay --> Compare["Slip, impulse and midpoint work by substep"]
    Native["Eager solver trajectory"] --> Compare
```

The [timestep probe](../../tests/sim/test_newton_timestep.py) compares signed pair work over the same elapsed time at a fixed control rate. Run each rate in a fresh process with `SENSETWIN_TIMESTEP_HZ` set to 6000, 12000 or 24000. Compare initial state and command fingerprints before interpreting differences. A finer step changes the trajectory and can change solver regularization. The frozen double precision comparison retains the original input precision and contact geometry.

```mermaid
flowchart LR
    Seed["Seeded eager Collide start"] --> Steps["Seven baseline intervals at the selected physics rate"]
    Steps --> Native["Solved pair work and velocity reversals"]
    Steps --> Frozen["Feasible quadratic reconstruction"]
    Native --> Bins["Work summed within each baseline interval"]
    Frozen --> Bins
```

For a separate comparison, set `SENSETWIN_FIXED_FRICTION_TIME=1` to hold the effective tangential reference time at the baseline safety floor. This fixture adjusts only the transient model's material inputs and checks the resulting contact references, including the other pair sharing the support.

The [CPU probes](../../tests/sim/test_contact_observability.py) compare short trajectories with and without observation. These checks cover isolated solver fixtures. They do not establish equivalence for CUDA graphs or the coupled Wipe scene.

| Path | Evidence and limits |
| --- | --- |
| MJWarp with Newton collisions | Each solved point carries a wrench. The box test checks the summed contact impulse against the change in linear momentum after accounting for gravity. The substep bounds provide velocities, with the initial pose owning the contact geometry. |
| VBD sliding particles | Particle motion changes under contact. The requested force buffer stays empty of usable loads and the solver does not implement the contact update. Local friction work remains unavailable through this interface. |
| Hydroelastic | Texture SDFs require CUDA. The [CUDA probe](../../tests/sim/test_hydroelastic_observability.py) compares the collision surface with reduced MJWarp contacts, checks linear impulse balance and compares motion with observation disabled and enabled. |

On Newton 1.6.1, one eager 2 ms CUDA step with two overlapping boxes produced 2,892 surface triangles and 42 solved points. The public surface exposes geometry, separation and shape pairs. The solved point forces accounted for the free box's gravity-corrected vertical momentum change (3.332 N·s). This balance does not identify individual triangle loads. Enabling surface output and reading solved wrenches together preserved pose and velocity within the probe tolerance for that step.

Check collision counts against capacity before solving and check the separate destination capacity before reading solved contacts. Overflow invalidates the sample. Neither an incomplete manifold nor an unpopulated force buffer establishes zero load.

### Production Automatic-Contact Input

Automatic contacts read immutable snapshots drained once per completed **control step** from a device-resident latest-snapshot recorder. The recorder refreshes its latest solved view at solved-substep boundaries using the **pre-step body poses** that own that solved force and contact geometry; it is not a solver-substep history ring. The drain happens outside CUDA Graph. This preserves the control-step observation clock while retaining the distribution of Newton contact wrenches needed for eccentric loads.

Contact points are the raw body-local points, without friction-anchor offsets, and torque is referred to the contact midpoint. Captured forces are instantaneous solved wrenches, not impulses integrated over a control step. Event-time member poses and body-state motion are sampled separately from the same control-step **end** state (`get_state_0()`), including MuJoCo Warp's single-state manager, where `get_state_1()` is a stale buffer. Motion start evidence is the previous control-end body-state sample and end evidence is the current one; the first capture uses its current sample for both endpoints, and absent or invalid current state fails capture. Transforming solved contacts with end poses would misplace the force that produced them.

```mermaid
flowchart LR
    N["Newton solved substep<br/>instantaneous wrenches"] --> R["device-resident latest-snapshot recorder"]
    PRE["pre-step body poses<br/>raw local contact points"] --> R
    R -->|"drain once per control step<br/>outside CUDA Graph"| C["immutable control-step contact snapshot"]
    END["control-step end body poses"] --> P["separate event-time pose sample"]
    C --> A["audio automatic-contact runtime"]
    P --> A
    A --> IO["portable automatic-contact artifact"]
    IO --> OFF["offline mapping · lifecycle · records"]
    OFF --> G["object holds · external supports · preload windows · diagnostics"]
    OFF --> E["existing transient-collision event path"]
```

The audio tier owns label resolution, capture history, mapping, lifecycle classification and acoustic record construction. Simulation supplies evidence only. Automatic application filters a selected world's acoustic membership before requiring member poses, so an external-external-only world is ignored without losing capture cadence. The runtime retains CPU batches for the episode and saves them as a versioned, pickle-free artifact; offline application selects one Newton world and reconstructs the automatic observation consumed by the existing group renderer. The [automatic contact model](../sensors/audio/pbr_engine/physics/contact_groups.md#automatic-production-contact-model) is authoritative.

Solved-substep acquisition completes each contact row's atomic contribution before classifying its canonical pair-substep. Positive aggregate normal impulse contributes to a maximal positive impact run; occupancy and friction evidence continue to include non-positive substeps. The first positive row determines representative contact geometry and closing speed, and the peak uses the lowest substep index on equal impulse. Peak normal force is the completed pair-substep peak impulse divided by the captured substep duration. Each new strict peak snapshots the cumulative positive impulse from the run's first positive substep through that peak as the measured rise impulse. This rise excludes later decay and never substitutes the pair's capture-total impulse. A control-step drain closes a trailing run against the last captured substep, without extrapolating through absent substeps. Pair or run capacity exhaustion makes the publication incomplete and is rejected by the capture runtime.

The pair accumulator advances its own device-resident substep counter inside the captured begin kernel. CUDA Graph replay therefore continues through all 200 substeps of a 30 Hz control step at 6000 Hz without host-supplied indices. The control-end drain and the audio batch's control-sample identity binding remain outside the graph.

The accumulator's public module owns device allocation, capture orchestration, reset and draining. Separate helper modules own canonical geometry and pre-step motion, exact occupancy masks, positive-run scratch transitions, fixed table schemas, immutable CPU record construction, host validation and CUDA staging. Kernel launch bodies remain in the public kernel module, which re-exports the table schemas required by staging.

The [audio producer](../sensors/audio/README.md#contact-audio) receives pair occupancy, measured mechanism work and motion, separate positive impact runs and, when requested, the solved substep stream. World selection filters both evidence tables by Newton world. Summary or impact evidence selects the pre-step member-pose path even when the latest contact manifold is empty.

Synthetic CPU/CUDA coverage exercises the artifact and acquisition contracts. The [acoustic regression baseline](../sensors/audio/pbr_engine/regression.md#verification-layers) owns current verification entry points, and the [automatic contact model](../sensors/audio/pbr_engine/physics/contact_groups.md#automatic-production-contact-model) owns application and rendering boundaries. The real desktop 562 Hz load-removal measurement remains pending.

### A04 contact diagnostic

Set `SENSETWIN_A04_CONSTRAINTS=1` to run the [bounded A04 preview probe](../../tests/sim/test_a04_constraints.py) with CUDA and xense assets. Eager execution exposes native rows before the next solve overwrites them. The probe stops after observing the first rejected energy prefix. It preserves the task timestep and the rejection.

```mermaid
flowchart LR
    G[Loaded materials] --> C[Native contact and friction cone]
    C --> S[Elliptic solve]
    S --> M[Dense or packed sparse Jacobian]
    M --> J[Constraint impulse and projected velocity]
    S --> F[Exported world wrench]
    F --> P[Contact frame projection]
    P --> D[Compare impulses and work]
    J --> D
```

The [Bench object factory](../../sensetwin/envs/sim2real_bench/task_kit.py) assigns the [kit material](../../sensetwin/envs/kit_objects.py) at spawn. Check both loaded surfaces before interpreting a force ratio from the asset alone. For equal priorities the contact uses the larger sliding coefficient. Inside the cone the regularized force depends on the difference between reference and solved acceleration. A separating point can still carry a positive normal load if coupled motion decelerates separation faster than the reference. Neither that load nor the generalized dynamics residual establishes an energy allowance.
