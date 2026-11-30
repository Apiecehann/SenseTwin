# 04 Hardware — the robot, the plant and the kinematics

Performance figures below describe the cited reference experiments, not Linux acceptance results.

## 1. Where this module sits

- Owns `hardware/robots/`, `hardware/kinematics.py`, `hardware/sensors/`, `hardware/planning/`.
- Owns the **camera in full**: its requirement (a `renderer_type` plus a `data_types` set), the config built from a
  mount, the renderer, the lens and the ray grid the tracer is given, and what a frame *is* — buffers, kinds, units,
  and how one is read (§4).
- Nothing is stubbed: an absent slice cannot read as "partly working".

## 2. The robot definition

- `hardware/robots/franka.py`; `hardware/__init__.py` re-exports it. Names: `FRANKA_ARM_JOINT_EXPR = "panda_joint.*"`
  (7 revolute), `FRANKA_GRIPPER_JOINT_EXPR = "panda_finger.*"` (2 prismatic), `FRANKA_EE_BODY = "panda_hand"`.
- Gripper values: `FRANKA_GRIPPER_OPEN_Q = 0.04` m / `FRANKA_GRIPPER_CLOSED_Q = 0.0` m per jaw, an 80 mm gap open.
- Poses: `FRANKA_GRASP_READY_JOINT_POS` (reach-down, `panda_joint6 = +3.037 rad`), `FRANKA_SIDE_READY_JOINT_POS`
  (`+1.800 rad`); `franka_panda_cfg(prim_path, usd_path=None, joint_pos=None)` copies upstream's `ArticulationCfg`.
- Plant `franka_panda_scripted_cfg`: upstream `FRANKA_PANDA_HIGH_PD_CFG` (stiffness **400** N·m/rad, damping **80**
  N·m·s/rad), optionally plus `MujocoRigidBodyPropertiesCfg(gravcomp=1.0)`. Two task fields name the arm:
  `robot_high_pd` (**default `True`** — the stiff gains, for every controller) and `robot_gravity_compensated`
  (default `False` — cancel the arm's weight in the plant). The task ships the stiff arm **carrying its weight**:
  measured on the cube task the expert solves **8 of 8** layouts there three runs running and **50 of 52** over a
  32-environment collection, where upstream's 80/4 arm is a lottery (`5, 0 and 0 of 8` on the same seeds) and a
  collection on it produced nothing (`tasks.cfg.robot_high_pd`).
- `robot_gravity_compensated: true` makes the arm **weightless** — the expert's *tuning* arm, and a diagnostic rather
  than a task (`docs/09-policy` §4): `RigidBodyPropertiesCfg(disable_gravity=True)` writes an attribute the MuJoCo
  builder never reads; `gravcomp` is the mechanism that works.
- `hardware/robots/gravity.py` is the gravity model a position servo does not have: `tau_g[j] = g sum_b m_b (dz_b/dq_j)`
  over the arm's **COM** Jacobians, and the command offset `tau_g / K` that cancels the sag. Verified against the plant
  at rest, where the actuator torque *is* the load: **0.0000 N·m** and **0.00001 rad** on the physical arm.
- Trap: gravity acts at each body's **centre of mass**, so the sum needs `body_com_jacobian_w`; the link-origin
  Jacobian the tool point reads misses up to **0.84 N·m** — half the load on `panda_joint5`.
- Trap: the Jacobian has one row fewer than the arm has bodies (the fixed root has none), so `sum(mass[i] * jac[i])`
  pairs every mass with the wrong body and is off by up to **0.84 N·m** as well; see `hardware.robots.gravity`.
- Trap: the physical arm is a spring and rests **0.220 rad** (**152 mm** at the tool) below its command;
  `hold.settle_pose` finds the pose it holds (1 mrad over a 30-step window) and `robot_settle_at_reset` writes it.
- Trap: `usd_path=None` keeps upstream's remote Nucleus path; a config needs no asset cache, a scene build does.
- Trap: the `negative mass` warning is false: links author `mass = 0`, so mass comes from density 1000 × mesh volume.
- Pads and palm, measured off the collision mesh in the grasp pose; offsets are below the tool point (midpoints):
  `FRANKA_PALM_LOWEST_BELOW_TOOL` **7.57 mm** (side grasp `_SIDE` **32 mm**); `FRANKA_PAD_FACE_BELOW_TOOL`
  **(36.17, 53.73) mm**, a **17.56 mm**-tall flat face measuring **17.4 x 17.6 mm**; `FRANKA_PAD_FACE_MID` **44.95 mm**
  (its centre on the centre of mass at release); `FRANKA_PAD_HALF_SPAN_SIDE` **(11, 10) mm**.

### 2.1 Robot selection

`hardware/robots/profiles.py` owns the articulation, joint expressions, hand bodies
and composite mounting paths. Task field `robot` selects `franka_panda` (default)
or `flexiv_panda`, `franka_robotiq`, `flexiv_robotiq`. Flexiv uses the pinned Rizon 4 / Panda Hand composite from
Module 03 §7. The same seven arm channels and one normalized gripper channel
reach each profile's own joints; observations and contact sensors are rebound
before constructing the scene. These profiles describe assemblies, not a claim
that every task has passed with them. Task acceptance is Module 02 §14.

Robotiq 2F-85 retains the Menagerie four-bar links, mimic and loop constraints.
Its action term converts commanded jaw half-widths in metres into driver angles;
recorded native driver positions remain radians. Passive joints are not commanded.
The derived USD joins the mount to the flange and removes the standalone world joint.
Robotiq pads retain their source contact dimension, while task-object contact
dimensions and rotational friction remain the task's declared values. Robot
selection must not rewrite the whole scene's contact model (Module 02 §14.6).

## 3. Kinematics and planning

- `hardware/kinematics.py` is a resolved-rate servo, **not** a planner (no collision model, no joint-limit handling,
  no global search). `solve_position_step` = damped least squares `dq = Jᵀ(JJᵀ + λ²I)⁻¹e` (damping 0.05, gain 0.6,
  position clip 0.25 m, joint clip 0.20 rad, optional null-space pull to `q_rest`); it returns joint displacements.
- Tool point = **midpoint of the two finger link origins** (`finger_tool_point`), not `panda_hand`: the grasp happens
  between the fingers, and a midpoint's Jacobian is the mean of the two finger rows.
- Trap: `resolve_jacobian_rows` offsets body indices by **one** for a fixed base, not by `num_base_dofs` (0 here); a
  wrong offset reads past the Jacobian and surfaces as a CUDA device-side assert rather than a Python exception.
- Verified against finite differences at the grasp-ready pose: relative error **1e-3**, `cos = 1.0000` on the six joints
  that move the tool and `cos = 0.99` through the action path; `panda_joint7` gives **exactly zero** linear motion (it
  rolls about the tool axis), and world-frame rows `3:6` match `panda_hand`'s rotation at `cos = +1.0000` for all seven.
- `servo_lead_factor` = τ/dt from the gains the simulation holds; τ = kd/kp = 80/400 = **0.2 s**, so `q + dq` advances
  only **15-16 %** per step at 30 Hz; leading it cut the phase-goal error from 150-250 mm to **0.3-8.5 mm**.
  `axis_alignment_error` constrains tilt only and reaches **0.0 mrad** where pinning the full orientation leaves
  380-1000 mrad on `panda_joint6`'s limit.
- cuRobo: 7 arm DoF (fingers locked), **24 seeds**, tolerances **5e-3 m** position / **5e-2 rad** orientation.
- Measured: IK recovers an unseeded pose to **1.2e-7 m** / **9.6e-8 rad** and FK of that solution reproduces the
  target to **0.0001 mm**; the first solve costs **~3.1 s** (kernel compilation), steady state **6.5-7.6 ms**.
- Failure is reported, not raised: `success=False`, `q=None`, `position_error=0.538 m`; a missing orientation raises.
- `seed=None` is a **global** search; a seed is local velocity-aware IK that can fail on a reachable pose.
- Trap: `CUROBO_TOOL_FRAME` is `panda_hand`, the hand *base*, a fixed transform from the finger midpoint the grasp is
  expressed at; `LinkPose.quaternion` is **wxyz**, not Isaac Lab's xyzw, and getting either wrong is silent.
- cuRobo is an editable source dependency at the revision declared in `deps/source_pins.py`.
  `uv run python tools/deps.py --renderers none` acquires the missing immutable archive, verifies its SHA-256 and
  installs it under `thrid-party/curobo`; matching source trees are reused (docs/01-dependencies §9).
- A cuRobo import does not prove its CUDA kernel backend can solve. The same installer selects the `cuda-core` extra
  and CUDA runtime package from the driver-compatible CUDA family used for PyTorch: `cu12` or `cu13`, as resolved by
  `deps/install_policy.py` (docs/01-dependencies §9). Symbols remain behind `deps`; a solve is the runtime check.
- **Consumption.** Nothing calls `hardware.planning.CuRoboPlanner`; `control.scripted` servos per tick, trajopt
  unwritten.
