"""The move-cup task config and its two variants.

:class:`MoveCupCfg` is the task itself — its identity, its horizon, how the cups are sampled and the grasp derived
from the spawn mode — and the subclasses are the same task on the solver that integrates gel pads, and the
deterministic evaluation variant. It is separate from :mod:`tasks.move_cup.cfg` because it is the family's largest
single block, and the geometry and the MDP groups it reads are in the siblings beside it.
"""

from __future__ import annotations

from sensetwin.robots.profiles import robot_profile

from sensetwin.sim.backends import configclass
from sensetwin.robots.franka import FRANKA_GRASP_READY_JOINT_POS, FRANKA_SIDE_READY_JOINT_POS
from sensetwin.envs.appearance import AppearanceCfg, paint_entries, texture_entries
from sensetwin.envs.cfg import EpisodeCfg, GRIPPER_JOINTS, TaskMetaCfg
from sensetwin.envs.cfg_manipulation import ManipulationTaskCfg
from sensetwin.envs.kit import BAR_GRASP_CLEARANCE, CUBE_GRASP_CLEARANCE, DIE_GRASP_CLEARANCE, ROD_GRASP_CLEARANCE, TABLE_BODY, VASE_BODY, pad_standoff
from sensetwin.envs.move_cup.assets import CUP_COLORS, CupSpawnMode, MoveCupSceneCfg, build_cup_objects, cup_grasp_height, cup_origin_to_top, cup_side_grasp_height
from sensetwin.envs.move_cup.cfg_grasp import GRASP_HAND_CLEARANCE, cup_grasp_interference, cup_grasp_width
from sensetwin.envs.move_cup.cfg_mdp import ObservationsCfg, RewardsCfg, TerminationsCfg


@configclass
class MoveCupCfg(ManipulationTaskCfg):
    """Configuration of the move-cup task."""

    # ---- identity ---------------------------------------------------------------------------------------
    meta: TaskMetaCfg = TaskMetaCfg(
        task_id="OSL-MoveCup-Franka-Warp-v0",
        version="0.1.0",
        workflow="manager",
        description="Franka moves one cup to the left or right of another cup.",
        tags=("manipulation", "move_cup", "franka"),
        requires=("newton.mjwarp", "env.warp.manager"),
    )
    episode: EpisodeCfg = EpisodeCfg(length_s=22.0, is_finite_horizon=False, success_hold_s=1.0)
    """The episode contract: **22 s**, and that number is a measurement rather than a training budget.

    It was 8 s (240 control steps), which is **shorter than this task's own reference solution takes**. The scripted
    expert is a phase plan whose declared budgets sum to **619** control steps (20.6 s at :data:`CONTROL_HZ`), and on 64
    sampled layouts over one wave it latches success at a mean of **530.9** steps: with an 8 s horizon every one of the
    64 episodes ends in a time-out and reports `success=False`, and with the play variant's old 12 s horizon the same
    thing happens (0 of 64 both times). At 22 s — 660 steps — **63 of 64 succeed**. See `docs/runtime/README.md` for the
    measurement and `control.scripted.PickPlaceScriptedController.total_steps` for the budget.

    A horizon that truncates the skill is not a *faster* training signal: an episode that ends mid-cycle contributes
    the same reward as one that failed at it, and no episode record separates the two. The runner now reports the
    comparison before anything is built (``runtime.wave_warnings.horizon_warnings``).

    A learned policy may well be quicker than the script — the phases below are generous upper bounds and each ends as
    soon as its tolerance is met — but no controller can be shown to be quicker against a horizon that cuts the one
    solution this task has.
    """

    # ---- task parameters --------------------------------------------------------------------------------
    target_cup: str = "random"
    """``"random"`` or one of the cup names."""
    reference_cup: str = "random"
    """``"random"`` or one of the cup names; must differ from the resolved target."""
    placement_side: str = "left"
    """``"left"`` (``+y``), ``"right"`` (``-y``) or ``"random"``."""
    cup_spawn_mode: str = CupSpawnMode.CUBE
    """Which object the three ``cup_<colour>`` slots hold: the **cube** by default, or a cylinder, or the USD cup.

    The slot names are the task's, not the object's — the MDP, the success predicate and the scene address them by slot
    either way — so this field is the whole of the choice. ``"cube"`` and ``"proxy"`` are both procedural and need no
    asset in the cache; ``"usd"`` is the reference project's truncated-cone cup and does.

    **Why the cube, and why this field moved.** :mod:`tasks.move_cup.assets` lists the objects in preference order and
    puts the cube first, and its docstring gives the reason: the reference cup's wall is 2.283 mm at the shipped grasp
    height, which caps the commanded press below the 1.5-2 mm the tool arrives off the object's axis, while a cube's
    faces are vertical and parallel so the press is set by the controller's own force criterion. **The paired
    sixteen-layout design does not separate the two objects**: measured at the height each now grasps at, both complete
    the cycle **16/16** — and the cylinder completes it at the **55 mm** too, which is the height the **2/16** this
    field used to quote for it was measured at, so that contrast is not reproducible on the shipped code at all. Both
    readings are with the horizon lifted, which is a separate matter and is *not* fixed by this field (see
    :attr:`~tasks.cfg.EpisodeCfg.length_s`). What the field rests on is that the tools and the task agree: it said
    ``"proxy"`` while every diagnostic tool defaulted to ``"cube"``, so the task and the measurements were about
    different objects, and this closes that gap rather than choosing a new one. ``cup_spawn_mode="proxy"`` restores the
    cylinder exactly.
    """
    cup_reset_xy_noise: float = 0.030
    """Uniform half-range of the per-cup ``xy`` reset noise [m]."""
    cup_min_reset_xy_distance: float = 0.075
    """Minimum pairwise ``xy`` distance between cups after resampling [m]."""
    cup_max_reset_attempts: int = 32
    """Bounded redraw count for the cup layout [-]. Zero disables the separation constraint."""

    # ---- success thresholds (mirror tasks.spec.SuccessSpec) ------------------------------------------
    success_x_tolerance: float = 0.030
    success_table_height_tolerance: float = 0.010
    success_upright_threshold: float = 0.95
    success_min_side_gap: float = 0.050
    success_gripper_open_ratio: float = 0.90
    success_max_object_speed: float = 0.05
    goal_gap: float = 0.10
    """Lateral offset of the goal point from the reference cup [m], used for shaping and observation."""
    grasp_z_offset: float | None = None
    """Height of the finger midpoint above the cup's **origin** at the grasp [m]; ``None`` derives it from the mode.

    Derived, not tuned, and in two parts. The first puts the finger origins level with the top of the cup and the pads
    across its upper half: a grasp rather than a collision. :data:`GRASP_HAND_CLEARANCE` — or, for the solid cube,
    :data:`CUBE_GRASP_CLEARANCE` — is then added because those origins are the *bottom of the palm*, so level-with-the-rim is
    also palm-level-with-the-rim, and measured that drives the cup through the table while the jaw sensors report
    nothing. See :data:`GRASP_HAND_CLEARANCE` for the numbers and
    :data:`~tasks.move_cup.assets.GRASP_INTERFERENCE` for the grip.

    **It is relative to the cup's origin, and the two spawn modes do not share one** — a proxy cylinder is centred on
    its origin, a reference cup's is at its base. Left as a single constant this is a silent 45 mm error between the
    modes, so ``None`` (the default) resolves it by mode in :meth:`__post_init__` through
    :func:`~tasks.move_cup.assets.cup_grasp_height`: a solid box takes its own rule (the pads' whole window above its
    mass), and an object the face cannot straddle takes the highest bite the hand reaches — **0.08117 m** for the proxy
    cylinder, where the window's top edge meets the object's top, against the **0.055 m** the palm-clearance rule alone
    derives, and **0.1025 m** for the reference cup, whose top grasp stays the palm-clearing one. Set it explicitly to
    override, which is what ``tools/diag_grasp.py --grasp-z`` does.

    **It is also the release height, and that is not a conflation.** The place waypoints are `goal + grasp_z_offset`
    because the object's *origin* ends up exactly ``grasp_z_offset`` below the tool — the field is defined as the tool's
    height above that origin — so releasing there puts the object's origin on the goal whether the object is wedged
    between the pads (the cube, whose mass sits at the face) or hanging from them (a taller object, whose whole body
    hangs below). Separating the two was tried and measured: the cylinder at the top bite releases at **4/8** with the
    two coupled and **0/12** with the release moved to the pads' face midpoint, where the object's origin lands 34 mm
    *below* the goal and its base is driven into the table. The sweep's ordering is straddling the object's mass, then
    hanging it with a long lever, then hanging it with almost none.
    """
    grasp_approach: str = "top"
    """How the hand is brought to the cup: ``"top"`` descends onto it, ``"side"`` comes in horizontally.

    Not a preference. Measured, the top-down approach is **geometrically impossible** for this hand and this cup: the
    pads' contact span reaches only ~2 mm above the finger link origins while the palm's underside sits 13-19 mm below
    them, and the reference cup's straight lip is the widest thing in between. Keeping the palm clear of the cup's rim
    needs the tool at 106 mm or more; keeping the pads off the lip needs 79 mm or less. Anything lower and the palm's
    underside lands in the cup's mouth and drives it 34-49 mm into the table before the pads load — measured with the
    palm sensor at 39-80 N while **both jaw channels read 0.0 N**.

    ``"side"`` moves the palm out of that geometry entirely: it ends up *behind* the finger origins rather than between
    the wrist and the cup. Read :data:`~control.scripted.SIDE_GRASP_HEIGHT` for why a horizontal close on this cone
    still self-centres.
    """
    grasp_ready_joint_pos: dict[str, float] | None = None
    """Joint pose the arm starts from, and the pose the IK's posture term pulls back towards; ``None`` derives it.

    This is **not** a starting convenience — it decides which IK branch exists. A side grasp needs the hand to point
    horizontally, and from the shipped reach-down pose the wrist turns ~100 degrees and stops, with ``panda_joint6`` on
    its hard upper limit, leaving the hand 382-680 mrad (22-39 degrees) short. From
    :data:`hardware.robots.franka.FRANKA_SIDE_READY_JOINT_POS` the same target and the same controller reach **28.5 mrad**,
    inside the 150 mrad that counts as aimed.

    ``None`` resolves to ``FRANKA_SIDE_READY_JOINT_POS`` when :attr:`grasp_approach` is ``"side"`` and to the shipped
    :data:`~hardware.robots.franka.FRANKA_GRASP_READY_JOINT_POS` otherwise, so the two approaches each get a pose with
    a branch to the grasp they need. Set it explicitly to override.
    """
    side_grasp_height: float | None = None
    """Height above the object's origin at which a **side** approach closes [m]; ``None`` derives it per mode.

    The counterpart of :attr:`grasp_z_offset` for the other approach, and for the same reason: the grip width follows
    from the radius the pads close around, so *where* the grasp happens has to be a task-level number the config can
    read. For a top-down grasp that height is the tool's, since the pads hang below the finger origins; for a side grasp
    the tool *is* at the contact height, because the pads extend along the approach axis instead.

    It therefore decides the grip. At this height the reference cup's radius is **30.59 mm**, so the commanded width is
    ``30.59 - GRASP_INTERFERENCE`` = 26.6 mm. Using the rim's 34.0 mm radius — correct top-down, wrong here — commands
    30.0 mm against a 30.59 mm cup: **0.6 mm of interference instead of 4.0**, about 2 N per jaw instead of 15.

    **``None`` resolves to the object's own centre of mass** (:func:`tasks.move_cup.assets.cup_side_grasp_height`), and
    that is a correction rather than a convenience. A side grasp is the one approach whose height is free, so it is the
    one that can put the pads on the mass the object hangs from; a patch entirely *above* the centre of mass means the
    grip has to supply a moment as well as a squeeze. It used to carry one number — 45 mm, chosen on the reference cup —
    for every mode, and 45 mm above a *centred* cylinder's origin is its **rim**: measured, the proxy cylinder was
    **0/8** at 45 mm with a hand-relative slip of **254.34 mm**, and **8/8** with **3.87 mm** at its centre. The cup keeps
    its 45 mm, because that is where it was swept and 55 mm is the edge of that plateau.
    """

    # ---- mdp groups -------------------------------------------------------------------------------------
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    # ---- scene + physics --------------------------------------------------------------------------------
    scene: MoveCupSceneCfg = MoveCupSceneCfg(
        # One environment, because that is what a *task* config describes. How many run at once is the instance's
        # decision (`sim.config.InstanceCfg.num_envs`, applied over this) and not a task's: the width is a property of
        # the GPU, and two tasks in one run cannot each own it.
        num_envs=1,
        env_spacing=2.5,
        replicate_physics=True,
        clone_in_fabric=False,
    )
    """The move-cup scene: the kit's scene plus the three ``cup_<colour>`` slots (see
    :meth:`tasks.move_cup.cfg.MoveCupCfg._configure_scene`)."""

    appearance: AppearanceCfg = AppearanceCfg(
        paint=paint_entries(TABLE_BODY, "Cup_"), texture=texture_entries(VASE_BODY)
    )
    """The rig, the paint and the map this task's scene is drawn with (``docs/envs/appearance.md``).

    The table is the kit's; the cups are this family's, spawned as ``Cup_<colour>`` by
    :func:`tasks.move_cup.assets.build_cup_objects` in every spawn mode, which is why the expression is the prefix rather
    than a colour. The painted object's key is the kit's too, and it is restated here because this field **replaces** the
    one the kit declares rather than adding to it. Inert as declared: the rig is off, every paint range is zero, and the
    map entry is held — the cups are boxes and cylinders, so no map could land on them in the first place.
    """

    def __post_init__(self):
        """Fills in derived values and realises the cup collection."""
        super().__post_init__()

        if self.target_cup != "random" and self.target_cup not in CUP_COLORS:
            raise ValueError(f"target_cup must be 'random' or one of {CUP_COLORS}, got {self.target_cup!r}")
        if self.reference_cup != "random" and self.reference_cup not in CUP_COLORS:
            raise ValueError(f"reference_cup must be 'random' or one of {CUP_COLORS}, got {self.reference_cup!r}")
        if self.target_cup != "random" and self.target_cup == self.reference_cup:
            raise ValueError("target_cup and reference_cup must differ")
        if self.placement_side not in ("left", "right", "random"):
            raise ValueError(f"placement_side must be left, right or random, got {self.placement_side!r}")

        mode = CupSpawnMode(self.cup_spawn_mode)
        if self.grasp_z_offset is None:
            # Resolved here rather than defaulted in the field, because the value follows from an object whose origin
            # convention depends on `cup_spawn_mode` — see the field's docstring — and, for a solid object, from where
            # the pads' flat face lands on it rather than from the palm's clearance alone. The regime the object is in
            # (`assets.top_grasp_straddles_mass`) decides which of the two derivations applies, and the cube's clearance
            # is not the small boxes': the pads' face is a fixed window below the tool point, so the cube is grasped
            # with the whole window above its mass where a die and a bar take it centred on them.
            if mode is CupSpawnMode.CUBE:
                clearance = CUBE_GRASP_CLEARANCE
            elif mode is CupSpawnMode.DIE:
                clearance = DIE_GRASP_CLEARANCE
            elif mode is CupSpawnMode.BAR:
                clearance = BAR_GRASP_CLEARANCE
            elif mode is CupSpawnMode.ROD:
                clearance = ROD_GRASP_CLEARANCE
            else:
                clearance = GRASP_HAND_CLEARANCE
            self.grasp_z_offset = cup_grasp_height(mode, clearance)
        if self.grasp_approach not in ("top", "side"):
            # Deliberately a literal rather than the controller's `GRASP_APPROACHES`: the task layer does not import the
            # controller layer, and the controller raises on an unknown approach anyway. Duplicating two strings is cheaper
            # than a dependency that runs the wrong way.
            raise ValueError(f"grasp_approach must be 'top' or 'side', got {self.grasp_approach!r}")
        if mode is CupSpawnMode.DIE and self.grasp_approach == "side":
            # **Refused rather than resolved, because no height works.** A side grasp's palm hangs
            # `FRANKA_PALM_LOWEST_BELOW_TOOL_SIDE` = 32 mm below the tool point, so keeping it off the table puts the tool
            # above the die's own top and the pads close on air — the same "short object" bound `side_grasp_height`
            # documents for a cup, and a die is shorter still. A run that asked for it would fail to grip and look like a
            # control problem, which is exactly the class of silent failure this module resolves by mode.
            from sensetwin.robots.franka import FRANKA_PAD_HALF_SPAN_SIDE

            reach = cup_side_grasp_height(mode) - FRANKA_PAD_HALF_SPAN_SIDE[0]
            raise ValueError(
                f"cup_spawn_mode 'die' cannot be grasped from the side: the palm's own table clearance puts the tool "
                f"{cup_side_grasp_height(mode) * 1e3:.1f} mm above the die's origin, so the pads' lowest reach is "
                f"{reach * 1e3:.1f} mm -- above the die's own {cup_origin_to_top(mode) * 1e3:.1f} mm top. A die is "
                "grasped from the top or not at all."
            )
        if self.grasp_ready_joint_pos is None:
            # The starting pose picks the IK branch, so it belongs to the approach rather than to the robot: see the
            # field's docstring and `FRANKA_SIDE_READY_JOINT_POS`.
            self.grasp_ready_joint_pos = dict(
                robot_profile(self.robot).ready_pose(self.grasp_approach)
            )
        if self.side_grasp_height is None:
            # Resolved here for the reason the field's docstring gives: "the object's middle" is the object's own centre
            # of mass, and that is the origin for a centred primitive and 50.62 mm up for the base-origin cup.
            self.side_grasp_height = cup_side_grasp_height(mode)

        # The grip width follows from the *object*, and the reference cup is 4 mm wider at the lip than the proxy
        # cylinder is. Rebinding the `params` dicts rather than mutating them: they are class-level defaults, so an
        # in-place edit would leak into every other instance of this config.
        width = cup_grasp_width(mode, self.grasp_approach, self.side_grasp_height)
        # **And from whatever is inside the jaws**, which is a run's gel pads when it declares any: a jaw commanded to
        # `width` puts its pad's contact face `standoff` nearer the axis, so the endpoint that presses the cup by the
        # same amount is `width + standoff` (`pad_standoff`). Zero for every run without pads, which is what keeps the
        # base task's measured grasp the base task's.
        standoff = pad_standoff(self.sensors.pads())
        width += standoff
        # **And a pad also decides which way the jaws close.** A plate of elastomer meets a flat face *flat*, so the
        # closing axis has to be that face's normal; a top-down grasp leaves the spin about the approach free, and
        # measured on the 60 mm cube the free spin arrives **4.4 deg** off the face — a 2.7 mm wedge across the pad's own
        # 40 mm against a 2 mm press, which pinches one corner and squeezes the object out. A *rigid* finger is not
        # sensitive to it (an edge contact is still a two-point grasp), so this is derived from the pads rather than
        # shipped as a new default for every solid. See `control.scripted.CLOSING_AXIS_OBJECT`.
        if self.grasp_closing_axis == "auto":
            self.grasp_closing_axis = "object" if (self.sensors.pads() and self.grasp_approach == "top") else "free"
        self.gripper_closed_q = width
        self.grasp_press = cup_grasp_interference(mode, self.grasp_approach, self.side_grasp_height)
        self.actions.gripper_action.closed_expr = {GRIPPER_JOINTS: width}
        self.rewards.grasp.params = {**self.rewards.grasp.params, "closed_q": width}
        self.configure_success()
        self.observations.privileged.gripper_open_ratio.params = {
            **self.observations.privileged.gripper_open_ratio.params,
            "closed_q": width,
        }


    def configure_success(self) -> None:
        """Bind the task's declared thresholds to the runtime termination term."""
        self.terminations.success.params = {
            **self.terminations.success.params,
            "closed_q": self.gripper_closed_q,
            "upright_threshold": self.success_upright_threshold,
            "gripper_open_ratio": self.success_gripper_open_ratio,
            "max_speed": self.success_max_object_speed,
            "hold_steps": self.episode.success_hold_steps(self.sim.dt * self.decimation),
            "x_tolerance": self.success_x_tolerance,
            "table_height_tolerance": self.success_table_height_tolerance,
            "min_side_gap": self.success_min_side_gap,
        }

    def _configure_scene(self) -> None:
        """Realises the cup collection the configured spawn mode asks for.

        The scene class carries proxy cylinders by default, so this is where ``cup_spawn_mode`` becomes objects; it
        runs from the shared ``__post_init__``, after the sensors are bound and before the scene is built.
        """
        mode = CupSpawnMode(self.cup_spawn_mode)
        for name, cup_cfg in build_cup_objects(mode).items():
            setattr(self.scene, name, cup_cfg)


@configclass
class MoveCupTactileCfg(MoveCupCfg):
    """The same grasps, with a solver that integrates the gel pads a sheet declares.

    **The one difference is the physics block's solver**, and it is a difference a run has to make explicitly rather than
    a mode this class turns on: a pad is a volumetric soft body (`docs/sensors_and_calibration.md`), so a task that carries one needs
    ``isaaclab_contrib``'s named-entry coupler, and :func:`deps.newton_pad.pad_solver` is what states it from this task's
    own numbers — the same ``MJWarpSolverCfg`` object, so the grasp this task measured is the grasp this variant runs, and
    the same sub-step count, collision pipeline and shape defaults.

    **What it actually states is the task id**, and the solver follows from the sheet: a config whose sensor block
    declares a pad derives the coupled solver in ``ManipulationTaskCfg.__post_init__``, so this class is the *name* a run
    registers and the tag its spec carries rather than a second place the solver is decided.

    **Nothing about the pads themselves is here.** Which pad is on which finger, and where, is a `sensors:` entry
    (``kind: tactile``, ``docs/envs/README.md``) — a sheet states it and this class only makes the physics able to honour
    it. A run of this task with no tactile entry is the base task on a different solver, which is exactly what the
    variant is for: the pad's effect on a grasp is measured against *this* run, not against a rebuild of the base one.

    **Two-way coupling**, which the proxy config states as its relaxation and the ADMM route is by construction: a
    one-way solve lets the finger press the gel and the gel say nothing back, so the object would be held by a compliant
    contact that no longer exists.
    """

    def __post_init__(self):
        super().__post_init__()
        self.meta = TaskMetaCfg(
            task_id="OSL-MoveCup-Franka-Warp-Tactile-v0",
            version=self.meta.version,
            workflow="manager",
            description="Move-cup with gel pads on the jaws, simulated by Newton's coupled MJWarp + VBD solver.",
            tags=("manipulation", "move_cup", "franka", "tactile"),
            requires=("newton.mjwarp", "env.warp.manager", "sensor.tactile"),
        )


@configclass
class MoveCupPlayCfg(MoveCupCfg):
    """Deterministic evaluation variant: no reset noise, a fixed cup pair, one placement side.

    The horizon is the task's own (22 s, see :attr:`MoveCupCfg.episode`) rather than a shorter one of its own: an
    evaluation variant whose horizon truncated the reference solution would report the horizon instead of the controller,
    which is exactly what its old 12 s did — 0 of 64 layouts succeeded against 22 s's 63 of 64.
    """

    def __post_init__(self):
        super().__post_init__()
        # No scene width here: how many environments run is the instance's, and this variant's own differences are all
        # in the task's sampling and cup choice.
        self.cup_reset_xy_noise = 0.0
        self.placement_side = "left"
        self.target_cup = "blue"
        self.reference_cup = "yellow"
        self.meta = TaskMetaCfg(
            task_id="OSL-MoveCup-Franka-Warp-Play-v0",
            version=self.meta.version,
            workflow="manager",
            description="Deterministic evaluation variant of the move-cup task.",
            tags=("manipulation", "move_cup", "franka", "play"),
            requires=("newton.mjwarp", "env.warp.manager"),
        )
