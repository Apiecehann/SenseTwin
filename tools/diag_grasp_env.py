"""The scene this tool measures: the play environment it builds, and the grasp geometry of the built one.

``build`` is the ``MoveCupEnv`` the cycle runs in, one argument per physical or campaign setting, and it is where
``--side-reach`` assigns ``control.scripted_targets.SIDE_TOOL_REACH`` on the module whose own code reads that constant.
``_report_grasp_geometry`` prints, before a step is taken, where the pads land relative to the object's centre of mass.
"""

from __future__ import annotations

from dataclasses import replace

from runtime.cfg import DEFAULT_PHYSICS_PRESET, InstanceCfg
from tasks.cfg import CONTACT_SENSOR
from tasks.move_cup.cfg import MoveCupPlayCfg
from tasks.move_cup.env import MoveCupEnv


def build(
    closed_q: float | None = None,
    noise: float | None = None,
    close_step: float | None = None,
    grasp_z: float | None = None,
    cup_spawn_mode: str | None = None,
    approach: str | None = None,
    side_reach: float | None = None,
    side_height: float | None = None,
    hydroelastic: bool | None = None,
    physics_preset: str | None = None,
    decimation: int | None = None,
    physics_dt: float | None = None,
    num_substeps: int | None = None,
    update_data_interval: int | None = None,
    contact_history: int | None = None,
    condim: int | None = None,
    mu_torsional: float | None = None,
    mu_rolling: float | None = None,
    impratio: float | None = None,
    iterations: int | None = None,
    ls_iterations: int | None = None,
    ccd_iterations: int | None = None,
    cuda_graph: bool | None = None,
    horizon: float | None = None,
) -> MoveCupEnv:
    """Builds the one-environment play scene on the scripted arm.

    Args:
        closed_q: Override the gripper's commanded grasp width. This patches the *action term's* command expression as
            well as the config field, because the class-level default has already been baked into the term. It does
            **not** reach the reward and observation terms, which captured ``GRIPPER_CLOSED_Q`` when their config
            classes were defined: a sweep over this flag compares grasps, not shaping.
        noise: Half-range of the per-cup ``xy`` reset noise [m]. ``None`` keeps the play variant's deterministic zero.
            Repeats want it nonzero: with identical layouts the only variation is numerical, which understates the
            spread a controller actually faces.
        close_step: Clamp the *channel's* fall to this many metres per control step (the action term's
            ``max_close_step``). This is a channel-level safety limit, not the controller's pacing: the script ramps its
            own width (0.5 mm per step to contact, 0.05 mm past it), so any value at or above 0.5 mm is inert and only
            a *tighter* clamp changes the close — it holds the approach phase down to the press rate.
        grasp_z: Height of the finger midpoint above the *cup's origin* at the grasp [m]. The origin conventions differ
            between spawn modes (a proxy is centred on its origin, a reference cup's is at its base), so a value is only
            comparable within one mode. A low value puts the *hand* into the cup's rim, which the jaw-only contact
            sensor cannot see, so this is worth sweeping.
        cup_spawn_mode: ``"proxy"`` (procedural cylinder) or ``"usd"`` (the reference truncated-cone cup). ``None``
            keeps the task's default, and with it the derived grasp height for that mode.
        approach: ``"top"`` or ``"side"``. Passed to the **constructor**, not assigned afterwards, because the approach
            decides three derived values in ``__post_init__``: the grasp ready pose (a side grasp has no IK branch from
            the shipped reach-down pose), the radius the pads close around, and the press that radius can take. Setting
            the field after construction leaves all three at their top-down values, which is a silently different
            experiment — the side phases then aim from a pose with no branch to them.
        side_reach: Override ``control.scripted_targets.SIDE_TOOL_REACH`` — how far the tool point is retracted from the
            cup's axis for a side grasp [m]. Patched on the module whose code reads it, because the controller reads it as
            a module constant at call time and ``control.scripted.SIDE_TOOL_REACH`` is a re-export, i.e. a copy; a
            *larger* value buys the palm clearance at the cost of pad coverage, and the two meet in a window a few
            millimetres wide.
        side_height: Height above the cup's origin a **side** grasp closes at [m]. A *constructor* argument for the same
            reason ``approach`` is: ``MoveCupCfg.__post_init__`` derives the commanded grip width from the radius at
            this height, so assigning the field afterwards leaves the width describing a different height.
        hydroelastic: Whether the pads and objects take Newton's hydroelastic contact model. ``None`` keeps the task's
            default. Exposed so the point-contact baseline stays reproducible: every measurement before hydroelastic
            existed was taken on it, and a comparison against it is the only thing that shows what the contact model
            changed.
        physics_preset: Which named resolution to run — ``"precise"`` (600 Hz contact pitch, 166.7 us solver step, the
            default) or ``"approximate"`` (300 Hz, the same solver step). ``None`` keeps the instance default. The name
            lives on :class:`runtime.cfg.InstanceCfg`, not on the task, because the resolution is a property of the
            simulation: the preset derives ``dt``, ``decimation`` and ``num_substeps`` together so a caller cannot pick
            two of the three. ``physics_dt`` and ``num_substeps`` below override it for an arm that is deliberately
            neither.
        condim: Contact dimension given to the objects' colliders [-]. ``None`` keeps the task's, and ``3`` is MuJoCo's
            default — i.e. a contact with no torsional and no rolling moment — which is what every earlier measurement
            ran on.
        mu_torsional: Torsional friction lever arm [m]. ``None`` keeps the task's.
        mu_rolling: Rolling friction lever arm [m]. ``None`` keeps the task's. The coefficient that has to be raised
            *with* ``condim`` for the dimension to mean anything: MuJoCo ignores it below 6, and Newton's default of
            0.1 mm is small against the moment a hanging object applies.
        impratio: Frictional-to-normal constraint impedance ratio [-]. The shipped 10.0 against Newton's own
            manipulation example's **1000.0**. The ratio sets how much of a contact's normal load it can resist
            tangentially, so it is the term that would decide whether a gripped object slips.
        iterations: Newton solver iterations per solver step [-]. The shipped 100 against the reference's **15**.
        ls_iterations: Line-search iterations available to each of those [-]. The shipped 15 against the reference's
            **100**, so the two configurations are not ordered by thoroughness — they divide the same budget differently.
        ccd_iterations: Maximum GJK/EPA iterations for convex collision detection [-]. The shipped 25 against the MJWarp
            solver config's own default of **35**, which the reference leaves unset.
        cuda_graph: Whether the physics manager captures its step in a CUDA graph. ``None`` keeps the shipped default,
            which is **on** — the task config ships it and the evaluation tier runs it, so a diagnostic that forced it
            off was measuring a different physical realisation from the one the task uses. The graph is 3.0x faster
            (4 min 55 s against 14 min 58 s for sixteen cycles) and is *its own experimental condition* — one cycle in
            sixteen diverges from the eager path on identical layouts, same close forces, same press. That does not
            make it worse, it makes it a condition to hold constant, which is what ``--no-cuda-graph`` is for.
        physics_dt: The physics timestep [s], with the **control rate held**: ``decimation`` is rescaled so that
            ``dt * decimation`` is unchanged. Halving the timestep therefore runs the whole pipeline — solver *and*
            collision detection — twice as often inside the same control step, which is the resolution question. See
            ``num_substeps`` for the half of it that does not touch the collision rate.
        num_substeps: Newton's own solver sub-stepping, ``num_substeps`` integrations of ``dt / num_substeps`` per
            physics step. The physics timestep and the control rate are both unchanged and only the integration is
            refined; the collision pipeline still runs once per step, against the manifold it built at the start of it.
        update_data_interval: Solver steps the contact manifold is reused for [-]. ``1`` solves every step against its
            own contacts and the shipped ``2`` against the previous step's. Staleness rather than resolution, and free.
        horizon: Episode length [s]. ``None`` keeps this tool's own value of **1000 s**, which is deliberately unbounded:
            the tool's job is to watch a cycle run to its *own* end, and a horizon that cuts the cycle reports the
            horizon rather than the controller. A value is how the *task's* horizon is measured, and it is not a
            formality — the registered task declares **8 s**, which is **240 control steps**, and the cycle the scripted
            controller runs is longer than that. ``MoveCupPlayCfg`` declares 12 s and the measurements in this tool use
            neither.

    Returns:
        The environment.
    """
    from tasks.move_cup.cfg import GRIPPER_JOINTS

    if side_reach is not None:
        import control.scripted_targets as targets

        targets.SIDE_TOOL_REACH = float(side_reach)

    kwargs: dict[str, object] = {}
    if cup_spawn_mode is not None:
        kwargs["cup_spawn_mode"] = cup_spawn_mode
    if approach is not None:
        kwargs["grasp_approach"] = approach
    if side_height is not None:
        kwargs["side_grasp_height"] = float(side_height)
    cfg = MoveCupPlayCfg(**kwargs)
    # One environment, on the scripted arm, at the named resolution — all four are instance-level, so they are applied
    # by the instance rather than assigned onto the task config. `physics_dt`, `num_substeps`, `decimation` and
    # `cuda_graph` below are deliberate overrides applied *over* this, which is what an arm that is neither named
    # setting needs.
    InstanceCfg(
        num_envs=1,
        physics_preset=physics_preset or DEFAULT_PHYSICS_PRESET,
    ).apply(cfg)
    # The arm is the task's (`tasks.cfg.robot_high_pd`), so this measures the plant the task ships rather than an arm
    # the expert was once tuned on.
    # The shipped default, unless a caller says otherwise: the task config ships the graph on and the evaluation tier
    # runs it, so forcing the eager path here would make every number this tool prints a measurement of a path the task
    # does not use. ``cuda_graph=None`` means "whatever the task says" rather than "off"; see the argument's docstring.
    if cuda_graph is not None:
        cfg.sim.physics.use_cuda_graph = bool(cuda_graph)
    if hydroelastic is not None:
        cfg.hydroelastic_grasp = bool(hydroelastic)
    if condim is not None:
        cfg.contact_condim = int(condim)
    if mu_torsional is not None:
        cfg.contact_mu_torsional = float(mu_torsional)
    if mu_rolling is not None:
        cfg.contact_mu_rolling = float(mu_rolling)
    if decimation is not None:
        # One physics step per control step, so a contact sensor read at control rate is a read of *every* substep
        # rather than of one in twenty. The controller then runs at the physics rate too, so this is a diagnostic of the
        # contact and not a configuration to compare task rates in.
        cfg.decimation = int(decimation)
    if physics_dt is not None:
        # The physics rate, with the **control rate held**. `decimation` is rescaled so that `dt * decimation` is the
        # cycle length the task declares, which is what makes this a measurement of the solver's own resolution rather
        # than of the controller's: halving `dt` and doubling `decimation` leaves the script's 30 Hz pacing, its
        # interpolation and its force criterion untouched, and changes only how finely the same trajectory is
        # integrated. `num_substeps` is the *other* half of the same question and not the same knob — see below.
        control_dt = float(cfg.sim.dt) * int(cfg.decimation)
        cfg.sim.dt = float(physics_dt)
        cfg.decimation = max(1, round(control_dt / float(physics_dt)))
    if num_substeps is not None:
        # Newton's own solver sub-stepping: ``_solver_dt = get_physics_dt() / num_substeps``, and the physics step is
        # ``_solver_dt * num_substeps``, so the *physics* timestep and the control rate are both unchanged and only the
        # integration inside one step is refined. The collision pipeline still runs once per physics step, against the
        # manifold it built at the start of it — which is exactly what makes this separable from lowering `dt`.
        cfg.sim.physics.num_substeps = int(num_substeps)
    if update_data_interval is not None:
        # How many solver steps the contact manifold is reused for. At 1 every step solves against its own contacts; at
        # 2 (the shipped value) it solves against the previous step's. This is *staleness* rather than resolution, and
        # it is the one knob here that costs nothing.
        cfg.sim.physics.solver_cfg.update_data_interval = int(update_data_interval)
    # The solver's own tuning, as one block: these four are what Newton's manipulation example sets differently from
    # this task, and copying them is a single experiment rather than four. Kept as a loop so a partial application —
    # the failure mode that makes an arm measure something neither configuration describes — is impossible to write.
    for name, value in (
        ("impratio", impratio),
        ("iterations", iterations),
        ("ls_iterations", ls_iterations),
        ("ccd_iterations", ccd_iterations),
    ):
        if value is not None:
            setattr(cfg.sim.physics.solver_cfg, name, value)
    if contact_history is not None:
        # Frames of contact-force history on the jaw sensor. A control step is 20 physics steps and the sensor's live
        # buffer holds only the last of them, so a single read cannot tell a force that *is* one-sided from a force
        # that alternates every substep and averages to zero. History is what makes the difference visible.
        #
        # Stated as the **entry's own field**, because the sensor block is what the scene is built from: a sensor written
        # onto `cfg.scene` would be overwritten by `tasks.kit.bind_sensors` when the environment is constructed, which is
        # how a scene field stops being an override and becomes a value nothing reads (`docs/02-tasks` §13).
        cfg.sensors = replace(
            cfg.sensors,
            entries=tuple(
                replace(entry, history_length=int(contact_history)) if entry.name == CONTACT_SENSOR else entry
                for entry in cfg.sensors.entries
            ),
        )
    cfg.episode.length_s = 1000.0 if horizon is None else float(horizon)
    cfg.episode_length_s = cfg.episode.length_s
    if closed_q is not None:
        cfg.gripper_closed_q = float(closed_q)
        cfg.actions.gripper_action.closed_expr = {GRIPPER_JOINTS: float(closed_q)}
    if noise is not None:
        cfg.cup_reset_xy_noise = float(noise)
    if close_step is not None:
        cfg.actions.gripper_action.max_close_step = float(close_step)
    if grasp_z is not None:
        cfg.grasp_z_offset = float(grasp_z)
    return MoveCupEnv(cfg)


def _report_grasp_geometry(env) -> None:
    """Prints where the pads land relative to the object's own centre of mass, and whether the palm clears it.

    The quantity a viewer would otherwise have to infer from a video. A patch entirely **above** the centre of mass
    hangs the object from a point above its own weight, so the contact has to supply a moment as well as a squeeze;
    and a negative palm clearance is a collision no jaw sensor can see. Both are pure geometry of the object and the
    approach, so they are printable before a single step is taken.

    Args:
        env: The environment, for its spawn mode, approach and grasp height.
    """
    from hardware.robots.franka import (
        FRANKA_PAD_HALF_SPAN_SIDE,
        FRANKA_PALM_LOWEST_BELOW_TOOL_SIDE,
        top_grasp_palm_clearance,
        top_grasp_patch,
    )
    from tasks.move_cup.assets import CupSpawnMode, cup_com_height_above_origin, cup_origin_to_top, cup_spawn_z

    mode = CupSpawnMode(env.cfg.cup_spawn_mode)
    half, com = cup_origin_to_top(mode), cup_com_height_above_origin(mode)
    if env.cfg.grasp_approach == "side":
        height = float(env.cfg.side_grasp_height)
        low, high = height - FRANKA_PAD_HALF_SPAN_SIDE[0] - com, height + FRANKA_PAD_HALF_SPAN_SIDE[1] - com
        palm = height - FRANKA_PALM_LOWEST_BELOW_TOOL_SIDE + cup_spawn_z(mode)
        print(f"side grasp at {height * 1000:.2f} mm above the origin: pads span {low * 1000:+.2f}.."
              f"{high * 1000:+.2f} mm about the centre of mass "
              f"({'straddles it' if low <= 0.0 <= high else 'ABOVE it'}), palm {palm * 1000:+.2f} mm above the table")
        return
    tool = float(env.cfg.grasp_z_offset)
    low, high = top_grasp_patch(tool - com)
    palm = top_grasp_palm_clearance(tool, half + com)
    print(f"top grasp at {tool * 1000:.2f} mm above the origin: pads span {low * 1000:+.2f}..{high * 1000:+.2f} mm "
          f"about the centre of mass ({'straddles it' if low <= 0.0 <= high else 'ABOVE it'}), palm clears the "
          f"object's top by {palm * 1000:+.2f} mm{'' if palm > 0.0 else ' -- the palm is INSIDE the object'}")
