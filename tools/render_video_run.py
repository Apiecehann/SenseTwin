"""Building the run a recording is of: the config the arguments resolve to, the environment and the freeze.

The arm is the task's and the object is the sheet's, and the two ways a recording can be of a different run are refused
here rather than drawn: an object the sheet does not state, and a resolution the task's own requirement refuses.
``FrozenArm`` is the control case, and the rows the loop annotates are resolved with it.
"""

from __future__ import annotations

import sys

import torch

from runtime.cfg import InstanceCfg, InstanceSpecError
from tools.render_video_annotations import hold_the_control_rate, renderer_notice, rigid_solver_cfg, solver_banner
from tools.render_video_panels import video_overrides


class FrozenArm:
    """Pins the arm and the gripper: at the end of the close, or at a stated control step.

    This is the control case, and it is the one thing that separates *the object cannot open the jaws* from *the object
    is being driven through them by the arm*: with the arm's seven joint targets frozen, the object's only remaining
    influences are gravity and the two pads. The gripper is deliberately **not** left to the controller either — its
    phase machine walks on to ``release``, which opens the jaws on purpose, and a recording of that is a recording of the
    controller rather than of the grip.

    **Two triggers, and a sheet carrying gel pads is why both exist.** ``--freeze-after-close`` pins where the phase
    machine hands the object to the lift, which is the natural moment for a bare-handed cycle. A padded one used to get
    there never: what touches the object is a pad, a pad's contact is a particle interaction no contact sensor reports
    (``docs/04-hardware`` §14.5), so a jaw carrying one reads no force and the close's ``until_grasped`` never came true —
    the phase was still ``close`` at control step **300** and the arm kept closing at 0.05 mm a step until the coupled
    solve left the representable range. The criterion now reads the pads themselves
    (``control.scripted.PAD_GRASP_PRESS``), so that close ends; ``--freeze-after-steps`` stays as the second trigger for
    the recordings that want a press pinned *during* the close rather than after it.

    The joint indices come from ``find_joints(["panda_joint.*"])`` rather than from the controller's own ``joint_ids``,
    because the controller resolves those on its first ``act()``: read any earlier and the list is empty, the freeze pins
    nothing, and the recording claims to show a frozen arm while showing a live one. Cycle 0 of every frozen run was
    the live arm before that was caught.
    """

    def __init__(self, controller: object, env: object, *, after_steps: int | None = None) -> None:
        """Wraps a controller.

        Args:
            controller: The scripted controller to drive the cycle.
            env: The environment, for the articulation's joint order and the action term's scale.
            after_steps: Pin at this control step (1-based), or ``None`` for the end of the close alone. The earlier of
                the two triggers wins, so a sheet whose press has to be pinned mid-close states this one.
        """
        self._controller = controller
        self._env = env
        robot = env.scene["robot"]
        joint_ids, _ = robot.find_joints(["panda_joint.*"], preserve_order=True)
        self._joint_ids: list[int] = [int(i) for i in joint_ids]
        self._default = robot.data.default_joint_pos.torch[:, self._joint_ids]
        self._term = env.action_manager.get_term("gripper_action")
        self._after_steps = after_steps
        self._frozen: object | None = None
        self._channel = 0.0
        self._seen_close = False
        self._steps = 0

    @property
    def last_phase(self) -> str:
        """The scripted controller's current phase, or ``"-"`` before its first step."""
        return str(getattr(self._controller, "last_phase", "-"))

    @property
    def frozen(self) -> bool:
        """Whether the arm has been pinned yet."""
        return self._frozen is not None

    def reset(self, env_ids: object = None) -> None:
        """Restarts the wrapped controller and re-arms the freeze.

        Args:
            env_ids: Ignored; passed through to the wrapped controller.
        """
        self._controller.reset(env_ids)
        self._frozen = None
        self._seen_close = False
        self._steps = 0

    def act(self, env: object) -> torch.Tensor:
        """Advances the wrapped controller and overrides the arm once a trigger has fired.

        Args:
            env: The environment.

        Returns:
            The action, with the arm channels and the gripper channel pinned from the trigger on.
        """
        action = self._controller.act(env)
        self._steps += 1
        phase = self.last_phase
        if phase == "close":
            self._seen_close = True
        left_close = self._seen_close and phase != "close"
        at_step = self._after_steps is not None and self._steps >= self._after_steps
        if self._frozen is None and (left_close or at_step):
            robot = env.scene["robot"]
            self._frozen = robot.data.joint_pos.torch[:, self._joint_ids].clone()
            width = float(self._controller._gripper_width[0])
            self._channel = self._term.width_to_action(width)
            trigger = f"at control step {self._steps}" if at_step else "at the end of the close"
            print(
                f"[video] arm frozen {trigger}, holding {width * 1000:.2f} mm/jaw "
                f"(channel {self._channel:+.4f}; -1 is the closed endpoint, +1 the open one)"
            )
        if self._frozen is not None:
            scale = self._controller._arm_scale(env)
            action[:, : len(self._joint_ids)] = torch.clamp(
                (self._frozen - self._default) / scale, -4.0, 4.0
            )
            action[:, -1] = self._channel
        return action


def build_config(args: object) -> tuple[object, str, str] | int:
    """Returns the task config one recording is built from, or the exit code of the refusal that stopped it.

    Args:
        args: The parsed arguments.

    Returns:
        ``(the config, the resolution banner's first line, its second)``, or the exit code a refusal printed.
    """
    from tasks.config_file import ConfigFileError, load_task_config
    from tasks.move_cup.cfg import MoveCupPlayCfg

    # **The cameras — and the object — come from a sheet, because the task carries no camera and the sheet is what the
    # numbers are about.** This tool builds the *play* variant — it draws one cycle rather than replaying a recording —
    # and that variant states no camera of its own: a camera is an entry of a task config's `sensors:` block
    # (`docs/02-tasks` §13), so the block is taken from the sheet `--task-config` names and the rest of the config stays
    # this tool's own construction. With no sheet there is nothing to draw, which is said below rather than papered over
    # with a camera nobody stated.
    # The *object* is taken from the sheet too (`video_overrides`), and it is the half that was missing: this tool used
    # to default to the reference USD cup while the task shipped the procedural cylinder, so the video a person was
    # asked to watch had a different object in it than the run it claimed to show — and a sheet that states
    # `cup_spawn_mode: bar` and carries a page of measurements of a bar's panels had the play variant's 60 mm cube drawn
    # for it. `--cup-spawn-mode` still picks one deliberately.
    sheet = None
    if args.task_config is not None:
        try:
            sheet = load_task_config(args.task_config)
        except ConfigFileError as exc:
            print(f"[video] {exc}", file=sys.stderr)
            return 3
    cfg = MoveCupPlayCfg(**video_overrides(args, sheet))
    cfg.scene.num_envs = 1
    # Said before a frame is drawn, because the frames cannot say it: a sheet's `renderer` is a statement about a
    # backend and this tool draws with its own rasteriser either way (`renderer_notice`).
    if args.task_config is not None:
        print(renderer_notice(cfg.sensors))
    # The arm is the task's (`tasks.cfg.robot_high_pd`), whichever controller drives it: the tool shows one cycle of
    # the plant the framework runs, and a chosen arm would be a different video of a different task.
    # The CUDA graph is deliberately *not* overridden. A recording of a run the framework would not otherwise produce
    # is not a recording of this framework.
    #
    # The horizon *is* overridden, and to unbounded by default, because the tool's job is to show one cycle rather than
    # to judge it: the registered task's 8 s cuts the scripted cycle off mid-carry, and a recording that ends on a
    # time-out shows less about the grasp than the same cycle run to its end. `--horizon 8.0` records the task's own
    # verdict instead, time-out and all.
    horizon = 1000.0 if args.horizon is None else float(args.horizon)
    cfg.episode.length_s = horizon
    cfg.episode_length_s = horizon
    if args.grasp_z is not None:
        cfg.grasp_z_offset = float(args.grasp_z)
    if args.condim is not None:
        cfg.contact_condim = int(args.condim)
    if args.mu_rolling is not None:
        cfg.contact_mu_rolling = float(args.mu_rolling)
    if args.mu_torsional is not None:
        cfg.contact_mu_torsional = float(args.mu_torsional)
    if args.newton_reference:
        # Newton's own manipulation example, applied as a block: its solver tuning and its shape block together. The
        # point of recording it is that the contact model and the integrator are not separable in the picture — a grasp
        # that holds at one resolution and not another looks the same until it is played.
        cfg.sim.physics.num_substeps = 10
        rigid = rigid_solver_cfg(cfg)
        rigid.impratio = 1000.0
        rigid.iterations = 15
        rigid.ls_iterations = 100
        rigid.ccd_iterations = 35
        cfg.contact_condim = 3
        cfg.contact_mu_torsional = 0.0
        cfg.contact_mu_rolling = 0.0
    if args.num_substeps is not None:
        cfg.sim.physics.num_substeps = int(args.num_substeps)
    # A named resolution is applied through `InstanceCfg`, the single writer of what the process owns, and then checked
    # against the task's own requirement — so a recording cannot be made at a resolution the task would refuse, and the
    # banner below cannot label a scene differently from the one that was built. It is applied *before* `--physics-dt`,
    # so naming a preset and then moving the rate refines the preset rather than being silently overwritten by it.
    if args.physics_preset is not None:
        instance = InstanceCfg(physics_preset=args.physics_preset, num_envs=1)
        instance.apply(cfg)
        try:
            instance.verify({str(cfg.meta.task_id): cfg.physics_requirement}, context=args.physics_preset)
        except InstanceSpecError as exc:
            print(f"[video] {exc}", file=sys.stderr)
            return 3
    # The physics rate with the **control rate held**, exactly as `tools.diag_grasp.build()` applies it — see
    # `hold_the_control_rate` for why changing it without the rescale would record a different controller.
    hold_the_control_rate(cfg, args.physics_dt)
    # The solver's own tuning, applied as the same block `tools.diag_grasp.build()` exposes, so a recording can
    # reproduce any arm that was measured rather than only the one the task ships. Nothing here is defaulted to a
    # finding's value: an unset flag leaves the task config's own.
    for name, value in (
        ("impratio", args.impratio),
        ("iterations", args.iterations),
        ("ls_iterations", args.ls_iterations),
        ("ccd_iterations", args.ccd_iterations),
    ):
        if value is not None:
            setattr(rigid_solver_cfg(cfg), name, value)
    # Two lines, because they are two different questions and one of them is the whole point of a resolution sweep.
    resolution, contact = solver_banner(cfg)
    print(f"[video] solver {resolution}")
    print(f"[video] contact {contact}")

    return cfg, resolution, contact


def build_run(cfg: object, args: object) -> tuple[object, object]:
    """Returns the environment a recording steps and the controller that drives it.

    Args:
        cfg: The built task config.
        args: The parsed arguments: the controller name and the two freeze triggers.

    Returns:
        ``(env, controller)``, the controller wrapped by :class:`FrozenArm` when a freeze was asked for.
    """
    from tasks.move_cup.env import MoveCupEnv

    env = MoveCupEnv(cfg)
    from control.scripted import PickPlaceScriptedController

    if args.controller == "teleport":
        from control import TeleportPlaceController

        controller = TeleportPlaceController()
    elif args.controller == "zero":
        from control import ZeroController

        controller = ZeroController()
    else:
        controller = PickPlaceScriptedController()
    if args.freeze_after_close or args.freeze_after_steps is not None:
        if args.controller != "scripted":
            print("[video] the freeze drives the scripted cycle; ignoring it", file=sys.stderr)
        else:
            controller = FrozenArm(controller, env, after_steps=args.freeze_after_steps)
    controller.reset()

    return env, controller


def resolve_instruments(env: object) -> tuple[str, list[str], list[int], list[int], int | None]:
    """Returns the object, the body names and the rows the frames are annotated from.

    Args:
        env: The built environment.

    Returns:
        ``(the object's name, the body names, the finger joint ids, the finger body rows, the hand row)``.
    """
    target = env.object_names[int(env.target_slot[0])]
    names = list(env.scene["robot"].data.body_names)
    joint_names = list(env.scene["robot"].data.joint_names) if hasattr(env.scene["robot"].data, "joint_names") else []
    finger_ids, _ = env.scene["robot"].find_joints(["panda_finger.*"], preserve_order=True)
    # The free-axis instrument, resolved before the loop: the jaws' closing axis is taken from the two finger *bodies*
    # rather than assumed, so the annotation and the axis it reports cannot disagree about which axis is which.
    finger_rows, _ = env.scene["robot"].find_bodies(["panda_(left|right)finger"], preserve_order=True)
    hand_row = names.index("panda_hand") if "panda_hand" in names else None

    return target, names, finger_ids, finger_rows, hand_row
