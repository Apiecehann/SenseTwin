"""What every manipulation task config shares: its vocabulary, its blocks, and the step that runs when it is built.

The names a manipulation sensor and its rates are stated in (:data:`CONTROL_HZ`, :data:`CONTACT_FREQUENCY`,
:data:`CONTACT_SENSOR`, :data:`HAND_CONTACT_SENSOR`, the joint expressions), the action and event blocks every family
builds on, and :class:`ManipulationPostInit` — the ``__post_init__`` a task config inherits. They live here rather
than beside :class:`tasks.cfg_manipulation.ManipulationTaskCfg` because that class is a file's worth of fields alone.
"""

from __future__ import annotations

from sensetwin.sim.backends import EventTermCfg as EventTerm, JointPositionActionCfg, SceneEntityCfg, configclass, warp_mdp
from sensetwin.sensors.tactile.backends.newton_pad import pad_solver
from sensetwin.robots.franka import FRANKA_ARM_JOINT_EXPR, FRANKA_GRIPPER_JOINT_EXPR, FRANKA_GRIPPER_OPEN_Q
from sensetwin.sensors.vision.renderers import RENDERER_NEWTON_WARP, RENDERER_OVRTX
from sensetwin.sim.config import InstanceCfg
from sensetwin.envs.kit import bind_appearance, bind_sensors, cube_grasp_width
from sensetwin.envs.mdp.actions import GripperWidthActionCfg

# ------------------------------------------------------------------------------------------------------------
# The manipulation half: what every task family shares, as against what its own objects make different.
# ------------------------------------------------------------------------------------------------------------

CONTROL_HZ: float = 30.0
"""Control rate a manipulation controller is written for [Hz], declared in :attr:`ManipulationTaskCfg.physics_requirement`.

Not a knob: the scripted controller's pacing is expressed **per control step** (``control.scripted.REFERENCE_STEP`` is
metres per step, ``LIFT_SPEED`` is metres per step), so a simulation that held a different rate would run a different
controller and not a different resolution of this one. :class:`sim.config.PhysicsPreset` derives ``decimation`` to hold
whatever control rate it carries, and the instance refuses a preset whose rate is not this one.
"""

CONTACT_SENSOR: str = "contact"
"""Name of the jaw contact sensor the shared manipulation MDP reads [-].

Named here rather than spelled at each reader (`tasks.env.ManipulationTaskEnv.contact_force_warps`,
`runtime.diagnostics`) because a sensor's name *is* its scene entity (`docs/envs/README.md`): the entry in
:attr:`ManipulationTaskCfg.sensors` declares it, the binder writes it under this name, and every reader asks the scene
for it by this name — so a second spelling would be a copy that stops matching the day one of them changes.
"""

HAND_CONTACT_SENSOR: str = "hand_contact"
"""Name of the palm contact sensor, which the jaw sensor cannot see [-]; see :data:`CONTACT_SENSOR`."""

CONTACT_FREQUENCY: float = 48.0
"""The gripped contact's own frequency [Hz] — the number a manipulation task's resolution requirement is written
*against*.

A stiff contact has to be sampled several times per period for the manifold the solver presses against to describe the
surface it is pressing, so the period sets what "enough" means. Estimated, not measured: ``tools/diag_grip_force.py``
reads the hydroelastic pad-object pair at **9.9 kN/m** (median of five), and both pads together load roughly twice that,
so on the 0.216 kg cube ``(1/2pi) sqrt(k/m)`` is about 48 Hz. The contact is not a linear spring, which is why what
:attr:`ManipulationTaskCfg.physics_requirement` asks for is a sampling *ratio* and not a Nyquist bound.
"""

ARM_JOINTS = FRANKA_ARM_JOINT_EXPR
"""The seven arm joints a manipulation controller drives, as the robot module's joint-name expression."""

GRIPPER_JOINTS = FRANKA_GRIPPER_JOINT_EXPR
"""The gripper's driven joints: the two fingers, as the robot module's joint-name expression."""

GRIPPER_OPEN_Q = FRANKA_GRIPPER_OPEN_Q
"""The gripper channel's open endpoint [m, per jaw], i.e. the fully-open joint position."""


_MDP = warp_mdp()
"""The upstream warp-first MDP module, reused for the terms it already provides."""


@configclass
class ActionsCfg:
    """Eight channels: seven arm joints plus one binary gripper channel."""

    arm_action: object = JointPositionActionCfg(
        asset_name="robot",
        joint_names=[ARM_JOINTS],
        scale=0.5,
        use_default_offset=True,
        preserve_order=True,
    )
    gripper_action: object = GripperWidthActionCfg(
        asset_name="robot",
        joint_names=[GRIPPER_JOINTS],
        open_expr={GRIPPER_JOINTS: GRIPPER_OPEN_Q},
        # The closed *endpoint of the channel*, which is the grasp width rather than the mechanical stop: it is what
        # makes the grip force selectable, and a controller that wanted the stop could ask for it. The default is the
        # cube's own width (:func:`tasks.kit.cube_grasp_width`) — the object every grasp in this project is written
        # against — and a family whose object is wider resolves its own in ``__post_init__``.
        closed_expr={GRIPPER_JOINTS: cube_grasp_width()},
        # The controller ramps its own width (fast to contact, slowly past it), so the channel moves freely. A value here
        # would additionally clamp the *decrease* per step, which is a safety limit for a controller that emits jumps —
        # measured on its own it costs cup lift, so it is off: one fixed rate cannot be both fast enough to cross the
        # 14 mm to the grasp and slow enough to stop on force.
        max_close_step=None,
    )


@configclass
class EventCfg:
    """Startup and reset events. The object layout is resampled by the environment's reset path (``reset.py``)."""

    reset_robot = EventTerm(
        func=_MDP.reset_joints_by_offset,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "position_range": (-0.10, 0.10),
            "velocity_range": (-0.10, 0.10),
        },
    )


class ManipulationPostInit:
    """The ``__post_init__`` every manipulation task config runs, and the scene hook it calls.

    It is a class of its own so that :class:`tasks.cfg_manipulation.ManipulationTaskCfg` can be its fields alone: the
    step that derives the instance, the clocks, the pads, the sensors, the appearance and the observation group is the
    same for every family, and a family overrides :meth:`_configure_scene` rather than the step.
    """

    def __post_init__(self):
        """Fills in the values every manipulation task shares: the default instance, the clocks and the cameras."""
        parent = getattr(super(), "__post_init__", None)
        if parent is not None:
            parent()

        # The *default instance*, applied as one block. A bare task config has to be runnable — every diagnostic and
        # unit test in this repository builds one — so it gets `InstanceCfg()`'s settings rather than a second copy of
        # them: the width, the seed, the device, the capture flag and the resolution are written from `sim.config` and
        # nowhere else. A run with its own instance applies that one afterwards, over the top of this.
        InstanceCfg().apply(self)

        self.episode_length_s = float(self.episode.length_s)
        self.is_finite_horizon = bool(self.episode.is_finite_horizon)
        # **A sensor block that declares a pad decides the run's solver**, because a pad is physics: a gel is a
        # volumetric soft body and the MJWarp solver this task ships integrates none. Deriving it here rather than
        # leaving it to a task variant is what makes "declare a pad and it simulates" true of *every* way a run is
        # built — a sheet, a tool that constructs this class, a variant that names the task id — and
        # `deps.newton_pad.pad_solver` is idempotent per stated coupling, so a variant that also states it is not a
        # second statement.
        if self.sensors.pad_entries():
            self.sim.physics = pad_solver(self.sim.physics, coupling=self.sensors.pad_coupling)
        # The sensors are resolved here, so that a statement this framework cannot honour is a config error rather than
        # a surprise halfway through a frame: every camera entry's whole mount is resolved — an entry that leaves a field
        # out, a lens the tier cannot draw (a distortion on a panorama, an angle a map cannot represent) and a placement
        # that describes no camera are all refused here — and the mounts are resolved again by whoever draws the frames,
        # which is the only place that has live poses.
        self.sensors.resolved_mounts()
        # ... and the *renderers* are checked here too, because every difference one makes is silent. A backend is what a
        # camera renders with, and each entry states its own or falls back on the block's, so the two this tier carries
        # can be live in one run at once: a re-lens is a statement only a tracer that is *handed* the entry's rays can
        # honour, and the tracer's appearance is written into a model the RTX backend does not have. Each is refused with
        # the camera and the backend that cannot honour it rather than drawn and ignored (docs/sensors_and_calibration.md).
        # The block's own default is resolved first, so a name this tier does not carry is refused whether or not a
        # camera reads it; each camera's own name is resolved with it, and one that states a name the tier does not know
        # is refused by :meth:`SensorsCfg.backend_of` with the camera in the message.
        self.sensors.renderer_backend()
        unhonoured = self.sensors.unsupported_by_renderer()
        if unhonoured:
            raise ValueError(
                f"the sensor block states a lens no camera's backend of this run can honour: {'; '.join(unhonoured)}. "
                f"A lens this run asks for would never be drawn: it reaches a backend as the rays it is handed, or as "
                f"the pixels it draws through a covering pinhole which this tier resamples back into the entry's lens "
                f"(docs/sensors_and_calibration.md); the backend named above takes neither, because a lens told to it as a "
                f"projection schema on the camera prim is what no RTX path on this machine accepts. "
                f"Drop it, or render that camera with {RENDERER_NEWTON_WARP!r} or {RENDERER_OVRTX!r}"
            )
        blind = self.sensors.views_without_appearance()
        if blind and self.appearance.stated():
            backend = self.sensors.backend_of(blind[0])
            raise ValueError(
                f"appearance states a light rig, a paint or a sky, and the camera(s) {list(blind)} render with a backend "
                f"that draws none: {backend.why}, so there is nothing to write an appearance into and the statement "
                f"would never land in those frames. Drop it, or render those cameras with {RENDERER_NEWTON_WARP!r} "
                f"(docs/envs/README.md)"
            )
        # ... and then written into the scene, one entity per declared sensor: the frames a run records are the frames
        # this builds, and a sensor the sheet does not declare is one that is never constructed rather than one that
        # draws and is ignored. The cadence is the control rate, so one frame lands per control step — the recording's
        # own cadence.
        bind_sensors(self.scene, self.sensors, update_period=1.0 / CONTROL_HZ)
        # ... and the rig's own lights, where the backend reads the stage rather than an array: a light prim has to exist
        # before the camera sensor creates its render product, and a scene entity is built before the simulation starts
        # (`sensetwin.sensors.stage_appearance`). For the tracer this writes nothing at all.
        bind_appearance(self.scene, self.appearance, renderers=self.sensors.renderer_backends())
        # ... and, for the cameras a run asked to *observe*, one more observation group. The group is built from those
        # cameras rather than beside them — `observation()` resolves the entries, so the frames it holds in the
        # observation are the ones these sensors render, at the lens and the resolution this config states.
        self.sensors.bind_observations(self.observations)
        # The appearance statement is checked here rather than at the first reset, for the same reason the sensors are:
        # a rig whose lights disagree with their own kind — a directional light with a position, a cone drawn about an
        # aimed direction — is a mistake in the *statement*, and a run should hear about it before it builds a scene.
        self.appearance.verify()
        # The sky is drawn by a camera's renderer and levelled from the light arrays that renderer holds, so a scene
        # with no camera has nothing to draw it and nothing to read its level from — the ball would be built and never
        # seen. Refused here, where both halves are in hand.
        if self.appearance.sky is not None and not self.sensors.views:
            raise ValueError(
                "appearance.sky is stated and the sensor block declares no camera: the sky is drawn by a camera's "
                "renderer, so a task with no camera has no frame to put it in and no light arrays to level it from"
            )
        self._configure_scene()

    def _configure_scene(self) -> None:
        """Writes this task's objects into the scene, from the shared ``__post_init__``, before the scene is built.

        The hook a family implements when *which* objects its scene holds depends on a setting rather than being fixed
        fields — the cup family's ``cup_spawn_mode`` is the one that does. A family whose scene class already carries
        its objects leaves this alone.
        """
