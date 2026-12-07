"""``OSL-CubePlate-Franka-Warp-v0`` — a Franka picks one cube up and puts it on the plate beside it.

One cube at the centre of the table, one plate on the left (``+y``) or the right (``-y``) drawn per episode, and the
task is to pick the cube up and set it down **on the plate**. What changes from the cup family is not how it runs —
same robot, same physics, same controller, same cameras — but what the goal *is*:

===================================  =========================================  ====================================
                                      ``OSL-MoveCup-…``                          ``OSL-CubePlate-…``
===================================  =========================================  ====================================
objects                               three cups, one moved beside another       one cube, one plate
the goal                              a point ``goal_gap`` beside the reference  the plate's own footprint
success                               ``move_relative``: a lateral gap, aligned  ``place_absolute``: containment
placement height                      the reference's own height (on the table)  one plate thickness up
side command                          which side of the reference to place on    which side the plate was drawn
===================================  =========================================  ====================================

The horizon, the observation surface's width and the physics are the cup family's, deliberately: the two tasks are two
experiments the same ladder can be read across, and a task that changed its observation width as well as its goal would
be measuring both at once.
"""

from __future__ import annotations

from sensetwin.robots.profiles import robot_profile

from sensetwin.sim.backends import ObservationGroupCfg as ObsGroup, ObservationTermCfg as ObsTerm, RewardTermCfg as RewTerm, SceneEntityCfg, TerminationTermCfg as DoneTerm, configclass, warp_mdp
from sensetwin.robots.franka import FRANKA_GRASP_READY_JOINT_POS, FRANKA_PAD_FACE_MID, FRANKA_SIDE_READY_JOINT_POS
from sensetwin.envs.appearance import AppearanceCfg, paint_entries, texture_entries
from sensetwin.envs.cfg import ARM_JOINTS, GRIPPER_JOINTS, GRIPPER_OPEN_Q, CameraObsCfg, EpisodeCfg, ManipulationTaskCfg, TaskMetaCfg
import sensetwin.envs.cube_plate.assets as plate_assets
from sensetwin.envs.cube_plate.assets import CUBE_GRASP_PRESS, CUBE_HALF_HEIGHT, CUBE_SIZE, PLATE_OFFSET_Y, CubePlateSceneCfg, plate_origin_to_top, plate_usable_radius
from sensetwin.envs.kit import TABLE_BODY, TABLE_HEIGHT, VASE_BODY, cube_grasp_width, cube_side_grasp_height, pad_standoff
import sensetwin.envs.mdp.observations as obs_mdp
import sensetwin.envs.mdp.rewards as rew_mdp
import sensetwin.envs.mdp.terminations as term_mdp

__all__ = ["CubePlateCfg", "CubePlatePlayCfg", "ObservationsCfg", "RewardsCfg", "TerminationsCfg"]

_MDP = warp_mdp()
"""The upstream warp-first MDP module, reused for the terms it already provides."""

GRIPPER_CLOSED_Q = cube_grasp_width(CUBE_SIZE)
"""The gripper channel's closed endpoint for this task's object [m, per jaw] — the cube's own grasp width.

Not the mechanical end stop (that is ``0``) but the width that bounds the grip force: the jaws are sent to where the
cube's faces are, less :data:`tasks.kit.GRASP_INTERFERENCE_SOLID`. The channel has one closed endpoint and it *is* the
grasp width, so this is where the force is set; :meth:`CubePlateCfg.__post_init__` writes it into the channel and into
every term that is measured against it.
"""


@configclass
class PolicyObsCfg(ObsGroup):
    """17 dimensions: what a policy on this robot can **know** — its own joints, and the command it was given.

    Deliberately nothing about the object. Where the cube and the plate are is *state estimation*, not observation: a
    controller on the robot has the encoders and the task's instruction and nothing else, and a camera-conditioned
    policy is being asked to read the rest out of the frames. What the simulator knows about the object sits in
    :class:`PrivilegedObsCfg`, beside the other channels a physical controller does not have, so that a group named
    ``policy`` is a claim about the robot rather than about the simulator.
    """

    joint_pos_rel = ObsTerm(func=_MDP.joint_pos_rel, params={"asset_cfg": SceneEntityCfg("robot", joint_names=[ARM_JOINTS])})
    joint_vel_rel = ObsTerm(func=_MDP.joint_vel_rel, params={"asset_cfg": SceneEntityCfg("robot", joint_names=[ARM_JOINTS])})
    gripper_joint_pos = ObsTerm(func=obs_mdp.gripper_joint_pos)
    side_command = ObsTerm(func=obs_mdp.side_command)
    enable_corruption: bool = False


@configclass
class PrivilegedObsCfg(ObsGroup):
    """16 dimensions: what the *simulator* knows and a controller on the robot does not.

    The object's state first — where the cube is, how it is turned, how fast it is moving, and where the plate's
    centre is — then what the jaws are doing: how far open they are and what they are touching. An asymmetric
    actor-critic may read all of it and a controller may read none, which is what the group's name means.
    """

    cube_pos_in_base = ObsTerm(func=obs_mdp.object_pos_in_base)
    cube_quat_in_base = ObsTerm(func=obs_mdp.object_quat_in_base)
    cube_lin_vel = ObsTerm(func=obs_mdp.object_lin_vel)
    # The goal is the point the cube's *origin* belongs at once it is on the plate — the plate's axis, a plate thickness
    # and half a cube up — and `goal_gap` is 0 because that point is the plate's centre rather than something beside it.
    goal_pos_in_base = ObsTerm(func=obs_mdp.goal_pos_in_base, params={"goal_gap": 0.0})
    gripper_open_ratio = ObsTerm(
        func=obs_mdp.gripper_open_ratio,
        params={"closed_q": GRIPPER_CLOSED_Q, "open_q": GRIPPER_OPEN_Q},
    )
    gripper_contact_forces = ObsTerm(func=obs_mdp.gripper_contact_forces)
    enable_corruption: bool = False


@configclass
class ObservationsCfg:
    """Observation groups. Group names are the interface to the policy's ``obs_groups`` mapping."""

    policy: PolicyObsCfg = PolicyObsCfg()
    privileged: PrivilegedObsCfg = PrivilegedObsCfg()
    camera: CameraObsCfg | None = None
    """The camera frames, when a run asked for them (:attr:`tasks.cfg.SensorsCfg.observe`), or ``None``.

    ``None`` rather than an empty group: the field is filled in by :meth:`ManipulationTaskCfg.__post_init__` from the
    camera config, and the observation manager skips a group that is ``None`` — so a task that observes no camera has
    exactly the observation surface it had before this existed, down to ``spec_hash``.
    """


@configclass
class RewardsCfg:
    """Dense, staged shaping: reach, then lift, then carry to the plate.

    Success itself is not a reward term — it is a termination plus an evaluation predicate.
    """

    reach_cube = RewTerm(func=rew_mdp.reach_object_exp, weight=1.0, params={"std": 0.10})
    lift_cube = RewTerm(
        func=rew_mdp.lift_object, weight=2.0, params={"table_height": TABLE_HEIGHT, "min_height": 0.10}
    )
    cube_to_goal = RewTerm(func=rew_mdp.object_to_goal_exp, weight=3.0, params={"std": 0.10, "goal_gap": 0.0})
    upright = RewTerm(func=rew_mdp.upright_object, weight=0.5, params={"threshold": 0.95})
    grasp = RewTerm(
        func=rew_mdp.grasp_bonus,
        weight=1.0,
        params={"closed_q": GRIPPER_CLOSED_Q, "open_q": GRIPPER_OPEN_Q, "closed_threshold": 0.25, "max_distance": 0.06},
    )
    success = RewTerm(func=rew_mdp.success_bonus, weight=2.0, params={"bonus": 1.0})
    action_rate = RewTerm(func=_MDP.action_rate_l2, weight=-1.0e-3)
    joint_vel = RewTerm(func=_MDP.joint_vel_l2, weight=-1.0e-4)


@configclass
class TerminationsCfg:
    """Episode ends on time-out, on success, or when the cube leaves the workspace."""

    time_out = DoneTerm(func=_MDP.time_out, time_out=True)
    success = DoneTerm(
        func=term_mdp.place_on_plate,
        params={
            "closed_q": GRIPPER_CLOSED_Q,
            "open_q": GRIPPER_OPEN_Q,
            "inside_radius": plate_usable_radius(),
            "plate_top": plate_origin_to_top(),
            "object_half_height": CUBE_HALF_HEIGHT,
            "height_margin": 0.004,
            "upright_threshold": 0.95,
            "gripper_open_ratio": 0.90,
            "max_speed": 0.05,
            "hold_steps": 30,
        },
    )
    cube_dropped = DoneTerm(
        func=term_mdp.object_dropped, params={"min_height": -0.05, "workspace_half_extent": 1.0}
    )


@configclass
class CubePlateCfg(ManipulationTaskCfg):
    """Configuration of the cube-in-plate task."""

    # ---- identity ---------------------------------------------------------------------------------------
    meta: TaskMetaCfg = TaskMetaCfg(
        task_id="OSL-CubePlate-Franka-Warp-v0",
        version="0.1.0",
        workflow="manager",
        description="Franka picks one cube up and puts it on the plate beside it.",
        tags=("manipulation", "cube_plate", "franka"),
        requires=("newton.mjwarp", "env.warp.manager"),
    )
    episode: EpisodeCfg = EpisodeCfg(length_s=22.0, is_finite_horizon=False, success_hold_s=1.0)
    """The episode contract: **22 s**, the cup family's horizon, and for its reason.

    The scripted expert is the same phase plan (:class:`control.scripted.PickPlaceScriptedController`) whose declared
    budgets sum to **619** control steps (20.6 s at :data:`tasks.cfg.CONTROL_HZ`), and the cup family measured that an 8 s
    horizon truncates it — 0 of 64 layouts against 63 of 64 at 22 s. This task's carry is longer (the plate is 17 cm to
    the side rather than 10) and it is the same order: a horizon that cuts the only solution this task has would report
    the horizon instead of the controller. ``runtime.wave_warnings.horizon_warnings`` reports the comparison
    before anything is built.
    """

    # ---- task parameters --------------------------------------------------------------------------------
    placement_side: str = "random"
    """``"left"`` (``+y``), ``"right"`` (``-y``) or ``"random"``: which side of the cube the plate is drawn on.

    ``"random"`` by default because that is the task as asked for — *one plate on the left or right by random* — and
    because a fixed side is a strictly easier task: the arm's carry then never has to cross its own workspace. The side
    is drawn per episode, is what the observed camera's ``side_command`` term carries, and is what the
    plate's position follows from (:func:`tasks.cube_plate.reset.sample_layout`).
    """
    cube_reset_xy_noise: float = 0.020
    """Uniform half-range of the cube's ``xy`` reset noise about the centre of the table [m]."""
    plate_reset_xy_noise: float = 0.020
    """Uniform half-range of the plate's ``xy`` reset noise about its nominal offset [m]."""
    plate_offset_y: float = PLATE_OFFSET_Y
    """Nominal distance from the cube's centre to the plate's centre [m]."""
    min_plate_offset_y: float = 0.120
    """Smallest distance the plate may be drawn at [m], so that noise cannot put the plate under the cube.

    The plate's radius (5.94 cm at the shipped size) plus the cube's half diagonal plus a centimetre of air: **12 cm**
    keeps the two objects from starting in contact whatever the draw does. The shipped offset is 17 cm with ±2 cm of
    noise, so the clamp never binds in practice — it is the bound that makes "never" true rather than likely. It tracks
    :data:`tasks.cube_plate.assets.PLATE_RADIUS`, which is the term that moves when the plate is resized.
    """

    # ---- contact ----------------------------------------------------------------------------------------
    contact_ke: float = 250_000.0
    """Contact stiffness for this family's objects and the table [N/m]; see
    :attr:`~tasks.cfg.ManipulationTaskCfg.contact_ke`.

    **100x** Newton's 2500 N/m default, which is the measured fix for the plate's own set-down (``docs/envs/README.md``):
    the cube's static sag drops from 0.85 mm to 0.009 mm and the *ejections* go away -- at the shipped contact a placed
    cube was measured 9.2 mm inside the plate, the plate 2.6 mm into the table, and the pair thrown apart (the plate
    7 mm to 74 m, the cube 332 mm up); at this one a failed placement has moved the plate a few millimetres and nothing
    is thrown. What is left is the task's own 17 mm tolerance, and at the shipped 166.7 us solver step it shows: **4 of
    6** attempts latch, against **14 of 16** at 55.6 us, which is measured and not shipped (budget;
    ``sim.config.PHYSICS_PRESETS``). The cup family keeps Newton's default, because every grasp measurement in
    ``docs/sensors_and_calibration.md`` was taken against it.
    """
    contact_kd: float = 320.0
    """Contact damping for this family's objects and the table [N s/m]; see
    :attr:`~tasks.cfg.ManipulationTaskCfg.contact_kd`.

    320 is the value that keeps the two pairs near critical at :attr:`contact_ke` (``kd / (2 sqrt(ke m))`` is 0.96 at
    the cube-plate reduced mass of 0.109 kg and 0.69 at the plate-table 0.215 kg), which is what stops the stiffer
    spring from ringing.
    """

    # ---- placement --------------------------------------------------------------------------------------
    goal_gap: float = 0.0
    """Lateral offset of the goal from the plate's axis [m]: **zero**, because the goal *is* the plate's centre.

    The cup family's goal is a point ``goal_gap`` beside its reference object; this task's is the reference object's own
    axis. The field is kept rather than removed because it is what makes the two tasks' goal points one expression —
    see :func:`tasks.cube_plate.success.plate_goal_position`.
    """
    place_z_offset: float = plate_assets.place_z_offset()
    """How far above the plate's **origin** the cube's origin belongs once it is on the plate [m]: **19 mm**.

    The plate is 8 mm thick and centred on its origin, and the cube is centred on its own, so the point the cube's origin
    belongs at is ``8 + 15 - 4``. ``control.scripted`` reads this field to build its place waypoints — for the cup family
    it is 0, because that task puts its object at the reference object's own height on the table — and the environment
    writes the same point into the goal the policy is handed.
    """
    success_height_margin: float = 0.004
    """How far the cube's bottom may sit from the plate's top surface and still count as on the plate [m].

    **Smaller than the plate's own thickness**, or a cube left on the table beside the plate would count as placed: the
    two states differ in the object's height by exactly that thickness (8 mm) and in nothing else that this task
    measures. See :mod:`tasks.cube_plate.success`.
    """
    success_upright_threshold: float = 0.95
    success_gripper_open_ratio: float = 0.90
    success_max_object_speed: float = 0.05

    # ---- grasp ------------------------------------------------------------------------------------------
    grasp_z_offset: float | None = None
    """Height of the tool point above the cube's **origin** at the grasp [m]; ``None`` derives it.

    Resolved to :data:`hardware.robots.franka.FRANKA_PAD_FACE_MID` = **44.95 mm**, which is the rule "the pads' face is
    centred on the object": that constant is the midpoint of the pads' flat inner face below the tool point, so a tool
    at that height over the cube's origin puts the face's centre on the cube's own middle.

    **It replaces a rule about the face's lower edge, and the cube's size is what retired it.** The old rule cleared the
    cube's centre of mass with the face's *lower edge* (top + 23.73 mm = 53.73 mm), which put the pads on the object's
    upper half; on a 60 mm cube that is a grip high above the mass, and on the 30 mm cube this family grasps it is not a
    grip at all — the face would span **-17.5 to +0.06 mm** about the cube's origin, so its lower 2.5 mm would be inside
    the table and only 15.06 mm of it would touch the cube's lower half. A centred grasp is the only one of the two
    readings that a short object admits, and it is the one the die and the bar always took
    (:data:`tasks.kit.DIE_GRASP_CLEARANCE` is the same rule). Measured on the 60 mm cube, the face-above-the-mass rule
    held the object by its upper edges and it rotated out of the grip; the centred rule puts the squeeze on the two
    faces either side of the mass, so the grip produces no net torque about it.
    """
    grasp_approach: str = "top"
    """How the hand is brought to the cube: ``"top"`` descends onto it, ``"side"`` comes in horizontally.

    ``"top"``, because a cube can be grasped top-down: its faces are vertical and flat, there is no lip for the palm to
    land in, and the pads' face straddles the object's mass. This is the approach the cup family's cube takes too; the
    ``"side"`` alternative exists for the grasping-height experiments (`tools/diag_grasp.py`), not because this task
    needs it.
    """
    grasp_ready_joint_pos: dict[str, float] | None = None
    """Joint pose the arm starts from, and the pose the IK's posture term pulls back towards; ``None`` derives it.

    It picks which IK branch exists rather than being a starting convenience, so it follows the approach: the shipped
    reach-down pose for a top grasp, ``FRANKA_SIDE_READY_JOINT_POS`` for a side one.
    """
    side_grasp_height: float | None = None
    """Height above the cube's origin at which a **side** approach closes [m]; ``None`` derives it.

    Resolved to :func:`tasks.kit.cube_side_grasp_height` — the cube's centre of mass raised to whatever keeps the palm's
    lowest vertex clear of the table, i.e. **7 mm**. Unused by the shipped approach, and derived anyway so that a config
    that switches to ``"side"`` cannot pick up a stale number.
    """

    # ---- mdp groups -------------------------------------------------------------------------------------
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    # ---- scene ------------------------------------------------------------------------------------------
    scene: CubePlateSceneCfg = CubePlateSceneCfg(
        # One environment, because that is what a *task* config describes; the width is the instance's (`sim.config`).
        num_envs=1,
        env_spacing=2.5,
        replicate_physics=True,
        clone_in_fabric=False,
    )
    """The scene: the kit's robot, table, light and sensors, plus the cube and the plate."""

    appearance: AppearanceCfg = AppearanceCfg(
        paint=paint_entries(TABLE_BODY, "Cube", "Plate"), texture=texture_entries(VASE_BODY)
    )
    """The rig, the paint and the map this task's scene is drawn with (``docs/envs/appearance.md``).

    The table is the kit's, so it is declared where the kit's scene is; the cube and the plate are this family's, and
    their expressions are the names :func:`tasks.cube_plate.assets.build_objects` spawns them as. Inert as declared: the
    rig is off and every paint range is zero, so a run that does not name this block is drawn exactly as before.
    """

    def __post_init__(self) -> None:
        """Derives the cube's grasp geometry, and writes the grip width into every term measured against it."""
        super().__post_init__()

        if self.placement_side not in ("left", "right", "random"):
            raise ValueError(f"placement_side must be left, right or random, got {self.placement_side!r}")
        if self.grasp_approach not in ("top", "side"):
            # A literal rather than the controller's `GRASP_APPROACHES`: the task layer does not import the controller
            # layer, and the controller raises on an unknown approach anyway.
            raise ValueError(f"grasp_approach must be 'top' or 'side', got {self.grasp_approach!r}")

        if self.grasp_z_offset is None:
            self.grasp_z_offset = FRANKA_PAD_FACE_MID
        if self.grasp_ready_joint_pos is None:
            # The starting pose picks the IK branch, so it belongs to the approach rather than to the robot.
            self.grasp_ready_joint_pos = dict(
                robot_profile(self.robot).ready_pose(self.grasp_approach)
            )
        if self.side_grasp_height is None:
            self.side_grasp_height = cube_side_grasp_height(CUBE_SIZE)

        # The grip width follows from the *object*, and this task's object is 20 mm of box. Rebinding the `params` dicts
        # rather than mutating them: they are class-level defaults, so an in-place edit would leak into every other
        # instance of this config.
        width = cube_grasp_width(CUBE_SIZE, press=CUBE_GRASP_PRESS)
        # **And from whatever is inside the jaws**, which is a run's gel pads when it declares any: a jaw commanded to
        # `width` puts its pad's contact face `standoff` nearer the axis, so the endpoint that presses the cube by the
        # same amount is `width + standoff` (`pad_standoff`). The *base* is published so that a sheet a caller installs
        # after this runs — every collection run's — is still honoured: `bind_grasp_width` composes the two at build time.
        self.grasp_width_base = width
        width += pad_standoff(self.sensors.pads())
        if self.grasp_closing_axis == "auto":
            self.grasp_closing_axis = "object" if (self.sensors.pads() and self.grasp_approach == "top") else "free"
        self.gripper_closed_q = width
        self.grasp_press = CUBE_GRASP_PRESS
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
            "height_margin": self.success_height_margin,
        }


@configclass
class CubePlatePlayCfg(CubePlateCfg):
    """Deterministic evaluation variant: no reset noise, the plate on one side, the same horizon.

    The horizon is the task's own (22 s) rather than a shorter one of its own: an evaluation variant whose horizon
    truncated the reference solution would report the horizon instead of the controller, which is exactly what the cup
    family's old 12 s play variant did (0 of 64 against 63 of 64).
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        self.cube_reset_xy_noise = 0.0
        self.plate_reset_xy_noise = 0.0
        self.placement_side = "left"
        self.meta = TaskMetaCfg(
            task_id="OSL-CubePlate-Franka-Warp-Play-v0",
            version=self.meta.version,
            workflow="manager",
            description="Deterministic evaluation variant of the cube-in-plate task.",
            tags=("manipulation", "cube_plate", "franka", "play"),
            requires=("newton.mjwarp", "env.warp.manager"),
        )
