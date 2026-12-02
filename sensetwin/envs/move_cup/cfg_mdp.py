"""The MDP's groups: what a policy observes, what the task rewards, and when an episode ends.

A group is a list of terms and the manager's own config class, so it is a declaration rather than a computation.
:data:`_MDP` is the upstream warp-first module the terms come from, kept beside the groups that read it.
"""

from __future__ import annotations

from sensetwin.sim.backends import ObservationGroupCfg as ObsGroup, ObservationTermCfg as ObsTerm, RewardTermCfg as RewTerm, SceneEntityCfg, TerminationTermCfg as DoneTerm, configclass, warp_mdp
from sensetwin.envs.cfg import ARM_JOINTS, CameraObsCfg, GRIPPER_OPEN_Q
from sensetwin.envs.kit import TABLE_HEIGHT
import sensetwin.envs.mdp.observations as obs_mdp
import sensetwin.envs.mdp.rewards as rew_mdp
import sensetwin.envs.mdp.terminations as term_mdp
from sensetwin.envs.move_cup.cfg_grasp import GRIPPER_CLOSED_Q


_MDP = warp_mdp()
"""The upstream warp-first MDP module, reused for the terms it already provides."""


@configclass
class PolicyObsCfg(ObsGroup):
    """17 dimensions: what a policy on this robot can **know** — its own joints, and the command it was given.

    Nothing about the object: where the cup and the goal are is state estimation rather than observation, and it sits in
    :class:`PrivilegedObsCfg` with the other channels a controller on the robot does not have. See
    :class:`tasks.cube_plate.cfg.PolicyObsCfg` for why a group named ``policy`` is a claim about the robot.
    """

    joint_pos_rel = ObsTerm(func=_MDP.joint_pos_rel, params={"asset_cfg": SceneEntityCfg("robot", joint_names=[ARM_JOINTS])})
    joint_vel_rel = ObsTerm(func=_MDP.joint_vel_rel, params={"asset_cfg": SceneEntityCfg("robot", joint_names=[ARM_JOINTS])})
    gripper_joint_pos = ObsTerm(func=obs_mdp.gripper_joint_pos)
    side_command = ObsTerm(func=obs_mdp.side_command)
    enable_corruption: bool = False


@configclass
class PrivilegedObsCfg(ObsGroup):
    """16 dimensions: what the *simulator* knows and a controller on the robot does not.

    The object's state first — where the cup is, how it is turned, how fast it is moving, and where the goal point is —
    then what the jaws are doing: how far open they are and what they are touching.
    """

    cup_pos_in_base = ObsTerm(func=obs_mdp.object_pos_in_base)
    cup_quat_in_base = ObsTerm(func=obs_mdp.object_quat_in_base)
    cup_lin_vel = ObsTerm(func=obs_mdp.object_lin_vel)
    goal_pos_in_base = ObsTerm(func=obs_mdp.goal_pos_in_base, params={"goal_gap": 0.10})
    gripper_open_ratio = ObsTerm(
        func=obs_mdp.gripper_open_ratio,
        params={"closed_q": GRIPPER_CLOSED_Q, "open_q": GRIPPER_OPEN_Q},
    )
    gripper_contact_forces = ObsTerm(func=obs_mdp.gripper_contact_forces)
    enable_corruption: bool = False


@configclass
class ObservationsCfg:
    """Observation groups. Group names are the interface to the policy's ``obs_groups`` mapping."""

    # The group's *name* is this field's, so it is ``policy`` on purpose: it is the observation set a policy is
    # trained on, which is this study's independent variable. It is not called "controller".
    policy: PolicyObsCfg = PolicyObsCfg()
    privileged: PrivilegedObsCfg = PrivilegedObsCfg()
    camera: CameraObsCfg | None = None
    """The camera frames, when a run asked for them (:attr:`tasks.cfg.SensorsCfg.observe`), or ``None``.

    ``None`` rather than an empty group: the field is filled in by :meth:`MoveCupCfg.__post_init__` from the camera
    config, and the observation manager skips a group that is ``None`` — so a task that observes no camera has exactly
    the observation surface it had before this existed, down to ``spec_hash``.
    """


@configclass
class RewardsCfg:
    """Dense, staged shaping: reach, then lift, then place beside the reference cup.

    Success itself is not a reward term — it is a termination plus an evaluation predicate.
    """

    reach_cup = RewTerm(func=rew_mdp.reach_object_exp, weight=1.0, params={"std": 0.10})
    lift_cup = RewTerm(
        func=rew_mdp.lift_object, weight=2.0, params={"table_height": TABLE_HEIGHT, "min_height": 0.10}
    )
    cup_to_goal = RewTerm(func=rew_mdp.object_to_goal_exp, weight=3.0, params={"std": 0.10, "goal_gap": 0.10})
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
    """Episode ends on time-out, on success, or when the cup leaves the workspace."""

    time_out = DoneTerm(func=_MDP.time_out, time_out=True)
    success = DoneTerm(
        func=term_mdp.task_success,
        params={
            "closed_q": GRIPPER_CLOSED_Q,
            "open_q": GRIPPER_OPEN_Q,
            "x_tolerance": 0.030,
            "table_height_tolerance": 0.010,
            "upright_threshold": 0.95,
            "min_side_gap": 0.050,
            "gripper_open_ratio": 0.90,
            "max_speed": 0.05,
            "hold_steps": 30,
        },
    )
    cup_dropped = DoneTerm(
        func=term_mdp.object_dropped, params={"min_height": -0.05, "workspace_half_extent": 1.0}
    )
