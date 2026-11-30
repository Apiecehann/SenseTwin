"""``OSL-MoveCup-Franka-Warp-v0`` — a Franka picks one cup and puts it beside another one.

Semantics are ported from the scripted ViTaForge reference task (``envs/move_cup.py``): three cups sit on a table; the
*target* cup must be moved to the *left* (``+y``) or *right* (``-y``) of the *reference* cup, resting on the table,
upright and released. What changes is everything about how it runs:

===================================  =========================================  ==========================================
                                      ViTaForge reference                         this task
===================================  =========================================  ==========================================
physics                               PhysX (+ IPC for tactile)                  Newton, MJWarp solver
environment                           ``DirectRLEnv``, stable torch path         ``ManagerBasedRLEnvWarp``, CUDA-graph captured
episodes                              1 env, scripted state machine              vectorised, controller-driven
task attributes                       Python attributes per episode              ``int32`` device arrays per environment
reset sampling                        numpy rejection sampling in Python         the same sampling, written to a collection
success                               Python method over numpy poses             warp kernel + hold latch, mirrored by a pure predicate
actions                               ``qpos`` / ``ee`` helpers                  ``JointPositionAction`` + binary gripper
cameras                               head + wrist RGB-D (PhysX RTX)             wrist + scene mounts, Newton's Warp ray tracer
===================================  =========================================  ==========================================

The classes themselves live beside this file, one subject each, and every one of them is re-exported here so that
``from tasks.move_cup.cfg import X`` and ``tasks.move_cup.cfg.X`` are unchanged: :mod:`tasks.move_cup.cfg_grasp` holds
the grip's geometry — the radius a pad closes around, the press it stops at and the width derived from them;
:mod:`tasks.move_cup.cfg_mdp` the observation, reward and termination groups; and :mod:`tasks.move_cup.cfg_task` the
task config and its two variants.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from deps import (
    EventTermCfg as EventTerm,
    HydroelasticSDFCfg,
    JointPositionActionCfg,
    MJWarpSolverCfg,
    NewtonCfg,
    NewtonCollisionPipelineCfg,
    NewtonShapeCfg,
    ObservationGroupCfg as ObsGroup,
    ObservationTermCfg as ObsTerm,
    RewardTermCfg as RewTerm,
    SceneEntityCfg,
    SimulationCfg,
    TerminationTermCfg as DoneTerm,
    configclass,
    warp_mdp,
)
from deps.newton_contact import (
    CONTACT_CONDIM,
    CONTACT_MU_ROLLING,
    CONTACT_MU_TORSIONAL,
    HYDROELASTIC_KH,
    HYDROELASTIC_MAX_RESOLUTION,
)
from hardware.robots.franka import (
    FRANKA_ARM_JOINT_EXPR,
    FRANKA_GRASP_READY_JOINT_POS,
    FRANKA_GRIPPER_JOINT_EXPR,
    FRANKA_GRIPPER_OPEN_Q,
    FRANKA_SIDE_READY_JOINT_POS,
)
from runtime.cfg import InstanceCfg
from tasks.appearance import AppearanceCfg, paint_entries, texture_entries
from tasks.cfg import (
    ARM_JOINTS,
    CONTACT_FREQUENCY,
    CONTROL_HZ,
    GRIPPER_JOINTS,
    GRIPPER_OPEN_Q,
    ActionsCfg,
    CameraObsCfg,
    EpisodeCfg,
    EventCfg,
    ManipulationTaskCfg,
    PhysicsRequirementCfg,
    TaskMetaCfg,
)
from tasks.mdp import observations as obs_mdp
from tasks.mdp import rewards as rew_mdp
from tasks.mdp import terminations as term_mdp
from tasks.mdp.actions import GripperWidthActionCfg
from tasks.kit import (
    BAR_GRASP_CLEARANCE,
    CUBE_GRASP_CLEARANCE,
    DIE_GRASP_CLEARANCE,
    GRASP_INTERFERENCE_SOLID,
    ROD_GRASP_CLEARANCE,
    TABLE_BODY,
    VASE_BODY,
    cube_contact_height,
    cube_contact_radius,
    cube_grasp_interference,
)
from tasks.move_cup.assets import (
    BOX_MODES,
    CUP_COLORS,
    CUP_RADIUS,
    GRASP_INTERFERENCE,
    REFERENCE_CUP_SIDE_GRASP_HEIGHT,
    SOLID_MODES,
    TABLE_HEIGHT,
    CupSpawnMode,
    MoveCupSceneCfg,
    bind_sensors,
    build_cup_objects,
    cup_box_size,
    cup_grasp_height,
    cup_origin_to_top,
    cup_rod_size,
    cup_side_grasp_height,
)

__all__ = [
    "ActionsCfg",
    "CUBE_GRASP_CLEARANCE",
    "EventCfg",
    "GRASP_INTERFERENCE_SOLID",
    "MoveCupCfg",
    "MoveCupPlayCfg",
    "ObservationsCfg",
    "RewardsCfg",
    "TerminationsCfg",
]

from tasks.move_cup.cfg_grasp import (
    GRASP_HAND_CLEARANCE,
    GRIPPER_CLOSED_Q,
    GRIPPER_CLOSE_STEP,
    PAD_STANDOFF_AXIS,
    cup_contact_height,
    cup_contact_radius,
    cup_grasp_interference,
    cup_grasp_width,
    pad_standoff,
)
from tasks.move_cup.cfg_mdp import (
    _MDP,
    ObservationsCfg,
    PolicyObsCfg,
    PrivilegedObsCfg,
    RewardsCfg,
    TerminationsCfg,
)
from tasks.move_cup.cfg_task import MoveCupCfg, MoveCupPlayCfg, MoveCupTactileCfg
