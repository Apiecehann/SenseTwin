"""User-facing task configuration.

Two rules, taken from the Module 01 design:

* everything is a ``@configclass``, so the preset system, ``to_dict`` / ``replace`` / ``validate`` and the run-dir
  config dump all work — **except the entries of a list of blocks**, which are plain frozen dataclasses: a block a file
  writes entry by entry states only the fields it means to, and the settings mechanism reads a *dataclass field's* own
  default to know which those are (a ``@configclass`` field carries none). :class:`sensetwin.sensors.kinds.SensorCfg` is
  one;
* the config holds **scalars and nested config classes only**. The immutable, hashable spec objects in
  :mod:`tasks.spec` are *derived* from the config by the task class, which keeps the config dumpable and keeps
  the spec independent of any simulator.

The warp-first environments reuse the **stable** environment config classes (``ManagerBasedRLEnvCfg`` /
``DirectRLEnvCfg``), so a task config mixes the task fields in rather than replacing them.

The classes themselves live beside this file, one subject each, and every one of them is re-exported here so that
``from tasks.cfg import X`` and ``tasks.cfg.X`` are unchanged: :mod:`tasks.cfg_meta` holds the task's identity, its
episode contract, what it needs from the simulation and the two workflow-agnostic bases; :mod:`tasks.cfg_sensors` the
sensor block a run declares and the lens a camera prim can state; :mod:`tasks.cfg_cameras` the observation group an
observed view's frames enter; :mod:`tasks.cfg_manipulation_shared` the manipulation half's vocabulary, its action and
event blocks and the ``__post_init__`` they share; and :mod:`tasks.cfg_manipulation` the manipulation task config.
"""

from __future__ import annotations

from sensetwin.sensors.kinds import SensorCfg, SensorKind
from sensetwin.envs.appearance import AppearanceCfg
from sensetwin.envs.cfg_cameras import CAMERA_GROUP, CameraObsCfg
from sensetwin.envs.cfg_manipulation import ManipulationTaskCfg
from sensetwin.envs.cfg_manipulation_shared import ARM_JOINTS, CONTACT_FREQUENCY, CONTACT_SENSOR, CONTROL_HZ, GRIPPER_JOINTS, GRIPPER_OPEN_Q, HAND_CONTACT_SENSOR, ActionsCfg, EventCfg, _MDP
from sensetwin.envs.cfg_meta import EpisodeCfg, ManagerTaskCfg, PhysicsRequirementCfg, TaskCfg, TaskMetaCfg
from sensetwin.envs.cfg_sensors import SensorsCfg, _ideal_pinhole

__all__ = [
    "ARM_JOINTS",
    "ActionsCfg",
    "AppearanceCfg",
    "CAMERA_GROUP",
    "CONTACT_FREQUENCY",
    "CONTACT_SENSOR",
    "CONTROL_HZ",
    "CameraObsCfg",
    "EpisodeCfg",
    "EventCfg",
    "GRIPPER_JOINTS",
    "GRIPPER_OPEN_Q",
    "HAND_CONTACT_SENSOR",
    "ManagerTaskCfg",
    "ManipulationTaskCfg",
    "PhysicsRequirementCfg",
    "SensorCfg",
    "SensorKind",
    "SensorsCfg",
    "TaskCfg",
    "TaskMetaCfg",
]
