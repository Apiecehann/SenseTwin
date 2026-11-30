"""Declarative task specification: identity, observation surface, action and success semantics.

**Pure module** — stdlib only. Nothing here imports the simulator, so a task's declared contract can be inspected,
hashed and validated *before* anything is booted (see :mod:`tasks.cfg` and the Module 01 verifier design).

The observation surface is the independent variable of an observation-scaling study, so it is modelled explicitly
rather than being inferred from a built environment: named groups, their kinds, dimensions, rates and the
capabilities they require.

**This file is the face of a split, and every name it defines is re-exported here.** The observation surface — the
group vocabulary and the one name a picture enters as — is :mod:`tasks.spec_observation`; what a run states about its
cameras and about the look of its scene is :mod:`tasks.spec_statement`; the contract classes, with the canonical
manifest of :class:`TaskSpec` and its two hashes, are :mod:`tasks.spec_task`.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Mapping

__all__ = [
    "ActionSpec",
    "CAMERA_GROUP",
    "CAMERA_METADATA_KEYS",
    "ObservationGroup",
    "ObservationKind",
    "ObservationSpec",
    "STATED_MOUNT_FIELDS",
    "STATED_LIGHT_DRAW_FIELDS",
    "STATED_LIGHT_FIELDS",
    "STATED_PAINT_FIELDS",
    "STATED_TEXTURE_FIELDS",
    "SuccessSpec",
    "TaskSpec",
    "camera_groups",
    "force_groups",
    "observation_channel_names",
    "stated_appearance",
    "stated_mount",
]

from tasks.spec_observation import (
    CAMERA_GROUP,
    ObservationKind,
    ObservationGroup,
    ObservationSpec,
    observation_channel_names,
    camera_groups,
    force_groups,
)

from tasks.spec_statement import (
    STATED_MOUNT_FIELDS,
    CAMERA_METADATA_KEYS,
    stated_mount,
    STATED_LIGHT_FIELDS,
    STATED_LIGHT_DRAW_FIELDS,
    STATED_PAINT_FIELDS,
    STATED_TEXTURE_FIELDS,
    stated_appearance,
    _stated_sky,
    _plain,
)

from tasks.spec_task import (
    _canonical,
    ActionSpec,
    SuccessSpec,
    TaskSpec,
)
