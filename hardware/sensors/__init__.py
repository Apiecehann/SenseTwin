"""Sensors: what a task may observe, as entries that name a kind.

Module 04's second half. `robots/` and `kinematics.py` are what a task *commands*; this is what it can *observe* about
the robot beyond its own joint state.

**A sensor is an entry in the task config's `sensors:` block, and its kind is a name** (`docs/02-tasks` §13). This
package is the two halves of that: :mod:`hardware.sensors.kinds` is what an entry *is* — its name, its kind, its role and
the fields its kind declares — and the kind modules implement the kinds this framework registers, the camera
(:mod:`hardware.sensors.camera`) and the contact sensor (:mod:`hardware.sensors.contact`). **The tier carries no camera
of its own**: the two mounts this project ships are measured, and they are data in the sheet that states them
(`docs/04-hardware` §13.1), so a camera is a task's statement rather than a calibration it inherits.

The contact sensor reports the net force on each body an entry names — the jaws, and the palm as a second entry. The
frame transformer is still not written, so an end-effector pose comes from a body index rather than from a named frame.
Nothing is stubbed: a placeholder is indistinguishable from a working one at the call site, which is exactly the confusion
this module is supposed to prevent.

**The tactile tier is beside this surface rather than on it** (`docs/04-hardware` §14): `hardware.sensors.pad` is the gel
pad asset, `hardware.sensors.gel` puts one into a Newton model, `hardware.sensors.vbts` casts the rays that draw it, and
`hardware.sensors.tactile` is the `kind: tactile` row a sheet declares one with. They are reached by module path because
they import `torch`, `warp` and `newton` at module scope, and this package's own surface is the light one — the same
reason `deps` resolves a renderer lazily (`docs/01-dependencies` §1).
"""

from hardware.sensors.camera import (
    CAMERA_KIND,
    CameraKind,
    CameraMount,
    CameraPose,
    camera_mounts,
)
from hardware.sensors.contact import (
    CONTACT_KIND,
    FINGER_BODIES,
    FINGER_BODY_EXPR,
    FINGER_COUNT,
    HAND_BODY_EXPR,
    HAND_COUNT,
    ContactKind,
    body_contact_cfg,
    finger_contact_cfg,
    hand_contact_cfg,
)
from hardware.sensors.kinds import (
    ROLES,
    ROLE_OBSERVE,
    ROLE_RECORD,
    SensorCfg,
    SensorKind,
    kind_names,
    sensor_kind,
)
from hardware.sensors.lens import PROJECTION_MODES, Distortion, LensModel
from hardware.sensors.views import (
    ViewRoleCfg,
    ViewsCfg,
    ViewsConfigFile,
    read_views_config,
)

__all__ = [
    "CAMERA_KIND",
    "CONTACT_KIND",
    "FINGER_BODIES",
    "FINGER_BODY_EXPR",
    "FINGER_COUNT",
    "HAND_BODY_EXPR",
    "HAND_COUNT",
    "PROJECTION_MODES",
    "ROLES",
    "ROLE_OBSERVE",
    "ROLE_RECORD",
    "CameraKind",
    "CameraMount",
    "CameraPose",
    "ContactKind",
    "Distortion",
    "LensModel",
    "SensorCfg",
    "SensorKind",
    "ViewRoleCfg",
    "ViewsCfg",
    "ViewsConfigFile",
    "body_contact_cfg",
    "camera_mounts",
    "finger_contact_cfg",
    "hand_contact_cfg",
    "kind_names",
    "read_views_config",
    "sensor_kind",
]
