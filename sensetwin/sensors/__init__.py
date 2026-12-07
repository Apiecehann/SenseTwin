"""Sensors: what a task may observe, as entries that name a kind.

Module 04's second half. `robots/` and `kinematics.py` are what a task *commands*; this is what it can *observe* about
the robot beyond its own joint state.

**A sensor is an entry in the task config's `sensors:` block, and its kind is a name** (`docs/envs/README.md`). This
package is the two halves of that: :mod:`sensetwin.sensors.kinds` is what an entry *is* — its name, its kind, its role and
the fields its kind declares — and the kind modules implement the kinds this framework registers, the camera
(:mod:`sensetwin.sensors.camera`) and the contact sensor (:mod:`sensetwin.sensors.contact`). **The tier carries no camera
of its own**: the two mounts this project ships are measured, and they are data in the sheet that states them
(`docs/sensors_and_calibration.md`), so a camera is a task's statement rather than a calibration it inherits.

The contact sensor reports the net force on each body an entry names — the jaws, and the palm as a second entry. The
frame transformer is still not written, so an end-effector pose comes from a body index rather than from a named frame.
Nothing is stubbed: a placeholder is indistinguishable from a working one at the call site, which is exactly the confusion
this module is supposed to prevent.

**The tactile tier is beside this surface rather than on it** (`docs/sensors_and_calibration.md`): `sensetwin.sensors.pad` is the gel
pad asset, `sensetwin.sensors.gel` puts one into a Newton model, `sensetwin.sensors.vbts` casts the rays that draw it, and
`sensetwin.sensors.tactile` is the `kind: tactile` row a sheet declares one with. They are reached by module path because
they import `torch`, `warp` and `newton` at module scope, and this package's own surface is the light one — the same
reason `deps` resolves a renderer lazily (`docs/installation.md`).
"""

from importlib import import_module
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "CAMERA_KIND": ("sensetwin.sensors.vision.camera", "CAMERA_KIND"),
    "CameraKind": ("sensetwin.sensors.vision.camera", "CameraKind"),
    "CameraMount": ("sensetwin.sensors.vision.camera", "CameraMount"),
    "CameraPose": ("sensetwin.sensors.vision.camera", "CameraPose"),
    "camera_mounts": ("sensetwin.sensors.vision.camera", "camera_mounts"),
    "CONTACT_KIND": ("sensetwin.sensors.tactile.contact", "CONTACT_KIND"),
    "FINGER_BODIES": ("sensetwin.sensors.tactile.contact", "FINGER_BODIES"),
    "FINGER_BODY_EXPR": ("sensetwin.sensors.tactile.contact", "FINGER_BODY_EXPR"),
    "FINGER_COUNT": ("sensetwin.sensors.tactile.contact", "FINGER_COUNT"),
    "HAND_BODY_EXPR": ("sensetwin.sensors.tactile.contact", "HAND_BODY_EXPR"),
    "HAND_COUNT": ("sensetwin.sensors.tactile.contact", "HAND_COUNT"),
    "ContactKind": ("sensetwin.sensors.tactile.contact", "ContactKind"),
    "body_contact_cfg": ("sensetwin.sensors.tactile.contact", "body_contact_cfg"),
    "finger_contact_cfg": ("sensetwin.sensors.tactile.contact", "finger_contact_cfg"),
    "hand_contact_cfg": ("sensetwin.sensors.tactile.contact", "hand_contact_cfg"),
    "ROLES": ("sensetwin.sensors.kinds", "ROLES"),
    "ROLE_OBSERVE": ("sensetwin.sensors.kinds", "ROLE_OBSERVE"),
    "ROLE_RECORD": ("sensetwin.sensors.kinds", "ROLE_RECORD"),
    "SensorCfg": ("sensetwin.sensors.kinds", "SensorCfg"),
    "SensorKind": ("sensetwin.sensors.kinds", "SensorKind"),
    "kind_names": ("sensetwin.sensors.kinds", "kind_names"),
    "sensor_kind": ("sensetwin.sensors.kinds", "sensor_kind"),
    "PROJECTION_MODES": ("sensetwin.sensors.vision.lens", "PROJECTION_MODES"),
    "Distortion": ("sensetwin.sensors.vision.lens", "Distortion"),
    "LensModel": ("sensetwin.sensors.vision.lens", "LensModel"),
    "ViewRoleCfg": ("sensetwin.sensors.views", "ViewRoleCfg"),
    "ViewsCfg": ("sensetwin.sensors.views", "ViewsCfg"),
    "ViewsConfigFile": ("sensetwin.sensors.views", "ViewsConfigFile"),
    "read_views_config": ("sensetwin.sensors.views", "read_views_config"),
}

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


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
