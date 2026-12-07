"""What a run states about its cameras and about the look of its scene, as plain manifest data.

A spec is the pure half of a task, so it reads a config's plain fields by name: :func:`stated_mount` folds a run-wide
camera statement together with one entry's own, and :func:`stated_appearance` the same for the light rig, the paint and
the sky. The ``STATED_*`` tuples are the field names they read and :data:`CAMERA_METADATA_KEYS` the metadata keys a
hash's camera half leaves out. :mod:`tasks.spec` is the face of this split and re-exports every name here.
"""

from __future__ import annotations

from typing import Any


STATED_MOUNT_FIELDS: tuple[str, ...] = (
    "renderer",
    "bind",
    "frame",
    "projection",
    "fov_deg",
    "width",
    "height",
    "radial",
    "tangential",
    "polynomial",
    "angular_limit_deg",
    "clipping_range",
    "eye",
    "lookat",
    "up",
)
"""What a run states about one camera [-], in :class:`sensetwin.sensors.kinds.SensorCfg`'s own field names.

``renderer`` comes first because it decides how every other field of this camera is *read*: the same mount drawn by the
tracer and by an RTX backend is two pictures, one with a depth plane and one without, so a dataset keyed off this
manifest has to be able to tell them apart the way it tells a fisheye from a pinhole (`docs/sensors_and_calibration.md`). Then the
two that say what carries the camera and whose axes it is stated in, then the lens — the projection, the angle, the grid
it is sampled on, the distortion, the angular limit and the near/far planes — and then the three that say where the
camera is: ``eye``, ``lookat`` and ``up``. Every half is a *statement about the camera a dataset was drawn with*, so all
of them are in the manifest under ``camera_mounts`` and none is in the geometry half of the hash
(`docs/sensors_and_calibration.md`, `docs/learning/recording/README.md`). **``bind`` is in here for the same reason ``eye`` is**: two runs whose
cameras stand at the same numbers but are bolted to different frames are two cameras — one rides the hand and one does
not — and a manifest that recorded only the numbers would call them the same dataset. ``clipping_range`` is in here
because a near plane is not a detail of the mount's arithmetic: it decides which pixels exist, and a camera inside the
palm and one in the open air at the same eye are two different pictures.
"""

CAMERA_METADATA_KEYS: tuple[str, ...] = ("camera_views", "camera_mounts")
"""The metadata a task states about its cameras [-], which the camera half of a spec hash excludes.

Named here rather than at the one call site because these are the *keys* a task writes them under
(`tasks.move_cup.task`), and a second spelling of them in the hashing code would be a copy that stops matching the day
one of the two changes. ``camera_mounts`` is every per-view statement about a camera — its lens *and* where it stands
(:func:`stated_mount`) — because a dataset keyed off this manifest has to be able to tell a camera that was moved from
one that was not, the same way it tells a 200-degree fisheye from a pinhole. The camera half is exactly the part of a
scene a two-step collect is allowed to vary, so it is the part the second hash leaves out (`TaskSpec.geometry_hash`).
"""


def stated_mount(sensors: Any, name: str) -> dict[str, Any]:
    """Returns what a config's sensor block states about one camera — its backend, its lens and where it is — as data.

    The run-wide statement is folded in first and the entry's own over it, field by field — the same precedence
    :func:`sensetwin.sensors.camera.camera_mounts` resolves for the lens and :meth:`tasks.cfg.SensorsCfg.backend_of` for
    the backend — so that two runs which state the same thing differently (one run-wide, one in the entry) have the same
    *effective* statement here even though their configs differ. Every other field is the entry's own, and **since an
    entry states its whole mount there is nothing left unstated**: the manifest carries the backend, the frame, the
    placement, the lens and the near plane, because a reader of a dataset has to be able to rebuild the camera that drew
    it without the sheet that configured it (`tools/track_from_recording.py` does exactly that).

    **The placement fields are in here beside the lens fields and are read the same way**, because they are the same kind
    of statement — what the camera a dataset was drawn with *is* — and a manifest that recorded the lens of a camera and
    not where it stood would describe a different camera. There is no run-wide placement to fold in: the only scope a
    placement has is the entry's own (`docs/sensors_and_calibration.md`).

    This is deliberately the *statement* and not the lens it resolves to: a task's spec is the pure half of the task (no
    simulator, no camera tier), and the resolved lens — focal length in pixels, field of view, distortion — is what the
    recording writes beside the frames it was drawn with.

    Args:
        sensors: The task config's :class:`tasks.cfg.SensorsCfg`.
        name: The camera's own name, which must be one the config declares.

    Returns:
        Field name to value, with the sequence-valued fields as lists.
    """
    entry = next(
        (found for found in (getattr(sensors, "entries", ()) or ()) if str(getattr(found, "name", "")) == str(name)),
        None,
    )
    stated: dict[str, Any] = {}
    for field in STATED_MOUNT_FIELDS:
        value = getattr(entry, field, None)
        if (value is None or value == "") and field in ("renderer", "projection", "fov_deg"):
            value = getattr(sensors, field, None)
        if isinstance(value, tuple):
            value = list(value)
        if field in ("bind", "frame") and not str(value or "").strip():
            # An entry that states no frame names no bind either, and the manifest says "nothing" the way every other
            # unstated field does — `None`, which the hash's canonical form drops. Otherwise a run that left the frame
            # alone would carry `"bind": ""` and read as one that stated something.
            value = None
        stated[field] = value
    return stated


STATED_LIGHT_FIELDS: tuple[str, ...] = ("kind", "direction", "position")
"""What a run can state about one light, in :class:`tasks.appearance.LightCfg`'s own field names [-].

The field names are this module's copy of another module's vocabulary, which ``stated_mount`` does as well: a spec is the
pure half of a task, so it reads a config's plain fields by name rather than importing the config class.
"""

STATED_LIGHT_DRAW_FIELDS: tuple[str, ...] = ("position", "direction_deg", "aim", "chance")
"""What a run can state about one light's per-episode draw [-]; see :data:`STATED_LIGHT_FIELDS`."""

STATED_PAINT_FIELDS: tuple[str, ...] = ("hue_deg", "saturation", "value")
"""What a run can state about one body's paint draw [-]; see :data:`STATED_LIGHT_FIELDS`."""

STATED_TEXTURE_FIELDS: tuple[str, ...] = ("pattern", "chance", "repeat", "repeat_jitter", "size", "squares")
"""What a run can state about one body's map draw [-]; see :data:`STATED_LIGHT_FIELDS`."""


def stated_appearance(appearance: Any) -> dict[str, Any]:
    """Returns what a config states about the look of its scene, as plain JSON-able data.

    The same statement :func:`stated_mount` makes about a camera, one subject over: **a collection whose lighting moves
    and whose objects are repainted between episodes is not the same dataset as one drawn under a fixed light**, and the
    manifest is what lets a reader tell them apart a year later — ``docs/learning/policies/README.md`` is what it cost when the plant
    was missing from it.

    It is the *statement* and not the draw: the draw is a function of each trial's seed (``docs/envs/appearance.md``) and the
    frames are the record of it, so what a dataset can carry is what the run asked for. A config that states nothing
    reports the shipped inert appearance rather than nothing at all, because "the appearance does not vary" is a
    statement too — the one every collection taken before this existed makes.

    Args:
        appearance: The task config's :class:`tasks.appearance.AppearanceCfg`.

    Returns:
        The rig, its draw ranges and the paint entries, with the sequence-valued fields as lists. Empty for a config
        that carries no appearance at all.
    """
    lighting = getattr(appearance, "lighting", None)
    if lighting is None:
        return {}
    lights: dict[str, Any] = {}
    for name, light in getattr(lighting, "lights", {}).items():
        draw = getattr(light, "draw", None)
        entry = {field: _plain(getattr(light, field, None)) for field in STATED_LIGHT_FIELDS}
        entry["draw"] = {field: _plain(getattr(draw, field, None)) for field in STATED_LIGHT_DRAW_FIELDS}
        lights[str(name)] = entry
    return {
        "enabled": bool(getattr(lighting, "enabled", False)),
        "mode": getattr(lighting, "mode", None),
        "aim_point": _plain(getattr(lighting, "aim_point", None)),
        "lights": lights,
        "paint": {
            str(body): {field: _plain(getattr(entry, field, None)) for field in STATED_PAINT_FIELDS}
            for body, entry in getattr(appearance, "paint", {}).items()
        },
        "texture": {
            str(body): {field: _plain(getattr(entry, field, None)) for field in STATED_TEXTURE_FIELDS}
            for body, entry in getattr(appearance, "texture", {}).items()
        },
        "sky": _stated_sky(getattr(appearance, "sky", None)),
    }


def _stated_sky(sky: Any) -> dict[str, Any] | None:
    """Returns what a config states about its scene's sky, or ``None`` for a scene with none.

    In the manifest for the reason the rest of the appearance is: a collection whose background is an environment map is
    not the same dataset as one drawn against a void, and it is a *real* environment map only in this stack (the tracer
    has no background of its own), so the path is part of what the dataset was. The radius and the segment count are in
    it too: they place the ball and set its mesh, which is what the frames were drawn with.
    """
    if sky is None:
        return None
    return {
        "image": str(sky.image) if sky.image is not None else None,
        "radius": float(sky.radius),
        "segments": int(sky.segments),
    }


def _plain(value: Any) -> Any:
    """Returns a config field as plain JSON-able data: a tuple as a list, anything else as it is."""
    return list(value) if isinstance(value, tuple) else value
