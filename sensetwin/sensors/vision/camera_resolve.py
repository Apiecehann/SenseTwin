"""Resolving a run's camera entries into mounts.

The one place an entry becomes a :class:`~sensetwin.sensors.camera_mount.CameraMount`, and so the one place
that decides what a camera is: every field an entry leaves out is refused here by name, because this tier
carries no camera of its own for one to be inherited from (`docs/sensors_and_calibration.md`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from sensetwin.sensors.vision.camera_mount import BIND_WORLD, CAMERA_CLIPPING_RANGE, FRAME_ABSOLUTE, FRAME_RELATIVE, FRAMES, CameraMount, camera_entity_name
from sensetwin.sensors.vision.lens import Distortion, LensModel


def camera_mounts(
    entries: Sequence[Any],
    *,
    projection: str | None = None,
    fov_deg: float | None = None,
) -> tuple[CameraMount, ...]:
    """Resolves camera sensor entries to mounts, in the order they were given.

    The one place an entry becomes a mount, and so the one place that decides what a camera *is*: every entry states its
    whole mount and what it leaves out is refused by name (:func:`_mount_from_entry`), because this tier carries no
    camera of its own and there is therefore nothing to inherit and no default to inherit it from (`docs/sensors_and_calibration.md`). A name that is stated twice is refused, because a camera is drawn once, and a name that cannot be one is
    refused where it first becomes one (:func:`camera_entity_name`) — before anything is resolved from it.

    **The lens is stated run-wide and per entry, and the entry wins field by field.** ``projection`` and ``fov_deg`` are
    the tools' two run-wide flags (``tools/lens_options.py``): a ``projection`` changes the map and keeps the framing, so
    a pinhole at 73.74 degrees becomes a fisheye at 73.74 degrees; a ``fov_deg`` states the lens by the angle it is to
    cover instead, and the focal length is *solved for* it (``LensModel.from_fov``), so the two can never disagree. An
    entry that states either one, or a resolution, a distortion or an angular limit, overrides the run-wide statement
    **for that camera alone** — which is what a run with a 200-degree wrist fisheye beside a 58-degree scene pinhole
    needs.

    Args:
        entries: One entry per camera, in panel order — a :class:`sensetwin.sensors.kinds.SensorCfg`, or anything else
            with the same field names (a mapping is what a command line has). Empty means no camera at all, which is a
            state-only task and not an error.
        projection: A projection mode to draw every camera through unless its own entry states one, or ``None``.
        fov_deg: The horizontal field of view to state every camera's lens by [deg] unless its entry states one, or
            ``None``.

    Returns:
        The mounts, in ``entries`` order.

    Raises:
        ValueError: If an entry names no camera, a name is not a name, a name is stated twice, an entry does not state a
            whole mount, or the resulting lens is not one :class:`~sensetwin.sensors.lens.LensModel` accepts — a field of
            view the projection cannot represent, a distortion the mode has nowhere to put, or a resolution that is not a
            whole number of pixels. A placement that does not describe a camera is refused here as well: a vector that is
            not three numbers, an aim equal to the eye, a ``frame`` that is not one of :data:`FRAMES`, and a ``bind``
            that is not a prim path are all names for a camera nothing states.
    """
    built: list[CameraMount] = []
    for name, entry in per_view(entries).items():
        # The name first, and before anything is resolved from it: a name is a word this framework turns into a scene
        # entity and half a prim path, so one that cannot be is a mistake about the *camera* rather than about the mount
        # it states.
        camera_entity_name(name)
        # Three halves of one mount, and no second pass over any of them: `_mount_from_entry` builds the frame and the
        # lens from the entry, and a placement and a bind are the entry's own statement about where that camera stands
        # (`docs/sensors_and_calibration.md`).
        mount = _mount_from_entry(name, entry, projection=projection, fov_deg=fov_deg)
        built.append(_bound(_placed(mount, settings=entry), settings=entry))
    return tuple(built)


def per_view(entries: Any) -> dict[str, Any]:
    """Returns a run's camera entries as one mapping keyed by name, from either shape a caller may hold them [-].

    Two shapes, because two callers hold the same statement differently: a **task config** holds a sequence of entries,
    each naming itself — the only shape a file can add a *name* to, since a mapping's keys are the class's own — while a
    **caller that resolves one camera at a time** hands over a mapping keyed by name. Both are the same statement and
    this is where they become one.

    Args:
        entries: A mapping of name to entry, a sequence of entries that each name themselves, or ``None``.

    Returns:
        Sensor name to that entry, in the order the caller gave them.

    Raises:
        ValueError: If a sequence holds an entry that names no camera, or two entries that name the same one.
    """
    if entries is None:
        return {}
    if isinstance(entries, Mapping):
        return {str(name): entry for name, entry in entries.items()}
    found: dict[str, Any] = {}
    for entry in entries:
        name = str(_field(entry, "name", "") or "").strip()
        if not name:
            raise ValueError(
                "a camera entry states its own name (`name`): a list of sensors names its own, and one that named none "
                "would be a statement nobody could place"
            )
        if name in found:
            raise ValueError(f"camera {name!r} is stated twice; one camera is one entry")
        found[name] = entry
    return found


def _mount_from_entry(
    name: str,
    entry: Any,
    *,
    projection: str | None,
    fov_deg: float | None,
) -> CameraMount:
    """Returns the mount one camera entry describes, refusing whatever it leaves out.

    This tier carries no camera, so an entry has nothing to inherit: no frame, no position, no aim, no roll, no optics
    and no near plane. Every field it leaves out is named in one message, and **the alternative — a default — is what
    this refuses**: a camera that inherited "a pinhole at the reference resolution" from nothing would be a camera two
    runs could disagree about without either of them stating it, and the disagreement would be in the pixels.

    The placement is *checked* here and resolved by :func:`_placed`, from the same entry — the vectors below are
    placeholders that the entry's own ``eye``/``lookat``/``up`` overwrite, because there is nowhere else for them to come
    from and this function's job is the frame and the lens.

    Args:
        name: The camera's name, used in the message and as the mount's own name.
        entry: The entry, or ``None``.
        projection: The run-wide projection, or ``None``.
        fov_deg: The run-wide horizontal field of view [deg], or ``None``.

    Returns:
        The frame and the lens the entry states, with the placement left to :func:`_placed`.

    Raises:
        ValueError: If the entry states nothing, or does not state all of: ``bind``, ``eye``, ``lookat``, ``up``, a
            projection (its own or the run's), a field of view (its own or the run's) and a resolution. A resolution that
            is not a whole number of pixels, and an entry whose own ``name`` disagrees with the key it is held under, are
            refused here too. A lens the tier cannot draw is refused by :class:`~sensetwin.sensors.lens.LensModel` itself,
            which names the mode and the angle.
    """
    if entry is None:
        raise ValueError(
            f"camera {name!r} has no entry, so this run declares a camera with no optic and no place; state its whole "
            f"mount — `bind`, `eye`, `lookat`, `up`, `projection`, `fov_deg` and a resolution — or drop it"
        )
    mode = _field(entry, "projection", None) or projection
    angle = _field(entry, "fov_deg", None)
    angle = fov_deg if angle is None else angle
    width = _field(entry, "width", None)
    height = _field(entry, "height", None)
    bind = str(_field(entry, "bind", "") or "").strip()
    stated = {
        "bind": bind,
        "eye": _field(entry, "eye", ()),
        "lookat": _field(entry, "lookat", ()),
        "up": _field(entry, "up", ()),
        "projection": mode,
        "fov_deg": angle,
        "a resolution": (width, height) if width is not None and height is not None else None,
    }
    missing = [field for field, value in stated.items() if not value]
    if missing:
        raise ValueError(
            f"camera {name!r} states no {', '.join(missing)}; every field of a camera's mount is the sheet's to state, "
            f"because this tier carries no mount for one to be inherited from (`docs/sensors_and_calibration.md`)"
        )
    # ... and the two ways an entry can disagree with itself, both read here because this is the one place a whole entry
    # is read. The entry's own `name` and the key it is held under are two statements of one thing, and only a *mapping*
    # can make them differ: `{"wrist": {name: "scene", ...}}` would otherwise be a mount for one camera labelled another.
    stated_name = _field(entry, "name", None)
    if stated_name is not None and str(stated_name) != name:
        raise ValueError(
            f"camera {name!r} states name={stated_name!r}: an entry is keyed by the camera it is about, so the key and "
            f"the entry's own `name` have to agree"
        )
    for field, value in (("width", width), ("height", height)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"camera {name!r} states {field}={value!r}: a resolution is a whole number of pixels [px]")
    limit = _field(entry, "angular_limit_deg", None)
    near_far = tuple(float(value) for value in (_field(entry, "clipping_range", ()) or ()))
    return CameraMount(
        name=name,
        bind=None if bind == BIND_WORLD else bind,
        # Placeholders: the entry states all three and `_placed` is what turns them into the mount's own vectors, from
        # the same entry, so there is one implementation of what a placement means.
        position=(0.0, 0.0, 0.0),
        forward=(0.0, 0.0, 1.0),
        up=(0.0, 1.0, 0.0),
        lens=LensModel.from_fov(
            str(mode),
            float(angle),
            width=width,
            height=height,
            distortion=_distortion_of(entry),
            angular_limit_deg=None if limit is None else float(limit),
        ),
        # An entry that states no range gets the tier's own, which is the default and not a measurement: **the near plane
        # is a fact about the body the lens sits inside**, so the entry that sits inside the palm states 57.4 mm
        # (`docs/sensors_and_calibration.md`) and every other camera states its own or is given 5 mm.
        clipping_range=near_far if len(near_far) == 2 else CAMERA_CLIPPING_RANGE,
    )


def _field(settings: Any, name: str, default: Any) -> Any:
    """Returns one setting from a per-view lens, whether it is a config object or a plain mapping.

    Duck-typed on purpose: the tier's per-view settings are a *task config*'s field, and this module must not import
    ``tasks``. A mapping is what a command line has, an object with these attributes is what a config has, and the two
    are the same statement.
    """
    if settings is None:
        return default
    if isinstance(settings, Mapping):
        return settings.get(name, default)
    return getattr(settings, name, default)


def _distortion_of(settings: Any) -> Distortion | None:
    """Returns the distortion one view's settings state, or ``None`` when they state none.

    ``None`` and "the identity" are deliberately different answers: a mount whose lens carries a calibration keeps it
    unless this run states a distortion of its own, and a run that states coefficients gets exactly them. The three
    models are the lens' own three (:class:`~sensetwin.sensors.lens.Distortion`), and a lens that states two of them is
    refused there rather than here.
    """
    radial = tuple(float(value) for value in (_field(settings, "radial", ()) or ()))
    tangential = tuple(float(value) for value in (_field(settings, "tangential", ()) or ()))
    polynomial = tuple(float(value) for value in (_field(settings, "polynomial", ()) or ()))
    if not (radial or tangential or polynomial):
        return None
    return Distortion(
        radial=(radial + (0.0, 0.0, 0.0))[:3],
        tangential=(tangential + (0.0, 0.0))[:2],
        polynomial=polynomial,
    )


def _bound(mount: CameraMount, *, settings: Any = None) -> CameraMount:
    """Returns the mount bolted where this run states, or the mount itself when it states no bind.

    ``bind`` is the frame the camera is attached to, as a prim path **relative to the environment**, and it is the only
    thing that decides whether the camera moves: the prim is spawned under it (:func:`camera_prim_path`), so the sim
    composes the two transforms and this module keeps no pose. :data:`BIND_WORLD` — and an empty value, which is how a
    config says "the run states none" — means the environment itself, i.e. a camera fixed in the world.

    ``frame`` is :data:`FRAMES`: whose axes the placement is stated in, which is :data:`FRAME_RELATIVE` for the bind's
    own, so the camera rolls with the frame it is bolted to, and :data:`FRAME_ABSOLUTE` for the world's, so it rides the
    bind's position and keeps its own orientation — a levelled mount, written before every frame is read
    (:func:`install_level`). Stated for a world-fixed camera it changes nothing, because the world's axes are the
    world's; it is accepted rather than refused, since the two are the same statement and not a contradiction.

    Args:
        mount: The tier's mount for this view, already placed.
        settings: This view's own bind settings, or ``None``.

    Returns:
        The mount, bound to the frame and stated in the axes the run named.

    Raises:
        ValueError: If ``frame`` is not one of :data:`FRAMES`, or ``bind`` is not a prim path — both are statements
            that would otherwise be composed into a camera nobody asked for.
    """
    if settings is None:
        return mount
    stated_bind = _field(settings, "bind", None)
    stated_frame = _field(settings, "frame", None)
    bind = mount.bind
    if stated_bind is not None and str(stated_bind).strip():
        # An empty string is a config's own "not stated" (`SensorCfg.bind` declares `""`), which is why it is not a
        # bind of the environment: the two spellings of "nothing" would otherwise mean opposite things.
        bind = None if str(stated_bind).strip() == BIND_WORLD else _bind_path(str(stated_bind).strip(), mount)
    frame = mount.frame if stated_frame is None or not str(stated_frame).strip() else str(stated_frame).strip()
    if frame not in FRAMES:
        raise ValueError(
            f"camera {mount.name!r} states frame={frame!r}: a placement is stated in {list(FRAMES)} — "
            f"{FRAME_RELATIVE!r} in the axes of the frame it is bolted to, {FRAME_ABSOLUTE!r} in the world's, which "
            f"rides that frame's position and keeps its own orientation"
        )
    if bind == mount.bind and frame == mount.frame:
        return mount
    return replace(mount, bind=bind, frame=frame)


def _bind_path(bind: str, mount: CameraMount) -> str:
    """Returns a stated bind as the environment-relative prim path it has to be, or refuses it by name.

    A bind is a *path* and not a name: the camera prim is spawned under it, so what it has to be is a path from the
    environment down to the frame — ``"Table"``, ``"Robot/panda_hand"``. Refused here rather than left to the stage: a
    bind with an empty segment (``"Robot//hand"``, ``"/Table"``) is a path that means two things to two readers, and the
    sim's own error for it names a prim rather than the setting that made it.
    """
    segments = bind.split("/")
    if not all(segment.strip() for segment in segments):
        raise ValueError(
            f"camera {mount.name!r} states bind={bind!r}: a bind is the frame's prim path relative to the environment, "
            f"e.g. 'Table' or 'Robot/panda_hand', so every segment of it is a name"
        )
    return bind


def _vec3(settings: Any, name: str, mount: CameraMount) -> tuple[float, float, float]:
    """Returns one of a view's placement vectors as three numbers.

    A vector is three numbers or it is not a vector, and the refusal names the field and the view: a 2-vector would
    otherwise raise from a numpy broadcast several frames later, where nothing says which camera asked for it. Whether
    the vector is *stated* is not this function's question: every entry that reaches it states all three, because this
    tier carries no mount for a camera to inherit a placement from and :func:`_mount_from_entry` refuses one that leaves
    a field out.

    Args:
        settings: The view's own placement settings.
        name: Field name — ``eye``, ``lookat`` or ``up``.
        mount: The mount the field belongs to, for the message.

    Returns:
        Three floats.

    Raises:
        ValueError: If the field is stated as anything but a sequence of three numbers.
    """
    value = _field(settings, name, None)
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 3:
        raise ValueError(
            f"camera {mount.name!r} states {name}={value!r}: a placement vector is three numbers [m], in the frame "
            f"of the mount's own parent"
        )
    try:
        return tuple(float(component) for component in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"camera {mount.name!r} states {name}={value!r}: a placement vector is three numbers [m]") from exc


def _placed(mount: CameraMount, *, settings: Any = None) -> CameraMount:
    """Returns the mount where this run's entry states it.

    ``eye`` is the optical centre in the frame the mount's placement is stated in — the bind's frame for a relative
    mount, the world for an absolute one or a world-fixed camera (:func:`_bound`) — and it is **absolute**: it replaces
    the mount's own position rather than displacing it, because a delta would make two configs that each moved a camera
    10 mm describe two cameras whose difference is a number neither config states. ``lookat`` is a *point* in that frame,
    and the view direction is the vector from the eye to it; ``up`` is the image's up hint, orthogonalised against the
    direction exactly as the mount's own is.

    **The entry states all three, which is why this is one pass and not three.** A placement is not optional at this
    level: :func:`_mount_from_entry` has already refused an entry that leaves ``eye``, ``lookat`` or ``up`` out, so there
    is no stated aim without an eye to measure it from and nothing here falls back to the placeholder the mount was built
    with.

    **The near plane is the entry's own and a placement does not touch it.** ``clipping_range`` is where a lens starts
    seeing, which is a fact about the body it sits inside rather than about where the camera was stated, so this
    resolver moves a camera and leaves the range the entry states alone: the shipped ``wrist`` entry states 57.4 mm
    because its lens is inside the palm, and a camera somewhere else states its own or is given
    :data:`CAMERA_CLIPPING_RANGE` (``docs/sensors_and_calibration.md``).

    Args:
        mount: The tier's mount for this view.
        settings: This view's own placement settings, or ``None``.

    Returns:
        The mount, moved, aimed and rolled by the three vectors the entry states.

    Raises:
        ValueError: If a vector is not three numbers, or the aim it describes is degenerate — the point on the eye,
            which is no direction at all.
    """
    eye = _vec3(settings, "eye", mount)
    lookat = _vec3(settings, "lookat", mount)
    up = _vec3(settings, "up", mount)
    direction = np.asarray(lookat, float) - np.asarray(eye, float)
    norm = float(np.linalg.norm(direction))
    if norm < 1e-9:
        raise ValueError(
            f"camera {mount.name!r} states lookat={lookat} at its own eye={eye}: a camera aimed at the point it stands "
            f"on has no direction, and the frame would come from whichever one this happened to pick. State a point the "
            f"camera can see"
        )
    return replace(mount, position=eye, forward=tuple(float(value) for value in direction / norm), up=up)
