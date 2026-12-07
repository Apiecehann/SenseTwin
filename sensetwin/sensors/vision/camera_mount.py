"""The mount itself: where a camera sits, which way it looks, and what it is called.

A mount is a rigid transform *and* a lens, and this file is the transform half — the two dataclasses, the
frame constants, and the geometry that turns a placement into a prim's pose and prim path. The lens half is
:mod:`sensetwin.sensors.lens`; resolving a run's own entry into a mount is
:mod:`sensetwin.sensors.camera_resolve`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from sensetwin.sensors.vision.lens import LensModel


CAMERA_CLIPPING_RANGE: tuple[float, float] = (0.005, 1000.0)
"""Near and far clipping planes a camera prim is authored with by default [m].

5 mm of near plane is a *default* and not the tier's rule: where a lens may start seeing is a statement about the body
it is bolted to, and an entry that sits inside its parent's own surface states its own range (the shipped ``wrist``
entry states ``(0.0574, 1000.0)``; ``docs/sensors_and_calibration.md``). The far plane reaches past the room the scene is in; the
tracer's own ray limit (``NewtonWarpRendererCfg.max_distance``) is the real bound for the backend that does not read the
prim.

**Only a backend that reads the camera prim can act on either plane.** ``ovrtx`` does; the Warp tracer is handed a ray
grid whose origins are the optical centre and whose only limit is the far one, so a range authored here is inert for it
(:mod:`sensetwin.sensors.renderers`).
"""

BIND_WORLD: str = "world"
"""The bind that names the environment itself [-]: a camera bolted to nothing, which is a camera fixed in the world.

A word rather than an empty string because it is one of the two things a ``bind`` can be — a frame of the scene, or the
world — and a config file writes it: ``bind: world``. The scene has no entity by this name (its own are the robot, the
table and the objects), so the word costs no vocabulary that could collide with one.
"""

FRAME_RELATIVE: str = "relative"
"""The frame a placement is in when it is stated in the axes of the frame the camera is bolted to [-].

The camera rolls with its bind: a stated ``eye`` and aim are one more rigid transform composed under the bind's own. This
is what *bolted* means, and it is the default — see :data:`FRAME_ABSOLUTE` for the other reading.
"""

FRAME_ABSOLUTE: str = "absolute"
"""The frame a placement is in when it is stated in the **world's** axes [-].

The camera rides the bind's position and keeps the placement's own orientation, so a mount on a rotating body stays
level: the bind decides where the camera *is* and the statement decides which way it looks. It is not a static prim
offset — the bind's rotation enters it — so such a camera is written before every frame is read
(:func:`install_level`). Beside ``bind: world`` it is the same statement as :data:`FRAME_RELATIVE`.
"""

FRAMES: tuple[str, ...] = (FRAME_RELATIVE, FRAME_ABSOLUTE)
"""Every frame a placement may be stated in [-], in the order they are offered."""


@dataclass(frozen=True, slots=True)
class CameraPose:
    """A camera placed in the world: where it is, which way it points, and where its image's up is.

    Attributes:
        eye: The optical centre [m, world].
        lookat: A point on the optical axis, one metre along it [m, world]. The projection uses only the direction, so
            the distance is a formality; it is one metre so the two points cannot coincide.
        up: The image's up direction in the world [-]. Unit, and perpendicular to the optical axis.
    """

    eye: tuple[float, float, float]
    lookat: tuple[float, float, float]
    up: tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class CameraMount:
    """A camera mounted: the frame it is bolted to, its placement in that frame, and its lens.

    The transform is a *mount*: the position and the two directions are constant in the frame it is stated in, so the
    camera follows that frame exactly and rolls with it — that is the difference between this and a tracking shot, and it
    is why :attr:`up` is a frame direction rather than a world one (see the shipped ``wrist`` entry, ``docs/sensors_and_calibration.md``). Which frame that is, is
    :attr:`bind`; whether the placement is in that frame's axes or in the world's is :attr:`frame`. A mount whose
    :attr:`bind` is ``None`` is fixed in the **world**, which is the identity parent: its three vectors are then world
    coordinates and it does not move at all — see the shipped ``scene`` entry (``docs/sensors_and_calibration.md``).

    Attributes:
        name: What the mount is called.
        bind: The frame the camera is rigidly attached to, as a prim path **relative to the environment** — ``"Table"``,
            ``"Robot/panda_hand"`` — or ``None`` for a camera fixed in the world, whose :attr:`position`, :attr:`forward`
            and :attr:`up` are then world values. The camera prim is spawned under it (:func:`camera_prim_path`), so this
            is the whole of what "attached" means and the sim composes the two transforms.
        frame: Whose axes :attr:`position`, :attr:`forward` and :attr:`up` are stated in: :data:`FRAME_RELATIVE` for the
            bind's own axes, which rolls the camera with the body it is bolted to, or :data:`FRAME_ABSOLUTE` for the
            world's, which rides the bind's position and keeps the stated orientation. Inert for a world-fixed mount.
        position: Optical centre in the frame :attr:`frame` names [m].
        forward: Direction of the optical axis, in that frame [-]. Unit.
        up: Which way is up in the image, in that frame [-]. Unit, perpendicular to :attr:`forward`.
        lens: The optics and the pixel grid they are sampled on — the projection mode, the focal length over the sensor
            width, the principal point, the distortion. See :mod:`sensetwin.sensors.lens`.
        clipping_range: Near and far clipping planes the camera prim is authored with [m]. The near plane is where this
            lens may start seeing, and for a mount bolted inside a body's own surface that is the body's far side
            (the shipped ``wrist`` entry, ``docs/sensors_and_calibration.md``). See :data:`CAMERA_CLIPPING_RANGE` for the default, and
            :mod:`sensetwin.sensors.renderers` for which backend can act on either plane.
    """

    name: str
    bind: str | None
    position: tuple[float, float, float]
    forward: tuple[float, float, float]
    up: tuple[float, float, float]
    lens: LensModel
    frame: str = FRAME_RELATIVE
    clipping_range: tuple[float, float] = CAMERA_CLIPPING_RANGE

    @property
    def width(self) -> int:
        """Image width [px], which belongs to the lens: see :attr:`~sensetwin.sensors.lens.LensModel.width`."""
        return self.lens.width

    @property
    def height(self) -> int:
        """Image height [px], which belongs to the lens: see :attr:`~sensetwin.sensors.lens.LensModel.height`."""
        return self.lens.height

    @property
    def focal_length(self) -> float:
        """Focal length [m], which belongs to the lens. Only its ratio to the aperture is ever read."""
        return self.lens.focal_length

    @property
    def horizontal_aperture(self) -> float:
        """Sensor width [m], which belongs to the lens and is what turns the focal length into an angle."""
        return self.lens.horizontal_aperture

    @property
    def focal_px(self) -> float:
        """Focal length in pixels [px] — what a projection needs.

        ``focal_length / horizontal_aperture * width``: the pinhole's focal length as a fraction of the sensor's width,
        applied to the image's width. A focal length in metres is meaningless on its own — it is a ratio to the sensor
        that decides the field of view.
        """
        return self.lens.focal_px

    @property
    def horizontal_fov_deg(self) -> float:
        """The horizontal field of view [deg] — the mode's own map over the lens' own width.

        Delegated rather than recomputed: a fisheye's field of view is not the pinhole formula applied to its focal
        length, and a mount that stated the pinhole one for a fisheye would be describing a different lens.
        """
        return self.lens.horizontal_fov_deg

    def pose(
        self, bind_position: np.ndarray | None = None, bind_rotation: np.ndarray | None = None
    ) -> CameraPose:
        """Places the mount, either on the frame it is bolted to at a given pose or in the world.

        The two halves of :attr:`frame`, and the whole of it: a **relative** mount is composed under the bind's own
        rotation — ``eye = p + R p_local`` — so it rides the frame and rolls with it, while an **absolute** one is
        stated in the world's axes — ``eye = p + p_stated``, with the stated directions used as they are — so it rides
        the bind's position and keeps its own orientation. A world-fixed mount (``bind is None``) is the identity parent
        either way.

        Args:
            bind_position: ``(3,)`` position of the bound frame [m, world]. Required for a body-mounted camera and
                refused for a world-fixed one.
            bind_rotation: ``(3, 3)`` rotation from the bound frame's axes to the world's [-]. Required for a
                body-mounted camera and refused for a world-fixed one; unused by an absolutely framed mount, which is
                stated in the world's axes already.

        Returns:
            The camera's pose in the world.

        Raises:
            ValueError: If a bind pose is missing for a body mount, or given for a world-fixed one. Both are the same
                mistake — placing a camera by a frame it does not have — and both are silent if they are guessed at, so
                neither is defaulted.
        """
        if self.bind is None:
            if bind_position is not None or bind_rotation is not None:
                raise ValueError(
                    f"camera {self.name!r} is fixed in the world and has no bound frame to be placed by, but was "
                    f"given position={bind_position!r}, rotation={bind_rotation!r}"
                )
            position = np.zeros(3)
            rotation = np.eye(3)
        else:
            if bind_position is None or bind_rotation is None:
                raise ValueError(
                    f"camera {self.name!r} is bound to {self.bind!r} and needs that frame's position and rotation"
                )
            position = np.asarray(bind_position, float)
            rotation = np.eye(3) if self.frame == FRAME_ABSOLUTE else np.asarray(bind_rotation, float)
        eye = position + rotation @ np.asarray(self.position, float)
        forward = rotation @ np.asarray(self.forward, float)
        up = rotation @ np.asarray(self.up, float)
        # Orthogonalised rather than trusted: the projection derives its own up from this hint, and a mount whose two
        # directions drifted apart would tilt the image in a way nothing else would notice.
        up = up - float(np.dot(up, forward)) * forward
        norm = float(np.linalg.norm(up))
        up = up / norm if norm > 1e-12 else up
        return CameraPose(
            eye=tuple(float(value) for value in eye),
            lookat=tuple(float(value) for value in (eye + forward)),
            up=tuple(float(value) for value in up),
        )


ROBOT_PRIM_NAME: str = "Robot"
"""The name the task tier spawns the robot under, as a prim path segment [-].

A tier fact rather than a task one for the same reason :data:`ROBOT_PRIM_PATH` is: the wrist mount is bolted to a body of
*that* robot, so its bind has to name it. ``tasks.kit.franka_cfg`` is what writes the path, and this is the word it and
the mounts share.
"""

PLACEMENT_FIELDS: tuple[str, ...] = ("eye", "lookat", "up")
"""What a sensor entry states about where a camera is [-], in ``SensorCfg``'s own field names.

Named here because this module is what resolves them — :func:`_placed` reads each one off an entry, whether that entry is
a config object or a plain mapping — and a second spelling of them at a call site would be a copy that stops matching the
day one of the two changes. ``eye`` and ``lookat`` are points in the frame :func:`_bound` resolves and ``up`` is a
direction in it; an entry that states none of the three is refused, because this tier carries no mount for a camera to
inherit one from (``docs/sensors_and_calibration.md``).
"""

BIND_FIELDS: tuple[str, ...] = ("bind", "frame")
"""What a sensor entry states about what carries a camera [-], in ``SensorCfg``'s own field names.

The second half of a placement, and the half that says what the first half is *relative to*: ``bind`` is the frame the
camera is bolted to (:func:`_bound`, :data:`BIND_WORLD` for the world) and ``frame`` is whose axes the three placement
fields are in (:data:`FRAMES`). The two mounts the shipped sheet states bind to the hand and to the world respectively
(``docs/sensors_and_calibration.md``).
"""


ROBOT_PRIM_PATH: str = f"{{ENV_REGEX_NS}}/{ROBOT_PRIM_NAME}"
"""Where the robot is spawned, as the scene config writes it [-].

The same literal :func:`sensetwin.sensors.contact.body_contact_cfg` defaults to, and for the same reason: a camera
mounted on a body has to name the prim path *through* that body, and the body's prim name is the body's name (the USD
importer labels a Newton body by its prim name). :data:`ROBOT_PRIM_NAME` is its last segment, which is the word the wrist
mount's bind is built from — a bind is stated relative to the environment and not as this whole path.
"""


def camera_orientation(mount: CameraMount) -> tuple[float, float, float, float]:
    """Returns the mount's rotation as a quaternion in the **OpenGL** (USD camera) convention, ``(x, y, z, w)``.

    This is what ``CameraCfg.OffsetCfg(rot=..., convention="opengl")`` wants, and the convention is named rather than
    assumed because the alternative — Isaac Lab's ``"world"`` convention, which is what its own examples use — is
    converted before the prim is authored. Passing OpenGL and naming it OpenGL means the number below *is* the prim's
    local rotation, so a wrong sign is a wrong picture rather than a silent 90-degree roll.

    In the OpenGL convention the camera looks down ``-Z`` with ``+Y`` up and ``+X`` right. For a mount with view
    direction ``f`` and up hint ``u`` (both in the parent's frame, orthogonalised here), the three axes are
    ``right = f x u``, ``up = right x f`` and ``back = -f``, and the rotation whose **columns** are those three takes a
    camera-frame vector into the parent's frame. That is the matrix the spawned prim's orient op is set from.

    Args:
        mount: The mount to orient.

    Returns:
        The rotation quaternion, ``(x, y, z, w)``.

    Raises:
        ValueError: If the mount's up hint is parallel to its view direction. Any roll then produces the same optical
            axis, so the image's orientation would come from whichever perpendicular this function happened to pick —
            a hidden degree of freedom, refused rather than guessed. Neither shipped mount is degenerate: the wrist
            camera's up is the hand's ``+x`` across its ``+z`` approach axis, and the scene camera's is the world's
            ``+z`` against a view 29.59 degrees below the horizon.
    """
    forward = np.asarray(mount.forward, float)
    forward = forward / float(np.linalg.norm(forward))
    up = np.asarray(mount.up, float)
    up = up - float(np.dot(up, forward)) * forward
    norm = float(np.linalg.norm(up))
    if norm < 1e-6:
        raise ValueError(
            f"camera {mount.name!r} has an up hint parallel to its view direction, so its image orientation is "
            f"undefined: forward={mount.forward!r}, up={mount.up!r}"
        )
    up = up / norm
    right = np.cross(forward, up)
    right = right / float(np.linalg.norm(right))
    rotation = np.stack([right, np.cross(right, forward), -forward], axis=1)
    return _quaternion_from_matrix(rotation)


def _quaternion_from_matrix(rotation: np.ndarray) -> tuple[float, float, float, float]:
    """Returns the quaternion ``(x, y, z, w)`` of a ``(3, 3)`` rotation matrix.

    Branching on the largest diagonal term (Shepperd's method): the naive trace-only form divides by a quantity that
    vanishes for a 180-degree rotation, which is a real orientation here rather than a corner case — the scene camera
    is 29.6 degrees off, but a mount can be a half turn from its parent.

    Args:
        rotation: A ``(3, 3)`` proper rotation matrix.

    Returns:
        The quaternion, ``(x, y, z, w)``, with ``w >= 0``.
    """
    m = np.asarray(rotation, float)
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        quat = ((m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s)
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        quat = (0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s)
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        quat = ((m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s)
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        quat = ((m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s)
    x, y, z, w = (float(v) for v in quat)
    if w < 0.0:
        x, y, z, w = -x, -y, -z, -w
    return x, y, z, w


CAMERA_ENTITY_PREFIX: str = "camera_"
"""What a view's scene entity is named with [-]; see :func:`camera_entity_name`."""


def camera_entity_name(view: str) -> str:
    """Returns the name of the scene entity a view's camera is built as.

    A camera is *two* names: the **view** a task config declares (``"wrist"``) and the **scene entity** the sensor is
    built under (``"camera_wrist"``). They are one mapping, and this is the one place that holds it, so a run that reads
    frames asks for the entity the task built rather than spelling the prefix itself — reading the wrong view's sensor
    is silent, because every view returns a frame of the right shape.

    **A view name is a name, and the check is here because this is where a name becomes one.** It reaches a config file
    as a sensor entry's ``name``, a scene as an entity attribute, and a prim path as ``Camera_<name>``, so a name that is
    a path (``"robot/hand"``), a space (``"head cam"``) or empty would be three different things to three readers. What
    the name is *for* — whether a camera of that name is declared at all — is not this function's question:
    :func:`camera_mounts` is where an entry becomes a mount.

    Args:
        view: View name, e.g. ``"wrist"``. Letters, digits and underscores, not starting with a digit.

    Returns:
        The scene entity name, e.g. ``"camera_wrist"``.

    Raises:
        ValueError: If the name is empty or is not an identifier.
    """
    name = str(view)
    if not name.isidentifier():
        raise ValueError(
            f"{name!r} is not a camera name: a view is named by a word — letters, digits and underscores, not starting "
            f"with a digit — because the name becomes a scene entity (camera_{name}) and part of a prim path"
        )
    return f"{CAMERA_ENTITY_PREFIX}{name}"


def bind_segments(bind: str | None) -> tuple[str | None, tuple[str, ...]]:
    """Returns a bind as the entity it starts at and the path under it [-].

    A bind is a path *within one environment*, so its first segment is the scene's own entity — the robot, the table, an
    object — and the rest is the path from it: ``"Robot/panda_hand"`` is the hand body of the robot and ``"Table"`` is
    the table itself. One home for that rule, because three readers split a bind: :func:`camera_prim_path` for the prim,
    a task's scene check for the entity (``tasks.kit.bind_entity``), and the tools that place a camera from a body's own
    pose. ``(None, ())`` is a camera fixed in the world, which names no frame at all.

    Args:
        bind: The bind, or ``None`` for the world.

    Returns:
        The entity's name and the segments below it.
    """
    if bind is None or not str(bind).strip():
        return None, ()
    segments = tuple(segment for segment in str(bind).split("/") if segment)
    return segments[0], segments[1:]


def camera_prim_path(mount: CameraMount, *, env_prim_path: str = "{ENV_REGEX_NS}") -> str:
    """Returns the prim path a mount's camera is spawned at.

    Where the mapping to a *frame* is, and the reason it is a function: a camera's pose is its prim's transform, so
    "bolted to the hand" means the prim has to be a **child of the hand body's prim** and "fixed in the world" means a
    child of the environment. Isaac Lab's scene resolves a Newton body's camera by walking up from the camera prim to
    the nearest ``RigidBodyAPI``, so a camera spawned beside the robot instead of under it would be a world-fixed
    camera that happens to start where the hand was. This is also the whole of what a bind costs at build time: a mount
    that names another frame is the same prim under another parent.

    Args:
        mount: The mount to place.
        env_prim_path: The environment's prim path, before ``{ENV_REGEX_NS}`` expansion.

    Returns:
        The prim path, with ``{ENV_REGEX_NS}`` still unexpanded — the scene config expands it.
    """
    parent = env_prim_path if mount.bind is None else f"{env_prim_path}/{mount.bind}"
    return f"{parent}/Camera_{mount.name}"
