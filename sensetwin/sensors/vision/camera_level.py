"""A levelled camera: the mount whose world pose is written before every frame is read.

``absolute`` on a frame of the scene is the one placement a static prim offset cannot state, because the
bound frame's rotation enters it, so what the write needs travels on the sensor as a :class:`CameraLevel`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from sensetwin.sensors.vision.camera_mount import FRAME_ABSOLUTE, CameraMount, camera_orientation


LEVEL_ATTRIBUTE: str = "_osl_camera_level"
"""The attribute :func:`install_level` leaves a levelled camera's statement on its sensor under [-].

A camera whose placement is stated in the world's axes (:data:`FRAME_ABSOLUTE`) on a frame that rotates cannot be a
static prim offset, so what it needs travels on the sensor as a :class:`CameraLevel` and :func:`level_camera` writes the
pose from it. A camera that is not levelled has no such attribute, and then nothing is written and nothing is read.
"""


@dataclass(frozen=True, slots=True)
class CameraLevel:
    """A levelled camera: the mount whose pose is written, and where the frame it rides is right now.

    Attributes:
        mount: The mount, which states the placement in the world's axes (:data:`FRAME_ABSOLUTE`).
        frame_position: Callable returning the world position of the frame the mount is bound to [m], one ``(3,)`` row
            per environment. A *callable* rather than an array because the whole point is that it moves: it is asked at
            every write, and the answer is the frame's position at the step being drawn. How a scene reads a body's
            position is the scene's business — the camera tier knows what to do with the numbers and not where they live.
    """

    mount: CameraMount
    frame_position: Any


def install_level(camera: Any, mount: CameraMount, *, frame_position: Any = None) -> None:
    """Leaves on a live camera sensor the mount whose pose has to be written before every read.

    Only an **absolutely framed camera on a frame of the scene** needs it: a relative one is a constant offset under its
    bind, which the sim composes, and a world-fixed one is a constant offset under the environment. Both of those are
    authored once (:func:`camera_cfg`) and never touched again.

    A camera that was levelled and is not any more is **cleared**, because a stale mount on a sensor would keep writing
    a pose for a camera this run no longer declares — the same failure mode as reading another view's sensor, and just
    as silent.

    Args:
        camera: The camera sensor the scene built for this mount, i.e. ``env.scene["camera_wrist"]``.
        mount: The mount the sensor was built from.
        frame_position: Callable returning the bound frame's world position [m], one ``(3,)`` row per environment. The
            caller supplies it because the frame is a body of the scene and this module does not read a scene; it is
            required for a levelled mount and ignored for every other.

    Raises:
        ValueError: If the mount is levelled and no way to read the frame it rides was given. A levelled camera whose
            frame cannot be read is a camera that would silently keep the prim's authored pose, which is the *relative*
            composition and therefore a different camera.
    """
    if mount.frame == FRAME_ABSOLUTE and mount.bind is not None:
        if frame_position is None:
            raise ValueError(
                f"camera {mount.name!r} is stated in the world's axes and bolted to {mount.bind!r}, so its pose is "
                f"written from that frame at every read (`level_camera`) and the frame's position has to be readable; "
                f"none was given, and the camera would otherwise keep the pose its prim was authored with"
            )
        setattr(camera, LEVEL_ATTRIBUTE, CameraLevel(mount=mount, frame_position=frame_position))
    elif getattr(camera, LEVEL_ATTRIBUTE, None) is not None:
        delattr(camera, LEVEL_ATTRIBUTE)


def level_camera(sensor: Any) -> bool:
    """Writes a levelled camera's world pose, and returns whether it wrote one.

    The mechanism behind :data:`FRAME_ABSOLUTE` on a frame that moves: the camera is bolted to that frame and its
    placement is stated in the world's axes, so its *world* pose is the frame's position plus the stated ``eye`` and its
    orientation is the stated one. That is the pose written here — the camera's own setter turns it into whatever the
    backend keeps (a prim's local transform, or the site offset a Newton body carries) and does it for every environment
    at once.

    **It is written where the frame is read, and that is the only place it is correct.** A camera takes its pose when it
    renders (:func:`frame_buffer`, :func:`frames_from_sensor` — both level the camera before they touch the sensor's
    data), and by then the frame it rides has already moved: a control step's physics is stepped and its bodies are
    written before any stage looks at a camera. So every reader gets the pose of the state it is reading, with no step
    of lag and no hook in an environment's step order to keep in sync.

    Args:
        sensor: The camera sensor, i.e. ``env.scene["camera_wrist"]``. A sensor no level was installed on is left
            exactly as it is, which is every camera this tier does not build.

    Returns:
        Whether a pose was written [-]: ``False`` for a camera that is not levelled.

    Raises:
        RuntimeError: If the sensor cannot be given a world pose, which is a camera whose frames would be of the prim's
            authored pose rather than the mount's.
    """
    level = getattr(sensor, LEVEL_ATTRIBUTE, None)
    if level is None:
        return False
    setter = getattr(sensor, "set_world_poses", None)
    if setter is None:
        raise RuntimeError(
            f"camera {level.mount.name!r} is levelled and its sensor ({type(sensor).__name__}) cannot be given a world "
            f"pose, so its frames would be of the prim's authored pose rather than the mount's"
        )
    origin = np.asarray(level.frame_position(), float).reshape(-1, 3)
    positions = origin + np.asarray(level.mount.position, float)
    orientations = np.tile(np.asarray(camera_orientation(level.mount), float), (len(positions), 1))
    # OpenGL, because that is the convention `camera_orientation` returns and the one the prim is authored in
    # (`CameraCfg.OffsetCfg.convention`), so the quaternion below is the camera's own orientation in the world.
    setter(positions=positions, orientations=orientations, convention="opengl")
    return True
