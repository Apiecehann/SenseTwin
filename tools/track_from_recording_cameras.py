"""The cameras a recorded path is projected through, rebuilt from the recording's own camera statement.

Separate from the path it is drawn on and from the pixels it is written to, because placing a camera is the one part of
this tool that can be wrong in a way the picture does not show: a mount on a frame whose pose was not recorded is
refused here rather than guessed at.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Mapping, Sequence

import numpy as np

from hardware.sensors.camera import (
    CAMERA_KIND,
    ROBOT_PRIM_NAME,
    CameraMount,
    CameraPose,
    bind_segments,
    camera_mounts,
)
from hardware.sensors.kinds import SensorCfg
from hardware.sensors.lens import LensModel
from visualization.software import Camera
from visualization.track import TrackError


def mounts_for(recording, views: list[str]) -> dict[str, CameraMount]:
    """Returns the camera each view's frames were drawn through, rebuilt from the recording's own statement of it.

    A recording carries no pose and no mount of its own, and it does not have to: the run wrote the whole per-view
    statement into its task spec — ``spec.metadata.camera_mounts[view]`` is ``tasks.spec.stated_mount``'s output, one
    mapping per view holding the bind, the placement and the lens the camera *was* — so this rebuilds a
    :class:`hardware.sensors.kinds.SensorCfg` from that mapping and resolves it through
    :func:`hardware.sensors.camera.camera_mounts`, the one place an entry becomes a mount. That is the whole point of
    the statement being in the file: a camera this machine never had is still the camera the pixels of this recording
    were drawn with, so a path is projected into the picture it was actually in rather than into one an approximation of
    it would have produced.

    The **lens** is the recording's own and not the statement's: a recording declares the lens each view's frames were
    drawn through (`recording.schema.CameraSpec`), so it wins where the two disagree — and where the run moved a camera
    or re-lensed it, the spec says what the entry stated and the schema says what the renderer used.

    Args:
        recording: The recording, whose identity carries the run's task spec and whose schema states each view's lens.
        views: The view names to resolve.

    Returns:
        View name to its mount, in the order given.

    Raises:
        TrackError: If the recording carries no statement for a view, or the statement is not a mount the camera tier
            can resolve — a view nothing can be projected into either way.
    """
    stated = _stated_cameras(recording)
    mounts: dict[str, CameraMount] = {}
    for view in views:
        entry = stated.get(view)
        if entry is None:
            raise TrackError(
                f"this recording states no camera for view {view!r}, so there is no mount to project a path into. A "
                f"run writes one per view into its task spec (`spec.metadata.camera_mounts`); this file carries "
                f"{sorted(stated) or 'none'}, and a recording made before that statement existed has nothing to place "
                f"a camera by"
            )
        try:
            mount = camera_mounts((SensorCfg.from_statement(view, CAMERA_KIND.name, entry),))[0]
        except ValueError as exc:
            raise TrackError(
                f"this recording's statement for view {view!r} is not a camera the tier can place, so a path cannot be "
                f"projected into it: {exc}"
            ) from None
        lens = recording.schema.camera(view).lens
        if lens is None:
            mounts[view] = mount
            continue
        recorded = LensModel.from_dict(lens)
        # The frames' own size wins: a lens is sampled on a grid, and a lens recorded at another grid describes a
        # picture that does not exist. `at_resolution` keeps the field of view, so this resamples no pixel.
        height, width = recording.frame_size(view)
        if (recorded.width, recorded.height) != (width, height):
            recorded = recorded.at_resolution(width, height)
        mounts[view] = replace(mount, lens=recorded)
    return mounts


def _stated_cameras(recording) -> dict[str, Any]:
    """Returns every view's own camera statement, as the run wrote it into the recording's task spec [-].

    The spec is one of the static documents a recording holds (`recording.schema.RUN_SPEC`), merged into the recording's
    identity (`recording.reader.Recording.identity`) under ``spec``, and its ``metadata.camera_mounts`` is
    ``tasks.spec.stated_mount``'s output for every view the task carried. Empty when the recording predates that
    statement, which :func:`mounts_for` reports by name rather than papering over.
    """
    spec = recording.identity.get("spec")
    metadata = spec.get("metadata") if isinstance(spec, Mapping) else None
    stated = metadata.get("camera_mounts") if isinstance(metadata, Mapping) else None
    return dict(stated) if isinstance(stated, Mapping) else {}


def placement_of(mount: CameraMount, *, ee_body: str) -> str:
    """Returns how a mount is to be placed: ``"world"`` or ``"ee"``.

    A bind is a path within the environment (``hardware.sensors.camera.bind_segments``), and this tool holds exactly two
    poses to place a camera by: the environment's own origin and the recorded tool point. So a camera bound to the world
    is placed by the first and a camera bound to the tool body by the second, and anything else — a frame of another
    asset, a body of the robot the recording does not hold — is refused by name.

    Args:
        mount: The mount.
        ee_body: The body name whose pose is the recorded tool point, from the recording's own robot spec.

    Returns:
        Which pose the mount is placed by.

    Raises:
        TrackError: If the mount hangs off a body that is neither the world nor the recorded tool point: that body's
            pose is not in the recording, and a camera placed by a guess draws a plausible picture of the wrong place.
    """
    entity, rest = bind_segments(mount.bind)
    if entity is None:
        return "world"
    if entity == ROBOT_PRIM_NAME and rest == (ee_body,):
        return "ee"
    raise TrackError(
        f"the {mount.name!r} camera is bolted to {mount.bind!r} and this recording holds the pose of {ee_body!r} "
        f"only, so there is no pose to place it by. `docs/07-visualization` §13: a camera on a frame whose pose was not "
        f"recorded is refused rather than guessed at"
    )


def env_origins(recording) -> list[list[float]]:
    """Returns where each environment's frame sits in the world [m], as the recording states it; empty when it does not.

    **A camera fixed in the world is a child of the environment, not of the world.** `hardware.sensors.camera` spawns a
    mounted camera's prim beside the robot and a world-fixed one under the environment (`camera_prim_path`), so a *world*
    mount's position is in the environment's frame and its world position is that plus the environment's origin — while
    the recorded tool pose is already a world pose (`body_link_pose_w`). Without the origins the two are in different
    frames and a path projected into a scene camera lands somewhere else entirely — measured, on a four-environment
    collect at 2.5 m spacing, the trail fell **700 px below a 540-px frame**, which is a picture with no track on it and
    nothing in it to say why.

    Args:
        recording: The recording, whose identity document states the origins when the run was written by a version of
            `tools/run_task.py` that knew to.

    Returns:
        One ``(3,)`` origin per environment, or an empty list for a recording that does not state them.
    """
    stated = recording.identity.get("env_origins")
    if not isinstance(stated, Sequence) or isinstance(stated, (str, bytes)):
        return []
    origins: list[list[float]] = []
    for entry in stated:
        if not isinstance(entry, Sequence) or len(entry) != 3:
            return []
        try:
            origins.append([float(value) for value in entry])
        except (TypeError, ValueError):
            return []
    return origins


def origin_of(recording, env: int) -> list[float] | None:
    """Returns one environment's origin [m], or ``None`` when the recording does not state it.

    Raises:
        TrackError: If the recording states fewer origins than it has environments, which is a file that disagrees with
            itself about how wide the run was.
    """
    origins = env_origins(recording)
    if not origins:
        return None
    if int(env) >= len(origins):
        raise TrackError(
            f"this recording states {len(origins)} environment origin(s) and was asked to place a camera in environment "
            f"{env}; a file that says where some of its worlds are is a file that cannot place a camera in the rest"
        )
    return origins[int(env)]


def placed_camera(
    mount: CameraMount,
    *,
    placement: str,
    position: np.ndarray,
    rotation: np.ndarray,
    scale: int = 1,
    origin: Sequence[float] | None = None,
) -> Camera:
    """Returns a camera for one row: the mount placed by that row's state, or fixed in the world.

    Args:
        mount: The mount, carrying the lens to project through.
        placement: ``"ee"`` or ``"world"``, from :func:`placement_of`.
        position: ``(3,)`` recorded tool position of this row [m, world].
        rotation: ``(3, 3)`` recorded tool rotation of this row [-].
        scale: How much the frame this camera projects onto is enlarged [-]. The lens is the same optics on a larger
            grid (:meth:`~hardware.sensors.lens.LensModel.at_resolution`), so the field of view does not move and the
            trail is drawn at more pixels rather than at a different place.
        origin: The environment's own origin [m, world], added to a world-fixed mount's position; see
            :func:`env_origins`. ``None`` places the camera as if the environment's frame were the world's, which is
            right for a one-environment run and a picture of the wrong place for any other.

    Returns:
        The camera, ready for :func:`visualization.track.draw_path`.
    """
    if placement == "ee":
        pose = mount.pose(position, rotation)
    else:
        pose = mount.pose()
        if origin is not None:
            shift = np.asarray(origin, dtype=float)
            pose = CameraPose(
                eye=tuple(float(value) for value in np.asarray(pose.eye, float) + shift),
                lookat=tuple(float(value) for value in np.asarray(pose.lookat, float) + shift),
                up=pose.up,
            )
    lens = mount.lens if int(scale) == 1 else mount.lens.at_resolution(mount.width * int(scale), mount.height * int(scale))
    return Camera(
        eye=pose.eye,
        lookat=pose.lookat,
        up=pose.up,
        width=int(lens.width),
        height=int(lens.height),
        lens=lens,
    )
