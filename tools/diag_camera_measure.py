"""What a view's frame is measured against: the mount's own numbers, and what makes a frame a failure.

The tolerances, the clear colour and the pose a mount describes are the numbers this tool's verdict rests on, so they
live beside the measurement that reads them and the predicate that names a bad frame. The face (`tools.diag_camera`)
keeps the parser, ``main`` and the stages of a run.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from deps import camera_world_from_opengl
from hardware.sensors.camera import ROBOT_PRIM_NAME, bind_segments, frames_from_sensor
from tasks.move_cup.env import MoveCupEnv


CLEAR_COLOUR = 238
"""The renderer's clear colour's red channel [-].

``newton.sensors.SensorTiledCamera.GRAY_CLEAR_DATA`` clears to ``0xFFEEEEEE`` -- 93 % grey, fully opaque -- so a frame
of pure background has every channel equal to 238. Measured on a frame that is *only* background: min = max = 238.
"""

POSE_TOLERANCE_MM = 1.0
"""How far the sensor's position may sit from the mount's own placement [mm], **measured at rest**.

The two placements are sampled at slightly different sub-steps of a control step, so a moving arm makes them disagree
by a fraction of a step of travel: measured across a scripted cycle, **0.000-0.026 mm** while the arm is slow and
**2.816 mm** at the peak of the lift. The strict bound is therefore applied to the frame taken before anything moves
— where the only thing it can catch is a camera in the wrong frame — and the sweep's own bound is
:data:`TRACKING_TOLERANCE_MM`.
"""

POSE_TOLERANCE_MRAD = 1.0
"""How far the sensor's orientation may sit from the mount's own placement [mrad], measured at rest."""

TRACKING_TOLERANCE_MM = 25.0
"""How far the sensor may drift from the live body pose at the worst moment of a moving cycle [mm].

A camera that does not follow its parent at all is hundreds of millimetres out the moment the arm leaves its start
pose, so this bound separates "sampled a fraction of a step apart" from "not tracking": measured, the sweep's peak is
**2.816 mm**, against **15 mm** for a body-mounted camera read once at initialization and metres once the arm moves far.
"""


class CameraRenderError(RuntimeError):
    """A camera that built, and whose frames do not describe the scene."""


def expected_pose(mount, env: MoveCupEnv, robot, body_names: list[str]):
    """Returns the world pose the mount's own numbers describe for the first environment.

    Two placements of the same camera, and the difference between them is where the whole pose check comes from: this
    one applies the mount to the live body pose (or to the environment, for a mount fixed in the world), while the
    sensor's own pose comes back through the renderer's site view. A bound mount's numbers are in the frame it is bolted
    to — the body's own, or the world's for a levelled one, which :meth:`CameraMount.pose` composes — so the body's world
    pose is enough; a world-fixed mount's are in the *environment's* frame, so the environment origin has to be added —
    which is a real distinction and not a technicality, because the environments are laid out on a grid and only env 0's
    origin is the world origin.

    Args:
        mount: The camera mount.
        env: The environment the sensor lives in.
        robot: The articulation the body-mounted views are placed by.
        body_names: The articulation's body names, to find the body the mount's bind names.

    Returns:
        The mount placed in the world, as :class:`hardware.sensors.camera.CameraPose`.

    Raises:
        ValueError: If the mount is bolted to a frame of the scene that is not a body of this robot — this tool measures
            the views of *this* scene and holds no other frame's pose.
    """
    entity, rest = bind_segments(mount.bind)
    if entity is not None:
        if entity != ROBOT_PRIM_NAME or len(rest) != 1 or rest[0] not in body_names:
            raise ValueError(
                f"camera {mount.name!r} is bolted to {mount.bind!r}, and this tool places a camera from the "
                f"articulation's own body rows ({ROBOT_PRIM_NAME}/<body>); it has {', '.join(body_names)}"
            )
        row = body_names.index(rest[0])
        body = robot.data.body_link_pose_w.torch.reshape(env.num_envs, -1, 7)[0, row]
        return mount.pose(body[:3].to("cpu").numpy().astype(float), _quat_matrix(body[3:7].to("cpu").numpy()))
    origin = env.scene.env_origins[0].to("cpu").numpy().astype(float)
    pose = mount.pose()
    return type(pose)(
        eye=tuple(float(v) for v in np.array(pose.eye) + origin),
        lookat=tuple(float(v) for v in np.array(pose.lookat) + origin),
        up=pose.up,
    )


def expected_world_rotation(mount, env: MoveCupEnv, robot, body_names: list[str]) -> np.ndarray:
    """Returns the rotation the sensor should report for a mount, in the world [-].

    The convention is Isaac Lab's *world* one (forward ``+X``, up ``+Z``), which is what the camera's own buffers hold;
    the prim is authored in OpenGL and converted on the way in, so an error here would be a roll of 90 degrees. The
    conversion itself comes from :func:`deps.camera_world_from_opengl` rather than being written out again.

    Args:
        mount: The camera mount.
        env: The environment the sensor lives in.
        robot: The articulation the body-mounted views are placed by.
        body_names: The articulation's body names, to find the mount's parent.

    Returns:
        A ``(3, 3)`` rotation matrix.
    """
    pose = expected_pose(mount, env, robot, body_names)
    forward = np.asarray(pose.lookat, float) - np.asarray(pose.eye, float)
    forward = forward / np.linalg.norm(forward)
    up = np.asarray(pose.up, float)
    right = np.cross(forward, up)
    right = right / np.linalg.norm(right)
    opengl = np.stack([right, np.cross(right, forward), -forward], axis=1)
    return camera_world_from_opengl(opengl)


def _quat_matrix(quat) -> np.ndarray:
    """Returns the rotation matrix of an ``(x, y, z, w)`` quaternion."""
    x, y, z, w = (float(v) for v in quat)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _angle(first: np.ndarray, second: np.ndarray) -> float:
    """Returns the angle between two rotation matrices [rad]."""
    return float(math.acos(max(-1.0, min(1.0, (np.trace(first.T @ second) - 1.0) / 2.0))))


def _frames(sensor) -> tuple[np.ndarray, np.ndarray]:
    """Returns a sensor's newest frame as ``(n, h, w, 3)`` uint8 plus ``(n, h, w)`` depth [m].

    The reader itself lives in :func:`hardware.sensors.camera.frames_from_sensor`, which is what a *run* records with; this
    tool only insists on the half it measures, because a view with no depth has nothing to check its mount against.
    """
    rgb, depth = frames_from_sensor(sensor)
    assert depth is not None, "this tool measures depth, so its cameras must be asked for it"
    return rgb, depth


def measure(name: str, sensor, env: MoveCupEnv, robot, body_names: list[str], mount: Any) -> dict[str, Any]:
    """Measures one view's newest frame against the mount that produced it.

    Args:
        name: View name.
        sensor: The camera sensor.
        env: The environment.
        robot: The articulation the body-mounted views are placed by.
        body_names: The articulation's body names.
        mount: The mount this view was built from — the config's own entry, with whatever lens and placement it stated.
            Required, and not defaulted to anything: this tier carries no camera, so a caller with no mount has no
            camera to check a frame against, and a default would be a second camera the frame was not drawn from.

    Returns:
        The measurements, JSON-able.
    """
    rgb, depth = _frames(sensor)
    data = sensor.data
    raw = data.pos_w.torch[0].to("cpu").numpy().astype(float)
    quat = data.quat_w_world.torch[0].to("cpu").numpy().astype(float)
    pose = expected_pose(mount, env, robot, body_names)
    flat = rgb[0].reshape(-1, 3)
    hits = depth[0] > 0.0
    image = depth[0]
    return {
        "view": name,
        "bind": mount.bind or "world",
        "width": int(rgb.shape[2]),
        "height": int(rgb.shape[1]),
        "data_types": sorted(data.output.keys()),
        "position_error_mm": float(np.linalg.norm(raw - np.array(pose.eye)) * 1000.0),
        "orientation_error_mrad": float(
            _angle(_quat_matrix(quat), expected_world_rotation(mount, env, robot, body_names)) * 1000.0
        ),
        "background_share": float((flat == CLEAR_COLOUR).all(axis=1).mean()),
        "distinct_colours": int(len(np.unique(flat, axis=0))),
        "hit_share": float(hits.mean()),
        "depth_min_m": float(image[hits].min()) if hits.any() else None,
        "depth_max_m": float(image[hits].max()) if hits.any() else None,
        "centre_depth_m": float(image[image.shape[0] // 2, image.shape[1] // 2]),
        # What the centre ray *landed on*, in the image's own units: the depth says how far, and this says what. It is
        # how a paint or a material is checked - an object drawn the importer's default grey reads flat there.
        "centre_pixel_rgb": [int(v) for v in rgb[0, rgb.shape[1] // 2, rgb.shape[2] // 2, :3]],
    }


def _failures(at_rest: dict[str, dict[str, Any]], tracking: dict[str, float]) -> list[str]:
    """Returns the reasons a view's frame does not describe its mount's scene.

    Args:
        at_rest: Each view's measurement, taken before anything moved.
        tracking: Each view's worst position error over the moving sweep [mm].

    Returns:
        One sentence per reason, empty when every view rendered its scene.
    """
    failures: list[str] = []
    for name, entry in at_rest.items():
        if entry["background_share"] >= 1.0:
            failures.append(f"{name}: every pixel is the renderer's clear colour, so no ray hit the scene")
        if entry["distinct_colours"] < 8:
            failures.append(f"{name}: {entry['distinct_colours']} distinct colours is a flat image, not a scene")
        if entry["position_error_mm"] > POSE_TOLERANCE_MM:
            failures.append(
                f"{name}: the sensor sits {entry['position_error_mm']:.3f} mm from where its mount is"
                f" (tolerance {POSE_TOLERANCE_MM} mm)"
            )
        if entry["orientation_error_mrad"] > POSE_TOLERANCE_MRAD:
            failures.append(
                f"{name}: the sensor is {entry['orientation_error_mrad']:.3f} mrad off its mount's aim"
                f" (tolerance {POSE_TOLERANCE_MRAD} mrad)"
            )
    for name, worst in tracking.items():
        if worst > TRACKING_TOLERANCE_MM:
            failures.append(
                f"{name}: the sensor ended {worst:.3f} mm from the live body pose at the worst moment"
                f" (tolerance {TRACKING_TOLERANCE_MM} mm), which is a camera that does not follow its parent"
            )
    return failures
