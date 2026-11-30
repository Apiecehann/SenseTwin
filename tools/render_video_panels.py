"""Which panels a recording draws, and through which lens: the sheet's entries, the pads and the flags over them.

Every panel comes from the task config's own sensor entries unless the caller names others, because which cameras
and pads a collection carries is a statement of the sheet rather than of this tool. ``resolve_panels`` is the stage
the tool calls for it: it refuses a name the sheet does not carry, with the names it does.
"""

from __future__ import annotations

import sys

import torch

from hardware.kinematics import quat_to_matrix
from hardware.sensors.camera import (
    FRAME_ABSOLUTE,
    ROBOT_PRIM_NAME,
    CameraMount,
    CameraPose,
    bind_segments,
    camera_mounts,
)
from hardware.sensors.lens import LensModel
from tools.render_video_annotations import view_caption


def view_names(spec: str | None, default: tuple[str, ...]) -> tuple[str, ...]:
    """Returns the camera views a recording draws: the tool's ``--views`` if given, otherwise the task config's own.

    The same rule the object and the horizon follow, for the same reason: a recording that silently chose its own views
    would be a recording of a run the framework does not produce, and "which cameras this collection was made with" is
    the one thing a wrist-only or scene-only dataset has to be able to state. Splitting on commas *and* whitespace is
    deliberate — the config's own views are a tuple and a shell comma-list is the only way to type one here.

    Args:
        spec: The ``--views`` value, e.g. ``"wrist,scene"``, or ``None`` when the flag was not given.
        default: The task config's own views, used when the flag was not given.

    Returns:
        View names, in panel order. Empty only if ``spec`` was empty.
    """
    if spec is None:
        return tuple(default)
    return tuple(spec.replace(",", " ").split())


def pad_names(spec: str | None, default: tuple[str, ...]) -> tuple[str, ...]:
    """Returns the pads a recording draws: the tool's ``--pads`` if given, otherwise the sheet's own tactile entries.

    The camera rule (:func:`view_names`) and for the same reason: which pads a collection carries is a statement of the
    sheet, so a recording that chose its own would be a recording of a run the framework does not produce.
    """
    if spec is None:
        return tuple(default)
    return tuple(spec.replace(",", " ").split())


def coefficients(text: str | None, name: str, most: int) -> tuple[float, ...]:
    """Returns a comma-separated coefficient list from a command line, or ``()`` when none was given.

    Re-exported from :mod:`tools.lens_options`, which is where the flags live: the same three coefficient flags are read
    by this tool and by ``tools/video_from_recording.py``, and two copies of the vocabulary would be two chances for the
    two tools to disagree about what a flag means.
    """
    from tools.lens_options import coefficients as shared

    return shared(text, name, most)


def panel_lens(
    mount: CameraMount,
    *,
    width: int,
    height: int,
    projection: str | None = None,
    fov: float | None = None,
    scale: float | None = None,
    distortion: str | None = None,
    tangential: str | None = None,
    polynomial: str | None = None,
) -> LensModel:
    """Returns the lens a panel is drawn through: the mount's own, at this panel's size, with the flags applied.

    The mount's optics are sampled at the panel's resolution (so a panel is the same field of view with more pixels
    rather than a stretched sensor image); ``--projection`` replaces the mode, ``--fov`` re-solves the focal length for a
    stated field of view, ``--scale`` states pixels per metre for the one mode that has no angle, and the three
    coefficient flags build the distortion. The flags and their refusals are :mod:`tools.lens_options`, shared with the
    tool that reprojects recorded frames.

    Args:
        mount: The camera whose optics are the starting point.
        width: Panel width [px].
        height: Panel height [px].
        projection: Projection mode to draw instead of the mount's, or ``None`` for the mount's own.
        fov: Horizontal field of view to draw instead of the mount's [deg], or ``None``.
        scale: Pixels per metre to draw at, for the orthographic mode only, or ``None``.
        distortion: Brown-Conrady radial coefficients ``k1,k2[,k3]``, or ``None`` for none.
        tangential: Brown-Conrady tangential coefficients ``p1,p2``, or ``None`` for none.
        polynomial: Kannala-Brandt coefficients ``k1..k4``, or ``None`` for none.

    Returns:
        The lens to project through.
    """
    from tools.lens_options import lens_from_options

    return lens_from_options(
        mount.lens,
        width=width,
        height=height,
        projection=projection,
        fov=fov,
        scale=scale,
        distortion=distortion,
        tangential=tangential,
        polynomial=polynomial,
    )


def _mount_pose(mount: CameraMount, link: torch.Tensor) -> CameraPose:
    """Places a body-mounted camera from its parent's live pose.

    The articulation reports a body's world pose as one ``(7,)`` row — position then ``xyzw`` quaternion — which is the
    form every other placement in this tool reads, so it is converted here rather than stored.

    Args:
        mount: A camera whose ``parent`` is a body.
        link: The parent body's ``(7,)`` world pose row.

    Returns:
        The camera's pose in the world.
    """
    return mount.pose(link[:3].cpu().numpy(), quat_to_matrix(link[None, 3:7])[0].cpu().numpy())


def _rigid_body(mount: CameraMount) -> tuple[str | None, str | None]:
    """Returns the articulation body a mount is bolted to, or the reason this tool cannot place it.

    A bind is a path from the environment down to the frame (``hardware.sensors.camera.CameraMount.bind``), and this tool
    places its cameras from the *articulation's own rows*: only a bind that names a body of the robot can be placed here.
    Anything else — the table, an object, a frame of another asset — is a camera a run places through the scene graph,
    and a video drawn from a recording's link poses has no row for it; it is refused by name rather than drawn as a
    camera fixed in the world, which is a different camera that happens to start there.

    Args:
        mount: The camera a panel would be drawn through.

    Returns:
        ``(body, reason)``: the body name and ``None`` for a camera this tool can place, or ``(None, reason)`` for one
        it cannot. A camera fixed in the world is ``(None, None)`` — it is placed by nothing and is placeable.
    """
    if mount.bind is None:
        return None, None
    head, rest = bind_segments(mount.bind)
    body = rest[0] if len(rest) == 1 else ""
    if head != ROBOT_PRIM_NAME or not body:
        return None, (
            f"bolted to {mount.bind!r}, which is not a body of the robot ({ROBOT_PRIM_NAME}); this tool places a camera "
            f"from the articulation's own body rows"
        )
    if mount.frame == FRAME_ABSOLUTE:
        return None, (
            f"levelled on {mount.bind!r}: its pose is stated in the world's axes and written from the scene graph where "
            f"the frame is read, which this tool does not do"
        )
    return body, None


def video_overrides(args: object, sheet: object | None = None) -> dict[str, object]:
    """Returns the task-config settings one recording is built from: this tool's own, and what the sheet states.

    **The sheet is where the cameras, the pads and the object all come from**, and the object is the one that was
    dropped. A recording is *of* an object, so ``--cup-spawn-mode`` names one deliberately and a tool that named none
    while the sheet said ``bar`` drew the play variant's own default — the 60 mm benchmark cube. That is the failure
    this tool's own warning is about one layer down (``load_assets`` drawing the proxy cup where the scene spawned a
    rod): the frames a person is asked to watch are of a different object than the sheet whose numbers they are checked
    against, and every number in that sheet describes a run the video is not of.

    Args:
        args: The parsed arguments: ``approach``, and ``cup_spawn_mode`` when the caller named one.
        sheet: The built task config ``--task-config`` names, or ``None`` for a run with no sheet.

    Returns:
        The keyword arguments :class:`~tasks.move_cup.cfg.MoveCupPlayCfg` is built with.
    """
    overrides: dict[str, object] = {"grasp_approach": str(args.approach)}
    if sheet is not None:
        overrides["sensors"] = sheet.sensors
        if args.cup_spawn_mode is None:
            overrides["cup_spawn_mode"] = sheet.cup_spawn_mode
    if args.cup_spawn_mode is not None:
        overrides["cup_spawn_mode"] = args.cup_spawn_mode
    return overrides


def resolve_panels(
    cfg: object, args: object, names: list[str]
) -> tuple[list[tuple[CameraMount, int | None, LensModel]], int, tuple[str, ...]] | int:
    """Returns the panels a recording draws, or the exit code of the refusal that stopped it.

    Args:
        cfg: The built task config, whose ``sensors`` block states the cameras and the pads.
        args: The parsed arguments: ``views``, ``pads``, ``task_config`` and the lens flags.
        names: The articulation's body names, for a body-mounted panel's own row.

    Returns:
        ``(each panel's mount, row and lens, the panel carrying the instrument block, the pads drawn)``, or
        the exit code of a refusal, whose message has already been printed.
    """
    # The panels, resolved from the *task config's* sensor entries unless this tool names others. Each entry is the
    # mount's whole statement — the frame it is bolted to, where it stands, what it aims at and its lens — and a camera
    # is data of the task sheet rather than a constant of the tier (`docs/02-tasks` §13), so a sheet that moved or
    # re-lensed one draws the camera it states instead of the tier's numbers. A name the config does not carry is
    # refused here, with the cameras it does: this tier carries no camera of its own to resolve it from. Each panel's
    # articulation row is read off the mount rather than written here — the mount is the thing that knows what it is
    # bolted to, and a tool that hard-coded `panda_hand` while the mount said something else would draw a correct camera
    # on the wrong body — the same class of artefact as reading the object mesh from the wrong prim.
    if not cfg.sensors.views:
        print(
            f"[video] {'(no --task-config)' if args.task_config is None else args.task_config} declares no camera, so "
            f"there is no frame to draw; pass --task-config with a sheet whose `sensors:` block declares cameras "
            f"(examples/configs/move-cup.yml states the measured pair)",
            file=sys.stderr,
        )
        return 2
    entries = {entry.name: entry for entry in cfg.sensors.camera_entries()}
    requested = view_names(args.views, cfg.sensors.views)
    missing = [name for name in requested if name not in entries]
    if missing:
        print(
            f"[video] --views names {missing}, which this task config does not declare; its cameras are "
            f"{list(entries) or 'none'}. A camera is an entry of the config's `sensors:` block, stated where the scene "
            f"is (examples/configs/move-cup.yml states the measured pair), so name one of those",
            file=sys.stderr,
        )
        return 3
    # The pads, resolved the same way and drawn after the cameras: a tactile figure is an entry of the same block, its
    # scene entity is `tactile_<name>` (`hardware.sensors.tactile`), and the panel is the sensor's own read. `--pads` is
    # the camera rule one field over, including the refusal: a pad this sheet does not declare has no sensor to read.
    pad_entries = {entry.name for entry in cfg.sensors.pad_entries()}
    drawn_pads = pad_names(args.pads, tuple(entry.name for entry in cfg.sensors.pad_entries()))
    unknown_pads = [name for name in drawn_pads if name not in pad_entries]
    if unknown_pads:
        print(
            f"[video] --pads names {unknown_pads}, which this task config does not declare; its pads are "
            f"{sorted(pad_entries) or 'none'}. A pad is an entry of the config's `sensors:` block with `kind: tactile`, "
            f"and its panel is the sensor the scene built for it",
            file=sys.stderr,
        )
        return 3
    try:
        # One entry per panel, in the order the caller asked for: the run-wide lens statement is the block's own and the
        # entry's own overrides it field by field (`hardware.sensors.camera.camera_mounts`).
        mounts = camera_mounts(
            tuple(entries[name] for name in requested),
            projection=cfg.sensors.projection,
            fov_deg=cfg.sensors.fov_deg,
        )
    except ValueError as exc:
        print(f"[video] {exc}", file=sys.stderr)
        return 3
    if not mounts:
        print(
            "[video] this task config declares no camera entry, so there is no frame to draw: a camera is data of the "
            "task sheet (`examples/configs/move-cup.yml` states the measured pair), and the move-cup play config this "
            "tool builds declares none",
            file=sys.stderr,
        )
        return 3
    panels: list[tuple[CameraMount, int | None, LensModel]] = []
    for mount in mounts:
        # The mount's optics sampled at this video's panel width. `focal_px` is the mount's focal length **on its own
        # sensor**; the panel is the same field of view at the width it will be watched at, so the framing is identical
        # and a panel is not an upscaled sensor image. The lens vocabulary is the tier's own, and so is the projection:
        # a mode that draws here draws in a run too, through the run's own ray tracer (`install_lens`).
        try:
            lens = panel_lens(
                mount,
                width=args.width,
                height=args.height,
                projection=args.projection,
                fov=args.fov,
                scale=args.scale,
                distortion=args.distortion,
                tangential=args.tangential,
                polynomial=args.polynomial,
            )
        except ValueError as exc:
            print(f"[video] {exc}", file=sys.stderr)
            return 3
        body, why = _rigid_body(mount)
        if why is not None:
            print(f"[video] view {mount.name!r} is {why}", file=sys.stderr)
            return 3
        if body is None:
            panels.append((mount, None, lens))
        else:
            if body not in names:
                print(
                    f"[video] view {mount.name!r} needs a {body!r} body on the articulation; this one has "
                    f"{', '.join(names)}",
                    file=sys.stderr,
                )
                return 3
            panels.append((mount, names.index(body), lens))
        print(f"[video] {view_caption(mount, lens)}  ({lens.describe()})")
    # Which panel carries the whole instrument block: the first that shows the scene from outside it. The other panels
    # are close-ups, and on a two-panel frame they sit 21 cm apart on screen — a reader's eye does not cross that gap to
    # find a number that describes the other one. A recording with no world-fixed view puts it on the first panel, so a
    # lone wrist view still says what the solver and the contact were doing.
    full_panel = next((position for position, (mount, _, _) in enumerate(panels) if mount.bind is None), 0)

    return panels, full_panel, drawn_pads
