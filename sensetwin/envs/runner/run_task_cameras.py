"""The camera half of a run: which views it carries, what each is for and the lens each is drawn through.

Three sources could state a run's cameras — the task config's own ``sensors`` block, a ``--sensor-config`` file and the
``--camera-*`` flags — and each is refused beside another rather than ordered, so the resolution is one decision rather
than a merge. This file holds that decision, the in-place edits it makes on the config, and the stages of the tool's
``main`` that read the sensor sheet and refuse what cannot be built.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping, Sequence
from typing import Any

from sensetwin.sim.deps.settings import ConfigFileError
from sensetwin.sensors.vision.camera import camera_mounts
from sensetwin.sensors.vision.rays import limitation
from sensetwin.sensors.views import ViewsConfigFile, read_views_config


def parse_camera_flag(values: list[str] | None, name: str) -> tuple[str | None, dict[str, str]]:
    """Splits a repeated ``[VIEW=]VALUE`` camera flag into the run-wide value and the per-view ones.

    One scope written into one value is one rule: ``--camera-projection fisheye_equidistant`` is every declared view and
    ``--camera-projection wrist=fisheye_equidistant`` is that view alone. A value never contains an ``=`` (no projection
    mode and no angle does), so a value that names a view is read as one and there is nothing to disambiguate.

    Args:
        values: What the flag was given, or ``None`` when it was not used.
        name: The flag's own name, for the refusals.

    Returns:
        ``(every_view, per_view)``: the value stated for every view or ``None``, and view name to its own value.

    Raises:
        ValueError: If a use is empty, names no view, or names one view's lens twice.
    """
    everything: str | None = None
    per_view: dict[str, str] = {}
    for entry in values or ():
        view, separator, value = str(entry).strip().partition("=")
        if not separator:
            if not view:
                raise ValueError(f"{name} was given an empty value")
            everything = view
            continue
        view, value = view.strip(), value.strip()
        if not view or not value:
            raise ValueError(f"{name} {entry!r} is not '[VIEW=]VALUE': it names a view and a value, or just a value")
        if view in per_view:
            raise ValueError(f"{name} states {view}'s value twice ({per_view[view]!r} and {value!r}); one view has one")
        per_view[view] = value
    return everything, per_view


def apply_camera_lens_flags(
    cfg: Any, views: Sequence[str], *, projection: list[str] | None, fov: list[str] | None
) -> None:
    """Writes the camera lens flags into a task config, in place.

    Applied to the config and not to the scene, because the config is what states a lens and the scene is built from it
    afterwards — the same place every other command-line override lands. **Both scopes are stated on the entries**
    (:meth:`tasks.cfg.SensorsCfg.state_lens`): a ``VIEW=`` one on that view alone, and an unscoped one on every camera the
    run carries, which is what "this run's cameras are fisheyes" means. The block's own ``projection``/``fov_deg`` are
    what an entry that states *no* lens gets, and a camera entry states its whole mount — so a flag that wrote the block
    would leave every shipped camera drawing the lens its sheet states, which is the opposite of what "instead of the one
    its entry states" means (`docs/02-tasks` §13). Stating it per entry also keeps each camera's own angle: a projection
    on its own re-draws that camera through the new map at the field of view it had.

    Args:
        cfg: The task config, already built and not yet used to build anything.
        views: The views the task declares, in panel order.
        projection: What ``--camera-projection`` was given, or ``None``.
        fov: What ``--camera-fov`` was given, or ``None``.

    Raises:
        ValueError: If a flag names a view the task does not carry, or an angle that is not a number. Both are usage
            errors: the config has already been built, so the task's own ``__post_init__`` checks have run and cannot
            see them.
    """
    projections, radial = parse_camera_flag(projection, "--camera-projection")
    angles, per_view_angles = parse_camera_flag(fov, "--camera-fov")
    named = sorted({*radial, *per_view_angles})
    unknown = [view for view in named if view not in views]
    if unknown:
        raise ValueError(
            f"the camera lens flags name {unknown}, which this task does not carry (its views are {list(views) or 'none'}"
            f"); a lens for a camera that is never built is a setting that would never land"
        )
    sensors = cfg.sensors
    whole_run = None if angles is None else parse_angle(angles, "--camera-fov")
    for view in views:
        sensors.state_lens(view, projection=projections, fov_deg=whole_run)
    for view, value in radial.items():
        sensors.state_lens(view, projection=value)
    for view, value in per_view_angles.items():
        sensors.state_lens(view, fov_deg=parse_angle(value, f"--camera-fov {view}="))


def state_observed(cfg: Any, observe: Sequence[str]) -> None:
    """Marks which cameras a run observes, in place, by re-roling their entries.

    What ``--camera-observe`` means to a task config, and the one place a command line writes a *role*: an observed camera
    is the entry whose role is :data:`~hardware.sensors.kinds.ROLE_OBSERVE`
    (:attr:`tasks.cfg.SensorsCfg.observe`), so the flag re-states the role of every camera entry the task carries — the
    ones it names as observed, and the rest as recorded — which is what "the observed set is exactly this list" means.
    **The rule itself is** :meth:`tasks.cfg.SensorsCfg.state_observe`, so a flag and a config file cannot come to mean two
    different things.

    Args:
        cfg: The task config, already built and not yet used to build anything. Modified in place.
        observe: The cameras to observe, in axis order [-]. Every other camera entry is stated as recorded.

    Raises:
        ValueError: If the config declares no sensor block, or a name is not one of its cameras; see
            :meth:`tasks.cfg.SensorsCfg.state_observe`.
    """
    sensors = getattr(cfg, "sensors", None)
    if sensors is None:
        raise ValueError(
            f"{type(cfg).__name__} declares no sensor block, so --camera-observe has no entry to state a role for; a "
            f"task states its sensors and this flag says which of them the MDP reads"
        )
    sensors.state_observe(observe)


def resolve_cameras(
    cfg: Any,
    *,
    sensor: ViewsConfigFile | None,
    projection: list[str] | None,
    fov: list[str] | None,
    observe: list[str] | None,
) -> tuple[tuple[str, ...], dict[str, Any]]:
    """Resolves the camera half of a run — the views it carries and the lens each is drawn through — in place.

    The one place a run's cameras are decided, because three sources could state them and each is refused beside
    another: the task config's own ``sensors`` block (the task class, or a ``--task-config`` file), a sensor file
    (``--sensor-config``), and the camera flags. The flags and the file are mutually exclusive at the parser, and a file
    that states a field the task config already states is refused in :func:`main` — so what is left here is the order
    the two remaining sources are applied in, which is the file first and the flags never beside it.

    Everything lands on the config and not on the scene: the config is what *states* a lens and a view list, and the
    scene is built from it afterwards. That is what makes the resolved lens the one the recording states, by
    construction, and what makes an unlensable view a message rather than a scene build that ends in a traceback.

    Args:
        cfg: The task config, already built and not yet used to build anything.
        sensor: The read sensor file, or ``None``.
        projection: What ``--camera-projection`` was given, or ``None``.
        fov: What ``--camera-fov`` was given, or ``None``.
        observe: What ``--camera-observe`` was given, or ``None``.

    Returns:
        ``(views, lenses)``: the views this run carries, in panel order, and the resolved lens of each.

    Raises:
        ValueError: If a flag or a file names a view the task does not carry, an angle that is not a number, or a
            projection the tier cannot draw; if the observed views disagree about their resolution; or if the file's
            block is refused where it is written into the config.
    """
    if sensor is not None:
        sensor.apply(cfg)
    # What a recording would keep, resolved before anything is built. The views are the *task config's* own — with the
    # sensor file's own written over them — which is what makes "record the cameras" one decision: a task that declares
    # no view has no camera to record, and a task that declares two gets both without the runner naming either.
    sensors = getattr(cfg, "sensors", None)
    camera_views = tuple(getattr(sensors, "views", ()) or ())
    # A re-lensed run is the task's own sensor entries with that field overwritten, here and not in `SensorsCfg`, which
    # is the same place every other command-line override lands: the *config* is what states a lens, and the flag is a
    # way of stating one. A `VIEW=` prefix states one camera's lens instead of every camera's, which is the difference
    # between "this run's cameras are fisheyes" and "the wrist camera is a fisheye and the scene camera is not".
    apply_camera_lens_flags(cfg, camera_views, projection=projection, fov=fov)
    # Which views are an *observation* is the other half of the same statement, and it is validated here for the same
    # reason: the group's shape comes from the cameras, so a view this task does not build, or two observed views whose
    # mounts disagree about their resolution, is a message rather than a scene build that ends in a traceback. The
    # environment re-derives the group before it builds the task, from this same config.
    if observe is not None:
        # Only when the flag was given: a run that says nothing about observation keeps whatever the task config or the
        # sensor file states, rather than re-roling every camera in it.
        unknown_observed = [view for view in observe if view not in camera_views]
        if unknown_observed:
            raise ValueError(
                f"--camera-observe names {unknown_observed}, which this task does not carry (its views are "
                f"{list(camera_views) or 'none'}); a camera that is never built has no frame to observe"
            )
        state_observed(cfg, observe)
    if sensors is not None:
        sensors.observation()
    # Resolved once, here, so that a lens the tier cannot draw is a message rather than a scene build's traceback. One
    # entry at a time, because the entry is what states the mount: `camera_mounts` reads the camera's whole mount off
    # it, and the run-wide lens statement is the block's own, folded in by the same call.
    return camera_views, {
        view: camera_mounts(
            (sensors.entry(view),),
            projection=sensors.projection,
            fov_deg=sensors.fov_deg,
        )[0].lens
        for view in camera_views
    }


def state_only(cfg: Any, views: Sequence[str]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Declines to build any camera for a run, keeping the statement of which views it would have carried.

    Two facts have to survive a state-only collection, and they are different halves of one run. The **scene** has to be
    the one the run was made in, so nothing but the cameras may change: the bodies, their placement, the appearance and
    the MDP are all left exactly as the config states them. The **pictures** must cost nothing, which means no sensor is
    constructed rather than a sensor whose frames are dropped — a declared view that is never read still renders on
    every control step that reads it (``tasks.cfg.SensorsCfg``), and `--no-video` therefore saves storage and not
    compute.

    What is left is the statement, which a later drawing needs: the views this run would have carried, and which of them
    would have entered the MDP as an observation group. Both travel in the run's identity, because they are what a
    rebuild has to agree with before its frames can be called frames of *this* run.

    Args:
        cfg: The task config, after its camera half was resolved and before anything is built. Modified in place.
        views: The views this run would have carried, in panel order; see :func:`resolve_cameras`.

    Returns:
        ``(declared_views, declared_observe)``: the views it would have carried, and the ones it would have observed.
    """
    declared_observe = tuple(str(name) for name in (getattr(getattr(cfg, "sensors", None), "observe", None) or ()))
    # The camera kind goes, which is both halves at once: no camera entry means `bind_sensors` constructs nothing, and
    # the observation group is derived from the entries whose role is `observe` (`SensorsCfg.observation`), so leaving
    # one behind would put a group into the spec whose frames no run could fill — an observation of zeros, which is the
    # one failure `camera_groups` exists to refuse. A kind that offers no role — the contact sensors — stays exactly as
    # the sheet stated it, because nothing here has a statement to make about one.
    cfg.sensors.drop_kind("camera")
    return tuple(str(name) for name in views), declared_observe


def parse_angle(text: str, name: str) -> float:
    """Returns a field of view from a command line.

    Args:
        text: The flag's value.
        name: What to call it in the refusal.

    Returns:
        The angle [deg].

    Raises:
        ValueError: If it is not a number. The lens' own rules — a positive angle, one the projection can represent —
            are the lens' and not this parser's.
    """
    try:
        return float(text)
    except ValueError:
        raise ValueError(f"{name} takes a field of view in degrees and was given {text!r}") from None


def read_sensor_sheet(args: argparse.Namespace, config_file: Any) -> ViewsConfigFile | None | int:
    # The camera half is read here, before anything is built, for the same reason the task config is: a file that cannot
    # be read should cost a message rather than a scene build. `read_views_config` needs no simulator either.
    sensor_file = None
    if args.sensor_config is not None:
        try:
            sensor_file = read_views_config(args.sensor_config)
        except ConfigFileError as exc:
            print(f"{exc}", file=sys.stderr)
            return 3
        # One setting, one home: a *role* is the one statement both files can make — the task sheet says what a sensor
        # *is* (`sensors.entries`: its name, kind, mount and lens) and this file says what each is *for* — so a sheet
        # whose entries state a `role` and a file that states roles are one statement written twice, and which of the two
        # would win is not something a run should have to know. A sheet that states no role is not a conflict: the
        # shipped pair splits exactly that way (`examples/configs/move-cup.yml` states the sensors and no role,
        # `examples/configs/sensors.yml` states the roles), which is what lets `examples/collect-cameras/run.sh` name
        # both.
        if config_file is not None and sensor_file.task_fields():
            entries = (config_file.settings.get("sensors", {}) or {}).get("entries") or ()
            roled = sorted(
                str(entry.get("name"))
                for entry in entries
                if isinstance(entry, Mapping) and "role" in entry
            )
            if roled:
                print(
                    f"{sensor_file.path}: a role is stated for {roled} here and in {config_file.path}; what a run does "
                    f"with a sensor is one statement, so state the role in one of the two files",
                    file=sys.stderr,
                )
                return 3
        stated = ", ".join(f"{entry.name} {entry.role}" for entry in sensor_file.block.roles)
        print(f"[run] sensor file {sensor_file.path}: {stated or 'the task defines its own sensors, and carries them'}")
    return sensor_file


def resolve_run_cameras(
    cfg: Any, sensor_file: ViewsConfigFile | None, args: argparse.Namespace
) -> tuple[tuple[str, ...], dict[str, Any]] | int:
    # The camera half: the task config's own `sensors` block, a sensor file, or the camera flags — one statement, from
    # one of the three, resolved before anything is built. See `resolve_cameras` for why each of the three is refused
    # beside another rather than merged.
    try:
        camera_views, camera_lenses = resolve_cameras(
            cfg,
            sensor=sensor_file,
            projection=args.camera_projection,
            fov=args.camera_fov,
            observe=args.camera_observe,
        )
    except ValueError as exc:
        print(f"{exc}", file=sys.stderr)
        return 3
    return camera_views, camera_lenses


def report_lens_limits(camera_lenses: Mapping[str, Any]) -> None:
    # A lens whose sensor samples past its own projection has pixels it has no ray for, and those are drawn black
    # (`hardware.sensors.camera`). Said here, before anything is built, because a frame that is a third black is a fact
    # about the run rather than something to notice in a video.
    for view, lens in camera_lenses.items():
        unreachable = limitation(lens)
        if unreachable:
            print(f"[run] camera {view}: {unreachable}")


def declared_cameras(
    camera_views: Sequence[str], cfg: Any, args: argparse.Namespace
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    # --no-camera: the views are still *stated* — a later drawing has to rebuild them — and none is built.
    declared_views, declared_observe = camera_views, tuple(
        str(name) for name in (getattr(getattr(cfg, "sensors", None), "observe", None) or ())
    )
    if not args.camera:
        declared_views, declared_observe = state_only(cfg, camera_views)
    # The views this run actually *builds*, which is what every read of the scene below has to ask for: a state-only run
    # still resolves the task's views (`resolve_cameras` is what refuses an unlensable one) and constructs none of them,
    # so `camera_views` — the declaration — is the wrong thing to look a sensor up by. The two are one value for every
    # ordinary run and this is the only place the difference exists.
    #
    # **A pad is a frame view of its own and not a camera's**, so it is here whether or not a camera backend was chosen
    # and whatever that backend is: its picture is its own renderer's (`hardware.sensors.kinds.TactileKind.frames`), and
    # a run that built its cameras with RTX records it exactly as one that built them with the tracer does. What is not
    # in this list is the *declaration* (`declared_views`), which is the camera half of the run's identity and part of
    # its spec hash — a pad's picture changes the archive and not the observation surface (`docs/04-hardware` §14.6).
    sensors = getattr(cfg, "sensors", None)
    pad_views = () if sensors is None else tuple(str(entry.name) for entry in sensors.pad_entries())
    built_views = (*camera_views, *pad_views) if args.camera else ()
    return declared_views, declared_observe, built_views


def refuse_camera_video(args: argparse.Namespace) -> int | None:
    # One statement said twice: with no camera built there is no frame to keep. Refused *here*, with the other
    # argument-level refusals and long before a scene is built, because both halves are answerable from the arguments
    # alone and neither costs a GPU to find out.
    if not args.camera and args.video is True:
        print(
            "[run] refusing the frames: --no-camera builds no camera and --video keeps what the cameras see, so the two "
            "are one statement said twice: with no camera built there is no frame to store. Drop --video (--no-camera "
            "already stops the frames), or drop --no-camera to render and keep them",
            file=sys.stderr,
        )
        return 3
    return None
