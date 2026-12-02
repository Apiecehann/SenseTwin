"""What a recording's path names, and the frames one row of a video is made of.

Which views are written, which lens each is viewed through and one row's frames of one environment: the reading half of
``tools/video_from_recording.py``, beside the sibling that writes. Locating the recording itself
(:func:`recording_path`) belongs here too, because every reader of it starts from a path and not from a file.
"""

from __future__ import annotations

from pathlib import Path

from sensetwin.sensors.vision.lens import LensModel
from sensetwin.learning.recording import RECORDING_SUFFIX, RecordingError
from sensetwin.runtime.runner.lens_options import lens_from_options
from sensetwin.learning.visualization.reproject import reproject


def recording_path(candidate: Path) -> Path:
    """Returns the recording a path names, whether it names the file or the directory holding it.

    Args:
        candidate: A ``.rrd`` file, or a directory containing one.

    Returns:
        The file.

    Raises:
        RecordingError: If neither is a recording, naming what a directory was searched for.
    """
    if candidate.is_dir():
        inside = candidate / f"recording{RECORDING_SUFFIX}"
        if not inside.exists():
            raise RecordingError(
                f"{candidate} holds no recording{RECORDING_SUFFIX}; a run directory holds the one file a run writes, "
                f"and it holds {sorted(path.name for path in candidate.iterdir())}"
            )
        return inside
    return candidate


def reprojected_views(recording, options: dict) -> dict:
    """Returns the target lens for each view the flags re-project, keyed by view.

    A view is re-projected only when a flag asks for it: with no flags this returns nothing and the frames are written
    as recorded, which is the behaviour every caller of this tool had before it could re-project. The output resolution
    defaults to the *recorded* frame size, so a re-projection of an unchanged field of view is a check on the projection
    rather than a resampling.

    Args:
        recording: The recording, whose schema states each view's lens.
        options: The lens flags, as :func:`tools.lens_options.lens_from_options` takes them, plus ``width`` and
            ``height`` — either of which may be ``None`` for the view's own.

    Returns:
        View name to the lens its frames are to be viewed through.

    Raises:
        RecordingError: If a flag asks for a projection and the recording does not say which lens its frames came
            through — the one case where a re-projection would be a guess, since a projection cannot be recovered from a
            picture.
    """
    settings = dict(options)
    width = settings.pop("width", None)
    height = settings.pop("height", None)
    asked = any(settings.get(name) is not None for name in settings)
    if not asked:
        return {}
    targets: dict[str, LensModel] = {}
    for camera in recording.schema.cameras:
        if camera.view not in recording.views:
            continue
        if camera.lens is None:
            raise RecordingError(
                f"this recording does not say which lens the {camera.view!r} frames were drawn through, so they cannot "
                f"be viewed through another one: a projection cannot be recovered from a picture. Record again with the "
                f"lens (tools/run_task.py writes it), or write the videos as recorded by dropping the lens flags"
            )
        recorded_height, recorded_width = recording.frame_size(camera.view)
        targets[camera.view] = lens_from_options(
            LensModel.from_dict(camera.lens),
            width=int(recorded_width if width is None else width),
            height=int(recorded_height if height is None else height),
            **settings,
        )
    return targets


def video_views(recording, views: list[str] | None) -> list[str]:
    """Returns the views to write, checked against the ones the recording has.

    Args:
        recording: The recording, whose schema states the views its cameras wrote.
        views: The views a caller named, or ``None`` for every view the recording has colour frames for.

    Returns:
        The views, in the order given.

    Raises:
        RecordingError: If the recording has no colour frames at all, or a named view is not one of its.
    """
    wanted = list(views) if views else list(recording.views)
    if not wanted:
        raise RecordingError(
            f"{recording.path} holds no colour frames, so there is no video to write; it recorded "
            f"{[camera.view for camera in recording.schema.cameras] or 'no camera view'} "
            f"(see docs/11-recording §4)"
        )
    missing = [view for view in wanted if view not in recording.views]
    if missing:
        raise RecordingError(f"{recording.path} has no colour frames for {missing}; it has {list(recording.views)}")
    return wanted


def row_frames(recording, wanted: list[str], targets: dict, index: int, env: int) -> dict:
    """Returns one row's frames of one environment, viewed through the target lenses when there are any.

    Args:
        recording: The recording, read.
        wanted: The views to read.
        targets: View name to the lens to view it through; empty writes the frames as recorded.
        index: Row index [-].
        env: Which of the recorded environments' frames, i.e. the recording's own axis [:meth:`Recording.frame_axis`].

    Returns:
        View name to the frame.
    """
    frames = {view: recording.frame(view, index, int(env)) for view in wanted}
    for view, target in targets.items():
        if view in frames:
            frames[view] = reproject(frames[view], LensModel.from_dict(recording.schema.camera(view).lens), target)
    return frames
