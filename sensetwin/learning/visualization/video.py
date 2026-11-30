"""Module 07 — the camera video: the frames a run's cameras saw, written as videos.

Since Module 11 exists this is the *derived* artefact and not the recording. A run writes one `.rrd` holding its rows and
its camera frames (`docs/11-recording`), and a video is something a person or a paper wants out of that file:
`tools/video_from_recording.py` reads a recording back and writes one video per view plus a side-by-side one, by way of
the :class:`CameraRecorder` here. The same recorder is still fed live **sensors** by the camera diagnostic
(`tools/diag_camera.py`), which is the one caller that watches the renderer rather than a file.

**The views of one row are one picture, whatever drew them**, and they are not all the same size: a camera's frame is the
mount's own resolution, and a pad's is the ray cast its own renderer makes on its own grid, which a run records beside the
cameras' (`docs/04-hardware` §14.6). So the side-by-side is laid out at one height by :func:`panel_frame` rather than
concatenated as it comes, and the panel of a run that records two 480x270 cameras and two 64x64 pads is **1472x270**.

**It is fed; it does not render, and it does not read recordings.** The frames come from
:func:`hardware.sensors.camera.frames_from_sensor`— the sensor's own reader, because *reading a frame is what makes the
renderer run* — and a frame handed to :meth:`CameraRecorder.capture_frames` is an array: so the whole path from a
recorded `.rrd` to an mp4 is testable without a GPU, and the *cost* of a recording stays a property of the task config
rather than of a flag here. Measured on the run itself at 4 environments with both views, the same collect command takes
**106.2 ms** per control step when its frames are read and **101.3 ms** when they are not, two runs each way
— **0.6 ms per camera per environment** at 16 and 64 environments, which is `docs/04-hardware` §4's read.

**One tiled sensor over every environment, one environment's frames kept.** Every world in a vectorised scene is
rendered whether or not a person watches it, so :data:`DEFAULT_VIDEO_ENV` chooses which world's frames are *written* and
not which worlds are drawn — a 64-environment evaluation writes one 22-second video, not sixty-four. Which world is in
the video is in the manifest, because a video of an unlabelled environment is a video of nothing in particular.

**RGB, and only RGB.** The cameras also produce depth and the renderer can produce normals, albedo and segmentation.
A person watches rgb, and a video is a picture: depth is a value per pixel that a codec destroys, so the writer refuses
to guess and is fed only the three-channel frame.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from sensetwin.sensors.vision.camera import frames_from_sensor
from sensetwin.learning.visualization.gallery import PANEL_PART
from sensetwin.learning.visualization.software import BACKGROUND

__all__ = [
    "DEFAULT_VIDEO_ENV",
    "PANEL_FILE",
    "RECORDED_DATA_TYPES",
    "VIDEO_SUBDIR",
    "CameraRecorder",
    "mp4_writer",
    "panel_frame",
]

DEFAULT_VIDEO_ENV: int = 0
"""Which environment's frames a recording keeps [-]. See the module docstring."""

VIDEO_SUBDIR: str = "video"
"""The directory a run's videos are written into, beside its other artefacts [-].

A directory rather than loose files next to ``run.json`` for the reason the datasets have one: a set of videos is one
artefact with several parts, and the manifest names them. It is a *tool's* output now, not a run's: the run writes
``recording.rrd`` at its root, and this directory is what ``tools/video_from_recording.py`` fills.
"""

PANEL_FILE: str = f"{PANEL_PART}.mp4"
"""The side-by-side recording's file name when nothing prefixes it; written only when a recording has more than one view.

The panel's *part* is :data:`visualization.gallery.PANEL_PART`, because a trial's panel is named like its views —
``<stem>-panel.mp4`` — and one word for the part is what keeps the manifest, the file and the gallery page agreeing.
"""

RECORDED_DATA_TYPES: tuple[str, ...] = ("rgb",)
"""The output kinds a recording writes [-].

A video is rgb. The camera tier also renders depth, and depth is deliberately not here: it is a value per pixel that a
dataset wants and a codec destroys, so it is read through
:func:`hardware.sensors.camera.frames_from_sensor` by whoever wants a number rather than a picture.
"""


def mp4_writer(path: Path, fps: float) -> Any:
    """Opens an mp4 writer for one video.

    ``macro_block_size=1`` is the writer's own default turned off, and it is load-bearing rather than tidy: the default
    takes each frame up to a multiple of 16 and **resamples** it, which is how a 960x540 recording once came back as
    960x544 with its seam four columns out (`docs/07-visualization` §8). It is the setting `tools/render_video.py`,
    `visualization.video.CameraRecorder` and `tools/track_from_recording.py` all write with, which is why it is public:
    three callers with one writer's own trap in common should not each carry a copy of the fix.

    Args:
        path: File to write.
        fps: Frames per second the video is stamped with.

    Returns:
        An open imageio writer; the caller appends frames and closes it.
    """
    import imageio.v2 as imageio

    return imageio.get_writer(str(path), fps=float(fps), macro_block_size=1)


def panel_frame(
    frames: Mapping[str, np.ndarray],
    *,
    background: tuple[int, int, int] = BACKGROUND,
) -> np.ndarray:
    """Returns the row's frames laid out left to right at one height, in the mapping's own order.

    One row's frames are one picture of one instant, and they are not all the same size: a camera's frame is its mount's
    resolution (480x270 on the shipped task) and a pad's is the ray cast its own renderer makes on the pad's own grid
    (64x64), which a run records beside the cameras' (`docs/04-hardware` §14.6). Concatenating them as they come cannot
    join them at all, so the **tallest** frame sets the panel's height and a shorter one is drawn at the largest **whole
    number** of panel pixels per frame pixel that fits — ``height // frame height`` — and centred on the background.

    *A whole number, and that is the point rather than tidiness.* A frame is a grid of samples, and at a whole factor a
    frame pixel stays a square block of panel pixels: the cast's own pixels are still one per sample, so a reader can
    count them. At 2.5x they are alternately two and three wide and every feature is off the grid it was cast at, and a
    stretch to the panel's height would move every pixel off both. That is the reason `tools/render_video_pads.pad_panel`
    scales a pad picture by a whole factor and :func:`visualization.software.side_by_side` centres a panel instead of
    stretching it, and this is the same rule in the one place the two kinds meet. Measured on that pair, a 64x64 pad is
    drawn at 4 panel pixels per frame pixel and 256x256 in a 270-tall panel: letterboxed by 7 rows top and bottom, and
    the row of two cameras and two pads is **1472x270** (`tests/visualization/test_video.py`).

    A frame that is already the tallest is drawn as it is — no scale, no letterbox — so the panel of a run whose views are
    all cameras is byte-identical to the concatenation it has always been, and a camera view is never resampled.

    Args:
        frames: View name to ``(height, width, 3)`` ``uint8`` frame, in panel order: the first name lands leftmost.
        background: The colour a letterbox band is filled with [-]. The same colour
            :func:`visualization.software.side_by_side` fills its seams with, so a panel's padding and a drawn panel's
            seam are one word.

    Returns:
        The composite, ``(height of the tallest frame, the sum of the drawn widths, 3)`` ``uint8``.

    Raises:
        ValueError: If no frame was given — a panel is two views or more, and a picture of nothing is not one.
    """
    if not frames:
        raise ValueError("panel_frame needs at least one frame; this one was given none")
    height = max(int(frame.shape[0]) for frame in frames.values())
    drawn: list[np.ndarray] = []
    for frame in frames.values():
        factor = max(1, height // int(frame.shape[0]))
        drawn.append(frame.repeat(factor, axis=0).repeat(factor, axis=1) if factor > 1 else frame)
    composite = np.full(
        (height, sum(int(frame.shape[1]) for frame in drawn), 3), background, dtype=np.uint8
    )
    left = 0
    for frame in drawn:
        top = (height - int(frame.shape[0])) // 2
        composite[top : top + frame.shape[0], left : left + frame.shape[1]] = frame
        left += int(frame.shape[1])
    return composite


class CameraRecorder:
    """Writes what a run's views saw, one video per view plus one side-by-side.

    A view is not necessarily a camera: a pad's frame is its own renderer's picture (:func:`panel_frame` lays the two
    out together), and a caller holding one already read hands it in through :meth:`capture_frames` — which is what the
    runner does, reading each view through its own kind. :meth:`capture` is the live *camera* path.

    The recorder is fed either a live *sensor* (:meth:`capture`) or an already-read *frame* (:meth:`capture_frames`), and
    grows its files as it goes: writers are opened on the first frame and frames are appended rather than held, so a
    660-step recording costs one frame of memory per writer instead of six hundred — the same frames held as arrays
    would be **256 MB** of rgb at 480x270, and the videos they encode to are **0.40 MB** (wrist 0.25, scene 0.15) with a
    0.37 MB side-by-side on top.

    Args:
        path: Directory the videos are written into; created if it does not exist.
        views: View names, in panel order; the leftmost panel is the first name. Empty is refused — a recording of no
            views is a file that cannot exist.
        fps: Frames per second the videos are stamped with [-]. The caller passes the run's control rate, because one
            frame is written per control step.
        env_index: Which environment's frames to keep [-]; see :data:`DEFAULT_VIDEO_ENV`.
        panel: Whether to also write the views side by side as :data:`PANEL_FILE`. The frames of a row are laid out at
            one height by :func:`panel_frame`, so a recording whose views are not all the same size — a camera's frame
            beside a pad's — still has a panel.
        prefix: What each file's name starts with [-]. Empty — the default — writes ``wrist.mp4``, ``scene.mp4`` and
            ``panel.mp4``, which is what one video of one run wants; a trial's own stem writes
            ``seed-001043-failed-wrist.mp4`` and so on beside the other trials of the same run
            (:mod:`visualization.gallery`, and ``tools/video_from_recording.py --per-episode``). The directory is shared
            because a set of trials is one artefact: a person sorting that directory by name is sorting the run.
        writer_factory: Opens a video file; ``None`` uses an mp4 writer through imageio. Injectable so the recording
            logic can be tested without a codec.

    Raises:
        ValueError: If ``views`` is empty or names the same view twice, or if ``env_index`` is negative.
    """

    def __init__(
        self,
        path: str | Path,
        views: Sequence[str],
        *,
        fps: float = 30.0,
        env_index: int = DEFAULT_VIDEO_ENV,
        panel: bool = True,
        prefix: str = "",
        writer_factory: Callable[[Path, float], Any] | None = None,
    ) -> None:
        if not views:
            raise ValueError("a recording needs at least one camera view; this one was given none")
        if len(set(views)) != len(views):
            raise ValueError(f"a view is recorded once, but {list(views)} names one twice")
        if env_index < 0:
            raise ValueError(f"env_index must be an environment index, not {env_index}")
        self.path = Path(path)
        self.views = tuple(views)
        self.fps = float(fps)
        self.env_index = int(env_index)
        self.panel = bool(panel)
        self.prefix = str(prefix)
        self._writer_factory = writer_factory or mp4_writer
        self._writers: dict[str, Any] = {}
        self._panel_writer: Any | None = None
        self._panel_note: str | None = None
        self._panel_size: tuple[int, int] | None = None
        self._panel_view_sizes: dict[str, list[int]] = {}
        self._frames = 0
        self._height: int | None = None
        self._width: int | None = None
        self._closed = False
        self._manifest: dict[str, Any] | None = None

    # ------------------------------------------------------------------ recording

    @property
    def frames(self) -> int:
        """How many frames have been captured [-].

        Returns:
            The frame count.
        """
        return self._frames

    @property
    def closed(self) -> bool:
        """Whether the recording has been finished and its files closed [-].

        Returns:
            ``True`` once :meth:`close` has run.
        """
        return self._closed

    def capture(self, sensors: Mapping[str, Any]) -> dict[str, np.ndarray]:
        """Reads one frame from every view and appends it to that view's video.

        Every view is read before anything is written, so a mapping that cannot be recorded (a view with no sensor, or a
        frame with fewer environments than :attr:`env_index`) leaves the videos as they were rather than one frame
        ahead.

        Args:
            sensors: View name to camera sensor. A camera is what this reads; a view of another kind is read by that
                kind and handed in through :meth:`capture_frames`.

        Returns:
            The frames that were written, ``(h, w, 3)`` ``uint8`` each, keyed by view.

        Raises:
            RuntimeError: If the recording is already closed.
            ValueError: If a view has no sensor, or its frame has no environment :attr:`env_index`.
        """
        frames: dict[str, np.ndarray] = {}
        for view in self.views:
            if view not in sensors:
                raise ValueError(
                    f"view {view!r} was asked for and no sensor was given for it; got {', '.join(sorted(sensors))}"
                )
            rgb, _depth = frames_from_sensor(sensors[view])
            if rgb.shape[0] <= self.env_index:
                raise ValueError(
                    f"view {view!r} returned {rgb.shape[0]} environment(s), so there is no environment "
                    f"{self.env_index} to record"
                )
            frames[view] = np.ascontiguousarray(rgb[self.env_index])
        return self.capture_frames(frames)

    def capture_frames(self, frames: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Appends one already-read frame per view to that view's video.

        The entry point for frames that did not come from a live sensor — a recording read back
        (``tools/video_from_recording.py``), or a test with no GPU. The frames are the recording's, so nothing here
        knows or cares which of the two they are. A live sensor is read by
        :meth:`capture`, through the sensor's own reader.

        Args:
            frames: View name to ``(h, w, 3)`` ``uint8`` frame, one per view in :attr:`views`.

        Returns:
            The frames that were written, keyed by view.

        Raises:
            RuntimeError: If the recording is already closed.
            ValueError: If a view has no frame, or a frame is not an image.
        """
        if self._closed:
            raise RuntimeError(f"this recording is closed; captured {self._frames} frame(s)")
        checked: dict[str, np.ndarray] = {}
        for view in self.views:
            if view not in frames:
                raise ValueError(
                    f"view {view!r} was asked for and no frame was given for it; got {', '.join(sorted(frames))}"
                )
            frame = np.asarray(frames[view])
            if frame.ndim != 3 or frame.shape[-1] != 3:
                raise ValueError(f"view {view!r} was handed a {tuple(frame.shape)} frame; a frame is (h, w, 3)")
            checked[view] = np.ascontiguousarray(frame.astype(np.uint8, copy=False))
        for view, frame in checked.items():
            self._writer(view).append_data(frame)
        self._height, self._width = (int(size) for size in checked[self.views[0]].shape[:2])
        self._frames += 1
        self._append_panel(checked)
        return checked

    def close(self) -> dict[str, Any]:
        """Finishes every video and returns the manifest describing what was written.

        Idempotent: closing twice returns the manifest the first close built, which is what lets a caller close the
        recording on the normal path and again on an exception path without having to know which one it is on.

        Returns:
            The manifest: the views, the frame size and count, the frame rate, which environment was kept, and one
            entry per written file with its size in bytes. The panel's entry also carries the panel's own size and the
            size of each view's frame, since a panel need not be the concatenation of equal frames
            (:func:`panel_frame`). A recording that captured nothing has an empty ``files`` — nothing is opened until
            there is a frame to put in it.
        """
        if self._closed:
            assert self._manifest is not None  # set together with `_closed`
            return self._manifest
        for writer in self._writers.values():
            writer.close()
        if self._panel_writer is not None:
            self._panel_writer.close()
        self._closed = True
        files = {
            view: self._entry(self.path / self._name(view))
            for view in self.views
            if view in self._writers
        }
        panel = None
        if self._panel_writer is not None:
            assert self._panel_size is not None  # set together with `_panel_writer`
            panel = {
                "views": list(self.views),
                "width": self._panel_size[0],
                "height": self._panel_size[1],
                # What each view's own frame was, as `[width, height]`: the panel's height over one of these, rounded
                # down, is the whole-number factor `panel_frame` drew it at.
                "view_sizes": dict(self._panel_view_sizes),
                **self._entry(self.path / self._name(PANEL_PART)),
            }
        self._manifest = {
            "views": list(self.views),
            "data_types": list(RECORDED_DATA_TYPES),
            "width": self._width,
            "height": self._height,
            "fps": self.fps,
            "env_index": self.env_index,
            "frames": self._frames,
            "seconds": round(self._frames / self.fps, 3) if self.fps > 0.0 else None,
            "files": files,
            "panel": panel,
            "note": self._panel_note,
        }
        return self._manifest

    def __enter__(self) -> "CameraRecorder":
        """Enters the context manager.

        Returns:
            This recorder.
        """
        return self

    def __exit__(self, *exc_info: Any) -> None:
        """Closes the recording, on the way out of a ``with`` block.

        Args:
            *exc_info: Exception information, ignored: the frames captured before a failure are still worth watching.
        """
        self.close()

    def __repr__(self) -> str:
        """Returns a debug representation.

        Returns:
            The representation.
        """
        return f"CameraRecorder({self.path}, views={list(self.views)!r}, frames={self._frames})"

    # ------------------------------------------------------------------ internals

    def _writer(self, view: str) -> Any:
        """Returns the open writer for a view, opening it on first use."""
        if view not in self._writers:
            self.path.mkdir(parents=True, exist_ok=True)
            self._writers[view] = self._writer_factory(self.path / self._name(view), self.fps)
        return self._writers[view]

    def _name(self, part: str) -> str:
        """Returns what one view's — or the panel's — file is called, prefix and all."""
        return f"{self.prefix}{part}.mp4"

    def _append_panel(self, frames: Mapping[str, np.ndarray]) -> None:
        """Appends the side-by-side frame, or records why there is none.

        The layout is :func:`panel_frame`'s, so a row of a camera and a pad is a panel like any other; what is left to
        refuse here is a recording that has nothing to lay out beside anything, which is one view.
        """
        if not self.panel or self._panel_note is not None:
            return
        if len(frames) < 2:
            self._panel_note = "one view, so the recording is the video"
            return
        panel = panel_frame(frames)
        if self._panel_writer is None:
            self.path.mkdir(parents=True, exist_ok=True)
            self._panel_writer = self._writer_factory(self.path / self._name(PANEL_PART), self.fps)
            # The panel's own size, and what each view was drawn at inside it: a reader of the manifest can tell the
            # panel of four equal views from the 1472x270 one a camera and a pad make without opening the video.
            self._panel_size = (int(panel.shape[1]), int(panel.shape[0]))
            self._panel_view_sizes = {
                view: [int(frame.shape[1]), int(frame.shape[0])] for view, frame in frames.items()
            }
        self._panel_writer.append_data(panel)

    def _entry(self, path: Path) -> dict[str, Any]:
        """Returns one file's manifest entry.

        A file that was never opened — a recording with no frames, or a view whose writer failed — is reported with
        ``bytes: 0`` rather than left out, so a reader can tell "not written" from "written and empty".
        """
        return {
            "file": path.name,
            "bytes": int(path.stat().st_size) if path.exists() else 0,
        }
