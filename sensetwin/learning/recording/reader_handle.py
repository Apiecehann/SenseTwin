"""The handle a reading hands back: arrays, an episode log, and the file's own schema.

:class:`Recording` is what everything above this package speaks — the dataset projection, the viewer's replay, an
analysis — so it is a file of its own: :func:`recording.reader.read_recording` builds one, and a module that
constructs a :class:`Recording` cannot be the module that defines it without the two importing each other.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator, Mapping

import numpy as np

from sensetwin.learning.recording.schema import ENCODING_RAW, ROLE_DIAGNOSTIC, EpisodeEvent, RecordingError, RunSchema


class Recording:
    """One ``.rrd``, read back: the schema, the step timeline, and every channel aligned to it.

    Attributes:
        path: The file this was read from.
        schema: What the file says it holds, from its own static schema document.
        identity: The run's own description: everything it logged statically about itself — its identity document and,
            when the run got that far, its task's spec hash and observation groups.
        steps: ``(N,)`` int64 control step indices, one per row, ascending and contiguous.
        channels: Entity path to ``(N, environments, width)`` float64 values, for every channel the schema names. A
            row holds every environment's value flattened environment-major, so the split is undone here rather than by
            each consumer; a diagnostic of the recorded environment alone has one "environment" on that axis, which is
            what the schema's scope says.
        events: Episodes that closed, in the order they closed, each carrying the step it ended on.
        images: View name to one entry per **recorded environment**, each a tuple of that environment's stored frames,
            one per row: JPEG bytes under ``jpeg``, the renderer's own ``height * width * 3`` bytes under ``raw``.
        depth: View name to ``(N, height, width)`` float32 metres, for the views that recorded depth.
        hdr: View name to one float32 ``(N, height, width, 3)`` radiance
            array per recorded environment, for diagnostic HDR products.
        entities: Every entity path the file holds, sorted — including any the schema does not name, which is what
            makes a recording a place to put an analysis' own channels.
        sizes: View name to ``(height, width)``, for the views whose frames come with a size — which is every view
            stored raw or with depth, and no view stored as a JPEG, whose size is only in its header.
        row_index: ``(N, environments, 1)`` int64, each row's index within its own episode, or ``None`` when the
            recording carries no such column. It is what makes an episode a *run of rows* that a reader can check rather
            than a length it has to trust (`export.readers.recording`).
    """

    def __init__(
        self,
        *,
        path: Path,
        schema: RunSchema,
        identity: Mapping[str, Any],
        steps: np.ndarray,
        channels: Mapping[str, np.ndarray],
        events: tuple[EpisodeEvent, ...],
        images: Mapping[str, tuple[bytes, ...]],
        depth: Mapping[str, np.ndarray],
        hdr: Mapping[str, tuple[np.ndarray, ...]],
        entities: tuple[str, ...],
        sizes: Mapping[str, tuple[int, int]] | None = None,
        row_index: np.ndarray | None = None,
    ) -> None:
        self.path = path
        self.schema = schema
        self.identity = dict(identity)
        self.steps = steps
        self.channels = dict(channels)
        self.events = events
        self.images = dict(images)
        self.depth = dict(depth)
        self.hdr = dict(hdr)
        self.entities = entities
        self.sizes = dict(sizes or {})
        self.row_index = row_index

    @property
    def rows(self) -> int:
        """Number of rows read [-]. """
        return int(self.steps.size)

    @property
    def num_envs(self) -> int:
        """Environments each row carries [-]. """
        return int(self.schema.num_envs)

    @property
    def fps(self) -> float:
        """Control rate the rows were recorded at [Hz]. """
        return float(self.schema.fps)

    @property
    def env_index(self) -> int:
        """Which environment the camera frames are of [-]. """
        return int(self.schema.env_index)

    @property
    def diagnostics(self) -> dict[str, np.ndarray]:
        """Every diagnostic channel, by entity path.

        Each is ``(N, environments, width)`` like any other channel; the ones the schema scopes to the recorded
        environment carry a single value on that axis, and :meth:`diagnostic` is the accessor that says so.
        """
        return {
            channel.path: self.channels[channel.path]
            for channel in self.schema.channels
            if channel.role == ROLE_DIAGNOSTIC
        }

    def diagnostic(self, path: str) -> np.ndarray:
        """Returns one diagnostic's values as ``(N, width)``, checked against what the schema declares it is.

        Args:
            path: Entity path of the diagnostic.

        Returns:
            The values, one row per control step.

        Raises:
            RecordingError: If the recording has no such channel, or it is not a diagnostic.
        """
        entry = self.schema.channel_by_path(path) if path in self.channels else None
        if entry is None:
            raise RecordingError(f"this recording has no channel at {path!r}; it holds {sorted(self.channels)}")
        if entry.role != ROLE_DIAGNOSTIC:
            raise RecordingError(
                f"{path} is a {entry.role} channel and not a diagnostic; a diagnostic is what an analysis attached "
                f"({sorted(self.diagnostics)})"
            )
        if entry.per_environment:
            raise RecordingError(
                f"{path} carries a value for every environment and not for the recorded one, so it is "
                f"{self.channels[path].shape} rather than (rows, width); read it through `channel`"
            )
        return self.channels[path][:, 0, :]

    @property
    def views(self) -> tuple[str, ...]:
        """Camera views that carry colour frames, in the order the schema names them."""
        return tuple(camera.view for camera in self.schema.cameras if camera.view in self.images)

    def channel(self, path: str) -> np.ndarray:
        """Returns one channel's ``(rows, environments, width)`` values.

        Args:
            path: Entity path.

        Returns:
            The values.

        Raises:
            RecordingError: If the recording holds no such channel, naming the ones it does.
        """
        try:
            return self.channels[path]
        except KeyError:
            raise RecordingError(f"this recording has no channel at {path!r}; it holds {sorted(self.channels)}") from None

    def block(self, name: str) -> np.ndarray:
        """Returns the channel of one named block, e.g. ``privileged.cup_pos_in_base``.

        Args:
            name: Block name, as the schema calls it.

        Returns:
            The block's ``(rows, environments, width)`` values.

        Raises:
            RecordingError: If no channel has that block name, naming the ones that do.
        """
        try:
            channel = self.schema.channel(name)
        except KeyError as exc:
            raise RecordingError(str(exc.args[0])) from None
        return self.channel(channel.path)

    def encoding(self, view: str) -> str:
        """Returns how a view's colour frames were stored.

        Args:
            view: Camera view name.

        Returns:
            One of :data:`~recording.schema.FRAME_ENCODINGS`.

        Raises:
            RecordingError: If the recording has no such view, naming the ones it has.
        """
        try:
            return self.schema.camera(view).encoding
        except KeyError as exc:
            raise RecordingError(str(exc.args[0])) from None

    @property
    def frame_envs(self) -> int:
        """How many environments' frames every row holds [-]. """
        return int(self.schema.frame_envs)

    def frame_axis(self, env_id: int) -> int | None:
        """Returns where one environment's frames are on the recording's environment axis, or ``None``.

        The axis is not always the environment index, and the two cases are the recorder's own
        (:meth:`recording.recorder.RunRecorder._frame_envs`): a recording that kept **one** world's frames kept
        :attr:`env_index`'s and stored them alone, so they sit at axis 0 whatever that world's index is; a recording that
        kept several kept the first :attr:`frame_envs` worlds, and their axis is their index. A recording that kept no
        frames for an environment is ``None`` rather than an axis that would hand back somebody else's picture.

        Args:
            env_id: Environment index [-].

        Returns:
            The axis index, from 0 to :attr:`frame_envs` - 1, or ``None`` when this environment's frames were not kept.
        """
        if self.frame_envs == 1:
            return 0 if int(env_id) == self.env_index else None
        return int(env_id) if 0 <= int(env_id) < self.frame_envs else None

    def episode_rows(self, event: EpisodeEvent) -> slice:
        """Returns the rows one episode's closing line claims.

        **An episode's rows are the rows it counted**: the closing line names the step the episode ended on and how long
        it was, and the rows are that many up to and including it. This is the arithmetic the dataset projection is built
        on (``export.readers.recording``), kept here because the row timeline is this class's — and *checked* there and
        not here, against the recording's own ``episodes/row`` column: a dataset whose actions belong to somebody else's
        states is an error nothing downstream can see, while a picture that shows the wrong window is one a person
        notices.

        Args:
            event: An episode's closing line, as :attr:`events` holds it.

        Returns:
            The slice of :attr:`steps` the episode's rows are.

        Raises:
            RecordingError: If the episode is longer than the rows before the step it ended on, so the slice would reach
                in front of the file.
        """
        end = self.row_of(event.step)
        start = end - int(event.length) + 1
        if start < 0:
            span = f"{int(self.steps.min())}..{int(self.steps.max())}" if self.rows else "nothing"
            raise RecordingError(
                f"an episode that ends at step {event.step} and is {event.length} step(s) long reaches before the first "
                f"row this recording holds, whose steps are {span}"
            )
        return slice(start, end + 1)

    def encoded(self, view: str, index: int, env: int = 0) -> bytes:
        """Returns one row's frame of one environment, as it is stored.

        This is the accessor for a consumer that wants to *copy* a frame — a dataset's video encoder, a file writer —
        because it pays for no decode and keeps whatever the recording kept.

        Args:
            view: Camera view name.
            index: Row index [-].
            env: Which of the recorded environments [-], from 0 to :attr:`frame_envs` - 1.

        Returns:
            The stored bytes.

        Raises:
            RecordingError: If the view has no colour frames, the index is not a row, or the environment is not one the
                recording kept.
        """
        frames = self._env_frames(view, env)
        if not 0 <= index < len(frames):
            raise RecordingError(f"view {view!r} has {len(frames)} frame(s) and row {index} was asked for")
        return frames[index]

    def frame(self, view: str, index: int, env: int = 0) -> np.ndarray:
        """Returns one row's frame of one environment as pixels: ``(height, width, 3)`` uint8.

        The same array whichever way it was stored, and the same one for every world that was recorded — so a caller
        that wants one world's video reads one world's frames and does not have to know which worlds are in the file.

        Args:
            view: Camera view name.
            index: Row index [-].
            env: Which of the recorded environments [-], from 0 to :attr:`frame_envs` - 1.

        Returns:
            The frame.

        Raises:
            RecordingError: If the view has no colour frames, the index is not a row, or the stored bytes are not a
                frame of the size their own format declares.
        """
        blob = self.encoded(view, index, env)
        if self.encoding(view) == ENCODING_RAW:
            size = self.sizes.get(view)
            if size is None:
                raise RecordingError(f"view {view!r} is stored raw and declares no size to read its bytes at")
            height, width = size
            expected = height * width * 3
            if len(blob) != expected:
                raise RecordingError(
                    f"view {view!r} holds a raw frame of {len(blob)} byte(s) where its format says {height}x{width}x3 "
                    f"({expected} bytes)"
                )
            return np.frombuffer(blob, dtype=np.uint8).reshape(height, width, 3)
        try:
            import io

            from PIL import Image  # noqa: PLC0415 - only a JPEG frame needs decoding
        except ImportError as exc:  # pragma: no cover - Pillow is a dependency of the camera tier
            raise RecordingError(f"decoding a recorded frame needs Pillow, which is not importable: {exc}") from exc
        with Image.open(io.BytesIO(blob)) as image:
            return np.asarray(image.convert("RGB"), dtype=np.uint8)

    def hdr_frame(
        self, view: str, index: int, env: int = 0
    ) -> np.ndarray:
        """Returns one row's float32 HDR radiance image."""
        selected = self._env_hdr(view, env)
        if not 0 <= index < len(selected):
            raise RecordingError(
                f"view {view!r} has {len(selected)} HDR row(s) and row "
                f"{index} was asked for"
            )
        return selected[index]

    def _env_hdr(
        self, view: str, env: int
    ) -> np.ndarray:
        """Return one view's HDR rows for one recorded environment."""
        images = self.hdr.get(view)
        if images is None:
            raise RecordingError(
                f"this recording has no HDR images for view {view!r}; "
                f"it has {sorted(self.hdr)}"
            )
        if not 0 <= int(env) < self.frame_envs:
            raise RecordingError(
                f"there is no recorded environment {env} in view {view!r}"
            )
        return images[int(env)]

    def frames(self, view: str, env: int = 0) -> Iterator[np.ndarray]:
        """Yields every row's frame of a view and one environment, in row order.

        Args:
            view: Camera view name.
            env: Which of the recorded environments [-].

        Yields:
            ``(height, width, 3)`` uint8 frames.
        """
        for index in range(self.rows):
            yield self.frame(view, index, env)

    def _env_frames(self, view: str, env: int) -> tuple[bytes, ...]:
        """Returns one view's stored frames for one environment.

        Args:
            view: Camera view name.
            env: Which of the recorded environments [-].

        Returns:
            The frames, one per row.

        Raises:
            RecordingError: If the view is not in the recording, or the environment is not one it kept.
        """
        frames = self.images.get(view)
        if frames is None:
            raise RecordingError(f"this recording has no colour frames for view {view!r}; it has {sorted(self.images)}")
        if not 0 <= int(env) < self.frame_envs:
            raise RecordingError(
                f"this recording holds {self.frame_envs} environment(s)' frames, so there is no environment {env} in "
                f"view {view!r}; a run that kept one world's frames is asked for environment 0"
            )
        return frames[int(env)]

    def frame_size(self, view: str, index: int = 0) -> tuple[int, int]:
        """Returns a view's frame size as ``(height, width)``.

        A depth plane and a raw frame know their own size from what was recorded beside them; a JPEG frame is measured
        from its header, which is the only place its size exists — an encoded image carries bytes and a media type and
        nothing else.

        Args:
            view: Camera view name.
            index: Row whose frame to measure [-], read only when the view has no recorded size.

        Returns:
            Height and width in pixels.

        Raises:
            RecordingError: If the view is not in the recording, or its frame cannot be read.
        """
        planes = self.depth.get(view)
        if planes is not None and planes.shape[0]:
            return int(planes.shape[1]), int(planes.shape[2])
        if view in self.sizes:
            return self.sizes[view]
        blob = self.encoded(view, index)
        try:
            import io

            from PIL import Image  # noqa: PLC0415 - only needed to measure a JPEG frame
        except ImportError as exc:  # pragma: no cover - Pillow is a dependency of the camera tier
            raise RecordingError(f"measuring a recorded frame needs Pillow, which is not importable: {exc}") from exc
        with Image.open(io.BytesIO(blob)) as image:
            width, height = image.size
        return int(height), int(width)

    def episodes_of(self, env_id: int) -> tuple[EpisodeEvent, ...]:
        """Returns one environment's episodes, in the order they closed.

        Args:
            env_id: Environment index.

        Returns:
            Its episodes.
        """
        return tuple(event for event in self.events if event.env_id == int(env_id))

    def row_of(self, step: int) -> int:
        """Returns the position of one control step in :attr:`steps`.

        Args:
            step: Control step index [-].

        Returns:
            Its row index.

        Raises:
            RecordingError: If no row was recorded at that step.
        """
        found = np.flatnonzero(self.steps == int(step))
        if found.size:
            return int(found[0])
        span = f"{int(self.steps.min())}..{int(self.steps.max())}" if self.rows else "nothing"
        raise RecordingError(f"no row was recorded at step {step}; this recording holds steps {span}")
