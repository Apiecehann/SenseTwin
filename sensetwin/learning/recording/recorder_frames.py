"""Writing a step's camera frames: the recorder's picture half.

``FramesMixin`` holds :meth:`~recording.recorder.RunRecorder.log_cameras` and the helpers it stores a frame through,
including the two ways a colour frame is encoded. It is separate so the encoding decision and the array shape it is
checked against are read in one place; ``_pair`` is the module's own reader of what a caller handed a view.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from sensetwin.learning.recording.schema import CameraSpec, ENCODING_RAW, RecordingError


class FramesMixin:
    def log_cameras(self, frames: Mapping[str, Any]) -> int:
        """Writes the camera frames of the recorded environment, at the step most recently logged.

        Args:
            frames: View name to ``(rgb, depth)``. ``rgb`` is ``(num_envs, height, width, 3)`` uint8 and ``depth`` is
                ``(num_envs, height, width)`` float32 in metres, or ``None`` where a view's depth is not recorded.
                Only the environments the recording keeps are written.

        Returns:
            The step the frames were written at [-].

        Raises:
            RecordingError: If no row has been logged, a view is missing from *frames*, a frame has the wrong shape for
                its view, or depth was declared for more than one environment — a depth plane is one value per pixel and
                a recording of every world's would be a second image per world for no question this repository asks.
        """
        self._check_open()
        if self._index == 0:
            raise RecordingError("no row has been logged, so there is no step for a frame to belong to")
        step = self._index - 1
        self._set_time(step)
        for camera in self.schema.cameras:
            if camera.view not in frames:
                raise RecordingError(
                    f"camera view {camera.view!r} was not read, so its frames cannot be written; this step read "
                    f"{sorted(frames)}"
                )
            rgb, depth = _pair(frames[camera.view], camera.view)
            for env in self._frame_envs():
                # One environment's frames go on the plain path and several go on one entity each: rerun cannot log a
                # batch of images on one entity, and the single-world path is what every existing recording holds.
                single = None if self.schema.frame_envs == 1 else env
                if camera.rgb_path_for(single) is not None:
                    self._stream.log(camera.rgb_path_for(single), self._image(self._colour(rgb, camera, env)))
                    self._frames += 1
                if camera.depth_path_for(single) is not None:
                    if depth is None:
                        raise RecordingError(
                            f"camera view {camera.view!r} records depth and this step read none; a frame the recording "
                            f"declared and did not get is refused rather than left out"
                        )
                    if self.schema.frame_envs > 1:
                        raise RecordingError(
                            f"camera view {camera.view!r} records depth and this recording keeps "
                            f"{self.schema.frame_envs} environment(s)' frames; depth is a plane per world and every "
                            f"world's would be a second image per world, so a multi-environment recording is colour only"
                        )
                    self._stream.log(
                        camera.depth_path_for(single), self._rr.DepthImage(self._plane(depth, camera, env), meter=1.0)
                    )
        return step

    def _colour(self, rgb: Any, camera: CameraSpec, env_index: int) -> np.ndarray:
        """Returns one environment's colour frame as ``(height, width, 3)`` uint8.

        Args:
            rgb: ``(num_envs, height, width, 3)``.
            camera: Which view.
            env_index: Which world.

        Returns:
            The frame.

        Raises:
            RecordingError: If the array cannot be a colour frame of this run.
        """
        frame = np.asarray(rgb)
        if frame.ndim != 4 or frame.shape[0] != self.schema.num_envs or frame.shape[-1] != 3:
            raise RecordingError(
                f"the colour frames of camera view {camera.view!r} are {tuple(frame.shape)}; a run of "
                f"{self.schema.num_envs} environment(s) sends (environments, height, width, 3)"
            )
        if frame.dtype != np.uint8:
            raise RecordingError(
                f"the colour frames of camera view {camera.view!r} are {frame.dtype}; an image is 8-bit per channel"
            )
        return np.ascontiguousarray(frame[env_index])

    def _plane(self, depth: Any, camera: CameraSpec, env_index: int) -> np.ndarray:
        """Returns one environment's depth plane as ``(height, width)`` float32 in metres.

        Args:
            depth: ``(num_envs, height, width)``.
            camera: Which view.
            env_index: Which world.

        Returns:
            The plane.

        Raises:
            RecordingError: If the array cannot be a depth plane of this run.
        """
        plane = np.asarray(depth)
        if plane.ndim != 3 or plane.shape[0] != self.schema.num_envs:
            raise RecordingError(
                f"the depth frames of camera view {camera.view!r} are {tuple(plane.shape)}; a run of "
                f"{self.schema.num_envs} environment(s) sends (environments, height, width)"
            )
        return np.ascontiguousarray(plane[env_index].astype(np.float32))

    def _frame_envs(self) -> tuple[int, ...]:
        """Returns which environments' frames each row holds.

        One world's are ``env_index``'s — the world a diagnostic scoped to the recording is of too, so the frames and
        the plan beside them are the same world. Several are the first ``frame_envs`` worlds, which is what makes a
        dataset able to give every episode of a wave a video.

        Returns:
            The environment indices, in the order they are written.
        """
        if self.schema.frame_envs == 1:
            return (self.env_index,)
        return tuple(range(self.schema.frame_envs))

    def _image(self, frame: np.ndarray) -> Any:
        """Wraps one colour frame the way this recording stores colour frames.

        Args:
            frame: ``(height, width, 3)`` uint8.

        Returns:
            Rerun's encoded-image archetype for a JPEG recording, its plain image archetype for a raw one.

        Raises:
            RecordingError: If the frames are JPEG and the image library is not importable, naming the package.
        """
        if self.encoding == ENCODING_RAW:
            # The renderer's own bytes, handed to rerun as a dense image: no encode, so the frame in the file is the
            # frame the camera produced, and a reader gets the same array back without decoding anything.
            return self._rr.Image(frame)
        return self._encoded_jpeg(frame)

    def _encoded_jpeg(self, frame: np.ndarray) -> Any:
        """Encodes one frame as JPEG and wraps it as rerun's encoded-image archetype.

        Args:
            frame: ``(height, width, 3)`` uint8.

        Returns:
            The archetype.

        Raises:
            RecordingError: If the image library is not importable, naming the package.
        """
        try:
            import io

            from PIL import Image  # noqa: PLC0415 - only the JPEG path needs it
        except ImportError as exc:  # pragma: no cover - Pillow is a dependency of the camera tier
            raise RecordingError(f"recording camera frames needs Pillow, which is not importable: {exc}") from exc
        buffer = io.BytesIO()
        Image.fromarray(frame).save(buffer, format="JPEG", quality=self.quality, subsampling=0)
        return self._rr.EncodedImage(contents=buffer.getvalue(), media_type="image/jpeg")


def _pair(value: Any, view: str) -> tuple[Any, Any]:
    """Returns a ``(rgb, depth)`` pair from what a caller handed over.

    Args:
        value: A ``(rgb, depth)`` pair, or the rgb frame alone.
        view: The view's name, for a message.

    Returns:
        The pair, with depth ``None`` when only a colour frame was handed over.

    Raises:
        RecordingError: If the value is neither.
    """
    if isinstance(value, tuple) and len(value) == 2:
        return value[0], value[1]
    if isinstance(value, np.ndarray) or hasattr(value, "shape"):
        return value, None
    raise RecordingError(
        f"camera view {view!r} was handed a {type(value).__name__}; a frame is (rgb, depth) or an rgb array"
    )
