"""One camera view's presence in a recording: :class:`CameraSpec` and the paths its frames are logged at.

A view declares which of the camera kinds it recorded, how its colour frames were stored, and the lens they were
drawn through as the lens' own dictionary — so a reader describes a recording without the camera tier. It sits beside
the channel specs because a camera is not a column of a row but frames written next to one; ``recording/schema.py``
re-exports it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping

from sensetwin.learning.recording.schema_names import CAMERA_KINDS, ENCODING_JPEG, FRAME_ENCODINGS
from sensetwin.learning.recording.schema_paths import camera_path


@dataclass(frozen=True, slots=True)
class CameraSpec:
    """One camera view's presence in a recording.

    Attributes:
        view: View name, e.g. ``wrist``.
        data_types: What was logged for it, a subset of :data:`CAMERA_KINDS`.
        encoding: How its colour frames were stored, one of :data:`FRAME_ENCODINGS`. Declared for depth too, where it
            is not a choice — a depth plane is always the renderer's own float32 — so that one field describes the
            view rather than one field per data type.
        lens: The lens the frames were drawn through, as
            :meth:`~hardware.sensors.lens.LensModel.to_dict` writes it, or ``None`` for a recording that did not say.
            Stored as the lens' own dictionary rather than as a :class:`~hardware.sensors.lens.LensModel` so that a
            reader can describe a recording without the camera tier — and so that a file written by a version of the
            tier that had fewer modes still reads. What it is for: a pixel's meaning depends on the projection it was
            recorded through, so reprojecting a recording (`visualization.reproject`) or training on its frames needs
            the projection, and a dataset built from it is the one artefact that cannot recover a lens that was not
            written down.
    """

    view: str
    data_types: tuple[str, ...]
    encoding: str = ENCODING_JPEG
    lens: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.view != self.view.strip() or not self.view:
            raise ValueError(f"camera view name {self.view!r} is empty or padded")
        unknown = [name for name in self.data_types if name not in CAMERA_KINDS]
        if unknown:
            raise ValueError(f"camera view {self.view!r} declares data type(s) {unknown}, which are not in {CAMERA_KINDS}")
        if not self.data_types:
            raise ValueError(f"camera view {self.view!r} declares no data type to record")
        if self.encoding not in FRAME_ENCODINGS:
            raise ValueError(
                f"camera view {self.view!r} declares frame encoding {self.encoding!r}, which is not one of "
                f"{FRAME_ENCODINGS}"
            )
        if self.lens is not None:
            if not isinstance(self.lens, Mapping) or not all(isinstance(key, str) for key in self.lens):
                raise ValueError(
                    f"camera view {self.view!r} declares lens {self.lens!r}, which is not a mapping of names to "
                    f"values; a lens is serialized by `LensModel.to_dict` and read back by `LensModel.from_dict`"
                )
            try:
                json.dumps(dict(self.lens), allow_nan=False)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"camera view {self.view!r} declares a lens that is not JSON-serializable ({exc}); a recording's "
                    f"schema is written as text and read back, so every field of it has to survive that"
                ) from exc
            object.__setattr__(self, "lens", dict(self.lens))

    @property
    def rgb_path(self) -> str | None:
        """Entity path of its colour image for the single recorded environment, or ``None`` when it has none."""
        return None if "rgb" not in self.data_types else camera_path(self.view, "rgb")

    @property
    def depth_path(self) -> str | None:
        """Entity path of its depth plane for the single recorded environment, or ``None`` when it has none."""
        return None if "depth" not in self.data_types else camera_path(self.view, "depth")

    def rgb_path_for(self, env_index: int | None) -> str | None:
        """Entity path of one environment's colour image, or ``None`` when the view has no colour.

        Args:
            env_index: Environment, or ``None`` for the single-environment path.

        Returns:
            The entity path.
        """
        return None if "rgb" not in self.data_types else camera_path(self.view, "rgb", env_index)

    def depth_path_for(self, env_index: int | None) -> str | None:
        """Entity path of one environment's depth plane, or ``None`` when the view has no depth.

        Args:
            env_index: Environment, or ``None`` for the single-environment path.

        Returns:
            The entity path.
        """
        return None if "depth" not in self.data_types else camera_path(self.view, "depth", env_index)

    def to_dict(self) -> dict[str, Any]:
        """Returns this camera as JSON-serializable data."""
        return {
            "view": self.view,
            "data_types": list(self.data_types),
            "encoding": self.encoding,
            "lens": None if self.lens is None else dict(self.lens),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CameraSpec:
        """Rebuilds a camera from :meth:`to_dict` output."""
        lens = data.get("lens")
        return cls(
            view=str(data["view"]),
            data_types=tuple(str(name) for name in data["data_types"]),
            encoding=str(data.get("encoding", ENCODING_JPEG)),
            lens=None if lens is None else dict(lens),
        )
