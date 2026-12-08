"""Compose the observer montage: camera tiles and, when present, tactile tiles.

The layout is a function of the presented views and the tactile pads, not of a
frame's shape. Camera frames must already be at the tile size; only a tactile
pad is fitted into its tile, because a pad's grid is a sensor grid and not a
camera grid. The module is pure, so the layout and composition are testable
without a renderer.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

__all__ = [
    "BACKGROUND",
    "MontageLayout",
    "MontageTile",
    "camera_label",
    "compose_montage",
    "montage_layout",
    "tactile_label",
]

BACKGROUND: tuple[int, int, int] = (18, 20, 25)
"""The montage's empty-tile colour."""

_CAMERA_LABELS: dict[str, str] = {
    "scene": "Scene Camera",
    "wrist": "Wrist Camera",
    "wrist_left": "Wrist Left",
    "wrist_right": "Wrist Right",
}

_TACTILE_LABELS: dict[str, str] = {
    "left": "Left Tactile",
    "right": "Right Tactile",
    "screen_left_l": "Screen Left L",
    "screen_left_r": "Screen Left R",
    "screen_right_l": "Screen Right L",
    "screen_right_r": "Screen Right R",
}


@dataclass(frozen=True, slots=True)
class MontageTile:
    """One tile: what it is, where it starts, and the label it carries."""

    kind: str
    name: str
    label: str
    x: int
    y: int
    width: int
    height: int


@dataclass(frozen=True, slots=True)
class MontageLayout:
    """The whole montage: its size, its grid, and its tiles."""

    width: int
    height: int
    columns: int
    rows: int
    tile_width: int
    tile_height: int
    tiles: tuple[MontageTile, ...]

    def describe(self) -> dict[str, object]:
        """Returns the JSON-able layout a preview records."""
        return {
            "width": self.width,
            "height": self.height,
            "columns": self.columns,
            "rows": self.rows,
            "tile": [self.tile_width, self.tile_height],
            "tiles": [
                {
                    "kind": tile.kind,
                    "name": tile.name,
                    "label": tile.label,
                    "rect": [
                        tile.x,
                        tile.y,
                        tile.width,
                        tile.height,
                    ],
                }
                for tile in self.tiles
            ],
        }


def montage_layout(
    camera_views: Sequence[str],
    pad_names: Sequence[str],
    tile_width: int,
    tile_height: int,
) -> MontageLayout:
    """Returns the observer montage layout for its views and pads.

    Cameras occupy the first row, pads the second. The grid is as wide as the
    larger group, so a task with more pads than cameras keeps every pad and
    leaves a blank camera tile rather than dropping a picture.

    Args:
        camera_views: Camera view names, in panel order.
        pad_names: Tactile pad names, in panel order.
        tile_width: One tile's width [px].
        tile_height: One tile's height [px].

    Returns:
        The layout.
    """
    cameras = tuple(str(view) for view in camera_views)
    pads = tuple(str(name) for name in pad_names)
    columns = max(len(cameras), len(pads), 1)
    rows = 2 if pads else 1
    tiles = [
        MontageTile(
            "camera",
            view,
            camera_label(view),
            column * tile_width,
            0,
            tile_width,
            tile_height,
        )
        for column, view in enumerate(cameras)
    ]
    tiles.extend(
        MontageTile(
            "tactile",
            name,
            tactile_label(name),
            column * tile_width,
            tile_height,
            tile_width,
            tile_height,
        )
        for column, name in enumerate(pads)
    )
    return MontageLayout(
        width=columns * tile_width,
        height=rows * tile_height,
        columns=columns,
        rows=rows,
        tile_width=tile_width,
        tile_height=tile_height,
        tiles=tuple(tiles),
    )


def compose_montage(
    camera_frames: Mapping[str, np.ndarray],
    tactile_frames: Mapping[str, np.ndarray] | None,
    layout: MontageLayout,
) -> np.ndarray:
    """Composes one montage frame from the observer and tactile frames.

    Args:
        camera_frames: One ``(tile_height, tile_width, 3)`` frame per camera.
        tactile_frames: One pad frame per tactile tile, or ``None``.
        layout: The layout to fill.

    Returns:
        The composed ``(height, width, 3)`` uint8 frame.

    Raises:
        ValueError: If a camera frame is not the tile size. A camera frame is
            not resized; a mismatch means the render statement and the montage
            disagree.
    """
    canvas = Image.new("RGB", (layout.width, layout.height), BACKGROUND)
    tactile = tactile_frames or {}
    for tile in layout.tiles:
        if tile.kind == "camera":
            _paste_camera(canvas, tile, camera_frames.get(tile.name))
        else:
            _paste_tactile(canvas, tile, tactile.get(tile.name))
        _draw_label(canvas, tile)
    return np.asarray(canvas, dtype=np.uint8)


def _paste_camera(
    canvas: Image.Image,
    tile: MontageTile,
    frame: np.ndarray | None,
) -> None:
    """Pastes a camera frame without resizing it."""
    if frame is None:
        return
    array = np.asarray(frame, dtype=np.uint8)
    expected = (tile.height, tile.width, 3)
    if array.shape != expected:
        raise ValueError(
            f"camera {tile.name!r} is {array.shape} and the montage tile is "
            f"{expected}; the observer render statement and the montage "
            "layout disagree"
        )
    canvas.paste(Image.fromarray(array), (tile.x, tile.y))


def _paste_tactile(
    canvas: Image.Image,
    tile: MontageTile,
    frame: np.ndarray | None,
) -> None:
    """Fits a pad frame into its tile, preserving the pad's aspect."""
    if frame is None:
        return
    array = np.asarray(frame, dtype=np.uint8)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(
            f"tactile {tile.name!r} is {array.shape}; a pad frame is "
            "(height, width, 3)"
        )
    source = Image.fromarray(array)
    scale = min(
        tile.width / source.width,
        tile.height / source.height,
    )
    size = (
        max(1, round(source.width * scale)),
        max(1, round(source.height * scale)),
    )
    fitted = source.resize(size, Image.Resampling.BILINEAR)
    left = tile.x + (tile.width - size[0]) // 2
    top = tile.y + (tile.height - size[1]) // 2
    canvas.paste(fitted, (left, top))


def _draw_label(canvas: Image.Image, tile: MontageTile) -> None:
    """Draws a tile's label on a dark strip."""
    draw = ImageDraw.Draw(canvas)
    text = tile.label
    box = draw.textbbox((0, 0), text)
    width = box[2] - box[0]
    height = box[3] - box[1]
    draw.rectangle(
        [tile.x + 6, tile.y + 6, tile.x + 14 + width, tile.y + 14 + height],
        fill=(10, 12, 16),
    )
    draw.text(
        (tile.x + 10, tile.y + 10),
        text,
        fill=(232, 238, 248),
    )


def camera_label(view: str) -> str:
    """Returns the label one camera view carries."""
    return _CAMERA_LABELS.get(view, view.replace("_", " ").title())


def tactile_label(name: str) -> str:
    """Returns the label one tactile pad carries."""
    return _TACTILE_LABELS.get(name, name.replace("_", " ").title())
