"""The built model's rows: reading them, and writing a paint into them.

:func:`shape_rows` is a whole model read once and held, :func:`map_rows` narrows it to the rows a map can land on;
:func:`write_paint` is the one write that needs no tracer state beyond the model. It is separate because a row is what
a draw matches against, and what a paint, a map and the sky are all aimed at.
"""

from __future__ import annotations

from collections.abc import Sequence

from sensetwin.sensors.vision.appearance_state import PaintState, ShapeRow, TracerAppearance


def shape_rows(appearance: TracerAppearance) -> tuple[ShapeRow, ...]:
    """Returns every shape of the built model as a row: its index, its world, its label and its colour.

    Read once per environment and held: a paint write **rewrites** these rows, so a reader that re-read them per episode
    would jitter the colour it wrote last time and drift rather than draw about the authored one.

    Args:
        appearance: The live tracer state.

    Returns:
        One row per shape, in model order.
    """
    model = appearance.model
    labels = list(getattr(model, "shape_label", None) or [])
    worlds = model.shape_world.numpy() if model.shape_world is not None else []
    colours = model.shape_color.numpy() if model.shape_color is not None else []
    rows = []
    for index, label in enumerate(labels):
        world = int(worlds[index]) if index < len(worlds) else -1
        colour = tuple(float(channel) for channel in colours[index]) if index < len(colours) else (1.0, 1.0, 1.0)
        rows.append(ShapeRow(index=index, world=world, label=str(label), colour=colour))
    return tuple(rows)


def map_rows(appearance: TracerAppearance) -> tuple[ShapeRow, ...]:
    """Returns the rows the tracer can sample a **map** on: a mesh that carries per-vertex UVs.

    Read off the context rather than off the meshes, because it is the renderer that decides: it builds one mesh-data
    entry per mesh with UVs or normals, and the shading pass returns white for a shape whose row points at none. A
    primitive is never in this set — the tracer samples a texture on a ``PLANE`` or a ``MESH`` — which is why a map aimed
    at the table or at a cup has nowhere to land and is refused where the draw is stated.

    Args:
        appearance: The live tracer state.

    Returns:
        One row per shape that has a UV set, in model order.
    """
    ids = appearance.context.shape_mesh_data_ids
    if ids is None:
        return ()
    samplable = {index for index, value in enumerate(ids.numpy()) if int(value) >= 0}
    return tuple(row for row in shape_rows(appearance) if row.index in samplable)


def write_paint(appearance: TracerAppearance, painted: Sequence[PaintState]) -> None:
    """Writes painted colours into the model's per-shape colour rows.

    The write is one assignment of the whole array rather than a row at a time: on a CUDA device ``.numpy()`` is a host
    copy, so an edit to it reaches nothing until it is assigned back, and the array is small (117 rows for two
    environments, 32 per environment once the robot's visual meshes are counted).

    Args:
        appearance: The live tracer state.
        painted: The rows to write. A row's index must be one of :func:`shape_rows`.
    """
    if not painted:
        return
    model = appearance.model
    colours = model.shape_color.numpy()
    for row in painted:
        colours[row.index] = row.colour
    model.shape_color.assign(colours)
