"""The maps a surface can wear: the generated patterns, the texture table and its read-backs.

:func:`map_image` draws a pattern, :func:`write_texture` uploads the table a draw asked for, and :func:`read_texture`
with :func:`texture_table` is the read-back a test or a diagnostic needs. It is separate from the rig because a texture
is per shape row, and because it is the one subject of this tier that uploads image data.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sensetwin.sensors.vision.appearance_state import MAP_PATTERNS, MapState, TracerAppearance


def map_image(pattern: str, *, size: int = 64, squares: int = 8) -> Any:
    """Returns a generated map's pixels: an ``(size, size, 4)`` ``uint8`` array with an opaque alpha.

    The generated counterpart of an asset's own map, so a draw can vary a surface without a file per variation. Each
    pattern is a *multiplier* in ``[0, 1]`` (:data:`MAP_PATTERNS`), which is why none of them has a colour: the surface's
    hue is its colour row, and a map only takes light away from it.

    Args:
        pattern: One of :data:`MAP_PATTERNS` except ``"asset"``, which is a map that already exists.
        size: Edge of the image [px], at least 2.
        squares: Squares or bands across the periodic patterns [-], at least 1. Ignored by ``"gradient"``.

    Returns:
        The image, ``(size, size, 4)``, ``uint8``.

    Raises:
        ValueError: For an unknown pattern, ``"asset"``, or a size or square count outside its domain — all of them
            statements about a map that no tracer could sample.
    """
    import numpy as np

    if pattern not in MAP_PATTERNS:
        raise ValueError(f"map pattern must be one of {list(MAP_PATTERNS)}, got {pattern!r}")
    if pattern == "asset":
        raise ValueError('"asset" is not a generated map: it is the map the shape\'s own asset binds')
    if int(size) < 2:
        raise ValueError(f"a generated map is at least 2 px an edge, got {size!r}")
    if int(squares) < 1:
        raise ValueError(f"a pattern is at least 1 square across, got {squares!r}")

    pixels = np.zeros((int(size), int(size), 4), dtype=np.uint8)
    pixels[:, :, 3] = 255
    if pattern == "gradient":
        ramp = (np.linspace(0.0, 1.0, int(size)) * 255.0).astype(np.uint8)
        pixels[:, :, :3] = ramp[None, :, None]
        return pixels

    block = max(int(size) // int(squares), 1)
    rows = np.arange(int(size))[:, None] // block
    cols = np.arange(int(size))[None, :] // block
    on = (rows + cols) % 2 == 0 if pattern == "checker" else cols % 2 == 0
    pixels[:, :, :3] = np.where(on, 255, 0)[:, :, None]
    return pixels


def write_texture(appearance: TracerAppearance, maps: Sequence[MapState]) -> None:
    """Writes every shape's map into the tracer's texture table, replacing whatever was there.

    The table is written **whole**, for the reason the light rig is: ``shape_texture_ids`` is one row per shape and the
    table is what those rows index, so a writer that edited one row would leave every other row pointing into a table it
    does not own. A row the draw names takes its drawn map, and **every other row keeps the map its own asset binds** —
    which is why a draw that states nothing changes no frame, the property the scene's own test measures.

    ``mesh_data`` and ``shape_mesh_data_ids`` are deliberately **not** written: they are the UV sets the renderer built
    from the meshes themselves, and nothing at run time can give a mesh UVs it does not carry. A map asked for on a shape
    with no UV set is refused here instead, because the tracer returns white for it and the setting would never land.

    Args:
        appearance: The live tracer state.
        maps: The rows to draw, in any order. A row's index must be one of :func:`shape_rows`.

    Raises:
        ValueError: If a row is asked for a map and cannot sample one — it has no UV set (every primitive, and the
            reference cup's meshes), or it was drawn with ``image=None`` and its asset binds no map at all.
    """
    import warp as wp
    from newton._src.sensors.warp_raytrace.types import TextureData

    model = appearance.model
    device = appearance.device
    sources = list(getattr(model, "shape_source", None) or [])
    labels = list(getattr(model, "shape_label", None) or [])
    mesh_ids = appearance.context.shape_mesh_data_ids
    mesh_ids = mesh_ids.numpy() if mesh_ids is not None else []
    drawn = {int(state.index): state for state in maps}

    entries: list[Any] = []
    indices: list[int] = [-1] * len(sources)
    uploads: dict[Any, Any] = {}
    shared: dict[Any, int] = {}

    def add(key: Any, pixels: Any, repeat: Sequence[float]) -> int:
        pair = (key, (float(repeat[0]), float(repeat[1])))
        if pair not in shared:
            # The image is uploaded once per key and the *entry* once per (image, tiling): a texture is megabytes and a
            # tiling is two floats, so 32 environments that tile one map the same way share one upload.
            if key not in uploads:
                uploads[key] = _warp_texture(pixels, device)
            entry = TextureData()
            entry.texture = uploads[key]
            entry.repeat = wp.vec2f(pair[1][0], pair[1][1])
            entries.append(entry)
            shared[pair] = len(entries) - 1
        return shared[pair]

    def named(index: int) -> str:
        return str(labels[index]) if index < len(labels) else f"shape {index}"

    for index, source in enumerate(sources):
        state = drawn.get(index)
        if state is None:
            # Not named by the draw: it keeps the map its own asset binds, if it binds one.
            path = getattr(source, "texture", None)
            if not path:
                continue
            indices[index] = add(("file", str(path)), _image_pixels(str(path)), (1.0, 1.0))
            continue

        if index >= len(mesh_ids) or int(mesh_ids[index]) < 0:
            raise ValueError(
                f"a map was drawn for {named(index)}, which carries no UV set: the tracer samples a texture on a mesh "
                f"with per-vertex UVs and returns white for everything else, so the map would never land"
            )
        if state.image is None:
            path = getattr(source, "texture", None)
            if not path:
                raise ValueError(
                    f"{named(index)} was drawn with its asset's own map and its asset binds none; state a generated "
                    f"pattern instead"
                )
            indices[index] = add(("file", str(path)), _image_pixels(str(path)), state.repeat)
            continue
        indices[index] = add(("image", id(state.image)), state.image, state.repeat)

    context = appearance.context
    context.texture_data = wp.array(entries, dtype=TextureData, device=device)
    context.shape_texture_ids = wp.array(indices, dtype=wp.int32, device=device)


def read_texture(appearance: TracerAppearance) -> tuple[int, ...]:
    """Returns the texture-table index of every shape, in model order; ``-1`` is a shape with no map.

    The read-back a test or a diagnostic needs, and the counterpart of :func:`read_light_rig`: what a run *stated* and
    what the tracer *samples* are two statements, and this is the second one.

    Args:
        appearance: The live tracer state.

    Returns:
        One index per shape of the built model.
    """
    ids = appearance.context.shape_texture_ids
    return tuple(int(value) for value in ids.numpy()) if ids is not None else ()


def texture_table(appearance: TracerAppearance) -> tuple[tuple[float, float], ...]:
    """Returns each texture-table entry's UV tiling [-], in table order.

    The one field of a drawn map that is neither the image nor a table index, so it is the one a caller can read back to
    check that a tiling draw landed where it meant to.

    Args:
        appearance: The live tracer state.

    Returns:
        One ``(u, v)`` pair per entry of the tracer's texture array.
    """
    table = appearance.context.texture_data
    if table is None:
        return ()
    return tuple(
        (float(entry["repeat"][0]), float(entry["repeat"][1])) for entry in table.numpy()
    )


def _image_pixels(path: str) -> Any:
    """Returns an image file's pixels as an ``(h, w, 4)`` ``uint8`` array, loaded the renderer's own way.

    Newton's loader and its normalisation, because the table this writes has to hold the same *kind* of object as the one
    the render context builds from the model: a map normalised differently is sampled as different colours.

    Raises:
        ValueError: If the file cannot be read as an image.
    """
    import numpy as np
    from newton.utils import load_texture, normalize_texture

    pixels = load_texture(path)
    if pixels is None:
        raise ValueError(f"could not read the map {path!r}")
    pixels = normalize_texture(pixels, require_channels=True)
    return pixels if pixels.dtype == np.uint8 else pixels.astype(np.uint8, copy=False)


def _warp_texture(pixels: Any, device: Any) -> Any:
    """Returns a ``wp.Texture2D`` over an ``(h, w, 4)`` ``uint8`` image, built the way the renderer builds its own.

    The four arguments that are not the pixels are the ones the renderer sets and the tracer assumes — linear filtering,
    wrapping, normalised coordinates and four channels. A texture built with other conventions is sampled at other
    coordinates than the UVs the mesh carries, which reads as a scrambled surface rather than as an error.

    Raises:
        ValueError: If the image is not ``(h, w, 4)`` — the channel layout the tracer's sampler unpacks.
    """
    import numpy as np
    import warp as wp

    array = np.ascontiguousarray(pixels, dtype=np.uint8)
    if array.ndim != 3 or array.shape[2] != 4:
        raise ValueError(f"a map is an (h, w, 4) uint8 image; got shape {array.shape}")
    return wp.Texture2D(
        array,
        filter_mode=wp.TextureFilterMode.LINEAR,
        address_mode=wp.TextureAddressMode.WRAP,
        normalized_coords=True,
        dtype=wp.uint8,
        num_channels=4,
        device=device,
    )
