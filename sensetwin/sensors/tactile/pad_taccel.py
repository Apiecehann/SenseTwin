"""Taccel's own form of the pad asset: a binary legacy VTK mesh plus a pickle of its masks and markers.

The import path a conversion goes through and a run never does, because the asset is worth keeping while the format is
not — it is read once into :func:`~sensetwin.sensors.pad_io.write_pad`'s form.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np

from sensetwin.sensors.tactile.pad_mesh import PadFabrication, PadGrid, PadMesh, PadRig


# ------------------------------------------------------------------------------------------------------------
# Taccel's own form of the same asset: the import path, read once by a conversion and never by a run.
# ------------------------------------------------------------------------------------------------------------

_VTK_KINDS: dict[str, str] = {
    "double": "f8",
    "float": "f4",
    "int": "i4",
    "unsigned_int": "u4",
    "long": "i8",
    "long_long": "i8",
    "vtktypeint64": "i8",
    "vtktypeint32": "i4",
    "short": "i2",
    "unsigned_short": "u2",
    "char": "i1",
    "signed_char": "i1",
    "unsigned_char": "u1",
}
"""The legacy VTK type words this reader knows [-], mapped to a numpy kind character.

``vtktypeint64`` and ``vtktypeint32`` are the two a VTK 5.1 writer emits for a connectivity array, and ``long`` is the
word that means the same thing in a file an older writer produced.
"""

_VTK_TETRA: int = 10
"""VTK's cell type for a linear tetrahedron [-]."""


def read_taccel_pad(
    vtk_path: str | Path,
    fabrication_path: str | Path | None = None,
    *,
    grid: PadGrid | None = None,
    name: str = "",
) -> PadRig:
    """Reads Taccel's own pad asset — a binary legacy VTK plus a pickle of masks — into a rig [-].

    The import path, and it exists because the *asset* is worth keeping while the format is not: Taccel's `.vtk` is read
    by ``pyvista`` and its ``.pkl`` holds ``pyvista`` array objects, so neither is something this framework may depend
    on at run time. A conversion runs this once and writes :func:`write_pad`'s form.

    **Only ``coat_mask`` is read, never ``coat_mask_surf``.** The two are the same word over two different arrays —
    the body's vertices and the *surface* mesh's — and on the shipped pad they even have the same length, so reading
    the wrong one produces a coat that looks plausible. The body mask is the one this format states.

    Args:
        vtk_path: Taccel's ``pad_maxv=<resolution>.vtk``.
        fabrication_path: Its ``.pkl``, or ``None`` for the sibling file of the same stem.
        grid: The grid the rig is read at, or ``None`` for :class:`PadGrid`'s own defaults.
        name: The rig's name, or ``""`` for the file's stem.

    Returns:
        The rig, validated by :class:`PadRig` like any other.

    Raises:
        ValueError: If the mesh has no tetrahedral cells, or the pickle is not a fabrication file.
    """
    vtk_path = Path(vtk_path)
    vertices, tets = _read_legacy_vtk(vtk_path)
    fabrication = _read_taccel_fabrication(
        Path(fabrication_path) if fabrication_path is not None else vtk_path.with_suffix(".pkl")
    )
    if "stick_mask" not in fabrication or "coat_mask" not in fabrication:
        raise ValueError(
            f"{vtk_path.with_suffix('.pkl')} is not a pad fabrication file: it states "
            f"{sorted(fabrication)} and a pad is read from `stick_mask` and `coat_mask`"
        )
    return PadRig(
        name=name or vtk_path.stem,
        source=f"{vtk_path.name} ({len(vertices)} vertices, {len(tets)} tets)",
        mesh=PadMesh(vertices=vertices, tets=tets),
        fabrication=PadFabrication(
            stick=np.asarray(fabrication["stick_mask"], dtype=bool).reshape(-1),
            coat=np.asarray(fabrication["coat_mask"], dtype=bool).reshape(-1),
            marker_faces=np.asarray(fabrication.get("marker_vert_idx", []), dtype=np.int32).reshape(-1, 3),
            marker_barycentric=np.asarray(fabrication.get("marker_bc_coords", []), dtype=np.float64).reshape(-1, 3),
            max_volume=None if "max_v" not in fabrication else float(fabrication["max_v"]),
            target_volume=None if "target_v" not in fabrication else float(fabrication["target_v"]),
        ),
        grid=grid if grid is not None else PadGrid(),
    )


class _PyvistaArray(np.ndarray):
    """A stand-in for ``pyvista.core.pyvista_ndarray``, which is an ndarray that keeps a pointer to its dataset.

    Taccel's fabricator writes ``surf_mesh.points`` into its pickle, and that is a ``pyvista`` array — so
    ``pickle.load`` raises ``ModuleNotFoundError: No module named 'pyvista'`` on a machine without ``pyvista``, which
    is every machine this framework runs on. The mask's *values* are a plain array; only the class is pyvista's, so
    :func:`_read_taccel_fabrication` resolves the name to this and the load succeeds.
    """

    def __array_finalize__(self, obj: Any) -> None:
        """Keeps nothing from the source array, because a ``pyvista`` array's own state is not read here."""
        return None


class _FabricationUnpickler(pickle.Unpickler):
    """Reads a fabrication pickle whose array class is ``pyvista``'s, without ``pyvista`` [-].

    One name is substituted and every other global resolves normally, so a pickle that reached for something else is
    still the loader's own business rather than this class's.
    """

    def find_class(self, module: str, name: str) -> Any:
        """Returns the substitution for ``pyvista_ndarray``, or the global the pickle actually names."""
        if name == "pyvista_ndarray":
            return _PyvistaArray
        return super().find_class(module, name)


def _read_taccel_fabrication(path: Path) -> dict[str, Any]:
    """Returns the mapping a Taccel fabrication pickle holds [-], with ``pyvista``'s array class substituted."""
    with path.open("rb") as handle:
        stated = _FabricationUnpickler(handle).load()
    if not isinstance(stated, dict):
        raise ValueError(f"{path} is a pad fabrication file and holds a {type(stated).__name__}, not a mapping")
    return stated


def _read_legacy_vtk(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Returns ``(vertices, tets)`` from a legacy VTK unstructured grid [-].

    Handles both the ASCII and the binary form, and the binary form's two cell layouts: the plain one, where the
    connectivity array carries each cell's own point count, and the one a VTK 5.1 writer emits, where the counts are in
    a separate ``OFFSETS`` array and the connectivity is in a ``CONNECTIVITY`` array of its own. Binary data is
    big-endian, which is what makes a little-endian read of it look like text.

    Args:
        path: The file.

    Returns:
        ``(vertices, tets)``: ``(n, 3)`` float64 [m] and ``(m, 4)`` int32 [-].

    Raises:
        ValueError: If the file is not a legacy VTK unstructured grid, or holds no tetrahedral cells.
    """
    raw = path.read_bytes()
    position = [0]

    def take_line() -> str:
        while True:
            end = raw.find(b"\n", position[0])
            if end < 0:
                raise ValueError(f"{path} ends before its last section did")
            text = raw[position[0] : end].decode("ascii", "replace").strip()
            position[0] = end + 1
            if text:
                return text

    def take_values(count: int, kind: str) -> np.ndarray:
        dtype = np.dtype(_VTK_KINDS[kind])
        if ascii_file:
            pieces = raw[position[0] :].split(None, count)
            if len(pieces) < count:
                raise ValueError(f"{path} ends {count - len(pieces)} values before its last section did")
            tail = len(pieces[count]) if len(pieces) > count else 0
            position[0] = len(raw) - tail
            return np.array([float(piece) for piece in pieces[:count]], dtype=dtype)
        values = np.frombuffer(raw, dtype=dtype.newbyteorder(">"), count=count, offset=position[0])
        position[0] += count * dtype.itemsize
        return values.astype(dtype)

    if not raw.startswith(b"# vtk DataFile"):
        raise ValueError(f"{path} is not a legacy VTK file (it does not open with a `# vtk DataFile` line)")
    take_line()
    take_line()
    form = take_line().upper()
    dataset = take_line().upper()
    if not dataset.startswith("DATASET UNSTRUCTURED_GRID"):
        raise ValueError(f"{path} holds `{dataset}`, and a pad's body is an UNSTRUCTURED_GRID")
    ascii_file = form == "ASCII"
    if not ascii_file and form != "BINARY":
        raise ValueError(f"{path} states `{form}`, and a legacy VTK file is ASCII or BINARY")

    # A VTK 5.1 writer splits the cell array into OFFSETS and CONNECTIVITY and states the type of each; an older one
    # writes a single array whose values are a per-cell point count followed by that cell's indices, and its CELL_TYPES
    # is a bare `int`. Both layouts are read, and which cells are tetrahedra is decided by the *cell types* rather than
    # by a cell's length — a four-point cell is not a tetrahedron until the file says it is.
    vertices: np.ndarray | None = None
    connectivity: np.ndarray | None = None
    starts: np.ndarray | None = None
    types: np.ndarray | None = None
    while True:
        try:
            line = take_line()
        except ValueError:
            break
        words = line.split()
        head = words[0].upper()
        if head == "POINTS":
            count, kind = int(words[1]), words[2].lower()
            vertices = take_values(count * 3, kind).reshape(count, 3).astype(np.float64)
        elif head == "CELLS":
            count, size = int(words[1]), int(words[2])
            data_at = position[0]
            nxt = take_line()
            words = nxt.split()
            if words[0].upper() == "OFFSETS":
                offsets = take_values(count, words[1].lower())
                # The array is one entry per cell *plus a last one* saying where the connectivity ends, so a writer
                # may have counted either — the file this was written against says `CELLS 233` for 232 cells. A
                # binary block is followed by a newline and a keyword, so one byte tells the two apart rather than a
                # guess that would silently shorten the last cell.
                if not ascii_file and raw[position[0] : position[0] + 1] != b"\n":
                    offsets = np.append(offsets, take_values(1, words[1].lower()))
                connection = take_line().split()
                if connection[0].upper() != "CONNECTIVITY":
                    raise ValueError(f"{path} states OFFSETS and then `{' '.join(connection)}`, not CONNECTIVITY")
                connectivity = take_values(size, connection[1].lower())
                starts = offsets[:-1]
                spans = np.diff(offsets)
            else:
                # The plain layout: one connectivity array whose values are a per-cell point count and then that
                # cell's indices. The whole array is read from where `CELLS` ended — the probe above consumed the
                # first line of it, and in ASCII that line holds the first cell's own values.
                position[0] = data_at
                flat = take_values(size, "int")
                spans, cells = [], []
                at = 0
                while at < flat.size:
                    span = int(flat[at])
                    spans.append(span)
                    cells.append(flat[at + 1 : at + 1 + span])
                    at += span + 1
                if len(cells) != count:
                    raise ValueError(f"{path} states {count} cells and writes {len(cells)}")
                spans = np.asarray(spans, dtype=np.int64)
                connectivity = np.concatenate(cells) if cells else np.zeros(0, dtype=np.int64)
                # `starts` is a cell's first index in the *connectivity* array, which is what the OFFSETS layout states
                # outright and what the plain one has to be turned into: a running offset over the cell lengths.
                starts = np.cumsum(spans) - spans
        elif head == "CELL_TYPES":
            types = take_values(int(words[1]), words[2].lower() if len(words) > 2 else "int")
            break
        else:
            break
    if vertices is None:
        raise ValueError(f"{path} states no POINTS")
    if connectivity is None or starts is None or types is None:
        raise ValueError(f"{path} states no complete cell array (CELLS and CELL_TYPES)")
    if starts.size != types.size:
        raise ValueError(
            f"{path} writes {starts.size} cells and states {types.size} cell types; a cell whose type is not stated "
            f"cannot be told from a tetrahedron, so the file is read as neither"
        )
    tetra = np.flatnonzero((types == _VTK_TETRA) & (spans == 4))
    if tetra.size == 0:
        raise ValueError(f"{path} holds no tetrahedral cells (VTK cell type {_VTK_TETRA})")
    tets = np.stack([connectivity[starts[index] : starts[index] + 4] for index in tetra])
    return vertices, np.asarray(tets, dtype=np.int32)
