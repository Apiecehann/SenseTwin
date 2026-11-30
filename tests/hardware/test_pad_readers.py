"""Taccel's own form of the pad asset, read byte by byte: the VTK layouts a writer emits and the pickle it carries.

`test_pad_asset.py` states what the shipped asset *is* — its vertex and tet counts, its masks, its frame, its ray grid,
and that the file this repository tracks is what converting the checkout produces. What is here is the reader that does
that conversion: the binary and the ASCII VTK layouts, the counted-cell forms, what a little-endian file is refused
with, and the measured trap that Taccel's own pickle names a ``pyvista`` array class this machine does not have.

The Taccel reader is checked against **manufactured** files as well as the checkout's, because the parser is the part a
reader cannot verify by looking at a picture: a legacy VTK 5.1 binary writes its cells as an ``OFFSETS`` array and a
``CONNECTIVITY`` array of their own, its numbers are big-endian, and the file's own cell count is one more than the cells
it has. Every one of those is a byte this file writes itself.
"""

from __future__ import annotations

import pickle
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from hardware.sensors.pad import read_pad, read_taccel_pad, write_pad


# ------------------------------------------------------------------------------------------------------------
# Taccel's own form of the same asset, read byte by byte.
# ------------------------------------------------------------------------------------------------------------


def _binary_vtk(
    vertices: np.ndarray,
    tets: np.ndarray,
    *,
    counted_cells: int,
    cell_type: int = 10,
    little_endian: bool = False,
) -> bytes:
    """Returns a legacy VTK 5.1 BINARY unstructured grid, in the exact layout a VTK writer emits.

    The numbers this file exists to pin are parameters rather than constants: how many cells the ``CELLS`` line claims (a
    5.1 writer says one more than it writes, because its ``OFFSETS`` array holds a boundary per cell *and* the end), the
    cell type, and the byte order — big-endian, which is what makes a little-endian read of the file look like text.
    """
    endian = "<" if little_endian else ">"
    boundaries = np.arange(0, tets.size + 1, 4, dtype=np.int64)
    parts = [
        b"# vtk DataFile Version 5.1\n",
        b"manufactured\n",
        b"BINARY\n",
        b"DATASET UNSTRUCTURED_GRID\n",
        b"POINTS %d double\n" % vertices.shape[0],
        vertices.astype(f"{endian}f8").tobytes(),
        b"\n",
        b"CELLS %d %d\n" % (counted_cells, tets.size),
        b"OFFSETS vtktypeint64\n",
        boundaries.astype(f"{endian}i8").tobytes(),
        b"\nCONNECTIVITY vtktypeint64\n",
        tets.astype(f"{endian}i8").tobytes(),
        b"\nCELL_TYPES %d\n" % tets.shape[0],
        np.full(tets.shape[0], cell_type, dtype=f"{endian}i4").tobytes(),
        b"\n",
    ]
    return b"".join(parts)


def _ascii_vtk(vertices: np.ndarray, tets: np.ndarray) -> bytes:
    """Returns the same grid in the legacy ASCII form, whose cells carry their own point counts."""
    lines = [
        "# vtk DataFile Version 5.1",
        "manufactured",
        "ASCII",
        "DATASET UNSTRUCTURED_GRID",
        f"POINTS {vertices.shape[0]} double",
    ]
    lines += [" ".join(repr(float(value)) for value in vertex) for vertex in vertices]
    lines.append(f"CELLS {tets.shape[0]} {tets.size + tets.shape[0]}")
    lines += [" ".join(["4", *(str(int(index)) for index in tet)]) for tet in tets]
    lines.append(f"CELL_TYPES {tets.shape[0]}")
    lines += ["10"] * tets.shape[0]
    return ("\n".join(lines) + "\n").encode("ascii")


def _fabrication(path: Path, vertices: np.ndarray, *, pyvista: bool = False) -> Path:
    """Writes a Taccel fabrication pickle beside a mesh [-], with or without a ``pyvista`` array in it.

    The ``pyvista`` form is the one that matters: Taccel pickles ``surf_mesh.points``, so a plain ``pickle.load`` raises
    ``ModuleNotFoundError: No module named 'pyvista'`` on any machine this framework runs on. The class is defined here
    with pyvista's own module path and registered under it, which is exactly what a pickle names — so the file this
    writes is one ``pickle.load`` cannot read and :func:`hardware.sensors.pad.read_taccel_pad` can.

    **Every module this registers is removed again**, and that is load-bearing rather than tidy: leaving a ``pyvista``
    in ``sys.modules`` would make the next module that asks whether this machine has one — ``deps``' own probe, in a
    later test of the same process — answer *yes* to a module that is a class defined by a test. That is the shape of
    the failures that follow a failure, and this is the smallest place to make it impossible.
    """
    surface = np.asarray(vertices[:, 2] < 1e-4)
    if pyvista:
        class pyvista_ndarray(np.ndarray):
            """What ``pyvista.core.pyvista_ndarray`` is: an ndarray that keeps a pointer to its dataset."""

            def __array_finalize__(self, obj: object) -> None:
                return None

        pyvista_ndarray.__module__ = "pyvista.core.pyvista_ndarray"
        pyvista_ndarray.__qualname__ = "pyvista_ndarray"
        module = types.ModuleType("pyvista.core.pyvista_ndarray")
        module.pyvista_ndarray = pyvista_ndarray
        registered: list[str] = []
        for name, made in (
            ("pyvista", types.ModuleType("pyvista")),
            ("pyvista.core", types.ModuleType("pyvista.core")),
            ("pyvista.core.pyvista_ndarray", module),
        ):
            if name not in sys.modules:
                sys.modules[name] = made
                registered.append(name)
    else:
        registered = []

    fabrication = {
        "max_v": 1.5e-7,
        "target_v": 1e-5,
        "stick_mask": vertices[:, 2] > 3e-3 - 1e-4,
        "coat_mask": vertices[:, 2] < 1e-4,
        "coat_mask_surf": surface if not pyvista else surface.view(pyvista_ndarray),
        "surface_index": [],
        "marker_vert_idx": [],
        "marker_vert_idx_surf": [],
        "marker_bc_coords": [],
    }
    try:
        path.write_bytes(pickle.dumps(fabrication))
    finally:
        for name in reversed(registered):
            sys.modules.pop(name, None)
    return path


def _cube() -> tuple[np.ndarray, np.ndarray]:
    """Returns a unit tetrahedralisation of a cube [-]: 8 corners and 5 or 6 tets, closed and convex."""
    vertices = np.array(
        [[x, y, z] for x in (0.0, 0.01) for y in (0.0, 0.01) for z in (0.0, 0.01)], dtype=np.float64
    )
    tets = np.array(
        [
            [0, 1, 3, 7],
            [0, 3, 2, 7],
            [0, 2, 6, 7],
            [0, 6, 4, 7],
            [0, 4, 5, 7],
            [0, 5, 1, 7],
        ],
        dtype=np.int32,
    )
    return vertices, tets


@pytest.mark.parametrize("counted_cells", [6, 7])
def test_the_vtk_reader_reads_the_layouts_a_writer_emits(tmp_path: Path, counted_cells: int) -> None:
    """The one count a 5.1 writer is ambiguous about, both ways: the reader takes the cell types as the truth.

    A ``CELLS`` line may count the cells or the boundaries of the connectivity array (one more than the cells) — the
    file this reader was written against says **233** for 232 cells. Both are read, and neither is guessed at.
    """
    vertices, tets = _cube()
    path = tmp_path / "pad.vtk"
    path.write_bytes(_binary_vtk(vertices, tets, counted_cells=counted_cells))
    _fabrication(tmp_path / "pad.pkl", vertices)
    rig = read_taccel_pad(path)
    assert rig.mesh.n_vertices == 8
    assert np.array_equal(np.sort(rig.mesh.tets, axis=1), np.sort(tets, axis=1))
    assert np.allclose(rig.mesh.vertices, vertices)
    assert int(rig.fabrication.coat.sum()) == 4
    assert rig.fabrication.max_volume == pytest.approx(1.5e-7)
    assert read_pad(write_pad(rig, tmp_path / "ours.json")).mesh.n_tets == 6


def test_the_vtk_reader_reads_the_ascii_form_too(tmp_path: Path) -> None:
    """An older writer's plain cell array — a per-cell point count and then the indices — is the other layout."""
    vertices, tets = _cube()
    path = tmp_path / "pad.vtk"
    path.write_bytes(_ascii_vtk(vertices, tets))
    _fabrication(tmp_path / "pad.pkl", vertices)
    rig = read_taccel_pad(path)
    assert rig.mesh.n_tets == 6
    assert np.array_equal(np.sort(rig.mesh.tets, axis=1), np.sort(tets, axis=1))


def test_a_little_endian_binary_file_is_refused_rather_than_read_as_other_numbers(tmp_path: Path) -> None:
    """Why the byte order is stated rather than assumed: big-endian is the format.

    A little-endian file read as big-endian does not produce a mesh with the wrong vertices — it produces numbers that
    are not cell types and not indices, and the reader refuses them instead of assembling a body out of them.
    """
    vertices, tets = _cube()
    path = tmp_path / "pad.vtk"
    path.write_bytes(_binary_vtk(vertices, tets, counted_cells=6, little_endian=True))
    _fabrication(tmp_path / "pad.pkl", vertices)
    with pytest.raises(ValueError) as refused:
        read_taccel_pad(path)
    assert "tetrahedral" in str(refused.value)


def test_a_fabrication_pickle_that_names_a_pyvista_array_still_loads(tmp_path: Path) -> None:
    """The measured trap: ``pickle.load`` of Taccel's own file raises ``ModuleNotFoundError: No module named
    'pyvista'``, so the array class is substituted rather than installed."""
    vertices, tets = _cube()
    path = tmp_path / "pad.vtk"
    path.write_bytes(_binary_vtk(vertices, tets, counted_cells=6))
    _fabrication(tmp_path / "pad.pkl", vertices, pyvista=True)
    rig = read_taccel_pad(path)
    assert rig.mesh.n_tets == 6
    assert int(rig.fabrication.coat.sum()) == 4


def test_the_readers_own_bad_inputs_are_refused_by_name(tmp_path: Path) -> None:
    """A file that is not a VTK, a pickle that is not a pad, and a body with no tets each say what they are."""
    vertices, tets = _cube()
    not_vtk = tmp_path / "not.vtk"
    not_vtk.write_bytes(b"hello\n")
    with pytest.raises(ValueError) as refused:
        read_taccel_pad(not_vtk)
    assert "legacy VTK" in str(refused.value)

    path = tmp_path / "pad.vtk"
    path.write_bytes(_binary_vtk(vertices, tets, counted_cells=6))
    (tmp_path / "pad.pkl").write_bytes(pickle.dumps({"something": 1}))
    with pytest.raises(ValueError) as refused:
        read_taccel_pad(path)
    assert "stick_mask" in str(refused.value)

    surface = tmp_path / "surface.vtk"
    surface.write_bytes(_binary_vtk(vertices, tets, counted_cells=6, cell_type=5))
    with pytest.raises(ValueError) as refused:
        read_taccel_pad(surface)
    assert "tetrahedral" in str(refused.value)


