"""The lattice pad: the same pad as Taccel's, at the resolution a soft body needs.

`docs/04-hardware` §14.1 states the design; this file pins what makes a lattice *the pad* rather than a brick of the same
size, and each claim is one a mesh could not make:

* **the shape is Taccel's, exactly.** The 40 mm contact face, the 5.9253 mm thickness and the 2.9713 mm shoulder the
  stem narrows from are held to the bit, because they are what every other number in the tier is stated against — the
  placement a sheet puts the pad by is the thickness plus a clearance, and the mask that glues it begins at the shoulder.
  The lattice fills **92.80 %** of the box those sizes state against the shipped mesh's **92.78 %**, which is the same
  tapered dovetail to two hundredths of a percent.
* **the cells are cubic.** One cell size in all three directions is the whole reason for a lattice, and 40 mm against
  5.9253 mm cannot be divided exactly by one number: 14 cells across is **2.8571 mm** against **2.9713/2.9540 mm**
  through the thickness, i.e. cubic to **4.00 %**.
* **the tets are a real mesh.** They are Newton's own five per cell — the decomposition `add_soft_grid` builds — so they
  are conforming (every interior face is shared by exactly two tets) and every one is positively oriented, and the
  boundary is closed (V - E + F = 2).
* **the dots are the fabricated ones.** The lattice's markers reconstruct Taccel's own 8 x 8 grid over ``+/-13.3 mm`` to
  float64 rounding, so a picture of the lattice gel is a picture of the same sensor.
* **and it is its own mirror.** The one thing a mesher's output cannot be: the lattice is symmetric under the pad's face
  plane, so two pads mounted half a turn apart are *one* gel and not two (`tests/hardware/test_pad_asset.py` measures the
  same number on the shipped mesh, which is not).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from hardware.sensors.pad import (
    PAD_LATTICE_FORMAT,
    LatticeSpec,
    PadRig,
    boundary_faces,
    lattice_pad,
    lattice_tets,
    lattice_vertices,
    marker_grid,
    read_pad,
    write_lattice,
)

LATTICE = "franka_pad_lattice"
"""The lattice pad this repository tracks, as the sheets name it."""

SHIPPED = "franka_pad_1e-05"
"""Taccel's own mesh of the same pad, which is the shape the lattice has to be and the dots it has to reproduce."""


@pytest.fixture(scope="module")
def rig() -> PadRig:
    """The lattice pad, read once through the same entry point a sheet's name goes through."""
    return read_pad(LATTICE)


@pytest.fixture(scope="module")
def shipped() -> PadRig:
    """Taccel's own pad, for the two comparisons that are against the fabricator rather than against a number."""
    return read_pad(SHIPPED)


def test_the_lattice_is_the_pad_its_own_eight_numbers_state(rig) -> None:
    """What the asset is, measured: its body, its two masks, its dots and the coat a renderer raycasts."""
    assert rig.mesh.n_vertices == 675, "15 x 15 nodes on each of 3 layers"
    assert rig.mesh.n_tets == 1960, "5 tets per cell of a 14 x 14 x 2 lattice"
    assert rig.fabrication.n_markers == 64, "an 8 x 8 grid, which is what the fabricator prints"
    assert int(rig.fabrication.coat.sum()) == 225, "the 15 x 15 nodes of the contact face"
    assert int(rig.fabrication.stick.sum()) == 450, "the two layers from the shoulder up, 2 x 225"
    assert not (rig.fabrication.stick & rig.fabrication.coat).any(), (
        "the two masks partition the body: a vertex is glued to the finger or it is on the contact face"
    )
    assert rig.coat_faces.shape == (392, 3), "2 triangles per cell of the 14 x 14 contact face"
    assert rig.mesh.thickness == pytest.approx(5.9253e-3, rel=1e-12), "the pad is 5.9253 mm thick, exactly"
    assert rig.name == LATTICE


def test_every_size_that_is_not_the_cell_is_taccels_and_is_held_exactly(rig, shipped) -> None:
    """The pad's own geometry, which a lattice is not allowed to change: three levels and one taper, both preserved.

    The shipped mesh has three node planes — the contact face, the shoulder at **2.9713 mm** and the mounting face at
    **5.9253 mm** — and a half-width of 20 mm until the shoulder and **16.9567 mm** at the mounting face. Both are
    properties of a Franka pad and not of a mesher, so a finer body has to state them and not approximate them.
    """
    vertices = np.asarray(rig.mesh.vertices, dtype=np.float64)
    levels = np.unique(np.round(vertices[:, 2], 12))
    assert np.allclose(levels * 1e3, [0.0, 2.9713, 5.9253], atol=1e-9)
    assert levels[1] == pytest.approx(2.9713e-3, rel=1e-12), "the shoulder is where the pad's own shoulder is"
    assert levels[-1] == pytest.approx(5.9253e-3, rel=1e-12)

    widths = [np.abs(vertices[np.isclose(vertices[:, 2], z)][:, 0]).max() for z in levels]
    assert np.allclose(widths[:2], 0.02, atol=1e-12), "the exposed gel is a 40 mm slab"
    assert np.allclose(widths[2:], [16.9567e-3], atol=1e-12), "and the stem converges behind it"

    volumes = np.abs(
        np.einsum(
            "ij,ij->i",
            np.cross(vertices[rig.mesh.tets[:, 1]] - vertices[rig.mesh.tets[:, 0]], vertices[rig.mesh.tets[:, 2]] - vertices[rig.mesh.tets[:, 0]]),
            vertices[rig.mesh.tets[:, 3]] - vertices[rig.mesh.tets[:, 0]],
        )
    ) / 6.0
    box = 0.040 * 0.040 * 5.9253e-3
    shipped_volume = np.abs(
        np.einsum(
            "ij,ij->i",
            np.cross(
                shipped.mesh.vertices[shipped.mesh.tets[:, 1]] - shipped.mesh.vertices[shipped.mesh.tets[:, 0]],
                shipped.mesh.vertices[shipped.mesh.tets[:, 2]] - shipped.mesh.vertices[shipped.mesh.tets[:, 0]],
            ),
            shipped.mesh.vertices[shipped.mesh.tets[:, 3]] - shipped.mesh.vertices[shipped.mesh.tets[:, 0]],
        )
    ).sum() / 6.0
    assert volumes.sum() / box == pytest.approx(0.9279872, abs=1e-6)
    assert shipped_volume / box == pytest.approx(0.9277824, abs=1e-6), (
        "and the shipped mesh fills the same box to within 0.02 % of it, which is what makes this the same pad"
    )


def test_the_cells_are_cubic_to_four_percent(rig) -> None:
    """The number the lattice is for, and the one it cannot make exact: 40 mm against 5.9253 mm is a ratio of 6.75.

    A cubic cell would need the side and the thickness to be whole multiples of one length, which they are not, so the
    count across the side and the count through the thickness are **tied** — ``cells`` against ``cells / 13.46`` — and
    the error is *stated* rather than rounded away, because it is what a reader is trading a mesh for. Four percent is
    what the pair that ships costs; the 27-cell body this replaced paid 0.30 % and is still flowing at the tier's own
    iteration count, needing **60** VBD sweeps where the shipped body needs **20**
    (`tests/hardware/test_gel_shear.py`, `hardware.sensors.pad.PAD_LATTICE_CELLS`).
    """
    vertices = np.asarray(rig.mesh.vertices, dtype=np.float64)
    levels = np.unique(np.round(vertices[:, 2], 12))
    in_plane = np.unique(np.round(vertices[np.isclose(vertices[:, 2], 0.0)][:, 0], 12))
    cell = float(np.diff(in_plane).mean())
    assert cell == pytest.approx(0.040 / 14, rel=1e-12), "40 mm over 14 cells"
    spacings = np.diff(levels)
    assert spacings.min() == pytest.approx(2.9540e-3, rel=1e-9)
    assert spacings.max() == pytest.approx(2.9713e-3, rel=1e-9)
    worst = max(spacings.max() / cell - 1.0, 1.0 - spacings.min() / cell)
    assert worst == pytest.approx(0.039955, abs=1e-6), "cubic to 4.00 %"


def test_the_tets_are_newtons_own_five_per_cell_and_they_tile_the_lattice() -> None:
    """The decomposition, which is taken rather than invented: it is the one the solver this tier runs was measured on.

    Three things make it a mesh rather than five tets per cell drawn at random: every tet is positively oriented (a
    negative one is an element VBD inverts), every **interior** face is named by exactly two tets (which is what
    *conforming* means, and what makes the boundary a closed surface rather than a bag of cracks), and the tets' volumes
    sum to the lattice's own volume with nothing left over.
    """
    tets = lattice_tets(4, 2)
    assert tets.shape == (5 * 4 * 4 * 2, 4)
    vertices, _ = lattice_vertices(LatticeSpec(cells=4, layers=(1, 1)))
    volumes = np.einsum(
        "ij,ij->i",
        np.cross(vertices[tets[:, 1]] - vertices[tets[:, 0]], vertices[tets[:, 2]] - vertices[tets[:, 0]]),
        vertices[tets[:, 3]] - vertices[tets[:, 0]],
    ) / 6.0
    assert np.all(volumes > 0), "every tet is positively oriented for its own four nodes"
    assert volumes.sum() == pytest.approx(8.797765994166746e-06, rel=1e-12)

    faces = np.sort(np.concatenate([tets[:, [0, 1, 2]], tets[:, [0, 1, 3]], tets[:, [0, 2, 3]], tets[:, [1, 2, 3]]]), axis=1)
    _, counts = np.unique(faces, axis=0, return_counts=True)
    assert set(np.unique(counts)) <= {1, 2}, "a face is on the boundary or shared, never in three tets"
    boundary = boundary_faces(tets)
    edges = np.sort(np.concatenate([boundary[:, [0, 1]], boundary[:, [1, 2]], boundary[:, [2, 0]]]), axis=1)
    unique_edges, counts = np.unique(edges, axis=0, return_counts=True)
    assert np.all(counts == 2), "every edge of a closed surface is in exactly two of its triangles"
    assert np.unique(boundary).size - unique_edges.shape[0] + boundary.shape[0] == 2, "V - E + F = 2"


def test_the_dots_are_the_ones_the_fabricator_prints(rig, shipped) -> None:
    """A marker is a weight on a triangle, so a lattice's dots have to land where Taccel's do — to the bit.

    This is the claim that makes a picture of the lattice gel a picture of the same sensor: the fabricated grid is
    ``8 x 8`` over ``+/-13.3 mm`` at ``z = 0``, in the fabricator's own order (one fixed column, every row), and the
    lattice's markers reconstruct it from weights on its own 392 coat triangles.
    """
    points = rig.marker_points(np.asarray(rig.mesh.vertices, dtype=np.float64))
    fabricated = shipped.marker_points(np.asarray(shipped.mesh.vertices, dtype=np.float64))
    assert points.shape == (64, 3)
    assert np.array_equal(np.unique(np.round(points[:, 2], 12)), np.array([0.0])), "the dots are on the contact face"
    assert np.allclose(points, fabricated, atol=1e-12), "to float64 rounding of the fabricated grid"
    assert np.unique(np.round(points[:, 0], 9)).tolist() == np.unique(np.round(fabricated[:, 0], 9)).tolist()
    assert np.allclose(marker_grid(8, 0.0133), fabricated, atol=1e-12)
    weights = np.asarray(rig.fabrication.marker_barycentric, dtype=np.float64)
    assert np.allclose(weights.sum(axis=-1), 1.0, atol=1e-12)
    assert np.all(weights >= 0.0)
    faces = np.asarray(rig.fabrication.marker_faces, dtype=np.int64)
    triangles = boundary_faces(rig.mesh.tets)
    known = set(map(tuple, np.sort(triangles, axis=1).tolist()))
    assert all(tuple(sorted(face)) in known for face in faces.tolist()), (
        "every dot sits on a coat triangle, which is what a barycentric weight needs"
    )


def test_a_lattice_pad_is_its_own_mirror_where_a_fabricated_one_is_not(rig, shipped) -> None:
    """**The measurement behind "the two jaws' pads are one gel"**, which a mesher cannot say and a lattice can.

    Two pads are one asset placed half a turn apart, and the two mounts differ by a reflection of the pad's face plane.
    Taccel's tetrahedralisation is not symmetric under it — ``test_pad_asset.py`` measures its nearest mirror partner at
    **1.9519 mm** — while this one is symmetric to the bit, because a lattice is built from a formula and a mirror is a
    relabelling of it. So a symmetric grab's two panels are two pictures of *one* gel at two contacts, and no difference
    between them is the mesh's.
    """
    vertices = np.asarray(rig.mesh.vertices, dtype=np.float64)
    mirrored = vertices * np.array([1.0, -1.0, 1.0])
    nearest = np.sqrt(((mirrored[:, None, :] - vertices[None, :, :]) ** 2).sum(-1).min(axis=1))
    assert nearest.max() == pytest.approx(0.0, abs=1e-15), "every particle's mirror image is a particle"

    shipped_vertices = np.asarray(shipped.mesh.vertices, dtype=np.float64)
    shipped_mirrored = shipped_vertices * np.array([1.0, -1.0, 1.0])
    shipped_gap = shipped_mirrored[:, None, :] - shipped_vertices[None, :, :]
    shipped_nearest = np.sqrt((shipped_gap**2).sum(-1).min(axis=1))
    assert np.median(shipped_nearest) == pytest.approx(1.9519e-3, abs=1e-6), "which is what the shipped mesh is not"


def test_a_lattice_asset_is_a_recipe_and_reads_back_as_the_rig_it_states(tmp_path: Path) -> None:
    """The format's own claim: eight numbers, a built rig, and a write and a read of it is the same rig.

    A pad is normally an asset because a tetrahedralisation is data. A lattice's is not — 675 particles restate one
    cell size and a count — so the file states the numbers and ``read_pad`` builds the body, which is what lets a sheet,
    a tool and a test name a pad the same way whichever of the two it is.
    """
    spec = LatticeSpec(cells=6, layers=(1, 1))
    path = write_lattice(spec, tmp_path / "small.json", name="small", source="written by a test")
    stated = json.loads(path.read_text(encoding="utf-8"))
    assert stated["format"] == PAD_LATTICE_FORMAT
    assert stated["cells"] == 6 and stated["layers"] == [1, 1]

    again = read_pad(path)
    assert again.name == "small" and again.source == "written by a test"
    assert again.mesh.n_vertices == 7 * 7 * 3, "one layer below the shoulder and one above"
    assert again.mesh.n_tets == 5 * 6 * 6 * 2
    assert np.array_equal(again.mesh.tets, lattice_pad(spec=spec).mesh.tets), "the build is a function of the file"

    (tmp_path / "broken.json").write_text(json.dumps({"format": PAD_LATTICE_FORMAT}), encoding="utf-8")
    with pytest.raises(ValueError, match="does not state"):
        read_pad(tmp_path / "broken.json")


def test_a_lattice_states_numbers_a_pad_could_not_have() -> None:
    """The refusals, because a spec is read from a file a caller wrote and a pad that cannot exist is not a pad."""
    stated = LatticeSpec(cells=14).stated()
    assert stated["cells"] == 14 and stated["layers"] == [1, 1]
    assert LatticeSpec.from_stated(stated) == LatticeSpec()

    for broken, expected in (
        ({"cells": 0}, "at least"),
        ({"shoulder_m": 0.02, "thickness_m": 0.005}, "shoulder is inside it"),
        ({"side_m": 0.0}, "sizes are positive"),
    ):
        with pytest.raises(ValueError, match=expected):
            LatticeSpec.from_stated({**stated, **broken})


def test_a_pad_states_its_own_format_and_a_reader_refuses_the_other(tmp_path: Path) -> None:
    """One entry point and two formats: a fabricated body or a recipe, and nothing else is a pad."""
    path = tmp_path / "alien.json"
    path.write_text(json.dumps({"format": "osl-pad/99", "vertices": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="states the pad format 'osl-pad/99'"):
        read_pad(path)
