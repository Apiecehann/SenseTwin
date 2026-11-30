"""The pad asset: one tet mesh, three index sets, and the one index space they are all stated in.

`docs/04-hardware` §14 states the design; this file pins the three claims a pad is worth having a format for, and each
one is a claim Taccel's own fabricator leaves open:

* **the coat is derived, not stored.** The asset states the tets and a vertex mask, and the triangles a renderer raycasts
  are computed from the two — so a file cannot name a triangle its own body does not have. The check is the boundary
  identity: every edge of the coat's closed body is in exactly two triangles, and the coat is exactly the boundary
  triangles whose three vertices are all coated.
* **the markers reconstruct exactly.** A marker is a *barycentric weight on a body triangle*, not a point, and the sum
  reproduces the fabricated grid to float64 rounding (measured **3.5e-18 m**). A file that named the surface mesh's
  triangles instead would produce a plausible dot somewhere else on the same face, which is what makes this an assertion
  rather than a remark.
* **the format round-trips to the bit.** A write and a read of it is the same rig, so the committed asset is a function of
  its source rather than a snapshot of one conversion.

What Taccel's own files go through to become that asset — the reader, and every form it accepts or refuses — is
`test_pad_readers.py`'s.
"""

from __future__ import annotations

import pickle
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from hardware.sensors.pad import (
    PAD_ASSET_DIR,
    PAD_FORMAT,
    PadGrid,
    PadMesh,
    PadRig,
    boundary_faces,
    coat_topology,
    outward_faces,
    pad_asset_path,
    read_pad,
    read_taccel_pad,
    write_pad,
)

SHIPPED = "franka_pad_1e-05"
"""The pad this repository tracks: Taccel's Franka pad at the coarsest resolution it ships, which is the only one of the
three that is a soft body rather than a mesh (98 particles against 239 and 5215)."""


@pytest.fixture(scope="module")
def rig() -> PadRig:
    """The shipped pad, read once: every case below is about this asset rather than about one built here."""
    return read_pad(SHIPPED)


def test_the_shipped_pad_is_the_asset_its_own_numbers_state(rig: PadRig) -> None:
    """What the asset is, measured rather than described: its body, its two masks, its dots and its coat."""
    assert rig.mesh.n_vertices == 98
    assert rig.mesh.n_tets == 232
    assert rig.fabrication.n_markers == 64, "an 8 x 8 grid, which is what the fabricator prints"
    assert int(rig.fabrication.stick.sum()) == 55
    assert int(rig.fabrication.coat.sum()) == 43
    assert not (rig.fabrication.stick & rig.fabrication.coat).any(), (
        "the two masks partition the body: a vertex is glued to the finger or it is on the contact face"
    )
    assert rig.mesh.thickness == pytest.approx(5.925342440605164e-3, rel=1e-9), "the pad is 5.9253 mm thick"
    assert rig.coat_faces.shape == (59, 3)
    assert rig.name == SHIPPED


def test_the_shipped_pad_is_not_its_own_mirror_so_a_paired_mount_is_not_two_of_one_gel(rig: PadRig) -> None:
    """**The measurement behind "the two jaws' pads are not each other's mirror"**, which is why one grab reads two ways.

    Two pads are one asset placed twice, half a turn apart about the jaw's closing axis, and the two finger frames are
    parallel rather than mirrored — so in the pad's own frame the two mounts differ by a reflection of its **face plane**
    (``y -> -y``, the pad's local ``y`` being the in-plane direction the fingers' own ``z`` maps to). A mesher's
    tetrahedralisation has no reason to be symmetric under that, and this one is not: the nearest particle to a
    particle's mirror image is **1.9519 mm** away at the median and **5.8917 mm** at worst, and only **17 of the 98**
    particles have a partner within **0.05 mm**. The layer that is *photographed* is worse than the body — the coat's 43
    particles have a median mismatch of **2.2351 mm** and **8** partners within 0.05 mm — which is what makes the two
    panels of a symmetric grab carry different pictures of the same gel, a difference the pads' own rigid transport used
    to add to (`hardware.sensors.vbts`, §14.4).

    The numbers are pinned rather than bounded, because they are a property of *this* asset: a symmetric pad would make
    them zero, and the doc's sentence about a paired mount would change with them.
    """
    vertices = np.asarray(rig.mesh.vertices, dtype=np.float64)
    mirrored = vertices * np.array([1.0, -1.0, 1.0])
    nearest = np.sqrt(((mirrored[:, None, :] - vertices[None, :, :]) ** 2).sum(-1).min(axis=1)) * 1e3

    assert np.median(nearest) == pytest.approx(1.9519, abs=1e-3)
    assert nearest.max() == pytest.approx(5.8917, abs=1e-3)
    assert int((nearest < 0.05).sum()) == 17, "of 98 particles, and a mirror-symmetric pad would pair all of them"

    coat = np.asarray(rig.fabrication.coat, dtype=bool)
    assert np.median(nearest[coat]) == pytest.approx(2.2351, abs=1e-3)
    assert int((nearest[coat] < 0.05).sum()) == 8, "of the 43 particles the ray cast reads"


def test_the_pads_own_frame_has_its_contact_face_at_zero_and_runs_into_the_finger(rig: PadRig) -> None:
    """The one convention in the file, and the one every mask was computed against."""
    assert rig.mesh.vertices[:, 2].min() == 0.0
    assert rig.mesh.vertices[:, 2].max() > 0.0
    assert rig.mesh.vertices[rig.fabrication.coat, 2].max() < 1e-4, "the coat is the z = 0 face"
    assert rig.mesh.vertices[rig.fabrication.stick, 2].min() > 3e-3 - 1e-4, "the stick mask is the mounting face"
    assert rig.mesh.vertices[:, :2].min() == pytest.approx(-0.02)
    assert rig.mesh.vertices[:, :2].max() == pytest.approx(0.02)


def test_the_boundary_of_a_tet_body_is_closed_and_the_coat_is_its_coated_faces(rig: PadRig) -> None:
    """The derivation the format rests on: the coat is computed from the tets and the mask, and it is a closed body's
    coated boundary rather than a second mesh that could disagree with the first."""
    boundary = boundary_faces(rig.mesh.tets)
    edges = np.sort(np.concatenate([boundary[:, [0, 1]], boundary[:, [1, 2]], boundary[:, [2, 0]]]), axis=1)
    unique_edges, counts = np.unique(edges, axis=0, return_counts=True)
    assert np.all(counts == 2), "every edge of a closed surface is in exactly two of its triangles"
    vertices = np.unique(boundary)
    assert vertices.size - unique_edges.shape[0] + boundary.shape[0] == 2, "V - E + F = 2 for a closed surface"

    expected = boundary[np.all(rig.fabrication.coat[boundary], axis=1)]
    assert np.array_equal(rig.coat_faces, expected)

    used, triangles = coat_topology(rig.mesh.tets, rig.fabrication.coat)
    assert used.size == 43 and triangles.shape == (59, 3)
    assert triangles.max() < used.size, "the coat's own indices are into its own points, not the body's"


def test_the_boundary_is_wound_both_ways_and_the_drawn_body_is_wound_out(rig: PadRig) -> None:
    """**The measurement behind "some faces of the gel are transparent": its surface is closed but not oriented.**

    ``boundary_faces`` states each triangle in the winding of the tet that owns it, and for a positively oriented tet
    that is outward for two of the four faces generated and inward for the other two. The shipped body is **all 232 of
    its tets positive**, so the file's own boundary comes out half inside-out: **113 of its 192** triangles point *into*
    the body, and the surface they close encloses **-3325.65 mm^3** against the **8795.82 mm^3** the tets add up to.

    ``outward_faces`` is the oriented companion, and the volume is the check that needs no ownership: a boundary that
    encloses exactly what the tets do is wound consistently, and one face left flipped would show up in the total. It is
    what a culling consumer draws — handed the file's own winding the rasteriser keeps the far side of the gel from every
    one of the six axes and draws a body a viewer can see through (`tests/tools/test_render_video_pads.py`).
    """
    vertices = np.asarray(rig.mesh.vertices, dtype=np.float64)
    tets = np.asarray(rig.mesh.tets, dtype=np.int64)
    a, b, c, d = (vertices[tets[:, index]] for index in range(4))
    six_volume = np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a)
    assert int((six_volume > 0.0).sum()) == 232, (
        "the mesher writes positively oriented tets, which is what makes exactly two of the four generated faces inward"
    )

    faces = boundary_faces(tets)
    outward = outward_faces(tets, vertices)
    assert {tuple(sorted(face)) for face in outward} == {tuple(sorted(face)) for face in faces}, (
        "the two are one boundary and differ in winding alone"
    )
    assert int((outward != faces).any(axis=1).sum()) == 113, (
        f"{int((outward != faces).any(axis=1).sum())} of the boundary's {len(faces)} faces are flipped"
    )

    def enclosed(triangles: np.ndarray) -> float:
        """The volume the divergence theorem gives a closed surface [m^3]."""
        p, q, r = (vertices[triangles[:, index]] for index in range(3))
        return float(np.einsum("ij,ij->i", p, np.cross(q, r)).sum() / 6.0)

    body = float(np.abs(six_volume).sum() / 6.0)
    assert body * 1e9 == pytest.approx(8795.8224, abs=1e-3), "the pad's own volume, and the number the boundary owes"
    assert enclosed(faces) * 1e9 == pytest.approx(-3325.6537, abs=1e-3), (
        "the file's own winding encloses nothing, which is what a cull reads as the body's inside"
    )
    assert enclosed(outward) == pytest.approx(body, rel=1e-9), (
        "an outward boundary encloses exactly the volume its tets do, and a single flipped face would move it"
    )


def test_the_markers_reconstruct_the_grid_they_were_fabricated_from(rig: PadRig) -> None:
    """A marker is a weight on a triangle, and the weight reproduces the dot's own position exactly."""
    positions = rig.marker_points(rig.mesh.vertices)
    grid = np.array(
        np.meshgrid(np.linspace(-0.0133, 0.0133, 8), np.linspace(-0.0133, 0.0133, 8), np.zeros(1))
    ).T.reshape(-1, 3)
    assert np.abs(positions - grid).max() < 1e-15, "float64 rounding, and nothing else"
    assert np.allclose(rig.fabrication.marker_barycentric.sum(axis=-1), 1.0, atol=1e-12)

    boundary = {tuple(sorted(face)) for face in boundary_faces(rig.mesh.tets)}
    assert all(tuple(sorted(face)) in boundary for face in rig.fabrication.marker_faces), (
        "a marker sits on a triangle of the body's own boundary"
    )


def test_the_asset_round_trips_through_its_own_format(tmp_path: Path, rig: PadRig) -> None:
    """A write and a read is the same rig, which is what makes the committed file a function of its source."""
    path = write_pad(rig, tmp_path / f"{SHIPPED}.json")
    again = read_pad(path)
    assert np.array_equal(again.mesh.vertices, rig.mesh.vertices)
    assert np.array_equal(again.mesh.tets, rig.mesh.tets)
    assert np.array_equal(again.fabrication.stick, rig.fabrication.stick)
    assert np.array_equal(again.fabrication.coat, rig.fabrication.coat)
    assert np.array_equal(again.fabrication.marker_faces, rig.fabrication.marker_faces)
    assert np.array_equal(again.fabrication.marker_barycentric, rig.fabrication.marker_barycentric)
    assert np.array_equal(again.coat_faces, rig.coat_faces)
    assert PAD_FORMAT in path.read_text(encoding="utf-8")

    shipped = pad_asset_path(SHIPPED)
    assert shipped == PAD_ASSET_DIR / f"{SHIPPED}.json"
    assert shipped.is_file(), "the asset this repository ships is where the path says it is"


def test_a_file_that_is_not_this_format_is_refused_by_name(tmp_path: Path) -> None:
    """The version is checked, because a format that stored its own triangles would load as a different rig."""
    path = tmp_path / "pad.json"
    path.write_text('{"format": "something-else/1", "vertices": [], "tets": []}', encoding="utf-8")
    with pytest.raises(ValueError) as refused:
        read_pad(path)
    assert PAD_FORMAT in str(refused.value)


def test_a_mask_of_the_wrong_length_is_refused_rather_than_broadcast(tmp_path: Path, rig: PadRig) -> None:
    """The failure the whole one-index-space rule exists for: Taccel writes two coat masks of different spaces."""
    path = write_pad(rig, tmp_path / "pad.json")
    stated = path.read_text(encoding="utf-8").replace('"coat_mask": [', '"coat_mask": [1, ', 1)
    path.write_text(stated, encoding="utf-8")
    with pytest.raises(ValueError) as refused:
        read_pad(path)
    assert "one entry per body vertex" in str(refused.value)


def test_a_tet_that_names_a_vertex_the_mesh_does_not_have_is_refused() -> None:
    """A tet index outside the vertex array is a mesh from another file, and it is refused at the mesh."""
    with pytest.raises(ValueError) as refused:
        PadMesh(vertices=np.zeros((4, 3)), tets=np.array([[0, 1, 2, 4]]))
    assert "index space" in str(refused.value)


def test_a_grid_refuses_a_ray_it_could_not_cast() -> None:
    """A grid is a statement about a sensor, and one with no pixels or a zero scale is not a statement."""
    with pytest.raises(ValueError):
        PadGrid(width=0)
    with pytest.raises(ValueError):
        PadGrid(pixel_size=0.0)
    with pytest.raises(ValueError):
        PadGrid(depth_clip=-1.0)
    with pytest.raises(ValueError):
        PadGrid(camera_level=0.005)  # a lens the rays would have to start behind is not a camera
    grid = PadGrid()
    assert grid.n_pixels == 160000
    assert grid.extent == pytest.approx((399 * 7.9375e-05, 399 * 7.9375e-05)), "the field is 31.67 mm across"


def test_the_ray_grid_is_centred_and_is_one_cameras() -> None:
    """The pixel convention, as arithmetic: columns run along x, rows along y, both centred, and the rays **fan**.

    **A camera's rays and not a raster's**, which is the one thing about a grid a picture is a function of. Each ray
    leaves the lens at ``camera_level`` and passes through the point *its own pixel* samples on the contact face, so the
    footprint at rest is the field ``extent`` states however far the lens stands off, and a surface that rises is met
    from the side (``hardware.sensors.pad.PadGrid.pixel_of``). Taccel's own grid is the other one — every ray along
    ``-z`` — and that is the difference between a pad whose markers move when it is touched and a pad whose markers do
    not.
    """
    grid = PadGrid(width=4, height=3, pixel_size=1e-3)
    x, y = grid.pixel_axes()
    assert x.reshape(3, 4)[0].tolist() == pytest.approx([-1.5e-3, -0.5e-3, 0.5e-3, 1.5e-3])
    assert y.reshape(3, 4)[:, 0].tolist() == pytest.approx([-1e-3, 0.0, 1e-3])

    origins, directions = grid.rays()
    assert np.allclose(origins[:, 2], grid.ray_start_level), "every ray crosses the start level, where the cast begins"
    assert np.allclose(np.linalg.norm(directions, axis=-1), 1.0, atol=1e-6)
    assert np.all(directions[:, 2] < 0.0), "every ray is cast from the lens towards the contact face"

    # Each ray passes through the point its own pixel samples on an *undeformed* face, and therefore drops exactly the
    # start level onto it: the invariant `hardware.sensors.vbts.depth` reads zero at rest by.
    axes = np.stack([x, y, np.zeros_like(x)], axis=-1).astype(np.float64)
    travel = (axes[:, 2] - origins[:, 2]) / directions[:, 2]
    assert np.allclose(origins + travel[:, None] * directions, axes, atol=1e-9)
    assert np.allclose(-travel * directions[:, 2], grid.ray_start_level, atol=1e-9)

    assert np.allclose(grid.pixel_coordinates()[0], [0.0, 0.0])
    assert np.allclose(grid.pixel_coordinates()[-1], [3.0, 2.0])

    with pytest.raises(ValueError):
        PadGrid(camera_level=grid.ray_start_level)


def test_a_point_standing_off_the_face_is_seen_through_the_lens() -> None:
    """``pixel_of`` is a projection, not a division, and that is the whole difference a press makes to a marker.

    Measured on the shipped 64 x 64 sheet at the tier's own 27.5 mm lens: a marker **13.3 mm** off the pad's axis and
    **2.5 mm** above the contact face lands **2.128 px** further out than the same marker at rest. That is the component
    an orthographic projection draws as nothing, and on this tier's cycle it is the *dominant* one — of the 2.75 mm a
    marker travels at the deepest press, only 1.17 mm is across the pad
    (``tests/integration/test_tactile_pad.py``).
    """
    grid = PadGrid(width=64, height=64, pixel_size=0.000625)
    at = lambda z: grid.pixel_of(np.array([[13.3e-3, 0.0, z]]))[0]  # noqa: E731
    assert at(0.0)[0] == pytest.approx((64 - 1) / 2 + 13.3e-3 / 0.000625, abs=1e-6), "at rest it is the plain division"
    assert at(2.5e-3)[0] - at(0.0)[0] == pytest.approx(2.128, abs=2e-3)
    assert at(1.0e-3)[0] - at(0.0)[0] == pytest.approx(0.803, abs=2e-3)

    # The parallax is radial, so a point on the optical axis does not move at all, and it is symmetric about the
    # midpoint rather than one-sided.
    middle = lambda z: grid.pixel_of(np.array([[0.0, 0.0, z]]))[0]  # noqa: E731
    assert middle(2.5e-3) == pytest.approx(middle(0.0))
    assert grid.pixel_of(np.array([[-13.3e-3, 0.0, 2.5e-3]]))[0][0] == pytest.approx(
        (64 - 1) / 2 - (at(2.5e-3)[0] - (64 - 1) / 2), abs=1e-9
    )

    # A point the lens is level with, or behind it, is refused rather than drawn at infinity.
    with pytest.raises(ValueError) as refused:
        grid.pixel_of(np.array([[0.0, 0.0, grid.camera_level]]))
    assert "behind it" in str(refused.value)
    with pytest.raises(ValueError):
        grid.pixel_of(np.array([[0.0, 0.0, 2.0 * grid.camera_level]]))


def test_a_point_in_the_pads_frame_projects_back_onto_the_pixel_it_was_cast_from() -> None:
    """``pixel_of`` is ``pixel_axes`` read backwards, which is what a marker needs to be drawn on a picture.

    Asserted by round trip rather than by a table of literals: the pair is one convention with two directions, and two
    hand-written tables are two chances to agree with each other and not with the rays. A marker is a point on the coat
    and not a pixel quantity (`hardware.sensors.vbts`), so this is the only step between the pad's own geometry and the
    picture a reader sees.
    """
    grid = PadGrid(width=4, height=3, pixel_size=1e-3)
    x, y = grid.pixel_axes()
    axes = np.stack([x, y], axis=-1)
    assert np.allclose(grid.pixel_of(axes), grid.pixel_coordinates(), atol=1e-5), (
        "every pixel's own axis position projects back onto that pixel's own index; the tolerance is the asset's own "
        "float32 positions, which are 1.3e-8 of a pixel at this scale"
    )
    columns, rows = grid.pixel_of(np.array([[0.0, 0.0, 0.0]])).T.reshape(2, -1)
    assert (columns[0], rows[0]) == pytest.approx((1.5, 1.0)), "the pad's own origin is the grid's midpoint"

    with pytest.raises(ValueError):
        grid.pixel_of(np.zeros((4,)))

    off = grid.pixel_of(np.array([[0.05, 0.0, 0.0]]))[0]
    assert off[0] > grid.width - 1, "a point off the grid comes back off it rather than clipped onto its edge"


def test_the_committed_asset_is_the_conversion_of_the_checkout_it_came_from() -> None:
    """When the Taccel checkout is present, the asset this repository tracks is what converting it produces.

    Skipped without one, because the checkout is a dependency of the *conversion* and not of the framework — it is not
    tracked here (`.gitignore`), and the asset it produced is. `tests/assets/test_manifest_and_cache.py` reads a
    vendored file under the same guard, for the same reason.
    """
    source = (
        Path(__file__).resolve().parents[2]
        / "thrid-party/Taccel/assets/robots/franka_description/meshes/visual/pad_maxv=1e-05.vtk"
    )
    if not source.is_file():
        pytest.skip("the Taccel checkout is not present, so there is nothing to convert")
    converted = read_taccel_pad(source, name=SHIPPED)
    shipped = read_pad(SHIPPED)
    assert np.array_equal(converted.mesh.vertices, shipped.mesh.vertices)
    assert np.array_equal(converted.mesh.tets, shipped.mesh.tets)
    assert np.array_equal(converted.fabrication.marker_barycentric, shipped.fabrication.marker_barycentric)
    assert np.array_equal(converted.coat_faces, shipped.coat_faces)
