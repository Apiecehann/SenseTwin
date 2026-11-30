"""`hardware/sensors/tactile.py` and the pad side of the sensor vocabulary: fields, refusals, grids and placements.

`tests/hardware/test_gel.py` and `tests/hardware/test_vbts.py` hold the two halves the tier landed with — a body in a
Newton model, and the rays that draw one. This file holds what a *task config* may state and what the tier answers: the
`kind: tactile` row, the asset and grid an entry resolves to, and the arithmetic a placement is.

No scene is built and no GPU is needed: every case here is a config build or a pure function.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from hardware.sensors.gel import GEL_VISCOSITY, GelMaterial, PadSpec, pad_frame, pose_matrix
from hardware.sensors.kinds import (
    CAMERA_FIELDS,
    TACTILE_FIELDS,
    ROLE_OBSERVE,
    ROLE_RECORD,
    SensorCfg,
    kind_names,
    sensor_kind,
)
from hardware.sensors.gel import PAD_ATTACHMENTS, PAD_ATTACHMENT_ANCHORED, PAD_ATTACHMENT_PINNED
from hardware.sensors.pad import PadGrid
from hardware.sensors.tactile import (
    PAD_UPDATE_PERIOD,
    TACTILE_ENTITY_PREFIX,
    TACTILE_RENDERER_VBTS,
    TactileKind,
    pad_grid,
    pad_spec,
    tactile_entity_name,
    tactile_renderer,
)
from tasks.cfg import CONTROL_HZ

Q = 0.7071067811865476
"""``sin(45 deg)`` [-]: the quaternion an x-rotation of a quarter turn is written with."""
LEFT = (0.0, -0.0069253, 0.027)
"""The shipped left-jaw placement [m]: the pad's origin 6.9253 mm off the finger's face, 27 mm along it."""


def _entry(**fields) -> SensorCfg:
    """Returns a tactile entry with the shipped placement, overridden by ``fields``."""
    base = {
        "name": "pad_left",
        "kind": "tactile",
        "bind": "panda_leftfinger",
        "pad": "franka_pad_1e-05",
        "pos": LEFT,
        "rot": (-Q, 0.0, 0.0, Q),
    }
    return SensorCfg(**{**base, **fields})


# ------------------------------------------------------------------------------------------------------------
# The row.
# ------------------------------------------------------------------------------------------------------------


def test_the_tactile_kind_is_registered_and_offers_the_recording_role() -> None:
    """A third row, and the one role that is honest today: a pad is built and recorded, and nothing trains on it."""
    assert "tactile" in kind_names()
    kind = sensor_kind("tactile")
    assert isinstance(kind, TactileKind)
    assert kind.roles == (ROLE_OBSERVE, ROLE_RECORD)


def test_the_entity_a_tactile_entry_becomes_is_prefixed_and_the_name_is_checked() -> None:
    """A pad is two names like a camera: the entry's, and the scene entity ``tactile_<name>``."""
    assert sensor_kind("tactile").field("pad_left") == f"{TACTILE_ENTITY_PREFIX}pad_left"
    with pytest.raises(ValueError):
        tactile_entity_name("pad left")


def test_a_camera_field_beside_a_pad_is_refused_and_the_shared_ones_are_not() -> None:
    """The entry states its own kind's fields; four of them are words both kinds use, and they are not foreign.

    ``bind`` is one of the two, and the kinds mean different things by it — a camera's is a scene frame, a pad's is a
    body name (`hardware.sensors.kinds.SensorKind.bind_frame`). ``eye`` is a camera's alone.
    """
    _entry()
    with pytest.raises(ValueError) as refused:
        _entry(eye=(0.0, 0.0, 0.1))
    assert "eye" in str(refused.value)

    shared = set(CAMERA_FIELDS) & set(TACTILE_FIELDS)
    assert shared == {"renderer", "bind", "width", "height", "update_period"}, (
        "the vocabulary the two kinds share is what draws a sensor, what it is bolted to, how it is sampled and how "
        "often it refreshes"
    )


def test_what_a_pad_entry_states_is_the_kinds_own_fields_in_the_kinds_own_order() -> None:
    """A manifest records the fields an entry states something for, in the kind's order rather than the file's."""
    entry = _entry()
    assert entry.stated() == ("bind", "pad", "pos", "rot")


# ------------------------------------------------------------------------------------------------------------
# What an entry resolves to.
# ------------------------------------------------------------------------------------------------------------


def test_a_pad_entry_resolves_to_an_asset_a_body_and_a_placement() -> None:
    """The physics side of the statement, and the two fields an entry must state: an asset and a body."""
    spec = pad_spec(_entry())
    assert isinstance(spec, PadSpec)
    assert (spec.pad, spec.bind) == ("franka_pad_1e-05", "panda_leftfinger")
    assert spec.pos == LEFT
    assert spec.material == GelMaterial(), "an entry that states no viscosity gets the material as the tier ships it"


def test_the_viscosity_a_pad_entry_states_is_the_one_its_gel_is_built_with() -> None:
    """A gel's viscosity is the one *material* number an entry may state, and stating none is the material's own.

    The tier ships the gel's own viscosity — :data:`~hardware.sensors.gel_material.GEL_VISCOSITY`, `docs/04-hardware`
    §14.2 — so an entry that says nothing is handed the material as it is. An entry that states a viscosity is built with
    it, and a *scene* states one because a reading can need it: a settled press cannot see the viscosity at all, while
    the time the press takes to arrive is the viscosity over the shear modulus.
    """
    assert pad_spec(_entry()).material.k_damp == GEL_VISCOSITY
    assert pad_spec(_entry(gel_viscosity=1.0)).material == replace(GelMaterial(), k_damp=1.0)
    for refused_value in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError) as refused:
            pad_spec(_entry(gel_viscosity=refused_value))
        assert "gel_viscosity" in str(refused.value)


@pytest.mark.parametrize("missing", ["pad", "bind"])
def test_a_pad_entry_with_no_asset_or_no_body_is_refused_by_name(missing: str) -> None:
    """Neither has a sensible default: a pad with no asset is nothing to simulate and one with no body never moves."""
    with pytest.raises(ValueError) as refused:
        pad_spec(_entry(**{missing: ""}))
    assert missing in str(refused.value)


def test_the_attachment_a_pad_states_is_the_tiers_own_name_or_a_refusal() -> None:
    """A glue is chosen by name and the entry's word is answered where the entry is read, not at the model.

    ``add_gel_pad`` refuses a name it does not carry too — it has to, since a caller may reach it without an entry — but
    by then the run is inside the model-building callback, where a misspelt word in a file is reported as a glue that
    was never written. An entry that states nothing keeps stating nothing: ``""`` is *the tier's own*, and which
    attachment that is is a question about the pad rather than about the file
    (:func:`hardware.sensors.gel_attachment.pad_attachment`, `docs/04-hardware` §14.8).
    """
    assert pad_spec(_entry()).attachment == ""
    assert pad_spec(_entry(attachment="")).attachment == ""
    assert pad_spec(_entry(attachment=PAD_ATTACHMENT_PINNED)).attachment == PAD_ATTACHMENT_PINNED
    assert pad_spec(_entry(attachment=PAD_ATTACHMENT_ANCHORED)).attachment == PAD_ATTACHMENT_ANCHORED
    with pytest.raises(ValueError) as refused:
        pad_spec(_entry(attachment="welded"))
    for name in PAD_ATTACHMENTS:
        assert name in str(refused.value), "the refusal names the attachments there are"


def test_a_grid_is_the_entrys_own_fields_over_the_tiers_own_defaults() -> None:
    """The camera's rule: a field left out keeps the tier's value, so a sheet states only what it changes."""
    assert pad_grid(_entry()) == PadGrid()
    stated = pad_grid(_entry(width=32, height=16, pixel_size=1.0e-4, depth_clip=2.0e-3))
    assert (stated.width, stated.height) == (32, 16)
    assert stated.pixel_size == pytest.approx(1.0e-4)
    assert stated.depth_clip == pytest.approx(2.0e-3)
    assert stated.ray_start_level == pytest.approx(PadGrid().ray_start_level), "the field not stated is the tier's"


def test_the_shipped_sheet_reads_the_whole_pad_and_not_a_window_in_its_middle() -> None:
    """**A grid is a field of view**, and the number that says so is ``(width - 1) * pixel_size``.

    The trap this guards is that `width` and `pixel_size` are independent fields of one statement, so cutting the count
    while leaving the pixel size at the asset's own narrows the picture instead of coarsening it: the pad's own 400 px at
    79.375 um/px spans **31.67 mm**, so the shipped sheet's first grid — 64 px and no stated pixel size — was a
    **5.001 mm** window on a 40 mm gel, a sixty-fourth of its face. That is not a small picture of a pad, it is a
    picture of the middle of one, and it reads as a *black* panel rather than as a narrow one because a ray that hits
    nothing comes back as a pad at rest (`deps.newton_pad.place_pads`).

    The shipped sheet states the pixel size now, and this is the assertion that it covers the gel — measured against the
    asset's own coat rather than against 40 mm written here twice.
    """
    from tasks.config_file import load_task_config

    from hardware.sensors.pad import read_pad

    rig = read_pad("franka_pad_1e-05")
    coat = rig.mesh.vertices[rig.fabrication.coat]
    face_x = float(coat[:, 0].max() - coat[:, 0].min())
    face_y = float(coat[:, 1].max() - coat[:, 1].min())
    assert rig.grid.extent == pytest.approx((399 * 7.9375e-05, 399 * 7.9375e-05)), (
        "the asset's own grid spans 31.67 mm of a 40 mm pad: its field of view is not the pad's face"
    )

    sheet = load_task_config("examples/configs/tactile-pads.yml")
    entries = [entry for entry in sheet.sensors.entries if entry.kind == "tactile"]
    assert [entry.name for entry in entries] == ["pad_left", "pad_right"]
    for entry in entries:
        grid = pad_grid(entry)
        assert grid.pixel_size != rig.grid.pixel_size, "the sheet states its own grid and not the asset's"
        assert grid.extent[0] * 1e3 == pytest.approx(39.375, abs=1e-6), (
            "64 px centres 0.625 mm apart: `extent` is the span of the pixel *centres*"
        )
        across = grid.width * grid.pixel_size
        assert across >= face_x and grid.height * grid.pixel_size >= face_y, (
            f"{entry.name}: {grid.width} px of {grid.pixel_size * 1e3:.3f} mm tile {across * 1e3:.3f} mm and the coat's "
            f"own face is {face_x * 1e3:.3f} x {face_y * 1e3:.3f} mm, so the picture does not reach the gel's edge"
        )
        assert across == pytest.approx(face_x, abs=1e-9), (
            "and it tiles it exactly rather than overshooting: the outermost pixel's own footprint ends on the pad's edge"
        )
        # And the markers a panel draws land inside it, which is the same statement seen from the reader's side: a grid
        # narrower than the markers' own span cannot show the dots that *are* a tactile image.
        markers = grid.pixel_of(rig.marker_points(rig.mesh.vertices))
        outside = ((markers < 0.0) | (markers > np.array([grid.width - 1, grid.height - 1]))).any(axis=1)
        assert not outside.any(), (
            f"{entry.name}: {int(outside.sum())} of {markers.shape[0]} markers are off the grid, so the panel could not "
            f"show them"
        )


# ------------------------------------------------------------------------------------------------------------
# The renderer and the two files its network needs.
# ------------------------------------------------------------------------------------------------------------


def test_the_renderer_a_pad_names_is_the_tiers_own_table_and_a_misspelt_one_is_refused() -> None:
    """The camera's rule one field over: the implementation is a name a file states, and the table says what it means."""
    assert tactile_renderer("") == TACTILE_RENDERER_VBTS, "an entry that names none gets the tier's only renderer"
    assert tactile_renderer(TACTILE_RENDERER_VBTS) == TACTILE_RENDERER_VBTS

    with pytest.raises(ValueError) as refused:
        tactile_renderer("taxim")
    assert "vbts" in str(refused.value), "the refusal names the renderers there are"

    with pytest.raises(ValueError) as refused:
        tactile_renderer("newton_warp")
    assert "BVH" in str(refused.value), "a camera's backend is named as what it is: a renderer handed the model's shapes"


def test_a_pad_entry_carries_its_renderer_and_the_two_files_its_network_needs() -> None:
    """`renderer` is shared with the camera and `mlp`/`reference` are the pad's alone, so both reach the config."""
    entry = _entry(renderer=TACTILE_RENDERER_VBTS, mlp="/tmp/n2rgb.pth", reference="/tmp/6k_ref.png")
    assert entry.stated() == ("renderer", "bind", "pad", "pos", "rot", "mlp", "reference")
    built = sensor_kind("tactile").build(entry)
    assert (built.renderer, built.mlp, built.reference) == (
        TACTILE_RENDERER_VBTS,
        "/tmp/n2rgb.pth",
        "/tmp/6k_ref.png",
    )
    assert built.grid() == PadGrid(), "the grid is the tier's own where the entry states none"

    plain = sensor_kind("tactile").build(_entry())
    assert (plain.renderer, plain.mlp, plain.reference) == (TACTILE_RENDERER_VBTS, "", ""), (
        "a pad that states no network is a depth-plane sensor and not an incomplete one"
    )


def test_a_pads_read_is_not_scheduled_at_the_interval_it_is_meant_to_catch() -> None:
    """A pad is read, not rendered, so the run's cadence is not its cadence — and taking it costs the read itself.

    The run hands every kind its own ``update_period``, which is **1/30 s** here: one control step, and the period the
    schedule gets wrong for **both** kinds that are read rather than rendered — a camera at 1/30 came back one control
    step stale on **60 of 240** reads (:data:`hardware.sensors.camera.CAMERA_UPDATE_PERIOD`). A pad's update is a gather
    and its expensive half is on the read path, so the period buys nothing and can lose a read — the schedule is compared
    against a **float32** clock (``isaaclab.sensors.kernels.update_timestamp_kernel``, epsilon **1e-6**) advanced by the
    **physics** step, and the window between two reads is the difference of two absolute timestamps whose ulp has grown:
    measured on the shipped cube sheet, **60 of 240** reads came back one control step stale, by up to **9.325 mm** of gel
    (:data:`~hardware.sensors.tactile.PAD_UPDATE_PERIOD`). So the kind states its own cadence, and an entry that states
    one still gets it.
    """
    built = sensor_kind("tactile").build(_entry(), update_period=1.0 / CONTROL_HZ)
    assert built.update_period == PAD_UPDATE_PERIOD, (
        "the run's cadence is what the run reads at: a pad or a camera read on that clock is a read the clock can skip"
    )
    assert PAD_UPDATE_PERIOD == 0.0, "no schedule at all, which is what makes every read the state it is taken in"

    stated = sensor_kind("tactile").build(_entry(update_period=0.5))
    assert stated.update_period == pytest.approx(0.5), "a file that asks for a slower read is a statement too"


def test_the_colour_read_answers_with_a_frame_or_with_nothing_and_says_which() -> None:
    """A panel has to *choose* between a sensor's two pictures, so "no network" is a value here and not a refusal.

    :func:`pad_rgb` refuses by naming the two files, which is right for a caller that asked for a colour and nothing
    else. A caller deciding which picture to paint cannot use that refusal as a control-flow device, which is why the
    same question has an answer with a value in it — and why it is asked here, where the two fields are the tier's own.
    """
    from types import SimpleNamespace

    from hardware.sensors.tactile import pad_colour

    class _Sensor:
        """A sensor with a config and an ``rgb``, and a count of how often the second was asked for anything."""

        def __init__(self, mlp: str, reference: str) -> None:
            self.cfg = SimpleNamespace(mlp=mlp, reference=reference)
            self.asked = 0

        def rgb(self, env: int = 0) -> np.ndarray:
            self.asked += 1
            return np.full((2, 3, 3), 7, dtype=np.uint8)

    absent = _Sensor("", "")
    assert pad_colour(absent) is None, "a depth-plane sensor has no colour frame to paint"
    half = _Sensor("/tmp/n2rgb.pth", "")
    assert pad_colour(half) is None, "and half of the pair is the same absence, which the renderer refuses to build on"
    assert absent.asked == half.asked == 0, "the plane is read and no network is asked for a frame it cannot draw"

    whole = _Sensor("/tmp/n2rgb.pth", "/tmp/6k_ref.png")
    frame = pad_colour(whole)
    assert frame is not None and frame.shape == (2, 3, 3) and whole.asked == 1


def test_the_colour_sheet_photographs_its_pads_at_the_photograph_the_network_needs() -> None:
    """The second shipped sheet is a sheet *because* a colour frame cannot be rendered at the first one's grid.

    The network's answer is added to the reference picture pixel for pixel, so a sensor that carries one is a sensor whose
    grid is that picture's shape — and the tier's own grid is the one the weights and the photograph were both made at.
    A sheet that stated 64 x 64 with a network would not be a coarser colour frame, it would be a pair of files that do
    not agree (`hardware.sensors.vbts.read_reference`).
    """
    from pathlib import Path

    from tasks.config_file import load_task_config

    from hardware.sensors.pad import read_pad

    rig = read_pad("franka_pad_1e-05")
    sheet = load_task_config("examples/configs/tactile-pads-rgb.yml")
    entries = [entry for entry in sheet.sensors.entries if entry.kind == "tactile"]
    assert [entry.name for entry in entries] == ["pad_left", "pad_right"]
    for entry in entries:
        assert entry.mlp and entry.reference, (
            "a sheet named for its colour states the network and the picture, or it is the other sheet"
        )
        grid = pad_grid(entry)
        assert (grid.width, grid.height) == (400, 400), "the residual is added to the picture pixel for pixel"
        assert grid == rig.grid, "and that grid is the tier's own, which is the asset's"

        reference = Path(str(entry.reference))
        if reference.is_file():
            from PIL import Image

            assert Image.open(reference).size == (grid.width, grid.height), (
                "and the picture the sheet names is the shape the grid says it is"
            )
        assert Path(str(entry.mlp)).suffix == ".pth"


# ------------------------------------------------------------------------------------------------------------
# The arithmetic a placement is.
# ------------------------------------------------------------------------------------------------------------


def test_a_placement_and_a_pose_are_one_composition_in_two_frames() -> None:
    """``pad_frame`` states where a pad sits, ``pose_matrix`` reads a body pose, and both are 4x4 transforms [-].

    The round trip matters because the two are used on either side of the same multiply: a placement is built from an
    entry's numbers, and a body pose arrives from the solver as a ``wp.transform`` or from a recording as seven numbers.
    """
    frame = pad_frame((1.0, 2.0, 3.0), (0.0, 0.0, Q, Q))
    assert frame.shape == (4, 4)
    assert np.allclose(frame[:3, 3], (1.0, 2.0, 3.0))
    assert np.allclose(frame[:3, :3] @ frame[:3, :3].T, np.eye(3), atol=1e-12)

    values = np.array([1.0, 2.0, 3.0, 0.0, 0.0, Q, Q])
    assert np.allclose(pose_matrix(values), frame)


def test_a_pads_world_frame_is_its_bodys_pose_composed_with_its_placement() -> None:
    """The one quantity a pad has that its own vertices do not carry: where the gel *is*, as opposed to its shape."""
    from hardware.sensors.gel import GelPad

    spec = pad_spec(_entry())
    pad = GelPad(
        name=spec.name,
        rig=spec.rig(),
        offset=0,
        count=98,
        body_row=9,
        placement=spec.frame,
        frame0=np.eye(4),
    )
    pose = np.array([0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0])
    frame = pad.world_frame(pose)
    assert np.allclose(frame[:3, 3], (LEFT[0], LEFT[1], LEFT[2] + 0.5))


def test_the_paint_turns_either_picture_a_pad_gives_into_one_image() -> None:
    """The plane is a distance per pixel and the frame is a photograph, and a picture is one array of bytes.

    Both are the sensor's own output and both are painted here, which is what makes a recorded pad frame and a drawn pad
    panel the same picture. A plane deeper than the scale **saturates**, which is the statement the scale is for; a frame
    is pasted as it comes, because the network's answer is already in the reference photograph's units.
    """
    from hardware.sensors.tactile import pad_paint
    from hardware.sensors.tactile_constants import PAD_DEPTH_COLOUR, PAD_MARKER_COLOUR

    scale = 1.0e-3
    half = np.full((4, 4), scale / 2.0, dtype=np.float32)
    painted = pad_paint(half, scale)
    assert painted.shape == (4, 4, 3) and painted.dtype == np.uint8
    assert tuple(int(v) for v in painted[0, 0]) == tuple(
        int(v) for v in np.asarray(np.asarray(PAD_DEPTH_COLOUR) * 0.5, dtype=np.uint8)
    ), "half the scale is half the ramp"

    deep = pad_paint(np.full((4, 4), 10.0 * scale, dtype=np.float32), scale)
    assert tuple(int(v) for v in deep[0, 0]) == PAD_DEPTH_COLOUR, "deeper than the scale is the top of the ramp"

    frame = np.full((4, 4, 3), 9, dtype=np.uint8)
    assert np.array_equal(pad_paint(frame, 1.0e-6), frame), "a colour frame is not painted on any scale"

    marked = pad_paint(half, scale, markers=np.array([[1.0, 1.0]]))
    assert tuple(int(v) for v in marked[1, 1]) == PAD_MARKER_COLOUR
    assert np.array_equal(pad_paint(half, scale, markers=np.zeros((0, 2))), painted), "no markers, no dots"

    with pytest.raises(ValueError, match="depth plane"):
        pad_paint(np.zeros((4, 4, 4), dtype=np.uint8), scale)


def test_a_marker_dot_is_off_the_grid_rather_than_on_its_edge() -> None:
    """A dot's size is the picture's own proportion, and a dot the sensor did not see is not drawn.

    Clamping one onto the edge would draw a dot where the gel has no marker, which is the one thing a picture of a
    fabricated pad must not do — so a marker off the grid is dropped, exactly as :func:`pad_markers` returns it.
    """
    from hardware.sensors.tactile import pad_marker_dots
    from hardware.sensors.tactile_constants import PAD_MARKER_SPAN

    markers = np.array([[0.0, 0.0], [3.0, 2.0], [64.0, 0.0], [0.0, -1.0]])
    dots = pad_marker_dots(64, 64, markers)
    assert [radius for _, _, radius in dots] == [round(64 / PAD_MARKER_SPAN)] * 2
    assert dots[0] == (0.5, 0.5, dots[0][2]), "a pixel index names a pixel centre"
    assert [round(x) for x, _, _ in dots] == [0, 4], "the two markers off a 64 px grid are dropped, not clamped"
    wide = pad_marker_dots(400, 400, markers)
    assert [radius for _, _, radius in wide] == [round(400 / PAD_MARKER_SPAN)] * 3, "a 400 px picture holds the 64th"
    assert [round(x) for x, _, _ in wide] == [0, 4, 64]


def test_a_pads_picture_is_its_plane_or_its_frame_whichever_it_has() -> None:
    """The read a run records: one image per pad, from the pad's own renderer, whatever the cameras are drawn by.

    A sensor that states no network has no frame to paint and paints its depth plane; one that states both hands the
    network's picture over. The dots are drawn on either, because they are the one part of a tactile picture a reader
    recognises.
    """
    from types import SimpleNamespace

    from hardware.sensors.tactile import pad_picture
    from hardware.sensors.tactile_constants import PAD_DEPTH_COLOUR, PAD_MARKER_COLOUR

    class _Pad:
        """The four things the read asks a sensor for: its config, a plane, a frame, and its markers."""

        def __init__(self, *, network: bool) -> None:
            self.cfg = SimpleNamespace(
                mlp="/tmp/n2rgb.pth" if network else "",
                reference="/tmp/6k_ref.png" if network else "",
                grid=lambda: self,
            )
            self.frames = 0

        def depth(self, env: int = 0) -> np.ndarray:
            return np.full((2, 2), 1.0e-3, dtype=np.float32)

        def rgb(self, env: int = 0) -> np.ndarray:
            self.frames += 1
            return np.full((2, 2, 3), 9, dtype=np.uint8)

        def pad_state(self, env: int = 0):
            return None, None

        def renderer(self):
            return SimpleNamespace(markers=lambda state: np.array([[1.0, 1.0]]))

        def pixel_of(self, markers: np.ndarray) -> np.ndarray:
            return np.asarray(markers)

    plane_pad = _Pad(network=False)
    plane = pad_picture(plane_pad)
    assert plane.shape == (2, 2, 3)
    assert tuple(int(v) for v in plane[0, 0]) == PAD_DEPTH_COLOUR, "a full-scale press is the top of the ramp"
    assert tuple(int(v) for v in plane[1, 1]) == PAD_MARKER_COLOUR, "and its marker is drawn on it"
    assert plane_pad.frames == 0, "a sensor with no network is not asked for a frame it cannot draw"

    frame_pad = _Pad(network=True)
    frame = pad_picture(frame_pad)
    assert frame_pad.frames == 1
    assert tuple(int(v) for v in frame[0, 0]) == (9, 9, 9), "a pad with a network hands its own picture over"
    assert tuple(int(v) for v in frame[1, 1]) == PAD_MARKER_COLOUR
