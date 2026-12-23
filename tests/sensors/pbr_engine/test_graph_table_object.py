"""The table object: a top with rigid-body coordinates on four legs."""
from __future__ import annotations

import math

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics.faces import (
    TABLE_RECEIVER,
    aperture as face_aperture,
    tilt,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    compile_assembly,
    flat_table_scene,
    table_scene,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.scene_table import (
    LEG_OFFSET_RATIO,
    leg_points,
)
from sensetwin.sensors.audio.pbr_engine.physics.sided_kernel import (
    sides_for,
)

_DIMS = (1.0, 0.65, 0.035)


def _coordinates(bank) -> list[str]:
    return [label.split(":")[-1] for label in bank.labels]


def test_the_table_object_carries_the_motion_of_its_legs():
    compiled = compile_assembly(table_scene(dims_m=_DIMS))
    names = _coordinates(compiled.bank)
    assert {"plate_heave", "plate_tilt_x", "plate_tilt_y"} <= set(names)
    kinds = {face.kind for face in compiled.mode_faces if face is not None}
    assert kinds == {"panel", "piston", "tilt"}


def test_every_mode_keeps_the_face_of_the_motion_it_carries():
    compiled = compile_assembly(table_scene(dims_m=_DIMS))
    for name, face in zip(_coordinates(compiled.bank), compiled.mode_faces):
        assert face is not None, name
        assert face.kind == _face_kind(name), name


def _face_kind(name):
    if "tilt" in name:
        return "tilt"
    if name.endswith("heave"):
        return "piston"
    return "panel"


def test_the_legs_sit_inside_the_top_at_the_measured_ratios():
    points = leg_points(_DIMS)
    assert len(points) == 4
    for x, y, z in points:
        assert abs(x) < _DIMS[0] / 2.0 and abs(y) < _DIMS[1] / 2.0
        assert z == 0.0
    assert all(math.isclose(abs(x) / _DIMS[0], LEG_OFFSET_RATIO[0])
               for x, _, _ in points)


def test_a_plate_without_legs_has_no_rigid_coordinates():
    bank = compile_assembly(flat_table_scene(
        dims_m=_DIMS, thickness_m=_DIMS[2])).bank
    assert len(bank.frequency_hz) > 12
    assert np.all(bank.frequency_hz > 0)
    assert not any("heave" in name or "tilt" in name
                   for name in _coordinates(bank))


def test_the_legs_lift_the_frame_out_of_the_bending_family():
    bank = compile_assembly(table_scene(dims_m=_DIMS)).bank
    names = _coordinates(bank)
    frame = [hz for name, hz in zip(names, bank.frequency_hz)
             if name.endswith("heave") or "tilt" in name]
    assert len(frame) == 3
    assert all(200.0 < hz < 1500.0 for hz in frame)
    assert min(bank.frequency_hz) < min(frame)


def test_a_rocking_face_needs_a_listener_off_its_normal():
    rows = [((), 500.0, 1.0)]
    axis = np.array([1.0, 0.0, 0.0])
    on_axis = face_aperture(tilt(_DIMS[:2], 0), rows).gain_at(500.0)[0]
    off_axis = face_aperture(
        tilt(_DIMS[:2], 0, receiver=TABLE_RECEIVER), rows
    ).gain_at(500.0)[0]
    assert abs(on_axis) < 1.0e-9
    assert abs(off_axis) > 1.0
    assert np.isfinite(axis).all()


def test_the_tabletop_states_open_air_on_both_faces():
    compiled = compile_assembly(table_scene(dims_m=_DIMS))
    panel_face = next(face for face in compiled.mode_faces
                      if face is not None and face.kind == "panel")
    assert panel_face.back is not None
    assert panel_face.back.environment == "free"
    assert len(sides_for(panel_face.back)) == 2


def test_the_frame_modes_radiate_through_the_table_receiver():
    compiled = compile_assembly(table_scene(dims_m=_DIMS))
    names = _coordinates(compiled.bank)
    gain = dict(zip(names, np.abs(compiled.bank.radiation_gain)))
    assert gain["plate_heave"] > 1.0
    assert gain["plate_tilt_x"] > 1.0
    assert gain["plate_tilt_y"] > 1.0


def test_the_table_defines_its_strike_port():
    spec = table_scene(dims_m=_DIMS)
    assert spec.contact_ports == ("plate.p0",)
    assert spec.name == "table"


def test_a_table_needs_a_positive_footprint():
    with pytest.raises(ValueError):
        table_scene(dims_m=(0.0, 0.65, 0.035))
