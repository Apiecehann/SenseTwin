"""The legacy compiler's families are all registered against a face.

The exact-integral migration builds each mode's aperture from
``physics/body/families.py``. These tests keep that table honest: every label
the compiler can emit resolves, every coherent face kind has a builder, and
the diffuse class has a real unit phasor rather than the aperture's phase.
"""
from __future__ import annotations

from dataclasses import replace

import pytest

from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.core.flow import StageFinished
from sensetwin.sensors.audio.pbr_engine.physics import faces
from sensetwin.sensors.audio.pbr_engine.physics.body import (
    BodyResonatorState,
    compile_body_resonator,
)
from sensetwin.sensors.audio.pbr_engine.physics.body.pipeline import (
    _stage_body_modes,
)
from sensetwin.sensors.audio.pbr_engine.physics.body.stages import (
    _stage_geometry,
)
from sensetwin.sensors.audio.pbr_engine.physics.body.families import (
    COHERENT,
    FAMILIES,
    face_kinds,
    family_of,
)
from sensetwin.sensors.audio.pbr_engine.physics.bodies import (
    BodyGeometrySpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.modal.plate import (
    cantilever_bank,
)

_BODIES = {
    "solid_block": BodyGeometrySpec(
        "hardwood", "solid_block", 0.10, (0.05, 0.04, 0.03), 0.03, "free",
    ),
    "solid_sphere": BodyGeometrySpec(
        "steel", "solid_sphere", 0.30, (0.03, 0.03, 0.03), 0.03, "free",
    ),
    "closed_hollow_box": BodyGeometrySpec(
        "hardwood", "closed_hollow_box", 0.20, (0.12, 0.10, 0.06), 0.006,
        "free",
    ),
    "open_cyl_vessel": BodyGeometrySpec(
        "aluminum", "open_cyl_vessel", 0.14, (0.036, 0.12, 0.0005), 0.001,
        "table_resting",
    ),
    "thin_bowl_shell": BodyGeometrySpec(
        "porcelain", "thin_bowl_shell", 0.10, (0.06, 0.03, 0.004), 0.004,
        "table_resting",
    ),
    "porous_mat": BodyGeometrySpec(
        "open_cell_foam", "porous_mat", 0.05, (0.20, 0.20, 0.012), 0.012,
        "table_resting",
    ),
    "flat_table": BodyGeometrySpec(
        "hardwood", "flat_table", 1.0, (0.30, 0.20, 0.02), 0.02,
        "table_resting",
    ),
    "flat_plate": BodyGeometrySpec(
        "hardwood", "flat_plate", 0.50, (0.20, 0.15, 0.004), 0.004, "free",
    ),
    "stair_tread": BodyGeometrySpec(
        "mineral_stone", "stair_tread", 1.0, (0.30, 0.25, 0.03), 0.03,
        "fixed_static",
    ),
    "wire_rack": BodyGeometrySpec(
        "steel", "wire_rack", 0.20, (0.30, 0.004, 0.004), 0.004, "wire_rack",
    ),
    "solid_cylinder": BodyGeometrySpec(
        "steel", "solid_cylinder", 0.20, (0.004, 0.30, 0.004), 0.004, "free",
    ),
}


def _bench():
    return BodyGeometrySpec(
        "hardwood", "flat_table", 12.0, (0.80, 0.50, 0.030), 0.030,
        "table_resting",
    )


def _emitted_labels() -> set[str]:
    labels = set()
    for geom in _BODIES.values():
        bank = compile_body_resonator(
            resolve_si_material(geom.material), geom)
        labels.update(bank.labels)
    seated = compile_body_resonator(
        resolve_si_material("hardwood"), _BODIES["solid_block"], _bench())
    labels.update(seated.labels)
    cantilever = cantilever_bank(
        resolve_si_material("steel"), (0.2, 0.02, 0.002), 0.2, 0.06, 0.0)
    labels.update(cantilever.labels)
    return labels


def test_every_emitted_label_has_a_registered_family():
    for label in _emitted_labels():
        kind, model = family_of(label)
        assert model == COHERENT, label
        assert kind is not None and faces.supports(kind), label


def test_every_coherent_face_kind_has_an_aperture_builder():
    assert face_kinds()
    for kind in face_kinds():
        assert faces.supports(kind), kind


def test_every_family_has_a_physical_face():
    faceless = {label for label, (kind, _) in FAMILIES.items()
                if kind is None}
    assert not faceless


def test_the_model_classes_are_exclusive_and_known():
    models = {model for _, model in FAMILIES.values()}
    assert models == {COHERENT}
    for label, (kind, _) in FAMILIES.items():
        assert kind is not None, label


def test_the_bench_is_a_coherent_panel():
    assert family_of("table") == ("panel", COHERENT)


def _mode_rows(geom, support=None, points=None):
    state = BodyResonatorState(
        mat=resolve_si_material(geom.material),
        geom=geom,
        support_table=support,
        strike_points=points,
        contact_load=None,
        resolved_contact=False,
        strike_radii=None,
        structural_damping_scale=1.0,
        contact_radius_m=None,
    )
    _stage_geometry(state)
    try:
        _stage_body_modes(state)
    except StageFinished:
        # A family whose scene bank is the whole answer carries no rows.
        return None
    return state.modes


def _scene_faces(geom):
    """The face of every mode a whole-bank family takes from its scene."""
    from sensetwin.sensors.audio.pbr_engine.physics.graph import (
        compile_assembly,
    )
    from sensetwin.sensors.audio.pbr_engine.physics.graph import body_scene

    context = body_scene.BodyContext(
        geom=geom, mat=resolve_si_material(geom.material),
        points=body_scene.contact_points(geom, None),
    )
    return compile_assembly(body_scene.body_spec(context)).mode_faces


def test_every_compiled_mode_carries_its_registered_face():
    for geom in _BODIES.values():
        rows = _mode_rows(geom)
        if rows is None:
            assert all(face is not None for face in _scene_faces(geom)), (
                geom.shape
            )
            continue
        for row in rows:
            kind, model = family_of(row.label)
            if kind is None:
                assert row.face is None, row.label
                continue
            assert row.face is not None, row.label
            # A shell label names the family; a bowl body picks the cap
            # surface instead of the cylinder wall.
            allowed = {kind}
            if kind == "wall":
                allowed.add("cap")
            assert row.face.kind in allowed, row.label


def test_a_seated_body_carries_the_bench_face_off_its_normal():
    seated = replace(_BODIES["solid_block"], support_boundary="table_resting")
    rows = _mode_rows(seated, _bench())
    table = [row for row in rows if row.label == "table"]
    assert table
    for row in table:
        assert row.face is not None and row.face.kind == "panel"
        assert tuple(row.face.receiver) == faces.TABLE_RECEIVER
