"""The legacy compiler's families are all registered against a face.

The exact-integral migration builds each mode's aperture from
``physics/body/families.py``. These tests keep that table honest: every label
the compiler can emit resolves, every coherent face kind has a builder, and
the diffuse class has a real unit phasor rather than the aperture's phase.
"""
from __future__ import annotations

import pytest

from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics import faces
from sensetwin.sensors.audio.pbr_engine.physics.body import (
    compile_body_resonator,
)
from sensetwin.sensors.audio.pbr_engine.physics.body.families import (
    COHERENT,
    DIFFUSE,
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
        assert model in (COHERENT, DIFFUSE), label
        assert kind is None or faces.supports(kind), label


def test_every_coherent_face_kind_has_an_aperture_builder():
    assert face_kinds()
    for kind in face_kinds():
        assert faces.supports(kind), kind


def test_the_porous_pad_is_the_only_faceless_family():
    faceless = {label for label, (kind, _) in FAMILIES.items()
                if kind is None}
    assert faceless == {"compression", "pad_shear"}


def test_the_model_classes_are_exclusive_and_known():
    models = {model for _, model in FAMILIES.values()}
    assert models == {COHERENT, DIFFUSE}
    for label, (kind, model) in FAMILIES.items():
        if kind is None:
            assert model == DIFFUSE, label
        if model == COHERENT:
            assert kind is not None, label


def test_the_bench_is_a_coherent_panel():
    assert family_of("table") == ("panel", COHERENT)


@pytest.mark.parametrize("label", ["bend", "weyl", "spheroidal", "surface_wave"])
def test_a_diffuse_mode_gets_a_unit_phasor_not_an_aperture_phase(label):
    kind, model = family_of(label)
    assert model == DIFFUSE
    rotation = faces.diffuse_rotation(label, 420.0)
    assert abs(rotation) == pytest.approx(1.0)
    assert rotation == faces.diffuse_rotation(label, 420.0)
    assert rotation != faces.diffuse_rotation(label, 421.0)
