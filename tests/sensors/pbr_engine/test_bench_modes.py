"""The bench family: the table object's modes as rows of the resting body."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics.body.bench_modes import (
    bench_object,
    bench_rows,
    edge_loss,
)
from sensetwin.sensors.audio.pbr_engine.physics.body.families import (
    family_of,
)
from sensetwin.sensors.audio.pbr_engine.physics.bodies import (
    BodyGeometrySpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    compile_assembly,
    table_scene,
)
from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)

_BENCH = (1.0, 0.65, 0.035)
_COUPLING = 0.02


def _state(dims=_BENCH, material="hardwood", points=1):
    mat = resolve_si_material(material)
    mass = mat.density_kg_m3 * dims[0] * dims[1] * dims[2]
    bench = BodyGeometrySpec(
        mat.name, "flat_table", mass, dims, dims[2], "table_resting",
        material_prior=mat, environment="free",
    )
    return SimpleNamespace(
        support_table=bench,
        table_mat=mat,
        x=0.124,
        y=0.062,
        points=np.zeros((points, 3)),
    )


def _compiled(dims=_BENCH):
    return compile_assembly(table_scene(
        material="hardwood", dims_m=dims, thickness_m=dims[2]))


def test_the_rows_are_the_table_objects_own_modes():
    state = _state()
    rows = bench_rows(state, _COUPLING)
    bank = _compiled().bank
    assert len(rows) == len(bank.frequency_hz)
    np.testing.assert_allclose(
        [row.hz for row in rows], bank.frequency_hz, rtol=1.0e-12)


def test_every_row_names_the_face_it_radiates():
    for row in bench_rows(_state(), _COUPLING):
        kind, _ = family_of(row.label)
        assert kind == row.face.kind, row.label


def test_the_rows_keep_the_table_calibration():
    state = _state()
    loss = edge_loss(state)
    for row in bench_rows(state, _COUPLING):
        assert row.mass == pytest.approx(state.support_table.mass_kg / 4.0)
        assert row.weight == pytest.approx(math.sqrt(_COUPLING))
        assert row.extra_eta == pytest.approx(loss)
        assert row.wavenumbers is None


def test_a_rigid_row_carries_the_share_its_shape_always_sees():
    rows = {row.label: row for row in bench_rows(_state(), _COUPLING)}
    assert rows["table_heave"].pickup[0] == pytest.approx(1.0)
    assert rows["table_rock"].pickup[0] == pytest.approx(1 / math.sqrt(3.0))


def test_the_bending_rows_keep_the_footprint_average():
    state = _state()
    rows = [row for row in bench_rows(state, _COUPLING)
            if row.label == "table"]
    assert rows
    for row in rows:
        m, n = row.face.order[:2]
        x = np.sinc(m * state.x / (2 * _BENCH[0]))
        y = np.sinc(n * state.y / (2 * _BENCH[1]))
        assert row.pickup[0] == pytest.approx(.5 * x * y)


def test_a_bench_above_the_audio_band_keeps_its_structural_modes():
    state = _state(dims=(0.002, 0.002, 0.0005))
    rows = bench_rows(state, _COUPLING)
    assert min(row.hz for row in rows) > 20_000
    bank = _compiled(state.support_table.dims_m).bank
    np.testing.assert_allclose([row.hz for row in rows], bank.frequency_hz)


def test_every_row_reaches_every_strike_point():
    rows = bench_rows(_state(points=3), _COUPLING)
    assert all(row.pickup.shape == (3,) for row in rows)


def test_the_bench_material_resolves_from_the_body():
    state = _state(material="steel")
    rows = bench_rows(state, _COUPLING)
    assert rows
    assert float(np.max([row.hz for row in rows])) > 0.0


def test_the_object_and_its_rows_are_separate_jobs():
    state = _state()
    compiled = bench_object(state)
    assert compiled is not None
    assert compiled is bench_object(state)
    np.testing.assert_allclose(
        compiled.bank.frequency_hz,
        [row.hz for row in bench_rows(state, _COUPLING)],
        rtol=1.0e-12,
    )


def test_a_body_with_no_bench_has_no_object():
    assert bench_object(SimpleNamespace(support_table=None)) is None
