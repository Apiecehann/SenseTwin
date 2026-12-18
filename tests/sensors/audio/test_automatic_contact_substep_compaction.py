"""Zero-gap compaction and optional energy-preserving substep blocks."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.automatic_contact_io import (
    open_automatic_contacts,
)
from tests.sensors.audio.test_automatic_contact_acoustics import (
    capture, summary,
)
from tests.sensors.audio.test_automatic_contact_substep_friction import (
    _captures, _derive, _save_capture, _write_sidecar,
)


def _replay(tmp_path, captures, block_size=1):
    path, _ = _save_capture(tmp_path, captures)
    _write_sidecar(tmp_path / "contact_substeps.npz", captures)
    batches = tuple(open_automatic_contacts(path).iter_batches())
    return _derive(batches, block_size)


def test_inert_substep_run_collapses_to_one_zero_span(tmp_path):
    pair = summary(impulse=0.02, tangent=(0.2, 0.0, 0.0),
                   work=0.0, slip=0.01, substeps=6, last=5)
    pair = replace(pair, rolling_work_j=0.0, spin_work_j=0.0,
                   slip_speed_m_s=1.0, rolling_speed_rad_s=0.0,
                   spin_speed_rad_s=0.0)
    result = _replay(tmp_path, (capture(0, pair),))
    assert len(result.friction_sources) == 1
    row = result.friction_sources[0]
    assert row.start_s == 0.0
    assert row.end_s == pytest.approx(0.01)
    assert row.power_w == 0.0
    assert row.normal_load_n == pytest.approx(2.0)
    assert row.tangential_force_world_n == pytest.approx((-20.0, 0.0, 0.0))
    assert row.slip_distance_m == pytest.approx(0.01)
    assert row.slip_speed_m_s == pytest.approx(1.0)
    assert result.diagnostics["substep_friction_emitted_rows"] == 1


def test_block_aggregation_preserves_energy_tracks_and_impacts(tmp_path):
    full = _replay(tmp_path / "full", _captures(2))
    blocked = _replay(tmp_path / "blocked", _captures(2), block_size=2)
    assert len(blocked.friction_sources) == 6
    assert blocked.strikes == full.strikes
    assert _work(blocked) == pytest.approx(_work(full))
    assert _normal_impulse(blocked) == pytest.approx(_normal_impulse(full))
    assert _tangent_impulse(blocked) == pytest.approx(_tangent_impulse(full))
    assert _slip(blocked) == pytest.approx(_slip(full))
    rows = sorted(blocked.friction_sources, key=lambda row: row.start_s)
    assert all(np.isclose(left.end_s, right.start_s)
               for left, right in zip(rows, rows[1:]))


def test_invalid_block_size_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="block size"):
        _replay(tmp_path, _captures(1), block_size=0)


def test_substep_geometry_holds_canonical_control_port_pose(tmp_path):
    captures = _captures(1)
    path, _ = _save_capture(tmp_path, captures)

    def mutate(row, _control, _pair, index):
        row["midpoint_world_m"] = (0.1 * index, 0.0, 0.0)

    _write_sidecar(tmp_path / "contact_substeps.npz", captures, mutate)
    batches = tuple(open_automatic_contacts(path).iter_batches())
    result = _derive(batches)
    assert all(row.position_world_m == (0.0, 0.0, 0.0)
               for row in result.friction_sources)


def _work(result):
    return sum(row.power_w * (row.end_s - row.start_s)
               for row in result.friction_sources)


def _normal_impulse(result):
    return sum(row.normal_load_n * (row.end_s - row.start_s)
               for row in result.friction_sources)


def _tangent_impulse(result):
    return tuple(sum(row.tangential_force_world_n[axis]
                     * (row.end_s - row.start_s)
                     for row in result.friction_sources) for axis in range(3))


def _slip(result):
    return sum(row.slip_distance_m for row in result.friction_sources)
