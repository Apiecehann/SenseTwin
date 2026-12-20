"""Reports must remain independent of measured pressure and retention."""
import numpy as np
import pytest

from sensetwin.sensors.audio import rigid_work
from sensetwin.sensors.audio import strict_session as strict
from tests.sensors.audio.test_point_binding import _batch, _bind
from tests.sensors.audio.test_strict_session import (
    Observer, OnlinePBR, Sensor, _archive, _captures, _control, _read, _solver,
)


def test_geometry_and_load_are_independent():
    batch = _batch()
    data = batch.contact_points
    data["signed_gap_m"] = np.zeros(7)
    data["signed_gap_m"][2] = .01
    data["force_on_body0_world_n"][1:3] = 0.
    report = rigid_work.begin("trace").advance((_bind(batch),)).result()
    step = report["substeps"][0]
    first, second = step["pairs"][:2]
    assert not first["zero_load"] and first["contact"] == "contact"
    assert second["zero_load"] and second["contact"] == "separated"
    assert {p["world"] for p in step["pairs"]} == {0, 1}
    assert report["substeps"][1]["pairs"] == []


def test_missing_work_does_not_block_replay(tmp_path, monkeypatch):
    from sensetwin.learning.visualization.replay_audio import (
        render_observation_file,
    )
    from tests.runtime.test_rigid_audio import _native

    _native(monkeypatch)
    row = _control(_captures(1)[0])
    del row.contact_points["post_relative_velocity_m_s"]
    source, contacts = _archive(tmp_path, [row])
    report = render_observation_file(
        source, tmp_path / "out.wav", automatic_path=contacts,
        rigid_work="trace")
    audit = report["render_metadata"]["rigid_diagnostic"]
    assert not audit["available"]
    pair = audit["substeps"][0]["pairs"][0]
    assert not pair["available"] and pair["contact"] == "unknown"


def _readout(row, level):
    renderer = strict.StrictRenderer(object(), level)
    client = OnlinePBR(Observer(), (Sensor(), Sensor()), 0, renderer)
    pressure, features = _read(client, row)
    end = client.session.renderer.previous.verified
    return pressure, client.digital.codes, np.stack(features), end.span.stop


@pytest.mark.parametrize("archive", [False, True])
def test_levels_match(tmp_path, monkeypatch, archive):
    monkeypatch.setattr(strict, "render_measured_interval", _solver)
    row = _control(_captures(1)[0])
    if archive:
        _archive(tmp_path, [row])
    with monkeypatch.context() as patch:
        patch.setattr(rigid_work, "impulse_work_j", None)
        expected = _readout(row, "off")
    for level in ("summary", "trace"):
        actual = _readout(row, level)
        _same(expected, actual)


def _same(expected, actual):
    for a, b in zip(expected, actual, strict=True):
        np.testing.assert_array_equal(a, b)
