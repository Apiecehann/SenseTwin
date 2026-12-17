"""Automatic capture rows retain interval-integrated power semantics."""
import pytest

from sensetwin.sensors.audio.automatic_contact_acoustics import (
    AutomaticContactFrictionSource,
)
from sensetwin.sensors.audio.pbr_engine.core.friction_stream import (
    row_from_contact,
)
from tests.sensors.pbr_engine.test_statistical_friction import _row


def _automatic_row(**changes):
    values = vars(_row(power=4.e-3)) | {
        "world": 0, "shape0": 0, "shape1": 1, "sample_time_s": 0.0,
        "slip_distance_m": 0.05, "occupied": True,
    } | changes
    return AutomaticContactFrictionSource(**values)


def test_schema_five_rows_default_to_interval_integrated_evidence():
    source = _automatic_row()
    assert source.power_evidence == "interval_integrated"
    normalized = row_from_contact(source)
    assert normalized.power_evidence == "interval_integrated"
    assert normalized.power_w == source.power_w
    assert normalized.tangential_force_world_n == (
        source.tangential_force_world_n)
    assert normalized.slip_speed_m_s == source.slip_speed_m_s


def test_automatic_adapter_rejects_unknown_power_evidence_marker():
    with pytest.raises(ValueError, match="Unknown friction power"):
        row_from_contact(_automatic_row(power_evidence="unknown"))
