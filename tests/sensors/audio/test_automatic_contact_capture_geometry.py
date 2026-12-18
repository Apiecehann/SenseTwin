"""Compiled port coverage regressions for capture and graph limits."""
import math
from itertools import islice
from pathlib import Path

import pytest

from sensetwin.learning.visualization import replay_audio
from sensetwin.sensors.audio.automatic_contact_capture_geometry import (
    geometry_policy,
)
from sensetwin.sensors.audio.automatic_contact_apply import (
    StreamingApplyTransformer,
)
from sensetwin.sensors.audio.automatic_contact_acoustics import (
    derive_independent_automatic_contact_acoustics,
)
from sensetwin.sensors.audio.automatic_contact_stream_apply import (
    windowed_contact_reader,
)
from sensetwin.sensors.audio.automatic_contact_mapping import (
    Port, capture_evidence,
)
from sensetwin.sensors.audio.automatic_contact_ports import authored_ports
from tests.sensors.audio.automatic_contact_fixtures import (
    batch, objects, policy, registry, support,
)


def _port(name, member, position, normal=(0, 0, 1)):
    return Port(name, member, position, normal, 0.01, position, normal)


def _table_ports(spacing, member="table"):
    return tuple(
        _port(f"{member}{index}", member, (x, y, 0))
        for index, (x, y) in enumerate((
            (0, 0), (spacing, 0), (0, spacing), (spacing, spacing))))


def _block_ports(member="block", dims=(0.06, 0.06, 0.04)):
    ports = []
    for axis, size in enumerate(dims):
        for sign in (-1, 1):
            position = [0.0, 0.0, 0.0]
            normal = [0.0, 0.0, 0.0]
            position[axis] = sign * size / 2.0
            normal[axis] = sign
            ports.append(_port(
                f"{member}{axis}{sign}", member, tuple(position),
                tuple(normal)))
    return tuple(ports)


def _dense_finger_ports():
    return (
        _port("finger0", "finger", (-0.00875, 0.00758, 0.04525), (-1, 0, 0)),
        _port("finger1", "finger", (0.00875, 0.00758, 0.04525), (1, 0, 0)),
        _port("finger2", "finger", (0, -0.00002, 0.04525), (0, -1, 0)),
        _port("finger3", "finger", (0, 0.01518, 0.04525), (0, 1, 0)),
        _port("finger4", "finger", (0, 0.00758, 0.037), (0, 0, -1)),
        _port("finger5", "finger", (0, 0.00758, 0.0535), (0, 0, 1)),
    )


def test_sparse_table_coverage_is_not_shrunk_by_dense_fingers():
    settings = policy(capture_radius_m=0.01, derive_geometry_limits=True,
                      graph_position_drift_m=0.5,
                      graph_normal_drift_deg=55.0)
    ports = _table_ports(0.2) + _dense_finger_ports()
    derived = geometry_policy(settings, ports)
    assert derived.capture_radius_m == pytest.approx(0.2)
    assert derived.graph_position_drift_m == pytest.approx(0.2)
    assert derived.graph_normal_drift_deg == pytest.approx(30.0)
    assert derived.graph_rotation_drift_deg == pytest.approx(15.0)
    assert settings.capture_radius_m == 0.01


def test_block_face_contact_beyond_half_spacing_is_covered():
    settings = policy(capture_radius_m=0.01, derive_geometry_limits=True)
    ports = _block_ports(member="A") + _table_ports(0.05)
    sample = batch(0, (support(midpoint=(0.041, 0, 0.02)),))
    evidence = capture_evidence(
        sample, registry(external=True), ports,
        geometry_policy(settings, ports))
    assert evidence.contacts[0].port_a.member_id == "A"
    assert evidence.contacts[0].port_a.local_position == pytest.approx(
        (0, 0, 0.02))


@pytest.mark.parametrize("offset,accepted", ((0.2, True), (0.200001, False)))
def test_exact_coverage_boundary_is_inclusive_but_larger_gaps_fail(
        offset, accepted):
    settings = policy(capture_radius_m=0.01, derive_geometry_limits=True)
    ports = _table_ports(0.2, member="A")
    derived = geometry_policy(settings, ports)
    sample = batch(0, (support(midpoint=(-offset, 0, 0)),))
    if accepted:
        evidence = capture_evidence(
            sample, registry(external=True), ports, derived)
        assert evidence.contacts[0].port_a.local_position == pytest.approx(
            (0, 0, 0))
    else:
        with pytest.raises(ValueError, match="0 acoustic ports"):
            capture_evidence(sample, registry(external=True), ports, derived)


def test_explicit_graph_position_limit_remains_strict():
    settings = policy(capture_radius_m=0.01, derive_geometry_limits=True,
                      graph_position_drift_m=0.001)
    derived = geometry_policy(settings, _table_ports(0.2))
    assert derived.capture_radius_m == pytest.approx(0.2)
    assert derived.graph_position_drift_m == pytest.approx(0.001)


def test_disabled_derivation_and_single_port_layouts_keep_policy():
    settings = policy(capture_radius_m=0.02, graph_normal_drift_deg=55.0)
    ports = _table_ports(0.2)
    assert geometry_policy(settings, ports) is settings
    enabled = policy(capture_radius_m=0.02, derive_geometry_limits=True)
    single = (_port("only", "table", (0, 0, 0)),)
    assert geometry_policy(enabled, single) is enabled


def test_persistent_detector_receives_derived_policy():
    from types import SimpleNamespace

    settings = policy(capture_radius_m=0.01, derive_geometry_limits=True)
    detector = SimpleNamespace(
        policy=settings, diagnostics=SimpleNamespace(impacts=0))
    derive_independent_automatic_contact_acoustics(
        objects((SimpleNamespace(
            id="q", kind="point", position=(0.2, 0, 0),
            normal=(0, 0, -1), radius_m=0.01),)),
        (), registry(), settings, detector=detector)
    assert detector.policy.capture_radius_m == pytest.approx(0.2)


def test_real_v6_window_applies_with_compiled_port_coverage():
    root = Path(__file__).resolve().parents[3]
    folder = root / "outputs/sonic_collide_uniform_pbr_upright_v6_stable/audio"
    if not (folder / "automatic_contacts.npz").exists():
        pytest.skip("real Sonic Collide v6 artifact is not available")
    from tests.sensors.audio.automatic_contact_reader_fixtures import (
        open_recorded_capture,
    )
    contacts = open_recorded_capture(folder / "automatic_contacts.npz")
    if contacts is None:
        return
    settings = contacts.cfg.runtime_policy()
    with replay_audio.open_observation_artifact(
            folder / "audio_observation.npz") as observation:
        ports = authored_ports(observation.scene.group_objects, settings)
        derived = geometry_policy(settings, ports)
        expected = math.hypot(0.04, 0.04)
        assert derived.capture_radius_m == pytest.approx(expected)
        events, friction = _Sink(), _Sink()
        transformer = StreamingApplyTransformer(
            observation, windowed_contact_reader(contacts, observation),
            events, friction)
        applied = tuple(islice(transformer.iter_windows(), 1))
    assert len(applied) == 1
    assert applied[0].window.batches
    assert applied[0].observation.group_auto_measured


class _Sink:
    def __init__(self):
        self.events = []
        self.chunks = []

    def write_event(self, record):
        self.events.append(record)

    def write_chunk(self, chunk):
        self.chunks.append(chunk)
