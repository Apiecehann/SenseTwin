"""Real cross-capture macro evidence regression for Sonic Collide."""
from pathlib import Path

import pytest

from sensetwin.learning.visualization.observation_reader import (
    open_observation_artifact,
)
from sensetwin.sensors.audio.automatic_contact_apply import resolve_registry
from sensetwin.sensors.audio.automatic_contact_acoustics import (
    derive_independent_automatic_contact_acoustics,
)
from sensetwin.sensors.audio.automatic_contact_io import (
    open_automatic_contacts,
)
from sensetwin.sensors.audio.automatic_contact_impact_stream import (
    MotionImpactDetector,
)
from sensetwin.sensors.audio.automatic_contact_ports import (
    AutomaticContactPortContext,
)
from tests.sensors.audio.test_automatic_contact_v5_motion_impacts import Sink


def test_real_v9_cross_capture_macro_emits_one_measured_impact():
    root = Path(__file__).resolve().parents[3]
    folder = root / "outputs/sonic_collide_audio_collide_v9_fixed_fast/audio"
    if not (folder / "automatic_contacts.npz").exists():
        pytest.skip("real Sonic Collide artifact is not available")
    contacts = open_automatic_contacts(folder / "automatic_contacts.npz")
    batches = tuple(contacts.iter_batches())
    with open_observation_artifact(folder / "audio_observation.npz") as obs:
        objects = obs.scene.group_objects
    registry = resolve_registry(contacts.cfg, batches[:1])
    policy = contacts.manifest["policy"]
    ports = AutomaticContactPortContext(objects, policy)
    sink = Sink()
    detector = MotionImpactDetector(
        objects, registry, policy, sink, port_context=ports)
    result = derive_independent_automatic_contact_acoustics(
        objects, batches, registry, policy, detector=detector,
        return_strikes=True)
    impacts = [record.payload["event"] for record in sink.events
               if record.payload["kind"] == "impact"]
    assert len(impacts) == 1
    event = impacts[0]
    assert event.time_s == pytest.approx(15.094333333333335)
    assert event.contact.port_a == "specimen.block.face_plus1"
    assert event.contact.port_b == "support.block.face_minus1"
    assert event.contact.impulse_ns == pytest.approx(0.020401498302817345)
    assert event.v_impact_m_s == pytest.approx(0.20955181121826172)
    mass_a, mass_b = 0.3879504, 0.06482146666666669
    reduced = mass_a * mass_b / (mass_a + mass_b)
    assert event.energy_j == pytest.approx(
        event.contact.impulse_ns ** 2 / (2 * reduced))
    assert result.diagnostics["generated_strikes"] == 1
    assert result.diagnostics["push_onsets"] == 4
    actuated = [record for record in sink.events
                if record.payload["source_id"] in {
                    "automatic:left_finger:specimen",
                    "automatic:right_finger:specimen"}]
    assert [record.payload["kind"] for record in actuated] == [
        "push_onset", "push_onset"]
