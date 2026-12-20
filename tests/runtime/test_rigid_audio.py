"""Check generic measured audio admission and session selection."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.io import wavfile

from scripts.collect_setup import _configure_task
from sensetwin.envs import audio_sensed, registry
from sensetwin.envs.rigid_audio import eligible
from sensetwin.learning.visualization.replay_audio import (
    render_observation_file,
)
from sensetwin.sensors.audio import online_pbr, strict_session
from sensetwin.sensors.audio.automatic_contact_runtime import (
    AutomaticContactRuntime,
)
from tests.runtime.test_cli_coupling import _args
from tests.sensors.audio.test_replay_intervals import (
    SHAPES, _archive, _captures, _control, _equal, replay_features,
)
from tests.sensors.audio.test_strict_session import (
    Observer, Sensor, _read, _solver,
)


@pytest.mark.parametrize("scene, reason", [
    ("Wipe", "traction and slip"),
    ("Tap", "striker and fixture rails"),
])
def test_missing_evidence(scene, reason):
    args = _args()
    args.audio_renderer = "pbr"
    with pytest.raises(ValueError, match=reason):
        _configure_task(args, f"SenseTwin-Sonic-{scene}-v0", 1)


def _scene():
    return registry.load_cfg("SenseTwin-Sonic-Collide-v0")()


def test_selection_by_evidence(monkeypatch):
    scene = _scene()
    monkeypatch.setattr(registry, "load_cfg", lambda key: lambda: scene)
    args = _args()
    args.no_tactile = True
    cfg = _configure_task(args, "independent-registration", 1)
    assert cfg.sensors.automatic_contacts.capture_substeps
    assert args.audio_renderer == "pbr"
    args = _args()
    args.no_tactile = args.no_audio = True
    cfg = _configure_task(args, "independent-registration", 1)
    assert not cfg.sensors.audio_entries()
    assert cfg.sensors.automatic_contacts is None


def test_mismatched_assets_fail_even_in_auto():
    cfg = _scene()
    cfg.scene.support.spawn = cfg.scene.specimen.spawn
    with pytest.raises(ValueError, match="support needs matching"):
        eligible(cfg)


def _native(monkeypatch):
    batch = object()
    native = SimpleNamespace(native_batch=batch)
    monkeypatch.setattr(online_pbr, "contact_renderer", lambda: native)
    monkeypatch.setattr(strict_session, "render_measured_interval", _solver)
    return batch


@pytest.mark.parametrize("level", ["off", "summary", "trace"])
def test_live_and_replay_point_history(tmp_path, monkeypatch, level):
    batch = _native(monkeypatch)
    rows = [_control(row) for row in _captures(2)]
    files = _archive(tmp_path, rows)
    monkeypatch.setattr(Observer.contacts, "rigid_work", level)
    client = online_pbr.OnlinePBR(Observer(), (Sensor(), Sensor()), 0)
    assert client.session.renderer.batch is batch
    live = [_read(client, row) for row in rows]
    _equal(live, replay_features(*files, SHAPES))
    path = tmp_path / "audio.wav"
    report = render_observation_file(
        files[0], path, automatic_path=files[1], rigid_work=level)
    expected = client.session.renderer.report
    audit = report["render_metadata"].get("rigid_diagnostic")
    assert audit == (expected.result() if expected else None)
    assert report["energy_audit"]["modal_input_work_j"] is None
    rate, pcm = wavfile.read(path)
    assert rate == 48000
    wave = np.concatenate([item[0].T for item in live])
    np.testing.assert_array_equal(pcm, np.clip(wave, -1, 1) * 32767)


def test_failed_solver_stops_both_paths(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("measured point solver failed")

    _native(monkeypatch)
    monkeypatch.setattr(strict_session, "render_measured_interval", fail)
    row = _control(_captures(1)[0])
    source, contacts = _archive(tmp_path, [row])
    client = online_pbr.OnlinePBR(Observer(), (Sensor(), Sensor()), 0)
    with pytest.raises(RuntimeError, match="solver failed"):
        client.advance(row)
    assert client.session.position == 0
    path = tmp_path / "audio.wav"
    path.write_bytes(b"existing")
    with pytest.raises(RuntimeError, match="solver failed"):
        render_observation_file(source, path, automatic_path=contacts)
    assert path.read_bytes() == b"existing"


def test_unlinked_capture_fails(tmp_path):
    from tests.sensors.audio.test_automatic_contact_substep_friction import (
        _save_capture,
    )
    rows = [_control(_captures(1)[0])]
    source, _ = _archive(tmp_path, rows)
    contacts, _ = _save_capture(tmp_path, rows)
    with pytest.raises(ValueError, match="source observation hash"):
        next(replay_features(source, contacts, SHAPES, renderer=object()))


def test_reset_rebinds_strict_session(monkeypatch):
    from sensetwin.envs import rigid_audio
    _native(monkeypatch)
    observer = Observer()
    monkeypatch.setattr(rigid_audio, "rigid_observer", lambda e: observer)
    monkeypatch.setattr(audio_sensed, "_sensor", lambda e, n: Sensor())
    recorder = SimpleNamespace(reset=lambda: None)
    runtime = AutomaticContactRuntime(observer.contacts, recorder)
    cfg = SimpleNamespace(sensors=SimpleNamespace(audio_observe=("left",)))
    env = SimpleNamespace(cfg=cfg, _automatic_contact_runtime=runtime)
    audio_sensed.prepare_online_audio(env)
    first = runtime.live_audio
    first.advance(_control(_captures(1)[0]))
    runtime.reset()
    audio_sensed.prepare_online_audio(env)
    second = runtime.live_audio
    assert second is not first
    assert second.session.renderer.previous is None
    assert second.session.position == 0


def _measured_solver(*args, **kwargs):
    from sensetwin.sensors.audio.pbr_engine.physics.prefix_balance import (
        Modal, Work,
    )
    steps = _solver(*args, **kwargs)
    for i, step in enumerate(steps):
        bank = Modal(i + 1., 1., 1., ((0, Work(4., -1.)),))
        step.verified.measurement = SimpleNamespace(banks=((0, bank),))
        step.verified.opening = SimpleNamespace(banks=((0, float(i)),))
    return steps


def test_signed_energy_and_terminal_storage(tmp_path, monkeypatch):
    _native(monkeypatch)
    monkeypatch.setattr(
        strict_session, "render_measured_interval", _measured_solver)
    source, contacts = _archive(tmp_path, [_control(_captures(1)[0])])
    report = render_observation_file(
        source, tmp_path / "audio.wav", automatic_path=contacts)
    audit = report["energy_audit"]
    assert audit["vibration_energy_j"] == 6.
    assert audit["friction_input_work_j"] == -6.
    assert audit["normal_input_work_j"] == 24.
    assert audit["modal_input_work_j"] == 18.
    assert audit["radiated_energy_j"] == 6.
    assert audit["nonradiative_loss_j"] == 6.
    assert audit["balance_residual_j"] == 0.
    assert audit["balance_tolerance_j"] > 0.
    assert audit["impact_input_work_j"] is None
