"""Report explicit PBR collection readiness before simulation starts."""

from pathlib import Path

import pytest

from scripts.collect_args import build_parser
from scripts.collect_setup import prepare_collection
from sensetwin.envs import registry, rigid_audio


class ReadyForSimulation(Exception):
    """The collector reached environment construction."""


def _stop_before_simulation(*, cfg):
    assert cfg.sensors.automatic_contacts.capture_substeps
    _check_pair(cfg)
    raise ReadyForSimulation


@pytest.mark.parametrize("task", sorted(registry.TASKS))
def test_generic_startup(task, tmp_path, monkeypatch):
    args = build_parser().parse_args([
        "--task", task, "--episodes", "1", "--seed", "42",
        "--no-tactile", "--robot", "franka_panda",
        "--audio-renderer", "pbr", "--out", str(tmp_path),
    ])
    monkeypatch.setattr(
        registry, "load_env", lambda key: _stop_before_simulation
    )
    cfg = registry.load_cfg(task)()
    monkeypatch.setattr(registry, "load_cfg", lambda key: lambda: cfg)
    if task == "SenseTwin-Sonic-Collide-v0":
        with pytest.raises(ReadyForSimulation):
            prepare_collection(args)
        print(task, "ready for simulation")
        return
    with pytest.raises(ValueError) as result:
        prepare_collection(args)
    reason = str(result.value)
    print(task, reason)
    _check_pair(cfg)
    _check_reason(task, reason, cfg)


def _check_pair(cfg):
    assert cfg.sensors.audio_observe == ("left", "right")
    for mic in cfg.sensors.audio_entries():
        assert mic.microphone_model == "empirical_reference"
        assert mic.bind == "world"
        assert mic.pos is not None


def test_automatic_selection_keeps_unsupported_scene_silent():
    cfg = registry.load_cfg("SenseTwin-Sonic-Slide-v0")()
    assert not rigid_audio.eligible(cfg)
    assert not cfg.sensors.audio_entries()


def _check_reason(task, reason, cfg):
    gaps = rigid_audio.capability_gaps(cfg)
    if gaps:
        assert reason == "measured PBR requires: " + "; ".join(gaps)
        return
    assert reason.startswith("missing specimen collision surface")
    _check_assets(task)


def _check_assets(task):
    scene = registry.load_cfg(task)().scene
    for member in ("specimen", "support"):
        path = Path(rigid_audio._asset(scene, member))
        message = f"missing {member} collision surface"
        with pytest.raises(ValueError, match=message):
            rigid_audio._verify_block(path, member)
        print(task, path.name, message)


@pytest.mark.parametrize("scene, gap", [
    ("Slide", "cuboid acoustic materials"),
    ("Spin", "cuboid acoustic materials"),
    ("Scrape", "bind all colliders"),
    ("Roll", "curved traction"),
    ("Bounce", "curved traction"),
    ("RollRamp", "curved traction"),
    ("Place", "edge conditions"),
    ("Tap", "striker and fixture rails"),
    ("Wipe", "traction and slip"),
])
def test_unmodified_scene_gap(scene, gap):
    cfg = registry.load_cfg(f"SenseTwin-Sonic-{scene}-v0")()
    assert gap in " ".join(rigid_audio.capability_gaps(cfg))
