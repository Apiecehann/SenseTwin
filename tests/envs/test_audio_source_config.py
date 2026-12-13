"""AudioSourceCfg inheritance and explicit physical override tests."""
from __future__ import annotations

from types import SimpleNamespace

from sensetwin.envs.audio_source import start_audio_source  # noqa: E402
from sensetwin.sim.audio import AudioSourceCfg  # noqa: E402


def _source(sensor_material, sensor_threshold, **overrides):
    sensor = SimpleNamespace(cfg=SimpleNamespace(
        audio_material=sensor_material,
        impulse_force_threshold_n=sensor_threshold,
        n_mels=4,
    ))
    env = SimpleNamespace(
        num_envs=2,
        device="cpu",
        cfg=SimpleNamespace(sensors=SimpleNamespace(audio_observe=("mic",))),
        scene={"audio_mic": sensor},
    )
    start_audio_source(env, AudioSourceCfg(sensor="mic", device="cpu",
                                          **overrides))
    return env._audio_source_runtime.source


def test_source_physical_defaults_inherit_sensor_configuration():
    source = _source("wood_2", 0.9)
    assert source.material == "wood_2"
    assert source.impulse_force_threshold_n == 0.9


def test_explicit_source_overrides_are_independent():
    source = _source(
        "wood_2", 0.9, material="metal_2",
        impulse_force_threshold_n=None,
    )
    assert source.material == "metal_2"
    assert source.impulse_force_threshold_n == 0.9
    source = _source(
        "wood_2", 0.9, material=None,
        impulse_force_threshold_n=0.2,
    )
    assert source.material == "wood_2"
    assert source.impulse_force_threshold_n == 0.2


def test_source_config_defaults_are_none():
    cfg = AudioSourceCfg()
    assert cfg.material is None
    assert cfg.impulse_force_threshold_n is None
