"""Audio renderer strategy resolution and shared preset/CLI propagation."""

from __future__ import annotations

import argparse

import pytest

from scripts.lab_audio_args import add_lab_audio_args
from sensetwin.sensors.audio.audio_sensor import (
    AUDIO_FIELDS,
    AUDIO_RENDERERS,
    AudioKind,
    AudioSensor,
    AudioSensorCfg,
    resolve_audio_renderer,
)
from sensetwin.sensors.kinds import SensorCfg
from sensetwin.sensors.presets import lab_real2sim_entries


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, "pbr"), ("", "pbr"),
     ("pbr", "pbr")],
)
def test_resolve_audio_renderer_defaults_and_known_strategies(value, expected):
    assert resolve_audio_renderer(value) == expected


def test_resolve_audio_renderer_rejects_unknown_strategy():
    with pytest.raises(ValueError, match="unknown audio renderer"):
        resolve_audio_renderer("worldsonus")


def test_audio_sensor_cfg_defaults_to_pbr():
    assert AudioSensorCfg().renderer == "pbr"
    assert AudioSensorCfg(renderer="pbr").renderer == "pbr"


def test_audio_sensor_initialization_rejects_unknown_renderer(monkeypatch):
    base = AudioSensor.__mro__[1]
    monkeypatch.setattr(base, "__del__", lambda self: None)
    with pytest.raises(ValueError, match="unknown audio renderer"):
        AudioSensor(AudioSensorCfg(renderer="unknown"))


@pytest.mark.parametrize("renderer", AUDIO_RENDERERS)
def test_sensor_cfg_accepts_audio_renderers(renderer):
    entry = SensorCfg(name="mic", kind="audio", renderer=renderer,
                      microphone_model="empirical_reference")
    assert "renderer" in AUDIO_FIELDS
    assert entry.renderer == renderer
    assert AudioKind().build(entry).renderer == renderer


def test_audio_kind_build_defaults_empty_renderer_to_pbr():
    entry = SensorCfg(name="mic", kind="audio",
                      microphone_model="empirical_reference")
    assert AudioKind().build(entry).renderer == "pbr"


def test_audio_kind_build_rejects_unknown_renderer():
    entry = SensorCfg(name="mic", kind="audio", renderer="unknown")
    with pytest.raises(ValueError, match="unknown audio renderer"):
        AudioKind().build(entry)


def test_lab_real2sim_audio_renderer_defaults_to_pbr():
    entries = lab_real2sim_entries(include_audio=True)
    audio = next(entry for entry in entries if entry.kind == "audio")
    assert audio.renderer == "pbr"


def test_lab_real2sim_pbr_audio_renderer_is_independent_of_camera():
    entries = lab_real2sim_entries(
        renderer="ovrtx", audio_renderer="pbr", include_audio=True,
    )
    audio = next(entry for entry in entries if entry.kind == "audio")
    scene = next(entry for entry in entries if entry.name == "scene")
    assert audio.renderer == "pbr"
    assert scene.renderer == "ovrtx"


def test_lab_audio_args_default_and_help_describe_independent_strategy():
    parser = argparse.ArgumentParser()
    parser.add_argument("--renderer", default="ovrtx")
    add_lab_audio_args(parser)
    args = parser.parse_args([])
    assert args.audio_renderer is None
    assert args.renderer == "ovrtx"
    help_text = parser.format_help().lower()
    assert "microphone rendering strategy" in help_text
    assert "independent of the camera --renderer" in help_text


def test_lab_audio_args_accept_pbr_without_changing_camera_renderer():
    parser = argparse.ArgumentParser()
    parser.add_argument("--renderer", default="ovrtx")
    add_lab_audio_args(parser)
    args = parser.parse_args(["--audio-renderer", "pbr"])
    assert args.audio_renderer == "pbr"
    assert args.renderer == "ovrtx"
