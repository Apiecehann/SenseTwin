"""Sonic Collide contact materials and sensor restrictions."""

from __future__ import annotations

import pytest

from sensetwin.envs.registry import load_cfg
from sensetwin.sensors.kinds import SensorCfg


def _collide_cfg():
    return load_cfg("SenseTwin-Sonic-Collide-v0")()


def test_sonic_collide_pins_both_block_friction_slopes() -> None:
    materials = _collide_cfg().contact_materials
    for path in ("*/AudioSpecimen/*", "*/AudioSupport/*"):
        assert materials[path]["kf"] == 1000.0
        assert materials[path]["mu"] == 0.15


def test_sonic_collide_default_has_no_tactile_entries() -> None:
    cfg = _collide_cfg()

    assert cfg.meta.forbidden_sensor_kinds == ("tactile",)
    assert cfg.sensors.pad_entries() == ()
    assert cfg.validate() == []


def test_sonic_collide_rejects_explicit_tactile_injection() -> None:
    cfg = _collide_cfg()
    cfg.sensors.entries += (
        SensorCfg(
            name="injected_pad",
            kind="tactile",
            bind="panda_hand",
            pad="gelsight",
        ),
    )

    with pytest.raises(ValueError) as error:
        cfg.validate()

    message = str(error.value)
    assert "OSL-AudioCollide-Warp-v0" in message
    assert "tactile sensor 'injected_pad'" in message
    assert "before building the environment" in message
    assert "--no-tactile" in message
