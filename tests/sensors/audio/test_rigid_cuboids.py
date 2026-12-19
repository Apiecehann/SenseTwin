"""Exercise a synthetic pair of specified stocks on the Slide scene."""

import math
from types import SimpleNamespace

import pytest

from scripts.collect_setup import _configure_task
from sensetwin.envs import registry, rigid_audio
from sensetwin.envs.audio_motion import acceptance_audio
from sensetwin.envs.automatic_contact_cfg import AutomaticContactCfg
from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics.group import compile_group_plan
from tests.runtime.test_cli_coupling import _args
from tests.sensors.audio.test_run_task_audio import _env, _robot_geometry


def _scene():
    cfg = registry.load_cfg("SenseTwin-Sonic-Slide-v0")()
    cfg.robot = "franka_panda"
    pair = (("specimen", "hardwood"), ("support", "aluminum"))
    cfg.sensors.automatic_contacts = AutomaticContactCfg(rigid_cuboids=pair)
    for name, material in pair:
        spawn = getattr(cfg.scene, name).spawn
        rho = resolve_si_material(material).density_kg_m3
        spawn.mass_props.mass = rho * math.prod(spawn.size)
    cfg.scene.support.spawn.rigid_props.kinematic_enabled = True
    return cfg


def _observer(monkeypatch):
    cfg = _scene()
    cfg.scene.specimen.prim_path = "{ENV_REGEX_NS}/TestCube"
    monkeypatch.setattr(registry, "load_cfg", lambda key: lambda: cfg)
    args = _args()
    args.no_tactile = True
    args.audio_renderer = "pbr"
    env = _env()
    env.cfg = _configure_task(args, "synthetic", 1)
    recorder = env._automatic_contact_recorder
    for key in ("shape_labels", "body_labels"):
        labels = tuple(label.replace("AudioSpecimen", "TestCube")
                       for label in getattr(recorder, key))
        setattr(recorder, key, labels)
    monkeypatch.setattr(acceptance_audio, "robot_collider_geometry",
                        lambda env, bodies: _robot_geometry())
    for mic in env.cfg.sensors.audio_entries():
        pose = (*mic.pos, *mic.rot)
        env.scene[f"audio_{mic.name}"] = SimpleNamespace(
            pose_w=lambda value=pose: [value])
    return rigid_audio.rigid_observer(env)


def test_declared_cuboid_observation(monkeypatch):
    from sensetwin.sensors.audio.pbr_engine.physics import (
        radiation_batch, radiation_geometry_warp, radiation_warp,
    )

    execute = radiation_batch.execute_window
    for module in (radiation_warp, radiation_geometry_warp):
        monkeypatch.setattr(module, "_MIN_GPU_ELEMENTS", float("inf"))
    monkeypatch.setattr(radiation_batch, "execute_window",
                        lambda tasks, **kw: execute(tasks, backend="numpy"))
    observer = _observer(monkeypatch)
    objects = observer.objects()
    frame = observer.microphone_frame(0.)
    assert frame.poses == tuple(mic.pose for mic in observer.mics)
    obs = observer.observation(0.1, 42, objects, (), (frame,))
    assert len(compile_group_plan(objects).groups) == 6
    assert obs.contact_mu == 0.35
    assert obs.specimen_dims_m == (0.06,) * 3
    assert obs.support_dims_m == (0.28, 0.28, 0.02)
    assert obs.primary_material == "aluminum"
    assert obs.secondary_material == "hardwood"
    assert objects[2].is_static
    assert not objects[1].is_static
    assert [mic.id for mic in obs.microphones] == ["left", "right"]
    labels = observer.contacts.body_members
    assert labels["/World/envs/env_0/TestCube"] == "specimen"
    assert "declared SI cuboids" in obs.provenance_note


def test_rig_tracks_table_translation():
    cfg = _scene()
    cfg.scene.table.init_state.pos = (0.6, 0., -0.025)
    assert rigid_audio.eligible(cfg)
    assert rigid_audio.eligible(cfg)
    first, second = cfg.sensors.audio_entries()
    assert first.pos == pytest.approx((0.32, -0.38, 0.28))
    assert second.pos == pytest.approx((0.88, 0.38, 0.28))


def test_mismatched_mass_is_fatal():
    cfg = _scene()
    cfg.scene.specimen.spawn.mass_props.mass = 0.15
    with pytest.raises(ValueError, match="conflicts"):
        rigid_audio.eligible(cfg)


def test_extra_colliders_are_fatal():
    cfg = _scene()
    cfg.scene.ridge = cfg.scene.support
    with pytest.raises(ValueError, match="unbound acoustic bodies"):
        rigid_audio.eligible(cfg)


def test_missing_contact_override_is_fatal():
    cfg = _scene()
    cfg.contact_materials = {}
    with pytest.raises(ValueError, match="friction override"):
        rigid_audio.eligible(cfg)


def test_unknown_acoustic_stock_is_fatal():
    cfg = _scene()
    cfg.sensors.automatic_contacts.rigid_cuboids = (
        ("specimen", "unknown"), ("support", "aluminum"))
    with pytest.raises(ValueError, match="unknown acoustic stock"):
        rigid_audio.eligible(cfg)
