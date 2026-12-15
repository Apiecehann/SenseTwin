"""Acceptance configuration remains compatible with run-task audio."""
from pathlib import Path

import yaml

from sensetwin.envs.config_file import read_task_config

ACCEPTANCE = Path(r"C:\temp\SenseTwin\acceptance\physics_only.yaml")


def test_acceptance_yaml_round_trips_and_builds():
    sheet = read_task_config(ACCEPTANCE)
    restored = yaml.safe_load(yaml.safe_dump(sheet.settings))
    assert restored == sheet.settings
    cfg = sheet.build()
    assert sheet.task_id == "SenseTwin-Sonic-Collide-v0"
    assert cfg.scenery == "lab-real2sim"
    assert cfg.episode.length_s == 18.0
    assert cfg.scene.num_envs == 1
    assert cfg.sim.physics.use_cuda_graph is True
    assert cfg.sensors.automatic_contacts.capture_radius_m == 2.0
    assert cfg.sensors.automatic_contacts.shape_members == {}
