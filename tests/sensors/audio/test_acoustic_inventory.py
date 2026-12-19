"""Keep the acoustic evidence inventory aligned with registered tasks."""

import re
from pathlib import Path

from sensetwin.envs import registry
from sensetwin.envs.sim2real_bench import all_tasks, legacy_all_tasks

ROOT = Path(__file__).resolve().parents[3]
INVENTORY = ROOT / "docs/sensors/audio/pbr_engine/coverage.md"


def _check_suite(name, expected, count):
    document = INVENTORY.read_text(encoding="utf-8")
    rows = re.findall(rf"^\| {name} \|.*$", document, re.MULTILINE)
    entries = re.findall(r"`([^`]+)`", " ".join(rows))
    assert len(entries) == count
    assert sorted(entries) == sorted(expected)


def test_acoustic_inventory():
    generic = set(registry.TASKS)
    sonic = {key for key in generic if key.startswith("SenseTwin-Sonic-")}
    current = set(all_tasks())
    historical = set(legacy_all_tasks())
    assert current & historical == {
        "3d_02_hang_mug",
        "aud_01_blind_pouring",
    }
    _check_suite("General", generic - sonic, 18)
    _check_suite("Sonic", sonic, 26)
    _check_suite("Sim", current, 26)
    _check_suite("Legacy", historical - current, 25)
    assert len(generic | current) == 70
    assert set(registry.task_ids()) == generic | current | historical
    for key in historical - current:
        assert registry.registration(key).task_id == key
