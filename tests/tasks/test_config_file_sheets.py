"""The two shipped sheets a run is handed, read back rather than described.

`examples/configs/move-cup.yml` states what the task provides and `examples/configs/sensors.yml` what a study wants of
it, and the pair is the two halves of one run. They are read here because an example is documentation that has to load,
and because that split is the whole of what this mechanism is for.
"""

from __future__ import annotations

import pytest

from tasks.config_file import load_task_config, read_task_config

from _config_file_scene import EXAMPLE, SENSORS, TASK, _move_cup


def test_the_shipped_example_is_the_sheet_it_says_it_is():
    """The example is documentation that has to load: it is the file a user copies and edits.

    It states what the task **provides** -- the task, the object on the table, the episode, and the sensors with the
    whole mount each one is -- and not one thing a run *wants* of them, which is `examples/configs/sensors.yml`'s own
    statement of roles. **The tier carries no camera, so this sheet is where the two measured mounts live**: the class's
    own config carries none, which is why the two specs differ, and they differ by exactly the camera half — the
    geometry hash, which leaves that half out, is the same. No entry here states a role either, so nothing is observed
    until a study's role file says so: the wrist's frames are recorded and not an input.
    """
    from tasks.move_cup.task import MoveCupTask

    cfg = load_task_config(EXAMPLE)
    assert cfg.meta.task_id == TASK
    assert cfg.cup_spawn_mode == "cube"
    assert cfg.episode.length_s == 22.0
    assert cfg.sensors.views == ("wrist", "scene"), "the sheet's own cameras, which the sensor sheet then narrows"
    assert cfg.sensors.observe == (), "a role is the sensor sheet's statement, and this sheet states none"
    assert cfg.sensors.entry("wrist").clipping_range == pytest.approx((0.0574, 1000.0)), "the palm's own near plane"
    scene = cfg.sensors.entry("scene")
    assert scene.fov_deg == pytest.approx(58.109208) and (scene.width, scene.height) == (480, 270)
    assert MoveCupTask(cfg).spec.spec_hash() != MoveCupTask(_move_cup()).spec.spec_hash(), (
        "the class carries no camera, so the sheet's cameras are what the two specs differ by"
    )
    assert MoveCupTask(cfg).spec.geometry_hash() == MoveCupTask(_move_cup()).spec.geometry_hash(), (
        "and they are the same task, which is what a replay checks"
    )


def test_the_two_shipped_sheets_are_the_two_halves_of_a_run():
    """What the task provides is not what a run wants, so the two shipped sheets state one half each.

    `examples/configs/move-cup.yml` states what the task **has**: one entry per sensor, each a whole mount, and no role —
    a role is what a *study* does with a sensor, so an entry that states none is data generation and not an observation.
    `examples/configs/sensors.yml` is the other half: a `roles:` list that selects the sensors this run carries and
    re-roles them (`hardware.sensors.views`), which a run is handed alongside the task sheet. A *mount* is the task
    sheet's — a role file states roles and has nowhere to put a position (`docs/02-tasks` §6a) — and the shipped study
    keeps both mounts as the sheet states them.
    """
    from hardware.sensors.views import read_views_config

    settings = read_task_config(EXAMPLE).settings
    assert "cameras" not in settings, "`cameras` is the deleted block; a sensor is an entry in `sensors` now"
    assert set(settings["sensors"]) == {"entries"}, "the sheet states the sensors, and no run-wide lens for them"
    assert all("role" not in entry for entry in settings["sensors"]["entries"]), (
        "which of them a run carries is the sensor sheet's statement, not this one's"
    )

    sensor_file = read_views_config(SENSORS)
    assert sensor_file.stated == ("roles",)
    assert sensor_file.block.names == ("wrist", "scene")
    assert sensor_file.task_fields() == ("sensors",), "a role is a statement about the task's own sensor entries"
