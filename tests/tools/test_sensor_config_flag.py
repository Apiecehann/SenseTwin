"""``tools/run_task.py --sensor-config``: the sensors' roles stated by a file instead of by flags.

A run's cameras are decided by three sources and each is refused beside another: the task config's own ``sensors``
block — which states every sensor the task *has*, its kind and its whole mount — a sensor file (``--sensor-config``,
which states what each of those sensors is *for*), and the ``--camera-*`` flags. What is tested here is that the three
do not quietly merge: the file and the flags are refused at the runner, and a run that says nothing about observation
*keeps* what the config states rather than clearing it.

**A sensor is data and a role is a study's decision about it** (`docs/02-tasks` §13). The sheet states the two measured
mounts as entries and states no role, because what a task *has* is not what a study *wants*; this file is the one that
says which of those sensors a run carries and which of them the MDP reads. `resolve_cameras` is where the two halves meet
on one config, and the entries it leaves behind are the whole statement: `views` is their order, `observe` is the ones
whose role is ``observe``, and the observation group follows from those.

The params a role has nowhere to put — a lens, a resolution, a placement — are the task config's, and
`tests/tasks/test_config_file.py` is where a file's statement of them is typed. One test below follows a task sheet's
circular fisheye through `resolve_cameras`, so the two halves are known to meet at the resolved lens.

`resolve_cameras` is called on a built task config and never builds a scene, so every case below is a config build.
"""

from __future__ import annotations

from pathlib import Path

import pytest

SHEET = Path(__file__).resolve().parents[2] / "examples" / "configs" / "move-cup.yml"
"""The shipped sheet: where the measured pair is stated, and what ``_task_sheet`` copies before it edits one lens."""


def _write(tmp_path: Path, text: str, name: str = "sensors.yml") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def _cfg():
    """Builds the shipped move-cup task config from its own sheet: a config, not a simulation.

    Read from the sheet rather than constructed from the class, because the class declares no sensor of its own any more
    (`docs/02-tasks` §13) and the measured pair is data. This is the same config the lens flags land on, which is what
    makes the tests here and the flags' own tests about one object.
    """
    from tasks.config_file import load_task_config

    return load_task_config(SHEET)


def _task_sheet(tmp_path: Path, name: str, **settings) -> Path:
    """Writes the shipped sheet with the named top-level settings replaced, and returns its path.

    A *sheet* rather than a mutated config, because what the test below states is where a lens comes from: a file states
    the sensor block, the block's entries state the mounts, and one entry's lens is an edit there. Composing from the
    shipped sheet keeps every other number — the frame, the placement, the resolution — the measured one.
    """
    import yaml

    from tasks.config_file import read_task_config

    spec = read_task_config(SHEET)
    data = {"task": spec.task_id, **spec.settings, **settings}
    path = tmp_path / name
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def _resolve(cfg, sensor=None, *, projection=None, fov=None, observe=None):
    from tools.run_task import resolve_cameras

    return resolve_cameras(cfg, sensor=sensor, projection=projection, fov=fov, observe=observe)


def test_a_sensor_file_states_a_role_per_sensor_and_the_config_follows(tmp_path):
    """The roles land on the config's own entries, and the resolved lenses come back with them."""
    from hardware.sensors.views import read_views_config

    cfg = _cfg()
    read = read_views_config(
        _write(tmp_path, "roles:\n  - {name: wrist, role: observe}\n  - {name: scene, role: record}\n")
    )
    views, lenses = _resolve(cfg, read)
    assert views == ("wrist", "scene"), "both are carried, in the sheet's own order"
    assert cfg.sensors.views == ("wrist", "scene")
    assert cfg.sensors.observe == ("wrist",), "and only the observed one is an observation"
    assert sorted(lenses) == ["scene", "wrist"], "a recorded sensor is a camera like any other"
    assert cfg.sensors.observation() is not None, "an observed view is one observation group"


def test_a_sensor_the_sheet_does_not_name_is_one_the_run_does_not_build(tmp_path):
    """A wrist-only study is one role entry: the sheet is the run's own statement of which sensors it carries."""
    from hardware.sensors.views import read_views_config

    cfg = _cfg()
    read = read_views_config(_write(tmp_path, "roles:\n  - {name: wrist, role: observe}\n", "wrist.yml"))
    views, lenses = _resolve(cfg, read)
    assert views == ("wrist",)
    assert cfg.sensors.views == ("wrist",) and cfg.sensors.observe == ("wrist",)
    assert sorted(lenses) == ["wrist"], "a sensor that is not carried has no lens to resolve"


def test_a_role_for_a_sensor_the_task_does_not_declare_is_refused(tmp_path):
    """The task defines which sensors exist, so a role is checked against that list where the two meet.

    A config that carries only the scene camera is the narrowing a study does by *naming* one sensor in its role file,
    which is why the refusal below is about the sensors the task declares rather than about the run's own list.
    """
    from hardware.sensors.views import read_views_config
    from tasks.cfg import SensorsCfg

    cfg = _cfg()
    cfg.sensors = SensorsCfg(entries=(cfg.sensors.entry("scene"),))
    read = read_views_config(_write(tmp_path, "roles:\n  - {name: wrist, role: observe}\n", "role.yml"))
    with pytest.raises(ValueError) as excinfo:
        _resolve(cfg, read)
    assert "states a role for ['wrist']" in str(excinfo.value)
    assert "does not declare" in str(excinfo.value)
    assert "['scene']" in str(excinfo.value), "and it says which sensors the task does declare"


def test_a_role_lands_in_the_sensor_block_and_a_file_that_states_nothing_in_none(tmp_path):
    """One setting, one home is checked per *field*, and the field a role lands in is the sensor block itself.

    A role is a statement *about* the task's own sensor entries (`hardware.sensors.views`): the entries are the task
    config's ``sensors`` block, so that block is the task-config field the file's word lands in, and a file that states
    nothing lands in nothing. The mapping is what joins the file's word to the config's, because the two are not the
    same word — a file states a *role*, and the config it lands in calls the entry's field ``role``.
    """
    from hardware.sensors.views import read_views_config

    roles = read_views_config(_write(tmp_path, "roles:\n  - {name: wrist, role: observe}\n", "roles.yml"))
    assert roles.task_fields() == ("sensors",)
    quiet = read_views_config(_write(tmp_path, "{}\n", "quiet.yml"))
    assert quiet.task_fields() == (), "a file that states nothing lands in nothing"


def test_a_role_stated_by_both_files_is_refused(tmp_path, capsys):
    """One setting, one home: a *role* is the one statement both files can make.

    A task sheet states what a sensor *is* — its name, its kind, its whole mount and its lens — and a role file states
    what each one is *for*, so the two may be split, and the shipped pair is split exactly that way. The split holds only
    while one of the two states the role: a sheet whose entry states one and a file that states roles are one statement
    written twice, refused before anything is built rather than ordered.
    """
    from tasks.config_file import read_task_config
    from tools.run_task import main

    settings = read_task_config(SHEET).settings
    entries = [dict(entry) for entry in settings["sensors"]["entries"]]
    for entry in entries:
        if entry["name"] == "wrist":
            entry["role"] = "observe"
    sheet = _task_sheet(tmp_path, "task.yml", sensors={**settings["sensors"], "entries": entries})

    code = main(
        [
            "--task-config", str(sheet),
            "--sensor-config", str(_write(tmp_path, "roles:\n  - {name: wrist, role: record}\n", "roles.yml")),
            "--run-root", str(tmp_path / "runs"),
        ]
    )
    assert code == 3
    assert "one statement" in capsys.readouterr().err
    assert not (tmp_path / "runs").exists(), "refused before a run directory exists"


def test_a_task_sheet_states_a_lens_the_roles_have_nowhere_to_put(tmp_path):
    """The other half of the split: a param is the task's, and it reaches the run through the task sheet or a flag.

    The circular fisheye is the case a *file* is needed for — `fisheye_equidistant` framed at 180 degrees solves to
    f = 240 / (pi/2) = 152.79 px, so a 45-degree limit is a measurement disc of 120.0 px and everything outside it is a
    pixel the lens has no ray for, which a frame is masked black at (`hardware.sensors.camera`, `docs/04-hardware` §4).
    The sheet states *both* entries, because an entry is a whole mount and nothing is inherited: the scene camera below
    is the shipped one, restated so that only the wrist lens is this file's statement.
    """
    from tasks.config_file import read_task_config

    settings = read_task_config(SHEET).settings
    entries = [dict(entry) for entry in settings["sensors"]["entries"]]
    for entry in entries:
        if entry["name"] == "wrist":
            entry.update(projection="fisheye_equidistant", fov_deg=180.0, angular_limit_deg=45.0)
    sheet = _task_sheet(tmp_path, "task.yml", sensors={**settings["sensors"], "entries": entries})

    cfg = read_task_config(sheet).build()
    _, lenses = _resolve(cfg)
    assert lenses["wrist"].mode == "fisheye_equidistant"
    assert lenses["wrist"].focal_px == pytest.approx(152.79, abs=0.01)
    assert lenses["wrist"].domain_deg == 45.0
    assert cfg.sensors.entry("wrist").angular_limit_deg == pytest.approx(45.0)
    assert lenses["scene"].angular_limit_deg is None, "the sensor the sheet does not state kept its mount's own lens"


def test_a_run_that_states_no_observation_keeps_the_one_its_config_states(tmp_path):
    """A flag writes the field it states; a run that states none is not a run that cleared it.

    The observation is a *role* now (`hardware.sensors.kinds.ROLE_OBSERVE`), so it is the sensor file that states it and
    `resolve_cameras` that has to leave it alone when ``--camera-observe`` was not given — the flag used to write the
    observed set on every run, which silently discarded an ``observe:`` a file had stated.
    """
    from hardware.sensors.views import read_views_config

    cfg = _cfg()
    read = read_views_config(
        _write(tmp_path, "roles:\n  - {name: wrist, role: observe}\n  - {name: scene, role: record}\n")
    )
    views, _ = _resolve(cfg, read)
    assert views == ("wrist", "scene"), "the task's own views"
    assert cfg.sensors.observe == ("wrist",), "the role file's own observation"

    _resolve(cfg)  # the same config resolved again, with no observation stated at all
    assert cfg.sensors.observe == ("wrist",), "the run cleared an observation it never mentioned"


def test_a_flag_and_a_file_are_refused_together(tmp_path, capsys):
    """One statement of one thing: the file and the camera flags cannot both state the camera half.

    Refused by hand rather than by an argparse group, because the three flags are not exclusive with *each other*: a
    run re-lenses one view and observes it, and `--camera-fov` says which angle the projection it names is at
    (`tests/tools/test_run_task_flags.py` is that path).
    """
    from tools.run_task import main

    code = main(
        [
            "--sensor-config", str(_write(tmp_path, "roles:\n  - {name: wrist, role: observe}\n")),
            "--camera-observe", "wrist",
            "--run-root", str(tmp_path / "runs"),
        ]
    )
    assert code == 3
    assert "cannot agree with itself about its cameras" in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()


def test_a_sensor_file_that_cannot_be_read_is_a_usage_error(tmp_path, capsys):
    """Read before anything is built, like the task config: a broken file costs a message and no run directory."""
    from tools.run_task import main

    run_root = tmp_path / "runs"
    code = main(["--sensor-config", str(tmp_path / "absent.yml"), "--run-root", str(run_root)])
    assert code == 3
    assert "cannot be read" in capsys.readouterr().err
    assert not run_root.exists()

    bad = _write(tmp_path, "roles:\n  - {name: wrist, role: watch}\n", "bad.yml")
    assert main(["--sensor-config", str(bad), "--run-root", str(run_root)]) == 3
    assert "a role is one of" in capsys.readouterr().err
    assert not run_root.exists()
