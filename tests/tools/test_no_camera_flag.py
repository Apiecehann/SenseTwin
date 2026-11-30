"""``tools/run_task.py --no-camera``: a collection that builds no camera at all.

The sensor half of a run is stated once — by the task config's `sensors` block, a sensor file, or the `--camera-*` flags
— and this flag does not state it a second way: it *declines to build* what was stated. What is tested here is that the
decline is complete, that the declaration survives it, and that nothing else about the run moves.

This is stronger than `--no-video`, and the difference is the whole reason it exists: a view that is declared and never
read still renders on every control step that reads it, so `--no-video` saves the file and not the work. A camera is a
*kind* of sensor now (`docs/02-tasks` §13), so declining one is dropping that kind from the block — which is also what
makes the contact sensors the interesting half of the test: a jaw reading is the controller's grip check, it offers no
role to drop, and it has to survive a state-only collection untouched. So the facts below are the whole feature — no
camera is constructed, the sensors of every other kind are exactly as the sheet stated them, and the views a later
drawing has to rebuild are still written down (`docs/02-tasks` §12).
"""

from __future__ import annotations

from pathlib import Path

import pytest

TASK = "OSL-MoveCup-Franka-Warp-v0"

SHEET = Path(__file__).resolve().parents[2] / "examples" / "configs" / "move-cup.yml"
"""The shipped sheet: the class declares no sensor of its own, so this is where the two mounts come from."""


def _cfg():
    """Builds the shipped move-cup task config from its own sheet: a config, not a simulation."""
    from tasks.config_file import load_task_config

    return load_task_config(SHEET)


def _with_cameras():
    """Returns a task config carrying the views a study declared, and the lenses it resolved for them.

    The roles are the *study's* — the shipped sheet states the sensors and no role — so this is the one statement that
    turns two declared mounts into the two-camera run a collection is, and it is spelled the same way a run spells it:
    a role file, named on the command line.
    """
    from hardware.sensors.views import read_views_config
    from tools.run_task import resolve_cameras

    cfg = _cfg()
    read = read_views_config(
        _readable("roles:\n  - {name: wrist, role: observe}\n  - {name: scene, role: record}\n")
    )
    resolved, lenses = resolve_cameras(cfg, sensor=read, projection=None, fov=None, observe=None)
    return cfg, resolved, lenses


def _readable(text: str) -> Path:
    """Writes a sensor sheet under a temporary directory and returns its path."""
    import tempfile

    path = Path(tempfile.mkdtemp()) / "sensors.yml"
    path.write_text(text, encoding="utf-8")
    return path


def _bind_camera_group(cfg) -> None:
    """Binds the camera group the way the environment does.

    The group is *derived* from the entries whose role is `observe` and bound once, when the environment is built
    (`tasks.env.Environment` and `tasks.cfg.TaskCfg.__post_init__`), so a test that reads `camera_groups` has to make
    that binding itself rather than expect `resolve_cameras` to have made it.
    """
    cfg.observations.camera = cfg.sensors.observation()


def test_a_state_only_run_builds_no_camera_and_still_declares_them():
    """The two halves of the feature: nothing to render, and the statement a later drawing needs.

    The camera *kind* goes, and for two reasons at once. It is what `bind_sensors` constructs a scene entity from, so
    dropping the entries is what stops the render; and the observation group is derived from those same entries
    (`SensorsCfg.observation`), so an observed entry left behind would declare a group whose frames no run could fill —
    the rows-of-zeros failure `camera_groups` exists to refuse at spec time. Every other kind stays, which is the half a
    per-field edit could get wrong: a contact sensor offers no role, so no role can be dropped, and the jaw forces are
    what the controller's grip check reads.
    """
    from tools.run_task import state_only

    cfg, resolved, lenses = _with_cameras()
    assert resolved == ("wrist", "scene"), "the task did not resolve the declared views to begin with"
    assert cfg.sensors.observation() is not None, "the run observed a view to begin with"

    declared, observed = state_only(cfg, resolved)

    assert declared == ("wrist", "scene"), "the statement a drawing rebuilds from was lost"
    assert observed == ("wrist",), "which views entered the MDP was lost"
    assert cfg.sensors.views == (), "a camera is still declared and would still be constructed"
    assert cfg.sensors.observe == (), "an observation group is still derived and would be a group of zeros"
    assert cfg.sensors.observation() is None, "the MDP still carries a camera group"
    assert sorted(lenses) == ["scene", "wrist"], "the lens a drawing rebuilds was lost"
    assert tuple(entry.name for entry in cfg.sensors.entries) == ("contact", "hand_contact"), (
        "a state-only run dropped a sensor whose kind offers no role to drop"
    )
    assert all(entry.kind == "contact" for entry in cfg.sensors.entries), "the camera kind was not the one dropped"


def test_a_state_only_run_declares_no_camera_observation_group():
    """The spec half, read where the task builds its groups: no camera group means no picture in the MDP.

    `camera_groups` is the one derivation of that group (`tasks.move_cup.task`), reading the binding the environment
    makes, so this is the assertion the environment would make when it builds the task — without building a scene.
    """
    from tasks.spec import camera_groups
    from tools.run_task import state_only

    cfg, resolved, _ = _with_cameras()
    _bind_camera_group(cfg)
    assert len(camera_groups(cfg)) == 1, "the task declares one camera group when it observes a view"

    state_only(cfg, resolved)
    _bind_camera_group(cfg)
    assert camera_groups(cfg) == (), "a camera group survived a run that builds no camera"


def test_a_state_only_run_changes_nothing_but_its_cameras():
    """The constraint that makes a re-drawing a re-drawing: the scene a later pass rebuilds is this run's scene.

    A camera-free collection is only useful if everything else is left alone, because the poses it records are poses *of
    a scene* — the bodies, their placement, the appearance, the physics and the MDP all have to be the run's own, or the
    frames drawn later are of somewhere else. The sensor block is the one field that moves, and the contact entries
    inside it are checked above to be the same objects the sheet declared.
    """
    from tools.run_task import state_only

    cfg, resolved, _ = _with_cameras()
    before = cfg.to_dict()

    state_only(cfg, resolved)
    after = cfg.to_dict()

    changed = {
        key for key in set(before) | set(after) if before.get(key) != after.get(key)
    }
    assert changed == {"sensors"}, f"a state-only run moved something other than its sensors: {sorted(changed)}"


def test_no_camera_beside_video_is_refused_before_anything_is_built(tmp_path, capsys):
    """One statement said twice: with no camera built there is no frame to keep, and the refusal names both flags.

    Refused in the run and not by an argparse group, for the reason the camera-half flags are: the two are one
    *statement* with two halves rather than two spellings of one option, so the message says which of them to drop.
    """
    from tools.run_task import main

    run_root = tmp_path / "runs"
    code = main(["--task", TASK, "--no-camera", "--video", "--run-root", str(run_root)])

    assert code == 3
    err = capsys.readouterr().err
    assert "--no-camera" in err and "--video" in err
    assert not run_root.exists(), "a refused run wrote a run directory"


def test_the_switch_is_spelled_from_its_positive_name(capsys):
    """`--no-camera` means "build none", and the direction is not cosmetic.

    `argparse.BooleanOptionalAction` builds the second spelling by prefixing `no-` to whatever it is handed, so a
    declaration of `--no-camera` would produce `--no-camera`/`--no-no-camera` — and `--no-camera`, the spelling a run
    actually passes, would be the *negative* form, parsing as "build cameras". Measured before it was fixed: the flag
    parsed as `no_camera=False`, and the refusal below never fired because the run believed it had cameras.

    So the assertion is the meaning: passing `--no-camera` reaches the state-only refusal beside `--video`, which only a
    parsed-true switch can. A wrong base name sends the run off to build a scene instead.
    """
    from tools.run_task import main

    assert main(["--task", TASK, "--no-camera", "--video"]) == 3
    assert "--no-camera builds no camera" in capsys.readouterr().err
