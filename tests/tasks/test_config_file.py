"""A task config can be named by a file: ``tools/run_task.py --task-config full.yml``.

**Why this file exists.** A config file is the second way to name a task config after a registered id, and it is only
worth having if it means *exactly* what writing the same settings in Python means. Three properties carry that, and each
one is measured here rather than asserted from the implementation:

* **a file is applied through the config class**, never onto a built instance. The move-cup config derives its grasp
  geometry from the spawn mode, and two of those derivations are guarded by ``is None``, so an in-place edit keeps the
  old mode's numbers: measured on ``cup_spawn_mode: proxy``, a file reads ``grasp_z_offset`` **0.081169...`` and
  ``side_grasp_height`` **0.0**, against **0.05373** and **0.007** for the same change made on an instance. The file is
  therefore required to equal ``MoveCupCfg(cup_spawn_mode="proxy")`` field for field, which is the whole test;
* **a setting that does not land is an error.** A config class may write a field after it is set, and without a check
  all three of these are silent no-ops: ``decimation`` is written by the instance (40 -> **20**),
  ``gripper_closed_q`` is derived from the object (0.03 -> **0.028**), and the play variant pins its own identity
  (``target_cup: green`` -> **"blue"**);
* **reading a file needs no simulator** — only building the config it names does — so a sweep's files can be listed and
  checked before any GPU time is spent.

The refusals are the other half of the design, and they are all the same thing: an unknown setting, a wrong type, a
duplicated key, a ``null`` on a setting that declares a value, and an MDP ``func`` (a file sets settings, not code).
The cases that find a setting refused, and the two that read the shipped sheets, live beside this file in
`tests/tasks/test_config_file_refusals.py` and `tests/tasks/test_config_file_sheets.py`.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

from tasks.config_file import ConfigFileError, TASK_KEY, load_task_config, read_task_config

from _config_file_scene import EXAMPLE, REPO_ROOT, TASK, _entry, _load, _move_cup, _sensors, _write


def test_a_file_that_only_names_its_task_is_the_shipped_config(tmp_path):
    """The smallest file is the class itself: no settings means every declared value, derived as usual."""
    loaded = _load(tmp_path, "")
    assert loaded.meta.task_id == TASK
    assert loaded.to_dict() == _move_cup().to_dict()


def test_a_file_is_applied_through_the_class_so_the_derived_geometry_follows(tmp_path):
    """The property that decides how this is implemented: a file is a constructor call, not a mutation.

    ``cup_spawn_mode`` drives three derived fields, and the in-place route keeps two of them from the old mode. The
    numbers are the proxy cylinder's: a 81.169 mm grasp height above a centred origin and a side grasp at its centre of
    mass, against the cube's 53.73 mm and 7 mm.
    """
    from tasks.move_cup.cfg import MoveCupCfg

    loaded = _load(tmp_path, "cup_spawn_mode: proxy\n")
    assert loaded.to_dict() == MoveCupCfg(cup_spawn_mode="proxy").to_dict()
    assert loaded.grasp_z_offset == pytest.approx(0.08117, abs=1e-5)
    assert loaded.side_grasp_height == pytest.approx(0.0, abs=1e-9)
    assert loaded.gripper_closed_q == pytest.approx(0.026, abs=1e-9)
    # And the same change made on an instance is what this is avoiding.
    stale = MoveCupCfg()
    stale.cup_spawn_mode = "proxy"
    stale.__post_init__()
    assert stale.grasp_z_offset == pytest.approx(0.05373, abs=1e-9)
    assert stale.side_grasp_height == pytest.approx(0.007, abs=1e-9)


def test_an_integer_is_read_as_a_float_where_the_config_declares_one(tmp_path):
    """YAML has one number type, so ``length_s: 22`` is ``22.0`` rather than a refusal of ``int`` against ``float``."""
    loaded = _load(tmp_path, "episode:\n  length_s: 30\n")
    assert loaded.episode.length_s == 30.0
    assert isinstance(loaded.episode.length_s, float)
    assert loaded.episode_length_s == 30.0


def test_a_mapping_is_merged_into_the_declared_block(tmp_path):
    """A block is merged key by key, so setting one term's weight keeps its sibling's and its own other parameters."""
    loaded = _load(tmp_path, "rewards:\n  grasp:\n    weight: 2.5\n    params:\n      max_distance: 0.1\n")
    assert loaded.rewards.grasp.weight == 2.5
    assert loaded.rewards.grasp.params["max_distance"] == 0.1
    assert loaded.rewards.lift_cup.weight == _move_cup().rewards.lift_cup.weight
    # A parameter the class derives afterwards is still derived: `params["closed_q"]` is the grip width, not the file's.
    assert loaded.rewards.grasp.params["closed_q"] == pytest.approx(0.028, abs=1e-9)


def test_a_file_states_the_sensor_list_the_config_declares(tmp_path):
    """The data-generation decision this mechanism exists for, and it reaches the spec hash like any other setting.

    ``sensors.entries`` is a list of blocks, so a file names its own sensors one entry at a time and the loader types the
    list as the tuple the config declares. That shape is what makes the names the file's: a mapping's keys belong to the
    class, so a file could only ever address the sensors the class already declared, while a list is a shape a file adds
    an entry to — which is how a sheet carries a camera the task class does not.
    """
    from tasks.move_cup.task import MoveCupTask

    loaded = _load(tmp_path, _sensors(_entry("wrist")))
    assert isinstance(loaded.sensors.entries, tuple), "a list of blocks is the tuple the config declares"
    assert loaded.sensors.views == ("wrist",)
    assert MoveCupTask(loaded).record_spec()["metadata"]["camera_views"] == ["wrist"]
    assert MoveCupTask(loaded).spec.spec_hash() != MoveCupTask(_move_cup()).spec.spec_hash()


def test_a_file_states_what_an_episodes_appearance_may_vary(tmp_path):
    """The appearance ranges are settings like any other, and the keys are the bodies the task builds.

    Both scopes are named here: a light by its rig key and a body by its shape-label expression — and a body's *map* as
    well as its paint, which is a separate block because it acts on a separate array. What the file cannot do is *add* a
    key — a mapping is merged into the block the class declares — so the shipped rig's two lights and the family's own
    objects are the whole addressable set, and an expression for a body this task does not build is the config's own
    error rather than a setting that would never land.
    """
    loaded = _load(
        tmp_path,
        "appearance:\n"
        "  lighting:\n"
        "    enabled: true\n"
        "    mode: run\n"
        "    lights:\n"
        "      key:\n"
        "        draw:\n"
        "          direction_deg: 30\n"
        "      lamp:\n"
        "        draw:\n"
        "          chance: 0.5\n"
        "          position: [0.2, 0.2, 0.1]\n"
        "  paint:\n"
        "    Cup_:\n"
        "      hue_deg: 25\n"
        "      value: 0.2\n",
    )
    assert loaded.appearance.stated() is True
    assert loaded.appearance.lighting.enabled is True
    assert loaded.appearance.lighting.mode == "run"
    assert loaded.appearance.lighting.lights["key"].draw.direction_deg == 30.0
    lamp = loaded.appearance.lighting.lights["lamp"]
    assert lamp.draw.chance == 0.5 and lamp.draw.position == (0.2, 0.2, 0.1)
    assert lamp.draw.aim == "centre", "a field the file does not name keeps the value the class declares"
    assert loaded.appearance.paint["Cup_"].hue_deg == 25.0
    assert loaded.appearance.paint["Cup_"].saturation == 0.0
    assert loaded.appearance.paint["Table"].held() is True, "... for every key, not only the one that was named"

    # The table is the kit's own body expression, so it is addressable without the family having to restate it.
    table = _load(tmp_path, "appearance:\n  paint:\n    Table:\n      value: 0.4\n")
    assert table.appearance.paint["Table"].value == 0.4
    assert table.appearance.stated() is True

    with pytest.raises(ConfigFileError, match="is not a key of appearance.paint"):
        _load(tmp_path, "appearance:\n  paint:\n    Plate:\n      value: 0.4\n")

    # The painted object's map is settable from a file too, because the kit declares that key **held** — it asks for the
    # map the object already has — so the key is addressable whether or not the scene was built with the object in it.
    mapped = _load(
        tmp_path,
        "appearance:\n  texture:\n    Vase:\n      pattern: checker\n      repeat: [4, 2]\n      repeat_jitter: 0.5\n",
    )
    assert mapped.appearance.texture["Vase"].pattern == "checker"
    assert mapped.appearance.texture["Vase"].repeat == (4.0, 2.0)
    assert mapped.appearance.texture["Vase"].repeat_jitter == 0.5
    assert mapped.appearance.texture["Vase"].squares == 8, "a field the file does not name keeps the class's value"
    assert mapped.appearance.stated() is True

    with pytest.raises(ConfigFileError, match="is not a key of appearance.texture"):
        _load(tmp_path, "appearance:\n  texture:\n    Cup_:\n      pattern: checker\n")


def test_a_file_turns_the_painted_object_on_with_a_flag(tmp_path):
    """The one scene setting a file could not state: the object *is* a path a function computes.

    ``vase`` is ``RigidObjectCfg | bool | None``, so the annotation is what types the file's setting and a flag is what
    a file writes; the object itself is built when the scene is bound (`tasks.kit.bind_asset_paths`), which is the first
    moment the asset cache may be touched. A number there is refused: that is the hole that typing a `None`-declared
    field against its own annotation closed.
    """
    assert _load(tmp_path, "scene:\n  vase: true\n").scene.vase is True
    assert _load(tmp_path, "scene:\n  vase: false\n").scene.vase is False
    with pytest.raises(ConfigFileError) as excinfo:
        _load(tmp_path, "scene:\n  vase: 3\n")
    assert excinfo.value.setting == "scene.vase", "the refusal names the setting, not the block it sits in"


def test_a_file_states_each_views_lens_by_name(tmp_path):
    """The per-camera half of the data-generation decision, and the reason a lens is stated entry by entry.

    A file addresses one camera's lens the way it addresses any other statement — by stating that camera's own entry —
    so a sweep can hold one sheet per camera rather than one per run: a 200-degree wrist fisheye beside a scene camera
    whose resolution is halved is two cameras stated in one file, which no run-wide flag can say. The scene's *angle* is
    what the resolution may not move: 240 x 135 is the same 58.109208 degrees sampled on fewer pixels.
    """
    from tasks.move_cup.task import MoveCupTask

    wrist, scene = _entry("wrist"), _entry("scene")
    wrist.update(projection="fisheye_equidistant", fov_deg=200)
    scene.update(width=240, height=135)
    loaded = _load(tmp_path, _sensors(wrist, scene))
    wrist_mount, scene_mount = loaded.sensors.resolved_mounts()
    assert wrist_mount.lens.mode == "fisheye_equidistant"
    assert wrist_mount.lens.horizontal_fov_deg == pytest.approx(200.0)
    assert scene_mount.lens.mode == "perspective"
    assert (scene_mount.width, scene_mount.height) == (240, 135)
    assert scene_mount.lens.horizontal_fov_deg == pytest.approx(58.109, abs=1e-3), "a resolution is not a re-frame"

    metadata = MoveCupTask(loaded).spec.metadata
    assert metadata["camera_mounts"]["wrist"]["fov_deg"] == pytest.approx(200.0)
    assert metadata["camera_mounts"]["scene"]["width"] == 240
    assert MoveCupTask(loaded).spec.spec_hash() != MoveCupTask(_move_cup()).spec.spec_hash()

    # The run-wide fields are the other scope, and a file may use both: an entry that states no projection of its own is
    # the one the block's statement reaches, and an entry that states its own angle keeps it.
    wide_wrist, wide_scene = _entry("wrist"), _entry("scene")
    wide_wrist.pop("projection")
    wide_wrist["fov_deg"] = 90
    wide_scene.pop("projection")
    mixed = _load(tmp_path, _sensors(wide_wrist, wide_scene, projection="fisheye_equisolid"))
    modes = mixed.sensors.resolved_mounts()
    assert modes[0].lens.mode == "fisheye_equisolid", "the file states the run-wide projection for every view"
    assert modes[0].lens.horizontal_fov_deg == pytest.approx(90.0)
    assert modes[1].lens.mode == "fisheye_equisolid", "... and a view whose angle the file leaves alone keeps its own"
    assert modes[1].lens.horizontal_fov_deg == pytest.approx(58.109208, abs=1e-6)


def test_a_file_states_where_a_camera_stands_as_well_as_what_it_looks_through(tmp_path):
    """A camera's placement is one of the study's independent variables, so a sheet has to be able to state it.

    The same entry that carries a lens carries ``eye``/``lookat``/``up``, and a file's list is the tuple the config
    declares — one vocabulary, typed once. The placement is what a *camera sweep* varies, so the check that matters is
    that a file can move one view without touching the other and without re-framing either: the moved camera's lens is
    still the shipped mount's own, to the object.
    """
    from tasks.move_cup.task import MoveCupTask

    shipped = load_task_config(EXAMPLE).sensors.resolved_mounts()
    scene = _entry("scene")
    scene.update(eye=[1.20, -1.10, 0.95], lookat=[0.56, 0.0, 0.05])
    loaded = _load(tmp_path, _sensors(_entry("wrist"), scene))
    stated = loaded.sensors.entry("scene")
    assert stated.eye == (1.20, -1.10, 0.95), "a file's list is the tuple the config declares"

    wrist, moved = loaded.sensors.resolved_mounts()
    assert moved.position == (1.20, -1.10, 0.95)
    assert moved.lens == shipped[1].lens, "moving a camera is not re-framing it"
    assert wrist == shipped[0], "and the other view is the sheet's own camera, to the object"

    metadata = MoveCupTask(loaded).spec.metadata
    assert metadata["camera_mounts"]["scene"]["eye"] == [1.20, -1.10, 0.95]
    assert MoveCupTask(loaded).spec.spec_hash() != MoveCupTask(_move_cup()).spec.spec_hash(), (
        "a collection drawn from another place is another dataset"
    )
    assert MoveCupTask(loaded).spec.geometry_hash() == MoveCupTask(_move_cup()).spec.geometry_hash(), (
        "and the same task, which is what a replay checks"
    )


def test_a_file_states_what_carries_a_camera_and_whose_axes_it_is_placed_in(tmp_path):
    """A camera's frame is the other half of a placement, and a sheet states it the way it states the placement.

    ``bind`` and ``frame`` are the two fields that turn an entry into a *slot*: the entry states the frame the camera is
    bolted to (``world`` for the free one, a prim path within the environment for a body) and whose axes the placement
    is in. What the check is about is that a file can re-bolt one view to the table, keep the other, and that the
    scene's own check runs on the file's value — a bind this scene does not carry is the *file's* error.
    """
    from hardware.sensors.camera import FRAME_ABSOLUTE, camera_prim_path

    rebolted = _entry("wrist")
    rebolted.update(bind="Table", frame="absolute", eye=[0.5, 0.0, 1.2], lookat=[0.5, 0.0, 0.0])
    loaded = _load(tmp_path, _sensors(rebolted, _entry("scene")))
    stated = loaded.sensors.entry("wrist")
    assert stated.bind == "Table"
    assert stated.frame == FRAME_ABSOLUTE
    wrist, scene = loaded.sensors.resolved_mounts()
    assert wrist.bind == "Table" and wrist.frame == FRAME_ABSOLUTE
    assert wrist.position == (0.5, 0.0, 1.2)
    assert camera_prim_path(wrist) == "{ENV_REGEX_NS}/Table/Camera_wrist", "and the prim follows the bind"
    assert scene.bind is None, "the other view states `world`, which is the environment itself"

    misspelt = _entry("wrist")
    misspelt["bind"] = "Tabel"
    with pytest.raises(ConfigFileError) as excinfo:
        _load(tmp_path, _sensors(misspelt))
    assert "does not carry" in str(excinfo.value), "a bind this scene cannot place is the file's error, not a traceback"


def test_a_file_that_names_a_camera_of_its_own_has_to_define_it(tmp_path):
    """The names are the file's, so a camera the tier does not carry is a camera the file has to state whole.

    This is what the *list* shape is for: a mapping's keys belong to the class, so a file could only address the cameras
    the class already declares, while a list lets a sheet name one of its own — the base, the table, a second arm — and
    then everything about it is the sheet's, because the tier carries no mount for it to inherit. An entry that leaves a
    field of its mount out is refused by name.
    """
    from hardware.sensors.camera import camera_prim_path

    with pytest.raises(ConfigFileError) as excinfo:
        _load(tmp_path, _sensors({"name": "tabletop", "kind": "camera", "fov_deg": 60}))
    assert "states no bind" in str(excinfo.value) and "carries no mount" in str(excinfo.value), (
        "a name with no mount behind it is no camera"
    )

    loaded = _load(
        tmp_path,
        _sensors(
            {
                "name": "tabletop",
                "kind": "camera",
                "bind": "Table",
                "eye": [0.30, -0.40, 1.10],
                "lookat": [0.50, 0.0, 0.05],
                "up": [1.0, 0.0, 0.0],
                "projection": "perspective",
                "fov_deg": 60,
                "width": 320,
                "height": 180,
            },
            _entry("scene"),
        ),
    )
    tabletop, scene = loaded.sensors.resolved_mounts()
    assert tabletop.name == "tabletop", "the task's own name, carried by its own entry"
    assert camera_prim_path(tabletop) == "{ENV_REGEX_NS}/Table/Camera_tabletop"
    assert tabletop.lens.horizontal_fov_deg == pytest.approx(60.0)
    assert (tabletop.width, tabletop.height) == (320, 180)
    assert scene == load_task_config(EXAMPLE).sensors.resolved_mounts()[1], "and the sheet's view beside it is untouched"
    assert loaded.sensors.views == ("tabletop", "scene"), "the file's own panel order"


def test_the_file_itself_is_checked_before_any_setting_is(tmp_path):
    """Missing, empty, not a mapping, not YAML, no task key, or an id that is not registered: six refusals."""
    missing = tmp_path / "absent.yml"
    for path, fragment in (
        (missing, "cannot be read"),
        (_write(tmp_path, "", name="empty.yml"), "is empty"),
        (_write(tmp_path, "- a\n- b\n", name="list.yml"), "holds a list"),
        (_write(tmp_path, f"task: {TASK}\n  bad: [1, 2\n", name="bad.yml"), "not valid YAML"),
        (_write(tmp_path, "cup_spawn_mode: proxy\n", name="untasked.yml"), "does not name its task"),
        (_write(tmp_path, "task: OSL-Nope-v0\n", name="nope.yml"), "unknown task id"),
    ):
        with pytest.raises(ConfigFileError) as excinfo:
            read_task_config(path)
        assert fragment in str(excinfo.value), (path.name, str(excinfo.value))
    with pytest.raises(ConfigFileError) as excinfo:
        read_task_config(_write(tmp_path, "task: 7\n", name="num.yml"))
    assert excinfo.value.setting == TASK_KEY


def test_two_loads_share_nothing_and_neither_touches_the_class(tmp_path):
    """A loader that handed out the class's own nested objects would make one run's edit another run's config."""
    path = _write(tmp_path, f"task: {TASK}\nrewards:\n  grasp:\n    weight: 3.0\n")
    first, second = load_task_config(path), load_task_config(path)
    assert first.rewards is not second.rewards
    first.rewards.grasp.weight = 9.0
    first.rewards.grasp.params["max_distance"] = 99.0
    assert second.rewards.grasp.weight == 3.0
    assert _move_cup().rewards.grasp.weight == 1.0
    assert _move_cup().rewards.grasp.params["max_distance"] == 0.06


def test_reading_a_file_needs_no_simulator_only_building_it_does():
    """The light half of the API, for the same reason the registry can list task ids without the stack.

    ``read_task_config`` answers "which task, which settings" from YAML and the registry alone; ``build()`` is what
    imports the config class. A sweep's files can therefore be checked before anything is built.
    """
    program = (
        "import sys;"
        "from tasks.config_file import read_task_config;"
        "spec = read_task_config('examples/configs/move-cup.yml');"
        "print(spec.task_id, sorted(spec.settings));"
        "heavy = [m for m in ('torch', 'isaaclab', 'isaaclab_newton', 'newton', 'warp', 'omni', 'pxr') "
        "if any(name == m or name.startswith(m + '.') for name in sys.modules)];"
        "print(heavy)"
    )
    completed = subprocess.run(
        [sys.executable, "-c", program], cwd=str(REPO_ROOT), capture_output=True, text=True, check=True
    )
    lines = completed.stdout.strip().splitlines()
    assert lines[0].startswith(TASK)
    assert "cup_spawn_mode" in lines[0] and "episode" in lines[0]
    assert lines[-1] == "[]", f"reading a config file pulled in {lines[-1]}"
