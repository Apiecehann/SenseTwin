"""`hardware/sensors/views.py`: the role of each sensor as a file, and the block it types into a task config.

A sensor file is the one statement a collection and an evaluation of a study share — which of the task's sensors this run
carries, and what each one is for — so what is worth testing is that it is one statement: the class refuses what cannot
land, and the runner writes it into `tasks.cfg.SensorsCfg` rather than into a copy of the same vocabulary. The *params*
of a sensor — its lens, its resolution, where it stands — are not here at all: they are the task config's, and
`tests/tasks/test_config_file.py` is where a file's own statement of them is read.

Nothing that needs a scene is here. `tools/run_task.py`'s own tests read a real config (a build, not a simulation).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from deps.settings import ConfigFileError
from hardware.sensors.kinds import CAMERA_FIELDS, SensorCfg
from hardware.sensors.views import ROLE_OBSERVE, ROLE_RECORD, ViewRoleCfg, ViewsCfg, read_views_config

BOTH = """roles:
  - {name: wrist, role: observe}
  - {name: scene, role: record}
"""


def _write(tmp_path: Path, body: str, name: str = "sensors.yml") -> Path:
    path = tmp_path / name
    path.write_text(body, encoding="utf-8")
    return path


def _camera(name: str) -> SensorCfg:
    """Returns a whole camera statement under ``name``: the fields a role file may never state, so the split is typed."""
    return SensorCfg(
        name=name,
        kind="camera",
        bind="Table",
        eye=(0.5, 0.0, 1.2),
        lookat=(0.5, 0.0, 0.0),
        up=(1.0, 0.0, 0.0),
        projection="perspective",
        fov_deg=60.0,
        width=320,
        height=180,
    )


def test_a_file_states_a_role_per_sensor_and_the_names_follow_from_them(tmp_path):
    """One entry per sensor, and the two lists the rest of a run reads are what the roles add up to."""
    read = read_views_config(_write(tmp_path, BOTH))
    assert read.block == ViewsCfg(roles=(ViewRoleCfg("wrist", ROLE_OBSERVE), ViewRoleCfg("scene", ROLE_RECORD)))
    assert read.block.names == ("wrist", "scene"), "every sensor the file states a role for is one the run carries"
    assert read.block.observe == ("wrist",), "and only an observed one enters the MDP"
    assert read.stated == ("roles",)
    assert read.path.name == "sensors.yml"


def test_a_file_that_states_nothing_keeps_what_the_task_config_states(tmp_path):
    """The overlay case: a block that states no role is the task's own sensors, and is not a refusal.

    An *empty* file is a different thing and is refused, like the other two concern files: a file is a list of settings,
    and `{}` is the way to write "none of them".
    """
    for body in ("{}\n", "roles: []\n"):
        read = read_views_config(_write(tmp_path, body, name=f"{len(body)}.yml"))
        assert read.block == ViewsCfg(), body
        assert read.block.names == () and read.block.observe == (), "nothing stated is nothing carried"
        assert read.stated in ((), ("roles",))
    with pytest.raises(ConfigFileError) as excinfo:
        read_views_config(_write(tmp_path, "", name="empty.yml"))
    assert "is empty" in str(excinfo.value)


def test_a_role_that_is_not_one_of_the_two_is_the_files_error(tmp_path):
    """The vocabulary is closed, and the message says what the two roles mean rather than only what they are called."""
    with pytest.raises(ConfigFileError) as excinfo:
        read_views_config(_write(tmp_path, "roles:\n  - {name: wrist, role: watch}\n"))
    assert "a role is one of ['observe', 'record']" in str(excinfo.value)
    assert "enter the MDP" in str(excinfo.value)
    assert excinfo.value.setting == "roles[0]", "and it says which entry"


def test_a_role_entry_is_a_whole_block_so_a_missing_field_is_the_files_error(tmp_path):
    """`name` and `role` both have to be stated, and the role has no default: it *is* the entry."""
    for body, fragment in (
        ("roles:\n  - {role: observe}\n", "states no name"),
        ("roles:\n  - {name: wrist}\n", "states no role"),
    ):
        with pytest.raises(ConfigFileError) as excinfo:
            read_views_config(_write(tmp_path, body, name="half.yml"))
        assert fragment in str(excinfo.value), (body, str(excinfo.value))
        assert excinfo.value.setting == "roles[0]"


def test_a_sensor_named_twice_is_refused(tmp_path):
    """One sensor plays one role in a run: two entries for one sensor are two answers to one question."""
    with pytest.raises(ConfigFileError) as excinfo:
        read_views_config(
            _write(tmp_path, "roles:\n  - {name: wrist, role: observe}\n  - {name: wrist, role: record}\n")
        )
    assert "twice" in str(excinfo.value)


def test_a_mapping_where_the_roles_are_is_refused_with_the_list_it_wants(tmp_path):
    """The tier's sensor names are not a file's to know, so the entries are a list and a mapping is refused as one."""
    with pytest.raises(ConfigFileError) as excinfo:
        read_views_config(_write(tmp_path, "roles:\n  wrist: observe\n"))
    assert excinfo.value.setting == "roles"
    assert "is a list" in str(excinfo.value)


def test_an_unknown_setting_is_refused_with_the_blocks_own_fields(tmp_path):
    """A typo cannot be a no-op, and the message says what the block does have — one field, `roles`."""
    with pytest.raises(ConfigFileError) as excinfo:
        read_views_config(_write(tmp_path, "views: [wrist]\n"))
    assert excinfo.value.setting == "views"
    assert "is not a setting of ViewsCfg" in str(excinfo.value)
    assert "roles" in str(excinfo.value)


def test_a_role_file_states_a_role_and_no_param_of_a_sensor(tmp_path):
    """The split, as a type: this block is a sensor's *role*, and every param of a sensor is the task config's.

    A param that landed here would be a setting a study could state twice — once in the sheet that defines the sensor and
    once in the sheet that says what it is for — and the two would then have to be ordered. So the vocabularies are kept
    apart on purpose: the one word they share is the sensor's own name, and the role itself.
    """
    assert set(ViewsCfg.__dataclass_fields__) == {"roles"}, "one field, and it is the roles"
    assert set(ViewRoleCfg.__dataclass_fields__) == {"name", "role"}
    assert set(ViewRoleCfg.__dataclass_fields__) & set(CAMERA_FIELDS) == set(), (
        "a lens, a resolution or a placement is not this block's to state"
    )


def test_a_role_selects_and_orders_the_sensors_the_task_declares(tmp_path):
    """The task declares its sensors; this file says which of them the run carries, and in what order.

    That is the whole point of the two halves: a sensor's name, kind and fields are the task sheet's, and a study says
    which of them it wants — so a role may name any sensor the task declares, the *file's* order becomes panel order,
    and a name the task does not declare is refused with the list of what it does declare.
    """
    from tasks.cfg import SensorsCfg
    from tasks.move_cup.cfg import MoveCupCfg

    wrist, tabletop = _camera("wrist"), _camera("tabletop")

    def cfg_for(*entries: SensorCfg) -> MoveCupCfg:
        return MoveCupCfg(sensors=SensorsCfg(entries=entries))

    read = read_views_config(_write(tmp_path, "roles:\n  - {name: tabletop, role: observe}\n"))
    # A task that declares both: the role narrows the run to the one it names.
    assert read.apply(cfg_for(wrist, tabletop)) == ("tabletop",)
    # A task that declares only that one: the role has nothing to narrow and the run is unchanged.
    assert read.apply(cfg_for(tabletop)) == ("tabletop",)

    # The file's order is panel order, whichever order the task declared them in ...
    ordered = read_views_config(
        _write(tmp_path, "roles:\n  - {name: tabletop, role: observe}\n  - {name: wrist, role: record}\n", "order.yml")
    )
    assert ordered.apply(cfg_for(wrist, tabletop)) == ("tabletop", "wrist")
    # ... and the config is only written where apply is called.
    assert cfg_for(wrist, tabletop).sensors.names() == ("wrist", "tabletop")

    with pytest.raises(ValueError) as excinfo:
        read_views_config(_write(tmp_path, "roles:\n  - {name: head, role: observe}\n", "head.yml")).apply(
            cfg_for(wrist, tabletop)
        )
    assert "tabletop" in str(excinfo.value), "the refusal names what the task does declare"


def test_a_recorded_sensor_takes_its_panel_and_the_observed_ones_keep_the_sheets_order(tmp_path):
    """The entries are panel order and `observe` is a subsequence of them, so the two lists cannot disagree.

    A study that wants the scene camera first and the wrist second says so by writing them in that order, and a sensor
    that is only recorded still takes its panel — which is why one order is stated and the other is derived from it.
    """
    read = read_views_config(
        _write(tmp_path, "roles:\n  - {name: scene, role: record}\n  - {name: wrist, role: observe}\n", "order.yml")
    )
    assert read.block.names == ("scene", "wrist"), "the sheet's own order is what the run carries"
    assert read.block.observe == ("wrist",), "and an unobserved sensor is a panel without being an input"


def test_the_shipped_example_gives_every_camera_it_names_a_role():
    """`examples/configs/sensors.yml` is the file `examples/collect-cameras/run.sh` names, and it is a real block."""
    path = Path(__file__).resolve().parents[2] / "examples" / "configs" / "sensors.yml"
    read = read_views_config(path)
    assert read.block.names == ("wrist", "scene")
    assert read.block.observe == ("wrist", "scene"), "both cameras are observed by the shipped study"
    assert [entry.role for entry in read.block.roles] == [ROLE_OBSERVE, ROLE_OBSERVE]
