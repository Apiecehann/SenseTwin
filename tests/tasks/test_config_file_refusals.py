"""The other half of the design: a file that states a setting which does not land is refused by name.

`tests/tasks/test_config_file.py` is what a file may say and how it lands; this is what it may not say. An unknown
setting, a wrong type, a duplicated key, a ``null`` where the class declares a value, an MDP ``func``, and a field the
class or the instance writes after it is set are one thing here — the alternative is a run that silently ignores a
line of its own config.
"""

from __future__ import annotations

import pytest

from tasks.config_file import ConfigFileError

from _config_file_scene import PLAY_TASK, _entry, _load, _move_cup, _sensors


def test_a_value_the_config_class_refuses_is_the_files_error_not_a_traceback(tmp_path):
    """A class's own refusals are about the values the file set, so they are reported with the path like every other.

    ``placement_side`` is validated in ``MoveCupCfg.__post_init__``, and a camera entry is validated by the camera tier
    — both *after* the loader has handed the settings over. A file that cannot build has to read as a file that cannot
    build; the alternative is a traceback out of a constructor, which says where the code is rather than which line of
    which sheet is wrong.
    """
    with pytest.raises(ConfigFileError) as excinfo:
        _load(tmp_path, "placement_side: sideways\n")
    assert str(excinfo.value).startswith(str(tmp_path))
    assert "refused by MoveCupCfg" in str(excinfo.value) and "sideways" in str(excinfo.value)
    # An entry that names no sensor: `name` and `kind` are the two fields with no default, so the loader requires both
    # of every entry and says which one it was — the list is what makes the names the file's, and this is the price.
    with pytest.raises(ConfigFileError) as excinfo:
        _load(tmp_path, _sensors({"fov_deg": 90}))
    assert "states no" in str(excinfo.value)
    assert excinfo.value.setting == "sensors.entries[0]"


@pytest.mark.parametrize(
    ("body", "setting", "held"),
    [
        ("decimation: 40\n", "decimation", "holds 20"),
        ("gripper_closed_q: 0.03\n", "gripper_closed_q", "holds 0.0279999"),
        ("sim:\n  dt: 0.001\n", "sim.dt", "holds 0.0016666"),
    ],
)
def test_a_setting_the_class_overwrites_is_refused_rather_than_dropped(tmp_path, body, setting, held):
    """``decimation`` is the instance's, the grip width is the object's, and the resolution is the preset's.

    A file that names one of them is refused with the path, both numbers and which field is at fault, because the
    alternative is a run that silently ignores a line of its own config.
    """
    with pytest.raises(ConfigFileError) as excinfo:
        _load(tmp_path, body)
    assert excinfo.value.setting == setting
    assert held in str(excinfo.value), str(excinfo.value)


def test_a_derived_field_the_class_honours_is_not_refused(tmp_path):
    """The control for the refusals above: a ``None``-derived field is honourable, so this is about the field.

    ``grasp_z_offset`` is ``None`` until ``__post_init__`` fills it, and it is only filled when it *is* ``None`` - so a
    file that sets it is obeyed, and its release height follows from it exactly as it would in Python.
    """
    loaded = _load(tmp_path, "grasp_z_offset: 0.07\n")
    assert loaded.grasp_z_offset == pytest.approx(0.07, abs=1e-12)
    assert loaded.to_dict() == _move_cup().replace(grasp_z_offset=0.07).to_dict()


def test_a_variant_that_pins_a_field_refuses_the_file_that_sets_it(tmp_path):
    """The play variant is deterministic by construction, so a file cannot make it sample a random cup pair.

    ``MoveCupPlayCfg.__post_init__`` writes ``target_cup="blue"`` and ``placement_side="left"`` after the parent's
    validation, so a file naming either is asking for something this task cannot be — measured, the built config holds
    ``"blue"`` and ``"left"`` whatever the file says.
    """
    with pytest.raises(ConfigFileError) as excinfo:
        _load(tmp_path, "target_cup: green\n", task=PLAY_TASK)
    assert excinfo.value.setting == "target_cup"
    assert "'blue'" in str(excinfo.value)
    allowed = _load(
        tmp_path, "episode:\n  length_s: 30.0\n" + _sensors(_entry("scene")), task=PLAY_TASK
    )
    assert allowed.sensors.views == ("scene",)
    assert allowed.episode.length_s == 30.0


def test_an_unknown_setting_is_refused_with_its_path_and_the_fields_that_exist(tmp_path):
    """A typo must not be a no-op, and the message has to say what was available instead."""
    with pytest.raises(ConfigFileError) as excinfo:
        _load(tmp_path, "sensors:\n  view: [wrist]\n")
    assert excinfo.value.setting == "sensors.view"
    assert "is not a setting of SensorsCfg" in str(excinfo.value)
    assert "entries" in str(excinfo.value), "the message names the fields that do exist, and `entries` is one of them"
    with pytest.raises(ConfigFileError) as excinfo:
        _load(tmp_path, "target_cups: blue\n")
    assert excinfo.value.setting == "target_cups"
    assert "is not a setting of MoveCupCfg" in str(excinfo.value)
    assert "more" in str(excinfo.value)  # the root has 58 fields; the list is elided, not truncated silently


@pytest.mark.parametrize(
    ("body", "fragment"),
    [
        ("target_cup: 7\n", "a number"),
        ("sensors:\n  entries: wrist\n", "a string"),
        ("robot_gravity_compensated: 1\n", "a flag"),
        ("rewards: 3\n", "a RewardsCfg block"),
        ("episode:\n  length_s: soon\n", "a number"),
        ("rewards:\n  grasp:\n    params:\n      max_dstance: 0.1\n", "is not a key"),
        ("sim:\n  visualizer_cfgs:\n    - name: newton\n", "a list of blocks"),
    ],
)
def test_a_wrong_type_is_refused(tmp_path, body, fragment):
    """Every accepted setting is typed against the value the class declares, so the config cannot hold a raw dict."""
    with pytest.raises(ConfigFileError) as excinfo:
        _load(tmp_path, body)
    assert fragment in str(excinfo.value)
    assert str(excinfo.value).startswith(str(tmp_path))


def test_a_callable_setting_is_refused_because_a_file_sets_settings_not_code(tmp_path):
    """MDP terms carry a ``func``; a file that could set one could import anything, and it is not a setting."""
    with pytest.raises(ConfigFileError) as excinfo:
        _load(tmp_path, 'rewards:\n  grasp:\n    func: "tasks.mdp.rewards:grasp_bonus"\n')
    assert excinfo.value.setting == "rewards.grasp.func"
    assert "not code" in str(excinfo.value)


def test_null_asks_for_the_class_default_and_only_where_one_is_declared(tmp_path):
    """``null`` is "leave it to the class", so it is the same as omitting the key — where the class declares nothing."""
    omitted = _load(tmp_path, "")
    nulled = _load(tmp_path, "grasp_z_offset: null\n")
    assert omitted.to_dict() == nulled.to_dict()
    assert nulled.grasp_z_offset == pytest.approx(0.05373, abs=1e-9)
    with pytest.raises(ConfigFileError) as excinfo:
        _load(tmp_path, "episode:\n  length_s: null\n")
    assert "is null" in str(excinfo.value)


def test_a_mapping_where_the_class_declares_no_value_is_refused(tmp_path):
    """``grasp_ready_joint_pos`` is declared ``None`` and derived, so there is no shape to check a pose against.

    Accepting the mapping would take an untyped dict - a partial pose that fails later, somewhere else. The refusal is
    the honest answer: this one is set in the config class.
    """
    with pytest.raises(ConfigFileError) as excinfo:
        _load(tmp_path, "grasp_ready_joint_pos:\n  panda_joint1: 0.1\n")
    assert excinfo.value.setting == "grasp_ready_joint_pos"
    assert "declares no value" in str(excinfo.value)


def test_a_duplicated_key_is_refused_because_yaml_keeps_the_last_one_silently(tmp_path):
    """The one YAML behaviour that would lose a line without saying so."""
    with pytest.raises(ConfigFileError) as excinfo:
        _load(tmp_path, "target_cup: blue\ntarget_cup: green\n")
    assert excinfo.value.setting == "target_cup"
    assert "twice" in str(excinfo.value)
