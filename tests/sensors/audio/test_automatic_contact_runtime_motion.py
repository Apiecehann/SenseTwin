"""True bounded body-state motion sampling for the Panda capture layout."""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.automatic_contact_model import FrameTransform
from sensetwin.sensors.audio.automatic_contact_motion import (
    build_state_motion_record,
)
from sensetwin.sensors.audio.automatic_contact_runtime import (
    AutomaticContactRuntime,
)
from sensetwin.sensors.audio.automatic_contact_runtime_motion import (
    member_states,
)


_LABELS = (
    "/World/envs/env_0/Table",
    "/World/envs/env_0/Robot/panda_link0",
    "/World/envs/env_0/AudioSpecimen",
    "/World/envs/env_0/Robot/panda_link1",
    "/World/envs/env_0/AudioSupport",
    "/World/envs/env_0/Robot/panda_link2",
    "/World/envs/env_0/Robot/panda_hand",
    "/World/envs/env_0/Robot/panda_link3",
)
_MEMBERS = {
    _LABELS[0]: "table",
    _LABELS[2]: "specimen",
    _LABELS[4]: "support",
    _LABELS[3]: "left_finger",
    _LABELS[5]: "right_finger",
    _LABELS[6]: "hand",
}


def _cfg():
    return SimpleNamespace(
        body_members=_MEMBERS,
        body_to_member={member: {} for member in _MEMBERS.values()},
    )


def _transforms():
    return {
        member: FrameTransform() for member in _MEMBERS.values()
    }


def _state(rows, count=None):
    count = count or max(rows, default=-1) + 1
    twists = np.zeros((count, 6), dtype=float)
    poses = np.zeros((count, 7), dtype=float)
    poses[:, 3] = 1.0
    for body, row in rows.items():
        twists[body] = row
    return SimpleNamespace(body_qd=twists, body_q=poses)


def _batch(labels=_LABELS):
    return SimpleNamespace(body_labels=labels)


def test_panda_layout_skips_unconfigured_links_and_reads_static_table():
    manager = SimpleNamespace(get_state_0=lambda: _state({
        2: (1, 2, 3, 0.1, 0.2, 0.3),
        6: (4, 5, 6, 0.4, 0.5, 0.6),
    }, count=len(_LABELS)))
    states = member_states(manager, _cfg(), _batch(), _transforms())
    assert set(states) == set(_MEMBERS.values())
    assert states["table"] == {
        "v_m_s": (0.0, 0.0, 0.0),
        "omega_rad_s": (0.0, 0.0, 0.0),
    }
    assert states["specimen"]["v_m_s"] == (1.0, 2.0, 3.0)
    assert states["specimen"]["omega_rad_s"] == (0.1, 0.2, 0.3)


def test_panda_layout_uses_body_ids_from_mapping_labels():
    manager = SimpleNamespace(get_state_0=lambda: _state({
        11: (7, 8, 9, 0.0, 0.0, 0.0),
    }, count=12))
    labels = {0: "unconfigured", 11: _LABELS[2]}
    cfg = SimpleNamespace(
        body_members={_LABELS[2]: "specimen"},
        body_to_member={"specimen": {}},
    )
    states = member_states(
        manager, cfg, _batch(labels), {"specimen": FrameTransform()})
    assert states["specimen"]["v_m_s"] == (7.0, 8.0, 9.0)


def test_missing_configured_body_label_is_an_explicit_error():
    manager = SimpleNamespace(get_state_0=lambda: _state({}))
    with pytest.raises(ValueError, match="configured body labels absent"):
        member_states(manager, _cfg(), _batch(_LABELS[1:]), _transforms())


def test_out_of_range_configured_body_id_is_an_explicit_error():
    manager = SimpleNamespace(get_state_0=lambda: _state({}))
    labels = {body: label for body, label in enumerate(_LABELS)}
    labels[99] = labels.pop(0)
    with pytest.raises(ValueError, match="outside the body state"):
        member_states(manager, _cfg(), _batch(labels), _transforms())


def test_none_body_state_row_is_an_explicit_error():
    state = _state({}, count=len(_LABELS))
    state.body_qd = np.empty((len(_LABELS), 6), dtype=object)
    state.body_qd[:] = 0.0
    state.body_qd[2] = None
    manager = SimpleNamespace(get_state_0=lambda: state)
    with pytest.raises(ValueError, match="missing motion state"):
        member_states(manager, _cfg(), _batch(), _transforms())


@pytest.mark.parametrize("manager", (
    object(),
    SimpleNamespace(get_state_1=lambda: _state({})),
    SimpleNamespace(get_state_0=lambda: None),
    SimpleNamespace(get_state_0=lambda: SimpleNamespace(
        body_q=np.zeros((1, 7)))),
))
def test_missing_control_end_body_state_is_an_explicit_error(manager):
    with pytest.raises(RuntimeError, match="control-end body state"):
        member_states(manager, _cfg(), _batch(), _transforms())


@dataclass(frozen=True)
class _MotionBatch:
    body_labels: tuple = _LABELS
    event_body_poses: tuple = ()
    member_motion: object = None


@pytest.mark.parametrize("single_state", (True, False))
def test_first_frame_and_constant_velocity_have_zero_delta(single_state):
    state = _state(
        {2: (1, 2, 3, 0.1, 0.2, 0.3)}, count=len(_LABELS))
    manager = _manager(lambda: state, single_state=single_state)
    runtime = AutomaticContactRuntime(_cfg(), object())
    first = runtime._with_motion(manager, _MotionBatch(), 0.01)
    second = runtime._with_motion(manager, _MotionBatch(), 0.02)
    for record in (first.member_motion, second.member_motion):
        specimen = next(
            item for item in record.members if item.member_id == "specimen")
        assert specimen.start_v_m_s == specimen.end_v_m_s == (1, 2, 3)
        assert specimen.start_omega_rad_s == specimen.end_omega_rad_s == (
            0.1, 0.2, 0.3)
        assert specimen.max_delta_v_m_s == 0.0
        assert specimen.max_delta_omega_rad_s == 0.0


@pytest.mark.parametrize("single_state", (True, False))
def test_panda_endpoint_motion_uses_previous_and_current_body_states(
        single_state):
    states = iter((
        _state({2: (1, 2, 3, 0.1, 0.2, 0.3)}, count=len(_LABELS)),
        _state({2: (2, 3, 4, 0.2, 0.3, 0.4)}, count=len(_LABELS)),
    ))
    manager = _manager(lambda: next(states), single_state=single_state)
    runtime = AutomaticContactRuntime(_cfg(), object())
    runtime._with_motion(manager, _MotionBatch(), 0.01)
    second = runtime._with_motion(manager, _MotionBatch(), 0.02)
    specimen = next(
        item for item in second.member_motion.members
        if item.member_id == "specimen")
    assert specimen.start_v_m_s == (1, 2, 3)
    assert specimen.end_v_m_s == (2, 3, 4)
    assert specimen.start_omega_rad_s == (0.1, 0.2, 0.3)
    assert specimen.end_omega_rad_s == (0.2, 0.3, 0.4)
    assert specimen.max_delta_v_m_s == pytest.approx(3 ** 0.5)
    assert specimen.max_delta_omega_rad_s == pytest.approx(0.03 ** 0.5)


def _manager(get_current, *, single_state):
    manager = SimpleNamespace(get_state_0=get_current)
    if not single_state:
        stale = _state({}, count=len(_LABELS))
        manager.get_state_1 = lambda: stale
    return manager


def test_state_motion_record_rejects_none_current_and_previous_entries():
    current = {"A": None}
    with pytest.raises(ValueError, match="missing member 'A'"):
        build_state_motion_record(current, None, 0.01)
    current = {"A": {"v_m_s": (0, 0, 0), "omega_rad_s": (0, 0, 0)}}
    with pytest.raises(ValueError, match="previous motion state is missing"):
        build_state_motion_record(current, {"A": None}, 0.01)
