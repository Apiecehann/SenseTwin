"""The gripper contact sensors: what they sense, how often, and what they are not.

No simulator here. What these pin is the part of a sensor config that silently decides the observation's meaning: which
bodies are sensed, whether a filter makes the signal selective, and whether the sensor keeps history. Getting any of
those wrong changes the observation surface without changing any dimension, so nothing else would notice.

**The palm is the second sensing body, and it is not a refinement.** A jaw-only sensor is blind to the hand by
construction, so a palm collision reaches the controller as "both jaws read 0.0 N" — indistinguishable from a close that
found nothing — an unresolved failure mode — and these tests pin the sensor that resolves it.
"""

from __future__ import annotations

import pytest

from hardware import (
    FINGER_BODY_EXPR,
    FINGER_COUNT,
    HAND_BODY_EXPR,
    HAND_COUNT,
    body_contact_cfg,
    finger_contact_cfg,
    hand_contact_cfg,
)


def test_it_senses_the_two_jaws_by_body_name():
    cfg = finger_contact_cfg()
    assert cfg.prim_path == "{ENV_REGEX_NS}/Robot/panda_.*finger"
    assert FINGER_BODY_EXPR == "panda_.*finger"
    assert FINGER_COUNT == 2, "the observation dimension is one per jaw"


def test_it_reports_the_net_force_and_filters_nothing():
    """An unfiltered sensor answers "is this jaw touching anything", which is the grasp question.

    A filter expression would make the signal selective, and would also tie the sensor's output to a prim path the
    asset cache owns.
    """
    cfg = finger_contact_cfg()
    assert list(cfg.filter_prim_paths_expr) == []


def test_it_is_stateless_and_refreshes_every_step():
    """A history buffer is a second, silently different observation surface; a slower period can miss a contact."""
    cfg = finger_contact_cfg()
    assert cfg.history_length == 0
    assert cfg.update_period == pytest.approx(0.0)
    assert cfg.track_air_time is False

    assert finger_contact_cfg(history_length=3).history_length == 3
    assert finger_contact_cfg(update_period=0.02).update_period == pytest.approx(0.02)


def test_the_threshold_is_off_by_default_so_the_controller_sees_a_force():
    assert finger_contact_cfg().force_threshold is None
    assert finger_contact_cfg(force_threshold=0.5).force_threshold == pytest.approx(0.5)


def test_the_robot_prim_path_is_a_parameter_and_composes():
    cfg = finger_contact_cfg(robot_prim_path="/World/envs/env_3/Robot", body_expr="panda_leftfinger")
    assert cfg.prim_path == "/World/envs/env_3/Robot/panda_leftfinger"


def test_the_config_asks_for_the_newton_sensor():
    """``deps`` prefers the Newton sensor config, so ``class_type`` resolves inside the Newton package.

    This is not cosmetic. The stable path exposes a config of the same name whose ``class_type`` names a *PhysX*
    class; a scene substitutes the backend class only at build time, so both paths run while only one of them can be
    checked before boot. The explicit Newton symbol is the one that answers "which sensor will this build" — the same
    reason ``MujocoRigidBodyPropertiesCfg`` is preferred over the PhysX rigid-body properties.
    """
    import importlib

    cfg = finger_contact_cfg()
    assert type(cfg).__module__.startswith("isaaclab_newton"), (
        f"the seam resolved {type(cfg).__module__}, which is not the Newton contact sensor config"
    )
    module_name, _, attribute = str(cfg.class_type).partition(":")
    resolved = getattr(importlib.import_module(module_name), attribute)
    assert resolved.__module__.startswith("isaaclab_newton"), (
        f"the config asks for {resolved.__module__}.{resolved.__name__}, which is not the Newton sensor"
    )


# ---------------------------------------------------------------------------- the palm


def test_it_senses_the_palm_as_its_own_body():
    """Exactly one body, by name: a pattern that also matched the fingers would merge the two signals."""
    cfg = hand_contact_cfg()
    assert cfg.prim_path == "{ENV_REGEX_NS}/Robot/panda_hand"
    assert HAND_BODY_EXPR == "panda_hand"
    assert HAND_COUNT == 1
    assert FINGER_BODY_EXPR not in HAND_BODY_EXPR, "the palm expression must not also select a jaw"


def test_the_palm_sensor_is_not_a_different_kind_of_sensor():
    """Same contract as the jaws, and that matters: the two channels are compared to tell two failures apart.

    If the palm sensor filtered, kept history, or refreshed on a different period, a difference between the two
    channels could be an artefact of the sensors rather than a fact about the contact.
    """
    palm, jaws = hand_contact_cfg(), finger_contact_cfg()
    assert list(palm.filter_prim_paths_expr) == []
    assert (palm.history_length, palm.update_period, palm.track_air_time) == (
        jaws.history_length,
        jaws.update_period,
        jaws.track_air_time,
    )
    assert palm.force_threshold is None
    assert type(palm) is type(jaws)


def test_both_sensors_come_from_one_factory():
    """A single body of code, so the two channels cannot drift apart in what they measure."""
    from hardware import finger_contact_cfg as jaws

    assert hand_contact_cfg().prim_path == body_contact_cfg(HAND_BODY_EXPR).prim_path
    assert jaws().prim_path == body_contact_cfg(FINGER_BODY_EXPR).prim_path
    assert hand_contact_cfg(body_expr="other").prim_path.endswith("/other")
