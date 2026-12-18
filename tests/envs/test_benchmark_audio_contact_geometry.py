"""Pure-CPU contracts for final Bench contact observer kinematics."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench.audio_contact_history import (
    ApproachHistory,
    contact_motion,
    point_velocity,
)
from sensetwin.envs.sim2real_bench.audio_contact_samples import (
    ContactAudioObserver,
    _aggregate_pair,
    _canonical_contact,
    _world_point,
)

PAIR = ("pair", ("A",), ("B",))


class _Manager:
    def __init__(self) -> None:
        self.model = SimpleNamespace(
            shape_label=("A", "B"),
            shape_body=np.arange(2),
            shape_world=np.zeros(2, dtype=np.int64),
            body_com=np.zeros((2, 3)),
        )
        self.state = SimpleNamespace(
            body_q=_poses(2), body_qd=np.zeros((2, 6)),
        )
        self.contacts = SimpleNamespace(
            rigid_contact_shape0=np.asarray((0,)),
            rigid_contact_shape1=np.asarray((1,)),
            rigid_contact_point0=np.zeros((1, 3)),
            rigid_contact_point1=np.zeros((1, 3)),
            rigid_contact_normal=np.asarray(((1.0, 0.0, 0.0),)),
            force=np.zeros((1, 6)),
            rigid_contact_count=np.asarray((1,)),
        )

    def get_model(self):
        return self.model

    def get_state_0(self):
        return self.state

    def get_contacts(self):
        return self.contacts


class _Recorder:
    def __init__(self) -> None:
        self.sample = None

    def observe(self, sample):
        self.sample = sample
        return None

    def activity(self, sample):
        return 0.0


def _poses(bodies: int) -> np.ndarray:
    poses = np.zeros((bodies, 7))
    poses[:, 3] = 1.0
    return poses


def _contact_arrays(
    shape0: int, shape1: int, point0, point1,
    normal=(1.0, 0.0, 0.0), force=(1.0, 0.0, 0.0),
) -> dict:
    return {
        "rigid_contact_shape0": np.asarray((shape0,)),
        "rigid_contact_shape1": np.asarray((shape1,)),
        "rigid_contact_point0": np.asarray((point0,)),
        "rigid_contact_point1": np.asarray((point1,)),
        "rigid_contact_normal": np.asarray((normal,)),
        "force": np.asarray(((*force, 0.0, 0.0, 0.0),)),
    }


def test_contact_motion_uses_newton_normal_a_to_b() -> None:
    poses = _poses(2)
    twists = np.zeros((2, 6))
    twists[0, :3] = (2.0, 0.5, 0.0)
    geometry = (
        np.asarray((1.0, 0.0, 0.0)), np.zeros(3), np.zeros(3),
        1.0, 0, 1,
    )

    closing, slip = contact_motion(
        geometry, poses, twists, np.zeros((2, 3)),
    )

    assert closing == pytest.approx(2.0)
    assert slip == pytest.approx(0.5)
    twists[0, :3] = (-1.0, 0.0, 0.0)
    separating, slip = contact_motion(
        geometry, poses, twists, np.zeros((2, 3)),
    )
    assert separating == pytest.approx(-1.0)
    assert slip == pytest.approx(0.0)


def test_reversed_raw_contact_preserves_canonical_closing() -> None:
    poses = _poses(10)
    poses[4, 0], poses[9, 0] = 100.0, 200.0
    twists = np.zeros((10, 6))
    twists[4, 0] = 2.0
    com = np.zeros((10, 3))
    body = np.asarray((4, 9))
    forward = _canonical_contact(
        0, (0,), (1,), body, poses, twists, com,
        _contact_arrays(0, 1, (10.0, 0.0, 0.0), (20.0, 0.0, 0.0)),
    )
    reverse = _canonical_contact(
        0, (0,), (1,), body, poses, twists, com,
        _contact_arrays(
            1, 0, (20.0, 0.0, 0.0), (10.0, 0.0, 0.0),
            normal=(-1.0, 0.0, 0.0),
        ),
    )
    expected = (
        (110.0, 0.0, 0.0), (220.0, 0.0, 0.0), (1.0, 0.0, 0.0),
        1.0, 2.0, 0.0, 4, 9, 0.0,
    )

    np.testing.assert_allclose(reverse[:3], expected[:3])
    assert reverse[3:] == pytest.approx(expected[3:])
    assert forward[4] == reverse[4] == pytest.approx(2.0)
    assert forward[6:8] == (4, 9)
    assert reverse[6:8] == (4, 9)


def test_point_velocity_uses_offset_com_and_angular_cross_product() -> None:
    poses = _poses(2)
    half_sqrt_two = np.sqrt(0.5)
    poses[0, 3:7] = (0.0, 0.0, half_sqrt_two, half_sqrt_two)
    twists = np.zeros((2, 6))
    twists[0] = (1.0, 2.0, 3.0, 0.0, 0.0, 2.0)
    com = np.zeros((2, 3))
    com[0] = (1.0, 0.0, 0.0)

    velocity = point_velocity(0, np.zeros(3), poses, twists, com)

    np.testing.assert_allclose(velocity, (3.0, 2.0, 3.0))


def test_world_point_rotates_body_frame_contact_and_adds_translation() -> None:
    poses = _poses(1)
    poses[0, :3] = (10.0, 20.0, 30.0)
    half_sqrt_two = np.sqrt(0.5)
    poses[0, 3:7] = (0.0, 0.0, half_sqrt_two, half_sqrt_two)

    point = _world_point(0, np.asarray((1.0, 0.0, 0.0)), poses)

    np.testing.assert_allclose(point, (10.0, 21.0, 30.0))


def test_multiple_shapes_use_each_twist_then_load_weight_contacts() -> None:
    poses = _poses(4)
    twists = np.zeros((4, 6))
    twists[0, 0], twists[2, 0] = 2.0, 4.0
    contacts = {
        "rigid_contact_shape0": np.asarray((0, 2)),
        "rigid_contact_shape1": np.asarray((1, 3)),
        "rigid_contact_point0": np.zeros((2, 3)),
        "rigid_contact_point1": np.zeros((2, 3)),
        "rigid_contact_normal": np.tile((1.0, 0.0, 0.0), (2, 1)),
        "force": np.asarray(((1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                             (3.0, 0.0, 0.0, 0.0, 0.0, 0.0))),
    }

    (load, closing, slip, rolling), _ = _aggregate_pair(
        (0, 1), (0, 2), (1, 3), np.arange(4), poses, twists,
        np.zeros((4, 3)), contacts, ApproachHistory(), 0, "pair", 0.02,
    )

    assert load == pytest.approx(4.0)
    assert closing == pytest.approx((1.0 * 2.0 + 3.0 * 4.0) / 4.0)
    assert slip == pytest.approx(0.0)
    assert rolling == pytest.approx(0.0)


def test_observer_load_is_positive_force_normal_projection() -> None:
    manager = _Manager()
    manager.contacts.force[0, :3] = (2.0, 3.0, 4.0)
    observer = ContactAudioObserver(manager, [PAIR])
    observer.detector_type = _Recorder

    observer.capture_pre_step()
    observer.sample(0.0)

    sample = observer.detectors[(0, PAIR[0])].sample
    normal = manager.contacts.rigid_contact_normal[0]
    projection = np.dot(manager.contacts.force[0, :3], normal)
    assert projection == pytest.approx(2.0)
    assert sample.force_n == pytest.approx(projection)
    assert sample.occupied is True
