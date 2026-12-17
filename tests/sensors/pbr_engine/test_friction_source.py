"""Contracts and causal resampling for additive friction sources."""
from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.friction_source import (
    ContinuousFrictionSource,
    ContinuousFrictionSourceError,
    validate_friction_sources,
)
from sensetwin.sensors.audio.pbr_engine.core.friction_tracks import (
    FrictionCapabilityError,
    extract_friction_sources,
    resample_friction_source,
)
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
)
from sensetwin.sensors.audio.pbr_engine.extraction.branches import (
    friction as friction_api,
)


def _source(**changes):
    n = 3
    fields = dict(
        source_id="pair-1",
        member_a="body-a",
        port_a="face-a",
        member_b="body-b",
        port_b="face-b",
        start_s=0.0,
        end_s=0.03,
        n_samples=n,
        sample_times_s=np.array([0.0, 0.01, 0.02]),
        normal=np.tile([0.0, 0.0, 1.0], (n, 1)),
        normal_load_n=np.full(n, 2.0),
        slip_speed_m_s=np.full(n, 0.5),
        power_w=np.ones(n),
        material_a="steel",
        material_b="wood",
        segment_id="segment-1",
        provenance="measured",
        tangential_force_world_n=np.tile([1.0, 0.0, 0.0], (n, 1)),
        position_world_m=np.zeros((n, 3)),
    )
    fields.update(changes)
    return ContinuousFrictionSource(**fields)


def _bad_track(shape):
    return np.zeros(shape)


def _member_poses(n):
    poses = np.zeros((n, 7))
    poses[:, 0] = np.arange(n)
    poses[:, 3] = 1.0
    return poses


def _bad_member_poses(n):
    poses = _member_poses(n)
    poses[:, 3] = 2.0
    return poses


@pytest.mark.parametrize(
    "changes",
    [
        {"source_id": ""},
        {"member_b": "body-a"},
        {"end_s": 0.0},
        {"start_s": np.nan},
        {"n_samples": True},
        {"sample_alignment": "unknown"},
        {"sample_rate_hz": 0.0},
        {"member_pose_frame": "body"},
        {"sample_times_s": np.array([0.0, 0.02, 0.01])},
        {"normal": np.zeros((3, 3))},
        {"normal_load_n": np.array([1.0, -1.0, 1.0])},
        {"slip_speed_m_s": np.array([1.0, np.inf, 1.0])},
        {"power_w": np.array([-1.0, 1.0, 1.0])},
        {"power_w": _bad_track((2,))},
        {"normal": _bad_track((3, 2))},
        {"tangential_force_world_n": np.tile([1.0, 0.0, 1.0], (3, 1))},
        {"position_world_m": None},
        {"position_body_m": np.zeros((3, 3))},
        {"signed_traction_n": np.zeros((3, 3))},
        {"member_a_poses_xyzw": _member_poses(3)},
        {"member_b_poses_xyzw": _member_poses(3)},
        {
            "member_a_poses_xyzw": _member_poses(3),
            "member_b_poses_xyzw": _member_poses(2),
        },
        {
            "member_a_poses_xyzw": _member_poses(3),
            "member_b_poses_xyzw": _bad_member_poses(3),
        },
    ],
)
def test_friction_source_rejects_invalid_contracts(changes):
    with pytest.raises(ContinuousFrictionSourceError):
        _source(**changes)


def test_friction_source_is_frozen_and_owns_immutable_tracks():
    original = np.ones(3)
    source = _source(power_w=original)
    original[0] = 99.0
    assert source.power_w[0] == 1.0
    assert not source.power_w.flags.writeable
    with pytest.raises(FrozenInstanceError):
        source.source_id = "other"


def test_body_local_geometry_requires_named_member_and_valid_poses():
    poses = np.zeros((3, 7))
    poses[:, 3] = 1.0
    source = _source(
        position_world_m=None,
        position_body_m=np.zeros((3, 3)),
        position_member="body-a",
        poses_xyzw=poses,
    )
    assert source.pair == ("body-a", "body-b")
    with pytest.raises(ContinuousFrictionSourceError):
        _source(position_world_m=None, position_body_m=np.zeros((3, 3)))
    poses[:, 3] = 2.0
    with pytest.raises(ContinuousFrictionSourceError):
        _source(
            position_world_m=None,
            position_body_m=np.zeros((3, 3)),
            position_member="body-a",
            poses_xyzw=poses,
        )


def test_bilateral_member_poses_are_independent_immutable_tracks():
    poses_a = _member_poses(3)
    poses_b = _member_poses(3) + np.array([5.0, 0.0, 0.0, 0.0,
                                         0.0, 0.0, 0.0])
    source = _source(member_a_poses_xyzw=poses_a,
                     member_b_poses_xyzw=poses_b)
    poses_a[0, 0] = 99.0
    poses_b[0, 0] = 99.0
    assert source.member_a_poses_xyzw[0, 0] == 0.0
    assert source.member_b_poses_xyzw[0, 0] == 5.0
    assert not source.member_a_poses_xyzw.flags.writeable
    assert not source.member_b_poses_xyzw.flags.writeable


def test_signed_traction_is_an_alternate_tangent_track():
    source = _source(
        tangential_force_world_n=None,
        signed_traction_n=np.tile([-1.0, 0.0, 0.0], (3, 1)),
    )
    assert source.signed_traction_n[0, 0] == -1.0
    with pytest.raises(ContinuousFrictionSourceError):
        _source(tangential_force_world_n=None)


def test_observation_default_and_unique_source_ids():
    old = CausalSceneObservation("slide", 0.1, 4800, seed=1)
    assert old.friction_sources == ()
    source = _source()
    obs = CausalSceneObservation(
        "slide", 0.1, 4800, seed=1, contact_mu=0.35,
        friction_sources=(source,)
    )
    assert obs.friction_sources == (source,)
    with pytest.raises(ContinuousFrictionSourceError):
        validate_friction_sources((source, source))
    segments = (source, replace(source, segment_id="other"))
    assert CausalSceneObservation(
        "slide", 0.1, 4800, seed=1, contact_mu=0.35,
        friction_sources=segments,
    ).friction_sources == segments
    with pytest.raises(ContinuousFrictionSourceError):
        CausalSceneObservation(
            "slide", 0.1, 4800, seed=1, friction_sources=[source]
        )


def test_resampling_is_prefix_causal_zoh_with_span_truncation():
    source = _source(
        start_s=0.01,
        end_s=0.025,
        sample_times_s=np.array([0.0, 0.01, 0.02, 0.03]),
        n_samples=4,
        normal=np.tile([0.0, 0.0, 1.0], (4, 1)),
        normal_load_n=np.full(4, 2.0),
        slip_speed_m_s=np.full(4, 0.5),
        power_w=np.array([1.0, 2.0, 3.0, 4.0]),
        tangential_force_world_n=np.tile([1.0, 0.0, 0.0], (4, 1)),
        position_world_m=np.zeros((4, 3)),
    )
    out = resample_friction_source(source, n_samples=5, sr=100)
    np.testing.assert_array_equal(out.power_w, [0.0, 2.0, 3.0, 0.0, 0.0])
    np.testing.assert_array_equal(out.position_world_m[3:], np.zeros((2, 3)))
    assert out.n_samples == 5
    assert out.sample_alignment == "audio_sample"
    assert out.sample_rate_hz == 100.0
    assert out.source_id == source.source_id
    assert out.start_s == source.start_s
    assert out.end_s == source.end_s


def test_member_poses_resample_with_held_valid_quaternions():
    poses_b = _member_poses(3)
    poses_b[:, 0] += 5.0
    source = _source(
        start_s=0.005,
        member_a_poses_xyzw=_member_poses(3),
        member_b_poses_xyzw=poses_b,
        member_pose_frame="group",
    )
    out = resample_friction_source(source, n_samples=5, sr=100)
    assert _source().member_pose_frame == "world"
    assert out.member_pose_frame == "group"
    np.testing.assert_array_equal(out.member_a_poses_xyzw[:, 0],
                                  [0.0, 1.0, 2.0, 2.0, 2.0])
    np.testing.assert_array_equal(out.member_b_poses_xyzw[:, 0],
                                  [5.0, 6.0, 7.0, 7.0, 7.0])
    np.testing.assert_array_equal(out.member_a_poses_xyzw[:, 3], np.ones(5))
    np.testing.assert_array_equal(out.member_b_poses_xyzw[:, 3], np.ones(5))


def test_late_descriptor_cannot_change_an_earlier_audio_prefix():
    early = _source()
    late = replace(
        early,
        sample_times_s=np.array([0.0, 0.01, 0.02]),
        power_w=np.array([1.0, 1.0, 9.0]),
    )
    first = resample_friction_source(early, 21, sr=1000)
    second = resample_friction_source(late, 21, sr=1000)
    np.testing.assert_array_equal(first.power_w[:20], second.power_w[:20])
    assert first.power_w[20] != second.power_w[20]


def test_no_descriptor_means_zero_excitation_before_first_timestamp():
    source = _source(
        start_s=0.0,
        end_s=0.05,
        sample_times_s=np.array([0.02, 0.03, 0.04]),
        n_samples=3,
        normal=np.tile([0.0, 0.0, 1.0], (3, 1)),
        normal_load_n=np.full(3, 2.0),
        slip_speed_m_s=np.full(3, 0.5),
        power_w=np.full(3, 7.0),
        tangential_force_world_n=np.tile([1.0, 0.0, 0.0], (3, 1)),
        position_world_m=np.ones((3, 3)),
    )
    out = resample_friction_source(source, 10, sr=100)
    assert out.power_w[0] == 0.0
    assert out.normal_load_n[0] == 0.0
    np.testing.assert_array_equal(out.position_world_m[0], np.zeros(3))


def test_audio_prefix_truncates_without_reading_future_power():
    source = _source(
        start_s=0.0,
        end_s=1.0,
        sample_times_s=np.array([0.0, 0.5]),
        n_samples=2,
        normal=np.tile([0.0, 0.0, 1.0], (2, 1)),
        normal_load_n=np.full(2, 2.0),
        slip_speed_m_s=np.full(2, 0.5),
        power_w=np.array([2.0, 8.0]),
        tangential_force_world_n=np.tile([1.0, 0.0, 0.0], (2, 1)),
        position_world_m=np.zeros((2, 3)),
    )
    out = resample_friction_source(source, 25, sr=1000)
    assert out.power_w.shape == (25,)
    np.testing.assert_array_equal(out.power_w, np.full(25, 2.0))


def test_multisource_extraction_keeps_independent_identity_and_tracks():
    first = _source()
    second = _source(
        source_id="pair-2", member_b="body-c", power_w=np.full(3, 4.0)
    )
    out = extract_friction_sources((first, second), 20, sr=1000)
    assert tuple(source.source_id for source in out) == ("pair-1", "pair-2")
    np.testing.assert_array_equal(out[0].power_w, np.ones(20))
    np.testing.assert_array_equal(out[1].power_w, np.full(20, 4.0))


def test_missing_and_unknown_capabilities_are_explicit():
    with pytest.raises(FrictionCapabilityError, match="missing"):
        extract_friction_sources(None, 100)
    with pytest.raises(FrictionCapabilityError, match="Unknown"):
        resample_friction_source(object(), 100)


def test_extraction_friction_api_reexports_core_implementation():
    assert friction_api.FrictionCapabilityError is FrictionCapabilityError
    assert friction_api.extract_friction_sources is extract_friction_sources
    assert friction_api.resample_friction_source is resample_friction_source
