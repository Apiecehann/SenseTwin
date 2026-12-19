"""Physical inventory and stationary evidence from applied observations."""

from dataclasses import replace

import numpy as np
import pytest

import group_cases as cases
from sensetwin.sensors.audio.automatic_contact_point_scene import (
    observed_scenes, render_observed_interval,
)
from sensetwin.sensors.audio.newton_contact import GroupFrame
from sensetwin.sensors.audio.pbr_engine.core.microphone import MicrophoneFrame
from sensetwin.sensors.audio.pbr_engine.physics.graph.component_cache import (
    ComponentBuildCache,
)
from sensetwin.sensors.audio.pbr_engine.render.native_batch import NativeBatch
from test_native_parity import native_lib
from test_point_readout import _mics
from test_point_stream import _applied
from test_point_trial import _plan


@pytest.fixture
def observations(monkeypatch):
    group, = _plan(monkeypatch, ("A.face.p", "B.face.p")).groups
    return tuple(_mics(replace(o, group_objects=group.group.members))
                 for o in _applied())


def test_physical_continuation(native_lib, observations):
    first, last = observations
    batch = NativeBatch(native_lib)
    cache = ComponentBuildCache()
    start = render_observed_interval(batch, first, component_cache=cache)
    end = render_observed_interval(
        batch, last, component_cache=cache, previous=start[-1])
    assert len(start + end) == 24
    assert len(start[0].verified.basis) == 2
    assert cache.hits > 0
    assert not end[-1].verified.drives
    assert np.any(end[-1].verified.pressure[0, "near"])


def _changed(obs, **fields):
    a, b = obs.point_bindings
    context = replace(a.context, **fields)
    return replace(obs, point_bindings=(replace(a, context=context), b))


def test_missing_and_moving(observations):
    first, _ = observations
    context = first.point_bindings[0].context
    poses = context.contact_body_poses
    with pytest.raises(ValueError, match="missing or duplicate"):
        observed_scenes(_changed(first, contact_body_poses=poses[1:]))
    moved = (poses[0]._replace(position_world_m=(1., 0., 0.)), *poses[1:])
    with pytest.raises(ValueError, match="moving members"):
        observed_scenes(_changed(first, event_body_poses=moved))
    with pytest.raises(ValueError, match="changed member placement"):
        observed_scenes(_changed(first, event_body_poses=moved,
                                 contact_body_poses=moved))
    with pytest.raises(ValueError, match="inconsistent shape"):
        observed_scenes(_changed(first, shape_body={0: 11, 1: 10}))


def test_measured_hold(observations):
    _, last = observations
    hold = cases.hold("A.face.p", "B.face.p", duration_s=.04,
                      normal=(0., 0., -1.))
    evidence = cases.preload(replace(
        hold, intervals=(hold.intervals[0]._replace(duration_s=.01),)))
    obs = replace(last, group_holds=(hold,), group_preloads=(evidence,))
    group, = observed_scenes(obs, observation_start_s=0.)[0].plan.groups
    assert len(group.group.members) == 2
    with pytest.raises(ValueError, match="follows"):
        observed_scenes(obs, observation_start_s=.02)


def _with_context(obs, context):
    bindings = tuple(replace(b, context=context) for b in obs.point_bindings)
    return replace(obs, point_bindings=bindings)


def test_silent_member_and_foreign_world(native_lib, observations):
    first, _ = observations
    c = first.point_bindings[0].context
    r = c.registry
    registry = replace(
        r, body_members={**r.body_members, 12: "quiet", 21: "A"},
        shape_members={**r.shape_members, 20: "A"},
        body_to_member={**r.body_to_member, "quiet": r.body_to_member["B"]})
    poses = c.contact_body_poses + (c.contact_body_poses[0]._replace(
        body_id=12, position_world_m=(1., 0., 0.)),)
    context = replace(c, registry=registry, contact_body_poses=poses,
                      event_body_poses=poses, shape_world={**c.shape_world,
                                                           20: 1},
                      body_world={**c.body_world, 12: 0, 21: 1})
    members = (*first.group_objects, cases.silent_member("quiet"))
    obs = _with_context(replace(first, group_objects=members), context)
    steps = render_observed_interval(NativeBatch(native_lib), obs)
    assert len(steps[0].verified.basis) == 3
    assert 20 not in steps[0].normals.scenes[0].shape_members
    assert any(not len(b.bank.mass_kg)
               for b in steps[0].verified.basis.values())


def test_group_transform_and_resume(native_lib, observations):
    first, last = observations
    batch = NativeBatch(native_lib)
    step = render_observed_interval(batch, first)[-1]
    context = last.point_bindings[0].context
    rotation = ((0., -1., 0.), (1., 0., 0.), (0., 0., 1.))
    frame = GroupFrame((.5, 0., 0.), rotation)
    policy = replace(context.policy, group_frame=frame)
    obs = _with_context(last, replace(context, policy=policy))
    scene = observed_scenes(obs)[0]
    pose = scene.plan.groups[0].group.members[0].pose
    assert pose.position == (0., -.5, 0.)
    np.testing.assert_allclose(pose.rotation, rotation, atol=1.e-14)
    with pytest.raises(ValueError, match="changed capture world or policy"):
        render_observed_interval(batch, obs, previous=step)
    poses = context.contact_body_poses
    moved = (poses[0]._replace(position_world_m=(1., 0., 0.)), *poses[1:])
    obs = _with_context(last, replace(
        context, contact_body_poses=moved, event_body_poses=moved))
    with pytest.raises(ValueError, match="changed member placement"):
        render_observed_interval(batch, obs, previous=step)


def test_resolved_receivers(observations):
    first, _ = observations
    poses = tuple(s.pose for s in first.microphones)
    frames = (MicrophoneFrame(0., poses),
              MicrophoneFrame(first.duration_s, poses))
    obs = replace(first, microphone_frames=frames)
    assert observed_scenes(obs)[0].microphones == first.microphones
    moving = (frames[0], replace(frames[1], poses=poses[::-1]))
    with pytest.raises(ValueError, match="stationary world microphones"):
        observed_scenes(replace(first, microphone_frames=moving))
