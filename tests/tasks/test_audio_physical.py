"""Acceptance rejects air motions and idle scenes (docs/02-tasks §17)."""

from types import SimpleNamespace

import pytest
import torch
import warp as wp

from tasks.audio_physical.mdp import audio_success


def fixture(interaction="tap"):
    pose = torch.tensor([[0.50, 0.10, 0.05, 0, 0, 0, 1.0]])
    support = torch.tensor([[0.50, 0.10, 0.01, 0, 0, 0, 1.0]])
    body = SimpleNamespace(
        root_link_pose_w=SimpleNamespace(torch=pose),
        root_com_vel_w=SimpleNamespace(torch=torch.zeros((1, 6))),
    )
    receiver = SimpleNamespace(root_link_pose_w=SimpleNamespace(torch=support))

    class Scene(dict):
        env_origins = torch.zeros((1, 3))

    env = SimpleNamespace(
        cfg=SimpleNamespace(
            specimen_half_size=0.03,
            support_half_height=0.01,
            contact_tolerance=0.004,
            minimum_lift=0.07,
            minimum_slide=0.08,
            required_impacts=3,
            withdrawal_height=0.035,
            interaction=interaction,
            sim=SimpleNamespace(dt=1 / 600),
            decimation=20,
            episode=SimpleNamespace(success_hold_steps=lambda dt: 1),
        ),
        scene=Scene(
            specimen=SimpleNamespace(data=body), support=SimpleNamespace(data=receiver)
        ),
        impacts=torch.zeros(1, dtype=torch.int32),
        slide_distance=torch.zeros(1),
        previous_relative=pose[:, :3] - support[:, :3],
        normal_force=torch.zeros(1),
        pair_force=SimpleNamespace(read=lambda: torch.ones(1)),
        _hold_torch=torch.zeros(1, dtype=torch.int32),
        _first_success_torch=torch.full((1,), -1, dtype=torch.int32),
        _step_count_torch=torch.zeros(1, dtype=torch.int32),
    )
    for name in ("lifted", "separated", "contact", "invalid"):
        setattr(env, name, torch.zeros(1, dtype=torch.bool))
    return env, pose, wp.zeros(1, dtype=wp.bool, device="cpu")


def advance(env, pose, out, x, y, z):
    pose[0, :3] = torch.tensor((x, y, z))
    audio_success(env, out)


def test_resting_object_cannot_claim_an_impact_or_success():
    env, pose, out = fixture()
    for _ in range(20):
        audio_success(env, out)
    assert int(env.impacts[0]) == 0
    assert not bool(out.numpy()[0])


def test_geometric_nearness_without_force_is_not_an_impact():
    env, pose, out = fixture()
    env.pair_force.read = lambda: torch.zeros(1)
    for _ in range(3):
        advance(env, pose, out, 0.50, 0.10, 0.12)
        advance(env, pose, out, 0.50, 0.10, 0.05)
    assert int(env.impacts[0]) == 0
    assert not bool(out.numpy()[0])


def test_tap_requires_three_separate_contacts_and_final_withdrawal():
    env, pose, out = fixture()
    for expected in range(1, 4):
        advance(env, pose, out, 0.50, 0.10, 0.12)
        assert not bool(out.numpy()[0])
        advance(env, pose, out, 0.50, 0.10, 0.05)
        for _ in range(3):
            audio_success(env, out)
        assert int(env.impacts[0]) == expected
        assert not bool(out.numpy()[0])
    advance(env, pose, out, 0.50, 0.10, 0.12)
    assert bool(out.numpy()[0])


@pytest.mark.parametrize("height", [0.12, 0.20])
def test_sliding_in_air_cannot_accumulate_surface_distance(height):
    env, pose, out = fixture("slide")
    for y in (0.03, 0.06, 0.10, 0.16):
        advance(env, pose, out, 0.50, y, height)
    assert float(env.slide_distance[0]) == 0
    assert not bool(out.numpy()[0])


def test_contact_slide_counts_relative_motion_and_requires_withdrawal():
    env, pose, out = fixture("slide")
    advance(env, pose, out, 0.50, 0.03, 0.12)
    for y in (0.03, 0.06, 0.10, 0.16):
        advance(env, pose, out, 0.50, y, 0.05)
    assert float(env.slide_distance[0]) == pytest.approx(0.13)
    assert not bool(out.numpy()[0])
    advance(env, pose, out, 0.50, 0.16, 0.12)
    assert bool(out.numpy()[0])
