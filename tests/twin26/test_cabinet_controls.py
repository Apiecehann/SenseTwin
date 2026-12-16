"""Check that pilot variants leave source grip, scope and score unchanged."""

from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench.multimodal.cabinet import apply_grip_pilot
from sensetwin.envs.sim2real_bench.multimodal.cabinet_review import pull_events


@dataclass(frozen=True)
class Point:
    name: str
    width: float = 0.0002
    speed: float = 0.003
    max_steps: int = 46
    dwell: int = 4


def test_speed_cap_does_not_change_other_targets():
    wps = [Point("pinch_bar")] + [Point(f"pull_{angle}") for angle in (12, 24, 36, 48, 60, 73, 86, 96, 102)]
    wps += [Point("ungrip", 0.025), Point("pinch_cube", 0.012)]
    evaluator = object()
    task = SimpleNamespace(
        task_id="3d_04_cabinet_door_place",
        controller_factory=lambda ctx: SimpleNamespace(wps=list(wps)),
        evaluate=evaluator,
    )
    apply_grip_pilot(task, "speed15")
    assert task.evaluate is evaluator
    assert task.controller_factory(None).wps == [
        replace(w, speed=0.0015) if w.name in ("pull_73", "pull_96") else w for w in wps
    ]
    wps[6] = Point("pull_73", speed=0.004)
    with pytest.raises(ValueError, match="translation"):
        task.controller_factory(None)


def test_relief_uses_only_the_phase_clock_and_restores_grip():
    names = ["pinch_bar"] + [f"pull_{q}" for q in (12, 24, 36, 48, 60, 73, 86, 96, 102)] + ["ungrip"]
    wps = [Point(name) for name in names]
    control = SimpleNamespace(wps=wps, phase_steps=0)
    task = SimpleNamespace(task_id="3d_04_cabinet_door_place", controller_factory=lambda ctx: control)
    apply_grip_pilot(task, "relief")
    ctx = SimpleNamespace(servo=SimpleNamespace(command=lambda *a, **kw: None))
    c = task.controller_factory(ctx)
    jaw = {w.name: w.width for w in c.wps}
    assert jaw["pull_86"] == jaw["pull_96"] == 0.0002
    for i, opening, closing in [(0, 0.0002, 0.003), (22, 0.0002, 0.0002), (41, 0.003, 0.0002)]:
        c.phase_steps = i
        assert jaw["pull_60"](ctx) == pytest.approx(opening)
        assert jaw["pull_73"](ctx) == pytest.approx(closing)


def test_onset_and_peak_use_contact_phase_and_weighted_centroid():
    phase = np.array(["pull_60", "pull_73", "pull_73", "pull_96"])
    loads = np.array([[50.0, 0.0], [4.0, 0.0], [2.0, 8.0], [0.0, 0.0]])
    contacts = np.array(
        [[0, 0, 0, 0, 50], [1, 0, -10, 2, 3], [1, 0, -6, 2, 1], [2, 0, 0, 0, 2], [2, 1, 5, -2, 8]]
    )
    out = pull_events(phase, loads, contacts)
    assert out["pull_73"]["entry"] == dict(step=1, pad="left", centroid_mm=[-9.0, 2.0], loads_N=[4.0, 0.0])
    assert out["pull_73"]["peak"] == dict(step=2, pad="right", centroid_mm=[5.0, -2.0], loads_N=[2.0, 8.0])
    assert out["pull_96"]["entry"]["centroid_mm"] is None
    with pytest.raises(ValueError, match="load"):
        pull_events(phase, loads, contacts[:-1])


def test_coupled_command_starts_from_the_live_pose_and_keeps_original_goal():
    import torch
    from scipy.spatial.transform import Rotation
    from sensetwin.envs.sim2real_bench.multimodal.cabinet import smooth_pull_commands

    start = torch.tensor([0.4, 0.12, 0.24])
    end = start + torch.tensor([0.054, 0.0, 0.0])
    target = torch.tensor(Rotation.from_euler("z", 13, degrees=True).as_matrix(), dtype=torch.float32)
    samples = []
    servo = SimpleNamespace(
        command=lambda *args, **kw: samples.append((args, kw)),
        tool_pos=lambda: start[None],
        hand_rot=lambda: torch.eye(3)[None],
    )
    ctx = SimpleNamespace(servo=servo, phase="pull_73")
    ctrl = SimpleNamespace(phase_steps=0)
    smooth_pull_commands(ctx, ctrl)
    for i in range(30):
        ctrl.phase_steps = i
        servo.command(end, target, 0.0002, max_tool_step=0.003)
    xyz = torch.stack([a[0] for a, _ in samples]).numpy()
    r = Rotation.from_matrix(torch.stack([a[1] for a, _ in samples]).numpy())
    assert np.all(np.linalg.norm(np.diff(xyz, axis=0), axis=1) <= 0.003)
    np.testing.assert_allclose(
        (xyz[:, 0] - start[0].item()) / 0.054, r.magnitude() / np.deg2rad(13), atol=1e-6
    )
    assert all(a[2] == 0.0002 and options == dict(max_tool_step=0.003) for a, options in samples)
    assert samples[27][0][0] is end and samples[27][0][1] is target
    ctx.phase = "ungrip"
    ctrl.phase_steps = 0
    servo.command(end, target, 0.025)
    assert samples[-1][0][0] is end and samples[-1][0][1] is target


def test_joint_lead_limiter_preserves_grip_and_arm_direction():
    import torch
    from sensetwin.envs.sim2real_bench.multimodal.cabinet import limit_pull_increments

    previous = torch.arange(8, dtype=torch.float64)[None] * 0.1
    buffer = previous.clone()
    data = SimpleNamespace(joint_pos_target=SimpleNamespace(torch=buffer))
    robot = SimpleNamespace(data=data, set_joint_position_target=lambda x: buffer.copy_(x))
    cmd = previous + torch.tensor([[0.15, 0.09, -0.06, 0.0, -0.03, 0.12, -0.03, 0.07]], dtype=torch.float64)
    servo = SimpleNamespace(qids=list(range(7)), robot=robot, command=lambda *args: buffer.copy_(cmd))
    ctx = SimpleNamespace(phase="pull_73", servo=servo)
    limit_pull_increments(ctx)
    servo.command(None, None, 0.0002)
    torch.testing.assert_close(buffer[:, :7], (previous + (cmd - previous) / 3)[:, :7])
    assert buffer[0, -1] == cmd[0, -1]
    ctx.phase = "pull_86"
    servo.command(None, None, 0.0002)
    torch.testing.assert_close(buffer, cmd)


def test_range_audit_keeps_later_failures_and_propagates_unrelated_errors(monkeypatch):
    from scripts import inspect_d04_contact as inspector

    phase = np.array(["pull_73", "pull_73", "pull_96"])
    rows = np.array([[0, 0, 0, 0, 2], [1, 1, 1, 0, 1], [2, 0, -2, 1, 2]], dtype="f")

    def test_solver(gel, group):
        if group[0, 1] == 0:
            raise ValueError("Contact outside the finite-element model range")

    monkeypatch.setattr(inspector, "solve_g1_surface", test_solver)
    result = inspector.scan(rows, phase, None)
    assert result["loaded_frames_by_pad"] == [2, 1]
    assert [e["step"] for e in result["failures"]] == [0, 2]

    def unrelated(gel, group):
        raise ValueError("Invalid mesh")

    monkeypatch.setattr(inspector, "solve_g1_surface", unrelated)
    with pytest.raises(ValueError, match="Invalid mesh"):
        inspector.scan(rows, phase, None)
