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


def test_hinge_command_keeps_radius_endpoints_width_and_original_holds():
    import torch
    from scipy.spatial.transform import Rotation
    from sensetwin.envs.sim2real_bench.multimodal.cabinet import hinge_pull

    @dataclass(frozen=True)
    class Handle:
        name: str
        pos: np.ndarray
        rot: torch.Tensor
        dwell: int = 4
        max_steps: int = 46

    def point(angle):
        r = Rotation.from_euler("z", angle, degrees=True)
        return Handle(f"pull_{angle}", r.apply([0.24, 0, 0.15]), torch.tensor(r.as_matrix()))

    waypoints = [point(a) for a in [48, 60, 73, 86, 96, 102]]
    ctrl = SimpleNamespace(wps=waypoints[:], phase_steps=0)
    servo = SimpleNamespace(command=lambda *args: args)
    ctx = SimpleNamespace(phase="pull_73", servo=servo)
    hinge_pull(ctx, ctrl)
    np.testing.assert_allclose(ctrl.wps[-1].pos - waypoints[-1].pos, [0, 0, 0.004])
    assert ctrl.wps[:-1] == waypoints[:-1]
    target = torch.tensor(waypoints[2].pos)
    args = (target, waypoints[2].rot, 0.0002)
    path = []
    for i in range(46):
        ctrl.phase_steps = i
        pos, rot, width = servo.command(*args)
        assert width == 0.0002
        assert torch.linalg.norm(pos[:2]) == pytest.approx(0.24)
        torch.testing.assert_close(rot[:, 0] * 0.24, pos * pos.new_tensor([1, 1, 0]))
        if i >= 41:
            assert pos is target
        path.append(pos.numpy())
    speed = np.linalg.norm(np.diff(path, axis=0), axis=1)
    assert 0.001 < max(speed) < 0.003
    ctrl.phase_steps = 0
    ctx.phase = "lift_cube"
    assert servo.command(*args) == args


def test_range_audit_keeps_later_failures_and_propagates_unrelated_errors(monkeypatch):
    from sensetwin.envs.sim2real_bench.multimodal import cabinet_optics as inspector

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


def test_taper_leaves_early_pulls_untouched_then_tilts_away_from_cabinet():
    import torch
    from scipy.spatial.transform import Rotation
    from sensetwin.envs.sim2real_bench.multimodal.cabinet import clear_backplate

    @dataclass(frozen=True)
    class Pose:
        name: str
        rot: object
        max_steps: int = 46
        dwell: int = 4

    cabinet = SimpleNamespace(
        body_names=["Case"],
        data=SimpleNamespace(
            body_link_pose_w=SimpleNamespace(torch=torch.tensor([[[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]]))
        ),
    )
    ctx = SimpleNamespace(scene={"cabinet": cabinet})
    points = [Pose(f"pull_{a}", torch.eye(3, dtype=torch.float64)) for a in (48, 60, 73, 86, 96, 102)]
    ctrl = SimpleNamespace(wps=list(points), phase_steps=0)
    clear_backplate(ctx, ctrl, transient=True)
    assert points[0] is ctrl.wps[0]
    for idx, step, amount in [
        (1, 0, 0),
        (1, 23, 0),
        (1, 41, 4),
        (2, 0, 4),
        (3, 45, 4),
        (4, 17, 4),
        (4, 41, 0.5),
        (5, 45, 0.5),
    ]:
        w = ctrl.wps[idx]
        ctrl.phase_steps = step
        leaf = Rotation.from_euler("z", int(w.name.split("_")[1]), degrees=True)
        pos = leaf.inv().apply(w.rot(ctx).numpy() @ [0.0, 0.0, 0.09])
        assert pos[0] == pytest.approx(-0.09 * np.sin(np.deg2rad(amount)), abs=1e-7)


def test_glide_tracks_the_current_wrist_target_only_in_96_degree_phase():
    import torch
    from scipy.spatial.transform import Rotation
    from sensetwin.envs.sim2real_bench.multimodal.cabinet import smooth_pull_commands

    start = torch.zeros(3, dtype=torch.float64)
    end = torch.tensor([0.042, 0.0, 0.0], dtype=torch.float64)
    servo = SimpleNamespace(
        command=lambda *args: args, tool_pos=lambda: start[None], hand_rot=lambda: torch.eye(3)[None]
    )
    ctrl = SimpleNamespace(phase_steps=0)
    ctx = SimpleNamespace(servo=servo, phase="pull_86")
    smooth_pull_commands(ctx, ctrl, final_only=True)
    assert servo.command(end, torch.eye(3), 0.0002)[0] is end
    ctx.phase = "pull_96"
    for i in range(22):
        ctrl.phase_steps = i
        degrees = 10 - 0.03 * i
        goal = torch.tensor(Rotation.from_euler("y", degrees, degrees=True).as_matrix())
        pos, rot, width = servo.command(end, goal, 0.0002)
        assert width == 0.0002
        u = (i + 1) / 22
        alpha = u * u * (3 - 2 * u)
        np.testing.assert_allclose(pos, alpha * end)
        assert Rotation.from_matrix(rot.numpy()).magnitude() == pytest.approx(alpha * np.deg2rad(degrees))
    assert pos is end and rot is goal


def test_separate_control_review_never_relies_on_an_unmarked_clip(tmp_path, monkeypatch):
    from scripts import inspect_twin26 as inspect

    key = "glide96"
    source = tmp_path / key
    source.mkdir()
    ep = dict(loadable=True, render=dict(controller_pilot=key), sha256="abc")
    trial = dict(
        expert=dict(controller_pilot=key), episodes=dict(left=ep), stage="incomplete", lab_audit={"left": {}}
    )
    monkeypatch.setattr(inspect, "inspect_case", lambda *args: (trial, {"abc": [1, 2, 3]}))
    monkeypatch.setattr(inspect, "diagnose", lambda *args: [dict(name="left", accepted=True)])
    diagnostic, clouds = {}, {}
    inspect.inspect_grip_attempt(source, tmp_path / "out", diagnostic, True, clouds)
    assert diagnostic[key][0]["archive"] == ep
    assert clouds == {"abc": [1, 2, 3]}
    ep["render"].clear()
    with pytest.raises(ValueError, match="Unverified D04"):
        inspect.inspect_grip_attempt(source, tmp_path / "out", {}, True, {})
