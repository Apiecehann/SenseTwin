"""Independent two-wire calibration and moving A05 scene fixture."""

from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from sensetwin.envs.sim2real_bench.aud05_sensing import ORIGIN, node_frame
from sensetwin.envs.sim2real_bench.aud05_strings import (
    Body,
    Instrument,
    Load,
    LossSource,
    Pick,
    String,
    bind_strings,
    configure_strings,
)
from sensetwin.envs.sim2real_bench.aud05_tuning import tuning
from sensetwin.sensors.audio.pbr_engine.physics.cavity_modes import (
    CavityState,
    Rectangle,
    box_modes,
)
from sensetwin.sensors.audio.pbr_engine.physics.exterior import piston
from sensetwin.sensors.audio.pbr_engine.render.string_archive import restore


def calibration(ctx):
    patch = Rectangle("wall", (0, 0, 0), (0, 0.1, 0.1))
    modes = box_modes((0.4, 0.3, 0.2), 600, [patch])
    trace = np.array([[3.0]])
    paths = np.array([[1.0], [1.5]])
    wire = String(
        0.337,
        0.002,
        37.0,
        5600.0,
        0.00012,
        1.0,
        6,
        np.array([[0.1], [6.0], [3.0]]),
    )
    return Instrument(
        "two-wire test stand",
        2.0,
        Body(np.array([2 * np.pi * 130]), np.array([3.0])),
        (replace(wire, preload_n=41.0), wire),
        Pick(1, 4, 0.002, 400.0, 0.12, 0.04),
        (Load(CavityState(modes), -trace),),
        piston(
            np.linspace(100, 1000, 16), 0.1 / np.sqrt(np.pi), paths[:, 0]
        ),
        (LossSource("structural", "test stand", False),),
        trace,
        paths,
    )


def set_pose(ctx, lateral, angle):
    point, basis = node_frame(4 / 6)
    local = point + basis.T @ [0, lateral, 0.001]
    root = ORIGIN + local * [-1, -1, 1] - [0, 0.017, 0.003]
    pose = torch.tensor([[*root, 0.0, 0.0, 0.0, 1.0]], dtype=torch.float64)
    ctx.scene["plectrum"] = NS(data=NS(root_link_pose_w=NS(torch=pose)))
    shaft = torch.tensor([[angle]], dtype=torch.float64)
    ctx.scene["ukulele"] = NS(data=NS(joint_pos=NS(torch=shaft)))


def context():
    calls = []
    ctx = NS(
        time_s=0.0,
        dt=1 / 30,
        scene={},
        calls=calls,
        on_contact_substep=lambda c, t: calls.append(t),
    )
    set_pose(ctx, -0.004, 0.02)
    return ctx


def test_missing():
    with pytest.raises(ValueError, match="Instrument measurements"):
        bind_strings(context(), None, print)
    with pytest.raises(ValueError, match="Instrument measurements"):
        configure_strings(tuning(), None, print, print)
    data = replace(calibration(None), reference="")
    with pytest.raises(ValueError, match="Instrument measurements"):
        bind_strings(context(), data, print)


@pytest.mark.parametrize("field", ["body", "cavities", "pick", "sources"])
def test_incomplete(field):
    ctx = context()
    data = replace(calibration(ctx), **{field: None})
    with pytest.raises(ValueError, match="Instrument measurements"):
        bind_strings(ctx, data, print)
    assert not hasattr(ctx, "string_audio")


def test_clock():
    ctx = context()
    data = calibration(ctx)
    blocks = []
    drive = bind_strings(ctx, data, blocks.append)
    with pytest.raises(ValueError, match="duplicate"):
        bind_strings(ctx, data, blocks.append)
    ctx.on_contact_substep(ctx, 1 / 240)
    with pytest.raises(ValueError, match="missing"):
        ctx.on_contact_substep(ctx, 3 / 240)
    assert drive.angles is None
    with pytest.raises(ValueError, match="recording disabled"):
        drive.finish(200)
    assert drive.recorder.position == 200
    assert not blocks[0].pressure_pa.any()


def policy(c):
    return NS(wps=[NS(on_enter=None)])


def test_task():
    ctx = context()
    blocks = []
    saved = []
    original = tuning()
    original.controller_factory = policy
    original.check_success = lambda c: (True, {})
    task = configure_strings(
        original,
        calibration,
        blocks.append,
        lambda *args: saved.append(args),
    )
    assert task.weld_bank is original.weld_bank
    assert task._audio_tracker is original._audio_tracker
    task.controller_factory(ctx).wps[0].on_enter(ctx)
    assert not blocks
    for step in range(1, 9):
        set_pose(ctx, 0.004, 0.02 + 0.02 * (step - 1))
        ctx.on_contact_substep(ctx, step / 240)
        assert len(blocks) == step
        assert len(ctx.calls) == step
        assert blocks[-1].start_sample == (step - 1) * 200
    assert task.check_success(ctx) == (True, {})
    assert original.controller_factory is policy
    _, payload, digest, count = saved[0]
    assert count == 1600
    verify(blocks, payload, digest, count)


def verify(blocks, payload, digest, count):
    replay, nuts, tips = restore(payload, digest, count)
    assert not nuts[:, 0].any()
    assert nuts[-1, 1] == pytest.approx(0.14 * 2 * 0.337 / 5600)
    np.testing.assert_allclose(tips[-1], [0.0, 0.004, 0.001], atol=1e-14)
    expected = replay.render(0, nuts, tips)
    history = expected.intervals
    report = expected.audit()
    assert report.balanced
    parts = [block.audit() for block in blocks]
    assert all(part.balanced for part in parts)
    assert sum(p.actuator_j for p in parts) == pytest.approx(report.actuator_j)
    assert sum(p.radiated_j for p in parts) == pytest.approx(report.radiated_j)
    assert expected.closing == blocks[-1].closing
    assert sum(x.pick_work_j for x in history) > 0
    assert sum(x.tuning_work_j for x in history) > 0
    assert any(expected.tension_n[:6] != 41.0)
    assert expected.pressure_pa.any()
    actual = np.vstack([b.pressure_pa for b in blocks])
    np.testing.assert_array_equal(actual, expected.pressure_pa)
