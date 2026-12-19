"""Controlled measurements for A01 observer and deterministic audio."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench.aud01_adapter import (
    LiquidCalibration, Renderer, bind_liquid, replay_liquid,
)
from sensetwin.envs.sim2real_bench.aud01_archive import Model, unpack
from sensetwin.envs.sim2real_bench.aud01_liquid import Liquid
from sensetwin.envs.sim2real_bench.aud01_windows import (
    Batch, Measurement, projections, transfer,
)
from sensetwin.envs.sim2real_bench.collector_audio_scene import MIC
from sensetwin.sensors.audio.pbr_engine.render.particle_calibration import (
    Mark, Reference,
)
from sensetwin.sensors.audio.pbr_engine.render.particle_sources import Drive
from tests.envs.test_a01_liquid import CUP, POSE
from tests.envs.test_benchmark_strict_audio import environment


def model():
    refs = tuple(
        Reference("tank", Drive(kind, 1e-8, speed, 0.), 1e-12,
                  (Mark(500, 32),))
        for kind in ("splash", "bubble")
        for speed in (.1, 2.)
    )
    return Model(
        "episode", "validation", "path", MIC, (.48, .09, .118),
        .01, (0.,) * 90 + (1.,), refs, 42,
    )


def crossing():
    point = (.48, .09, .118)
    return Measurement(
        0, "surface", (0., 0., 1.), (0., 0., 1e-6), 2e-6,
        point, point, 1e-9, .5e-9,
    )


def measured(frame):
    assert projections(frame).ndim == 1
    rows = () if frame.start_s else (crossing(),)
    return Batch(frame.start_s, frame.dt_s, rows)


def test_particle_subscription():
    water = Liquid("cpu", POSE, CUP, 0.)
    water.x.numpy()[0] = [48., 9., 11.85]
    water.v.numpy()[0] = [0., 0., -100.]
    ctx = SimpleNamespace(continuum_water=water)
    blocks = []
    drive = bind_liquid(ctx, LiquidCalibration(model(), measured),
                        blocks.append)
    water.advance(POSE, CUP, 1 / 240)
    payload, digest = drive.finish(200)
    _, windows = unpack(payload, digest)
    assert windows[0]["entries"] == [0]
    assert windows[0]["net_cup_m3_s"] > 0
    assert windows[1]["net_cup_m3_s"] == 0
    audio = np.vstack([b.pressure_pa for b in blocks])
    np.testing.assert_array_equal(audio, replay_liquid(payload, digest, 200))
    assert not audio[:157].any()
    assert audio[157:].any()
    with pytest.raises(ValueError, match="digest"):
        replay_liquid(payload + b" ", digest, 200)
    with pytest.raises(ValueError, match="incomplete"):
        drive.finish(400)


def track(row):
    return dict(
        measurement=vars(row),
        before=dict(v=[0, 0, -100], x=[48, 9, 11.85]),
        after=dict(v=[0, 0, -100], x=[48, 9, 11.71]),
        candidate=[[48., 9., .8]], correction=[[0., 0., .06]],
    )


def test_moving_kettle():
    window = dict(
        kettle=[47., 9., 0.], cup=[48., -11., 0.],
        spin=[0., 0., 1.], velocity=[0., 0., 10.],
    )
    wall = Measurement(0, "kettle", (0, 0, 1), (0, 1e-7, 1e-6), 2e-6)
    row, _ = transfer(0, window, track(wall))
    impact, flow = row.drives()
    assert impact.work_j == pytest.approx(1.1e-6)
    assert flow.work_j == pytest.approx(1e-9)
    with pytest.raises(ValueError, match="wrong vessel"):
        transfer(0, window, track(replace(wall, boundary="cup")))
    with pytest.raises(ValueError, match="projection"):
        transfer(0, window, dict(track(wall), correction=[[0, 0, 0]]))


@pytest.mark.parametrize("changes,reason", [
    (dict(loss_j=0.), "independent loss"),
    (dict(entrained_m3=2e-9), "entrainment"),
    (dict(interface_end_m=(.48, .09, .11)), "surface entry"),
])
def test_invalid_measurements(changes, reason):
    with pytest.raises(ValueError, match=reason):
        transfer(0, dict(dt=1 / 720), track(replace(crossing(), **changes)))


def test_duplicate_and_missing_evidence():
    renderer = Renderer(model())
    with pytest.raises(ValueError, match="duplicate"):
        renderer.render(dict(start=0, dt=1 / 720,
                             tracks=[track(crossing())] * 2))
    with pytest.raises(ValueError, match="premature"):
        Renderer(replace(model(), response=(1.,)))
    with pytest.raises(ValueError, match="validation"):
        Renderer(replace(model(), validation="episode"))
    with pytest.raises(ValueError, match="entrainment"):
        bind_liquid(None, None, None)


def test_final_interval_requires_coverage():
    renderer = Renderer(replace(model(), references=model().references[:2]))
    renderer.render(dict(start=0, dt=1 / 750, tracks=[track(crossing())]))
    with pytest.raises(ValueError, match="no independent calibration"):
        renderer.complete(64)


def test_strict_frame(tmp_path):
    from sensetwin.envs.sim2real_bench import strict_audio
    from sensetwin.envs.sim2real_bench.strict_recording import replay

    water = Liquid("cpu", POSE, CUP, 0.)
    water.x.numpy()[0] = [48., 9., 11.85]
    water.v.numpy()[0] = [0., 0., -100.]
    ctx = SimpleNamespace(scene={}, continuum_water=water)
    env = environment(ctx)
    task = strict_audio.configure(
        SimpleNamespace(), lambda _: LiquidCalibration(model(), measured),
    )
    assert strict_audio.start(env, ctx, task)
    water.advance(POSE, CUP, 1 / 30)
    env.sim.step += env.cfg.decimation
    strict_audio.publish(env, ctx)
    result = strict_audio.finish(ctx, 1)
    path = tmp_path / "liquid.npz"
    result.save(path)
    assert replay(path).pressure.any()
