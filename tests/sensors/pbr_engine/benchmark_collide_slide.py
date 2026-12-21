"""Measure spatial roughness cost on matched live Collide solves."""

import argparse
from dataclasses import replace
from hashlib import sha256
import gc
import json
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import psutil
import torch

from scripts.collect_args import build_parser
from scripts.collect_setup import _configure_task, _controller, _sensor_specs
from sensetwin.envs.registry import load_env, register_all
from sensetwin.envs.sensed import read_sensed
from sensetwin.runtime.trial_reset import reset_trial
from sensetwin.sensors.audio import automatic_contact_point_stream as stream
from sensetwin.sensors.audio.online_pbr import OnlinePBR
from sensetwin.sensors.audio.pbr_engine.render import point_reconstruction
from sensetwin.sensors.audio.pbr_engine.render import point_interval
from tests.sensors.audio.collide_live_run import arguments, require


_eligible = point_reconstruction._eligible
_motion = point_reconstruction._motion
_loads = point_interval._loads
_profiles = point_reconstruction.profiles
_process = OnlinePBR.process
_reconstruct = stream.reconstruction
ZERO = (0., 0., 0.)


def still(face):
    return replace(face, before=ZERO, after=ZERO)


def fresh(item):
    return item.start_s == item.onset_s and _eligible(item)


def smooth(data, indices):
    axial, tangent = _motion(data, indices)
    tangent.fill(0.)
    return axial, tangent


class Probe:
    def __init__(self, rough):
        self.eligible = _eligible if rough else fresh
        self.motion = _motion if rough else smooth
        self.apply = 0.
        self.paths = self.weights = ()
        self.batch = None

    def profiles(self, batch, paths, seed):
        self.paths = paths
        self.weights = _profiles(batch, paths, seed)
        return self.weights

    def reconstruct(self, batch, items, seed):
        start = perf_counter()
        result = _reconstruct(batch, items, seed)
        self.build = perf_counter() - start
        return result

    def loads(self, *args):
        start = perf_counter()
        result = _loads(*args)
        self.apply += perf_counter() - start
        return result

    def process(self, client, batch):
        require(self.batch is None, "duplicate live interval")
        self.batch = batch
        start = perf_counter()
        result = _process(client, batch)
        self.audio = perf_counter() - start
        self.pressure, _ = result
        return result

    def time(self, action):
        with (
            patch.object(point_reconstruction, "_eligible", self.eligible),
            patch.object(point_reconstruction, "_motion", self.motion),
            patch.object(point_interval, "_loads", self.loads),
            patch.object(point_reconstruction, "profiles", self.profiles),
            patch.object(stream, "reconstruction", self.reconstruct),
            patch.object(OnlinePBR, "process",
                         lambda c, b: self.process(c, b)),
        ):
            gc.collect()
            torch.cuda.synchronize()
            start = perf_counter()
            action()
            torch.cuda.synchronize()
            return perf_counter() - start


def activity(rough, flat):
    impacts = [p for p in rough.paths if p.duration_s]
    for a, b in zip(impacts, flat.paths, strict=True):
        expected = replace(a, a=still(a.a), b=still(a.b))
        np.testing.assert_array_equal(expected.row(), b.row())
    rows = zip(rough.paths, rough.weights, strict=True)
    slides = [(p, w) for p, w in rows if not p.duration_s]
    speeds = np.linalg.norm([p.a.before for p, _ in slides], axis=1)
    weights = np.stack([w for _, w in slides])
    np.testing.assert_allclose(weights.mean(axis=1), 1., atol=1e-12, rtol=0)
    count = ((speeds > .01) & (np.ptp(weights, axis=1) > 1.e-8)).sum()
    require(count > 0, "no modulated sliding loads")
    return dict(moving=int(count), impacts=len(impacts),
                max_slip=float(speeds.max()))


def evidence(rough, flat):
    require(rough.batch is flat.batch, "different solves")
    data = rough.batch.contact_points
    require(len(data["point_count"]) == 200, "incomplete interval")
    delta = rough.pressure - flat.pressure
    require(delta.shape == (2, 1600), "incomplete stereo")
    peak = float(np.abs(delta).max())
    require(0. < peak < np.inf, "missing pressure difference")
    digest = sha256()
    for name in sorted(data):
        digest.update(np.asarray(data[name]).tobytes())
    return dict(solve=digest.hexdigest(), delta_pa=peak,
                points=int(data["point_count"].sum()), **activity(rough, flat))


def memory():
    free, total = torch.cuda.mem_get_info()
    info = psutil.Process().memory_info()
    return dict(rss=info.rss, peak_rss=getattr(info, "peak_wset", None),
                torch_peak=torch.cuda.max_memory_allocated(),
                device_used=total - free)


def measure(env, control, specs, sessions, live):
    runtime = env._automatic_contact_runtime
    runtime.live_audio = sessions[live]
    probes = {mode: Probe(mode) for mode in sessions}

    def step():
        env.step(control.act(env))
        read_sensed(env, specs, return_deformed=False)

    wall = probes[live].time(step)
    batch = probes[live].batch
    require(batch is not None, "no live audio")
    probes[not live].time(lambda: sessions[not live].advance(batch))
    rough, flat = probes[True], probes[False]
    return dict(index=batch.sample_index, live=live, step_s=wall,
                rough_s=rough.audio, smooth_s=flat.audio,
                build_rough_s=rough.build, build_smooth_s=flat.build,
                apply_rough_s=rough.apply, apply_smooth_s=flat.apply,
                **memory(), **evidence(rough, flat))


def run(args, env, reverse):
    specs = _sensor_specs(env, args)
    print("sensors", list(specs), args.renderer, torch.cuda.get_device_name())
    control = _controller(args)
    reset_trial(env, 0, 0, seed_of=lambda _: 42)
    control.reset()
    velocity = torch.zeros((1, 6), device=env.device)
    velocity[0, 1] = .52
    env.scene["specimen"].write_root_link_velocity_to_sim_index(
        root_velocity=velocity, env_ids=env._all_env_ids())
    read_sensed(env, specs, return_deformed=False)
    first = env._automatic_contact_runtime.live_audio
    second = OnlinePBR(first.observer, first.sensors, first.seed)
    sessions = {True: first, False: second}
    torch.cuda.reset_peak_memory_stats()
    for live in (True, False) + (True, False, False, True) * 2:
        row = measure(env, control, specs, sessions, live != reverse)
        print(json.dumps(row), flush=True)


def load(path):
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    rows = [json.loads(line) for line in lines if line.startswith('{"index":')]
    require([r["index"] for r in rows] == list(range(10)), "incomplete run")
    return rows[2:]


def distribution(values):
    return dict(mean_s=values.mean(), median_s=np.median(values),
                p95_s=np.percentile(values, 95))


def comparison(rough, smooth):
    from scipy.stats import sem, t

    delta = 100 * (rough.mean(axis=1) / smooth.mean(axis=1) - 1)
    radius = t.ppf(.975, len(delta) - 1) * sem(delta)
    return dict(rough=distribution(rough), smooth=distribution(smooth),
                overhead_pct=delta.mean(), runs_pct=delta.tolist(),
                lower_pct=delta.mean() - radius,
                upper_pct=delta.mean() + radius)


def summarize(paths):
    require(len(paths) >= 2, "use fresh runs in both orders")
    runs = [load(path) for path in paths]

    def column(name):
        return np.array([[r[name] for r in run] for run in runs])

    live = column("live")
    require(np.all(live.mean(axis=0) == .5), "unbalanced session order")
    wall = column("step_s")
    rough, smooth = column("rough_s"), column("smooth_s")
    common = wall - np.where(live, rough, smooth)
    require(np.all(common > 0), "live audio time exceeds step")
    build = column("build_rough_s") - column("build_smooth_s")
    apply = column("apply_rough_s") - column("apply_smooth_s")
    direct = build + apply
    print(json.dumps(dict(
        step_rough=distribution(wall[live]),
        step_smooth=distribution(wall[~live]),
        step_pct=100 * (wall[live].mean() / wall[~live].mean() - 1),
        paired=comparison(common + rough, common + smooth),
        audio=comparison(rough, smooth),
        envelope_cost=distribution(build),
        load_cost=distribution(apply),
        direct_step=comparison(common + smooth + direct, common + smooth),
        direct_audio=comparison(smooth + direct, smooth),
        moving=int(column("moving").sum()),
        points=int(column("points").sum()),
        max_sampled_rss=int(column("rss").max()),
        max_device_used=int(column("device_used").max())), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--summarize", type=Path, nargs="+")
    options = parser.parse_args()
    if options.summarize:
        return summarize(options.summarize)
    os.environ["SENSETWIN_TIMESTEP_HZ"] = "6000"
    register_all()
    args = build_parser().parse_args(arguments(Path.cwd(), 540))
    cfg = _configure_task(args, args.task, 1)
    env = load_env(args.task)(cfg=cfg)
    try:
        run(args, env, options.reverse)
    finally:
        env.close()


if __name__ == "__main__":
    main()
