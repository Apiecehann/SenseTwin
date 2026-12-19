"""Time the first live Collide step and its accepted pressure prefixes."""

import argparse
from hashlib import sha256
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
import warp as wp

from scripts.collect_args import build_parser
from scripts.collect_setup import _configure_task, _controller, _sensor_specs
from sensetwin.envs.registry import load_env, register_all
from sensetwin.envs.sensed import read_sensed
from sensetwin.runtime.profiling import LoopProfile
from sensetwin.runtime.trial_reset import reset_trial
from sensetwin.sensors.audio import automatic_contact_point_stream as stream
from sensetwin.sensors.audio.pbr_engine.physics import prefix_balance
from sensetwin.sensors.audio.pbr_engine.render import point_trial


def configure(options):
    register_all()
    args = build_parser().parse_args([
        "--task", "SenseTwin-Sonic-Collide-v0", "--seed", "42",
        "--robot", "franka_panda", "--no-tactile",
        "--controller", "audio_collide", "--max-steps", "540",
        *(["--no-audio"] if options.off else ["--audio-renderer", "pbr"]),
    ])
    cfg = _configure_task(args, args.task, 1)
    if not options.camera:
        cfg.sensors.entries = tuple(
            e for e in cfg.sensors.entries if e.kind != "camera")
        cfg.validate()
    print("dt", cfg.sim.dt, cfg.decimation, cfg.sensors.views)
    return args, load_env(args.task)(cfg=cfg)


def digest(*values):
    result = sha256()
    for value in values:
        result.update(value.detach().cpu().numpy().tobytes())
    return result.hexdigest()


def snapshot(env):
    objects = [env.scene[n].data for n in ("specimen", "support")]
    poses = [item.root_link_pose_w.torch for item in objects]
    speeds = [item.root_com_vel_w.torch for item in objects]
    print("state", torch.cat(poses + speeds, dim=1).tolist())
    return digest(*poses, *speeds)


class Trace:
    def __init__(self):
        self.step = stream.advance_point
        self.render = point_trial.readout
        self.durations = []
        self.readouts = []
        self.output = sha256()
        self.launch = wp.launch
        self.gpu_calls = 0
        self.gpu_seconds = 0.

    def timed_launch(self, *args, **kwargs):
        if not wp.get_device(kwargs.get("device")).is_cuda:
            return self.launch(*args, **kwargs)
        self.gpu_calls += 1
        start = perf_counter()
        value = self.launch(*args, **kwargs)
        self.gpu_seconds += perf_counter() - start
        return value

    def advance(self, *args):
        start = perf_counter()
        result = self.step(*args)
        self.durations.append(perf_counter() - start)
        for row in result.pressure.values():
            self.output.update(np.asarray(row).tobytes())
        return result

    def readout(self, *args):
        start = perf_counter()
        result = self.render(*args)
        self.readouts.append(perf_counter() - start)
        return result

    def report(self):
        print("launch", self.gpu_calls, self.gpu_seconds)
        print("pressure", self.output.hexdigest())
        for samples in (self.durations, self.readouts):
            if samples:
                print(len(samples), sum(samples), np.percentile(samples, 95))


def check_rejection(exc, off):
    if off or "capture 0 substep 66 " not in str(exc):
        raise exc
    print("guard", exc)


def execute(env, specs, off):
    try:
        read_sensed(env, specs, return_deformed=False)
    except prefix_balance.Infeasible as exc:
        check_rejection(exc, off)
        return
    if not off:
        raise AssertionError("expected the recorded guard")


def measure(env, action, specs, off):
    trace = Trace()
    torch.cuda.synchronize()
    with (
        patch.object(wp, "launch", trace.timed_launch),
        patch.object(stream, "advance_point", trace.advance),
        patch.object(point_trial, "readout", trace.readout),
    ):
        profile = LoopProfile(env.cfg.sim.dt * env.cfg.decimation,
                              device=env.device)
        env.step(action)
        profile.interval("physics")
        execute(env, specs, off)
        profile.interval("sense")
        torch.cuda.synchronize()
        profile.interval("drain")
    print("elapsed", profile.summary())
    print("closing", snapshot(env))
    trace.report()
    expected = 0 if off else 66
    if len(trace.durations) != expected:
        raise AssertionError("unexpected accepted prefix count")


def retry(live, batch, module):
    from sensetwin.sensors.audio.pbr_engine import physics
    trace = Trace()
    with (
        patch.object(physics, "point_flight_cpu", module),
        patch.object(stream, "advance_point", trace.advance),
        patch.object(point_trial, "readout", trace.readout),
    ):
        try:
            live.advance(batch)
        except prefix_balance.Infeasible as exc:
            check_rejection(exc, False)
        else:
            raise AssertionError("expected the recorded guard")
    trace.report()
    if len(trace.durations) != 66:
        raise AssertionError("unexpected retry prefix count")
    return trace.output.digest()


def compare(env, reference):
    from sensetwin.sensors.audio.pbr_engine.physics import point_flight_cpu
    runtime = env._automatic_contact_runtime
    batch = runtime.live_batch()
    old = retry(runtime.live_audio, batch, reference)
    current = retry(runtime.live_audio, batch, point_flight_cpu)
    if old != current:
        raise AssertionError("accepted pressure differs")


def run(args, env, options):
    specs = _sensor_specs(env, args)
    print("sensors", list(specs))
    controller = _controller(args)

    reset_trial(env, 0, 0, seed_of=lambda _: 42)
    controller.reset()
    action = controller.act(env)
    print("opening", snapshot(env), digest(action))
    read_sensed(env, specs, return_deformed=False)
    measure(env, action, specs, options.off)


def main(reference=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", action="store_true")
    parser.add_argument("--off", action="store_true")

    options = parser.parse_args()
    args, env = configure(options)
    try:
        run(args, env, options)
        if reference is not None:
            compare(env, reference)
    finally:
        env.close()


if __name__ == "__main__":
    main()
