"""Time the first live Collide step and its accepted pressure prefixes."""

import argparse
from hashlib import sha256
from time import perf_counter
from types import SimpleNamespace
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
from sensetwin.sensors.audio.pbr_engine import physics
from sensetwin.sensors.audio.pbr_engine.render import point_interval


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
    def __init__(self, reference):
        self.reference = reference
        self.previous = None
        self.interval = stream.advance_interval
        self.render = point_interval.readout
        self.intervals = []
        self.steps = 0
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
        steps = self.interval(*args)
        self.intervals.append(perf_counter() - start)
        self.steps += len(steps)
        for step in steps:
            for row in step.pressure.values():
                self.output.update(np.asarray(row).tobytes())
        return steps

    def readout(self, *args):
        start = perf_counter()
        result = self.render(*args)
        self.readouts.append(perf_counter() - start)
        if self.reference is not None:
            self.compare(result[1], args[:-1])
        return result

    def compare(self, current, args):
        from sensetwin.sensors.audio.pbr_engine.physics import (
            point_flight_fixed,
        )

        # Prepared timelines would bypass the reference receiver entirely.
        with (
            patch.object(physics, "point_flight_cpu", self.reference),
            patch.object(point_flight_fixed, "prepare", return_value=None),
        ):
            _, old, pending, geometry, _ = self.render(*args, self.previous)
        self.previous = SimpleNamespace(pending=pending, geometry=geometry)
        if pressure_bytes(old) != pressure_bytes(current):
            raise AssertionError("pressure differs")

    def report(self):
        print("launch", self.gpu_calls, self.gpu_seconds)
        print("pressure", self.output.hexdigest())
        print("substeps", self.steps)
        timings("interval", self.intervals)
        timings("readout", self.readouts)


def timings(label, samples):
    if samples:
        print(label, len(samples), "total_s", sum(samples),
              "p95_s", np.percentile(samples, 95))


def pressure_bytes(rows):
    return {k: np.asarray(v).tobytes() for k, v in rows.items()}


def measure(env, action, specs, off, reference):
    trace = Trace(reference)
    torch.cuda.synchronize()
    with (
        patch.object(wp, "launch", trace.timed_launch),
        patch.object(stream, "advance_interval", trace.advance),
        patch.object(point_interval, "readout", trace.readout),
    ):
        profile = LoopProfile(env.cfg.sim.dt * env.cfg.decimation,
                              device=env.device)
        env.step(action)
        profile.interval("physics")
        read_sensed(env, specs, return_deformed=False)
        profile.interval("sense")
        torch.cuda.synchronize()
        profile.interval("drain")
    print("elapsed", profile.summary())
    print("closing", snapshot(env))
    trace.report()
    count = env.cfg.decimation * env.cfg.sim.physics.num_substeps
    expected = 0 if off else count
    actual = trace.steps, len(trace.readouts)
    if actual != (expected, expected):
        raise AssertionError(f"expected {expected} steps, got {actual}")


def run(args, env, options, reference):
    specs = _sensor_specs(env, args)
    print("sensors", list(specs))
    controller = _controller(args)

    reset_trial(env, 0, 0, seed_of=lambda _: 42)
    controller.reset()
    action = controller.act(env)
    print("opening", snapshot(env), digest(action))
    read_sensed(env, specs, return_deformed=False)
    measure(env, action, specs, options.off, reference)


def main(reference=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", action="store_true")
    parser.add_argument("--off", action="store_true")

    options = parser.parse_args()
    args, env = configure(options)
    try:
        run(args, env, options, reference)
    finally:
        env.close()


if __name__ == "__main__":
    main()
