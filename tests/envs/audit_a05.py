"""Run an unmodified A05 episode and save synchronized validation data."""

import json
import sys
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.io import wavfile

from sensetwin.envs.sim2real_bench.aud05_sensing import endpoint, node_frame
from sensetwin.envs.sim2real_bench.empirical_a05 import instrument
from sensetwin.envs.sim2real_bench.harness import run_benchmark_task
from sensetwin.envs.sim2real_bench.sim26_tasks_audio import (
    task_aud_05_bimanual_ukulele_tuning,
)
from sensetwin.envs.sim2real_bench.strict_audio import Receiver, configure
from sensetwin.envs.sim2real_bench.strict_recording import WIDTH, require

from .compare_a05 import SR, balance, energy
from .compare_flex_a05 import windows
from .pitch_a05 import fundamental

GAIN = 489.4260271758118


def read(value):
    return value.torch[0].detach().cpu().numpy().copy()


def entities(ctx):
    return dict(
        left=ctx.servo.left.robot, right=ctx.servo.right.robot,
        ukulele=ctx.scene["ukulele"],
    )


def pose(ctx, tip, angle, time):
    result = dict(
        time_s=time, tip_m=tip, shaft_rad=angle,
        pick=read(ctx.scene["plectrum"].data.root_link_pose_w),
    )
    for key, entity in entities(ctx).items():
        result[key] = read(entity.data.body_link_pose_w)
        result[key + "_q"] = read(entity.data.joint_pos)
    return result


def contacts(solver, names):
    data = solver.mjw_data
    count = int(data.nacon.numpy()[0])
    pairs = data.contact.geom.numpy()[:count]
    gaps = data.contact.dist.numpy()[:count]
    require(np.isfinite(gaps).all(), "nonfinite gap")
    for pair, gap in zip(pairs[gaps < 0], gaps[gaps < 0]):
        yield tuple(names[index] for index in pair), float(-gap)


def loads(ctx, tool):
    return [
        ctx.pair_monitors[tool + "_" + jaw].read().item()
        for jaw in ("left", "right")
    ]


def pick_summary(forces):
    return dict(
        bilateral_steps=int((forces.min(axis=1) > 0.01).sum()),
        total_steps=len(forces),
        minimum_loads_n=forces.min(axis=0).tolist(),
        peak_loads_n=forces.max(axis=0).tolist(),
    )


def grip_summary(forces, clutch):
    loaded = np.min(forces, axis=1) > 0.01
    lost = clutch & ~loaded
    edges = np.diff(lost.astype(int), prepend=0, append=0)
    spans = np.flatnonzero(edges < 0) - np.flatnonzero(edges > 0)
    return dict(
        clutched_steps=int(clutch.sum()),
        bilateral_steps=int((clutch & loaded).sum()),
        loss_steps=int(lost.sum()),
        longest_loss_s=float(spans.max(initial=0) / 240),
        peak_pad_loads_n=forces.max(axis=0).tolist(),
    )


def turns(trace):
    q = trace["shaft_rad"]
    edges = np.diff(trace["clutch"].astype(int), prepend=0, append=0)
    starts = np.flatnonzero(edges > 0)
    stops = np.flatnonzero(edges < 0)
    after = np.append(starts[1:], len(q) - 1)
    for a, b, c in zip(starts, stops, after):
        delta = q[b] - q[a]
        drift = np.sign(delta) * (q[b:c + 1] - q[b])
        released = trace["pad_n"][b:c].max(axis=1) <= 0.01
        yield dict(
            start_s=a / 240, stop_s=b / 240,
            travel_deg=np.degrees(delta),
            min_pad_n=float(trace["pad_n"][a:b].min()),
            released_s=released.sum() / 240,
            peak_backslip_deg=np.degrees(-drift.min()),
            net_drift_deg=np.degrees(q[c] - q[b]),
        )


class Trace:
    def __init__(self):
        self.metadata = {}
        self.columns = defaultdict(list)
        self.depths = defaultdict(float)

    def start(self, ctx):
        self.ctx = ctx
        brake = ctx.on_contact_substep

        def before_brake(c, time):
            self.append(clutch=c.clutched, parked=c.gear_parked)
            brake(c, time)
            self.sample_step(c, frame, time)

        ctx.on_contact_substep = before_brake
        self.solver = ctx.sim.physics_manager._solver
        model = self.solver.mj_model
        self.names = [model.geom(i).name for i in range(model.ngeom)]
        for key, entity in entities(ctx).items():
            self.metadata[key + "_links"] = entity.body_names
            self.metadata[key + "_joints"] = entity.joint_names
        self.metadata["shaft_zero"] = getattr(ctx, "shaft_zero", 0.0)
        calibration = instrument(ctx)
        frame = node_frame(calibration.pick.node / calibration.driven().spans)
        self.append(**pose(ctx, *endpoint(ctx, frame), 0))
        return calibration

    def append(self, **items):
        for name, item in items.items():
            self.columns[name].append(item)

    def sample_step(self, ctx, frame, time):
        self.append(**pose(ctx, *endpoint(ctx, frame), time))
        self.append(
            pad_n=loads(ctx, "peg"), pick_pad_n=loads(ctx, "pick"),
            phase=ctx.phase,
        )
        for pair, depth in contacts(self.solver, self.names):
            self.depths[pair] = max(self.depths[pair], depth)

    def monitor(self):
        append = Receiver.append

        def capture(receiver, block):
            require(len(block.intervals) == WIDTH, "incomplete frame")
            append(receiver, block)
            report = block.audit()
            self.append(
                energy_j=balance(block, report),
                opening_j=(block.opening.radiated_j, report.opening_j),
                residual_j=report.residual_j, balanced=report.balanced,
            )

        return capture

    def save(self, path, frames):
        trace = {k: np.asarray(v) for k, v in self.columns.items()}
        require(len(trace["energy_j"]) == frames, "missing frame energy")
        np.savez(path, **self.metadata, **trace)
        np.testing.assert_allclose(
            trace["time_s"], np.arange(8 * frames + 1) / 240, atol=1e-9,
            rtol=0,
        )
        overlaps = {
            " | ".join(pair): depth
            for pair, depth in self.depths.items()
        }
        return dict(
            shaft_zero_rad=float(self.metadata["shaft_zero"]),
            settled_shaft_rad=float(trace["shaft_rad"][0]),
            pair_overlap_m=overlaps, turns=list(turns(trace)),
            pick_grip=pick_summary(trace["pick_pad_n"]),
            **nonpad(overlaps),
            max_button_overlap_m=maximum(overlaps, "/Button/"),
            max_instrument_overlap_m=maximum(
                overlaps, "/SingleStringUkulele/"
            ),
            max_adjacent_hand_overlap_m=maximum(
                overlaps, "button_col_", "/Robot"
            ),
            max_body_arm_overlap_m=maximum(
                overlaps, "/Soundbox/", "/Robot"
            ),
            **grip_summary(trace["pad_n"], trace["clutch"]),
            frames_balanced=bool(trace["balanced"].all()),
            continuous=bool(np.array_equal(
                trace["opening_j"][1:], trace["energy_j"][:-1, 3:],
            )),
            **energy(trace["energy_j"], initial=trace["opening_j"][0]),
        )


def nonpad(overlaps):
    others = {
        k: v for k, v in overlaps.items() if "finger_grip_pad" not in k
    }
    return dict(
        max_pick_overlap_m=maximum(overlaps, "/SoftGripPick/"),
        max_pick_nonpad_m=maximum(others, "/SoftGripPick/", "/Robot"),
        max_button_nonpad_m=maximum(others, "/Button/", "/Robot"),
    )


def maximum(overlaps, *parts):
    return max(
        (d for pair, d in overlaps.items() if matches(pair, parts)),
        default=0.0,
    )


def matches(pair, parts):
    return all(part in pair for part in parts)


def measure(signal, pair, target):
    release = (int(pair[1]) + 77) / SR
    hz = fundamental(signal, SR, release)
    return dict(
        release_s=release, hz=hz,
        cents=1200 * np.log2(hz / target),
    )


def audio(path, recording, target):
    pressure = recording.pressure.ravel()
    peak = np.abs(pressure).max()
    require(np.isfinite(peak) and peak > 0, "invalid pressure")
    gain = GAIN if GAIN * peak < 0.999 else 0.8 / peak
    samples = (pressure * gain).astype(np.float32)
    wavfile.write(path, SR, samples)
    rate, signal = wavfile.read(path)
    require(rate == SR, "unexpected sample rate")
    np.testing.assert_array_equal(signal, samples)
    pairs = windows(recording.payload)
    return dict(
        digest=recording.digest, reference=recording.reference,
        samples=len(samples), peak_pa=float(peak),
        wav_gain_per_pa=float(gain), strict_audio_verified=True,
        target_hz=target,
        strokes=[measure(signal, pair, target) for pair in pairs],
    )


def alignment(path, payload):
    with np.load(path) as poses, np.load(BytesIO(payload)) as data:
        np.testing.assert_array_equal(
            poses["shaft_rad"], data["shaft.angles_rad"]
        )
        np.testing.assert_array_equal(
            poses["tip_m"][1:], data["tips_m"][199::200]
        )
        keys = ("left", "right", "ukulele", "pick", "pad_n", "pick_pad_n")
        for key in keys:
            require(np.isfinite(poses[key]).all(), "invalid " + key)


def run(directory, seed):
    directory.mkdir(parents=True, exist_ok=False)
    trace = Trace()
    task = configure(
        task_aud_05_bimanual_ukulele_tuning(), trace.start, verify=True,
    )
    with patch.object(Receiver, "append", trace.monitor()):
        report = run_benchmark_task(
            task, seed=seed, headless=True, out_dir=directory
        )
    frames = report["frames"]
    summary = trace.save(directory / "poses.npz", frames)
    receiver = trace.ctx.strict_receiver
    recording = receiver.recording or receiver.finish(frames)
    alignment(directory / "poses.npz", recording.payload)
    if not report["success"]:
        recording.save(directory / "diagnostic.npz")
    summary.update(
        seed=seed, success=report["success"], metrics=report["metrics"],
        **audio(directory / "listening.wav", recording, trace.ctx.target_hz),
    )
    (directory / "validation.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf8"
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]))
