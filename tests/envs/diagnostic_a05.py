"""Reproduce a limited-turn A05 diagnostic, outside dataset collection."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.io import wavfile

from sensetwin.envs.sim2real_bench import aud05_motion, aud05_tuning
from sensetwin.envs.sim2real_bench.aud05_sequence import sequence
from sensetwin.envs.sim2real_bench.aud05_strings import Drive
from sensetwin.envs.sim2real_bench.empirical_a05 import instrument
from sensetwin.envs.sim2real_bench.harness import run_benchmark_task
from sensetwin.envs.sim2real_bench.sim26_tasks_audio import (
    task_aud_05_bimanual_ukulele_tuning,
)
from sensetwin.envs.sim2real_bench.strict_audio import configure
from sensetwin.envs.sim2real_bench.strict_recording import require
from sensetwin.sim.backends.newton_materials import bind_materials


def grip(materials):
    button = dict(ke=3e6, kd=200, priority=2, mu=0.95, condim=4)
    bind_materials({**materials, "*/Button/Collision/grip_faces*": button})


def limited(ctx, neutral, disengage, turn, couple):
    def engage(c):
        loads = [c.pair_forces[k] for k in ("peg_left", "peg_right")]
        require(min(loads) > 0.01, "missing bilateral grip")
        c.probe_loads.append(loads)
        couple(c)

    ctx.probe_loads = []
    controller = sequence(ctx, neutral, disengage, engage, couple)
    waypoints = controller.wps
    set_grip(waypoints)
    for wp in waypoints[5:]:
        wp.right_rot = bounded
    set_turn(waypoints)
    return controller


def set_grip(waypoints):
    for wp in waypoints[:2] + waypoints[-2:]:
        wp.right_grip = 0.0095
    for wp in waypoints[2:-2]:
        wp.right_grip = 0.00525
    # Withdraw vertically before moving away from the tuner.
    waypoints[-1].right_pos = waypoints[-1].right_pos + [0, -0.014, 0]


def set_turn(waypoints):
    for wp in waypoints[5:-2]:
        wp.ori_weight = 0.24
        if wp.name.startswith("turn"):
            wp.max_steps = 50
            wp.dwell = 30


def bounded(c):
    from sensetwin.envs.sim2real_bench.servos import rot_euler

    target = np.clip(c.wrist_angle, -0.045, 0.045)
    last = getattr(c, "probe_angle", 0.0)
    c.probe_angle = float(last + np.clip(target - last, -0.008, 0.008))
    down = rot_euler(0, np.pi / 2, 0, device=c.device)
    return rot_euler(c.probe_angle, 0, 0, device=c.device) @ down


def button_ids(ctx):
    model = ctx.sim.physics_manager._solver.mj_model
    ids = [
        i for i in range(model.ngeom)
        if "/Button/Collision/grip_faces" in model.geom(i).name
    ]
    require(len(ids) == 1, "expected one button")
    return ids[0]


def depth(ctx, index):
    data = ctx.sim.physics_manager._solver.mjw_data
    count = int(data.nacon.numpy()[0])
    pairs = data.contact.geom.numpy()[:count]
    distances = data.contact.dist.numpy()[:count]
    return -float(np.min(distances[(pairs == index).any(axis=1)], initial=0))


def monitor(rows):
    advance = Drive.advance

    def capture(drive, ctx, time_s):
        if not rows:
            ctx.button_index = button_ids(ctx)
        overlap = depth(ctx, ctx.button_index)
        block = advance(drive, ctx, time_s)
        steps = block.intervals
        rows.append((
            time_s, overlap, drive.angles[-1],
            sum(i.pick_work_j for i in steps),
            sum(i.tuning_work_j for i in steps),
            sum(i.damping_j + i.sliding_j for i in steps),
            block.closing.radiated_j,
            block.closing.mechanical_j + block.closing.exterior_j
            + sum(block.closing.cavity_j),
        ))
        return block

    return capture


def run(directory, rows):
    task = configure(task_aud_05_bimanual_ukulele_tuning(), instrument)
    score = task.check_success
    contexts = []

    def assess(ctx):
        contexts.append(ctx)
        return score(ctx)

    task.check_success = assess
    with (
        patch.object(aud05_motion, "sequence", limited),
        patch.object(aud05_tuning, "bind_materials", grip),
        patch.object(Drive, "advance", monitor(rows)),
    ):
        report = run_benchmark_task(
            task, seed=42, headless=True, out_dir=directory
        )
    require(len(contexts) == 1, "missing final assessment")
    return report, contexts[0]


def summarize(rows):
    time, overlap, angle, pick, tune, heat, emitted, stored = rows.T
    residual = np.cumsum(pick + tune - heat) - emitted - stored
    require(np.isfinite(rows).all(), "nonfinite physics")
    require(overlap.max() < 0.0015, "excessive button penetration")
    require(pick.sum() > 0 and emitted[-1] > 0, "silent drive")
    require(np.abs(residual).max() < 1e-10, "energy imbalance")
    return dict(
        duration_s=time[-1], max_button_overlap_m=overlap.max(),
        shaft_range_rad=np.ptp(angle), pick_work_j=pick.sum(),
        shaft_work_j=tune.sum(), radiated_j=emitted[-1],
        max_abs_energy_residual_j=np.abs(residual).max(),
    )


def export(directory, recording, summary):
    recording.save(directory / "diagnostic.npz")
    pressure = recording.pressure.flatten()
    peak = np.max(np.abs(pressure))
    require(np.isfinite(peak) and peak > 0, "invalid pressure")
    gain = 0.8 / peak
    samples = (pressure * gain).astype(np.float32)
    path = directory / "listening.wav"
    wavfile.write(path, 48000, samples)
    rate, decoded = wavfile.read(path)
    require(rate == 48000, "wrong WAV rate")
    np.testing.assert_array_equal(decoded, samples)
    summary.update(
        reference=recording.reference, digest=recording.digest,
        wav_gain_per_pa=gain, peak_pa=peak,
        rms_pa=np.sqrt(np.mean(pressure**2)), samples=len(samples),
        pressure_and_feature_replay_exact=True,
    )
    (directory / "diagnostic.json").write_text(
        json.dumps(summary, indent=2), encoding="utf8"
    )


def main(directory):
    rows = []
    report, ctx = run(directory, rows)
    require(report["frames"] == 660, "incomplete episode")
    data = np.asarray(rows)
    summary = summarize(data)
    summary.update(
        seed=42, tuning_success=report["success"],
        diagnostic_only=True, peg_loads_n=ctx.probe_loads,
    )
    np.savetxt(
        directory / "intervals.csv", data, delimiter=",",
        header="end_s,overlap_m,shaft_rad,pick_j,shaft_j,heat_j,"
        "cumulative_radiation_j,stored_j",
    )
    recording = ctx.strict_receiver.finish(report["frames"])
    export(directory, recording, summary)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
