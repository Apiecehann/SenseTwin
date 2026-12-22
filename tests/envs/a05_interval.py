"""Audition a prescribed semitone adjustment on the seed 42 instrument."""

from hashlib import sha256
from pathlib import Path

import numpy as np

from sensetwin.envs.sim2real_bench import empirical_a05 as empirical
from sensetwin.envs.sim2real_bench.strict_recording import WIDTH, require
from sensetwin.envs.sim2real_bench.aud05_drive import interpolate

from .benchmark_graph_a05 import SOURCE, STRIDE, recording, restore
from .benchmark_graph_a05 import drive as episode
from .compare_a05 import SR, balance, energy

ROOT = Path("outputs/pbr_acoustic_preview/empirical")
OUTPUT = ROOT / "a05_interval"
TARGET = 443.725
DIGEST = sha256(SOURCE.read_bytes()).hexdigest()


def drive(model, angles, stride, exits):
    opening = TARGET * 2 ** (-100 / 1200)
    wire = model.driven()
    factor = (2 * wire.length_m) ** 2 * wire.kg_per_m
    gain = model.tension_n_rad
    radians = factor * (TARGET**2 - opening**2) / gain
    knots = np.arange(len(angles)) * stride
    first, last = np.interp(exits[[0, -1]], knots, angles)
    require(first > last, "expected descending source")
    delta = (angles - first) * radians / (last - first)
    nominal = np.sqrt(opening**2 + delta * gain / factor)
    require(nominal.min() >= 388 and nominal.max() <= 460, "pitch range")
    preload = empirical._compensation(model, nominal[0])
    path = np.zeros((len(delta), 3))
    nuts, _ = interpolate(path, delta, model, stride=stride)
    return nuts, dict(
        opening_preload_n=preload, shaft_travel_rad=radians,
        peak_rad_s=np.abs(np.diff(delta)).max() * SR / stride,
        tension_n_rad=gain, nut_travel_m=np.ptp(np.r_[0., nuts[:, 0]]),
        nominal_hz=np.interp(exits, knots, nominal).tolist(),
    )


def prepare():
    model, tip, _, tips, angles = episode()
    close = np.linalg.norm(tips, axis=1) < model.pick.radius_m
    edges = np.flatnonzero(np.diff(close.astype(int), prepend=0))
    pairs = edges.reshape(4, 2)
    nuts, info = drive(model, angles, STRIDE, pairs[:, 1])
    tuned = empirical.settled(info["opening_preload_n"])
    recorder = recording(tuned, tip)
    result = solve(recorder, nuts, tips)
    archive = recorder.finish(len(tips))
    return archive, result, pairs, info


def solve(session, nuts, tips):
    pressure, rows, forces = [], [], []
    for start in range(0, len(tips), WIDTH):
        span = slice(start, start + WIDTH)
        block = session.render(start, nuts[span], tips[span])
        audit = block.audit()
        require(audit.balanced, f"energy imbalance at {start}")
        pressure.append(block.pressure_pa[:, 0])
        rows.append(balance(block, audit))
        forces.append(block.tension_n)
    return np.concatenate(pressure), np.array(rows), np.array(forces)


def run():
    archive, result, pairs, info = prepare()
    wide, rows, forces = result
    replay = solve(*restore(*archive, len(wide)))
    for a, b in zip(result, replay, strict=True):
        np.testing.assert_array_equal(a, b)
    model, tip, nuts, tips, _ = episode()
    original, _, _ = solve(recording(model, tip), nuts, tips)
    info.update(energy(rows), pressure_and_energy_replay_exact=True,
                block_end_tension_n=[forces.min(), forces.max()],
                source_digest=DIGEST, target_hz=TARGET)
    from .a05_interval_mix import publish
    publish(OUTPUT, original, wide, pairs, rows, info)


if __name__ == "__main__":
    run()
