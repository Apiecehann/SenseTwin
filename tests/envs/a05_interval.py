"""Audition a prescribed semitone adjustment on the seed 42 instrument."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np

from sensetwin.envs.sim2real_bench import empirical_a05 as empirical
from sensetwin.envs.sim2real_bench.strict_recording import WIDTH, require
from sensetwin.sensors.audio.pbr_engine.render.string_archive import restore

from .compare_a05 import SR, energy
from .compare_flex_a05 import windows
from .revoice_a05 import balance

ROOT = Path("outputs/pbr_acoustic_preview/empirical")
SOURCE = ROOT / "a05_tuned/final/seed42/strict_audio.npz"
OUTPUT = ROOT / "a05_interval"
TARGET = 443.725
DIGEST = (
    "a3b09bf53e7dce0d57349a0f32b11eed"
    "02e63c1475cc2229c4ae9cfb2b79d58e"
)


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
    nut = (delta - delta[0]) * gain * wire.length_m / wire.axial_rigidity_n
    samples = np.arange(1, knots[-1] + 1)
    return np.interp(samples, knots, nut)[:, None], dict(
        opening_preload_n=preload, shaft_travel_rad=radians,
        peak_rad_s=np.abs(np.diff(delta)).max() * SR / stride,
        tension_n_rad=gain, nut_travel_m=np.ptp(nut),
        nominal_hz=np.interp(exits, knots, nominal).tolist(),
    )


def prepare():
    with np.load(SOURCE) as archive:
        payload = archive["model"].tobytes()
        original = archive["pressure_pa"].ravel()
    require(sha256(payload).hexdigest() == DIGEST, "wrong source")
    pairs = windows(payload)
    with np.load(BytesIO(payload)) as archive:
        data = dict(archive)
    model = empirical.nylon(
        data["string.0.preload_n"] / empirical.RATIO, progressive=True
    )
    require(data.pop("shaft.reference") == empirical.COMPENSATED, "v4")
    gain = data.pop("shaft.tension_n_rad")
    require(gain == model.tension_n_rad, "shaft sensitivity changed")
    angles = data.pop("shaft.angles_rad")
    stride = data.pop("shaft.stride").item()
    nuts, info = drive(model, angles, stride, pairs[:, 1])
    data["takeup_m"] = nuts
    data["string.0.preload_n"] = info["opening_preload_n"]
    stream = BytesIO()
    np.savez(stream, **data)
    return stream.getvalue(), original, pairs, info


def solve(payload, count):
    digest = sha256(payload).hexdigest()
    session, nuts, tips = restore(payload, digest, count)
    pressure, rows, forces = [], [], []
    for start in range(0, count, WIDTH):
        span = slice(start, start + WIDTH)
        block = session.render(start, nuts[span], tips[span])
        pressure.append(block.pressure_pa[:, 0])
        rows.append(balance(block))
        forces.append(block.tension_n)
    return np.concatenate(pressure), np.array(rows), np.array(forces)


def run():
    payload, original, pairs, info = prepare()
    with ProcessPoolExecutor(max_workers=2) as pool:
        tasks = [pool.submit(solve, payload, len(original)) for _ in range(2)]
        wide, rows, forces = tasks[0].result()
        replay = tasks[1].result()
    for a, b in zip((wide, rows, forces), replay, strict=True):
        np.testing.assert_array_equal(a, b)
    info.update(energy(rows), pressure_and_energy_replay_exact=True,
                block_end_tension_n=[forces.min(), forces.max()],
                source_digest=DIGEST, target_hz=TARGET)
    from .a05_interval_mix import publish
    publish(OUTPUT, original, wide, pairs, rows, info)


if __name__ == "__main__":
    run()
