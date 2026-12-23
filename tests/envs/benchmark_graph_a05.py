"""Apply archived shaft and tip motion to the current A05 graph."""

import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from sensetwin.envs.sim2real_bench.aud05_capture import STRIDE
from sensetwin.envs.sim2real_bench.aud05_drive import interpolate
from sensetwin.envs.sim2real_bench.empirical_a05 import settled
from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.physics.string_mesh import require
from sensetwin.sensors.audio.pbr_engine.render.string_archive import (
    Shaft, restore,
)

SOURCE = Path(__file__).parent / "fixtures/seed42.npz"
FIXTURE = (
    "41477cf7d2dc33beda245651ac4fcb73c42a8afbb07e45aa9b417ee36de62ae6"
)
SINGLE = "7fda8dbcbe58f156180873ff6d098fb6935556570f432a2e6d5ef303d52aec20"
SHARED = "6c57863b53ac9fc862b97bd100c017cb494ff9a79bbb63b7232270baf707b67a"


def check_legacy(data, model, key):
    """Verify the archived conversion separately from today's gain."""
    wires = tuple(replace(w, length_m=.337) for w in model.strings)
    archived = replace(model, strings=wires,
                       tension_n_rad=data["tension_n_rad"].item())
    nuts, tips = interpolate(data["tip_m"], data["angles_rad"], archived)
    for track, name in ((tips, "tips"), (nuts, key)):
        digest = sha256(track.tobytes()).hexdigest()
        require(digest == data[name + "_sha256"], "legacy drive mismatch")


def drive(sympathetic=False):
    require(sha256(SOURCE.read_bytes()).hexdigest() == FIXTURE,
            "unexpected seed 42 fixture")
    with np.load(SOURCE) as data:
        model = settled(data["preload_n"].item(), sympathetic=sympathetic)
        require(data["sample_rate"] == SR, "wrong sample rate")
        require(data["stride"] == STRIDE, "wrong cadence")
        check_legacy(data, model, "shared" if sympathetic else "active")
        path = data["tip_m"]
        angles = data["angles_rad"]
        nuts, tips = interpolate(path, angles, model)
        require(len(tips) == 22 * SR, "expected 22 seconds")
        expected = SHARED if sympathetic else SINGLE
        require(sha256(nuts.tobytes()).hexdigest() == expected,
                "take-up mismatch")
        require(sha256(tips.tobytes()).hexdigest() == data["tips_sha256"],
                "blade mismatch")
        return model, path[0], nuts, tips, angles


def recording(model, tip):
    return model.recorder(tip, retain=True)


def render(session, nuts, tips, widths):
    frames = []
    peak = 0.
    elapsed = 0.
    while session.position < len(tips):
        start = session.position
        if len(frames) == 1 and hasattr(session, "checkpoint"):
            session = session.checkpoint()
        width = widths[len(frames) % len(widths)]
        span = slice(start, start + width)
        before = perf_counter()
        block = session.render(start, nuts[span], tips[span])
        elapsed += perf_counter() - before
        audit = block.audit()
        require(audit.balanced, f"failed energy audit at {start}: {audit}")
        peak = max(peak, abs(audit.residual_j))
        frames.append(block.pressure_pa)
    return np.vstack(frames).ravel(), elapsed, peak


def benchmark(sympathetic):
    model, start, nuts, tips, angles = drive(sympathetic)
    shaft = Shaft(model.reference, model.tension_n_rad, angles, STRIDE)
    recorder = recording(model, start)
    output, elapsed, peak = render(recorder, nuts, tips, (4800,))
    payload, digest = recorder.finish(len(tips), shaft=shaft)
    session, travel, blade = restore(
        payload, digest, len(tips),
        calibration=(model.reference, model.tension_n_rad),
    )
    replay, seconds, residual = render(session, travel, blade, (200, 1600))
    np.testing.assert_array_equal(output, replay)
    require(np.any(output), "silent episode")
    print(json.dumps(dict(
        fixture_sha256=FIXTURE, tension_n_rad=model.tension_n_rad,
        reference=model.reference, samples=len(tips), render_s=elapsed,
        blocks=len(tips) // 4800, replay_widths=[200, 1600],
        replay_s=seconds, realtime_factor=elapsed * SR / len(tips),
        peak_residual_j=max(peak, residual), exact_replay=True,
    )), flush=True)
    return output


def main():
    single = benchmark(False)
    shared = benchmark(True)
    require(np.any(single != shared), "passive bridge had no effect")
    change = float(np.max(abs(single - shared)))
    print(json.dumps(dict(peak_change_pa=change)))


if __name__ == "__main__":
    main()
