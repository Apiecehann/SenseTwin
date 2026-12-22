"""Replay the seed 42 shaft and tip samples on the A05 instrument graph."""

import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from sensetwin.envs.sim2real_bench.aud05_capture import STRIDE
from sensetwin.envs.sim2real_bench.aud05_drive import interpolate
from sensetwin.envs.sim2real_bench.empirical_a05 import settled
from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.physics.string_mesh import require
from sensetwin.sensors.audio.pbr_engine.render.response_recording import (
    Shaft, StringRecorder, restore,
)

SOURCE = Path(__file__).parent / "fixtures/seed42.npz"


def drive(sympathetic=False):
    with np.load(SOURCE) as data:
        model = settled(data["preload_n"].item(), sympathetic=sympathetic)
        require(data["sample_rate"] == SR, "wrong sample rate")
        require(data["stride"] == STRIDE, "wrong cadence")
        require(data["tension_n_rad"] == model.tension_n_rad, "wrong gain")
        path = data["tip_m"]
        angles = data["angles_rad"]
        nuts, tips = interpolate(path, angles, model)
        require(len(tips) == 22 * SR, "expected 22 seconds")
        key = "shared" if sympathetic else "active"
        for track, name in ((tips, "tips"), (nuts, key)):
            digest = sha256(track.tobytes()).hexdigest()
            require(digest == data[name + "_sha256"], "drive mismatch")
        return model, path[0], nuts, tips, angles


def recording(model, tip):
    return StringRecorder(
        model.body, model.strings, model.pick, tip,
        exterior=model.exterior, sources=model.sources,
        outward_trace=model.outward_trace, distances_m=model.distances_m,
        cavities=model.cavities, graph=model.graph,
    )


def render(session, nuts, tips, widths):
    frames = []
    peak = 0.
    elapsed = 0.
    while session.position < len(tips):
        start = session.position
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
