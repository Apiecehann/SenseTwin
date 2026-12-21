"""Replay the seed 42 shaft and tip samples on the A05 instrument graph."""

import json
from io import BytesIO
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from sensetwin.envs.sim2real_bench.empirical_a05 import COMPENSATED, settled
from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.physics.string_mesh import require
from sensetwin.sensors.audio.pbr_engine.render.string_archive import (
    Shaft, restore,
)
from sensetwin.sensors.audio.pbr_engine.render.string_session import _State
from tests.envs.revoice_a05 import trajectory

SOURCE = Path(
    "outputs/pbr_acoustic_preview/empirical/a05_tuned/final/seed42/"
    "strict_audio.npz"
)


def drive(source):
    with np.load(source) as archive:
        payload = archive["model"].tobytes()
        digest = archive["digest"].item()
        pressure = archive["pressure_pa"].ravel()
        gain = archive["tension_n_rad"].item()
    require(len(pressure) == 22 * SR, "expected 22 seconds")
    _, nuts, tips = restore(
        payload, digest, len(pressure), calibration=(COMPENSATED, gain),
    )
    with np.load(BytesIO(payload)) as data:
        return dict(
            preload=data["string.0.preload_n"].item(),
            start=data["tip_m"], angles=data["shaft.angles_rad"],
            stride=data["shaft.stride"].item(), gain=gain,
            nuts=nuts, tips=tips, pressure=pressure,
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


def benchmark(data, sympathetic):
    model = settled(data["preload"], sympathetic=sympathetic)
    require(model.tension_n_rad == data["gain"], "changed shaft gain")
    shaft = Shaft(model.reference, model.tension_n_rad,
                  data["angles"], data["stride"])
    tips = data["tips"]
    # Interpolate in the target width, matching the shaft archive contract.
    nuts = trajectory(model, shaft)
    np.testing.assert_allclose(
        nuts[:, model.pick.string], data["nuts"][:, 0], atol=1e-18, rtol=0,
    )
    recorder = model.recorder(data["start"])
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
        peak_delta_from_v1_pa=float(np.max(abs(output - data["pressure"]))),
    )), flush=True)
    return output


def main():
    data = drive(SOURCE)
    with patch.object(_State, "_reference", side_effect=RuntimeError(
        "Build the native coupled string backend before benchmarking",
    )):
        single = benchmark(data, False)
        shared = benchmark(data, True)
    require(np.any(single != shared), "passive bridge had no effect")
    print(json.dumps(dict(peak_change_pa=float(np.max(abs(single - shared))))))


if __name__ == "__main__":
    main()
