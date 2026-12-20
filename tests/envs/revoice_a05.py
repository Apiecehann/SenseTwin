"""Re-solve the original A05 partial-turn episode with nylon."""

import json
import sys
from io import BytesIO
from pathlib import Path

import numpy as np

from sensetwin.envs.sim2real_bench.empirical_a05 import nylon
from sensetwin.envs.sim2real_bench.strict_microphone import Stream, microphone
from sensetwin.envs.sim2real_bench.strict_recording import (
    Recording, WIDTH, require,
)
from sensetwin.sensors.audio.pbr_engine.render.string_archive import (
    Shaft, restore, shaft_rate,
)


def trajectory(model, shaft):
    rate = shaft_rate(model.strings, model.pick, shaft.tension_n_rad)
    positions = (shaft.angles_rad - shaft.angles_rad[0])[:, None] * rate
    return np.vstack([
        np.linspace(a, b, shaft.stride + 1)[1:]
        for a, b in zip(positions[:-1], positions[1:], strict=True)
    ])


def balance(block):
    steps = block.intervals
    end = block.closing
    return (
        sum(i.pick_work_j for i in steps),
        sum(i.tuning_work_j for i in steps),
        sum(i.damping_j + i.sliding_j for i in steps),
        end.radiated_j,
        end.mechanical_j + end.exterior_j + sum(end.cavity_j),
    )


def render(data, tips):
    model = nylon(data["string.0.preload_n"].item())
    return solve(data, tips, model)


def solve(data, tips, model):
    shaft = Shaft(
        model.reference, model.tension_n_rad, data["shaft.angles_rad"],
        data["shaft.stride"].item(),
    )
    nuts = trajectory(model, shaft)
    recorder = model.recorder(data["tip_m"])
    mic = microphone()
    stream = Stream(mic, 64, 16)
    pressure, features, rows, adc = [], [], [], []
    for start in range(0, len(tips), WIDTH):
        span = slice(start, start + WIDTH)
        block = recorder.render(start, nuts[span], tips[span])
        pressure.append(block.pressure_pa)
        codes, patch = stream.push(block.pressure_pa)
        adc.append(codes)
        features.append(patch)
        rows.append(balance(block))
    payload, digest = recorder.finish(len(tips), shaft=shaft)
    return Recording(
        payload, digest, model.reference, model.tension_n_rad,
        np.stack(pressure), np.stack(features),
        np.stack(adc), mic, mic.fingerprint(stream.mel.patch.shape),
    ), np.array(rows)


def main(source, output):
    output.mkdir(exist_ok=False)
    info = json.loads((source / "diagnostic.json").read_text())
    with np.load(source / "diagnostic.npz") as old:
        payload = old["model"].tobytes()
        pressure = old["pressure_pa"].ravel()
    _, _, tips = restore(payload, info["digest"], pressure.size)
    with np.load(BytesIO(payload)) as data:
        require(data["pick.node"] == 9, "unexpected pick node")
        require(data["string.0.spans"] == 13, "unexpected mesh")
        recording, rows = render(data, tips)
    np.savetxt(
        output / "energy.csv", rows, delimiter=",",
        header="pick_j,shaft_j,heat_j,cumulative_radiation_j,stored_j",
    )
    recording.verify().save(output / "diagnostic.npz")
    from tests.envs.compare_a05 import compare
    compare(output, pressure, recording, info, rows)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
