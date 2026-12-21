"""Compare the progressive blade with archived A05 nylon motion."""

import json
import sys
from io import BytesIO
from pathlib import Path

import numpy as np

from sensetwin.envs.sim2real_bench.empirical_a05 import (
    RATIO, REFERENCE, nylon,
)
from sensetwin.envs.sim2real_bench.strict_recording import require
from sensetwin.sensors.audio.pbr_engine.physics.graph.instrument import (
    compile_instrument,
)
from sensetwin.sensors.audio.pbr_engine.render.string_archive import restore

from .compare_a05 import energy
from .revoice_a05 import solve


def _compatible(before, recording):
    with np.load(BytesIO(recording.payload)) as new:
        require(new["version"].item() == 3, "expected graph archive")
        data = dict(new)
    if before["version"].item() == 3:
        return data
    session, _, _ = restore(
        recording.payload, recording.digest, len(data["sample"]),
    )
    model = compile_instrument(session.graph)
    data["pick.string"] = model.pick.string
    data["string.0.bridge"] = model.strings[0].bridge
    return data


def check_inputs(before, recording):
    require(before["version"].item() in (1, 2, 3), "unknown string archive")
    new = _compatible(before, recording)
    for key in before.files:
        if key.endswith((".reference", "version")):
            continue
        np.testing.assert_array_equal(before[key], new[key], err_msg=key)


def render(source, output):
    info = json.loads((source / "diagnostic.json").read_text())
    require(info["reference"] == REFERENCE, "expected empirical A05 v2")
    with np.load(source / "diagnostic.npz") as old:
        payload = old["model"].tobytes()
    _, _, tips = restore(payload, info["digest"], info["samples"])
    with np.load(BytesIO(payload)) as data:
        preload = data["string.0.preload_n"].item()
        model = nylon(preload / RATIO, progressive=True)
        require(model.driven().preload_n == preload, "preload changed")
        recording, rows = solve(data, tips, model)
        check_inputs(data, recording)
    energy(rows)
    np.savetxt(
        output / "energy.csv", rows, delimiter=",",
        header="pick_j,shaft_j,heat_j,cumulative_radiation_j,stored_j",
    )
    recording.verify().save(output / "diagnostic.npz")


def main(source, output):
    output.mkdir(exist_ok=False)
    render(source, output)
    from .compare_flex_a05 import compare
    compare(source, output)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
