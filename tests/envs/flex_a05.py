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
from sensetwin.sensors.audio.pbr_engine.render.string_archive import restore

from .compare_a05 import energy
from .revoice_a05 import solve


def check_inputs(before, after):
    with np.load(BytesIO(after)) as new:
        old = before["version"].item()
        current = new["version"].item()
        require(old in (1, 2), "unexpected original string archive")
        require(current == 2, "expected current string archive")
        for key in before.files:
            if key.endswith(".reference") or key == "version":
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
        check_inputs(data, recording.payload)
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
