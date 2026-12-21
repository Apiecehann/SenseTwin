"""Run each A05 time grid in a fresh process with a disposable native DLL."""

from dataclasses import replace
import json
from pathlib import Path
from shutil import copytree
from subprocess import run
import sys
from unittest.mock import patch

import numpy as np

from sensetwin.sensors.audio.pbr_engine.physics.mechanical_audit import (
    MechanicalAudit,
)
from sensetwin.sensors.audio.pbr_engine.render import native_string as ns
from sensetwin.sensors.audio.pbr_engine.physics.string_mesh import Mesh
from .benchmark_graph_a05 import (
    SOURCE, SR, Shaft, drive, require, settled, trajectory,
)


def build(root, rate):
    source = root / "native"
    output = root / "build"
    copytree(Path(ns.__file__).parents[1] / "native", source)
    for name in ("string_pick.hpp", "string_layout.hpp"):
        path = source / name
        code = path.read_text()
        require("48000" in code, "check native time step")
        path.write_text(code.replace("48000", str(rate)))
    run(["cmake", "-S", source, "-B", output, "-DPBR_ENABLE_TBB=OFF"],
        check=True)
    run(["cmake", "--build", output, "--config", "Release",
         "--target", "pbr_principled", "--parallel", "3"], check=True)
    return output / "Release/pbr_principled.dll"


def inputs():
    data = drive(SOURCE)
    model = settled(data["preload"], sympathetic=True)
    require(data["gain"] == model.tension_n_rad, "unexpected gain")
    shaft = Shaft(model.reference, data["gain"],
                  data["angles"], data["stride"])
    nuts = trajectory(model, shaft)
    np.testing.assert_allclose(nuts[:, :1], data["nuts"], atol=1e-18, rtol=0)
    state = model.recorder(data["start"], retain=False)._state
    start = np.r_[0., 0., data["start"]]
    empty = replace(model.body, omega=np.zeros_like(model.body.omega))
    passive = Mesh(empty, model.strings[1:])
    points = np.vstack((start, np.c_[nuts, data["tips"]]))
    return state, points, passive


def passive_j(mesh, bridge):
    """Isolate B including bridge strain, excluding body modal energy."""
    m = mesh.modes
    width = mesh.ndof - m
    q = np.r_[bridge.q[:m], bridge.q[-2-width:-2], bridge.q[-1]]
    v = np.r_[np.zeros(m), bridge.v[-width:]]
    return mesh.stored_j(q, v)


def interpolate(points, count):
    values = np.linspace(points[:-1], points[1:], count + 1, axis=1)
    return values[:, 1:].reshape(-1, 5)


def audit(before, after, rows):
    contact, tuning, loss, slip = rows[:, -7:-3].T
    result = MechanicalAudit(
        before.stored_j, after.stored_j, contact.sum(), tuning.sum(),
        loss.sum() + slip.sum(), after.radiated_j - before.radiated_j,
        np.min(rows[:, -5:-3]) >= 0,
    )
    require(result.balanced, str(result))
    return abs(result.residual_j)


def block(batch, state, points, count):
    values = interpolate(points, count)
    before = state.balance()
    job, terminal, rows = ns._job(state.bridge, values[:, :2], values[:, 2:])
    batch.run([job])
    ns._commit(state.bridge, terminal)
    residual = audit(before, state.balance(), rows)
    speeds = rows[:, -1].reshape(-1, count).mean(axis=1)
    pressure = ns._pressure(state.field, speeds).ravel()
    forces = rows[:, :3].reshape(-1, count, 3).mean(axis=1)
    work = rows[:, -7].reshape(-1, count).sum(axis=1)
    slip = rows[:, -4].reshape(-1, count).sum(axis=1)
    return np.c_[pressure, work, forces, slip, speeds], residual


def render(count, dll):
    state, points, passive = inputs()
    energy = []
    batch = ns._library(str(dll))
    frames = []
    peak = 0.
    for i in range(0, len(points) - 1, 4800):
        frame, error = block(batch, state, points[i:i+4801], count)
        frames.append(frame)
        energy.append(passive_j(passive, state.bridge))
        peak = max(peak, error)
    return np.vstack(frames), dict(
        peak_block_residual_j=peak, passive_j=energy,
        radiated_j=state.balance().radiated_j,
    )


def main(root, count):
    rate = SR * count
    folder = root / str(count)
    dll = build(folder, rate)
    with patch.multiple(ns, SR=rate, DT=1/rate):
        signal, stats = render(count, dll)
    np.save(folder / "signal.npy", signal)
    (folder / "audit.json").write_text(json.dumps(stats))


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]))
