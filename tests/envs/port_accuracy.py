"""Run with PBR_NATIVE_LIB set and the frozen baseline directory as argv[1].

python -m tests.envs.port_accuracy FREEZE observations.json
The legacy ABI runs only in a read-only child process. The reference
normal points from tip to node at interval opening. Tangential error
is the norm of the projected impulse difference in that same frame.
"""

from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from sensetwin.sensors.audio.pbr_engine.physics.string_mesh import Mesh
from sensetwin.sensors.audio.pbr_engine.render.response_session import (
    DIAGNOSTICS,
)
from .benchmark_graph_a05 import drive, require
from .graph_reference import SR, load, pressure, relative, releases, totals
from .graph_reference_grid import passive_j


def snapshots(root):
    file = Path(__file__).with_name("port_accuracy_reference.py")
    env = os.environ.copy()
    env.pop("PBR_NATIVE_LIB", None)
    env.pop("SENSETWIN_PBR_SDT_LIBRARY", None)
    result = subprocess.check_output(
        [sys.executable, "-B", "-c", file.read_text()],
        cwd=root, env=env,
    )
    return json.loads(result.splitlines()[-1])


def inputs():
    return drive(True)[:4]


def frame(block):
    r = block.intervals.rows
    return np.c_[block.pressure_pa, r[:, -7], r[:, :3], r[:, -4], r[:, -1]]


def partitions(signal, widths, singles):
    count = len(signal)
    ends = np.cumsum(np.tile(widths, 1 + count//sum(widths)))
    active = signal[:, 2:5].any(axis=1)
    edges = np.flatnonzero(np.diff(active)) + 1
    near = (edges[:, None] + np.arange(-2, 4)).ravel()
    extra = near if singles else []
    return np.unique(np.r_[ends[ends < count], extra, count]).astype(int)


def compare_decisions(decisions, stats):
    if decisions is not None:
        cols = [0, 1, 2, *range(5, len(DIAGNOSTICS))]
        np.testing.assert_array_equal(decisions[:, cols], stats[:, cols])


def replay(session, data, expected, stats, ends):
    _, _, nuts, tips = data
    rng = np.random.default_rng(42)
    for stop in ends:
        if rng.random() < .05:
            session = session.checkpoint()
        start = session.position
        span = slice(start, stop)
        part = session.render(start, nuts[span], tips[span])
        require(part.audit().balanced, f"replay audit at {start}")
        np.testing.assert_array_equal(frame(part), expected[span])
        compare_decisions(part.intervals.diagnostics, stats[span])
    return session


def terminal(session):
    state = session._response
    return np.r_[state.model.whole, state.model.state, state.pending]


def configure(session, policy, debug=False):
    if policy == "B":
        return session.enable_response("B", diagnostics=debug)
    if debug:
        return session.enable_response(diagnostics=True)
    return session


def check(data, policy, signal, stats, end):
    model, tip, _, _ = data
    counts = []
    for sizes, debug in (((200, 1600), False), ((1499, 227), True)):
        initial = configure(model.recorder(tip), policy, debug)
        stops = partitions(signal, sizes, debug)
        result = replay(initial, data, signal, stats, stops)
        np.testing.assert_array_equal(terminal(result), terminal(end))
        counts.append(len(stops))
    return counts


def diagnostic_run(data, policy, signal, end):
    model, tip, nuts, tips = data
    session = configure(model.recorder(tip), policy, True)
    stats = []
    for i in range(0, len(tips), 4800):
        span = slice(i, i+4800)
        block = session.render(i, nuts[span], tips[span])
        require(block.audit().balanced, f"diagnostic audit at {i}")
        np.testing.assert_array_equal(frame(block), signal[span])
        stats.append(block.intervals.diagnostics)
    np.testing.assert_array_equal(terminal(session), terminal(end))
    return np.vstack(stats)


def trajectory(data, policy):
    model, tip, nuts, tips = data
    body = replace(model.body, omega=np.zeros_like(model.body.omega))
    mesh = Mesh(body, model.strings[1:])
    session = configure(model.recorder(tip), policy)
    frames, energy, residual = [], [], []
    for i in range(0, len(tips), 4800):
        span = slice(i, i+4800)
        block = session.render(i, nuts[span], tips[span])
        audit = block.audit()
        require(audit.balanced, f"audit at {i}")
        energy.append(passive_j(mesh, session._state.bridge))
        residual.append(abs(audit.residual_j))
        frames.append(frame(block))
        require(block.intervals.diagnostics is None, "unexpected diagnostics")
    signal = np.vstack(frames)
    audit = dict(blocks=len(frames), peak_residual_j=max(residual))
    stats = diagnostic_run(data, policy, signal, session)
    audit["exact_replay_blocks"] = check(data, policy, signal, stats, session)
    return signal, stats, np.array(energy), audit


def local(data, policy, entry):
    model, tip, nuts, tips = data
    session = model.recorder(tip)
    session._state.publish(np.asarray(entry["terminal"]))
    # Materialize the fine opening before compiling the response.
    _ = session._state.bridge
    configure(session, policy)
    i = entry["index"]
    block = session.render(0, nuts[i:i+49], tips[i:i+49])
    require(block.audit().balanced, f"local audit at {i}")
    return frame(block)


def errors(diff, normal):
    impulse = diff[:, 2:5].sum(axis=0) / SR
    axial = impulse @ normal
    return [
        abs(axial), np.linalg.norm(impulse - axial*normal),
        abs(diff[:, 1].sum()),
    ]


def event(data, policy, entry, signal, fine):
    i = entry["index"]
    axis = np.asarray(entry["normal"])
    span = slice(i, i+49)
    fresh = local(data, policy, entry)
    result = dict(index=i)
    for label, values in (("track", signal[span]), ("local", fresh)):
        diff = values - fine[span]
        result[label] = dict(first=errors(diff[:1], axis),
                             following_ms=errors(diff[1:], axis))
    return result


def recovery(stats):
    flags = stats[:, 2] - stats[:, 11]
    edges = np.diff(flags, prepend=0, append=0)
    starts = np.flatnonzero(edges == 1)
    runs = np.flatnonzero(edges == -1) - starts
    np.testing.assert_array_equal(flags, stats[:, 12:].sum(axis=1))
    reasons = dict(zip(DIAGNOSTICS[12:], stats[:, 12:].sum(axis=0)))
    return dict(
        fallback_reasons=reasons,
        longest_fallback_run=int(runs.max(initial=0)),
        fallback_runs=list(zip(starts, runs)),
        forced=int(stats[:, 11].sum()),
    )


def diagnostics(stats):
    steps, ports, fallback, ns = stats.T[:4]
    elapsed, entry, refined, crossing = stats.T[4:8]
    trials, reduced, retry, forced = stats.T[8:12]
    attempts = int(np.count_nonzero(ports))
    hits = np.flatnonzero(fallback-forced)
    contact = (refined + entry) > 0
    return dict(
        **recovery(stats),
        entries=np.flatnonzero(entry).tolist(), refined=int(refined.sum()),
        entry_retries=np.flatnonzero(retry).tolist(),
        planned_subdivisions=int((refined-retry).sum()),
        interval_trials=int(trials.sum()),
        full_solver_trials=int((trials-reduced).sum()),
        reduced_trials=int(reduced.sum()),
        mechanical_substeps=int(steps.sum()),
        harmonic_propagations=int(2*steps.sum()),
        refresh_retries_histogram=np.bincount(
            reduced[ports > 0].astype(int)-1,
        ).tolist(),
        crossings=int(crossing.sum()), fallback=len(hits),
        port_samples=attempts,
        fallback_rate=len(hits)/attempts if attempts else None,
        fallback_at_contact=int(contact[hits].sum()),
        fallback_samples=hits[:20].tolist(),
        fallback_time_fraction=ns[hits].sum()/elapsed.sum(),
        fallback_total_ns=int(ns[hits].sum()),
        sample_ns_p50_95_99_max=np.percentile(
            elapsed, [50, 95, 99, 100],
        ).tolist(),
        contact_ns_total=int(elapsed[contact].sum()),
        force_steps=int(steps.sum()), port_iterations=int(ports.sum()),
        step_percentiles_50_95_99_100=np.percentile(
            steps, [50, 95, 99, 100],
        ).tolist(),
    )


def passed(result):
    sound = result["pressure"]
    return all((
        result["audit"]["blocks"] == 220,
        sound["relative_l2"] <= .001,
        max(map(abs, sound["phase_delta_rad"])) <= .001,
        result["release_delta_samples"] == [0]*4,
        max(result["work_relative_errors"]) <= .00001,
    ))


def compare(data, policy, entries, fine, audit):
    signal, stats, energy, checks = trajectory(data, policy)
    starts = releases(fine)
    work = totals(signal)[:, 0] / totals(fine)[:, 0]
    result = dict(
        audit=checks, diagnostics=diagnostics(stats),
        pressure=pressure(signal[:, 0], fine[:, 0], starts),
        release_delta_samples=(releases(signal)-starts).tolist(),
        work_relative_errors=abs(work-1).tolist(),
        passive_peak_j=energy.max(),
        passive_relative_l2=relative(energy, audit["passive_j"]),
        passive_peak_error_j=np.max(abs(energy-audit["passive_j"])),
        events=[event(data, policy, e, signal, fine) for e in entries],
    )
    result["passed"] = passed(result)
    return result


def report(root, entries):
    fine, audit = load(root / "fg-check-2814/grid", 16)
    data = inputs()
    require(len(entries) == len(releases(fine)) == 4, "wrong stroke count")
    return dict(
        episode="seed42 FP64 22 s, 48 kHz receiver, 768 kHz reference",
        release_samples=releases(fine).tolist(),
        event_errors=["absolute normal Ns", "tangent vector norm Ns",
                      "absolute pick work J"],
        exact_replay_blocks=["200/1600 diagnostics off",
                             "1499/227 plus contact edges diagnostics on"],
        diagnostics="Recovery runs are [start sample, length]. Refresh "
                    "histograms index retries per port attempt. Recovery "
                    "excludes first-entry retries and forced solves.",
        local="same fine opening state, first interval then next 48",
        dll_sha256=sha256(Path(os.environ["PBR_NATIVE_LIB"])
                          .read_bytes()).hexdigest(),
        A=compare(data, "A", entries, fine, audit),
        B=compare(data, "B", entries, fine, audit),
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    result = report(root, snapshots(root))
    output = json.dumps(result, indent=2, allow_nan=False,
                        default=np.generic.item)
    Path(sys.argv[2]).write_text(output+"\n")
