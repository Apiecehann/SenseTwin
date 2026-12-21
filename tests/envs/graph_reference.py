"""Compare independently initialized FP64 A05 grids at a common receiver.

Run python -m tests.envs.graph_reference_grid ROOT N for each subdivision
N in 1, 2, 4, 8, 16 on Windows with a fresh absolute temporary ROOT.
Then run python -m tests.envs.graph_reference ROOT. The finest grid is
a time refinement of the same spatial and constitutive model.
"""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize_scalar

from sensetwin.sensors.audio.pbr_engine.core.constants import SR


def relative(values, ref):
    return np.linalg.norm(values - ref) / np.linalg.norm(ref)


def load(root, n):
    folder = root / str(n)
    values = np.load(folder / "signal.npy")
    assert values.shape == (22 * SR, 7)
    stats = json.loads((folder / "audit.json").read_text())
    return values, stats


def releases(signal):
    # Group repeated contact within each stroke across gaps below 100 ms.
    active = np.flatnonzero(np.any(signal[:, 2:5], axis=1))
    return active[np.diff(active, append=len(signal)) > SR // 10] + 1


def totals(signal):
    return np.add.reduceat(signal[:, [1, 5]], np.r_[0, releases(signal)])[:-1]


def coefficient(wave, hz):
    t = np.arange(len(wave)) / SR
    return np.sum(wave * np.exp(-2j * np.pi * hz * t))


def peak(wave):
    # Resolve the strongest A-band peak, allowing for two nearby strings.
    power = abs(np.fft.rfft(wave, n=SR))
    hz = 400 + np.argmax(power[400:481])
    fit = minimize_scalar(
        lambda f: -abs(coefficient(wave, f)),
        bounds=(hz-1, hz+1), method="bounded",
    )
    assert fit.success
    return fit.x


def pitch(a, b, starts):
    cents, phase = [], []
    taper = np.hanning(SR // 2)
    for start in starts:
        span = slice(start, start + len(taper))
        x, y = a[span] * taper, b[span] * taper
        hz = peak(y)
        cents.append(1200 * np.log2(peak(x) / hz))
        phase.append(np.angle(coefficient(x, hz) / coefficient(y, hz)))
    return dict(peak_delta_cents=cents, phase_delta_rad=phase)


def pressure(a, b, starts):
    # Free decay in the last two seconds is very quiet.
    tail = slice(-2 * SR, None)
    return dict(
        relative_l2=relative(a, b),
        peak_error_pa=np.max(abs(a-b)),
        tail_relative_l2=relative(a[tail], b[tail]),
        tail_peak_error_pa=np.max(abs(a[tail]-b[tail])),
        **pitch(a, b, starts),
    )


def compare(case, reference):
    x, stats = case
    y, fine = reference
    release = releases(y)
    assert len(release) == 4
    b = np.asarray(stats["passive_j"])
    work = totals(x)
    return dict(
        pressure=pressure(x[:, 0], y[:, 0], release),
        exterior_speed_relative_l2=relative(x[:, 6], y[:, 6]),
        force_relative_l2=relative(x[:, 2:5], y[:, 2:5]),
        release_delta_samples=(releases(x)-release).tolist(),
        pick_work_j=work[:, 0].tolist(),
        sliding_j=work[:, 1].tolist(),
        max_abs_relative_pick_sliding=np.max(
            abs(work / totals(y) - 1), axis=0,
        ).tolist(),
        passive_energy_relative_l2=relative(b, fine["passive_j"]),
        passive_energy_peak_error_j=np.max(abs(b-fine["passive_j"])),
        passive_peak_j=np.max(b),
        radiated_j=stats["radiated_j"],
        peak_block_residual_j=stats["peak_block_residual_j"],
    )


def main(root):
    reference = load(root, 16)
    report = dict(
        episode="A05 seed42, shared bridge, 13 spans each, FP64",
        receiver_hz=SR, samples=len(reference[0]), blocks=220,
        reference_hz=16 * SR,
        release_samples=releases(reference[0]).tolist(),
        analysis="0.5 s Hann after each release at fine peak, tail 20-22 s",
        passive_energy="B including bridge strain every 100 ms",
        pick_work="signed tip work before sliding and normal loss",
        input="linear between archived drive samples, no retuning",
        receiver="mean substep exterior velocity before 48 kHz transfer",
        grids_hz={},
    )
    for n in (1, 2, 4, 8, 16):
        report["grids_hz"][SR*n] = compare(load(root, n), reference)
    path = Path(__file__).with_name("graph_reference_observations.json")
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
