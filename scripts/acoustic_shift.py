#!/usr/bin/env python3
"""Report how the current render differs from the stored golden baseline.

A physics change is decided from measured movement, not from a failing test.
This readout prints each canary's peak, RMS and spectral centroid before and
after, so a re-record is an explicit decision and the movement ledger for
``regression.md`` comes from one command.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT, ROOT / "tests" / "sensors" / "pbr_engine"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from fixtures import golden_observations, make_renderer  # noqa: E402
from golden import GOLDEN_PATH, load_golden  # noqa: E402

SR = 48000


def _metrics(pcm) -> tuple[float, float, float]:
    y = np.asarray(pcm, dtype=float)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    rms = float(np.sqrt(np.mean(y ** 2))) if y.size else 0.0
    power = np.abs(np.fft.rfft(y)) ** 2
    frequency = np.fft.rfftfreq(len(y), 1 / SR)
    centroid = float(np.average(frequency, weights=power)) if power.sum() else 0.0
    return peak, rms, centroid


def _db(new: float, old: float) -> str:
    if old <= 0.0 or new <= 0.0:
        return "     -"
    return f"{20 * np.log10(new / old):6.2f}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=GOLDEN_PATH)
    args = parser.parse_args(argv)
    expected, meta = load_golden(args.path)
    renderer = make_renderer()
    print(f"baseline {args.path.name} version {meta.get('golden_version')}")
    header = (f"{'canary':12} {'old peak':>9} {'new peak':>9} {'dB':>6} "
              f"{'old rms':>9} {'new rms':>9} {'dB':>6} "
              f"{'old ctr':>8} {'new ctr':>8}")
    print(header)
    for name, obs in golden_observations().items():
        pcm = renderer.render_mono_48k(obs)[0]
        new = _metrics(pcm)
        old = _metrics(expected[name])
        print(f"{name:12} {old[0]:9.2e} {new[0]:9.2e} {_db(new[0], old[0])} "
              f"{old[1]:9.2e} {new[1]:9.2e} {_db(new[1], old[1])} "
              f"{old[2]:8.1f} {new[2]:8.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
