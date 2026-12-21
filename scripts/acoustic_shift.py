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
from golden import GOLDEN_PATH, load_golden, playback_canary  # noqa: E402
from debt_metrics import SR, metrics  # noqa: E402


def _bounded_audio(renderer, observation):
    if observation.n_samples > 8 * SR:
        raise ValueError(
            "acoustic_shift accepts only bounded diagnostic windows; "
            "use the streaming benchmark for full episodes")
    audio = playback_canary(renderer, observation)
    return audio[0] if audio.ndim == 2 else audio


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
        pcm = _bounded_audio(renderer, obs)
        new = metrics(pcm)
        old = metrics(expected[name])
        print(f"{name:12} {old[0]:9.2e} {new[0]:9.2e} {_db(new[0], old[0])} "
              f"{old[1]:9.2e} {new[1]:9.2e} {_db(new[1], old[1])} "
              f"{old[2]:8.1f} {new[2]:8.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
