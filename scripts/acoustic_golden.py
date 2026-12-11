#!/usr/bin/env python3
"""Create or check the acoustic canary PCM baseline.

Run this with the pinned acoustic environment:
    python scripts/acoustic_golden.py --update
    python scripts/acoustic_golden.py --check
    python scripts/acoustic_golden.py --check-known

``--check-known`` accepts recorded debt plus approved movement records and
nothing else; it never writes a baseline. The current baseline is v9,
corrected in place for the H3 live-wrapper radiation repair; v8 remains the
immediate movement reference. ``--update`` records the reviewed stage
baseline and retains the previous golden file. Failure output labels the
metadata commit as the original recorded commit; later in-place replacements
are documented in regression.md.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT, ROOT / "tests" / "sensors" / "pbr_engine"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from fixtures import make_renderer  # noqa: E402
from debt_metrics import assert_entry  # noqa: E402
from golden import (  # noqa: E402
    GOLDEN_PATH,
    compare,
    load_golden,
    render_canaries,
    save_golden,
)
from golden_ledger import DEBT  # noqa: E402
from stage3_movement import MOVED, assert_record  # noqa: E402


def _known_entry(name: str, actual, expected) -> bool:
    """Whether a moved canary has an approved measurement record."""
    if name in DEBT:
        assert_entry(name, actual, expected)
        return True
    if name in MOVED:
        assert_record(name, actual, expected)
        return True
    return False


def _check_one(name: str, actual, expected) -> bool:
    """Whether one canary matches or has an approved movement record."""
    try:
        compare({name: actual}, {name: expected})
    except AssertionError:
        if not _known_entry(name, actual, expected):
            raise AssertionError(f"{name} moved without a recorded reason")
        return True
    return False


def _check_known(actual, expected, meta) -> int:
    """Accept only the deviations the movement records approve."""
    known = [name for name in sorted(expected)
             if _check_one(name, actual[name], expected[name])]
    print(
        f"[GOLDEN KNOWN] {len(expected) - len(known)} unchanged, "
        f"{len(known)} recorded movements: {', '.join(known) or 'none'}"
    )
    return 0


def _report_known(actual, expected, meta) -> int:
    """Report a known-movement mismatch without a traceback."""
    try:
        return _check_known(actual, expected, meta)
    except AssertionError as exc:
        print(f"[GOLDEN KNOWN MISMATCH] {exc}", file=sys.stderr)
        return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--update", action="store_true")
    action.add_argument("--check", action="store_true")
    action.add_argument("--check-known", action="store_true")
    parser.add_argument("--path", type=Path, default=GOLDEN_PATH)
    args = parser.parse_args(argv)

    renderer = make_renderer()
    actual = render_canaries(renderer)
    if args.update:
        path = save_golden(actual, args.path)
        print(f"[GOLDEN] wrote {path} with {len(actual)} canaries")
        return 0

    expected, meta = load_golden(args.path)
    if args.check_known:
        return _report_known(actual, expected, meta)
    try:
        worst = compare(actual, expected)
    except AssertionError as exc:
        print(f"[GOLDEN FAIL] {exc}", file=sys.stderr)
        print(
            "golden versions: "
            f"numpy={meta.get('numpy_version')} "
            f"scipy={meta.get('scipy_version')} "
            f"recorded_commit={meta.get('git_commit')}",
            file=sys.stderr,
        )
        return 1
    peak = max(worst.values()) if worst else 0.0
    print(f"[GOLDEN PASS] {len(worst)} canaries, max_abs_diff={peak:.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
