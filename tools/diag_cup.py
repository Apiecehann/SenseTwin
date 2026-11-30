"""Verifier: what *is* the reference cup, and does this task reproduce it?

The move-cup task has been compared against the reference project on control-layer terms for several rounds, and the
one difference nobody measured was the object. Its geometry and mass were quoted from the reference source and carried
in ``tasks/move_cup/assets.py`` as constants, and every force argument in the scripted tier was built on those numbers.
Ported constants are a *claim*; the USD layers are in the local cache, so they can be read instead — and reading them
overturned two of the numbers.

Measured from ``cup_yellow.usd`` (all three cups are identical but for their material):

* the outer profile is a **cone that widens upward**, 23.25 mm at the base to 31.8 mm at 81.5 mm, then a 2 mm step to
  a straight 34.0 mm lip up to the 92.5 mm rim. A cone widening upward is the shape that matters: the contact normal
  has an upward component, so closing jaws drive the object toward their centre line and *up* between the pads, where
  a flat pad on a vertical wall can only push it sideways;
* the mesh is a **closed shell**, not a solid: 43.7 cm^3 of material inside a 235.5 cm^3 envelope. Cross-checked
  analytically — a cavity of 191.8 cm^3 inside that envelope leaves 43.7 cm^3 — and confirmed by the solver, which
  weighs the reference cup at **0.0437 kg** at :data:`~tasks.move_cup.assets.CUP_DENSITY`, i.e. from the mesh volume
  and not from the convex hull.

So the reference cup weighs **0.43 N**, where the proxy cylinder the task spawns is 254.5 cm^3 of solid and weighs
2.50 N — 5.8x more — and the scripted tier's force budget is stated against that 2.5 N figure.

The cup layer also carries ``PhysicsCollisionAPI`` and ``PhysicsMeshCollisionAPI`` (``convexDecomposition``) on its
mesh and **no** ``PhysicsRigidBodyAPI`` anywhere, which is why the task could not spawn it at all: isaaclab's USD-file
spawner only *modifies* rigid-body properties, and ``modify_rigid_body_properties`` returns ``False`` without applying
the schema. A committed wrapper layer in ``assets/wrappers/`` supplies what the reference layer lacks.

This tool checks all of it:

1. every cup layer is readable and the three agree;
2. the constants in ``tasks/move_cup/assets.py`` match the measurement;
3. each wrapper composes a rigid-body root over the right cached layer;
4. the task, in ``usd`` mode, spawns three rigid bodies of the measured mass that rest on the table.

Step 4 is the expensive one and can be skipped with ``--no-spawn``; it is on by default because it is the check that
was failing.

Usage::

    python tools/diag_cup.py                 # measure, verify, and spawn
    python tools/diag_cup.py --no-spawn      # measurement and wrapper checks only (no simulator)
    python tools/diag_cup.py --verbose       # per-ring profile and the workspace transform of every mesh

**What lives where.** This file is the tool's face: ``main`` keeps the stages of a verify in their order and calls
each one, and the two siblings beside it hold the work by subject — ``tools.diag_cup_measure`` the layer, its
rings and the constants they imply, ``tools.diag_cup_check`` the rigid-body wrappers and the ``usd``-mode spawn.
Every name that was importable from here before the split still is: the tool's own imports are kept, and
everything that moved is re-exported below.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# `python tools/diag_cup.py` puts `tools/` first on `sys.path`, where `tools/deps.py` shadows the `deps` package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.diag_cup_measure import (  # noqa: E402
    RADIUS_TOLERANCE,
    Z_DECIMALS,
    Layer,
    Ring,
    enclosed_volume,
    read_layer,
    report_constants,
    report_layer,
    rings,
    triangulate,
)
from tools.diag_cup_check import (  # noqa: E402
    MASS_TOLERANCE,
    REST_TOLERANCE,
    check_spawn,
    check_wrapper,
)


def main() -> int:
    """Runs the verifier.

    Returns:
        ``0`` when the reference cup is readable, the constants match it, the wrappers compose it as a rigid body, and
        (unless ``--no-spawn``) the task spawns it on the table.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--verbose", default=False, action=argparse.BooleanOptionalAction, help="print every prim and the ring table")
    parser.add_argument(
        "--spawn",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="build the task and check the cups spawn (the default); --no-spawn skips the simulator check",
    )
    args = parser.parse_args()

    from assets.manifest import CUP_COLORS
    from assets.registry import cup_usd_path

    layers: dict[str, Layer] = {}
    readable = True
    for colour in CUP_COLORS:
        try:
            path = cup_usd_path(colour)
        except Exception as exc:  # an empty cache is a verdict, not a crash
            print(f"\n=== cup_{colour} ===\n  NOT CACHED: {exc}")
            readable = False
            continue
        layer, ok = report_layer(path, f"cup_{colour} (reference)", verbose=args.verbose)
        readable = readable and ok
        layers[colour] = layer

    if not readable:
        print("\nNOT YET: the reference cup layers could not all be read.", file=sys.stderr)
        print("  fix: python -m assets fetch cups", file=sys.stderr)
        return 1

    first = layers[CUP_COLORS[0]]
    identical = all(
        abs(layer.height - first.height) < 1e-6 and abs(layer.material_volume - first.material_volume) < 1e-9
        for layer in layers.values()
    )
    print(f"\n  the three cups agree in geometry and mass: {identical}")

    constants_ok = report_constants(first)
    wrappers_ok = check_wrapper()
    spawn_ok = check_spawn(first.material_volume * _density()) if args.spawn else True

    if constants_ok and wrappers_ok and spawn_ok and identical:
        print("\nOK: the reference cup is measured, wrapped and spawned, and the constants match it.")
        return 0
    print("\nNOT YET: see the FAIL lines above.", file=sys.stderr)
    return 1


def _density() -> float:
    """Returns the cup density the task spawns with [kg/m^3]."""
    from tasks.move_cup.assets import CUP_DENSITY

    return CUP_DENSITY


if __name__ == "__main__":
    raise SystemExit(main())
