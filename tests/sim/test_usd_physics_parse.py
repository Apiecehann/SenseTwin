"""A rigid body with many collision prims must parse without killing the process.

``UsdPhysics.LoadUsdPhysicsFromRange`` is the native call Newton's USD import
runs for every source prim while a scene is built. On the Windows usd-core wheel
before 26.5 it faulted inside the process — an access violation, heap corruption
or integer divide by zero, depending on heap layout — so a scene with a busy
rigid body (the Bench mug carries 24 hulls and 32 capsules) died while
``BenchmarkEnv`` was being constructed, with no Python traceback to catch.

A native fault cannot be asserted from inside the interpreter, so the parse runs
in a subprocess and its exit code is the assertion.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("pxr")

SHAPE_COUNT = 40
"""Collision prims under one rigid body.

40 shapes is the count the diagnosis was measured at: one parse per process
crashed 4/8, 5/8 and 6/8 times on usd-core 25.8, 25.11 and 26.3, and never on
26.5 or later. A smaller body does not reproduce the old failure, so the guard
is only as useful as this number.
"""

PARSE_COUNT = 5
"""Parses per process. The fault is heap-layout dependent, so one parse can pass
on a version that is still broken; repeating the call turns a coin flip into a
guard."""

_PARSE_SCRIPT = """
from pxr import Gf, Usd, UsdGeom, UsdPhysics

stage = Usd.Stage.CreateInMemory()
root = UsdGeom.Xform.Define(stage, "/A").GetPrim()
UsdPhysics.RigidBodyAPI.Apply(root)
for index in range({count}):
    prim = UsdGeom.Sphere.Define(stage, f"/A/c{{index}}")
    prim.CreateRadiusAttr(0.01)
    prim.AddTranslateOp().Set(Gf.Vec3d(index * 0.01, 0.0, 0.0))
    UsdPhysics.CollisionAPI.Apply(prim.GetPrim())

for _ in range({repeat}):
    result = UsdPhysics.LoadUsdPhysicsFromRange(stage, ["/A"])
raise SystemExit(0 if result else 1)
"""


def test_many_collision_prims_parse_in_a_fresh_process() -> None:
    script = textwrap.dedent(_PARSE_SCRIPT).format(
        count=SHAPE_COUNT,
        repeat=PARSE_COUNT,
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        text=True,
        capture_output=True,
        timeout=300,
        check=False,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output[-4000:]
