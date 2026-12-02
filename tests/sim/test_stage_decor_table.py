"""Unit tests for locating scene-table prims under replicated scopes."""

import pytest

pxr = pytest.importorskip("pxr")
from pxr import Usd, UsdGeom  # noqa: E402

from sensetwin.sim.deps.stage_decor import _find_environment_table  # noqa: E402


def _stage_with_table(path: str):
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World")
    UsdGeom.Xform.Define(stage, "/World/envs")
    UsdGeom.Xform.Define(stage, "/World/envs/env_0")
    table = UsdGeom.Cube.Define(stage, path)
    return stage, table.GetPrim()


def test_direct_table_path_is_used() -> None:
    stage, expected = _stage_with_table("/World/envs/env_0/Table")

    assert _find_environment_table(stage, 0) == expected


def test_table_is_found_below_a_replicated_wrapper() -> None:
    stage, expected = _stage_with_table(
        "/World/envs/env_0/Replicated/Table"
    )

    assert _find_environment_table(stage, 0) == expected


def test_missing_table_returns_none() -> None:
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World/envs/env_0/Scenery")

    assert _find_environment_table(stage, 0) is None
