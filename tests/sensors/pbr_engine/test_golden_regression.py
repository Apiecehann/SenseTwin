"""Exact PCM regression gates for the physical canary set.

Every canary must match ``golden_v8`` sample-for-sample. The baseline was
recorded once, after the rail slab's free-edge activation was measured against
v7, so a canary that moves afterwards is a regression rather than a recorded
movement. The debt ledger must stay empty; a listed canary fails directly and
never becomes an expected failure.
"""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from fixtures import golden_observations, make_renderer, rail_observation
from golden import (
    GOLDEN_PATH,
    assert_canary,
    load_golden,
    render_canaries,
)
from golden_ledger import DEBT

REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def rendered():
    return render_canaries(make_renderer())


@pytest.fixture(scope="module")
def expected():
    arrays, _ = load_golden(GOLDEN_PATH)
    return arrays


@pytest.mark.parametrize("name", sorted(golden_observations()))
def test_canary_waveforms_match_golden(name, rendered, expected):
    if name in DEBT:
        pytest.fail(f"unresolved canary debt: {DEBT[name]['reason']}")
    assert rendered[name].dtype == np.dtype("float32"), name
    np.testing.assert_array_equal(
        rendered[name], expected[name], err_msg=f"{name}: golden_v8 drift")


def _pytest_import_names(tree, imported):
    return {
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
        if alias.name == imported and _is_pytest_import(node)
    }


def _is_pytest_import(node):
    if isinstance(node, ast.Import):
        return any(alias.name == "pytest" for alias in node.names)
    return node.module == "pytest"


def _xfail_nodes(tree):
    pytest_names = {"pytest"} | _pytest_import_names(tree, "pytest")
    mark_names = {"mark"} | _pytest_import_names(tree, "mark")
    xfail_names = _pytest_import_names(tree, "xfail")
    for node in ast.walk(tree):
        if _is_xfail(node, pytest_names, mark_names, xfail_names):
            yield node


def _is_xfail(node, pytest_names, mark_names, xfail_names):
    if isinstance(node, ast.Attribute):
        return (node.attr == "xfail"
                and _is_pytest_mark(node.value, pytest_names, mark_names))
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id in xfail_names)


def _is_pytest_mark(node, pytest_names, mark_names):
    if isinstance(node, ast.Name):
        return node.id in pytest_names or node.id in mark_names
    return (isinstance(node, ast.Attribute) and node.attr == "mark"
            and isinstance(node.value, ast.Name)
            and node.value.id in pytest_names)


def _policy_files():
    for root in (REPO_ROOT / "sensetwin", REPO_ROOT / "tests"):
        yield from root.rglob("*.py")


def test_production_and_tests_do_not_use_pytest_xfail():
    offenders = []
    for path in _policy_files():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in _xfail_nodes(tree):
            relative = path.relative_to(REPO_ROOT).as_posix()
            offenders.append(f"{relative}:{node.lineno}")
    assert not offenders, f"pytest xfail is forbidden: {offenders}"


def test_golden_covers_every_fixture(expected):
    assert set(expected) == set(golden_observations())


def test_debt_ledger_stays_empty():
    assert DEBT == {}, f"unresolved canary debt: {sorted(DEBT)}"


def test_the_guide_canary_renders_its_three_objects():
    """The rail family's canary renders as a group, not as two banks."""
    pcm, meta = make_renderer().render_mono_48k(rail_observation())
    assert "two_bank_reason" not in meta
    assert meta["contact_plan"] == "group"
    assert np.all(np.isfinite(pcm))
    assert float(np.max(np.abs(pcm))) < 1.0


def test_render_is_deterministic():
    first = render_canaries(make_renderer())["box_center"]
    second = render_canaries(make_renderer())["box_center"]
    assert first.dtype == second.dtype == np.dtype("float32")
    np.testing.assert_array_equal(first, second)


def test_golden_path_is_repo_relative():
    assert GOLDEN_PATH.is_file()
    assert GOLDEN_PATH.parent.name == "data"


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_waveform_fails_canary(bad):
    arrays, _ = load_golden()
    arrays["cup"][0] = bad
    with pytest.raises(
            AssertionError, match="cup: waveform contains non-finite"):
        assert_canary("cup", arrays["cup"])
