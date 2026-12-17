"""Source-level guards for scene independence and native contracts."""
from __future__ import annotations

import ast
import re

from fixtures import ENGINE_DIR, MECHANISMS


_SCENE_IDENTIFIER = re.compile(r"\bP[1-7][_/][0-9]{2}\b")
_VARIANTS = {"A", "B", "C", "D"}
_BRANCH_NODES = (ast.If, ast.IfExp, ast.While, ast.Assert, ast.comprehension)


def _variant_values(node):
    return {
        child.value
        for child in ast.walk(node)
        if isinstance(child, ast.Constant)
        and isinstance(child.value, str)
        and child.value in _VARIANTS
    }


def _assert_no_variant_branches(tree, path):
    for node in ast.walk(tree):
        if isinstance(node, _BRANCH_NODES):
            tests = (node.ifs if isinstance(node, ast.comprehension)
                     else [node.test])
            for test in tests:
                assert not _variant_values(test), path
        if isinstance(node, ast.MatchValue):
            assert not _variant_values(node), path


def _constant_keys(tree):
    for node in ast.walk(tree):
        key = None
        if isinstance(node, ast.Subscript):
            key = node.slice
        elif (isinstance(node, ast.Call)
              and getattr(node.func, "attr", "") == "get" and node.args):
            key = node.args[0]
        if isinstance(key, ast.Constant):
            yield key.value


def _assert_no_case_identifier_checks(tree, path):
    for key in _constant_keys(tree):
        assert "prompt" not in str(key).lower(), path
    for node in ast.walk(tree):
        compares_variant = (
            isinstance(node, ast.Compare)
            and "variant" in ast.unparse(node).lower()
        )
        if compares_variant:
            assert not _variant_values(node), path


def test_engine_source_has_no_scene_identity_branches():
    for path in ENGINE_DIR.rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        assert not _SCENE_IDENTIFIER.search(source), path
        tree = ast.parse(source)
        _assert_no_variant_branches(tree, path)
        _assert_no_case_identifier_checks(tree, path)


def test_material_catalog_has_no_mechanism_kinds():
    catalog = (ENGINE_DIR / "material" / "si" / "catalog.py").read_text(
        encoding="utf-8")
    assert not any(kind in catalog for kind, _, _ in MECHANISMS.values())


def test_native_abi_surface_is_complete():
    native = "\n".join(
        path.read_text(encoding="utf-8")
        for path in sorted((ENGINE_DIR / "native").glob("*.cpp"))
    )
    assert re.findall(r"PBR_ABI int (sdt_pbr_\w+)\(", native) == [
        "sdt_pbr_run_jobs"]
