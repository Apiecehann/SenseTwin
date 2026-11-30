"""The derived model cache: content keys, reuse, atomicity, and the two refusals a caller sees.

Declared asset sets are *fetched* and verified against a manifest; a converted model is *produced* and keyed by the
content of its source. These tests hold the second contract, with the converter stubbed out: what is under test is the
cache's own arithmetic — which entry a source maps to, when it is re-used, and what a caller is told when it cannot be
produced at all. The conversion itself is tested for real in ``tests/deps/test_models.py``.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from assets import models as models_module
from assets.cache import sha256_of
from assets.cli import main
from assets.models import (
    MARKER,
    MODEL_DIR,
    cached_model_usd,
    converted_models,
    converted_usd_path,
    model_cache_entry,
    model_cache_key,
    models_root,
)
from deps.models import ModelConversionError, ModelFormatError

URDF = """<?xml version="1.0"?>
<robot name="toy"><link name="only"/></robot>
"""


class Counter:
    """A stand-in converter: writes one layer into the directory it is handed and counts its calls."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def __call__(self, source, output, *, comment: str = "") -> str:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        self.calls.append(Path(source).name)
        usd = output / f"{Path(source).stem}.usda"
        usd.write_text("#usda 1.0\n", encoding="utf-8")
        return str(usd)


@pytest.fixture()
def converter(monkeypatch: pytest.MonkeyPatch) -> Counter:
    """Replaces the seam's converter for the length of one test."""
    counter = Counter()
    monkeypatch.setattr(models_module, "convert_model", counter)
    return counter


@pytest.fixture()
def urdf(tmp_path: Path) -> Path:
    """A model file on disk; its content only has to be stable for the key to be."""
    path = tmp_path / "source" / "toy.urdf"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(URDF, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------- the key


def test_the_key_is_the_stem_plus_the_content(urdf: Path, tmp_path: Path):
    """Content, not path and not timestamp: the same bytes are the same asset wherever they came from."""
    first = model_cache_key(urdf)
    copy = tmp_path / "elsewhere" / "renamed.urdf"
    copy.parent.mkdir(parents=True, exist_ok=True)
    copy.write_bytes(urdf.read_bytes())

    assert first.startswith("toy-") and len(first) == len("toy-") + 12
    assert model_cache_key(copy).endswith(first.split("-")[1]), "the digest follows the bytes, not the name"

    urdf.write_text(URDF + "<!-- an edit -->\n", encoding="utf-8")
    assert model_cache_key(urdf) != first, "a different file is a different entry"


def test_the_key_refuses_what_the_conversion_would_refuse(urdf: Path, tmp_path: Path):
    with pytest.raises(ModelFormatError):
        model_cache_key(tmp_path / "mesh.stl")
    with pytest.raises(ModelConversionError):
        model_cache_key(tmp_path / "absent.urdf")


# ---------------------------------------------------------------------------- conversion and reuse


def test_a_conversion_lands_under_the_cache_root_and_is_reused(urdf: Path, tmp_path: Path, converter: Counter):
    root = tmp_path / "cache"
    first = converted_usd_path(urdf, root=root)
    second = converted_usd_path(urdf, root=root)

    assert first == second
    assert converter.calls == ["toy.urdf"], "the second call is a lookup, not a second conversion"
    entry = Path(first).parent
    assert entry == model_cache_entry(urdf, root) == models_root(root) / model_cache_key(urdf)
    assert entry.parent.name == MODEL_DIR
    assert Path(first).is_file() and Path(first).name == "toy.usda"


def test_force_converts_again_into_the_same_entry(urdf: Path, tmp_path: Path, converter: Counter):
    root = tmp_path / "cache"
    first = converted_usd_path(urdf, root=root)
    again = converted_usd_path(urdf, root=root, force=True)

    assert again == first
    assert converter.calls == ["toy.urdf", "toy.urdf"]


def test_the_entry_says_what_produced_it(urdf: Path, tmp_path: Path, converter: Counter):
    """A cache a later reader has to reverse-engineer is a cache that gets deleted."""
    usd = converted_usd_path(urdf, root=tmp_path / "cache")
    recorded = json.loads((Path(usd).parent / MARKER).read_text(encoding="utf-8"))

    assert recorded["source"] == str(urdf.resolve())
    assert recorded["format"] == "urdf"
    assert recorded["sha256"] == sha256_of(urdf)
    assert recorded["bytes"] == urdf.stat().st_size
    assert (Path(usd).parent / recorded["usd"]).is_file()


def test_editing_the_source_moves_the_entry_rather_than_overwriting_it(urdf: Path, tmp_path: Path, converter: Counter):
    root = tmp_path / "cache"
    first = converted_usd_path(urdf, root=root)
    urdf.write_text(URDF.replace('name="toy"', 'name="toy2"'), encoding="utf-8")
    second = converted_usd_path(urdf, root=root)

    assert first != second
    assert Path(first).is_file() and Path(second).is_file()
    assert len(converter.calls) == 2


def test_a_half_written_entry_is_never_resolved_and_is_replaced(urdf: Path, tmp_path: Path, converter: Counter):
    """A `.part` directory is not an entry: the same rule a truncated download follows, for the same reason."""
    root = tmp_path / "cache"
    entry = model_cache_entry(urdf, root)
    part = entry.with_name(entry.name + ".part")
    part.mkdir(parents=True)
    (part / MARKER).write_text(json.dumps({"usd": "toy.usda"}), encoding="utf-8")
    (part / "toy.usda").write_text("#usda 1.0\n", encoding="utf-8")

    assert cached_model_usd(entry) is None, "a .part directory is not a cache hit"
    usd = converted_usd_path(urdf, root=root)
    assert Path(usd).parent == entry and converter.calls == ["toy.urdf"]
    assert not part.exists(), "the stale .part is cleaned up, not left beside the entry"


def test_an_entry_whose_root_layer_is_gone_is_not_a_hit(urdf: Path, tmp_path: Path):
    root = tmp_path / "cache"
    entry = model_cache_entry(urdf, root)
    entry.mkdir(parents=True)
    (entry / MARKER).write_text(json.dumps({"usd": "toy.usda"}), encoding="utf-8")

    assert cached_model_usd(entry) is None
    assert cached_model_usd(entry / "nothing-here") is None


def test_the_cache_lists_what_it_holds(urdf: Path, tmp_path: Path, converter: Counter):
    root = tmp_path / "cache"
    assert converted_models(root) == {}
    usd = converted_usd_path(urdf, root=root)
    assert converted_models(root) == {str(urdf.resolve()): usd}


def test_the_cache_root_can_come_from_the_environment(urdf: Path, tmp_path: Path, converter: Counter, monkeypatch):
    """`$OSL_ASSETS` is the same override the declared sets honour; the derived cache must not be special."""
    monkeypatch.setenv("OSL_ASSETS", str(tmp_path / "from_env"))
    usd = converted_usd_path(urdf)
    assert Path(usd).parent.parent == models_root() == tmp_path / "from_env" / MODEL_DIR


# ---------------------------------------------------------------------------- the command line


def test_convert_converts_once_and_then_reports_the_cache(urdf: Path, tmp_path: Path, converter: Counter, capsys):
    root = str(tmp_path / "cache")
    assert main(["--root", root, "convert", str(urdf)]) == 0
    first = capsys.readouterr().out
    assert "[converted]" in first and str(urdf) in first

    assert main(["--root", root, "convert", str(urdf)]) == 0
    reused = capsys.readouterr().out
    assert "cached]" in reused and "converted]" not in reused
    assert converter.calls == ["toy.urdf"]

    assert main(["--root", root, "convert", "--force", str(urdf)]) == 0
    assert converter.calls == ["toy.urdf", "toy.urdf"]


def test_convert_names_the_suffix_rule_and_fails_the_command(tmp_path: Path, converter: Counter, capsys):
    mesh = tmp_path / "thing.stl"
    mesh.write_text("solid\n", encoding="utf-8")
    assert main(["convert", str(mesh)]) == 2
    captured = capsys.readouterr()
    assert "convert failed" in captured.err and ".urdf" in captured.err
    assert captured.out == "", "a failure is not also a progress line"


# ---------------------------------------------------------------------------- the stdlib-only rule


def test_the_model_cache_does_not_import_the_stack_directly():
    """`assets/**` is stdlib-only at import: the conversion is reached through `deps`, never imported here.

    A direct `pxr` or converter import would make `import assets` cost two USD libraries on a machine that may load no
    model files at all — the same rule `visualization/viewer.py` is held to, checked the same way.
    """
    source = Path(models_module.__file__)
    tree = ast.parse(source.read_text(encoding="utf-8"))
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    for forbidden in ("pxr", "newton", "warp", "isaaclab", "isaacsim", "omni", "urdf_usd_converter", "mujoco_usd_converter"):
        assert forbidden not in roots, f"{forbidden} is imported in {source.name}; it must go through deps"
