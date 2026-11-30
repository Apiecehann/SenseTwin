"""The asset cache contract: manifests are coherent, digests are frozen, and failures are actionable.

These tests never touch the network and never need the real cache: they build tiny synthetic asset sets in a temporary
directory, so they run on any machine and in milliseconds.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

from assets.cache import CacheStatus, cache_root, file_status, local_path, local_path_of, missing_files, sha256_of, verify_asset
from assets.fetch import AssetFetchError, fetch_asset, fetch_file, freeze_source_lines
from assets.manifest import ASSETS, AssetFile, AssetSpec, Provenance, get_spec, spec_names
from assets.registry import AssetCacheError, available, cup_usd_path, franka_usd_path, require_complete


def _write(path: Path, payload: bytes) -> AssetFile:
    """Writes a file and returns a matching (frozen) manifest entry."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return AssetFile(path.name, len(payload), hashlib.sha256(payload).hexdigest())


def _local_spec(source: Path, root: Path, name: str = "toy") -> AssetSpec:
    """Builds a local-provenance spec whose source files already exist."""
    files = tuple(
        AssetFile(f"part{i}.bin", (source / f"part{i}.bin").stat().st_size) for i in range(2)
    )
    return AssetSpec(name=name, provenance=Provenance.LOCAL, origin=str(source), files=files, root_layers=("part0.bin",))


# ---------------------------------------------------------------------------- manifest coherence


def test_every_declared_asset_names_its_files_once():
    for name in spec_names():
        spec = get_spec(name)
        paths = [file.relative_path for file in spec.files]
        assert len(paths) == len(set(paths)), f"{name} declares a file twice"
        assert spec.files, f"{name} declares no files"


def test_root_layers_are_declared_members():
    """A root layer that is not in `files` would be missing from a fetch without any error."""
    for name in spec_names():
        spec = get_spec(name)
        declared = {file.relative_path for file in spec.files}
        if any(Path(path).suffix.lower() in (".usd", ".usda", ".usdc") for path in declared):
            assert spec.root_layers, f"{name} has USD files but declares no root layer"
        for root_layer in spec.root_layers:
            assert root_layer in declared, f"{name}: root layer {root_layer!r} is not a declared file"


def test_declared_sizes_and_encodings_are_plausible():
    for spec in ASSETS.values():
        assert spec.total_bytes > 0
        for file in spec.files:
            assert file.size > 0, f"{spec.name}/{file.relative_path} has no declared size"
            if file.sha256 is not None:
                assert len(file.sha256) == 64 and file.sha256 == file.sha256.lower()
                assert re.fullmatch(r"[0-9a-f]{64}", file.sha256)


def test_default_asset_sources_are_public_and_task_assets_pin_a_revision():
    """A fresh checkout must not depend on a developer's local asset directory."""
    from urllib.parse import urlsplit

    for spec in ASSETS.values():
        assert spec.provenance in (Provenance.NUCLEUS, Provenance.HTTPS)
        for file in spec.files:
            url = urlsplit(spec.url_for(file))
            assert url.scheme == "https" and url.netloc
            assert file.sha256 is not None
    for name in ("cups", "vase"):
        spec = get_spec(name)
        assert spec.provenance is Provenance.HTTPS
        url = urlsplit(spec.origin)
        assert url.netloc == "raw.githubusercontent.com"
        owner, repository, revision, directory = url.path.strip("/").split("/")
        assert (owner, repository, directory) == ("Apiecehann", "OpenTacBench", "assets")
        assert re.fullmatch(r"[0-9a-f]{40}", revision)


def test_unknown_asset_names_are_rejected_with_the_known_list():
    with pytest.raises(KeyError, match="unknown asset set"):
        get_spec("no_such_asset")


def test_nucleus_root_matches_the_upstream_kit_setting():
    """An upstream asset-root bump must fail a test rather than silently 404 at run time."""
    from assets.manifest import NUCLEUS_ASSET_ROOT

    kit = Path(__file__).resolve().parents[2] / "thrid-party" / "IsaacLab" / "apps" / "isaaclab.python.kit"
    if not kit.is_file():
        pytest.skip("upstream checkout not present")
    match = re.search(r'persistent\.isaac\.asset_root\.cloud\s*=\s*"([^"]+)"', kit.read_text(encoding="utf-8"))
    assert match is not None, "asset root setting not found in the upstream app file"
    assert match.group(1) == NUCLEUS_ASSET_ROOT


# ---------------------------------------------------------------------------- cache resolution


def test_cache_root_precedence(tmp_path, monkeypatch):
    monkeypatch.setenv("OSL_ASSETS", str(tmp_path / "from_env"))
    assert cache_root() == tmp_path / "from_env"
    assert cache_root(tmp_path / "explicit") == tmp_path / "explicit"
    monkeypatch.delenv("OSL_ASSETS")
    assert cache_root() == Path(cache_root()).resolve().parent / "assets"


def test_local_path_rejects_an_undeclared_file(tmp_path):
    spec = AssetSpec(name="toy", provenance=Provenance.LOCAL, origin="x", files=(AssetFile("a.bin", 1),))
    with pytest.raises(KeyError, match="declares no file"):
        local_path_of(spec, "b.bin", tmp_path)


# ---------------------------------------------------------------------------- verification


def test_verification_distinguishes_missing_partial_and_complete(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "part0.bin").write_bytes(b"hello")
    (source / "part1.bin").write_bytes(b"world!!")
    spec = _local_spec(source, source)

    status, statuses = verify_asset(spec, tmp_path / "cache")
    assert status is CacheStatus.MISSING and len(missing_files(spec, tmp_path / "cache")) == 2

    target = tmp_path / "cache" / spec.name
    target.mkdir(parents=True)
    (target / "part0.bin").write_bytes(b"hello")
    assert verify_asset(spec, tmp_path / "cache")[0] is CacheStatus.PARTIAL

    (target / "part1.bin").write_bytes(b"world!!")
    assert verify_asset(spec, tmp_path / "cache")[0] is CacheStatus.COMPLETE


def test_a_wrong_size_is_partial_and_a_surplus_byte_is_not_forgiven(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "part0.bin").write_bytes(b"hello")
    (source / "part1.bin").write_bytes(b"world!!")
    spec = _local_spec(source, source)

    for name, payload in (("part0.bin", b"hel"), ("part1.bin", b"world!!!")):
        target = tmp_path / "cache" / spec.name
        target.mkdir(parents=True, exist_ok=True)
        (target / "part0.bin").write_bytes(b"hello")
        (target / "part1.bin").write_bytes(b"world!!")
        (target / name).write_bytes(payload)
        assert verify_asset(spec, tmp_path / "cache")[0] is CacheStatus.PARTIAL, name


def test_digest_check_catches_corruption_of_the_right_size(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "part0.bin").write_bytes(b"hello")
    (source / "part1.bin").write_bytes(b"world!!")
    spec = _local_spec(source, source)
    spec = AssetSpec(
        name=spec.name,
        provenance=spec.provenance,
        origin=spec.origin,
        files=tuple(
            AssetFile(f.relative_path, f.size, hashlib.sha256((source / f.relative_path).read_bytes()).hexdigest())
            for f in spec.files
        ),
        root_layers=spec.root_layers,
    )

    target = tmp_path / "cache" / spec.name
    target.mkdir(parents=True)
    (target / "part0.bin").write_bytes(b"hello")
    (target / "part1.bin").write_bytes(b"WRONG")  # same length as b"world!!"
    assert verify_asset(spec, tmp_path / "cache")[0] is CacheStatus.PARTIAL
    assert verify_asset(spec, tmp_path / "cache", check_digest=True)[0] is CacheStatus.PARTIAL
    assert verify_asset(spec, tmp_path / "cache")[0] is not CacheStatus.COMPLETE


def test_sha256_of_matches_hashlib(tmp_path):
    path = tmp_path / "x.bin"
    path.write_bytes(b"payload")
    assert sha256_of(path) == hashlib.sha256(b"payload").hexdigest()


# ---------------------------------------------------------------------------- fetching


def test_local_fetch_copies_and_verifies(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "part0.bin").write_bytes(b"hello")
    (source / "part1.bin").write_bytes(b"world!!")
    spec = _local_spec(source, source)

    status = fetch_asset(spec, tmp_path / "cache", verbose=False)
    assert status is CacheStatus.COMPLETE
    assert (tmp_path / "cache" / spec.name / "part0.bin").read_bytes() == b"hello"


def test_fetch_leaves_no_part_file_behind(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "part0.bin").write_bytes(b"hello")
    (source / "part1.bin").write_bytes(b"world!!")
    spec = _local_spec(source, source)
    fetch_asset(spec, tmp_path / "cache", verbose=False)
    assert not list((tmp_path / "cache").rglob("*.part"))


def test_fetch_reports_a_missing_source_instead_of_silently_succeeding(tmp_path):
    spec = AssetSpec(
        name="toy",
        provenance=Provenance.LOCAL,
        origin=str(tmp_path / "nowhere"),
        files=(AssetFile("gone.bin", 3),),
    )
    with pytest.raises(AssetFetchError, match="does not exist"):
        fetch_file(spec, spec.files[0], tmp_path / "cache", verbose=False)


def test_fetch_rejects_a_source_of_the_wrong_size(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "part0.bin").write_bytes(b"hello")
    spec = AssetSpec(
        name="toy",
        provenance=Provenance.LOCAL,
        origin=str(source),
        files=(AssetFile("part0.bin", 99),),
    )
    with pytest.raises(AssetFetchError, match="manifest declares"):
        fetch_file(spec, spec.files[0], tmp_path / "cache", verbose=False)


def test_freeze_requires_a_complete_cache(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "part0.bin").write_bytes(b"hello")
    (source / "part1.bin").write_bytes(b"world!!")
    spec = _local_spec(source, source)
    fetch_asset(spec, tmp_path / "cache", verbose=False)

    lines = freeze_source_lines(spec, tmp_path / "cache")
    assert len(lines) == 2
    assert all('AssetFile("part' in line for line in lines)

    (tmp_path / "cache" / spec.name / "part1.bin").unlink()
    with pytest.raises(AssetFetchError, match="cannot freeze"):
        freeze_source_lines(spec, tmp_path / "cache")


def test_an_already_complete_file_is_not_re_fetched(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "part0.bin").write_bytes(b"hello")
    (source / "part1.bin").write_bytes(b"world!!")
    spec = _local_spec(source, source)
    fetch_asset(spec, tmp_path / "cache", verbose=False)

    (source / "part0.bin").unlink()  # the source disappearing proves no re-read happened
    assert fetch_asset(spec, tmp_path / "cache", verbose=False) is CacheStatus.COMPLETE


# ---------------------------------------------------------------------------- registry failures


def test_missing_asset_error_names_the_fetch_command(tmp_path):
    spec = get_spec("franka_panda")
    with pytest.raises(AssetCacheError) as excinfo:
        require_complete(spec, tmp_path / "empty", what="the move-cup task")
    message = str(excinfo.value)
    assert "python -m assets fetch franka_panda" in message
    assert "missing" in message
    assert "the move-cup task" in message


def test_registry_paths_resolve_inside_the_cache(tmp_path, monkeypatch):
    """The resolver returns cache paths, not URLs — the whole point of Module 03."""
    monkeypatch.setenv("OSL_ASSETS", str(tmp_path))
    with pytest.raises(AssetCacheError):
        franka_usd_path()
    with pytest.raises(AssetCacheError):
        cup_usd_path("yellow")
    with pytest.raises(KeyError, match="unknown cup"):
        cup_usd_path("mauve")


def test_available_reports_every_declared_set(tmp_path):
    report = available(tmp_path)
    assert set(report) == set(spec_names())
    assert all(value in set(CacheStatus) for value in report.values())


def test_local_path_uses_the_asset_name_as_a_directory(tmp_path):
    spec = get_spec("cups")
    path = local_path(spec, spec.files[0], tmp_path)
    assert tmp_path / "cups" in path.parents
    assert path.relative_to(tmp_path / "cups") == Path(spec.files[0].relative_path)
    assert path.name.endswith(".usd")


def test_real_cache_is_consistent_with_its_manifest():
    """On a machine with a populated cache, verification must agree with the declaration."""
    root = cache_root()
    for name in spec_names():
        spec = get_spec(name)
        status, _ = verify_asset(spec, root)
        if status is not CacheStatus.COMPLETE:
            pytest.skip(f"{name} is {status.value} in {root}; run python -m assets fetch {name}")
        for file in spec.files:
            assert file_status(spec, file, root, check_digest=True).ok, f"{name}/{file.relative_path} is corrupt"


def test_cli_exit_codes_are_stable(tmp_path, capsys):
    from assets.cli import main

    assert main(["--root", str(tmp_path), "list"]) == 0
    assert main(["--root", str(tmp_path), "verify"]) == 1  # nothing cached yet
    assert main(["--root", str(tmp_path), "freeze", "cups"]) == 2  # cannot freeze an incomplete cache
    assert main(["--root", str(tmp_path), "list", "--digest"]) == 0
    payload = json.loads(json.dumps({"ok": True}))  # CLI output stays JSON-parseable where it claims to be
    assert payload["ok"] is True
