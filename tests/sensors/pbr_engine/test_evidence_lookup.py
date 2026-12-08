"""Evidence lookup contracts: identity, precedence and tolerance."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from sensetwin.sensors.audio.pbr_engine.extraction import evidence_index


def _hash(path: Path) -> str:
    """Content hash of a fixture document."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _proxy(root: Path, folder: str, field: str, value, rows) -> Path:
    """One authored arrival proxy in a receiver folder."""
    path = root / folder / "arrival_proxy.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({field: value, "observations": rows}),
                    encoding="utf-8")
    return path


def _elastic(root: Path, document: dict) -> Path:
    """One elastic-evidence document."""
    path = root / "elastic.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


@pytest.fixture(autouse=True)
def _no_corpus_environment(monkeypatch):
    """Keep the shared corpus and proxy roots out of every lookup."""
    for name in ("SENSETWIN_SONIC_BENCH_ROOT",
                 "SENSETWIN_CONTACT_MECHANISMS_ROOT",
                 "SENSETWIN_ARRIVAL_PROXY_ROOT",
                 "SENSETWIN_ELASTIC_EVIDENCE_DIR"):
        monkeypatch.delenv(name, raising=False)


def test_arrival_proxy_prefers_inline_declarations(tmp_path):
    _proxy(tmp_path, "receiver", "target_video_sha256", "vid", [{"n": 1}])
    rows = evidence_index._lookup_arrival_proxy_by_sha(
        "vid", row={"arrival_proxy": [{"n": 2}]}, arrival_root=tmp_path)
    assert rows == [{"n": 2}]


def _empty_row_list(tmp_path):
    """An empty inline list on the row: absent, so the metadata answers."""
    _proxy(tmp_path, "receiver", "target_video_sha256", "vid", None)
    return ({"video_sha256": "vid",
             "extra_meta": {"arrival_proxy": [{"n": 3}]},
             "row": {"arrival_proxy": []},
             "arrival_root": tmp_path},
            [{"n": 3}])


def _empty_observations_document(_tmp_path):
    """A document whose observation list is empty: still a declared hit."""
    return ({"video_sha256": "",
             "row": {"arrival_proxy": {"observations": []}}},
            [])


@pytest.mark.parametrize(
    "payload",
    [_empty_row_list, _empty_observations_document],
    ids=["empty-row-list", "empty-document"],
)
def test_arrival_proxy_absence_depends_on_payload_shape(tmp_path, payload):
    request, expected = payload(tmp_path)
    rows = evidence_index._lookup_arrival_proxy_by_sha(**request)
    assert rows == expected


def test_arrival_proxy_file_requires_a_document(tmp_path):
    path = tmp_path / "proxy.json"
    path.write_text(json.dumps([{"n": 1}]), encoding="utf-8")
    rows = evidence_index._lookup_arrival_proxy_by_sha(
        "", row={"arrival_proxy_path": str(path)})
    assert rows is None


def test_arrival_sha_lookup_is_stable_across_rebuilds(tmp_path):
    _proxy(tmp_path, "r1", "target_video_sha256", "vid", [{"n": 1}])
    _proxy(tmp_path, "r2", "target_video_sha256", "vid", [{"n": 2}])
    first = evidence_index._lookup_arrival_proxy_by_sha(
        "vid", arrival_root=tmp_path)
    evidence_index._ARRIVAL_SHA_CACHE.clear()
    rebuilt = evidence_index._lookup_arrival_proxy_by_sha(
        "vid", arrival_root=tmp_path)
    assert first in ([{"n": 1}], [{"n": 2}])
    assert rebuilt == first


def test_source_lookup_finds_a_document_added_after_a_miss(tmp_path):
    root = tmp_path / "canon"
    root.mkdir()
    assert evidence_index._lookup_source_json_by_sha(root, "0" * 64) is None
    late = root / "late.json"
    late.write_text('{"late": true}', encoding="utf-8")
    found = evidence_index._lookup_source_json_by_sha(root, _hash(late))
    assert found["late"] is True
    assert found["_resolved_path"] == str(late)


def test_malformed_evidence_counts_as_absent(tmp_path):
    root = tmp_path / "canon"
    root.mkdir()
    broken = root / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    found = evidence_index._lookup_source_json_by_sha(root, _hash(broken))
    assert found is None
    folder = tmp_path / "elastic"
    folder.mkdir()
    unreadable = _elastic(folder, {"events": [], "source_sha256": "src",
                                   "frames": "many", "video_sha256": "vid"})
    assert unreadable.is_file()
    assert evidence_index._lookup_elastic_release_by_sha(
        "src", "vid", 2, folder) is None
