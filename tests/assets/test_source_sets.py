"""Mixed-origin asset acquisition and reproducible source declarations."""

from __future__ import annotations

import hashlib
from pathlib import Path

from assets.cache import local_path
from assets.fetch import fetch_file, freeze_source_lines
from assets.manifest import AssetFile, AssetSpec, Provenance


def test_fetch_and_freeze_preserve_per_file_source(tmp_path, monkeypatch):
    payload = b"pinned geometry"
    url = "https://assets.example/immutable/model.usd"
    entry = AssetFile(
        "model.usd", len(payload), hashlib.sha256(payload).hexdigest(), source_url=url
    )
    spec = AssetSpec(
        "mixed", Provenance.HTTPS, "https://different.example/code", (entry,)
    )
    requested = []

    def download(source, destination, expected_size, **kwargs):
        requested.append(source)
        Path(destination).write_bytes(payload)

    monkeypatch.setattr("assets.fetch._download", download)
    fetch_file(spec, entry, tmp_path)
    assert requested == [url]
    assert local_path(spec, entry, tmp_path).read_bytes() == payload
    row = freeze_source_lines(spec, tmp_path)[0]
    restored = eval(
        row.strip().rstrip(","), {"AssetFile": AssetFile, "__builtins__": {}}
    )
    assert spec.url_for(restored) == url
    assert restored.sha256 == entry.sha256
