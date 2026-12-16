"""Exercise interrupted transfers and upstream drift without network access."""

import hashlib
import io
import urllib.request

import pytest

from sensetwin.assets.fetch import AssetFetchError, fetch_file
from sensetwin.assets.manifest import AssetFile, AssetSpec, Provenance


DATA = b"model"
FILE = AssetFile("mesh.usdc", len(DATA), hashlib.sha256(DATA).hexdigest())
SPEC = AssetSpec("robot", Provenance.HTTPS, "https://example.invalid", (FILE,))


@pytest.fixture
def dest(tmp_path):
    path = tmp_path / SPEC.name / FILE.relative_path
    path.parent.mkdir()
    return path


@pytest.mark.parametrize("prior", [b"wrong", b"too long", DATA, b"mo"])
def test_recover_partial(tmp_path, monkeypatch, dest, prior):
    part = dest.with_suffix(".usdc.part")
    part.write_bytes(prior)
    requests = []

    def serve(request, **kwargs):
        requests.append(request.get_header("Range"))
        stream = io.BytesIO(DATA[2:] if prior == b"mo" else DATA)
        stream.status = 206 if prior == b"mo" else 200
        return stream

    monkeypatch.setattr(urllib.request, "urlopen", serve)
    assert fetch_file(SPEC, FILE, tmp_path).ok
    assert dest.read_bytes() == DATA
    assert not part.exists()
    expected = [] if prior == DATA else ["bytes=2-" if prior == b"mo" else None]
    assert requests == expected


@pytest.mark.parametrize("payload, message", [(b"wrong", "SHA-256"), (b"too long", "8 bytes")])
def test_invalid_redownload_preserves_verified_cache(tmp_path, monkeypatch, dest, payload, message):
    dest.write_bytes(DATA)
    requests = []

    def serve(request, **kwargs):
        requests.append(request.get_header("Range"))
        return io.BytesIO(payload)

    monkeypatch.setattr(urllib.request, "urlopen", serve)
    with pytest.raises(AssetFetchError, match=message):
        fetch_file(SPEC, FILE, tmp_path, force=True)
    assert dest.read_bytes() == DATA
    assert requests == [None]
