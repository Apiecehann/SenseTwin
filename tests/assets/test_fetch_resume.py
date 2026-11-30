"""The downloader's resume-and-retry behaviour, exercised against a deliberately flaky local HTTP server.

The public asset bucket really did end a response early during development (69,206 bytes of a declared 117,851-byte
file), and a truncated USD is worse than a missing one: it passes an existence check and fails much later as an
unreadable prim. These tests pin the two failure shapes — a short body with a correct ``Content-Length`` (which
raises ``IncompleteRead``) and a server that ignores ``Range`` — both of which must end with a complete file.
"""

from __future__ import annotations

import hashlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from assets.cache import verify_asset
from assets.fetch import AssetFetchError, fetch_asset
from assets.manifest import AssetFile, AssetSpec, Provenance

PAYLOAD = bytes(range(256)) * 64  # 16 KiB, so a truncated response is unambiguous


class _FlakyHandler(BaseHTTPRequestHandler):
    """Serves one file, truncating the first response and optionally ignoring ``Range``."""

    payload: bytes = PAYLOAD
    truncate_first: bool = True
    truncate_all: bool = False
    ignore_range: bool = False
    requests: int = 0

    def do_GET(self) -> None:  # noqa: N802 - the HTTP method name is fixed
        type(self).requests += 1
        first = type(self).requests == 1
        truncate = type(self).truncate_all or (first and type(self).truncate_first)
        start = 0
        range_header = self.headers.get("Range")
        if range_header and not type(self).ignore_range:
            start = int(range_header.split("=")[1].split("-")[0])
        body = type(self).payload[start:]
        self.send_response(206 if start else 200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if truncate:
            self.wfile.write(body[: max(1, len(body) // 2)])
            self.wfile.flush()
            self.close_connection = True
            return
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - signature fixed by the base class
        """Silences the per-request log line."""


@pytest.fixture()
def server():
    """Starts a flaky HTTP server on a free port and yields its base URL."""
    _FlakyHandler.requests = 0
    _FlakyHandler.truncate_first = True
    _FlakyHandler.truncate_all = False
    _FlakyHandler.ignore_range = False
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _FlakyHandler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_port}"
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


@pytest.fixture(params=(Provenance.NUCLEUS, Provenance.HTTPS))
def provenance(request):
    """Both public asset sources share the resume and verification contract."""
    return request.param


def _spec(base_url: str, provenance: Provenance, path: str = "asset.bin") -> AssetSpec:
    return AssetSpec(
        name="toy",
        provenance=provenance,
        origin=base_url,
        files=(AssetFile(path, len(PAYLOAD), hashlib.sha256(PAYLOAD).hexdigest()),),
        root_layers=(path,),
    )


def test_a_truncated_response_is_resumed_not_accepted(server, tmp_path, provenance):
    spec = _spec(server, provenance)
    assert fetch_asset(spec, tmp_path, verbose=False).value == "complete"
    assert (tmp_path / "toy" / "asset.bin").read_bytes() == PAYLOAD
    assert _FlakyHandler.requests >= 2, "the truncated attempt should have been retried"
    assert not list(tmp_path.rglob("*.part"))


def test_a_server_that_ignores_range_is_handled_by_starting_over(server, tmp_path, provenance):
    _FlakyHandler.ignore_range = True
    spec = _spec(server, provenance)
    assert fetch_asset(spec, tmp_path, verbose=False).value == "complete"
    assert (tmp_path / "toy" / "asset.bin").read_bytes() == PAYLOAD


def test_a_permanently_truncating_server_fails_loudly(server, tmp_path, provenance):
    """If every attempt truncates, the error must be raised rather than a short file accepted."""
    _FlakyHandler.truncate_first = False
    _FlakyHandler.truncate_all = True
    spec = _spec(server, provenance)
    with pytest.raises(AssetFetchError):
        fetch_asset(spec, tmp_path, verbose=False)
    assert not (tmp_path / "toy" / "asset.bin").exists(), "a short file must never be moved into place"


def test_verification_agrees_with_the_fetched_bytes(server, tmp_path, provenance):
    spec = _spec(server, provenance)
    fetch_asset(spec, tmp_path, verbose=False)
    status, statuses = verify_asset(spec, tmp_path, check_digest=True)
    assert status.value == "complete"
    assert all(s.digest_ok for s in statuses)


def test_verified_remote_files_are_reused(server, tmp_path, provenance):
    spec = _spec(server, provenance)
    fetch_asset(spec, tmp_path, verbose=False)
    count = _FlakyHandler.requests
    assert fetch_asset(spec, tmp_path, verbose=False).value == "complete"
    assert _FlakyHandler.requests == count


def test_remote_bytes_with_wrong_digest_are_rejected(server, tmp_path, provenance):
    spec = _spec(server, provenance)
    _FlakyHandler.truncate_first = False
    _FlakyHandler.payload = b"x" * len(PAYLOAD)
    try:
        with pytest.raises(AssetFetchError, match="digest_ok=False"):
            fetch_asset(spec, tmp_path, verbose=False)
    finally:
        _FlakyHandler.payload = PAYLOAD
