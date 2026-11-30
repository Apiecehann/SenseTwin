"""Source installation: real HTTP archives, integrity, reuse and CLI ordering."""

from __future__ import annotations

import hashlib
import io
import json
import os
import threading
import zipfile
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from deps.pins import pin_for
from deps.source_archive import RECEIPT, fetch_archive, receipt
from deps.source_install import acquire_sources, plan_sources, source_build_environment
from deps.source_pins import Source, SOURCES


@pytest.fixture
def archive(tmp_path, monkeypatch):
    # The test server is local, including when the developer uses a download proxy.
    for key in ("no_proxy", "NO_PROXY"):
        existing = os.environ.get(key, "")
        monkeypatch.setenv(key, ",".join(filter(None, (existing, "127.0.0.1", "localhost"))))
    content = io.BytesIO()
    revision = "a" * 40
    with zipfile.ZipFile(content, "w") as z:
        z.writestr(f"demo-{revision}/pyproject.toml", "[build-system]\n")
        z.writestr(f"demo-{revision}/demo.py", "VALUE = 1\n")
    payload = content.getvalue()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    monkeypatch.setattr(Source, "url", property(lambda self: f"http://127.0.0.1:{server.server_port}/source.zip"))
    source = Source("demo", "thrid-party/demo", "test/demo", revision,
                    hashlib.sha256(payload).hexdigest(), len(payload), "0.8.0.post1.dev43")
    pin = replace(pin_for("nvidia-curobo"), editable=source.path)
    yield source, pin, tmp_path
    server.shutdown()
    worker.join()
    server.server_close()


def test_download_checks_hash_extracts_and_reuses_without_network(archive, monkeypatch):
    source, pin, root = archive
    plan = plan_sources((pin,), root=root, sources=(source,))
    assert plan.missing == (source,) and not (root / "thrid-party").exists()
    output = []
    acquire_sources(plan, on_output=lambda stream, text: output.append(text), interactive=True)
    target = root / source.path
    assert (target / "demo.py").read_text() == "VALUE = 1\n"
    assert json.loads((target / RECEIPT).read_text()) == receipt(source)
    assert "\r" in "".join(output) and "100.0%" in "".join(output)
    assert not list((root / "temp/source-downloads").iterdir())
    monkeypatch.setattr("deps.source_install.fetch_archive", lambda *a, **k: pytest.fail("must reuse source"))
    reused = plan_sources((pin,), root=root, sources=(source,))
    assert not reused.missing and not reused.blockers
    acquire_sources(reused, on_output=lambda *a: None)


def test_corrupt_download_never_publishes_a_source_tree(archive):
    source, pin, root = archive
    source = replace(source, sha256="0" * 64)
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        fetch_archive(source, root, on_output=lambda *a: None)
    assert not (root / source.path).exists()
    assert not list((root / "temp/source-downloads").iterdir())


def test_existing_user_files_and_wrong_receipts_are_preserved(archive):
    source, pin, root = archive
    target = root / source.path
    target.mkdir(parents=True)
    (target / "work.py").write_text("my work")
    plan = plan_sources((pin,), root=root, sources=(source,))
    assert plan.blockers and not plan.missing
    with pytest.raises(RuntimeError, match="existing files"):
        acquire_sources(plan, on_output=lambda *a: None)
    (target / RECEIPT).write_text("{}")
    assert plan_sources((pin,), root=root, sources=(source,)).blockers
    assert (target / "work.py").read_text() == "my work"


def test_archive_version_is_scoped_and_restored_even_on_failure(archive, monkeypatch):
    source, pin, root = archive
    target = root / source.path
    target.mkdir(parents=True)
    (target / RECEIPT).write_text(json.dumps(receipt(source)))
    plan = plan_sources((pin,), root=root, sources=(source,))
    key = "SETUPTOOLS_SCM_PRETEND_VERSION_FOR_NVIDIA_CUROBO"
    monkeypatch.setenv(key, "previous")
    with pytest.raises(RuntimeError):
        with source_build_environment(plan):
            assert os.environ[key] == source.build_version
            raise RuntimeError("build failed")
    assert os.environ[key] == "previous"


def test_network_failure_reports_the_url_without_publishing_source(archive, monkeypatch):
    import urllib.error
    source, pin, root = archive
    def fail(*args, **kwargs):
        raise urllib.error.URLError("connection timed out")
    monkeypatch.setattr("urllib.request.urlopen", fail)
    with pytest.raises(RuntimeError, match="connection timed out") as error:
        fetch_archive(source, root, on_output=lambda *a: None)
    assert source.url in str(error.value)
    assert not (root / source.path).exists()


def test_interruption_cleans_only_download_scratch(archive, monkeypatch):
    source, pin, root = archive
    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt
    monkeypatch.setattr("urllib.request.urlopen", interrupted)
    with pytest.raises(KeyboardInterrupt):
        fetch_archive(source, root, on_output=lambda *a: None)
    assert not (root / source.path).exists()
    assert not list((root / "temp/source-downloads").iterdir())


def test_cli_acquires_sources_before_boot_and_scopes_build_metadata(archive, monkeypatch):
    from tools import deps as cli
    source, pin, root = archive
    monkeypatch.setattr(cli, "viewer_types", lambda: ())
    monkeypatch.setattr(cli, "utf8_streams", lambda: None)
    monkeypatch.setattr(cli, "pins_for_paths", lambda paths: (pin,))
    monkeypatch.setattr(cli, "plan_sources", lambda pins: plan_sources(pins, root=root, sources=(source,)))
    from deps import pin_base
    monkeypatch.setattr(pin_base, "REPO_ROOT", root)
    def boot(cfg, **kwargs):
        assert (root / source.path / "pyproject.toml").exists()
        assert os.environ["SETUPTOOLS_SCM_PRETEND_VERSION_FOR_NVIDIA_CUROBO"] == source.build_version
        return SimpleNamespace(ok=True, outcome=None)
    monkeypatch.setattr(cli, "boot", boot)
    assert cli.main(["--renderers", "none"]) == 0


@pytest.mark.parametrize("mode", ["--plan", "--check"])
def test_cli_read_only_modes_never_acquire_sources(archive, monkeypatch, mode):
    from tools import deps as cli
    from deps.facts import probe
    facts = probe(deep=False)
    source, pin, root = archive
    monkeypatch.setattr(cli, "viewer_types", lambda: ())
    monkeypatch.setattr(cli, "utf8_streams", lambda: None)
    monkeypatch.setattr(cli, "pins_for_paths", lambda paths: (pin,))
    monkeypatch.setattr(cli, "plan_sources", lambda pins: plan_sources(pins, root=root, sources=(source,)))
    monkeypatch.setattr(cli, "probe", lambda **kwargs: facts)
    monkeypatch.setattr(cli, "acquire_sources", lambda *a, **k: pytest.fail("read-only command tried a download"))
    monkeypatch.setattr(cli, "boot", lambda *a, **k: SimpleNamespace(ok=False, outcome=None))
    assert cli.main([mode, "--renderers", "none"]) == (0 if mode == "--plan" else 1)
    assert not (root / "thrid-party").exists()


def test_declared_overrides_match_the_existing_migration():
    from packaging.requirements import Requirement
    path = Path(__file__).resolve().parents[2] / "deps/overrides.txt"
    overrides = [Requirement(line) for line in path.read_text().splitlines()
                 if line and not line.startswith("#")]
    assert {r.name for r in overrides} == {"newton", "warp-lang"}
    for requirement in overrides:
        assert str(requirement.specifier) == pin_for(requirement.name).specifier
    for source in SOURCES:
        assert len(source.revision) == 40 and len(source.sha256) == 64
