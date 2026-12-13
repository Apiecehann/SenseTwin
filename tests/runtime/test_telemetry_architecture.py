"""Architecture and source-shape guards for the telemetry boundary."""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Protocol, runtime_checkable

from sensetwin.runtime.telemetry import RuntimeTelemetry

_ROOT = Path(__file__).resolve().parents[2]
_PACKAGE = _ROOT / "sensetwin" / "runtime" / "telemetry"


@runtime_checkable
class SensorTelemetry(Protocol):
    """The lower-layer collaborator shape, declared without runtime imports."""

    def event(self, name: str, **fields: object) -> object:
        ...

    def scalar(self, name: str, value: float) -> None:
        ...

    def lifecycle(self, name: str, **fields: object) -> object:
        ...

    def flush(self) -> bool:
        ...

    def close(self) -> None:
        ...


class NullSink:
    """A no-op sink used only to check structural protocol compatibility."""

    def write(self, records) -> None:
        return None

    def flush(self) -> None:
        return None

    def close(self) -> None:
        return None


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        if isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


def test_sensors_never_import_runtime() -> None:
    offenders = []
    for path in (_ROOT / "sensetwin" / "sensors").rglob("*.py"):
        for name in _imports(path):
            reverse = name == "sensetwin.runtime"
            if reverse or name.startswith("sensetwin.runtime."):
                offenders.append(f"{path.relative_to(_ROOT)}: {name}")
    assert offenders == []


def test_neutral_protocol_has_no_concrete_runtime_dependency() -> None:
    imports = _imports(_PACKAGE / "protocols.py")
    assert "sensetwin.runtime.telemetry.core" not in imports
    assert "sensetwin.runtime.telemetry.writer" not in imports
    assert "sensetwin.runtime.telemetry.spool" not in imports
    assert "sensetwin.sensors" not in imports


def test_stdlib_logging_is_not_owned_by_telemetry() -> None:
    for path in _PACKAGE.glob("*.py"):
        imports = _imports(path)
        assert "logging" not in imports
        assert not any(name.startswith("sensetwin.runtime.diagnostics")
                       for name in imports)


def test_runtime_telemetry_satisfies_injected_sensor_protocol() -> None:
    telemetry = RuntimeTelemetry(NullSink())
    try:
        assert isinstance(telemetry, SensorTelemetry)
    finally:
        telemetry.close()


def test_telemetry_sources_respect_size_limits() -> None:
    for path in _PACKAGE.glob("*.py"):
        source = path.read_text(encoding="utf-8")
        assert len(source.splitlines()) < 300, path
        assert all(len(line) < 80 for line in source.splitlines()), path
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                assert node.end_lineno - node.lineno + 1 < 80, path
