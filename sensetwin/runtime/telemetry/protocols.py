"""Neutral collaborator protocols; this module imports no concrete runtime."""
from __future__ import annotations

from os import PathLike
from typing import TYPE_CHECKING, Any, Mapping, Protocol, Sequence

if TYPE_CHECKING:
    from sensetwin.runtime.telemetry.records import Record


class DiagnosticSink(Protocol):
    """Runtime-owned destination for ordered diagnostic record batches."""

    def write(self, records: Sequence[Record]) -> None:
        """Persists one batch; failures are isolated by the writer."""
        ...

    def flush(self) -> None:
        """Commits pending sink output."""
        ...

    def close(self) -> None:
        """Releases sink resources and is safe to repeat."""
        ...


class Telemetry(Protocol):
    """Duck-typed telemetry collaborator injected into lower-layer code."""

    def event(
        self,
        name: str,
        *,
        step: int | None = None,
        **fields: Any,
    ) -> int | None:
        """Counts an event and returns its retained sequence, if any."""
        ...

    def scalar(
        self,
        name: str,
        value: float,
        *,
        step: int | None = None,
    ) -> None:
        """Aggregates a scalar and retains it only when trace is enabled."""
        ...

    def lifecycle(self, name: str, **fields: Any) -> int:
        """Records a lifecycle event regardless of trace opt-in."""
        ...

    def summary(self, *, force: bool = False) -> Mapping[str, Any]:
        """Returns current counters and bounded aggregate state."""
        ...

    def flush(self) -> bool:
        """Drains diagnostic output through the current queue point."""
        ...

    def export(self, path: str | PathLike[str]) -> bool:
        """Atomically writes a diagnostic snapshot when storage works."""
        ...

    def close(self) -> None:
        """Closes diagnostic resources and is safe to repeat."""
        ...
