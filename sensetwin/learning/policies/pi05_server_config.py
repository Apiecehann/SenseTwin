"""Connection configuration for an OpenPI websocket server."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

__all__ = ["OpenPiServerConfig"]


@dataclass(frozen=True, slots=True)
class OpenPiServerConfig:
    """Connection settings for an OpenPI websocket server."""

    host: str = "127.0.0.1"
    port: int = 8000
    api_key_env: str | None = "OPENPI_API_KEY"
    max_parallel_requests: int = 4
    connect_timeout_s: float = 10.0
    request_timeout_s: float = 30.0
    ping_interval_s: float | None = None
    ping_timeout_s: float | None = None
    close_timeout_s: float = 10.0

    def __post_init__(self) -> None:
        _validate_endpoint(self)
        _validate_concurrency(self)
        _validate_timeouts(self)

    @property
    def uri(self) -> str:
        """Returns the websocket URI used by the client."""
        host = str(self.host)
        prefix = "" if host.startswith("ws") else "ws://"
        return f"{prefix}{host}:{int(self.port)}"

    def to_dict(self) -> dict[str, Any]:
        """Returns a JSON-able representation."""
        return {
            "host": self.host,
            "port": self.port,
            "api_key_env": self.api_key_env,
            "max_parallel_requests": self.max_parallel_requests,
            "connect_timeout_s": self.connect_timeout_s,
            "request_timeout_s": self.request_timeout_s,
            "ping_interval_s": self.ping_interval_s,
            "ping_timeout_s": self.ping_timeout_s,
            "close_timeout_s": self.close_timeout_s,
        }

    @classmethod
    def from_dict(
        cls, payload: Mapping[str, Any]
    ) -> "OpenPiServerConfig":
        """Rebuilds the server block from stored settings."""
        return cls(
            host=str(payload.get("host", "127.0.0.1")),
            port=int(payload.get("port", 8000)),
            api_key_env=_optional_string(
                payload.get("api_key_env", "OPENPI_API_KEY")
            ),
            max_parallel_requests=int(
                payload.get("max_parallel_requests", 4)
            ),
            connect_timeout_s=float(
                payload.get("connect_timeout_s", 10.0)
            ),
            request_timeout_s=float(
                payload.get("request_timeout_s", 30.0)
            ),
            ping_interval_s=_optional_float(
                payload.get("ping_interval_s")
            ),
            ping_timeout_s=_optional_float(
                payload.get("ping_timeout_s")
            ),
            close_timeout_s=float(payload.get("close_timeout_s", 10.0)),
        )


def _validate_endpoint(config: OpenPiServerConfig) -> None:
    if not str(config.host).strip():
        raise ValueError("OpenPI server host cannot be empty")
    if int(config.port) not in range(1, 65536):
        raise ValueError("OpenPI server port must be in 1..65535")


def _validate_concurrency(config: OpenPiServerConfig) -> None:
    if int(config.max_parallel_requests) < 1:
        raise ValueError("OpenPI max_parallel_requests must be positive")


def _validate_timeouts(config: OpenPiServerConfig) -> None:
    _positive(config.connect_timeout_s, "connect_timeout_s")
    _positive(config.request_timeout_s, "request_timeout_s")
    _positive(config.close_timeout_s, "close_timeout_s")
    _optional_positive(config.ping_interval_s, "ping_interval_s")
    _optional_positive(config.ping_timeout_s, "ping_timeout_s")


def _positive(value: float, name: str) -> None:
    if float(value) <= 0.0:
        raise ValueError(f"OpenPI {name} must be positive")


def _optional_positive(value: float | None, name: str) -> None:
    if value is not None:
        _positive(value, name)


def _optional_string(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)
