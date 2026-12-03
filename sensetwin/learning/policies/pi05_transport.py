"""Persistent OpenPI websocket transports and a concurrent client pool."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from threading import Lock, local
from typing import Any, Callable, Mapping, Protocol

from sensetwin.learning.policies.pi05_codec import packb, unpackb
from sensetwin.learning.policies.pi05_config import (
    OpenPiServerConfig,
)

__all__ = [
    "OpenPiClientPool",
    "OpenPiTransport",
    "WebSocketOpenPiTransport",
]


class OpenPiTransport(Protocol):
    """One request channel to an OpenPI inference server."""

    def infer(self, observation: Mapping[str, Any]) -> Mapping[str, Any]:
        """Sends one observation and returns its response."""
        ...

    def close(self) -> None:
        """Closes the channel."""
        ...


class WebSocketOpenPiTransport:
    """A synchronous websocket channel speaking OpenTacBench's msgpack API."""

    def __init__(self, config: OpenPiServerConfig) -> None:
        self._config = config
        self._socket = None
        try:
            self._socket = _connect(config)
            self.metadata = _metadata(self._socket, config)
        except Exception as exc:
            self.close()
            raise RuntimeError(
                f"could not connect to OpenPI at {config.uri}: {exc}"
            ) from exc

    def infer(self, observation: Mapping[str, Any]) -> Mapping[str, Any]:
        """Sends one observation and validates that a mapping came back."""
        return _response(self._exchange(observation))

    def _exchange(
        self,
        observation: Mapping[str, Any],
    ) -> Any:
        assert self._socket is not None
        try:
            self._socket.send(packb(observation))
            raw = self._socket.recv(
                timeout=self._config.request_timeout_s
            )
        except Exception as exc:
            raise RuntimeError(
                f"OpenPI request to {self._config.uri} failed: {exc}"
            ) from exc
        return raw

    def close(self) -> None:
        """Closes the websocket if it was created."""
        socket = getattr(self, "_socket", None)
        if socket is not None:
            socket.close()
            self._socket = None


def _websocket_client() -> Any:
    try:
        import websockets.sync.client as client
    except ImportError as exc:
        raise RuntimeError(
            "Pi0.5 remote inference requires the 'websockets' package"
        ) from exc
    return client


def _auth_headers(
    config: OpenPiServerConfig,
) -> dict[str, str] | None:
    if not config.api_key_env:
        return None
    api_key = os.environ.get(str(config.api_key_env))
    if not api_key:
        return None
    return {"Authorization": f"Api-Key {api_key}"}


def _connect(config: OpenPiServerConfig) -> Any:
    client = _websocket_client()
    return client.connect(
        config.uri,
        compression=None,
        max_size=None,
        proxy=None,
        additional_headers=_auth_headers(config),
        open_timeout=config.connect_timeout_s,
        ping_interval=config.ping_interval_s,
        ping_timeout=config.ping_timeout_s,
        close_timeout=config.close_timeout_s,
    )


def _metadata(socket: Any, config: OpenPiServerConfig) -> dict[str, Any]:
    raw = socket.recv(timeout=config.connect_timeout_s)
    return dict(unpackb(raw))


def _response(raw: Any) -> Mapping[str, Any]:
    if isinstance(raw, str):
        raise RuntimeError(f"OpenPI server returned an error: {raw}")
    response = unpackb(raw)
    if not isinstance(response, Mapping):
        raise RuntimeError(
            "OpenPI response must be a mapping with an 'actions' key"
        )
    return response


TransportFactory = Callable[[OpenPiServerConfig], OpenPiTransport]


class OpenPiClientPool:
    """Runs batch inference through persistent per-thread websocket clients."""

    def __init__(
        self,
        config: OpenPiServerConfig,
        *,
        factory: TransportFactory = WebSocketOpenPiTransport,
    ) -> None:
        self.config = config
        self._factory = factory
        self._local = local()
        self._clients: list[OpenPiTransport] = []
        self._lock = Lock()
        self._executor = ThreadPoolExecutor(
            max_workers=int(config.max_parallel_requests),
            thread_name_prefix="pi05-openpi",
        )
        self._closed = False

    def infer_batch(
        self, observations: list[Mapping[str, Any]]
    ) -> list[Mapping[str, Any]]:
        """Infers a batch concurrently while preserving input order."""
        self._require_open()
        if not observations:
            return []
        try:
            return list(self._executor.map(self._infer_one, observations))
        except Exception:
            self.close()
            raise

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("the OpenPI client pool is closed")

    def _infer_one(
        self, observation: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        client = getattr(self._local, "client", None)
        if client is None:
            client = self._factory(self.config)
            with self._lock:
                self._clients.append(client)
            self._local.client = client
        return client.infer(observation)

    def close(self) -> None:
        """Closes every client and stops accepting work."""
        if self._closed:
            return
        self._closed = True
        with self._lock:
            clients = tuple(self._clients)
            self._clients.clear()
        for client in clients:
            client.close()
        self._executor.shutdown(wait=True, cancel_futures=True)
