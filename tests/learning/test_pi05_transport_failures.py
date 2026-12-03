"""Failure and wire-contract tests for the OpenPI websocket boundary."""

from __future__ import annotations

from threading import Thread
import socket
import time

import numpy as np
import pytest
import torch

from sensetwin.learning.policies import (
    OpenPiServerConfig,
    PI05Config,
    Pi05Policy,
    WebSocketOpenPiTransport,
)
from sensetwin.learning.policies.pi05_codec import packb, unpackb


class _ResponseTransport:
    def __init__(self, response) -> None:
        self.response = response
        self.closed = 0
        self.requests = 0

    def infer(self, _observation):
        self.requests += 1
        if isinstance(self.response, BaseException):
            raise self.response
        return self.response

    def close(self) -> None:
        self.closed += 1


def _policy(response) -> tuple[Pi05Policy, _ResponseTransport]:
    transport = _ResponseTransport(response)
    config = PI05Config(
        chunk_size=3,
        server=OpenPiServerConfig(
            max_parallel_requests=1,
            connect_timeout_s=1,
            request_timeout_s=1,
            close_timeout_s=1,
        ),
    )
    policy = Pi05Policy(
        config,
        transport_factory=lambda _config: transport,
    )
    return policy, transport


def _inputs(batch_size: int = 2) -> tuple[dict, dict]:
    states = torch.arange(batch_size, dtype=torch.float32)
    return (
        {"policy": states.reshape(batch_size, 1).repeat(1, 8)},
        {
            "camera": torch.zeros(
                (batch_size, 2, 4, 4, 3),
                dtype=torch.uint8,
            )
        },
    )


@pytest.mark.parametrize(
    "response, message",
    [
        ({}, "no 'actions'"),
        ({"actions": np.zeros((3, 7))}, "must be"),
        ({"actions": np.zeros((2, 8))}, "at least 3"),
        ({"actions": np.full((3, 8), np.nan)}, "NaN or Inf"),
    ],
)
def test_pi05_rejects_invalid_action_responses(response, message) -> None:
    policy, _transport = _policy(response)
    try:
        with pytest.raises(ValueError, match=message):
            policy.act(*_inputs(1))
    finally:
        policy.close()


@pytest.mark.parametrize(
    "state, message",
    [
        (torch.zeros((1, 7)), "state must be"),
        (torch.full((1, 8), torch.nan), "NaN or Inf"),
    ],
)
def test_invalid_state_fails_before_remote_request(state, message) -> None:
    policy, transport = _policy(
        {"actions": np.zeros((3, 8), dtype=np.float32)}
    )
    _, sensed = _inputs()
    try:
        with pytest.raises(ValueError, match=message):
            policy.act({"policy": state}, sensed)
    finally:
        policy.close()
    assert transport.requests == 0


def test_partial_concurrent_failure_closes_the_pool() -> None:
    state = {"requests": [], "closed": 0}

    class PartialTransport:
        def infer(self, observation):
            identifier = int(observation["observation/state"][0])
            state["requests"].append(identifier)
            if identifier == 1:
                raise RuntimeError("worker failed")
            time.sleep(0.05)
            return {"actions": np.zeros((3, 8), dtype=np.float32)}

        def close(self) -> None:
            state["closed"] += 1

    config = PI05Config(
        chunk_size=3,
        server=OpenPiServerConfig(max_parallel_requests=2),
    )
    policy = Pi05Policy(
        config,
        transport_factory=lambda _config: PartialTransport(),
    )
    try:
        with pytest.raises(RuntimeError, match="worker failed"):
            policy.act(*_inputs())
    finally:
        policy.close()
    assert sorted(state["requests"]) == [0, 1]
    assert state["closed"] == 2


def test_websocket_auth_and_request_wire_contract(monkeypatch) -> None:
    from websockets.sync.server import serve

    seen: dict = {}

    def handler(connection) -> None:
        seen["authorization"] = connection.request.headers.get(
            "Authorization"
        )
        connection.send(packb({"model": "pi05"}))
        seen["request"] = unpackb(connection.recv())
        connection.send(
            packb({"actions": np.zeros((3, 8), dtype=np.float32)})
        )

    monkeypatch.setenv("PI05_AUTH_SECRET", "secret-key")
    server = serve(handler, "127.0.0.1", 0)
    port = int(server.socket.getsockname()[1])
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    transport = WebSocketOpenPiTransport(
        OpenPiServerConfig(
            host="127.0.0.1",
            port=port,
            api_key_env="PI05_AUTH_SECRET",
            connect_timeout_s=2,
            request_timeout_s=2,
            close_timeout_s=2,
        )
    )
    try:
        transport.infer(
            {
                "observation/state": np.zeros(8, dtype=np.float32),
                "observation/image": np.zeros(
                    (224, 224, 3),
                    dtype=np.uint8,
                ),
                "observation/wrist_image": np.ones(
                    (224, 224, 3),
                    dtype=np.uint8,
                ),
                "prompt": "insert",
            }
        )
    finally:
        transport.close()
        server.shutdown()
        thread.join(timeout=2.0)
    request = seen["request"]
    assert seen["authorization"] == "Api-Key secret-key"
    assert set(request) == {
        "observation/state",
        "observation/image",
        "observation/wrist_image",
        "prompt",
    }
    assert request["observation/state"].dtype == np.float32
    assert request["observation/image"].dtype == np.uint8
    assert request["observation/wrist_image"].shape == (224, 224, 3)
    assert not request["observation/image"].any()
    assert request["observation/wrist_image"].all()


def test_unreachable_server_fails_without_retry_loop() -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = int(probe.getsockname()[1])
    config = OpenPiServerConfig(
        host="127.0.0.1",
        port=port,
        connect_timeout_s=0.2,
        request_timeout_s=0.2,
        close_timeout_s=0.2,
    )
    with pytest.raises(RuntimeError, match="could not connect"):
        WebSocketOpenPiTransport(config)


def test_request_timeout_is_explicit() -> None:
    from websockets.sync.server import serve

    def handler(connection) -> None:
        connection.send(packb({"model": "pi05"}))
        connection.recv()
        time.sleep(0.25)
        try:
            connection.send(packb({}))
        except Exception:
            return

    server = serve(handler, "127.0.0.1", 0)
    port = int(server.socket.getsockname()[1])
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    transport = WebSocketOpenPiTransport(
        OpenPiServerConfig(
            host="127.0.0.1",
            port=port,
            api_key_env=None,
            connect_timeout_s=1,
            request_timeout_s=0.1,
            close_timeout_s=1,
        )
    )
    try:
        with pytest.raises(RuntimeError, match="request .* failed"):
            transport.infer({"prompt": "test"})
    finally:
        transport.close()
        server.shutdown()
        thread.join(timeout=2.0)
