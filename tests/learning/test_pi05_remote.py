"""Tests for the remotely served OpenPI pi0.5 policy."""

from __future__ import annotations

import argparse
from threading import Barrier, Lock, Thread
import time

import numpy as np
import pytest
import torch

from sensetwin.learning.policies import (
    MODEL_BUILDERS,
    MODEL_POLICIES,
    PI05Config,
    Pi05Policy,
    OpenPiServerConfig,
    REMOTE_MODEL_BUILDERS,
    WebSocketOpenPiTransport,
    build_model,
    read_pi05_config,
)
from sensetwin.learning.policies.pi05_codec import packb, unpackb


class _FakeTransport:
    def __init__(self, state: dict) -> None:
        self.state = state

    def infer(self, observation):
        with self.state["lock"]:
            self.state["active"] += 1
            self.state["peak"] = max(
                self.state["peak"],
                self.state["active"],
            )
            self.state["requests"].append(observation)
        try:
            self.state["barrier"].wait(timeout=2.0)
            time.sleep(0.01)
            identifier = float(observation["observation/state"][0])
            actions = np.zeros((3, 8), dtype=np.float32)
            actions[:, 0] = identifier
            actions[:, -1] = 9.0
            return {"actions": actions}
        finally:
            with self.state["lock"]:
                self.state["active"] -= 1

    def close(self) -> None:
        self.state["closed"] += 1


def _policy(factory=None) -> Pi05Policy:
    config = PI05Config(
        chunk_size=3,
        server=OpenPiServerConfig(
            max_parallel_requests=2,
            connect_timeout_s=1.0,
            request_timeout_s=1.0,
            close_timeout_s=1.0,
        ),
    )
    return Pi05Policy(config, transport_factory=factory)


def test_pi05_is_third_declared_remote_policy() -> None:
    assert MODEL_POLICIES == ("act", "dp", "pi05", "dp3", "ode", "vla_wam")
    assert "pi05" in REMOTE_MODEL_BUILDERS
    assert "pi05" not in MODEL_BUILDERS


def test_pi05_config_file_and_overrides() -> None:
    config = read_pi05_config(
        "configs/policies/pi05_vision.yaml",
        prompt="insert the peg",
        host="10.0.0.8",
        port=9000,
    )
    assert config.cameras == ("scene", "wrist")
    assert config.state_dim == 8
    assert config.action_dim == 8
    assert config.chunk_size == 20
    assert config.prompt == "insert the peg"
    assert config.server.uri == "ws://10.0.0.8:9000"
    assert config.server.max_parallel_requests == 4
    assert config.server.connect_timeout_s == 10
    assert config.server.request_timeout_s == 30
    assert config.paligemma_variant == "gemma_2b_lora"
    assert config.action_expert_variant == "gemma_300m_lora"
    assert config.discrete_state_input is False


def test_pi05_concurrent_batch_preserves_order() -> None:
    tracker = {
        "lock": Lock(),
        "barrier": Barrier(2),
        "active": 0,
        "peak": 0,
        "requests": [],
        "closed": 0,
    }

    def factory(_config):
        return _FakeTransport(tracker)

    policy = _policy(factory)
    states = torch.arange(4, dtype=torch.float32).reshape(4, 1)
    state = states.repeat(1, 8)
    camera = torch.zeros((4, 2, 4, 4, 3), dtype=torch.uint8)
    chunk = policy.act({"policy": state}, {"camera": camera})
    policy.close()

    assert chunk.shape == (4, 3, 8)
    assert chunk[:, 0, 0].tolist() == [0.0, 1.0, 2.0, 3.0]
    assert torch.all(chunk[:, :, -1] == 0.039)
    assert tracker["peak"] == 2
    assert tracker["closed"] == 2


@pytest.mark.parametrize(
    ("mode", "action_dim", "state_dim"),
    [
        ("relative_joint", 8, 8),
        ("delta_joint", 8, 8),
        ("delta_eef", 7, 10),
    ],
)
def test_pi05_constructs_every_declared_mode(
    mode: str,
    action_dim: int,
    state_dim: int,
) -> None:
    config = PI05Config(
        control_mode=mode,
        action_dim=action_dim,
        state_dim=state_dim,
    )
    policy = Pi05Policy(config)
    try:
        assert policy.control_mode == mode
        assert policy.action_dim == action_dim
        expected_space = "ee" if mode == "delta_eef" else "joint"
        assert policy.space == expected_space
    finally:
        policy.close()


def test_pi05_response_validation() -> None:
    class BadTransport(_FakeTransport):
        def infer(self, observation):
            return {"actions": np.zeros((2, 8), dtype=np.float32)}

    tracker = {
        "lock": Lock(),
        "barrier": None,
        "active": 0,
        "peak": 0,
        "requests": [],
        "closed": 0,
    }
    policy = _policy(lambda _config: BadTransport(tracker))
    with pytest.raises(ValueError, match="at least 3"):
        policy.act(
            {"policy": torch.zeros((1, 8))},
            {
                "camera": torch.zeros(
                    (1, 2, 4, 4, 3), dtype=torch.uint8
                )
            },
        )
    policy.close()


def test_msgpack_codec_round_trips_numpy_arrays() -> None:
    value = {
        "array": np.arange(12, dtype=np.float32).reshape(3, 4),
        "scalar": np.float32(1.5),
    }
    restored = unpackb(packb(value))
    np.testing.assert_array_equal(restored["array"], value["array"])
    assert restored["scalar"] == value["scalar"]


def test_websocket_transport_uses_openpi_metadata_and_actions() -> None:
    from websockets.sync.server import serve

    received: list[dict] = []

    def handler(connection):
        connection.send(packb({"model": "pi05"}))
        request = unpackb(connection.recv())
        received.append(request)
        actions = np.zeros((3, 8), dtype=np.float32)
        connection.send(packb({"actions": actions}))

    server = serve(handler, "127.0.0.1", 0)
    port = int(server.socket.getsockname()[1])
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    transport = WebSocketOpenPiTransport(
        OpenPiServerConfig(
            host="127.0.0.1",
            port=port,
            api_key_env=None,
            connect_timeout_s=2.0,
            request_timeout_s=2.0,
            close_timeout_s=2.0,
        )
    )
    try:
        response = transport.infer(
            {
                "observation/state": np.zeros(8, dtype=np.float32),
                "prompt": "test",
            }
        )
        assert response["actions"].shape == (3, 8)
        assert received[0]["prompt"] == "test"
        assert transport.metadata == {"model": "pi05"}
    finally:
        transport.close()
        server.shutdown()
        thread.join(timeout=2.0)


def test_build_model_routes_pi05_to_remote_builder() -> None:
    config = PI05Config()
    policy = build_model(
        "pi05",
        config=config,
        transport_factory=lambda _config: _FakeTransport(
            {
                "lock": Lock(),
                "barrier": Barrier(1),
                "active": 0,
                "peak": 0,
                "requests": [],
                "closed": 0,
            }
        ),
    )
    try:
        assert policy.MODEL_NAME == "pi05"
    finally:
        policy.close()


def test_cli_requires_one_policy_source() -> None:
    from scripts.eval_args import build_parser as eval_parser
    from scripts.deploy_real import build_parser as deploy_parser

    assert eval_parser().parse_args(
        ["--policy-config", "configs/policies/pi05_vision.yaml"]
    ).policy_config.name == "pi05_vision.yaml"
    assert deploy_parser().parse_args(
        ["--policy-config", "configs/policies/pi05_vision.yaml"]
    ).policy_config.name == "pi05_vision.yaml"
    with pytest.raises(SystemExit):
        eval_parser().parse_args([])
    with pytest.raises(SystemExit):
        eval_parser().parse_args(
            [
                "--checkpoint",
                "policy.pt",
                "--policy-config",
                "configs/policies/pi05_vision.yaml",
            ]
        )
    with pytest.raises(SystemExit):
        deploy_parser().parse_args(
            [
                "--checkpoint",
                "policy.pt",
                "--policy-config",
                "configs/policies/pi05_vision.yaml",
            ]
        )


def test_train_rejects_pi05_before_building() -> None:
    from sensetwin.learning.trainer.train_task_args import resolve_model

    args = argparse.Namespace(
        model="pi05",
        model_config=None,
        denoiser="unet",
    )
    assert resolve_model([], args) == 3


def test_train_cli_accepts_pi05_as_declared_model(capsys) -> None:
    from scripts.train import main

    assert main(["--model", "pi05", "--dataset", "missing"]) == 3
    assert "--policy-config" in capsys.readouterr().err
