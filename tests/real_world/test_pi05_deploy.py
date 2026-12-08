"""Integration test for the Pi0.5 dry-run deployment path."""

from __future__ import annotations

from pathlib import Path
from threading import Event, Thread

import numpy as np
import pytest

from sensetwin.learning.policies.pi05_codec import packb, unpackb
from real_world.deploy import _real_action


def _write_config(
    path: Path,
    port: int,
    *,
    mode: str = "abs_joint",
) -> None:
    path.write_text(
        "\n".join(
            [
                "model: pi05",
                "chunk_size: 20",
                "state_group: policy",
                "state_dim: 8",
                "action_dim: 8",
                f"control_mode: {mode}",
                "prompt: test",
                "image_size: 224",
                "gripper_max_m: 0.039",
                "sensors:",
                "  cameras: [scene, wrist]",
                "server:",
                "  host: 127.0.0.1",
                f"  port: {port}",
                "  api_key_env: PI05_TEST_UNSET_KEY",
                "  max_parallel_requests: 1",
                "  connect_timeout_s: 2",
                "  request_timeout_s: 2",
                "  close_timeout_s: 2",
            ]
        ),
        encoding="utf-8",
    )


@pytest.mark.parametrize(
    "mode",
    ["abs_joint", "relative_joint", "delta_joint"],
)
def test_deploy_real_pi05_joint_dry_run(
    tmp_path: Path,
    mode: str,
) -> None:
    pytest.importorskip("websockets")
    from scripts.deploy_real import main
    from websockets.exceptions import ConnectionClosed
    from websockets.sync.server import serve

    closed = Event()

    def handler(connection) -> None:
        connection.send(packb({"model": "pi05"}))
        try:
            while True:
                request = unpackb(connection.recv())
                assert request["observation/state"].shape == (8,)
                image = request["observation/image"]
                assert image.shape == (224, 224, 3)
                assert image.dtype == np.uint8
                connection.send(
                    packb({"actions": np.zeros((20, 8), dtype=np.float32)})
                )
        except ConnectionClosed:
            closed.set()

    server = serve(handler, "127.0.0.1", 0)
    port = int(server.socket.getsockname()[1])
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    config = tmp_path / "pi05.yaml"
    _write_config(config, port, mode=mode)
    try:
        code = main(
            [
                "--policy-config",
                str(config),
                "--embodiment",
                "franka",
                "--steps",
                "3",
                "--tactile",
                "none",
                "--dry-run",
            ]
        )
        assert code == 0
        assert closed.wait(timeout=2.0)
    finally:
        server.shutdown()
        thread.join(timeout=2.0)


def test_deploy_real_pi05_delta_eef_franka_dry_run(
    tmp_path: Path,
) -> None:
    pytest.importorskip("websockets")
    from scripts.deploy_real import main
    from websockets.exceptions import ConnectionClosed
    from websockets.sync.server import serve

    closed = Event()

    def handler(connection) -> None:
        connection.send(packb({"model": "pi05"}))
        try:
            while True:
                request = unpackb(connection.recv())
                assert request["observation/state"].shape == (8,)
                assert request["observation/image"].shape == (224, 224, 3)
                connection.send(
                    packb({"actions": np.zeros((20, 7), dtype=np.float32)})
                )
        except ConnectionClosed:
            closed.set()

    server = serve(handler, "127.0.0.1", 0)
    port = int(server.socket.getsockname()[1])
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    config = tmp_path / "pi05_eef_ok.yaml"
    _write_config(config, port, mode="delta_eef")
    text = config.read_text(encoding="utf-8")
    text = text.replace("state_group: policy", "state_group: eef")
    text = text.replace("action_dim: 8", "action_dim: 7")
    config.write_text(text, encoding="utf-8")
    try:
        code = main(
            [
                "--policy-config",
                str(config),
                "--embodiment",
                "franka",
                "--steps",
                "3",
                "--tactile",
                "none",
                "--dry-run",
            ]
        )
        assert code == 0
        assert closed.wait(timeout=2.0)
    finally:
        server.shutdown()
        thread.join(timeout=2.0)


def test_deploy_rejects_eef_on_unsupported_embodiment_before_connecting(tmp_path: Path) -> None:
    pytest.importorskip("websockets")
    from scripts.deploy_real import main
    from websockets.sync.server import serve

    connections: list[int] = []

    def handler(connection) -> None:
        connections.append(1)

    server = serve(handler, "127.0.0.1", 0)
    port = int(server.socket.getsockname()[1])
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    config = tmp_path / "pi05_eef.yaml"
    _write_config(config, port, mode="delta_eef")
    text = config.read_text(encoding="utf-8")
    text = text.replace(
        "state_group: policy",
        "state_group: eef",
    )
    text = text.replace("action_dim: 8", "action_dim: 7")
    config.write_text(text, encoding="utf-8")
    try:
        code = main(
            [
                "--policy-config",
                str(config),
                "--embodiment",
                "aloha2",
                "--dry-run",
            ]
        )
        assert code == 2
        assert connections == []
    finally:
        server.shutdown()
        thread.join(timeout=2.0)


def test_deploy_rejects_chunk_before_connecting(tmp_path: Path) -> None:
    pytest.importorskip("websockets")
    from scripts.deploy_real import main
    from websockets.sync.server import serve

    connections: list[int] = []

    def handler(connection) -> None:
        connections.append(1)

    server = serve(handler, "127.0.0.1", 0)
    port = int(server.socket.getsockname()[1])
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    config = tmp_path / "pi05.yaml"
    _write_config(config, port)
    try:
        code = main(
            [
                "--policy-config",
                str(config),
                "--chunk-execute-steps",
                "21",
                "--dry-run",
            ]
        )
        assert code == 2
        assert connections == []
    finally:
        server.shutdown()
        thread.join(timeout=2.0)


def test_real_action_converts_gripper_opening_to_command() -> None:
    from types import SimpleNamespace

    policy = SimpleNamespace(
        gripper_qpos=True,
        config=SimpleNamespace(gripper_max_m=0.04),
    )
    action = np.array(
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.03],
        dtype=np.float32,
    )
    converted = _real_action(policy, action)
    assert converted[-1] == pytest.approx(0.5)
    assert action[-1] == pytest.approx(0.03)
