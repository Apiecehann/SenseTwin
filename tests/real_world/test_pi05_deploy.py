"""Integration test for the Pi0.5 dry-run deployment path."""

from __future__ import annotations

from pathlib import Path
from threading import Event, Thread

import numpy as np

from sensetwin.learning.policies.pi05_codec import packb, unpackb


def _write_config(path: Path, port: int) -> None:
    path.write_text(
        "\n".join(
            [
                "model: pi05",
                "chunk_size: 20",
                "state_group: policy",
                "state_dim: 8",
                "action_dim: 8",
                "control_mode: abs_joint",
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


def test_deploy_real_pi05_dry_run(tmp_path: Path) -> None:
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
    _write_config(config, port)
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


def test_deploy_rejects_chunk_before_connecting(tmp_path: Path) -> None:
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
