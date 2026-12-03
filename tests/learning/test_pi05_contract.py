"""Pi0.5 configuration, execution, and reporting contracts."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sensetwin.learning.policies import (
    ModelController,
    OpenPiServerConfig,
    PI05Config,
    Pi05Policy,
    SensorsCfg,
    as_action_chunk,
)


class _ValidTransport:
    def __init__(self) -> None:
        self.closed = False

    def infer(self, observation):
        identifier = float(observation["observation/state"][0])
        actions = np.zeros((3, 8), dtype=np.float32)
        actions[:, 0] = identifier
        return {"actions": actions}

    def close(self) -> None:
        self.closed = True


def _policy() -> Pi05Policy:
    config = PI05Config(
        chunk_size=3,
        server=OpenPiServerConfig(
            max_parallel_requests=1,
            api_key_env="PI05_SUMMARY_SECRET",
        ),
    )
    return Pi05Policy(
        config,
        transport_factory=lambda _config: _ValidTransport(),
    )


@pytest.mark.parametrize(
    "cameras",
    [
        (),
        ("scene",),
        ("scene", "wrist", "side"),
        ("scene", "scene"),
    ],
)
def test_pi05_requires_two_distinct_cameras(cameras) -> None:
    with pytest.raises(ValueError, match="two cameras|distinct"):
        PI05Config(sensors=SensorsCfg(cameras=cameras))


@pytest.mark.parametrize(
    "payload, message",
    [
        ({"prompt": " "}, "prompt cannot be empty"),
        ({"state_dim": 7}, "state_dim=8"),
        ({"action_dim": 7}, "action_dim=8"),
    ],
)
def test_pi05_rejects_invalid_absolute_joint_contract(
    payload,
    message,
) -> None:
    with pytest.raises(ValueError, match=message):
        PI05Config(**payload)


def test_pi05_declares_each_non_absolute_mode() -> None:
    relative = PI05Config(control_mode="relative_joint")
    quaternion_eef = PI05Config(
        control_mode="delta_eef",
        state_dim=8,
        action_dim=7,
    )
    eef = PI05Config(
        control_mode="delta_eef",
        state_dim=10,
        action_dim=7,
    )
    assert relative.control_mode == "relative_joint"
    assert quaternion_eef.eef_state_mode == "quat_xyzw_8"
    assert eef.action_dim == 7
    assert eef.eef_state_mode == "rot6d_10"


@pytest.mark.parametrize(
    "payload",
    [
        {"connect_timeout_s": 0},
        {"request_timeout_s": 0},
        {"max_parallel_requests": 0},
        {"port": 0},
    ],
)
def test_openpi_server_rejects_invalid_limits(payload) -> None:
    with pytest.raises(ValueError):
        OpenPiServerConfig(**payload)


def test_absolute_chunk_runs_through_controller_and_reset() -> None:
    policy = _policy()
    controller = ModelController(
        policy,
        groups=policy.groups,
        execute_steps=2,
    )
    camera = torch.zeros((2, 2, 4, 4, 3), dtype=torch.uint8)
    states = torch.arange(2, dtype=torch.float32).reshape(2, 1)
    try:
        answer = policy.act(
            {"policy": states.repeat(1, 8)},
            {"camera": camera},
        )
        chunk = as_action_chunk(answer, num_envs=2, action_dim=8)
        controller.executor.install(chunk)
        assert controller.executor.chunk_size == 3
        assert controller.executor.execute_steps == 2
        assert not controller.executor.stale_rows(2, torch.device("cpu")).any()
        controller.reset()
        assert controller.executor.stale_rows(
            2,
            torch.device("cpu"),
        ).all()
    finally:
        policy.close()


def test_server_summary_and_evaluation_report_hide_api_key(
    monkeypatch,
) -> None:
    from scripts.eval_artifacts import _summary_payload

    secret = "do-not-write-this-value"
    monkeypatch.setenv("PI05_SUMMARY_SECRET", secret)
    policy = _policy()
    args = SimpleNamespace(
        checkpoint=None,
        policy_config=Path("configs/policies/pi05_vision.yaml"),
        task="SenseTwin-PegInsert-v0",
        robot="franka",
        chunk_execute_steps=None,
    )
    setup = SimpleNamespace(
        args=args,
        cfg=SimpleNamespace(
            scene=SimpleNamespace(num_envs=4),
        ),
        source="pi05_vision.yaml",
        model=policy,
        controller=SimpleNamespace(
            execution_policy="action_prefix",
            plans=2,
        ),
        prediction_steps=3,
        execution_steps=2,
    )
    run = SimpleNamespace(
        trials=[{"success": True, "return": 1.0, "steps": 3}],
        wave_index=1,
    )
    try:
        summary = _summary_payload(setup, run, 0.0)
        encoded = json.dumps(summary)
        assert secret not in encoded
        assert summary["server"]["api_key_env"] == "PI05_SUMMARY_SECRET"
    finally:
        policy.close()


def test_evaluation_closes_remote_policy_when_chunk_is_invalid(
    monkeypatch,
) -> None:
    import sensetwin.learning.policies as policies
    from scripts.eval_setup import _load_policy

    state = {"closed": False}

    class FakeRemotePolicy:
        chunk_size = 20
        groups = ("policy",)

        def __init__(self, _config, *, device) -> None:
            self.device = device

        def close(self) -> None:
            state["closed"] = True

    monkeypatch.setattr(policies, "Pi05Policy", FakeRemotePolicy)
    monkeypatch.setattr(
        policies,
        "read_pi05_config",
        lambda *_args, **_kwargs: PI05Config(chunk_size=20),
    )
    camera = SimpleNamespace(terms=("scene", "wrist"))
    env = SimpleNamespace(
        spec=SimpleNamespace(
            observations=SimpleNamespace(camera=lambda: camera),
        ),
        action_manager=SimpleNamespace(total_action_dim=8),
    )
    args = SimpleNamespace(
        checkpoint=None,
        policy_config=Path("pi05.yaml"),
        prompt=None,
        openpi_host=None,
        openpi_port=None,
        device="cpu",
        chunk_execute_steps=21,
    )
    with pytest.raises(ValueError, match="exceeds"):
        _load_policy(env, args)
    assert state["closed"] is True
