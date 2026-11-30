"""A failed task constructor releases its stage before another task is built (docs/02-tasks §3)."""

import pytest

torch = pytest.importorskip("torch")
wp = pytest.importorskip("warp")
pytest.importorskip("isaaclab")

from assets.cache import CacheStatus, verify_asset
from assets.manifest import get_spec
from deps.scene_lifecycle import _stack
from tasks.env import ManagerTaskEnv, TaskSpecError
from tasks.move_cup.cfg import MoveCupCfg
from tasks.move_cup.env import MoveCupEnv

pytestmark = pytest.mark.slow


def test_a_failed_spec_build_can_be_followed_by_a_working_scene(monkeypatch):
    if not wp.get_cuda_devices():
        pytest.skip("needs CUDA")
    if verify_asset(get_spec("franka_panda"))[0] is not CacheStatus.COMPLETE:
        pytest.skip("needs the franka_panda asset cache")
    context, _physics, stage = _stack()
    failure = TaskSpecError("OSL-TASK-004", "injected unavailable capability after scene construction")

    def reject_spec(self):
        raise failure

    def config():
        cfg = MoveCupCfg()
        cfg.seed = 7
        cfg.scene.num_envs = 1
        return cfg

    with monkeypatch.context() as patch:
        patch.setattr(ManagerTaskEnv, "_validate_spec_against_runtime", reject_spec)
        with pytest.raises(TaskSpecError) as raised:
            MoveCupEnv(config())
        assert raised.value is failure
    assert context.instance() is None
    assert stage.get_current_stage() is None

    env = MoveCupEnv(config())
    try:
        live = context.instance()
        with pytest.raises(RuntimeError, match="One live simulation"):
            MoveCupEnv(config())
        assert context.instance() is live
        action = torch.zeros((1, env.action_manager.total_action_dim), device=env.device)
        action[:, -1] = 1.0
        env.step(action)
        assert torch.isfinite(env.scene["robot"].data.joint_pos.torch).all()
    finally:
        env.close()
    assert context.instance() is None
