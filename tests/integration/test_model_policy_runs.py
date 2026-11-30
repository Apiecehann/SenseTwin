"""A model policy drives the registered task: the seam against a real scene.

`tests/policy/test_model_tier.py` pins the adapter against a fake environment. This pins what a fake cannot: the
observation groups a real warp environment publishes arriving at a model at the dimensions the task spec declares, and
the model's answer coming back as actions the physics accepts. It is marked `slow` and skips itself without a CUDA
device or a populated asset cache, because it builds a real Newton scene.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
wp = pytest.importorskip("warp")
pytest.importorskip("isaaclab")

from assets.cache import CacheStatus, verify_asset  # noqa: E402
from assets.manifest import get_spec  # noqa: E402

pytestmark = pytest.mark.slow

CUP_Z_TOLERANCE = -0.01
"""A cup centre travelling below this means it fell through the table [m]."""


class _RecordingModel:
    """A model that answers neutral actions and records the groups it was handed.

    Deliberately not a scripted expert: what is under test is the *seam* - the dimensions, the keys and the round trip -
    so the answer only has to be a legal action of the right shape.
    """

    def __init__(self, action_dim: int) -> None:
        self.action_dim = int(action_dim)
        self.dims: dict[str, tuple[int, ...]] = {}
        self.calls = 0

    def act(self, observation: dict[str, torch.Tensor]) -> torch.Tensor:
        self.calls += 1
        self.dims = {name: tuple(tensor.shape) for name, tensor in observation.items()}
        batch = int(next(iter(observation.values())).shape[0])
        return torch.zeros((batch, self.action_dim), device=next(iter(observation.values())).device)

    def reset(self, env_ids: object = None) -> None:  # pragma: no cover - stateless
        """Does nothing; this fake keeps no state."""


def _require_cuda_and_assets() -> None:
    """Skips the test unless a CUDA device and the robot asset set are available."""
    if not wp.get_cuda_devices():
        pytest.skip("needs a CUDA device")
    spec = get_spec("franka_panda")
    status, _ = verify_asset(spec)
    if status is not CacheStatus.COMPLETE:
        pytest.skip(f"asset set {spec.name} is {status.value}; run: python -m assets fetch {spec.name}")


def test_a_model_policy_drives_the_registered_task() -> None:
    """Two environments, three steps, through the adapter: the declared groups at the declared dimensions."""
    _require_cuda_and_assets()

    from policy import ModelController
    from tasks.move_cup.cfg import MoveCupCfg
    from tasks.move_cup.env import MoveCupEnv

    cfg = MoveCupCfg()
    cfg.seed = 3
    cfg.scene.num_envs = 2
    cfg.episode.length_s = 4.0
    cfg.episode_length_s = 4.0

    env = MoveCupEnv(cfg)
    try:
        model = _RecordingModel(env.action_manager.total_action_dim)
        controller = ModelController(model, groups=("policy", "privileged"))
        for _ in range(3):
            env.step(controller.act(env))

        assert model.dims == {"policy": (2, 17), "privileged": (2, 16)}, (
            "the model must be handed the groups it declared, at the dimensions the spec declares"
        )
        assert model.calls == 3, "a one-step chunk is re-planned on every control step"
        assert controller.chunk_size == 1, "a (num_envs, action_dim) answer is a chunk of one"
        assert env.drain_episodes() == [], "three neutral steps must not end an episode"

        for name in env.object_names:
            pose = wp.to_torch(env.scene[name].data.body_link_pose_w.warp).reshape(env.num_envs, -1)
            assert float(pose[:, 2].min()) > CUP_Z_TOLERANCE, f"{name} fell through the table"
    finally:
        env.close()
