"""The model as a run's policy: its declared name, the file that carries it, and the controller that drives it.

**Why this file exists.** `tests/policy/test_diffusion.py` measures the ladder; this file measures the seams around
it — that ``dp`` is a declared name with a builder, a configuration and a diagnostics list, that a checkpoint says
which architecture it holds and loads back to the same chunk, and that a `ModelController` replays a chunk open
loop without asking the architecture for anything.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from torch import nn  # noqa: E402

from policy import (  # noqa: E402
    MODEL_BUILDERS,
    MODEL_CONFIGS,
    MODEL_POLICIES,
    ACTPolicy,
    CheckpointIdentity,
    CheckpointMismatch,
    DiffusionPolicy,
    ModelController,
    build_model,
    load_policy,
    model_diagnostics,
    model_name,
    save_checkpoint,
)

from _diffusion_scene import _config, _normalizer, _policy  # noqa: E402


# ---------------------------------------------------------------------------- the registry, and a file


def test_a_model_declares_the_diagnostics_it_can_answer() -> None:
    """A model says whether it keeps anything an analysis can read, and it says it before it is built.

    ``attention`` is ACT's decoder's own split; this model's condition is mixed in by FiLM, so it declares none, and a
    run's *default* diagnostics are narrowed by that declaration (`runtime.diagnostics.MODEL_DIAGNOSTICS`) while asking
    for one by name is still refused. The two facts live in one place: the class attribute, which is why a run can read
    it off the checkpoint's own record before loading anything.
    """
    assert model_diagnostics("act") == ("attention",)
    assert model_diagnostics("dp") == ()
    assert ACTPolicy.DIAGNOSTICS == ("attention",) and DiffusionPolicy.DIAGNOSTICS == ()
    with pytest.raises(ValueError, match="unknown model policy"):
        model_diagnostics("pi05")


def test_the_vocabulary_names_dp_and_builds_it() -> None:
    """``dp`` is a declared model with a builder and a configuration, and the three agree."""
    assert set(MODEL_BUILDERS) == {"act", "dp"}
    assert set(MODEL_BUILDERS) <= set(MODEL_POLICIES)
    assert set(MODEL_CONFIGS) == set(MODEL_BUILDERS)
    policy = build_model("dp", config=_config(), normalizer=_normalizer())
    assert isinstance(policy, DiffusionPolicy)
    assert model_name(policy) == "dp"
    with pytest.raises(NotImplementedError, match="declared model policy"):
        build_model("pi05")


def test_a_policy_that_declares_no_name_cannot_be_written(tmp_path) -> None:
    """The ``model`` field is what a loader dispatches on, so a file has to say which architecture it holds."""
    with pytest.raises(ValueError, match="declares no MODEL_NAME"):
        save_checkpoint(tmp_path / "nameless.pt", nn.Linear(2, 2))


def test_a_diffusion_checkpoint_says_which_model_it_is_and_loads_back(tmp_path) -> None:
    """A ``dp`` file carries its own architecture, schedule and range, and answers the same chunk after a load."""
    policy = _policy()
    identity = CheckpointIdentity(groups=("policy",), chunk_size=policy.chunk_size)
    path = save_checkpoint(tmp_path / "dp.pt", policy, identity=identity, training={"epochs": 1})
    from policy import load_checkpoint

    assert load_checkpoint(path)["model"] == "dp"
    loaded = load_policy(path)
    assert isinstance(loaded, DiffusionPolicy)
    assert loaded.config == policy.config
    assert loaded.normalizer.action_range is not None
    observation = {"policy": torch.randn(2, 5)}
    assert torch.equal(policy.act(observation), loaded.act(observation))


def test_a_checkpoint_that_names_a_model_nothing_builds_is_refused(tmp_path) -> None:
    """A name from a newer version, or from something else, is refused rather than guessed at."""
    policy = _policy()
    path = save_checkpoint(tmp_path / "dp.pt", policy)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload["model"] = "vla-9000"
    torch.save(payload, path)
    with pytest.raises(CheckpointMismatch) as error:
        load_policy(path)
    assert error.value.field == "model"
    assert "vla-9000" in str(error.value)


# ---------------------------------------------------------------------------- the runtime seam


class _FakeManager:
    """Serves one group of zeros; the controller reads the group's dim and the environment's width."""

    def __init__(self, num_envs: int) -> None:
        self.num_envs = int(num_envs)
        self.group_obs_dim = {"policy": (5,)}

    def compute_group(self, name: str) -> torch.Tensor:
        """Returns one row of zeros per environment."""
        return torch.zeros(self.num_envs, 5)


class _FakeEnv:
    """The surface a model controller touches: a width, a device, the group and the action manager."""

    def __init__(self, num_envs: int = 2) -> None:
        self.num_envs = int(num_envs)
        self.device = torch.device("cpu")
        self.observation_manager = _FakeManager(num_envs)
        self.action_manager = type("Actions", (), {"total_action_dim": 3})()


def test_a_diffusion_policy_drives_an_environment_through_the_controller() -> None:
    """The model policy seam needs nothing of the architecture: a chunk is replayed open loop, one row per step.

    Seven control steps of an eight-step chunk cost one plan, and the reset slice re-plans only its own rows — the same
    bargain every model makes, which is the point of the policy being a protocol rather than a base class.
    """
    policy = _policy()
    controller = ModelController(policy, groups=("policy",))
    env = _FakeEnv(num_envs=2)
    emitted = [controller.act(env) for _ in range(9)]
    assert controller.plans == 2 and controller.chunk_size == 8
    assert tuple(emitted[0].shape) == (2, 3)
    controller.reset(torch.tensor([0]))
    controller.act(env)
    assert controller.plans == 3, "the reset environment's chunk is dropped and the other's is kept"
