"""The denoiser tier: two blocks, one contract, and a third that this file writes.

**Why this file exists.** `policy/denoisers.py` is the one place a diffusion model's horizon-mixing is chosen, and the
choice is by *name* — so what has to hold is that a name resolves, that a block answers in the shape the model hands it,
that a block which does not is refused rather than failing inside a matmul, and that a user's own block is an entry in the
registry rather than a branch in the model. The two that ship are checked for the two things a variation has to be: built
at the same width and depth so that swapping them varies one thing, and genuinely different functions rather than two names
for one network (`tests/policy/test_diffusion.py` measures the second and the parameter counts). The third block below is
the plumbing proof: a class in a test file, registered under an import path, carrying an *option* of its own, driven
through a whole model's `act` and its training forward.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from torch import nn  # noqa: E402

from policy import DENOISERS, DenoiserCfg, DiffusionConfig, DiffusionPolicy, Normalizer  # noqa: E402
from policy.denoisers import (  # noqa: E402
    Denoiser,
    UNetDenoiser,
    ViTDenoiser,
    build_denoiser,
    denoiser_names,
    register_denoiser,
    resolve_denoiser,
)


def _normalizer(observation_dim: int = 5, action_dim: int = 3) -> Normalizer:
    """Returns a normaliser that states a range, which is what a sampler needs."""
    return Normalizer(
        torch.zeros(observation_dim),
        torch.ones(observation_dim),
        torch.zeros(action_dim),
        torch.ones(action_dim),
        -1.5 * torch.ones(action_dim),
        1.5 * torch.ones(action_dim),
    )


class _Echo(Denoiser):
    """A block in this test's file: it mixes nothing, and reads one option of its own.

    The point of it is `options`: a user's block states constructor arguments of its own on the configuration, which is
    what neither block that ships takes. `scale` is applied to the chunk, and the condition's first channel is broadcast
    into every step, so the block is a function of both things the model hands it.
    """

    def __init__(self, config: DenoiserCfg, action_dim: int, chunk_size: int, condition_dim: int) -> None:
        super().__init__()
        self.width = int(config.width)
        self.depth = int(config.depth)
        self.action_dim = int(action_dim)
        self.chunk_size = int(chunk_size)
        self.scale = float(config.option_map().get("scale", 1.0))
        self.bias = nn.Parameter(torch.zeros(self.action_dim))

    def forward(self, sample: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """Returns the chunk scaled, biased and lifted by the condition's first channel."""
        return sample * self.scale + self.bias.reshape(1, -1, 1) + condition[:, :1].reshape(-1, 1, 1)


# ---------------------------------------------------------------------------- the two that ship, by name


def test_the_two_that_ship_are_the_registry_and_are_named_without_a_colon() -> None:
    """``unet`` and ``vit``: a word a configuration and a flag state, and the classes that build them."""
    assert denoiser_names() == ("unet", "vit")
    assert DENOISERS == {"unet": UNetDenoiser, "vit": ViTDenoiser}
    for name in denoiser_names():
        assert ":" not in name, "a colon would make a registered name ambiguous with the import-path form"


def test_a_name_nothing_builds_is_refused_by_name() -> None:
    """An unknown word, an import path that does not resolve, and a callable of the wrong arity are three refusals."""
    with pytest.raises(ValueError, match="unknown denoiser"):
        resolve_denoiser("diffusion-transformer")
    with pytest.raises(ValueError, match="does not define"):
        resolve_denoiser("policy.denoisers:NothingAtAll")
    with pytest.raises(ValueError, match="both halves"):
        resolve_denoiser("policy.denoisers:")
    with pytest.raises(ValueError, match="could not be built"):
        # Callable, resolvable, and not a builder: the call itself reports the arity, and the refusal names the tier.
        build_denoiser(DenoiserCfg(name="policy.denoisers:denoiser_names"), 3, 8, 4)


def test_a_name_that_is_taken_is_not_shadowed_silently(monkeypatch) -> None:
    """Registering over a name is a decision, and the registry says which one it made."""
    monkeypatch.setitem(DENOISERS, "taken", UNetDenoiser)
    with pytest.raises(ValueError, match="already registered"):
        register_denoiser("taken", ViTDenoiser)
    register_denoiser("taken", ViTDenoiser, replace=True)
    assert DENOISERS["taken"] is ViTDenoiser
    with pytest.raises(ValueError, match="non-empty and has no colon"):
        register_denoiser("with:colon", ViTDenoiser)
    with pytest.raises(ValueError, match="callable"):
        register_denoiser("ok", "not a builder")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------- what a block has to answer


class _Unshaped(Denoiser):
    """A block that declares no width and no depth: the two facts the model reads the condition against."""

    def __init__(self, config: DenoiserCfg, action_dim: int, chunk_size: int, condition_dim: int) -> None:
        super().__init__()

    def forward(self, sample: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """Returns the chunk unchanged."""
        return sample


class _Fixed(Denoiser):
    """A block that declares a shape of its own: eight wide and three deep whatever the configuration said."""

    def __init__(self, config: DenoiserCfg, action_dim: int, chunk_size: int, condition_dim: int) -> None:
        super().__init__()
        self.width = 8
        self.depth = 3

    def forward(self, sample: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """Returns the chunk unchanged."""
        return sample


def test_a_block_that_does_not_answer_in_the_shape_it_declares_is_refused(monkeypatch) -> None:
    """The check is the reason to build through the tier rather than call a builder directly.

    Three ways a user's block is wrong and none of which a forward pass reports usefully: it is not a :class:`Denoiser`
    at all, it declares no width, or its declared width or depth is not the configuration's — which would have the model
    build a condition of one size and hand it to a block computing in another.
    """
    monkeypatch.setitem(DENOISERS, "plain", lambda config, action_dim, chunk_size, condition_dim: nn.Linear(1, 1))
    with pytest.raises(ValueError, match="rather than a Denoiser"):
        build_denoiser(DenoiserCfg(name="plain"), 3, 8, 4)
    monkeypatch.setitem(DENOISERS, "unshaped", _Unshaped)
    with pytest.raises(ValueError, match="computes at width 0"):
        build_denoiser(DenoiserCfg(name="unshaped", width=16), 3, 8, 4)
    monkeypatch.setitem(DENOISERS, "fixed", _Fixed)
    with pytest.raises(ValueError, match="states 32"):
        build_denoiser(DenoiserCfg(name="fixed", width=32, depth=3), 3, 8, 4)
    with pytest.raises(ValueError, match="deep and its configuration states 2"):
        build_denoiser(DenoiserCfg(name="fixed", width=8, depth=2), 3, 8, 4)
    assert build_denoiser(DenoiserCfg(name="fixed", width=8, depth=3), 3, 8, 4).depth == 3, "the control"


@pytest.mark.parametrize("name", ["unet", "vit"])
def test_a_block_that_takes_no_options_refuses_one(name: str) -> None:
    """A block with constructor arguments of its own is named by import path; neither of the two silently drops one."""
    with pytest.raises(ValueError, match="reads no options"):
        build_denoiser(DenoiserCfg(name=name, width=16, depth=2, options={"dropout": 0.1}), 3, 8, 4)


def test_the_contract_is_a_chunk_and_a_condition_in_and_a_chunk_out() -> None:
    """Both blocks read ``(batch, action_dim, chunk)`` with the action axis first and answer the same shape.

    The layout is the convolution's — it mixes along the horizon, so the horizon is the last axis — and it is the
    transformer's too, because the two are the same tier's blocks. Stated once here so that a swap cannot change it.
    """
    for name in denoiser_names():
        config = DenoiserCfg(name=name, width=16, depth=2, heads=4)
        block = build_denoiser(config, 3, 8, 12)
        sample = torch.randn(2, 3, 8)
        answer = block(sample, torch.randn(2, 12))
        assert tuple(answer.shape) == (2, 3, 8), name


# ---------------------------------------------------------------------------- a user's own, end to end


def test_a_user_s_own_denoiser_is_an_entry_and_a_whole_model_runs_on_it() -> None:
    """The plumbing proof: a class in this file, named by import path, with an option of its own, in a real model.

    It is registered by no one — the configuration names ``tests.policy.test_denoisers:_Echo`` — so this is the import-path
    form and not the registry, and the option it states has to have landed on the object or the run's ``model.json`` would
    describe a network nobody built. Both of the model's calls are driven: the training forward, with a demonstrated chunk
    and its padding mask, and ``act``, which is the ladder of :attr:`DiffusionPolicy.inference_steps` calls.

    The class is compared by name rather than by identity, and that is not a gap: this file is imported by the runner under
    one name and by the import path under another, so the two module objects hold two equal classes — the blocks that ship
    are compared by identity in the test above, where there is one module.
    """
    name = "tests.policy.test_denoisers:_Echo"
    assert resolve_denoiser(name).__name__ == "_Echo"
    config = DiffusionConfig(
        observation_dim=5,
        action_dim=3,
        chunk_size=8,
        denoiser=DenoiserCfg(name=name, width=16, depth=2, options={"scale": 2.0}),
        embed_dim=8,
        diffusion_steps=8,
        inference_steps=8,
    )
    torch.manual_seed(0)
    policy = DiffusionPolicy(config, _normalizer(), groups=("policy",))
    assert isinstance(policy.model.denoiser, Denoiser) and type(policy.model.denoiser).__name__ == "_Echo"
    assert policy.model.denoiser.scale == 2.0, "the option a user's block states reached its constructor"
    observation = {"policy": torch.randn(2, 5)}
    answer = policy.act(observation)
    assert tuple(answer.shape) == (2, 8, 3)
    terms = policy(
        observation,
        actions=torch.randn(2, 8, 3),
        is_pad=torch.zeros(2, 8, dtype=torch.bool),
    )
    assert set(terms) == {"loss", "mse"} and float(terms["loss"].detach()) > 0.0
    assert config.denoiser.describe() == "tests.policy.test_denoisers:_Echo:16x2[scale=2.0]"


# ---------------------------------------------------------------------------- the configuration


@pytest.mark.parametrize(
    ("fields", "fragment"),
    [
        ({"name": ""}, "names its block"),
        ({"width": 0}, "width is positive"),
        ({"depth": 0}, "depth is positive"),
        ({"n_groups": 0}, "n_groups is positive"),
        ({"heads": 0}, "heads is positive"),
        ({"options": {"": 1}}, "option needs a name"),
    ],
)
def test_a_denoiser_configuration_that_cannot_exist_is_refused(fields: dict[str, object], fragment: str) -> None:
    """The tier's own facts about its own fields, refused where the configuration is built.

    What relates two fields is not here — a window's parity, a horizon's halving, a width's divisibility into heads — but
    in the block those fields belong to (`build_denoiser`), which is the same division of labour as the encoder tier's.
    """
    with pytest.raises(ValueError) as error:
        DenoiserCfg(**fields)
    assert fragment in str(error.value), str(error.value)


def test_the_configuration_says_what_it_is_in_one_line() -> None:
    """``describe`` is what a run's log line and its ``model.json`` hold, so it names the block and what is not default."""
    assert DenoiserCfg().describe() == "unet:256x3", "the published U-Net's shape is the tier's own default"
    assert DenoiserCfg(name="vit", width=256, depth=8, heads=4).describe() == "vit:256x8[heads=4]"
    assert DenoiserCfg(name="unet", width=64, kernel_size=3, n_groups=4).describe() == "unet:64x3[kernel=3, groups=4]"
    assert DenoiserCfg(name="vit", options={"dropout": 0.1}).describe() == "vit:256x3[dropout=0.1]"


def test_a_denoiser_configuration_round_trips_through_its_dictionary() -> None:
    """Every field survives the dictionary a checkpoint stores, options as an object, including a user's block by path."""
    config = DenoiserCfg(
        name="tests.policy.test_denoisers:_Echo",
        width=64,
        depth=2,
        kernel_size=3,
        n_groups=4,
        heads=4,
        options={"scale": 2.0},
    )
    payload = config.to_dict()
    assert payload["options"] == {"scale": 2.0}
    assert DenoiserCfg.from_dict(payload) == config
    assert DenoiserCfg.from_dict({}) == DenoiserCfg(), "an absent denoiser is the published U-Net and not an error"
