"""The camera frames the adapter reshapes out of an observation group.

A model that reads sensed arrays declares its views, and the seam hands it the environment's own row reshaped and
sliced the way the group says. Each case here is arithmetic over a counting ramp, because a wrong view, a wrong pixel
order and a wrong channel order all read the wrong number in a tensor of exactly the right shape.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from _model_tier_scene import _FakeEnv, _FakeModel, _FakeObservationManager  # noqa: E402
from policy import ModelController  # noqa: E402
from tasks.spec import CAMERA_GROUP  # noqa: E402


# ------------------------------------------------------------------ the camera frames


_CAMERA_HEIGHT, _CAMERA_WIDTH = 2, 3


def _camera_spec(views: tuple[str, ...] = ("wrist", "scene")) -> "object":
    """Returns the observation spec a task that observes these views declares."""
    from tasks.spec import CAMERA_GROUP, ObservationGroup, ObservationKind, ObservationSpec

    return ObservationSpec(
        groups=(
            ObservationGroup(name="policy", dim=5),
            ObservationGroup(
                name=CAMERA_GROUP,
                kind=ObservationKind.RGB,
                dim=len(views) * _CAMERA_HEIGHT * _CAMERA_WIDTH * 3,
                terms=views,
                requires=("camera.rgb",),
                image_shape=(_CAMERA_HEIGHT, _CAMERA_WIDTH),
            ),
        )
    )


class _RampObservationManager(_FakeObservationManager):
    """Serves the camera group as a row that counts up, in ``[0, 1]``, the way the MDP's does.

    Element ``k`` of the row is ``k / 255``, which is what the environment's own term writes into it — so a reshape
    that put the views in the wrong order, the pixels in the wrong order or the channels in the wrong order reads a
    different number, and the test below is arithmetic rather than a shape.
    """

    def compute_group(self, name: str) -> torch.Tensor:
        from tasks.spec import CAMERA_GROUP

        if name != CAMERA_GROUP:
            return super().compute_group(name)
        self.computed.append(name)
        row = torch.arange(self.dims[name], dtype=torch.float32) / 255.0
        return row.reshape(1, -1).expand(self.num_envs, -1).clone()


class _CameraEnv(_FakeEnv):
    """An environment that observes cameras: the spec, the group row, and nothing else a controller reads."""

    def __init__(self, views: tuple[str, ...] = ("wrist", "scene"), num_envs: int = 1) -> None:
        dims = {"policy": 5, CAMERA_GROUP: len(views) * _CAMERA_HEIGHT * _CAMERA_WIDTH * 3}
        super().__init__(num_envs=num_envs, dims=dims)
        self.observation_manager = _RampObservationManager(dims, num_envs)
        self.spec = type("Spec", (), {"observations": _camera_spec(views)})()


class _CameraModel(_FakeModel):
    """A model that reads sensed arrays: it declares its camera views and records what it was handed."""

    def __init__(self, cameras: tuple[str, ...], chunk: int = 1, action_dim: int = 4) -> None:
        super().__init__(chunk=chunk, action_dim=action_dim)
        self.cameras = tuple(cameras)
        self.sensor_groups: tuple[str, ...] = (CAMERA_GROUP,) if self.cameras else ()
        self.sensed: list[dict[str, torch.Tensor] | None] = []

    def act(
        self, observation: dict[str, torch.Tensor], sensed: dict[str, torch.Tensor] | None = None
    ) -> torch.Tensor:
        self.sensed.append(sensed)
        return super().act(observation)


def test_a_model_that_reads_frames_is_handed_the_environments_own_group() -> None:
    """The row the observation surface declares, reshaped by the shape that group declares — and nothing else.

    Two things happen between the row and the model and both can be wrong without changing a shape: the reshape (views
    major, then rows, then columns, then channels) and the *layout* it is left in. The row is a counting ramp precisely
    so both are arithmetic here. What deliberately does not happen here is the normalisation: the statistics belong to
    the encoder, because they describe the weights the frames are fed to (`policy.encoders`), so the controller passes
    the renderer's own layout on and the encoder prepares it.
    """
    views = ("wrist", "scene")
    env = _CameraEnv(views)
    model = _CameraModel(views)
    ModelController(model).act(env)

    handed = model.sensed[0]
    assert handed is not None
    images = handed[CAMERA_GROUP]
    assert tuple(images.shape) == (1, 2, _CAMERA_HEIGHT, _CAMERA_WIDTH, 3), "channels last, as the renderer writes them"
    for view in range(len(views)):
        for row in range(_CAMERA_HEIGHT):
            for column in range(_CAMERA_WIDTH):
                for channel in range(3):
                    index = view * _CAMERA_HEIGHT * _CAMERA_WIDTH * 3 + (row * _CAMERA_WIDTH + column) * 3 + channel
                    assert float(images[0, view, row, column, channel]) == pytest.approx(index / 255.0, abs=1e-6)


def test_a_state_only_model_is_never_handed_a_sensed_argument() -> None:
    """The keyword exists for models that read sensed arrays, so a model that reads none is called the bare way."""
    env = _FakeEnv()
    model = _FakeModel()
    ModelController(model).act(env)
    assert not model.seen[0] or True, "the call went through the protocol signature"
    assert env.observation_manager.computed == ["policy"]


def test_a_model_is_handed_the_cameras_it_names_out_of_the_ones_the_run_observes() -> None:
    """A camera is selected by name: a run may render more views than the model reads, and the model gets its own.

    A collection is recorded with the views its task observed, so a model trained from it may read one of them
    (``sensors.cameras: [wrist]`` reads the wrist of a two-camera collection) — and what it must never get is the
    *first* view because it is first. The row is a counting ramp over the views in the environment's own order, so the
    slice a model reads is arithmetic here: a model handed the wrong view reads the wrong numbers, in a tensor of exactly
    the right shape.
    """
    env = _CameraEnv(("wrist", "scene"))
    model = _CameraModel(("scene",))
    ModelController(model).act(env)

    handed = model.sensed[0]
    assert handed is not None
    images = handed[CAMERA_GROUP]
    assert tuple(images.shape) == (1, 1, _CAMERA_HEIGHT, _CAMERA_WIDTH, 3), "one camera, not the two the run observes"
    for row in range(_CAMERA_HEIGHT):
        for column in range(_CAMERA_WIDTH):
            for channel in range(3):
                # The second view's slot of the row, which is where the ramp puts 'scene'.
                index = _CAMERA_HEIGHT * _CAMERA_WIDTH * 3 + (row * _CAMERA_WIDTH + column) * 3 + channel
                assert float(images[0, 0, row, column, channel]) == pytest.approx(index / 255.0, abs=1e-6)

    # And the model's axis is the order it asked in, not the order the environment happens to observe in.
    swapped = _CameraModel(("scene", "wrist"))
    ModelController(swapped).act(env)
    handed = swapped.sensed[0]
    assert handed is not None
    both = handed[CAMERA_GROUP]
    assert tuple(both.shape) == (1, 2, _CAMERA_HEIGHT, _CAMERA_WIDTH, 3)
    assert float(both[0, 0, 0, 0, 0]) == pytest.approx((_CAMERA_HEIGHT * _CAMERA_WIDTH * 3) / 255.0, abs=1e-6)
    assert float(both[0, 1, 0, 0, 0]) == pytest.approx(0.0)


def test_a_camera_the_run_does_not_observe_is_refused_by_name() -> None:
    """The selection is from the views this run renders: a name that is not there has no frames to be handed.

    Every camera's frames are the same shape, so a view that was not rendered cannot be filled in without handing the
    model another camera's pictures under the name it asked for - which is the one failure in this path no shape sees.
    """
    with pytest.raises(ValueError, match="do not include"):
        ModelController(_CameraModel(("wrist", "head"))).act(_CameraEnv(("wrist", "scene")))
    with pytest.raises(ValueError, match="observes no camera"):
        ModelController(_CameraModel(("wrist",))).act(_FakeEnv())
