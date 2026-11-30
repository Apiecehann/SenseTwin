"""The assembled dataset: its row counts, its metadata, and the residual it records for its own coding.

The reconstruction keys and the exact-recovery case are read here against measurements the cases state, because a
dataset's residual is the only number that says whether its coding lost anything."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from export import (
    ActionRepresentation,
    ActionSpace,
    ChannelKind,
    ExportError,
    build_channels,
    build_dataset,
    code,
    decode,
)

from _layers_scene import (
    _CHUNK,
    _episode,
    _robot,
    _slice,
)


# ---------------------------------------------------------------------------- datasets


def test_a_dataset_needs_at_least_one_episode():
    """Every count and every metadata field of a dataset is derived from its rows, so an empty one has no meaning."""
    with pytest.raises(ExportError) as excinfo:
        build_dataset([], _robot(), ActionSpace.JOINT, ActionRepresentation.ABSOLUTE)
    assert excinfo.value.setting == "episodes"
    assert "at least one episode" in str(excinfo.value)


def test_episodes_recorded_at_different_rates_are_refused():
    """A dataset has one ``fps``, so two rates would make every timestamp in it a lie rather than an average."""
    episodes = [_episode(0, 20, 1), replace(_episode(1, 20, 2), fps=60.0)]
    with pytest.raises(ExportError) as excinfo:
        build_dataset(episodes, _robot(), ActionSpace.JOINT, ActionRepresentation.ABSOLUTE)
    assert excinfo.value.setting == "fps"
    assert "30.0" in str(excinfo.value) and "60.0" in str(excinfo.value)


@pytest.mark.parametrize(
    ("space", "expected"),
    [
        (
            ActionSpace.JOINT,
            {"left.joints:abs", "left.gripper:abs", "right.joints:abs", "right.gripper:abs"},
        ),
        (
            ActionSpace.EE,
            {
                "left.ee_position:abs",
                "left.ee_rotation:rad",
                "left.gripper:abs",
                "right.ee_position:abs",
                "right.ee_rotation:rad",
                "right.gripper:abs",
            },
        ),
    ],
)
def test_the_reconstruction_records_one_key_per_action_block_and_unit(space, expected):
    """The residual travels with the data, so its keys have to say which block and which unit each number is in.

    ``abs`` for a position, a metric length or a bare command number; ``rad`` for an orientation, because a quaternion
    and its negation are the same rotation and a component-wise difference would report 2*pi for an exact dataset.
    """
    dataset = build_dataset([_episode(seed=1)], _robot(), space, ActionRepresentation.RELATIVE, chunk_size=_CHUNK)
    assert set(dataset.reconstruction) == expected
    assert len(dataset.reconstruction) == len(dataset.action_layout.blocks)
    for block in dataset.action_layout.blocks:
        unit = "rad" if block.kind is ChannelKind.ROTATION else "abs"
        value = dataset.reconstruction[f"{block.name}:{unit}"]
        assert isinstance(value, float) and value >= 0.0


def test_an_exactly_recovered_absolute_ee_rotation_is_reported_as_zero_residual():
    """A bit-identical round trip must not be charged for the instrument's own rounding.

    The absolute End-Effector action is the recorded quaternion itself, so the decoded block is asserted bit-identical
    first, and the residual is then bounded by what a float32 quaternion can even express rather than by an angle the
    coding did not produce. Two versions of this measurement were wrong before it was right, each by a **measured**
    false positive on data whose residual is zero: without normalising, ``|q|^2`` of a float32 unit quaternion being
    one ulp below 1 reads as **6.905e-04 rad**; and normalising *in float32*, the norm keeps the instrument's own
    rounding - a stored quaternion of norm 1.00000038 reads as **9.766e-04 rad** against itself. Both are ~20 float32
    spacings, which is enough to hide a real regression underneath them.
    """
    dataset = build_dataset(
        [_episode(seed=1)], _robot(), ActionSpace.EE, ActionRepresentation.ABSOLUTE, chunk_size=_CHUNK
    )
    channels = build_channels(_episode(seed=1), ActionSpace.EE, _robot())
    recovered = decode(code(channels, ActionRepresentation.ABSOLUTE, _CHUNK), channels)
    rotation = _slice(channels.action_layout.block("left.ee_rotation"))
    assert np.array_equal(channels.action[:, rotation], recovered[:, rotation])
    # One float32 ulp of a unit quaternion is 1.19e-07 and the angle it can express is 2*asin(ulp/2) = 1.19e-07 rad.
    assert dataset.reconstruction["left.ee_rotation:rad"] <= np.float32(1.19e-07)


def test_the_task_index_names_each_distinct_task_in_first_seen_order():
    """The index is what a training row carries instead of the description, so its order has to be reproducible."""
    episodes = [
        _episode(0, 20, 1, task="move cup"),
        _episode(1, 20, 2, task="open drawer"),
        _episode(2, 20, 3, task="move cup"),
    ]
    dataset = build_dataset(episodes, _robot(), ActionSpace.JOINT, ActionRepresentation.ABSOLUTE)
    assert dataset.tasks == ("move cup", "open drawer")
    assert dataset.task_index("move cup") == 0
    assert dataset.task_index("open drawer") == 1
    assert (dataset.num_episodes, dataset.num_frames, dataset.fps) == (3, 60, 30.0)
    with pytest.raises(ValueError):
        dataset.task_index("absent task")
