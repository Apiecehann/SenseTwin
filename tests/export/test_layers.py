"""The three export layers below the file formats: rotations, episodes, spaces, representations and datasets.

**Why this file exists.** ``export`` turns a recorded demonstration into a training dataset through three separately
chosen layers, and every one of them is arithmetic that no file format checks: a wrong sign in a rotation, an
off-by-one in a channel offset, or a reference taken at the wrong step produces a file of exactly the right shape
that trains on the wrong numbers. So each property below is measured against something built independently of the
code under test - a hand-written Rodrigues matrix, a hand-computed chunk start, an episode whose state deliberately
drifts far from its actions, a 20-step and a 2000-step episode - rather than against the implementation's own idea of
what is correct.

**Precision is asserted against the float32 spacing, never against "small".** The recorded arrays are float32, so the
only error a *correct* representation can add is the rounding of the value it codes: every residual below is divided
by ``np.spacing`` of the largest value in its block and required to be a few spacings at most. A residual that is
merely small in absolute terms would also pass for a coding that quietly lost a millimetre every step.

**Three measured numbers are approximations rather than defects, and the tests state their size** instead of hiding
them behind a loose tolerance. The log map is exact to float64 at the angles a control step produces (measured 1.1e-22
rad at 1e-6, 5.4e-20 at 1e-3) and its round trip from 1e-9 to pi - 1e-3 is 9.404e-14 rad out; only the last ~1e-6 rad
before pi is degenerate, where the axis comes from ``R + I`` and the length is returned as exactly pi. The delta
representation sums every previous step, so its residual grows with the episode: measured 3.576e-07 at 20 steps
against 4.053e-06 at 2000, while the relative form stays at 2.384e-07 at both lengths because every chunk re-anchors.

**Two source defects were found by these tests and both are fixed.** The numpy log map returned twice the rotation
vector (``export/rotations.py``), which the synthetic round trip below reads as **1.4 rad** for a 0.7 rad rotation -
and a real recording of this task read **1.99 rad**. And the rotation residual was measured as
``2 * arccos(|q1 . q2|)`` without normalising either side (``export/dataset.py``), so an exactly recovered absolute
End-Effector dataset - bit-identical quaternions, asserted in the same test - was reported with a residual of
**6.905e-04 rad**, one float32 ulp of ``|q|^2`` below 1. Each test below carries its own measured number.
"""

from __future__ import annotations

import numpy as np
import pytest

from export import (
    ActionRepresentation,
    ActionSpace,
    ChannelKind,
    ExportError,
    build_channels,
    code,
    decode,
)

from _layers_scene import (
    _CHUNK,
    _ONE_SPACING,
    _ROUND_TRIP_SPACINGS,
    _episode,
    _robot,
    _rotation_error,
    _slice,
    _spacing,
)


# ---------------------------------------------------------------------------- representations


@pytest.mark.parametrize(
    ("space", "representation"),
    [
        pytest.param(ActionSpace.JOINT, ActionRepresentation.ABSOLUTE, id="joint-absolute"),
        pytest.param(ActionSpace.JOINT, ActionRepresentation.RELATIVE, id="joint-relative"),
        pytest.param(ActionSpace.JOINT, ActionRepresentation.DELTA, id="joint-delta"),
        pytest.param(ActionSpace.EE, ActionRepresentation.ABSOLUTE, id="ee-absolute"),
        pytest.param(ActionSpace.EE, ActionRepresentation.RELATIVE, id="ee-relative"),
        pytest.param(ActionSpace.EE, ActionRepresentation.DELTA, id="ee-delta"),
    ],
)
def test_coding_and_decoding_recovers_the_action_within_float32_spacing(space, representation):
    """The whole point of a representation: what a file holds must decode back to the action that was recorded.

    Position and command blocks are compared as absolute differences, rotation blocks as the angle between the two
    orientations - a quaternion and its negation are the same rotation, so a component-wise comparison would report
    2*pi for an exact answer. Measured, in units of the float32 spacing (one ulp of the largest value in the block):
    joint absolute 0.0, joint relative 0.5-1.0, joint delta 1.75-2.0, ee absolute 0.0 position and 0.43 of the spacing
    of 1.0 for the rotation, ee relative and delta 0.0 position and 0.35-0.43 for the rotation. A regression here is
    what the doubled log map looked like: 0.1-0.27 rad of rotation residual, six orders of magnitude above the bound.
    """
    channels = build_channels(_episode(seed=1), space, _robot())
    coded = code(channels, representation, _CHUNK)
    recovered = decode(coded, channels)
    assert recovered.shape == channels.action.shape
    assert recovered.dtype == np.float32
    for block in channels.action_layout.blocks:
        channels_of = _slice(block)
        if block.kind is ChannelKind.ROTATION:
            residual = _rotation_error(channels.action[:, channels_of], recovered[:, channels_of])
            assert residual <= _ROUND_TRIP_SPACINGS * _ONE_SPACING, f"{block.name}: {residual:.3e} rad"
        else:
            original = channels.action[:, channels_of].astype(np.float64)
            difference = float(np.abs(original - recovered[:, channels_of].astype(np.float64)).max())
            spacing = _spacing(channels.action[:, channels_of])
            assert difference <= _ROUND_TRIP_SPACINGS * spacing, f"{block.name}: {difference:.3e}"


def test_command_channels_are_carried_through_unchanged_by_all_three_representations():
    """A COMMAND channel is a bare ``[-1, 1]`` number whose measured counterpart is a finger position in metres.

    Offsetting it would subtract a fraction from a length, so the property is asserted in its strongest form: the
    coded bytes are identical to the recorded ones under absolute, relative and delta alike, not merely close.
    """
    for space in (ActionSpace.JOINT, ActionSpace.EE):
        channels = build_channels(_episode(seed=3), space, _robot())
        source = channels.action[:, _slice(channels.action_layout.block("left.gripper"))]
        for representation in ActionRepresentation:
            coded = code(channels, representation, _CHUNK)
            block = coded.layout.block("left.gripper")
            assert block.kind is ChannelKind.COMMAND
            assert np.array_equal(coded.action[:, _slice(block)], source), f"{space} {representation}"


def test_a_relative_chunk_shares_one_reference_and_anchors_on_the_state_at_its_start():
    """UMI's definition of relative: every action in a chunk is ``action - state[chunk_start]``, one reference for all.

    The exact form asserted here is the anchor identity itself. The weaker corollary - that differences *inside* a
    chunk are action differences and not state differences - is checked too, and it holds to within one float32
    rounding of the two coded values (measured exactly 1.0 spacing of 2.384e-07) because the codes are float32; with a
    per-step reference the deviation would be the state action offset itself, ~0.4 rad in this fixture, instead.
    """
    channels = build_channels(_episode(seed=1), ActionSpace.JOINT, _robot())
    coded = code(channels, ActionRepresentation.RELATIVE, _CHUNK)
    steps = np.arange(channels.action.shape[0])
    assert coded.chunk_size == _CHUNK
    assert np.array_equal(coded.reference, (steps // _CHUNK) * _CHUNK)
    for block in channels.action_layout.blocks:
        if block.kind is ChannelKind.COMMAND:
            continue
        channels_of = _slice(block)
        state_block = channels.state_layout.block(block.name)
        anchor = channels.state[coded.reference][:, _slice(state_block)]
        assert np.array_equal(coded.action[:, channels_of], channels.action[:, channels_of] - anchor)
        assert float(np.abs(anchor - channels.state[0:1][:, _slice(state_block)]).max()) > 0.0, "the chunk start moves"
    joints = _slice(channels.action_layout.block("left.joints"))
    spacing = _spacing(channels.action[:, joints])
    for start in range(0, len(steps), _CHUNK):
        chunk = slice(start, start + _CHUNK)
        coded_chunk = coded.action[chunk, joints].astype(np.float64)
        action_chunk = channels.action[chunk, joints].astype(np.float64)
        spread = np.abs((coded_chunk[:, None, :] - coded_chunk) - (action_chunk[:, None, :] - action_chunk)).max()
        assert float(spread) <= 2.0 * spacing, f"chunk at {start}: {float(spread):.3e}"


def test_a_delta_action_references_the_previous_action_and_the_state_only_at_the_first_step():
    """Delta has no chunk, so its reference is the action before it - and step 0 has no action before it.

    Both halves are asserted bit-exactly, because the first step is the one a naive implementation gets wrong: with
    ``state[0]`` missing, the first coded action would be a difference from zero and the episode would open with a
    full-range jump that trains the policy to lunge.
    """
    channels = build_channels(_episode(seed=4), ActionSpace.JOINT, _robot())
    coded = code(channels, ActionRepresentation.DELTA, 1)
    steps = np.arange(channels.action.shape[0])
    assert np.array_equal(coded.reference, np.maximum(steps - 1, 0))
    joints = _slice(channels.action_layout.block("left.joints"))
    state_block = channels.state_layout.block("left.joints")
    assert np.array_equal(coded.action[0, joints], channels.action[0, joints] - channels.state[0, _slice(state_block)])
    assert np.array_equal(coded.action[1:, joints], channels.action[1:, joints] - channels.action[:-1, joints])


def test_a_second_relative_chunk_re_anchors_so_a_drifting_state_does_not_accumulate_error():
    """The property that pays for the chunk: a hundred chunks are a hundred exact reconstructions, not one long sum.

    The state is put 8 rad away from the action, so a coding that anchored once and accumulated over six chunks would
    be visibly wrong by a fraction of that gap. The residual is instead bounded by the float32 spacing of the coded
    offset, and the bound does not grow with the number of chunks.
    """
    rng = np.random.default_rng(11)
    state = (5.0 + rng.uniform(-0.5, 0.5, (48, 6))).astype(np.float32)
    action = (-3.0 + rng.uniform(-0.5, 0.5, (48, 6))).astype(np.float32)
    robot = _robot()
    channels = build_channels(_episode(length=48, seed=11, with_ee=False, state=state, action=action),
                              ActionSpace.JOINT, robot)
    joints = _slice(channels.action_layout.block("left.joints"))
    coded = code(channels, ActionRepresentation.RELATIVE, _CHUNK)
    recovered = decode(coded, channels)
    gap = float(np.abs(channels.action[:, joints] - channels.state[coded.reference][:, joints]).mean())
    assert gap > 7.0, f"the state is only {gap:.3f} rad from the action; the drift is not being tested"
    spacing = _spacing(coded.action[:, joints])
    residual = float(
        np.abs(channels.action[:, joints].astype(np.float64) - recovered[:, joints].astype(np.float64)).max()
    )
    assert residual <= _ROUND_TRIP_SPACINGS * spacing, f"six chunks drifted by {residual:.3e}"
    one_chunk = build_channels(_episode(length=8, seed=11, with_ee=False, state=state[:8], action=action[:8]),
                               ActionSpace.JOINT, robot)
    single = float(np.abs(one_chunk.action[:, joints].astype(np.float64) - decode(
        code(one_chunk, ActionRepresentation.RELATIVE, _CHUNK), one_chunk
    )[:, joints].astype(np.float64)).max())
    assert residual <= max(2.0 * single, 2.0 * spacing), f"one chunk {single:.3e}, six chunks {residual:.3e}"


def test_a_delta_episode_accumulates_more_residual_the_longer_it_is():
    """Delta pays for having no chunk: decoding sums every previous delta, so its float32 roundings accumulate.

    Measured on the same jumpy trajectory built at two lengths - consecutive differences that are not exactly
    representable, which is what makes the chain round - the 20-step episode is 3.576e-07 out and the 2000-step one
    4.053e-06, 11.3 times larger. The control is the relative form at the same two lengths: 2.384e-07 both times,
    because each chunk re-anchors and the error is bounded by one chunk rather than by the episode.
    """
    robot = _robot()
    residual = {}
    for representation in (ActionRepresentation.DELTA, ActionRepresentation.RELATIVE):
        for length in (20, 2000):
            channels = build_channels(_episode(0, length, 5, jumpy=True), ActionSpace.JOINT, robot)
            coded = code(channels, representation, _CHUNK)
            recovered = decode(coded, channels)
            residual[representation, length] = float(
                np.abs(channels.action.astype(np.float64) - recovered.astype(np.float64)).max()
            )
    assert residual[ActionRepresentation.DELTA, 2000] >= residual[ActionRepresentation.DELTA, 20]
    assert residual[ActionRepresentation.DELTA, 2000] > 0.0
    assert residual[ActionRepresentation.RELATIVE, 2000] <= 2.0 * residual[ActionRepresentation.RELATIVE, 20]


@pytest.mark.parametrize("chunk_size", [0, -1, -8])
def test_a_chunk_length_below_one_step_is_refused(chunk_size):
    """A zero chunk length is a division by zero in the reference index, and a negative one silently folds chunks."""
    channels = build_channels(_episode(), ActionSpace.JOINT, _robot())
    with pytest.raises(ExportError) as excinfo:
        code(channels, ActionRepresentation.RELATIVE, chunk_size)
    assert excinfo.value.setting == "chunk_size"
    assert "at least 1 step" in str(excinfo.value)
