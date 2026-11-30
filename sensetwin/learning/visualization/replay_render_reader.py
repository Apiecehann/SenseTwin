"""What a recording says about itself, read off the file and off the run that wrote it.

A replay is mostly a reader: it takes the recording's own channels, the columns its observation was concatenated from,
the camera schemas it holds frames of and the views its run *stated* when it kept none — and it copies them rather than
recomputing them. These functions are that half of the tool, beside the file whose ``main`` asks them.
"""

from __future__ import annotations

from typing import Mapping

from sensetwin.learning.export.episode import ObservationBlock
from sensetwin.learning.recording.reader import Recording
from sensetwin.learning.recording.schema import ROLE_OBSERVATION, ROLE_SCENE, RecordingError


def observation_blocks_of(recording: Recording) -> tuple[ObservationBlock, ...]:
    """Returns the observation blocks the recording's columns are, in the order they are concatenated.

    The recording names one channel per observation **term**, so its own schema is the vocabulary a rebuilt recorder
    needs. The observation is *copied* rather than recomputed: the recorded one is what the controller was handed, and
    a second read would be a second answer to a question the file already answered.

    Args:
        recording: The recording being replayed.

    Returns:
        One block per observation channel, in schema order.

    Raises:
        RecordingError: If an observation channel names no columns, which is an observation nobody could address.
    """
    blocks: list[ObservationBlock] = []
    for channel in recording.schema.channels:
        if channel.role != ROLE_OBSERVATION:
            continue
        if not channel.names:
            raise RecordingError(
                f"{channel.path} is an observation channel with no column names, so a replayed recording could not "
                f"say what its {channel.width} column(s) are"
            )
        blocks.append(ObservationBlock(name=channel.name, channels=tuple(channel.names)))
    return tuple(blocks)


def frame_views(recording: Recording) -> tuple[str, ...]:
    """Returns the views this recording keeps *frames* of, which is empty for a state-only collection.

    Not the same as the views its schema declares: a run that drew and stored nothing declares none either, while a
    state-only collection states the views it would have carried and keeps no frames of them. The second is what makes
    a two-step collect possible — the declaration is what the drawing pass rebuilds (`docs/02-tasks` §12).
    """
    return tuple(camera.view for camera in recording.schema.cameras)


def declared_views(recording: Recording) -> tuple[str, ...]:
    """Returns the views the *run* stated, whether or not it kept frames of them [-].

    Read from the run's own identity, where a state-only collection records them, because the recording's schema holds
    only what it stored: a collection that built no camera has no frames to declare a view by, and the views it *would*
    have carried are the whole point of drawing it again.
    """
    cameras = recording.identity.get("cameras")
    if not isinstance(cameras, Mapping):
        return ()
    return tuple(str(name) for name in (cameras.get("declared_views") or ()))


def pose_bodies(recording: Recording) -> tuple[str, ...]:
    """Returns the bodies whose pose this recording holds, in the order its schema states them.

    Args:
        recording: The recording being replayed.

    Returns:
        The body names.
    """
    return tuple(channel.name for channel in recording.schema.channels if channel.role == ROLE_SCENE)


def variant_tag(seed: int | None) -> str:
    """Returns the tag a variant's run directory carries.

    A name rather than an index, because it is the thing a reader later maps back to a draw: the seed *is* the variant,
    and two runs whose tags differ only by a number cannot be compared without finding the number's meaning.

    Args:
        seed: The appearance seed, or ``None`` for a variant that draws nothing.

    Returns:
        The tag.
    """
    return "replay-recorded-look" if seed is None else f"replay-look-{int(seed)}"


def frame_worlds(requested: str | None, num_envs: int, recording: Recording) -> tuple[int, int]:
    """Returns how many environments' frames a replay keeps, and which world the single-world path is of.

    The same two answers ``tools/run_task.frame_worlds`` gives: ``all`` is what a dataset needs, because one world's
    frames leave the other three quarters of a four-environment collection with no video, and the default is the
    recording's own choice so that a replay is shaped like the run it replays.

    Args:
        requested: What ``--video-env`` said, or ``None``.
        num_envs: The run's width.
        recording: The recording being replayed.

    Returns:
        ``(frame_envs, env_index)``.

    Raises:
        RecordingError: If the environment asked for is not one of the run's.
    """
    if requested is None:
        return int(recording.schema.frame_envs), int(recording.env_index)
    if str(requested).lower() == "all":
        return int(num_envs), int(recording.env_index)
    chosen = int(requested)
    if not 0 <= chosen < num_envs:
        raise RecordingError(
            f"--video-env is {chosen} and this recording holds {num_envs} environment(s), so there is no world whose "
            f"frames could be kept"
        )
    return 1, chosen
