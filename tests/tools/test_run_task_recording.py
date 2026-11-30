"""What a recording keeps and what its own statements are: the frames, their worlds and the state groups.

These are the decisions a run makes before it is stepped - which modes keep frames when nothing is said, which worlds a
`--video-env` names, what the recording's line counts and which groups a task's spec declares as its observation
surface - so every case here is answerable from the arguments and a spec, and none of them builds a scene.
"""

from __future__ import annotations

import pytest

pytest.importorskip("isaaclab")

from tools.run_task import (  # noqa: E402
    frame_worlds,
    recording_line,
    records_frames,
    state_groups,
)


def test_the_frame_default_follows_the_mode() -> None:
    """Collect and eval are the runs whose point is what a model sees; smoke is the loop that proves it steps."""
    assert records_frames("collect", None) is True
    assert records_frames("eval", None) is True
    assert records_frames("smoke", None) is False
    # And an explicit flag wins in both directions, including turning frames *on* for the smoke loop.
    assert records_frames("smoke", True) is True
    assert records_frames("eval", False) is False


def test_the_frames_can_be_kept_for_every_world(tmp_path: Path) -> None:
    """`all` is what a dataset needs: its episodes come from every environment, and LeRobot wants a video for each."""
    assert frame_worlds("all", 4) == (0, 4)
    assert frame_worlds("ALL", 4) == (0, 4)
    assert frame_worlds("2", 4) == (2, 1), "one world is the ordinary case, and it is the world a plan is of too"
    assert frame_worlds(0, 4) == (0, 1)
    with pytest.raises(ValueError, match="neither an environment index nor 'all'"):
        frame_worlds("every", 4)
    with pytest.raises(ValueError, match="not an environment index"):
        frame_worlds("-1", 4)


def test_the_recording_line_names_every_world_it_counted_frames_of() -> None:
    """The frame count is one per view per *recorded world*, so the line has to say which worlds it counted.

    ``--video-env N`` writes one world's frames and ``--video-env all`` writes every world's, and both report their
    number in the same sentence. Naming the one world a diagnostic is scoped to while counting all of them reports a
    number the file does not hold under that name: 51,072 frames "of environment 0" is not a recording of one world.
    """
    manifest = {
        "file": "recording.rrd",
        "bytes": 1_000_000,
        "rows": 3,
        "episodes": 1,
        "successes": 0,
        "frames": 6,
        "frame_envs": 1,
        "env_index": 0,
        "frame_encoding": "jpeg",
    }
    assert "6 frame(s) of environment 0" in recording_line(manifest)
    assert "6 frame(s) of 3 environments" in recording_line(dict(manifest, frame_envs=3))
    without = recording_line(dict(manifest, frames=0, frame_envs=3))
    assert "no frames" in without and "environment" not in without


def test_a_recording_carries_the_state_groups_its_task_declares():
    """The observation surface is the task's own, so no run states a group list and none can hold a surface its task is not.

    The groups are read off the *built* spec rather than passed in, which is what makes a collection carry `privileged`
    without being asked: the task config declares the surface (`docs/10-export` §6b). A camera is a kind and not a state
    group, so an observed view's frames are recorded as frames and a dataset takes them from the recording as pictures.
    An environment that publishes no spec declares nothing, and a recording of it holds no observation rather than a
    group nobody declared.
    """
    from types import SimpleNamespace

    from tasks.spec import ObservationGroup, ObservationKind, ObservationSpec

    spec = ObservationSpec(
        groups=(
            ObservationGroup(name="policy", kind=ObservationKind.STATE, dim=3),
            ObservationGroup(name="privileged", kind=ObservationKind.STATE, dim=2),
            ObservationGroup(name="camera", kind=ObservationKind.RGB, dim=12, image_shape=(2, 2)),
        )
    )

    assert state_groups(SimpleNamespace(spec=SimpleNamespace(observations=spec))) == ("policy", "privileged"), (
        "the task's own order, and a camera group is not a state group"
    )
    assert state_groups(SimpleNamespace(spec=None)) == (), "no spec, no surface"
