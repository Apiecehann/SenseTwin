"""The camera frames a dataset holds, and the refusal a camera selection meets.

:class:`Frames` is an index into the dataset's own video arrays rather than a second copy of them, and
:func:`frames_from` is where a selected view is read by name: a dataset that kept no frames, or kept one view at
another size, is refused there with a message saying where the frames live. It is separate from the samples because
a training set's pictures are gathered per batch and never stacked (:mod:`policy.data_samples`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from sensetwin.learning.export.dataset import Dataset


@dataclass(frozen=True, slots=True)
class Frames:
    """The camera frames a dataset holds, **read per batch and never stacked**.

    A frame is a thousand times the numbers a row carries — 480 x 270 x 3 bytes against 27 floats — so a training run
    that materialised every frame of every episode would hold gigabytes for a collection of a few dozen: 64 episodes of
    660 control steps and two views is **21 GB** of uint8. The dataset already holds them (`Row.video`, decoded by the
    reader), so this is an *index* into those arrays rather than a second copy of them, and a batch is the largest thing
    that is ever built (`Batch.images`, one batch at a time).

    Attributes:
        views: Camera names, in the order a model's camera axis is in. This is the selection, not the dataset's list.
        episodes: One mapping per episode, in the dataset's row order: view name to ``(T, height, width, 3)`` uint8.
            Every episode carries every selected view — a dataset whose episodes disagree is refused where this is built,
            because a batch mixing them would be a batch with a hole in it.
        shape: ``(height, width)`` of one frame [px]. One shape for every view: a model's image tensor stacks its
            cameras, so two sizes are two image inputs.
    """

    views: tuple[str, ...]
    episodes: tuple[Mapping[str, np.ndarray], ...]
    shape: tuple[int, int]

    @property
    def num_cameras(self) -> int:
        """Cameras per frame [-]. """
        return len(self.views)

    def take(self, episodes: torch.Tensor, steps: torch.Tensor) -> torch.Tensor:
        """Returns the frames of the named samples.

        Args:
            episodes: ``(B,)`` int64 episode indices, in this object's own numbering.
            steps: ``(B,)`` int64 step-within-episode of each sample.

        Returns:
            ``(B, cameras, height, width, 3)`` uint8, on the CPU — one tensor per batch, gathered here and nowhere
            else.
        """
        height, width = self.shape
        gathered = np.empty((len(steps), self.num_cameras, height, width, 3), dtype=np.uint8)
        for row in range(len(steps)):
            episode, step = int(episodes[row]), int(steps[row])
            for index, view in enumerate(self.views):
                gathered[row, index] = self.episodes[episode][view][step]
        return torch.from_numpy(gathered)

    def subset(self, episodes: torch.Tensor) -> "Frames":
        """Returns the same views over a subset of the episodes, renumbered to the subset's own order.

        Args:
            episodes: ``(E,)`` int64 episode indices into this object's episodes, in the order they should appear.

        Returns:
            The subset, whose episode numbering is the subset's own.
        """
        return Frames(
            views=self.views,
            episodes=tuple(self.episodes[int(index)] for index in episodes),
            shape=self.shape,
        )

    def summary(self) -> dict[str, Any]:
        """Returns the frames' shape as a JSON-able dictionary."""
        return {
            "cameras": list(self.views),
            "height": int(self.shape[0]),
            "width": int(self.shape[1]),
            "episodes": len(self.episodes),
        }


def frames_from(dataset: Dataset, views: Sequence[str]) -> Frames:
    """Returns the frames a dataset holds for a set of camera views, or refuses by name.

    A dataset holds pictures only where the *recording* it came from did: every format carries them
    (`export.writers.DatasetWriter.carries_videos`), and a dataset built without asking for the frames - or from a run
    that kept none - is one that says so in its manifest rather than a file with a hole in it. So this is the refusal a
    run meets when it selects a camera from a dataset that has none, and it names where the frames are.

    Args:
        dataset: The dataset, as :func:`export.read_dataset` returned it.
        views: Camera names to select, in the order the model's camera axis should be in.

    Returns:
        The frames.

    Raises:
        ValueError: If the dataset carries no frames at all, does not carry one of the views, carries them at two
            resolutions (a model's image tensor stacks its cameras, so they have to be one size), or an episode is
            missing a view the first episode has.
    """
    raw = [f"camera:{view}" for view in views]
    if raw and any(key in row.sensed for row in dataset.rows for key in raw):
        episodes = []
        sizes = set()
        for row in dataset.rows:
            held = {}
            for view, key in zip(views, raw, strict=True):
                if key not in row.sensed:
                    raise ValueError(f"episode {row.index} lacks required raw camera {view}")
                series = row.sensed[key]
                if not np.all(series.timing[:, 3] == 1):
                    raise ValueError(f"camera {view} has unavailable required samples")
                values = series.values
                if values.shape[0] != row.length or values.shape[-1] != 3 or values.dtype != np.uint8:
                    raise ValueError(f"camera {view} has invalid RGB shape/dtype")
                sizes.add(values.shape[1:3])
                held[view] = values
            episodes.append(held)
        if len(sizes) != 1:
            raise ValueError("raw cameras do not share one image shape")
        return Frames(tuple(views), tuple(episodes), tuple(sizes.pop()))
    available = tuple(dataset.videos)
    if not available:
        raise ValueError(
            f"this dataset carries no camera frames, so {list(views)} cannot be selected: the frames live in the "
            f"recording that was converted, and a dataset holds them when the conversion asked for them "
            f"(docs/10-export §5). Convert with the frames, or train on state columns"
        )
    missing = [view for view in views if view not in available]
    if missing:
        raise ValueError(
            f"this dataset carries frames of {list(available)}, which do not include {missing}; a camera a task did "
            f"not record is one no dataset of that recording holds"
        )
    sizes = {dataset.video_layout[view] for view in views}
    if len(sizes) != 1:
        raise ValueError(
            f"the selected cameras are recorded at different sizes ({sorted(sizes)}); a model's image tensor stacks "
            f"its cameras into one (cameras, 3, height, width), so they have to share a resolution"
        )
    episodes: list[Mapping[str, np.ndarray]] = []
    for row in dataset.rows:
        held = dict(row.video or {})
        absent = [view for view in views if view not in held]
        if absent:
            raise ValueError(
                f"episode {row.index} of this dataset carries no frames for {absent}; a dataset whose episodes "
                f"disagree about their cameras is one a batch cannot be built from"
            )
        episodes.append({view: np.asarray(held[view]) for view in views})
    height, width = dataset.video_layout[views[0]]
    return Frames(views=tuple(views), episodes=tuple(episodes), shape=(int(height), int(width)))
