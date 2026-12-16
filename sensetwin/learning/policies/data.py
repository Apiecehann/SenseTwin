"""A written dataset, turned into the tensors a model is trained on.

This is the only place :mod:`export` and :mod:`policy` meet, and the meeting is deliberately one-directional: this
module imports the dataset's *types* and never its writers, so a training run cannot accidentally write back over the
data it is reading. What it does is the three things a demonstration dataset needs before it is a training set:

* **It selects the observation columns by name.** ``observation.state`` in a dataset is the robot's state *and* the
  task's observation concatenated, and a model is trained on a named subset of that - ``"policy"`` for a group,
  ``"privileged.cup_pos_in_base"`` for one term, which is the same prefix rule either way. Selecting by name rather than by
  index is what makes the observation set this study's independent variable: the dataset does not change, the name does.
* **It selects the camera views the same way, and hands them over as pictures** (:class:`Frames`, :func:`frames_from`).
  A camera is not a channel: its frames arrive as one array per episode per view and are gathered per batch, because
  materialising them for a whole dataset would be gigabytes rather than megabytes.
* **It cuts the actions into chunks.** ACT predicts ``chunk_size`` future actions from one observation, so a training
  sample is one frame's observation against the next ``chunk_size`` actions of that episode. A chunk that runs off the
  end of an episode is **padded with the episode's last action** and flagged in ``is_pad``, so the loss can ignore it -
  and because the gradient is exactly zero on a masked row (``act_loss`` normalises by the valid count), a padded tail
  changes nothing rather than changing everything.
* **It splits by episode, and hands back the statistics.** Frames inside one episode are a trajectory - consecutive
  observations two thirds identical - so a frame-level split gives a validation loss that is largely a training loss.
  The split is over episode indices, seeded, and the statistics are computed over the training episodes only.

Nothing here is on a device: every tensor is CPU float32 (or int64 for indices), and the caller moves batches. That
keeps this module testable without a GPU, which is where the chunk arithmetic is worth testing.

The module is the public face of a split, and every name the siblings define is re-exported here. The camera
frames are in :mod:`policy.data_frames` (:class:`Frames` and :func:`frames_from`), and the batch and the sample
set in :mod:`policy.data_samples` (:class:`Batch` and :class:`Samples`); the column selection and the entry point
below stay here, because :func:`samples_from` is the name a caller imports and :func:`select_columns` is the rule
it applies.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import torch

from sensetwin.learning.export.dataset import Dataset, Row
from sensetwin.learning.export.sensors import SensorSeries
from sensetwin.learning.policies.encoders import CAMERA_GROUP
from sensetwin.learning.policies.normalize import MIN_STD, Normalizer

__all__ = ["Batch", "Frames", "Samples", "frames_from", "samples_from"]


from sensetwin.learning.policies.data_frames import Frames, frames_from

from sensetwin.learning.policies.data_samples import Batch, Samples


def select_columns(dataset: Dataset, keys: Sequence[str]) -> tuple[list[int], tuple[str, ...]]:
    """Returns the state columns a set of observation keys selects, and their names.

    A key is a **prefix**: ``"policy"`` takes every column of that group, ``"privileged.cup_pos_in_base"`` takes that term's
    four. The columns come back in the order the keys are given, not in the order they sit in the file, because the
    order is what a model's input dimensions mean - and the runtime hands a model its groups in the order the caller
    declared them.

    Args:
        dataset: The dataset.
        keys: Observation group or term names.

    Returns:
        ``(indices, names)``, both in column order.

    Raises:
        ValueError: If a key selects no column, naming the ones that select some.
    """
    names = dataset.state_layout.channel_names
    available = sorted({".".join(name.split(".")[:2]) for name in names})
    indices: list[int] = []
    selected: list[str] = []
    for key in keys:
        prefix = f"{key}."
        matched = [index for index, name in enumerate(names) if name == key or name.startswith(prefix)]
        if not matched:
            raise ValueError(f"observation key {key!r} selects no column of this dataset; its terms are {available}")
        indices.extend(matched)
        selected.extend(names[index] for index in matched)
    return indices, tuple(selected)


def _align_post_action_dataset(dataset: Dataset) -> Dataset:
    """Shifts `post_action` recordings `(o_{t+1}, a_t)` so observation `t` (`o_{t+1}`) predicts future command `a_{t+1}`."""
    src = dataset.source or {}
    sim2real = src.get("sim2real_contract") if isinstance(src.get("sim2real_contract"), Mapping) else {}
    obs_phase = str(src.get("observation_phase") or sim2real.get("observation_phase") or "pre_action").lower().strip()
    if obs_phase != "post_action":
        return dataset

    aligned_rows: list[Row] = []
    for row in dataset.rows:
        if int(row.length) < 2:
            raise ValueError(
                f"post_action episode {row.index} has length {row.length} (< 2), leaving zero causal future actions"
            )
        shifted_video = (
            {view: frames[:-1] for view, frames in row.video.items()}
            if row.video is not None
            else None
        )
        shifted_sensed = {
            key: SensorSeries(
                values=series.values[:-1],
                timing=series.timing[:-1],
                pose=series.pose[:-1],
                spec=series.spec,
            )
            for key, series in row.sensed.items()
        }
        aligned_rows.append(
            Row(
                index=row.index,
                state=row.state[:-1],
                action=row.action[1:],
                timestamp=row.timestamp[:-1],
                success=row.success,
                task=row.task,
                length=int(row.length) - 1,
                extra=row.extra,
                video=shifted_video,
                sensed=shifted_sensed,
            )
        )
    return replace(dataset, rows=tuple(aligned_rows))


def samples_from(
    dataset: Dataset,
    *,
    observation_keys: Sequence[str] = ("policy",),
    cameras: Sequence[str] = (),
    sensors=None,
    chunk_size: int | None = None,
) -> Samples:
    """Turns a written dataset into the frames and chunks a model is trained on."""
    if not dataset.rows:
        raise ValueError("a dataset with no episodes has no frames to train on")
    dataset = _align_post_action_dataset(dataset)
    indices, names = select_columns(dataset, observation_keys)
    observations = [row.state[:, indices] for row in dataset.rows]
    actions = [row.action for row in dataset.rows]
    lengths = [row.length for row in dataset.rows]
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.int64)
    from sensetwin.learning.policies.data_sensed import sensed_from
    return Samples(
        observation=torch.from_numpy(np.concatenate(observations, axis=0).astype(np.float32)),
        action=torch.from_numpy(np.concatenate(actions, axis=0).astype(np.float32)),
        episode=torch.repeat_interleave(torch.arange(len(lengths), dtype=torch.int64), torch.tensor(lengths)),
        step=torch.from_numpy(
            np.concatenate([np.arange(length, dtype=np.int64) for length in lengths])
        ),
        length=torch.tensor(lengths, dtype=torch.int64),
        start=torch.from_numpy(starts),
        observation_names=names,
        action_names=dataset.action_layout.channel_names,
        fps=float(dataset.fps),
        space=str(dataset.space),
        representation=str(dataset.representation),
        chunk_size=int(dataset.chunk_size if chunk_size is None else chunk_size),
        tasks=tuple(dataset.tasks),
        frames=frames_from(dataset, tuple(cameras)) if cameras else None,
        sensed_frames=sensed_from(dataset, sensors) if sensors is not None else None,
    )
