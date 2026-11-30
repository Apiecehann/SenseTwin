"""The frames of a dataset as one tensor set, and the batches a training loop reads.

:class:`Samples` is one row per recorded frame with the derived episode, step, length and start indices, and
:class:`Batch` is what :meth:`Samples.gather` returns: the observation, the chunk of actions it has to predict, the
padding flag of that chunk, and at most one batch of camera frames. The pictures themselves come from
:mod:`policy.data_frames`, which is also where a selection of views that cannot be read is refused by name.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator

import torch

from sensetwin.learning.policies.data_frames import Frames
from sensetwin.learning.policies.encoders import CAMERA_GROUP
from sensetwin.learning.policies.normalize import MIN_STD, Normalizer


@dataclass(frozen=True, slots=True)
class Batch:
    """One training batch.

    Attributes:
        observation: ``(B, D_obs)`` float32, the frame each sample starts from, in the recorded units.
        action: ``(B, chunk_size, D_action)`` float32, the chunk each sample has to predict.
        is_pad: ``(B, chunk_size)`` bool, true where the chunk runs past the end of its episode and the row is padding.
        images: ``(B, cameras, height, width, 3)`` uint8, the camera frames of the same samples, or ``None`` for a
            state-only batch. Channels **last** — the renderer's own order — because that is the layout each camera's
            encoder prepares (`policy.encoders.EncoderBlock.prepare`), on the device and one batch at a time.
    """

    observation: torch.Tensor
    action: torch.Tensor
    is_pad: torch.Tensor
    images: torch.Tensor | None = None
    sensor_values: dict[str, torch.Tensor] | None = None

    @property
    def size(self) -> int:
        """Samples in the batch [-]. """
        return int(self.observation.shape[0])

    def sensed(self, device: torch.device | None = None) -> dict[str, torch.Tensor] | None:
        """Returns this batch as a model's sensed input: the camera group's frames, or ``None`` when it holds none.

        The one place the dataset's own word for pictures — one video array per camera — becomes the model's word for
        them: an observation group's array, in the renderer's layout, for that group's encoders to prepare. A dataset of a
        collection holds camera frames and nothing else, so the group is
        :data:`policy.encoders.CAMERA_GROUP`; a dataset that carried another sensed group would name it here.

        Args:
            device: Where to put the frames; ``None`` keeps them on the CPU, which is where every tensor here lives.

        Returns:
            Group name to ``(B, cameras, height, width, channels)`` uint8, or ``None`` for a state-only batch.
        """
        arrays = dict(self.sensor_values or {})
        if self.images is not None:
            arrays[CAMERA_GROUP] = self.images
        return {key: value if device is None else value.to(device=device)
                for key, value in arrays.items()} or None


@dataclass(frozen=True, slots=True)
class Samples:
    """Every frame of a dataset, with the names of the columns it was cut from.

    Attributes:
        observation: ``(N, D_obs)`` float32, one row per recorded frame.
        action: ``(N, D_action)`` float32, the action of that frame.
        episode: ``(N,)`` int64, which episode each frame belongs to, in the dataset's own row order.
        step: ``(N,)`` int64, the frame's index within its episode.
        length: ``(E,)`` int64, the number of frames of each episode, in row order.
        start: ``(E,)`` int64, the index of each episode's first frame in :attr:`observation`.
        observation_names: ``(D_obs,)`` channel names selected, in column order.
        action_names: ``(D_action,)`` channel names of the target, in column order.
        fps: Control rate of the recording [Hz].
        space: Coordinate space the actions are in, as the dataset recorded it.
        representation: How the actions are anchored, as the dataset recorded it.
        chunk_size: Chunk length the dataset was coded with [-]; ``relative`` needs it to be decoded.
        tasks: The dataset's task descriptions, in first-seen order.
        frames: The camera frames these samples read, or ``None`` for a state-only training set. Held as an index into
            the dataset's own arrays rather than as a tensor; see :class:`Frames`.
    """

    observation: torch.Tensor
    action: torch.Tensor
    episode: torch.Tensor
    step: torch.Tensor
    length: torch.Tensor
    start: torch.Tensor
    observation_names: tuple[str, ...]
    action_names: tuple[str, ...]
    fps: float
    space: str
    representation: str
    chunk_size: int
    tasks: tuple[str, ...]
    frames: Frames | None = None
    sensed_frames: Any = None

    @property
    def cameras(self) -> tuple[str, ...]:
        """Camera names this training set reads, in the model's camera-axis order [-]; empty for state-only."""
        return () if self.frames is None else self.frames.views

    @property
    def num_frames(self) -> int:
        """Frames across every episode [-]. """
        return int(self.observation.shape[0])

    @property
    def num_episodes(self) -> int:
        """Episodes [-]. """
        return int(self.length.shape[0])

    @property
    def observation_dim(self) -> int:
        """Observation channels [-]. """
        return int(self.observation.shape[1])

    @property
    def action_dim(self) -> int:
        """Action channels [-]. """
        return int(self.action.shape[1])

    def chunks(
        self, batch_size: int, chunk_size: int, *, shuffle: bool, generator: torch.Generator | None = None
    ) -> Iterator[Batch]:
        """Yields the samples in batches, each with the chunk it has to predict.

        The chunk is gathered per batch rather than materialised for the whole dataset: a hundred thousand frames of a
        hundred-step chunk of eight channels is 320 MB, and none of it is needed at once.

        Args:
            batch_size: Samples per batch [-]; the last batch may be shorter.
            chunk_size: Actions per sample [-].
            shuffle: Whether to permute the samples; the permutation is drawn from ``generator``, so a run is
                reproducible.
            generator: Source of the permutation.

        Yields:
            The batches, in order.

        Raises:
            ValueError: If the batch size or the chunk length is not positive.
        """
        if batch_size < 1 or chunk_size < 1:
            raise ValueError(f"a batch and a chunk are positive; got {batch_size} and {chunk_size}")
        total = self.num_frames
        order = torch.randperm(total, generator=generator) if shuffle else torch.arange(total)
        for begin in range(0, total, batch_size):
            rows = order[begin : begin + batch_size]
            yield self.gather(rows, chunk_size)

    def gather(self, rows: torch.Tensor, chunk_size: int) -> Batch:
        """Returns the batch of the named frames.

        The camera frames are gathered here rather than carried on :attr:`observation`, and that is the one place a
        training run's memory is bounded: one batch of pictures exists at a time
        (:class:`Frames` says why they are not materialised).

        Args:
            rows: ``(B,)`` int64 indices into :attr:`observation`.
            chunk_size: Actions per sample [-].

        Returns:
            The batch.

        Raises:
            ValueError: If a chunk length is not positive.
        """
        if chunk_size < 1:
            raise ValueError(f"a chunk holds at least one action; got {chunk_size}")
        # Each sample's chunk is the next `chunk_size` frames of its *own* episode, clipped at the episode's last frame:
        # `index` is where the chunk wants to read and `is_pad` says which of those reads went past the end.
        last = self.length[self.episode[rows]] - 1
        index = self.step[rows][:, None] + torch.arange(chunk_size)[None, :]
        is_pad = index > last[:, None]
        flat = self.start[self.episode[rows]][:, None] + index.clamp(max=last[:, None])
        return Batch(
            observation=self.observation[rows],
            action=self.action[flat],
            is_pad=is_pad,
            images=None if self.frames is None else self.frames.take(self.episode[rows], self.step[rows]),
            sensor_values=None if self.sensed_frames is None else self.sensed_frames.take(self.episode[rows], self.step[rows]),
        )

    def split(self, *, validation_fraction: float, seed: int) -> tuple["Samples", "Samples"]:
        """Returns the training and validation halves, split by episode.

        Args:
            validation_fraction: Fraction of the *episodes* held out, in ``[0, 1)``.
            seed: Seed of the permutation that chooses them.

        Returns:
            ``(train, validation)``.

        Raises:
            ValueError: If the fraction is outside ``[0, 1)`` or an episode cannot be given to each half.
        """
        if not 0.0 <= validation_fraction < 1.0:
            raise ValueError(f"a validation fraction is in [0, 1); got {validation_fraction}")
        episodes = self.num_episodes
        if episodes < 2 and validation_fraction > 0.0:
            raise ValueError(f"a split needs at least two episodes; the dataset has {episodes}")
        count = int(round(episodes * validation_fraction))
        if validation_fraction > 0.0:
            count = min(max(count, 1), episodes - 1)
        generator = torch.Generator().manual_seed(int(seed))
        order = torch.randperm(episodes, generator=generator)
        held_out = order[:count]
        kept = order[count:]
        return self._subset(kept), self._subset(held_out)

    def _subset(self, episodes: torch.Tensor) -> "Samples":
        """Returns the frames of the named episodes, as a dataset of its own.

        Args:
            episodes: ``(E,)`` int64 episode indices, in the order they should appear; may be empty, which is a
                validation fraction of exactly zero rather than a mistake.

        Returns:
            The subset, whose episode numbering is the subset's own.
        """
        if episodes.numel() == 0:
            empty = torch.zeros((0,), dtype=torch.int64)
            return Samples(
                observation=self.observation[:0],
                action=self.action[:0],
                episode=empty,
                step=empty.clone(),
                length=empty.clone(),
                start=empty.clone(),
                observation_names=self.observation_names,
                action_names=self.action_names,
                fps=self.fps,
                space=self.space,
                representation=self.representation,
                chunk_size=self.chunk_size,
                tasks=self.tasks,
                frames=None if self.frames is None else self.frames.subset(episodes),
                sensed_frames=None if self.sensed_frames is None else self.sensed_frames.subset(episodes),
            )
        frames: list[torch.Tensor] = []
        lengths: list[int] = []
        starts: list[int] = []
        episode_of: list[torch.Tensor] = []
        step_of: list[torch.Tensor] = []
        cursor = 0
        for new_index, episode in enumerate(episodes.tolist()):
            start = int(self.start[episode])
            length = int(self.length[episode])
            rows = torch.arange(start, start + length)
            frames.append(rows)
            lengths.append(length)
            starts.append(cursor)
            episode_of.append(torch.full((length,), new_index, dtype=torch.int64))
            step_of.append(torch.arange(length))
            cursor += length
        rows = torch.cat(frames)
        return Samples(
            observation=self.observation[rows],
            action=self.action[rows],
            episode=torch.cat(episode_of),
            step=torch.cat(step_of),
            length=torch.tensor(lengths, dtype=torch.int64),
            start=torch.tensor(starts, dtype=torch.int64),
            observation_names=self.observation_names,
            action_names=self.action_names,
            fps=self.fps,
            space=self.space,
            representation=self.representation,
            chunk_size=self.chunk_size,
            tasks=self.tasks,
            frames=None if self.frames is None else self.frames.subset(episodes),
                sensed_frames=None if self.sensed_frames is None else self.sensed_frames.subset(episodes),
        )

    def normalizer(self, *, min_std: float = MIN_STD) -> Normalizer:
        """Returns the statistics of exactly the frames this object holds.

        The training half's statistics and not the whole dataset's: a normaliser fitted over the validation episodes as
        well would put a little of them into every gradient, which is the leak a by-episode split exists to avoid.

        Args:
            min_std: Floor applied to every standard deviation.

        Returns:
            The normaliser for this subset.
        """
        return Normalizer.from_arrays(self.observation.numpy(), self.action.numpy(), min_std=min_std)

    def summary(self) -> dict[str, Any]:
        """Returns the shape of the samples as a JSON-able dictionary.

        Returns:
            Counts, dimensions and the selected channel names, for a run record.
        """
        return {
            "episodes": self.num_episodes,
            "frames": self.num_frames,
            "observation_dim": self.observation_dim,
            "action_dim": self.action_dim,
            "observation_names": list(self.observation_names),
            "action_names": list(self.action_names),
            "fps": float(self.fps),
            "space": self.space,
            "representation": self.representation,
            "chunk_size": self.chunk_size,
            "tasks": list(self.tasks),
            "frames_of": None if self.frames is None else self.frames.summary(),
        }
