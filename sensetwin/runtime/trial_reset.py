"""Seed and reset the environment assigned to one trial."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any


def reset_trial(
    env: Any,
    env_id: int,
    trial: int,
    *,
    seed_of: Callable[[int], int],
    exporter: Any | None = None,
) -> int:
    """Resets one environment with the seed owned by its trial."""
    seed = int(seed_of(trial))
    if exporter is not None:
        exporter.discard(int(env_id))
    _reset_seed(env, env_id, seed)
    return seed


def _reset_seed(env: Any, env_id: int, seed: int) -> None:
    import torch

    torch.manual_seed(seed)
    env.reset(seed=seed, env_ids=[int(env_id)])


def reset_evaluation_wave(
    env: Any,
    assignments: dict[int, tuple[int, int]],
) -> None:
    """Use the same ordered trial seeds for reset and reporting."""
    rows = tuple(
        (env_id, seed) for env_id, (_, seed) in assignments.items()
    )
    if callable(getattr(type(env), "reset_seeded_batch", None)):
        env.reset_seeded_batch(rows)
        return
    for env_id, seed in rows:
        _reset_seed(env, env_id, seed)


def reset_trials(
    env: Any,
    pairs: Iterable[tuple[int, int]],
    *,
    seed_of: Callable[[int], int],
    exporter: Any | None = None,
) -> tuple[int, ...]:
    """Resets every assigned environment and returns its trial seeds."""
    return tuple(
        reset_trial(
            env,
            env_id,
            trial,
            seed_of=seed_of,
            exporter=exporter,
        )
        for env_id, trial in pairs
    )
