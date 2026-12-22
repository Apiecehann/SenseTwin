"""Read the collection provenance that an evaluation checkpoint carries."""

from __future__ import annotations

import argparse
from typing import Any, Mapping

__all__ = ["checkpoint_provenance", "validate_checkpoint_task"]


def checkpoint_provenance(
    args: argparse.Namespace,
) -> Mapping[str, Any]:
    """Return the dataset source recorded by a local checkpoint."""
    return evaluation_checkpoint(args)[1]


def evaluation_checkpoint(
    args: argparse.Namespace,
) -> tuple[Mapping[str, Any] | None, Mapping[str, Any]]:
    """Keep a single payload for scene restoration and policy loading."""
    checkpoint = getattr(args, "checkpoint", None)
    if checkpoint is None or getattr(args, "policy_config", None):
        return None, {}
    payload = _load_checkpoint(checkpoint)
    return payload, _dataset_source(payload)


def _load_checkpoint(path: Any) -> Mapping[str, Any]:
    from sensetwin.learning.policies import load_checkpoint

    try:
        return load_checkpoint(path)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise ValueError(
            f"could not read checkpoint provenance from {path}: {exc}"
        ) from exc


def _dataset_source(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    dataset = payload.get("dataset")
    if not isinstance(dataset, Mapping):
        return {}
    source = dataset.get("source")
    return source if isinstance(source, Mapping) else {}


def validate_checkpoint_task(
    requested: str,
    provenance: Mapping[str, Any],
) -> None:
    """Refuse an evaluation that names a different collected task."""
    from sensetwin.envs.registry import resolve_task_id

    recorded = str(provenance.get("task_id") or "")
    if not recorded:
        return
    if resolve_task_id(recorded) == resolve_task_id(requested):
        return
    raise ValueError(
        f"the checkpoint was collected for {recorded!r}, but this "
        f"evaluation names {requested!r}; pass --task {recorded}"
    )
