"""Validate and lay out named observation channels."""

from __future__ import annotations

from typing import Any

from sensetwin.envs.spec import observation_channel_names


def _observation_group_map(env: Any) -> dict[str, Any]:
    observations = getattr(getattr(env, "spec", None), "observations", None)
    return {
        group.name: group
        for group in getattr(observations, "groups", ())
    }


def _require_vector_group(
    manager: Any,
    group: str,
    declared: Any,
) -> None:
    _require_no_history(group, declared)
    if not manager.group_obs_concatenate.get(group, True):
        raise ValueError(
            f"observation group {group!r} concatenates its terms into "
            "a dict rather than a vector, so its columns have no single "
            "order for a model's channels to be read out of"
        )


def _require_no_history(group: str, declared: Any) -> None:
    if declared is not None and int(declared.flattened_dim) != int(
        declared.dim
    ):
        raise ValueError(
            f"the group {group!r} carries {declared.history_length} "
            f"step(s) of history, so its row holds "
            f"{declared.flattened_dim} values for {declared.dim} "
            "channels; a channel selected out of a history's row is "
            "not the channel the model was trained on"
        )


def _add_group_columns(
    columns: dict[str, int],
    group: str,
    terms: dict[str, Any],
    dims: dict[str, Any],
) -> None:
    offset = 0
    for term, shape in zip(terms[group], dims[group], strict=True):
        offset += _add_term_columns(
            columns,
            group,
            term,
            shape,
            offset,
        )


def _add_term_columns(
    columns: dict[str, int],
    group: str,
    term: str,
    shape: tuple[int, ...],
    offset: int,
) -> int:
    widths = _term_widths(shape)
    if len(widths) > 1:
        raise ValueError(
            f"observation term {group}.{term} has shape {widths}; "
            "a channel is one column, so a term has to be a vector"
        )
    names = observation_channel_names(
        group,
        term,
        _channel_count(widths),
    )
    for index, name in enumerate(names):
        columns[name] = offset + index
    return len(names)


def _term_widths(shape: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(int(size) for size in shape)


def _channel_count(widths: tuple[int, ...]) -> int:
    return widths[0] if widths else 1
