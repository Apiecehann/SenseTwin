"""The observation and the frames a model was handed, and the answer it gives from them, rebuilt out of a recording.

A recording stores the observation by channel name and the frames as the bytes the renderer produced, so the row and
the tensor a run handed its model can be assembled exactly, and the model's answer from them compared with the chunk
the run recorded. This module is that join; the attribution beside it decides which rows to walk.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import torch

from policy.encoders import CAMERA_GROUP
from recording import ROLE_OBSERVATION, RecordingError
from runtime.diagnostics import PLAN_PREFIX


PLAN_CHANNEL: str = f"{PLAN_PREFIX}/action"
"""The plan diagnostic's own chunk, flattened, for the recorded environment [-]. What the model answered at run time."""


def resolve_actions(chosen: Sequence[Any], model: Any) -> tuple[int, ...]:
    """Returns action columns as indices, resolving any name against the checkpoint's own list.

    A name is the checkpoint's vocabulary — ``policy.base.ModelPolicyBase.action_names``, which the environment's action
    term decided — so a caller can say ``--actions arm.gripper`` without counting columns, and an index is still an
    index.

    Args:
        chosen: Names or indices, as the caller wrote them.
        model: The loaded policy.

    Returns:
        Column indices, in the order they were asked for.

    Raises:
        RecordingError: If a name is not one the checkpoint answers, naming the ones it does.
    """
    names = tuple(str(name) for name in (getattr(model, "action_names", None) or ()))
    out: list[int] = []
    for value in chosen:
        text = str(value).strip()
        if text.lstrip("+-").isdigit():
            out.append(int(text))
            continue
        if text not in names:
            raise RecordingError(
                f"the checkpoint answers no action called {text!r}; it answers "
                f"{list(names) or 'an unnamed action vector'}, and an index works too"
            )
        out.append(names.index(text))
    return tuple(out)


def observation_row(recording: Any, model: Any, *, row: int, env: int) -> dict[str, Any]:
    """Returns the observation the model was handed, read out of a recording's own observation columns.

    The columns are selected **by name** and not by position: a checkpoint records the channels it was trained on
    (``policy.checkpoint.CheckpointIdentity.observation_names``) and a recording names every column of every observation
    block (`tasks.spec.observation_channel_names`), so the two vocabularies are one vocabulary and the selection is the
    same one ``policy.adapter.ModelController`` makes at run time. A model that records no channel names — a checkpoint
    older than the field — is handed its groups' columns in the recording's own order, which is the order the group
    concatenates its terms in.

    Args:
        recording: The read recording.
        model: The loaded policy.
        row: Row index to read [-].
        env: Which environment on the recording's environment axis [-].

    Returns:
        Group name to a ``(1, dim)`` float32 tensor, in the order the model hands them to its own forward pass.

    Raises:
        RecordingError: If the recording observed nothing, a channel the checkpoint reads is not in it, or the assembled
            row is not the width the model was built for — each naming both sides, because a row of the right width
            holding another channel's numbers is a weight of the wrong pixels.
    """
    columns: dict[str, tuple[str, int]] = {}
    blocks: dict[str, list[str]] = {}
    for channel in recording.schema.channels:
        if channel.role != ROLE_OBSERVATION:
            continue
        group = str(channel.name).split(".", 1)[0]
        blocks.setdefault(group, []).append(channel.path)
        for index, name in enumerate(channel.names):
            columns[str(name)] = (channel.path, int(index))
    if not blocks:
        raise RecordingError(
            f"{recording.path} recorded no observation at all, so there is no row to hand a model; a collection or an "
            f"evaluation records the groups its policies read (docs/11-recording §3)"
        )
    parts: dict[str, list[tuple[str, int]]] = {str(name): [] for name in model.groups}
    named = [str(name) for name in (getattr(model, "observation_names", None) or ())]
    if named:
        for name in named:
            group = name.split(".", 1)[0]
            if group not in parts:
                raise RecordingError(
                    f"the checkpoint reads {name!r}, which belongs to the group {group!r}, and this model's groups are "
                    f"{list(parts)}; a channel from a group the model was not declared with has no row to be read out of"
                )
            if name not in columns:
                raise RecordingError(
                    f"the checkpoint reads the channel {name!r} and this recording does not hold it: it observed "
                    f"{sorted(blocks)} ({len(columns)} named column(s)); a channel is selected by name because a name is "
                    f"the only thing that says which column of a row a model was trained on"
                )
            parts[group].append(columns[name])
    else:
        for group, paths in blocks.items():
            if group not in parts:
                continue
            for path in paths:
                channel = recording.schema.channel_by_path(path)
                parts[group].extend((path, index) for index in range(int(channel.width)))
    values: dict[str, Any] = {}
    for group, picks in parts.items():
        if not picks:
            raise RecordingError(
                f"the model reads the group {group!r} and this recording holds no column of it; the groups it observed "
                f"are {sorted(blocks)}"
            )
        columns_of_group = [float(recording.channels[path][row, env, index]) for path, index in picks]
        values[group] = torch.tensor(columns_of_group, dtype=torch.float32).reshape(1, -1)
    width = sum(int(value.shape[-1]) for value in values.values())
    expected = int(getattr(getattr(model, "config", None), "observation_dim", width))
    if width != expected:
        raise RecordingError(
            f"the model was built for {expected} observation channel(s) and the recording's own columns hold {width} "
            f"for the groups it reads ({list(parts)}); the row would be the right shape holding another task's numbers"
        )
    return values


def frames_row(
    recording: Any, views: Sequence[str], *, row: int, env: int, device: Any = None
) -> tuple[Any, np.ndarray]:
    """Returns one row's frames, as the tensor the model reads and as the bytes a picture is made of.

    The tensor is ``(1, cameras, height, width, 3)`` floats in ``[0, 1]``: the renderer's own layout, byte-for-byte what
    the environment's camera observation holds (``tasks.mdp.cameras`` divides the same bytes by 255), so the model's own
    encoders prepare it exactly as they did at run time. It is put on ``device`` because that is where the run's own
    environment had it — a model is only ever handed frames from the machine it is on.

    Args:
        recording: The read recording.
        views: The camera names to read, in the order the model's image axis is in.
        row: Row index to read [-].
        env: Which environment on the recording's environment axis [-].
        device: Where to put the tensor; ``None`` keeps it on the host.

    Returns:
        ``(frames, pixels)``: the batched tensor, and the ``(cameras, height, width, 3)`` uint8 pixels behind it.

    Raises:
        RecordingError: If a view has no colour frames in this recording, or the recording kept no frames for ``env``.
    """
    pixels = np.stack([recording.frame(view, row, env) for view in views])
    tensor = torch.from_numpy(pixels.astype(np.float32) / 255.0).unsqueeze(0)
    return (tensor if device is None else tensor.to(device)), pixels


def _plan_error(
    model: Any,
    observation: Mapping[str, Any],
    frames: Any,
    recording: Any,
    row: int,
    cursor: int | None,
) -> float | None:
    """Returns how far the model's chunk, re-predicted from the recording, lands from the one the run recorded.

    This is the check that says the pictures are of the model that ran: the observation is rebuilt from the recorded
    columns, the frames come out of the recording's own camera entities, and the answer is compared against the chunk the
    run wrote into its plan diagnostic. One difference is expected and is the point of measuring it — the model read the
    renderer's bytes and the recording stored them as JPEG, so this number is the re-encode's effect on the model's own
    answer, in the model's own action units. ``None`` when the recording holds no plan, when the trial ran in a world it
    kept no plan for, or when the row is not one the model was asked at (there is nothing to compare a counterfactual
    with).
    """
    if PLAN_CHANNEL not in recording.channels or cursor != 0:
        return None
    with torch.no_grad():
        answer = model(observation, sensed={CAMERA_GROUP: frames})
    recorded = recording.channels[PLAN_CHANNEL][row, 0, :]
    if not isinstance(answer, torch.Tensor) or int(answer.numel()) != int(recorded.size):
        return None
    return float(np.abs(answer.reshape(-1).to("cpu").numpy() - recorded).max())
