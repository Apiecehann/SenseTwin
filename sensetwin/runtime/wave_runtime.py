"""The state machine that executes one prepared vectorized wave."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch

from sensetwin.envs.controllers import build_controller
from sensetwin.envs.registry import load_env
from sensetwin.runtime.plan import Wave
from sensetwin.runtime.results import SlotResult
from sensetwin.runtime.runlog import EpisodeRecord, MetricsRecorder
from sensetwin.runtime.wave_actions import actions
from sensetwin.runtime.wave_warnings import (
    horizon_warnings,
    reuse_warnings,
)


@dataclass
class WaveRuntime:
    """Mutable state for one wave while it is executing."""

    wave: Wave
    cfg: Any
    env: Any
    controllers: tuple[Any, ...]
    recorders: tuple[MetricsRecorder, ...]
    owner: torch.Tensor
    names: tuple[str, ...]
    ranges: tuple[tuple[int, int], ...]
    build_s: float
    done: list[bool] = field(default_factory=list)
    steps: int = 0


def prepare_wave(
    instance: Any,
    wave: Wave,
    cfg: Any,
    names: Sequence[str],
) -> WaveRuntime:
    """Builds the environment and per-slot run state for one wave."""
    ranges = tuple(wave.ranges())
    _print_warnings(horizon_warnings(cfg, wave, names))
    _print_warnings(reuse_warnings(cfg, wave, names))
    started = time.perf_counter()
    env = load_env(wave.task_id)(cfg)
    build_s = time.perf_counter() - started
    controllers = _build_controllers(wave, cfg.seed)
    described = _wave_description(names, wave, ranges)
    print(
        f"[instance] wave {wave.index}: {wave.task_id} "
        f"x{wave.num_envs} envs ({described})"
    )
    return WaveRuntime(
        wave=wave,
        cfg=cfg,
        env=env,
        controllers=controllers,
        recorders=_build_recorders(wave),
        owner=_owner_tensor(env, ranges),
        names=tuple(names),
        ranges=ranges,
        build_s=build_s,
        done=[False] * len(wave.slots),
    )


def run_loop(instance: Any, runtime: WaveRuntime) -> float:
    """Steps until every slot is done and closes the environment."""
    started = time.perf_counter()
    try:
        _step_until_done(instance, runtime)
    finally:
        wall_s = time.perf_counter() - started
        runtime.env.close()
    return wall_s


def slot_results(
    runtime: WaveRuntime,
    wall_s: float,
) -> tuple[SlotResult, ...]:
    """Returns one result per wave slot."""
    return tuple(
        _slot_result(runtime, index, name, slot, wall_s)
        for index, (name, slot) in enumerate(
            zip(runtime.names, runtime.wave.slots, strict=True)
        )
    )


def _print_warnings(warnings: Sequence[str]) -> None:
    for warning in warnings:
        print(f"[instance] WARNING: {warning}")


def _build_controllers(
    wave: Wave,
    default_seed: int,
) -> tuple[Any, ...]:
    controllers = tuple(
        build_controller(
            slot.controller,
            slot.seed if slot.seed is not None else default_seed,
        )
        for slot in wave.slots
    )
    for controller in controllers:
        controller.reset()
    return controllers


def _build_recorders(
    wave: Wave,
) -> tuple[MetricsRecorder, ...]:
    return tuple(
        MetricsRecorder(expected_episodes=slot.episodes)
        for slot in wave.slots
    )


def _wave_description(
    names: Sequence[str],
    wave: Wave,
    ranges: Sequence[tuple[int, int]],
) -> str:
    return ", ".join(
        f"{name}:{slot.controller}[{start}:{stop}]"
        for name, slot, (start, stop) in zip(
            names,
            wave.slots,
            ranges,
            strict=True,
        )
    )


def _step_until_done(instance: Any, runtime: WaveRuntime) -> None:
    while (
        not all(runtime.done)
        and runtime.steps < instance.max_steps
    ):
        runtime.env.step(actions(runtime))
        runtime.steps += 1
        # Evaluate trial targets after the whole drain. Several environments
        # often finish on the same step, and checking inside the batch would
        # discard episodes the simulation has already produced.
        _record_finished(
            instance,
            runtime,
            runtime.env.drain_episodes(),
        )
        _mark_done(runtime)


def _record_finished(
    instance: Any,
    runtime: WaveRuntime,
    finished_rows: Sequence[dict[str, Any]],
) -> None:
    for finished in finished_rows:
        _record_finished_row(instance, runtime, finished)


def _record_finished_row(
    instance: Any,
    runtime: WaveRuntime,
    finished: dict[str, Any],
) -> None:
    index = int(runtime.owner[int(finished["env_id"])])
    _reset_finished_controller(runtime, index, finished)
    if runtime.done[index]:
        return
    env_id = int(finished.pop("env_id"))
    record = _episode_record(runtime, index, env_id, finished)
    instance.run.append_metrics(record.to_json_dict())
    instance._finished += 1
    _report_episode(instance, runtime, index, record)


def _reset_finished_controller(
    runtime: WaveRuntime,
    index: int,
    finished: Mapping[str, Any],
) -> None:
    controller = runtime.controllers[index]
    if not getattr(controller, "resets_per_environment", False):
        return
    # An episode reset can affect only one slice of a vectorized step.
    # Per-environment controller state must be reset before the next action,
    # or a cached policy chunk can replay into the new episode.
    controller.reset([int(finished["env_id"])])


def _episode_record(
    runtime: WaveRuntime,
    index: int,
    env_id: int,
    finished: dict[str, Any],
) -> EpisodeRecord:
    recorder = runtime.recorders[index]
    record = EpisodeRecord(
        env_id=env_id,
        episode=recorder.next_episode_index(env_id),
        **finished,
    )
    record.extra["slot"] = runtime.names[index]
    record.extra["task_id"] = runtime.wave.task_id
    recorder.add(record)
    return record


def _report_episode(
    instance: Any,
    runtime: WaveRuntime,
    index: int,
    record: EpisodeRecord,
) -> None:
    if instance._finished % instance.print_every:
        return
    print(
        f"[instance] episode {instance._finished:5d} "
        f"slot={runtime.names[index]:<28s} "
        f"env={record.env_id:5d} steps={record.steps:5d} "
        f"return={record.total_return:9.3f} "
        f"success={record.success}"
    )


def _mark_done(runtime: WaveRuntime) -> None:
    for index, slot in enumerate(runtime.wave.slots):
        _mark_slot_done(runtime, index, slot)


def _mark_slot_done(
    runtime: WaveRuntime,
    index: int,
    slot: Any,
) -> None:
    if runtime.done[index]:
        return
    recorder = runtime.recorders[index]
    if len(recorder.records) >= slot.episodes:
        runtime.done[index] = True


def _slot_result(
    runtime: WaveRuntime,
    index: int,
    name: str,
    slot: Any,
    wall_s: float,
) -> SlotResult:
    return SlotResult(
        slot_id=name,
        task_id=runtime.wave.task_id,
        controller=slot.controller,
        env_range=runtime.ranges[index],
        num_envs=slot.num_envs,
        episodes=slot.episodes,
        finished=len(runtime.recorders[index].records),
        summary=runtime.recorders[index].summary(),
        steps=runtime.steps,
        wall_s=wall_s,
    )


def _owner_tensor(
    env: Any,
    ranges: Sequence[tuple[int, int]],
) -> torch.Tensor:
    owner = torch.zeros(
        (env.num_envs,),
        dtype=torch.int64,
        device=env.device,
    )
    for index, (start, stop) in enumerate(ranges):
        owner[start:stop] = index
    return owner
