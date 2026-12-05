"""A Bench config does not take the task scene's contact sensor.

The collection CLI replaces a task's sensor entries with its own factory's, and
the factory's contact entry is written for the task scene's robot body names.
A Bench workcell reads contact through its pad and pair monitors, so the Bench
keeps its own path and the factory's contact entries are dropped for it.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import scripts.collect_setup as collect_setup
from sensetwin.envs.sim2real_bench.benchmark_config import BenchmarkEnvCfg


class _Entry:
    def __init__(self, kind: str, name: str) -> None:
        self.kind = kind
        self.name = name


def _args() -> SimpleNamespace:
    return SimpleNamespace(
        robot="franka_robotiq_gelsight",
        renderer="ovrtx",
        width=160,
        height=120,
        no_wrist=False,
        no_second_scene=False,
        no_tactile=False,
        no_audio=True,
        tactile_width=160,
        tactile_height=120,
        audio_material="plastic_hard_2",
        audio_mechanism="impact",
        audio_prompt="",
    )


def _factory(entries: tuple[_Entry, ...]) -> Any:
    def build(**_kwargs: Any) -> tuple[_Entry, ...]:
        return entries

    return build


def test_bench_config_drops_the_factory_contact_entry() -> None:
    entries = (
        _Entry("camera", "scene"),
        _Entry("contact", "force"),
        _Entry("tactile", "pad_left"),
    )

    result = collect_setup._collection_entries(
        _args(),
        BenchmarkEnvCfg(),
        _factory(entries),
    )

    assert [entry.kind for entry in result] == ["camera", "tactile"]


def test_a_task_config_keeps_every_entry() -> None:
    entries = (
        _Entry("camera", "scene"),
        _Entry("contact", "force"),
        _Entry("tactile", "pad_left"),
    )

    result = collect_setup._collection_entries(
        _args(),
        SimpleNamespace(),
        _factory(entries),
    )

    assert [entry.kind for entry in result] == [
        "camera",
        "contact",
        "tactile",
    ]
