"""Real rigid-push regression for generic contact-pair audio events."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch

from sensetwin.envs.audio_motion.collide import CollideCfg, CollideEnv
from sensetwin.envs.controllers.uniform_push import UniformPushController
from sensetwin.envs.sim2real_bench.audio_contact_samples import (
    ContactAudioObserver,
)

PAIR = ("specimen_support", ("AudioSpecimen",), ("AudioSupport",))
MAX_STEPS = 520
POST_IMPACT_STEPS = 60


@dataclass(frozen=True)
class _Step:
    step: int
    time_s: float
    phase: str
    force_n: float
    events: tuple


def _test_cfg() -> CollideCfg:
    """Keep released physics while omitting unused visual assets."""
    cfg = CollideCfg()
    cfg.scenery = ""
    cfg.sensors.entries = tuple(
        entry for entry in cfg.sensors.entries if entry.kind != "camera"
    )
    cfg.sim.render_interval = cfg.decimation
    return cfg


def _observer(env: CollideEnv) -> ContactAudioObserver:
    return ContactAudioObserver(
        env.sim.physics_manager, [PAIR], num_envs=env.num_envs
    )


def _sample_step(
    env: CollideEnv,
    controller: UniformPushController,
    observer: ContactAudioObserver,
    step: int,
    control_dt: float,
) -> _Step:
    observer.capture_pre_step()
    env.step(controller.act(env))
    time_s = step * control_dt
    observer.sample(time_s)
    events, _activity = observer.drain(0)
    return _Step(
        step=step,
        time_s=time_s,
        phase=controller.phase,
        force_n=float(env.pair_force.read().item()),
        events=tuple(events),
    )


def _finished(step: int, impact_step: int | None) -> bool:
    return impact_step is not None and step >= impact_step + POST_IMPACT_STEPS


def _record_impact(
    step: int, events: tuple, impact_step: int | None
) -> int | None:
    if events:
        return step
    return impact_step


def _rollout(env: CollideEnv) -> list[_Step]:
    env.reset()
    controller = UniformPushController()
    observer = _observer(env)
    control_dt = float(env.cfg.sim.dt) * float(env.cfg.decimation)
    rows = []
    impact_step = None
    for step in range(1, MAX_STEPS + 1):
        row = _sample_step(env, controller, observer, step, control_dt)
        rows.append(row)
        impact_step = _record_impact(step, row.events, impact_step)
        if _finished(step, impact_step):
            break
    return rows


def _assert_single_impact(rows: list[_Step]) -> int:
    contacts = [row for row in rows if row.force_n > 0.0]
    events = [event for row in rows for event in row.events]
    assert contacts, "UniformPush never produced specimen-support contact"
    first = contacts[0]
    assert len(events) == 1, (
        f"expected one impact, got {len(events)}; first contact "
        f"step={first.step}, time={first.time_s}, force={first.force_n}, "
        f"phase={first.phase}"
    )
    assert first.phase == "push", (
        f"contact preceded uniform push: {first.phase}"
    )
    event = events[0]
    assert event.kind == "contact_impact"
    assert event.source == "contact"
    assert event.pair_id == PAIR[0]
    control_dt = rows[1].time_s - rows[0].time_s
    assert abs(event.time_s - contacts[0].time_s) <= control_dt
    return contacts[0].step


def _assert_no_later_impacts(rows: list[_Step], impact_step: int) -> None:
    later = [event for row in rows if row.step > impact_step
             for event in row.events]
    assert not later, f"contact forces repeated the impact: {later}"


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA device required"
)
def test_uniform_push_emits_one_impact_without_repeats() -> None:
    env = CollideEnv(_test_cfg())
    try:
        rows = _rollout(env)
        impact_step = _assert_single_impact(rows)
        _assert_no_later_impacts(rows, impact_step)
    finally:
        env.close()
