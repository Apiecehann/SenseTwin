"""Control-step ordering in the shared execution engine."""

from __future__ import annotations

from typing import Any

from sensetwin.runtime.execution import WaveExecution, WaveHooks


class _Env:
    def __init__(self, events: list[str]) -> None:
        self.events = events
        self.calls = 0

    def step(self, action: Any) -> None:
        self.calls += 1
        self.events.append(f"step:{action}")

    def drain_episodes(self) -> list[dict[str, Any]]:
        self.events.append("drain")
        return [{"env_id": 0}] if self.calls == 1 else []


def test_wave_execution_uses_one_control_order() -> None:
    events: list[str] = []
    hooks = WaveHooks(
        action=lambda: events.append("action") or 7,
        before_step=lambda step: events.append(f"before:{step}") or "capture",
        after_step=lambda action, capture, _result, step: events.append(
            f"after:{action}:{capture}:{step}"
        ),
        episode=lambda finished, step: events.append(
            f"episode:{finished['env_id']}:{step}"
        ),
        after_episodes=lambda step: events.append(f"batch:{step}"),
        done=lambda: len(events) > 0 and "batch:0" in events,
    )

    result = WaveExecution(
        _Env(events),
        max_steps=4,
        hooks=hooks,
    ).run()

    assert result.steps == 1
    assert events == [
        "action",
        "before:0",
        "step:7",
        "after:7:capture:0",
        "drain",
        "episode:0:0",
        "batch:0",
    ]


def test_wave_execution_closes_driver_after_failure() -> None:
    events: list[str] = []
    env = _Env(events)
    env.step = lambda action: events.append("step")
    hooks = WaveHooks(
        action=lambda: events.append("action") or 0,
        after_step=lambda *_args: (_ for _ in ()).throw(RuntimeError("fail")),
        close=lambda: events.append("close"),
    )

    try:
        WaveExecution(env, max_steps=1, hooks=hooks).run()
    except RuntimeError as exc:
        assert str(exc) == "fail"
    else:
        raise AssertionError("the execution error was swallowed")

    assert events == ["action", "step", "close"]
