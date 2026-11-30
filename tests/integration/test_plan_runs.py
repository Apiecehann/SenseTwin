"""The instance runner: several controllers in one simulation, several tasks in one process.

This is the test that would catch the two ways a parallel runner goes wrong quietly. If action routing were off by a
range, two controllers would drive each other's environments and *both* success rates would be wrong in a plausible way;
if the wave loop did not close an environment before building the next, the second task would silently read the first
one's model, because this stack keeps exactly one simulation per process (``SimulationContext`` is a singleton and
``NewtonManager`` holds the solver in class attributes).

So the assertions are chosen to be unforgeable by a wrong routing: two slots of one wave, one controller that always
succeeds and one that never can, and each slot's own numbers have to come out right. It is marked `slow` and skips
itself without CUDA or the asset cache, because it builds two real Newton scenes.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
wp = pytest.importorskip("warp")
pytest.importorskip("isaaclab")

from assets.cache import CacheStatus, verify_asset  # noqa: E402
from assets.manifest import get_spec  # noqa: E402

pytestmark = pytest.mark.slow

PLAY = "OSL-MoveCup-Franka-Warp-Play-v0"
PRIMARY = "OSL-MoveCup-Franka-Warp-v0"
"""The play variant is deterministic and its horizon is the task's 22 s, so one `zero` episode finishes inside the cap."""

SHORT: dict[str, float] = {"episode_length_s": 4.0}
"""A 4 s horizon, used by the routing test to keep a neutral controller's time-out short.

Both play slots carry it, which is what keeps them in **one** wave: the runner groups slots by task id, overrides and
seed, so an override on one of them and not the other would split the scene this test exists to share.
"""


def _require_cuda_and_assets() -> None:
    """Skips the test unless a CUDA device and the robot asset set are available."""
    if not wp.get_cuda_devices():
        pytest.skip("needs a CUDA device")
    spec = get_spec("franka_panda")
    status, _ = verify_asset(spec)
    if status is not CacheStatus.COMPLETE:
        pytest.skip(f"asset set {spec.name} is {status.value}; run: python -m assets fetch {spec.name}")


def test_two_policies_share_one_simulation_and_each_keeps_its_own_numbers(tmp_path):
    """One wave, two slots, two controllers, and a third slot in a second wave — all in this one process."""
    from logger import RunDir
    from runtime.cfg import InstanceCfg
    from runtime.instance import SimInstance
    from runtime.plan import RunPlan, TaskSlot

    _require_cuda_and_assets()

    plan = RunPlan(
        slots=(
            TaskSlot(task_id=PLAY, num_envs=2, episodes=1, controller="teleport", slot_id="teleport", overrides=SHORT),
            TaskSlot(task_id=PLAY, num_envs=2, episodes=1, controller="zero", slot_id="zero", overrides=SHORT),
            TaskSlot(task_id=PRIMARY, num_envs=2, episodes=1, controller="teleport", slot_id="other-task"),
        )
    )
    waves = plan.waves()
    assert [wave.num_envs for wave in waves] == [4, 2], "the two play slots share one 4-env scene"
    assert [wave.task_id for wave in waves] == [PLAY, PRIMARY]

    run = RunDir(tmp_path, SimInstance.run_info(plan, mode="smoke", tag="instance"))
    instance = SimInstance(
        InstanceCfg(num_envs=4, seed=3, physics_preset="approximate"),
        run=run,
        max_steps=400,
        print_every=100,
    )
    try:
        outcome = instance.run_plan(plan)
    finally:
        run.close({"closed": True})

    assert outcome.complete, "every slot asked for one episode and the cap is generous"
    assert len(outcome.waves) == 2, "two task ids are two simulations, run one after the other in one process"

    # The wave's width is the sum over its slots, and the second wave is the other task's own width.
    assert [wave.num_envs for wave in outcome.waves] == [4, 2]

    by_slot = {slot.slot_id: slot for wave in outcome.waves for slot in wave.slots}
    assert set(by_slot) == {"teleport", "zero", "other-task"}
    assert by_slot["teleport"].env_range == (0, 2)
    assert by_slot["zero"].env_range == (2, 4), "each slot owns a disjoint range of the shared scene"

    # The unforgeable pair: the forcing controller succeeds in every environment it owns, the neutral one in none. A
    # routing error shows up here as teleport's success rate falling below 1 or zero's rising above 0.
    assert by_slot["teleport"].summary.success_rate == 1.0
    assert by_slot["zero"].summary.success_rate == 0.0

    # Each slot asked for *one* episode and owns two environments, and both environments finish on the same step
    # (they time out together, and the teleport fixture latches together). The batch is kept whole: a slot's target is
    # a floor on what it records, not a licence to discard episodes the simulation has already produced. Checking the
    # target inside the drain instead lost 255 of 256 finished episodes in the wide run this was found on.
    assert by_slot["zero"].summary.episodes == 2
    assert by_slot["teleport"].summary.episodes == 2

    # The second task ran at all, and its own slot is attributed to the task it ran rather than to the first one.
    assert by_slot["other-task"].task_id == PRIMARY
    assert by_slot["other-task"].summary.success_rate == 1.0

    # The metrics file is one JSON object per episode, and every line carries the slot that produced it.
    import json

    lines = [
        json.loads(line)
        for line in (run.path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(lines) == 6, f"two environments per slot, three slots: got {len(lines)}"
    assert {line["slot"] for line in lines} == {"teleport", "zero", "other-task"}
    assert {line["task_id"] for line in lines} == {PLAY, PRIMARY}
    assert [line for line in lines if line["slot"] == "zero"][0]["success"] is False

    # The plan and the instance are recorded beside the run, so a later reader knows what was asked for.
    recorded = json.loads((run.path / "plan.json").read_text(encoding="utf-8"))
    assert len(recorded["slots"]) == 3 and len(recorded["waves"]) == 2
    assert recorded["waves"][0]["ranges"] == [[0, 2], [2, 4]]


def test_the_plant_is_the_configs_and_a_slot_can_still_ask_for_the_tuning_arm(tmp_path):
    """A plan runs one arm for every slot, and that arm is the task's own.

    The plant used to be *forced* to the stiff, weightless arm whenever a scripted slot appeared — the expert was
    tuned on it, and a mixed wave has to compare its controllers on one arm. That was the wrong arm to compare on:
    measured on the cube task the expert places the cube in 8 of 8 layouts on the compensated arm and **0 of 8** on
    the arm a policy met, so a plan that collected on the tuning arm produced demonstrations of a different plant. The
    task declares its own arm now, the expert models the load itself, and a slot that wants the weightless *diagnostic*
    says so in its own overrides.
    """
    from logger import RunDir
    from runtime.cfg import InstanceCfg
    from runtime.instance import SimInstance
    from runtime.plan import RunPlan, TaskSlot

    mixed = RunPlan(
        slots=(
            TaskSlot(task_id=PRIMARY, controller="scripted", slot_id="expert"),
            TaskSlot(task_id=PRIMARY, controller="zero", slot_id="neutral"),
        )
    )
    tuning = RunPlan(
        slots=(
            TaskSlot(
                task_id=PRIMARY,
                controller="scripted",
                slot_id="expert",
                overrides={"robot_gravity_compensated": True},
            ),
        )
    )

    run = RunDir(tmp_path, SimInstance.run_info(mixed))
    instance = SimInstance(InstanceCfg(num_envs=2), run=run)
    try:
        mixed_cfg = instance.task_config(mixed.waves()[0], plan=mixed)
        assert mixed_cfg.robot_high_pd is True and mixed_cfg.robot_gravity_compensated is False
        assert instance.task_config(tuning.waves()[0], plan=tuning).robot_gravity_compensated is True
    finally:
        run.close({"closed": True})


def test_a_horizon_shorter_than_the_controllers_own_budget_is_reported(tmp_path):
    """The one misconfiguration that reads as a controller failure, so it is said out loud before anything is built.

    Measured on the scripted expert over 64 layouts: **0 of 64** succeed at the registered task's 8 s horizon, **0 of
    64** at the play variant's 12 s, and **63 of 64** at 22 s. Nothing in an episode record distinguishes "the
    controller failed" from "the episode ended while the controller was still working", so the run says which it is.
    """
    from logger import RunDir
    from runtime.cfg import InstanceCfg
    from runtime.instance import SimInstance
    from runtime.plan import RunPlan, TaskSlot

    plan = RunPlan(slots=(TaskSlot(task_id=PRIMARY, controller="scripted", slot_id="expert"),))
    wave = plan.waves()[0]
    run = RunDir(tmp_path, SimInstance.run_info(plan))
    instance = SimInstance(InstanceCfg(num_envs=1), run=run)
    try:
        cfg = instance.task_config(wave, plan=plan)
        assert instance.controller_budget("scripted") == 619, "the expert's declared phase budgets"
        assert instance.controller_budget("zero") is None, "a controller with no phase plan declares no budget"

        # The shipped horizon is 22 s = 660 steps, which covers the expert's 619-step budget, so nothing is reported.
        assert instance.horizon_warnings(cfg, wave, plan.names_for(wave)) == ()

        # At the horizon the task used to declare — 8 s, 240 steps — the same slot is reported, with both numbers, so
        # the reader can see that the episode would have ended while the controller was still working.
        cfg.episode_length_s = 8.0
        warnings = instance.horizon_warnings(cfg, wave, plan.names_for(wave))
        assert warnings and "240" in warnings[0] and "619" in warnings[0], warnings
        assert "expert" in warnings[0]

        cfg.episode_length_s = 22.0
        assert instance.horizon_warnings(cfg, wave, plan.names_for(wave)) == ()

        neutral = RunPlan(slots=(TaskSlot(task_id=PRIMARY, controller="zero", slot_id="neutral"),))
        neutral_cfg = instance.task_config(neutral.waves()[0], plan=neutral)
        assert neutral_cfg.robot_high_pd is True, "the task's own arm, for a slot that asks for nothing"
        assert instance.horizon_warnings(neutral_cfg, neutral.waves()[0], ("neutral",)) == ()
    finally:
        run.close({"closed": True})


def test_the_runner_refuses_a_resolution_the_task_cannot_live_with(tmp_path):
    """A plan that cannot be honoured costs a second, not a scene build — and it names the slot that asked."""
    from logger import RunDir
    from runtime.cfg import InstanceCfg, InstanceSpecError, PhysicsPreset
    from runtime.instance import SimInstance
    from runtime.plan import RunPlan, TaskSlot

    plan = RunPlan(slots=(TaskSlot(task_id=PRIMARY, num_envs=1, episodes=1, slot_id="arm"),))
    run = RunDir(tmp_path, SimInstance.run_info(plan))
    instance = SimInstance(InstanceCfg(num_envs=1), run=run)
    try:
        with pytest.raises(InstanceSpecError) as caught:
            instance.cfg.verify(
                {"arm": instance.task_config(plan.waves()[0]).physics_requirement},
                preset=PhysicsPreset("coarse", 120.0, 166.7),
            )
        assert "arm" in str(caught.value)
        assert "2.50" in str(caught.value), "the failure has to carry the number that failed, not just the name"
    finally:
        run.close({"closed": True})
