"""Slots and waves: what can share one simulation, and what the runner refuses to pretend.

The grouping rules are the whole design of the parallel runner, and they are pure logic — so they are tested here, with
no simulator and no GPU, which is where the mistakes would otherwise show up as a wrong measurement rather than a
failure. The three facts they encode:

* one wave is one *built scene*, so two slots share it only when their task id, overrides and seed agree;
* a wave's slots still own disjoint ranges of the environment indices, which is what lets two controllers be compared on
  byte-identical layouts in one process;
* a plan that cannot be run is refused before anything is built.
"""

from __future__ import annotations

import pytest

from runtime.plan import PlanError, RunPlan, TaskSlot, slot_from_spec

PRIMARY = "OSL-MoveCup-Franka-Warp-v0"
PLAY = "OSL-MoveCup-Franka-Warp-Play-v0"
KNOWN = (PRIMARY, PLAY)


def test_slots_of_one_task_share_a_wave_and_different_tasks_get_their_own():
    """A wave is one built scene: two task ids are two scenes, and one process builds them one after another."""
    plan = RunPlan(
        slots=(
            TaskSlot(task_id=PRIMARY, num_envs=32, episodes=8, controller="scripted"),
            TaskSlot(task_id=PRIMARY, num_envs=16, episodes=4, controller="zero"),
            TaskSlot(task_id=PLAY, num_envs=4, episodes=1, controller="scripted"),
        )
    )
    waves = plan.waves()

    assert [wave.task_id for wave in waves] == [PRIMARY, PLAY]
    assert [wave.num_envs for wave in waves] == [48, 4]
    assert [len(wave.slots) for wave in waves] == [2, 1]
    assert plan.num_envs == 48, "the parallelism the run reaches is its widest wave"
    assert waves[0].controller is None, "two different controllers mean the runner has to route actions per slot"
    assert waves[1].controller == "scripted"


def test_the_ranges_tile_the_wave_and_never_overlap():
    """Each slot drives a contiguous block of the wave's environments — the mechanism behind the whole grouping."""
    wave = RunPlan(
        slots=(
            TaskSlot(task_id=PRIMARY, num_envs=3),
            TaskSlot(task_id=PRIMARY, num_envs=1),
            TaskSlot(task_id=PRIMARY, num_envs=4),
        )
    ).waves()[0]

    assert wave.ranges() == ((0, 3), (3, 4), (4, 8))
    assert wave.ranges()[0][0] == 0
    assert wave.ranges()[-1][1] == wave.num_envs
    for (_, stop), (start, _) in zip(wave.ranges(), wave.ranges()[1:], strict=False):
        assert stop == start, "a gap or an overlap would leave an environment driven by the wrong controller"


def test_a_slot_that_changes_the_config_or_the_seed_cannot_share_the_scene():
    """One wave is one config and one seed: a slot that differs in either gets a wave of its own, not a wrong number."""
    plan = RunPlan(
        slots=(
            TaskSlot(task_id=PRIMARY, num_envs=8),
            TaskSlot(task_id=PRIMARY, num_envs=8, overrides={"cup_spawn_mode": "proxy"}),
            TaskSlot(task_id=PRIMARY, num_envs=8, seed=11),
            TaskSlot(task_id=PRIMARY, num_envs=8),
        )
    )
    waves = plan.waves()

    assert [wave.num_envs for wave in waves] == [16, 8, 8]
    assert waves[0].slots[0].num_envs == 8 and waves[0].slots[1].num_envs == 8
    assert waves[1].overrides == {"cup_spawn_mode": "proxy"}
    assert waves[2].seed == 11


def test_a_wave_takes_its_slot_names_from_the_plan_and_not_from_its_own_positions():
    """A slot split off into its own wave keeps the name it had in the plan.

    Re-deriving names inside a wave renumbers it: the third slot of a plan whose first and third share a wave would be
    named ``PRIMARY#1`` by position, while the run records it as ``PRIMARY#2``. Two names for one slot is how a log line
    stops matching a metrics line.
    """
    plan = RunPlan(
        slots=(
            TaskSlot(task_id=PRIMARY),
            TaskSlot(task_id=PRIMARY, overrides={"cup_spawn_mode": "proxy"}),
            TaskSlot(task_id=PRIMARY),
        )
    )
    assert plan.slot_ids() == (f"{PRIMARY}#0", f"{PRIMARY}#1", f"{PRIMARY}#2")
    shared = plan.waves()[0]
    assert len(plan.waves()) == 2, "the override splits the third slot off from the first two"
    assert plan.names_for(shared) == (f"{PRIMARY}#0", f"{PRIMARY}#2")


def test_derived_slot_ids_are_stable_and_explicit_ones_win():
    plan = RunPlan(
        slots=(
            TaskSlot(task_id=PRIMARY),
            TaskSlot(task_id=PRIMARY),
            TaskSlot(task_id=PLAY, slot_id="play"),
        )
    )
    assert plan.slot_ids() == (f"{PRIMARY}#0", f"{PRIMARY}#1", "play")


def test_a_plan_that_cannot_be_run_is_refused_before_anything_is_built():
    with pytest.raises(PlanError, match="at least one slot"):
        RunPlan(slots=()).validate(known_task_ids=KNOWN)

    with pytest.raises(PlanError, match="num_envs"):
        RunPlan(slots=(TaskSlot(task_id=PRIMARY, num_envs=0),)).validate(known_task_ids=KNOWN)

    with pytest.raises(PlanError, match="episodes"):
        RunPlan(slots=(TaskSlot(task_id=PRIMARY, episodes=0),)).validate(known_task_ids=KNOWN)

    with pytest.raises(PlanError, match="duplicate slot ids"):
        RunPlan(
            slots=(
                TaskSlot(task_id=PRIMARY, slot_id="arm"),
                TaskSlot(task_id=PLAY, slot_id="arm"),
            )
        ).validate(known_task_ids=KNOWN)

    with pytest.raises(PlanError, match="not registered"):
        RunPlan(slots=(TaskSlot(task_id="OSL-Nope-v0"),)).validate(known_task_ids=KNOWN)


def test_real_registered_ids_validate_against_the_registry():
    from tasks.registry import task_ids

    plan = RunPlan(slots=(TaskSlot(task_id=PRIMARY, num_envs=2, episodes=1), TaskSlot(task_id=PLAY, num_envs=2)))
    plan.validate(known_task_ids=task_ids())
    assert PRIMARY in task_ids() and PLAY in task_ids()


def test_a_plan_round_trips_through_the_document_the_runner_writes():
    """A run records the plan it executed, so the file has to reload into the same run."""
    plan = RunPlan(
        slots=(
            TaskSlot(task_id=PRIMARY, num_envs=32, episodes=8, controller="scripted", seed=11, slot_id="a"),
            TaskSlot(task_id=PRIMARY, num_envs=32, episodes=8, controller="zero", seed=11),
        )
    )
    payload = plan.to_dict()
    again = RunPlan.from_dict(payload)

    assert again == plan
    assert payload["waves"][0]["num_envs"] == 64
    assert payload["waves"][0]["ranges"] == [[0, 32], [32, 64]]
    assert payload["slot_names"] == ["a", f"{PRIMARY}#0"], "a derived name is recorded beside the slot, not in it"
    assert payload["slots"][1]["slot_id"] == ""

    with pytest.raises(PlanError, match="slots"):
        RunPlan.from_dict({"tasks": []})


def test_a_shell_slot_spec_parses_with_every_field_optional():
    full = slot_from_spec("arm-a@OSL-MoveCup-Franka-Warp-v0:64:8:scripted:11")
    assert (full.slot_id, full.task_id, full.num_envs, full.episodes, full.controller, full.seed) == (
        "arm-a",
        PRIMARY,
        64,
        8,
        "scripted",
        11,
    )
    assert slot_from_spec(PRIMARY) == TaskSlot(task_id=PRIMARY)
    assert slot_from_spec(f"{PRIMARY}:16") == TaskSlot(task_id=PRIMARY, num_envs=16)
    assert slot_from_spec(f"{PRIMARY}:16:4").controller == "zero", "the default controller is the cheapest honest one"

    with pytest.raises(PlanError, match="integer"):
        slot_from_spec(f"{PRIMARY}:many")
    with pytest.raises(PlanError, match="five fields"):
        slot_from_spec(f"{PRIMARY}:1:1:zero:7:extra")
    with pytest.raises(PlanError, match="no task id"):
        slot_from_spec(":16")
