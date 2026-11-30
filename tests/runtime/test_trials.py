"""The trial plan: which seed a trial is, and when a run has run enough of them.

This is pure arithmetic, and it is where the two numbers a run can stop on are told apart — how many trials it may run
and how many of them have to succeed — so it is tested with no simulator. What the tests pin:

* trial ``i`` is seeded ``start + i``, which is what makes a trial number mean the same layout in every run;
* a run with a success target stops the moment it has it, even with trials in flight, and a run without one does not
  stop early however well it is doing;
* a wave is one trial per environment, and only a controller that cannot be restarted per environment needs the wave
  to be a barrier;
* a plan that cannot be honoured is refused before a scene is built.
"""

from __future__ import annotations

import pytest

from runtime.trials import Trial, TrialError, TrialPlan


def test_a_trial_is_its_seed_and_the_seeds_are_consecutive() -> None:
    """Trial ``i`` is seeded ``start + i``: it is what makes two runs' trial 7 the same layout."""
    plan = TrialPlan(1000, trials=200, successes=50)

    assert plan.seed_of(0) == 1000
    assert plan.seed_of(7) == 1007
    assert [trial.seed for trial in plan.wave(3)] == [1000, 1001, 1002]
    assert [trial.index for trial in plan.wave(3)] == [3, 4, 5], "the next wave continues the sequence"


def test_a_wave_hands_out_one_trial_per_environment_in_seed_order() -> None:
    """A wave is the trials in flight together: the width is the caller's, and the order is the seeds'."""
    plan = TrialPlan(7, trials=20)

    first = plan.wave(4)
    second = plan.wave(2)

    assert [trial.index for trial in first] == [0, 1, 2, 3]
    assert [trial.index for trial in second] == [4, 5]
    assert first[0] == Trial(index=0, seed=7)
    assert first[0].label == "trial 0 (seed 7)"
    assert plan.wave(0) == (), "a caller with no free environment is handed nothing"
    assert plan.wave(-3) == ()


def test_a_success_target_stops_the_run_the_moment_it_is_met() -> None:
    """A collection knows how many successes it needs and not how many trials they cost."""
    plan = TrialPlan(500, trials=100, successes=2)
    wave = plan.wave(4)

    assert plan.complete is False and plan.done is False
    plan.report(wave[0].index, True)
    plan.report(wave[1].index, False)
    assert plan.done is False
    plan.report(wave[2].index, True)

    assert plan.complete is True and plan.done is True
    assert plan.wave(4) == (), "there is nothing left to hand out once the successes are in"
    assert (plan.started, plan.closed, plan.successes) == (4, 3, 2), "the fourth trial never reported"


def test_a_run_with_no_success_target_runs_every_trial_it_was_given() -> None:
    """A wave of 64 environments asked for 64 episodes runs 64 of them however many succeed, and is complete then."""
    plan = TrialPlan(2000, trials=4)

    for trial in plan.wave(2):
        plan.report(trial.index, True)
    assert plan.complete is False, "four trials were asked for and two have closed, all successful or not"
    for trial in plan.wave(4):
        plan.report(trial.index, False)

    assert plan.complete is True and plan.done is True
    assert (plan.successes, plan.failures) == (2, 2)
    assert plan.seed_of(3) == 2003, "the fourth trial is S + 3"


def test_the_trial_count_trims_the_wave_it_is_reached_on() -> None:
    """Five trials in waves of two are two, two, one: a wave is never wider than what is left to run."""
    plan = TrialPlan(2000, trials=5)

    assert [trial.index for trial in plan.wave(2)] == [0, 1]
    assert [trial.index for trial in plan.wave(2)] == [2, 3]
    assert [trial.index for trial in plan.wave(2)] == [4]
    assert plan.wave(2) == ()
    assert plan.started == 5 and plan.exhausted is True


def test_a_run_that_exhausts_its_trials_without_its_successes_is_done_and_incomplete() -> None:
    """A collection that hits its trial count has measured how hard the task is; it reports that rather than running on."""
    plan = TrialPlan(10, trials=6, successes=3)

    first = plan.wave(4)
    second = plan.wave(4)

    assert [trial.index for trial in first] == [0, 1, 2, 3]
    assert [trial.index for trial in second] == [4, 5], "the count trims the wave it is reached on, not the run"
    for trial in (*first, *second):
        plan.report(trial.index, False)

    assert plan.exhausted is True and plan.done is True
    assert plan.complete is False, "three successes were wanted and none came, so the run has something to report"
    assert plan.started == 6 and plan.closed == 6 and plan.successes == 0


def test_a_plan_needs_one_of_its_two_numbers_and_the_count_must_reach_the_successes() -> None:
    """Ten successes cannot come out of five trials, and saying so is cheaper than a run that cannot finish."""
    with pytest.raises(TrialError, match="cannot come out of"):
        TrialPlan(0, trials=5, successes=10)
    with pytest.raises(TrialError, match="nothing to stop it"):
        TrialPlan(0)
    with pytest.raises(TrialError, match="at least one"):
        TrialPlan(0, trials=0)
    with pytest.raises(TrialError, match="at least one"):
        TrialPlan(0, successes=0)


def test_a_plan_bounded_only_by_its_successes_hands_out_full_waves_until_it_has_them() -> None:
    """Nothing bounds such a run but the step budget, so the plan cannot trim a wave it does not have a count for."""
    plan = TrialPlan(3, successes=2)

    assert plan.trials_left is None
    assert [trial.index for trial in plan.wave(3)] == [0, 1, 2]
    assert [trial.index for trial in plan.wave(3)] == [3, 4, 5]
    plan.report(5, True)
    assert plan.exhausted is False
    plan.report(0, True)
    assert plan.complete is True and plan.done is True


def test_the_lowest_free_environments_take_the_next_seeds() -> None:
    """A wave opens in the first few worlds: a recording keeps the worlds it was asked for, so a partial one should use
    them rather than scatter its trials over the batch."""
    plan = TrialPlan(50, trials=10)

    assert plan.assign(num_envs=4, running={}, barrier=False) == ((0, 0), (1, 1), (2, 2), (3, 3))
    assert plan.assign(num_envs=4, running={0: 0, 2: 2}, barrier=False) == ((1, 4), (3, 5))


def test_a_barrier_wave_waits_for_the_last_one_and_a_stream_does_not() -> None:
    """The scripted expert is one schedule for the whole batch, so a second trial may not open until the wave closed;
    a controller with per-environment state takes its next seed the moment an environment is free."""
    barrier = TrialPlan(50, trials=4)
    assert barrier.assign(num_envs=2, running={}, barrier=True) == ((0, 0), (1, 1))
    assert barrier.assign(num_envs=2, running={0: 0}, barrier=True) == ()
    assert barrier.assign(num_envs=2, running={}, barrier=True) == ((0, 2), (1, 3))

    stream = TrialPlan(50, trials=4)
    assert stream.assign(num_envs=2, running={}, barrier=False) == ((0, 0), (1, 1))
    assert stream.assign(num_envs=2, running={1: 1}, barrier=False) == ((0, 2),)


def test_nothing_is_started_once_the_run_has_what_it_came_for() -> None:
    """A collection that already has its successes stops, whether or not the wave it started has room left."""
    plan = TrialPlan(0, trials=4, successes=1)

    assert plan.assign(num_envs=3, running={}, barrier=False) == ((0, 0), (1, 1), (2, 2))
    plan.report(0, True)
    assert plan.assign(num_envs=3, running={1: 1, 2: 2}, barrier=False) == ()


def test_an_outcome_belongs_to_a_trial_that_was_handed_out_exactly_once() -> None:
    """A report is a claim about a trial this plan ran, and a second one would double-count it."""
    plan = TrialPlan(1, trials=3)
    plan.wave(2)

    with pytest.raises(TrialError, match="handed out 2"):
        plan.report(2, True)
    plan.report(0, True)
    with pytest.raises(TrialError, match="second outcome"):
        plan.report(0, True)
    with pytest.raises(TrialError, match="belongs to a trial that was run"):
        plan.report(-1, True)


def test_the_seeds_stop_at_the_trial_count_so_a_plan_cannot_name_a_trial_it_may_not_run() -> None:
    """`seed_of` is asked for the seeds a run *will* use, and a seed past the count is a trial that cannot happen."""
    plan = TrialPlan(100, trials=3, successes=2)

    assert plan.seed_of(2) == 102
    with pytest.raises(TrialError, match="past this plan's 3 trial"):
        plan.seed_of(3)


def test_the_summary_says_what_the_run_was_asked_for_and_what_it_took() -> None:
    """A collection's rate is successes over closed trials, and the seed range is how it is reproduced."""
    plan = TrialPlan(1000, trials=8, successes=2)
    for wave, outcomes in ((plan.wave(3), (True, False, False)), (plan.wave(3), (False, True, False))):
        for trial, success in zip(wave, outcomes, strict=True):
            plan.report(trial.index, success)

    summary = plan.summary()

    assert summary == {
        "start_seed": 1000,
        "trials": 8,
        "successes_wanted": 2,
        "waves": 2,
        "started": 6,
        "closed": 6,
        "successes": 2,
        "failures": 4,
        "first_seed": 1000,
        "last_seed": 1005,
        "complete": True,
        "exhausted": False,
    }


def test_a_plan_that_has_run_nothing_reports_no_seed_range() -> None:
    """The first and last seed are ``None`` before anything was handed out, rather than an invented ``start - 1``."""
    summary = TrialPlan(4, trials=1).summary()

    assert summary["first_seed"] is None and summary["last_seed"] is None
    assert summary["complete"] is False and summary["exhausted"] is False
