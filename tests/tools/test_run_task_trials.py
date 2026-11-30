"""The trial plan: the waves a run is stepped in, the reset that opens a trial, and the lines a run reports.

`tests/tools/test_run_task_flags.py` pins what the run tool refuses from its arguments; the cases here are the plan
behind those arguments - a wave opens at most one trial per environment, a recycled episode is not the trial that
opened it, and the trial line, the budget warning and the incomplete line are what the plan says afterwards.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("isaaclab")

from tools.run_task import (  # noqa: E402
    incomplete_line,
    trial_budget,
    trial_line,
    trial_plan_for,
)

from _run_task_scene import TASK  # noqa: E402


def test_a_run_is_waves_of_one_trial_per_environment(tmp_path: Path) -> None:
    """A run of four episodes in two environments is two waves of two, and that is what the expert needs.

    The scripted expert is one phase schedule for the whole batch, so an environment's *second* episode replays its
    last phase (`SimInstance.reuse_warnings` measured 0 of the next 32 succeeding). A wave therefore opens at most one
    trial per environment and the schedule is restarted between waves, which is why the run asks the check for a wave
    of two episodes in two environments and never for four in two.
    """
    from runtime.instance import SimInstance
    from runtime.plan import RunPlan, TaskSlot
    from tasks.registry import load_cfg

    plan = trial_plan_for("smoke", seed=7, episodes=4, successes=None)
    assert plan.assign(num_envs=2, running={}, barrier=True) == ((0, 0), (1, 1))
    assert plan.assign(num_envs=2, running={0: 0}, barrier=True) == (), "a wave waits for the one before it"
    assert plan.assign(num_envs=2, running={}, barrier=True) == ((0, 2), (1, 3))

    cfg = load_cfg(TASK)()
    wave = RunPlan(
        slots=(TaskSlot(task_id=TASK, controller="scripted", num_envs=2, episodes=min(4, 2)),)
    ).waves()[0]
    assert SimInstance.reuse_warnings(cfg, wave, ("slot-0",)) == ()

    naive = RunPlan(slots=(TaskSlot(task_id=TASK, controller="scripted", num_envs=2, episodes=4),)).waves()[0]
    assert SimInstance.reuse_warnings(cfg, naive, ("slot-0",)), (
        "the check still refuses a slot that asks one environment for two episodes, which is what makes the wave "
        "above a wave rather than a formality"
    )


def test_the_trial_line_says_what_the_successes_cost() -> None:
    """A run's episodes say how many succeeded; the trial line says how many tries and which seeds they were."""
    from runtime.trials import TrialPlan

    plan = trial_plan_for("collect", seed=1000, episodes=4, successes=2)
    plan.wave(4)
    for trial, success in ((0, False), (1, True), (2, True)):
        plan.report(trial, success)

    line = trial_line(plan, waves=1, off_trial=0)

    assert "4 started of 4 allowed" in line
    assert "3 closed, 2 success (66.7%)" in line
    assert "seeds 1000..1003" in line and "stopping at 2 success(es)" in line
    assert trial_line(plan, waves=1, off_trial=2).endswith("dropped 2 episode(s) that no trial claimed")
    empty = trial_line(TrialPlan(5, trials=2), waves=0, off_trial=0)
    assert "0 success (n/a)" in empty and "no seed" in empty, "a run that ran nothing has no rate and no seeds"


def test_a_collection_that_missed_its_target_says_which_number_stopped_it() -> None:
    """'0 of 3 successes in 6 trials' and '0 of 3 in the steps it was allowed' ask different things of the reader."""
    from runtime.trials import TrialPlan

    capped = TrialPlan(0, trials=6, successes=3)
    for trial in capped.wave(6):
        capped.report(trial.index, False)
    assert "0/3 successful episode(s)" in incomplete_line(capped, max_steps=999)
    assert "the 6 trial(s) it was allowed" in incomplete_line(capped, max_steps=999)

    starved = TrialPlan(0, successes=3)
    starved.wave(2)
    assert "the 999 step(s) it was allowed" in incomplete_line(starved, max_steps=999)


def test_a_run_that_cannot_fit_its_trials_in_its_step_budget_is_warned_about() -> None:
    """`--max-steps` is a total cap and a run is more than one wave, so the two numbers have to be compared."""
    from runtime.trials import TrialPlan

    plan = trial_plan_for("eval", seed=0, episodes=200, successes=None)
    warning = trial_budget(plan, num_envs=64, horizon=660, max_steps=2000)
    assert warning is not None and "up to 2640 step(s)" in warning and "2000" in warning
    assert trial_budget(plan, num_envs=64, horizon=660, max_steps=2640) is None
    assert trial_budget(TrialPlan(0, successes=50), num_envs=1, horizon=660, max_steps=1) is None, (
        "a run bounded only by its successes has no worst case to compute"
    )


def test_a_controller_that_can_reset_per_environment_is_not_refused(tmp_path: Path) -> None:
    """The same shape with a controller that has no per-environment state to go stale is a warning, not a refusal."""
    from control import ZeroController, resets_per_environment

    assert not resets_per_environment(ZeroController())
    from policy import ACTConfig, ACTPolicy, ModelController, Normalizer
    import torch

    policy = ACTPolicy(
        ACTConfig(observation_dim=4, action_dim=2, chunk_size=2, hidden_dim=8, dim_feedforward=16,
                  encoder_layers=1, decoder_layers=1, nheads=2, latent_dim=2, dropout=0.0),
        Normalizer(torch.zeros(4), torch.ones(4), torch.zeros(2), torch.ones(2)),
    )
    assert resets_per_environment(ModelController(policy, groups=("policy",))), (
        "a model policy's chunk is per environment, which is what the flag reports"
    )


# ------------------------------------------------------------------ opening a trial


class _FakeExporter:
    """Records which environments had a buffer dropped, in order."""

    def __init__(self) -> None:
        self.discarded: list[int] = []

    def discard(self, env_id: int) -> None:
        self.discarded.append(int(env_id))


class _FakeEnv:
    """An environment whose reset *files the episode it was in*, which is what ``tasks.env._reset_idx`` does.

    The filed episode carries the fragment's own step count, and that is the number that made the bug visible: a trial
    closed from it reported the fragment's length while its own recording held one row.
    """

    def __init__(self, fragments: dict[int, int]) -> None:
        self.fragments = dict(fragments)
        self.resets: list[tuple[int, int]] = []
        self._filed: list[dict[str, int]] = []

    def reset(self, *, seed: int, env_ids: list[int]) -> None:
        env_id = int(env_ids[0])
        steps = self.fragments.pop(env_id, 0)
        if steps:
            # `_record_episodes` skips a reset with nothing to record, which is an environment that never stepped.
            self._filed.append({"env_id": env_id, "steps": steps})
        self.resets.append((env_id, int(seed)))

    def drain_episodes(self) -> list[dict[str, int]]:
        filed, self._filed = self._filed, []
        return filed


def test_opening_a_trial_drops_the_fragment_the_reset_files():
    """The regression: a wave's reset files the episode the environment was in, and that episode is not the trial's.

    Measured on a 32-environment collection: 14 of one wave's episodes were closed from these fragments — reported with
    the fragment's step count while the recording's buffer for the trial that had just opened held a single row — and
    58,177 rows of the recording then belonged to no episode at all, so the conversion dropped them.
    """
    from tools.run_task import open_trials

    env = _FakeEnv({3: 443})  # environment 3 recycled for 443 steps; environment 5 never stepped
    exporter = _FakeExporter()
    dropped = open_trials(env, exporter, [(3, 10), (5, 11)], seed_of=lambda trial: 1000 + trial)

    assert env.resets == [(3, 1010), (5, 1011)], "a trial is a seed, and the reset that opens it is given one"
    assert dropped == 1, "only the environment that recycled filed a fragment"
    assert exporter.discarded == [3, 3, 5], (
        "the fragment's buffer goes with the trial's, and the fragment's goes with it rather than being attributed "
        "to the trial that opened a step earlier"
    )
