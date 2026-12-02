"""The trials a run opens, and the lines that say what they cost.

A run's episode statistics say how many succeeded; what this file holds is the run's own half of the arithmetic
`:mod:`runtime.trials` owns — the plan a mode asks for, the reset that opens a wave, the warning a step cap earns and
the two lines a finished or a short run prints. It sits beside the tool because the tool's ``main`` is a sequence of
stages and this is the one the loop is built on.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from typing import Any

from sensetwin.runtime.trial_reset import reset_trial
from sensetwin.runtime.trials import TrialError, TrialPlan


def trial_plan_for(mode: str, *, seed: int, episodes: int, successes: int | None) -> TrialPlan:
    """Returns the trials a run's mode asks for.

    The one place the two questions a run can ask are told apart. Every mode runs ``--episodes`` trials, one seed each;
    a **collection** may additionally stop early on a number of successes, because how many trials a demonstration costs
    is what collecting is measuring. An **evaluation** may not: a hundred rounds are a hundred rounds whether seventy of
    them succeed or none do, and a rate over however many rounds it took to reach seventy successes is not a rate.

    Args:
        mode: The run's mode, one of ``smoke``/``eval``/``collect``.
        seed: The seed of the first trial [-].
        episodes: Trials the run may run [-], which is what the run has always counted.
        successes: Successes a collection stops at, or ``None``.

    Returns:
        The plan.

    Raises:
        TrialError: If a mode that counts trials was given a success target, or if the numbers cannot reach what the
            run asked for. Both are usage errors: they are answerable from the arguments, before a scene exists.
    """
    if mode == "collect":
        return TrialPlan(seed, trials=episodes, successes=successes)
    if successes is not None:
        raise TrialError(
            f"--successes stops a collection when its target is reached, and --mode {mode} is not a collection: an "
            f"evaluation's width is its number of seeds, so a run that stopped after {successes} successes would report "
            f"a rate over however many rounds it took to get them"
        )
    return TrialPlan(seed, trials=episodes)


def open_trials(
    env: Any,
    exporter: Any,
    pairs: Sequence[tuple[int, int]],
    *,
    seed_of: Callable[[int], int],
) -> int:
    """Opens one trial per environment, and returns how many recycled episodes that cost.

    A wave is one trial per environment, and opening one is three statements with a trap in the middle of them.

    The buffer is dropped *before* the reset: an environment that finished its trial recycles into an episode nobody
    asked for, and the rows that fragment wrote belong to no trial, so the trial about to open has to start at row
    zero of the recording's own account of it (:meth:`runtime.record.EpisodeRecorder.discard`).

    The trap is that **the reset files an episode of its own**. ``tasks.env._reset_idx`` records the episode the
    environment was in before it writes the new one, and at a wave boundary that is the fragment. Left in the log it is
    handed to the next drain, which finds a trial waiting for that environment and closes the *fragment* as if it were
    the trial: the episode is reported with the fragment's step count while the recording's buffer for the trial that
    opened a step ago holds a single row. Measured on a 32-environment collection, that was 14 of one wave's episodes
    and 58,177 rows the conversion had to drop.

    Args:
        env: The environment, whose reset files the episode it was in.
        exporter: The recorder, whose buffer is dropped for each environment.
        pairs: ``(env_id, trial)`` for the wave being opened.
        seed_of: Returns a trial's seed. A trial *is* a seed: `torch.manual_seed` is what the layout sampler draws
            from and `seed=` is what the arm's own reset offsets are drawn from, so the reset that opens a trial is
            seeded and the trial's layout is a function of the seed alone.

    Returns:
        How many recycled episodes the resets filed and this dropped [-].
    """
    dropped = 0
    for env_id, trial in pairs:
        reset_trial(
            env,
            env_id,
            trial,
            seed_of=seed_of,
            exporter=exporter,
        )
        for stale in env.drain_episodes():
            exporter.discard(int(stale["env_id"]))
            dropped += 1
    return dropped


def trial_budget(plan: TrialPlan, *, num_envs: int, horizon: int, max_steps: int) -> str | None:
    """Returns a warning when a plan cannot fit in the run's step budget, or ``None``.

    ``--max-steps`` is a *total* cap and a run is more than one wave, so a collection that fits two hundred trials into
    four waves needs four horizons of steps and not one. The arithmetic is done here rather than left to be discovered
    as a run that stops with "only 12 trials closed" — and it is a warning rather than a refusal because a plan bounded
    only by its successes has no worst case to compute, and a run that stops early still measured every trial it ran.

    Args:
        plan: The run's trial plan.
        num_envs: Environments the run has [-].
        horizon: Control steps one episode is allowed [steps].
        max_steps: The run's own step cap [steps].

    Returns:
        The warning, or ``None`` when the plan fits or cannot be bounded.
    """
    if plan.trials is None:
        return None
    waves = -(-int(plan.trials) // max(1, int(num_envs)))
    needed = waves * int(horizon)
    if needed <= int(max_steps):
        return None
    return (
        f"{plan.trials} trial(s) in waves of {num_envs} is up to {needed} step(s) and the run allows {max_steps}: it "
        f"stops on --max-steps before it stops on its trials. Raise --max-steps, or lower --episodes"
    )


def trial_line(plan: TrialPlan, *, waves: int, off_trial: int) -> str:
    """Returns the one-line report of what a run's trials did.

    A run's episode statistics say how many succeeded; this says what they cost, in trials and in seeds. "Fifty
    demonstrations" and "fifty demonstrations out of seventy-four tries, seeds 1000 to 1073" are the same dataset and
    not the same result, and only the second one says how hard the task was.

    Args:
        plan: The run's trial plan, after the loop.
        waves: How many waves of trials the run opened [-].
        off_trial: Episodes an environment ran outside a trial, which were dropped [-].

    Returns:
        The report.
    """
    summary = plan.summary()
    rate = f"{100.0 * summary['successes'] / summary['closed']:.1f}%" if summary["closed"] else "n/a"
    seeds = (
        f"seeds {summary['first_seed']}..{summary['last_seed']}"
        if summary["first_seed"] is not None
        else "no seed"
    )
    asked = f" of {summary['trials']} allowed" if summary["trials"] is not None else ""
    wanted = (
        f", stopping at {summary['successes_wanted']} success(es)"
        if summary["successes_wanted"] is not None
        else ""
    )
    line = (
        f"trials: {summary['started']} started{asked}, {summary['closed']} closed, {summary['successes']} success "
        f"({rate}), {seeds}, {waves} wave(s){wanted}"
    )
    if off_trial:
        line += f"; dropped {off_trial} episode(s) that no trial claimed"
    return line


def incomplete_line(plan: TrialPlan, *, max_steps: int) -> str:
    """Returns why a run stopped before it had what it was asked for.

    Args:
        plan: The run's trial plan, after the loop.
        max_steps: The step cap the run was given [steps].

    Returns:
        The reason, naming whether the trial count or the step budget is what stopped it — the two ask for different
        things from whoever reads the number.
    """
    summary = plan.summary()
    seeds = (
        f"seeds {summary['first_seed']}..{summary['last_seed']}"
        if summary["first_seed"] is not None
        else "no seed ran"
    )
    counted = (
        f"{summary['successes']}/{summary['successes_wanted']} successful episode(s)"
        if summary["successes_wanted"] is not None
        else f"{summary['closed']}/{summary['trials']} trial(s)"
    )
    if summary["exhausted"]:
        stopped = f"the {summary['trials']} trial(s) it was allowed"
    else:
        stopped = f"the {max_steps} step(s) it was allowed"
    return f"only {counted} closed ({seeds}); {stopped} stopped the run"


def run_exit_code(trials: TrialPlan, args: argparse.Namespace) -> int:
    if not trials.complete:
        # Said by name rather than left as a short episode count: for a collection the interesting number is how
        # many trials its successes cost, and "only 47/50" alone does not say whether the cap or the step budget
        # was what stopped it.
        print(f"[run] WARNING: {incomplete_line(trials, max_steps=args.max_steps)}", file=sys.stderr)
        return 1
    return 0
