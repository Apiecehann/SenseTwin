"""The trials a run runs, and the seed each one is.

A run asks for *episodes*; a **collection** usually asks for *successful* episodes, which is a different question,
because how many trials a success costs is not known before the run starts. This module is that question as a value
object: where the seeds start, how many trials may run, and whether the run may stop early once enough of them
succeeded.

**A trial is a seed.** Trial ``i`` of a plan whose starting seed is ``S`` is seeded with ``S + i`` and nothing else, so
the same trial number is the same layout in every run that reaches it. That is what lets a collection and the evaluation
of the model it trained be compared on the *same* layouts, and what makes a file name of ``(seed, outcome)`` identify the
trial it holds. The seeding itself is not here — the runner installs ``S + i`` before the reset that opens the trial
(``tools/run_task.py``), the rule :func:`tools.diag_grasp.cycle_seed` measured: seeding once per cycle rather than once
per process is what makes cycle ``i``'s layout a function of ``(seed, i)``.

**Two numbers, and either may be the one that stops the run.** ``trials`` is how many trials the run may run, which is
what an evaluation means by a hundred rounds and what bounds a collection's attempts; ``successes`` is how many of them
have to succeed, which is what a collection means by fifty demonstrations. A plan with both stops at whichever comes
first and says which one it was (:meth:`TrialPlan.summary`), because *"fifty demonstrations"* and *"fifty demonstrations
out of two hundred tries"* are the same dataset and not the same result. A plan with only ``successes`` runs until it
has them, bounded by the run's own step budget.

Trials are handed out **in waves** (:meth:`TrialPlan.assign`): a run puts one trial in each of its environments, and the
wave is however many trials are in flight together. A controller that can only be restarted wholesale — the scripted
expert is one phase schedule for the whole batch — needs its waves to be *barriers*, so that no environment starts a
second trial until every trial of the wave has closed; a controller with per-environment state takes the next trial the
moment one finishes. The plan does not know which of the two it is talking to: it hands out trials either way.

This module is pure — stdlib only — because the arithmetic is where the mistakes are and it is testable without a GPU.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

__all__ = ["Trial", "TrialError", "TrialPlan"]


class TrialError(ValueError):
    """Raised when a trial plan cannot be honoured as written."""


@dataclass(frozen=True, slots=True)
class Trial:
    """One trial: a position in the plan and the seed it is run under.

    Attributes:
        index: Zero-based position in the plan [-]. Trial ``i`` is the plan's ``i``-th trial in every run.
        seed: The seed installed before the reset that opens it [-], i.e. ``start_seed + index``.
    """

    index: int
    seed: int

    @property
    def label(self) -> str:
        """Returns the trial as a short label, ``"trial 7 (seed 1007)"``.

        Returns:
            The label.
        """
        return f"trial {self.index} (seed {self.seed})"


class TrialPlan:
    """The trials a run still has to run, and what became of the ones it ran.

    Args:
        start_seed: The seed of the plan's first trial [-]. Trial ``i`` is seeded ``start_seed + i``.
        trials: Most trials the plan may hand out, or ``None`` for a plan that runs until its successes.
        successes: The plan stops as soon as this many trials have succeeded, or ``None`` for a plan that runs every
            trial it is allowed and counts the successes afterwards. An evaluation never sets it: a hundred rounds are
            a hundred rounds whether seventy of them succeed or none do.

    Raises:
        TrialError: If neither number is given (a plan with no target and no count has nothing to stop it), if either is
            not positive, or if the count cannot reach the successes — a plan that may run fewer trials than the
            successes it wants can never finish.
    """

    def __init__(
        self,
        start_seed: int,
        *,
        trials: int | None = None,
        successes: int | None = None,
    ) -> None:
        if trials is None and successes is None:
            raise TrialError(
                "a trial plan needs a number of trials, a number of successes, or both: a plan with neither has "
                "nothing to stop it"
            )
        for name, value in (("trials", trials), ("successes", successes)):
            if value is not None and int(value) < 1:
                raise TrialError(f"{name} is a count of at least one; got {value}")
        if trials is not None and successes is not None and int(successes) > int(trials):
            raise TrialError(
                f"{successes} success(es) cannot come out of {trials} trial(s): a trial succeeds at most once. Give the "
                f"plan at least {successes} trials, or drop the success target and count what the run gets"
            )
        self.start_seed = int(start_seed)
        self.trials = None if trials is None else int(trials)
        self.successes_wanted = None if successes is None else int(successes)
        self._started = 0
        self._outcomes: dict[int, bool] = {}
        self._waves = 0

    # ------------------------------------------------------------------ what the plan is

    def __repr__(self) -> str:
        """Returns a debug representation.

        Returns:
            The representation.
        """
        return (
            f"TrialPlan(start_seed={self.start_seed}, trials={self.trials}, "
            f"successes={self.successes_wanted}, started={self._started}, successes={self.successes})"
        )

    def seed_of(self, index: int) -> int:
        """Returns the seed of the plan's ``index``-th trial.

        Args:
            index: Zero-based trial index [-].

        Returns:
            The seed.

        Raises:
            TrialError: If the index is negative or is not one this plan may hand out.
        """
        if int(index) < 0:
            raise TrialError(f"a trial index counts from zero; got {index}")
        if self.trials is not None and int(index) >= self.trials:
            raise TrialError(
                f"trial {index} is past this plan's {self.trials} trial(s); its seeds stop at "
                f"{self.seed_of(self.trials - 1)}"
            )
        return self.start_seed + int(index)

    @property
    def started(self) -> int:
        """How many trials the plan has handed out [-].

        Returns:
            The count.
        """
        return self._started

    @property
    def closed(self) -> int:
        """How many handed-out trials have reported an outcome [-].

        Returns:
            The count. It is less than :attr:`started` while a wave is in flight, and after a run stops on its success
            target it is less than the trials the last wave handed out.
        """
        return len(self._outcomes)

    @property
    def successes(self) -> int:
        """How many closed trials succeeded [-].

        Returns:
            The count.
        """
        return sum(1 for success in self._outcomes.values() if success)

    @property
    def failures(self) -> int:
        """How many closed trials did not succeed [-].

        Returns:
            The count.
        """
        return sum(1 for success in self._outcomes.values() if not success)

    @property
    def complete(self) -> bool:
        """Whether the plan has what it came for [-].

        Returns:
            ``True`` when the success target is reached, or — for a plan with no success target — when every trial it
            was allowed has closed. A plan with a success target is complete while trials are still in flight: it stops
            there, because the one thing a collection knows is how many successes it wants.
        """
        if self.successes_wanted is not None:
            return self.successes >= self.successes_wanted
        return self.closed >= (self.trials or 0)

    @property
    def exhausted(self) -> bool:
        """Whether the plan has handed out every trial it is allowed to [-].

        Returns:
            ``True`` when the trial count is reached. A plan that is exhausted without its successes has failed to
            collect them, which is a result and not an error: how many trials a target costs is what the run measures.
        """
        return self.trials is not None and self._started >= self.trials

    @property
    def done(self) -> bool:
        """Whether the run has nothing left to run [-].

        Returns:
            ``True`` when the plan is complete, or when it is exhausted and every trial it handed out has closed. The
            second case is how a capped collection ends without its successes: the cap is a result, and the run stops
            rather than waiting for trials it may no longer hand out.
        """
        return self.complete or (self.exhausted and self.closed >= self._started)

    @property
    def trials_left(self) -> int | None:
        """How many more trials the plan may hand out [-].

        Returns:
            The number, or ``None`` for a plan bounded only by its successes — which is bounded in practice by the
            run's step budget, and by nothing this module knows.
        """
        if self.trials is None:
            return None
        return max(0, self.trials - self._started)

    # ------------------------------------------------------------------ handing out and reporting

    def wave(self, width: int) -> tuple[Trial, ...]:
        """Hands out the next trials to run together.

        The plan hands out what it may and no more: it never overruns its trial count, and a capped collection never
        overruns its cap. A plan with no trial count hands out a full wave every time, because how many trials the
        remaining successes cost is exactly what is not known — which is why such a run stops on its successes rather
        than on its wave.

        Args:
            width: How many trials the caller can run at once [-], i.e. its environments. Zero or negative hands out
                nothing, which is what a caller with no free environment passes.

        Returns:
            The trials, in seed order; empty when the plan is complete, exhausted or handed no width.
        """
        if int(width) <= 0 or self.complete or self.exhausted:
            return ()
        count = int(width)
        left = self.trials_left
        if left is not None:
            count = min(count, left)
        trials = tuple(
            Trial(index=index, seed=self.seed_of(index)) for index in range(self._started, self._started + count)
        )
        self._started += count
        self._waves += 1
        return trials

    def assign(
        self, *, num_envs: int, running: Mapping[int, int], barrier: bool
    ) -> tuple[tuple[int, int], ...]:
        """Returns the ``(environment, trial)`` pairs to open now.

        The plan decides *which* trials, the caller decides when it has room for them: ``running`` is what each
        environment is already doing, and the lowest-numbered free environments take the next seeds. Lowest first so
        that a partial wave is the first few worlds — a recording keeps the worlds it was asked for, and the last wave of
        a collection should open its trials in the environments the run already names.

        ``barrier`` is for a controller that cannot be restarted per environment: a wave of trials is then a *wave* in
        the strict sense, and none may start until every trial of the last one has closed. Without it an environment
        takes its next seed the moment it finishes, which is what a per-environment controller can do.

        Args:
            num_envs: How many environments the caller has [-].
            running: Environment index to the trial index it is running, for the trials still in flight.
            barrier: Whether a new wave waits for the last one to close.

        Returns:
            The pairs, in environment order; empty when there is nothing to start.
        """
        free = [env for env in range(int(num_envs)) if env not in running]
        if barrier and running:
            return ()
        trials = self.wave(len(free))
        return tuple((env, trial.index) for env, trial in zip(free, trials))

    def report(self, index: int, success: bool) -> None:
        """Records what became of a trial.

        Args:
            index: The trial's index, as :meth:`wave` handed it out.
            success: Whether the trial's episode solved the task.

        Raises:
            TrialError: If the trial was never handed out, or has already reported — either is a runner that has lost
                track of which trial an environment is on, and a count built on it would be a count of something else.
        """
        if int(index) < 0 or int(index) >= self._started:
            raise TrialError(
                f"trial {index} reported an outcome and this plan has handed out {self._started} trial(s); an outcome "
                f"belongs to a trial that was run"
            )
        if int(index) in self._outcomes:
            raise TrialError(
                f"trial {index} reported a second outcome; a trial is one episode and one seed, so its first outcome is "
                f"its only one"
            )
        self._outcomes[int(index)] = bool(success)

    # ------------------------------------------------------------------ what to write down

    def summary(self) -> dict[str, Any]:
        """Returns the plan's own account of itself, JSON-serializable.

        Returns:
            What the plan was asked for, how many trials it handed out and closed, the successes and failures, the seed
            range, and whether the target was reached or the trial count was what stopped it. It goes into the run's
            ``summary.json`` beside the episode statistics: a collection's rate is ``successes / closed``, and this is
            where both numbers come from.
        """
        last = self._started - 1
        return {
            "start_seed": self.start_seed,
            "trials": self.trials,
            "successes_wanted": self.successes_wanted,
            "waves": self._waves,
            "started": self._started,
            "closed": self.closed,
            "successes": self.successes,
            "failures": self.failures,
            "first_seed": self.start_seed if self._started else None,
            "last_seed": self.seed_of(last) if self._started else None,
            "complete": self.complete,
            "exhausted": self.exhausted,
        }
