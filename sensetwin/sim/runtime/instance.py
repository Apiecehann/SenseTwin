"""The runner: one process, several tasks, as many environments as the GPU holds.

This is the answer to "why are there four Python processes fighting over one GPU". A wave builds **one** environment with
every slot's environments in it, steps the whole batch in one call, and routes each slot's slice of the action tensor to
that slot's own controller — so two controllers meet byte-identical layouts, and a sweep of sixteen layouts is sixteen
environments in one simulation rather than sixteen sequential arms. Waves then run one after another in the same process,
each environment closed — which releases the process-wide simulation singleton — before the next is built, so several
task ids are one command instead of several shells.

Three things about the shape of this loop are deliberate and worth stating before they are rediscovered:

* **A slot that has finished keeps being stepped and is ignored.** The simulation is one call over the whole batch, so
  there is no way to shrink it; driving a finished slot's slice with a neutral action and discarding its records is the
  honest version of "stop that one". A per-environment mask would make a wave's cost depend on which slot finished
  first, which is a measurement contaminant rather than a saving.
* **A slot's controller is asked for the whole batch and only its own slice is used.** A controller here is a vectorised
  function of the environment's state with per-environment internal state and no cross-environment coupling, so calling
  it for environments it does not own cannot influence the ones it does; it costs a second evaluation of a tensor
  expression against a physics step that is two orders of magnitude larger. The alternative — an env proxy that slices
  every
  attribute the controller might read — is a much larger surface for a much smaller saving.
* **The requirement check happens before the environment is built.** A task whose contact this resolution cannot resolve
  is refused in the first second, naming the slot and the numbers, rather than after a twenty-minute run that produced a
  bad grasp.

The values a run returns — :class:`SlotResult`, :class:`WaveResult` and :class:`InstanceRun` — are in
:mod:`runtime.results` and re-exported here, so what is below is the runner and nothing else.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Sequence

import torch

from sensetwin.sim.logger import EpisodeRecord, MetricsRecorder, MetricsSummary, RunDir, RunInfo
from sensetwin.envs.controllers import CONTROLLERS, build_controller, resets_per_environment
from sensetwin.sim.runtime.cfg import InstanceCfg, InstanceSpecError
from sensetwin.sim.runtime.plan import RunPlan, Wave
from sensetwin.sim.runtime.results import InstanceRun, SlotResult, WaveResult
from sensetwin.envs.registry import load_cfg, load_env, task_ids

__all__ = ["InstanceRun", "SimInstance", "SlotResult", "WaveResult", "describe_plan", "load_plan"]


class SimInstance:
    """Runs a plan in one process, one simulation at a time.

    Args:
        cfg: The instance-level configuration: resolution, width, seed, device, capture flag, viewer.
        run: Where to write the plan, the resolved configs and one metrics line per episode.
        max_steps: Hard cap on environment steps per wave, as a runaway guard.
        print_every: Print progress every N finished episodes across the run.
    """

    def __init__(
        self,
        cfg: InstanceCfg,
        *,
        run: RunDir,
        max_steps: int = 20_000,
        print_every: int = 1,
    ) -> None:
        self.cfg = cfg
        self.run = run
        self.max_steps = int(max_steps)
        self.print_every = max(1, int(print_every))
        self._finished = 0

    # ------------------------------------------------------------------ building

    def task_config(self, wave: Wave, *, plan: RunPlan | None = None) -> Any:
        """Builds the task config a wave will be constructed from, and checks it against the instance.

        Args:
            wave: The wave to configure.
            plan: The plan the wave came from, so that a requirement failure names a slot the way the plan does. Taken
                from the wave alone when omitted, which is right for a wave whose slots all carry explicit names.

        Returns:
            The configured task config, whose scene width is the **wave's** total rather than the instance's default —
                one simulation holds every slot's share, which is what makes the ranges mean anything.

        Raises:
            InstanceSpecError: If the task's requirement is not met by the instance's resolution, or a slot asked for
                something the config has no field for.
        """
        cfg = load_cfg(wave.task_id)()
        for slot in wave.slots:
            for name, value in slot.overrides.items():
                if not hasattr(cfg, name):
                    raise InstanceSpecError(
                        [f"slot {slot.slot_id!r} overrides {name!r}, which task {wave.task_id!r} has no field for"],
                        context=wave.task_id,
                    )
                setattr(cfg, name, value)
        # **The plant is the config's, and no controller chooses it.** This used to force the stiff, *weightless* arm
        # for any wave holding a scripted slot — the expert was tuned on that arm, and a wave runs one arm for all its
        # slots. That made every scripted collection a recording of a *different plant* from the one a policy was
        # evaluated on: measured on the cube task, the same expert placed the cube in **8 of 8** layouts on the
        # compensated arm and **0 of 8** on the arm a policy met. The task declares its own arm now
        # (`tasks.cfg.robot_high_pd`: the stiff differential-IK gains, the weight kept) and the expert models the load
        # itself (`hardware.robots.gravity`), so a wave that mixes controllers still compares them on one arm, and that
        # arm is the task's. A slot that wants another arm states it in its own ``overrides``.
        self.cfg.apply(cfg, num_envs=wave.num_envs)
        names = (
            plan.names_for(wave)
            if plan is not None
            else RunPlan(slots=wave.slots).names_for(wave)
        )
        self.cfg.verify(
            {name: cfg.physics_requirement for name in names},
            context=wave.task_id,
        )
        return cfg

    # ------------------------------------------------------------------ running

    @staticmethod
    def controller_budget(controller_name: str) -> int | None:
        """Returns the control steps a controller needs for one attempt, or ``None`` when it does not declare one.

        Only the scripted expert declares a budget, and it is the interesting case: it is a *phase plan*, so it has a
        known length and can be checked against the episode horizon in advance. The value is the declared sum of the
        phases' budgets (619 steps for this task at the shipped settings), which is an upper bound — a phase ends as
        soon as it reaches its tolerance — so a horizon below it may still suffice in practice, and the warning is a
        warning rather than a refusal.

        Args:
            controller_name: One of :data:`control.CONTROLLERS`.

        Returns:
            Control steps, or ``None``.
        """
        if controller_name != "scripted":
            return None
        from sensetwin.envs.controllers.scripted import PickPlaceScriptedController

        return int(PickPlaceScriptedController().total_steps)

    @staticmethod
    def horizon_warnings(cfg: Any, wave: Wave, names: Sequence[str]) -> tuple[str, ...]:
        """Reports slots whose controller cannot finish inside the episode horizon.

        Cheap and worth having, because the failure it catches is silent and looks like a controller failure: an episode
        that ends at the horizon reports `success=False` with nothing in the record to say the controller was still
        working. Measured on the scripted expert over 64 layouts, the same wave gives **0 of 64** at the registered 8 s
        horizon, **0 of 64** at the play variant's 12 s, and **63 of 64** at 22 s, because success latches at ~531 steps
        and the expert's own budget is 619.

        Args:
            cfg: The task config the wave will be built from.
            wave: The wave.
            names: Slot names, in slot order.

        Returns:
            One line per slot whose controller declares a budget larger than the horizon, empty when none does.
        """
        control_dt = float(cfg.sim.dt) * int(cfg.decimation)
        horizon = int(round(float(cfg.episode_length_s) / control_dt)) if control_dt > 0 else 0
        out: list[str] = []
        for name, slot in zip(names, wave.slots, strict=True):
            budget = SimInstance.controller_budget(slot.controller)
            if budget is not None and horizon < budget:
                out.append(
                    f"slot {name!r}: controller {slot.controller!r} declares {budget} control steps and the horizon is "
                    f"{horizon} ({float(cfg.episode_length_s):g} s); an episode that ends there reports a failure the "
                    f"controller never had the time to avoid"
                )
        return tuple(out)

    @staticmethod
    def reuse_warnings(cfg: Any, wave: Wave, names: Sequence[str]) -> tuple[str, ...]:
        """Reports slots that ask a controller for more episodes than it has environments to run them in.

        The failure this catches is silent and it looks like a bad policy: the scripted expert is **one phase schedule
        shared by the whole wave**, because every one of its phases is vectorised over the batch, and nothing restarts it
        per environment. Once it has reached its last phase it stays there, so every episode after an environment's first
        replays the release and the object is never picked up again. Measured on this task at the registered 22 s
        horizon: with 16 environments and 48 episodes, **15 of the 16 first episodes succeeded and 0 of the next 32**,
        against **63 of 64** when every environment runs exactly one episode. A controller that *can* be reset per
        environment (``control.base.resets_per_environment``) has no such ceiling and is not reported.

        Args:
            cfg: The task config the wave will be built from.
            wave: The wave.
            names: Slot names, in slot order.

        Returns:
            One line per slot that would reuse an environment, empty when none would.
        """
        out: list[str] = []
        for name, slot in zip(names, wave.slots, strict=True):
            if slot.episodes <= slot.num_envs:
                continue
            if resets_per_environment(build_controller(slot.controller)):
                continue
            out.append(
                f"slot {name!r}: controller {slot.controller!r} is one schedule shared by every environment and cannot "
                f"be reset per environment, but the slot asks for {slot.episodes} episodes in {slot.num_envs}; every "
                f"episode after the first per environment would replay its last phase - give it one episode per "
                f"environment, or a controller that declares resets_per_environment"
            )
        return tuple(out)

    def run_plan(self, plan: RunPlan) -> InstanceRun:
        """Runs every wave of a plan, in order, in this process.

        The run directory belongs to the caller, which is why this takes no path: one run is one directory, and a runner
        that could create a second one would be able to hide half its own results. What the runner *does* write is what
        only it knows — the plan it was handed and the instance it ran it in — so that a run's provenance does not
        depend on which command line started it.

        Args:
            plan: The plan to run.

        Returns:
            The outcome.
        """
        plan.validate(known_task_ids=task_ids())
        self.run.write_json("plan.json", plan.to_dict())
        self.run.write_json("instance.json", self.cfg.as_dict())
        started = time.perf_counter()
        results: list[WaveResult] = []
        for wave in plan.waves():
            results.append(self.run_wave(wave, plan=plan))
        elapsed = time.perf_counter() - started
        return InstanceRun(run=self.run, plan=plan, waves=tuple(results), wall_s=elapsed)

    def run_wave(self, wave: Wave, *, plan: RunPlan) -> WaveResult:
        """Builds one simulation, drives every slot in it, and closes it.

        Args:
            wave: The wave to run.
            plan: The plan the wave came from, for the slot names.

        Returns:
            The wave's result.
        """
        cfg = self.task_config(wave, plan=plan)
        slot_names = plan.names_for(wave)
        ranges = wave.ranges()

        for warning in self.horizon_warnings(cfg, wave, slot_names):
            print(f"[instance] WARNING: {warning}")
        for warning in self.reuse_warnings(cfg, wave, slot_names):
            print(f"[instance] WARNING: {warning}")

        build_started = time.perf_counter()
        env = load_env(wave.task_id)(cfg)
        build_s = time.perf_counter() - build_started

        controllers = [
            build_controller(slot.controller, slot.seed if slot.seed is not None else cfg.seed)
            for slot in wave.slots
        ]
        for controller in controllers:
            controller.reset()
        recorders = [MetricsRecorder(expected_episodes=slot.episodes) for slot in wave.slots]
        owner = self._owner_tensor(env, ranges)
        done = [False] * len(wave.slots)

        described = ", ".join(
            f"{name}:{slot.controller}[{start}:{stop}]"
            for name, slot, (start, stop) in zip(slot_names, wave.slots, ranges, strict=True)
        )
        print(f"[instance] wave {wave.index}: {wave.task_id} x{wave.num_envs} envs ({described})")

        steps = 0
        started = time.perf_counter()
        try:
            while not all(done) and steps < self.max_steps:
                actions = self._actions(env, controllers, ranges, done)
                env.step(actions)
                steps += 1
                # One drain can hold a whole batch that finished together — every environment of a slot usually times
                # out on the same step — so the target is evaluated *after* the batch rather than inside it. Checking
                # mid-batch would drop the rest of a batch the simulation had already produced: with 256 environments
                # and a one-episode target it recorded exactly one episode and discarded 255 finished ones.
                for finished in env.drain_episodes():
                    index = int(owner[int(finished["env_id"])])
                    if getattr(controllers[index], "resets_per_environment", False):
                        # An episode ended on a different step per environment, so the simulation reset a *slice* of
                        # the batch inside the step. A controller with per-environment state has stale state for
                        # exactly those environments: a model policy's chunk would be replayed into the new episode
                        # for up to a whole chunk. A controller whose state is one schedule shared by every
                        # environment - the scripted expert's phase plan - leaves the flag unset and is only reset at
                        # the start of a wave, because restarting it for one finished environment would restart the
                        # others mid-episode. See :mod:`control.base`.
                        controllers[index].reset([int(finished["env_id"])])
                    if done[index]:
                        continue  # this slot finished on an earlier step; its later episodes are not its to record
                    env_id = int(finished.pop("env_id"))
                    record = EpisodeRecord(
                        env_id=env_id, episode=recorders[index].next_episode_index(env_id), **finished
                    )
                    record.extra["slot"] = slot_names[index]
                    record.extra["task_id"] = wave.task_id
                    recorders[index].add(record)
                    self.run.append_metrics(record.to_json_dict())
                    self._finished += 1
                    if self._finished % self.print_every == 0:
                        print(
                            f"[instance] episode {self._finished:5d} slot={slot_names[index]:<28s} "
                            f"env={env_id:5d} steps={record.steps:5d} return={record.total_return:9.3f} "
                            f"success={record.success}"
                        )
                for index, slot in enumerate(wave.slots):
                    if not done[index] and len(recorders[index].records) >= slot.episodes:
                        done[index] = True
        finally:
            wall_s = time.perf_counter() - started
            env.close()

        slots = tuple(
            SlotResult(
                slot_id=name,
                task_id=wave.task_id,
                controller=slot.controller,
                env_range=ranges[index],
                num_envs=slot.num_envs,
                episodes=slot.episodes,
                finished=len(recorders[index].records),
                summary=recorders[index].summary(),
                steps=steps,
                wall_s=wall_s,
            )
            for index, (name, slot) in enumerate(zip(slot_names, wave.slots, strict=True))
        )
        for slot in slots:
            print(f"[instance] {slot.slot_id}: {slot.summary.format_line()}")

        return WaveResult(
            index=wave.index,
            task_id=wave.task_id,
            num_envs=wave.num_envs,
            steps=steps,
            wall_s=wall_s + build_s,
            build_s=build_s,
            slots=slots,
        )

    # ------------------------------------------------------------------ internals

    @staticmethod
    def _owner_tensor(env: Any, ranges: Sequence[tuple[int, int]]) -> torch.Tensor:
        """Returns an ``(num_envs,)`` tensor mapping each environment to the slot that owns it.

        Args:
            env: The built environment.
            ranges: Each slot's half-open range.

        Returns:
            An ``int64`` tensor on the environment's device.
        """
        owner = torch.zeros((env.num_envs,), dtype=torch.int64, device=env.device)
        for index, (start, stop) in enumerate(ranges):
            owner[start:stop] = index
        return owner

    @staticmethod
    def _actions(
        env: Any,
        controllers: Sequence[Any],
        ranges: Sequence[tuple[int, int]],
        done: Sequence[bool],
    ) -> torch.Tensor:
        """Composes one action tensor from every slot's own controller.

        Each controller is asked for the whole batch and only its own slice is kept, which is sound because a controller
        here has per-environment state and no cross-environment coupling; see the module docstring. A finished slot's
        slice is left at zero.

        Args:
            env: The built environment.
            controllers: One controller per slot.
            ranges: Each slot's half-open range.
            done: Whether each slot has finished.

        Returns:
            An ``(num_envs, action_dim)`` tensor on the environment's device.
        """
        actions = torch.zeros((env.num_envs, env.action_manager.total_action_dim), dtype=torch.float32, device=env.device)
        for index, controller in enumerate(controllers):
            if done[index]:
                continue
            start, stop = ranges[index]
            proposed = controller.act(env)
            if isinstance(proposed, torch.Tensor):
                actions[start:stop] = proposed[start:stop].to(device=env.device, dtype=torch.float32)
            else:  # a controller that hands back something array-like (a warp array, a list)
                actions[start:stop] = torch.as_tensor(proposed, device=env.device, dtype=torch.float32)[start:stop]
        return actions

    # ------------------------------------------------------------------ convenience

    @staticmethod
    def run_info(plan: RunPlan, *, mode: str = "collect", tag: str = "") -> RunInfo:
        """Returns the run identity for a plan.

        Args:
            plan: The plan about to be run.
            mode: What the run is for.
            tag: Optional label appended to the directory name.

        Returns:
            The identity, with the plan's shape recorded beside it.
        """
        first = plan.slots[0].task_id if plan.slots else "OSL-Plan"
        return RunInfo(
            task_id=first if len(plan.waves()) == 1 else "OSL-MultiTask",
            mode=mode,
            seed=None,
            num_envs=plan.num_envs,
            tag=tag,
            extra={
                "slots": [slot.to_dict() for slot in plan.slots],
                "slot_names": list(plan.slot_ids()),
                "waves": len(plan.waves()),
                "controllers": sorted({slot.controller for slot in plan.slots}),
                "known_policies": list(CONTROLLERS),
            },
        )


def describe_plan(plan: RunPlan) -> str:
    """Returns a one-block human description of what a plan will do.

    Args:
        plan: The plan.

    Returns:
        A multi-line description, one wave per line.
    """
    lines = [f"plan: {len(plan.slots)} slot(s) in {len(plan.waves())} wave(s), widest {plan.num_envs} envs"]
    names = plan.slot_ids()
    lookup = {id(slot): name for slot, name in zip(plan.slots, names, strict=True)}
    for wave in plan.waves():
        slots = ", ".join(
            f"{lookup[id(slot)]}={slot.controller} x{slot.num_envs} for {slot.episodes} ep" for slot in wave.slots
        )
        lines.append(f"  wave {wave.index}: {wave.task_id} [{wave.num_envs} envs] {slots}")
    return "\n".join(lines)


def load_plan(path: str) -> RunPlan:
    """Reads a plan document.

    Args:
        path: Path to a JSON file with a ``slots`` list; see :meth:`runtime.plan.RunPlan.from_dict`.

    Returns:
        The plan.
    """
    from pathlib import Path as _Path

    payload = json.loads(_Path(path).read_text(encoding="utf-8"))
    return RunPlan.from_dict(payload)
