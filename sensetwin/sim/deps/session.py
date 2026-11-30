"""Booting the seam: check, repair if asked, and publish the capabilities a task may assume.

Everything before this module answers a question. :mod:`deps.pins` declares, :mod:`deps.facts` measures,
:mod:`deps.checks` judges and :mod:`deps.installer` repairs. :func:`boot` is the one call that does all four in the
order a run needs them, and returns a :class:`BootSession` — the record a run directory keeps of what it was running
on.

Its output that matters most is not the report but the **capability set**. A task's spec declares what it needs
(``tasks.cfg.MetaCfg.requires``, a camera group's ``requires``), and ``tasks.env.TaskEnv.available_capabilities`` is
what those declarations are checked against — a field that has existed since the spec was written with the note "set by
the boot seam (Module 01) when available" and has been ``None`` ever since, which meant ``OSL-TASK-004`` could never
fire. :func:`publish_capabilities` is what fills it.

That publish is the one place where the lowest layer reaches upward: ``deps`` importing ``tasks`` looks like a cycle,
and it is the direction the design intends, because the *attribute it fills is named by the task environment* and the
alternative is every entry point remembering to pass a setter. The import is deferred into the function, so importing
:mod:`deps.session` still costs nothing, and a process with no ``tasks`` package simply publishes nowhere.

**Auto-install is on by default and is a single, bounded attempt.** A run that starts on a machine missing ``h5py``
should repair itself rather than fail; a run that starts on a machine whose resolver *cannot* fix things should fail
with the report rather than loop. So :func:`boot` installs at most once, re-probes, re-verifies, and stops — and
``RuntimeDepsCfg.install = False`` turns even that off, which is what a test and CI want.
"""

from __future__ import annotations

import sys
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping

from sensetwin.sim.deps.checks import EnvPolicy, Severity, VerifyReport, verify
from sensetwin.sim.deps.facts import RuntimeFacts, RuntimeProfile, capabilities, probe
from sensetwin.sim.deps.installer import DEFAULT_ATTEMPTS, DEFAULT_RETRY_DELAY_S, DEFAULT_TIMEOUT_S, InstallOutcome, InstallPlan, plan_install, run_plan

__all__ = [
    "BootSession",
    "RuntimeDepsCfg",
    "VRAM_BASE_MIB",
    "VRAM_PER_ENV_MIB",
    "boot",
    "capability_scope",
    "publish_capabilities",
    "refused",
    "runtime_deps_cfg",
    "vram_budget_mib",
]

#: What a run costs before its first environment [MiB]. Measured on this stack by ``tools/bench_scale.py``.
VRAM_BASE_MIB: float = 1350.0

#: What each environment adds [MiB] — the scene, the model's per-world arrays and the renderer's buffers.
VRAM_PER_ENV_MIB: float = 7.0


def vram_budget_mib(num_envs: int) -> float:
    """Returns what a run of ``num_envs`` environments is expected to want of the device [MiB].

    The two constants are the measurement `docs/08-runtime.md` reports: **about 1.35 GiB plus ~7 MB per
    environment**, which is why memory rather than time sets the width — the same measurement found this 12 GiB card
    taking **1280** environments and not **1536**. That pair is what makes this a check rather than a guess: the
    estimate for 1280 fits in the card's free memory and the estimate for 1536 does not.

    Args:
        num_envs: How many environments the run builds.

    Returns:
        The estimate [MiB].
    """
    return VRAM_BASE_MIB + VRAM_PER_ENV_MIB * max(0, int(num_envs))


@dataclass(frozen=True)
class RuntimeDepsCfg:
    """What a run wants of the dependency seam, before anything is built.

    Attributes:
        deep: Whether the probe imports the stack to resolve the declared features. ``False`` is metadata only.
        strict: Escalate every warning to a failure. What CI wants and a laptop usually does not.
        install: Whether a missing or too-old package is installed automatically. On by default: this is the
            "check, and auto-install what is missing" contract.
        upgrade: Also bring installed pins up to the newest version their own range allows.
        asset_root: The resolved asset cache root, when the caller has one.
        profile: The runtime slice the run asked for. ``None`` builds one from the fields below.
        device: The logical device the profile names.
        vision_tier: What the cameras are asked for.
        renderers: The rendering paths this machine chose, by name — ``ovrtx``, ``isaac_sim``, or both. ``None``
            (the default) asks the probe which paths the machine has already begun, so a path nothing was installed
            for is not judged and not repaired, and a path that is half-installed is a finding. An empty tuple judges
            neither, which is a machine that renders with the Warp tracer alone. A run that names an RTX backend in its
            task config belongs to the path that backend's runtime comes from (``docs/01-dependencies`` §11).
        visualizers: The viewer backends the run selected.
        vram_mib: What the run wants of the device [MiB], or ``None`` when nobody said.
        policy: The environment policy to judge against.
        environ: The environment to judge. ``None`` reads the process's own.
        publish: Whether the capability set is published to ``tasks.env.TaskEnv``.
        timeout_s: Per-invocation limit for an install [s]. ``None`` waits forever.
        attempts: How many times one installer invocation is attempted before it is a failure. The *seam* still runs
            the plan once — a resolver that cannot fix things is not asked again — but one invocation inside it is
            retried, because a dropped connection is not a resolver's answer.
        retry_delay_s: How long to wait between those attempts [s].
    """

    deep: bool = True
    strict: bool = False
    install: bool = True
    upgrade: bool = False
    install_constraints: str = ""
    converter_constraints: str = ""
    asset_root: Path | None = None
    profile: RuntimeProfile | None = None
    device: str = "cuda:0"
    vision_tier: str = "rgbd"
    renderers: tuple[str, ...] | None = None
    visualizers: tuple[str, ...] = ()
    vram_mib: float | None = None
    policy: EnvPolicy = field(default_factory=EnvPolicy)
    environ: Mapping[str, str] | None = None
    publish: bool = True
    timeout_s: float | None = DEFAULT_TIMEOUT_S
    attempts: int = DEFAULT_ATTEMPTS
    retry_delay_s: float = DEFAULT_RETRY_DELAY_S

    def runtime_profile(self, facts: RuntimeFacts) -> RuntimeProfile:
        """Returns the profile this configuration describes, on a probed machine.

        Args:
            facts: The probe, for the device when the config did not name one.

        Returns:
            The profile. A config that carries one whole returns it unchanged.
        """
        if self.profile is not None:
            return self.profile
        return RuntimeProfile(
            vision_tier=self.vision_tier,
            visualizers=tuple(self.visualizers),
            device=self.device or facts.device,
            vram_mib=self.vram_mib,
        )


@dataclass(frozen=True)
class BootSession:
    """What a run was running on: the facts, the verdict, the repair, and what it may assume.

    Attributes:
        facts: The probe that was judged — the *second* one when a repair happened, so the facts describe the
            environment the run is about to use.
        profile: The runtime slice the run asked for.
        policy: The environment policy that was judged against.
        report: The verification report the session ended on.
        before: The report from before any repair, or ``None`` when nothing was repaired.
        plan: What the installer planned. Always present, even when nothing was run: a user who passed
            ``install=False`` still wants to see the command that would have fixed it.
        outcome: What the installer did, or ``None`` when it was not asked to do anything.
        capabilities: The capability strings this process provides for this profile.
    """

    facts: RuntimeFacts
    profile: RuntimeProfile
    policy: EnvPolicy
    report: VerifyReport
    plan: InstallPlan
    before: VerifyReport | None = None
    outcome: InstallOutcome | None = None
    capabilities: frozenset[str] = frozenset()

    @property
    def ok(self) -> bool:
        """Returns whether the run may proceed: nothing failed."""
        return self.report.ok

    @property
    def repaired(self) -> bool:
        """Returns whether anything was actually installed."""
        return bool(self.outcome is not None and self.outcome.steps and self.outcome.ok)

    def one_line(self) -> str:
        """Returns the summary a run prints beside its other one-liners.

        Returns:
            The pass count, the warnings, the repair and the capability count, in one line.
        """
        counts = self.report.to_dict()["counts"]
        parts = [f"{counts['ok']}/{counts['evaluated']} dependency checks passed"]
        if counts["warn"]:
            parts.append(f"{counts['warn']} warning(s)")
        if self.repaired:
            parts.append(f"installed {', '.join(self.plan.dists)}")
        parts.append(f"{len(self.capabilities)} capabilities")
        return ", ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        """Returns the session as JSON-serialisable data, which is what a run directory keeps.

        Returns:
            The report, the capability set and, when there was one, the repair.
        """
        payload = self.report.to_dict()
        payload["repaired"] = self.repaired
        if self.before is not None:
            payload["before"] = {
                "counts": {"fail": len(self.before.failures), "warn": len(self.before.warnings)},
                "results": [result.to_dict() for result in self.before.results],
            }
        payload["plan"] = self.plan.to_dict()
        if self.outcome is not None:
            payload["install"] = self.outcome.to_dict()
        return payload

    def __str__(self) -> str:
        """Returns the report, with the repair summary above it when one happened."""
        lines: list[str] = []
        if self.before is not None and self.outcome is not None:
            lines.append(
                f"installation {'completed' if self.outcome.ok else 'failed'}; verification: "
                f"{len(self.before.failures)} failure(s) before, {len(self.report.failures)} after"
            )
            if self.outcome.steps:
                lines.append(str(self.outcome))
        lines.append(str(self.report))
        lines.append(f"{len(self.capabilities)} capability string(s)")
        return "\n".join(lines)


@contextmanager
def capability_scope() -> Iterator[None]:
    """Restores the caller's capability publication when one run finishes or fails.

    The selected vision tier belongs to the run, not to every later task in this process.
    Reading only already-loaded modules keeps a help or argument-refusal path from importing
    the simulation stack merely to open this scope.
    """
    target = getattr(sys.modules.get("tasks.env"), "TaskEnv", None)
    previous = target.available_capabilities if target is not None else None
    try:
        yield
    finally:
        target = getattr(sys.modules.get("tasks.env"), "TaskEnv", None)
        if target is not None:
            target.available_capabilities = previous


def publish_capabilities(
    found: frozenset[str], target: Any | None = None
) -> bool:
    """Publishes a capability set to the task environment, so a spec's ``requires`` becomes a real check.

    Args:
        found: The capability strings this process provides.
        target: The class to publish to. ``None`` resolves ``tasks.env.TaskEnv``, which is the documented seam.

    Returns:
        Whether anything was published. ``False`` when there is no ``tasks`` package in this process, which is not an
        error: the seam is used by tools that do not build an environment.
    """
    if target is None:
        try:
            from sensetwin.envs.env import TaskEnv

            target = TaskEnv
        except Exception:  # noqa: BLE001 - a process with no tasks package simply publishes nowhere
            return False
    target.available_capabilities = frozenset(found)
    return True


def boot(
    cfg: RuntimeDepsCfg | None = None,
    *,
    facts: RuntimeFacts | None = None,
    run: Any | None = None,
    runner: Callable[..., Any] | None = None,
    sleeper: Callable[[float], None] | None = None,
    on_step: Callable[[Any], None] | None = None,
    on_output: Callable[[str, str], None] | None = None,
    interactive: bool = False,
    recheck: Callable[[RuntimeDepsCfg], BootSession] | None = None,
    dists: tuple[str, ...] | None = None,
) -> BootSession:
    """Checks the environment, repairs it when asked, and returns what was found.

    The sequence is fixed and short: probe, verify, plan, install once if the plan has work in it and the config allows
    it, probe and verify again, publish. It never loops, and it installs nothing when there is nothing missing — which
    is why the common case on a healthy box costs one probe, one report and one (empty) plan.

    **The trigger is the plan, not the report.** A missing optional capability is a warning — the run would work — and
    it is still a package the user asked to have installed, so `boot` repairs it and the re-check records that the
    warning is gone. The one thing it will not do is what the plan refuses to plan: a pin whose repair would be a
    *downgrade* is skipped by :func:`deps.installer.plan_install`, so it cannot be installed from here either.

    Args:
        cfg: What this run wants. ``None`` uses the defaults, which are the warp tier with auto-install on.
        facts: An already-taken probe, so a caller that probed does not pay for it twice.
        run: A :class:`logger.run.RunDir` to write the session into, as ``deps.json``.
        runner: The command runner the installer uses. Injectable for a test.
        sleeper: The pause between a failed attempt and the next. Injectable for a test.
        on_step: Called before each installer invocation, for progress.
        on_output: Optional live installer output callback, receiving the stream name and text.
        interactive: Preserve installer terminal progress; only enable when output goes to a terminal.
        recheck: Optional post-install verifier; the CLI supplies a fresh interpreter to avoid stale native imports.
        dists: Restrict installation to these distribution names; verification still covers the selected runtime.

    Returns:
        The session. A session whose report failed is returned rather than raised: the caller decides whether a
        failing dependency is fatal, and the report says what to do.
    """
    resolved_cfg = cfg if cfg is not None else RuntimeDepsCfg()

    resolved_facts = facts if facts is not None else probe(deep=resolved_cfg.deep)
    profile = resolved_cfg.runtime_profile(resolved_facts)
    report = verify(
        resolved_facts,
        profile,
        strict=resolved_cfg.strict,
        asset_root=resolved_cfg.asset_root,
        policy=resolved_cfg.policy,
        environ=resolved_cfg.environ,
        paths=resolved_cfg.renderers,
    )

    before: VerifyReport | None = None
    plan: InstallPlan = plan_install(
        resolved_facts, upgrade=resolved_cfg.upgrade, paths=resolved_cfg.renderers, dists=dists,
    )
    if resolved_cfg.install_constraints or resolved_cfg.converter_constraints:
        from sensetwin.sim.deps.constraints import constrain_plan
        plan = constrain_plan(plan, resolved_cfg.install_constraints, resolved_cfg.converter_constraints)
    outcome: InstallOutcome | None = None
    if resolved_cfg.install and plan.steps:
        # The trigger is the *plan* and not the report, deliberately. A missing optional capability is a warning —
        # the run is fine without it — and it is still a package the user asked to have installed. The plan is also
        # where the one thing this checker refuses to do lives: a pin whose repair would be a downgrade is skipped
        # there, so it can never be installed here.
        before = report
        outcome = run_plan(
            plan,
            timeout_s=resolved_cfg.timeout_s,
            attempts=resolved_cfg.attempts,
            retry_delay_s=resolved_cfg.retry_delay_s,
            runner=runner,
            sleeper=sleeper,
            on_step=on_step,
            on_output=on_output,
            interactive=interactive,
        )
        # A failed later step does not undo earlier installs. Always re-read the environment.
        if recheck is not None:
            checked = recheck(resolved_cfg)
            resolved_facts, profile, report = checked.facts, checked.profile, checked.report
        else:
            resolved_facts = probe(deep=resolved_cfg.deep)
            report = verify(
                resolved_facts,
                profile,
                strict=resolved_cfg.strict,
                asset_root=resolved_cfg.asset_root,
                policy=resolved_cfg.policy,
                environ=resolved_cfg.environ,
                paths=resolved_cfg.renderers,
            )

    found = capabilities(resolved_facts, profile)
    if resolved_cfg.publish and resolved_facts.deep:
        # Never published from a shallow probe: a capability set is a claim about what this process provides, and a
        # probe that did not look at the device or at USD cannot make it. Publishing the absences would refuse a task
        # that needs `cuda` on a box that has one.
        publish_capabilities(found)
    session = BootSession(
        facts=resolved_facts,
        profile=profile,
        policy=resolved_cfg.policy,
        report=report,
        before=before,
        plan=plan,
        outcome=outcome,
        capabilities=found,
    )
    if run is not None:
        try:
            run.write_json("deps.json", session.to_dict())
        except Exception:  # noqa: BLE001 - a run directory that refuses a record must not stop the run
            pass
    return session


def runtime_deps_cfg(**overrides: Any) -> RuntimeDepsCfg:
    """Returns a :class:`RuntimeDepsCfg` with fields replaced, for a caller that wants one tersely.

    Args:
        **overrides: Field names to values.

    Returns:
        The configuration.
    """
    return replace(RuntimeDepsCfg(), **overrides)


def refused(session: BootSession) -> tuple[str, ...]:
    """Returns the failing codes of a session, for a caller that wants to refuse the run.

    Args:
        session: The session.

    Returns:
        The failing codes, in report order.
    """
    return tuple(result.code for result in session.report.results if result.severity is Severity.FAIL)
