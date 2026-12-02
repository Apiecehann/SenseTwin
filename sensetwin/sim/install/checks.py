"""The verifier: nine checks over the facts, each with a stable code, a severity and a remedy.

What this module is for is the difference between *knowing* something is wrong and being told what to do about it. A
missing wheel that surfaces as an ``ImportError`` from four modules away costs an hour; the same fact as
``OSL-VER-001`` with the exact ``uv pip install`` line costs a minute. So every check produces a :class:`CheckResult`
carrying the code, the severity, what was measured, the remedy as a copy-pasteable command, and the evidence the
verdict was reached from.

The codes are the contract (``docs/01-dependencies`` section 6) and they are declared as data in :data:`CODES`, so
that "which checks exist" is one list rather than a docstring somebody has to keep in step:

===  ==========================================================================================================
001  A required distribution is missing, or is present and cannot be imported.
002  A declared pin is unsatisfied, the installed set is inconsistent, or an environment variable is undeclared.
003  The resolved physics is not Newton.
004  The environment path is not warp-first.
005  The vision tier is not one this framework renders.
007  The device cannot carry the warp path.
008  The VRAM budget is exceeded.
010  The asset root or the USD stage does not resolve.
===  ==========================================================================================================

**The numbering has gaps, and they are not to be filled.** ``006`` was "Kit is required and unavailable" and ``009``
was "a second simulation app is started in one process" — Kit's one-app-per-process rule. Both went when Kit left the
design: the renderer is Newton's Warp tracer, which needs no app, and a code whose subject is gone is a check that can
never fail. A code is a contract with whoever reads a report, so the surviving numbers keep their meaning and no future
check takes a retired one.

**Severity is a policy, not a measurement**, and the policy is one sentence: *a missing optional capability is a
warning, a missing core or stack package is a failure*. A run that cannot import ``torch`` has nothing to say about
observations, and one without ``h5py`` has one export format fewer — the tier in :mod:`deps.pins` is what tells the two
apart. Two findings are warnings by construction regardless of tier: an installed version *newer* than the stack
declares (the repair is a downgrade nobody asked this checker to make) and a VRAM budget that is merely close. So
``strict=True`` — which escalates every warning to a failure — is what CI wants and a laptop usually does not.

**What a check is not given, it does not judge.** ``verify()`` reports only the codes whose facts the process can
establish. A run with no camera configured gets no ``005`` verdict rather than an "OK" for a question nobody asked, and
a *shallow* probe — ``deep=False``, which deliberately imports no stack module — evaluates only the four codes that need
nothing but metadata and the filesystem (``001``, ``002``, ``005`` and the asset root half of ``010``). The other four
need the seam's own resolution or the device, so they are absent from the report and ``VerifyReport.codes`` lists them
separately, with the printed summary naming what was not evaluated. An "OK" for a question nobody asked is a lie a
report cannot afford, and so is a FAIL for one nobody looked at.

**The same rule decides what a *pin* is judged on.** Two of the declared pins are the runtime of one rendering path
each, and a machine has one path, the other, or both by choice — so a path nobody chose contributes no finding at all,
and its absence is reported as *not chosen* rather than as missing (``deps.pins.pins_for_paths``). The report says which
paths it judged and which it did not: silence about a whole rendering path would be the one thing a reader could not
reconstruct, and the choice is one flag away.

The checks are stated by subject beside this face: :mod:`deps.checks_report` holds the result vocabulary,
:mod:`deps.checks_remedy` the commands a finding hands back, :mod:`deps.checks_env` what the machine provides
(001, 010, 011), :mod:`deps.checks_versions` what the stack's versions are (the range and CUDA verdicts 002 compares),
:mod:`deps.checks_stack` what the seam resolves and the tier it serves (003, 004, 005), and :mod:`deps.checks_device`
what the device offers (007, 008). The metadata readers 002 runs, and :func:`verify` itself, stay here, because that is
the set this module's own tests patch and call.
"""

from __future__ import annotations

import importlib.metadata as metadata
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from sensetwin.sim.install.checks_device import _check_device, _check_vram
from sensetwin.sim.install.checks_env import _check_assets, _check_presence, _check_torch_build
from sensetwin.sim.install.checks_report import CheckResult, EnvPolicy, Severity, VerifyReport
from sensetwin.sim.install.checks_remedy import _acquire_command, _install_command, _route, _severity_for
from sensetwin.sim.install.checks_stack import _check_frontend, _check_physics, _check_vision
from sensetwin.sim.install.checks_versions import _below_cuda_floor, _version_verdict
from sensetwin.sim.install.facts import RuntimeFacts, RuntimeProfile, probe
from sensetwin.sim.install.install_policy import cuda_binding_mismatch, machine_pin
from sensetwin.sim.install.pins import Pin, declared_pins, pin_for, pins_for_paths

__all__ = [
    "CODES",
    "CheckResult",
    "EnvPolicy",
    "Severity",
    "VerifyReport",
    "carriage_violations",
    "verify",
]


#: Every code this module can produce, and what it means. The order is the order of the report.
CODES: Mapping[str, str] = {
    "OSL-VER-001": "a required distribution is missing or cannot be imported",
    "OSL-VER-002": "a declared pin is unsatisfied, the installed set is inconsistent, a carriage claim is refuted, "
    "the torch wheel is built below the declared CUDA floor, or the environment policy is broken",
    "OSL-VER-003": "the resolved physics is not Newton",
    "OSL-VER-004": "the environment path is not warp-first",
    "OSL-VER-005": "the vision tier is not one this framework renders",
    "OSL-VER-007": "the device cannot carry the warp path",
    "OSL-VER-008": "the VRAM budget is exceeded",
    "OSL-VER-010": "the asset root or the USD stage does not resolve",
    "OSL-VER-011": "the installed torch build has no CUDA runtime or cannot run with the detected driver",
}


def _closure_violations() -> tuple[str, ...]:
    """Returns requirements an installed distribution declares that the installed set does not satisfy.

    **This is the pass that needs no declaration at all**, which is the point of it: whatever is installed says what it
    needs, and comparing that against what is installed finds an inconsistency nobody wrote down. It is the same
    question ``pip check`` asks, asked in-process so that the finding arrives with a code and a severity.

    Its blind spot is the reason the declared table exists: **a requirement behind an extra is invisible here.** The
    ``mujoco~=3.12.0`` that ``newton[sim]==1.6.0`` requires is gated on ``extra == "sim"``, and pip records which
    extras were requested nowhere in the metadata — so no metadata-level check can tell that the extra was asked for.
    ``deps.pins`` declaring ``mujoco~=3.12.0`` itself is what closes that hole.

    Returns:
        One sentence per violation, in distribution order.
    """
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    installed: dict[str, str] = {}
    for distribution in metadata.distributions():
        name = canonicalize_name(distribution.metadata["Name"] or "")
        if name:
            installed[name] = distribution.version

    violations: list[str] = []
    for name, version in sorted(installed.items()):
        for declared in metadata.requires(name) or []:
            try:
                requirement = Requirement(declared)
            except Exception:  # noqa: BLE001 - a requirement this checker cannot parse is not a finding
                continue
            if requirement.marker is not None and not requirement.marker.evaluate():
                continue
            if requirement.extras:
                # `pkg[extra]` names what a *dependency* would install, not what is here; only a plain requirement
                # can be judged against what is installed.
                continue
            actual = installed.get(canonicalize_name(requirement.name))
            if actual is None:
                violations.append(f"{name} {version} requires {requirement.name}{requirement.specifier}, but it is not installed")
                continue
            if not requirement.specifier:
                continue
            if not requirement.specifier.contains(actual, prereleases=True):
                violations.append(
                    f"{name} {version} requires {requirement.name}{requirement.specifier}, but {actual} is installed"
                )
    return tuple(violations)


def carriage_violations(
    requires: Callable[[str], Sequence[str] | None] | None = None,
) -> tuple[str, ...]:
    """Returns carriage claims the installed metadata does not bear out.

    A pin may say it is **carried** — that this framework does not install it because something else already requires
    it, and only checks it. The claim is worth exactly as much as the carrier's own metadata, and this is where that
    metadata is read rather than believed. If upstream drops the requirement, or moves it behind a different extra,
    the declaration quietly stops describing the stack: the pin would simply not arrive on a machine that has nothing,
    and nothing else in the report would say so.

    **The other half of the claim is not readable here.** That the carrier's extra is the one the roots actually ask
    for cannot be settled from metadata, because pip records which extras were requested nowhere — the same blind spot
    :func:`_closure_violations` documents. It is proved by walking the closure in ``tests/deps/test_pin_roots.py``
    instead.

    A missing carried pin is still *repaired* under its own name rather than through the carrier: that is precise, and
    it cannot re-resolve the rest of the environment on the way past. The carrier is named in the finding so a reader
    knows where the requirement comes from.

    Args:
        requires: How to read an installed distribution's requirements. Defaults to
            ``importlib.metadata.requires``; injectable so that a stale claim can be asserted without editing a real
            installation.

    Returns:
        One sentence per violated claim, in declaration order.
    """
    from packaging.requirements import Requirement

    reader = requires if requires is not None else metadata.requires
    findings: list[str] = []
    for pin in declared_pins():
        if not pin.carried:
            continue
        try:
            lines = reader(pin.carried) or []
        except metadata.PackageNotFoundError:
            continue  # a missing carrier is OSL-VER-001's finding, and saying it twice would double-count
        extras = (pin.carried_extra,) if pin.carried_extra else ("",)
        for line in lines:
            try:
                requirement = Requirement(line)
            except Exception:  # noqa: BLE001 - a requirement this checker cannot parse is not a finding
                continue
            if requirement.name.lower() != pin.dist.lower():
                continue
            if requirement.marker is None or any(
                requirement.marker.evaluate({"extra": extra}) for extra in extras
            ):
                break
        else:
            findings.append(
                f"{pin.dist} is declared as carried by {_route(pin)}, which does not require it: on a machine with "
                "nothing, this pin would never be installed"
            )
    return tuple(findings)


def _check_pins(facts: RuntimeFacts, policy: EnvPolicy, environ: Mapping[str, str], pins: Sequence[Pin]) -> CheckResult:
    """OSL-VER-002: the declared ranges hold, the installed set is consistent, and the environment obeys the policy."""
    stale: list[tuple[Pin, str]] = []
    newer: list[tuple[Pin, str]] = []
    for pin in pins:
        entry = facts.distributions.get(pin.dist)
        if entry is None or not entry.installed:
            continue
        verdict, detail = _version_verdict(pin, entry.version)
        if verdict in ("too_old", "outside"):
            stale.append((pin, detail))
        elif verdict in ("too_new", "unreadable"):
            newer.append((pin, detail))

    binding_problem = cuda_binding_mismatch(facts)
    if binding_problem and any(pin.dist == "cuda-core" for pin in pins):
        stale.append((machine_pin(pin_for("cuda-core"), facts.driver_cuda), binding_problem))
    floor = _below_cuda_floor(facts)

    violations = _closure_violations()
    carriage = carriage_violations()
    undeclared = policy.undeclared(environ)
    problems = len(stale) + len(newer) + len(violations) + len(carriage) + len(undeclared) + (1 if floor else 0)
    if not problems:
        return CheckResult(
            code="OSL-VER-002",
            severity=Severity.OK,
            title=f"every judged range holds and the {len(facts.distributions)}-pin closure is consistent",
            evidence={"checked": len(pins), "closure_violations": 0, "carriage_violations": 0},
        )

    # A stale *core* or *stack* pin is a failure; anything newer than the stack declares is only ever a warning,
    # because the repair for it would be a downgrade this checker does not make on its own.
    severity = Severity.WARN
    if floor or any(_severity_for(pin.tier) is Severity.FAIL for pin, _ in stale):
        severity = Severity.FAIL
    lines = [_install_command(pin, cuda=facts.driver_cuda) for pin, _ in stale]
    if floor:
        # The one finding this checker repairs on its own behalf: a wheel built for an older CUDA line than the floor
        # is not a version any range can express, so what is named is the line it should have come from. Appended to
        # the same list rather than to the string, so a torch that is both stale and below the floor is still one
        # command.
        lines.append(_install_command(pin_for("torch"), cuda=facts.driver_cuda))
    remedy = " && ".join(dict.fromkeys(lines))
    if not remedy and carriage:
        remedy = (
            "what has gone stale here is the declaration rather than the machine: correct `carried`/`carried_extra` "
            "for the pins named in deps/pins.py, or drop the claim and let the pin be a root"
        )
    if not remedy and undeclared:
        remedy = f"unset {' '.join(undeclared)}, or add it to deps.checks.EnvPolicy.reads"
    if not remedy and any("usd-exchange" in violation and "not installed" in violation for violation in violations):
        remedy = ("review the explicit USD provider split in docs/01-dependencies/converters.md: "
                  "Exchange is installed in the converter worker, not the simulation environment; "
                  "the upstream metadata exception remains a warning and --strict rejects it. "
                  "Review other version findings before any downgrade")
    if not remedy:
        remedy = (
            "review what the stack declares before changing a version: an installed package newer than its declared "
            "range is reported rather than repaired, because the repair is a downgrade"
        )
    return CheckResult(
        code="OSL-VER-002",
        severity=severity,
        title=f"{problems} version or consistency finding(s)",
        detail="; ".join(
            ([floor] if floor else [])
            + [detail for _, detail in stale]
            + [detail for _, detail in newer]
            + list(violations)
            + list(carriage)
            + [
                f"{name} is set in this project's namespace and the environment policy does not declare it"
                for name in undeclared
            ]
        ),
        remedy=remedy,
        evidence={
            "below_cuda_floor": floor,
            "checked": len(pins),
            "too_old": [pin.dist for pin, _ in stale],
            "newer_than_declared": [pin.dist for pin, _ in newer],
            "closure": list(violations),
            "carriage": list(carriage),
            "undeclared_environment": list(undeclared),
        },
    )


def verify(
    facts: RuntimeFacts | None = None,
    profile: RuntimeProfile | None = None,
    *,
    deep: bool = True,
    strict: bool = False,
    asset_root: Path | None = None,
    physics: Any | None = None,
    policy: EnvPolicy | None = None,
    environ: Mapping[str, str] | None = None,
    paths: Sequence[str] | None = None,
) -> VerifyReport:
    """Checks a probe's facts against the declaration, and reports what to do about any disagreement.

    Args:
        facts: What to judge. ``None`` probes the machine, which is the common case.
        profile: The runtime slice the run asked for. ``None`` uses the warp tier's defaults with the probed
            device, which is what this box runs.
        deep: Whether an implicit probe imports the stack. Ignored when ``facts`` is given.
        strict: Escalate every warning to a failure, which is what CI wants.
        asset_root: The resolved asset cache root, when the caller has one. ``None`` leaves the cache unjudged.
        physics: A physics manager a run actually selected. ``None`` judges the seam's own resolution instead.
        policy: The environment policy to judge against. ``None`` uses :class:`EnvPolicy`'s defaults.
        environ: The environment to judge. ``None`` reads the process's own.
        paths: The rendering paths to judge. ``None`` asks the facts, which answer with the paths this machine has
            already begun (:func:`deps.facts.RuntimeFacts.present_paths`); an empty sequence judges neither, and both
            answers are reported rather than assumed (``docs/01-dependencies`` §11).

    Returns:
        The report, worst finding first.

    Raises:
        ValueError: If a path name is not one the declaration carries.
    """
    import os

    resolved_facts = facts if facts is not None else probe(deep=deep)
    resolved_profile = profile if profile is not None else RuntimeProfile(device=resolved_facts.device)
    resolved_policy = policy if policy is not None else EnvPolicy()
    environment = environ if environ is not None else dict(os.environ)
    judged_paths = resolved_facts.present_paths() if paths is None else tuple(str(path) for path in paths)
    judged_pins = tuple(machine_pin(pin, resolved_facts.driver_cuda) for pin in pins_for_paths(judged_paths))

    results = [
        _check_presence(resolved_facts, judged_pins),
        _check_pins(resolved_facts, resolved_policy, environment, judged_pins),
        _check_vision(resolved_profile),
        _check_assets(asset_root, resolved_facts),
    ]
    if resolved_facts.deep:
        # The four that need something the shallow level did not look at: the seam's own resolution (003, 004), and
        # the device and its memory (007, 008). Reporting them from a probe that deliberately did not import the stack
        # would be reporting an absence as a finding, which is why they are simply not evaluated and the printed
        # summary says so.
        results += [
            _check_physics(resolved_facts, physics),
            _check_frontend(),
            _check_torch_build(resolved_facts),
            _check_device(resolved_profile, resolved_facts),
            _check_vram(resolved_profile, resolved_facts),
        ]
    if strict:
        results = [result.escalate() for result in results]
    ordered = tuple(sorted(results, key=lambda result: (result.severity.rank, result.code)))
    return VerifyReport(
        results=ordered,
        codes=tuple(CODES),
        facts=resolved_facts,
        profile=resolved_profile,
        policy=resolved_policy,
        strict=strict,
        paths=tuple(judged_paths),
    )
