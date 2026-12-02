"""The verdict vocabulary: the severity, the result, the environment policy and the report they arrive in.

Every check answers in these four types — a :class:`CheckResult` carries the code, the severity, the measurement and
the remedy, and :class:`VerifyReport` is the ordered set of them a caller is handed — so they live beside no single
check family and are imported by all of them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping

from sensetwin.sim.install.facts import RuntimeFacts, RuntimeProfile, capabilities
from sensetwin.sim.install.pins import declared_paths


class Severity(str, Enum):
    """How bad a finding is. Ordered, so a report can sort by it."""

    OK = "OK"
    WARN = "WARN"
    FAIL = "FAIL"

    @property
    def rank(self) -> int:
        """Returns a sortable rank, worst first."""
        return {"FAIL": 0, "WARN": 1, "OK": 2}[self.value]


@dataclass(frozen=True)
class CheckResult:
    """One check's verdict.

    Attributes:
        code: The stable ``OSL-VER-*`` code.
        severity: ``OK``, ``WARN`` or ``FAIL``.
        title: One line: what was checked, and what was found.
        detail: The measurement in full — versions, ranges, counts.
        remedy: A copy-pasteable command or action. Empty when the check passed.
        evidence: The structured facts the verdict came from, so a report can be serialised and diffed.
    """

    code: str
    severity: Severity
    title: str
    detail: str = ""
    remedy: str = ""
    evidence: Mapping[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        """Returns whether the check passed."""
        return self.severity is Severity.OK

    def escalate(self) -> "CheckResult":
        """Returns this result with a warning turned into a failure.

        Returns:
            The escalated result, or the same one when it was not a warning.
        """
        if self.severity is not Severity.WARN:
            return self
        return CheckResult(self.code, Severity.FAIL, self.title, self.detail, self.remedy, self.evidence)

    def to_dict(self) -> dict[str, Any]:
        """Returns the result as JSON-serialisable data.

        Returns:
            The result, with the severity as its string value.
        """
        return {
            "code": self.code,
            "severity": self.severity.value,
            "title": self.title,
            "detail": self.detail,
            "remedy": self.remedy,
            "evidence": dict(self.evidence),
        }


@dataclass(frozen=True)
class EnvPolicy:
    """Which environment variables this framework reads, and which it sets.

    ``docs/01-dependencies`` section 3 states the rule: **one variable is read** (``OSL_ASSETS``, the asset cache
    root) and **none is set**. It is a rule worth checking rather than writing down, because the failure it prevents is
    silent: an ``OSL_ROOT`` set by a reader who misread the document has no effect and raises nothing, and a run then
    fetches assets into one directory while reading them from another.

    Attributes:
        reads: Variables the framework reads.
        sets: Variables the framework sets. Empty by design.
        prefix: This project's own namespace. Only variables in it are judged — the environment is full of variables
            that belong to somebody else.
    """

    reads: tuple[str, ...] = ("OSL_ASSETS",)
    sets: tuple[str, ...] = ()
    prefix: str = "OSL_"

    def undeclared(self, environ: Mapping[str, str]) -> tuple[str, ...]:
        """Returns this namespace's variables that the policy does not declare.

        Args:
            environ: The process environment.

        Returns:
            The sorted variable names, excluding everything declared in :attr:`reads` or :attr:`sets`.
        """
        known = set(self.reads) | set(self.sets)
        return tuple(sorted(name for name in environ if name.startswith(self.prefix) and name not in known))

    def to_dict(self) -> dict[str, Any]:
        """Returns the policy as JSON-serialisable data.

        Returns:
            The reads, the sets and the prefix.
        """
        return {"reads": list(self.reads), "sets": list(self.sets), "prefix": self.prefix}


@dataclass(frozen=True)
class VerifyReport:
    """Every check's verdict, and the facts they were reached from.

    Attributes:
        results: The checks that were evaluated, worst first.
        codes: Every code this module can produce, whether or not it was evaluated.
        paths: The rendering paths the pins were judged on, in declaration order.
        facts: The probe the report read.
        profile: The runtime slice the report judged against.
        policy: The environment policy the report judged against.
        strict: Whether warnings were escalated.
    """

    results: tuple[CheckResult, ...]
    codes: tuple[str, ...]
    facts: RuntimeFacts
    profile: RuntimeProfile
    policy: EnvPolicy
    strict: bool
    paths: tuple[str, ...] = ()

    @property
    def paths_not_chosen(self) -> tuple[str, ...]:
        """Returns the declared rendering paths this report did not judge."""
        return tuple(path for path in declared_paths() if path not in self.paths)

    @property
    def ok(self) -> bool:
        """Returns whether nothing failed."""
        return not self.failures

    @property
    def failures(self) -> tuple[CheckResult, ...]:
        """Returns the failing checks."""
        return tuple(result for result in self.results if result.severity is Severity.FAIL)

    @property
    def warnings(self) -> tuple[CheckResult, ...]:
        """Returns the warnings."""
        return tuple(result for result in self.results if result.severity is Severity.WARN)

    @property
    def evaluated(self) -> tuple[str, ...]:
        """Returns the codes that were evaluated, in report order."""
        return tuple(result.code for result in self.results)

    def result(self, code: str) -> CheckResult | None:
        """Returns one check's verdict.

        Args:
            code: The ``OSL-VER-*`` code.

        Returns:
            The result, or ``None`` when that check was not evaluated.
        """
        for result in self.results:
            if result.code == code:
                return result
        return None

    def to_dict(self) -> dict[str, Any]:
        """Returns the report as JSON-serialisable data.

        Returns:
            The results, the counts, the facts' headline numbers and the capability set.
        """
        facts = self.facts
        return {
            "ok": self.ok,
            "strict": self.strict,
            "counts": {
                "fail": len(self.failures),
                "warn": len(self.warnings),
                "ok": sum(1 for result in self.results if result.ok),
                "evaluated": len(self.results),
            },
            "codes": list(self.codes),
            "evaluated": list(self.evaluated),
            "paths": {"judged": list(self.paths), "not_chosen": list(self.paths_not_chosen)},
            "environment_policy": self.policy.to_dict(),
            "results": [result.to_dict() for result in self.results],
            "capabilities": sorted(capabilities(facts, self.profile)),
            "facts": {
                "python": facts.python,
                "executable": facts.executable,
                "platform": f"{facts.platform} {facts.release} ({facts.machine})",
                "device": facts.device,
                "cuda_available": facts.cuda_available,
                "cuda_version": facts.cuda_version,
                "torch": facts.torch_version,
                "gpu": facts.gpu_name,
                "gpu_total_mib": round(facts.gpu_total_mib, 1),
                "gpu_free_mib": round(facts.gpu_free_mib, 1),
                "compute_capability": None if facts.compute_capability is None else list(facts.compute_capability),
                "multi_processor_count": facts.multi_processor_count,
                "usd": facts.usd,
                "deep": facts.deep,
                "notes": list(facts.notes),
                "versions": {name: entry.version for name, entry in sorted(facts.distributions.items())},
                "features_missing": {
                    entry.dist: list(entry.features_missing)
                    for entry in sorted(facts.distributions.values(), key=lambda entry: entry.dist)
                    if entry.features_missing
                },
            },
        }

    def __str__(self) -> str:
        """Returns the report as an aligned block, one or three lines per check, and the paths it judged."""
        width = max(len(code) for code in self.codes)
        lines: list[str] = []
        for result in self.results:
            lines.append(f"{result.code:<{width}}  {result.severity.value:<4}  {result.title}")
            if result.detail:
                lines.append(f"{'':<{width}}        {result.detail}")
            if result.remedy:
                lines.append(f"{'':<{width}}        remedy: {result.remedy}")
        evaluated = {result.code for result in self.results}
        missing = [code for code in self.codes if code not in evaluated]
        passed = sum(1 for result in self.results if result.ok)
        summary = f"{passed}/{len(self.results)} checks passed"
        if self.failures:
            summary += f", {len(self.failures)} failed"
        if self.warnings:
            summary += f", {len(self.warnings)} warned"
        if missing:
            summary += f"; not evaluated: {', '.join(missing)}"
        if self.strict:
            summary += " (strict)"
        lines.append(f"{'':<{width}}  {summary}")
        judged = ", ".join(self.paths) or "none"
        not_chosen = self.paths_not_chosen
        lines.append(
            f"{'':<{width}}  rendering paths judged: {judged}"
            + (f"; not chosen: {', '.join(not_chosen)}" if not_chosen else "")
        )
        return "\n".join(lines)
