"""The verifier: each code's verdict, the severity policy, and the two things it finds on this box.

The tests come in three kinds, and the mix is deliberate:

* **the policy** — a missing core package fails and a missing optional one warns, ``strict`` escalates only warnings,
  and a package *newer* than the stack declares is a warning because the repair would be a downgrade. Exercised
  against synthetic facts, so the assertions do not depend on what happens to be installed here.
* **each code's failure path** — every ``OSL-VER-*`` is driven to a non-OK verdict with the fact it judges, because a
  check that has only ever been seen passing is not a check. The remedy is asserted too: a code without a
  copy-pasteable remedy is only half the contract.
* **a version past the declaration, and the pass that cannot see it** — a ``mujoco`` newer than Newton's declared
  ``~=3.12.0`` is a warning rather than a failure, and the closure pass cannot find *that* requirement at all, because
  it is behind the ``sim`` extra and no metadata-level check can see an extra. That pair is the argument for the
  declared table, so it is exercised rather than described — with the version *stated*, because whether this box
  happens to hold a MuJoCo outside the solver's range is a fact about how its environment was built rather than about
  the check.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from deps.checks import CODES, CheckResult, EnvPolicy, Severity, verify
from deps.facts import RuntimeFacts, probe
from deps.installer import uv_executable
from deps.pins import (
    Tier,
    declared_pins,
    pin_for,
    shell_quote,
    torch_index,
    torch_cuda_line,
)

from _checks_facts import _report, _versioned, _without, facts


def test_the_codes_are_the_ones_the_contract_names_and_the_retired_numbers_stay_retired() -> None:
    """The contract is a list, and a code that quietly disappeared would be a check nobody noticed losing.

    ``006`` and ``009`` are gaps rather than re-used numbers. Both judged Kit — one that a run needed it, one that a
    process had booted a second app — and a reader who knows the old numbering must not find ``006`` meaning something
    else. ``011`` is the newest: the build of ``torch`` that is installed, which was added after the declaration's own
    install plan was measured leaving a CPU wheel on a machine with a device.
    """
    assert list(CODES) == [f"OSL-VER-{index:03d}" for index in (1, 2, 3, 4, 5, 7, 8, 10, 11)]
    assert all(CODES.values()), "every code says what it means"


def test_a_clean_box_passes_and_evaluates_every_code(facts: RuntimeFacts) -> None:
    """On this box the framework is runnable, so nothing may be a failure — and every code is judged."""
    report = _report(facts)
    assert report.ok, str(report)
    assert set(report.evaluated) == set(CODES), "every code has the facts it needs here"
    for code in ("OSL-VER-001", "OSL-VER-003", "OSL-VER-004", "OSL-VER-005", "OSL-VER-007"):
        result = report.result(code)
        assert result is not None and result.severity is Severity.OK, f"{code}: {result}"


def test_a_version_past_the_declaration_warns_and_the_closure_pass_cannot_see_it(
    facts: RuntimeFacts, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`mujoco` newer than the stack declares, and a transitive range the closure pass cannot see.

    The second half is the point: ``newton[sim]==1.6.0`` requires ``mujoco~=3.12.0`` behind the ``sim`` extra, and pip
    records which extras were requested nowhere — so *that* requirement is invisible to any metadata-level check, while
    the *declared* pin sees it. The fixture also declares an ungated converter
    requirement, ``mujoco>=3.11.0,<3.12``: the closure pass must report that
    contradiction while omitting the extra-gated solver requirement. Installed
    converter metadata varies between environments, so both requirements are stated.

    MuJoCo's version is stated rather than read off the box, because whether a machine holds one outside the
    declaration is a fact about how its environment was built rather than about the check. What the check *does* with
    such a version is the subject, so the version is one it has to refuse.
    """
    from deps import checks

    # State both sides of this contradiction; newer installed converter releases
    # no longer have the ceiling that motivated the test.
    installed = {"newton": "1.6.0", "mujoco": "3.13.0", "mujoco-usd-converter": "0.1"}
    monkeypatch.setattr(checks.metadata, "distributions", lambda: [
        SimpleNamespace(metadata={"Name": name}, version=version)
        for name, version in installed.items()
    ])
    original_requires = checks.metadata.requires

    def requires(name):
        if name == "newton":
            return ['mujoco~=3.12.0; extra == "sim"']
        if name == "mujoco-usd-converter":
            return ["mujoco>=3.11.0,<3.12"]
        return original_requires(name)

    monkeypatch.setattr(checks.metadata, "requires", requires)
    report = _report(_versioned(facts, "mujoco", "3.13.0"))
    consistency = report.result("OSL-VER-002")
    assert consistency is not None
    assert consistency.severity is Severity.WARN, "an environment this usable must not fail the check"
    assert "mujoco" in consistency.evidence["newer_than_declared"], consistency.evidence
    if facts.app_root:
        # The release this box names is newer than the version isaaclab declares, and it is the same *kind* of finding
        # as MuJoCo's: reported and never repaired, because neither is something an installer can put back. It is also
        # why a version newer than the declaration is only ever a warning (``deps.checks._version_verdict``).
        assert "isaacsim" in consistency.evidence["newer_than_declared"], consistency.evidence
    assert any("3.13.0" in line for line in [consistency.detail])
    closure = consistency.evidence["closure"]
    assert not any(violation.startswith("newton ") for violation in closure), (
        "the closure pass must not see newton's extra-gated requirement, which is why the declaration exists"
    )
    assert any(violation.startswith("mujoco-usd-converter ") for violation in closure), (
        "the converter's own mujoco ceiling is not extra-gated, so that half of the contradiction is visible"
    )


def test_a_missing_core_package_is_a_failure_with_an_install_line(facts: RuntimeFacts) -> None:
    """The whole point of the module: a missing dependency names itself and the command that fixes it."""
    report = _report(_without(facts, "torch"))
    result = report.result("OSL-VER-001")
    assert result is not None and result.severity is Severity.FAIL
    assert not report.ok
    assert "torch (core): not installed" in result.detail
    assert result.remedy == (
        f"{uv_executable()} pip install --python {shell_quote(sys.executable)}"
        f" --index-url {torch_index(facts.driver_cuda)}"
        f" --torch-backend {torch_cuda_line(facts.driver_cuda)}"
        f" --overrides {shell_quote(str(Path(__file__).resolve().parents[2] / 'deps' / 'overrides.txt'))}"
        ' "torch>=2.10"'
    ), "the remedy names this machine's CUDA line, not the declaration's floor"


def test_a_missing_optional_package_is_only_a_warning(facts: RuntimeFacts) -> None:
    """An export format nobody can write is not a reason to refuse to run the framework."""
    report = _report(_without(facts, "h5py"))
    result = report.result("OSL-VER-001")
    assert result is not None and result.severity is Severity.WARN
    assert report.ok, "a warning is not a failure"
    assert "h5py (capability): not installed" in result.detail
    assert result.remedy == (
        f"{uv_executable()} pip install --python {shell_quote(sys.executable)}"
        f" --torch-backend {torch_cuda_line(facts.driver_cuda)}"
        f" --overrides {shell_quote(str(Path(__file__).resolve().parents[2] / 'deps' / 'overrides.txt'))}"
        f" {shell_quote('h5py>=3.16.0')}"
    ), "a requirement is quoted: `>` is a redirection to a POSIX shell"


def test_strict_escalates_every_warning_and_nothing_else(facts: RuntimeFacts) -> None:
    """What CI asks for: the same findings, none of them tolerated."""
    lenient = _report(facts)
    strict = _report(facts, strict=True)
    warned = len(lenient.warnings)
    assert warned > 0, "this box has at least the mujoco finding"
    assert not strict.warnings
    assert len(strict.failures) >= warned
    assert all(result.severity in (Severity.OK, Severity.FAIL) for result in strict.results)
    assert strict.strict is True


def test_an_old_version_is_a_failure_and_a_too_new_one_is_a_warning(facts: RuntimeFacts) -> None:
    """The two sides have different remedies: one is an install, the other is somebody else's exact pin."""
    old = _report(_versioned(facts, "numpy", "1.26.4"))
    result = old.result("OSL-VER-002")
    assert result is not None and result.severity is Severity.FAIL
    assert result.evidence["too_old"] == ["numpy"]
    assert "pip install" in result.remedy and "numpy>=2" in result.remedy

    two_newer = _versioned(_versioned(facts, "pyarrow", "24.0.0"), "mujoco", "3.13.0")
    new = _report(two_newer)
    result = new.result("OSL-VER-002")
    assert result is not None and result.severity is Severity.WARN, "installed newer than the stack's exact pin"
    assert {"pyarrow", "mujoco"} <= set(result.evidence["newer_than_declared"]), (
        "both are named: one pin's finding must not hide another's"
    )
    assert "downgrade" in result.remedy


def test_a_version_the_checker_cannot_read_is_reported_rather_than_ignored(facts: RuntimeFacts) -> None:
    """A version string nothing can compare is a fact worth reporting, not a pass by default."""
    report = _report(_versioned(facts, "torch", "not-a-version"))
    result = report.result("OSL-VER-002")
    assert result is not None and result.severity is Severity.WARN
    assert any("not a version this checker can compare" in line for line in [result.detail])


def test_the_closure_pass_finds_a_violation_the_declaration_does_not_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It reads whatever is installed and compares it against itself, so a contradiction nobody declared is a finding.

    The contradiction is *injected* rather than borrowed from this box, because whether a machine holds one is a fact
    about how its environment was built: measured, a box installed from the declaration resolves consistently and this
    pass finds nothing at all (the ``rl-games``/``psutil`` pair it found on a box upgraded in place — ``rl-games`` is
    not installed on a freshly built one). So one requirement ``packaging`` never made is added to the metadata the
    pass reads, and the finding has to name the declarer, the range and what is installed.
    """
    from deps import checks

    real_requires = checks.metadata.requires

    def requires(name: str) -> list[str]:
        listed = list(real_requires(name) or [])
        if name == "packaging":
            listed.append("packaging<1")  # no released packaging is below 1, so this is unsatisfiable by construction
        return listed

    monkeypatch.setattr(checks.metadata, "requires", requires)
    found = checks._closure_violations()
    assert any("packaging<1" in violation for violation in found), found
    assert all("requires" in violation and "installed" in violation for violation in found), (
        "each violation names the declarer, the range and what is installed"
    )
    assert not any(violation.startswith("newton ") for violation in found), (
        "newton's own mujoco requirement is behind the `sim` extra, so it is invisible here"
    )


def test_an_undeclared_variable_in_this_projects_namespace_is_reported() -> None:
    """`OSL_ROOT` looks like it would work and does nothing; that is the failure worth a finding."""
    policy = EnvPolicy()
    assert policy.reads == ("OSL_ASSETS",) and policy.sets == ()
    assert policy.undeclared({"OSL_ROOT": "x", "OSL_ASSETS": "y", "PATH": "z", "SLURM_JOB_ID": "1"}) == ("OSL_ROOT",)
    report = verify(probe(deep=False), environ={"OSL_ROOT": "x"})
    result = report.result("OSL-VER-002")
    assert result is not None and result.severity is Severity.WARN
    assert result.evidence["undeclared_environment"] == ["OSL_ROOT"]
    assert "OSL_ROOT" in result.remedy


def test_the_report_prints_and_serialises(facts: RuntimeFacts) -> None:
    """A report is read by a person and by a tool; both formats are part of the contract."""
    report = _report(facts)
    printed = str(report)
    for code in CODES:
        assert code in printed, f"{code} is missing from the printed report"
    assert "checks passed" in printed
    assert "remedy:" in printed, "this box has a warning, so a remedy line is expected"

    payload = json.loads(json.dumps(report.to_dict()))
    assert payload["ok"] is True
    assert payload["counts"]["fail"] == 0
    assert payload["counts"]["evaluated"] == len(CODES)
    assert set(payload["codes"]) == set(CODES)
    assert payload["facts"]["python"] == facts.python
    assert payload["facts"]["versions"]["newton"] == facts.version_of("newton")
    assert payload["capabilities"], "the capability set is what a task's spec is checked against"
    assert payload["environment_policy"]["reads"] == ["OSL_ASSETS"]


def test_a_shallow_probe_evaluates_only_the_codes_it_can() -> None:
    """A probe that deliberately imports no stack module cannot judge the device, USD or the seam.

    Reporting those from absences would be a false failure, which is worse than a missing verdict: `007` would say
    there is no CUDA device on a box that has one, and `010` would say USD does not import because nobody imported it.
    So they are not evaluated at all, the summary says which, and `codes` still carries the whole contract.
    """
    shallow = probe(deep=False)
    report = verify(shallow)
    assert shallow.deep is False and report.facts.deep is False
    assert set(report.evaluated) == {"OSL-VER-001", "OSL-VER-002", "OSL-VER-005", "OSL-VER-010"}
    assert set(report.codes) == set(CODES)
    assert report.ok, "nothing a shallow probe can see is wrong here"
    assert "not evaluated: OSL-VER-003" in str(report)
    assert report.result("OSL-VER-007") is None
    assert "USD was not probed" in report.result("OSL-VER-010").detail


def test_the_severity_order_is_the_report_order() -> None:
    """A reader wants the failures first, and the code order within a severity."""
    report = verify(probe(deep=False))
    ranks = [result.severity.rank for result in report.results]
    assert ranks == sorted(ranks)
    codes = [result.code for result in report.results]
    assert codes == sorted(codes, key=lambda code: (report.result(code).severity.rank, code))


def test_the_tier_policy_follows_the_declared_tiers() -> None:
    """The two ends of it, stated as data: core fails, tool warns, and `escalate` only ever moves a warning."""
    assert pin_for("torch").tier is Tier.CORE
    assert pin_for("pytest").tier is Tier.TOOL
    assert {pin.dist for pin in declared_pins() if pin.tier is Tier.CORE} == {"python", "torch", "numpy", "scipy"}
    assert CheckResult("OSL-VER-001", Severity.WARN, "t").escalate().severity is Severity.FAIL
    assert CheckResult("OSL-VER-001", Severity.OK, "t").escalate().severity is Severity.OK
    assert CheckResult("OSL-VER-001", Severity.FAIL, "t").escalate().severity is Severity.FAIL
