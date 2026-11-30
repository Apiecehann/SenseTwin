"""Booting the seam: that it repairs only when there is work, and that it publishes what a task may assume.

`boot` is the one call that runs the whole sequence, so its tests are about the *sequence* rather than about any single
check: probe, verify, plan, install once, re-probe, publish. Three properties carry it:

* **the trigger is the plan and not the report** — a missing optional capability is a *warning*, and it is still a
  missing package, so it is installed and the re-check records the warning gone. This is the "check, and auto-install
  if anything is missing" contract, and a test drives it with a fake runner and a patched probe so nothing real is
  installed;
* **the sequence is bounded** — one repair plan, no loop, and a failed one still re-probes the environment so
  partially installed packages are reflected in the report;
* **`available_capabilities` is filled** — the field has existed since the spec was written with the note "set by the
  boot seam (Module 01) when available" and has been `None` ever since, which meant `OSL-TASK-004` could never fire.
"""

from __future__ import annotations

import dataclasses

import json
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from deps.facts import RuntimeProfile, probe
from deps.installer import DEFAULT_RETRY_DELAY_S, InstallPlan
from deps.pins import PATH_ISAAC_SIM, declared_paths, pins_for_paths
from deps.session import (
    BootSession,
    RuntimeDepsCfg,
    boot,
    capability_scope,
    publish_capabilities,
    refused,
    runtime_deps_cfg,
    vram_budget_mib,
)


@pytest.fixture(autouse=True)
def isolated_publication():
    """A synthetic boot must not become the next test's runtime declaration."""
    with capability_scope():
        yield


@pytest.fixture(scope="module")
def facts():
    """The deep probe, taken once for the whole file."""
    return probe()


class FakeRunner:
    """A command runner that records what it was asked to do and answers with a chosen status."""

    def __init__(self, *codes: int) -> None:
        self.codes = list(codes)
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        self.calls.append(list(argv))
        code = self.codes.pop(0) if self.codes else 0
        return subprocess.CompletedProcess(argv, code, "ok", "")


def _absent(facts, *dists: str):
    """Returns the facts with the named distributions as if they had never been installed."""
    replaced = dict(facts.distributions)
    for dist in dists:
        replaced[dist] = replace(replaced[dist], installed=False, importable=False, version=None, features={})
    return replace(facts, distributions=replaced)


def _probe_returning(*facts_values: object) -> object:
    """Returns a ``probe`` replacement that hands back its arguments in order and counts the calls."""
    calls: list[int] = []

    def fake(*, deep: bool = True) -> object:
        calls.append(int(deep))
        index = min(len(calls) - 1, len(facts_values) - 1)
        return facts_values[index]

    fake.calls = calls  # type: ignore[attr-defined]
    return fake


def _never_called(argv: object, **kwargs: object) -> object:
    """A runner that fails the test if anything ever reaches it."""
    raise AssertionError("the installer ran when there was nothing to install")


def test_boot_checks_and_publishes_the_capabilities(facts) -> None:
    """The single call a run makes: nothing missing, so nothing installed, and the capabilities are published."""
    session = boot(runtime_deps_cfg(install=True, publish=True), facts=facts, runner=_never_called)
    assert session.ok
    assert session.outcome is None, "a healthy box installs nothing"
    assert session.plan.empty
    assert session.capabilities == _published()
    assert str(session).rstrip().endswith(f"{len(session.capabilities)} capability string(s)")
    assert "repaired: " not in str(session), "the repair summary is a line of its own, and nothing was repaired"


def _published() -> frozenset[str]:
    """Returns what the last boot published to the task environment."""
    from tasks.env import TaskEnv

    return frozenset(TaskEnv.available_capabilities or ())


def test_a_missing_optional_package_is_still_installed(facts, monkeypatch: pytest.MonkeyPatch) -> None:
    """A warning is not a failure, and `pip install` is still the remedy — which is the user-facing contract."""
    broken = _absent(facts, "h5py")
    fake_probe = _probe_returning(facts)
    monkeypatch.setattr("deps.session.probe", fake_probe)
    runner = FakeRunner(0)

    session = boot(RuntimeDepsCfg(install=True), facts=broken, runner=runner)
    assert len(runner.calls) == 1
    assert "h5py>=3.16.0" in runner.calls[0]
    assert session.repaired is True
    assert session.before is not None and not session.before.result("OSL-VER-001").ok
    assert session.report.result("OSL-VER-001").ok, "the re-check is the proof, not the installer's exit code"
    assert fake_probe.calls == [1], "the facts are re-probed exactly once"


def test_the_install_is_not_run_when_the_config_forbids_it(facts) -> None:
    """`--check` and CI: the plan is still built, because a user wants to see the command that would fix it."""
    broken = _absent(facts, "h5py")
    session = boot(RuntimeDepsCfg(install=False), facts=broken, runner=_never_called)
    assert session.outcome is None
    assert session.repaired is False
    assert not session.plan.empty
    assert session.plan.dists == ("h5py",)
    assert "h5py" in str(session.plan)
    assert session.before is None


def test_a_failed_install_rechecks_the_environment(facts, monkeypatch: pytest.MonkeyPatch) -> None:
    """One pass, no loop: a resolver that cannot fix things must not be asked again.

    `attempts=1` is about the *step*, which retries a dropped transfer by default; what this asserts is the seam's own
    behaviour, which runs the plan once and stops whatever the outcome was.
    """
    broken = _absent(facts, "h5py")
    fake_probe = _probe_returning(facts)
    monkeypatch.setattr("deps.session.probe", fake_probe)
    runner = FakeRunner(1)

    session = boot(RuntimeDepsCfg(install=True, attempts=1), facts=broken, runner=runner)
    assert len(runner.calls) == 1
    assert session.outcome is not None and session.outcome.ok is False
    assert session.repaired is False
    assert fake_probe.calls == [1], "even a failed command may have changed packages"
    assert session.facts is facts, "the report uses the newly observed environment"


def test_a_repair_run_by_a_task_retries_a_dropped_transfer(facts, monkeypatch: pytest.MonkeyPatch) -> None:
    """The policy travels with the seam rather than living in the tool, so a task's own repair retries too."""
    broken = _absent(facts, "h5py")
    monkeypatch.setattr("deps.session.probe", _probe_returning(facts))
    waits: list[float] = []
    runner = FakeRunner(1, 0)

    session = boot(RuntimeDepsCfg(install=True), facts=broken, runner=runner, sleeper=waits.append)
    assert len(runner.calls) == 2, "the first attempt failed and the second was made"
    assert waits == [DEFAULT_RETRY_DELAY_S]
    assert session.outcome is not None and session.outcome.ok and session.outcome.steps[0].attempts == 2


def test_a_missing_core_package_fails_the_session_and_is_refused(facts) -> None:
    """What a caller refuses on: `OSL-VER-001` for a core the framework cannot run without."""
    broken = _absent(facts, "torch")
    session = boot(RuntimeDepsCfg(install=False), facts=broken, runner=_never_called)
    assert session.ok is False
    assert refused(session) == ("OSL-VER-001",)
    assert "torch" in session.report.result("OSL-VER-001").detail


def test_the_plan_is_carried_even_when_nothing_needed_doing(facts) -> None:
    """`plan` is never `None`: an empty plan is how a session says "I looked and there was nothing to do"."""
    session = boot(RuntimeDepsCfg(install=False), facts=facts, runner=_never_called)
    assert isinstance(session.plan, InstallPlan)
    assert session.plan.empty
    assert session.to_dict()["plan"]["empty"] is True


def test_the_session_serialises_for_a_run_directory(facts) -> None:
    """A run records what it ran on; the recording is only useful if it round-trips through JSON.

    The paths are the first this machine has begun and the rest of the declaration: a run that judged a path the machine
    never began would record a failure about a package it never had, and the *choice* — what was judged, and what was
    not looked at — is half of what a report is for (``docs/01-dependencies`` §11).
    """
    judged = facts.present_paths()[:1]
    left_out = tuple(path for path in declared_paths() if path not in judged)
    session = boot(RuntimeDepsCfg(install=False, renderers=judged), facts=facts)
    payload = json.loads(json.dumps(session.to_dict(), sort_keys=True))
    assert payload["repaired"] is False
    assert payload["counts"]["fail"] == 0
    assert payload["facts"]["python"] == facts.python
    assert payload["plan"]["checked"] == len(pins_for_paths(judged))
    assert payload["plan"]["paths"] == list(judged)
    assert payload["plan"]["paths_not_chosen"] == list(left_out)
    assert payload["paths"] == {"judged": list(judged), "not_chosen": list(left_out)}
    assert payload["capabilities"]


def test_the_config_carries_the_rendering_paths_into_both_halves(facts) -> None:
    """One field, read by the report and by the plan, so a session cannot judge a path it will not repair.

    ``None`` — the default — is the question rather than the answer: the probe says which paths this machine has begun,
    which is why an unused path costs a run neither a failure nor an install.
    """
    default = boot(RuntimeDepsCfg(install=False), facts=facts, runner=_never_called)
    assert default.report.paths == default.plan.paths == facts.present_paths()
    assert default.report.paths_not_chosen == default.plan.paths_not_chosen == tuple(
        path for path in declared_paths() if path not in facts.present_paths()
    )

    # The app taken off the machine, because what this half is about is a *chosen* path whose pin is absent — and on a
    # box that has the release the honest answer is the other one (``tests/deps/test_checks_paths.py`` stages it the same
    # way).
    without_app = dataclasses.replace(
        facts,
        app_root="",
        distributions={
            **facts.distributions,
            "isaacsim": dataclasses.replace(facts.distributions["isaacsim"], installed=False, version=None),
        },
    )
    chosen = boot(RuntimeDepsCfg(install=False, renderers=(PATH_ISAAC_SIM,)), facts=without_app, runner=_never_called)
    assert chosen.report.paths == chosen.plan.paths == (PATH_ISAAC_SIM,)
    assert chosen.ok is False, "the app is absent, and a chosen path's absence is a failure"
    assert refused(chosen) == ("OSL-VER-001",)

    neither = boot(RuntimeDepsCfg(install=False, renderers=()), facts=facts, runner=_never_called)
    assert neither.ok and neither.report.paths == () and neither.plan.paths_not_chosen == declared_paths()


def test_a_run_directory_receives_the_session_and_a_refusal_does_not_stop_the_boot(facts) -> None:
    """The record is worth having and is not worth failing over: a directory that refuses it must not end the run."""
    written: list[tuple[str, dict]] = []

    class Run:
        def write_json(self, name: str, payload: dict) -> Path:
            written.append((name, payload))
            return Path(name)

    session = boot(RuntimeDepsCfg(install=False), facts=facts, run=Run())
    assert written and written[0][0] == "deps.json"
    assert written[0][1]["counts"]["fail"] == 0
    assert session.one_line().startswith("8/9 dependency checks passed")
    assert "1 warning(s)" in session.one_line()
    assert "capabilities" in session.one_line()
    assert session.ok

    class Refusing:
        def write_json(self, name: str, payload: dict) -> Path:
            raise RuntimeError("read-only run directory")

    assert boot(RuntimeDepsCfg(install=False), facts=facts, run=Refusing()).ok


def test_the_explicit_publish_target_is_honoured(facts) -> None:
    """The seam is one attribute on one class, and a caller may name the class."""

    class Sink:
        available_capabilities = None

    assert publish_capabilities(frozenset({"camera.rgb"}), target=Sink) is True
    assert Sink.available_capabilities == frozenset({"camera.rgb"})
    from tasks.env import TaskEnv

    assert publish_capabilities(frozenset({"camera.rgb"})) is True
    assert TaskEnv.available_capabilities == frozenset({"camera.rgb"})


def test_nested_capability_scopes_restore_their_caller_on_return_and_error(monkeypatch):
    """A state-only run must not leave a later camera task with its narrower profile."""
    from tasks.env import TaskEnv

    preceding = frozenset({"camera.rgb", "camera.depth"})
    monkeypatch.setattr(TaskEnv, "available_capabilities", preceding)
    with capability_scope():
        publish_capabilities(frozenset({"newton.mjwarp"}))
        with pytest.raises(RuntimeError, match="refused"):
            with capability_scope():
                publish_capabilities(frozenset())
                raise RuntimeError("refused")
        assert TaskEnv.available_capabilities == frozenset({"newton.mjwarp"})
    assert TaskEnv.available_capabilities is preceding


def test_a_capability_scope_can_restore_an_unverified_process(monkeypatch):
    """No preceding boot remains distinct from a boot that established an empty set."""
    from tasks.env import TaskEnv

    monkeypatch.setattr(TaskEnv, "available_capabilities", None)
    with capability_scope():
        publish_capabilities(frozenset())
        assert TaskEnv.available_capabilities == frozenset()
    assert TaskEnv.available_capabilities is None


def test_a_scope_waits_for_the_task_module_and_restores_a_late_publication(monkeypatch):
    """Opening a run scope is cheap even if this run is the first to import tasks."""
    import sys
    from types import SimpleNamespace

    monkeypatch.delitem(sys.modules, "tasks.env", raising=False)
    with capability_scope():
        assert "tasks.env" not in sys.modules

        class Sink:
            available_capabilities = None

        monkeypatch.setitem(sys.modules, "tasks.env", SimpleNamespace(TaskEnv=Sink))
        assert publish_capabilities(frozenset({"camera.rgb"}))
        assert Sink.available_capabilities == frozenset({"camera.rgb"})
    assert Sink.available_capabilities is None


def test_the_runtime_profile_comes_from_the_config_or_from_the_config_itself(facts) -> None:
    """A config that carries a whole profile keeps it; otherwise the fields describe one, on the probed device."""
    built = RuntimeDepsCfg(vision_tier="rgb", visualizers=("viser",), vram_mib=4096.0)
    profile = built.runtime_profile(facts)
    assert profile.vision_tier == "rgb"
    assert profile.visualizers == ("viser",) and profile.vram_mib == 4096.0
    assert profile.device == facts.device, "the config's empty device falls back to the probed one"

    whole = RuntimeProfile(vision_tier="state", device="cuda:0", vram_mib=1.0)
    assert runtime_deps_cfg(profile=whole).runtime_profile(facts) is whole
    assert runtime_deps_cfg(device="cpu").runtime_profile(facts).device == "cpu"


def test_the_vram_estimate_is_the_measurement_it_cites(facts) -> None:
    """1.35 GiB plus 7 MB per environment, and the pair that makes it a check: 1280 fits, 1536 does not."""
    assert vram_budget_mib(0) == 1350.0
    assert vram_budget_mib(1) == 1357.0
    assert vram_budget_mib(-5) == 1350.0, "a negative width is not a smaller run"
    fits, does_not = vram_budget_mib(1280), vram_budget_mib(1536)
    assert fits < does_not
    if facts.gpu_free_mib > 0:
        assert fits < facts.gpu_total_mib
    from deps.checks import _check_vram

    over = _check_vram(RuntimeProfile(vram_mib=does_not), facts)
    assert over.severity.value in ("OK", "WARN"), "the verdict depends on what is free, not on the estimate alone"


def test_boot_reports_a_vram_budget_it_was_given(facts) -> None:
    """A run that names its width gets the comparison; one that does not is told nothing was compared."""
    small = boot(runtime_deps_cfg(install=False, vram_mib=1.0), facts=facts)
    assert small.report.result("OSL-VER-008").severity.value == "OK"
    huge = boot(runtime_deps_cfg(install=False, vram_mib=facts.gpu_free_mib + 1.0), facts=facts)
    assert huge.report.result("OSL-VER-008").severity.value == "WARN"
    assert huge.ok, "a budget warning is not a failure: the run may still fit"


def test_a_strict_boot_refuses_on_a_warning(facts) -> None:
    """CI's mode, and the reason `strict` is a field rather than a constant."""
    lenient = boot(RuntimeDepsCfg(install=False, strict=False), facts=facts)
    strict = boot(RuntimeDepsCfg(install=False, strict=True), facts=facts)
    assert lenient.ok and not strict.ok
    assert strict.report.strict is True
    assert refused(strict) == ("OSL-VER-002",), "the box's one warning, escalated"


def test_the_session_is_a_value(facts) -> None:
    """It is handed between the tool, the logger and a test, so it is frozen and hashable by identity only."""
    session = boot(RuntimeDepsCfg(install=False), facts=facts)
    assert isinstance(session, BootSession)
    with pytest.raises(Exception):
        session.facts = None  # type: ignore[misc]
    assert session.to_dict()["strict"] is False
