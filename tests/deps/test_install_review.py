"""Portable installer review cases: CUDA selection, prerequisites and fresh checks."""

from __future__ import annotations

import json
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from deps.checks_env import _check_torch_build
from deps.checks_report import Severity
from deps.facts_model import Distribution, RuntimeFacts
from deps.install_policy import cuda_binding_mismatch, machine_pin, source_blockers, torch_repair_reason
from deps.installer import plan_install
from deps.installer_steps import InstallPlan, InstallStep
from deps.pins import declared_pins, pin_for
from deps.session import RuntimeDepsCfg


def _facts(driver="12.9", runtime="13.0", available=False, bindings="13.4.3"):
    versions = {
        "torch": "2.14.0" if runtime == "13.0" else "2.11.0+cu128",
        "torchvision": "0.29.0" if runtime == "13.0" else "0.26.0+cu128",
        "cuda-core": "1.2.1", "nvidia-cuda-runtime": "13.0.96",
        "nvidia-cuda-runtime-cu12": "12.8.90",
    }
    pins = [machine_pin(pin, driver) for pin in declared_pins()]
    distributions = {
        pin.dist: Distribution(pin.dist, pin.tier, True, versions.get(pin.dist, "1.0"),
                               "metadata", True)
        for pin in pins
    }
    return RuntimeFacts(
        python="3.12.14", executable="python", implementation="CPython",
        platform="Linux", release="test", machine="x86_64", device="cuda:0",
        cuda_available=available, cuda_version=runtime, driver_cuda=driver,
        torch_version=versions["torch"], gpu_name="Test GPU" if available else "",
        gpu_total_mib=24000, gpu_free_mib=23000, compute_capability=(8, 9),
        multi_processor_count=128, usd=True, app_root="", app_running=False,
        distributions=distributions, deep=True, cuda_bindings_version=bindings,
    )


def _plan(facts):
    runtime = machine_pin(pin_for("nvidia-cuda-runtime"), facts.driver_cuda).dist
    return plan_install(facts, dists=("torch", "torchvision", "cuda-core", runtime), paths=(), uv="uv")


@pytest.mark.parametrize("driver,backend,extra,runtime", [
    ("12.9", "cu128", "cu12", "nvidia-cuda-runtime-cu12"),
    ("13.0", "cu130", "cu13", "nvidia-cuda-runtime"),
    ("13.2", "cu132", "cu13", "nvidia-cuda-runtime"),
])
def test_every_step_uses_one_cuda_family(driver, backend, extra, runtime):
    facts = _facts(driver=driver, runtime="", bindings="")
    plan = _plan(facts)
    assert plan.steps
    for step in plan.steps:
        command = step.command(uv="uv")
        assert command[command.index("--torch-backend") + 1] == backend
    arguments = [arg for step in plan.steps for arg in step.arguments]
    assert f"cuda-core[{extra}]>=0.7" in arguments
    assert machine_pin(pin_for("nvidia-cuda-runtime"), driver).dist == runtime


@pytest.mark.parametrize("runtime", ["13.0", "", "12.1"])
def test_wrong_torch_build_repairs_the_matching_pair(runtime):
    facts = _facts(runtime=runtime)
    plan = _plan(facts)
    first = plan.steps[0]
    assert first.dists == ("torch", "torchvision")
    assert first.reinstall == ("torch", "torchvision")
    assert first.torch_backend == "cu128"
    result = _check_torch_build(facts)
    assert result.severity == Severity.FAIL
    assert "this machine can use" not in result.title


def test_a_compatible_installed_pair_is_left_alone():
    facts = _facts(runtime="12.8", available=True, bindings="12.9.7")
    assert not torch_repair_reason(facts)
    assert _plan(facts).empty


def test_unexplained_gpu_failure_does_not_trigger_blind_reinstallation():
    facts = _facts(driver="", runtime="13.0")
    assert not torch_repair_reason(facts)
    assert not any("torch" in step.reinstall for step in _plan(facts).steps)


def test_missing_and_empty_source_folders_are_reported_once_per_repository(tmp_path, monkeypatch):
    from deps import pin_base
    monkeypatch.setattr(pin_base, "REPO_ROOT", tmp_path)
    pins = [pin_for(name) for name in ("isaaclab", "isaaclab_newton", "nvidia-curobo")]
    for pin in pins:
        (tmp_path / pin.editable).mkdir(parents=True)
    blockers = source_blockers(pins)
    assert len(blockers) == 2
    assert "isaaclab, isaaclab_newton" in blockers[0]
    assert "README.md" in blockers[0]
    for pin in pins:
        (tmp_path / pin.editable / "pyproject.toml").write_text("[build-system]\n")
    assert source_blockers(pins) == ()


def test_cli_blocks_before_installation_and_writes_the_reason(tmp_path, monkeypatch, capsys):
    from tools import deps as tool
    from deps import pin_base
    monkeypatch.setattr(pin_base, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(tool, "viewer_types", lambda: ())
    monkeypatch.setattr(tool, "utf8_streams", lambda: None)
    monkeypatch.setattr(tool, "boot", lambda *a, **k: pytest.fail("preflight must not start installation"))
    for path in ("thrid-party/IsaacLab", "thrid-party/curobo"):
        target = tmp_path / path
        target.mkdir(parents=True)
        (target / "existing.txt").write_text("preserve this source")
    report = tmp_path / "report.json"
    assert tool.main(["--renderers", "none", "--json", str(report)]) == 1
    assert "No packages were changed" in capsys.readouterr().err
    data = json.loads(report.read_text())
    assert data["phase"] == "source-preflight" and not data["ok"]
    assert len(data["blockers"]) == 2


def test_cli_restricts_installation_to_requested_distributions(monkeypatch):
    from tools import deps as tool
    monkeypatch.setattr(tool, "viewer_types", lambda: ())
    monkeypatch.setattr(tool, "utf8_streams", lambda: None)
    monkeypatch.setattr(tool, "source_blockers", lambda pins: ())

    def boot(cfg, **kwargs):
        assert kwargs["dists"] == ("torch", "torchvision")
        assert kwargs["recheck"] is tool.check_fresh
        assert not cfg.publish
        return SimpleNamespace(ok=True, outcome=None)

    monkeypatch.setattr(tool, "boot", boot)
    assert tool.main(["--renderers", "none", "--dists", "torch,torchvision"]) == 0


def test_boot_uses_the_fresh_report_and_keeps_installation_history(monkeypatch):
    from deps import session as module
    facts = _facts()
    corrected = _facts(runtime="12.8", available=True, bindings="12.9.7")
    report_before = SimpleNamespace(ok=False, failures=("GPU",), warnings=())
    report_after = SimpleNamespace(ok=True, failures=(), warnings=())
    plan = InstallPlan((InstallStep(arguments=("demo",), dists=("demo",)),))
    monkeypatch.setattr(module, "plan_install", lambda *a, **k: plan)
    monkeypatch.setattr(module, "verify", lambda *a, **k: report_before)
    monkeypatch.setattr(module, "probe", lambda **k: pytest.fail("must not reuse the parent's loaded modules"))
    monkeypatch.setattr(module, "capabilities", lambda *a: frozenset())
    cfg = RuntimeDepsCfg(publish=False, attempts=1)
    checked = []

    def recheck(config):
        checked.append(config)
        return SimpleNamespace(facts=corrected, profile=config.runtime_profile(corrected), report=report_after)

    result = module.boot(cfg, facts=facts, recheck=recheck,
        runner=lambda argv, **kwargs: subprocess.CompletedProcess(argv, 0, "", ""))
    assert checked == [cfg]
    assert result.ok and result.facts is corrected and result.report is report_after
    assert result.before is report_before and result.outcome.ok


def test_fresh_check_does_not_inherit_the_parents_probe_cache(monkeypatch):
    from deps import session
    from deps.session_process import check_fresh

    monkeypatch.setattr(session, "probe", lambda **kwargs: pytest.fail("parent probe was reused"))
    result = check_fresh(RuntimeDepsCfg(install=False, deep=False, publish=False, renderers=()))
    assert result.facts.deep is False
    assert result.outcome is None
    assert result.facts.python


def test_a_wrong_compiler_extra_is_not_hidden_by_a_valid_cuda_core_version():
    facts = _facts(runtime="12.8", available=True, bindings="13.4.3")
    assert "cu12" in cuda_binding_mismatch(facts)
    plan = _plan(facts)
    assert plan.dists == ("cuda-core",)
    assert plan.steps[0].arguments == ("cuda-core[cu12]>=0.7",)


@pytest.mark.parametrize("name", [
    "isaaclab", "isaaclab_newton", "isaaclab_physx", "isaaclab_contrib",
    "isaaclab_experimental", "isaaclab_assets", "isaaclab_tasks", "isaaclab_visualizers",
])
def test_isaaclab_install_and_remedy_include_vendor_index_without_rtx(name):
    from deps.checks_remedy import _install_command
    from deps.pins import NVIDIA_INDEX

    facts = _facts(runtime="12.8", available=True, bindings="12.9.9")
    entry = replace(facts.distributions[name], installed=False, editable_present=True)
    facts = replace(facts, distributions={**facts.distributions, name: entry})
    plan = plan_install(facts, dists=(name,), paths=(), uv="uv")
    assert len(plan.steps) == 1
    command = plan.steps[0].command(uv="uv")
    assert "--extra-index-url" in command
    assert command[command.index("--extra-index-url") + 1] == NVIDIA_INDEX
    assert command[command.index("--torch-backend") + 1] == "cu128"
    assert NVIDIA_INDEX in _install_command(pin_for(name), cuda="12.9")
    assert plan.paths == ()


def test_partial_install_reports_fresh_facts_even_when_a_later_step_fails(monkeypatch):
    from deps import session as module

    before = _facts()
    after = _facts(runtime="12.8", available=True, bindings="12.9.9")
    report_before = SimpleNamespace(ok=False, failures=("GPU", "isaaclab"), warnings=())
    report_after = SimpleNamespace(ok=False, failures=("isaaclab",), warnings=())
    plan = InstallPlan((
        InstallStep(arguments=("torch",), dists=("torch",)),
        InstallStep(arguments=("isaaclab",), dists=("isaaclab",)),
    ))
    monkeypatch.setattr(module, "plan_install", lambda *a, **k: plan)
    monkeypatch.setattr(module, "verify", lambda *a, **k: report_before)
    monkeypatch.setattr(module, "probe", lambda **k: pytest.fail("must use a fresh interpreter"))
    monkeypatch.setattr(module, "capabilities", lambda *a: frozenset())
    calls = []
    checks = []

    def run(argv, **kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0 if len(calls) == 1 else 1, "", "resolver failed")

    def recheck(cfg):
        checks.append(cfg)
        return SimpleNamespace(facts=after, profile=cfg.runtime_profile(after), report=report_after)

    cfg = RuntimeDepsCfg(publish=False, attempts=1)
    result = module.boot(cfg, facts=before, runner=run, recheck=recheck)
    assert checks == [cfg]
    assert result.facts is after and result.report is report_after
    assert result.before is report_before
    assert result.outcome.steps[0].ok and not result.outcome.steps[1].ok
    assert not result.ok and not result.outcome.ok
