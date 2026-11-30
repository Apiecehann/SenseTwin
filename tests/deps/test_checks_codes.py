"""Each code's failure path: the fact it judges, driven to a non-OK verdict, and the remedy it hands out.

Every ``OSL-VER-*`` whose subject is not the verdict policy itself is judged here — the seam that resolves to the
stable package, a tier that is not a rung, a CPU wheel on a machine with a device, a budget over the card, an asset
root that is empty, a checkout that is gone — because a check that has only ever been seen passing is not a check.
The remedy is part of the same contract and is asserted beside the verdict.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from deps.checks import Severity
from deps.facts import RuntimeFacts, RuntimeProfile
from deps.installer import uv_executable
from deps.pins import TORCH_CUDA_FLOOR, torch_index

from _checks_facts import _report, _without, facts


def test_a_physics_object_from_another_backend_is_refused(facts: RuntimeFacts) -> None:
    """The runtime decision is Newton only, and a PhysX manager solves a different problem."""

    class PhysxManager:
        """A stand-in: the check is about the module a physics object comes from, not about solving."""

    report = _report(facts, physics=PhysxManager())
    result = report.result("OSL-VER-003")
    assert result is not None and result.severity is Severity.FAIL
    assert "not the Newton backend" in result.title
    assert "newton_mjwarp" in result.remedy


def test_the_seam_resolution_checks_are_ok_when_the_seam_is(facts: RuntimeFacts) -> None:
    """003 and 004 judge what the symbol table resolves, which is answerable before any scene is built."""
    report = _report(facts)
    physics = report.result("OSL-VER-003")
    frontend = report.result("OSL-VER-004")
    assert physics is not None and physics.severity is Severity.OK
    assert physics.evidence["resolved"]["NewtonCfg"].startswith("isaaclab_newton")
    assert frontend is not None and frontend.severity is Severity.OK
    assert all(where.startswith("isaaclab_experimental") for where in frontend.evidence["resolved"].values())


def test_a_stable_environment_symbol_is_caught_by_the_frontend_check(
    facts: RuntimeFacts, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Point one candidate at the stable package and the check says which symbol moved where."""
    from deps import _upstream

    monkeypatch.setitem(
        _upstream._SYMBOLS, "ManagerBasedRLEnvWarp", _upstream.UpstreamSymbol(("isaaclab.envs",))
    )
    monkeypatch.setattr(_upstream, "_CACHE", {})
    monkeypatch.setattr(_upstream, "_RESOLVED", {})
    report = _report(facts)
    result = report.result("OSL-VER-004")
    assert result is not None and result.severity is Severity.FAIL
    assert "ManagerBasedRLEnvWarp" in result.detail
    assert "isaaclab_experimental" in result.remedy


def test_an_unknown_vision_tier_is_refused_and_names_the_ones_that_exist(facts: RuntimeFacts) -> None:
    """A tier that is not a rung is a typo or a port from the design doc, and the remedy is the list.

    ``rgbd-segmentation`` is the interesting one: it was a legal pairing with the RTX renderer, so the refusal has to
    say *why* it is gone rather than only that it is unknown.
    """
    report = _report(facts, profile=RuntimeProfile(vision_tier="rgbd-segmentation"))
    result = report.result("OSL-VER-005")
    assert result is not None and result.severity is Severity.FAIL
    assert "state" in result.remedy and "rgbd" in result.remedy
    assert "segmentation" in result.detail and "Kit" in result.detail


def test_every_declared_tier_is_served_and_the_renderer_is_named(facts: RuntimeFacts) -> None:
    """The renderer is a constant, so what is left to judge is the tier — and each declared rung passes."""
    for tier in ("state", "rgb", "rgbd"):
        result = _report(facts, profile=RuntimeProfile(vision_tier=tier)).result("OSL-VER-005")
        assert result is not None and result.severity is Severity.OK, tier
        assert "newton_warp" in result.title
    assert _report(facts).result("OSL-VER-005").evidence["served"] == ["rgb", "depth"]


def test_a_cpu_device_and_a_blind_torch_are_both_refused(facts: RuntimeFacts) -> None:
    """Both are failures before anything is built, and the remedies differ: one names a device, one names a wheel."""
    cpu = _report(facts, profile=RuntimeProfile(device="cpu"))
    result = cpu.result("OSL-VER-007")
    assert result is not None and result.severity is Severity.FAIL and "cuda:0" in result.remedy

    blind = dataclasses.replace(facts, cuda_available=False, gpu_name="", compute_capability=None)
    result = _report(blind).result("OSL-VER-007")
    assert result is not None and result.severity is Severity.FAIL
    assert "download.pytorch.org" in result.remedy
    assert "cuda available = False" in result.detail


def test_a_card_older_than_warp_supports_is_refused(facts: RuntimeFacts) -> None:
    """Maxwell is the floor; a Kepler card would fail somewhere far from here if this were not checked."""
    old = dataclasses.replace(facts, compute_capability=(3, 5), gpu_name="Some Kepler")
    result = _report(old).result("OSL-VER-007")
    assert result is not None and result.severity is Severity.FAIL
    assert "sm_35" in result.title and "Maxwell" in result.detail


def test_a_torch_built_for_the_cpu_is_refused_on_a_machine_that_has_a_device(facts: RuntimeFacts) -> None:
    """Measured: the declaration's own plan left ``torch 2.14.0+cpu`` on this box, and every version check passed.

    A CPU wheel of a *newer* version than the CUDA line is the whole reason this is a build check and not a range.
    """
    broken = dataclasses.replace(facts, cuda_version="", cuda_available=False)
    result = _report(broken).result("OSL-VER-011")
    assert result is not None and result.severity is Severity.FAIL
    assert "no CUDA runtime" in result.detail
    assert result.remedy == "uv run python tools/deps.py --renderers none"
    from deps.installer import plan_install
    plan = plan_install(broken, paths=())
    commands = [step.command(uv="uv") for step in plan.steps]
    assert any("--reinstall-package" in command and "torch" in command for command in commands)
    assert any("--reinstall-package" in command and "torchvision" in command for command in commands)
    assert result.evidence["device"] == facts.gpu_name and result.evidence["cuda"] == ""


def test_a_cpu_build_is_not_a_finding_on_a_machine_with_no_device(facts: RuntimeFacts) -> None:
    """A box with no NVIDIA hardware is a box a CPU wheel is right for; `OSL-VER-007` is that finding, not this one."""
    blind = dataclasses.replace(facts, cuda_version="", cuda_available=False, gpu_name="", driver_cuda="")
    result = _report(blind).result("OSL-VER-011")
    assert result is not None and result.ok
    assert result.evidence["cuda"] == ""


def test_the_cuda_build_this_box_runs_passes_and_reports_its_runtime(facts: RuntimeFacts) -> None:
    """The check has to be able to say yes, or it is a constant."""
    result = _report(facts).result("OSL-VER-011")
    assert result is not None and result.severity is Severity.OK
    assert result.evidence["cuda"] == facts.cuda_version


def test_an_absent_torch_is_the_presence_checks_finding_and_not_this_one(facts: RuntimeFacts) -> None:
    """Two codes for one missing package would double-count it, which the other checks already take care to avoid."""
    result = _report(_without(facts, "torch")).result("OSL-VER-011")
    assert result is not None and result.ok
    assert result.evidence["installed"] is False


def test_the_vram_budget_is_a_warning_and_a_fit_is_not(facts: RuntimeFacts) -> None:
    """A budget is an estimate; being over it is worth saying and not worth refusing to start."""
    over = _report(facts, profile=RuntimeProfile(vram_mib=facts.gpu_total_mib * 2))
    result = over.result("OSL-VER-008")
    assert result is not None and result.severity is Severity.WARN
    assert "~7 MB per environment" in result.detail
    under = _report(facts, profile=RuntimeProfile(vram_mib=1.0))
    assert under.result("OSL-VER-008").severity is Severity.OK


def test_no_declared_budget_is_reported_as_not_compared_rather_than_as_a_pass(facts: RuntimeFacts) -> None:
    """An OK for a question nobody asked is a lie a report cannot afford."""
    result = _report(facts).result("OSL-VER-008")
    assert result is not None and result.ok
    assert "nothing was compared" in result.title
    assert result.evidence["declared_mib"] is None


def test_an_unnamed_asset_root_is_said_out_loud(facts: RuntimeFacts, tmp_path: Path) -> None:
    """The USD half is still judged without a root, and the cache half says it was not."""
    unnamed = _report(facts).result("OSL-VER-010")
    assert unnamed is not None and unnamed.ok
    assert "not judged" in unnamed.title

    missing = _report(facts, asset_root=tmp_path / "nowhere")
    result = missing.result("OSL-VER-010")
    assert result is not None and result.severity is Severity.WARN and result.remedy == "python -m assets fetch"

    empty = tmp_path / "empty"
    empty.mkdir()
    result = _report(facts, asset_root=empty).result("OSL-VER-010")
    assert result is not None and result.severity is Severity.WARN and "is empty" in result.title

    populated = tmp_path / "populated"
    (populated / "franka_panda").mkdir(parents=True)
    result = _report(facts, asset_root=populated).result("OSL-VER-010")
    assert result is not None and result.severity is Severity.OK
    assert result.evidence["entries"] == 1


def test_usd_that_does_not_import_is_a_failure_whatever_the_root_is(facts: RuntimeFacts, tmp_path: Path) -> None:
    """Every scene here is USD before it is a model, so this is a failure and not a warning."""
    report = _report(dataclasses.replace(facts, usd=False), asset_root=tmp_path)
    result = report.result("OSL-VER-010")
    assert result is not None and result.severity is Severity.FAIL
    assert "tools/deps.py" in result.remedy


def test_a_missing_checkout_is_cloned_before_it_is_installed(facts: RuntimeFacts) -> None:
    """`uv pip install -e <path>` on a path that does not exist fails obscurely: the clone is the first half.

    This is what deleting a vendored checkout really looks like: the distribution's metadata is still in
    site-packages and its editable finder points at a path that is gone, so the import fails and the *reason* is the
    checkout rather than the package.
    """
    replaced = dict(facts.distributions)
    replaced["nvidia-curobo"] = dataclasses.replace(
        replaced["nvidia-curobo"],
        importable=False,
        import_error="curobo: ModuleNotFoundError: No module named 'curobo'",
        features={},
        editable_present=False,
    )
    presence = _report(dataclasses.replace(facts, distributions=replaced)).result("OSL-VER-001")
    assert presence is not None
    assert "editable checkout missing" in presence.detail
    assert "uv run python tools/deps.py --renderers none" in presence.remedy
    assert "thrid-party/curobo" in presence.remedy
    assert "declared source" in presence.remedy


def test_a_missing_carried_pin_says_where_it_comes_from(facts: RuntimeFacts) -> None:
    """A reader who never named `pyarrow` is owed the reason it is expected at all — and a repair that is precise.

    The repair names the pin and not its carrier on purpose: re-resolving the carrier would walk the carrier's whole
    closure — measured with uv: 18 packages, and `mujoco` downgraded to 3.8.1 on the way past. Filling one gap should
    fill one gap.
    """
    presence = _report(_without(facts, "pyarrow")).result("OSL-VER-001")
    assert presence is not None
    assert "normally carried by isaaclab_visualizers[all]" in presence.detail, presence.detail
    assert presence.remedy.endswith("pyarrow==23.0.1"), presence.remedy
    assert "pip install" in presence.remedy and uv_executable() in presence.remedy


def test_the_remedy_for_an_editable_pin_quotes_the_extra_it_installs(facts: RuntimeFacts) -> None:
    """`[all]` is a glob to a POSIX shell, and every requirement `isaaclab_newton` has is behind it."""
    presence = _report(_without(facts, "isaaclab_newton")).result("OSL-VER-001")
    assert presence is not None and presence.severity is Severity.FAIL
    assert 'isaaclab_newton[all]"' in presence.remedy, presence.remedy
    assert "carried by" not in presence.detail, "isaaclab_newton is a root, so there is no carrier to name"


def test_a_torch_below_the_declared_cuda_floor_is_a_failure_with_an_install_remedy(facts: RuntimeFacts) -> None:
    """The floor is not a version range, so it is the one finding whose remedy names a wheel set, not a comparison.

    ``2.14.0+cu132`` and ``2.11.0+cu128`` are different wheel sets and not two points on one line, so no
    ``Pin.specifier`` can hold this. It is checked — and repaired by naming the line this machine's driver supports.
    """
    report = _report(dataclasses.replace(facts, cuda_version="12.6"))
    result = report.result("OSL-VER-002")
    assert result is not None and result.severity is Severity.FAIL, (
        "a core pin on a wheel set this set does not support"
    )
    assert f"below the declared floor {TORCH_CUDA_FLOOR}" in result.detail
    assert result.evidence["below_cuda_floor"]
    assert torch_index(facts.driver_cuda) in result.remedy, "the machine's line, and not the declaration's floor"
    assert result.remedy.endswith('"torch>=2.10"')


def test_a_torch_on_the_floor_is_not_a_finding(facts: RuntimeFacts) -> None:
    """``cu128`` *is* the floor, so the RTX 4090 test machine's wheel passes: a floor is not a preference for newest."""
    report = _report(dataclasses.replace(facts, cuda_version="12.8"))
    result = report.result("OSL-VER-002")
    assert result is not None
    assert not result.evidence["below_cuda_floor"]
    assert result.severity is not Severity.FAIL, "what is left on this box is MuJoCo's finding, which only warns"
