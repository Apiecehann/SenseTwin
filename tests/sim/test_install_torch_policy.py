"""Regression tests for rejecting CPU-only PyTorch installations."""

from __future__ import annotations

from types import SimpleNamespace

import sensetwin.sim.install.torch_build as torch_build
from sensetwin.sim.install.checks_env import _check_torch_build
from sensetwin.sim.install.checks_report import Severity
from sensetwin.sim.install.facts import Distribution
from sensetwin.sim.install.install_policy import torch_repair_reason
from sensetwin.sim.install.installer import plan_install
from sensetwin.sim.install.pin_base import CAPABILITY, CORE


def _distribution(name: str, version: str, tier):
    return Distribution(
        dist=name,
        tier=tier,
        installed=True,
        version=version,
        version_source="metadata",
        importable=True,
    )


def _facts(torch_version: str):
    return SimpleNamespace(
        distributions={
            "torch": _distribution("torch", torch_version, CORE),
            "torchvision": _distribution(
                "torchvision",
                "0.30.0+cpu",
                CAPABILITY,
            ),
        },
        deep=False,
        cuda_version="",
        driver_cuda="13.5",
        gpu_name="",
        usd_exchange_in_runtime=False,
    )


def test_cpu_torch_is_rejected_by_shallow_facts() -> None:
    reason = torch_repair_reason(_facts("2.15.0+cpu"))

    assert reason == (
        "installed torch is a CPU-only wheel; "
        "CUDA PyTorch is required"
    )


def test_torch_build_tag_is_read_without_importing_torch(
    monkeypatch,
) -> None:
    class Distribution:
        def locate_file(self, _name: str):
            return torch_build.Path("torch/version.py")

    monkeypatch.setattr(
        torch_build.metadata,
        "distribution",
        lambda _name: Distribution(),
    )
    monkeypatch.setattr(
        torch_build.Path,
        "read_text",
        lambda _self, encoding: "__version__ = '2.15.0+cpu'\n",
    )

    assert torch_build.torch_build_version("2.15.0") == "2.15.0+cpu"


def test_cuda_torch_is_accepted_by_shallow_facts() -> None:
    assert torch_repair_reason(_facts("2.15.0+cu132")) == ""


def test_post_install_check_fails_on_cpu_torch() -> None:
    result = _check_torch_build(_facts("2.15.0+cpu"))

    assert result.severity == Severity.FAIL


def test_plan_replaces_cpu_torch_and_torchvision_together() -> None:
    plan = plan_install(
        _facts("2.15.0+cpu"),
        paths=(),
        dists=("torch", "torchvision"),
        uv="uv",
    )

    assert len(plan.steps) == 1
    step = plan.steps[0]
    assert step.reinstall == ("torch", "torchvision")
    assert step.torch_backend == "cu132"
    assert "--torch-backend" in step.command()
