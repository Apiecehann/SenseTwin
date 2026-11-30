"""The facts every installer case is planned from, and the helpers that rewrite them.

A complete synthetic environment makes planner behavior independent of the host
GPU and installed simulators. FakeRunner records commands without installing.
"""

from __future__ import annotations

import subprocess
from dataclasses import replace

import pytest

from deps.facts import Distribution, RuntimeFacts
from deps.pins import declared_pins
from packaging.specifiers import SpecifierSet
from packaging.version import Version
from deps.installer import (
    InstallPlan,
    plan_install,
)


@pytest.fixture(scope="module")
def facts() -> RuntimeFacts:
    """A complete synthetic environment; planner tests never depend on installed simulators."""
    distributions = {}
    for pin in declared_pins():
        lower = [Version(spec.version) for spec in SpecifierSet(pin.specifier)
                 if spec.operator in (">=", "==", "~=") and "*" not in spec.version]
        version = str(max(lower)) if lower else "1.0"
        distributions[pin.dist] = Distribution(
            pin.dist, pin.tier, True, version, "metadata", True,
            features={feature.module + ("." + feature.attribute if feature.attribute else ""): None
                      for feature in pin.features},
            editable_path=pin.editable or None, editable_present=True,
        )
    return RuntimeFacts(
        python="3.12.14", executable="python", implementation="CPython",
        platform="Linux", release="test", machine="x86_64", device="cuda:0",
        cuda_available=True, cuda_version="13.2", driver_cuda="13.2", torch_version="2.14.0+cu132",
        gpu_name="Synthetic GPU", gpu_total_mib=24000, gpu_free_mib=23000,
        compute_capability=(8, 9), multi_processor_count=128, usd=True,
        app_root="", app_running=False, distributions=distributions, deep=True,
        cuda_bindings_version="13.4.3",
    )


def _plan(facts: RuntimeFacts, **kwargs: object) -> InstallPlan:
    """Plans with uv stated, so that a plan's *shape* does not depend on whether the box running the tests has one."""
    return plan_install(facts, uv="uv", **kwargs)


class FakeRunner:
    """A command runner that answers what a test tells it to, and records every argv it was handed."""

    def __init__(self, *codes: int, stdout: str = "", stderr: str = "") -> None:
        self.codes = list(codes)
        self.stdout = stdout
        self.stderr = stderr
        self.calls: list[tuple[list[str], dict]] = []

    def __call__(self, argv: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        self.calls.append((list(argv), dict(kwargs)))
        code = self.codes.pop(0) if self.codes else 0
        return subprocess.CompletedProcess(argv, code, self.stdout, self.stderr)


def _absent(facts: RuntimeFacts, *dists: str) -> RuntimeFacts:
    """Returns the facts with the named distributions as if they had never been installed."""
    replaced = dict(facts.distributions)
    for dist in dists:
        replaced[dist] = replace(
            replaced[dist], installed=False, importable=False, version=None, features={}
        )
    return replace(facts, distributions=replaced)


def _versioned(facts: RuntimeFacts, dist: str, version: str) -> RuntimeFacts:
    """Returns the facts with one distribution's version rewritten."""
    replaced = dict(facts.distributions)
    replaced[dist] = replace(replaced[dist], version=version)
    return replace(facts, distributions=replaced)
