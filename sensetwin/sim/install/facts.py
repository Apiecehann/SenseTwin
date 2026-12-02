"""What this process actually has: the probe that reads the machine instead of trusting the declaration.

Three levels of question, asked in increasing cost, and each one answers a different failure:

* **metadata** — ``importlib.metadata`` says the distribution is installed and what version it reports. Cheap, and it
  is where a missing package is found. It is *not* enough on its own: an editable install reports the checkout's
  version, a namespace directory reports a distribution while importing nothing, and ``curobo``'s metadata reports
  ``0.0.0`` — a version its build backend had no tag to derive — while the module inside it says
  ``0.8.0.post1.dev43``.
* **importability** — the import names in each pin are imported. This is what turns "the distribution is present" into
  "the code is reachable", and it is the level at which a broken or half-removed install is caught.
* **features** — the attributes the framework actually calls are resolved, one by one. This is the level that makes a
  version floor unnecessary rather than merely documented: ``warp.spatial_vectorf`` either exists or it does not, and
  the answer does not depend on whether a number was parsed correctly.

:func:`probe` walks all three and returns :class:`RuntimeFacts` — a frozen description of the box, the process and the
device. Nothing here decides whether the facts are *acceptable*: that is :mod:`deps.checks`, and keeping the two apart
is what lets a report say "installed, newer than the stack declares" without the probe having an opinion.

**Two costs are deliberate, and one of them is measured rather than assumed.** Importing the stack to resolve features
takes seconds, so ``deep=False`` stops after the metadata level and is what a cheap check or a test uses: it imports no
*stack* module. The one exception is a pin whose *declared* version is unusable — ``curobo``'s metadata says ``0.0.0``
because its build backend had no tag to guess from, so the number that counts is the module's own ``__version__`` —
and importing that costs one import of ``packaging`` and nothing else (measured). The deep level also **initializes Warp's runtime**: the probe never calls ``wp.init()`` itself, but
resolving ``isaaclab.sim.spawners.shapes.spawn_cuboid`` imports an upstream chain that does, and that creates a CUDA
context and a kernel cache (measured: after a bare ``import warp``, ``runtime`` is ``None``; after the deep probe it is
not). The device facts are read from ``torch``, which the framework is holding anyway, so a probe of the *machine*
never needs Warp at all — only a probe of the *stack's features* pays for it. The one device fact that does **not** come
from ``torch`` is the driver's CUDA version (:func:`_driver_cuda`): it is what names the ``torch`` wheel set to install,
so it has to be answerable on a box where ``torch`` is the thing still missing.

**What lives where.** This file keeps the import path every caller already uses, the ``__all__`` below, and
:func:`probe` — the one call a caller makes, and the one that cannot move: it reads ``declared_pins`` from *this*
module's globals, the seam ``tests/deps/test_facts.py`` patches to probe a synthetic table. Every name that was
importable from here still is, re-exported among the imports below. ``deps/facts_model.py`` holds the frozen
description: the three statements above beside the tables they are read against. ``deps/facts_capabilities.py``
holds :func:`capabilities`, the one place a capability string is earned. ``deps/facts_probe.py`` holds the reading
itself: one pin, one feature, one version, and the driver's CUDA line.
"""

from __future__ import annotations

import importlib
import importlib.metadata as metadata
import platform as platform_module
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import sensetwin.sim.backends._compat as _compat
from sensetwin.sim.install.install_policy import machine_pin
from sensetwin.sim.install.pins import PYTHON, Feature, Pin, Tier, declared_paths, declared_pins, editable_path, pin_for, pins_of_path

__all__ = [
    "RENDERER_TYPE",
    "RENDERER_PINS",
    "VISION_TIERS",
    "Distribution",
    "RuntimeFacts",
    "RuntimeProfile",
    "capabilities",
    "feature_target",
    "probe",
    "resolve_feature",
]

from sensetwin.sim.install.facts_capabilities import capabilities
from sensetwin.sim.install.facts_model import RENDERER_PINS, RENDERER_TYPE, VISION_TIERS, Distribution, RuntimeFacts, RuntimeProfile
from sensetwin.sim.install.facts_probe import _CUDA_VERSION_RE, _NVIDIA_SMI_TIMEOUT_S, _app_version, _cuda_version_in, _distribution, _driver_cuda, _import_stack, _read_module_version, feature_target, resolve_feature


def probe(*, deep: bool = True, device: str = "cuda:0") -> RuntimeFacts:
    """Reads the machine and the installed stack.

    Args:
        deep: Whether to import the stack — the import and feature levels. ``False`` stops after metadata, which is
            fast and answers "is it installed" without answering "does it work".
        device: The logical device the run names, recorded verbatim; the CUDA facts are always read from device 0,
            because a probe that answers "is there a device" has to ask for one by default.

    Returns:
        The facts. Nothing here raises: a machine with no CUDA and no stack probes successfully and reports what is
        missing.
    """
    notes: list[str] = []
    try:
        metadata.version("usd-exchange")
    except metadata.PackageNotFoundError:
        pass
    else:
        if deep:
            # Loading either native provider can abort the interpreter before a plan
            # can repair it. Metadata is sufficient to identify this known conflict.
            deep = False
            notes.append("native probes deferred until conflicting simulation usd-exchange is removed")
    torch_version = ""
    cuda_version = ""
    driver_cuda = _driver_cuda()
    cuda_available = False
    gpu_name = ""
    gpu_total_mib = 0.0
    gpu_free_mib = 0.0
    capability: tuple[int, int] | None = None
    sm_count = 0
    usd = False

    # Read at every depth, and outside the `deep` block deliberately: neither costs an import (the release is a
    # directory and the launch flag is an attribute), and both are facts about the *process* rather than about the
    # stack, which is the level a shallow probe answers.
    import sensetwin.sim.install.app as app_module

    host = app_module.app_host()
    app_root = str(host.root) if host is not None else ""
    app_running_flag = app_module.app_running()

    if deep:
        try:
            import torch

            torch_version = str(torch.__version__)
            cuda_version = str(torch.version.cuda or "")
            cuda_available = bool(torch.cuda.is_available())
            if cuda_available:
                properties = torch.cuda.get_device_properties(0)
                gpu_name = str(properties.name)
                gpu_total_mib = float(properties.total_memory) / (1024.0 * 1024.0)
                capability = (int(properties.major), int(properties.minor))
                sm_count = int(properties.multi_processor_count)
                free, _ = torch.cuda.mem_get_info(0)
                gpu_free_mib = float(free) / (1024.0 * 1024.0)
        except Exception as exc:  # noqa: BLE001 - a torch that will not import is a fact, not a crash
            notes.append(f"torch could not be imported: {type(exc).__name__}: {exc}")
        try:
            _import_stack("pxr.Usd")
            usd = True
        except Exception:  # noqa: BLE001 - absence is the answer
            usd = False

    effective_pins = tuple(machine_pin(pin, driver_cuda) for pin in declared_pins())
    from sensetwin.sim.install.converter_env import probe_environment
    from sensetwin.sim.install.facts_model import Distribution
    converter_pins = tuple(pin for pin in effective_pins if pin.environment)
    converted = probe_environment(converter_pins, deep=deep)
    distributions = {
        pin.dist: (
            Distribution(dist=pin.dist, tier=pin.tier, version_source="metadata", **converted[pin.dist])
            if pin.environment else _distribution(pin, deep=deep)
        )
        for pin in effective_pins
    }
    try:
        metadata.version("usd-exchange")
        usd_exchange_in_runtime = True
    except metadata.PackageNotFoundError:
        usd_exchange_in_runtime = False
    try:
        cuda_bindings_version = metadata.version("cuda-bindings")
    except metadata.PackageNotFoundError:
        cuda_bindings_version = ""
    for entry in distributions.values():
        if entry.editable_path and not entry.editable_present:
            notes.append(f"{entry.dist} is an editable install whose checkout is missing: {entry.editable_path}")

    return RuntimeFacts(
        python=platform_module.python_version(),
        executable=sys.executable,
        implementation=platform_module.python_implementation(),
        platform=platform_module.system(),
        release=platform_module.release(),
        machine=platform_module.machine(),
        device=device,
        cuda_available=cuda_available,
        cuda_version=cuda_version,
        driver_cuda=driver_cuda,
        torch_version=torch_version,
        gpu_name=gpu_name,
        gpu_total_mib=gpu_total_mib,
        gpu_free_mib=gpu_free_mib,
        compute_capability=capability,
        multi_processor_count=sm_count,
        usd=usd,
        app_root=app_root,
        app_running=app_running_flag,
        distributions=distributions,
        deep=deep,
        notes=tuple(notes),
        cuda_bindings_version=cuda_bindings_version,
        usd_exchange_in_runtime=usd_exchange_in_runtime,
    )
