"""Reading the machine: one pin, one feature, one version, one driver.

The helpers :func:`deps.facts.probe` calls — importing a declared module through the compatibility bridge, resolving
a feature and saying why it did not, reading a version off metadata or off a module, and the CUDA line out of the
driver's own output. They are apart from the probe because they are the *how*: each answers a single question and
reports an absence rather than raising, which is what lets a probe of a bare machine succeed.
"""

from __future__ import annotations

import importlib
import importlib.metadata as metadata
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import sensetwin.sim.stack_compat as _compat
from sensetwin.sim.install.facts_identity import (
    _app_version,
    _distribution_identity,
    _read_module_version,
)
from sensetwin.sim.install.facts_model import Distribution
from sensetwin.sim.install.pins import Feature, Pin, editable_path


def _import_stack(module: str) -> Any:
    """Imports one module of the declared stack, with the compatibility bridge applied first.

    Every import this module makes of a declared package at the ``deep`` level goes through here, and the exception is
    named where it is: :func:`_read_module_version` runs at the shallow level, where importing no stack module at all
    is the measured claim. It is not a convenience otherwise: :mod:`deps._compat` sets the names the declared Newton
    renamed back onto the module that used to provide them, and the vendored checkout binds those names at *its* module
    scope. Applying the bridge after the first ``isaaclab*`` import of the process is therefore too late, and this is
    the last moment at which it is not.

    Args:
        module: Dotted module name to import.

    Returns:
        The imported module.
    """
    _compat.apply()
    return importlib.import_module(module)


def feature_target(feature: Feature) -> str:
    """Returns a feature as one printable target, e.g. ``"warp.spatial_vectorf"``.

    Args:
        feature: The feature.

    Returns:
        ``"<module>"`` when the import is the whole of it, else ``"<module>.<attribute>"``.
    """
    return feature.module if not feature.attribute else f"{feature.module}.{feature.attribute}"


def resolve_feature(feature: Feature) -> str | None:
    """Resolves one feature's module and attribute path.

    Args:
        feature: The feature to resolve.

    Returns:
        ``None`` when it resolves, else the reason it did not — the exception type and message, which is what a reader
        needs to tell a missing package from a moved symbol.
    """
    try:
        target: Any = _import_stack(feature.module)
    except Exception as exc:  # noqa: BLE001 - any failure is the answer, and the message is the point
        return f"{type(exc).__name__}: {exc}"
    if not feature.attribute:
        return None
    for part in feature.attribute.split("."):
        if not hasattr(target, part):
            return f"no attribute {part!r} on {getattr(target, '__name__', type(target).__name__)}"
        target = getattr(target, part)
    return None


def _first_import_error(pin: Pin) -> str:
    """Returns the first failed declared import, or empty."""
    for name in pin.imports:
        try:
            _import_stack(name)
        except Exception as exc:  # noqa: BLE001 - any failure is the answer
            return f"{name}: {type(exc).__name__}: {exc}"
    return ""


def _deep_state(pin: Pin, deep: bool) -> tuple[str, dict[str, str | None]]:
    """Returns import failures and resolved features from the deep probe."""
    if not deep:
        return "", {}
    resolved = {
        feature_target(feature): resolve_feature(feature)
        for feature in pin.features
    }
    return _first_import_error(pin), resolved


def _usd_exchange_conflict() -> str:
    """Returns the conflict sentence when usd-exchange owns pxr here."""
    try:
        metadata.version("usd-exchange")
    except metadata.PackageNotFoundError:
        return ""
    return (
        "usd-exchange also owns pxr in the simulation environment; "
        "run python tools/deps.py to move conversion into its own environment"
    )


def _usd_runtime_error(version: str | None) -> str:
    """Returns a USD runtime mismatch or verification failure."""
    try:
        actual = _import_stack("pxr.Usd").GetVersion()
        actual_version = ".".join(str(part) for part in actual[1:])
        from packaging.version import Version
        if Version(actual_version) != Version(version or ""):
            return (
                f"pxr runtime {actual_version} does not match usd-core "
                f"metadata {version}"
            )
    except Exception as exc:
        return (
            "cannot verify USD runtime version: "
            f"{type(exc).__name__}: {exc}"
        )
    return ""


def _deep_usd_error(
    deep: bool,
    installed: bool,
    version: str | None,
    import_error: str,
) -> str:
    """Returns a deep USD error, or the existing import error."""
    if not deep:
        return import_error
    if import_error:
        return import_error
    runtime_error = _installed_usd_runtime_error(installed, version)
    return runtime_error or import_error


def _installed_usd_runtime_error(
    installed: bool,
    version: str | None,
) -> str:
    """Returns a runtime error only for an installed USD provider."""
    return _usd_runtime_error(version) if installed else ""


def _usd_import_error(
    pin: Pin,
    installed: bool,
    version: str | None,
    deep: bool,
    import_error: str,
) -> str:
    """Returns the USD-specific import error, or the existing one."""
    if pin.dist != "usd-core":
        return import_error
    conflict = _usd_exchange_conflict()
    return conflict or _deep_usd_error(
        deep,
        installed,
        version,
        import_error,
    )


def _editable_state(pin: Pin) -> tuple[str | None, bool]:
    """Returns the editable checkout path and whether it is present."""
    if not pin.editable:
        return None, True
    path = str(editable_path(pin))
    return path, Path(path).is_dir()


def _distribution(pin: Pin, *, deep: bool) -> Distribution:
    """Probes one pin: metadata, then imports, then features."""
    installed, version, version_source = _distribution_identity(pin)
    import_error, resolved = _deep_state(pin, deep)
    import_error = _usd_import_error(
        pin,
        installed,
        version,
        deep,
        import_error,
    )
    path, editable_present = _editable_state(pin)

    return Distribution(
        dist=pin.dist,
        tier=pin.tier,
        installed=installed,
        version=version,
        version_source=version_source,
        importable=not import_error,
        import_error=import_error,
        features=resolved,
        editable_path=path,
        editable_present=editable_present,
    )


#: The driver's own banner carries the CUDA version — ``| NVIDIA-SMI 596.49  Driver Version: 596.49  CUDA Version: 13.2
#: |`` — and no ``--query-gpu`` field reports it, because it is a property of the driver rather than of a device. So it
#: is read from the text.
#:
#: **The wording is the driver's, and it has changed once.** Driver 616.92 writes ``CUDA UMD Version: 13.4`` in its
#: banner and ``CUDA Version     : 13.4`` — a space before the colon — in its ``-q`` output, so a pattern that required
#: the colon to touch the word matched neither. Measured on this box: the old pattern reported no line at all, and the
#: silence is not neutral — :func:`deps.pins.pin_index` falls back to the declaration's *floor* line, so the machine
#: installs the oldest wheel set it supports while looking like it chose.
_CUDA_VERSION_RE = re.compile(r"CUDA(?: UMD)? Version\s*:\s*([0-9]+(?:\.[0-9]+)?)")


def _cuda_version_in(text: str) -> str:
    """Returns the CUDA version a driver's own output states, or empty when it states none.

    Args:
        text: The output of ``nvidia-smi``, in any of the spellings its versions use.

    Returns:
        The version, e.g. ``"13.4"``, or empty.
    """
    match = _CUDA_VERSION_RE.search(text or "")
    return match.group(1) if match else ""

#: How long ``nvidia-smi`` may take [s]. A local query against a loaded driver is fast, and one that hangs must not hang
#: a probe.
_NVIDIA_SMI_TIMEOUT_S: float = 15.0


def _driver_cuda() -> str:
    """Returns the CUDA version the machine's NVIDIA driver supports, or empty when nothing can name one.

    Returns:
        The version ``nvidia-smi`` reports, e.g. ``"13.2"``, or empty.

    Asked of the *driver* rather than of ``torch``, and deliberately: this is the fact that names which ``torch`` wheel
    set an install should pull, so it has to be answerable on a box where ``torch`` is the thing still missing. The
    driver is the right authority for it in any case — whether a ``+cu132`` wheel loads is a question about the driver,
    not about the name on the card.

    Nothing here raises: a machine with no ``nvidia-smi`` has no NVIDIA driver to report, which is an empty answer
    rather than a failure, and the same is true of a driver that will not answer.

    The banner is asked first and ``-q`` only when the banner said nothing, because the banner is one line for a whole
    driver and a report is a page of them. Both spellings are read (:data:`_CUDA_VERSION_RE`), which is what a driver
    whose wording changes between releases makes necessary rather than tidy.
    """
    executable = shutil.which("nvidia-smi")
    if not executable:
        return ""
    try:
        completed = subprocess.run(
            [executable], capture_output=True, text=True, timeout=_NVIDIA_SMI_TIMEOUT_S, check=False
        )
    except Exception:  # noqa: BLE001 - a driver that will not answer is an absence, not a crash
        return ""
    found = _cuda_version_in(completed.stdout or "")
    if found:
        return found
    try:
        reported = subprocess.run(
            [executable, "-q"], capture_output=True, text=True, timeout=_NVIDIA_SMI_TIMEOUT_S, check=False
        )
    except Exception:  # noqa: BLE001 - the second spelling is a second chance, not a new failure
        return ""
    return _cuda_version_in(reported.stdout or "")
