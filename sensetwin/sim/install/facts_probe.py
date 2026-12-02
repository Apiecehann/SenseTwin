"""Reading the machine: one pin, one feature, one version, one driver.

The helpers :func:`deps.facts.probe` calls — importing a declared module through the compatibility bridge, resolving
a feature and saying why it did not, reading a version off metadata or off a module, and the CUDA line out of the
driver's own output. They are apart from the probe because they are the *how*: each answers a single question and
reports an absence rather than raising, which is what lets a probe of a bare machine succeed.
"""

from __future__ import annotations

import importlib
import importlib.metadata as metadata
import platform as platform_module
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import sensetwin.sim.backends._compat as _compat
from sensetwin.sim.install.facts_model import Distribution
from sensetwin.sim.install.pins import PYTHON, Feature, Pin, editable_path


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


def _read_module_version(imports: tuple[str, ...]) -> str | None:
    """Returns the ``__version__`` of the first import name that has one.

    Used for a pin with no distribution metadata, where the module is the only place a version could live — which
    means this is the one import a *shallow* probe makes, and it exists because the alternative is reporting a package
    that is present as absent.

    It imports **without** :func:`_import_stack`, and that is the point of it being separate: the bridge that helper
    applies imports ``newton``, and a shallow probe is documented and measured to import no stack module at all
    (``tests/deps/test_facts.py``). The pins that reach here are the ones whose metadata cannot answer — today only
    ``curobo``, whose own module reaches nothing in the stack.
    """
    for name in imports:
        try:
            module = importlib.import_module(name)
        except Exception:  # noqa: BLE001 - a package that will not import has no version to report
            continue
        version = getattr(module, "__version__", None)
        if version is not None:
            return str(version)
    return None


def _app_version(pin: Pin) -> str | None:
    """Returns the version of an application pin's runtime, from the standalone release or from distribution metadata.

    Two routes, one answer. The pin declares an *application*, and an application on a machine is either a standalone
    release located by the variable the pin names or — where the app's own wheel set can be installed beside this stack
    at all, which for this one it cannot — a distribution. The release is asked first because it is the route the
    declaration is written for.

    The release's ``VERSION`` is read **verbatim** and deliberately not normalized: it is the app's own statement about
    itself (``6.1.0-rc.26+release.49347.2d230af4.gl`` on the box this was written on), and what to make of it against
    the declared range is :func:`deps.checks._version_verdict`'s question rather than this one's.

    Args:
        pin: The pin, whose ``app`` names the variable.

    Returns:
        The version, or ``None`` when neither route answers.
    """
    from sensetwin.sim.install.app import app_host

    host = app_host()
    if host is not None:
        return host.version
    try:
        return metadata.version(pin.dist)
    except metadata.PackageNotFoundError:
        return None
    except Exception:  # noqa: BLE001 - malformed metadata is "installed, version unknown", not "absent"
        return None


def _distribution(pin: Pin, *, deep: bool) -> Distribution:
    """Probes one pin: metadata, then imports, then features.

    Args:
        pin: The pin to probe.
        deep: Whether to resolve features.

    Returns:
        What was found.
    """
    import_error = ""
    installed = True
    version: str | None = None
    version_source = pin.checked_version

    if pin.dist == PYTHON:
        version = platform_module.python_version()
    elif pin.app:
        # An application is not proved by importing it: the release's own interpreter is the only place the package
        # imports from, and importing it here would find a namespace directory in this environment's `site-packages`
        # at best (which is why this pin declares no import names — `deps.pins.Pin.app`).
        version = _app_version(pin)
        installed = version is not None
    elif pin.metadata_required:
        try:
            version = metadata.version(pin.dist)
        except metadata.PackageNotFoundError:
            installed = False
        except Exception:  # noqa: BLE001 - malformed metadata is "installed, version unknown", not "absent"
            version = None
    else:
        version = _read_module_version(pin.imports) if pin.imports else None
        installed = version is not None

    if deep:
        for name in pin.imports:
            try:
                _import_stack(name)
            except Exception as exc:  # noqa: BLE001 - any failure is the answer
                import_error = f"{name}: {type(exc).__name__}: {exc}"
                break
        resolved = {
            feature_target(feature): resolve_feature(feature) for feature in pin.features
        }
    else:
        resolved = {}

    if pin.dist == "usd-core":
        try:
            metadata.version("usd-exchange")
        except metadata.PackageNotFoundError:
            pass
        else:
            import_error = (
                "usd-exchange also owns pxr in the simulation environment; "
                "run python tools/deps.py to move conversion into its own environment"
            )
        if deep and not import_error and installed:
            try:
                actual = _import_stack("pxr.Usd").GetVersion()
                actual_version = ".".join(str(part) for part in actual[1:])
                from packaging.version import Version
                if Version(actual_version) != Version(version or ""):
                    import_error = f"pxr runtime {actual_version} does not match usd-core metadata {version}"
            except Exception as exc:
                import_error = f"cannot verify USD runtime version: {type(exc).__name__}: {exc}"

    path = str(editable_path(pin)) if pin.editable else None
    editable_present = True
    if path is not None:
        editable_present = Path(path).is_dir()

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
