"""Read a declared pin's installed identity without probing features."""

from __future__ import annotations

import importlib
import importlib.metadata as metadata
import platform as platform_module

from sensetwin.sim.install.pins import PYTHON, Pin
from sensetwin.sim.install.torch_build import torch_build_version


def _read_module_version(imports: tuple[str, ...]) -> str | None:
    """Returns the ``__version__`` of the first import name that has one.

    Used for a pin with no distribution metadata, where the module is the
    only place a version could live. This is the one import a shallow probe
    makes, and it deliberately avoids the compatibility bridge.
    """
    for name in imports:
        try:
            module = importlib.import_module(name)
        except Exception:  # noqa: BLE001 - import failure means no version
            continue
        version = getattr(module, "__version__", None)
        if version is not None:
            return str(version)
    return None


def _app_version(pin: Pin) -> str | None:
    """Returns an application version from its release or metadata."""
    from sensetwin.sim.install.app import app_host

    host = app_host()
    if host is not None:
        return host.version
    try:
        return metadata.version(pin.dist)
    except metadata.PackageNotFoundError:
        return None
    except Exception:  # noqa: BLE001 - malformed metadata is version unknown
        return None


def _metadata_identity(pin: Pin) -> tuple[bool, str | None]:
    """Returns installed state and version from distribution metadata."""
    try:
        version = metadata.version(pin.dist)
    except metadata.PackageNotFoundError:
        return False, None
    except Exception:  # noqa: BLE001 - malformed metadata is present but unknown
        return True, None
    if pin.dist == "torch":
        return True, torch_build_version(version)
    return True, version


def _distribution_identity(
    pin: Pin,
) -> tuple[bool, str | None, str]:
    """Returns whether the pin is installed and the version it reports."""
    if pin.dist == PYTHON:
        return True, platform_module.python_version(), pin.checked_version
    if pin.app:
        version = _app_version(pin)
        return version is not None, version, pin.checked_version
    if pin.metadata_required:
        installed, version = _metadata_identity(pin)
        return installed, version, pin.checked_version
    version = _read_module_version(pin.imports)
    return version is not None, version, pin.checked_version
