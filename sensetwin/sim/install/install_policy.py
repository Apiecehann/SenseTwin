"""Machine-dependent installation choices shared by the probe, plan and checks."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

from sensetwin.sim.install.pin_base import Pin
from sensetwin.sim.install.pin_cuda import _cuda_pair, cuda_floor_met, torch_cuda_line

if TYPE_CHECKING:
    from sensetwin.sim.install.facts_model import Distribution, RuntimeFacts


def cuda_family(driver_cuda: str | None) -> int:
    """Use the same CUDA major for PyTorch and cuRobo's compiler dependencies."""
    return int(torch_cuda_line(driver_cuda)[2:-1])


def machine_pin(pin: Pin, driver_cuda: str | None) -> Pin:
    """Project CUDA-specific requirements onto the driver's selected wheel family."""
    family = cuda_family(driver_cuda)
    if pin.dist == "cuda-core":
        return replace(pin, extras=(f"cu{family}",))
    if pin.dist == "nvidia-cuda-runtime":
        return replace(
            pin,
            dist="nvidia-cuda-runtime-cu12" if family == 12 else pin.dist,
            specifier=f">={family},<{family + 1}",
        )
    return pin


def _is_cpu_torch(version: str | None) -> bool:
    """Returns whether torch's local version names a CPU-only build."""
    local = (version or "").partition("+")[2].lower()
    return local == "cpu" or local.startswith("cpu.")


def _below_cuda_floor(facts: RuntimeFacts) -> str:
    """Returns a repair reason when torch targets an unsupported CUDA line."""
    if cuda_floor_met(facts.cuda_version):
        return ""
    return f"torch CUDA {facts.cuda_version} is below the supported CUDA floor"


def _above_driver(facts: RuntimeFacts) -> str:
    """Returns a repair reason when torch's CUDA line cannot initialize."""
    runtime = _cuda_pair(facts.cuda_version)
    driver = _cuda_pair(facts.driver_cuda)
    if runtime is None or driver is None:
        return ""
    if runtime <= driver or facts.cuda_available:
        return ""
    return (
        f"torch CUDA {facts.cuda_version} exceeds driver CUDA "
        f"{facts.driver_cuda} and cannot initialize"
    )


def _cuda_runtime_repair_reason(facts: RuntimeFacts) -> str:
    """Returns a repair reason for a CUDA wheel that cannot run here."""
    runtime = _cuda_pair(facts.cuda_version)
    if runtime is None:
        return ""
    reason = _below_cuda_floor(facts)
    return reason or _above_driver(facts)


def _cuda_torch_repair_reason(facts: RuntimeFacts) -> str:
    """Returns a repair reason from a deep probe of the torch build."""
    if facts.torch_without_cuda:
        return "installed torch has no CUDA runtime on a machine with an NVIDIA driver"
    return _cuda_runtime_repair_reason(facts)


def _installed_torch(facts: RuntimeFacts) -> Distribution | None:
    """Returns torch's installation facts, or ``None`` when it is absent."""
    entry = facts.distributions.get("torch")
    if entry is None:
        return None
    return entry if entry.installed else None


def _cpu_torch_repair_reason(entry: Distribution) -> str:
    """Returns the CPU-wheel repair reason, or empty for a CUDA build."""
    if _is_cpu_torch(entry.version):
        return "installed torch is a CPU-only wheel; CUDA PyTorch is required"
    return ""


def _deep_torch_repair_reason(facts: RuntimeFacts) -> str:
    """Returns a build problem that requires the deep probe."""
    return _cuda_torch_repair_reason(facts) if facts.deep else ""


def torch_repair_reason(facts: RuntimeFacts) -> str:
    """Describe a known wrong build, without treating every GPU error as a reinstall."""
    entry = _installed_torch(facts)
    if entry is None:
        return ""
    cpu_reason = _cpu_torch_repair_reason(entry)
    return cpu_reason or _deep_torch_repair_reason(facts)


def source_root(pin: Pin) -> str:
    """Return the repository root, rather than an IsaacLab package subdirectory."""
    return "thrid-party/IsaacLab" if pin.editable.startswith("thrid-party/IsaacLab/") else pin.editable


def source_remedy(pin: Pin) -> str:
    """Refer to the source prerequisites without choosing an unreviewed upstream tip."""
    return f"run uv run python tools/deps.py --renderers none to acquire the declared source at {source_root(pin)}; see README.md (Source dependencies)"


def source_blockers(pins: Sequence[Pin]) -> tuple[str, ...]:
    """Find incomplete source checkouts before an install changes any packages.

    Package directories need build metadata, not merely an empty directory. One
    message covers the IsaacLab monorepo rather than suggesting a clone per package.
    """
    from sensetwin.sim.install.pin_base import REPO_ROOT

    missing: dict[str, list[str]] = {}
    for pin in pins:
        if not pin.editable:
            continue
        path = REPO_ROOT / pin.editable
        if any((path / name).is_file() for name in ("pyproject.toml", "setup.py")):
            continue
        root = source_root(pin)
        missing.setdefault(root, []).append(Path(pin.editable).name)
    return tuple(
        f"{root}: missing source/build metadata for {', '.join(names)}. "
        "Source acquisition did not provide the required package; see README.md (Source dependencies)."
        for root, names in missing.items()
    )

def cuda_binding_mismatch(facts: RuntimeFacts) -> str:
    """Check the family behind cuda-core's requested extra, which metadata omits."""
    entry = facts.distributions.get("cuda-core")
    if entry is None or not entry.installed:
        return ""
    try:
        actual = int(facts.cuda_bindings_version.split(".", 1)[0])
    except ValueError:
        actual = None
    wanted = cuda_family(facts.driver_cuda)
    if actual == wanted:
        return ""
    return (f"cuda-core requires the cu{wanted} extra for the selected backend; "
            f"cuda-bindings {facts.cuda_bindings_version or 'is missing'} does not match")
