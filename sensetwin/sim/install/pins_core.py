"""The first section of the declaration: the interpreter and the numeric interchange types.

Split out of :mod:`deps.pins`, which concatenates this tuple with the three beside it into the one table
:func:`deps.pins.declared_pins` returns, in the order the sections are read: what the numbers are built on first.
"""

from __future__ import annotations

from sensetwin.sim.install.pin_base import PYTHON, STACK, Feature, Pin, Tier, _f
from sensetwin.sim.install.pin_cuda import TORCH_INDEX

_CORE_PINS: tuple[Pin, ...] = (
    # ------------------------------------------------------------------------------------------------------------
    # Core — the numeric interchange types, and the interpreter everything is built against.
    # ------------------------------------------------------------------------------------------------------------
    Pin(
        dist=PYTHON,
        imports=("sys",),
        specifier=">=3.12,<3.14",
        source=STACK,
        why=(
            "isaaclab's own `python_requires` is >=3.12, and usd-core ships no wheel past 3.13 — so the floor is the "
            "stack's and the ceiling is USD's"
        ),
        tier=Tier.CORE,
        features=(Feature("sys", "version_info", "the interpreter the whole stack is imported by"),),
    ),
    Pin(
        dist="torch",
        imports=("torch",),
        specifier=">=2.10",
        source=STACK,
        why=(
            "isaaclab declares torch>=2.10, so the version is the stack's — but the *wheel set* is ours to name: PyPI "
            "resolves to a default wheel that sees no CUDA device at all, and a carrier cannot pass a wheel index "
            "down, which is why this pin is a root although something else declares it. The index declared here is the "
            "floor CUDA line, because a declaration reads the same on every machine; which line is installed is the "
            "driver's answer"
        ),
        tier=Tier.CORE,
        features=(
            _f("torch", "inference_mode", "every evaluation loop runs under it"),
            _f("torch", "optim.AdamW", "the training loop's optimiser"),
            _f("torch", "Generator", "a seeded permutation, so a split is reproducible"),
            _f("torch", "linalg.norm", "contact force magnitude, gradient norm"),
            _f("torch", "nn.functional.mse_loss", "the action loss"),
            _f("torch", "load", "the checkpoint reader, with weights_only"),
            _f("torch.cuda", "is_available", "the device probe every run makes"),
            _f("torch.cuda", "get_device_properties", "VRAM and compute capability"),
        ),
        index=TORCH_INDEX,
    ),
    Pin(
        dist="numpy",
        imports=("numpy",),
        specifier=">=2",
        source=STACK,
        why="isaaclab declares numpy>=2; every array that crosses a module boundary is one",
        carried="isaaclab",
        tier=Tier.CORE,
        features=(
            _f("numpy", "random.default_rng", "the seeded generator the reset samplers use"),
            _f("numpy", "asarray", "the interchange constructor"),
            _f("numpy", "float32", "the dtype on the wire"),
        ),
    ),
    Pin(
        dist="scipy",
        imports=("scipy",),
        specifier=">=1.11.0",
        source=STACK,
        why=(
            "newton[importers] declares scipy>=1.11.0, and Newton's convex-hull collision meshes import it at call "
            "time: without it every mesh silently degrades to its bounding box (docs/03-assets.md section 4). That "
            "extra is one this framework deliberately does not install, so the *floor* here is Newton's and the "
            "*carriage* is cuRobo's: nvidia-curobo requires scipy>=1.7.0 outright, and its version is weaker"
        ),
        carried="nvidia-curobo",
        tier=Tier.CORE,
        features=(
            _f("scipy.spatial", "ConvexHull", "the hull Newton builds a collision mesh from"),
            _f("scipy.spatial", "QhullError", "the degenerate-hull path Newton catches"),
        ),
    ),
)
