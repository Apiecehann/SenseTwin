"""The two metadata readers the split pin tests share: the roots a machine installs from, and a
distribution's own ``Requires-Dist``.

A module beside the tests rather than a ``conftest.py`` fixture, because both are a plain value and a plain
function rather than setup; ``tests/hardware/_gel_scene.py`` is the same shape. Both are moved verbatim from
``tests/deps/test_pins.py``.
"""

from __future__ import annotations


#: The requirements a machine that has nothing has to be given, in declaration order.
_ROOTS = (
    "torch",
    "newton-usd-schemas",
    "isaaclab",
    "isaaclab_newton",
    "isaaclab_physx",
    "isaaclab_contrib",
    "isaaclab_ov",
    "isaacsim",
    "isaaclab_experimental",
    "isaaclab_assets",
    "isaaclab_tasks",
    "isaaclab_visualizers",
    "diffusers",
    "urdf-usd-converter",
    "mujoco-usd-converter",
    "h5py",
    "zarr",
    "timm",
    "imageio-ffmpeg",
    "nvidia-curobo",
    "cuda-core",
    "nvidia-cuda-runtime",
    "pytest-xdist",
    "pytest-timeout",
    "tensorboard",
)


def _requires(dist: str) -> list[str]:
    """Returns an installed distribution's ``Requires-Dist``, or nothing when it is not installed."""
    import importlib.metadata as metadata

    from packaging.utils import canonicalize_name
    from deps.converter_env import environment_root
    from deps.pins import declared_pins

    wanted = canonicalize_name(dist)
    isolated = any(canonicalize_name(pin.dist) == wanted and pin.environment for pin in declared_pins())
    if not isolated:
        try:
            return list(metadata.requires(dist) or [])
        except metadata.PackageNotFoundError:
            pass
    root = environment_root()
    locations = [root / "Lib/site-packages", *root.glob("lib/python*/site-packages")]
    for item in metadata.distributions(path=[str(path) for path in locations]):
        if canonicalize_name(item.metadata["Name"]) == wanted:
            return list(item.requires or [])
    return []
