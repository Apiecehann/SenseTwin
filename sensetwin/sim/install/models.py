"""Model files — a URDF or an MJCF becomes USD here, and no app is involved.

A model file is a **source** format: this stack simulates and renders USD, so a ``.urdf`` or an MJCF ``.xml`` has to be
converted before a scene can spawn it. Two libraries do that conversion in a separate interpreter (the Exchange SDK is native):

* ``urdf-usd-converter`` — ``Converter().convert(urdf, output_dir) -> Sdf.AssetPath``;
* ``mujoco-usd-converter`` — the same call for an MJCF.

What they are **not** is IsaacLab's ``UrdfFileCfg`` / ``MjcfFileCfg``: those spawners reach the identical conversion
through the ``isaacsim.asset.importer.urdf`` / ``.mjcf`` **extensions**, enabled at spawn time through
``omni.kit.app``, so they need an app to boot — and this framework deliberately has none (docs/01-dependencies §2). The two
libraries are the Kit-free half of that same pipeline, which is what makes a URDF loadable here at all.

**What comes out.** A root layer ``<stem>.usda`` referencing ``Payload/{Contents,Geometry,Materials,Physics}.usda``:
the root link carries ``PhysicsArticulationRootAPI``, every link one ``PhysicsRigidBodyAPI``, every joint a
``PhysicsRevoluteJoint`` (or ``PhysicsFixedJoint``) named after the source, and a texture the source named is *copied*
next to the payload and referenced through ``UsdUVTexture`` with ``primvars:st`` UVs. So the result is an ordinary
spawnable asset — ``UsdFileCfg``, ``ArticulationCfg``, ``RigidObjectCfg`` all read it like any cached USD, and
Newton's own importer reads the same material and UVs it reads from any other layer.

**One suffix rule, because a URDF is XML too.** ``.urdf`` is a URDF; ``.xml`` and ``.mjcf`` are MJCF. The extension is
the only thing that tells the two XML formats apart, so an unknown one is refused by name rather than guessed at.

**The deliberate limit.** Only the source file is identified by content (see :mod:`assets.models` for the cache): a
mesh or texture the URDF/MJCF *references* is read by the converter at conversion time, so editing one of those in
place does not re-convert anything. Upstream's converter carries the same caution; here the fix is to convert again.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

__all__ = [
    "MODEL_FORMATS",
    "MODEL_SUFFIXES",
    "ModelConversionError",
    "ModelFormatError",
    "convert_model",
    "converter_for",
    "model_format",
]

MODEL_SUFFIXES: Mapping[str, str] = {".urdf": "urdf", ".xml": "mjcf", ".mjcf": "mjcf"}
"""File suffix to model format, the whole of the format rule [-].

``.xml`` means MJCF and not URDF: MuJoCo's own convention is an unqualified ``.xml``, and a URDF that ships as ``.xml``
is rare enough that refusing to guess is better than guessing wrong on the common case.
"""

MODEL_FORMATS: tuple[str, ...] = ("urdf", "mjcf")
"""The model formats this framework converts, in the order the documentation lists them."""

_CONVERTERS: Mapping[str, str] = {"urdf": "urdf_usd_converter", "mjcf": "mujoco_usd_converter"}
"""Model format to the distribution that converts it. Both are declared pins (``deps/pins.py``)."""


class ModelFormatError(ValueError):
    """Raised when a path names no model format this framework converts."""


class ModelConversionError(RuntimeError):
    """Raised when a model file could not be turned into USD: it is absent, the converter is missing, or it failed."""


def model_format(source: str | os.PathLike[str]) -> str:
    """Returns the model format a path names.

    Args:
        source: Path to a model file.

    Returns:
        ``"urdf"`` or ``"mjcf"``.

    Raises:
        ModelFormatError: If the suffix names no format, with the ones that exist.
    """
    suffix = Path(source).suffix.lower()
    try:
        return MODEL_SUFFIXES[suffix]
    except KeyError:
        known = ", ".join(f"{known_suffix} = {fmt}" for known_suffix, fmt in sorted(MODEL_SUFFIXES.items()))
        raise ModelFormatError(
            f"{Path(source).name!r} names no model format this framework converts ({suffix or 'no suffix'}); "
            f"the suffixes are {known}"
        ) from None


def converter_for(fmt: str) -> Any:
    """Returns the ``Converter`` class of the distribution that converts *fmt*.

    Resolved on call rather than at import: this module is imported by :mod:`assets`, and a machine that loads no model
    files should not pay for two USD libraries.

    Args:
        fmt: One of :data:`MODEL_FORMATS`.

    Returns:
        The converter class, which is called as ``Converter(comment=...).convert(source, output_dir)``.

    Raises:
        ModelFormatError: If *fmt* is not a format this framework converts.
        ModelConversionError: If the distribution is not importable, with the command that would install it.
    """
    try:
        distribution = _CONVERTERS[fmt]
    except KeyError:
        raise ModelFormatError(f"{fmt!r} is not a model format; the ones that exist are {MODEL_FORMATS}") from None
    from sensetwin.sim.install.converter_env import (
        converted_path,
        probe_environment,
    )
    from sensetwin.sim.install.pins import declared_pins
    pin = next(pin for pin in declared_pins() if pin.dist.replace("-", "_") == distribution)
    found = probe_environment((pin,), deep=True)[pin.dist]
    if not found["installed"] or not found["importable"] or any(found["features"].values()):
        raise ModelConversionError(
            f"{fmt} conversion is unavailable in its worker: {found['import_error'] or 'missing package'}; "
            "run uv run python tools/deps.py"
        )

    class Converter:
        """Proxy with the converter's public constructor and convert interface."""

        def __init__(self, *, comment: str = "") -> None:
            self.comment = comment

        def convert(self, source: str, output_dir: str) -> Any:
            try:
                from pxr import Sdf
                return Sdf.AssetPath(converted_path(fmt, source, output_dir, self.comment))
            except Exception as exc:
                raise ModelConversionError(str(exc)) from exc

    return Converter



def convert_model(source: str | os.PathLike[str], output_dir: str | os.PathLike[str], *, comment: str = "") -> str:
    """Converts one model file into a USD directory and returns the root layer's path.

    Args:
        source: Path to a ``.urdf``, ``.xml`` or ``.mjcf`` file.
        output_dir: Directory the converted layers are written into; created if it is not there.
        comment: Comment stamped into the generated stage, for a human reading the cache later.

    Returns:
        Absolute path of the converted root layer.

    Raises:
        ModelFormatError: If the suffix names no format.
        ModelConversionError: If the source is absent, the converter is missing, or the conversion fails.
    """
    path = _source_file(source)
    fmt = model_format(path)
    output = _conversion_output(output_dir)
    converter = converter_for(fmt)
    return _convert_source(path, output, converter, fmt, comment)


def _source_file(source: str | os.PathLike[str]) -> Path:
    path = Path(source)
    if not path.is_file():
        raise ModelConversionError(
            f"no model file at {path}; nothing to convert"
        )
    return path


def _conversion_output(output_dir: str | os.PathLike[str]) -> Path:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    return output


def _convert_source(
    path: Path,
    output: Path,
    converter: Any,
    fmt: str,
    comment: str,
) -> str:
    try:
        result = converter(comment=comment).convert(str(path), str(output))
    except Exception as exc:
        raise ModelConversionError(
            f"{path} did not convert as {fmt} "
            f"({type(exc).__name__}: {exc})"
        ) from exc
    authored = getattr(result, "authoredPath", None) or str(result)
    usd = os.path.abspath(str(authored))
    if not os.path.isfile(usd):
        raise ModelConversionError(
            f"{path} converted as {fmt} but the root layer it "
            f"reported is not there: {usd}"
        )
    return usd
