"""This repository's own pad formats, read and written: the fabricated body and the lattice's own numbers.

Two formats and one entry point (:func:`read_pad`), because a caller states a pad's name and not which of the two
it is; both writers state one JSON key per line, so an asset diffs and a re-read of either form is the same rig.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from sensetwin.sensors.tactile.pad_constants import PAD_ASSET_DIR, PAD_FORMAT, PAD_LATTICE_FORMAT
from sensetwin.sensors.tactile.pad_lattice import LatticeSpec, lattice_pad
from sensetwin.sensors.tactile.pad_mesh import PadFabrication, PadMesh, PadRig


def write_lattice(spec: "LatticeSpec", path: str | Path, *, name: str, source: str = "") -> Path:
    """Writes a lattice pad asset [-] — the spec's own numbers, and no mesh.

    The second writer of the same shape :func:`write_pad` writes: one key per line, an array inline, so the file diffs
    against the one this repository tracks and a re-read of either is the same rig. What it does *not* write is the body,
    which is the point of the format: a pad at 14 x 14 x 2 cells is 675 particles, and a file that spelled them out
    would be megabytes of text restating eight numbers.

    Args:
        spec: The pad's numbers.
        path: Where to write the asset.
        name: The pad's own name, which is also the file stem.
        source: Where the asset came from [-], for a reader.

    Returns:
        The path written.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stated: dict[str, Any] = {
        "format": PAD_LATTICE_FORMAT,
        "name": name,
        "source": source,
        **spec.stated(),
    }
    text = ["{"]
    for key, value in stated.items():
        text.append(f" {json.dumps(key)}: {_compact(value)},")
    text[-1] = text[-1].rstrip(",")
    text.append("}")
    path.write_text("\n".join(text) + "\n", encoding="utf-8", newline="\n")
    return path


def pad_asset_path(name: str) -> Path:
    """Returns the tracked asset file a pad's name stands for [-].

    Args:
        name: The pad's name, which is the file's stem.

    Returns:
        The path, which is not checked for existence: a caller that needs the file reads it and gets the reader's
        message rather than one about a path.
    """
    return PAD_ASSET_DIR / f"{name}.json"


def read_pad(path: str | Path) -> PadRig:
    """Reads a pad asset in this repository's own formats [-].

    Two formats and one entry point: ``osl-pad/1`` is a fabricated body and ``osl-pad-lattice/1`` is a lattice's own
    numbers (:data:`PAD_LATTICE_FORMAT`), which :func:`lattice_pad` builds. A caller states a pad's name either way, so
    a sheet, a tool and a test do not have to know which of the two a name is.

    Args:
        path: The asset file, or a name a caller has already resolved.

    Returns:
        The rig, validated by :class:`PadRig` like any other — so a file whose masks are the wrong length, or whose
        markers name a vertex the mesh does not have, is refused rather than half-read.

    Raises:
        ValueError: If the file is not one of these formats, or does not hold the sets a pad is.
    """
    path = Path(path)
    if not path.is_file() and not path.suffix:
        path = pad_asset_path(str(path))
    stated = json.loads(path.read_text(encoding="utf-8"))
    if stated.get("format") == PAD_LATTICE_FORMAT:
        try:
            spec = LatticeSpec.from_stated(stated)
        except (KeyError, TypeError) as incomplete:
            raise ValueError(f"{path} is a lattice pad and does not state {incomplete}") from incomplete
        return lattice_pad(
            name=str(stated.get("name") or path.stem),
            spec=spec,
            source=str(stated.get("source") or ""),
        )
    if stated.get("format") != PAD_FORMAT:
        raise ValueError(
            f"{path} states the pad format {stated.get('format')!r}, and this reader is {PAD_FORMAT!r} or "
            f"{PAD_LATTICE_FORMAT!r}; the coat is computed from the tets and a mask, so a format that stored its own "
            f"triangles would load as a different rig"
        )
    missing = [
        key
        for key in ("vertices", "tets", "stick_mask", "coat_mask", "marker_faces", "marker_barycentric")
        if key not in stated
    ]
    if missing:
        raise ValueError(f"{path} is a pad asset and does not state {', '.join(missing)}")
    rig = PadRig(
        name=str(stated.get("name") or path.stem),
        source=str(stated.get("source") or ""),
        mesh=PadMesh(
            vertices=np.asarray(stated["vertices"], dtype=np.float64).reshape(-1, 3),
            tets=np.asarray(stated["tets"], dtype=np.int32).reshape(-1, 4),
        ),
        fabrication=PadFabrication(
            stick=np.asarray(stated["stick_mask"], dtype=bool).reshape(-1),
            coat=np.asarray(stated["coat_mask"], dtype=bool).reshape(-1),
            marker_faces=np.asarray(stated["marker_faces"], dtype=np.int32).reshape(-1, 3),
            marker_barycentric=np.asarray(stated["marker_barycentric"], dtype=np.float64).reshape(-1, 3),
            max_volume=None if stated.get("max_volume_m3") is None else float(stated["max_volume_m3"]),
            target_volume=None if stated.get("target_volume_m3") is None else float(stated["target_volume_m3"]),
        ),
    )
    return rig


def write_pad(rig: PadRig, path: str | Path) -> Path:
    """Writes a rig to this repository's own pad format [-].

    Deterministic to the bit: the same rig writes the same text, because a float is stated by ``repr``, which is the
    shortest form that reads back as the same double, and an array is one line — so a converted asset diffs against the
    one this repository ships and a re-read of either is the same rig.

    Args:
        rig: The rig to write.
        path: Where to write it.

    Returns:
        The path written.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stated = rig.stated()
    text = ["{"]
    text.append(f' "format": {json.dumps(PAD_FORMAT)},')
    for key, value in stated.items():
        text.append(f" {json.dumps(key)}: {_compact(value)},")
    text[-1] = text[-1].rstrip(",")
    text.append("}")
    path.write_text("\n".join(text) + "\n", encoding="utf-8", newline="\n")
    return path


def _compact(value: Any) -> str:
    """Returns one JSON value on one line [-]: an array of numbers, or a scalar, at its own width."""
    if isinstance(value, list):
        inner = ", ".join(_compact(item) for item in value)
        return f"[{inner}]"
    return json.dumps(value)
