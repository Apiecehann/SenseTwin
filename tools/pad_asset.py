"""Convert a Taccel pad — a tetrahedral ``.vtk`` beside its fabrication ``.pkl`` — into this repository's pad asset.

A gel pad is an *asset*: a tet mesh, the mask of the vertices glued to the finger, the mask of the ones the camera sees,
and the marker dots printed on the latter. Taccel fabricates one with ``meshpy`` and writes it as a binary legacy VTK
plus a pickle of ``pyvista`` arrays; neither file is something this framework reads at run time, and neither package is
installed here. So the asset is converted once, and what is committed is a small text file
(``assets/pads/<name>.json``, :mod:`hardware.sensors.pad`).

::

    python tools/pad_asset.py <pad>.vtk --out assets/pads --name franka_pad_1e-05

Three things the conversion decides, each of which Taccel's own file leaves ambiguous and each of which changes the
picture rather than raising:

* **which coat mask.** Taccel writes ``coat_mask`` over the body's vertices and ``coat_mask_surf`` over the *surface*
  mesh's, and on the shipped pad the two even have the same length. Only the body mask is read.
* **which index space the markers are in.** ``marker_vert_idx`` indexes the body and ``marker_vert_idx_surf`` the
  surface; the two triangles are the same triangle named by different vertices, so the wrong one reconstructs a marker
  somewhere else on the same face.
* **what the coat's triangles are.** They are computed here, from the tets and the body mask, so the asset stores three
  sets and no derived one and cannot disagree with itself.

The output is written next to the pad assets the repository tracks; ``--force`` is not a parameter because a conversion
is a pure function of the input, so running it twice writes the same bytes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hardware.sensors.pad import PAD_ASSET_DIR, read_taccel_pad, write_pad  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Converts one Taccel pad asset into the form this repository reads.

    Args:
        argv: Command line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code: ``0`` when the asset was written, ``1`` when the source is not a pad.
    """
    parser = argparse.ArgumentParser(prog="python tools/pad_asset.py", description=__doc__.splitlines()[0])
    parser.add_argument("pad", help="Taccel's pad_maxv=<resolution>.vtk, a tetrahedral legacy VTK")
    parser.add_argument(
        "--fabrication",
        default="",
        help="its pad_maxv=<resolution>.pkl (default: the sibling file of the same stem)",
    )
    parser.add_argument(
        "--out",
        default=str(PAD_ASSET_DIR),
        help=f"the directory the asset is written to (default: {PAD_ASSET_DIR})",
    )
    parser.add_argument(
        "--name",
        default="",
        help="the pad's name, which is also the asset's file stem (default: the source file's stem)",
    )
    args = parser.parse_args(argv)

    try:
        rig = read_taccel_pad(
            args.pad,
            args.fabrication or None,
            name=args.name or Path(args.pad).stem,
        )
    except (OSError, ValueError) as refused:
        print(f"not a pad asset: {refused}", file=sys.stderr)
        return 1
    path = write_pad(rig, Path(args.out) / f"{rig.name}.json")
    print(
        f"{path}: {rig.mesh.n_vertices} vertices, {rig.mesh.n_tets} tets, "
        f"{int(rig.fabrication.stick.sum())} stuck, {int(rig.fabrication.coat.sum())} coated, "
        f"{rig.fabrication.n_markers} markers, {rig.coat_faces.shape[0]} coat triangles, "
        f"{rig.mesh.thickness * 1e3:.4f} mm thick"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
