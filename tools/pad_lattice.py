"""Write a gel pad asset stated as a regular lattice: the cell size, the count, and the pad's own three sizes.

A pad is normally converted from what a fabricator wrote (:mod:`tools.pad_asset`), because a tetrahedralisation is data —
98 vertices of it, and a mesher this repository does not have. A **lattice** is not data: it is a cell size and a count,
and the same pad at 14 x 14 x 2 cells is 675 particles and 1,960 tets, which a file would have to spell out to say what
eight numbers say. So this writes the eight numbers, and `hardware/sensors/pad.py` builds the rig:

::

    python tools/pad_lattice.py --name franka_pad_lattice --out assets/pads

What it prints is what the file means, measured on the rig it builds: the cell in each of the three directions, the
particles and tets that come out of the count, the volume against the box the pad's sizes state (a tapered dovetail
leaves some of it, and that share is the check that the lattice is the pad's *shape* and not a brick), the coat's
triangles, and the markers' own extent.

**Two coordinates are the pad's and one is the lattice's.** The contact face is 40 mm, the pad is 5.9253 mm thick, the
shoulder the stem narrows from is at 2.9713 mm and the mounting face is 33.9134 mm — all Taccel's, and all held exactly.
The cell is then the one thing left to choose, and `--cells` is it: the two counts are tied, since a cubic cell needs
``cells`` across 40 mm and ``cells / 13.46`` through the thickness, so the choices are 13 (3.0769 mm, cubic to 4.00 %),
**14** (2.8571 mm, 4.00 %), 27 (1.4815 mm, 0.30 %) and 40 (1.0000 mm, 1.56 %). Fourteen ships: 27 is the finer body whose
coat is still flowing at the tier's iteration count, and 40 is 11,767 particles of it
(`hardware.sensors.pad.PAD_LATTICE_CELLS`).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from hardware.sensors.pad import (  # noqa: E402
    PAD_ASSET_DIR,
    LatticeSpec,
    lattice_pad,
    write_lattice,
)

DEFAULT_SOURCE: str = (
    "a regular lattice over Taccel's Franka pad: the same 40 x 40 mm contact face, 5.9253 mm thickness, 2.9713 mm "
    "shoulder and 33.9134 mm mounting face, cut into cubic cells"
)
"""What the asset's ``source`` says [-]: the pad is a lattice of Taccel's own Franka dimensions, not a re-modelling."""


def _metres(millimetres: float) -> float:
    """Returns millimetres as metres [-], scaled in **decimal** rather than by ``1e-3``.

    ``5.9253 * 1e-3`` is not the double ``5.9253e-3`` is: the multiply rounds, and the asset then states
    ``0.0059253000000000005`` where the pad's own thickness is ``0.0059253``. A file a reader has to squint at is a file
    a reader mis-transcribes.
    """
    return float(f"{millimetres}e-3")


def main(argv: list[str] | None = None) -> int:
    """Writes a lattice pad asset and reports what the rig it builds is.

    Args:
        argv: Command line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code: ``0`` when the asset was written.
    """
    parser = argparse.ArgumentParser(prog="python tools/pad_lattice.py", description=__doc__.splitlines()[0])
    parser.add_argument("--name", default="franka_pad_lattice", help="the pad's name, which is the asset's file stem")
    parser.add_argument("--out", default=str(PAD_ASSET_DIR), help=f"where the asset is written (default: {PAD_ASSET_DIR})")
    parser.add_argument("--cells", type=int, default=14, help="cells across the pad's side [-], which fixes the cell")
    parser.add_argument("--side-mm", type=float, default=40.0, help="the pad's side [mm]")
    parser.add_argument("--thickness-mm", type=float, default=5.9253, help="the contact face to the mounting face [mm]")
    parser.add_argument("--shoulder-mm", type=float, default=2.9713, help="how far the pad is full-width [mm]")
    parser.add_argument("--mount-mm", type=float, default=33.9134, help="the mounting face, which the stem narrows to [mm]")
    parser.add_argument("--layers", default="1,1", help="cells below the shoulder and above it, as a pair [-]")
    parser.add_argument("--marker-side", type=int, default=8, help="dots on a side of the marker grid [-]")
    parser.add_argument("--marker-mm", type=float, default=26.6, help="the marker grid's own side [mm]")
    args = parser.parse_args(argv)

    below, _, above = str(args.layers).partition(",")
    spec = LatticeSpec(
        cells=args.cells,
        side=_metres(args.side_mm),
        thickness=_metres(args.thickness_mm),
        shoulder=_metres(args.shoulder_mm),
        mount_half_extent=_metres(args.mount_mm) / 2.0,
        layers=(int(below), int(above or below)),
        marker_side=args.marker_side,
        marker_half_extent=_metres(args.marker_mm) / 2.0,
    )
    rig = lattice_pad(name=args.name, spec=spec, source=DEFAULT_SOURCE)
    vertices = np.asarray(rig.mesh.vertices)
    tets = np.asarray(rig.mesh.tets)
    volumes = np.abs(
        np.einsum(
            "ij,ij->i",
            np.cross(vertices[tets[:, 1]] - vertices[tets[:, 0]], vertices[tets[:, 2]] - vertices[tets[:, 0]]),
            vertices[tets[:, 3]] - vertices[tets[:, 0]],
        )
    ) / 6.0
    levels = spec.levels()
    widths = spec.half_widths()
    in_plane = np.ptp(vertices[np.isclose(vertices[:, 2], 0.0)][:, 0]) / spec.cells
    spacings = np.diff(levels)
    markers = rig.marker_points(vertices)
    print(
        f"{args.name}: {rig.mesh.n_vertices} particles, {rig.mesh.n_tets} tets, "
        f"{rig.coat_faces.shape[0]} coat triangles, {rig.fabrication.n_markers} markers"
    )
    print(
        f"cell {in_plane * 1e3:.6f} mm in the plane, {spacings.min() * 1e3:.6f}-{spacings.max() * 1e3:.6f} mm through "
        f"the thickness: cubic to {100 * max(spacings.max() / in_plane - 1.0, 1.0 - spacings.min() / in_plane):.4f} %"
    )
    print(
        f"levels [mm] {np.round(levels * 1e3, 6).tolist()} at half-widths [mm] {np.round(widths * 1e3, 6).tolist()}"
    )
    print(
        f"stick {int(rig.fabrication.stick.sum())} of {rig.mesh.n_vertices} particles, "
        f"coat {int(rig.fabrication.coat.sum())}"
    )
    box = spec.thickness * (spec.side**2)
    print(
        f"volume {volumes.sum() * 1e9:.4f} mm^3 of the {box * 1e9:.4f} mm^3 box its sizes state "
        f"({100 * volumes.sum() / box:.4f} %), largest tet {volumes.max() * 1e9:.6f} mm^3"
    )
    print(
        f"markers: {spec.marker_side} x {spec.marker_side} over +/-{spec.marker_half_extent * 1e3:.4f} mm at z = "
        f"{np.unique(markers[:, 2]).tolist()}"
    )
    path = write_lattice(spec, Path(args.out) / f"{args.name}.json", name=args.name, source=DEFAULT_SOURCE)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
