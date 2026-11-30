"""The gel pad asset: the tetrahedral mesh an elastomer pad is, and the index sets that name its parts.

A visuotactile sensor photographs a piece of elastomer. Three things about that piece are *asset* state, decided once
when the pad is fabricated and never again: the body (a tet mesh, which the solver integrates), the **coat** (the part of
its boundary the camera sees, which the renderer raycasts), and the **markers** (the dots printed on the coat, which
are tracked by their barycentric weight on a coat triangle). This module is what those three are, as a file.

**The pad's own frame, and it is the one convention in the file.** ``z = 0`` is the contact face — the face a finger
presses and the face the camera looks at — and ``+z`` runs from the contact face into the finger. A pad is 40 mm square
and 5.925 mm thick at the resolution this repository ships, so the mounting face is ``z = 5.925 mm``. Every vertex,
mask and marker is stated in this frame; the placement of the pad in the finger link is a *sensor's* statement and not
an asset's (:mod:`hardware.sensors.tactile`).

**One index space, and the file is written so no other one can leak in.** Taccel's own fabricator writes three: the body
mask ``coat_mask`` over the tet vertices, the surface mask ``coat_mask_surf`` over the *surface* mesh's vertices, and
``vtkOriginalPointIds`` as the bridge between them — so the same word means a different vertex depending on which array
it is read with, and applying the wrong one produces a plausible picture rather than an error. This format stores every
set in the **body** index space, and the coat's triangles are *computed* from the tets and the mask by
:func:`boundary_faces`, so there is one place an index can be wrong and it is checked at load.

**The ray grid is the sensor's, not the asset's.** ``width``/``height``/``pixel_size``/``ray_start_level``/``depth_clip``
/``camera_level`` are :class:`PadGrid`, the pad tier's analogue of a camera's lens and mount: a pad asset is a mesh and a
grid is a statement about how it is photographed, so the same asset at two grids is two sensors. The pixel convention is
stated once in :meth:`PadGrid.pixel_axes` — ``x`` across the columns, ``y`` down the rows, both centred on the grid's
midpoint. **Taccel puts the row first and this tier puts the column first, in the rays and in the positional encoding
alike**: its ``sensor_xy_queries_local`` builds ``(row, col)`` and so does its ``coords``, so the two are each
self-consistent and a picture of one is the transpose of the other's for an asymmetric deformation. The pad is square,
which is why that cannot be read off Taccel's own results; it is stated here, and pinned by a test, rather than
inherited.

**And the rays are a camera's.** ``camera_level`` is where the lens stands above the contact face, and one focal length
is the whole difference between a picture and a height map: a marker pressed toward the lens moves in the image by the
parallax ``camera_level / (camera_level - z)`` even when it has not moved across the pad at all. Taccel's own VBTS casts
**parallel** rays and projects its markers orthographically (``cam_fwd_dir``, with ``# TODO: Generate this via camera
intrinsics`` beside it), so this is a deliberate departure from the port and it is the reference implementation's model
rather than this tier's invention: ViTaForge's gel is photographed by a pinhole and its markers by
``cv2.projectPoints`` at ``camera_to_surface``.

**The asset is a JSON file, and it is tracked.** ``assets/pads/<name>.json`` is text, so it diffs, and it is small: the
shipped pad is 98 vertices and 232 tets. Nothing in this repository commits a binary, and the alternative — a fetchable
cache entry like ``assets/franka_panda/`` — would make a *sensor* something a machine has to download before it can be
built. Taccel's own form of the same asset (a binary legacy VTK plus a pickle of ``pyvista`` arrays) is read by
:func:`read_taccel_pad`, which is the import path a conversion goes through; the framework never reads it.

**And a pad is a rig from one of two sources, because the best gel this tier has was never fabricated.** A mesh is data
and is stored; a **lattice** is a cell size and a count, so it is stated (:data:`PAD_LATTICE_FORMAT`) and built by
:func:`lattice_pad` — 14 x 14 x 2 cells of 2.8571 mm, 675 particles, 1,960 tets, which is the same pad Taccel's
fabricator describes and a resolution it does not ship (its coarsest Franka mesh has a 7.7269 mm median tet edge, and its
finest is 5,215 vertices committed as a file that would be megabytes). Both sources end at the same :class:`PadRig`, and
a caller picks between them by name alone.

The pad is one file per subject — :mod:`hardware.sensors.pad_constants` for the pad's own sizes, its format names and
where its assets live, :mod:`hardware.sensors.pad_topology` for the boundary triangles and their winding,
:mod:`hardware.sensors.pad_mesh` for the body, the masks and the ray grid, :mod:`hardware.sensors.pad_lattice` for the
same pad stated as a lattice, :mod:`hardware.sensors.pad_io` for the readers and writers of this repository's own
formats, and :mod:`hardware.sensors.pad_taccel` for Taccel's own form of the asset — and this module re-exports all of
it, so every name a caller imported from ``hardware.sensors.pad`` is still importable from it.
"""

from __future__ import annotations

__all__ = [
    "PAD_ASSET_DIR",
    "PAD_FORMAT",
    "PAD_LATTICE_FORMAT",
    "PAD_MARKER_EXTENT_M",
    "LatticeSpec",
    "PadFabrication",
    "PadGrid",
    "PadMesh",
    "PadRig",
    "boundary_faces",
    "coat_surface",
    "coat_topology",
    "lattice_pad",
    "lattice_tets",
    "lattice_vertices",
    "marker_grid",
    "marker_points",
    "marker_weights",
    "outward_faces",
    "pad_asset_path",
    "read_pad",
    "read_taccel_pad",
    "write_lattice",
    "write_pad",
]

from hardware.sensors.pad_constants import (
    PAD_ASSET_DIR,
    PAD_FORMAT,
    PAD_LATTICE_CELLS,
    PAD_LATTICE_FORMAT,
    PAD_MARKER_EXTENT_M,
    PAD_MARKER_SIDE,
    PAD_MOUNT_HALF_EXTENT_M,
    PAD_SHOULDER_M,
    PAD_SIDE_M,
    PAD_THICKNESS_M,
)

from hardware.sensors.pad_io import (
    _compact,
    pad_asset_path,
    read_pad,
    write_lattice,
    write_pad,
)

from hardware.sensors.pad_lattice import (
    LatticeSpec,
    lattice_pad,
    lattice_tets,
    lattice_vertices,
    marker_grid,
    marker_weights,
)

from hardware.sensors.pad_mesh import (
    PadFabrication,
    PadGrid,
    PadMesh,
    PadRig,
    coat_surface,
    coat_topology,
    marker_points,
)

from hardware.sensors.pad_taccel import (
    _FabricationUnpickler,
    _PyvistaArray,
    _VTK_KINDS,
    _VTK_TETRA,
    _read_legacy_vtk,
    _read_taccel_fabrication,
    read_taccel_pad,
)

from hardware.sensors.pad_topology import _boundary, boundary_faces, outward_faces
