"""The pad's own numbers: how big it is, how finely it is cut, and the two names its formats are written under.

Every other file in this tier states a mesh, a mask or a ray against these — the 40 mm contact face, the 5.9253 mm
thickness, the shoulder the stem narrows from, the lattice's cell count and the marker grid — so they live here rather
than in whichever module happens to read them first, and :data:`PAD_ASSET_DIR` is where a pad's asset file is.
"""

from __future__ import annotations

from pathlib import Path


from sensetwin.paths import ASSETS_DIR
PAD_ASSET_DIR: Path = ASSETS_DIR / "pads"
"""Where the pad assets this repository ships live [-]: one JSON file per pad, tracked, next to the USD wrappers."""

PAD_FORMAT: str = "osl-pad/1"
"""The asset format's own name and version [-], written into every file and refused if it is not this one.

A version rather than a comment: the coat is computed from the tets, so a future format that stored its own triangles
would load into a different rig from the same three masks, and a reader that guessed would be silently wrong.
"""

PAD_LATTICE_FORMAT: str = "osl-pad-lattice/1"
"""The **second** asset format [-]: a pad stated as a lattice's own parameters rather than as a mesh.

``osl-pad/1`` stores a fabricated body because a fabricator's tetrahedralisation is data — 98 vertices of it, and a
mesher this repository does not have. A regular lattice is not data: it is a cell size, a count and the pad's three own
sizes, and 14 x 14 x 2 of those is 675 vertices and 1,960 tets that a file would have to spell out (around 83 kB of
text) to say what eight numbers say. So a lattice pad is stated, and :func:`read_pad` builds it — one entry point, two
sources, and the same :class:`PadRig` either way. The shipped count is :data:`PAD_LATTICE_CELLS`, and a study that wants
another states it: the file is the whole of what a lattice pad is, so a different resolution is a different eight
numbers rather than a different mesher.
"""

PAD_SIDE_M: float = 0.040
"""The pad's own side [m]: Taccel's Franka pad is **40 x 40 mm**, and that is its contact face's size."""

PAD_THICKNESS_M: float = 5.9253e-3
"""The pad's thickness [m], from the contact face to the mounting face.

It is also the standoff a sensor entry places the pad by: the shipped sheets put it ``1 mm`` clear of its jaw, so the
placement is this number plus that clearance.
"""

PAD_SHOULDER_M: float = 2.9713e-3
"""How far the pad is at its **full** 40 mm before it narrows [m] — the dovetail's own shoulder.

The pad is not a brick: its exposed gel is a 40 mm slab and its mounting half is a stem that narrows to
:data:`PAD_MOUNT_HALF_EXTENT_M`, which is the shape that keys it into a Franka finger. Everything above this height is
the stem, and it is exactly what :attr:`PadFabrication.stick` pins — the glue holds the whole shoulder, so the gel the
camera reads is a 40 mm square backed everywhere.
"""

PAD_MOUNT_HALF_EXTENT_M: float = 0.0169567
"""Half the mounting face's side [m] — **16.9567 mm**, i.e. a 33.9134 mm face against the contact face's 40 mm.

A lattice keeps it: the stem's four walls converge from the shoulder to this, which is the pad's own shape and not a
modelling choice (``tests/hardware/test_pad_lattice.py``).
"""

PAD_LATTICE_CELLS: int = 14
"""How many cells across the pad's 40 mm a lattice pad has [-], which fixes its in-plane cell at **2.8571 mm**.

**Chosen against what the lattice is for and against what it costs, and the first of those is a measurement.** The pad's
side and its thickness are in the ratio 6.75, so a cubic cell divides the side into ``cells`` and the shoulder into
``cells / 13.46`` — the two counts are not independent, and the candidates are therefore a handful: 13 cells of
3.0769 mm, 14 of 2.8571 mm, 27 of 1.4815 mm, 40 of 1.0000 mm, all four cubic to 4.00 % or better. Fourteen rather than
thirteen because it samples the coat 7 % more finely for 15 % more particles, and rather than twenty-seven because a finer
body needs more sweeps than the tier's own count: measured on one pad with its glued face pinned, the 27-cell body's coat
reads **0.3949 mm** at :data:`~deps.newton_pad.VBD_ITERATIONS` against the **0.1184 mm** it converges to at eighty, where
the shipped body reads **0.1226** against **0.1201 mm** — and at the **material's own** viscosity, where the same window is
a flow rather than a fixed point, the 27-cell body has **1,034 of its 14,580 tets inverted** at the tier's count against
the shipped body's **none** (`tests/hardware/test_gel_shear.py`, which is now the row this choice is read off). **And the
*step* is the other half of that count**: at the sub-step a play cycle integrates at — ``sim.dt`` 1/600 s over
``num_substeps`` 10, five times the rigs' own **1/1200 s**, and the damping penalty VBD builds is ``k_damp / dt`` — the
tier's count leaves the 27-cell coat **multiplying**, **8.7 mm** thirty sub-steps past a carry's stop and **27.6 m** by the
end of the window, where the shipped body settles at **11.4 um** and the finer one does too at **60** sweeps
(`tests/hardware/test_gel_coast.py::test_a_coast_at_the_play_cycles_own_sub_step_is_the_counts_of_one_body_and_not_the_others`).
On the shipped play cycle the finer body completes the close and lift at the gel a carrying sheet states with none of its
14,580 tets inverted; the readings this docstring used to carry for it — a worst tet **-1.75**, ~**300 tets inverted**, a
coat **6.0-7.5 mm** off its frame — were taken before the gel was written onto both halves of its contact pair.

**The resolution it gives up is the one the fabricator never had either.** Its coat is sampled every 2.8571 mm against
Taccel's own mesh's 5.8067 mm, i.e. twice as finely, and its cell is a quarter of that mesh's median tet edge
(**7.7269 mm**) — while the 27-cell body's 1.4815 mm was four times finer than the sensor it is a model of.
(`docs/04-hardware` §14.1 states the trade and §14.2 the contact stiffness that follows from it.)
"""

PAD_MARKER_SIDE: int = 8
"""How many dots a marker grid has on a side [-]: Taccel prints an **8 x 8** grid, which is 64 markers."""

PAD_MARKER_EXTENT_M: float = 0.0133
"""Half the marker grid's side [m]: Taccel's fabricator prints an 8 x 8 grid over ``+/-13.3 mm`` at ``z = 0``.

Stated here as the number a loaded pad's markers are checked against, not as something a reader needs: the markers are
stored as vertices and weights, so the grid is only visible as the extent of the points they reconstruct.
"""
