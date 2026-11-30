"""The scene every gel case owns a piece of: which pad is read, the pose it is pressed at, and the gel it is of.

`tests/hardware/test_gel.py` and the files beside it each build their own scene, so the few things all of them
state the same way live here rather than being restated — the two assets, the half turn that puts a pad's
contact face up, the viscosity an elasticity reading is taken at, and the one attachment helper two of the files
share."""

from __future__ import annotations

import numpy as np


PAD = "franka_pad_1e-05"


LATTICE = "franka_pad_lattice"
"""The pad the sheets run. `PAD` above is Taccel's own mesh of the same pad, which is what the *material* is fitted on."""


HALF_TURN: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
"""The pose the pad is simulated at [-], as a quaternion ``(x, y, z, w)``: a half turn about ``x``, contact face up."""


CREEP_SUBSTEPS = 10
"""Solver steps between two recorded readings of the coat [-] — the split :func:`_pressed` presses at."""


ELASTIC_DAMPING = 1.0
"""The viscosity a test whose subject is the **elasticity** is read at [Pa s] — not the material's, and why is here.

**A reading that has settled is the elastic one whatever the viscosity is**, which this file measures rather than assumes:
over four and a half decades the same 2 mm push settles at **0.0465**, **0.0462** and **0.0446 mm**
(`test_a_press_relaxes_over_the_time_the_gels_viscosity_states`, `docs/04-hardware` §14.2). What the viscosity sets is
*when*: the gel the material states relaxes in ``GEL_VISCOSITY / k_mu`` = **79.2 ms**, so at **1.7857e4 Pa s** a press
reads **0.0187 mm** over the five frames the press scene holds it and needs a hundred more to arrive. A test whose subject
is the press is therefore read at **1 Pa s**, where the same reading arrives inside one frame, and the viscosity's own
effect is measured by the tests whose subject *is* the viscosity — the relaxation, the carry and the coast. Reading the
shipped number in the press tests instead costs this module six minutes of solve for a reading the material does not move.

**The shear is the same trade, and there the window makes it a plain error rather than a cost.** The shear below is read
over **300** sub-steps — 0.125 s — which at **1 Pa s** is 22,000 relaxation times and at the material's own **1.7857e4
Pa s** is **1.25** of them: measured, that window reads **0.0611 mm** at twenty sweeps and **0.0567 mm** at eighty there
against the **0.1201 mm** the settled gel reads, and the ten-sweep counterfactual does not read a soft gel at all but
*flows* — **1.4956 mm** at 300 sub-steps, **3.1879 mm** at 1,200, climbing rather than settling. So the iteration count is
read where the window leaves the *elasticity* in the reading, and
`test_the_shipped_pads_shear_is_converged_at_the_tiers_iteration_count` reads the material's own viscosity beside it to
say so.
"""


def _give_the_face_a_mass(builder, pad, rig, multiplier: float = 1.0) -> None:
    """Gives the glued face ``multiplier`` times the gel's own particle mass, which :func:`add_gel_pad` zeroes [-].

    The attachment a carry stays rigid with at any viscosity, written once because two cases build it: a particle the
    solver *integrates* is one the solver's own inertia transports with the rest of the body, so the carry reaches the
    glued face instead of having to teleport it. A massless face is one ``forward_step`` leaves where it found it, however
    much velocity it is handed.

    **The multiplier exists because what a press pays for is not the inertia.** A glued face is bonded to the *finger*, so
    its inertia is the finger's and not the gel's — a face heavy enough to be quasi-rigid is the honest model of that —
    but measured, the indentation a press reads does not fall as the mass grows: **0.6670 mm** at the gel's own mass and
    **0.6674 mm** at a hundred times it, against the shipped massless face's **0.0448 mm**. So the defect is the boundary
    being *movable* at all rather than how heavy it is
    (`test_the_glued_face_has_to_be_a_boundary_while_the_gel_is_solved`).
    """
    if multiplier <= 0.0:
        return
    stuck = set(int(index) for index in np.flatnonzero(rig.fabrication.stick))
    free = [index for index in range(pad.offset, pad.offset + pad.count) if index - pad.offset not in stuck]
    fill = float(np.median([builder.particle_mass[index] for index in free])) * multiplier
    for index in stuck:
        builder.particle_mass[pad.offset + index] = fill
