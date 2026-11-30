"""The shear: how far one pad's coat is dragged sideways, and the iteration count that reading is converged at.

The tier's own count, the solver's default and four times it, on two bodies and at two viscosities — the number
that says an iteration count is a property of the body rather than a setting of the solver."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

import newton

from deps.newton_pad import VBD_ITERATIONS, particle_contact_buffer
from hardware.sensors.gel import GelMaterial, add_gel_pad, apply_gel_contacts
from hardware.sensors.pad import LatticeSpec, lattice_pad, read_pad

from _gel_scene import ELASTIC_DAMPING, HALF_TURN, LATTICE


SHEAR_FORCE_N = 10.5
"""The tangential load the shear below is measured at [N] — **six times the force the shipped grasp asks of a pad**.

Measured on the shipped play cycle, the close leaves the cube on **3.2-3.4 N** of normal force — the pair the solve
integrates, which is the material's own **242.2 N/m** on *both* halves (`docs/04-hardware` §14.7) — so at the tier's own
``GEL_SOFT_CONTACT_MU`` the tangential force that press states is **1.6-1.7 N**, *below* the object's own **2.12 N**
weight: the cube slides **+8.8 .. +11.6 mm** inside the jaws over the lift's first 60 steps with each pad still at
**0.79-0.86 mm** of press, so what the grasp spends is a slip and not a friction margin. This case holds the gel at
**10.5 N** instead, where the coat's own shear reads four digits against the **0.0194 mm** the grasp's own tangential
budget reads, and the load is therefore an instrument setting rather than a service one — which is only honest if the
body's answer is the same at both, so the case **measures the line**: the coat's compliance is **0.0114 mm/N** at 1.7 N,
at 10.5 N and at 21 N, a **0.25 %** spread over twelve times the load. The load's size does not decide what is measured
here; the iteration count is the only lever on it (:data:`SHEAR_CONVERGENCE`).
"""


SHEAR_CONVERGENCE = 0.05
"""How far the tier's own iteration count may sit from the converged shear [fraction of it] [-].

**Five percent, which is twice what the shipped body's plateau is flat to where this case reads it.** At
:data:`ELASTIC_DAMPING` its coat shears **0.1226 mm** at :data:`~deps.newton_pad.VBD_ITERATIONS` and **0.1201 mm** at four
times as many — **2.1 %** apart, and the same reading at 600 sub-steps as at 300 (:data:`SHEAR_FRAMES`) — where the
solver's own default of ten is **64 %** out at **0.1974 mm**. The other half of the bound is *where* it is read, and the
case measures that too: at the material's own **1.7857e4 Pa s** the same 300 sub-steps read **0.0611 mm** at twenty sweeps
and **0.0567 mm** at eighty — 7.9 % apart, and **less than half** the settled 0.1201 mm rather than a plateau, because
0.125 s is 1.25 relaxation times there and 22,000 of them at the viscosity this is read at
(:data:`ELASTIC_DAMPING`).
"""


SHEAR_FRAMES = 300
"""Sub-steps the shear is settled over [-] — 0.125 s at the tier's own sub-step, which is a fixed point rather than a
transient: measured **0.1226** and **0.1201 mm** at 300 and at **600** sub-steps, to the fourth digit.

That is what :data:`ELASTIC_DAMPING` buys: 0.125 s is 22,000 relaxation times there and **1.25** of them at the material's
own viscosity, where the same window reads a transient instead.
"""


def _sheared(
    rig, *, iterations: int, material: GelMaterial, force: float = SHEAR_FORCE_N, frames: int = SHEAR_FRAMES
) -> tuple[float, int]:
    """Returns how far one pad's coat is dragged sideways by a stated tangential load [m], and its inverted tets [-].

    The pad's glued face is pinned — a `stick` particle has no mass, so nothing integrates it — and the load is spread
    evenly over the coat, which is what an object hanging off a grip does. What comes back is the coat's own mean
    in-plane displacement in the pad's frame, which is the gel's **shear compliance** and the number an iteration count
    has to be chosen against: an elastic body that has not reached its fixed point answers with a *different* modulus,
    and :data:`~hardware.sensors.gel.GEL_YOUNG` is a material rather than a budget.

    The material is the caller's, because its viscosity decides *when* a reading is that fixed point and not what it is —
    so a case that wants the elasticity states :data:`ELASTIC_DAMPING`, and a case that wants to show what the shipped
    viscosity does to the same window states :data:`~hardware.sensors.gel.GEL_VISCOSITY`.

    The second number is the mesh's own health on the same run — the tets whose volume is at or below zero, the read
    :func:`tests.integration.test_tactile_pad._worst_tet_volume` makes of a carried lift. It is reported here because it
    is deterministic where a scene is not: a body that is still *flowing* at a count turns elements inside out, and one
    that has reached its fixed point does not.
    """
    builder = newton.ModelBuilder()
    add_gel_pad(builder, rig, rot=HALF_TURN, material=material)
    builder.color()
    model = builder.finalize()
    apply_gel_contacts(model, material, rig.contact_spacing())
    solver = newton.solvers.SolverVBD(
        model=model,
        iterations=int(iterations),
        particle_enable_self_contact=False,
        particle_enable_tile_solve=False,
        rigid_body_particle_contact_buffer_size=particle_contact_buffer(model),
    )
    states = [model.state(), model.state()]
    control, contacts = model.control(), model.contacts()
    rest = states[0].particle_q.numpy().copy()
    coat = rig.fabrication.coat
    load = np.zeros_like(rest)
    load[coat, 0] = force / int(coat.sum())
    for _ in range(frames):
        states[0].clear_forces()
        states[0].particle_f.assign((states[0].particle_f.numpy() + load).astype(np.float32))
        model.collide(states[0], contacts)
        solver.step(states[0], states[1], control, contacts, 1.0 / 2400.0)
        states[0], states[1] = states[1], states[0]
    rotation = np.asarray(wp.quat_to_matrix(wp.quat(*HALF_TURN))).reshape(3, 3)
    moved = (states[0].particle_q.numpy() - rest) @ rotation
    assert np.all(np.isfinite(moved)), "the shear solve is stable at this load and step"
    tets = np.asarray(rig.mesh.tets, dtype=np.int64)
    points = states[0].particle_q.numpy().astype(np.float64)
    a, b, c, d = (points[tets[:, i]] for i in range(4))
    ratio = np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a)) / 6.0
    return float(np.linalg.norm(moved[coat][:, :2].mean(axis=0))), int((ratio <= 0.0).sum())


@pytest.mark.slow
def test_the_shipped_pads_shear_is_converged_at_the_tiers_iteration_count() -> None:
    """**An iteration count is a property of the body, and this is the number that was wrong.**

    VBD is a block descent, so the same volume cut more finely needs more sweeps before the elastic response reaches its
    fixed point — and a body that has not reached it is not a softer gel but a **different** one. Measured at
    :data:`ELASTIC_DAMPING`, the coat's own shear in mm settles at

    ===================  ======  ======  ======
    body                 ten     tier    x4
    ===================  ======  ======  ======
    shipped (675)        0.1974  0.1226  0.1201
    27-cell (3,920)      1.1138  0.3949  0.1184
    ===================  ======  ======  ======

    so the tier's count is on the shipped body's plateau and the coarse default is **1.6x** off it, while on the body this
    tier gave up the same count is **3.3x** off *its* own fixed point. The two bodies separate the same way where it
    counts: at the **material's own** 1.7857e4 Pa s, where 0.125 s is 1.25 relaxation times and this window is a flow
    rather than a fixed point, the shipped body has **0** tets inverted at the tier's count and **86** at the solver's own
    ten, against the 27-cell body's **1,034** and **3,353** — the deterministic form of the claim, on a rig rather than a
    scene.

    **And on the play cycle the finer body is not the mesh it was.** At the **29.76 Pa s** a carrying sheet states it
    completes the shipped close and lift with **none of its 14,580 tets inverted** and the coat **0.23-0.41 mm** off its
    own frame; at the material's own the same scene is not finite by the end of the approach. The readings this docstring
    used to quote for it — a worst tet **-1.75** of a rest volume, ~**300** of its 14,580 tets inverted, ~**200** of them
    at the carry's end — were taken **before the gel was written onto both halves of its contact pair**, and they are not
    reproducible on the shipped code.

    The other half of the claim is that
    the *material* is right once it converges: the same body read **0.1201 mm** against the **0.1092 mm** a shear of a
    40 mm slab **2.97 mm** thick at ``k_mu`` gives, which is a tenth of a millimetre and what an elastomer does.

    **Three readings of one body, because read anywhere else the sweep above would be measuring something else.** The
    viscosity is the first — the same body, the same 300 sub-steps, at the material's own **1.7857e4 Pa s** reads
    **0.0611 / 0.0567 mm** at twenty and at eighty sweeps, half the settled **0.1201 mm**, and **1.4956 mm** at ten, so
    what that window reads is a transient and a flow (:data:`ELASTIC_DAMPING`). The load is the second — the sweep is at
    **10.5 N** for resolution, six times the **1.6-1.7 N** the shipped grasp asks, so the same body is read at the grasp's
    own load and at twice the instrument's and the compliance comes back **0.0114 mm/N** at all three
    (:data:`SHEAR_FORCE_N`).
    """
    rig = read_pad(LATTICE)
    elastic = GelMaterial.from_young(k_damp=ELASTIC_DAMPING)
    counts = (10, VBD_ITERATIONS, 4 * VBD_ITERATIONS)
    readings = {count: _sheared(rig, iterations=count, material=elastic) for count in counts}
    shear = {count: value for count, (value, _) in readings.items()}
    print(
        "[shear] the shipped pad's coat under a "
        f"{SHEAR_FORCE_N:.1f} N tangential load at {ELASTIC_DAMPING:g} Pa s: "
        + ", ".join(f"{shear[count] * 1e3:.4f} mm at {count} iterations" for count in counts)
    )
    converged = shear[4 * VBD_ITERATIONS]
    assert abs(shear[VBD_ITERATIONS] / converged - 1.0) < SHEAR_CONVERGENCE, (
        f"the shipped pad's coat shears {shear[VBD_ITERATIONS] * 1e3:.4f} mm at the tier's {VBD_ITERATIONS} "
        f"iterations against {converged * 1e3:.4f} mm converged, so the gel a run integrates is not the material "
        f"`GEL_YOUNG` states: raise `deps.newton_pad.VBD_ITERATIONS` or coarsen the pad"
    )
    assert shear[10] / converged > 1.3, (
        "the solver's own default of ten iterations is measurably off this body's fixed point, which is why the tier "
        "states its own count rather than inheriting one"
    )

    # **The load's own line.** The sweep is stated at 10.5 N because that is where the reading has four digits, and the
    # grasp asks 1.6-1.7 N of a pad — so what makes the instrument setting honest is not that the load is *like* the
    # service one but that the body's answer per newton is the same at both, which is what this measures.
    line = {
        force: _sheared(rig, iterations=VBD_ITERATIONS, material=elastic, force=force)[0]
        for force in (1.7, 2.0 * SHEAR_FORCE_N)
    }
    line[SHEAR_FORCE_N] = shear[VBD_ITERATIONS]
    per_newton = {force: reading * 1e3 / force for force, reading in line.items()}
    print(
        "[shear] the same body per newton: "
        + ", ".join(f"{force:.1f} N -> {value:.5f} mm/N" for force, value in sorted(per_newton.items()))
    )
    assert max(per_newton.values()) / min(per_newton.values()) - 1.0 < 0.02, (
        f"the coat's compliance is {min(per_newton.values()):.5f}-{max(per_newton.values()):.5f} mm/N over "
        f"{min(line):.1f}-{max(line):.1f} N, so the load the shear above is stated at is not an instrument setting and "
        f"what it reads is the load's answer rather than the body's"
    )

    # **And the same window at the shipped viscosity**, which is what says *where* an iteration count may be read: the
    # material the tier ships is 1.7857e4 Pa s, and 0.125 s of sub-steps is 1.25 relaxation times at it.
    gel = GelMaterial.from_young()
    thick = {count: _sheared(rig, iterations=count, material=gel) for count in counts}
    viscous = {count: value for count, (value, _) in thick.items()}
    print(
        f"[shear] at the gel's own {gel.k_damp:.6g} Pa s the same window reads "
        + ", ".join(f"{viscous[count] * 1e3:.4f} mm at {count} iterations" for count in viscous)
        + "; tets inverted "
        + ", ".join(f"{thick[count][1]} at {count}" for count in counts)
    )
    assert viscous[4 * VBD_ITERATIONS] < 0.6 * converged, (
        f"the material's own viscosity reads {viscous[4 * VBD_ITERATIONS] * 1e3:.4f} mm over the same 300 sub-steps "
        f"against the {converged * 1e3:.4f} mm the settled gel reads, so this window is long enough to be the fixed "
        f"point at the shipped viscosity after all and the sweep above does not have to be read at "
        f"`ELASTIC_DAMPING`"
    )
    assert viscous[10] > 5.0 * converged, (
        f"at the material's own viscosity the ten-sweep body reads {viscous[10] * 1e3:.4f} mm against the "
        f"{converged * 1e3:.4f} mm the settled gel reads, so it is not a softer gel under that window — and if it has "
        f"stopped flowing, the window is no longer the one this file's own shear table was measured over"
    )

    # **And the row beside it in that table, because the count is a property of the *body* and the table says so.** The
    # 27-cell lattice is the resolution this tier gave up (`hardware.sensors.pad.PAD_LATTICE_CELLS`), and the claim the
    # choice rests on is not that it looks finer but that the solver's own count is not on its plateau: measured here on
    # the same instrument, the same load and the same window, so the row is a reading and not a quotation.
    coarse = lattice_pad(LATTICE, LatticeSpec(cells=27, layers=(2, 2)))
    fine = {count: value for count, (value, _) in
            ((count, _sheared(coarse, iterations=count, material=elastic)) for count in counts)}
    print(
        "[shear] the 27-cell body the shipped pad replaced, on the same load and window: "
        + ", ".join(f"{fine[count] * 1e3:.4f} mm at {count} iterations" for count in counts)
    )
    assert fine[VBD_ITERATIONS] > 2.0 * fine[4 * VBD_ITERATIONS], (
        f"the 27-cell body reads {fine[VBD_ITERATIONS] * 1e3:.4f} mm at the tier's {VBD_ITERATIONS} iterations against "
        f"{fine[4 * VBD_ITERATIONS] * 1e3:.4f} mm at four times as many, so either the finer body is converged at this "
        f"count after all — and the tier's resolution was given up for nothing — or this measurement is no longer the "
        f"one `deps.newton_pad.VBD_ITERATIONS`' own table states"
    )
    assert fine[VBD_ITERATIONS] > 2.0 * converged, (
        f"the 27-cell body reads {fine[VBD_ITERATIONS] * 1e3:.4f} mm at the tier's count where the shipped body reads "
        f"{converged * 1e3:.4f} mm converged, so the count is not what separates the two bodies and the resolution is "
        f"not the lever this test says it is"
    )

    # **And the two bodies at the *material's own* viscosity, which is where the inversion count lives.** At
    # `ELASTIC_DAMPING` both bodies are at their elastic fixed point and nothing inverts; the material the tier states
    # is 1.7857e4 Pa s, and 0.125 s of sub-steps is 1.25 relaxation times at it, so the same window is a *flow* — and a
    # body that is flowing at a count turns elements inside out. This is the deterministic half of what a carried lift
    # shows: the shipped body reads **0** inverted tets at the tier's count and **86** at the solver's own default of
    # ten, where the 27-cell body reads **1,034** and **3,353**, i.e. the finer body is still flowing at the count this
    # tier states and the coarser one is not.
    flowing = {count: _sheared(coarse, iterations=count, material=gel) for count in counts}
    print(
        f"[shear] at the gel's own {gel.k_damp:.6g} Pa s the 27-cell body reads "
        + ", ".join(f"{value * 1e3:.4f} mm at {count}" for count, (value, _) in flowing.items())
        + "; tets inverted "
        + ", ".join(f"{inverted} at {count}" for count, (_, inverted) in flowing.items())
    )
    assert thick[VBD_ITERATIONS][1] == 0, (
        f"the shipped body has {thick[VBD_ITERATIONS][1]} tets inverted at the tier's count and the material's own "
        f"viscosity, so the count this tier states does not settle the body it ships and the resolution the count is "
        f"stated for is not the whole story"
    )
    assert flowing[VBD_ITERATIONS][1] > 100, (
        f"the 27-cell body has {flowing[VBD_ITERATIONS][1]} tets inverted at the same count and viscosity, so it is not "
        f"the body this tier's count is right for — and if it has stopped inverting, the resolution it was given up for "
        f"is no longer the reason `hardware.sensors.pad.PAD_LATTICE_CELLS` states"
    )
