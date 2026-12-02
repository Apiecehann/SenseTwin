"""`deps/newton_reaction.py`: the coupled law's reaction kernel, restated for the contact law it calls.

This is the third break a Newton move makes (`docs/04-hardware` §14.7) and the only one that is neither an import nor an
attribute: Newton 1.5 inserted `shape_margin` into `evaluate_body_particle_contact`, the vendored
`_kernel_body_particle_reaction` still calls it with twenty arguments, and Warp answers a mismatched call with a
**code-generation error** rather than a warning. Nothing catches it until the kernel is first parsed — which is at the
first launch, inside a scene that has already built.

So the test that matters is the one the vendored kernel fails: **parse it**. Both kernels are launched here with a
contact count of zero, which the body early-exits on, and code generation still walks the whole call — that is what
makes a launch with nothing to do a proof of the signature. The rest of the file is the two early-outs, which are the
difference between "no soft contact this sub-step" and a crash.
"""

from __future__ import annotations

from typing import Any

import pytest

wp = pytest.importorskip("warp")
pytest.importorskip("isaaclab")

import warp  # noqa: E402

from sensetwin.sim.backends.newton_reaction import body_particle_reaction, launch  # noqa: E402

CONTACT_SLOTS = 1
"""One contact slot, with a count of zero: the body early-exits and the call below is still generated."""


def _empty_contact_arrays(device: str) -> list[Any]:
    """Returns the kernel's inputs, in its own order, for a launch that reacts to nothing."""
    ints = lambda: warp.zeros(CONTACT_SLOTS, dtype=warp.int32, device=device)  # noqa: E731
    floats = lambda: warp.zeros(CONTACT_SLOTS, dtype=warp.float32, device=device)  # noqa: E731
    vecs = lambda: warp.zeros(CONTACT_SLOTS, dtype=warp.vec3, device=device)  # noqa: E731
    xforms = lambda: warp.zeros(CONTACT_SLOTS, dtype=warp.transform, device=device)  # noqa: E731
    twists = lambda: warp.zeros(CONTACT_SLOTS, dtype=warp.spatial_vector, device=device)  # noqa: E731

    return [
        ints(),  # contact_count -- zero, so every thread returns
        ints(),  # contact_particle
        ints(),  # contact_shape
        vecs(),  # contact_body_pos
        vecs(),  # contact_body_vel
        vecs(),  # contact_normal
        vecs(),  # particle_q
        vecs(),  # particle_qd
        floats(),  # particle_radius
        xforms(),  # body_q
        xforms(),  # body_q_prev
        twists(),  # body_qd
        vecs(),  # body_com
        ints(),  # shape_body
        floats(),  # shape_material_mu
        floats(),  # shape_margin -- the argument the vendored kernel does not pass
        float(0.0),  # soft_contact_ke
        float(0.0),  # soft_contact_kd
        float(0.0),  # soft_contact_mu
        float(0.0),  # friction_epsilon
        float(1.0 / 60.0),  # dt
        twists(),  # body_f
    ]


def test_the_kernel_parses_against_the_contact_law_it_calls() -> None:
    """The regression: a mismatched call is a codegen error, and codegen runs on the first launch."""
    warp.init()
    warp.launch(
        body_particle_reaction,
        dim=CONTACT_SLOTS,
        inputs=_empty_contact_arrays("cpu"),
        device="cpu",
    )


def test_the_vendored_kernel_is_the_one_this_replaces() -> None:
    """The failure this module exists for, asserted rather than described.

    A test that only launches the replacement would still pass if the vendored kernel had been fixed upstream — and
    this bridge, and the launch override that chooses it, would be dead code nobody noticed. Launching the vendored one
    is what keeps the two statements together: this is broken, and that is why there is a copy.
    """
    warp.init()
    from isaaclab_contrib.deformable.kernels import _kernel_body_particle_reaction

    inputs = _empty_contact_arrays("cpu")
    # The vendored signature has no `shape_margin` and does take `body_qd`, so its inputs are the same list with the
    # margin removed rather than with anything added.
    del inputs[15]
    with pytest.raises(Exception) as raised:
        warp.launch(_kernel_body_particle_reaction, dim=CONTACT_SLOTS, inputs=inputs, device="cpu")
    assert "WarpCodegenError" in type(raised.value).__name__, (
        f"the vendored kernel failed with {type(raised.value).__name__} rather than a codegen error, so either it has "
        "been fixed upstream (and this module is dead) or it failed for another reason"
    )


class _Manager:
    """The three manager slots :func:`launch` reads, so the early-outs can be reached without a solver."""

    def __init__(self, contacts: Any) -> None:
        self._contacts = contacts
        self._model = None
        self._soft_solver = None


def test_a_manager_with_no_contacts_reacts_to_nothing() -> None:
    """The base class's first early-out, and the difference between a quiet sub-step and an ``AttributeError``."""
    assert launch(_Manager(None), None, None, 1.0 / 60.0) is False


class _Contacts:
    """A contact buffer sized for no soft contacts."""

    def __init__(self) -> None:
        self.soft_contact_particle = warp.zeros(0, dtype=warp.int32, device="cpu")


def test_a_contact_buffer_with_no_slots_reacts_to_nothing() -> None:
    """The second early-out: a run whose pads are not touching anything still steps."""
    assert launch(_Manager(_Contacts()), None, None, 1.0 / 60.0) is False


def test_recorded_kernel_applies_equal_and_opposite_jaw_wrench() -> None:
    """Two-way Newton 3rd law: contacted object gets -f, pad owner jaw gets +f, self-contact adds 0."""
    import numpy as np
    from sensetwin.sim.backends.newton_reaction import body_particle_reaction_recorded

    warp.init()
    device = "cpu"
    # 2 rigid bodies: body 0 = external object at origin, body 1 = robot jaw at (+0.02, 0, 0)
    # 2 particles: p0 owned by jaw (body 1) contacting object (body 0); p1 owned by body 0 contacting body 0 (self)
    contact_count = warp.array([2], dtype=warp.int32, device=device)
    contact_particle = warp.array([0, 1], dtype=warp.int32, device=device)
    contact_shape = warp.array([0, 0], dtype=warp.int32, device=device)
    contact_body_pos = warp.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=warp.vec3, device=device)
    contact_body_vel = warp.zeros(2, dtype=warp.vec3, device=device)
    contact_normal = warp.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=warp.vec3, device=device)

    # Particle penetrated 0.001 m into shape (radius=0.002, p_pos.x=0.001 along normal +x)
    particle_q = warp.array([[0.001, 0.005, 0.0], [0.001, 0.005, 0.0]], dtype=warp.vec3, device=device)
    particle_qd = warp.zeros(2, dtype=warp.vec3, device=device)
    particle_radius = warp.array([0.002, 0.002], dtype=warp.float32, device=device)

    id_q = warp.quat_identity()
    body_q = warp.array(
        [warp.transform(warp.vec3(0.0, 0.0, 0.0), id_q), warp.transform(warp.vec3(0.02, 0.0, 0.0), id_q)],
        dtype=warp.transform,
        device=device,
    )
    body_q_prev = warp.clone(body_q)
    body_qd = warp.zeros(2, dtype=warp.spatial_vector, device=device)
    body_com = warp.zeros(2, dtype=warp.vec3, device=device)
    shape_body = warp.array([0], dtype=warp.int32, device=device)
    shape_material_mu = warp.array([0.5], dtype=warp.float32, device=device)
    shape_margin = warp.array([0.0], dtype=warp.float32, device=device)
    body_f = warp.zeros(2, dtype=warp.spatial_vector, device=device)
    soft_pf = warp.zeros(2, dtype=warp.vec3, device=device)
    owner_body = warp.array([1, 0], dtype=warp.int32, device=device)

    warp.launch(
        body_particle_reaction_recorded,
        dim=2,
        inputs=[
            contact_count,
            contact_particle,
            contact_shape,
            contact_body_pos,
            contact_body_vel,
            contact_normal,
            particle_q,
            particle_qd,
            particle_radius,
            body_q,
            body_q_prev,
            body_qd,
            body_com,
            shape_body,
            shape_material_mu,
            shape_margin,
            float(1000.0),
            float(0.0),
            float(0.5),
            float(1e-3),
            float(1.0 / 600.0),
            body_f,
            soft_pf,
            owner_body,
        ],
        device=device,
    )
    bf = body_f.numpy()
    pf = soft_pf.numpy()
    # Self-contact particle p1 must record zero force
    assert np.allclose(pf[1], 0.0, atol=1e-7)
    # External contact particle p0 pushes particle +x -> object (body 0) feels -x, jaw (body 1) feels +x
    assert pf[0, 0] > 0.5, f"expected positive +x contact force on particle, got {pf[0]}"
    assert np.allclose(bf[0, :3], -pf[0], atol=1e-5)
    assert np.allclose(bf[1, :3], +pf[0], atol=1e-5)
    # Exact Newton 3rd law force balance: F_obj + F_jaw == 0
    assert np.allclose(bf[0, :3] + bf[1, :3], 0.0, atol=1e-5)
