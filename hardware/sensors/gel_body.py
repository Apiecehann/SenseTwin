"""One gel pad's slice of a Newton model: where its particles start, what it follows, and what a renderer reads.

:class:`GelPad` is what a pad became — an offset and a length into the model's particle buffer, the body row it follows,
and the two device arrays that make following a kernel launch rather than a host-side transform. Every write it makes is
one of the five kernels in :mod:`hardware.sensors.gel_attachment`, and the material its particles are made of is
:mod:`hardware.sensors.gel_material`'s.

**The solver is Newton's own, and this tier does not write one.** A volumetric soft body in this stack is
``newton.solvers.SolverVBD``, and the framework already reaches it: ``isaaclab_contrib``'s coupled MJWarp + VBD manager
is the in-tree manager a task names in its physics block (``CoupledMJWarpVBDSolverCfg``), and it builds the rigid solver,
the VBD solver and the ``CollisionPipeline`` that couples them. What was missing is the *body* — a task could name the
coupled manager but had no way to put a gel pad in it. That is this tier: ``builder.add_soft_mesh`` from the asset, and
the masks turned into material and attachment. The call that does it is
:func:`hardware.sensors.gel.add_gel_pad` (`docs/04-hardware` §14.1, §14.2).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import warp as wp

from hardware.sensors.gel_attachment import (
    GEL_ATTACHMENT_ASCENT,
    PAD_ATTACHMENT_PINNED,
    carry_frame_kernel,
    carry_kernel,
    carry_velocity_kernel,
    follow_kernel,
    hold_kernel,
    place_kernel,
    pose_matrix,
)
from hardware.sensors.pad import PadRig
from hardware.sensors.vbts import PadState

__all__ = [
    "GelPad",
]

@dataclass(frozen=True, slots=True)
class GelPad:
    """One pad's slice of a Newton model: where its particles start, what it follows, and what the renderer reads.

    What :func:`~hardware.sensors.gel.add_gel_pad` hands back and what a publisher holds: a model's particle buffer is
    every world's every soft body, so a pad is an offset and a length into it, and the *asset* is what says which of
    those particles are the coat and which are glued.

    Attributes:
        name: The pad's own name [-], which is its spec's.
        rig: The asset, kept because the coat and the markers are read off it every step.
        offset: The first particle index this pad owns in the model [-].
        count: How many particles it owns [-], which is the asset's vertex count.
        world: The Newton world this pad was added to [-], which is the environment it belongs to.
        bind: The body it follows, by name, or ``""`` for a pad the world holds.
        body_row: That body's row in the model's ``body_q`` [-], or ``-1`` for a pad that follows nothing.
        placement: ``(4, 4)`` where the pad sits in the body's frame [-], or ``None`` for a pad the world holds.
        placement_tf: The same placement as the transform a warp kernel is handed [-], or ``None``.
        frame0: ``(4, 4)`` where the pad was added in the **world** [-], which is the frame a pad that follows nothing
            is drawn at and the one a build is reproducible from.
        rest: ``(n, 3)`` the asset's vertices in the pad's own frame [m] as a warp array, or ``None``.
        stick: ``(n_stick,)`` the stick vertices' indices into ``rest`` as a warp array [-], or ``None``.
        previous: ``(1,)`` the pad's own frame as of the last placement or carry [-], or ``None`` for a pad that follows
            nothing. One transform on the device rather than a pose on the host, because the carry that reads it runs
            inside the physics' CUDA graph, where a host round trip is not available.
        delta: ``(1,)`` the rigid increment the last carry applied [-], or ``None`` likewise: scratch of one transform,
            kept on the pad because allocating per step inside a captured graph is not.
        young: The Young's modulus the material was converted from [Pa], or ``None`` when the material was stated
            directly; recorded so a measurement can say which number it belongs to.
        poisson: The Poisson ratio the material was converted from [-], or ``None`` likewise.
        attach: Which attachment holds this pad to its body [-], one of
            :data:`~hardware.sensors.gel_attachment.PAD_ATTACHMENTS`.
        anchors: ``(n_stick,)`` one massless particle per stick vertex, its index in the model [-], or ``None`` for a
            pinned pad — which has no anchors because its glued face is not a body.
        glue: ``(n_stick,)`` each anchored glue line's multiplier over its stiffness [m] (see :func:`hold_kernel`), or
            ``None`` for a pinned pad. On the device because the hold runs inside the physics' CUDA graph.
        glue_ke: The stiffness of one glue line [N/m], or ``0.0`` for a pinned pad.
        glue_ascent: How much of one sub-step's residual a glue multiplier takes up [-], or ``0.0`` for a pinned pad;
            see :data:`~hardware.sensors.gel_attachment.GEL_ATTACHMENT_ASCENT`.
    """

    name: str
    rig: PadRig
    offset: int
    count: int
    world: int = 0
    bind: str = ""
    body_row: int = -1
    placement: Any = None
    placement_tf: Any = None
    frame0: Any = None
    rest: Any = None
    stick: Any = None
    previous: Any = None
    delta: Any = None
    young: float | None = None
    poisson: float | None = None
    attach: str = PAD_ATTACHMENT_PINNED
    anchors: Any = None
    glue: Any = None
    glue_ke: float = 0.0
    glue_ascent: float = GEL_ATTACHMENT_ASCENT

    @property
    def slice(self) -> slice:
        """The particle buffer's own slice for this pad [-], which is what a reader indexes with."""
        return slice(self.offset, self.offset + self.count)

    @property
    def follows(self) -> bool:
        """Whether this pad is glued to a body of the model [-], i.e. whether there is anything to follow."""
        return self.body_row >= 0 and self.stick is not None

    def world_frame(self, pose: Any) -> np.ndarray:
        """Returns where this pad is in the world under the pose of the body it is glued to [-].

        The frame a renderer's ray grid is placed by, and the one quantity a pad has that its *vertices* do not carry:
        the deformed coat says what shape the gel has, and only the body's pose says where that shape is. A pad that
        follows nothing is drawn where it was added, and the pose it is handed is ignored — the world is not a body.

        Args:
            pose: The body's pose: a ``wp.transform`` or a ``(7,)`` position-then-quaternion row.

        Returns:
            ``(4, 4)`` the pad's transform in the world [-].
        """
        if self.placement is not None:
            return pose_matrix(pose) @ np.asarray(self.placement, dtype=np.float64)
        return np.asarray(self.frame0, dtype=np.float64)

    def follow(self, state: Any) -> bool:
        """Places this pad's stick vertices where its body's current pose carries them.

        The attachment half of the moving gel (see the module docstring), and the one write this tier makes into the
        solver's state that a pad cannot do without. It runs *before* the substeps of a physics step, so the gel is
        already in the right place when it is integrated.

        After a :meth:`carry` this is an exactness assertion rather than the mechanism: a carried pad's stick vertices
        are already on the frame, and this writes them there to the last bit. It stays because it is what ``stick``
        *means* — the glued face is on its frame at every step, whatever else happened to the gel.

        Args:
            state: A Newton state of the model this pad was added to.

        Returns:
            Whether anything was written; ``False`` for a pad the world holds.
        """
        if not self.follows:
            return False
        wp.launch(
            follow_kernel,
            dim=int(self.stick.shape[0]),
            inputs=[
                self.rest,
                self.stick,
                state.body_q,
                int(self.body_row),
                int(self.offset),
                self.placement_tf,
            ],
            outputs=[state.particle_q],
            device=state.particle_q.device,
        )
        return True

    def hold(self, state: Any) -> bool:
        """Holds an anchored pad's glue: advances its multipliers and writes the anchors its springs pull toward.

        The anchored counterpart of :meth:`follow`, and the write a run makes for it in place of the carry *and* the pin
        — one launch per sub-step, for the reason :func:`hold_kernel` gives: the multiplier is the dual of an augmented
        Lagrangian, one sub-step of it is what a seam can advance, and folding it into the anchor's own position is what
        keeps it off ``state.particle_f``, which the coupled manager zeroes inside the sub-step this runs before.

        A pinned pad has nothing here to hold — its glue is a boundary and not a force — so it is a no-op rather than an
        error, which is what lets a caller dispatch on the pad instead of on its attachment.

        Args:
            state: The Newton state the sub-step it belongs to is about to integrate; its ``particle_q`` is both read
                (at the glued vertices) and written (at the anchors).

        Returns:
            Whether anything was written; ``False`` for a pinned pad and for one the world holds.
        """
        if not self.follows or self.anchors is None:
            return False
        assert self.glue is not None, "an anchored pad carries one multiplier per glue line"
        wp.launch(
            hold_kernel,
            dim=int(self.stick.shape[0]),
            inputs=[
                self.rest,
                self.stick,
                self.anchors,
                self.glue,
                state.body_q,
                int(self.body_row),
                int(self.offset),
                self.placement_tf,
                float(self.glue_ascent),
            ],
            outputs=[state.particle_q],
            device=state.particle_q.device,
        )
        return True

    def _increment(self, state: Any) -> None:
        """Advances this pad's frame to the body's current pose and leaves the rigid increment in ``self.delta`` [-].

        The one launch :meth:`carry` and :meth:`carry_velocity` share: both need *how far the frame moved*, and they
        differ only in which half of the state it is written to. One thread, because a kernel that both read and wrote
        ``previous`` from every thread would have to rely on an order between them.
        """
        assert self.previous is not None and self.delta is not None, "a following pad carries with two transforms"
        wp.launch(
            carry_frame_kernel,
            dim=1,
            inputs=[state.body_q, int(self.body_row), self.placement_tf, self.previous],
            outputs=[self.delta],
            device=state.particle_q.device,
        )

    def carry(self, state: Any) -> bool:
        """Carries every vertex of this pad by the rigid increment its frame has moved since the last call.

        **The half of the attachment that a moving finger needs** (see the module docstring): a pad is glued, so the
        rigid part of its motion is the glue's, and only the deformation is the solver's. It runs every physics step,
        inside the same hook as :meth:`follow`, and it is what keeps a pad's reading a function of what it touches
        rather than of how fast the arm is moving.

        Two launches and no host work, because this runs inside the physics' CUDA graph: one transform on one thread
        (:func:`carry_frame_kernel`), then one vertex per thread (:func:`carry_kernel`).

        Args:
            state: A Newton state of the model this pad was added to.

        Returns:
            Whether anything was written; ``False`` for a pad the world holds.
        """
        if not self.follows:
            return False
        self._increment(state)
        wp.launch(
            carry_kernel,
            dim=int(self.count),
            inputs=[self.delta, int(self.offset)],
            outputs=[state.particle_q],
            device=state.particle_q.device,
        )
        return True

    def carry_velocity(self, state: Any, dt: float) -> bool:
        """Gives every vertex of this pad the velocity its frame's motion over ``dt`` implies.

        The attachment a coupling needs when the **solver** integrates the gel and its contact is read from the step the
        solver gave the particle: it writes :func:`carry_velocity_kernel`'s velocities instead of
        :meth:`carry`'s positions, so the rigid part of the pad's motion is produced by the solver's own predictor and
        the contact's relative translation sees it. The two are alternatives rather than a pair — a pad that is both
        teleported and advected moves twice — and a caller picks one per sub-step, not per step: the velocity is the
        frame's increment over the sub-step it is written for, so a write that outlives its sub-step is an increment
        the solver applies again.

        It is one launch more than :meth:`carry` and shares the frame increment with it, so a run that carries by
        velocity leaves ``previous`` advanced exactly once per sub-step.

        Args:
            state: A Newton state of the model this pad was added to.
            dt: The sub-step the increment covers [s]; zero writes nothing, because a velocity is per unit time.

        Returns:
            Whether anything was written; ``False`` for a pad the world holds and for a non-positive ``dt``.
        """
        if not self.follows or dt <= 0.0:
            return False
        self._increment(state)
        wp.launch(
            carry_velocity_kernel,
            dim=int(self.count),
            inputs=[self.delta, int(self.offset), float(1.0 / dt), state.particle_q],
            outputs=[state.particle_qd],
            device=state.particle_q.device,
        )
        return True

    def place(self, state: Any) -> bool:
        """Places **every** vertex of this pad, undeformed, where its body's current pose carries it.

        The one-shot a build needs (see :func:`place_kernel`), called once before the first physics step and again after
        any reset that teleports the body: without it the gel spans from where the builder put it to where the finger
        is, which is a stretched pad rather than a glued one. It re-arms :meth:`carry`, so the next carry measures its
        increment from the frame this seats the gel at.

        **And it drops an anchored pad's multipliers**, which is the same statement one level up: the dual a multiplier
        carries is the force that balances the load the gel was under at the *old* pose, and a teleport is not a load. A
        pad seated without this holds its first press with the previous episode's reaction.

        Args:
            state: A Newton state of the model this pad was added to.

        Returns:
            Whether anything was written; ``False`` for a pad the world holds.
        """
        if not self.follows:
            return False
        assert self.previous is not None, "a following pad records the frame it is placed at"
        if self.glue is not None:
            self.glue.zero_()
        wp.launch(
            place_kernel,
            dim=int(self.rest.shape[0]),
            inputs=[
                self.rest,
                state.body_q,
                int(self.body_row),
                int(self.offset),
                self.placement_tf,
                self.previous,
            ],
            outputs=[state.particle_q],
            device=state.particle_q.device,
        )
        return True

    def pad_state(self, particles: Any, pad_frame_value: Any) -> PadState:
        """Returns this pad's render state out of a model's particle buffer.

        The one gather the physics side costs a pad: the model's ``particle_q`` is every world's every soft body, so a
        pad is a slice of it, in the pad's own vertex order — which is the asset's order, because that is the order
        :func:`~hardware.sensors.gel.add_gel_pad` added them in.

        Args:
            particles: The model's particle positions: a ``(particle_count, 3)`` array, or a warp array — anything with
                a ``numpy()`` is read that way, because a warp array is what a Newton state holds and it has no
                ``__array__``.
            pad_frame_value: ``(4, 4)`` the pad's transform in the world [-].

        Returns:
            The state, float32, in world coordinates.

        Raises:
            ValueError: If the buffer is shorter than this pad's slice, which means it is not this model's.
        """
        if hasattr(particles, "numpy"):
            particles = particles.numpy()
        rows = np.asarray(particles, dtype=np.float32).reshape(-1, 3)
        vertices = rows[self.slice]
        if vertices.shape[0] != self.count:
            raise ValueError(
                f"pad {self.name!r} owns particles {self.offset}..{self.offset + self.count - 1} and only "
                f"{vertices.shape[0]} were read"
            )
        return self.state_of(vertices, pad_frame_value)

    def state_of(self, vertices: Any, pad_frame_value: Any) -> PadState:
        """Returns this pad's render state from vertices **already gathered for it**.

        The other half of :meth:`pad_state`, and the one a sensor uses: a sensor of a whole run reads every pad of every
        environment in one gather, so its own buffer is already this pad's vertices and slicing it again would take the
        second pad's slice out of the first pad's array.

        Args:
            vertices: ``(count, 3)`` this pad's body vertices [m], in world coordinates.
            pad_frame_value: ``(4, 4)`` the pad's transform in the world [-].

        Returns:
            The state, float32, in world coordinates.

        Raises:
            ValueError: If the array is not this pad's vertex count.
        """
        rows = np.asarray(vertices, dtype=np.float32).reshape(-1, 3)
        if rows.shape[0] != self.count:
            raise ValueError(
                f"pad {self.name!r} has {self.count} vertices and {rows.shape[0]} were handed to it; a pad's state is "
                f"one row per body vertex, gathered for this pad"
            )
        return PadState(pad_frame=np.asarray(pad_frame_value, dtype=np.float64), vertices=rows)
