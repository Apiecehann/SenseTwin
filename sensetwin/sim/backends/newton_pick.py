"""Single-owner, collision-free Newton scene for CPU feedback trials."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import warp as wp

from sensetwin.sim import upstream

Vector = tuple[float, float, float]
_ZERO = (0., 0., 0.)


def _positive(*values):
    limits = np.finfo(np.float32)
    if not all(limits.tiny <= x <= limits.max for x in values):
        raise ValueError("expected positive finite Newton parameters")


def vector(values):
    array = np.asarray(values, dtype=float)
    if array.shape != (3,) or not np.isfinite(array).all():
        raise ValueError("expected a finite world vector")
    return array


@dataclass(frozen=True)
class Motion:
    position: Vector
    velocity: Vector
    angular: Vector
    orientation: tuple[float, float, float, float]
    time: float
    step: int


def _motion(state, time, step):
    pose = state.body_q.numpy()[0].tolist()
    twist = state.body_qd.numpy()[0].tolist()
    if not np.isfinite([*pose, *twist, time]).all():
        raise ArithmeticError("nonfinite Newton motion")
    return Motion(
        tuple(pose[:3]), tuple(twist[:3]), tuple(twist[3:]),
        tuple(pose[3:]), time, step,
    )


@dataclass(frozen=True)
class _Checkpoint:
    state: Any
    motion: Motion
    acoustic: object


def _scene(mass, inertia, position):
    _positive(mass, inertia)
    builder = upstream.ModelBuilder(gravity=_ZERO)
    builder.add_body(
        mass=mass,
        inertia=wp.mat33(np.eye(3) * inertia),
        xform=wp.transform(wp.vec3(vector(position)), wp.quat_identity()),
    )
    model = builder.finalize(device="cpu")
    inverse = model.body_inv_inertia.numpy()[0]
    if not np.allclose(inverse * inertia, np.eye(3), rtol=1e-5):
        raise ValueError("inertia cannot be represented by Newton")
    return model


class FreePick:
    """Keep a single staged successor, identified by its motion object."""

    def __init__(
        self, mass, inertia, position=_ZERO, velocity=_ZERO,
        angular=_ZERO, acoustic=None,
    ):
        self._model = _scene(mass, inertia, position)
        state = self._model.state()
        state.body_qd.numpy()[0] = (*vector(velocity), *vector(angular))
        self._base = _Checkpoint(state, _motion(state, 0., 0), acoustic)
        self._pending = None

    @property
    def motion(self) -> Motion:
        return self._base.motion

    @property
    def acoustic(self):
        return self._base.acoustic

    def trial(self, dt, force=_ZERO, point=_ZERO) -> Motion:
        """Advance privately with the reaction to a load on the string."""
        if self._pending is not None:
            raise RuntimeError("finish the pending trial first")
        _positive(dt)
        reaction = -vector(force)
        arm = vector(point) - self.motion.position
        source = self._model.state()
        source.assign(self._base.state)
        source.clear_forces()
        source.body_f.numpy()[0] = (*reaction, *np.cross(arm, reaction))
        target = self._model.state()
        solver = upstream.SolverSemiImplicit(self._model, angular_damping=0.)
        solver.step(source, target, self._model.control(), None, dt)
        time = self.motion.time + dt
        if time <= self.motion.time:
            raise ArithmeticError("Newton clock failed to advance")
        motion = _motion(target, time, self.motion.step + 1)
        self._pending = (motion, target)
        return motion

    def _require(self, motion):
        if self._pending is None or motion is not self._pending[0]:
            raise RuntimeError("stale Newton trial")

    def discard(self, motion):
        self._require(motion)
        self._pending = None

    def commit(self, motion, successor):
        self._require(motion)
        self._base = _Checkpoint(self._pending[1], motion, successor)
        self._pending = None
