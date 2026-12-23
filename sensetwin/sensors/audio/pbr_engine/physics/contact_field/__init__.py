"""Reversible distributed contact trials on candidate material motion."""

from dataclasses import dataclass, field

import numpy as np

from ..linear_response import _snapshot
from .loads import Mismatch, Target
from .local import Law, Path
from .mesh import Accuracy, Mesh
from .quadrature import Panel

__all__ = (
    "ContactField", "Panel", "Law", "Path", "Accuracy", "Target", "Mismatch",
)


@dataclass(frozen=True, eq=False)
class _State:
    past: tuple = ()
    cells: tuple = ()
    memory: dict = field(default_factory=dict)

    @property
    def storage(self):
        return sum(c.closing_j for c in self.cells)


def _transition(state, cells, tolerance):
    opening = sum(c.opening_j for c in cells)
    if not state.past:
        return opening
    if abs(opening-state.storage) > tolerance:
        raise ArithmeticError("remap changed stored energy")
    return state.storage


@dataclass(frozen=True, eq=False)
class Result:
    cells: tuple
    opening_j: float
    closing_j: float
    integral: np.ndarray
    residual_j: float
    target: Target | None
    impulse_residual: np.ndarray | None
    start: float
    end: float
    moment_order: int

    def generalized_moments(self):
        """Legendre moments on the whole trial, unnormalized, in seconds."""
        moments = np.zeros((self.moment_order+1, len(self.integral)-9))
        for node in self.nodes:
            x = 2*(node.time_s-self.start)/(self.end-self.start)-1
            basis = np.polynomial.legendre.legvander(x, self.moment_order)
            moments += node.weight_s*np.outer(basis, node.generalized)
        return _snapshot(moments)

    @property
    def nodes(self):
        return sorted(
            (node for c in self.cells for node in c.nodes),
            key=lambda node: node.time_s,
        )

    @property
    def linear_ns(self):
        return self.integral[:3]

    @property
    def angular_nms(self):
        if self.target is None:
            return self.integral[3:6]
        return self.integral[3:6]+self.target.couple

    @property
    def generalized_impulse(self):
        return self.integral[6:-3]

    @property
    def modal_j(self):
        return self.integral[-3]

    @property
    def imposed_j(self):
        return self.integral[-2]

    @property
    def heat_j(self):
        return self.integral[-1]


def _result(cells, opening, closing, panels, target, accuracy):
    integral = _snapshot(np.sum([c.integral for c in cells], axis=0))
    residual = integral[-3:].sum()+closing-opening
    if not abs(residual) <= accuracy.energy_j:
        raise ArithmeticError(f"unresolved interface work {residual:g} J")
    errors = None if target is None else target.verify(panels, integral)
    return Result(
        tuple(cells), opening, closing, integral, residual, target, errors,
        panels[0].start, panels[-1].end, accuracy.moment_order,
    )


class Trial:
    """Bind to Newton's proposed intervals before joint publication."""

    def __init__(self, field, state, result, token):
        self._field = field
        self._state = state
        self.result = result
        self._token = token
        self._old = field._state

    def commit(self, token=None):
        if self._field._pending is not self or token is not self._token:
            raise RuntimeError("stale contact trial")
        self._field._pending = None
        self._field._state = self._state

    def rollback(self):
        if self._field._state is self._state:
            self._field._state = self._old
            self._field._pending = None
        if self._field._pending is self:
            self._field._pending = None


class ContactField:
    """One material chart, with a single pending successor.

    Give sample closures immutable inputs for the entire contact lifetime.
    Pass the original Newton proposal as token for reversible publication.
    """

    def __init__(self, law, accuracy=Accuracy()):
        self._state = _State()
        self._pending = None
        self._law = law
        self._accuracy = accuracy

    def trial(self, panels, target=None, *, token=None):
        self._pending = None
        panels = tuple(panels)
        _require_panels(panels)
        mesh = Mesh(self._law, self._accuracy)
        tol = self._accuracy.energy_j
        state = self._state
        cells = []
        for panel in panels:
            past, current, memory = mesh.advance(
                state.past, panel, state.cells, state.memory,
            )
            initial = _transition(state, current, tol)
            if not cells:
                opening = initial
            cells.extend(current)
            state = _State(past, current, memory)
        result = _result(
            cells, opening, state.storage, panels, target, self._accuracy,
        )
        self._pending = Trial(self, state, result, token)
        return self._pending


def _require_panels(panels):
    if not panels:
        raise ValueError("expected material panels")
