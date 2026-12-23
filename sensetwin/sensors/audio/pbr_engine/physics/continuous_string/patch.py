"""Motion and force traces for a translating pick on one material strip."""

from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import legvander

from ..contact_field import Panel, Path


@dataclass(frozen=True)
class Strip:
    bounds: tuple
    frame: np.ndarray
    string: int = 0
    slope: float = 0.

    def trace(self, fields, x):
        trace = np.zeros((3, fields.size+1))
        modes = fields.parts(trace[:, :-1])
        modes[:, self.string] = np.eye(3)[:, :, None]*np.sin(x*fields.k)
        trace[1, -2] = x / fields.law.length
        trace[0, -1] = trace[1, -2]-1
        return trace

    def panel(self, fields, times, modal, imposed):
        a, b, _, _ = self.bounds
        if not 0 <= a < b <= fields.law.length:
            raise ValueError("pick outside string")
        if not 0 <= self.string < fields.count:
            raise ValueError("missing string")
        frame = self.frame.copy()

        def sample(x, y):
            trace = self.trace(fields, x)
            position = modal @ trace.T
            position[0] += [x, 0., 0.]
            position[0] += frame[:, 1]*y
            relative = imposed.copy()
            relative[0] += frame[:, 2]*self.slope*(x-(a+b)/2)
            return Path(position, trace, modal, relative, frame)

        return Panel(*times, self.string, self.bounds, sample)


class History:
    """Interpolate the displacement and L2 project the traction in time."""

    def __init__(self, nodes):
        self.knots = np.r_[0., nodes, 1.]
        self.matrix = np.vander(self.knots, increasing=True)
        degree = len(nodes)-1
        basis = legvander(2*nodes-1, degree)
        self.evaluate = basis*(2*np.arange(len(nodes))+1)

    def panel(self, strip, fields, times, motion, drive):
        if drive.position.shape != (len(motion), 3):
            raise ValueError("expected world pick translations")
        modal = np.column_stack((motion, drive.nut))
        coefficients = np.linalg.solve(self.matrix, modal)
        imposed = np.linalg.solve(self.matrix, -drive.position)
        return strip.panel(fields, times, coefficients, imposed)

    def project(self, result):
        moments = result.generalized_moments()
        if len(moments) != self.evaluate.shape[1]:
            raise ValueError("contact moment order must equal stage count - 1")
        return self.evaluate @ moments/(result.end-result.start)
