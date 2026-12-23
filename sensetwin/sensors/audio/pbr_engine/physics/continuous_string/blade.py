"""A rounded blade on the moving material strip of the first string."""

from dataclasses import dataclass

import numpy as np

from ..contact_field import Panel, Path
from .patch import History


def _frame(direction, axis):
    norm = np.linalg.norm(direction)
    if not norm > 0:
        raise ArithmeticError("singular blade contact")
    normal = direction/norm
    second = np.cross(normal, axis)
    length = np.linalg.norm(second)
    if not length > 1e-12:
        raise ArithmeticError("axial blade contact")
    second /= length
    return np.column_stack((np.cross(second, normal), second, normal))


@dataclass(frozen=True)
class Blade:
    nut_m: np.ndarray
    radius_m: float
    width_m: float

    def trace(self, bank, x):
        f = x/bank.law.length
        basis = bank.frames[0]
        n = len(bank.k)
        trace = np.zeros((3, 3*n+4))
        modes = basis[:, :, None]*np.sin(x*bank.k)
        trace[:, :-4] = modes.reshape(3, -1)
        trace[:, -4] = (f-1)*basis[:, 0]
        trace[:, -3:] = f*np.eye(3)
        return trace

    def bounds(self, bank, modal, tip):
        # Bound axial excursion over the polynomial, including both lifts.
        axis = bank.frames[0, :, 0]
        n = len(bank.k)
        travel = abs(modal[:, :n]).sum() + abs(modal[:, -4]).sum()
        travel += abs(modal[:, -3:] @ axis).sum()
        center = (tip[0]-self.nut_m) @ axis
        width = self.radius_m + travel + abs(tip[1:] @ axis).sum()
        r = self.radius_m
        a = r*np.floor((center-width)/r)
        b = r*np.ceil((center+width)/r)
        length = bank.law.length
        return (np.clip(a, 0., length-r), np.clip(b, r, length),
                -self.width_m/2, self.width_m/2)

    def panel(self, history, bank, interval, q, ends, tip):
        data = np.column_stack((q[:, 0].reshape(len(q), -1),
                                ends.nut, ends.bridge))
        modal = np.linalg.solve(history.matrix, data)
        marker = np.linalg.solve(history.matrix, tip)
        bounds = self.bounds(bank, modal, marker)
        axis = bank.frames[0, :, 0]

        def sample(x, y):
            trace = self.trace(bank, x)
            position = data @ trace.T + (self.nut_m + axis*x)
            diff = position-tip
            frame = _frame(diff[len(q)//2], axis)
            gap = np.linalg.norm(diff, axis=1)-self.radius_m
            normal = frame[:, 2]
            delta = (gap-diff @ normal)[:, None]*normal
            imposed = delta-tip + (self.nut_m + axis*x)
            common = position+y*frame[:, 1]
            return Path(np.linalg.solve(history.matrix, common),
                        trace, modal,
                        np.linalg.solve(history.matrix, imposed), frame)

        return Panel(*interval, 0, bounds, sample)


class Projection(History):
    def loads(self, result, bank):
        generalized = self.project(result)
        interior = np.zeros((len(generalized), *bank.shape))
        interior[:, 0] = generalized[:, :-4].reshape(interior[:, 0].shape)
        return interior, generalized[:, -4], generalized[:, -3:]


def input_work(result, drive):
    nodes = result.nodes
    speeds = drive(np.array([node.time_s for node in nodes])).speed
    return sum(n.weight_s*(n.force_n @ v) for n, v in zip(nodes, speeds))
