"""Mass-normalized vented body and its balanced installed reference."""

from dataclasses import dataclass

import numpy as np

from ...core.constants import RHO_AIR
from ..cavity_modes import CavityModes, CavityState, Port
from ..string_bridge import Load
from ..string_mesh import Body, require
from .instrument import BridgePort
from .physical import ModalBody
from .reduce import solve_modes
from .soundbox_ritz import Plates


@dataclass(frozen=True)
class Reduction:
    modal: ModalBody
    area: np.ndarray
    volume: float
    trace: np.ndarray

    def load(self):
        mean = np.array([1 / np.sqrt(self.volume)])
        wall = Port("wall", self.area[0], mean)
        vent = Port("aperture", self.area[1], mean)
        modes = CavityModes([0.], (wall, vent))
        return Load(CavityState(modes), self.trace.copy())


def reduce_box(box, *, degree, cutoff_hz, vent_length, vent_decay):
    material = box.wood
    require(0 <= material.poisson < .5, "invalid Poisson ratio")
    require(0 <= material.loss < np.inf, "invalid wood loss")
    positive = [box.top, box.back, box.depth, box.wall, box.radius,
                box.support, box.wall_modulus, material.density,
                material.modulus, vent_length, cutoff_hz]
    require(np.min(positive) > 0, "invalid soundbox")
    require(np.isfinite(positive).all(), "nonfinite soundbox")
    require(0 <= vent_decay < np.inf, "invalid vent loss")
    require(degree >= 2, "missing bending coordinates")
    plates = Plates(box, degree)
    mass, stiffness, flow, area, volume = plates.matrices()
    modes = solve_modes(mass, stiffness, np.eye(len(mass)))
    keep = modes.frequency_hz <= cutoff_hz
    require(keep.any(), "empty soundbox basis")
    vectors = modes.vectors[:, keep]
    omega = np.sqrt(modes.omega2[keep])
    dry = Body(np.r_[omega, 0.], np.r_[omega * material.loss / 2,
                                      vent_decay])
    saddle = plates.saddle()
    xyz = saddle @ vectors[:saddle.shape[1]]
    port = BridgePort("bridge", np.pad(xyz, ((0, 0), (0, 1))))
    aperture = np.pi * box.radius**2
    plug = 1 / np.sqrt(RHO_AIR * aperture * vent_length)
    trace = np.zeros((2, len(omega) + 1))
    trace[0, :-1] = flow @ vectors / area
    trace[1, -1] = -plug
    areas = np.array([area, aperture])
    for array in (dry.omega, dry.decay_per_s, port.trace, trace, areas):
        array.setflags(write=False)
    return Reduction(ModalBody("soundbox", dry, (port,)), areas,
                     volume, trace)


@dataclass(frozen=True)
class Reference:
    displacement: np.ndarray
    saddle_m: np.ndarray
    take_up_m: np.ndarray


def equilibrium(instrument, frame):
    """Recover the unloaded origin from installed geometry and tensions."""
    strings = instrument.strings
    bridge = strings[0].bridge
    axes = np.stack([s.bridge[0] for s in strings])
    tension = np.array([s.preload_n for s in strings])
    require(np.all(tension > 0), "slack string at rest")
    force = -tension @ axes
    stiffness = instrument.body.omega**2
    q = np.zeros_like(force)
    q[:-1] = force[:-1] / stiffness[:-1]
    cavity, = instrument.loads
    flow = cavity.state.modes.area_m2 @ cavity.trace
    q[-1] = -(flow[:-1] @ q[:-1]) / flow[-1]
    compliance = [s.length_m / s.axial_rigidity_n for s in strings]
    wind = tension * compliance - axes @ q
    require(np.all(np.isfinite(wind)), "invalid bridge equilibrium")
    return Reference(q, frame.T @ bridge @ q, wind)
