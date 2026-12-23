"""Check joint evolution on a common observation clock."""

from dataclasses import dataclass

import numpy as np

from .audit import _event_delta
from .trial import Unresolved


@dataclass(frozen=True)
class Limits:
    displacement_m: float = 1e-6
    velocity_m_s: float = 1e-3
    force_n: float = 1e-3
    work_j: float = 1e-13
    work_relative: float = 1e-5
    event_s: float = 1e-9
    pressure_pa: float = 1e-9
    pressure_relative: float = .001
    phase_rad: float = .001
    strain: float = 1e-5

    def __post_init__(self):
        values = np.array(list(vars(self).values()))
        if not np.all(np.isfinite(values) & (values > 0)):
            raise ValueError("positive finite limits required")


def _ratio(a, b, absolute, relative):
    return np.linalg.norm(a-b)/(absolute + relative*np.linalg.norm(b))


def _material(a, b):
    """Compare sine fields with absent higher coefficients set to zero."""
    if a.shape[:-1] != b.shape[:-1]:
        raise ValueError("incompatible material fields")
    coarse, fine = sorted((a, b), key=lambda x: x.shape[-1])
    delta = fine.copy()
    delta[..., :coarse.shape[-1]] -= coarse
    return np.linalg.norm(delta)/np.sqrt(2)


def _works(steps):
    return np.array([[s.pick_j, s.nut_j, s.bridge_j, s.port_j,
                      s.drag_j, s.contact.heat_j, s.wet.loss_j,
                      s.wet.air_step.work_j, *s.change_j]
                     for s in steps])


def _forces(step):
    pick = step.contact.linear_ns
    dt = step.contact.end-step.contact.start
    return np.r_[step.saddle_n, pick/dt]*dt


def _touches(steps):
    groups = zip(*(s.events for s in steps), strict=True)
    return tuple(np.array(sum(parts, ())) for parts in groups)


@dataclass(frozen=True)
class Sample:
    time: float
    q: np.ndarray
    v: np.ndarray
    saddle: np.ndarray
    force: np.ndarray
    work: np.ndarray
    strain: float
    events: tuple
    loaded: bool
    pressure: np.ndarray
    residual: np.ndarray
    scale: float


def measure(model, steps, probes):
    state = steps[-1].state
    b = state.box
    saddle = model.box.saddle
    edge = np.stack((saddle @ b.q, saddle @ b.v))
    dt = state.time-steps[0].contact.start
    force = sum(map(_forces, steps))/dt
    residual = np.array([s.residuals() for s in steps])
    pressure, _ = model.box.air.observe(b.air, probes)
    return Sample(state.time, state.q, state.v, edge, force,
                  _works(steps).sum(0), max(s.strain for s in steps),
                  _touches(steps), any(s.contact.nodes for s in steps),
                  pressure, abs(residual).sum(0),
                  sum(s.scale() for s in steps))


def _events(a, b):
    if a.loaded != b.loaded:
        return np.inf
    tracks = zip(a.events, b.events, strict=True)
    return max(_event_delta(x, y, [a.time]) for x, y in tracks)


def _work(a, b, limits):
    scale = limits.work_j + limits.work_relative*abs(b)
    return np.max(abs(a-b)/scale)


def local(a, b, limits):
    edge = np.linalg.norm(a.saddle-b.saddle, axis=1)
    bound = edge*np.sqrt(len(b.q)/3)
    return dict(
        displacement=(_material(a.q, b.q)+bound[0])/limits.displacement_m,
        velocity=(_material(a.v, b.v)+bound[1])/limits.velocity_m_s,
        force=abs(a.force-b.force).max()/limits.force_n,
        work=_work(a.work, b.work, limits),
        strain=abs(a.strain-b.strain)/limits.strain,
        transitions=_events(a, b)/limits.event_s,
    )


def _phase(a, b, floor):
    if len(b) < 2:
        return 0.
    spectrum = np.fft.rfft(b, axis=0)
    peak = np.unravel_index(abs(spectrum[1:]).argmax(), spectrum[1:].shape)
    ref = spectrum[1:][peak]
    if abs(ref) <= floor*len(b):
        return 0.
    return abs(np.angle(np.fft.rfft(a, axis=0)[1:][peak]*ref.conj()))


def balance(samples):
    scale = 1e-13+1e-10*sum(s.scale for s in samples)
    residual = sum(s.residual for s in samples)
    if not residual.sum() <= min(scale, 1e-10):
        raise Unresolved(f"work residuals {residual} J, limit {scale} J")


def compare(coarse, fine, limits=Limits()):
    errors = [local(a, b, limits) for a, b in zip(coarse, fine, strict=True)]
    report = {key: np.max([e[key] for e in errors]) for key in errors[0]}
    a = np.stack([s.pressure for s in coarse])
    b = np.stack([s.pressure for s in fine])
    floor = limits.pressure_pa
    report["pressure"] = _ratio(a, b, floor, limits.pressure_relative)
    report["phase"] = _phase(a, b, floor)/limits.phase_rad
    report["signed_work"] = _work(sum(s.work for s in coarse),
                                   sum(s.work for s in fine), limits)
    return report
