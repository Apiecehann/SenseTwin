"""Batch calibrated mechanisms by connected physical modal component."""

from dataclasses import dataclass

import numpy as np

from ..core.constants import SR
from ..physics.modal_patch import Trace
from ..physics.prefix_balance import Modal, Work
from .native_batch import PbrJobKind, make_job
from .native_interval import IntervalMeasurement, _prepare, _unpack
from .native_linear import _boundaries, _groups, _inputs, _local
from .shared_work import _array, _count


class Averaged(IntervalMeasurement):
    """Velocity and normalized acceleration averaged over accepted motion."""

    averaged = True


@dataclass
class Coupled:
    measurement: Averaged
    traces: dict
    external_j: dict


def _pickup(link, pickups, spans):
    for key, values in link.pickup.items():
        dest = pickups[:, spans[key]]
        dest[:] = link.scale[:, None] * _array(values, dest.shape)


def _fill(link, controls, pickups, spans):
    n = len(controls)
    _pickup(link, pickups, spans)
    params = (link.stiffness, link.shear, link.friction, link.preload_n)
    for column, values in zip(controls.T[:4], params, strict=True):
        column[:] = _array(values, np.shape(values))
    if link.movement is not None:
        controls[:, 4:] = link.scale * _array(link.movement, (n, 6))


def _pack(links, n, m, spans):
    p = len(links)
    pickups = np.zeros((p, 6, m))
    controls = np.zeros((p, n, 10))
    opening = np.empty((p, 10))
    for j, link in enumerate(links.values()):
        _fill(link, controls[j], pickups[j], spans)
        opening[j] = _array(link.initial(controls[j, 0]), (10,))
    return pickups, controls, opening


@dataclass
class _System:
    job: object
    spans: dict
    links: dict
    controls: np.ndarray
    values: np.ndarray
    prefixes: np.ndarray
    terminal: np.ndarray
    motion: np.ndarray

    def unpack(self, result, claims):
        measurement = result.measurement
        for i, (key, link) in enumerate(self.links.items()):
            trace = Trace.unpack(link, self.controls[i], self.values[i])
            result.traces[key] = trace
        for i, (key, span) in enumerate(self.spans.items()):
            r = self.prefixes[i]
            measurement.terminal[key] = self.terminal[:, span].copy()
            measurement.motion[key] = self.motion[span].copy()
            measurement.prefixes[key] = r
            result.external_j[key] = r[5]
            sources = _work(key, self.links, r[6:, -1])
            claims[key] = Modal(*r[[0, 2, 3], -1], sources)


def _work(bank, links, work):
    sources = {}
    for i, link in enumerate(links.values()):
        if bank in link.pickup:
            pair = sources.setdefault(link.event, np.zeros(2))
            pair += work[2*i:2*i+2]
    return tuple((event, Work(*pair)) for event, pair in sources.items())


def _system(keys, banks, links, n, forces, options):
    sizes = [len(banks[k].modes) for k in keys]
    spans = dict(zip(keys, _boundaries(sizes), strict=True))
    m, p = _count(sum(sizes)), _count(len(links))
    pickups, controls, first = _pack(links, n, m, spans)
    external = np.zeros((m, n))
    for k in forces.keys() & spans.keys():
        external[spans[k]] = _array(forces[k], external[spans[k]].shape)
    prefixes = np.empty((len(keys), 6 + 2*p, n))
    terminal = np.empty((2, m))
    motion = np.empty((m, n), complex)
    values = np.empty((p, n, 26))
    job = make_job(
        PbrJobKind.NONLINEAR_INTERVAL, n_modes=m, n_samples=n,
        n_banks=len(keys), n_links=p, sizes=np.array(sizes, "i"),
        forces=external, pickups=pickups, controls=controls, opening=first,
        prefixes=prefixes, terminal=terminal, motion=motion.view(float),
        traces=values, **_inputs(keys, banks, sizes), **options)
    return _System(job, spans, links, controls, values, prefixes, terminal,
                   motion)


def measure_nonlinear(batch, banks, links, samples, *, forces=None,
                      tolerance=1.e-3, max_depth=10, sample_rate=SR):
    """Each external force excludes all baseline loads supplied by links."""
    n = _count(samples)
    options = dict(sample_rate=sample_rate, tolerance=tolerance,
                   max_depth=_count(max_depth))
    forces = {} if forces is None else forces
    systems, isolated = _components(banks, links, n, forces, options)
    _validate(forces, banks, isolated, sample_rate)
    _submit(batch, systems, isolated)
    return _collect(banks, systems, isolated, n)


def _components(banks, links, n, forces, options):
    systems, isolated = [], {}
    for keys in _groups(banks, [links]):
        local = _local(links, set(keys))
        if not local:
            key, = keys
            isolated[key] = _prepare(key, banks[key], [{}], [n], n)
            continue
        systems.append(_system(keys, banks, local, n, forces, options))
    return systems, isolated


def _submit(batch, systems, isolated):
    batch.run([v.job for v in (*systems, *isolated.values()) if v.job])


def _validate(forces, banks, isolated, rate):
    if not forces.keys() <= banks.keys() - isolated.keys():
        raise ValueError("external loads must belong to a coupled bank")
    if isolated and rate != SR:
        raise ValueError("isolated playback requires audio rate")


def _collect(banks, systems, isolated, n):
    prior = _unpack(isolated, {}, 0, 0, n)
    result = Coupled(Averaged(*prior), {}, {})
    claims = dict(prior.banks)
    for group in systems:
        group.unpack(result, claims)
    rows = tuple((k, claims[k]) for k in banks)
    result.measurement = result.measurement._replace(banks=rows)
    return result
