"""Acoustic DG spectral element volume and upwind boundary terms."""
from dataclasses import dataclass

import numpy as np

from ..core.constants import AIR_IMPEDANCE as Z, C_AIR as C


@dataclass
class Rate:
    derivative: np.ndarray
    ledger: np.ndarray
    ports: np.ndarray


def _volume(q, dq, axes, mesh, axis):
    """Strong derivative in coordinates moving with the mesh."""
    u = np.moveaxis(q, axis, 0)
    out = np.moveaxis(dq, axis, 0)
    length = np.diff(axes[axis])[:, None, None, None]
    slope = (u[1::2] - u[::2]) / length
    advect = mesh[axis][:, None, None, None]
    # Split ALE product preserves the moving quadrature energy identity.
    transport = (advect[:-1] + advect[1:]) * slope / 2
    out[::2] += transport
    out[1::2] += transport
    normal = axis + 1
    for block in (out[::2], out[1::2]):
        block[..., 0] -= C * slope[..., normal]
        block[..., normal] -= C * slope[..., 0]


def _star(trace, q, velocity, speed):
    """Incoming characteristic jump, transport and pressure trace."""
    n = trace.side
    normal = trace.axis + 1
    local = q[trace.face]
    p = local[..., 0]
    u = n * local[..., normal]
    opposite = np.roll(q[trace.reverse], n, axis=0)
    across = opposite[..., 0] + n * opposite[..., normal]
    target = Z * velocity + np.zeros_like(p)
    target[trace.drive] += Z * speed[trace.port]
    incoming = np.where(trace.air, across, p - u + 2 * target)
    incoming[trace.radiate] = 0
    jump = incoming - p - u
    return jump, p + jump / 2, target, opposite


def _transport(trace, out, local, opposite, factor, area):
    """Tangential velocity is stationary in the world frame."""
    useful = np.maximum(-factor, 0) * trace.air
    total = 0.
    for k in trace.tangent:
        j = k + 1
        delta = opposite[..., j] - local[..., j]
        out[..., j] += useful * delta
        total += np.sum(area * useful * delta**2)
    return total / (4 * Z * C)


def _port_flux(trace, rate, area, pressure, target, velocity):
    ijk = trace.drive
    w = area[0][ijk[1:]]
    load = w * pressure[ijk]
    np.add.at(rate.ports[0], trace.port, load)
    np.add.at(rate.ports[1], trace.port, w)
    np.add.at(rate.ports[2], trace.port, load * target[ijk] / Z)
    np.add.at(rate.ports[3], trace.port, load * velocity[:, 0, 0][ijk[0]])


def _boundary(trace, rate, area, pressure, target, velocity, local):
    """Independent work, swept volume transport and radiated power."""
    walls = ~(trace.air | trace.radiate)
    work = area * pressure * target / Z
    rate.ledger[0] += np.sum(work, where=walls)
    rate.ledger[1] += np.sum(area * pressure**2, where=trace.radiate) / Z
    rate.ledger[3] += np.sum(area * pressure * velocity, where=walls)
    if np.any(velocity):
        energy = pressure**2 + target**2
        for k in trace.tangent:
            energy += local[..., k + 1]**2
        swept = area * velocity * energy / (2 * Z * C)
        rate.ledger[4] -= np.sum(swept, where=walls)
    _port_flux(trace, rate, area, pressure, target, velocity)


def _surface(trace, rate, axes, mesh, q, speed):
    axis, n = trace.axis, trace.side
    local = np.moveaxis(q, axis, 0)
    out = np.moveaxis(rate.derivative, axis, 0)[trace.face]
    w = mesh[axis]
    edge = w[:-1] if n == 1 else w[1:]
    velocity = n * edge[:, None, None]
    length = np.diff(axes[axis])[:, None, None]
    jump, pressure, target, other = _star(trace, local, velocity, speed)
    correction = (C - velocity) * jump / length
    out[..., 0] += correction
    out[..., axis + 1] += n * correction
    area = trace.area(axes)
    loss = np.sum(area * (C - velocity) * jump**2) / (4 * Z * C)
    rate.ledger[2] += loss
    if np.any(velocity):
        rate.ledger[2] += _transport(
            trace, out, local[trace.face], other, 2 * velocity / length,
            area * length)
    _boundary(trace, rate, area, pressure, target, velocity,
              local[trace.face])


def flux(axes, mesh, q, speed, traces):
    """Use pressure units for all four wave variables."""
    result = Rate(np.zeros_like(q), np.zeros(5), np.zeros((4, len(speed))))
    for axis in range(3):
        _volume(q, result.derivative, axes, mesh, axis)
    for trace in traces:
        _surface(trace, result, axes, mesh, q, speed)
    return result
