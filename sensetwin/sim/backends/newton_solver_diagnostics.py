"""Host-only diagnostics for one eager MJWarp elliptic point solve."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PointSolve:
    rows: np.ndarray
    impulse: np.ndarray
    export_error: np.ndarray
    velocity: np.ndarray
    post_projection: np.ndarray
    inverse_inertia: np.ndarray
    reference: np.ndarray
    weight: np.ndarray
    state: np.ndarray
    reference_gap: np.ndarray
    applied_impulse: np.ndarray
    constraint_impulse: np.ndarray
    assembly_error: np.ndarray
    dynamics_error: np.ndarray
    iterations: int

    @property
    def midpoint_work(self):
        return self.impulse * (self.velocity + self.post_projection) / 2


def _world(array, world):
    return array.numpy()[world].astype(np.float64)


def _mass(model, data, world):
    """Unpack the lower triangle using MJWarp's own sparse indices."""
    counts = model.M_rownnz.numpy()
    columns = model.M_colind.numpy()
    rows = np.repeat(np.arange(len(counts)), counts)
    packed = _world(data.M, world)
    if packed.shape != rows.shape or np.any(columns > rows):
        raise ValueError("expected sparse lower triangle")
    mass = np.zeros((len(counts), len(counts)))
    mass[rows, columns] = packed
    return mass + np.tril(mass, -1).T


def _contact_count(data, contacts):
    count = int(data.nacon.numpy()[0])
    if count != contacts.rigid_contact_count.numpy()[0]:
        raise ValueError("solver and export counts differ")
    if count > min(data.naconmax, contacts.rigid_contact_max):
        raise ValueError("contact buffer overflow")
    return count


def _check_point(data, contacts, point):
    if point not in range(_contact_count(data, contacts)):
        raise ValueError("point outside live contacts")


def _world_id(data, point):
    world = int(data.contact.worldid.numpy()[point])
    if world not in range(data.nworld):
        raise ValueError("unknown world")
    return world


def _rows(data, world, point, count):
    if data.contact.dim.numpy()[point] != 3:
        raise ValueError("expected three contact axes")
    addresses = data.contact.efc_address.numpy()[point]
    rows = addresses[:3].copy()
    kinds = data.efc.type.numpy()[world, :count]
    ids = data.efc.id.numpy()[world, :count]
    matches = np.flatnonzero((kinds == 7) & (ids == point))
    if len(matches) != 3 or not np.array_equal(rows, matches):
        raise ValueError("missing or ambiguous elliptic contact rows")
    return rows


def _sparse_jacobian(efc, world, count, width, values):
    starts = efc.J_rowadr.numpy()[world, :count]
    lengths = efc.J_rownnz.numpy()[world, :count]
    columns = efc.J_colind.numpy()[world, 0]
    jac = np.zeros((count, width))
    for row, (start, size) in enumerate(zip(starts, lengths, strict=True)):
        span = slice(start, start + size)
        jac[row, columns[span]] = values[span]
    return jac


def _jacobian(data, world, count):
    jac = _world(data.efc.J, world)
    width = data.qvel.shape[1]
    if data.efc.J_rownnz.shape[1]:
        return _sparse_jacobian(data.efc, world, count, width, jac[0])
    if jac.ndim != 2 or jac.shape[1] < width:
        raise ValueError("expected dense constraint Jacobian")
    return jac[:count, :width]


def _export_error(data, contacts, point, impulse, dt):
    frame = _world(data.contact.frame, point)
    wrench = _world(contacts.force, point)
    # The solver frame acts on the second shape, the export on the first.
    return wrench * dt + np.pad(impulse @ frame, (0, 3))


def diagnose_point(solver, contacts, point, dt):
    """Read immediately after update_contacts, before advancing the solver.

    The projected velocity uses the solved Jacobian at the old geometry.
    The reference gap is J a - aref + force / D. A cone boundary can
    produce a nonzero gap even at convergence. Neither this gap nor the
    generalized force balance is a certified bound on point work.
    """
    data = solver.mjw_data
    _check_point(data, contacts, point)
    world = _world_id(data, point)
    count = int(data.nefc.numpy()[world])
    if count not in range(1, data.njmax + 1):
        raise ValueError("invalid live constraint count")
    rows = _rows(data, world, point, count)
    mass = _mass(solver.mjw_model, data, world)
    jac = _jacobian(data, world, count)
    local = jac[rows]
    force = _world(data.efc.force, world)[:count]
    impulse = force[rows] * dt
    acceleration = _world(data.qacc, world)
    smooth = _world(data.qfrc_smooth, world)
    constraint = _world(data.qfrc_constraint, world)
    reference = _world(data.efc.aref, world)[rows]
    weight = _world(data.efc.D, world)[rows]
    return PointSolve(
        rows=rows,
        impulse=impulse,
        export_error=_export_error(data, contacts, point, impulse, dt),
        velocity=_world(data.efc.vel, world)[rows],
        post_projection=local @ _world(data.qvel, world),
        inverse_inertia=local @ np.linalg.solve(mass, local.T),
        reference=reference,
        weight=weight,
        state=data.efc.state.numpy()[world, rows],
        reference_gap=local @ acceleration - reference + force[rows] / weight,
        applied_impulse=_world(data.qfrc_applied, world) * dt,
        constraint_impulse=constraint * dt,
        assembly_error=(jac.T @ force - constraint) * dt,
        dynamics_error=(mass @ acceleration - smooth - constraint) * dt,
        iterations=int(data.solver_niter.numpy()[world]),
    )


@dataclass(frozen=True)
class QuadraticComparison:
    force: np.ndarray
    work: np.ndarray
    residual: np.ndarray


def quadratic_comparison(solver, world, dt):
    """Solve a frozen quadratic model, conditional on its active set.

    The caller must check cone feasibility. The midpoint here assumes
    a constant acceleration, independent of the actual integrator.
    """
    data = solver.mjw_data
    count = int(data.nefc.numpy()[world])
    if count not in range(1, data.njmax + 1):
        raise ValueError("invalid live constraint count")
    if not np.all(data.efc.state.numpy()[world, :count] == 1):
        raise ValueError("requires all quadratic constraints")
    jac = _jacobian(data, world, count)
    mass = _mass(solver.mjw_model, data, world)
    smooth = _world(data.qfrc_smooth, world)
    weight = _world(data.efc.D, world)[:count]
    reference = _world(data.efc.aref, world)[:count]
    velocity = _world(data.efc.vel, world)[:count]
    hessian = mass + jac.T @ (weight[:, None] * jac)
    rhs = smooth + jac.T @ (weight * reference)
    acceleration = np.linalg.solve(hessian, rhs)
    projected = jac @ acceleration
    force = weight * (reference - projected)
    return QuadraticComparison(
        force=force,
        work=force * dt * (velocity + dt * projected / 2),
        residual=mass @ acceleration - smooth - jac.T @ force,
    )
