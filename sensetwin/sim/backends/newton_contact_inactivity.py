"""Prove inactivity from the same MJWarp rows Newton just exported."""
import warp as wp

from .newton_contact_accumulator_geometry import (
    _record_invalid_normal, _row_is_valid,
)
from .newton_contact_accumulator_schema import F32, I32, V3


@wp.struct
class SolverEvidence:
    final_velocity_dt: F32
    claims: I32
    sequence: I32
    dimensions: I32
    iterations: I32
    nacon: I32
    world: I32
    frame: wp.array(dtype=wp.mat33)
    distance: F32
    margin: F32
    address: wp.array2d(dtype=wp.int32)
    nefc: I32
    constraint_id: wp.array2d(dtype=wp.int32)
    kind: wp.array2d(dtype=wp.int32)


def _checked(array, dtype, shape, device):
    if not isinstance(array, wp.array) or not array.ptr:
        raise TypeError
    if (array.dtype, array.shape, array.device) != (dtype, shape, device):
        raise ValueError
    return array


def _bind_contacts(view, data, device):
    contact = data.contact
    rows = data.naconmax
    columns = contact.efc_address.shape[1]
    if min(rows, columns) < 1:
        raise ValueError
    view.nacon = _checked(data.nacon, wp.int32, (1,), device)
    view.world = _checked(contact.worldid, wp.int32, (rows,), device)
    view.frame = _checked(contact.frame, wp.mat33, (rows,), device)
    view.distance = _checked(contact.dist, wp.float32, (rows,), device)
    view.margin = _checked(contact.includemargin, wp.float32, (rows,), device)
    view.address = _checked(
        contact.efc_address, wp.int32, (rows, columns), device)


def _bind_constraints(view, data, device):
    worlds = data.nworld
    columns = data.njmax
    shape = (worlds, columns)
    view.nefc = _checked(data.nefc, wp.int32, (worlds,), device)
    view.constraint_id = _checked(data.efc.id, wp.int32, shape, device)
    view.kind = _checked(data.efc.type, wp.int32, shape, device)


def _bind_solve(view, solver, sequence, claims):
    if sequence is None:
        return
    from newton.solvers import SolverMuJoCo

    if type(solver) is not SolverMuJoCo or solver.mjw_model.opt.cone != 1:
        return
    data = solver.mjw_data
    device = data.nacon.device
    view.dimensions = _checked(
        data.contact.dim, wp.int32, (data.naconmax,), device)
    view.iterations = _checked(
        data.solver_niter, wp.int32, (data.nworld,), device)
    view.sequence = _checked(sequence, wp.int32, (1,), device)
    view.claims = claims
    view.final_velocity_dt = _final_velocity(solver, data)


def _final_velocity(solver, data):
    from mujoco_warp import IntegratorType as Mode

    opt = solver.mjw_model.opt
    modes = (Mode.EULER, Mode.IMPLICIT, Mode.IMPLICITFAST)
    arrays = data.qpos, data.qvel, opt.timestep
    if solver.use_mujoco_cpu or opt.integrator not in modes:
        return None
    if {a.dtype for a in arrays} == {wp.float32}:
        return opt.timestep
    return None


def solver_evidence(solver, sequence=None, claims=None):
    """Borrow device buffers only for this solved export."""
    try:
        data = solver.mjw_data
        view = SolverEvidence()
        _bind_contacts(view, data, data.nacon.device)
        _bind_constraints(view, data, data.nacon.device)
        _bind_solve(view, solver, sequence, claims)
        return view
    except (AttributeError, IndexError, TypeError, ValueError):
        return None


def launch_evidence(view, device, capacity):
    if view is None or view.nacon.device != device:
        return SolverEvidence()
    if view.world.shape[0] > capacity:
        return SolverEvidence()
    return view


@wp.func
def _same_world(view: SolverEvidence, world: int, a: int, b: int):
    if world < 0 or world >= view.nefc.shape[0]:
        return False
    return max(a, b) == world and (min(a, b) == -1 or a == b)


@wp.func
def _separated(distance: float, margin: float):
    return wp.isfinite(distance) and wp.isfinite(margin) and distance >= margin


@wp.func
def _unassigned(view: SolverEvidence, i: int):
    for column in range(view.address.shape[1]):
        if view.address[i, column] != -1:
            return False
    return True


@wp.func
def _excludes_row(kind: int, object_id: int, i: int):
    # MuJoCo mjtConstraint 0..4 identify non-contact objects. Types 5..7
    # identify frictionless, pyramidal and elliptic contacts respectively.
    if kind < 0 or kind > 7:
        return False
    return kind < 5 or object_id != i


@wp.func
def _unreferenced(view: SolverEvidence, world: int, i: int):
    for j in range(view.nefc[world]):
        if not _excludes_row(
            view.kind[world, j], view.constraint_id[world, j], i
        ):
            return False
    return True


@wp.func
def _live_row(view: SolverEvidence, i: int, count: int):
    if i >= count or count > view.world.shape[0]:
        return False
    return count == view.nacon[0]


@wp.func
def _inactive(view: SolverEvidence, i: int, world: int):
    count = view.nefc[world]
    if count < 0 or count > view.kind.shape[1]:
        return False
    if not (view.frame[i] == wp.mat33()):
        return False
    return (_separated(view.distance[i], view.margin[i])
            and _unassigned(view, i) and _unreferenced(view, world, i))


@wp.func
def _inactive_export(
    view: SolverEvidence, i: int, count: int, a: int, b: int,
    worlds: I32, normal: wp.vec3, wrench: wp.spatial_vector,
):
    if not _live_row(view, i, count):
        return False
    if not (normal == wp.vec3() and wrench == wp.spatial_vector()):
        return False
    world = view.world[i]
    return (_same_world(view, world, worlds[a], worlds[b])
            and _inactive(view, i, world))


@wp.func
def check_invalid(
    view: SolverEvidence, i: int, count: int,
    normal: wp.vec3, wrench: wp.spatial_vector,
    shapes_a: I32, shapes_b: I32, worlds: I32,
    invalid_count: I32, first_row: I32, first_world: I32,
    first_a: I32, first_b: I32, first_normal: V3,
):
    a = shapes_a[i]
    b = shapes_b[i]
    if _row_is_valid(i, count, a, b) == 0:
        return
    if _inactive_export(view, i, count, a, b, worlds, normal, wrench):
        return
    _record_invalid_normal(
        i, count, normal, shapes_a, shapes_b, worlds, invalid_count,
        first_row, first_world, first_a, first_b, first_normal)
