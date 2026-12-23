"""Private copies of the mutable single-state Newton/MJWarp solve."""

from copy import copy
from dataclasses import dataclass

import newton
from newton.solvers import SolverMuJoCo
import warp as wp


def _arrays(owner):
    return {
        k: a for k, a in vars(owner).items() if isinstance(a, wp.array)
    }


def _fork(owner):
    other = copy(owner)
    for key, array in _arrays(owner).items():
        setattr(other, key, wp.clone(array))
    return other


def _with_namespaces(owner):
    other = _fork(owner)
    for key, value in vars(owner).items():
        if isinstance(value, newton.Model.AttributeNamespace):
            setattr(other, key, _fork(value))
    return other


def _transfer(target, source):
    for key, value in _arrays(source).items():
        wp.copy(getattr(target, key), value)


def _transfer_namespaces(target, source):
    _transfer(target, source)
    for key, value in vars(source).items():
        if isinstance(value, newton.Model.AttributeNamespace):
            _transfer(getattr(target, key), value)


def _solver_copy(solver):
    other = copy(solver)
    other._contact_tid_to_cid = wp.clone(solver._contact_tid_to_cid)
    other._last_contact_generation = wp.clone(solver._last_contact_generation)
    other._last_nacon_count = wp.clone(solver._last_nacon_count)
    data = solver.mjw_data
    other.mjw_data = _fork(data)
    other.mjw_data.contact = _fork(data.contact)
    other.mjw_data.efc = _fork(data.efc)
    other.mjw_model = copy(solver.mjw_model)
    other.mjw_model.opt = _fork(solver.mjw_model.opt)
    return other


def _transfer_solver(target, source):
    # The inverse mapping may be allocated lazily at the first step.
    target.newton_shape_to_mjc_geom = source.newton_shape_to_mjc_geom
    wp.copy(target._contact_tid_to_cid, source._contact_tid_to_cid)
    wp.copy(target._last_contact_generation, source._last_contact_generation)
    wp.copy(target._last_nacon_count, source._last_nacon_count)
    _transfer(target.mjw_data, source.mjw_data)
    _transfer(target.mjw_data.contact, source.mjw_data.contact)
    _transfer(target.mjw_data.efc, source.mjw_data.efc)
    _transfer(target.mjw_model.opt, source.mjw_model.opt)
    model = source.mjw_model
    target.mjw_model.sensor_rne_postconstraint = (
        model.sensor_rne_postconstraint
    )
    target._step = source._step
    target._last_rigid_contact_max = source._last_rigid_contact_max
    target._last_naconmax = source._last_naconmax


def _validate(solver, pipeline):
    if type(solver) is not SolverMuJoCo:
        raise TypeError("Newton trials require SolverMuJoCo")
    if any((solver.use_mujoco_cpu, solver._use_mujoco_contacts,
            solver.enable_sleeping)):
        raise ValueError("trials require MJWarp with external contacts")
    _validate_pipeline(solver.model, pipeline)


def _validate_pipeline(model, pipeline):
    if not isinstance(pipeline, newton.CollisionPipeline):
        raise TypeError("trials require the Newton collision pipeline")
    if any((pipeline.model is not model, model.particle_count,
            pipeline._matching_enabled, pipeline._speculative_enabled,
            pipeline.requires_grad, model.device.is_capturing)):
        raise ValueError("expected matching rigid collision pipeline")


def _identity(target, source):
    # Newton keys the fast path on the generation array's object identity.
    previous = source.solver._last_contacts_id
    if previous == id(source.contacts.contact_generation):
        previous = id(target.contacts.contact_generation)
    target.solver._last_contacts_id = previous


def _contacts_copy(source):
    # IsaacLab can enlarge the buffer beyond the pipeline's estimate.
    # Keep both count views tied to the private collision kernel counters.
    contacts = _with_namespaces(source)
    contacts.rigid_contact_count = contacts.contact_counters[0:1]
    contacts.soft_contact_count = contacts.contact_counters[1:2]
    return contacts


@dataclass
class Solve:
    solver: SolverMuJoCo
    state: newton.State
    control: newton.Control
    contacts: newton.Contacts
    pipeline: newton.CollisionPipeline

    def validate(self):
        _validate(self.solver, self.pipeline)
        if not isinstance(self.contacts, newton.Contacts):
            raise TypeError("expected external Newton contacts")
        capacity = self.contacts.rigid_contact_max
        if self.pipeline.deterministic and capacity != (
            self.pipeline.rigid_contact_max
        ):
            raise ValueError("contact capacity mismatch")

    def fork(self):
        private = Solve(
            _solver_copy(self.solver), _with_namespaces(self.state),
            _with_namespaces(self.control), _contacts_copy(self.contacts),
            self.pipeline,
        )
        _identity(private, self)
        return private

    def adopt(self, other):
        _transfer_solver(self.solver, other.solver)
        self.state.assign(other.state)
        _transfer_namespaces(self.contacts, other.contacts)
        _identity(self, other)
        wp.synchronize_device(self.solver.model.device)
