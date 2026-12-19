"""Prove an inactive MJWarp contact can be omitted from acoustic capture."""
from dataclasses import replace
from operator import attrgetter
from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

from sensetwin.sim.backends import newton_contact_snapshot as snapshot
from sensetwin.sim.backends.newton_contact_inactivity import solver_evidence
from tests.sim import test_newton_contact_accumulator_staging as staging
from tests.sim import test_newton_contact_snapshot as latest
from tests.sim.test_newton_contact_accumulator import (
    _accumulator, _contacts, _state,
)
from tests.sim.test_newton_contact_accumulator_substeps import (
    _accumulator as recording_accumulator,
)


ZERO = (0, 0, 0)
EMPTY = ZERO + ZERO
LOADED = (0, 0, 10, 0, 0, 0)


def _solver(count=1, world=7, device="cpu"):
    def full(shape, value=0, dtype=wp.int32):
        return wp.full(shape, value, dtype=dtype, device=device)

    contact = SimpleNamespace(
        worldid=full(4, world), frame=full(4, 0, wp.mat33),
        dist=full(4, 0.125, wp.float32),
        includemargin=full(4, 0.125, wp.float32),
        efc_address=full((4, 10), -1),
    )
    efc = SimpleNamespace(
        id=full((8, 3)), type=full((8, 3), 6),
        force=full((8, 3), 0, wp.float32),
    )
    data = SimpleNamespace(
        nacon=full(1, count), nefc=full(8), contact=contact, efc=efc,
        naconmax=4, nworld=8, njmax=3,
    )
    return SimpleNamespace(mjw_data=data)


@pytest.mark.parametrize("explicit", [True, False])
def test_reads_exporting_solver_after_contact_update(monkeypatch, explicit):
    recorder, manager = latest._recorder()
    source = latest._contacts(force=EMPTY)
    source.rigid_contact_normal.zero_()
    rigid = SimpleNamespace()

    def export(contacts, state):
        latest._update_contacts([], "rigid", source, contacts, state)
        rigid.mjw_data = _solver(world=0).mjw_data

    rigid.update_contacts = export
    manager._solver = _solver(count=0)
    manager._entry_solvers = {} if explicit else {"rigid": rigid}
    monkeypatch.setattr(snapshot, "resolve_symbol", lambda _: (manager,))
    solver = rigid if explicit else None
    snapshot.capture_solved_contacts(latest._state(), 0.01, solver=solver)
    drain = recorder.read_acoustic_summary(0.01)
    assert drain.invalid_contact_normals == 0
    assert drain.summaries == ()
    with pytest.raises(ValueError, match="normal must have unit length"):
        latest._read(recorder, manager)


def _capture(accumulator, contacts, solver):
    accumulator.capture(
        contacts, _state(), dt=0.01, state_post=_state(),
        evidence=solver_evidence(solver))


def _single(solver, wrench=EMPTY, normal=ZERO):
    accumulator = _accumulator()
    contacts = _contacts([(1, 0)], [wrench], [normal])
    _capture(accumulator, contacts, solver)
    drain = accumulator.read_summary()
    accumulator.close()
    return drain


def _assert_rejected(drain):
    assert drain.invalid_contact_normals == 1
    assert drain.first_invalid_contact_row == 0
    assert drain.first_invalid_contact_world == 7
    assert drain.first_invalid_contact_shape0 == 0
    assert drain.first_invalid_contact_shape1 == 1
    assert drain.summaries == drain.impact_runs == ()


def test_missing_proof_preserves_rejection():
    _assert_rejected(_single(None))
    _assert_rejected(_single(SimpleNamespace()))
    solver = _solver()
    del solver.mjw_data.efc.id
    _assert_rejected(_single(solver))


@pytest.mark.parametrize("field, index, value", [
    ("nacon", 0, 0), ("nacon", 0, 2), ("nacon", 0, 5),
    ("nefc", 7, -1), ("nefc", 7, 4),
    ("contact.worldid", 0, -1), ("contact.worldid", 0, 6),
    ("contact.worldid", 0, 8),
    ("contact.dist", 0, 0.124), ("contact.dist", 0, np.inf),
    ("contact.dist", 0, np.nan), ("contact.includemargin", 0, -np.inf),
    ("contact.includemargin", 0, np.nan),
    ("contact.frame", (0, 2, 2), 1e-20),
    ("contact.frame", (0, 1, 0), np.nan),
    ("contact.efc_address", (0, 9), 0),
    ("contact.efc_address", (0, 3), -2),
])
def test_inconclusive_row_rejected(field, index, value):
    solver = _solver()
    attrgetter(field)(solver.mjw_data).numpy()[index] = value
    _assert_rejected(_single(solver))


@pytest.mark.parametrize("axis", range(6))
@pytest.mark.parametrize("value", [1e-20, np.nan, -np.inf])
def test_every_wrench_component_must_be_exactly_zero(axis, value):
    wrench = list(EMPTY)
    wrench[axis] = value
    _assert_rejected(_single(_solver(), wrench))


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_zero_frame_cannot_excuse_nonfinite_exported_normal(value):
    _assert_rejected(_single(_solver(), normal=(0, 0, value)))


@pytest.mark.parametrize("kind", [5, 6, 7])
@pytest.mark.parametrize("load", [0, 25])
def test_reverse_constraint_rejects_only_matching_global_row(kind, load):
    solver = _solver(count=2)
    data = solver.mjw_data
    data.nefc.numpy()[7] = 2
    data.efc.type.numpy()[7, 0] = 0
    data.efc.type.numpy()[7, 1] = kind
    data.efc.id.numpy()[7, 1] = 1
    data.efc.force.numpy()[7, 1] = load
    contacts = _contacts([(0, 1)] * 2, [EMPTY] * 2, [ZERO] * 2)
    accumulator = _accumulator()
    _capture(accumulator, contacts, solver)
    drain = accumulator.read_summary()
    assert drain.invalid_contact_normals == 1
    assert drain.first_invalid_contact_row == 1
    assert drain.summaries == drain.impact_runs == ()
    accumulator.close()


def test_ignore_unrelated_world_noncontact_and_stale_tail():
    solver = _solver()
    data = solver.mjw_data
    data.contact.dist.fill_(0.25)
    data.nefc.numpy()[6:8] = [3, 1]
    data.efc.type.numpy()[7, 0] = 3
    data.efc.force.fill_(10.0)
    assert _single(solver).invalid_contact_normals == 0


def test_matching_counts_past_capacity_cannot_prove_inactivity():
    contacts = _contacts([(0, 1)], [EMPTY], [ZERO])
    contacts.rigid_contact_count.fill_(5)
    accumulator = _accumulator()
    _capture(accumulator, contacts, _solver(count=5))
    _assert_rejected(accumulator.read_summary())
    accumulator.close()


def test_valid_zero_load_point_still_establishes_occupancy():
    drain = _single(_solver(), normal=(0, 0, 1))
    assert drain.summaries[0].occupied_substeps == 1
    assert drain.summaries[0].normal_impulse_ns == 0
    assert drain.impact_runs == ()


def _interval(accumulator, omitted):
    for active in (False, True, False, True, False):
        forces = [EMPTY] * omitted + [LOADED] * active
        normals = [ZERO] * omitted + [(0, 0, -1)] * active
        count = len(forces)
        contacts = _contacts([(0, 1)] * count, forces, normals)
        _capture(accumulator, contacts, _solver(count))
    return accumulator.read_summary()


def test_repeated_omissions_match_empty_steps_across_drains():
    actual = recording_accumulator()
    baseline = recording_accumulator()
    for sample in range(3):
        actual.seek(sample * 0.05, sample)
        baseline.seek(sample * 0.05, sample)
        result = _interval(actual, 2)
        expected = _interval(baseline, 0)
        assert result.substep_count == 5
        assert result.summaries[0].occupied_substeps == 2
        assert len(result.impact_runs) == 2
        assert replace(result, substep_forces=None) == replace(
            expected, substep_forces=None)
        for name, values in expected.substep_forces.arrays.items():
            np.testing.assert_array_equal(
                result.substep_forces.arrays[name], values)
    actual.close()
    baseline.close()


@pytest.mark.skipif(not wp.get_cuda_devices(), reason="CUDA device required")
def test_graph_replay_reads_current_solver_arrays():
    device = "cuda:0"
    accumulator = staging._accumulator(device)
    contacts = staging._contacts(device, [(0, 1, False)])
    contacts.rigid_contact_normal.zero_()
    contacts.force.zero_()
    solver = _solver(device=device)
    state = staging._state(device)
    evidence = solver_evidence(solver)
    accumulator.capture(contacts, state, dt=0.01, evidence=evidence)
    assert accumulator.read_summary().invalid_contact_normals == 0
    with wp.ScopedCapture(device=device) as capture:
        accumulator.capture(contacts, state, dt=0.01, evidence=evidence)
    for count, rejected in [(1, 1), (0, 0), (1, 1)]:
        solver.mjw_data.nefc.fill_(count)
        wp.capture_launch(capture.graph)
        assert accumulator.read_summary().invalid_contact_normals == rejected
    accumulator.close()
