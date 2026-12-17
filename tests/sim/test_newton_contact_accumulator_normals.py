"""Capture-boundary normalization and invalid contact-normal diagnostics."""
from __future__ import annotations

import numpy as np
import pytest
import warp as wp

from sensetwin.sim.backends.newton_contact_accumulator import (
    PairAcousticAccumulator,
)
from sensetwin.sensors.audio.automatic_contact_runtime import (
    _audio_impacts, _audio_summaries,
)
from tests.sim.test_newton_contact_accumulator import (
    _accumulator, _contacts, _state,
)


@pytest.mark.parametrize("shapes, normal, direction", [
    (((0, 1),), (0, 0, -2), (0, 0, -1)),
    (((1, 0),), (0, 0, 2), (0, 0, -1)),
    (((0, 1),), (1.0e-45, 0, 0), (1, 0, 0)),
    (((0, 1),), (3.0e38, 0, 0), (1, 0, 0)),
])
def test_nonunit_normals_are_normalized_before_summary_and_impact(
        shapes, normal, direction):
    sign = 10 if shapes[0][0] > shapes[0][1] else -10
    force = tuple(sign * value for value in direction)
    relative = tuple(-3 * value for value in direction)
    contacts = _contacts(shapes, [(*force, 0, 0, 0)], normals=[normal])
    accumulator = _accumulator()
    accumulator.capture(contacts, _state(linear=relative), 0, 0.1)
    drain = accumulator.read_summary()
    assert drain.invalid_contact_normals == 0
    summary, run = drain.summaries[0], drain.impact_runs[0]
    for measured in (summary.first_normal_a_to_b, run.normal_a_to_b):
        assert measured == pytest.approx(direction)
        assert np.linalg.norm(measured) == pytest.approx(1.0)
    assert summary.normal_impulse_ns == pytest.approx(1.0)
    assert summary.tangential_impulse_ns == pytest.approx((0, 0, 0))
    assert summary.first_closing_speed_m_s == pytest.approx(3.0)
    assert run.first_positive_normal_impulse_ns == pytest.approx(1.0)
    audio = _audio_summaries((summary,)) + _audio_impacts((run,), 0)
    assert np.isfinite(audio[0].first_normal_a_to_b).all()
    assert np.isfinite(audio[1].normal_a_to_b).all()
    accumulator.close()


@pytest.mark.parametrize("normal", [
    (0, 0, 0), (float("nan"), 0, -1), (float("inf"), 0, -1),
    (1, float("-inf"), 0),
])
def test_invalid_normals_are_counted_without_fabricated_evidence(normal):
    contacts = _contacts(
        [(1, 0), (0, 0)], [(0, 0, 10, 0, 0, 0)] * 2,
        normals=[normal, (0, 0, -1)])
    accumulator = _accumulator()
    accumulator.capture(contacts, _state(), 0, 0.1)
    drain = accumulator.read_summary()
    assert drain.invalid_contact_normals == 1
    assert drain.dropped_contact_rows == 0 and not drain.overflowed
    assert drain.summaries == () and drain.impact_runs == ()
    assert drain.first_invalid_contact_row == 0
    assert drain.first_invalid_contact_world == 7
    assert (drain.first_invalid_contact_shape0,
            drain.first_invalid_contact_shape1) == (0, 1)
    assert drain.first_invalid_contact_normal == pytest.approx(
        normal, nan_ok=True)
    accumulator.close()


def test_valid_rows_survive_invalid_rows_and_drain_resets_diagnostics():
    accumulator = _accumulator()
    contacts = _contacts(
        [(0, 1), (1, 0)], [(0, 0, 10, 0, 0, 0)] * 2,
        normals=[(0, 0, -2), (0, 0, 0)])
    accumulator.capture(contacts, _state(), 0, 0.1)
    drain = accumulator.read_summary()
    assert drain.invalid_contact_normals == 1
    assert drain.first_invalid_contact_row == 1
    assert len(drain.summaries) == len(drain.impact_runs) == 1
    assert drain.summaries[0].first_normal_a_to_b == pytest.approx((0, 0, -1))
    accumulator.capture(_contacts([], []), _state(), 1, 0.1)
    clean = accumulator.read_summary()
    assert clean.invalid_contact_normals == 0
    assert clean.first_invalid_contact_row == -1
    assert clean.first_invalid_contact_world == -1
    assert clean.first_invalid_contact_shape0 == -1
    assert clean.first_invalid_contact_shape1 == -1
    accumulator.close()


def test_invalid_normals_accumulate_across_substeps():
    accumulator = _accumulator()
    for index, normal in enumerate(((0, 0, 0), (float("nan"), 0, 0))):
        contacts = _contacts([(0, 1)], [(0, 0, 10, 0, 0, 0)],
                             normals=[normal])
        accumulator.capture(contacts, _state(), index, 0.1)
    drain = accumulator.read_summary()
    assert drain.invalid_contact_normals == 2
    assert drain.first_invalid_contact_row == 0
    assert drain.first_invalid_contact_normal == pytest.approx((0, 0, 0))
    accumulator.close()


@pytest.mark.skipif(not wp.get_cuda_devices(), reason="CUDA device required")
def test_cuda_drain_preserves_invalid_normal_diagnostics():
    from tests.sim.test_newton_contact_accumulator_staging import (
        _contacts as cuda_contacts, _model as cuda_model,
        _state as cuda_state,
    )

    accumulator = PairAcousticAccumulator("cuda:0", 4)
    accumulator.bind(cuda_model("cuda:0"))
    contacts = cuda_contacts("cuda:0", [(0, 1, False)])
    contacts.rigid_contact_normal = wp.array(
        np.asarray([(0, 0, 0)] * 4, dtype=np.float32),
        dtype=wp.vec3, device="cuda:0")
    accumulator.capture(contacts, cuda_state("cuda:0"), 0, 0.1)
    drain = accumulator.read_summary()
    assert drain.invalid_contact_normals == 1
    assert drain.first_invalid_contact_row == 0
    assert drain.first_invalid_contact_normal == pytest.approx((0, 0, 0))
    assert drain.summaries == () and drain.impact_runs == ()
    accumulator.close()
