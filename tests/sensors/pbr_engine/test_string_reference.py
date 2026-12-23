"""Independent analytic and refinement checks for the benchmark."""

import json
from pathlib import Path

import numpy as np
import pytest

from tests.sensors.pbr_engine.string_reference import Chain, reference
from tests.sensors.pbr_engine.string_reference_case import (
    CASES, L, MU, PICK_K, footprint,
)
from tests.sensors.pbr_engine.string_reference_linear import (
    dalembert, free, green, omega,
)
from tests.sensors.pbr_engine.string_reference_metrics import (
    LIMITS, errors, failures,
)


def test_reflected_motion_after_many_round_trips():
    x = np.linspace(0, L, 201)
    t = 22.
    modes = np.array([1, 19, 68])
    weights = np.array([1., -.37, .03])
    k = modes * np.pi / L

    def profile(position):
        return weights @ np.sin(np.outer(k, position))

    q, _ = free(modes, t, weights, bending=0.)
    exact = q @ np.sin(np.outer(k, x))
    np.testing.assert_allclose(dalembert(x, t, profile), exact, atol=1e-10)


def test_bending_phase_and_energy():
    modes = np.array([1, 19, 68, 148])
    w = omega(modes)
    q, v = free(modes, 22., .001, .03)
    q2, v2 = free(modes, 7., .001, .03)
    q2, v2 = free(modes, 15., q2, v2)
    phase = np.angle((w*q2 + 1j*v2) / (w*q + 1j*v))
    assert abs(phase).max() < 1e-9
    np.testing.assert_allclose((w*q)**2 + v**2, (w*.001)**2 + .03**2,
                               rtol=2e-15)


@pytest.mark.parametrize("s", [100., 1000., 25000.])
def test_bending_point_response(s):
    source = .38 * L
    x = np.array([0, .1, .38, .79, 1.]) * L
    modes = np.arange(1, 32769)
    k = modes * np.pi / L
    weights = 2*np.sin(k*source) / (MU*L*(s*s + omega(modes)**2))
    response = weights @ np.sin(np.outer(k, x))
    np.testing.assert_allclose(green(x, source, s), response, atol=5e-13)


def test_port_gradient_includes_boundary_shear():
    rng = np.random.default_rng(31)
    chain = Chain(2, 80)
    chain.q[:, :, 1:-1] = rng.normal(size=(2, 3, 79))*1e-5
    pick, nut = .003, .0001
    chain.load(pick, nut)
    dq = rng.normal(size=chain.q.shape)
    grad = (-np.sum(chain.force*dq) - chain.bridge_force
            + chain.pick_force + chain.nut_force)
    original = chain.q.copy()

    def stored(dx):
        chain.q[:, :, 1:-1] = (original + dx*dq)[:, :, 1:-1]
        chain.bridge = dx
        chain.load(pick+dx, nut+dx)
        return chain.string_energy().sum() + chain.pick_force**2/(2*PICK_K)

    h = 1e-9
    assert (stored(h) - stored(-h))/(2*h) == pytest.approx(grad, rel=1e-8)


def test_distributed_pair_convergence():
    x = np.linspace(0, L, 81)
    assert footprint(x).sum()*L/80 == pytest.approx(1.)
    a, b, c = (reference("pair", n, 16) for n in (40, 80, 160))
    assert len(c["events"]) >= 4
    assert c["second_energy"][-1] > 0
    coarse, fine = errors(a, b), errors(b, c)
    for key in ("pressure_rel", "pick_work_rel", "event_s", "phase_rad"):
        assert fine[key] < .4 * coarse[key]


@pytest.mark.parametrize("case", CASES)
def test_refinement_evidence(case):
    path = Path(__file__).with_name("string_reference_observations.json")
    report = json.loads(path.read_text(encoding="utf8"))
    assert report["limits"] == LIMITS
    row = report[case]
    assert len(row["events_s"]) == 4
    for axis in ("space", "time"):
        # Separate the coarse trajectory's balance from refinement deltas.
        result = dict(row[axis][-1]["errors"], **row["fine_balance"])
        assert not failures(result)
