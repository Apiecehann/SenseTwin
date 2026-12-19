"""CPU shared work through the public transactional native dispatch."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics.prefix_balance import (
    Contact, State, Trial, advance,
)
from sensetwin.sensors.audio.pbr_engine.render.native_batch import NativeBatch
from sensetwin.sensors.audio.pbr_engine.render.shared_work import (
    BankInput, Drive, _prepare, measure_shared,
)
from test_native_parity import native_lib
from test_prefix_balance import A, B, LEFT, RIGHT, bind, point
from test_shared_work import (
    DRIVE, MODES, MOVING, RADIATION, REST, SR, _run, measure,
)

BANK = BankInput(MODES, RADIATION, REST)
ZERO = np.zeros_like(DRIVE)
N = DRIVE.shape[1]


def run(lib, banks, drives, n=N):
    return measure_shared(NativeBatch(lib), banks, drives, samples=n,
                          sample_rate=SR)


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("initial", [REST, MOVING])
def test_common_motion(native_lib, measure, sign, initial):
    bank = replace(BANK, initial=initial)
    sources = {A: Drive(DRIVE, ZERO), B: Drive(ZERO, sign * DRIVE)}
    result = run(native_lib, {LEFT: bank}, {LEFT: sources})
    rows, end = _run(measure, [DRIVE, sign * DRIVE], initial)
    claim = dict(result.banks)[LEFT]
    work = dict(claim.sources)
    np.testing.assert_allclose(result.terminal[LEFT], end, atol=1e-15)
    actual = [claim.stored_j, claim.radiated_j, claim.loss_j,
              work[A].normal_j, work[B].friction_j]
    np.testing.assert_allclose(actual, rows[[0, 2, 3, 5, 6], -1], atol=1e-15)
    assert work[A].friction_j == work[B].normal_j == 0


def test_joint_advance_and_silence(native_lib):
    banks = {LEFT: BANK, RIGHT: BANK}
    drives = {LEFT: {A: Drive(DRIVE, DRIVE)},
              RIGHT: {A: Drive(DRIVE * 2, ZERO)}}
    before = State(0., ((LEFT, 0.), (RIGHT, 0.)))
    evidence = bind([point(normal=-1., slide=-1.)], [], dt=N / SR)
    first = run(native_lib, banks, drives)
    active = Trial(0, N / SR, first.banks, ((A, Contact(0.)),))
    middle = advance(before, evidence, active)
    np.testing.assert_array_equal(first.terminal[LEFT], first.terminal[RIGHT])
    continued = {k: replace(BANK, initial=v)
                 for k, v in first.terminal.items()}
    gap = run(native_lib, continued, {})
    end = advance(middle, evidence, Trial(1, 2 * N / SR, gap.banks, ()))
    assert 0 < dict(end.banks)[LEFT] < dict(middle.banks)[LEFT]
    assert all(m.radiated_j > 0 and not m.sources for _, m in gap.banks)
    padded = np.hstack([DRIVE, ZERO])
    whole = run(native_lib, {LEFT: BANK},
                {LEFT: {A: Drive(padded, padded)}}, 2 * N)
    np.testing.assert_array_equal(gap.terminal[LEFT], whole.terminal[LEFT])


def pending():
    return _prepare(LEFT, BANK, {A: Drive(DRIVE, ZERO)}, N, SR)


def test_driven_empty_basis(native_lib):
    empty = BankInput(MODES[:0], RADIATION[:0], REST[:, :0])
    source = Drive(DRIVE[:0], ZERO[:0])
    drives = {LEFT: {A: source}, RIGHT: {A: Drive(DRIVE, ZERO)}}
    both = run(native_lib, {LEFT: empty, RIGHT: BANK}, drives)
    claim = dict(both.banks)[LEFT]
    assert claim.sources == ((A, (0., 0.)),)
    assert claim.stored_j == claim.loss_j == claim.radiated_j == 0.
    assert both.terminal[LEFT].shape == (2, 0)
    assert np.any(both.terminal[RIGHT])
    only = run(native_lib, {LEFT: empty}, {LEFT: drives[LEFT]})
    assert only.banks == ((LEFT, claim),)
    with pytest.raises(ValueError, match="sample rate"):
        measure_shared(None, {LEFT: empty}, {}, samples=N, sample_rate=0.)
    with pytest.raises(ValueError, match="shape"):
        run(native_lib, {LEFT: empty}, {LEFT: drives[RIGHT]})


@pytest.mark.parametrize("field,value", [
    ("n_sources", -1), ("initial", None), ("forces", None),
    ("terminal", None), ("prefixes", None), ("n_modes", 0),
    ("n_samples", 0), ("n_sources", 2**31 - 1), ("terminal", REST),
])
def test_reject_bad_layout(native_lib, field, value):
    first, bad = pending(), pending()
    data = bad.job.data.shared_work
    if value is REST:
        value = data.initial
    setattr(data, field, value)
    with pytest.raises(ValueError):
        NativeBatch(native_lib).run([first.job, bad.job])
    assert np.isnan(first.terminal).all()
    assert np.isnan(first.rows).all()


def test_joint_failure(native_lib):
    first, bad = pending(), pending()
    bad.job.data.shared_work.forces[1] = np.nan
    with pytest.raises(RuntimeError):
        NativeBatch(native_lib).run([first.job, bad.job])
    assert np.isnan(first.terminal).all()
    assert np.isnan(bad.rows).all()


def test_invalid_drives(native_lib):
    with pytest.raises(ValueError, match="shape"):
        run(native_lib, {LEFT: BANK}, {LEFT: {A: Drive(ZERO, ZERO)}}, 1)
    with pytest.raises(ValueError, match="unknown"):
        run(native_lib, {}, {LEFT: {}})
    with pytest.raises(ValueError, match="cross-world"):
        run(native_lib, {(1, "x"): BANK}, {(1, "x"): {A: Drive(ZERO, ZERO)}})


def test_residual_rejected(native_lib):
    class Corrupt(NativeBatch):
        def run(self, jobs):
            job, = jobs
            super().run([job])
            job.data.shared_work.prefixes[4 * N] = 1.

    with pytest.raises(ValueError, match="unbalanced"):
        measure_shared(Corrupt(native_lib), {LEFT: BANK}, {},
                       samples=N, sample_rate=SR)


def test_stale_library():
    def reject(*args):
        return -1

    lib = SimpleNamespace(_name="old.dll", sdt_pbr_run_jobs=reject)
    message = r"old\.dll.*SHARED_WORK.*build_native"
    with pytest.raises(ValueError, match=message):
        run(lib, {LEFT: BANK}, {})


def test_invalid_request_keeps_native_error(native_lib):
    with pytest.raises(ValueError, match="^Native PBR .*rejected input"):
        measure_shared(NativeBatch(native_lib), {LEFT: BANK}, {},
                       samples=N, sample_rate=0.)


def test_no_fallback():
    class Unsupported:
        def run(self, jobs):
            raise ValueError("unsupported job")

    with pytest.raises(ValueError, match="unsupported job"):
        measure_shared(Unsupported(), {LEFT: BANK}, {},
                       samples=N, sample_rate=SR)
