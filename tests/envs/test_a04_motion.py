"""A04 expert targets in the blade and plate frames."""

from types import SimpleNamespace

import numpy as np

from sensetwin.envs.sim2real_bench import aud04_motion as motion
from sensetwin.envs.sim2real_bench.aud04_controller import _place


def test_touchdown_corrects_measured_tip_drift(monkeypatch):
    # Source-relative positions just before the old downward disc strike.
    tcp = np.array([-.011203, -.161411, .068404])
    tip = np.array([-.012139, -.020366, .013776])
    monkeypatch.setattr(motion, "_tcp", lambda ctx: tcp)
    monkeypatch.setattr(motion, "_tip", lambda ctx: tip)
    path = motion.ScrapeMotion((0, 0), (.00238, .001304), .035, -.004)
    ctx = SimpleNamespace()
    path.reset(ctx)
    delta = path.touchdown_pos(ctx) - tcp
    np.testing.assert_allclose((tip + delta)[:2], [.00238, -.029])
    assert -.001 < delta[2] < 0
    path._sample_contact(ctx, .4, tcp)
    assert ctx.latched_handle_z == tcp[2]
    np.testing.assert_array_equal(path.touchdown_pos(ctx), tcp)


def test_seating_requires_lower_face_over_both_tines(monkeypatch):
    q = np.array([0., 0., 0., 1.])
    part = np.array([.130, 0., motion.BLADE_Z_OFFSET])
    poses = {"patty": part, "spatula": np.zeros(3)}
    monkeypatch.setattr(motion, "obj_pos", lambda ctx, name: poses[name])
    monkeypatch.setattr(motion, "obj_quat_xyzw", lambda ctx, name: q)
    assert motion._seated(None)
    part[1] = .010
    assert not motion._seated(None)
    part[:2] = [.115, 0.]
    assert not motion._seated(None)


def test_target_descent_cannot_wind_up_against_plate(monkeypatch):
    ctx = SimpleNamespace(phase="set_on_target")
    tip = np.array([.04, 0., .015])
    tcp = np.array([-.10, 0., .07])
    monkeypatch.setattr(motion, "_tip", lambda ctx: tip)
    monkeypatch.setattr(motion, "_tcp", lambda ctx: tcp)
    target = _place((0, 0), None)[2].pos
    for _ in range(12):
        target(ctx)
    tip[2] = motion.PLATE_FLOOR_Z + .001
    np.testing.assert_allclose(target(ctx), tcp)


def test_withdrawal_keeps_heel_inside_floor(monkeypatch):
    ctx = SimpleNamespace(phase="withdraw_blade", step_idx=0)
    tip = np.array([.04, 0., motion.PLATE_FLOOR_Z + .001])
    monkeypatch.setattr(motion, "_tip", lambda ctx: tip)
    monkeypatch.setattr(motion, "_tcp", lambda ctx: tip)
    target = _place((0, 0), None)[3].pos
    np.testing.assert_allclose(target(ctx), tip)
    ctx.step_idx = 95
    x, y, _ = target(ctx)
    heel = x - (motion.BLADE_TIP_X - .098)
    assert np.hypot(heel, abs(y) + .032) < .0875
    assert x < -.022
