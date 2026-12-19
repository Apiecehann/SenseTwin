"""Verify observation scope, exact drive matching and listener isolation."""
from contextvars import copy_context
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.render.slide import mixin
from sensetwin.sensors.audio.pbr_engine.render.slide.reuse import (
    modal_response, primary_plan, slide_scope,
)


def _plan():
    receiver = SimpleNamespace(
        frequency_hz=np.array([300.]), rt60_s=np.array([0.2]),
        radiation_magnitude=np.array([1.]),
    )
    return SimpleNamespace(
        receiver=receiver, cutoff_hz=420., baffle_radius_m=0.01,
        slider=None, strip="test", grain_depth=0., pressure_corner_hz=0.,
        pressure_per_sqrt_w=1., structural_share=0.7,
    )


def test_private_plan_and_nested_scope():
    compile_plan = Mock(side_effect=lambda **kwargs: _plan())
    with slide_scope():
        plan = primary_plan(compile_plan, preload_n=1.)
        plan.receiver.frequency_hz[:] = 42.
        with slide_scope():
            primary_plan(compile_plan, preload_n=1.)
        listener = primary_plan(compile_plan, preload_n=1.)
        assert listener.receiver.frequency_hz[0] == 300.
        primary_plan(compile_plan, preload_n=2.)
    assert compile_plan.call_count == 3


def test_response_requires_matching_bank_and_excitation():
    plan = _plan()
    render = Mock(wraps=mixin._body)
    drive = np.ones(32)
    with slide_scope():
        first = modal_response(render, plan, drive)
        assert modal_response(render, plan, drive.copy()) is first
        assert not first.flags.writeable
        drive[0] += np.finfo(float).eps
        modal_response(render, plan, drive)
        plan.receiver.rt60_s[0] *= 2
        modal_response(render, plan, drive)
    assert render.call_count == 3


def test_copied_context_cannot_replace_parent_response():
    plan = _plan()
    render = Mock(wraps=mixin._body)
    drive = np.ones(32)
    with slide_scope():
        first = modal_response(render, plan, drive)
        copy_context().run(modal_response, render, plan, drive * 2)
        assert modal_response(render, plan, drive) is first
    assert render.call_count == 2


def test_failed_render_releases_response():
    plan = _plan()
    render = Mock(wraps=mixin._body)
    drive = np.ones(32)
    with pytest.raises(ValueError, match="listener"), slide_scope():
        modal_response(render, plan, drive)
        raise ValueError("listener")
    modal_response(render, plan, drive)
    assert render.call_count == 2


def test_grain_hook_and_seed_still_drive_each_pass(monkeypatch):
    slide = mixin.SlideMixin()
    speed = np.ones(64)
    grain = Mock(side_effect=[speed, speed, speed, 2 * speed])
    slide.lib = SimpleNamespace(eval_scrape_grain_envelope=grain)
    obs = SimpleNamespace(mechanism_kind="solid_block_slide_impact")
    plan = _plan()
    render = Mock(wraps=mixin._body)
    monkeypatch.setattr(mixin, "_body", render)
    with slide_scope():
        tracks = [slide._principled_slide(obs, plan, speed, speed, seed)
                  for seed in (1, 1, 2, 2)]
    assert grain.call_count == 4
    assert render.call_count == 3
    np.testing.assert_array_equal(tracks[0], tracks[1])
    assert not np.array_equal(tracks[1], tracks[2])
    assert not np.array_equal(tracks[2], tracks[3])
