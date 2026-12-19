"""Render one complete control interval using only measured point drives."""

from dataclasses import dataclass

import numpy as np

from .automatic_contact_point_scene import render_measured_interval
from .pbr_engine.core.constants import SR
from .pbr_engine.render.session import RenderSession


@dataclass(frozen=True)
class StrictRenderer:
    """Share only the NativeBatch between independent episode sessions."""

    batch: object


def feature_session(renderer, channels):
    if isinstance(renderer, StrictRenderer):
        renderer = PointHistory(renderer.batch)
    return RenderSession(renderer, ".", channels=channels)


class PointHistory:
    """A shallow trial copy keeps the immutable opening until acceptance."""

    previous = None

    def __init__(self, batch):
        self.batch = batch

    def render(self, window, position, channels):
        obs = window.observation
        if position != window.start_sample:
            raise ValueError("nonconsecutive point interval")
        if len(obs.microphones) != channels:
            raise ValueError("inconsistent point channel count")
        steps = render_measured_interval(
            self.batch, obs, previous=self.previous,
            observation_start_s=position / SR)
        world = obs.point_bindings[0].context.world
        keys = tuple((world, mic.id) for mic in obs.microphones)
        pressure = _pressure(steps, keys, position, window.stop_sample)
        self.previous = steps[-1]
        return pressure


def _pressure(steps, keys, start, stop):
    out = np.empty((len(keys), stop - start))
    cursor = start
    for item in steps:
        step = item.verified
        end = step.span.stop
        _check_span(step.span, cursor)
        _write(out[:, cursor - start:end - start], keys, step.pressure)
        cursor = end
    if cursor != stop:
        raise ValueError("incomplete point pressure")
    return out


def _check_span(span, cursor):
    if span.start != cursor or span.stop <= cursor:
        raise ValueError("nonconsecutive point pressure")


def _write(block, keys, pressure):
    if set(keys) != pressure.keys():
        raise ValueError("inconsistent point microphones")
    values = np.stack([pressure[key] for key in keys])
    if values.shape != block.shape:
        raise ValueError("incomplete point channels")
    block[:] = values
