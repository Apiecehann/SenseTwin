"""Whole-window continuation preserves individual interval evidence."""

import numpy as np

from sensetwin.sensors.audio.pbr_engine.render.exterior_field import (
    ExteriorField,
)
from sensetwin.sensors.audio.pbr_engine.render.publication_sources import Chain
from test_robot import DT, HIT, robot
from test_string_session import DATA, DISTANCES


def test_chain_window_matches_individual_intervals():
    chain = Chain(robot(), ExteriorField(DATA, DISTANCES))
    control = robot()
    field = ExteriorField(DATA, DISTANCES)
    frames = [((HIT,), ())] + [((), ())]*239
    pressure, steps, _ = chain.render(0, len(frames), frames)
    assert pressure.any()
    for frame, step, pa in zip(frames, steps, pressure):
        reference = control.advance(DT, *frame)
        np.testing.assert_array_equal(step.body_m_s, reference.body_m_s)
        np.testing.assert_array_equal(pa, field.advance(reference.surface_m_s))
        assert step.audit() == reference.audit()
    np.testing.assert_array_equal(chain.robot.q, control.q)
    assert chain.robot.air.radiated_j == control.air.radiated_j
    assert chain.field._pending.keys() == field._pending.keys()
    for key, value in field._pending.items():
        np.testing.assert_array_equal(chain.field._pending[key], value)
